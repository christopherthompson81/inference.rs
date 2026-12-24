//! Layers with two sets of weights, one for text tokens and one for image tokens.

use inference_tensor::{D, Device, Result, Tensor};

/// Which rows of a step, counted over the whole batch, each set of weights takes.
pub struct TokenExperts {
    text: Tensor,
    vision: Tensor,
    // each token's row once the text rows and the vision rows are joined
    joined: Tensor,
}

impl TokenExperts {
    /// `None` where every token is text.
    #[allow(clippy::cast_possible_truncation)]
    pub fn new(vision: &[bool], device: &Device) -> Result<Option<Self>> {
        if !vision.contains(&true) {
            return Ok(None);
        }
        let rows = |of: bool| {
            (0..vision.len() as u32)
                .filter(|&row| vision[row as usize] == of)
                .collect::<Vec<_>>()
        };
        let (text, image) = (rows(false), rows(true));
        let mut joined = vec![0u32; vision.len()];
        for (at, &row) in text.iter().chain(&image).enumerate() {
            joined[row as usize] = at as u32;
        }
        let indices = |rows: Vec<u32>| {
            let len = rows.len();
            Tensor::from_vec(rows, len, device)
        };
        Ok(Some(Self {
            text: indices(text)?,
            vision: indices(image)?,
            joined: indices(joined)?,
        }))
    }

    /// `(batch, tokens, features)` through `text` or `vision`, each given its own tokens as one sequence.
    pub fn run(
        &self,
        xs: &Tensor,
        text: &dyn Fn(&Tensor) -> Result<Tensor>,
        vision: &dyn Fn(&Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let (batch, tokens, features) = xs.dims3()?;
        let rows = xs.reshape((1, batch * tokens, features))?;
        let part = |of: &Tensor| rows.index_select(&of.to_device(xs.device())?, 1);
        let mut parts = Vec::with_capacity(2);
        if self.text.elem_count() > 0 {
            parts.push(text(&part(&self.text)?)?);
        }
        parts.push(vision(&part(&self.vision)?)?);
        let joined = Tensor::cat(&parts, 1)?;
        let features = joined.dim(D::Minus1)?;
        joined
            .index_select(&self.joined.to_device(xs.device())?, 1)?
            .reshape((batch, tokens, features))
    }
}

#[cfg(test)]
mod tests {
    use super::TokenExperts;
    use inference_tensor::{DType, Device, Result, Tensor};

    #[test]
    fn each_token_goes_through_its_own_weights() -> Result<()> {
        let device = Device::Cpu;
        assert!(TokenExperts::new(&[false; 3], &device)?.is_none());
        let xs = Tensor::arange(0u32, 6, &device)?
            .to_dtype(DType::F32)?
            .reshape((2, 3, 1))?;
        for vision in [
            [false, true, true, true, false, false],
            [true, true, true, true, true, true],
        ] {
            let experts = TokenExperts::new(&vision, &device)?.expect("some are image tokens");
            let out = experts.run(&xs, &|xs| xs + 10., &|xs| xs + 100.)?;
            let want = vision
                .iter()
                .zip(0u8..)
                .map(|(&vision, x)| f32::from(x) + if vision { 100. } else { 10. })
                .collect::<Vec<_>>();
            assert_eq!(out.dims3()?, (2, 3, 1));
            assert_eq!(out.flatten_all()?.to_vec1::<f32>()?, want);
        }
        Ok(())
    }
}
