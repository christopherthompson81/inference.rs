//! RoPE over a head cut into sections, each turned by its own position plane at its own base.

use inference_tensor::{D, DType, Device, IndexOp, Result, Tensor};

/// `dim` features of every head, turned by one position plane.
#[derive(Clone, Debug)]
pub struct RopeSection {
    pub dim: usize,
    pub theta: f32,
}

/// Half-split pairs within each section.
#[derive(Debug, Clone)]
pub struct SectionedRotaryEmbedding {
    inv_freqs: Vec<Tensor>,
}

impl SectionedRotaryEmbedding {
    #[allow(clippy::cast_precision_loss)]
    pub fn new(sections: &[RopeSection], device: &Device) -> Result<Self> {
        let inv_freqs = sections
            .iter()
            .map(|section| {
                let inv_freq = (0..section.dim)
                    .step_by(2)
                    .map(|i| 1. / section.theta.powf(i as f32 / section.dim as f32))
                    .collect::<Vec<_>>();
                Tensor::from_vec(inv_freq, (1, 1, section.dim / 2), device)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { inv_freqs })
    }

    /// `(batch, 1, tokens, head)` tables for `(plane, batch, tokens)` positions.
    pub fn compute_cos_sin(&self, planes: &Tensor, dtype: DType) -> Result<(Tensor, Tensor)> {
        let angles = self
            .inv_freqs
            .iter()
            .enumerate()
            .map(|(plane, inv_freq)| {
                let positions = planes
                    .i(plane)?
                    .to_device(inv_freq.device())?
                    .to_dtype(DType::F32)?;
                let angles = positions.unsqueeze(D::Minus1)?.broadcast_mul(inv_freq)?;
                Tensor::cat(&[&angles, &angles], D::Minus1)
            })
            .collect::<Result<Vec<_>>>()?;
        let angles = Tensor::cat(&angles, D::Minus1)?.unsqueeze(1)?;
        Ok((
            angles.cos()?.to_dtype(dtype)?,
            angles.sin()?.to_dtype(dtype)?,
        ))
    }

    pub fn forward(&self, (cos, sin): &(Tensor, Tensor), xs: &Tensor) -> Result<Tensor> {
        let mut turned = Vec::with_capacity(2 * self.inv_freqs.len());
        let mut start = 0;
        for inv_freq in &self.inv_freqs {
            let half = inv_freq.dim(D::Minus1)?;
            turned.push(xs.narrow(D::Minus1, start + half, half)?.neg()?);
            turned.push(xs.narrow(D::Minus1, start, half)?);
            start += 2 * half;
        }
        let turned = Tensor::cat(&turned, D::Minus1)?;
        xs.broadcast_mul(cos)? + turned.broadcast_mul(sin)?
    }
}
