use inference_tensor::{D, DType, Device, Result, Tensor};

use crate::attention::AttentionMask;

// below any score, and -inf once cast to 16 bits
const MASKED: f64 = -1e30;

/// How ALiBi's distances shrink in contexts longer than the model was trained on.
#[derive(Clone, Copy, Debug, Default)]
pub enum AlibiScaling {
    #[default]
    None,
    Factor(f64),
    /// Divided by `keys / train_seq_len` once there are more keys than that.
    TrainSeqLen(usize),
}

/// A bias of `-slope * distance` on the attention scores in place of RoPE, with a slope for each head.
#[derive(Clone, Copy, Debug)]
pub struct Alibi {
    pub max_bias: f64,
    pub scaling: AlibiScaling,
}

impl Alibi {
    /// The slopes of a power of two heads; other counts add every second slope of twice as many.
    fn slopes(&self, num_heads: usize) -> Vec<f32> {
        let whole = 1usize << num_heads.ilog2();
        (0..num_heads)
            .map(|head| {
                let exponent = if head < whole {
                    (head + 1) as f64
                } else {
                    (head - whole) as f64 + 0.5
                };
                2f64.powf(-self.max_bias * exponent / whole as f64) as f32
            })
            .collect()
    }
}

pub(super) struct AlibiBias {
    slopes: Tensor,
    positions: Tensor,
    scaling: AlibiScaling,
}

impl AlibiBias {
    pub(super) fn new(
        alibi: Alibi,
        num_heads: usize,
        max_positions: usize,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            slopes: Tensor::from_vec(alibi.slopes(num_heads), (1, num_heads, 1, 1), device)?,
            positions: Tensor::arange(0u32, max_positions as u32, device)?.to_dtype(DType::F32)?,
            scaling: alibi.scaling,
        })
    }

    /// The bias of the last `queries` tokens over `keys`, causal, with an explicit `mask` added in.
    pub(super) fn mask(
        &self,
        queries: usize,
        keys: usize,
        mask: &AttentionMask,
    ) -> Result<AttentionMask> {
        if keys > self.positions.dim(0)? {
            inference_tensor::bail!(
                "{keys} tokens are past the {} this ALiBi model takes",
                self.positions.dim(0)?
            );
        }
        let positions = self.positions.narrow(0, 0, keys)?;
        let behind = positions
            .unsqueeze(0)?
            .broadcast_sub(&positions.narrow(0, keys - queries, queries)?.unsqueeze(1)?)?;
        let scale = match self.scaling {
            AlibiScaling::None => 1.0,
            AlibiScaling::Factor(factor) => factor,
            AlibiScaling::TrainSeqLen(trained) => (keys as f64 / trained as f64).max(1.0),
        };
        let bias = (&behind / scale)?
            .unsqueeze(0)?
            .unsqueeze(0)?
            .broadcast_mul(&self.slopes)?;
        if queries == 1 {
            return Ok(AttentionMask::Custom(bias));
        }
        let future = (behind.gt(0f32)?.to_dtype(DType::F32)? * MASKED)?;
        let bias = bias.broadcast_add(&future)?;
        Ok(AttentionMask::Custom(match mask {
            AttentionMask::Custom(mask) => {
                // a sequence's own keys are its last ones
                let mask = mask.narrow(D::Minus1, mask.dim(D::Minus1)? - keys, keys)?;
                bias.broadcast_add(&mask.to_dtype(DType::F32)?)?
            }
            AttentionMask::None | AttentionMask::CausalFlash => bias,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const JAIS: Alibi = Alibi {
        max_bias: 8.0,
        scaling: AlibiScaling::None,
    };

    // jais-family-590m stores these as `transformer.relative_pe.slopes`
    #[test]
    fn slopes_of_twelve_heads() {
        const ROOT: f32 = std::f32::consts::FRAC_1_SQRT_2;
        let expected = [
            0.5,
            0.25,
            0.125,
            0.0625,
            0.03125,
            0.015625,
            0.0078125,
            0.00390625,
            ROOT,
            ROOT / 2.0,
            ROOT / 4.0,
            ROOT / 8.0,
        ];
        for (slope, expected) in JAIS.slopes(12).into_iter().zip(expected) {
            assert!((slope - expected).abs() < 1e-7, "{slope} vs {expected}");
        }
    }

    #[test]
    fn dynamic_scaling_starts_past_the_trained_length() -> Result<()> {
        let bias = |scaling, keys| -> Result<f32> {
            let alibi = AlibiBias::new(Alibi { scaling, ..JAIS }, 1, 16, &Device::Cpu)?;
            let AttentionMask::Custom(mask) = alibi.mask(1, keys, &AttentionMask::None)? else {
                unreachable!()
            };
            mask.flatten_all()?.to_vec1::<f32>().map(|bias| bias[0])
        };
        let plain = bias(AlibiScaling::None, 8)?;
        assert_eq!(plain, -7.0 / 256.0);
        assert_eq!(bias(AlibiScaling::TrainSeqLen(8), 8)?, plain);
        assert_eq!(bias(AlibiScaling::TrainSeqLen(4), 8)?, plain / 2.0);
        assert_eq!(bias(AlibiScaling::Factor(4.0), 8)?, plain / 4.0);
        Ok(())
    }
}
