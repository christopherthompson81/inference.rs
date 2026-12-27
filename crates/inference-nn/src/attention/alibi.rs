use inference_tensor::{D, DType, Device, Result, Tensor};

use crate::attention::{AttentionMask, Sdpa, SdpaParams};

// below any score, and -inf once cast to 16 bits
const MASKED: f64 = -1e30;
const BIASED_ROWS: usize = 128;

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

/// Whether ALiBi attends over a paged cache on `device`: Vulkan's paged kernels have no term for it, and
/// Metal's have never run with one.
pub fn paged_alibi_runs_on(device: &Device) -> bool {
    device.is_cpu() || device.is_cuda()
}

/// The bias of one layer's heads.
#[derive(Clone)]
pub struct AlibiBias {
    alibi: Alibi,
    // `(1, heads, 1, 1)`
    slopes: Tensor,
    positions: Tensor,
}

impl AlibiBias {
    pub fn new(
        alibi: Alibi,
        num_heads: usize,
        max_positions: usize,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            slopes: Tensor::from_vec(alibi.slopes(num_heads), (1, num_heads, 1, 1), device)?,
            positions: Tensor::arange(0u32, max_positions as u32, device)?.to_dtype(DType::F32)?,
            alibi,
        })
    }

    // what the distances of a sequence of `keys` are divided by
    fn shrink(&self, keys: usize) -> f64 {
        match self.alibi.scaling {
            AlibiScaling::None => 1.0,
            AlibiScaling::Factor(factor) => factor,
            AlibiScaling::TrainSeqLen(trained) => (keys as f64 / trained as f64).max(1.0),
        }
    }

    /// Each head's slope over sequences of these many keys, where one scaling fits them all.
    pub fn slopes_over(&self, keys: &[usize]) -> Result<Option<Tensor>> {
        let mut shrinks = keys.iter().map(|&keys| self.shrink(keys));
        let shrink = shrinks.next().unwrap_or(1.0);
        shrinks
            .all(|other| other == shrink)
            .then(|| (self.slopes.flatten_all()? / shrink)?.contiguous())
            .transpose()
    }

    #[cfg(feature = "cuda")]
    pub fn fattn(&self) -> inference_fattn::Alibi {
        inference_fattn::Alibi {
            max_bias: self.alibi.max_bias as f32,
            scale: match self.alibi.scaling {
                AlibiScaling::Factor(factor) => 1.0 / factor as f32,
                AlibiScaling::None | AlibiScaling::TrainSeqLen(_) => 1.0,
            },
            trained: match self.alibi.scaling {
                AlibiScaling::TrainSeqLen(trained) => Some(trained),
                AlibiScaling::None | AlibiScaling::Factor(_) => None,
            },
        }
    }

    /// `(1, heads, queries, keys)`: the last `queries` of the first `keys` tokens of a sequence of `context`, causal.
    fn over(&self, queries: usize, keys: usize, context: usize) -> Result<Tensor> {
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
        let bias = (&behind / self.shrink(context))?
            .unsqueeze(0)?
            .unsqueeze(0)?
            .broadcast_mul(&self.slopes)?;
        if queries == 1 {
            return Ok(bias);
        }
        let future = (behind.gt(0f32)?.to_dtype(DType::F32)? * MASKED)?;
        bias.broadcast_add(&future)
    }

    /// The bias of the last `queries` tokens over `keys`, causal, with an explicit `mask` added in.
    pub fn mask(&self, queries: usize, keys: usize, mask: &AttentionMask) -> Result<AttentionMask> {
        let bias = self.over(queries, keys, keys)?;
        Ok(AttentionMask::Custom(match mask {
            AttentionMask::Custom(mask) if queries > 1 => {
                // a sequence's own keys are its last ones
                let mask = mask.narrow(D::Minus1, mask.dim(D::Minus1)? - keys, keys)?;
                bias.broadcast_add(&mask.to_dtype(DType::F32)?)?
            }
            _ => bias,
        }))
    }

    /// A sequence's last tokens `q (1, heads, queries, dim)` attending causally over its `k` and `v (1, kv heads, keys,
    /// dim)` in f32, a few rows at a time: a bias of its own for each head costs as much memory as the scores.
    pub fn attend(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        sdpa_params: &SdpaParams,
    ) -> Result<Tensor> {
        let wide = |t: &Tensor| t.contiguous()?.to_dtype(DType::F32);
        let (queries, context) = (q.dim(2)?, k.dim(2)?);
        let (wide_q, k, v) = (wide(q)?, wide(k)?, wide(v)?);
        let rows = (0..queries)
            .step_by(BIASED_ROWS)
            .map(|start| {
                let count = BIASED_ROWS.min(queries - start);
                let keys = context - queries + start + count;
                Sdpa.run_attention(
                    &wide_q.narrow(2, start, count)?,
                    &k.narrow(2, 0, keys)?,
                    &v.narrow(2, 0, keys)?,
                    &AttentionMask::Custom(self.over(count, keys, context)?),
                    None,
                    sdpa_params,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Tensor::cat(&rows, 2)?.to_dtype(q.dtype())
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
