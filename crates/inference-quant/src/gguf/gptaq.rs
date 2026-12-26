//! GPTAQ's statistics (Li et al., 2025): a linear's inputs in the quantized model against the full-precision model's,
//! and how much of the correction fit to them holds on inputs it has not seen. [`super::gptq`] solves with them.

use inference_tensor::{DType, Device, Result, Tensor};

/// Sums over rows of one linear's inputs, `X_q` in the quantized model and `X_fp` in the full-precision one.
pub struct DriftMoments {
    // `X_q^T X_q`
    hessian: Tensor,
    // `(X_fp - X_q)^T X_q`
    cross: Tensor,
    rows: usize,
}

impl DriftMoments {
    /// The moments of the same rows (`[rows, cols]`) in both models.
    pub fn of(full: &Tensor, quantized: &Tensor) -> Result<Self> {
        let xq = quantized.to_dtype(DType::F32)?;
        let drift = (full.to_device(xq.device())?.to_dtype(DType::F32)? - &xq)?;
        Ok(Self {
            hessian: xq.t()?.matmul(&xq)?,
            cross: drift.t()?.matmul(&xq)?,
            rows: xq.dim(0)?,
        })
    }

    pub fn sum(&self, other: &Self) -> Result<Self> {
        Ok(Self {
            hessian: (&self.hessian + &other.hessian)?,
            cross: (&self.cross + &other.cross)?,
            rows: self.rows + other.rows,
        })
    }

    /// The Hessian and the cross moment a row, on the host.
    pub fn a_row(&self) -> Result<(Tensor, Tensor)> {
        let a_row = |sum: &Tensor| (sum / self.rows as f64)?.to_device(&Device::Cpu);
        Ok((a_row(&self.hessian)?, a_row(&self.cross)?))
    }
}

/// The share in 0 to 1 of the drift map fit on `fit` that best predicts, over `held_out`, what the drift does to the
/// output of `weight` (`[rows, cols]`). The map has a column's worth of unknowns a column, so a short text overfits it.
pub fn drift_scale(
    weight: &Tensor,
    fit: &DriftMoments,
    held_out: &DriftMoments,
    damp: f64,
) -> Result<f64> {
    let device = fit.hessian.device();
    let weight = weight.to_device(device)?.to_dtype(DType::F32)?;
    let (hessian, cross) = fit.a_row()?;
    let values = |t: Tensor| t.flatten_all()?.to_vec1::<f32>();
    let prepared = super::gptq::prepare(&values(hessian)?, weight.dim(1)?, true, damp, device)?
        .with_cross(&values(cross)?, device)?;
    let moved = weight.matmul(prepared.drift_map()?)?;
    let sum = |a: &Tensor, b: Tensor| -> Result<f64> {
        Ok(f64::from((a * b)?.sum_all()?.to_scalar::<f32>()?))
    };
    let hit = sum(&moved, weight.matmul(&held_out.cross)?)?;
    let size = sum(&moved, moved.matmul(&held_out.hessian)?)?;
    Ok(if size > 0.0 {
        (hit / size).clamp(0.0, 1.0)
    } else {
        0.0
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const COLS: usize = 8;
    const ROWS: usize = 64;

    // SplitMix64, centred on 0
    fn noise(seed: u64, rows: usize) -> Result<Tensor> {
        let values = (0..(rows * COLS) as u64)
            .map(|i| {
                let mut z = (seed << 32 | i).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                ((z ^ (z >> 31)) >> 40) as f32 / (1u32 << 23) as f32 - 1.0
            })
            .collect::<Vec<_>>();
        Tensor::from_vec(values, (rows, COLS), &Device::Cpu)
    }

    #[test]
    fn a_drift_the_inputs_explain_is_kept_and_a_chance_one_is_not() -> Result<()> {
        let weight = noise(1, COLS)?;
        let scale = |drift: &dyn Fn(u64, &Tensor) -> Result<Tensor>| -> Result<f64> {
            let half = |seed| -> Result<DriftMoments> {
                let xq = noise(seed, ROWS)?;
                DriftMoments::of(&(&xq + drift(seed, &xq)?)?, &xq)
            };
            drift_scale(&weight, &half(2)?, &half(3)?, 0.01)
        };
        let map = (noise(4, COLS)? * 0.1)?;
        assert!(scale(&|_, xq| xq.matmul(&map))? > 0.9);
        assert!(scale(&|seed, _| noise(seed + 10, ROWS)? * 0.1)? < 0.3);
        assert_eq!(scale(&|_, xq| xq.zeros_like())?, 0.0);
        Ok(())
    }
}
