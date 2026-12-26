//! The factorizations GPTQ's feedback works with: cuSOLVER's and cuBLAS's on CUDA, a blocked recursion over the CPU's
//! matmul elsewhere.

use inference_tensor::{DType, Device, Result, Tensor};
use rayon::prelude::*;

// the matrices the recursion factors value by value
const LEAF: usize = 64;

/// For each symmetric positive definite `h[i]` (`(b, n, n)` f32), the upper `U` with `h[i]^-1 = U^T U`, and an i32 word
/// each: 0, or not where `h[i]` is not positive definite.
pub(super) fn inverse_upper_factors(h: &Tensor) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    if h.device().is_cuda() {
        return crate::exl3::linalg::inverse_upper_factors(h);
    }
    let (b, n, _) = h.dims3()?;
    let factors = (0..b)
        .into_par_iter()
        .map(|i| inverse_upper_factor(&h.get(i)?.to_dtype(DType::F64)?))
        .collect::<Result<Vec<_>>>()?;
    let infos = factors.iter().map(|f| i32::from(f.is_none())).collect();
    let factors = factors
        .into_iter()
        .map(|f| match f {
            Some(f) => f.to_dtype(DType::F32),
            None => Tensor::zeros((n, n), DType::F32, h.device()),
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((
        Tensor::stack(&factors, 0)?,
        Tensor::from_vec(infos, b, h.device())?,
    ))
}

/// The inverses of the diagonal blocks `u[i][start..start + block, start..start + block]` of upper triangular `u`
/// (`(g, n, n)` f32), `(g, block, block)` f32.
pub(super) fn upper_block_inverses(u: &Tensor, start: usize, block: usize) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if u.device().is_cuda() {
        return crate::exl3::linalg::upper_block_inverses(u, start, block);
    }
    let blocks = u
        .narrow(1, start, block)?
        .narrow(2, start, block)?
        .to_dtype(DType::F64)?
        .flatten_all()?
        .to_vec1::<f64>()?;
    let inverses = blocks
        .chunks_exact(block * block)
        .flat_map(|r| upper_inverse(r, block))
        .collect::<Vec<_>>();
    Tensor::from_vec(inverses, (u.dim(0)?, block, block), &Device::Cpu)?.to_dtype(DType::F32)
}

// `U = R^-1` for `h = R R^T` with `R` upper (f64), or None where `h` is not positive definite: the trailing half's `U_22`
// first, `R_12 = h_12 U_22^T`, then the leading half's from `h_11 - R_12 R_12^T`, and `U_12 = -U_11 R_12 U_22`
fn inverse_upper_factor(h: &Tensor) -> Result<Option<Tensor>> {
    let n = h.dim(0)?;
    if n <= LEAF {
        let leaf = upper_factor(&h.flatten_all()?.to_vec1::<f64>()?, n);
        return leaf
            .map(|r| Tensor::from_vec(upper_inverse(&r, n), (n, n), h.device()))
            .transpose();
    }
    let (lead, trail) = (n / 2, n - n / 2);
    let top = h.narrow(0, 0, lead)?;
    let Some(u22) = inverse_upper_factor(&h.narrow(0, lead, trail)?.narrow(1, lead, trail)?)?
    else {
        return Ok(None);
    };
    let r12 = top.narrow(1, lead, trail)?.matmul(&u22.t()?)?;
    let Some(u11) = inverse_upper_factor(&(top.narrow(1, 0, lead)? - r12.matmul(&r12.t()?)?)?)?
    else {
        return Ok(None);
    };
    let u12 = u11.matmul(&r12)?.matmul(&u22)?.neg()?;
    let zeros = Tensor::zeros((trail, lead), DType::F64, h.device())?;
    let upper = Tensor::cat(&[&u11, &u12], 1)?;
    let lower = Tensor::cat(&[&zeros, &u22], 1)?;
    Ok(Some(Tensor::cat(&[&upper, &lower], 0)?))
}

// the upper `R` with `h = R R^T`, row-major
fn upper_factor(h: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut r = vec![0f64; n * n];
    for j in (0..n).rev() {
        for i in (0..=j).rev() {
            let past = (j + 1..n).map(|k| r[i * n + k] * r[j * n + k]).sum::<f64>();
            let left = h[i * n + j] - past;
            r[i * n + j] = if i < j {
                left / r[j * n + j]
            } else if left > 0.0 {
                left.sqrt()
            } else {
                return None;
            };
        }
    }
    Some(r)
}

// the inverse of the upper triangular `r`, row-major
fn upper_inverse(r: &[f64], n: usize) -> Vec<f64> {
    let mut u = vec![0f64; n * n];
    for i in (0..n).rev() {
        let (head, below) = u.split_at_mut((i + 1) * n);
        let row = &mut head[i * n..];
        for (k, below) in (i + 1..n).zip(below.chunks_exact(n)) {
            let factor = r[i * n + k];
            for j in k..n {
                row[j] -= factor * below[j];
            }
        }
        row[i] = 1.0;
        for v in &mut row[i..] {
            *v /= r[i * n + i];
        }
    }
    u
}

#[cfg(test)]
mod tests {
    use super::*;

    // each factor is upper and `h U^T U` the identity, past a leaf and at an odd size; an indefinite matrix says so
    #[test]
    fn cpu_factors_invert_their_hessians() -> Result<()> {
        let n = 2 * LEAF + 5;
        let m = Tensor::randn(0f32, 1f32, (2, n, n), &Device::Cpu)?;
        let eye = Tensor::eye(n, DType::F32, &Device::Cpu)?;
        let h = m
            .matmul(&m.transpose(1, 2)?)?
            .broadcast_add(&(&eye * n as f64)?)?;
        let (u, infos) = inverse_upper_factors(&h)?;
        assert_eq!(infos.to_vec1::<i32>()?, [0, 0]);
        for e in 0..2 {
            let u = u.get(e)?;
            let rows = u.to_vec2::<f32>()?;
            assert!(
                rows.iter()
                    .enumerate()
                    .all(|(r, row)| row[..r].iter().all(|v| *v == 0.0)),
                "factor {e} is not upper"
            );
            let id = h.get(e)?.matmul(&u.t()?.matmul(&u)?)?;
            let err = (id - &eye)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(err < 1e-4, "factor {e}: h U^T U is {err} from the identity");
        }
        let (_, infos) = inverse_upper_factors(&(eye * -1.0)?.unsqueeze(0)?)?;
        assert_eq!(infos.to_vec1::<i32>()?, [1]);
        let (start, block) = (32, 40);
        let inverses = upper_block_inverses(&u, start, block)?;
        for e in 0..2 {
            let diagonal = u.get(e)?.narrow(0, start, block)?.narrow(1, start, block)?;
            let id = diagonal.matmul(&inverses.get(e)?)?;
            let eye = Tensor::eye(block, DType::F32, &Device::Cpu)?;
            let err = (id - eye)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(err < 1e-5, "block {e} is {err} from inverted");
        }
        Ok(())
    }
}
