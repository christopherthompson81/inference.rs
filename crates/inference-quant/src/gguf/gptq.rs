//! GPTQ-style error feedback for GGUF types whose blocks stand alone: a matrix quantized a block of columns at a time
//! by the type's own quantizer (weighed by the Hessian's diagonal, as an imatrix would), each block's rounding error
//! carried onto the columns not yet quantized through the inverse Hessian's upper Cholesky factor `U` (`H^-1 = U^T U`):
//! the block's error `E` moves them by `-E U_bb^-1 U_b,rest`, the compensation that keeps the layer's output error
//! least in the Hessian's metric. The bytes stay the type's.

use inference_tensor::quantized::Quantizer;
use inference_tensor::{DType, Device, Result, Tensor, profile};
use rayon::prelude::*;

use super::kernel::GgufType;

// the importance a column no calibration token reached gets
const DEAD_IMPORTANCE: f32 = 1e-9;
pub(super) const QK_K: usize = 256;

/// Whether [`quantize`] feeds errors forward for `ty`: its blocks carry their own scales, or it is one of the row-scaled
/// types it encodes against a row scale fixed first.
pub fn supports(ty: GgufType) -> bool {
    super::iq_quantize::row_scaled(ty).is_some()
        || matches!(
            ty,
            GgufType::Q4_0
                | GgufType::Q4_1
                | GgufType::Q5_0
                | GgufType::Q5_1
                | GgufType::Q8_0
                | GgufType::Q2K
                | GgufType::Q3K
                | GgufType::Q4K
                | GgufType::Q5K
                | GgufType::Q6K
                | GgufType::Iq4Nl
                | GgufType::Iq4Xs
                | GgufType::Iq2K
                | GgufType::Iq3K
                | GgufType::Iq4K
                | GgufType::Iq5K
                | GgufType::Iq6K
                | GgufType::Iq2Xxs
                | GgufType::Iq2Xs
                | GgufType::Iq2S
                | GgufType::Iq3Xxs
                | GgufType::Iq3S
                | GgufType::Iq1S
                | GgufType::Iq1M
                | GgufType::Mxfp4
                | GgufType::Nvfp4
        )
}

/// A Hessian made ready for the feedback, shareable by matrices with the same input (a stack's experts): the
/// quantizer's importances (its diagonal), the columns no token reached, and `U` when feeding back.
pub struct Prepared {
    pub(super) importance: Vec<f32>,
    dead: Vec<usize>,
    pub(super) u: Option<Tensor>,
    // the factorizations' info words, read with the others of a pass in one go ([`ensure_factored`])
    infos: Vec<Tensor>,
    // GPTAQ's `C H^-1`, the least-squares map from the quantized model's inputs to their drift
    drift_map: Option<Tensor>,
}

impl Prepared {
    /// GPTAQ (Li et al., 2025): with `cross` (`cols x cols`, `(X_fp - X_q)^T X_q / n`, the quantized model's inputs
    /// `X_q` against the full-precision model's `X_fp`, and this Hessian over `X_q`), the matrix is fit to the
    /// full-precision model's output: `||W X_fp - Q X_q||` is least where GPTQ rounds `W + W C H^-1` in place of `W`.
    pub fn with_cross(mut self, cross: &[f32], device: &Device) -> Result<Self> {
        let Some(u) = &self.u else {
            return Ok(self);
        };
        let cols = self.importance.len();
        if cross.len() != cols * cols {
            inference_tensor::bail!("a cross moment of {} for rows of {cols}", cross.len());
        }
        let c = Tensor::from_slice(cross, (cols, cols), device)?;
        self.drift_map = Some(c.matmul(&u.t()?)?.matmul(u)?);
        Ok(self)
    }

    /// `C H^-1`, once [`Self::with_cross`] has given it one.
    pub(super) fn drift_map(&self) -> Result<&Tensor> {
        ensure_factored(&[self])?;
        self.drift_map
            .as_ref()
            .ok_or_else(|| inference_tensor::Error::msg("no cross moment to map the drift by"))
    }
}

/// `hessian` (`cols x cols`, the inputs' `X^T X / n`) damped by `damp` of its mean diagonal, a column no token reached
/// given an identity row, and factored on `device` when `feedback` (without it only the diagonal weighs the
/// quantizer, the baseline the feedback is measured against).
pub fn prepare(
    hessian: &[f32],
    cols: usize,
    feedback: bool,
    damp: f64,
    device: &Device,
) -> Result<Prepared> {
    Ok(prepare_all(&[hessian], cols, feedback, damp, device)?
        .pop()
        .expect("one prepared"))
}

/// [`prepare`] for each of `hessians`, the factors computed in one batched pass.
pub fn prepare_all(
    hessians: &[&[f32]],
    cols: usize,
    feedback: bool,
    damp: f64,
    device: &Device,
) -> Result<Vec<Prepared>> {
    if let Some(h) = hessians.iter().find(|h| h.len() != cols * cols) {
        inference_tensor::bail!("a Hessian of {} for rows of {cols}", h.len());
    }
    // each Hessian damped straight into its slot of the stack the factors read
    let mut stacked = vec![0f32; hessians.len() * cols * cols];
    let columns = stacked
        .par_chunks_mut(cols * cols)
        .zip(hessians.par_iter())
        .map(|(h, hessian)| {
            h.copy_from_slice(hessian);
            let diag: Vec<f32> = (0..cols).map(|i| h[i * cols + i]).collect();
            let dead: Vec<usize> = (0..cols).filter(|&i| diag[i] <= 0.0).collect();
            for &i in &dead {
                h[i * cols + i] = 1.0;
            }
            let damp = damp * diag.iter().map(|&d| f64::from(d)).sum::<f64>() / cols as f64;
            for i in 0..cols {
                h[i * cols + i] += damp as f32;
            }
            (diag, dead)
        })
        .collect::<Vec<_>>();
    let _span = profile::span("gptq.factor", Some(device));
    let factors = match feedback {
        true => {
            let stacked = Tensor::from_vec(stacked, (hessians.len(), cols, cols), device)?;
            Some(super::gptq_factor::inverse_upper_factors(&stacked)?)
        }
        false => None,
    };
    columns
        .into_iter()
        .enumerate()
        .map(|(e, (diag, dead))| {
            let (u, infos) = match &factors {
                Some((u, infos)) => (Some(u.get(e)?), vec![infos.narrow(0, e, 1)?]),
                None => (None, Vec::new()),
            };
            Ok(Prepared {
                importance: diag
                    .iter()
                    .map(|&d| if d > 0.0 { d } else { DEAD_IMPORTANCE })
                    .collect(),
                dead,
                u,
                infos,
                drift_map: None,
            })
        })
        .collect()
}

// every factorization of `prepared` succeeded: their info words read back together, once
fn ensure_factored(prepared: &[&Prepared]) -> Result<()> {
    let infos = prepared
        .iter()
        .flat_map(|p| p.infos.iter())
        .collect::<Vec<_>>();
    if infos.is_empty() {
        return Ok(());
    }
    let words = Tensor::cat(&infos, 0)?
        .to_device(&Device::Cpu)?
        .to_vec1::<i32>()?;
    if words.iter().any(|&w| w != 0) {
        inference_tensor::bail!("a damped Hessian is not positive definite");
    }
    Ok(())
}

// `rest` (block `b`'s columns of `block` and those after it) past the block, moved by its error as `carry_in_place`
// moves it: `u` is one group's
fn carry(rest: &Tensor, error: &Tensor, u: &Tensor, b: usize, block: usize) -> Result<Tensor> {
    let width = rest.dim(1)? - block;
    let after = u
        .squeeze(0)?
        .narrow(0, b * block, block)?
        .narrow(1, (b + 1) * block, width)?;
    let ubb_inv = super::gptq_factor::upper_block_inverses(u, b * block, block)?.squeeze(0)?;
    rest.narrow(1, block, width)? - error.matmul(&ubb_inv.matmul(&after)?)?
}

/// A stack's experts (`values`: `prepared.len()` equal runs of rows of `cols`, each with its own prepared Hessian) as
/// `ty`, all in one pass on CUDA; None where that pass does not cover `ty`, `quantizer` or `device`.
pub fn quantize_experts(
    ty: GgufType,
    cols: usize,
    values: &Tensor,
    prepared: &[&Prepared],
    quantizer: Quantizer,
    device: &Device,
) -> Result<Option<Vec<u8>>> {
    if !device.is_cuda() {
        return Ok(None);
    }
    ensure_factored(prepared)?;
    if prepared
        .iter()
        .any(|p| p.importance.len() != cols || p.u.is_some() != prepared[0].u.is_some())
    {
        inference_tensor::bail!("{ty:?}: experts' Hessians differ in width or feedback");
    }
    let dead = prepared
        .iter()
        .map(|p| p.dead.as_slice())
        .collect::<Vec<_>>();
    let values = values.to_device(device)?.to_dtype(DType::F32)?;
    let rest = zero_dead(&target(&values, prepared)?, &dead, cols)?;
    encode_on_gpu(ty, cols, &rest, prepared, quantizer)
}

// `gptq_cuda::encode` where `rest` is on CUDA
fn encode_on_gpu(
    ty: GgufType,
    cols: usize,
    rest: &Tensor,
    prepared: &[&Prepared],
    quantizer: Quantizer,
) -> Result<Option<Vec<u8>>> {
    #[cfg(feature = "cuda")]
    if let Device::Cuda(dev) = rest.device() {
        return super::gptq_cuda::encode(ty, cols, rest, prepared, quantizer, dev);
    }
    let _ = (ty, cols, rest, prepared, quantizer);
    Ok(None)
}

// the weights a pass rounds: `values` (`prepared.len()` equal groups of rows), each group with a drift map moved by it.
// A column dead in the quantized model still counts here, its full-precision input being part of the drift
fn target(values: &Tensor, prepared: &[&Prepared]) -> Result<Tensor> {
    if prepared.iter().all(|p| p.drift_map.is_none()) {
        return Ok(values.clone());
    }
    let per = values.dim(0)? / prepared.len();
    let moved = prepared
        .iter()
        .enumerate()
        .map(|(g, p)| {
            let w = values.narrow(0, g * per, per)?;
            match &p.drift_map {
                Some(map) => &w + w.matmul(map)?,
                None => Ok(w),
            }
        })
        .collect::<Result<Vec<_>>>()?;
    Tensor::cat(&moved, 0)
}

// `x` (rows of `cols`, in `dead.len()` equal groups) with each group's dead columns zeroed, on its device: a column
// no token reached does nothing, so its weights go
fn zero_dead(x: &Tensor, dead: &[&[usize]], cols: usize) -> Result<Tensor> {
    if dead.iter().all(|d| d.is_empty()) {
        return x.contiguous();
    }
    let groups = dead.len();
    let mut mask = vec![1f32; groups * cols];
    for (g, d) in dead.iter().enumerate() {
        for &i in d.iter() {
            mask[g * cols + i] = 0.0;
        }
    }
    let rows = x.dim(0)?;
    let mask = Tensor::from_vec(mask, (groups, 1, cols), x.device())?;
    // + 0 turns the -0 of a negative weight times 0 into the 0 the host wrote
    (x.reshape((groups, rows / groups, cols))?
        .broadcast_mul(&mask)?
        + 0.0)?
        .reshape((rows, cols))
}

// the matrix a GPTQ pass encodes a block at a time: its columns moved by each block's error in place on CUDA, or
// narrowed past each block (elsewhere, and where nothing is fed back)
pub(super) enum Columns {
    #[cfg(feature = "cuda")]
    InPlace(Tensor),
    Narrowing(Tensor),
}

impl Columns {
    pub(super) fn new(rest: &Tensor, feedback: bool) -> Result<Self> {
        #[cfg(feature = "cuda")]
        if feedback && rest.device().is_cuda() {
            // its own buffer: the carry writes into it, and `rest` may be the caller's
            return Ok(Self::InPlace(rest.contiguous()?.copy()?));
        }
        let _ = feedback;
        Ok(Self::Narrowing(rest.clone()))
    }

    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    pub(super) fn block(&self, b: usize, block: usize) -> Result<Tensor> {
        match self {
            #[cfg(feature = "cuda")]
            Self::InPlace(w) => w.narrow(1, b * block, block)?.contiguous(),
            Self::Narrowing(rest) => rest.narrow(1, 0, block)?.contiguous(),
        }
    }

    // past block `b`: its `error` carried onto the columns after it through `u`
    pub(super) fn advance(
        &mut self,
        b: usize,
        block: usize,
        error: Option<&Tensor>,
        u: Option<&Tensor>,
    ) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Self::InPlace(w) => {
                if let (Some(error), Some(u)) = (error, u) {
                    super::gptq_cuda::carry_in_place(w, error, u, b, block)?;
                }
            }
            Self::Narrowing(rest) => {
                *rest = match (error, u) {
                    (Some(error), Some(u)) => carry(rest, error, u, b, block)?,
                    _ => rest.narrow(1, block, rest.dim(1)? - block)?,
                };
            }
        }
        Ok(())
    }
}

/// `values` (rows of `cols`) as `ty` with the `prepared` Hessian, on `device`. A row-scaled type
/// (`iq_quantize::row_scaled`) takes its row scale from a first pass over the row and encodes a super-block at a time
/// against it, the scale refit to the row at the end.
#[allow(clippy::too_many_arguments)]
pub fn quantize(
    ty: GgufType,
    cols: usize,
    values: &Tensor,
    prepared: &Prepared,
    quantizer: Quantizer,
    device: &Device,
    encode: impl Fn(GgufType, usize, &[f32], Option<&[f32]>, Quantizer) -> Result<Vec<u8>>,
    decode: impl Fn(GgufType, usize, &[u8]) -> Result<Vec<f32>>,
) -> Result<Vec<u8>> {
    quantize_on(
        ty, cols, values, prepared, quantizer, device, encode, decode, true,
    )
}

// `quantize`, its blocks encoded on the GPU (when `gpu_encode` and the type has kernels) or the CPU
#[allow(clippy::too_many_arguments)]
fn quantize_on(
    ty: GgufType,
    cols: usize,
    values: &Tensor,
    prepared: &Prepared,
    quantizer: Quantizer,
    device: &Device,
    encode: impl Fn(GgufType, usize, &[f32], Option<&[f32]>, Quantizer) -> Result<Vec<u8>>,
    decode: impl Fn(GgufType, usize, &[u8]) -> Result<Vec<f32>>,
    gpu_encode: bool,
) -> Result<Vec<u8>> {
    ensure_factored(&[prepared])?;
    let rows = values.dim(0)?;
    let row_scaled = super::iq_quantize::row_scaled(ty);
    let block = if row_scaled.is_some() {
        QK_K
    } else {
        ty.block_size()
    };
    if !cols.is_multiple_of(block) || prepared.importance.len() != cols {
        inference_tensor::bail!(
            "{ty:?}: a Hessian of {} columns for rows of {cols}",
            prepared.importance.len()
        );
    }
    let importance = &prepared.importance;
    let blocks = cols / block;
    let values = values.to_device(device)?.to_dtype(DType::F32)?;
    let rest = zero_dead(&target(&values, &[prepared])?, &[&prepared.dead], cols)?;
    if gpu_encode && let Some(out) = encode_on_gpu(ty, cols, &rest, &[prepared], quantizer)? {
        return Ok(out);
    }
    let u = prepared.u.as_ref().map(|u| u.unsqueeze(0)).transpose()?;
    let mut columns = Columns::new(&rest, u.is_some())?;
    if let Some((header, super_bytes)) = row_scaled {
        let row_bytes = header + blocks * super_bytes;
        let mut out = vec![0u8; rows * row_bytes];
        let w = rest.flatten_all()?.to_vec1::<f32>()?;
        let scales: Vec<f32> = w
            .par_chunks(cols)
            .map(|row| super::iq_quantize::row_scale(ty, row, Some(importance)))
            .collect();
        let mut sums = vec![(0f32, 0f32); rows];
        for b in 0..blocks {
            let current = columns.block(b, block)?;
            let wb = current.flatten_all()?.to_vec1::<f32>()?;
            let mut decoded = vec![0f32; rows * block];
            out.par_chunks_mut(row_bytes)
                .zip(wb.par_chunks(block))
                .zip(decoded.par_chunks_mut(block))
                .zip(sums.par_iter_mut())
                .zip(scales.par_iter())
                .for_each(|((((o, xbl), deq), s), &d)| {
                    let sb = &mut o[header + b * super_bytes..][..super_bytes];
                    let imp = &importance[b * block..(b + 1) * block];
                    super::iq_quantize::row_scaled_super_block(ty, xbl, Some(imp), d, sb, s, deq);
                    for v in deq.iter_mut() {
                        *v *= d;
                    }
                });
            if b + 1 < blocks {
                let error = u
                    .as_ref()
                    .map(|_| &current - Tensor::from_slice(&decoded, (rows, block), device)?)
                    .transpose()?;
                columns.advance(b, block, error.as_ref(), u.as_ref())?;
            }
        }
        out.par_chunks_mut(row_bytes)
            .zip(sums.par_iter())
            .zip(scales.par_iter())
            .for_each(|((o, &s), &d)| {
                super::iq_quantize::row_scaled_header(ty, d, s, &mut o[..header])
            });
        return Ok(out);
    }
    let first = columns.block(0, block)?;
    let first = first.flatten_all()?.to_vec1::<f32>()?;
    let row_block_bytes = encode(
        ty,
        block,
        &first[..block],
        Some(&importance[..block]),
        quantizer,
    )?
    .len();
    let mut out = vec![0u8; rows * blocks * row_block_bytes];
    for b in 0..blocks {
        let current = columns.block(b, block)?;
        let wb = current.flatten_all()?.to_vec1::<f32>()?;
        let bytes = encode(
            ty,
            block,
            &wb,
            Some(&importance[b * block..(b + 1) * block]),
            quantizer,
        )?;
        for r in 0..rows {
            out[(r * blocks + b) * row_block_bytes..][..row_block_bytes]
                .copy_from_slice(&bytes[r * row_block_bytes..][..row_block_bytes]);
        }
        if b + 1 == blocks {
            break;
        }
        let error = match &u {
            Some(_) => {
                let q = decode(ty, block, &bytes)?;
                Some((&current - Tensor::from_slice(&q, (rows, block), device)?)?)
            }
            None => None,
        };
        columns.advance(b, block, error.as_ref(), u.as_ref())?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::requantize::{dequantize_any, quantize_slice};
    use super::*;

    pub(super) const ENCODED_TYPES: [GgufType; 32] = [
        GgufType::Q4_0,
        GgufType::Q4_1,
        GgufType::Q5_0,
        GgufType::Q5_1,
        GgufType::Q8_0,
        GgufType::Q2K,
        GgufType::Q3K,
        GgufType::Q4K,
        GgufType::Q5K,
        GgufType::Q6K,
        GgufType::Iq4Nl,
        GgufType::Iq4Xs,
        GgufType::Iq4Ks,
        GgufType::Iq4Kss,
        GgufType::Iq2K,
        GgufType::Iq2Ks,
        GgufType::Iq2Kl,
        GgufType::Iq3K,
        GgufType::Iq3Ks,
        GgufType::Iq4K,
        GgufType::Iq5K,
        GgufType::Iq5Ks,
        GgufType::Iq6K,
        GgufType::Iq2Xxs,
        GgufType::Iq2Xs,
        GgufType::Iq2S,
        GgufType::Iq3Xxs,
        GgufType::Iq3S,
        GgufType::Iq1S,
        GgufType::Iq1M,
        GgufType::Mxfp4,
        GgufType::Nvfp4,
    ];

    // `rows` random rows of `cols` with outliers, and the Hessian of inputs that share a component, one column dead
    pub(super) fn random_layer(
        rows: usize,
        cols: usize,
        samples: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut state = 7u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        let values = (0..rows * cols)
            .map(|i| next() * if i % 37 == 0 { 0.5 } else { 0.05 })
            .collect();
        let mut x = Vec::with_capacity(samples * cols);
        for _ in 0..samples {
            let shared = next();
            x.extend((0..cols).map(|c| if c == 3 { 0.0 } else { next() + 2.0 * shared }));
        }
        let x = Tensor::from_vec(x, (samples, cols), &Device::Cpu)?;
        let h = (x.t()?.matmul(&x)? / samples as f64)?;
        Ok((values, h.flatten_all()?.to_vec1::<f32>()?))
    }

    // one ulp of the Hessian moves Q5_K's ratio on this layer between 0.72 and 0.81; on other layers it is under 0.55
    const FEEDBACK_RATIO: f32 = 0.9;

    // on the host, every type's feedback leaves less output error (`tr(E H E^T)`) than its Hessian's diagonal alone
    #[test]
    fn feedback_lowers_every_types_output_error_on_the_host() -> Result<()> {
        let (rows, cols) = (32, 1024);
        let (values, h) = random_layer(rows, cols, 1280)?;
        let device = Device::Cpu;
        let values = Tensor::from_vec(values, (rows, cols), &device)?;
        let error = |ty, feedback| -> Result<f32> {
            let prepared = prepare(&h, cols, feedback, 0.01, &device)?;
            let bytes = quantize(
                ty,
                cols,
                &values,
                &prepared,
                Quantizer::IkLlama,
                &device,
                quantize_slice,
                dequantize_any,
            )?;
            let decoded =
                Tensor::from_vec(dequantize_any(ty, cols, &bytes)?, (rows, cols), &device)?;
            let e = (decoded - &values)?;
            let h = Tensor::from_slice(&h, (cols, cols), &device)?;
            (e.matmul(&h)? * &e)?.sum_all()?.to_scalar::<f32>()
        };
        for ty in ENCODED_TYPES {
            assert!(supports(ty), "{ty:?}");
            let (fed, weighed) = (error(ty, true)?, error(ty, false)?);
            assert!(
                fed < FEEDBACK_RATIO * weighed,
                "{ty:?}: {fed} with feedback, {weighed} without"
            );
        }
        Ok(())
    }

    // a drift's size beside its input, and the inputs a statistic is collected over and an error is measured over
    const DRIFT: f64 = 0.1;
    const CALIBRATION: usize = 16_384;
    const HELD_OUT: usize = 2048;

    // on inputs the statistics never saw, `||W X_fp - Q X_q||^2 / ||W X_fp||^2` with GPTQ, with GPTAQ, and with GPTAQ
    // given a zero cross moment, where `linear` of the drift's energy is a linear map of the input and the rest noise
    fn held_out_errors(linear: f64, device: &Device) -> Result<[f32; 3]> {
        let (ty, rows, cols) = (GgufType::Iq4Ks, 32, 512);
        // splitmix64: a power-of-two LCG's rows a power of two apart correlate, which the map would learn from noise
        let mut state = 23u64;
        let mut random = |rows: usize, cols: usize| {
            let values = (0..rows * cols).map(|_| {
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let z = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                ((z ^ (z >> 31)) >> 40) as f32 / (1u32 << 24) as f32 - 0.5
            });
            Tensor::from_vec(values.collect::<Vec<f32>>(), (rows, cols), &Device::Cpu)?
                .to_device(device)
        };
        let w = random(rows, cols)?;
        // correlated inputs: a random mix over a flat floor
        let mix = random(cols, cols)?;
        let map = random(cols, cols)?;
        let norm = |x: &Tensor| -> Result<f64> {
            Ok(f64::from(x.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?))
        };
        let mut draw = |samples: usize| -> Result<(Tensor, Tensor)> {
            let x_q = ((random(samples, cols)?.matmul(&mix)? * 0.1)? + random(samples, cols)?)?;
            let size = DRIFT * norm(&x_q)?;
            let predictable = x_q.matmul(&map)?;
            let noise = random(samples, cols)?;
            let drift = ((&predictable * (size * linear.sqrt() / norm(&predictable)?))?
                + (&noise * (size * (1.0 - linear).sqrt() / norm(&noise)?))?)?;
            Ok(((&x_q + drift)?, x_q))
        };
        let (x_fp, x_q) = draw(CALIBRATION)?;
        let moment = |a: &Tensor| -> Result<Vec<f32>> {
            (a.t()?.matmul(&x_q)? / CALIBRATION as f64)?
                .flatten_all()?
                .to_vec1::<f32>()
        };
        let (h, cross) = (moment(&x_q)?, moment(&(&x_fp - &x_q)?)?);
        let (x_fp, x_q) = draw(HELD_OUT)?;
        let output = w.matmul(&x_fp.t()?)?;
        let error = |cross: Option<&[f32]>| -> Result<f32> {
            let mut prepared = prepare(&h, cols, true, 0.1, device)?;
            if let Some(cross) = cross {
                prepared = prepared.with_cross(cross, device)?;
            }
            let bytes = quantize(
                ty,
                cols,
                &w,
                &prepared,
                Quantizer::IkLlama,
                device,
                quantize_slice,
                dequantize_any,
            )?;
            let q = Tensor::from_vec(dequantize_any(ty, cols, &bytes)?, (rows, cols), device)?;
            Ok((norm(&(&output - q.matmul(&x_q.t()?)?)?)? / norm(&output)?).powi(2) as f32)
        };
        Ok([
            error(None)?,
            error(Some(&cross))?,
            error(Some(&vec![0.0; cols * cols]))?,
        ])
    }

    // a cross moment undoes the drift's linear part on inputs it was not fit to (a correction that leaves out a block,
    // or its own block's columns, stays above the bound), and costs next to nothing where the drift is all noise
    pub(super) fn check_held_out_errors(device: &Device) -> Result<()> {
        let [gptq, gptaq, zero] = held_out_errors(0.8, device)?;
        assert!(gptaq < 0.6 * gptq, "GPTAQ {gptaq} against GPTQ {gptq}");
        assert_eq!(zero, gptq, "a zero cross moment is plain GPTQ");
        let [gptq, gptaq, _] = held_out_errors(0.0, device)?;
        assert!(
            gptaq < 1.05 * gptq,
            "GPTAQ {gptaq} against GPTQ {gptq} on noise"
        );
        Ok(())
    }

    #[test]
    fn a_cross_moment_lowers_held_out_error_on_the_host() -> Result<()> {
        check_held_out_errors(&Device::Cpu)
    }
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_tests {
    use super::super::requantize::{dequantize_any, quantize_slice};
    use super::*;

    // rows a rounding tie may move between a batched and a lone pass, at most one in this many
    const BATCHED_TIE_ROWS: usize = 10;
    const BATCHED_ERROR_TOLERANCE: f64 = 1e-4;

    // rows the encoders' searches treat apart, over the first of `values`: all zeros, one large value among zeros and
    // among the row's own, one constant, and a super-block of zeros
    fn awkward_rows(values: &mut [f32], cols: usize) {
        const LARGE: f32 = 40.0;
        let mut rows = values.chunks_exact_mut(cols);
        let mut row = || rows.next().expect("a row for each case");
        row().fill(0.0);
        let one = row();
        one.fill(0.0);
        one[cols / 2 + 7] = -LARGE;
        row()[QK_K + 9] = LARGE;
        row().fill(0.0125);
        row().fill(-0.75);
        row()[..QK_K].fill(0.0);
    }

    // the GPU's encoders write the CPU's bytes for each type (random rows with outliers and awkward ones, a dead
    // column, a random positive definite Hessian, two super-blocks and five so the feedback runs)
    fn gpu_and_cpu_encodings_agree() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let rows = 24;
        let mut wrong = Vec::new();
        for cols in [2 * QK_K, 5 * QK_K] {
            let (mut values, h) = tests::random_layer(rows, cols, 96)?;
            awkward_rows(&mut values, cols);
            let prepared = prepare(&h, cols, true, 0.1, &device)?;
            let values = Tensor::from_slice(&values, (rows, cols), &device)?;
            for ty in tests::ENCODED_TYPES {
                let run = |gpu| {
                    quantize_on(
                        ty,
                        cols,
                        &values,
                        &prepared,
                        Quantizer::IkLlama,
                        &device,
                        quantize_slice,
                        dequantize_any,
                        gpu,
                    )
                };
                let (gpu, cpu) = (run(true)?, run(false)?);
                let row_bytes = cpu.len() / rows;
                let differing = gpu
                    .chunks(row_bytes)
                    .zip(cpu.chunks(row_bytes))
                    .enumerate()
                    .filter(|(_, (a, b))| a != b)
                    .map(|(r, _)| r)
                    .collect::<Vec<_>>();
                assert_eq!(gpu.len(), cpu.len(), "{ty:?}");
                if !differing.is_empty() {
                    wrong.push(format!("{ty:?} of {cols} columns: rows {differing:?}"));
                }
            }
        }
        assert!(wrong.is_empty(), "the CPU's bytes differ: {wrong:#?}");
        Ok(())
    }

    // a stack's experts in one batched pass write what each written alone does (three experts, each its own random
    // Hessian, one with a dead column, so the batched carry runs), but for the odd row at a rounding tie: cuBLAS
    // picks its kernels by batch size, while an expert reading another's rows or factor would change most rows
    fn experts_batched_match_alone() -> Result<()> {
        experts_match_alone(false)
    }

    // the same with GPTAQ's cross moments for two of the three experts
    fn experts_batched_match_alone_with_cross_moments() -> Result<()> {
        experts_match_alone(true)
    }

    fn experts_match_alone(with_cross: bool) -> Result<()> {
        let device = Device::new_cuda(0)?;
        let (experts, rows, cols, samples) = (3, 16, 512, 96);
        let mut state = 11u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        let values: Vec<f32> = (0..experts * rows * cols)
            .map(|i| next() * if i % 37 == 0 { 0.5 } else { 0.05 })
            .collect();
        let mut prepared = Vec::new();
        for e in 0..experts {
            let x: Vec<f32> = (0..samples * cols)
                .map(|i| if e == 1 && i % cols == 5 { 0.0 } else { next() })
                .collect();
            let x = Tensor::from_slice(&x, (samples, cols), &Device::Cpu)?;
            let h = (x.t()?.matmul(&x)? / samples as f64)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let mut one = prepare(&h, cols, true, 0.1, &device)?;
            if with_cross && e != 1 {
                let drift = (0..cols * cols).map(|_| 0.05 * next()).collect::<Vec<_>>();
                let cross = Tensor::from_vec(drift, (cols, cols), &Device::Cpu)?
                    .matmul(&Tensor::from_slice(&h, (cols, cols), &Device::Cpu)?)?;
                one = one.with_cross(&cross.flatten_all()?.to_vec1::<f32>()?, &device)?;
            }
            prepared.push(one);
        }
        let refs = prepared.iter().collect::<Vec<_>>();
        let values = Tensor::from_slice(&values, (experts * rows, cols), &device)?;
        let unused_encode =
            |_: GgufType, _: usize, _: &[f32], _: Option<&[f32]>, _: Quantizer| Ok(Vec::new());
        let unused_decode = |_: GgufType, _: usize, _: &[u8]| Ok(Vec::new());
        for ty in [
            GgufType::Iq4Ks,
            GgufType::Iq4Kss,
            GgufType::Iq3Ks,
            GgufType::Iq2Ks,
            GgufType::Iq2Kl,
            GgufType::Iq5Ks,
            GgufType::Q4K,
            GgufType::Q5K,
            GgufType::Q6K,
            GgufType::Q8_0,
            GgufType::Iq4Nl,
        ] {
            let batched = quantize_experts(ty, cols, &values, &refs, Quantizer::IkLlama, &device)?
                .expect("a GPU pass");
            let mut alone = Vec::new();
            for (e, p) in prepared.iter().enumerate() {
                alone.extend(quantize(
                    ty,
                    cols,
                    &values.narrow(0, e * rows, rows)?,
                    p,
                    Quantizer::IkLlama,
                    &device,
                    unused_encode,
                    unused_decode,
                )?);
            }
            assert_eq!(batched.len(), alone.len(), "{ty:?}");
            let row_bytes = batched.len() / (experts * rows);
            let differing = batched
                .chunks(row_bytes)
                .zip(alone.chunks(row_bytes))
                .filter(|(a, b)| a != b)
                .count();
            assert!(
                differing * BATCHED_TIE_ROWS <= experts * rows,
                "{ty:?}: {differing} of {} rows differ",
                experts * rows
            );
            // a block type's tie moves bytes, not how well the rows reconstruct
            if let Some(dtype) = ty.candle() {
                let original = values.flatten_all()?.to_vec1::<f32>()?;
                let error = |bytes: &[u8]| -> Result<f64> {
                    use inference_tensor::quantized::{QStorage, QTensor};
                    let storage = QStorage::from_data(
                        std::borrow::Cow::Borrowed(bytes),
                        &Device::Cpu,
                        dtype,
                    )?;
                    let decoded = QTensor::new(storage, (experts * rows, cols))?
                        .dequantize(&Device::Cpu)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    Ok(decoded
                        .iter()
                        .zip(&original)
                        .map(|(q, v)| f64::from(q - v).powi(2))
                        .sum())
                };
                let (batched, alone) = (error(&batched)?, error(&alone)?);
                assert!(
                    (batched - alone).abs() <= BATCHED_ERROR_TOLERANCE * alone,
                    "{ty:?}: squared error {batched} batched, {alone} alone"
                );
            }
        }
        Ok(())
    }

    fn a_cross_moment_lowers_held_out_error_on_the_gpu() -> Result<()> {
        tests::check_held_out_errors(&Device::new_cuda(0)?)
    }

    inference_tensor::gpu_cases!(
        cuda_cases,
        [
            gpu_and_cpu_encodings_agree,
            experts_batched_match_alone,
            experts_batched_match_alone_with_cross_moments,
            a_cross_moment_lowers_held_out_error_on_the_gpu
        ]
    );
}
