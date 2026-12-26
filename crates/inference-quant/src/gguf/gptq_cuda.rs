//! GPTQ's passes on CUDA: a matrix, or a stack's experts each with its own Hessian, encoded and its errors carried on
//! without leaving the device.

use inference_tensor::quantized::Quantizer;
use inference_tensor::{CudaDevice, Device, Result, Tensor, profile};
use rayon::prelude::*;

use super::gptq::{Columns, Prepared, QK_K};
use super::iq_quantize;
use super::kernel::GgufType;
use super::quantize_cuda;

// whether the kernels write the CPU's bytes for `ty` under `quantizer`: ik_llama.cpp's rounding, or a type both round
// alike
fn blocks_covered(ty: GgufType, quantizer: Quantizer) -> bool {
    quantize_cuda::blocks_supported(ty)
        && (quantizer == Quantizer::IkLlama
            || matches!(ty, GgufType::Q8_0 | GgufType::Mxfp4 | GgufType::Nvfp4))
}

/// `rest` (rows of `cols` on `dev`, dead columns zeroed), `prepared.len()` equal runs of rows each with its own
/// Hessian, as `ty` in one pass; None where the kernels do not cover `ty` or `quantizer`.
pub(super) fn encode(
    ty: GgufType,
    cols: usize,
    rest: &Tensor,
    prepared: &[&Prepared],
    quantizer: Quantizer,
    dev: &CudaDevice,
) -> Result<Option<Vec<u8>>> {
    if iq_quantize::row_scaled(ty).is_some() && quantize_cuda::fixed_supported(ty) {
        return row_scaled(ty, cols, rest, prepared, dev).map(Some);
    }
    if blocks_covered(ty, quantizer) {
        return blocks(ty, cols, rest, prepared, dev).map(Some);
    }
    Ok(None)
}

// the groups' matrices as one `[groups, cols, cols]`
fn stacked(matrices: &[&Tensor]) -> Result<Tensor> {
    match matrices {
        [one] => one.unsqueeze(0),
        many => Tensor::stack(many, 0),
    }
}

// every group's `U`, and where any has GPTAQ's `P`, every group's (zeros for one without)
fn feedback(prepared: &[&Prepared]) -> Result<(Option<Tensor>, Option<Tensor>)> {
    let u = prepared.iter().filter_map(|p| p.u.as_ref());
    let u = u.collect::<Vec<_>>();
    if u.is_empty() {
        return Ok((None, None));
    }
    let p = match prepared.iter().any(|p| p.p.is_some()) {
        true => {
            let none = u[0].zeros_like()?;
            let p = prepared.iter().map(|p| p.p.as_ref().unwrap_or(&none));
            Some(stacked(&p.collect::<Vec<_>>())?)
        }
        false => None,
    };
    Ok((Some(stacked(&u)?), p))
}

// the block loop on the GPU over `rest`, `prepared.len()` equal groups of its rows each with its own Hessian: each
// block encoded for every group at once, its error carried on through each group's `U`
fn blocks(
    ty: GgufType,
    cols: usize,
    rest: &Tensor,
    prepared: &[&Prepared],
    dev: &CudaDevice,
) -> Result<Vec<u8>> {
    let rows = rest.dim(0)?;
    let per = rows / prepared.len();
    let block = ty.block_size();
    let count = cols / block;
    let (u, p) = feedback(prepared)?;
    let mut columns = Columns::new(rest, u.is_some())?;
    let mut encoded = Vec::with_capacity(count);
    for b in 0..count {
        let current = columns.block(b, block)?;
        let importance: Vec<f32> = prepared
            .iter()
            .flat_map(|p| p.importance[b * block..(b + 1) * block].iter().copied())
            .collect();
        let span = profile::span("gptq.encode", Some(current.device()));
        let (bytes, decoded) =
            quantize_cuda::encode_blocks_on(dev, ty, &current, Some(&importance), per)?;
        drop(span);
        encoded.push(bytes);
        if b + 1 == count {
            break;
        }
        let _span = profile::span("gptq.carry_blocks", Some(current.device()));
        let error = u.as_ref().map(|_| &current - decoded).transpose()?;
        let residual = p.as_ref().map(|p| (p, &current));
        columns.advance(b, block, error.as_ref(), u.as_ref(), residual)?;
    }
    Tensor::cat(&encoded, 1)?.flatten_all()?.to_vec1::<u8>()
}

// the row-scaled loop on the GPU over `rest` (dead columns zeroed), `prepared.len()` equal groups of its rows each
// with its own Hessian: the row scales, each super-block's encoding against them, its error carried on through each
// group's `U`, and the scales refit
fn row_scaled(
    ty: GgufType,
    cols: usize,
    rest: &Tensor,
    prepared: &[&Prepared],
    dev: &CudaDevice,
) -> Result<Vec<u8>> {
    let Some((header, super_bytes)) = iq_quantize::row_scaled(ty) else {
        inference_tensor::bail!("{ty:?} is not row-scaled");
    };
    let rows = rest.dim(0)?;
    let per = rows / prepared.len();
    let blocks = cols / QK_K;
    let row_bytes = header + blocks * super_bytes;
    let importance: Vec<f32> = prepared
        .iter()
        .flat_map(|p| p.importance.iter().copied())
        .collect();
    let span = profile::span("gptq.row_scales", Some(&rest.device().clone()));
    let row_d = quantize_cuda::row_scales(dev, ty, rest, &importance, per)?;
    drop(span);
    let mut sums = dev.alloc_zeros::<f32>(2 * rows)?;
    let (u, p) = feedback(prepared)?;
    let mut columns = Columns::new(rest, u.is_some())?;
    let mut encoded = Vec::with_capacity(blocks);
    for b in 0..blocks {
        let current = columns.block(b, QK_K)?;
        let imp: Vec<f32> = prepared
            .iter()
            .flat_map(|p| p.importance[b * QK_K..(b + 1) * QK_K].iter().copied())
            .collect();
        let span = profile::span("gptq.encode", Some(current.device()));
        let (bytes, levels) =
            quantize_cuda::super_block_fixed(dev, ty, &current, &imp, per, &row_d, &mut sums)?;
        drop(span);
        encoded.push(bytes);
        if b + 1 == blocks {
            break;
        }
        let _span = profile::span("gptq.carry", Some(current.device()));
        let error = u
            .as_ref()
            .map(|_| &current - levels.broadcast_mul(&row_d.unsqueeze(1)?)?)
            .transpose()?;
        let residual = p.as_ref().map(|p| (p, &current));
        columns.advance(b, QK_K, error.as_ref(), u.as_ref(), residual)?;
    }
    // the super-blocks come back once, each row's after a header-wide gap the row's scale fills
    let body = Tensor::cat(&encoded, 1)?.flatten_all()?.to_vec1::<u8>()?;
    let mut out = vec![0u8; rows * row_bytes];
    out.par_chunks_exact_mut(row_bytes)
        .zip(body.par_chunks_exact(blocks * super_bytes))
        .for_each(|(o, b)| o[header..].copy_from_slice(b));
    let d = row_d.to_vec1::<f32>()?;
    let s = dev.clone_dtoh(&sums)?;
    out.par_chunks_exact_mut(row_bytes)
        .enumerate()
        .for_each(|(r, o)| {
            iq_quantize::row_scaled_header(ty, d[r], (s[2 * r], s[2 * r + 1]), &mut o[..header]);
        });
    Ok(out)
}

/// `w`'s columns after block `b` (of `block`) moved in place by the block's `error` through `u`, `w[:, after] -= E
/// U_bb^-1 U_b,after`, and with GPTAQ's `residual` (`P` and the block's values before quantization) by `+ W_b P_b,after`:
/// `u` and `P` are `[groups, cols, cols]`, each for its equal run of `w`'s rows.
pub(super) fn carry_in_place(
    w: &Tensor,
    error: &Tensor,
    u: &Tensor,
    residual: Option<(&Tensor, &Tensor)>,
    b: usize,
    block: usize,
) -> Result<()> {
    let start = (b + 1) * block;
    let width = w.dim(1)? - start;
    let after = |m: &Tensor| {
        m.narrow(1, b * block, block)?
            .narrow(2, start, width)?
            .contiguous()
    };
    let ubb_inv = crate::exl3::linalg::upper_block_inverses(u, b * block, block)?;
    add_product(w, start, -1.0, error, &ubb_inv.matmul(&after(u)?)?)?;
    match residual {
        Some((p, current)) => add_product(w, start, 1.0, current, &after(p)?),
        None => Ok(()),
    }
}

// `w[:, start..] += alpha x m` in place: one GEMM (beta 1) writing into `w` itself, a group of rows each against its
// own `m` (`[groups, block, width]`) as one strided batch
fn add_product(w: &Tensor, start: usize, alpha: f32, x: &Tensor, m: &Tensor) -> Result<()> {
    use inference_tensor::Storage;
    use inference_tensor::cuda_backend::cudarc::cublas::{result, sys};
    let (rows, cols) = w.dims2()?;
    let (groups, block, width) = m.dims3()?;
    let per = rows / groups;
    let m = m.contiguous()?;
    let x = x.contiguous()?;
    let Device::Cuda(dev) = w.device() else {
        inference_tensor::bail!("the carry runs on CUDA");
    };
    let (w_s, w_l) = w.storage_and_layout();
    let (x_s, x_l) = x.storage_and_layout();
    let (m_s, m_l) = m.storage_and_layout();
    let (Storage::Cuda(w_c), Storage::Cuda(x_c), Storage::Cuda(m_c)) = (&*w_s, &*x_s, &*m_s) else {
        inference_tensor::bail!("the carry's tensors live on CUDA");
    };
    if !w_l.is_contiguous() {
        inference_tensor::bail!("the carry writes into a contiguous matrix");
    }
    let (w_ptr, _w) =
        crate::utils::slice_ptr(w_c.as_cuda_slice::<f32>()?, w_l.start_offset() + start);
    let (x_ptr, _x) = crate::utils::slice_ptr(x_c.as_cuda_slice::<f32>()?, x_l.start_offset());
    let (m_ptr, _m) = crate::utils::slice_ptr(m_c.as_cuda_slice::<f32>()?, m_l.start_offset());
    let beta = 1.0f32;
    let as_int = |v: usize| i32::try_from(v).map_err(inference_tensor::Error::wrap);
    let as_long = |v: usize| i64::try_from(v).map_err(inference_tensor::Error::wrap);
    // column-major: w's rows are columns, so C^T (width x per) += alpha M^T (width x block) X^T (block x per)
    // SAFETY: the pointers span their tensors (w from `start` with its row stride), written on the blas stream
    unsafe {
        result::gemm_strided_batched_ex(
            *dev.cublas_handle().handle(),
            sys::cublasOperation_t::CUBLAS_OP_N,
            sys::cublasOperation_t::CUBLAS_OP_N,
            as_int(width)?,
            as_int(per)?,
            as_int(block)?,
            (&raw const alpha).cast(),
            m_ptr as *const _,
            sys::cudaDataType_t::CUDA_R_32F,
            as_int(width)?,
            as_long(block * width)?,
            x_ptr as *const _,
            sys::cudaDataType_t::CUDA_R_32F,
            as_int(block)?,
            as_long(per * block)?,
            (&raw const beta).cast(),
            w_ptr as *mut _,
            sys::cudaDataType_t::CUDA_R_32F,
            as_int(cols)?,
            as_long(per * cols)?,
            as_int(groups)?,
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
        )
    }
    .map_err(|e| inference_tensor::Error::Cuda(Box::new(e)))
}
