#![allow(unused)]

use inference_tensor::{D, DType, Result, Shape, Storage, Tensor, backend::BackendStorage};

#[cfg(feature = "metal")]
use inference_tensor::MetalStorage;

#[cfg(feature = "cuda")]
use inference_tensor::{
    CudaStorage,
    cuda::{CudaStorageSlice, cudarc::driver::DevicePtr},
};

use super::{AfqBits, AfqGroupSize};

#[cfg(feature = "cuda")]
use crate::utils::get_cuda_device;

pub(crate) fn can_quantize(w: &Tensor, group_size: AfqGroupSize) -> Result<bool> {
    if w.rank() < 2 {
        return Ok(false);
    }
    Ok(w.dim(D::Minus1)?.is_multiple_of(group_size as usize))
}

/// Returns (w_q, scales, biases)
pub(crate) fn afq_quantize_op(
    w: &Tensor,
    group_size: AfqGroupSize,
    bits: AfqBits,
) -> Result<(Tensor, Tensor, Tensor)> {
    if w.rank() < 2 {
        inference_tensor::bail!("AFQ quantize expects weight matrix of at least rank 2");
    }
    if !can_quantize(w, group_size)? {
        let group_size = group_size as usize;
        inference_tensor::bail!(
            "Last dim of weight matrix ({:?}) must be divisible by group size {group_size}.",
            w.dims()
        );
    }

    let group_size = group_size as usize;
    let bits = bits as usize;

    #[cfg(feature = "metal")]
    if w.device().is_metal() {
        let w_s = w.storage_and_layout().0;
        let Storage::Metal(w_s) = &*w_s else {
            inference_tensor::bail!("expected metal")
        };
        let device = w_s.device();

        let encoder = device.command_encoder()?;
        encoder.set_label("afq-quantize");

        let mut wq_shape = w.dims().to_vec();
        *wq_shape.last_mut().unwrap() = w.dim(D::Minus1)? * bits / 32;
        let mut s_shape = w.dims().to_vec();
        *s_shape.last_mut().unwrap() = w.dim(D::Minus1)? / group_size;

        let output =
            device.new_buffer(wq_shape.iter().product(), DType::U32, "afq-quantize-output")?;
        let scales =
            device.new_buffer(s_shape.iter().product(), w.dtype(), "afq-quantize-scales")?;
        let biases =
            device.new_buffer(s_shape.iter().product(), w.dtype(), "afq-quantize-biases")?;

        crate::metal_kernels::call_affine_quantize(
            device.device(),
            &encoder,
            crate::metal_kernels::Kernels::global(),
            w.dtype(),
            w_s.buffer(),
            w.layout().start_offset() * w_s.dtype().size_in_bytes(),
            w.dims(),
            w.stride(),
            &output,
            &wq_shape,
            &scales,
            &biases,
            false,
            group_size,
            bits,
        )
        .map_err(inference_tensor::Error::wrap)?;

        let output = Tensor::from((
            Storage::Metal(MetalStorage::new(
                output,
                device.clone(),
                wq_shape.iter().product(),
                DType::U32,
            )),
            Shape::from(wq_shape),
        ));
        let scales = Tensor::from((
            Storage::Metal(MetalStorage::new(
                scales,
                device.clone(),
                s_shape.iter().product(),
                w.dtype(),
            )),
            Shape::from(s_shape.clone()),
        ));
        let biases = Tensor::from((
            Storage::Metal(MetalStorage::new(
                biases,
                device.clone(),
                s_shape.iter().product(),
                w.dtype(),
            )),
            Shape::from(s_shape),
        ));

        return Ok((output, scales, biases));
    }
    #[cfg(feature = "cuda")]
    if w.device().is_cuda() {
        return cuda_backend::afq_quantize_op(w, group_size, bits);
    }

    if w.device().is_vulkan()
        && let Some(out) = inference_tensor::vulkan::afq_quantize(w, group_size, bits)?
    {
        return Ok(out);
    }

    // CPU fallback for non-accelerated devices
    cpu_backend::afq_quantize_op(w, group_size, bits)
}

pub(crate) fn afq_dequantize_op(
    w_q: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    group_size: AfqGroupSize,
    bits: AfqBits,
) -> Result<Tensor> {
    let group_size = group_size as usize;
    let bits = bits as usize;

    if w_q.rank() < 2 || scales.rank() < 2 || biases.rank() < 2 {
        inference_tensor::bail!("AFQ dequantize expects all matrices of at least rank 2");
    }

    if w_q.device().is_vulkan()
        && let Some(w) = inference_tensor::vulkan::afq_dequantize(
            w_q,
            scales,
            biases,
            (group_size, bits),
            scales.dtype(),
        )?
    {
        return Ok(w);
    }

    #[cfg(feature = "metal")]
    if w_q.device().is_metal() {
        let wq_s = w_q.storage_and_layout().0;
        let Storage::Metal(wq_s) = &*wq_s else {
            inference_tensor::bail!("expected metal")
        };
        let s_s = scales.storage_and_layout().0;
        let Storage::Metal(s_s) = &*s_s else {
            inference_tensor::bail!("expected metal")
        };
        let b_s = biases.storage_and_layout().0;
        let Storage::Metal(b_s) = &*b_s else {
            inference_tensor::bail!("expected metal")
        };

        let device = wq_s.device();

        let encoder = device.command_encoder()?;
        encoder.set_label("afq-dequantize");

        let out_size = w_q.dim(D::Minus1)? * 32 / bits;
        let mut w_shape = w_q.dims().to_vec();
        *w_shape.last_mut().unwrap() = out_size;

        if out_size != scales.dim(D::Minus1)? * group_size
            || out_size != biases.dim(D::Minus1)? * group_size
        {
            inference_tensor::bail!(
                "Scales and biases do not match the matrix given dequantization parameters."
            );
        }

        let output = device.new_buffer(
            w_shape.iter().product(),
            scales.dtype(),
            "afq-dequantize-output",
        )?;

        assert_eq!(w_q.layout().start_offset(), 0);
        assert_eq!(scales.layout().start_offset(), 0);
        assert_eq!(biases.layout().start_offset(), 0);
        crate::metal_kernels::call_affine_quantize(
            device.device(),
            &encoder,
            crate::metal_kernels::Kernels::global(),
            scales.dtype(),
            wq_s.buffer(),
            w_q.layout().start_offset() * wq_s.dtype().size_in_bytes(),
            w_q.dims(),
            w_q.stride(),
            &output,
            &w_shape,
            s_s.buffer(),
            b_s.buffer(),
            true,
            group_size,
            bits,
        )
        .map_err(inference_tensor::Error::wrap)?;

        let output = Tensor::from((
            Storage::Metal(MetalStorage::new(
                output,
                device.clone(),
                w_shape.iter().product(),
                scales.dtype(),
            )),
            Shape::from(w_shape),
        ));

        return Ok(output);
    }
    #[cfg(feature = "cuda")]
    if w_q.device().is_cuda() {
        return cuda_backend::afq_dequantize_op(w_q, scales, biases, group_size, bits);
    }

    // CPU fallback for non-accelerated devices
    cpu_backend::afq_dequantize_op(w_q, scales, biases, group_size, bits)
}

pub(crate) fn afq_embedding_op(
    ids: &Tensor,
    w_q: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    group_size: AfqGroupSize,
    bits: AfqBits,
) -> Result<Tensor> {
    let group_size = group_size as usize;
    let bits = bits as usize;

    if w_q.rank() != 2 || scales.rank() != 2 || biases.rank() != 2 {
        inference_tensor::bail!("AFQ embedding expects 2D weight, scale, and bias tensors");
    }

    let hidden_size = w_q.dim(D::Minus1)? * 32 / bits;
    if hidden_size != scales.dim(D::Minus1)? * group_size
        || hidden_size != biases.dim(D::Minus1)? * group_size
    {
        inference_tensor::bail!("Scales and biases do not match the embedding matrix.");
    }

    let mut out_shape = ids.dims().to_vec();
    out_shape.push(hidden_size);

    #[cfg(feature = "metal")]
    if w_q.device().is_metal() {
        let ids = ids
            .to_device(w_q.device())?
            .to_dtype(DType::U32)?
            .contiguous()?;
        let wq_s = w_q.storage_and_layout().0;
        let Storage::Metal(wq_s) = &*wq_s else {
            inference_tensor::bail!("expected metal AFQ embedding weight")
        };
        let s_s = scales.storage_and_layout().0;
        let Storage::Metal(s_s) = &*s_s else {
            inference_tensor::bail!("expected metal AFQ embedding scales")
        };
        let b_s = biases.storage_and_layout().0;
        let Storage::Metal(b_s) = &*b_s else {
            inference_tensor::bail!("expected metal AFQ embedding biases")
        };
        let ids_s = ids.storage_and_layout().0;
        let Storage::Metal(ids_s) = &*ids_s else {
            inference_tensor::bail!("expected metal AFQ embedding ids")
        };

        let device = wq_s.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("afq-embedding");
        let output = device.new_buffer(
            out_shape.iter().product(),
            scales.dtype(),
            "afq-embedding-output",
        )?;

        crate::metal_kernels::call_afq_embedding(
            device.device(),
            &encoder,
            crate::metal_kernels::Kernels::global(),
            scales.dtype(),
            wq_s.buffer(),
            w_q.layout().start_offset() * wq_s.dtype().size_in_bytes(),
            s_s.buffer(),
            scales.layout().start_offset() * scales.dtype().size_in_bytes(),
            b_s.buffer(),
            biases.layout().start_offset() * biases.dtype().size_in_bytes(),
            ids_s.buffer(),
            ids.layout().start_offset() * ids_s.dtype().size_in_bytes(),
            &output,
            ids.elem_count(),
            hidden_size,
            bits,
            group_size,
        )
        .map_err(inference_tensor::Error::wrap)?;

        return Ok(Tensor::from((
            Storage::Metal(MetalStorage::new(
                output,
                device.clone(),
                out_shape.iter().product(),
                scales.dtype(),
            )),
            Shape::from(out_shape),
        )));
    }

    #[cfg(feature = "cuda")]
    if w_q.device().is_cuda() {
        return cuda_backend::afq_embedding_op(ids, w_q, scales, biases, group_size, bits);
    }

    if w_q.device().is_cpu() {
        return cpu_backend::afq_embedding_op(ids, w_q, scales, biases, group_size, bits);
    }

    inference_tensor::bail!("AFQ embedding_forward is only supported on Metal, CUDA, and CPU")
}

// each of `x`'s matrices, numbered in the shape of its batch dims
#[cfg(feature = "metal")]
fn make_dummy_indices(x: &Tensor) -> Result<Tensor> {
    let batch = &x.dims()[..x.rank() - 2];
    Tensor::arange(0u32, batch.iter().product::<usize>() as u32, x.device())?.reshape(batch)
}

// `rows_by_expert` with no host reads, for graph captures: every slot reads its own copy of its expert's weight
fn rows_by_slot(
    x: &Tensor,
    (w, scales, biases): (&Tensor, &Tensor, &Tensor),
    ids: &Tensor,
    group_size: AfqGroupSize,
    bits: AfqBits,
) -> Result<Tensor> {
    let (tokens, _, in_dim) = x.dims3()?;
    let k = ids.dim(1)?;
    let ids = ids.flatten_all()?;
    let w = afq_dequantize_op(
        &w.index_select(&ids, 0)?,
        &scales.index_select(&ids, 0)?,
        &biases.index_select(&ids, 0)?,
        group_size,
        bits,
    )?
    .to_dtype(x.dtype())?;
    x.broadcast_as((tokens, k, in_dim))?
        .reshape((tokens * k, 1, in_dim))?
        .matmul(&w.transpose(1, 2)?)?
        .reshape((tokens, k, ()))
}

/// `x @ w^T`. With `experts` (u32), `w` is a stack `[experts, out, in]` and each id's weight multiplies the row of `x`
/// its place among the ids broadcasts from: `x` is `[..batch, 1, in]`, the output `[..ids, 1, out]`.
pub(crate) fn afq_mm_op(
    x: &Tensor,
    w: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    experts: Option<&Tensor>,
    group_size: AfqGroupSize,
    bits: AfqBits,
) -> Result<Tensor> {
    if w.dtype() != DType::U32 {
        inference_tensor::bail!("AFQ weight matrix must be u32");
    }
    if scales.dims() != biases.dims() {
        inference_tensor::bail!("Scales and biases should have the same shapes");
    }
    let in_dim = w.dim(D::Minus1)? * 32 / bits as usize;
    if in_dim != scales.dim(D::Minus1)? * group_size as usize {
        inference_tensor::bail!("Last dims of w and scales must be compatible.");
    }
    if in_dim != x.dim(D::Minus1)? {
        inference_tensor::bail!(
            "w inner dims ({:?}) must match x inner dims ({:?})",
            w.dims(),
            x.dims()
        );
    }
    let stacked = if experts.is_some() { 3 } else { 2 };
    if w.rank() != stacked {
        inference_tensor::bail!(
            "AFQ product: expected a weight of rank {stacked}, got {:?}",
            w.dims()
        );
    }

    if experts.is_some() && x.dim(D::Minus2)? != 1 {
        inference_tensor::bail!("AFQ gather: expected one row an expert, got {:?}", x.dims());
    }

    #[cfg(feature = "metal")]
    if w.device().is_metal() {
        // the kernels read `x`, the scales and the biases as one dtype
        if x.dtype() != scales.dtype() {
            return metal_mm(
                &x.to_dtype(DType::F32)?,
                w,
                &scales.to_dtype(DType::F32)?,
                &biases.to_dtype(DType::F32)?,
                experts,
                (group_size as usize, bits as usize),
            )?
            .to_dtype(x.dtype());
        }
        return metal_mm(
            x,
            w,
            scales,
            biases,
            experts,
            (group_size as usize, bits as usize),
        );
    }

    if let Some(experts) = experts {
        let k = experts.dim(D::Minus1)?;
        let tokens = experts.elem_count() / k;
        let rows_per = x.elem_count() / (tokens * in_dim);
        let rows = x.contiguous()?.reshape((tokens, rows_per, in_dim))?;
        let ids = experts.contiguous()?.reshape((tokens, k))?;
        let y = if crate::unquantized::capturing(x.device())? {
            rows_by_slot(&rows, (w, scales, biases), &ids, group_size, bits)?
        } else {
            let weight = |e: usize| {
                afq_dequantize_op(
                    &w.get(e)?,
                    &scales.get(e)?,
                    &biases.get(e)?,
                    group_size,
                    bits,
                )?
                .to_dtype(x.dtype())
            };
            crate::unquantized::rows_by_expert(&rows, &ids, &weight)?
        };
        let mut dims = experts.dims().to_vec();
        dims.extend([1, w.dim(1)?]);
        return y.reshape(dims);
    }

    // dequantized on the device as the activations, then their own matmul
    if w.device().is_vulkan()
        && let Some(w) = inference_tensor::vulkan::afq_dequantize(
            w,
            scales,
            biases,
            (group_size as usize, bits as usize),
            x.dtype(),
        )?
    {
        return x.broadcast_matmul(&w.t()?);
    }

    #[cfg(feature = "cuda")]
    if x.device().is_cuda() {
        return cuda_backend::afq_mm_op(
            x,
            w,
            scales,
            biases,
            None,
            None,
            group_size as usize,
            bits as usize,
            true,
        );
    }

    // CPU fallback for non-accelerated devices
    cpu_backend::afq_mm_op(x, w, scales, biases, group_size as usize, bits as usize)
}

/// [`afq_mm_op`] on Metal, `x` in the scales' dtype.
#[cfg(feature = "metal")]
fn metal_mm(
    x: &Tensor,
    w: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    experts: Option<&Tensor>,
    (group_size, bits): (usize, usize),
) -> Result<Tensor> {
    let x = &x.contiguous()?;
    let x_s = x.storage_and_layout().0;
    let Storage::Metal(x_s) = &*x_s else {
        inference_tensor::bail!("expected metal")
    };
    let w_s = w.storage_and_layout().0;
    let Storage::Metal(w_s) = &*w_s else {
        inference_tensor::bail!("expected metal")
    };
    let s_s = scales.storage_and_layout().0;
    let Storage::Metal(s_s) = &*s_s else {
        inference_tensor::bail!("expected metal")
    };
    let b_s = biases.storage_and_layout().0;
    let Storage::Metal(b_s) = &*b_s else {
        inference_tensor::bail!("expected metal")
    };

    let device = w_s.device();
    let dtype = scales.dtype();
    let out_dim = w.dim(D::Minus2)?;

    assert_eq!(w.layout().start_offset(), 0);
    assert_eq!(scales.layout().start_offset(), 0);
    assert_eq!(biases.layout().start_offset(), 0);

    let product = crate::metal_kernels::AfqProduct {
        ty: dtype,
        x: (
            x_s.buffer(),
            x.layout().start_offset() * dtype.size_in_bytes(),
        ),
        x_shape: x.dims(),
        x_stride: x.stride(),
        w: w_s.buffer(),
        w_shape: w.dims(),
        w_stride: w.stride(),
        scales: s_s.buffer(),
        s_stride: scales.stride(),
        biases: b_s.buffer(),
        b_stride: biases.stride(),
        bits,
        group_size,
    };
    let tensor = |buffer, dims: Vec<usize>| {
        let elems = dims.iter().product();
        Tensor::from((
            Storage::Metal(MetalStorage::new(buffer, device.clone(), elems, dtype)),
            Shape::from(dims),
        ))
    };

    if let Some(experts) = experts {
        if experts.dtype() != DType::U32 {
            inference_tensor::bail!("AFQ expert ids must be u32.")
        }
        let x_rows = make_dummy_indices(x)?;
        let shape = x_rows
            .shape()
            .broadcast_shape_binary_op(experts.shape(), "afq-qmm")?;
        let x_rows = x_rows.broadcast_as(shape.clone())?;
        let experts = experts.broadcast_as(shape)?;
        let li_s = x_rows.storage_and_layout().0;
        let Storage::Metal(li_s) = &*li_s else {
            inference_tensor::bail!("expected metal")
        };
        let ri_s = experts.storage_and_layout().0;
        let Storage::Metal(ri_s) = &*ri_s else {
            inference_tensor::bail!("expected metal")
        };
        let mut out_shape = experts.dims().to_vec();
        out_shape.extend([1, out_dim]);

        let output = device.new_buffer(out_shape.iter().product(), dtype, "afq-qmm-output")?;
        let encoder = device.command_encoder()?;
        encoder.set_label("afq-qmm");
        crate::metal_kernels::call_afq_qmm(
            device.device(),
            &encoder,
            crate::metal_kernels::Kernels::global(),
            &product,
            Some(&crate::metal_kernels::AfqRoutes {
                shape: experts.dims(),
                x_rows: li_s.buffer(),
                x_rows_stride: x_rows.stride(),
                experts: (
                    ri_s.buffer(),
                    experts.layout().start_offset() * DType::U32.size_in_bytes(),
                ),
                experts_stride: experts.stride(),
            }),
            &output,
            &out_shape,
        )
        .map_err(inference_tensor::Error::wrap)?;
        return Ok(tensor(output, out_shape));
    }

    // Split-K (rank-2 only): partition K across grid.z when the
    // output tile count alone would leave the GPU underutilized.
    if x.rank() == 2 {
        const BM: usize = 32;
        const BN: usize = 32;
        const TARGET_TGS: usize = 512;
        let (m, k_in) = x.dims2()?;
        let current_tgs = out_dim.div_ceil(BN) * m.div_ceil(BM);
        let mut split_k = (TARGET_TGS / current_tgs.max(1)).min(k_in / group_size);
        while split_k > 1 && k_in % (split_k * group_size) != 0 {
            split_k -= 1;
        }
        if split_k >= 2 {
            let parts = vec![split_k, m, out_dim];
            let intermediate =
                device.new_buffer(parts.iter().product(), dtype, "afq-qmm-splitk-intermediate")?;
            // the sum below takes an encoder too, so this one must be gone by then
            {
                let encoder = device.command_encoder()?;
                encoder.set_label("afq-qmm-splitk");
                crate::metal_kernels::call_afq_qmm_splitk(
                    device.device(),
                    &encoder,
                    crate::metal_kernels::Kernels::global(),
                    &product,
                    &intermediate,
                    (m, out_dim, k_in),
                    split_k,
                )
                .map_err(inference_tensor::Error::wrap)?;
            }
            return tensor(intermediate, parts).sum(0);
        }
    }

    let mut out_shape = x.dims().to_vec();
    *out_shape.last_mut().unwrap() = out_dim;
    let output = device.new_buffer(out_shape.iter().product(), dtype, "afq-qmm-output")?;
    let encoder = device.command_encoder()?;
    encoder.set_label("afq-qmm");
    crate::metal_kernels::call_afq_qmm(
        device.device(),
        &encoder,
        crate::metal_kernels::Kernels::global(),
        &product,
        None,
        &output,
        &out_shape,
    )
    .map_err(inference_tensor::Error::wrap)?;
    Ok(tensor(output, out_shape))
}

#[cfg(test)]
mod cpu_tests {
    use inference_tensor::{D, DType, Device, Result, Tensor};

    use crate::{
        AfqBits, AfqGroupSize,
        afq::ops::{afq_dequantize_op, afq_embedding_op},
    };

    use super::{afq_mm_op, afq_quantize_op, rows_by_slot};

    fn run_afq_cpu_roundtrip(bits: AfqBits) -> Result<f32> {
        let device = Device::Cpu;
        let group_size = AfqGroupSize::Low;
        let values = (0..(32 * 64))
            .map(|i| {
                let x = i as f32;
                (x * 0.013).sin() + (x * 0.017).cos() * 0.5
            })
            .collect::<Vec<_>>();
        let xs = Tensor::from_vec(values, (32, 64), &device)?;
        let (w_q, scales, biases) = afq_quantize_op(&xs, group_size, bits)?;
        assert!(w_q.device().is_cpu());
        assert!(scales.device().is_cpu());
        assert!(biases.device().is_cpu());

        let ys = afq_dequantize_op(&w_q, &scales, &biases, group_size, bits)?;
        assert!(ys.device().is_cpu());

        let rmse = (xs - ys)?
            .sqr()?
            .mean(D::Minus1)?
            .sqrt()?
            .mean_all()?
            .to_dtype(DType::F32)?
            .to_scalar::<f32>()?;

        Ok(rmse)
    }

    fn run_afq_cpu_embedding(bits: AfqBits) -> Result<()> {
        let device = Device::Cpu;
        let group_size = AfqGroupSize::Low;
        let values = (0..(16 * 64))
            .map(|i| {
                let x = i as f32;
                (x * 0.011).sin() - (x * 0.019).cos() * 0.25
            })
            .collect::<Vec<_>>();
        let xs = Tensor::from_vec(values, (16, 64), &device)?;
        let (w_q, scales, biases) = afq_quantize_op(&xs, group_size, bits)?;
        let ids = Tensor::from_vec(vec![3u32, 1, 3, 15], (2, 2), &device)?;

        let got = afq_embedding_op(&ids, &w_q, &scales, &biases, group_size, bits)?;
        let expected = afq_dequantize_op(&w_q, &scales, &biases, group_size, bits)?
            .index_select(&ids.flatten_all()?, 0)?
            .reshape((2, 2, 64))?;

        let got = got.flatten_all()?.to_vec1::<f32>()?;
        let expected = expected.flatten_all()?.to_vec1::<f32>()?;
        for (got, expected) in got.iter().zip(expected.iter()) {
            assert!((got - expected).abs() < 1e-6, "{got} != {expected}");
        }
        Ok(())
    }

    #[test]
    fn test_afq_cpu_embedding() -> Result<()> {
        for bits in [
            AfqBits::Two,
            AfqBits::Three,
            AfqBits::Four,
            AfqBits::Six,
            AfqBits::Eight,
        ] {
            run_afq_cpu_embedding(bits)?;
        }
        Ok(())
    }

    #[test]
    fn slot_gathers_match_grouped_ones() -> Result<()> {
        const EXPERTS: usize = 5;
        const OUT: usize = 7;
        let (tokens, k, group) = (3, 2, AfqGroupSize::Low);
        let cols = 3 * group as usize;
        let dev = Device::Cpu;
        let ids = Tensor::new(&[[4u32, 1], [0, 4], [3, 3]], &dev)?;
        for bits in [
            AfqBits::Two,
            AfqBits::Three,
            AfqBits::Four,
            AfqBits::Six,
            AfqBits::Eight,
        ] {
            let weights = (0..EXPERTS)
                .map(|_| {
                    let w = Tensor::randn(0f32, 1f32, (OUT, cols), &dev)?;
                    afq_quantize_op(&w, group, bits)
                })
                .collect::<Result<Vec<_>>>()?;
            let w = Tensor::stack(&weights.iter().map(|w| &w.0).collect::<Vec<_>>(), 0)?;
            let scales = Tensor::stack(&weights.iter().map(|w| &w.1).collect::<Vec<_>>(), 0)?;
            let biases = Tensor::stack(&weights.iter().map(|w| &w.2).collect::<Vec<_>>(), 0)?;
            for rows_per in [1, k] {
                let x = Tensor::randn(0f32, 1f32, (tokens, rows_per, cols), &dev)?;
                let slots = rows_by_slot(&x, (&w, &scales, &biases), &ids, group, bits)?;
                let grouped = afq_mm_op(
                    &x.reshape((tokens, rows_per, 1, cols))?,
                    &w,
                    &scales,
                    &biases,
                    Some(&ids),
                    group,
                    bits,
                )?
                .reshape((tokens, k, OUT))?;
                let off = (slots - grouped)?.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(off < 1e-4, "{bits:?}, {rows_per} rows a token: {off}");
            }
        }
        Ok(())
    }

    #[test]
    fn test_afq_cpu_eight() -> Result<()> {
        let rmse = run_afq_cpu_roundtrip(AfqBits::Eight)?;
        assert!(rmse < 0.005, "{rmse}");
        Ok(())
    }

    #[test]
    fn test_afq_cpu_six() -> Result<()> {
        let rmse = run_afq_cpu_roundtrip(AfqBits::Six)?;
        assert!(rmse < 0.02, "{rmse}");
        Ok(())
    }

    #[test]
    fn test_afq_cpu_four() -> Result<()> {
        let rmse = run_afq_cpu_roundtrip(AfqBits::Four)?;
        assert!(rmse < 0.09, "{rmse}");
        Ok(())
    }

    #[test]
    fn test_afq_cpu_three() -> Result<()> {
        let rmse = run_afq_cpu_roundtrip(AfqBits::Three)?;
        assert!(rmse < 0.17, "{rmse}");
        Ok(())
    }

    #[test]
    fn test_afq_cpu_two() -> Result<()> {
        let rmse = run_afq_cpu_roundtrip(AfqBits::Two)?;
        assert!(rmse < 0.40, "{rmse}");
        Ok(())
    }
}

#[cfg(feature = "metal")]
#[cfg(test)]
mod metal_tests {
    use inference_tensor::{D, DType, Device, Result, Tensor};

    use crate::{
        AfqBits, AfqGroupSize,
        afq::ops::{afq_dequantize_op, afq_embedding_op},
    };

    use super::afq_quantize_op;

    fn run_afq_roundtrip(bits: AfqBits) -> Result<f32> {
        let device = Device::new_metal(0)?;
        let group_size = AfqGroupSize::Low;

        let xs = Tensor::randn(0f32, 1f32, (32, 32), &device)?;

        let (w_q, scales, biases) = afq_quantize_op(&xs, group_size, bits)?;

        println!("w_q shape = {:?}, dtype = {:?}", w_q.shape(), w_q.dtype());
        println!(
            "scales shape = {:?}, dtype = {:?}",
            scales.shape(),
            scales.dtype()
        );
        println!(
            "biases shape = {:?}, dtype = {:?}",
            biases.shape(),
            biases.dtype()
        );
        println!(
            "First few w_q values: {:?}",
            w_q.flatten_all()?
                .to_vec1::<u32>()?
                .iter()
                .take(10)
                .collect::<Vec<_>>()
        );
        println!(
            "First few scales: {:?}",
            scales
                .flatten_all()?
                .to_vec1::<f32>()?
                .iter()
                .take(5)
                .collect::<Vec<_>>()
        );
        println!(
            "First few biases: {:?}",
            biases
                .flatten_all()?
                .to_vec1::<f32>()?
                .iter()
                .take(5)
                .collect::<Vec<_>>()
        );

        let ys = afq_dequantize_op(&w_q, &scales, &biases, group_size, bits)?;

        println!(
            "xs min/max: {:?}/{:?}",
            xs.min(D::Minus1)?.min_all()?.to_scalar::<f32>()?,
            xs.max(D::Minus1)?.max_all()?.to_scalar::<f32>()?
        );
        println!(
            "ys min/max: {:?}/{:?}",
            ys.min(D::Minus1)?.min_all()?.to_scalar::<f32>()?,
            ys.max(D::Minus1)?.max_all()?.to_scalar::<f32>()?
        );
        println!(
            "First few xs values: {:?}",
            xs.flatten_all()?
                .to_vec1::<f32>()?
                .iter()
                .take(5)
                .collect::<Vec<_>>()
        );
        println!(
            "First few ys values: {:?}",
            ys.flatten_all()?
                .to_vec1::<f32>()?
                .iter()
                .take(5)
                .collect::<Vec<_>>()
        );

        let rmse = (xs - ys)?
            .sqr()?
            .mean(D::Minus1)?
            .sqrt()?
            .mean_all()?
            .to_dtype(DType::F32)?
            .to_scalar::<f32>()?;

        Ok(rmse)
    }

    #[test]
    fn test_afq_eight() -> Result<()> {
        let rmse = run_afq_roundtrip(AfqBits::Eight)?;
        assert!(rmse < 0.005, "{rmse}");
        Ok(())
    }

    #[test]
    fn test_afq_six() -> Result<()> {
        let rmse = run_afq_roundtrip(AfqBits::Six)?;
        assert!(rmse < 0.02, "{rmse}");
        Ok(())
    }

    #[test]
    fn test_afq_four() -> Result<()> {
        let rmse = run_afq_roundtrip(AfqBits::Four)?;
        assert!(rmse < 0.09, "{rmse}");
        Ok(())
    }

    #[test]
    fn test_afq_three() -> Result<()> {
        let rmse = run_afq_roundtrip(AfqBits::Three)?;
        assert!(rmse < 0.17, "{rmse}");
        Ok(())
    }

    #[test]
    fn test_afq_two() -> Result<()> {
        let rmse = run_afq_roundtrip(AfqBits::Two)?;
        assert!(rmse < 0.40, "{rmse}");
        Ok(())
    }

    #[test]
    fn test_afq_metal_embedding() -> Result<()> {
        let device = Device::new_metal(0)?;
        let ids = Tensor::from_vec(vec![3u32, 1, 3, 15], (2, 2), &device)?;

        for group_size in [AfqGroupSize::Low, AfqGroupSize::Med, AfqGroupSize::High] {
            let values = (0..(16 * 128))
                .map(|i| {
                    let x = i as f32;
                    (x * 0.011).sin() - (x * 0.019).cos() * 0.25
                })
                .collect::<Vec<_>>();
            let weight = Tensor::from_vec(values, (16, 128), &device)?;

            for bits in [
                AfqBits::Two,
                AfqBits::Three,
                AfqBits::Four,
                AfqBits::Six,
                AfqBits::Eight,
            ] {
                let (w_q, scales, biases) = afq_quantize_op(&weight, group_size, bits)?;
                let got = afq_embedding_op(&ids, &w_q, &scales, &biases, group_size, bits)?;
                let expected = afq_dequantize_op(&w_q, &scales, &biases, group_size, bits)?
                    .index_select(&ids.flatten_all()?, 0)?
                    .reshape((2, 2, 128))?;
                let max_diff = (got - expected)?
                    .abs()?
                    .max_all()?
                    .to_dtype(DType::F32)?
                    .to_scalar::<f32>()?;
                assert!(max_diff < 1e-6, "{bits:?}/{group_size:?}: {max_diff}");
            }
        }

        Ok(())
    }

    #[test]
    fn test_argsort_large() -> Result<()> {
        let device = Device::new_metal(0)?;
        for n in [1024usize, 4096, 8192, 16384, 32768] {
            let data: Vec<u32> = (0..n as u32).rev().collect();
            let t = Tensor::from_vec(data, (n,), &device)?;
            let perm = t.arg_sort_last_dim(true)?;
            let p = perm.to_vec1::<u32>()?;
            let ok = p[0] == (n - 1) as u32 && p[n - 1] == 0;
            println!("n={n} perm[0]={} perm[-1]={} ok={ok}", p[0], p[n - 1]);
        }
        Ok(())
    }

    // Cross-check the MLX-ported sorted-MoE kernel against a dequantized
    // reference. Catches RoPE-style layout / dispatch / unalignment bugs
    // before they hit the benchmark.
}

// Portable CPU back-end
mod cpu_backend {
    use super::*;
    use inference_tensor::{D, DType, Device, Result, Tensor};

    /// Simple scalar (reference) quantiser: per-`group_size` affine.
    pub(crate) fn afq_quantize_op(
        w: &Tensor,
        group_size: usize,
        bits: usize,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let device = w.device().clone();
        let levels = ((1u32 << bits) - 1) as f32;

        // widened and its outputs typed on the host, so a GPU weight dispatches no conversions at load
        let w_vec = w
            .flatten_all()?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        let outer: usize = w_vec.len() / w.dim(D::Minus1)?;
        let inner = w.dim(D::Minus1)?;

        let packed_row = inner * bits / 32;
        let groups_per_row = inner / group_size;

        let mut q_codes = vec![0u32; outer * packed_row];
        let mut scales = vec![0f32; outer * groups_per_row];
        let mut biases = vec![0f32; outer * groups_per_row];

        for row in 0..outer {
            for g in 0..groups_per_row {
                let base = row * inner + g * group_size;
                let slice = &w_vec[base..base + group_size];
                let (min_v, max_v) = slice
                    .iter()
                    .fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
                let scale = if (max_v - min_v).abs() < 1e-12 {
                    1.0
                } else {
                    (max_v - min_v) / levels
                };
                let bias = min_v;
                scales[row * groups_per_row + g] = scale;
                biases[row * groups_per_row + g] = bias;

                for i in 0..group_size {
                    let j = g * group_size + i; // position in this row
                    let bit_off = j * bits; // overall bit offset
                    let word_id = bit_off / 32; // u32 index
                    let shift = bit_off % 32; // intra-word shift

                    let q_mask = (1u32 << bits) - 1;
                    let q_val = ((w_vec[base + i] - bias) / scale)
                        .round()
                        .clamp(0.0, levels) as u32
                        & q_mask;

                    let row_base = row * packed_row;
                    q_codes[row_base + word_id] |= q_val << shift;
                    if shift + bits > 32 {
                        q_codes[row_base + word_id + 1] |= q_val >> (32 - shift);
                    }
                }
            }
        }

        let w_q = Tensor::from_vec(
            q_codes,
            {
                let mut d = w.dims().to_vec();
                *d.last_mut().unwrap() = packed_row;
                d
            },
            &device,
        )?;
        let sc = Tensor::from_vec(
            scales,
            {
                let mut d = w.dims().to_vec();
                *d.last_mut().unwrap() = groups_per_row;
                d
            },
            &Device::Cpu,
        )?
        .to_dtype(w.dtype())?
        .to_device(&device)?;
        let bs = Tensor::from_vec(
            biases,
            {
                let mut d = w.dims().to_vec();
                *d.last_mut().unwrap() = groups_per_row;
                d
            },
            &Device::Cpu,
        )?
        .to_dtype(w.dtype())?
        .to_device(&device)?;
        Ok((w_q, sc, bs))
    }

    /// Scalar de-quantiser (inverse of the above).
    pub(crate) fn afq_dequantize_op(
        w_q: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        group_size: usize,
        _bits: usize,
    ) -> Result<Tensor> {
        let device = w_q.device().clone();
        let codes = w_q.flatten_all()?.to_vec1::<u32>()?;
        let sc = scales
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        let bs = biases
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;

        let packed_row = w_q.dim(D::Minus1)?;
        let outer = codes.len() / packed_row;
        let inner = packed_row * 32 / _bits;
        let groups_per_row = inner / group_size;

        let mut out = vec![0f32; outer * inner];
        for row in 0..outer {
            for g in 0..groups_per_row {
                let scale = sc[row * groups_per_row + g];
                let bias = bs[row * groups_per_row + g];
                for i in 0..group_size {
                    let j = g * group_size + i;
                    let bit_off = j * _bits;
                    let word_id = bit_off / 32;
                    let shift = bit_off % 32;

                    let row_base = row * packed_row;
                    let mut q = (codes[row_base + word_id] >> shift) & ((1u32 << _bits) - 1);
                    if shift + _bits > 32 {
                        q |=
                            (codes[row_base + word_id + 1] << (32 - shift)) & ((1u32 << _bits) - 1);
                    }

                    let idx = row * inner + j;
                    out[idx] = bias + q as f32 * scale;
                }
            }
        }

        Tensor::from_vec(
            out,
            {
                let mut d = w_q.dims().to_vec();
                *d.last_mut().unwrap() = inner;
                d
            },
            &device,
        )?
        .to_dtype(scales.dtype())
    }

    pub(crate) fn afq_embedding_op(
        ids: &Tensor,
        w_q: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        group_size: usize,
        bits: usize,
    ) -> Result<Tensor> {
        let device = Device::Cpu;
        let ids_vec = ids
            .to_device(&device)?
            .to_dtype(DType::U32)?
            .flatten_all()?
            .to_vec1::<u32>()?;
        let codes = w_q.flatten_all()?.to_vec1::<u32>()?;
        let sc = scales
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        let bs = biases
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;

        let packed_row = w_q.dim(D::Minus1)?;
        let rows = codes.len() / packed_row;
        let hidden = packed_row * 32 / bits;
        let groups_per_row = hidden / group_size;
        if sc.len() != rows * groups_per_row || bs.len() != rows * groups_per_row {
            inference_tensor::bail!("Scales and biases do not match the embedding matrix.");
        }

        let mut out = vec![0f32; ids_vec.len() * hidden];
        let q_mask = (1u32 << bits) - 1;
        for (out_row, &row_id) in ids_vec.iter().enumerate() {
            let row = row_id as usize;
            if row >= rows {
                inference_tensor::bail!("Embedding id {row} is out of range for {rows} rows.");
            }
            let row_base = row * packed_row;
            let out_base = out_row * hidden;
            for g in 0..groups_per_row {
                let scale = sc[row * groups_per_row + g];
                let bias = bs[row * groups_per_row + g];
                for i in 0..group_size {
                    let j = g * group_size + i;
                    let bit_off = j * bits;
                    let word_id = bit_off / 32;
                    let shift = bit_off % 32;
                    let mut q = (codes[row_base + word_id] >> shift) & q_mask;
                    if shift + bits > 32 {
                        q |= (codes[row_base + word_id + 1] << (32 - shift)) & q_mask;
                    }
                    out[out_base + j] = bias + q as f32 * scale;
                }
            }
        }

        let mut out_shape = ids.dims().to_vec();
        out_shape.push(hidden);
        Tensor::from_vec(out, out_shape, &device)?.to_dtype(scales.dtype())
    }

    /// Very simple (and slow) matmul after full de-quantisation.  Handles 2-D tensors.
    pub(crate) fn afq_mm_op(
        x: &Tensor,
        w: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        group_size: usize,
        bits: usize,
    ) -> Result<Tensor> {
        let w = afq_dequantize_op(w, scales, biases, group_size, bits)?.to_dtype(x.dtype())?;
        x.broadcast_matmul(&w.t()?)
    }
}

// CUDA backend
#[cfg(feature = "cuda")]
mod cuda_backend {
    use super::*;
    use crate::afq::ffi;
    use half::{bf16, f16};
    use inference_tensor::{
        CudaStorage, D, DType, Result, Tensor, cuda::cudarc::driver::DevicePtr,
    };

    macro_rules! dispatch_afq_embedding {
        ($postfix:ident, $scalar:ty, $wq:expr, $scales:expr, $biases:expr, $ids:expr, $out:expr, $bits:expr, $group_size:expr, $num_ids:expr, $hidden:expr) => {{
            paste::paste! {
                match ($bits, $group_size) {
                    (2, 32) => ffi::[<afq_embedding_2bit_gs32_ $postfix>](
                        $wq as *const u8,
                        $scales as *const $scalar,
                        $biases as *const $scalar,
                        $ids as *const u32,
                        $out as *mut $scalar,
                        $num_ids as i32,
                        $hidden as i32,
                    ),
                    (2, 64) => ffi::[<afq_embedding_2bit_gs64_ $postfix>](
                        $wq as *const u8,
                        $scales as *const $scalar,
                        $biases as *const $scalar,
                        $ids as *const u32,
                        $out as *mut $scalar,
                        $num_ids as i32,
                        $hidden as i32,
                    ),
                    (2, 128) => ffi::[<afq_embedding_2bit_gs128_ $postfix>](
                        $wq as *const u8,
                        $scales as *const $scalar,
                        $biases as *const $scalar,
                        $ids as *const u32,
                        $out as *mut $scalar,
                        $num_ids as i32,
                        $hidden as i32,
                    ),
                    (3, 32) => ffi::[<afq_embedding_3bit_gs32_ $postfix>](
                        $wq as *const u8,
                        $scales as *const $scalar,
                        $biases as *const $scalar,
                        $ids as *const u32,
                        $out as *mut $scalar,
                        $num_ids as i32,
                        $hidden as i32,
                    ),
                    (3, 64) => ffi::[<afq_embedding_3bit_gs64_ $postfix>](
                        $wq as *const u8,
                        $scales as *const $scalar,
                        $biases as *const $scalar,
                        $ids as *const u32,
                        $out as *mut $scalar,
                        $num_ids as i32,
                        $hidden as i32,
                    ),
                    (3, 128) => ffi::[<afq_embedding_3bit_gs128_ $postfix>](
                        $wq as *const u8,
                        $scales as *const $scalar,
                        $biases as *const $scalar,
                        $ids as *const u32,
                        $out as *mut $scalar,
                        $num_ids as i32,
                        $hidden as i32,
                    ),
                    (4, 32) => ffi::[<afq_embedding_4bit_gs32_ $postfix>](
                        $wq as *const u8,
                        $scales as *const $scalar,
                        $biases as *const $scalar,
                        $ids as *const u32,
                        $out as *mut $scalar,
                        $num_ids as i32,
                        $hidden as i32,
                    ),
                    (4, 64) => ffi::[<afq_embedding_4bit_gs64_ $postfix>](
                        $wq as *const u8,
                        $scales as *const $scalar,
                        $biases as *const $scalar,
                        $ids as *const u32,
                        $out as *mut $scalar,
                        $num_ids as i32,
                        $hidden as i32,
                    ),
                    (4, 128) => ffi::[<afq_embedding_4bit_gs128_ $postfix>](
                        $wq as *const u8,
                        $scales as *const $scalar,
                        $biases as *const $scalar,
                        $ids as *const u32,
                        $out as *mut $scalar,
                        $num_ids as i32,
                        $hidden as i32,
                    ),
                    (6, 32) => ffi::[<afq_embedding_6bit_gs32_ $postfix>](
                        $wq as *const u8,
                        $scales as *const $scalar,
                        $biases as *const $scalar,
                        $ids as *const u32,
                        $out as *mut $scalar,
                        $num_ids as i32,
                        $hidden as i32,
                    ),
                    (6, 64) => ffi::[<afq_embedding_6bit_gs64_ $postfix>](
                        $wq as *const u8,
                        $scales as *const $scalar,
                        $biases as *const $scalar,
                        $ids as *const u32,
                        $out as *mut $scalar,
                        $num_ids as i32,
                        $hidden as i32,
                    ),
                    (6, 128) => ffi::[<afq_embedding_6bit_gs128_ $postfix>](
                        $wq as *const u8,
                        $scales as *const $scalar,
                        $biases as *const $scalar,
                        $ids as *const u32,
                        $out as *mut $scalar,
                        $num_ids as i32,
                        $hidden as i32,
                    ),
                    (8, 32) => ffi::[<afq_embedding_8bit_gs32_ $postfix>](
                        $wq as *const u8,
                        $scales as *const $scalar,
                        $biases as *const $scalar,
                        $ids as *const u32,
                        $out as *mut $scalar,
                        $num_ids as i32,
                        $hidden as i32,
                    ),
                    (8, 64) => ffi::[<afq_embedding_8bit_gs64_ $postfix>](
                        $wq as *const u8,
                        $scales as *const $scalar,
                        $biases as *const $scalar,
                        $ids as *const u32,
                        $out as *mut $scalar,
                        $num_ids as i32,
                        $hidden as i32,
                    ),
                    (8, 128) => ffi::[<afq_embedding_8bit_gs128_ $postfix>](
                        $wq as *const u8,
                        $scales as *const $scalar,
                        $biases as *const $scalar,
                        $ids as *const u32,
                        $out as *mut $scalar,
                        $num_ids as i32,
                        $hidden as i32,
                    ),
                    _ => inference_tensor::bail!(
                        "Unsupported bits/group_size combination: {}/{}",
                        $bits,
                        $group_size
                    ),
                }
            }
        }};
    }

    /// CUDA-accelerated AFQ quantization
    pub(crate) fn afq_quantize_op(
        w: &Tensor,
        group_size: usize,
        bits: usize,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        if bits == 3 || bits == 6 {
            // Non-power-of-2 bit widths fall back to CPU for quantization
            return super::cpu_backend::afq_quantize_op(w, group_size, bits);
        }

        let dev = crate::utils::get_cuda_device(w)?;

        let (rows, cols) = (
            w.dims().iter().take(w.rank() - 1).product::<usize>(),
            w.dim(D::Minus1)?,
        );

        let packed_cols = cols * bits / 32;
        let groups_per_row = cols / group_size;

        // Allocate output tensors
        let w_q_shape: Vec<usize> = {
            let mut s = w.dims().to_vec();
            *s.last_mut().unwrap() = packed_cols;
            s
        };
        let s_shape: Vec<usize> = {
            let mut s = w.dims().to_vec();
            *s.last_mut().unwrap() = groups_per_row;
            s
        };

        // Dispatch based on dtype and bits/group_size
        // Each arm returns the final tensors directly
        match w.dtype() {
            DType::F16 => {
                let w_q_buf = unsafe { dev.alloc::<u32>(rows * packed_cols)? };
                let scales_buf = unsafe { dev.alloc::<f16>(rows * groups_per_row)? };
                let biases_buf = unsafe { dev.alloc::<f16>(rows * groups_per_row)? };

                let (w_s, _) = w.storage_and_layout();
                let Storage::Cuda(w_s) = &*w_s else {
                    inference_tensor::bail!("Expected CUDA storage");
                };
                let (w_ptr, _w_guard) =
                    crate::utils::slice_ptr(w_s.as_cuda_slice::<f16>()?, w.layout().start_offset());
                let (wq_ptr, wq_guard) = w_q_buf.device_ptr(w_q_buf.stream());
                let (s_ptr, s_guard) = scales_buf.device_ptr(scales_buf.stream());
                let (b_ptr, b_guard) = biases_buf.device_ptr(biases_buf.stream());

                unsafe {
                    match (bits, group_size) {
                        (2, 32) => ffi::afq_quantize_2bit_gs32_f16(
                            w_ptr as *const f16,
                            wq_ptr as *mut u32,
                            s_ptr as *mut f16,
                            b_ptr as *mut f16,
                            rows as i32,
                            cols as i32,
                        ),
                        (2, 64) => ffi::afq_quantize_2bit_gs64_f16(
                            w_ptr as *const f16,
                            wq_ptr as *mut u32,
                            s_ptr as *mut f16,
                            b_ptr as *mut f16,
                            rows as i32,
                            cols as i32,
                        ),
                        (2, 128) => ffi::afq_quantize_2bit_gs128_f16(
                            w_ptr as *const f16,
                            wq_ptr as *mut u32,
                            s_ptr as *mut f16,
                            b_ptr as *mut f16,
                            rows as i32,
                            cols as i32,
                        ),
                        (4, 32) => ffi::afq_quantize_4bit_gs32_f16(
                            w_ptr as *const f16,
                            wq_ptr as *mut u32,
                            s_ptr as *mut f16,
                            b_ptr as *mut f16,
                            rows as i32,
                            cols as i32,
                        ),
                        (4, 64) => ffi::afq_quantize_4bit_gs64_f16(
                            w_ptr as *const f16,
                            wq_ptr as *mut u32,
                            s_ptr as *mut f16,
                            b_ptr as *mut f16,
                            rows as i32,
                            cols as i32,
                        ),
                        (4, 128) => ffi::afq_quantize_4bit_gs128_f16(
                            w_ptr as *const f16,
                            wq_ptr as *mut u32,
                            s_ptr as *mut f16,
                            b_ptr as *mut f16,
                            rows as i32,
                            cols as i32,
                        ),
                        (8, 32) => ffi::afq_quantize_8bit_gs32_f16(
                            w_ptr as *const f16,
                            wq_ptr as *mut u32,
                            s_ptr as *mut f16,
                            b_ptr as *mut f16,
                            rows as i32,
                            cols as i32,
                        ),
                        (8, 64) => ffi::afq_quantize_8bit_gs64_f16(
                            w_ptr as *const f16,
                            wq_ptr as *mut u32,
                            s_ptr as *mut f16,
                            b_ptr as *mut f16,
                            rows as i32,
                            cols as i32,
                        ),
                        (8, 128) => ffi::afq_quantize_8bit_gs128_f16(
                            w_ptr as *const f16,
                            wq_ptr as *mut u32,
                            s_ptr as *mut f16,
                            b_ptr as *mut f16,
                            rows as i32,
                            cols as i32,
                        ),
                        _ => inference_tensor::bail!(
                            "Unsupported bits/group_size combination: {bits}/{group_size}"
                        ),
                    }
                }
                drop(wq_guard);
                drop(s_guard);
                drop(b_guard);

                let w_q_storage = CudaStorage::wrap_cuda_slice(w_q_buf, dev.clone());
                let w_q = Tensor::from((
                    Storage::Cuda(w_q_storage),
                    inference_tensor::Shape::from(w_q_shape),
                ));

                let scales_storage = CudaStorage::wrap_cuda_slice(scales_buf, dev.clone());
                let scales = Tensor::from((
                    Storage::Cuda(scales_storage),
                    inference_tensor::Shape::from(s_shape.clone()),
                ));

                let biases_storage = CudaStorage::wrap_cuda_slice(biases_buf, dev.clone());
                let biases = Tensor::from((
                    Storage::Cuda(biases_storage),
                    inference_tensor::Shape::from(s_shape),
                ));

                Ok((w_q, scales, biases))
            }
            DType::F32 => {
                let w_q_buf = unsafe { dev.alloc::<u32>(rows * packed_cols)? };
                let scales_buf = unsafe { dev.alloc::<f32>(rows * groups_per_row)? };
                let biases_buf = unsafe { dev.alloc::<f32>(rows * groups_per_row)? };

                let (w_s, _) = w.storage_and_layout();
                let Storage::Cuda(w_s) = &*w_s else {
                    inference_tensor::bail!("Expected CUDA storage");
                };
                let (w_ptr, _w_guard) =
                    crate::utils::slice_ptr(w_s.as_cuda_slice::<f32>()?, w.layout().start_offset());
                let (wq_ptr, wq_guard) = w_q_buf.device_ptr(w_q_buf.stream());
                let (s_ptr, s_guard) = scales_buf.device_ptr(scales_buf.stream());
                let (b_ptr, b_guard) = biases_buf.device_ptr(biases_buf.stream());

                unsafe {
                    match (bits, group_size) {
                        (2, 32) => ffi::afq_quantize_2bit_gs32_f32(
                            w_ptr as *const f32,
                            wq_ptr as *mut u32,
                            s_ptr as *mut f32,
                            b_ptr as *mut f32,
                            rows as i32,
                            cols as i32,
                        ),
                        (2, 64) => ffi::afq_quantize_2bit_gs64_f32(
                            w_ptr as *const f32,
                            wq_ptr as *mut u32,
                            s_ptr as *mut f32,
                            b_ptr as *mut f32,
                            rows as i32,
                            cols as i32,
                        ),
                        (2, 128) => ffi::afq_quantize_2bit_gs128_f32(
                            w_ptr as *const f32,
                            wq_ptr as *mut u32,
                            s_ptr as *mut f32,
                            b_ptr as *mut f32,
                            rows as i32,
                            cols as i32,
                        ),
                        (4, 32) => ffi::afq_quantize_4bit_gs32_f32(
                            w_ptr as *const f32,
                            wq_ptr as *mut u32,
                            s_ptr as *mut f32,
                            b_ptr as *mut f32,
                            rows as i32,
                            cols as i32,
                        ),
                        (4, 64) => ffi::afq_quantize_4bit_gs64_f32(
                            w_ptr as *const f32,
                            wq_ptr as *mut u32,
                            s_ptr as *mut f32,
                            b_ptr as *mut f32,
                            rows as i32,
                            cols as i32,
                        ),
                        (4, 128) => ffi::afq_quantize_4bit_gs128_f32(
                            w_ptr as *const f32,
                            wq_ptr as *mut u32,
                            s_ptr as *mut f32,
                            b_ptr as *mut f32,
                            rows as i32,
                            cols as i32,
                        ),
                        (8, 32) => ffi::afq_quantize_8bit_gs32_f32(
                            w_ptr as *const f32,
                            wq_ptr as *mut u32,
                            s_ptr as *mut f32,
                            b_ptr as *mut f32,
                            rows as i32,
                            cols as i32,
                        ),
                        (8, 64) => ffi::afq_quantize_8bit_gs64_f32(
                            w_ptr as *const f32,
                            wq_ptr as *mut u32,
                            s_ptr as *mut f32,
                            b_ptr as *mut f32,
                            rows as i32,
                            cols as i32,
                        ),
                        (8, 128) => ffi::afq_quantize_8bit_gs128_f32(
                            w_ptr as *const f32,
                            wq_ptr as *mut u32,
                            s_ptr as *mut f32,
                            b_ptr as *mut f32,
                            rows as i32,
                            cols as i32,
                        ),
                        _ => inference_tensor::bail!(
                            "Unsupported bits/group_size combination: {bits}/{group_size}"
                        ),
                    }
                }
                drop(wq_guard);
                drop(s_guard);
                drop(b_guard);

                let w_q_storage = CudaStorage::wrap_cuda_slice(w_q_buf, dev.clone());
                let w_q = Tensor::from((
                    Storage::Cuda(w_q_storage),
                    inference_tensor::Shape::from(w_q_shape),
                ));

                let scales_storage = CudaStorage::wrap_cuda_slice(scales_buf, dev.clone());
                let scales = Tensor::from((
                    Storage::Cuda(scales_storage),
                    inference_tensor::Shape::from(s_shape.clone()),
                ));

                let biases_storage = CudaStorage::wrap_cuda_slice(biases_buf, dev.clone());
                let biases = Tensor::from((
                    Storage::Cuda(biases_storage),
                    inference_tensor::Shape::from(s_shape),
                ));

                Ok((w_q, scales, biases))
            }
            DType::BF16 => {
                let w_q_buf = unsafe { dev.alloc::<u32>(rows * packed_cols)? };
                let scales_buf = unsafe { dev.alloc::<bf16>(rows * groups_per_row)? };
                let biases_buf = unsafe { dev.alloc::<bf16>(rows * groups_per_row)? };

                let (w_s, _) = w.storage_and_layout();
                let Storage::Cuda(w_s) = &*w_s else {
                    inference_tensor::bail!("Expected CUDA storage");
                };
                let (w_ptr, _w_guard) = crate::utils::slice_ptr(
                    w_s.as_cuda_slice::<bf16>()?,
                    w.layout().start_offset(),
                );
                let (wq_ptr, wq_guard) = w_q_buf.device_ptr(w_q_buf.stream());
                let (s_ptr, s_guard) = scales_buf.device_ptr(scales_buf.stream());
                let (b_ptr, b_guard) = biases_buf.device_ptr(biases_buf.stream());

                unsafe {
                    match (bits, group_size) {
                        (2, 32) => ffi::afq_quantize_2bit_gs32_bf16(
                            w_ptr as *const bf16,
                            wq_ptr as *mut u32,
                            s_ptr as *mut bf16,
                            b_ptr as *mut bf16,
                            rows as i32,
                            cols as i32,
                        ),
                        (2, 64) => ffi::afq_quantize_2bit_gs64_bf16(
                            w_ptr as *const bf16,
                            wq_ptr as *mut u32,
                            s_ptr as *mut bf16,
                            b_ptr as *mut bf16,
                            rows as i32,
                            cols as i32,
                        ),
                        (2, 128) => ffi::afq_quantize_2bit_gs128_bf16(
                            w_ptr as *const bf16,
                            wq_ptr as *mut u32,
                            s_ptr as *mut bf16,
                            b_ptr as *mut bf16,
                            rows as i32,
                            cols as i32,
                        ),
                        (4, 32) => ffi::afq_quantize_4bit_gs32_bf16(
                            w_ptr as *const bf16,
                            wq_ptr as *mut u32,
                            s_ptr as *mut bf16,
                            b_ptr as *mut bf16,
                            rows as i32,
                            cols as i32,
                        ),
                        (4, 64) => ffi::afq_quantize_4bit_gs64_bf16(
                            w_ptr as *const bf16,
                            wq_ptr as *mut u32,
                            s_ptr as *mut bf16,
                            b_ptr as *mut bf16,
                            rows as i32,
                            cols as i32,
                        ),
                        (4, 128) => ffi::afq_quantize_4bit_gs128_bf16(
                            w_ptr as *const bf16,
                            wq_ptr as *mut u32,
                            s_ptr as *mut bf16,
                            b_ptr as *mut bf16,
                            rows as i32,
                            cols as i32,
                        ),
                        (8, 32) => ffi::afq_quantize_8bit_gs32_bf16(
                            w_ptr as *const bf16,
                            wq_ptr as *mut u32,
                            s_ptr as *mut bf16,
                            b_ptr as *mut bf16,
                            rows as i32,
                            cols as i32,
                        ),
                        (8, 64) => ffi::afq_quantize_8bit_gs64_bf16(
                            w_ptr as *const bf16,
                            wq_ptr as *mut u32,
                            s_ptr as *mut bf16,
                            b_ptr as *mut bf16,
                            rows as i32,
                            cols as i32,
                        ),
                        (8, 128) => ffi::afq_quantize_8bit_gs128_bf16(
                            w_ptr as *const bf16,
                            wq_ptr as *mut u32,
                            s_ptr as *mut bf16,
                            b_ptr as *mut bf16,
                            rows as i32,
                            cols as i32,
                        ),
                        _ => inference_tensor::bail!(
                            "Unsupported bits/group_size combination: {bits}/{group_size}"
                        ),
                    }
                }
                drop(wq_guard);
                drop(s_guard);
                drop(b_guard);

                let w_q_storage = CudaStorage::wrap_cuda_slice(w_q_buf, dev.clone());
                let w_q = Tensor::from((
                    Storage::Cuda(w_q_storage),
                    inference_tensor::Shape::from(w_q_shape),
                ));

                let scales_storage = CudaStorage::wrap_cuda_slice(scales_buf, dev.clone());
                let scales = Tensor::from((
                    Storage::Cuda(scales_storage),
                    inference_tensor::Shape::from(s_shape.clone()),
                ));

                let biases_storage = CudaStorage::wrap_cuda_slice(biases_buf, dev.clone());
                let biases = Tensor::from((
                    Storage::Cuda(biases_storage),
                    inference_tensor::Shape::from(s_shape),
                ));

                Ok((w_q, scales, biases))
            }
            other => {
                inference_tensor::bail!("Unsupported dtype for AFQ CUDA quantization: {other:?}")
            }
        }
    }

    pub(crate) fn afq_embedding_op(
        ids: &Tensor,
        w_q: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        group_size: usize,
        bits: usize,
    ) -> Result<Tensor> {
        let dev = crate::utils::get_cuda_device(w_q)?;
        let ids = ids
            .to_device(w_q.device())?
            .to_dtype(DType::U32)?
            .contiguous()?;

        let packed_row = w_q.dim(D::Minus1)?;
        let hidden = packed_row * 32 / bits;
        let groups_per_row = hidden / group_size;
        if scales.dim(D::Minus1)? != groups_per_row || biases.dim(D::Minus1)? != groups_per_row {
            inference_tensor::bail!("Scales and biases do not match the embedding matrix.");
        }

        let num_ids = ids.elem_count();
        let mut out_shape = ids.dims().to_vec();
        out_shape.push(hidden);

        let (wq_s, _) = w_q.storage_and_layout();
        let Storage::Cuda(wq_s) = &*wq_s else {
            inference_tensor::bail!("Expected CUDA storage");
        };
        let (s_s, _) = scales.storage_and_layout();
        let Storage::Cuda(s_s) = &*s_s else {
            inference_tensor::bail!("Expected CUDA storage");
        };
        let (b_s, _) = biases.storage_and_layout();
        let Storage::Cuda(b_s) = &*b_s else {
            inference_tensor::bail!("Expected CUDA storage");
        };
        let (ids_s, _) = ids.storage_and_layout();
        let Storage::Cuda(ids_s) = &*ids_s else {
            inference_tensor::bail!("Expected CUDA storage");
        };

        let (wq_ptr, _wq_guard) =
            crate::utils::slice_ptr(wq_s.as_cuda_slice::<u32>()?, w_q.layout().start_offset());
        let (ids_ptr, _ids_guard) =
            crate::utils::slice_ptr(ids_s.as_cuda_slice::<u32>()?, ids.layout().start_offset());

        match scales.dtype() {
            DType::F16 => {
                let output_buf = unsafe { dev.alloc::<f16>(num_ids * hidden)? };
                let (s_ptr, _s_guard) = crate::utils::slice_ptr(
                    s_s.as_cuda_slice::<f16>()?,
                    scales.layout().start_offset(),
                );
                let (b_ptr, _b_guard) = crate::utils::slice_ptr(
                    b_s.as_cuda_slice::<f16>()?,
                    biases.layout().start_offset(),
                );
                let (out_ptr, out_guard) = output_buf.device_ptr(output_buf.stream());

                unsafe {
                    dispatch_afq_embedding!(
                        f16, f16, wq_ptr, s_ptr, b_ptr, ids_ptr, out_ptr, bits, group_size,
                        num_ids, hidden
                    );
                }
                drop(out_guard);

                let output_storage = CudaStorage::wrap_cuda_slice(output_buf, dev.clone());
                Ok(Tensor::from((
                    Storage::Cuda(output_storage),
                    inference_tensor::Shape::from(out_shape),
                )))
            }
            DType::F32 => {
                let output_buf = unsafe { dev.alloc::<f32>(num_ids * hidden)? };
                let (s_ptr, _s_guard) = crate::utils::slice_ptr(
                    s_s.as_cuda_slice::<f32>()?,
                    scales.layout().start_offset(),
                );
                let (b_ptr, _b_guard) = crate::utils::slice_ptr(
                    b_s.as_cuda_slice::<f32>()?,
                    biases.layout().start_offset(),
                );
                let (out_ptr, out_guard) = output_buf.device_ptr(output_buf.stream());

                unsafe {
                    dispatch_afq_embedding!(
                        f32, f32, wq_ptr, s_ptr, b_ptr, ids_ptr, out_ptr, bits, group_size,
                        num_ids, hidden
                    );
                }
                drop(out_guard);

                let output_storage = CudaStorage::wrap_cuda_slice(output_buf, dev.clone());
                Ok(Tensor::from((
                    Storage::Cuda(output_storage),
                    inference_tensor::Shape::from(out_shape),
                )))
            }
            DType::BF16 => {
                let output_buf = unsafe { dev.alloc::<bf16>(num_ids * hidden)? };
                let (s_ptr, _s_guard) = crate::utils::slice_ptr(
                    s_s.as_cuda_slice::<bf16>()?,
                    scales.layout().start_offset(),
                );
                let (b_ptr, _b_guard) = crate::utils::slice_ptr(
                    b_s.as_cuda_slice::<bf16>()?,
                    biases.layout().start_offset(),
                );
                let (out_ptr, out_guard) = output_buf.device_ptr(output_buf.stream());

                unsafe {
                    dispatch_afq_embedding!(
                        bf16, bf16, wq_ptr, s_ptr, b_ptr, ids_ptr, out_ptr, bits, group_size,
                        num_ids, hidden
                    );
                }
                drop(out_guard);

                let output_storage = CudaStorage::wrap_cuda_slice(output_buf, dev.clone());
                Ok(Tensor::from((
                    Storage::Cuda(output_storage),
                    inference_tensor::Shape::from(out_shape),
                )))
            }
            other => inference_tensor::bail!("Unsupported dtype for AFQ CUDA embedding: {other:?}"),
        }
    }

    /// CUDA-accelerated AFQ dequantization
    pub(crate) fn afq_dequantize_op(
        w_q: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        group_size: usize,
        bits: usize,
    ) -> Result<Tensor> {
        let dev = crate::utils::get_cuda_device(w_q)?;

        let rows = w_q.dims().iter().take(w_q.rank() - 1).product::<usize>();
        // Calculate cols from scales tensor (works for all bit widths)
        let groups_per_row = scales.dim(D::Minus1)?;
        let cols = groups_per_row * group_size;

        let out_shape: Vec<usize> = {
            let mut s = w_q.dims().to_vec();
            *s.last_mut().unwrap() = cols;
            s
        };

        let (wq_s, _) = w_q.storage_and_layout();
        let Storage::Cuda(wq_s) = &*wq_s else {
            inference_tensor::bail!("Expected CUDA storage");
        };
        let (s_s, _) = scales.storage_and_layout();
        let Storage::Cuda(s_s) = &*s_s else {
            inference_tensor::bail!("Expected CUDA storage");
        };
        let (b_s, _) = biases.storage_and_layout();
        let Storage::Cuda(b_s) = &*b_s else {
            inference_tensor::bail!("Expected CUDA storage");
        };

        let (wq_ptr, _wq_guard) =
            crate::utils::slice_ptr(wq_s.as_cuda_slice::<u32>()?, w_q.layout().start_offset());

        match scales.dtype() {
            DType::F16 => {
                let output_buf = unsafe { dev.alloc::<f16>(rows * cols)? };
                let (s_ptr, _s_guard) = crate::utils::slice_ptr(
                    s_s.as_cuda_slice::<f16>()?,
                    scales.layout().start_offset(),
                );
                let (b_ptr, _b_guard) = crate::utils::slice_ptr(
                    b_s.as_cuda_slice::<f16>()?,
                    biases.layout().start_offset(),
                );
                let (out_ptr, out_guard) = output_buf.device_ptr(output_buf.stream());

                unsafe {
                    match (bits, group_size) {
                        (2, 32) => ffi::afq_dequantize_2bit_gs32_f16(
                            wq_ptr as *const u32,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            rows as i32,
                            cols as i32,
                        ),
                        (2, 64) => ffi::afq_dequantize_2bit_gs64_f16(
                            wq_ptr as *const u32,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            rows as i32,
                            cols as i32,
                        ),
                        (2, 128) => ffi::afq_dequantize_2bit_gs128_f16(
                            wq_ptr as *const u32,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            rows as i32,
                            cols as i32,
                        ),
                        (3, 32) => ffi::afq_dequantize_3bit_gs32_f16(
                            wq_ptr as *const u8,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            rows as i32,
                            cols as i32,
                        ),
                        (3, 64) => ffi::afq_dequantize_3bit_gs64_f16(
                            wq_ptr as *const u8,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            rows as i32,
                            cols as i32,
                        ),
                        (3, 128) => ffi::afq_dequantize_3bit_gs128_f16(
                            wq_ptr as *const u8,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            rows as i32,
                            cols as i32,
                        ),
                        (4, 32) => ffi::afq_dequantize_4bit_gs32_f16(
                            wq_ptr as *const u32,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            rows as i32,
                            cols as i32,
                        ),
                        (4, 64) => ffi::afq_dequantize_4bit_gs64_f16(
                            wq_ptr as *const u32,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            rows as i32,
                            cols as i32,
                        ),
                        (4, 128) => ffi::afq_dequantize_4bit_gs128_f16(
                            wq_ptr as *const u32,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            rows as i32,
                            cols as i32,
                        ),
                        (6, 32) => ffi::afq_dequantize_6bit_gs32_f16(
                            wq_ptr as *const u8,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            rows as i32,
                            cols as i32,
                        ),
                        (6, 64) => ffi::afq_dequantize_6bit_gs64_f16(
                            wq_ptr as *const u8,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            rows as i32,
                            cols as i32,
                        ),
                        (6, 128) => ffi::afq_dequantize_6bit_gs128_f16(
                            wq_ptr as *const u8,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            rows as i32,
                            cols as i32,
                        ),
                        (8, 32) => ffi::afq_dequantize_8bit_gs32_f16(
                            wq_ptr as *const u32,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            rows as i32,
                            cols as i32,
                        ),
                        (8, 64) => ffi::afq_dequantize_8bit_gs64_f16(
                            wq_ptr as *const u32,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            rows as i32,
                            cols as i32,
                        ),
                        (8, 128) => ffi::afq_dequantize_8bit_gs128_f16(
                            wq_ptr as *const u32,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            rows as i32,
                            cols as i32,
                        ),
                        _ => inference_tensor::bail!(
                            "Unsupported bits/group_size combination: {bits}/{group_size}"
                        ),
                    }
                }
                drop(out_guard);

                let output_storage = CudaStorage::wrap_cuda_slice(output_buf, dev.clone());
                let output = Tensor::from((
                    Storage::Cuda(output_storage),
                    inference_tensor::Shape::from(out_shape),
                ));
                Ok(output)
            }
            DType::F32 => {
                let output_buf = unsafe { dev.alloc::<f32>(rows * cols)? };
                let (s_ptr, _s_guard) = crate::utils::slice_ptr(
                    s_s.as_cuda_slice::<f32>()?,
                    scales.layout().start_offset(),
                );
                let (b_ptr, _b_guard) = crate::utils::slice_ptr(
                    b_s.as_cuda_slice::<f32>()?,
                    biases.layout().start_offset(),
                );
                let (out_ptr, out_guard) = output_buf.device_ptr(output_buf.stream());

                unsafe {
                    match (bits, group_size) {
                        (2, 32) => ffi::afq_dequantize_2bit_gs32_f32(
                            wq_ptr as *const u32,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            rows as i32,
                            cols as i32,
                        ),
                        (2, 64) => ffi::afq_dequantize_2bit_gs64_f32(
                            wq_ptr as *const u32,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            rows as i32,
                            cols as i32,
                        ),
                        (2, 128) => ffi::afq_dequantize_2bit_gs128_f32(
                            wq_ptr as *const u32,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            rows as i32,
                            cols as i32,
                        ),
                        (3, 32) => ffi::afq_dequantize_3bit_gs32_f32(
                            wq_ptr as *const u8,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            rows as i32,
                            cols as i32,
                        ),
                        (3, 64) => ffi::afq_dequantize_3bit_gs64_f32(
                            wq_ptr as *const u8,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            rows as i32,
                            cols as i32,
                        ),
                        (3, 128) => ffi::afq_dequantize_3bit_gs128_f32(
                            wq_ptr as *const u8,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            rows as i32,
                            cols as i32,
                        ),
                        (4, 32) => ffi::afq_dequantize_4bit_gs32_f32(
                            wq_ptr as *const u32,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            rows as i32,
                            cols as i32,
                        ),
                        (4, 64) => ffi::afq_dequantize_4bit_gs64_f32(
                            wq_ptr as *const u32,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            rows as i32,
                            cols as i32,
                        ),
                        (4, 128) => ffi::afq_dequantize_4bit_gs128_f32(
                            wq_ptr as *const u32,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            rows as i32,
                            cols as i32,
                        ),
                        (6, 32) => ffi::afq_dequantize_6bit_gs32_f32(
                            wq_ptr as *const u8,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            rows as i32,
                            cols as i32,
                        ),
                        (6, 64) => ffi::afq_dequantize_6bit_gs64_f32(
                            wq_ptr as *const u8,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            rows as i32,
                            cols as i32,
                        ),
                        (6, 128) => ffi::afq_dequantize_6bit_gs128_f32(
                            wq_ptr as *const u8,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            rows as i32,
                            cols as i32,
                        ),
                        (8, 32) => ffi::afq_dequantize_8bit_gs32_f32(
                            wq_ptr as *const u32,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            rows as i32,
                            cols as i32,
                        ),
                        (8, 64) => ffi::afq_dequantize_8bit_gs64_f32(
                            wq_ptr as *const u32,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            rows as i32,
                            cols as i32,
                        ),
                        (8, 128) => ffi::afq_dequantize_8bit_gs128_f32(
                            wq_ptr as *const u32,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            rows as i32,
                            cols as i32,
                        ),
                        _ => inference_tensor::bail!(
                            "Unsupported bits/group_size combination: {bits}/{group_size}"
                        ),
                    }
                }
                drop(out_guard);

                let output_storage = CudaStorage::wrap_cuda_slice(output_buf, dev.clone());
                let output = Tensor::from((
                    Storage::Cuda(output_storage),
                    inference_tensor::Shape::from(out_shape),
                ));
                Ok(output)
            }
            DType::BF16 => {
                let output_buf = unsafe { dev.alloc::<bf16>(rows * cols)? };
                let (s_ptr, _s_guard) = crate::utils::slice_ptr(
                    s_s.as_cuda_slice::<bf16>()?,
                    scales.layout().start_offset(),
                );
                let (b_ptr, _b_guard) = crate::utils::slice_ptr(
                    b_s.as_cuda_slice::<bf16>()?,
                    biases.layout().start_offset(),
                );
                let (out_ptr, out_guard) = output_buf.device_ptr(output_buf.stream());

                unsafe {
                    match (bits, group_size) {
                        (2, 32) => ffi::afq_dequantize_2bit_gs32_bf16(
                            wq_ptr as *const u32,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            rows as i32,
                            cols as i32,
                        ),
                        (2, 64) => ffi::afq_dequantize_2bit_gs64_bf16(
                            wq_ptr as *const u32,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            rows as i32,
                            cols as i32,
                        ),
                        (2, 128) => ffi::afq_dequantize_2bit_gs128_bf16(
                            wq_ptr as *const u32,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            rows as i32,
                            cols as i32,
                        ),
                        (3, 32) => ffi::afq_dequantize_3bit_gs32_bf16(
                            wq_ptr as *const u8,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            rows as i32,
                            cols as i32,
                        ),
                        (3, 64) => ffi::afq_dequantize_3bit_gs64_bf16(
                            wq_ptr as *const u8,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            rows as i32,
                            cols as i32,
                        ),
                        (3, 128) => ffi::afq_dequantize_3bit_gs128_bf16(
                            wq_ptr as *const u8,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            rows as i32,
                            cols as i32,
                        ),
                        (4, 32) => ffi::afq_dequantize_4bit_gs32_bf16(
                            wq_ptr as *const u32,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            rows as i32,
                            cols as i32,
                        ),
                        (4, 64) => ffi::afq_dequantize_4bit_gs64_bf16(
                            wq_ptr as *const u32,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            rows as i32,
                            cols as i32,
                        ),
                        (4, 128) => ffi::afq_dequantize_4bit_gs128_bf16(
                            wq_ptr as *const u32,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            rows as i32,
                            cols as i32,
                        ),
                        (6, 32) => ffi::afq_dequantize_6bit_gs32_bf16(
                            wq_ptr as *const u8,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            rows as i32,
                            cols as i32,
                        ),
                        (6, 64) => ffi::afq_dequantize_6bit_gs64_bf16(
                            wq_ptr as *const u8,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            rows as i32,
                            cols as i32,
                        ),
                        (6, 128) => ffi::afq_dequantize_6bit_gs128_bf16(
                            wq_ptr as *const u8,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            rows as i32,
                            cols as i32,
                        ),
                        (8, 32) => ffi::afq_dequantize_8bit_gs32_bf16(
                            wq_ptr as *const u32,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            rows as i32,
                            cols as i32,
                        ),
                        (8, 64) => ffi::afq_dequantize_8bit_gs64_bf16(
                            wq_ptr as *const u32,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            rows as i32,
                            cols as i32,
                        ),
                        (8, 128) => ffi::afq_dequantize_8bit_gs128_bf16(
                            wq_ptr as *const u32,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            rows as i32,
                            cols as i32,
                        ),
                        _ => inference_tensor::bail!(
                            "Unsupported bits/group_size combination: {bits}/{group_size}"
                        ),
                    }
                }
                drop(out_guard);

                let output_storage = CudaStorage::wrap_cuda_slice(output_buf, dev.clone());
                let output = Tensor::from((
                    Storage::Cuda(output_storage),
                    inference_tensor::Shape::from(out_shape),
                ));
                Ok(output)
            }
            other => {
                inference_tensor::bail!("Unsupported dtype for AFQ CUDA dequantization: {other:?}")
            }
        }
    }

    /// CUDA-accelerated AFQ fused matmul
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn afq_mm_op(
        x: &Tensor,
        w: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        _lhs_indices: Option<&Tensor>,
        _rhs_indices: Option<&Tensor>,
        group_size: usize,
        bits: usize,
        transpose: bool,
    ) -> Result<Tensor> {
        // For indexed matmul, fall back to dequantize + matmul for now
        if _lhs_indices.is_some() || _rhs_indices.is_some() {
            let w_dequant =
                afq_dequantize_op(w, scales, biases, group_size, bits)?.to_dtype(x.dtype())?;
            return if transpose {
                x.broadcast_matmul(&w_dequant.t()?)
            } else {
                x.broadcast_matmul(&w_dequant)
            };
        }

        if !transpose {
            // Non-transposed matmul: fall back to dequantize + matmul
            let w_dequant =
                afq_dequantize_op(w, scales, biases, group_size, bits)?.to_dtype(x.dtype())?;
            return x.broadcast_matmul(&w_dequant);
        }

        // Transposed case: y = x @ W^T
        // x: [M, K], W: [N, K], y: [M, N]
        let dev = crate::utils::get_cuda_device(x)?;

        let x_rank = x.rank();
        let (m, k) = (
            x.dims().iter().take(x_rank - 1).product::<usize>(),
            x.dim(D::Minus1)?,
        );
        let n = w.dim(D::Minus2)?;
        // Calculate actual_k from scales tensor (works for all bit widths)
        let groups_per_row = scales.dim(D::Minus1)?;
        let actual_k = groups_per_row * group_size;

        if k != actual_k {
            inference_tensor::bail!(
                "x inner dim ({k}) does not match w inner dim ({actual_k}) for transposed matmul"
            );
        }

        let out_shape: Vec<usize> = {
            let mut s = x.dims().to_vec();
            *s.last_mut().unwrap() = n;
            s
        };

        let (x_s, _) = x.storage_and_layout();
        let Storage::Cuda(x_s) = &*x_s else {
            inference_tensor::bail!("Expected CUDA storage");
        };
        let (w_s, _) = w.storage_and_layout();
        let Storage::Cuda(w_s) = &*w_s else {
            inference_tensor::bail!("Expected CUDA storage");
        };
        let (s_s, _) = scales.storage_and_layout();
        let Storage::Cuda(s_s) = &*s_s else {
            inference_tensor::bail!("Expected CUDA storage");
        };
        let (b_s, _) = biases.storage_and_layout();
        let Storage::Cuda(b_s) = &*b_s else {
            inference_tensor::bail!("Expected CUDA storage");
        };

        let (wq_ptr, _wq_guard) =
            crate::utils::slice_ptr(w_s.as_cuda_slice::<u32>()?, w.layout().start_offset());

        match x.dtype() {
            DType::F16 => {
                let output_buf = unsafe { dev.alloc::<f16>(m * n)? };
                let (x_ptr, _x_guard) =
                    crate::utils::slice_ptr(x_s.as_cuda_slice::<f16>()?, x.layout().start_offset());
                let (s_ptr, _s_guard) = crate::utils::slice_ptr(
                    s_s.as_cuda_slice::<f16>()?,
                    scales.layout().start_offset(),
                );
                let (b_ptr, _b_guard) = crate::utils::slice_ptr(
                    b_s.as_cuda_slice::<f16>()?,
                    biases.layout().start_offset(),
                );
                let (out_ptr, out_guard) = output_buf.device_ptr(output_buf.stream());

                // Use QMV kernel for fused quantized matmul
                unsafe {
                    match (bits, group_size) {
                        (2, 32) => ffi::afq_qmv_2bit_gs32_f16(
                            x_ptr as *const f16,
                            wq_ptr as *const u32,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (2, 64) => ffi::afq_qmv_2bit_gs64_f16(
                            x_ptr as *const f16,
                            wq_ptr as *const u32,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (2, 128) => ffi::afq_qmv_2bit_gs128_f16(
                            x_ptr as *const f16,
                            wq_ptr as *const u32,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (3, 32) => ffi::afq_qmv_3bit_gs32_f16(
                            x_ptr as *const f16,
                            wq_ptr as *const u8,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (3, 64) => ffi::afq_qmv_3bit_gs64_f16(
                            x_ptr as *const f16,
                            wq_ptr as *const u8,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (3, 128) => ffi::afq_qmv_3bit_gs128_f16(
                            x_ptr as *const f16,
                            wq_ptr as *const u8,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (4, 32) => ffi::afq_qmv_4bit_gs32_f16(
                            x_ptr as *const f16,
                            wq_ptr as *const u32,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (4, 64) => ffi::afq_qmv_4bit_gs64_f16(
                            x_ptr as *const f16,
                            wq_ptr as *const u32,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (4, 128) => ffi::afq_qmv_4bit_gs128_f16(
                            x_ptr as *const f16,
                            wq_ptr as *const u32,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (6, 32) => ffi::afq_qmv_6bit_gs32_f16(
                            x_ptr as *const f16,
                            wq_ptr as *const u8,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (6, 64) => ffi::afq_qmv_6bit_gs64_f16(
                            x_ptr as *const f16,
                            wq_ptr as *const u8,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (6, 128) => ffi::afq_qmv_6bit_gs128_f16(
                            x_ptr as *const f16,
                            wq_ptr as *const u8,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (8, 32) => ffi::afq_qmv_8bit_gs32_f16(
                            x_ptr as *const f16,
                            wq_ptr as *const u32,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (8, 64) => ffi::afq_qmv_8bit_gs64_f16(
                            x_ptr as *const f16,
                            wq_ptr as *const u32,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (8, 128) => ffi::afq_qmv_8bit_gs128_f16(
                            x_ptr as *const f16,
                            wq_ptr as *const u32,
                            s_ptr as *const f16,
                            b_ptr as *const f16,
                            out_ptr as *mut f16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        _ => inference_tensor::bail!(
                            "Unsupported bits/group_size combination: {bits}/{group_size}"
                        ),
                    }
                }
                drop(out_guard);

                let output_storage = CudaStorage::wrap_cuda_slice(output_buf, dev.clone());
                let output = Tensor::from((
                    Storage::Cuda(output_storage),
                    inference_tensor::Shape::from(out_shape),
                ));
                Ok(output)
            }
            DType::F32 => {
                let output_buf = unsafe { dev.alloc::<f32>(m * n)? };
                let (x_ptr, _x_guard) =
                    crate::utils::slice_ptr(x_s.as_cuda_slice::<f32>()?, x.layout().start_offset());
                let (s_ptr, _s_guard) = crate::utils::slice_ptr(
                    s_s.as_cuda_slice::<f32>()?,
                    scales.layout().start_offset(),
                );
                let (b_ptr, _b_guard) = crate::utils::slice_ptr(
                    b_s.as_cuda_slice::<f32>()?,
                    biases.layout().start_offset(),
                );
                let (out_ptr, out_guard) = output_buf.device_ptr(output_buf.stream());

                unsafe {
                    match (bits, group_size) {
                        (2, 32) => ffi::afq_qmv_2bit_gs32_f32(
                            x_ptr as *const f32,
                            wq_ptr as *const u32,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (2, 64) => ffi::afq_qmv_2bit_gs64_f32(
                            x_ptr as *const f32,
                            wq_ptr as *const u32,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (2, 128) => ffi::afq_qmv_2bit_gs128_f32(
                            x_ptr as *const f32,
                            wq_ptr as *const u32,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (3, 32) => ffi::afq_qmv_3bit_gs32_f32(
                            x_ptr as *const f32,
                            wq_ptr as *const u8,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (3, 64) => ffi::afq_qmv_3bit_gs64_f32(
                            x_ptr as *const f32,
                            wq_ptr as *const u8,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (3, 128) => ffi::afq_qmv_3bit_gs128_f32(
                            x_ptr as *const f32,
                            wq_ptr as *const u8,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (4, 32) => ffi::afq_qmv_4bit_gs32_f32(
                            x_ptr as *const f32,
                            wq_ptr as *const u32,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (4, 64) => ffi::afq_qmv_4bit_gs64_f32(
                            x_ptr as *const f32,
                            wq_ptr as *const u32,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (4, 128) => ffi::afq_qmv_4bit_gs128_f32(
                            x_ptr as *const f32,
                            wq_ptr as *const u32,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (6, 32) => ffi::afq_qmv_6bit_gs32_f32(
                            x_ptr as *const f32,
                            wq_ptr as *const u8,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (6, 64) => ffi::afq_qmv_6bit_gs64_f32(
                            x_ptr as *const f32,
                            wq_ptr as *const u8,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (6, 128) => ffi::afq_qmv_6bit_gs128_f32(
                            x_ptr as *const f32,
                            wq_ptr as *const u8,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (8, 32) => ffi::afq_qmv_8bit_gs32_f32(
                            x_ptr as *const f32,
                            wq_ptr as *const u32,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (8, 64) => ffi::afq_qmv_8bit_gs64_f32(
                            x_ptr as *const f32,
                            wq_ptr as *const u32,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (8, 128) => ffi::afq_qmv_8bit_gs128_f32(
                            x_ptr as *const f32,
                            wq_ptr as *const u32,
                            s_ptr as *const f32,
                            b_ptr as *const f32,
                            out_ptr as *mut f32,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        _ => inference_tensor::bail!(
                            "Unsupported bits/group_size combination: {bits}/{group_size}"
                        ),
                    }
                }
                drop(out_guard);

                let output_storage = CudaStorage::wrap_cuda_slice(output_buf, dev.clone());
                let output = Tensor::from((
                    Storage::Cuda(output_storage),
                    inference_tensor::Shape::from(out_shape),
                ));
                Ok(output)
            }
            DType::BF16 => {
                let output_buf = unsafe { dev.alloc::<bf16>(m * n)? };
                let (x_ptr, _x_guard) = crate::utils::slice_ptr(
                    x_s.as_cuda_slice::<bf16>()?,
                    x.layout().start_offset(),
                );
                let (s_ptr, _s_guard) = crate::utils::slice_ptr(
                    s_s.as_cuda_slice::<bf16>()?,
                    scales.layout().start_offset(),
                );
                let (b_ptr, _b_guard) = crate::utils::slice_ptr(
                    b_s.as_cuda_slice::<bf16>()?,
                    biases.layout().start_offset(),
                );
                let (out_ptr, out_guard) = output_buf.device_ptr(output_buf.stream());

                // Use QMV kernel for fused quantized matmul
                unsafe {
                    match (bits, group_size) {
                        (2, 32) => ffi::afq_qmv_2bit_gs32_bf16(
                            x_ptr as *const bf16,
                            wq_ptr as *const u32,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (2, 64) => ffi::afq_qmv_2bit_gs64_bf16(
                            x_ptr as *const bf16,
                            wq_ptr as *const u32,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (2, 128) => ffi::afq_qmv_2bit_gs128_bf16(
                            x_ptr as *const bf16,
                            wq_ptr as *const u32,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (3, 32) => ffi::afq_qmv_3bit_gs32_bf16(
                            x_ptr as *const bf16,
                            wq_ptr as *const u8,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (3, 64) => ffi::afq_qmv_3bit_gs64_bf16(
                            x_ptr as *const bf16,
                            wq_ptr as *const u8,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (3, 128) => ffi::afq_qmv_3bit_gs128_bf16(
                            x_ptr as *const bf16,
                            wq_ptr as *const u8,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (4, 32) => ffi::afq_qmv_4bit_gs32_bf16(
                            x_ptr as *const bf16,
                            wq_ptr as *const u32,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (4, 64) => ffi::afq_qmv_4bit_gs64_bf16(
                            x_ptr as *const bf16,
                            wq_ptr as *const u32,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (4, 128) => ffi::afq_qmv_4bit_gs128_bf16(
                            x_ptr as *const bf16,
                            wq_ptr as *const u32,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (6, 32) => ffi::afq_qmv_6bit_gs32_bf16(
                            x_ptr as *const bf16,
                            wq_ptr as *const u8,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (6, 64) => ffi::afq_qmv_6bit_gs64_bf16(
                            x_ptr as *const bf16,
                            wq_ptr as *const u8,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (6, 128) => ffi::afq_qmv_6bit_gs128_bf16(
                            x_ptr as *const bf16,
                            wq_ptr as *const u8,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (8, 32) => ffi::afq_qmv_8bit_gs32_bf16(
                            x_ptr as *const bf16,
                            wq_ptr as *const u32,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (8, 64) => ffi::afq_qmv_8bit_gs64_bf16(
                            x_ptr as *const bf16,
                            wq_ptr as *const u32,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        (8, 128) => ffi::afq_qmv_8bit_gs128_bf16(
                            x_ptr as *const bf16,
                            wq_ptr as *const u32,
                            s_ptr as *const bf16,
                            b_ptr as *const bf16,
                            out_ptr as *mut bf16,
                            m as i32,
                            n as i32,
                            k as i32,
                        ),
                        _ => inference_tensor::bail!(
                            "Unsupported bits/group_size combination: {bits}/{group_size}"
                        ),
                    }
                }
                drop(out_guard);

                let output_storage = CudaStorage::wrap_cuda_slice(output_buf, dev.clone());
                let output = Tensor::from((
                    Storage::Cuda(output_storage),
                    inference_tensor::Shape::from(out_shape),
                ));
                Ok(output)
            }
            other => inference_tensor::bail!("Unsupported dtype for AFQ CUDA matmul: {other:?}"),
        }
    }
}
