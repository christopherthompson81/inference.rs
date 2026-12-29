//! Tensor ops.
//!

#[cfg(feature = "metal")]
use crate::DType;
use crate::{CpuStorage, D, Layout, Result, Shape, Tensor};
use rayon::prelude::*;

/// Applies the softmax function to the input tensor, rescaling the element so that elements on
/// a slice of fixed index on dimension `dim` are between 0 and 1 and sum to 1.
///
/// ```rust
/// use inference_tensor::{Tensor, Device};
/// let a = Tensor::new(&[[0f32, 1., 0., 1.], [-2., 2., 3., -3.]], &Device::Cpu)?;
/// let a = inference_tensor::nn::ops::softmax(&a, 1)?;
/// let expected = Tensor::new(
///     &[[0.1345f32, 0.3655, 0.1345, 0.3655], [0.0049, 0.2671, 0.7262, 0.0018]],
///     &Device::Cpu,
/// )?;
/// assert!((a - expected)?.abs()?.max_all()?.to_scalar::<f32>()? < 1e-4);
/// # Ok::<(), inference_tensor::Error>(())
/// ```
pub fn softmax<D: crate::shape::Dim>(xs: &Tensor, dim: D) -> Result<Tensor> {
    let dim = dim.to_index(xs.shape(), "softmax")?;
    if xs.is_exact_half() {
        return softmax(&xs.to_dtype(crate::DType::F32)?, dim)?.to_dtype(xs.dtype());
    }
    let max = xs.max_keepdim(dim)?;
    let diff = xs.broadcast_sub(&max)?;
    let num = diff.exp()?;
    let den = num.sum_keepdim(dim)?;
    num.broadcast_div(&den)
}

pub fn log_softmax<D: crate::shape::Dim>(xs: &Tensor, d: D) -> Result<Tensor> {
    let d = d.to_index(xs.shape(), "log-softmax")?;
    if xs.is_exact_half() {
        return log_softmax(&xs.to_dtype(crate::DType::F32)?, d)?.to_dtype(xs.dtype());
    }
    let max = xs.max_keepdim(d)?;
    let diff = xs.broadcast_sub(&max)?;
    let sum_exp = diff.exp()?.sum_keepdim(d)?;
    let log_sm = diff.broadcast_sub(&sum_exp.log()?)?;
    Ok(log_sm)
}

pub fn silu(xs: &Tensor) -> Result<Tensor> {
    xs.silu()
}

/// `relu(xs)^2`, one pass on Vulkan.
pub fn relu_sqr(xs: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "vulkan")]
    if xs.device().is_vulkan()
        && let Some(out) = crate::vulkan_backend::relu_sqr(xs)?
    {
        return Ok(out);
    }
    xs.relu()?.sqr()
}

pub fn swiglu(xs: &Tensor) -> Result<Tensor> {
    let xs = xs.chunk(2, D::Minus1)?;
    &xs[0].silu()? * &xs[1]
}

struct Sigmoid;

impl crate::CustomOp1 for Sigmoid {
    fn name(&self) -> &'static str {
        "sigmoid"
    }

    fn vulkan_fwd(
        &self,
        storage: &crate::VulkanStorage,
        layout: &Layout,
    ) -> Result<Option<(crate::VulkanStorage, Shape)>> {
        #[cfg(feature = "vulkan")]
        return crate::vulkan_backend::sigmoid(storage, layout);
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = (storage, layout);
            Ok(None)
        }
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        use crate::backend::BackendStorage;

        fn fwd<T: num_traits::Float>(v: T) -> T {
            (v.neg().exp() + T::one()).recip()
        }

        fn fwd_f32(v: f32) -> f32 {
            1.0 / (1.0 + crate::cpu::erf::fast_exp(-v))
        }

        // FIXME: using `crate::map_dtype` causes compilation errors.
        // half precision rounds once from f32, as the CUDA kernels and torch do
        let storage = match storage {
            CpuStorage::BF16(slice) => {
                CpuStorage::BF16(crate::cpu_backend::unary_map(slice, layout, |v| {
                    half::bf16::from_f32(fwd(v.to_f32()))
                }))
            }
            CpuStorage::F16(slice) => {
                CpuStorage::F16(crate::cpu_backend::unary_map(slice, layout, |v| {
                    half::f16::from_f32(fwd(v.to_f32()))
                }))
            }
            CpuStorage::F32(slice) => {
                // over the pool's threads where long (a conformer's GLU gates, 7.7M a layer, had run on one)
                CpuStorage::F32(crate::cpu_backend::unary_map_vec_par(
                    slice,
                    layout,
                    fwd_f32,
                    |xs, ys| {
                        for (x, y) in xs.iter().zip(ys.iter_mut()) {
                            *y = fwd_f32(*x);
                        }
                    },
                ))
            }
            CpuStorage::F64(slice) => {
                CpuStorage::F64(crate::cpu_backend::unary_map(slice, layout, fwd))
            }
            _ => Err(crate::Error::UnsupportedDTypeForOp(
                storage.dtype(),
                self.name(),
            ))?,
        };
        Ok((storage, layout.shape().clone()))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        storage: &crate::CudaStorage,
        layout: &Layout,
    ) -> Result<(crate::CudaStorage, Shape)> {
        use crate::backend::BackendStorage;
        use crate::cuda_backend::SlicePtrOrNull;
        use crate::cuda_backend::cudarc::driver::{
            CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg, ValidAsZeroBits,
        };
        use crate::cuda_backend::{Map1, WrapErr, kernel_name, kernels};
        use crate::{CudaDevice, WithDType};

        struct S;
        impl Map1 for S {
            fn f<T: DeviceRepr + WithDType + ValidAsZeroBits>(
                &self,
                src: &CudaSlice<T>,
                dev: &CudaDevice,
                layout: &Layout,
            ) -> Result<CudaSlice<T>> {
                let shape = layout.shape();
                let dims = shape.dims();
                let el_count = shape.elem_count();
                let cfg = LaunchConfig::for_num_elems(el_count as u32);
                let ds = SlicePtrOrNull::params_from_layout(dev, layout)?;
                let src = &src.slice(layout.start_offset()..);
                let func = dev.get_or_load_func(&kernel_name::<T>("usigmoid"), &kernels::UNARY)?;
                // SAFETY: Set later by running the kernel.
                let out = unsafe { dev.alloc::<T>(el_count)? };

                let mut builder = func.builder();
                crate::builder_arg!(builder, el_count, dims.len());
                ds.builder_arg(&mut builder);
                builder.arg(src);
                builder.arg(&out);
                // SAFETY: ffi.
                unsafe { builder.launch(cfg) }.w()?;
                Ok(out)
            }
        }

        let dev = storage.device();
        let slice = S.map(&storage.slice, dev, layout)?;
        let dst = crate::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, layout.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        storage: &crate::MetalStorage,
        layout: &Layout,
    ) -> Result<(crate::MetalStorage, Shape)> {
        use crate::MetalError;
        use crate::backend::BackendStorage;
        let device = storage.device();
        let dtype = storage.dtype();
        let shape = layout.shape();
        let el_count = shape.elem_count();
        let buffer = device
            .new_buffer_builder()
            .with_size_for(el_count, dtype)
            .with_label("sigmoid")
            .build()?;
        let encoder = device.command_encoder()?;
        encoder.set_label("sigmoid");
        let src = candle_metal_kernels::BufferOffset {
            buffer: storage.buffer(),
            offset_in_bytes: layout.start_offset() * storage.dtype().size_in_bytes(),
        };

        if layout.is_contiguous() {
            use candle_metal_kernels::unary::contiguous;
            let kernel_name = match dtype {
                DType::F16 => contiguous::sigmoid::HALF,
                DType::F32 => contiguous::sigmoid::FLOAT,
                DType::BF16 => contiguous::sigmoid::BFLOAT,
                dtype => {
                    crate::bail!("Metal contiguous unary sigmoid {dtype:?} not implemented")
                }
            };
            candle_metal_kernels::call_unary_contiguous(
                device.metal_device(),
                &encoder,
                device.kernels(),
                kernel_name,
                dtype.size_in_bytes(),
                el_count,
                src,
                &buffer,
            )
            .map_err(MetalError::from)?;
        } else {
            use candle_metal_kernels::unary::strided;
            let kernel_name = match dtype {
                DType::F16 => strided::sigmoid::HALF,
                DType::F32 => strided::sigmoid::FLOAT,
                DType::BF16 => strided::sigmoid::BFLOAT,
                dtype => {
                    crate::bail!("Metal strided unary sigmoid {dtype:?} not implemented")
                }
            };
            let dst = candle_metal_kernels::BufferOffset::zero_offset(&buffer);
            candle_metal_kernels::call_unary_strided(
                device.metal_device(),
                &encoder,
                device.kernels(),
                kernel_name,
                layout.dims(),
                src,
                layout.stride(),
                dst,
            )
            .map_err(MetalError::from)?;
        }

        let new_storage = crate::MetalStorage::new(buffer, device.clone(), el_count, dtype);
        Ok((new_storage, layout.shape().clone()))
    }

    fn bwd(&self, _arg: &Tensor, res: &Tensor, grad_res: &Tensor) -> Result<Option<Tensor>> {
        // d/dx sigmoid(x) = (1 - sigmoid(x)) * sigmoid(x)
        let d_dx_sigmoid = res.ones_like()?.sub(res)?.mul(res)?;
        Ok(Some(grad_res.mul(&d_dx_sigmoid)?))
    }
}

pub fn sigmoid(xs: &Tensor) -> Result<Tensor> {
    xs.apply_op1(Sigmoid)
}

pub fn hard_sigmoid(xs: &Tensor) -> Result<Tensor> {
    // TODO: Should we have a specialized op for this?
    ((xs + 3.0)? / 6.0)?.clamp(0f32, 1f32)
}

pub fn mish(xs: &Tensor) -> Result<Tensor> {
    xs * (1.0 + xs.exp()?)?.log()?.tanh()
}

pub fn leaky_relu(xs: &Tensor, negative_slope: f64) -> Result<Tensor> {
    let zeros = xs.zeros_like()?;
    xs.maximum(&zeros)? + xs.minimum(&zeros)? * negative_slope
}

pub fn dropout(xs: &Tensor, drop_p: f32) -> Result<Tensor> {
    // This implementation is inefficient as it stores the full mask for the backward pass.
    // Instead we could just store the seed and have a specialized kernel that would both
    // generate the random mask and apply it.
    // Another easier optimization would be to be able to generate boolean mask using just a bit of
    // entropy per element rather than generating a full float per element.
    if !(0. ..1.).contains(&drop_p) {
        crate::bail!("dropout probability has to be in [0, 1), got {drop_p}")
    }
    let rand = Tensor::rand(0f32, 1f32, xs.shape(), xs.device())?;
    let scale = 1.0 / (1.0 - drop_p as f64);
    let drop_p = Tensor::new(drop_p, xs.device())?.broadcast_as(xs.shape())?;
    let mask = (rand.ge(&drop_p)?.to_dtype(xs.dtype())? * scale)?;
    xs * mask
}

#[derive(Clone, Debug)]
pub struct Dropout {
    drop_p: f32,
}

impl Dropout {
    pub fn new(drop_p: f32) -> Dropout {
        Self { drop_p }
    }

    pub fn forward(&self, xs: &Tensor, train: bool) -> Result<Tensor> {
        if train {
            dropout(xs, self.drop_p)
        } else {
            Ok(xs.clone())
        }
    }
}

impl crate::ModuleT for Dropout {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Result<Tensor> {
        self.forward(xs, train)
    }
}

// rows up to this many columns take one block; longer ones split into chunks of it across blocks
#[cfg(feature = "cuda")]
const SOFTMAX_CHUNK: usize = 4096;
#[cfg(feature = "cuda")]
const SOFTMAX_BLOCK: usize = 1024;
#[cfg(feature = "cuda")]
const SOFTMAX_SPLIT_BLOCK: usize = 512;

struct SoftmaxLastDim;

impl crate::CustomOp1 for SoftmaxLastDim {
    fn name(&self) -> &'static str {
        "softmax-last-dim"
    }

    fn vulkan_fwd(
        &self,
        storage: &crate::VulkanStorage,
        layout: &Layout,
    ) -> Result<Option<(crate::VulkanStorage, Shape)>> {
        #[cfg(feature = "vulkan")]
        return crate::vulkan_backend::rows(
            storage,
            layout,
            None,
            None,
            inference_vulkan::RowOp::Softmax,
            0.0,
        );
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = (storage, layout);
            Ok(None)
        }
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        if let Some((xs, l)) = storage.widened_if_exact(layout) {
            let (out, shape) = self.cpu_fwd(&xs, &l)?;
            return Ok((
                out.narrowed(crate::backend::BackendStorage::dtype(storage))?,
                shape,
            ));
        }
        fn softmax<T: crate::WithDType + num_traits::Float>(
            src: &[T],
            layout: &Layout,
            exp: impl Fn(T) -> T + Sync,
        ) -> Result<(CpuStorage, Shape)> {
            let src = match layout.contiguous_offsets() {
                None => crate::bail!("input has to be contiguous"),
                Some((o1, o2)) => &src[o1..o2],
            };
            let el_count = layout.shape().elem_count();
            let dims = layout.shape().dims();
            let dim_m1 = dims[dims.len() - 1];
            // each row is written whole before a read, so not zeroed first (one thread zeroing it held the rest)
            let mut dst = Vec::with_capacity(el_count);
            // SAFETY: T is plain old data, as alloc_uninit takes it
            #[allow(clippy::uninit_vec)]
            unsafe {
                dst.set_len(el_count)
            };
            src.par_chunks(dim_m1)
                .zip(dst.par_chunks_mut(dim_m1))
                .for_each(|(src, dst)| {
                    let mut max = T::neg_infinity();
                    unsafe { T::vec_reduce_max(src.as_ptr(), &mut max, dim_m1) };
                    for (s, d) in src.iter().zip(dst.iter_mut()) {
                        *d = exp(*s - max);
                    }
                    let mut sum_exp = T::zero();
                    unsafe { T::vec_reduce_sum(dst.as_ptr(), &mut sum_exp, dim_m1) };
                    for d in dst.iter_mut() {
                        *d /= sum_exp
                    }
                });
            let storage = crate::WithDType::to_cpu_storage_owned(dst);
            Ok((storage, Shape::from_dims(dims)))
        }

        match storage {
            CpuStorage::BF16(slice) => softmax::<half::bf16>(slice, layout, num_traits::Float::exp),
            CpuStorage::F16(slice) => softmax::<half::f16>(slice, layout, num_traits::Float::exp),
            // Cephes' exp (~1e-7 relative), inlined (the generic closure), vectorizes where libm's is a call an
            // element: a 10-minute diarization 14.6-15.2 -> 14.1-14.4 s on an i7-10700K
            CpuStorage::F32(slice) => softmax::<f32>(slice, layout, crate::cpu::erf::fast_exp),
            CpuStorage::F64(slice) => softmax::<f64>(slice, layout, f64::exp),
            _ => crate::bail!("unsupported dtype for softmax {:?}", storage),
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        storage: &crate::CudaStorage,
        layout: &Layout,
    ) -> Result<(crate::CudaStorage, Shape)> {
        use crate::cuda_backend::cudarc::driver::{
            CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg,
        };
        use crate::cuda_backend::{MAX_GRID_YZ, Map1, WrapErr, kernel_name, kernels};
        use crate::{CudaDevice, WithDType};

        // a row past one chunk: a (max, sum) a chunk in the kernels' accumulator `A`, then a write combining its row's
        fn softmax_split<T: DeviceRepr + WithDType, A: DeviceRepr>(
            dev: &CudaDevice,
            src: &crate::cuda_backend::cudarc::driver::CudaView<'_, T>,
            dst: &crate::cuda_backend::cudarc::driver::CudaView<'_, T>,
            cfg: LaunchConfig,
            cols: i32,
        ) -> Result<()> {
            let chunk = SOFTMAX_CHUNK as i32;
            let pairs = (cfg.grid_dim.0 * cfg.grid_dim.1 * 2) as usize;
            // SAFETY: the stats kernel writes every pair.
            let stats = unsafe { dev.alloc::<A>(pairs)? };
            let func =
                dev.get_or_load_func(&kernel_name::<T>("softmax_stats"), &kernels::REDUCE)?;
            let mut builder = func.builder();
            builder.arg(src);
            builder.arg(&stats);
            builder.arg(&cols);
            builder.arg(&chunk);
            // SAFETY: ffi.
            unsafe { builder.launch(cfg) }.w()?;
            let func =
                dev.get_or_load_func(&kernel_name::<T>("softmax_write"), &kernels::REDUCE)?;
            let mut builder = func.builder();
            builder.arg(src);
            builder.arg(&stats);
            builder.arg(dst);
            builder.arg(&cols);
            builder.arg(&chunk);
            // SAFETY: ffi.
            unsafe { builder.launch(cfg) }.w()?;
            Ok(())
        }

        struct S;
        impl Map1 for S {
            fn f<T: DeviceRepr + WithDType>(
                &self,
                src: &CudaSlice<T>,
                dev: &CudaDevice,
                layout: &Layout,
            ) -> Result<CudaSlice<T>> {
                let src = match layout.contiguous_offsets() {
                    None => crate::bail!("input has to be contiguous"),
                    Some((o1, o2)) => src.slice(o1..o2),
                };
                let el = layout.shape().elem_count();
                let dims = layout.shape().dims();
                let n_cols = dims[dims.len() - 1];
                // SAFETY: Set later by running the kernel.
                let dst = unsafe { dev.alloc::<T>(el)? };
                if el == 0 {
                    return Ok(dst);
                }
                let n_rows = u32::try_from(el / n_cols).map_err(crate::Error::wrap)?;
                let cols = i32::try_from(n_cols).map_err(crate::Error::wrap)?;
                if n_cols <= SOFTMAX_CHUNK {
                    let cfg = LaunchConfig {
                        grid_dim: (n_rows, 1, 1),
                        block_dim: (n_cols.next_multiple_of(32).min(SOFTMAX_BLOCK) as u32, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let func =
                        dev.get_or_load_func(&kernel_name::<T>("softmax"), &kernels::REDUCE)?;
                    let mut builder = func.builder();
                    builder.arg(&src);
                    builder.arg(&dst);
                    builder.arg(&cols);
                    // SAFETY: ffi.
                    unsafe { builder.launch(cfg) }.w()?;
                    return Ok(dst);
                }
                let chunks = n_cols.div_ceil(SOFTMAX_CHUNK);
                // a vision tower's rows, its heads by its patches, can outgrow one grid
                for start in (0..el).step_by(MAX_GRID_YZ * n_cols) {
                    let end = el.min(start + MAX_GRID_YZ * n_cols);
                    let cfg = LaunchConfig {
                        grid_dim: (chunks as u32, ((end - start) / n_cols) as u32, 1),
                        block_dim: (SOFTMAX_SPLIT_BLOCK as u32, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let (src, dst) = (src.slice(start..end), dst.slice(start..end));
                    if T::DTYPE == crate::DType::F64 {
                        softmax_split::<T, f64>(dev, &src, &dst, cfg, cols)?;
                    } else {
                        softmax_split::<T, f32>(dev, &src, &dst, cfg, cols)?;
                    }
                }
                Ok(dst)
            }
        }

        use crate::backend::BackendStorage;
        let dev = storage.device();
        let slice = S.map(&storage.slice, dev, layout)?;
        let dst = crate::cuda_backend::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, layout.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        storage: &crate::MetalStorage,
        layout: &Layout,
    ) -> Result<(crate::MetalStorage, Shape)> {
        use crate::backend::BackendStorage;
        let device = storage.device();
        let n = layout.stride().len();
        if !(layout.is_contiguous() && layout.stride()[n - 1] == 1) {
            crate::bail!("Non contiguous softmax-last-dim is not implemented");
        }
        let last_dim = layout.dims()[layout.shape().rank() - 1];
        if matches!(storage.dtype(), DType::F16 | DType::BF16) {
            let out = storage.softmax_half(layout, last_dim)?;
            return Ok((out, layout.shape().clone()));
        }
        let encoder = device.command_encoder()?;
        encoder.set_label("softmax");
        let kernels = device.kernels();
        let name = match storage.dtype() {
            DType::F32 => "softmax_f32",
            DType::F16 => "softmax_f16",
            DType::BF16 => "softmax_bf16",
            dtype => crate::bail!("softmax-last-dim is not implemented for {dtype:?}"),
        };

        let elem_count = layout.shape().elem_count();
        let output = device
            .new_buffer_builder()
            .with_size_for(elem_count, storage.dtype())
            .with_label("softmax")
            .build()?;
        candle_metal_kernels::call_last_softmax(
            device.metal_device(),
            &encoder,
            kernels,
            name,
            elem_count,
            last_dim,
            storage.buffer(),
            layout.start_offset() * storage.dtype().size_in_bytes(),
            &output,
        )
        .map_err(crate::Error::wrap)?;
        let newstorage =
            crate::MetalStorage::new(output, device.clone(), elem_count, storage.dtype());
        Ok((newstorage, layout.shape().clone()))
    }
}

pub fn softmax_last_dim(xs: &Tensor) -> Result<Tensor> {
    xs.apply_op1_no_bwd(&SoftmaxLastDim)
}

// rows whose unit-stride bases and length are multiples of this take the 16-byte load kernel
#[cfg(feature = "cuda")]
const RMS_NORM_VEC: usize = 8;
#[cfg(feature = "cuda")]
const RMS_NORM_MAX_BLOCK: usize = 1024;
#[cfg(feature = "cuda")]
const RMS_NORM_WARP: usize = 32;

#[derive(Debug, Clone)]
struct RmsNorm {
    eps: f32,
    // transformers' order: the normalized value cast to the input dtype, then scaled (only CUDA builds this)
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    round_normed: bool,
}

impl crate::CustomOp2 for RmsNorm {
    fn name(&self) -> &'static str {
        "rms-norm"
    }

    fn vulkan_fwd(
        &self,
        s1: &crate::VulkanStorage,
        l1: &Layout,
        s2: &crate::VulkanStorage,
        l2: &Layout,
    ) -> Result<Option<(crate::VulkanStorage, Shape)>> {
        #[cfg(feature = "vulkan")]
        return crate::vulkan_backend::rows(
            s1,
            l1,
            Some((s2, l2)),
            None,
            inference_vulkan::RowOp::RmsNorm,
            self.eps,
        );
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = (s1, l1, s2, l2);
            Ok(None)
        }
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        use crate::backend::BackendStorage;

        if let (Some((xs, l1)), Some((alpha, l2))) =
            (s1.widened_if_exact(l1), s2.widened_if_exact(l2))
        {
            let (out, shape) = self.cpu_fwd(&xs, &l1, &alpha, &l2)?;
            return Ok((out.narrowed(s1.dtype())?, shape));
        }
        let eps = self.eps;
        fn inner<
            T: crate::WithDType
                + num_traits::Float
                + num_traits::AsPrimitive<f32>
                + num_traits::FromPrimitive,
        >(
            src: &[T],
            layout: &Layout,
            alpha: &[T],
            alpha_layout: &Layout,
            eps: f32,
        ) -> Result<(CpuStorage, Shape)> {
            let src = match layout.contiguous_offsets() {
                None => crate::bail!("input has to be contiguous"),
                Some((o1, o2)) => &src[o1..o2],
            };
            let alpha = match alpha_layout.contiguous_offsets() {
                None => crate::bail!("alpha has to be contiguous"),
                Some((o1, o2)) => &alpha[o1..o2],
            };
            let el_count = layout.shape().elem_count();
            let dims = layout.shape().dims();
            let dim_m1 = dims[dims.len() - 1];
            let n_rows = el_count / dim_m1;
            // each row is written whole before a read, so not zeroed first (one thread zeroing it held the rest)
            let mut dst = Vec::with_capacity(el_count);
            // SAFETY: T is plain old data, as alloc_uninit takes it
            #[allow(clippy::uninit_vec)]
            unsafe {
                dst.set_len(el_count)
            };

            fn rms_row<
                T: crate::WithDType
                    + num_traits::Float
                    + num_traits::AsPrimitive<f32>
                    + num_traits::FromPrimitive,
            >(
                src: &[T],
                alpha: &[T],
                n: usize,
                eps: f32,
                dst: &mut [T],
            ) {
                let sum2 = src
                    .iter()
                    .map(|&v| {
                        let v = v.as_();
                        v * v
                    })
                    .sum::<f32>();
                let m = (sum2 / n as f32 + eps).sqrt();
                for ((d, s), alpha) in dst.iter_mut().zip(src.iter()).zip(alpha) {
                    *d = T::from_f32(s.as_() / m * alpha.as_()).unwrap_or_else(T::nan)
                }
            }

            if n_rows <= 32 {
                let n = dim_m1;
                for row in 0..n_rows {
                    let src = &src[row * n..(row + 1) * n];
                    let dst = &mut dst[row * n..(row + 1) * n];
                    rms_row(src, alpha, n, eps, dst);
                }
            } else {
                src.par_chunks(dim_m1)
                    .zip(dst.par_chunks_mut(dim_m1))
                    .for_each(|(src, dst)| {
                        let n = src.len();
                        rms_row(src, alpha, n, eps, dst);
                    });
            }
            let storage = crate::WithDType::to_cpu_storage_owned(dst);
            Ok((storage, Shape::from_dims(dims)))
        }

        use CpuStorage as C;
        match (s1, s2) {
            (C::BF16(s1), C::BF16(s2)) => inner::<half::bf16>(s1, l1, s2, l2, eps),
            (C::F16(s1), C::F16(s2)) => inner::<half::f16>(s1, l1, s2, l2, eps),
            (C::F32(s1), C::F32(s2)) => inner::<f32>(s1, l1, s2, l2, eps),
            _ => crate::bail!("unsupported dtype for rmsnorm {:?}", s1.dtype()),
        }
    }

    // rank 4 read through its strides (a head view of q or k), any other rank contiguous
    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &crate::CudaStorage,
        l1: &Layout,
        s2: &crate::CudaStorage,
        l2: &Layout,
    ) -> Result<(crate::CudaStorage, Shape)> {
        use crate::backend::BackendStorage;
        use crate::cuda_backend::cudarc::driver::{
            CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg, ValidAsZeroBits,
        };
        use crate::cuda_backend::{Map2, WrapErr, kernel_name, kernels};
        use crate::{CudaDevice, WithDType};

        struct S {
            eps: f32,
            round_normed: bool,
        }
        impl Map2 for S {
            fn f<T: DeviceRepr + WithDType + ValidAsZeroBits>(
                &self,
                src: &CudaSlice<T>,
                layout: &Layout,
                alpha: &CudaSlice<T>,
                alpha_layout: &Layout,
                dev: &CudaDevice,
            ) -> Result<CudaSlice<T>> {
                if !matches!(
                    T::DTYPE,
                    crate::DType::F32 | crate::DType::F16 | crate::DType::BF16
                ) {
                    crate::bail!(
                        "rms-norm on CUDA takes f32, f16 or bf16, got {:?}",
                        T::DTYPE
                    );
                }
                let alpha_offset = match alpha_layout.contiguous_offsets() {
                    None => crate::bail!("alpha has to be contiguous"),
                    Some((o1, _)) => o1,
                };
                let dims = layout.dims();
                let el = layout.shape().elem_count();
                let dim = dims[dims.len() - 1];
                let dst = unsafe { dev.alloc::<T>(el)? };
                if el == 0 {
                    return Ok(dst);
                }
                let rows = el / dim;
                let (heads, seq_len, stride) = if let [_, h, s, _] = *dims {
                    let st = layout.stride();
                    (h, s, [st[0], st[1], st[2], st[3]])
                } else if layout.is_contiguous() {
                    (1, rows, [el, el, dim, 1])
                } else {
                    crate::bail!(
                        "rms-norm on CUDA reads rank 4 through strides, other ranks contiguous"
                    )
                };
                let to_i32 = |v: usize| i32::try_from(v).map_err(crate::Error::wrap);
                let (rows_i32, heads, seq_len, dim_i32) = (
                    to_i32(rows)?,
                    to_i32(heads)?,
                    to_i32(seq_len)?,
                    to_i32(dim)?,
                );
                let src = src.slice(layout.start_offset()..);
                let alpha = alpha.slice(alpha_offset..);
                let vec = stride[3] == 1
                    && [
                        dim,
                        stride[0],
                        stride[1],
                        stride[2],
                        layout.start_offset(),
                        alpha_offset,
                    ]
                    .iter()
                    .all(|v| v.is_multiple_of(RMS_NORM_VEC));
                let block = if vec {
                    (dim / RMS_NORM_VEC)
                        .next_multiple_of(RMS_NORM_WARP)
                        .min(RMS_NORM_MAX_BLOCK)
                } else {
                    dim.next_power_of_two()
                        .clamp(RMS_NORM_WARP, RMS_NORM_MAX_BLOCK)
                };
                let cfg = LaunchConfig {
                    grid_dim: (rows_i32 as u32, 1, 1),
                    block_dim: (block as u32, 1, 1),
                    shared_mem_bytes: 0,
                };
                let root = if vec {
                    "rmsnorm_rows_vec8"
                } else {
                    "rmsnorm_strided"
                };
                let func = dev.get_or_load_func(&kernel_name::<T>(root), &kernels::REDUCE)?;
                let mut builder = func.builder();
                builder.arg(&src);
                builder.arg(&alpha);
                builder.arg(&dst);
                crate::builder_arg!(
                    builder,
                    stride[0] as i64,
                    stride[1] as i64,
                    stride[2] as i64
                );
                let stride_d = stride[3] as i64;
                if !vec {
                    builder.arg(&stride_d);
                }
                crate::builder_arg!(
                    builder,
                    heads,
                    seq_len,
                    dim_i32,
                    self.eps,
                    i32::from(self.round_normed)
                );
                // SAFETY: ffi.
                unsafe { builder.launch(cfg) }.w()?;
                Ok(dst)
            }
        }

        let dev = s1.device();
        let slice = S {
            eps: self.eps,
            round_normed: self.round_normed,
        }
        .map(&s1.slice, l1, &s2.slice, l2, dev)?;
        let dst = crate::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, l1.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &crate::MetalStorage,
        l1: &Layout,
        s2: &crate::MetalStorage,
        l2: &Layout,
    ) -> Result<(crate::MetalStorage, Shape)> {
        if !(l1.is_contiguous() && l2.is_contiguous()) {
            crate::bail!("Non contiguous rmsnorm is not implemented");
        }
        const NAMES: [&str; 3] = ["rms_norm_f32", "rms_norm_f16", "rms_norm_bf16"];
        let out = s1.row_norm(NAMES, l1, (s2, l2), None, self.eps)?;
        Ok((out, l1.shape().clone()))
    }
}

pub fn rms_norm(xs: &Tensor, alpha: &Tensor, eps: f32) -> Result<Tensor> {
    let hidden_size_xs = xs.dim(D::Minus1)?;
    let hidden_size_alpha = alpha.dims1()?;
    if hidden_size_xs != hidden_size_alpha {
        crate::bail!(
            "shape mismatch in rms-norm {:?} {:?}",
            xs.shape(),
            alpha.shape()
        )
    }
    let xs = if xs.device().is_cuda() && xs.rank() == 4 {
        xs.clone()
    } else {
        xs.contiguous()?
    };
    xs.apply_op2_no_bwd(
        &alpha.contiguous()?,
        &RmsNorm {
            eps,
            round_normed: false,
        },
    )
}

/// RMS norm in transformers' order: normalize in f32, cast to the input dtype, then scale by the weight.
pub fn rms_norm_cast_then_scale(xs: &Tensor, alpha: &Tensor, eps: f32) -> Result<Tensor> {
    if xs.device().is_cuda() && alpha.dtype() == xs.dtype() {
        if xs.dim(D::Minus1)? != alpha.dims1()? {
            crate::bail!(
                "shape mismatch in rms-norm {:?} {:?}",
                xs.shape(),
                alpha.shape()
            )
        }
        let xs = if xs.rank() == 4 {
            xs.clone()
        } else {
            xs.contiguous()?
        };
        return xs.apply_op2_no_bwd(
            &alpha.contiguous()?,
            &RmsNorm {
                eps,
                round_normed: true,
            },
        );
    }
    let dtype = xs.dtype();
    let xs = xs.to_dtype(crate::DType::F32)?;
    let var = xs.powf(2.)?.mean_keepdim(D::Minus1)?;
    let xs = xs.broadcast_mul(&(var + f64::from(eps))?.recip()?.sqrt()?)?;
    xs.to_dtype(dtype)?.broadcast_mul(alpha)
}

#[derive(Debug, Clone)]
struct LayerNorm {
    eps: f32,
}

impl LayerNorm {
    fn on_cpu(
        &self,
        src: &CpuStorage,
        layout: &Layout,
        weight: (&CpuStorage, &Layout),
        bias: Option<(&CpuStorage, &Layout)>,
    ) -> Result<(CpuStorage, Shape)> {
        match src {
            CpuStorage::BF16(src) => self.cpu_rows(src, layout, weight, bias),
            CpuStorage::F16(src) => self.cpu_rows(src, layout, weight, bias),
            CpuStorage::F32(src) => self.cpu_rows(src, layout, weight, bias),
            _ => {
                use crate::backend::BackendStorage;
                crate::bail!("unsupported dtype for layer norm {:?}", src.dtype())
            }
        }
    }

    fn cpu_rows<
        T: crate::WithDType
            + num_traits::Float
            + num_traits::AsPrimitive<f32>
            + num_traits::FromPrimitive,
    >(
        &self,
        src: &[T],
        layout: &Layout,
        (alpha, alpha_layout): (&CpuStorage, &Layout),
        beta: Option<(&CpuStorage, &Layout)>,
    ) -> Result<(CpuStorage, Shape)> {
        let src = match layout.contiguous_offsets() {
            None => crate::bail!("input has to be contiguous"),
            Some((o1, o2)) => &src[o1..o2],
        };
        let alpha = match alpha_layout.contiguous_offsets() {
            None => crate::bail!("alpha has to be contiguous"),
            Some((o1, o2)) => &alpha.as_slice::<T>()?[o1..o2],
        };
        let beta = match beta {
            None => None,
            Some((beta, layout)) => match layout.contiguous_offsets() {
                None => crate::bail!("beta has to be contiguous"),
                Some((o1, o2)) => Some(&beta.as_slice::<T>()?[o1..o2]),
            },
        };
        let el_count = layout.shape().elem_count();
        let dims = layout.shape().dims();
        let dim_m1 = dims[dims.len() - 1];
        // each row is written whole before a read, so not zeroed first (one thread zeroing it held the rest)
        let mut dst = Vec::with_capacity(el_count);
        // SAFETY: T is plain old data, as alloc_uninit takes it
        #[allow(clippy::uninit_vec)]
        unsafe {
            dst.set_len(el_count)
        };
        src.par_chunks(dim_m1)
            .zip(dst.par_chunks_mut(dim_m1))
            .for_each(|(src, dst)| {
                // f64, or a mean far from zero cancels the variance's digits
                let mut sum = 0f64;
                let mut sum2 = 0f64;
                for v in src {
                    let v = f64::from(v.as_());
                    sum += v;
                    sum2 += v * v;
                }
                let mean = sum / dim_m1 as f64;
                let var = (sum2 / dim_m1 as f64 - mean * mean).max(0.);
                let inv_std = (var + f64::from(self.eps)).sqrt().recip() as f32;
                let mean = mean as f32;
                let scaled = |s: &T, alpha: &T| (s.as_() - mean) * inv_std * alpha.as_();
                let round = |d: f32| T::from_f32(d).unwrap_or_else(T::nan);
                let rows = dst.iter_mut().zip(src).zip(alpha);
                match beta {
                    Some(beta) => {
                        for (((d, s), alpha), beta) in rows.zip(beta) {
                            *d = round(scaled(s, alpha) + beta.as_());
                        }
                    }
                    None => {
                        for ((d, s), alpha) in rows {
                            *d = round(scaled(s, alpha));
                        }
                    }
                }
            });
        let storage = crate::WithDType::to_cpu_storage_owned(dst);
        Ok((storage, Shape::from_dims(dims)))
    }

    #[cfg(feature = "metal")]
    fn on_metal(
        &self,
        src: &crate::MetalStorage,
        layout: &Layout,
        weight: (&crate::MetalStorage, &Layout),
        bias: Option<(&crate::MetalStorage, &Layout)>,
    ) -> Result<(crate::MetalStorage, Shape)> {
        let contiguous = |(_, l): (_, &Layout)| l.is_contiguous();
        if !(layout.is_contiguous() && contiguous(weight) && bias.is_none_or(contiguous)) {
            crate::bail!("Non contiguous layernorm is not implemented");
        }
        const NAMES: [&str; 3] = ["layer_norm_f32", "layer_norm_f16", "layer_norm_bf16"];
        const NO_BIAS_NAMES: [&str; 3] = [
            "layer_norm_no_bias_f32",
            "layer_norm_no_bias_f16",
            "layer_norm_no_bias_bf16",
        ];
        let names = if bias.is_some() { NAMES } else { NO_BIAS_NAMES };
        let out = src.row_norm(names, layout, weight, bias, self.eps)?;
        Ok((out, layout.shape().clone()))
    }
}

// with no bias, on the CPU and Metal only
impl crate::CustomOp2 for LayerNorm {
    fn name(&self) -> &'static str {
        "layer-norm-no-bias"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        self.on_cpu(s1, l1, (s2, l2), None)
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &crate::MetalStorage,
        l1: &Layout,
        s2: &crate::MetalStorage,
        l2: &Layout,
    ) -> Result<(crate::MetalStorage, Shape)> {
        self.on_metal(s1, l1, (s2, l2), None)
    }
}

impl crate::CustomOp3 for LayerNorm {
    fn name(&self) -> &'static str {
        "layer-norm"
    }

    fn vulkan_fwd(
        &self,
        s1: &crate::VulkanStorage,
        l1: &Layout,
        s2: &crate::VulkanStorage,
        l2: &Layout,
        s3: &crate::VulkanStorage,
        l3: &Layout,
    ) -> Result<Option<(crate::VulkanStorage, Shape)>> {
        #[cfg(feature = "vulkan")]
        return crate::vulkan_backend::rows(
            s1,
            l1,
            Some((s2, l2)),
            Some((s3, l3)),
            inference_vulkan::RowOp::LayerNorm,
            self.eps,
        );
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = (s1, l1, s2, l2, s3, l3);
            Ok(None)
        }
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        self.on_cpu(s1, l1, (s2, l2), Some((s3, l3)))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &crate::CudaStorage,
        l1: &Layout,
        s2: &crate::CudaStorage,
        l2: &Layout,
        s3: &crate::CudaStorage,
        l3: &Layout,
    ) -> Result<(crate::CudaStorage, Shape)> {
        use crate::cuda_backend::cudarc::driver::{
            CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg,
        };
        use crate::cuda_backend::{Map3, WrapErr, kernel_name, kernels};
        use crate::{CudaDevice, WithDType};

        struct S {
            eps: f32,
        }
        impl Map3 for S {
            fn f<T: DeviceRepr + WithDType>(
                &self,
                src: &CudaSlice<T>,
                layout: &Layout,
                alpha: &CudaSlice<T>,
                alpha_layout: &Layout,
                beta: &CudaSlice<T>,
                beta_layout: &Layout,
                dev: &CudaDevice,
            ) -> Result<CudaSlice<T>> {
                let src = match layout.contiguous_offsets() {
                    None => crate::bail!("input has to be contiguous"),
                    Some((o1, o2)) => src.slice(o1..o2),
                };
                let alpha = match alpha_layout.contiguous_offsets() {
                    None => crate::bail!("alpha has to be contiguous"),
                    Some((o1, o2)) => alpha.slice(o1..o2),
                };
                let beta = match beta_layout.contiguous_offsets() {
                    None => crate::bail!("beta has to be contiguous"),
                    Some((o1, o2)) => beta.slice(o1..o2),
                };
                let el = layout.shape().elem_count();
                let dims = layout.shape().dims();
                let dim_m1 = dims[dims.len() - 1];
                let (n_rows, n_cols) = (el / dim_m1, dim_m1);

                let block_size = if n_cols < 1024 { 32 } else { 1024 };
                let cfg = LaunchConfig {
                    grid_dim: (n_rows as u32, 1, 1),
                    block_dim: (block_size, 1, 1),
                    shared_mem_bytes: 0,
                };
                let func =
                    dev.get_or_load_func(&kernel_name::<T>("layernorm"), &kernels::REDUCE)?;
                // SAFETY: Set later by running the kernel.
                let dst = unsafe { dev.alloc::<T>(el)? };
                let mut builder = func.builder();
                builder.arg(&src);
                builder.arg(&dst);
                builder.arg(&alpha);
                builder.arg(&beta);
                crate::builder_arg!(builder, n_cols as i32, block_size as i32, self.eps);
                // SAFETY: ffi.
                unsafe { builder.launch(cfg) }.w()?;
                Ok(dst)
            }
        }

        use crate::backend::BackendStorage;
        let dev = s1.device();
        let slice = S { eps: self.eps }.map(&s1.slice, l1, &s2.slice, l2, &s3.slice, l3, dev)?;
        let dst = crate::cuda_backend::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, l1.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &crate::MetalStorage,
        l1: &Layout,
        s2: &crate::MetalStorage,
        l2: &Layout,
        s3: &crate::MetalStorage,
        l3: &Layout,
    ) -> Result<(crate::MetalStorage, Shape)> {
        self.on_metal(s1, l1, (s2, l2), Some((s3, l3)))
    }
}

pub fn layer_norm(xs: &Tensor, alpha: &Tensor, beta: &Tensor, eps: f32) -> Result<Tensor> {
    let hidden_size_xs = xs.dim(D::Minus1)?;
    let hidden_size_alpha = alpha.dims1()?;
    let hidden_size_beta = beta.dims1()?;
    if hidden_size_xs != hidden_size_alpha || hidden_size_xs != hidden_size_beta {
        crate::bail!(
            "shape mismatch in layer-norm src: {:?} alpha: {:?} beta: {:?}",
            xs.shape(),
            alpha.shape(),
            beta.shape()
        )
    }
    xs.apply_op3_no_bwd(alpha, beta, &LayerNorm { eps })
}

/// [`layer_norm`] with no bias, on the CPU and Metal; [`crate::nn::LayerNorm`] composes it elsewhere.
pub(crate) fn layer_norm_no_bias(xs: &Tensor, alpha: &Tensor, eps: f32) -> Result<Tensor> {
    if xs.dim(D::Minus1)? != alpha.dims1()? {
        crate::bail!(
            "shape mismatch in layer-norm src: {:?} alpha: {:?}",
            xs.shape(),
            alpha.shape()
        )
    }
    xs.apply_op2_no_bwd(alpha, &LayerNorm { eps })
}

// https://pytorch.org/docs/stable/generated/torch.nn.PixelShuffle.html

// https://pytorch.org/docs/stable/generated/torch.nn.ReplicationPad2d.html

/// Whether the tiles of Metal's full (more than one query) attention kernel fit its 32 KB of threadgroup memory.
pub fn metal_full_sdpa_fits(head_dim: usize, dtype: crate::DType) -> bool {
    const F32_MAX_HEAD_DIM: usize = 128;
    dtype != crate::DType::F32 || head_dim <= F32_MAX_HEAD_DIM
}

#[allow(dead_code)]
struct Sdpa {
    scale: f32,
    softcapping: f32,
    mask: Option<Tensor>,
    do_causal: bool,
}

impl crate::CustomOp3 for Sdpa {
    fn name(&self) -> &'static str {
        "metal-sdpa"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        crate::bail!("SDPA has no cpu impl")
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        q: &crate::MetalStorage,
        q_l: &Layout,
        k: &crate::MetalStorage,
        k_l: &Layout,
        v: &crate::MetalStorage,
        v_l: &Layout,
    ) -> Result<(crate::MetalStorage, Shape)> {
        use crate::backend::{BackendDevice, BackendStorage};
        use candle_metal_kernels::SdpaDType;

        let device = q.device();

        let out_dims = vec![q_l.dim(0)?, q_l.dim(1)?, q_l.dim(2)?, v_l.dim(3)?];
        let elem_count: usize = out_dims.iter().product();
        let out_shape = Shape::from_dims(&out_dims);
        let out_layout = Layout::contiguous(out_shape.clone());

        // q,k must have matching emb dim
        if q_l.dim(D::Minus1)? != k_l.dim(D::Minus1)? {
            crate::bail!("`q` and `k` last dims must match");
        }

        // k,v must have matching n kv heads
        if v_l.dim(D::Minus(3))? != k_l.dim(D::Minus(3))? {
            crate::bail!("`k` and `v` head dims must match");
        }

        // n_heads % n_kv_heads == 0; n_heads >= 1, n_kv_heads >= 1.
        if q_l.dim(D::Minus(3))? % k_l.dim(D::Minus(3))? != 0 {
            crate::bail!("query `n_heads` must be a multiple of `n_kv_heads`");
        }

        let k_head = k_l.dim(D::Minus1)?;
        let q_head = q_l.dim(D::Minus1)?;
        let q_seq = q_l.dim(2)?;
        let k_seq = k_l.dim(2)?;
        if elem_count == 0 || k_seq == 0 {
            return Ok((device.zeros_impl(&out_shape, q.dtype())?, out_shape));
        }

        let mut implementation_supports_use_case = q_head == k_head;
        let supported_head_dim = q_head == 32
            || q_head == 64
            || q_head == 72
            || q_head == 80
            || q_head == 96
            || q_head == 128
            || q_head == 256
            || q_head == 512;

        let supports_sdpa_full_mask = self.mask.is_none() || q_seq <= k_seq;
        let supports_sdpa_full_dtype = metal_full_sdpa_fits(q_head, q.dtype());
        let supports_sdpa_full =
            q_seq > 1 && supported_head_dim && supports_sdpa_full_mask && supports_sdpa_full_dtype;
        // the vector kernels take no mask
        let supports_sdpa_vector =
            q_seq == 1 && supported_head_dim && q_seq <= k_seq && self.mask.is_none();

        implementation_supports_use_case &= supports_sdpa_full || supports_sdpa_vector;

        if !supported_head_dim {
            crate::bail!(
                "Meta SDPA does not support q head dim {q_head}: q dims {:?}, k dims {:?}, v dims {:?}.",
                q_l.dims(),
                k_l.dims(),
                v_l.dims()
            );
        }
        if !implementation_supports_use_case {
            crate::bail!(
                "Meta SDPA does not support q dims {:?}, k dims {:?}, v dims {:?}.",
                q_l.dims(),
                k_l.dims(),
                v_l.dims()
            );
        }

        for t in [k.dtype(), v.dtype()] {
            if q.dtype() != t {
                crate::bail!("all q, k, v dtypes must match.");
            }
        }

        let itype = match q.dtype() {
            DType::BF16 => SdpaDType::BF16,
            DType::F16 => SdpaDType::F16,
            DType::F32 => SdpaDType::F32,
            other => crate::bail!("unsupported sdpa type {other:?}"),
        };

        let mask_s_l = self.mask.as_ref().map(|m| m.storage_and_layout());
        let mask = match &mask_s_l {
            Some((mask_s, mask_l)) => {
                let crate::Storage::Metal(mask) = &**mask_s else {
                    crate::bail!("Expected metal device for mask")
                };
                if mask.dtype() != q.dtype() {
                    crate::bail!(
                        "Mask type {:?} must match q type {:?}",
                        mask.dtype(),
                        q.dtype()
                    );
                }
                let want = [q_l.dim(0)?, q_l.dim(1)?, q_seq, k_seq];
                if mask_l.dims() != want {
                    crate::bail!(
                        "Mask shape must be {want:?} (bs, qheads, qseq, kseq), got {:?}",
                        mask_l.dims()
                    );
                }
                Some((mask, *mask_l))
            }
            None => None,
        };
        if supports_sdpa_full && self.softcapping != 1. {
            crate::bail!("SDPA full requires softcapping to be disabled (1.0)");
        }
        if supports_sdpa_full && q.dtype() != DType::F32 {
            return q.attention(&crate::metal_backend::Attention {
                q: q_l,
                k: (k, k_l),
                v: (v, v_l),
                mask,
                causal: self.do_causal,
                scale: self.scale,
            });
        }

        let output = device
            .new_buffer_builder()
            .with_size_for(elem_count, q.dtype())
            .with_label("sdpa_o")
            .build()?;
        let encoder = q.device().command_encoder()?;
        if supports_sdpa_vector {
            // Route to the 2 pass fused attention if the k seqlen is large.
            // https://github.com/ml-explore/mlx/pull/1597
            const TWO_PASS_K_THRESHOLD: usize = 1024;
            if k_seq >= TWO_PASS_K_THRESHOLD {
                let mut intermediate_shape = [
                    &out_dims[0..out_dims.len() - 2],
                    &[candle_metal_kernels::SDPA_2PASS_BLOCKS],
                    &[out_dims[out_dims.len() - 1]],
                ]
                .concat();
                let intermediate = device
                    .new_buffer_builder()
                    .with_size_for(intermediate_shape.iter().product::<usize>(), DType::F32)
                    .with_label("sdpa_2pass_intermediate")
                    .build()?;
                let _ = intermediate_shape.pop().unwrap();
                let sums = device
                    .new_buffer_builder()
                    .with_size_for(intermediate_shape.iter().product::<usize>(), DType::F32)
                    .with_label("sdpa_2pass_sums")
                    .build()?;
                let maxs = device
                    .new_buffer_builder()
                    .with_size_for(intermediate_shape.iter().product::<usize>(), DType::F32)
                    .with_label("sdpa_2pass_maxs")
                    .build()?;

                encoder.set_label("vector_attention");
                candle_metal_kernels::call_sdpa_vector_2pass(
                    q.device().device(),
                    &encoder,
                    q.device().kernels(),
                    q_l.start_offset() * q.dtype().size_in_bytes(),
                    q_l.dims(),
                    q.buffer(),
                    k_l.start_offset() * k.dtype().size_in_bytes(),
                    k_l.dims(),
                    k_l.stride(),
                    k.buffer(),
                    v_l.start_offset() * v.dtype().size_in_bytes(),
                    v_l.stride(),
                    v.buffer(),
                    &output,
                    &intermediate,
                    &sums,
                    &maxs,
                    self.scale,
                    self.softcapping,
                    itype,
                )
                .map_err(crate::Error::wrap)?;
            } else {
                encoder.set_label("vector_attention");
                candle_metal_kernels::call_sdpa_vector(
                    q.device().device(),
                    &encoder,
                    q.device().kernels(),
                    q_l.start_offset() * q.dtype().size_in_bytes(),
                    q_l.dims(),
                    q.buffer(),
                    k_l.start_offset() * k.dtype().size_in_bytes(),
                    k_l.dims(),
                    k_l.stride(),
                    k.buffer(),
                    v_l.start_offset() * v.dtype().size_in_bytes(),
                    v_l.stride(),
                    v.buffer(),
                    &output,
                    self.scale,
                    self.softcapping,
                    itype,
                )
                .map_err(crate::Error::wrap)?;
            }
        } else if supports_sdpa_full {
            encoder.set_label("full_attention");
            let mask_strides = mask.map(|(_, layout)| layout.stride().to_vec());

            candle_metal_kernels::call_sdpa_full(
                q.device().device(),
                &encoder,
                q.device().kernels(),
                q_l.start_offset() * q.dtype().size_in_bytes(),
                q_l.dims(),
                q_l.stride(),
                q.buffer(),
                k_l.start_offset() * k.dtype().size_in_bytes(),
                k_l.dims(),
                k_l.stride(),
                k.buffer(),
                v_l.start_offset() * v.dtype().size_in_bytes(),
                v.buffer(),
                v_l.stride(),
                mask.map(|_| itype),
                mask.map(|(storage, _)| storage.buffer()),
                mask_strides.as_deref(),
                &output,
                out_layout.stride(),
                self.scale,
                self.do_causal,
                itype,
            )
            .map_err(crate::Error::wrap)?;
        } else {
            crate::bail!("must be vector or full sdpa kernel");
        }

        let newstorage = crate::MetalStorage::new(output, device.clone(), elem_count, q.dtype());
        Ok((newstorage, out_shape))
    }
}

// Metal's one-query kernels take any stride between heads (a K/V cache with room to grow) but none between rows
fn dense_rows(t: &Tensor) -> Result<Tensor> {
    let (batch, heads, seq, dim) = t.dims4()?;
    let stride = t.stride();
    let reads = stride[3] == 1
        && (seq == 1 || stride[2] == dim)
        && (batch == 1 || stride[0] == heads * stride[1]);
    if reads { Ok(t.clone()) } else { t.contiguous() }
}

/// Scaled dot product attention with a fused kernel.
///
/// Computes softmax(qk^T*scale)v.
///
/// **Inputs shapes:**
/// - `q`: (bs, qhead, seq, hidden)
/// - `k`: (bs, kv_head, kv_seq, hidden)
/// - `k`: (bs, kv_head, kv_seq, v_hidden)
/// - `mask`: (bs, qhead, seq, kv_seq)
/// - `do_causal`: Apply causal masking. If this is true, the mask does not need to be provided.
/// - `scale` is applied before softmax.
/// - If `softcapping` != 1.0:
///      - Computation is: softmax(tanh(qk^T*scale/cap)*cap)v
///
/// **Output shape:** (bs, qhead, seq, v_hidden)
///
/// Note: For Grouped Query Attention and Multi-Query Attention, the k and v inputs should not be pre-tiled to match q.
///
/// ## On Metal:
/// - If `seq` == 1:
///     - Use a vectorized kernel
///     - Supports `seq` != `kv_seq` (cross attn. support)
///     - Supports GQA when `qhead` is a multiple of `kv_head`
/// - Otherwise:
///     - Masking is supported
///     - Supports `seq` != `kv_seq` (cross attn. support)
///     - Supports GQA when `qhead` is a multiple of `kv_head`
///     - Softcapping is not supported.
pub fn sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    do_causal: bool,
    scale: f32,
    softcapping: f32,
) -> Result<Tensor> {
    let (q, k, v) = if q.device().is_metal() && q.dim(2)? == 1 {
        (&q.contiguous()?, &dense_rows(k)?, &dense_rows(v)?)
    } else {
        (q, k, v)
    };
    q.apply_op3_no_bwd(
        k,
        v,
        &Sdpa {
            scale,
            softcapping,
            mask: mask.map(from_start).transpose()?,
            do_causal,
        },
    )
}

// `mask` as Metal's kernel reads it: from the start of its buffer, with any strides
fn from_start(mask: &Tensor) -> Result<Tensor> {
    if mask.layout().start_offset() == 0 {
        return Ok(mask.clone());
    }
    let mut unrepeated = mask.clone();
    for (dim, &stride) in mask.stride().iter().enumerate() {
        if stride == 0 {
            unrepeated = unrepeated.narrow(dim, 0, 1)?;
        }
    }
    unrepeated.force_contiguous()?.broadcast_as(mask.shape())
}

#[cfg(test)]
mod tests {
    use crate::nn::LayerNorm;
    use crate::{D, DType, Device, Module, Result, Tensor};

    #[cfg(feature = "metal")]
    #[test]
    fn one_query_attention_reads_any_key_layout() -> Result<()> {
        const HEADS: (usize, usize) = (4, 2);
        const DIM: usize = 32;
        const CAPACITY: usize = 24;
        let metal = Device::new_metal(0)?;
        for (batch, seq) in [(1, 7), (3, 7), (1, 1)] {
            let q = Tensor::randn(0f32, 1., (batch, HEADS.0, 1, DIM), &metal)?;
            let kv = (batch, HEADS.1, seq, DIM);
            let k = Tensor::randn(0f32, 1., kv, &metal)?;
            let v = Tensor::randn(0f32, 1., kv, &metal)?;
            let scale = (DIM as f64).powf(-0.5);
            let repeated = |t: &Tensor| {
                t.unsqueeze(2)?
                    .repeat((1, 1, HEADS.0 / HEADS.1, 1, 1))?
                    .flatten(1, 2)
            };
            let scores = (q.matmul(&repeated(&k)?.t()?.contiguous()?)? * scale)?;
            let want = super::softmax_last_dim(&scores)?.matmul(&repeated(&v)?)?;
            let cached = |t: &Tensor| {
                let grown = Tensor::zeros((batch, HEADS.1, CAPACITY, DIM), DType::F32, &metal)?;
                grown.slice_set(t, 2, 0)?;
                grown.narrow(2, 0, seq)
            };
            let token_major = |t: &Tensor| t.transpose(1, 2)?.contiguous()?.transpose(1, 2);
            for (layout, k, v) in [
                ("dense", k.clone(), v.clone()),
                ("cached", cached(&k)?, cached(&v)?),
                ("token-major", token_major(&k)?, token_major(&v)?),
            ] {
                let got = super::sdpa(&q, &k, &v, None, false, scale as f32, 1.)?;
                let error = (got - &want)?.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(
                    error < 1e-5,
                    "{layout}, batch {batch}, {seq} keys: off by {error}"
                );
            }
        }
        Ok(())
    }

    // a window's cache drops keys its mask still counts, so the mask's last columns are the ones that apply
    #[cfg(feature = "metal")]
    #[test]
    fn a_mask_narrowed_to_its_last_keys_applies() -> Result<()> {
        const DROPPED: usize = 40;
        const HEADS: usize = 2;
        const QUERIES: usize = 20;
        const KEYS: usize = 52;
        const DIM: usize = 64;
        let metal = Device::new_metal(0)?;
        let q = Tensor::randn(0f32, 1., (1, HEADS, QUERIES, DIM), &metal)?;
        let k = Tensor::randn(0f32, 1., (1, HEADS, KEYS, DIM), &metal)?;
        let hidden = Tensor::full(f32::NEG_INFINITY, (QUERIES, DROPPED), &metal)?;
        let seen = Tensor::zeros((QUERIES, KEYS), DType::F32, &metal)?;
        let mask = Tensor::cat(&[&hidden, &seen], 1)?
            .narrow(1, DROPPED, KEYS)?
            .broadcast_as((1, HEADS, QUERIES, KEYS))?;
        let got = super::sdpa(&q, &k, &k, Some(&mask), false, 1., 1.)?;
        let want = super::sdpa(&q, &k, &k, None, false, 1., 1.)?;
        let error = (got - want)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(error < 1e-5, "off by {error}");
        Ok(())
    }

    fn check_rms_norm_rounds_once(device: &Device) -> Result<()> {
        const ROWS: usize = 40;
        const EPS: f32 = 1e-6;
        const SLACK: f32 = 1.05;
        // the last is wider than one pass of Metal's largest threadgroup
        for dim in [1, 7, 64, 130, 700, 2048, 9001] {
            // the rows start inside a larger buffer
            let xs = Tensor::randn(0f32, 3., (ROWS + 1, dim), &Device::Cpu)?;
            let alpha = Tensor::rand(0.5f32, 2., dim, &Device::Cpu)?;
            for (dtype, half_ulp) in [
                (DType::F32, 1e-5),
                (DType::F16, f32::powi(2., -11)),
                (DType::BF16, f32::powi(2., -8)),
            ] {
                let xs = xs.to_dtype(dtype)?.narrow(0, 1, ROWS)?;
                let alpha = alpha.to_dtype(dtype)?;
                let (x, a) = (xs.to_dtype(DType::F32)?, alpha.to_dtype(DType::F32)?);
                let rms = (x.sqr()?.mean_keepdim(1)? + f64::from(EPS))?.sqrt()?;
                let want = x.broadcast_div(&rms)?.broadcast_mul(&a)?;
                let got = super::rms_norm(&xs.to_device(device)?, &alpha.to_device(device)?, EPS)?;
                assert_eq!(got.dtype(), dtype);
                let got = got.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
                // f16's error is absolute below its normal range
                let allowed = ((want.abs()? * f64::from(half_ulp * SLACK))? + 1e-7)?;
                let worst = (got - &want)?.abs()?.div(&allowed)?.max_all()?;
                let worst = worst.to_scalar::<f32>()?;
                assert!(worst <= 1., "{dtype:?} dim {dim}: {worst} of one rounding");
            }
        }
        Ok(())
    }

    #[test]
    fn rms_norm_rounds_once() -> Result<()> {
        check_rms_norm_rounds_once(&Device::Cpu)
    }

    #[cfg(feature = "metal")]
    #[test]
    fn rms_norm_on_metal_rounds_once() -> Result<()> {
        let Ok(metal) = Device::new_metal(0) else {
            return Ok(());
        };
        check_rms_norm_rounds_once(&metal)?;
        let empty = Tensor::zeros((0, 8), DType::BF16, &metal)?;
        let alpha = Tensor::ones(8, DType::BF16, &metal)?;
        assert_eq!(super::rms_norm(&empty, &alpha, 1e-6)?.dims(), [0, 8]);
        Ok(())
    }

    fn check_layer_norm_rounds_once(device: &Device) -> Result<()> {
        const ROWS: usize = 40;
        const EPS: f64 = 1e-5;
        const SLACK: f64 = 1.05;
        // the last is wider than one pass of Metal's largest threadgroup
        for dim in [1, 7, 64, 130, 700, 2048, 9001] {
            for mean in [0f32, 5., 100.] {
                // a few of f32's roundings of the mean, which dividing by the deviation scales
                let mean_error = f64::from(mean) * 4e-6 + 1e-6;
                // the rows start inside a larger buffer
                let xs = Tensor::randn(mean, 1., (ROWS + 1, dim), &Device::Cpu)?;
                let alpha = Tensor::rand(0.5f32, 2., dim, &Device::Cpu)?;
                let beta = Tensor::randn(0f32, 0.1, dim, &Device::Cpu)?;
                for (dtype, half_ulp) in [
                    (DType::F32, 1e-5),
                    (DType::F16, f64::powi(2., -11)),
                    (DType::BF16, f64::powi(2., -8)),
                ] {
                    let xs = xs.to_dtype(dtype)?.narrow(0, 1, ROWS)?;
                    let (alpha, beta) = (alpha.to_dtype(dtype)?, beta.to_dtype(dtype)?);
                    let (a, b) = (alpha.to_dtype(DType::F64)?, beta.to_dtype(DType::F64)?);
                    let x = xs.to_dtype(DType::F64)?;
                    let x = x.broadcast_sub(&x.mean_keepdim(1)?)?;
                    let std = (x.sqr()?.mean_keepdim(1)? + EPS)?.sqrt()?;
                    let scaled = x.broadcast_div(&std)?.broadcast_mul(&a)?;
                    let floor = (std.recip()? * mean_error)?;
                    let (alpha, beta) = (alpha.to_device(device)?, beta.to_device(device)?);
                    let biased = LayerNorm::new(alpha.clone(), beta, EPS);
                    let unbiased = LayerNorm::new_no_bias(alpha, EPS);
                    for (norm, want) in [(biased, scaled.broadcast_add(&b)?), (unbiased, scaled)] {
                        let got = norm.forward(&xs.to_device(device)?)?;
                        assert_eq!(got.dtype(), dtype);
                        let got = got.to_device(&Device::Cpu)?.to_dtype(DType::F64)?;
                        let allowed = (want.abs()? * (half_ulp * SLACK))?.broadcast_add(&floor)?;
                        let worst = (got - &want)?.abs()?.div(&allowed)?.max_all()?;
                        let worst = worst.to_scalar::<f64>()?;
                        let bias = norm.bias().is_some();
                        assert!(
                            worst <= 1.,
                            "{dtype:?} dim {dim} mean {mean} bias {bias}: {worst} of one rounding"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    fn check_layer_norm_of_any_layout(device: &Device) -> Result<()> {
        const EPS: f64 = 1e-6;
        const SLACK: f64 = 1.05;
        // a few of f32's roundings of a row's largest value, which dividing by the deviation scales
        const ROW_ERROR: f64 = 1e-6;
        const PLANE: usize = 6;
        for dim in [1, 5, 33, 257] {
            let base = Tensor::randn(0.5f32, 2., (3, 4, PLANE, dim), &Device::Cpu)?;
            let alpha = Tensor::rand(0.5f32, 2., dim + 2 * PLANE, &Device::Cpu)?;
            let beta = Tensor::randn(0f32, 0.1, dim + 2 * PLANE, &Device::Cpu)?;
            for (dtype, half_ulp) in [
                (DType::F32, 1e-5),
                (DType::F16, f64::powi(2., -11)),
                (DType::BF16, f64::powi(2., -8)),
            ] {
                let on = |t: &Tensor| t.to_dtype(dtype)?.to_device(device);
                let base = on(&base)?;
                let (alpha, beta) = (on(&alpha)?, on(&beta)?);
                let layouts = [
                    ("rank 1", base.get(1)?.get(2)?.get(3)?),
                    ("rank 2", base.get(2)?.get(1)?),
                    ("rank 3", base.get(1)?),
                    ("rank 4", base.clone()),
                    ("narrowed rows", base.narrow(2, 1, 4)?),
                    ("narrowed columns", base.narrow(3, dim / 2, dim - dim / 2)?),
                    ("swapped rows", base.transpose(1, 2)?),
                    ("channels first", base.permute((0, 3, 1, 2))?),
                    (
                        "broadcast",
                        base.narrow(1, 1, 1)?.broadcast_as(base.shape())?,
                    ),
                ];
                for (layout, xs) in layouts {
                    let width = xs.dim(D::Minus1)?;
                    let (alpha, beta) = (alpha.narrow(0, 2, width)?, beta.narrow(0, 1, width)?);
                    // the CPU has no f64 kernel, so f64 composes the reference
                    let wide = |t: &Tensor| t.to_device(&Device::Cpu)?.to_dtype(DType::F64);
                    let x = wide(&xs)?;
                    let centered = x.broadcast_sub(&x.mean_keepdim(D::Minus1)?)?;
                    let std = (centered.sqr()?.mean_keepdim(D::Minus1)? + EPS)?.sqrt()?;
                    let largest = x.abs()?.max_keepdim(D::Minus1)?;
                    let floor = ((largest / std)? * ROW_ERROR)?;
                    for bias in [None, Some(beta)] {
                        let norm = |weight: Tensor, bias: Option<Tensor>| match bias {
                            Some(bias) => LayerNorm::new(weight, bias, EPS),
                            None => LayerNorm::new_no_bias(weight, EPS),
                        };
                        let reference = norm(wide(&alpha)?, bias.as_ref().map(wide).transpose()?);
                        let want = reference.forward(&x)?;
                        let biased = bias.is_some();
                        let got = norm(alpha.clone(), bias).forward(&xs)?;
                        assert_eq!((got.dtype(), got.dims()), (dtype, xs.dims()));
                        let allowed = (want.abs()? * (half_ulp * SLACK))?.broadcast_add(&floor)?;
                        let worst = (wide(&got)? - &want)?.abs()?.div(&allowed)?.max_all()?;
                        let worst = worst.to_scalar::<f64>()?;
                        assert!(
                            worst <= 1.,
                            "{layout} {dtype:?} dim {dim} bias {biased}: {worst} of one rounding"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    // their variance is 0, and a rounding below it had no square root
    fn check_layer_norm_of_equal_values(device: &Device) -> Result<()> {
        for dim in [768, 4096] {
            let alpha = Tensor::ones(dim, DType::F32, device)?;
            let beta = Tensor::full(0.5f32, dim, device)?.contiguous()?;
            for value in [3.7f32, 100.1, 1000.3] {
                let xs = Tensor::full(value, (1, dim), device)?.contiguous()?;
                let got = super::layer_norm(&xs, &alpha, &beta, 1e-5)?.to_vec2::<f32>()?;
                assert!(got[0].iter().all(|&y| y == 0.5), "{value} dim {dim}");
            }
        }
        Ok(())
    }

    #[test]
    fn layer_norm_rounds_once() -> Result<()> {
        check_layer_norm_rounds_once(&Device::Cpu)?;
        check_layer_norm_of_any_layout(&Device::Cpu)?;
        check_layer_norm_of_equal_values(&Device::Cpu)
    }

    #[cfg(feature = "metal")]
    #[test]
    fn layer_norm_on_metal_rounds_once() -> Result<()> {
        let Ok(metal) = Device::new_metal(0) else {
            return Ok(());
        };
        check_layer_norm_rounds_once(&metal)?;
        check_layer_norm_of_any_layout(&metal)?;
        check_layer_norm_of_equal_values(&metal)?;
        let empty = Tensor::zeros((0, 8), DType::BF16, &metal)?;
        let ones = Tensor::ones(8, DType::BF16, &metal)?;
        assert_eq!(
            super::layer_norm(&empty, &ones, &ones, 1e-5)?.dims(),
            [0, 8]
        );
        assert_eq!(
            super::layer_norm_no_bias(&empty, &ones, 1e-5)?.dims(),
            [0, 8]
        );
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn layer_norm_on_vulkan_rounds_once() -> Result<()> {
        let Ok(vulkan) = Device::new_vulkan(0) else {
            return Ok(());
        };
        check_layer_norm_rounds_once(&vulkan)?;
        check_layer_norm_of_equal_values(&vulkan)
    }

    // A half-precision running sum of a long row's exponentials stalls once it dwarfs each term
    #[test]
    fn half_precision_softmax_and_sum_accumulate_in_f32() -> Result<()> {
        const COLS: usize = 4096;
        let xs = (Tensor::arange(0f32, COLS as f32, &Device::Cpu)? * 1e-3)?.reshape((1, COLS))?;
        for dtype in [DType::BF16, DType::F16] {
            let x = xs.to_dtype(dtype)?;
            let rounded = x.to_dtype(DType::F32)?;
            let want_softmax = super::softmax_last_dim(&rounded)?;
            let want_sum = rounded.sum_keepdim(D::Minus1)?;
            let softmax = super::softmax_last_dim(&x)?.to_dtype(DType::F32)?;
            let err = ((softmax - &want_softmax)?.abs()?.max_all()? / want_softmax.max_all()?)?
                .to_scalar::<f32>()?;
            assert!(err < 1e-2, "{dtype:?} softmax off by {err}");
            let sum = x.sum_keepdim(D::Minus1)?.to_dtype(DType::F32)?;
            let err = ((sum - &want_sum)? / &want_sum)?.abs()?.to_vec2::<f32>()?[0][0];
            assert!(err < 1e-2, "{dtype:?} sum off by {err}");
        }
        Ok(())
    }
}

// softmax rows from one block's span to a vocabulary's, one row half masked to -inf, against the CPU's
#[cfg(all(test, any(feature = "cuda", feature = "vulkan")))]
fn softmax_long_rows_match_the_cpu(device: &crate::Device) -> Result<()> {
    use crate::{DType, Device, Tensor};
    const SHAPES: [(usize, usize); 5] =
        [(2, 4096), (2, 4097), (3, 10_000), (2, 33_000), (1, 248_320)];
    for (rows, cols) in SHAPES {
        let mut x = (Tensor::randn(0f32, 1., (rows, cols), &Device::Cpu)? * 4.)?;
        if rows > 1 {
            let masked = Tensor::full(f32::NEG_INFINITY, (1, cols / 2), &Device::Cpu)?;
            x = x.slice_assign(&[0..1, 0..cols / 2], &masked)?;
        }
        // relative tolerance plus a floor: the CPU's exp leaves a masked -inf at ~1e-38, f16 rounds below 6e-8 to subnormals
        for (dtype, rel, abs) in [
            (DType::F32, 1e-4, 1e-30),
            (DType::BF16, 1. / 128., 1e-30),
            (DType::F16, 1. / 1024., 1e-7),
        ] {
            let x = x.to_dtype(dtype)?;
            // the CPU's 16-bit softmax runs in 16 bits, so the reference is f32's on the same input, rounded once
            let want = softmax_last_dim(&x.to_dtype(DType::F32)?)?
                .to_dtype(dtype)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let got = softmax_last_dim(&x.to_device(device)?)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() <= rel * w.abs() + abs,
                    "{rows}x{cols} {dtype:?} at {i}: {g} vs {w}"
                );
            }
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_softmax_tests {
    crate::gpu_cases!(cuda_cases, [softmax_long_rows, softmax_many_long_rows]);

    fn softmax_long_rows() -> crate::Result<()> {
        let Ok(device) = crate::Device::new_cuda(0) else {
            return Ok(());
        };
        super::softmax_long_rows_match_the_cpu(&device)
    }

    // more split rows than one grid holds
    fn softmax_many_long_rows() -> crate::Result<()> {
        use crate::{DType, Tensor};
        let Ok(device) = crate::Device::new_cuda(0) else {
            return Ok(());
        };
        const ROWS: usize = crate::cuda_backend::MAX_GRID_YZ + 3;
        const COLS: usize = super::SOFTMAX_CHUNK + 1;
        let probs = super::softmax_last_dim(&Tensor::ones((ROWS, COLS), DType::BF16, &device)?)?;
        let want = half::bf16::from_f32(1. / COLS as f32).to_f32();
        for row in [0, ROWS - 4, ROWS - 3, ROWS - 1] {
            let row = probs.get(row)?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
            assert!(row.iter().all(|&p| p == want), "{} is not {want}", row[0]);
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "vulkan"))]
mod vulkan_softmax_tests {
    #[test]
    fn vulkan_softmax_long_rows_match_the_cpu() -> crate::Result<()> {
        let Ok(device) = crate::Device::new_vulkan(0) else {
            return Ok(());
        };
        super::softmax_long_rows_match_the_cpu(&device)
    }
}
