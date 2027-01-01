use float8::F8E4M3;
use inference_tensor::cuda::CudaDType;
use inference_tensor::cuda::cudarc::driver::{DevicePtr, DeviceRepr};
use std::ffi::c_int;

use half::{bf16, f16};
use inference_tensor::backend::BackendStorage;
use inference_tensor::cuda_backend::WrapErr;
use inference_tensor::{
    CpuStorage, DType, Device, Layout, Result, Shape, Storage, Tensor, WithDType,
};
use std::sync::Arc;

use crate::cublaslt::matmul::MatmulShared;

use super::matmul::{Activation, CublasLTDType, CudaBlasLT, Matmul, MatmulConfig};

#[derive(Debug, Clone)]
pub struct CublasLt(Arc<CudaBlasLT>);

impl CublasLt {
    pub fn new(device: &Device) -> Result<Self> {
        let dev = match device {
            Device::Cuda(d) => d,
            _ => inference_tensor::bail!("`device` must be a `cuda` device"),
        };

        let inner = CudaBlasLT::new(dev).unwrap();

        Ok(Self(Arc::new(inner)))
    }
}

pub struct CublasLTBatchMatmulF8Scalar {
    pub cublaslt: Arc<CudaBlasLT>,
    pub act: Option<Activation>,
    pub c: Option<Tensor>,
    pub alpha: Option<f32>,
    pub beta: Option<f32>,
    // Dequantize
    pub a_scale: Tensor,
    pub b_scale: Tensor,
    // Quantize
    pub d_scale: Tensor,
}

impl CublasLTBatchMatmulF8Scalar {
    pub fn fwd_f8e4m3_scalar(
        &self,
        a: &inference_tensor::CudaStorage,
        a_l: &Layout,
        b: &inference_tensor::CudaStorage,
        b_l: &Layout,
        bias: Option<&inference_tensor::CudaStorage>,
        bias_l: Option<&Layout>,
    ) -> Result<(inference_tensor::CudaStorage, Shape)> {
        let dev = a.device();

        // Assume TN
        let (batch_size, m, k) = a_l.shape().dims3()?;
        let (b_0, n, b_2) = b_l.shape().dims3()?;

        if b_2 != k {
            inference_tensor::bail!("This layer only supports TN layout");
        }

        if b_0 != batch_size {
            inference_tensor::bail!("`b` must have the same batch size as `a`")
        }

        if !self.a_scale.dims().is_empty() || self.a_scale.dtype() != DType::F32 {
            inference_tensor::bail!("`a_scale` must be a f32 scalar.");
        }
        if !self.b_scale.dims().is_empty() || self.b_scale.dtype() != DType::F32 {
            inference_tensor::bail!("`b_scale` must be a f32 scalar.");
        }
        if !self.d_scale.dims().is_empty() || self.d_scale.dtype() != DType::F32 {
            inference_tensor::bail!("`d_scale` must be a f32 scalar.");
        }
        let (a_s, _) = self.a_scale.storage_and_layout();
        let (b_s, _) = self.b_scale.storage_and_layout();
        let (d_s, _) = self.d_scale.storage_and_layout();

        let a_scale = match &*a_s {
            Storage::Cuda(scale) => scale.as_cuda_slice::<f32>()?,
            _ => inference_tensor::bail!("`a_scale` must be a cuda tensor"),
        };
        let b_scale = match &*b_s {
            Storage::Cuda(scale) => scale.as_cuda_slice::<f32>()?,
            _ => inference_tensor::bail!("`b_scale` must be a cuda tensor"),
        };
        let d_scale = match &*d_s {
            Storage::Cuda(scale) => scale.as_cuda_slice::<f32>()?,
            _ => inference_tensor::bail!("`d_scale` must be a cuda tensor"),
        };

        let lda = k;
        let ldb = k;
        let ldc = m;

        let out_shape = Shape::from((batch_size, n, m));

        let a = a.as_cuda_slice::<F8E4M3>()?.slice(a_l.start_offset()..);
        let b = b.as_cuda_slice::<F8E4M3>()?.slice(b_l.start_offset()..);

        let (bias, bias_stride) = if let (Some(bias), Some(bias_l)) = (bias, bias_l) {
            if bias_l.dims().len() == 1 {
                if bias_l.shape().dims1()? != m {
                    inference_tensor::bail!("Bias does not have the correct shape");
                }
                (
                    Some(bias.as_cuda_slice::<bf16>()?.slice(bias_l.start_offset()..)),
                    None,
                )
            } else {
                if bias_l.shape().dims2()?.1 != m {
                    inference_tensor::bail!("Bias does not have the correct shape");
                }
                if bias_l.shape().dims2()?.0 != batch_size {
                    inference_tensor::bail!("Bias batch size must match batch size of `a`");
                }
                let bias_stride = bias_l.stride()[0] as i64;
                (
                    Some(bias.as_cuda_slice::<bf16>()?.slice(bias_l.start_offset()..)),
                    Some(bias_stride),
                )
            }
        } else {
            (None, None)
        };

        let (c, stride_c) = if let Some(c) = &self.c {
            let (c, c_l) = c.storage_and_layout();
            let c = match &*c {
                Storage::Cuda(storage) => storage.as_cuda_slice::<bf16>()?,
                _ => inference_tensor::bail!("`c` must be a cuda tensor"),
            };
            match c_l.contiguous_offsets() {
                Some((o1, o2)) => {
                    if o1 != 0 {
                        inference_tensor::bail!("`c` start offset must be 0");
                    }
                    if o2 != out_shape.elem_count() {
                        inference_tensor::bail!("`c` end offset must be {}", out_shape.elem_count())
                    }
                }
                None => inference_tensor::bail!("`c` has to be contiguous"),
            };

            if c_l.shape().dims3()? != (batch_size, n, m) {
                inference_tensor::bail!("`c` does not have the correct shape");
            }

            // Set beta to 0.0 if it is not set
            (c.clone(), c_l.stride()[0])
        } else {
            // Allocate out tensor
            (
                unsafe { dev.alloc::<bf16>(out_shape.elem_count())? },
                (n * m),
            )
        };
        let (mut out, stride_c) = (
            unsafe { dev.alloc::<bf16>(out_shape.elem_count())? },
            (n * m),
        );

        let cases = [
            k * std::mem::size_of::<F8E4M3>(),
            k * std::mem::size_of::<F8E4M3>(),
            m * std::mem::size_of::<F8E4M3>(),   // C type size
            lda * std::mem::size_of::<F8E4M3>(), // A type size
            ldb * std::mem::size_of::<F8E4M3>(), // B type size
            ldc * std::mem::size_of::<F8E4M3>(), // C type size
            a.device_ptr(self.cublaslt.stream()).0 as usize,
            b.device_ptr(self.cublaslt.stream()).0 as usize,
            c.device_ptr(self.cublaslt.stream()).0 as usize,
            a_scale.device_ptr(self.cublaslt.stream()).0 as usize,
            b_scale.device_ptr(self.cublaslt.stream()).0 as usize,
            d_scale.device_ptr(self.cublaslt.stream()).0 as usize,
        ];

        for case in cases {
            if case % 16 != 0 {
                inference_tensor::bail!(
                    "F8 cuBLASlt matmul must match all cases described here: https://docs.nvidia.com/cuda/cublas/#tensor-core-usage"
                );
            }
        }

        let config = MatmulConfig {
            transa: true,
            transb: false,
            m: m as u64,
            n: n as u64,
            k: k as u64,
            alpha: self.alpha.unwrap_or(1.0),
            lda: lda as i64,
            ldb: ldb as i64,
            beta: self.beta.unwrap_or(0.0),
            ldc: ldc as i64,
            stride_a: Some(a_l.stride()[0] as i64),
            stride_b: Some(b_l.stride()[0] as i64),
            stride_c: Some(stride_c as i64),
            stride_bias: bias_stride,
            batch_size: Some(c_int::try_from(batch_size)?),
        };

        // let mut amaxd = unsafe { dev.alloc_zeros::<f32>(1).w()? };

        unsafe {
            self.cublaslt
                .matmul_fp8_like(
                    config,
                    &a,
                    &b,
                    a_scale,
                    b_scale,
                    d_scale,
                    &c,
                    &mut out,
                    // &mut amaxd,
                    bias.as_ref(),
                    self.act.as_ref(),
                )
                .map_err(|e| inference_tensor::Error::Cuda(Box::new(e)))?;
        }

        let out = inference_tensor::CudaStorage::wrap_cuda_slice(out, dev.clone());

        Ok((out, out_shape))
    }
}

/// Fused batch matmul + add + Relu/Gelu activation using CublasLt for F8 dtypes.
///
/// # Arguments
///
/// * `a` - Input tensor of size BxMxK
/// * `b` - Input tensor of size BxNxK
/// * `dequant_a_scale` - F32 scalar tensor, used to `a` the out tensor.
/// * `dequant_b_scale` - F32 scalar tensor, used to `b` the out tensor.
/// * `quantize_scale` - F32 scalar tensor, used to requantize.
/// * `out` - Optional Output tensor of size BxNxK.
///   If set and beta != 0, will be added to the end result of A*B before `act`
/// * `alpha` - Optional scaling factor for A*B
/// * `beta` - Optional scaling factor for C
/// * `bias` - Optional bias tensor of size M
/// * `act` - Optional Gelu or Relu activation. If set, will be added to the end result
/// * `cublaslt` - CublasLt handle
///
/// The resulting tensor is of shape NxM
#[allow(clippy::too_many_arguments)]
pub fn fused_batch_matmul_f8(
    a: &Tensor,
    b: &Tensor,
    dequant_a_scale: &Tensor,
    dequant_b_scale: &Tensor,
    quantize_scale: &Tensor,
    out: Option<&Tensor>,
    alpha: Option<f32>,
    beta: Option<f32>,
    bias: Option<&Tensor>,
    act: Option<Activation>,
    cublaslt: CublasLt,
) -> Result<Tensor> {
    let op = CublasLTBatchMatmulF8Scalar {
        act,
        cublaslt: cublaslt.0,
        c: out.cloned(),
        alpha,
        beta,
        a_scale: dequant_a_scale.clone(),
        b_scale: dequant_b_scale.clone(),
        d_scale: quantize_scale.clone(),
    };

    if let Some(bias) = bias {
        a.apply_op3(b, bias, op)
    } else {
        a.apply_op2(b, op)
    }
}

impl inference_tensor::CustomOp2 for CublasLTBatchMatmulF8Scalar {
    fn name(&self) -> &'static str {
        "cublaslt-batch-matmul-f8"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        inference_tensor::bail!("no cpu support for cublaslt-batch-matmul-f8")
    }

    fn cuda_fwd(
        &self,
        a: &inference_tensor::CudaStorage,
        a_l: &Layout,
        b: &inference_tensor::CudaStorage,
        b_l: &Layout,
    ) -> Result<(inference_tensor::CudaStorage, Shape)> {
        match a.dtype() {
            inference_tensor::DType::F8E4M3 => self.fwd_f8e4m3_scalar(a, a_l, b, b_l, None, None),
            dt => {
                inference_tensor::bail!(
                    "cublaslt-batch-matmul is only supported for f8e4m3 ({dt:?})"
                )
            }
        }
    }
}

impl inference_tensor::CustomOp3 for CublasLTBatchMatmulF8Scalar {
    fn name(&self) -> &'static str {
        "cublaslt-batch-matmul-add-f8"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        inference_tensor::bail!("no cpu support for cublaslt-batch-matmul-add-f8")
    }

    fn cuda_fwd(
        &self,
        a: &inference_tensor::CudaStorage,
        a_l: &Layout,
        b: &inference_tensor::CudaStorage,
        b_l: &Layout,
        bias: &inference_tensor::CudaStorage,
        bias_l: &Layout,
    ) -> Result<(inference_tensor::CudaStorage, Shape)> {
        match a.dtype() {
            inference_tensor::DType::F8E4M3 => {
                self.fwd_f8e4m3_scalar(a, a_l, b, b_l, Some(bias), Some(bias_l))
            }
            dt => inference_tensor::bail!(
                "cublaslt-batch-matmul-add is only supported for f8e4m3 ({dt:?})"
            ),
        }
    }
}

pub struct CublasLTBatchMatmul {
    pub cublaslt: Arc<CudaBlasLT>,
    pub act: Option<Activation>,
    pub c: Option<Tensor>,
    pub alpha: Option<f32>,
    pub beta: Option<f32>,
}

impl CublasLTBatchMatmul {
    pub fn fwd<T: CublasLTDType>(
        &self,
        a: &inference_tensor::CudaStorage,
        a_l: &Layout,
        b: &inference_tensor::CudaStorage,
        b_l: &Layout,
        bias: Option<&inference_tensor::CudaStorage>,
        bias_l: Option<&Layout>,
    ) -> Result<(inference_tensor::CudaStorage, Shape)> {
        let dev = a.device();

        // Assume TN
        let (batch_size, m, k) = a_l.shape().dims3()?;
        let (b_0, n, b_2) = b_l.shape().dims3()?;

        if b_2 != k {
            inference_tensor::bail!("This layer only supports TN layout");
        }

        if b_0 != batch_size {
            inference_tensor::bail!("`b` must have the same batch size as `a`")
        }

        let lda = k;
        let ldb = k;
        let ldc = m;

        let out_shape = Shape::from((batch_size, n, m));

        let a = a.as_cuda_slice::<T>()?.slice(a_l.start_offset()..);
        let b = b.as_cuda_slice::<T>()?.slice(b_l.start_offset()..);

        let bias = if let (Some(bias), Some(bias_l)) = (bias, bias_l) {
            if bias_l.shape().dims1()? != m {
                inference_tensor::bail!("Bias does not have the correct shape");
            }

            Some(bias.as_cuda_slice::<T>()?.slice(bias_l.start_offset()..))
        } else {
            None
        };

        let (mut out, stride_c) = if let Some(c) = &self.c {
            let (c, c_l) = c.storage_and_layout();
            let c = match &*c {
                Storage::Cuda(storage) => storage.as_cuda_slice::<T>()?,
                _ => inference_tensor::bail!("`c` must be a cuda tensor"),
            };
            match c_l.contiguous_offsets() {
                Some((o1, o2)) => {
                    if o1 != 0 {
                        inference_tensor::bail!("`c` start offset must be 0");
                    }
                    if o2 != out_shape.elem_count() {
                        inference_tensor::bail!("`c` end offset must be {}", out_shape.elem_count())
                    }
                }
                None => inference_tensor::bail!("`c` has to be contiguous"),
            };

            if c_l.shape().dims3()? != (batch_size, n, m) {
                inference_tensor::bail!("`c` does not have the correct shape");
            }

            // Set beta to 0.0 if it is not set
            (c.clone(), c_l.stride()[0])
        } else {
            // Allocate out tensor
            (unsafe { dev.alloc::<T>(out_shape.elem_count())? }, (n * m))
        };

        let config = MatmulConfig {
            transa: true,
            transb: false,
            m: m as u64,
            n: n as u64,
            k: k as u64,
            alpha: self.alpha.unwrap_or(1.0),
            lda: lda as i64,
            ldb: ldb as i64,
            beta: self.beta.unwrap_or(0.0),
            ldc: ldc as i64,
            stride_a: Some(a_l.stride()[0] as i64),
            stride_b: Some(b_l.stride()[0] as i64),
            stride_c: Some(stride_c as i64),
            stride_bias: None,
            batch_size: Some(c_int::try_from(batch_size)?),
        };

        unsafe {
            self.cublaslt
                .matmul(config, &a, &b, &mut out, bias.as_ref(), self.act.as_ref())
                .map_err(|e| inference_tensor::Error::Cuda(Box::new(e)))?;
        }

        let out = inference_tensor::CudaStorage::wrap_cuda_slice(out, dev.clone());

        Ok((out, out_shape))
    }
}

impl inference_tensor::CustomOp2 for CublasLTBatchMatmul {
    fn name(&self) -> &'static str {
        "cublaslt-batch-matmul"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        inference_tensor::bail!("no cpu support for cublaslt-batch-matmul")
    }

    fn cuda_fwd(
        &self,
        a: &inference_tensor::CudaStorage,
        a_l: &Layout,
        b: &inference_tensor::CudaStorage,
        b_l: &Layout,
    ) -> Result<(inference_tensor::CudaStorage, Shape)> {
        match a.dtype() {
            inference_tensor::DType::F16 => self.fwd::<f16>(a, a_l, b, b_l, None, None),
            inference_tensor::DType::BF16 => self.fwd::<bf16>(a, a_l, b, b_l, None, None),
            inference_tensor::DType::F32 => self.fwd::<f32>(a, a_l, b, b_l, None, None),
            dt => {
                inference_tensor::bail!(
                    "cublaslt-batch-matmul is only supported for f16/bf16/f32 ({dt:?})"
                )
            }
        }
    }
}

impl inference_tensor::CustomOp3 for CublasLTBatchMatmul {
    fn name(&self) -> &'static str {
        "cublaslt-batch-matmul-add"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        inference_tensor::bail!("no cpu support for cublaslt-batch-matmul-add")
    }

    fn cuda_fwd(
        &self,
        a: &inference_tensor::CudaStorage,
        a_l: &Layout,
        b: &inference_tensor::CudaStorage,
        b_l: &Layout,
        bias: &inference_tensor::CudaStorage,
        bias_l: &Layout,
    ) -> Result<(inference_tensor::CudaStorage, Shape)> {
        match a.dtype() {
            inference_tensor::DType::F16 => {
                self.fwd::<f16>(a, a_l, b, b_l, Some(bias), Some(bias_l))
            }
            inference_tensor::DType::BF16 => {
                self.fwd::<bf16>(a, a_l, b, b_l, Some(bias), Some(bias_l))
            }
            inference_tensor::DType::F32 => {
                self.fwd::<f32>(a, a_l, b, b_l, Some(bias), Some(bias_l))
            }
            dt => inference_tensor::bail!(
                "cublaslt-batch-matmul-add is only supported for f16/bf16/f32 ({dt:?})"
            ),
        }
    }
}

/// Fused batch matmul + add + Relu/Gelu activation using CublasLt
///
/// # Arguments
///
/// * `a` - Input tensor of size BxMxK
/// * `b` - Input tensor of size BxNxK
/// * `out` - Optional Output tensor of size BxNxK.
///   If set and beta != 0, will be added to the end result of A*B before `act`
/// * `alpha` - Optional scaling factor for A*B
/// * `beta` - Optional scaling factor for C
/// * `bias` - Optional bias tensor of size M
/// * `act` - Optional Gelu or Relu activation. If set, will be added to the end result
/// * `cublaslt` - CublasLt handle
///
/// The resulting tensor is of shape NxM
#[allow(clippy::too_many_arguments)]
pub fn fused_batch_matmul(
    a: &Tensor,
    b: &Tensor,
    out: Option<&Tensor>,
    alpha: Option<f32>,
    beta: Option<f32>,
    bias: Option<&Tensor>,
    act: Option<Activation>,
    cublaslt: CublasLt,
) -> Result<Tensor> {
    let op = CublasLTBatchMatmul {
        act,
        cublaslt: cublaslt.0,
        c: out.cloned(),
        alpha,
        beta,
    };

    if let Some(bias) = bias {
        a.apply_op3(b, bias, op)
    } else {
        a.apply_op2(b, op)
    }
}

/// Native INT8 Tensor Core GEMM (`CUDA_R_8I × CUDA_R_8I -> CUDA_R_32I`) via cuBLASLt.
///
/// Computes row-major `x_q [M, K] @ w_q [N, K]^T -> y_i32 [M, N]` where both inputs are stored
/// as raw two's-complement signed `int8_t` bytes inside `DType::U8` CUDA tensors.
/// Requires `K % 4 == 0` and `N % 4 == 0`.
pub fn int8_matmul_i32(x_q: &Tensor, w_q: &Tensor) -> Result<Tensor> {
    use inference_tensor::cuda::cudarc::cublaslt::{result, sys};
    use inference_tensor::cuda::cudarc::driver::DevicePtrMut;
    use inference_tensor::cuda_backend::{CudaStorage, CudaStorageSlice};
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::sync::{LazyLock, Mutex};

    static HANDLES: LazyLock<Mutex<HashMap<inference_tensor::DeviceLocation, Arc<CudaBlasLT>>>> =
        LazyLock::new(|| Mutex::new(HashMap::new()));

    if x_q.dtype() != DType::U8 || w_q.dtype() != DType::U8 {
        inference_tensor::bail!(
            "int8_matmul_i32 expects U8 (raw i8) inputs, got {:?} and {:?}",
            x_q.dtype(),
            w_q.dtype()
        );
    }
    let (m, k) = x_q.dims2()?;
    let (n, wk) = w_q.dims2()?;
    if k != wk {
        inference_tensor::bail!("int8_matmul_i32 k mismatch: {k} vs {wk}");
    }
    if !k.is_multiple_of(4) || !n.is_multiple_of(4) {
        inference_tensor::bail!("int8_matmul_i32 requires K ({k}) and N ({n}) divisible by 4");
    }

    let x_q = x_q.contiguous()?;
    let w_q = w_q.contiguous()?;
    let (xs, xl) = x_q.storage_and_layout();
    let (ws, wl) = w_q.storage_and_layout();
    let (Storage::Cuda(xc), Storage::Cuda(wc)) = (&*xs, &*ws) else {
        inference_tensor::bail!("int8_matmul_i32 requires CUDA tensors");
    };
    let dev = xc.device();
    let loc = x_q.device().location();
    let blas = {
        let mut map = HANDLES.lock().unwrap();
        if let Some(h) = map.get(&loc) {
            h.clone()
        } else {
            let h = Arc::new(
                CudaBlasLT::new(dev)
                    .map_err(|e| inference_tensor::Error::Msg(format!("cublasLt init: {e:?}")))?,
            );
            map.insert(loc, h.clone());
            h
        }
    };

    let stream = dev.cuda_stream();
    let x_slice = xc.as_cuda_slice::<u8>()?.slice(xl.start_offset()..);
    let w_slice = wc.as_cuda_slice::<u8>()?.slice(wl.start_offset()..);
    let mut out_buf = unsafe { dev.alloc::<i32>(m * n)? };

    let (x_ptr, _xg) = x_slice.device_ptr(&stream);
    let (w_ptr, _wg) = w_slice.device_ptr(&stream);
    let (out_ptr, _og) = out_buf.device_ptr_mut(&stream);
    let (ws_ptr, _wsg) = blas.workspace().buffer.device_ptr(&stream);
    let ws_size = blas.workspace().size;

    // Row-major y[M, N] = x[M, K] @ w[N, K]^T
    // <-> Col-major y^T[N, M] = (w^T[K, N])^T @ x^T[K, M]
    unsafe {
        let desc = result::create_matmul_desc(
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32I,
            sys::cudaDataType_t::CUDA_R_32I,
        )
        .map_err(|e| inference_tensor::Error::Msg(format!("cublasLt desc: {e:?}")))?;
        let op_t: i32 = 1;
        let op_n: i32 = 0;
        result::set_matmul_desc_attribute(
            desc,
            sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
            (&op_t as *const i32) as *const c_void,
            std::mem::size_of::<i32>(),
        )
        .map_err(|e| inference_tensor::Error::Msg(format!("cublasLt transa: {e:?}")))?;
        result::set_matmul_desc_attribute(
            desc,
            sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
            (&op_n as *const i32) as *const c_void,
            std::mem::size_of::<i32>(),
        )
        .map_err(|e| inference_tensor::Error::Msg(format!("cublasLt transb: {e:?}")))?;

        let layout_a = result::create_matrix_layout(
            sys::cudaDataType_t::CUDA_R_8I,
            k as u64,
            n as u64,
            k as i64,
        )
        .map_err(|e| inference_tensor::Error::Msg(format!("cublasLt layout_a: {e:?}")))?;
        let layout_b = result::create_matrix_layout(
            sys::cudaDataType_t::CUDA_R_8I,
            k as u64,
            m as u64,
            k as i64,
        )
        .map_err(|e| inference_tensor::Error::Msg(format!("cublasLt layout_b: {e:?}")))?;
        let layout_c = result::create_matrix_layout(
            sys::cudaDataType_t::CUDA_R_32I,
            n as u64,
            m as u64,
            n as i64,
        )
        .map_err(|e| inference_tensor::Error::Msg(format!("cublasLt layout_c: {e:?}")))?;

        let pref = result::create_matmul_pref()
            .map_err(|e| inference_tensor::Error::Msg(format!("cublasLt pref: {e:?}")))?;
        result::set_matmul_pref_attribute(
            pref,
            sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            (&ws_size as *const usize) as *const c_void,
            std::mem::size_of::<usize>(),
        )
        .map_err(|e| inference_tensor::Error::Msg(format!("cublasLt pref ws: {e:?}")))?;

        let heur = result::get_matmul_algo_heuristic(
            *blas.handle(),
            desc,
            layout_a,
            layout_b,
            layout_c,
            layout_c,
            pref,
        )
        .map_err(|e| inference_tensor::Error::Msg(format!("cublasLt heuristic: {e:?}")))?;

        let alpha: i32 = 1;
        let beta: i32 = 0;
        let status = result::matmul(
            *blas.handle(),
            desc,
            (&alpha as *const i32) as *const c_void,
            (&beta as *const i32) as *const c_void,
            w_ptr as *const c_void,
            layout_a,
            x_ptr as *const c_void,
            layout_b,
            out_ptr as *const c_void,
            layout_c,
            out_ptr as *mut c_void,
            layout_c,
            &heur.algo,
            ws_ptr as *mut c_void,
            ws_size,
            stream.cu_stream() as sys::cudaStream_t,
        );

        let _ = result::destroy_matmul_pref(pref);
        let _ = result::destroy_matrix_layout(layout_a);
        let _ = result::destroy_matrix_layout(layout_b);
        let _ = result::destroy_matrix_layout(layout_c);
        let _ = result::destroy_matmul_desc(desc);

        status.map_err(|e| inference_tensor::Error::Msg(format!("cublasLt i8 matmul: {e:?}")))?;
    }
    drop(_og);

    Ok(Tensor::from((
        Storage::Cuda(CudaStorage {
            slice: CudaStorageSlice::I32(out_buf),
            device: dev.clone(),
        }),
        Shape::from_dims(&[m, n]),
    )))
}
