use std::sync::{Arc, atomic::AtomicUsize};

use inference_tensor::nn::{Linear, Module};
use inference_tensor::{D, DType, Device, Result, Tensor};
use quantize::QuantizationResult;
use safetensors::tensor::Dtype;

mod quantize;

use crate::uqff::{UqffHeaderMatch, UqffLayerHeaderView};
use crate::{
    ImatrixLayerStats, IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard, QuantizedSerde,
    QuantizedSerdeType, Shard, UqffReader, UqffTensor,
    cublaslt::{CUBLASLT_CONTROLLER, maybe_init_cublas_lt_wrapper},
    utils::{dtype_to_uqff_code, uqff_code_to_dtype},
};

#[derive(Debug)]
pub struct FP8Linear {
    lin: Linear,
    dequant_w_scale: Tensor,
    dequant_x_scale: Tensor,
    quant_scale: Tensor,
    /// Quantized type
    dtype: DType,
    stats: ImatrixLayerStats,
}

impl FP8Linear {
    pub(crate) fn inspect_uqff_header(layer: &UqffLayerHeaderView<'_>) -> Option<UqffHeaderMatch> {
        const WEIGHT_SUFFIXES: &[&str] = &[
            "weight",
            "weight.format",
            "weight.dequant_w_scale",
            "weight.dequant_x_scale",
            "weight.quant_scale",
            "weight.dtype",
        ];
        if layer.exact_weight_suffixes(WEIGHT_SUFFIXES)
            && layer.scalar("weight.format", Dtype::U8)
            && layer.scalar("weight.dtype", Dtype::U32)
        {
            Some(UqffHeaderMatch {
                serde_type: QuantizedSerdeType::Fp8,
            })
        } else {
            None
        }
    }

    pub(crate) fn stored_label_from_uqff_tensors(
        _tensors: &[UqffTensor],
        _prefix: &str,
    ) -> Result<String> {
        Ok("fp8".to_string())
    }

    pub fn from_parts(
        weight: Tensor,
        bias: Option<Tensor>,
        dequant_w_scale: Tensor,
        dequant_x_scale: Tensor,
        quant_scale: Tensor,
        dtype: DType,
    ) -> Self {
        Self {
            lin: Linear::new(weight, bias),
            dequant_w_scale,
            dequant_x_scale,
            quant_scale,
            dtype,
            stats: ImatrixLayerStats::empty(),
        }
    }

    fn from_uqff(reader: &UqffReader, key: &str, device: &Device, shard: Shard) -> Result<Self> {
        let dims = reader.tensor_dims(&format!("{key}.weight"))?;
        let range = crate::uqff::shard_range(shard, &dims)?;
        let weight = reader.load_tensor_sharded(&format!("{key}.weight"), device, range)?;
        let dequant_w_scale =
            reader.load_tensor(&format!("{key}.weight.dequant_w_scale"), device)?;
        let dequant_x_scale =
            reader.load_tensor(&format!("{key}.weight.dequant_x_scale"), device)?;
        let quant_scale = reader.load_tensor(&format!("{key}.weight.quant_scale"), device)?;
        let dtype = uqff_code_to_dtype(reader.load_u32_scalar(&format!("{key}.weight.dtype"))?)?;
        let bias = reader.load_bias(key, device, range, dims.len())?;
        Ok(Self::from_parts(
            weight,
            bias,
            dequant_w_scale,
            dequant_x_scale,
            quant_scale,
            dtype,
        ))
    }

    fn gather_quantized_rows(&self, ids: &Tensor) -> Result<Tensor> {
        let weight = self.lin.weight();
        let ids = ids.flatten_all()?;
        if !weight.device().is_metal() {
            return weight.index_select(&ids.to_device(weight.device())?, 0);
        }

        let ids = ids
            .to_device(&Device::Cpu)?
            .to_dtype(DType::U32)?
            .to_vec1::<u32>()?;

        let row_count = weight.dim(0)?;
        let mut rows = Vec::with_capacity(ids.len());
        for id in ids {
            let id = id as usize;
            if id >= row_count {
                inference_tensor::bail!(
                    "embedding index {id} is out of bounds for {row_count} rows"
                );
            }
            let row = weight.narrow(0, id, 1)?.force_contiguous()?;
            rows.push(crate::scalar_fp8::ops::fp8_to_dtype(&row, DType::F32)?);
        }
        let rows = rows.iter().collect::<Vec<_>>();
        Tensor::cat(&rows, 0)
    }
}

impl FP8Linear {
    fn try_vulkan(&self, x: &Tensor) -> Result<Option<Tensor>> {
        let weight = self.lin.weight();
        if !x.device().is_vulkan() || weight.dtype() != DType::F8E4M3 {
            return Ok(None);
        }
        let (n, k) = weight.dims2()?;
        if x.dims().last() != Some(&k) {
            return Ok(None);
        }
        let scales = self.dequant_w_scale.reshape((1, 1))?;
        crate::pertensor_fp8::vulkan_fp8_linear(x, weight, &scales, [n, k], self.lin.bias())
    }
}

#[cfg(feature = "cuda")]
impl FP8Linear {
    fn try_gemv(&self, x: &Tensor) -> Result<Option<Tensor>> {
        let weight = self.lin.weight();
        if !x.device().is_cuda() || weight.dtype() != DType::F8E4M3 {
            return Ok(None);
        }
        let (n, k) = weight.dims2()?;
        let scales = self.dequant_w_scale.reshape((1, 1))?;
        crate::pertensor_fp8::cuda_fp8_gemv(x, weight, &scales, [n, k], self.lin.bias())
    }

    fn cached_unit_scale(dev: &Device) -> Result<Tensor> {
        use std::collections::HashMap;
        use std::sync::{LazyLock, Mutex};
        static SCALES: LazyLock<Mutex<HashMap<inference_tensor::DeviceLocation, Tensor>>> =
            LazyLock::new(|| Mutex::new(HashMap::new()));
        let loc = dev.location();
        let mut map = SCALES.lock().unwrap();
        if let Some(t) = map.get(&loc) {
            return Ok(t.clone());
        }
        let t = Tensor::ones((), DType::F32, dev)?;
        map.insert(loc, t.clone());
        Ok(t)
    }

    fn cuda_quant_bf16_rowwise_pad16(
        x: &Tensor,
        rows: usize,
        padded_rows: usize,
        cols: usize,
    ) -> Result<(Tensor, Tensor)> {
        use float8::F8E4M3;
        use inference_tensor::cuda::cudarc::driver::{DevicePtr, DevicePtrMut};
        use inference_tensor::cuda_backend::{CudaStorage, CudaStorageSlice};
        use inference_tensor::{Shape, Storage};
        use std::ffi::c_void;

        let x = x.contiguous()?;
        let (xs, xl) = x.storage_and_layout();
        let Storage::Cuda(xc) = &*xs else {
            inference_tensor::bail!("cuda_quant_bf16_rowwise_pad16 requires CUDA tensor");
        };
        let dev = xc.device.clone();
        let stream = dev.cuda_stream();
        let x_slice = xc.as_cuda_slice::<half::bf16>()?.slice(xl.start_offset()..);
        let mut q_buf = unsafe { dev.alloc::<F8E4M3>(padded_rows * cols)? };
        let mut s_buf = unsafe { dev.alloc::<f32>(rows)? };
        {
            let (x_ptr, _xg) = x_slice.device_ptr(&stream);
            let (q_ptr, _qg) = q_buf.device_ptr_mut(&stream);
            let (s_ptr, _sg) = s_buf.device_ptr_mut(&stream);
            unsafe {
                crate::utils::ffi::fp8_quant_bf16_rowwise_pad16(
                    x_ptr as *const c_void,
                    q_ptr as *mut c_void,
                    s_ptr as *mut c_void,
                    rows as i32,
                    padded_rows as i32,
                    cols as i32,
                    stream.cu_stream(),
                );
            }
        }
        let q_t = Tensor::from((
            Storage::Cuda(CudaStorage {
                slice: CudaStorageSlice::F8E4M3(q_buf),
                device: dev.clone(),
            }),
            Shape::from_dims(&[1, padded_rows, cols]),
        ));
        let s_t = Tensor::from((
            Storage::Cuda(CudaStorage {
                slice: CudaStorageSlice::F32(s_buf),
                device: dev,
            }),
            Shape::from_dims(&[rows]),
        ));
        Ok((q_t, s_t))
    }

    /// Applies per-row scale and optional BF16 bias in-place on the uniquely-owned
    /// `raw_out` buffer (`[1, padded_rows, cols]`) returned by `batch_matmul_f8`,
    /// returning a zero-copy `[rows, cols]` view.
    fn cuda_epilogue_scale_bias_bf16_inplace(
        raw_out: Tensor,
        row_scale: &Tensor,
        bias: Option<&Tensor>,
        rows: usize,
        padded_rows: usize,
        cols: usize,
    ) -> Result<Tensor> {
        use inference_tensor::Storage;
        use inference_tensor::cuda::cudarc::driver::DevicePtr;
        use std::ffi::c_void;

        let raw_out = raw_out.contiguous()?;
        let row_scale = row_scale.contiguous()?;
        let bias_c = bias.map(Tensor::contiguous).transpose()?;
        {
            let (is, il) = raw_out.storage_and_layout();
            let (ss, sl) = row_scale.storage_and_layout();
            let (Storage::Cuda(ic), Storage::Cuda(sc)) = (&*is, &*ss) else {
                inference_tensor::bail!(
                    "cuda_epilogue_scale_bias_bf16_inplace requires CUDA tensors"
                );
            };
            let stream = ic.device.cuda_stream();
            let in_slice = ic.as_cuda_slice::<half::bf16>()?.slice(il.start_offset()..);
            let sc_slice = sc.as_cuda_slice::<f32>()?.slice(sl.start_offset()..);
            let (in_ptr, _ig) = in_slice.device_ptr(&stream);
            let (sc_ptr, _sg) = sc_slice.device_ptr(&stream);
            let bias_guard_storage = bias_c.as_ref().map(Tensor::storage_and_layout);
            let bias_slice = if let Some((bs, bl)) = &bias_guard_storage {
                let Storage::Cuda(bc) = &**bs else {
                    inference_tensor::bail!("bias must be on CUDA");
                };
                Some(bc.as_cuda_slice::<half::bf16>()?.slice(bl.start_offset()..))
            } else {
                None
            };
            let (bias_ptr, _bg) = if let Some(b_slice) = &bias_slice {
                let (bp, bg) = b_slice.device_ptr(&stream);
                (bp as *const c_void, Some(bg))
            } else {
                (std::ptr::null(), None)
            };
            unsafe {
                crate::utils::ffi::fp8_epilogue_scale_bias_bf16(
                    in_ptr as *const c_void,
                    sc_ptr as *const c_void,
                    bias_ptr,
                    in_ptr as *mut c_void,
                    rows as i32,
                    cols as i32,
                    stream.cu_stream(),
                );
            }
        }
        if padded_rows > rows {
            raw_out.narrow(1, 0, rows)?.reshape((rows, cols))
        } else {
            raw_out.reshape((rows, cols))
        }
    }
}

impl QuantMethod for FP8Linear {
    fn new(method: QuantMethodConfig) -> inference_tensor::Result<Self>
    where
        Self: Sized,
    {
        match method {
            QuantMethodConfig::Gguf { .. }
            | QuantMethodConfig::GptqAwq { .. }
            | QuantMethodConfig::Hqq { .. }
            | QuantMethodConfig::Dummy
            | QuantMethodConfig::Unquantized(_)
            | QuantMethodConfig::Bnb { .. }
            | QuantMethodConfig::BlockwiseFP8 { .. }
            | QuantMethodConfig::PerTensorFP8 { .. }
            | QuantMethodConfig::Afq { .. }
            | QuantMethodConfig::MXFP4 { .. } => unreachable!(),
            QuantMethodConfig::FP8 { lin, dtype } => {
                let QuantizationResult {
                    qw,
                    quantize_scale,
                    dequantize_scale,
                } = Self::quantize(lin.weight(), dtype)?;
                Ok(Self {
                    lin: Linear::new(qw, lin.bias().cloned()),
                    dequant_x_scale: dequantize_scale.clone(), // This is probably wrong!
                    dequant_w_scale: dequantize_scale,
                    quant_scale: quantize_scale,
                    dtype,
                    stats: ImatrixLayerStats::empty(),
                })
            }
        }
    }
    fn dequantize_w(&self) -> Result<inference_tensor::Tensor> {
        Ok(self.dequantize(DType::F32)?.weight().clone())
    }

    fn embedding_forward_raw(&self, ids: &Tensor) -> Result<Tensor> {
        let mut output_shape = ids.dims().to_vec();
        output_shape.push(self.lin.weight().dim(D::Minus1)?);
        if ids.elem_count() == 0 && self.lin.weight().device().is_metal() {
            let row = self.lin.weight().narrow(0, 0, 1)?.force_contiguous()?;
            let row = crate::scalar_fp8::ops::fp8_to_dtype(&row, DType::F32)?
                .broadcast_mul(&self.dequant_w_scale)?;
            return row.narrow(0, 0, 0)?.reshape(output_shape);
        }
        self.gather_quantized_rows(ids)?
            .to_dtype(DType::F32)?
            .broadcast_mul(&self.dequant_w_scale)?
            .reshape(output_shape)
    }

    fn forward_raw(&self, x: &Tensor) -> Result<Tensor> {
        self.stats.process(x)?;
        if let Some(out) = self.try_vulkan(x)? {
            return Ok(out);
        }
        // Batch matrix multiplication
        maybe_init_cublas_lt_wrapper(x.device().clone());

        // cuBLASLt FP8 GEMMs return NOT_SUPPORTED below sm_89 and require non-empty, 16-byte aligned N and K
        let (n, k) = self.lin.weight().dims2()?;
        let cublaslt = CUBLASLT_CONTROLLER.get_for_device(x.device()).filter(|_| {
            x.elem_count() > 0
                && crate::fp8_tensor_cores(x.device())
                && n.is_multiple_of(16)
                && k.is_multiple_of(16)
        });
        match cublaslt {
            Some(handle) => {
                let mut tgt_shape = x.dims().to_vec();
                *tgt_shape.last_mut().unwrap() = n;

                // cuBLASLt writes BF16; callers get their activation dtype back, as from every other path
                let out_dtype = match x.dtype() {
                    DType::F8E4M3 => DType::BF16,
                    dtype => dtype,
                };

                // Collapse all leading dims into M so batch size matches weight's (1, N, K).
                let total_rows = x.elem_count() / k;
                let pad_rows = (16 - (total_rows % 16)) % 16;

                // Fast fused CUDA path for BF16 activations:
                // 1) single-pass BF16 -> FP8 E4M3 per-row quant + 16-row zero pad
                // 2) cuBLASLt FP8 GEMM (using a cached per-device unit F32 scale)
                // 3) single-pass slice + row_scale + optional BF16 bias epilogue
                #[cfg(feature = "cuda")]
                if x.device().is_cuda() && x.dtype() == DType::BF16 && n.is_multiple_of(2) {
                    let padded_rows = total_rows + pad_rows;
                    let (b_aligned, row_scale) =
                        Self::cuda_quant_bf16_rowwise_pad16(&x, total_rows, padded_rows, k)?;
                    let unit_scale = Self::cached_unit_scale(x.device())?;
                    let a = self.lin.weight().unsqueeze(0)?;
                    let raw_out = handle.batch_matmul_f8(
                        &a,
                        &b_aligned,
                        &self.dequant_w_scale,
                        &unit_scale,
                        &self.quant_scale,
                        None,
                        None,
                        None,
                        None,
                        None,
                    )?;
                    let bias_bf16 = match self.lin.bias() {
                        Some(b) if b.dtype() == DType::BF16 => Some(b.clone()),
                        Some(b) => Some(b.to_dtype(DType::BF16)?),
                        None => None,
                    };
                    let out = Self::cuda_epilogue_scale_bias_bf16_inplace(
                        raw_out,
                        &row_scale,
                        bias_bf16.as_ref(),
                        total_rows,
                        padded_rows,
                        n,
                    )?;
                    return out.reshape(tgt_shape);
                }

                let x = x.reshape((1, total_rows, k))?;

                // Quantize activations per row so one request's range never alters another's scale.
                let (b, matmul_x_scale, row_scale) = if matches!(x.dtype(), DType::F8E4M3) {
                    (x, self.dequant_x_scale.clone(), None)
                } else {
                    let (qw, row_scale) = Self::quantize_per_row(&x, DType::F8E4M3)?;
                    let unit_scale = Tensor::ones((), DType::F32, x.device())?;
                    (qw, unit_scale, Some(row_scale))
                };

                let a = self.lin.weight().unsqueeze(0)?;
                // cuBLASLt FP8 on sm_120 requires 16-byte aligned M (total_rows); pad and slice back.
                let b_aligned = if pad_rows > 0 {
                    b.pad_with_zeros(1, 0, pad_rows)?
                } else {
                    b
                };
                let mut out = handle.batch_matmul_f8(
                    &a,
                    &b_aligned,
                    &self.dequant_w_scale,
                    &matmul_x_scale,
                    &self.quant_scale,
                    None,
                    None,
                    None,
                    None,
                    None,
                )?;
                if pad_rows > 0 {
                    out = out.narrow(1, 0, total_rows)?;
                }
                if let Some(row_scale) = row_scale {
                    out = out.broadcast_mul(&row_scale.to_dtype(out.dtype())?)?;
                }
                let mut out = out.reshape(tgt_shape)?.to_dtype(out_dtype)?;
                if let Some(bias) = self.lin.bias() {
                    out = out.broadcast_add(&bias.to_dtype(out_dtype)?)?;
                }
                Ok(out)
            }
            None => {
                #[cfg(feature = "cuda")]
                if let Some(out) = self.try_gemv(x)? {
                    return Ok(out);
                }
                // Dequantize matmul
                let dequant_x = x.clone();
                let lin = self.dequantize(x.dtype())?;
                lin.forward(&dequant_x)
            }
        }
    }

    fn quantized_act_type(&self) -> Option<DType> {
        None
    }

    fn add_delta_w(&self, delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        let dequant = self.dequantize(delta.dtype())?;
        let new = Linear::new((dequant.weight() + delta)?, dequant.bias().cloned());
        Ok(Arc::new(Self::new(QuantMethodConfig::FP8 {
            lin: new,
            dtype: self.dtype,
        })?))
    }

    fn dtype_and_device(&self) -> (DType, inference_tensor::Device) {
        (DType::F8E4M3, self.lin.weight().device().clone())
    }

    fn has_bias(&self) -> bool {
        self.lin.bias().is_some()
    }

    fn begin_track_stats(&self) -> Result<()> {
        let dims = self.lin.weight().dims();
        self.stats
            .enable(dims[dims.len() - 1], self.lin.weight().device())
    }

    fn begin_capture_inputs(&self) -> Result<()> {
        self.stats.enable_capture();
        Ok(())
    }

    fn take_captured_inputs(&self) -> Result<Vec<Tensor>> {
        self.stats.take_captured()
    }

    fn begin_track_hessian(&self) -> Result<()> {
        let dims = self.lin.weight().dims();
        self.stats
            .enable_hessian(dims[dims.len() - 1], self.lin.weight().device())
    }

    fn process_routed_stats(&self, x: &Tensor, ids: &Tensor) -> Result<()> {
        self.stats.process_routed(x, ids)
    }

    fn stats_snapshot(&self) -> Option<(usize, usize)> {
        self.stats.snapshot()
    }

    fn end_track_stats(&self) -> Result<Tensor> {
        if self.stats.is_enabled() {
            let stats = self.stats.compute_imatrix();
            self.stats.clear()?;
            stats
        } else {
            inference_tensor::bail!("`{}` is not tracking stats.", self.name())
        }
    }

    fn plan_isq(&self, request: &crate::IsqRequest) -> Result<crate::IsqPlanParams> {
        Ok(crate::plan_weight_isq(
            self.dtype,
            self.lin.weight().device().clone(),
            self.lin.weight().dims().to_vec(),
            request,
            true,
        ))
    }

    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<IsqType>,
        device: Device,
        n_quantized: &AtomicUsize,
        imatrix_weight: Option<Vec<f32>>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        if dtype.is_none() || dtype == Some(IsqType::F8E4M3) && imatrix_weight.is_none() {
            if self.lin.weight().device().same_device(&device) {
                return Ok(self);
            }
            return Ok(Arc::new(Self::from_parts(
                self.lin.weight().to_device(&device)?,
                self.lin
                    .bias()
                    .map(|bias| bias.to_device(&device))
                    .transpose()?,
                self.dequant_w_scale.to_device(&device)?,
                self.dequant_x_scale.to_device(&device)?,
                self.quant_scale.to_device(&device)?,
                self.dtype,
            )));
        }

        let dequant = self.dequantize(DType::F32)?;
        Arc::new(crate::UnquantLinear::new(QuantMethodConfig::Unquantized(
            Linear::new(dequant.weight().clone(), dequant.bias().cloned()),
        ))?)
        .apply_isq(dtype, device, n_quantized, imatrix_weight, guard)
    }
}

impl QuantizedSerde for FP8Linear {
    fn isq_serde_supported(&self) -> bool {
        true
    }
    fn name(&self) -> &'static str {
        "fp8-linear"
    }
    fn uqff_type(&self) -> Option<IsqType> {
        Some(IsqType::F8E4M3)
    }
    fn serialize_uqff(&self, prefix: &str, ty: IsqType) -> Result<Vec<UqffTensor>> {
        if ty != IsqType::F8E4M3 {
            inference_tensor::bail!("Cannot serialize FP8 layer as {ty}; actual type is F8E4M3.");
        }

        let mut data = vec![
            UqffTensor::from_u8_scalar(
                format!("{prefix}.weight.format"),
                QuantizedSerdeType::Fp8 as u8,
            ),
            UqffTensor::from_tensor(format!("{prefix}.weight"), self.lin.weight())?,
            UqffTensor::from_tensor(
                format!("{prefix}.weight.dequant_w_scale"),
                &self.dequant_w_scale,
            )?,
            UqffTensor::from_tensor(
                format!("{prefix}.weight.dequant_x_scale"),
                &self.dequant_x_scale,
            )?,
            UqffTensor::from_tensor(format!("{prefix}.weight.quant_scale"), &self.quant_scale)?,
            UqffTensor::from_u32_scalar(
                format!("{prefix}.weight.dtype"),
                dtype_to_uqff_code(self.dtype)?,
            ),
        ];
        if let Some(bias) = self.lin.bias() {
            data.push(UqffTensor::from_tensor(format!("{prefix}.bias"), bias)?);
        }
        Ok(data)
    }
    fn deserialize_uqff(
        reader: &UqffReader,
        prefix: &str,
        device: &Device,
        shard: Shard,
    ) -> Result<Arc<dyn QuantMethod>> {
        Ok(Arc::new(Self::from_uqff(reader, prefix, device, shard)?))
    }
    fn isq_type_from_uqff(_reader: &UqffReader, _prefix: &str) -> Result<IsqType> {
        Ok(IsqType::F8E4M3)
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;

    inference_tensor::gpu_cases!(
        cuda_cases,
        [
            cuda_fp8_layer_matches_its_dequantized_weight,
            cuda_fp8_layer_row_does_not_depend_on_batch_neighbours,
        ]
    );

    fn cuda_fp8_layer_matches_its_dequantized_weight() -> Result<()> {
        const N: usize = 70;
        const K: usize = 640;
        const DECODE_ROWS: usize = 1;
        const PROMPT_ROWS: usize = 20;
        const F32_TOLERANCE: f32 = 1e-5;
        // with FP8 tensor cores the activations are rounded to E4M3 as well
        const W8A8_TOLERANCE: f32 = 5e-2;
        let cpu = Device::Cpu;
        let gpu = Device::new_cuda(0)?;
        let weight = Tensor::randn(0f32, 0.05, (N, K), &cpu)?;
        let bias = Tensor::randn(0f32, 0.05, N, &cpu)?;
        let ids = Tensor::new(&[[4u32, 69], [0, 4]], &cpu)?;
        for (dtype, tolerance) in [
            (DType::F16, 2.0 * half::f16::EPSILON.to_f32()),
            (DType::BF16, 2.0 * half::bf16::EPSILON.to_f32()),
            (DType::F32, F32_TOLERANCE),
        ] {
            let tolerance = match crate::fp8_tensor_cores(&gpu) {
                true => W8A8_TOLERANCE,
                false => tolerance,
            };
            let lin = |device: &Device| -> Result<FP8Linear> {
                FP8Linear::new(QuantMethodConfig::FP8 {
                    lin: Linear::new(
                        weight.to_device(device)?.to_dtype(dtype)?,
                        Some(bias.to_device(device)?.to_dtype(dtype)?),
                    ),
                    dtype: DType::F8E4M3,
                })
            };
            let (on_cpu, on_gpu) = (lin(&cpu)?, lin(&gpu)?);
            let whole = on_cpu.dequantize_w()?;
            let near = |label: &str, got: Tensor, want: Tensor| -> Result<()> {
                assert_eq!(got.dtype(), dtype, "{label}");
                let got = got.to_dtype(DType::F32)?.to_device(&cpu)?;
                let largest = want.abs()?.max_all()?.to_scalar::<f32>()?;
                let apart = (got - want)?.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(
                    apart <= tolerance * largest,
                    "{label} {dtype:?}: {apart} of {largest}"
                );
                Ok(())
            };
            for rows in [DECODE_ROWS, PROMPT_ROWS] {
                let x = Tensor::randn(0f32, 1.0, (1, rows, K), &cpu)?.to_dtype(dtype)?;
                let bias = bias.to_dtype(dtype)?.to_dtype(DType::F32)?;
                let want = x
                    .to_dtype(DType::F32)?
                    .broadcast_matmul(&whole.t()?)?
                    .broadcast_add(&bias)?;
                near(
                    &format!("{rows} rows"),
                    on_gpu.forward(&x.to_device(&gpu)?)?,
                    want,
                )?;
            }
            let rows = on_gpu.embedding_forward(&ids.to_device(&gpu)?, dtype)?;
            near("embedding", rows, on_cpu.embedding_forward_raw(&ids)?)?;
        }
        Ok(())
    }

    fn cuda_fp8_layer_row_does_not_depend_on_batch_neighbours() -> Result<()> {
        const N: usize = 64;
        const K: usize = 128;
        const OUTLIER_SCALE: f64 = 1000.0;
        const TOLERANCE: f32 = 1e-2;
        let gpu = Device::new_cuda(0)?;
        let weight = Tensor::randn(0f32, 0.05, (N, K), &gpu)?.to_dtype(DType::BF16)?;
        let bias = Tensor::randn(0f32, 0.05, N, &gpu)?.to_dtype(DType::BF16)?;
        let layer = FP8Linear::new(QuantMethodConfig::FP8 {
            lin: Linear::new(weight, Some(bias)),
            dtype: DType::F8E4M3,
        })?;
        let row0 = Tensor::randn(0f32, 1.0, (1, 1, K), &gpu)?.to_dtype(DType::BF16)?;
        let outlier =
            (Tensor::randn(0f32, 1.0, (1, 1, K), &gpu)?.to_dtype(DType::BF16)? * OUTLIER_SCALE)?;
        let alone = layer.forward(&row0)?.to_dtype(DType::F32)?;
        let expected = row0
            .to_dtype(DType::F32)?
            .broadcast_matmul(&layer.dequantize_w()?.t()?)?
            .broadcast_add(&layer.lin.bias().unwrap().to_dtype(DType::F32)?)?;
        let ref_largest = expected.abs()?.max_all()?.to_scalar::<f32>()?;
        let ref_diff = (&alone - &expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            ref_diff <= 5e-2 * ref_largest,
            "aligned cuBLASLt FP8 output drifted from dequantized reference: {ref_diff} of {ref_largest}"
        );

        // Packed sequence layout (1, 2, K), as under PagedAttention
        let packed = Tensor::cat(&[&row0, &outlier], 1)?;
        let packed_row0 = layer
            .forward(&packed)?
            .narrow(1, 0, 1)?
            .to_dtype(DType::F32)?;
        let packed_diff = (&packed_row0 - &alone)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            packed_diff <= TOLERANCE,
            "packed batch neighbour moved row 0 by {packed_diff}"
        );

        // Batched layout (2, 1, K)
        let batched = Tensor::cat(&[&row0, &outlier], 0)?;
        let batched_row0 = layer
            .forward(&batched)?
            .narrow(0, 0, 1)?
            .to_dtype(DType::F32)?;
        let batched_diff = (&batched_row0 - &alone)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            batched_diff <= TOLERANCE,
            "batched neighbour moved row 0 by {batched_diff}"
        );
        Ok(())
    }

    #[test]
    #[ignore = "needs sm_89+ FP8 tensor cores for the cuBLASLt path"]
    fn cublaslt_fp8_returns_the_activation_dtype() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let weight = Tensor::randn(0f32, 1., (16, 32), &device)?.to_dtype(DType::F16)?;
        let layer = FP8Linear::new(QuantMethodConfig::FP8 {
            lin: Linear::new(weight, None),
            dtype: DType::F8E4M3,
        })?;
        let x = Tensor::randn(0f32, 1., (1, 4, 32), &device)?.to_dtype(DType::F16)?;
        assert_eq!(layer.forward(&x)?.dtype(), DType::F16);
        Ok(())
    }
}
