use std::sync::{Arc, Mutex, atomic::AtomicUsize};

use inference_tensor::nn::Linear;
use inference_tensor::{DType, Device, Result, Tensor};

use crate::Fp8WeightScaleLayout;
use crate::{
    Fp8ActivationMode, ImatrixLayerStats, IsqType, QuantMethod, QuantMethodConfig,
    QuantizeOntoGuard, QuantizedSerde, UnquantLinear,
};

/// E4M3 linear layer with checkpoint-provided scales.
#[derive(Debug)]
pub struct PerTensorFP8Linear {
    weight: Option<Tensor>,
    weight_shape: [usize; 2],
    device: Device,
    weight_scale_inv: Tensor,
    weight_scale_layout: Fp8WeightScaleLayout,
    #[cfg_attr(not(all(feature = "cuda", feature = "cutile")), allow(dead_code))]
    activation_mode: Fp8ActivationMode,
    #[cfg_attr(not(all(feature = "cuda", feature = "cutile")), allow(dead_code))]
    activation_scale: Option<Tensor>,
    bias: Option<Tensor>,
    dequant_dtype: DType,
    dequantized_weight: Mutex<Option<Tensor>>,
    stats: ImatrixLayerStats,
}

struct PerTensorFp8Parts {
    weight: Tensor,
    weight_scale_inv: Tensor,
    weight_scale_layout: Fp8WeightScaleLayout,
    activation_mode: Fp8ActivationMode,
    activation_scale: Option<Tensor>,
    bias: Option<Tensor>,
    dequant_dtype: DType,
}

impl PerTensorFP8Linear {
    fn from_parts(parts: PerTensorFp8Parts) -> Result<Self> {
        let PerTensorFp8Parts {
            weight,
            weight_scale_inv,
            weight_scale_layout,
            activation_mode,
            activation_scale,
            bias,
            dequant_dtype,
        } = parts;
        let (n, k) = weight.dims2()?;
        let device = weight.device().clone();
        let mut layer = Self {
            weight: Some(weight),
            weight_shape: [n, k],
            device,
            weight_scale_inv,
            weight_scale_layout,
            activation_mode,
            activation_scale,
            bias,
            dequant_dtype,
            dequantized_weight: Mutex::new(None),
            stats: ImatrixLayerStats::empty(),
        };
        layer.validate()?;
        if !layer.register_cutile() && !layer.reads_native() {
            let weight = layer.dequantize_uncached()?;
            layer.weight = None;
            layer.dequantized_weight = Mutex::new(Some(weight));
        }
        Ok(layer)
    }

    pub fn from_w8a16(
        weight: Tensor,
        weight_scale_inv: Tensor,
        weight_scale_layout: Fp8WeightScaleLayout,
        bias: Option<Tensor>,
        dequant_dtype: DType,
    ) -> Result<Self> {
        Self::from_parts(PerTensorFp8Parts {
            weight,
            weight_scale_inv,
            weight_scale_layout,
            activation_mode: Fp8ActivationMode::None,
            activation_scale: None,
            bias,
            dequant_dtype,
        })
    }

    fn validate(&self) -> Result<()> {
        let weight = self
            .weight
            .as_ref()
            .ok_or_else(|| inference_tensor::Error::msg("FP8 weight is not retained"))?;
        let [n, k] = self.weight_shape;
        if weight.dtype() != DType::F8E4M3 || self.weight_scale_inv.dtype() != DType::F32 {
            inference_tensor::bail!("FP8 linear requires E4M3 weights and F32 scales")
        }
        let valid = match self.weight_scale_layout {
            Fp8WeightScaleLayout::Tensor => self.weight_scale_inv.elem_count() == 1,
            Fp8WeightScaleLayout::Channel => self.weight_scale_inv.elem_count() == n,
            Fp8WeightScaleLayout::Block([block_n, block_k]) => {
                block_n != 0
                    && block_k != 0
                    && self.weight_scale_inv.dims() == [n.div_ceil(block_n), k.div_ceil(block_k)]
            }
        };
        if !valid {
            inference_tensor::bail!(
                "FP8 scale shape {:?} does not match {:?} for weight [{n}, {k}]",
                self.weight_scale_inv.dims(),
                self.weight_scale_layout
            )
        }
        if !weight.device().same_device(self.weight_scale_inv.device()) {
            inference_tensor::bail!("FP8 weight and scale must be on the same device")
        }
        match self.activation_mode {
            Fp8ActivationMode::None | Fp8ActivationMode::DynamicToken => {
                if self.activation_scale.is_some() {
                    inference_tensor::bail!(
                        "dynamic or A16 FP8 linear cannot have an activation scale"
                    )
                }
            }
            Fp8ActivationMode::StaticTensor => {
                let scale = self.activation_scale.as_ref().ok_or_else(|| {
                    inference_tensor::Error::msg("static FP8 W8A8 requires one activation scale")
                })?;
                if scale.dtype() != DType::F32 || scale.elem_count() != 1 {
                    inference_tensor::bail!("static FP8 W8A8 requires one F32 activation scale")
                }
                if !weight.device().same_device(scale.device()) {
                    inference_tensor::bail!(
                        "FP8 weight and activation scale must be on the same device"
                    )
                }
            }
            Fp8ActivationMode::DynamicBlock(_) => {
                inference_tensor::bail!(
                    "retained FP8 linear does not support dynamic-block activations"
                )
            }
        }
        Ok(())
    }

    fn register_cutile(&self) -> bool {
        #[cfg(all(feature = "cuda", feature = "cutile"))]
        if let Some(weight) = self.weight.as_ref()
            && let Device::Cuda(dev) = weight.device()
        {
            let [n, k] = self.weight_shape;
            if self.activation_mode == Fp8ActivationMode::None {
                if crate::cutile::fp8_w8a16_supported(dev, n, k, self.dequant_dtype)
                    && matches!(
                        self.weight_scale_layout,
                        Fp8WeightScaleLayout::Tensor
                            | Fp8WeightScaleLayout::Channel
                            | Fp8WeightScaleLayout::Block([128, 128])
                    )
                {
                    crate::cutile::register_fp8_w8a16_shape(
                        weight,
                        &self.weight_scale_inv,
                        self.weight_scale_layout,
                        self.dequant_dtype,
                    );
                    return true;
                }
            } else if matches!(
                self.activation_mode,
                Fp8ActivationMode::StaticTensor | Fp8ActivationMode::DynamicToken
            ) && matches!(
                self.weight_scale_layout,
                Fp8WeightScaleLayout::Tensor | Fp8WeightScaleLayout::Channel
            ) {
                let scheme = crate::cutile::Fp8W8A8Scheme {
                    weight_scale: self.weight_scale_layout,
                    activation: self.activation_mode,
                    output_dtype: self.dequant_dtype,
                };
                if crate::cutile::fp8_w8a8_supported(dev, n, k, self.dequant_dtype, scheme) {
                    crate::cutile::register_fp8_w8a8_shape(weight, &self.weight_scale_inv, scheme);
                    return true;
                }
            }
        }
        false
    }

    // CUDA and Vulkan keep the E4M3 bytes: decode runs the W8A16 GEMV, a prompt pass dequantizes for its matmul
    fn reads_native(&self) -> bool {
        let [_, k] = self.weight_shape;
        let block_k = match self.weight_scale_layout {
            Fp8WeightScaleLayout::Block([_, block_k]) => block_k,
            _ => k,
        };
        crate::Fp8Storage::for_device(&self.device, k) == crate::Fp8Storage::Native
            && crate::Fp8Storage::for_device(&self.device, block_k) == crate::Fp8Storage::Native
    }

    // the scales as a rank-2 grid and the block each entry covers
    fn scale_grid(&self) -> Result<(Tensor, [usize; 2])> {
        let [n, k] = self.weight_shape;
        Ok(match self.weight_scale_layout {
            Fp8WeightScaleLayout::Tensor => (self.weight_scale_inv.reshape((1, 1))?, [n, k]),
            Fp8WeightScaleLayout::Channel => (self.weight_scale_inv.reshape((n, 1))?, [1, k]),
            Fp8WeightScaleLayout::Block(block) => (self.weight_scale_inv.clone(), block),
        })
    }

    fn try_vulkan(&self, x: &Tensor) -> Result<Option<Tensor>> {
        let Some(weight) = self.weight.as_ref() else {
            return Ok(None);
        };
        let [_, k] = self.weight_shape;
        if !x.device().is_vulkan() || x.dims().last() != Some(&k) {
            return Ok(None);
        }
        let (scales, block) = self.scale_grid()?;
        vulkan_fp8_linear(x, weight, &scales, block, self.bias.as_ref())
    }

    #[cfg(feature = "cuda")]
    fn try_gemv(&self, x: &Tensor) -> Result<Option<Tensor>> {
        let Some(weight) = self.weight.as_ref() else {
            return Ok(None);
        };
        let (scales, block) = self.scale_grid()?;
        cuda_fp8_gemv(x, weight, &scales, block, self.bias.as_ref())
    }

    fn dequantize_uncached(&self) -> Result<Tensor> {
        let quantized = self
            .weight
            .as_ref()
            .ok_or_else(|| inference_tensor::Error::msg("FP8 weight is not retained"))?
            .force_contiguous()?;
        let [n, k] = self.weight_shape;
        if n == 0 || k == 0 {
            return Tensor::zeros(&self.weight_shape, self.dequant_dtype, &self.device);
        }
        let (scales, block) = self.scale_grid()?;
        if let Some(weight) = inference_tensor::vulkan::fp8_dequantize(
            &quantized,
            &scales,
            block,
            self.dequant_dtype,
        )? {
            return Ok(weight);
        }
        #[cfg(all(feature = "cuda", not(has_blockwise_fp8_kernels)))]
        if matches!(&self.device, Device::Cuda(_)) {
            let device = Device::Cpu;
            let weight = quantized.to_device(&device)?;
            let scales = scales.to_device(&device)?;
            let weight = crate::blockwise_fp8::fp8_blockwise_dequantize(
                &weight,
                &scales,
                block.to_vec(),
                self.dequant_dtype,
            )?;
            return weight.to_device(&self.device);
        }
        crate::blockwise_fp8::fp8_blockwise_dequantize(
            &quantized,
            &scales,
            block.to_vec(),
            self.dequant_dtype,
        )
    }

    fn empty_output(&self, input: &Tensor) -> Result<Option<Tensor>> {
        if input.rank() == 0 || input.dims()[..input.rank() - 1].iter().all(|dim| *dim != 0) {
            return Ok(None);
        }
        let [n, k] = self.weight_shape;
        if input.dim(input.rank() - 1)? != k {
            return Ok(None);
        }
        if !input.device().same_device(&self.device) {
            inference_tensor::bail!("FP8 weight and activation must be on the same device")
        }
        let mut shape = input.dims().to_vec();
        *shape.last_mut().unwrap() = n;
        Tensor::zeros(shape, input.dtype(), input.device()).map(Some)
    }

    #[cfg(all(feature = "cuda", feature = "cutile"))]
    fn try_cutile_w8a16(&self, input: &Tensor) -> Result<Option<Tensor>> {
        if self.activation_mode != Fp8ActivationMode::None
            || input.rank() == 0
            || !matches!(input.dtype(), DType::BF16 | DType::F16)
        {
            return Ok(None);
        }
        let Device::Cuda(dev) = input.device() else {
            return Ok(None);
        };
        let Some(weight) = self.weight.as_ref() else {
            return Ok(None);
        };
        let [n, k] = self.weight_shape;
        if !crate::cutile::fp8_w8a16_supported(dev, n, k, input.dtype())
            || !matches!(
                self.weight_scale_layout,
                Fp8WeightScaleLayout::Tensor
                    | Fp8WeightScaleLayout::Channel
                    | Fp8WeightScaleLayout::Block([128, 128])
            )
        {
            return Ok(None);
        }
        let source_shape = input.dims().to_vec();
        let rows = source_shape[..source_shape.len() - 1]
            .iter()
            .try_fold(1usize, |rows, dim| rows.checked_mul(*dim))
            .ok_or_else(|| {
                inference_tensor::Error::msg("FP8 W8A16 activation shape overflows usize")
            })?;
        let input = input.reshape((rows, k))?;
        let result = crate::cutile::cutile_fp8_w8a16(
            &input,
            weight,
            &self.weight_scale_inv,
            self.weight_scale_layout,
        )?;
        let mut output_shape = source_shape[..source_shape.len() - 1].to_vec();
        output_shape.push(n);
        let result = result.reshape(output_shape)?;
        match &self.bias {
            Some(bias) => result.broadcast_add(bias).map(Some),
            None => Ok(Some(result)),
        }
    }

    #[cfg(all(feature = "cuda", feature = "cutile"))]
    fn try_cutile_w8a8(&self, input: &Tensor) -> Result<Option<Tensor>> {
        if !matches!(
            self.activation_mode,
            Fp8ActivationMode::StaticTensor | Fp8ActivationMode::DynamicToken
        ) || input.rank() == 0
            || !matches!(
                self.weight_scale_layout,
                Fp8WeightScaleLayout::Tensor | Fp8WeightScaleLayout::Channel
            )
            || !matches!(input.dtype(), DType::BF16 | DType::F16)
        {
            return Ok(None);
        }
        let Device::Cuda(dev) = input.device() else {
            return Ok(None);
        };
        let Some(weight) = self.weight.as_ref() else {
            return Ok(None);
        };
        let [n, k] = self.weight_shape;
        let scheme = crate::cutile::Fp8W8A8Scheme {
            weight_scale: self.weight_scale_layout,
            activation: self.activation_mode,
            output_dtype: input.dtype(),
        };
        if !crate::cutile::fp8_w8a8_supported(dev, n, k, input.dtype(), scheme) {
            return Ok(None);
        }
        let result = crate::cutile::cutile_fp8_w8a8(
            input,
            crate::cutile::CutileFp8W8A8Args {
                weight,
                weight_scales: &self.weight_scale_inv,
                scheme,
                activation_scale: self.activation_scale.as_ref(),
            },
        )?;
        match &self.bias {
            Some(bias) => result.broadcast_add(bias).map(Some),
            None => Ok(Some(result)),
        }
    }
}

fn normalize_weight_scale(
    weight: &Tensor,
    weight_scale: Tensor,
    layout: Fp8WeightScaleLayout,
) -> Result<Tensor> {
    let (n, k) = weight.dims2()?;
    let weight_scale = weight_scale.to_dtype(DType::F32)?;
    match layout {
        Fp8WeightScaleLayout::Tensor => {
            if weight_scale.elem_count() != 1 {
                inference_tensor::bail!("FP8 tensor scale must contain one element")
            }
            weight_scale.reshape(())
        }
        Fp8WeightScaleLayout::Channel => {
            if weight_scale.elem_count() != n {
                inference_tensor::bail!(
                    "FP8 channel scale has {} elements, expected {n}",
                    weight_scale.elem_count()
                )
            }
            weight_scale.reshape(n)
        }
        Fp8WeightScaleLayout::Block([block_n, block_k]) => {
            if block_n == 0 || block_k == 0 {
                inference_tensor::bail!("FP8 block scale dimensions must be nonzero")
            }
            let shape = (n.div_ceil(block_n), k.div_ceil(block_k));
            if weight_scale.elem_count() != shape.0 * shape.1 {
                inference_tensor::bail!(
                    "FP8 block scale has {} elements, expected {} for shape {:?}",
                    weight_scale.elem_count(),
                    shape.0 * shape.1,
                    shape
                )
            }
            weight_scale.reshape(shape)
        }
    }
}

pub fn fp8_w8a16_linear(
    weight: Tensor,
    weight_scale: Tensor,
    weight_scale_layout: Fp8WeightScaleLayout,
    bias: Option<Tensor>,
    dequant_dtype: DType,
) -> Result<Arc<dyn QuantMethod>> {
    let weight_scale = normalize_weight_scale(&weight, weight_scale, weight_scale_layout)?;
    Ok(Arc::new(PerTensorFP8Linear::from_w8a16(
        weight,
        weight_scale,
        weight_scale_layout,
        bias,
        dequant_dtype,
    )?))
}

pub struct Fp8W8A8LinearArgs {
    pub weight: Tensor,
    pub weight_scale: Tensor,
    pub weight_scale_layout: Fp8WeightScaleLayout,
    pub activation_mode: Fp8ActivationMode,
    pub activation_scale: Option<Tensor>,
    pub bias: Option<Tensor>,
    pub dequant_dtype: DType,
}

pub fn fp8_w8a8_linear(args: Fp8W8A8LinearArgs) -> Result<Arc<dyn QuantMethod>> {
    let Fp8W8A8LinearArgs {
        weight,
        weight_scale,
        weight_scale_layout,
        activation_mode,
        activation_scale,
        bias,
        dequant_dtype,
    } = args;
    let weight_scale = normalize_weight_scale(&weight, weight_scale, weight_scale_layout)?;
    let activation_scale = activation_scale
        .map(|scale| scale.to_dtype(DType::F32)?.reshape(()))
        .transpose()?;
    Ok(Arc::new(PerTensorFP8Linear::from_parts(
        PerTensorFp8Parts {
            weight,
            weight_scale_inv: weight_scale,
            weight_scale_layout,
            activation_mode,
            activation_scale,
            bias,
            dequant_dtype,
        },
    )?))
}

impl QuantMethod for PerTensorFP8Linear {
    fn new(method: QuantMethodConfig) -> inference_tensor::Result<Self>
    where
        Self: Sized,
    {
        match method {
            QuantMethodConfig::PerTensorFP8 {
                weight,
                weight_scale_inv,
                activation_mode,
                activation_scale,
                bias,
                dequant_dtype,
            } => Self::from_parts(PerTensorFp8Parts {
                weight,
                weight_scale_inv,
                weight_scale_layout: Fp8WeightScaleLayout::Tensor,
                activation_mode,
                activation_scale,
                bias,
                dequant_dtype,
            }),
            _ => unreachable!(),
        }
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        let cached = self.dequantized_weight.lock().unwrap();
        if let Some(weight) = cached.as_ref() {
            return Ok(weight.clone());
        }
        drop(cached);
        self.dequantize_uncached()
    }

    fn forward_raw(&self, x: &Tensor) -> Result<Tensor> {
        self.stats.process(x)?;
        if let Some(result) = self.empty_output(x)? {
            return Ok(result);
        }
        #[cfg(all(feature = "cuda", feature = "cutile"))]
        if let Some(result) = self.try_cutile_w8a16(x)? {
            return Ok(result);
        }
        #[cfg(all(feature = "cuda", feature = "cutile"))]
        if let Some(result) = self.try_cutile_w8a8(x)? {
            return Ok(result);
        }
        #[cfg(feature = "cuda")]
        if let Some(result) = self.try_gemv(x)? {
            return Ok(result);
        }
        if let Some(result) = self.try_vulkan(x)? {
            return Ok(result);
        }
        let unquant = UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(
            self.dequantize_w()?,
            self.bias.clone(),
        )))?;
        unquant.forward(x)
    }

    fn quantized_act_type(&self) -> Option<DType> {
        None
    }

    fn add_delta_w(&self, _delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        inference_tensor::bail!("PerTensorFP8Linear does not support add_delta_w")
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        (DType::F8E4M3, self.device.clone())
    }

    fn has_bias(&self) -> bool {
        self.bias.is_some()
    }

    fn begin_track_stats(&self) -> Result<()> {
        self.stats.enable(self.weight_shape[1], &self.device)
    }

    fn begin_capture_inputs(&self) -> Result<()> {
        self.stats.enable_capture();
        Ok(())
    }

    fn take_captured_inputs(&self) -> Result<Vec<Tensor>> {
        self.stats.take_captured()
    }

    fn begin_track_hessian(&self) -> Result<()> {
        self.stats
            .enable_hessian(self.weight_shape[1], &self.device)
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
            self.dequant_dtype,
            self.device.clone(),
            self.weight_shape.to_vec(),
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
        let weight = self.dequantize_w()?;
        Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
            Linear::new(weight, self.bias.clone()),
        ))?)
        .apply_isq(dtype, device, n_quantized, imatrix_weight, guard)
    }
}

// Serialization structure (same as UnquantLinear):
//
impl QuantizedSerde for PerTensorFP8Linear {
    fn isq_serde_supported(&self) -> bool {
        false
    }
    fn name(&self) -> &'static str {
        "pertensor-fp8-linear"
    }
}

// decode rows through the W8A16 matvec; a prompt pass's weight dequantized for the matrix cores, as the activations'
// 16-bit type or f16 under f32 ones
pub(crate) fn vulkan_fp8_linear(
    x: &Tensor,
    weight: &Tensor,
    scales: &Tensor,
    block: [usize; 2],
    bias: Option<&Tensor>,
) -> Result<Option<Tensor>> {
    let k = weight.dim(1)?;
    let rows = x.elem_count() / k.max(1);
    let input = x.contiguous()?;
    let out = if rows <= inference_tensor::vulkan::FP8_MATVEC_MAX_ROWS {
        inference_tensor::vulkan::fp8_mat_vec(&input, weight, scales, block)?
    } else if x.dtype() == DType::F32 {
        match inference_tensor::vulkan::fp8_dequantize(weight, scales, block, DType::F16)? {
            Some(half) => inference_tensor::vulkan::linear_half_weight(&input, &half)?,
            None => None,
        }
    } else {
        inference_tensor::vulkan::fp8_dequantize(weight, scales, block, x.dtype())?
            .map(|w| input.broadcast_matmul(&w.t()?))
            .transpose()?
    };
    let Some(out) = out else {
        return Ok(None);
    };
    let out = out.to_dtype(x.dtype())?;
    Ok(Some(match bias {
        Some(bias) => out.broadcast_add(bias)?,
        None => out,
    }))
}

/// `x @ weight.T` from the E4M3 bytes, any batch shape; `None` where the GEMV can't run it.
#[cfg(feature = "cuda")]
pub(crate) fn cuda_fp8_gemv(
    x: &Tensor,
    weight: &Tensor,
    scales: &Tensor,
    block: [usize; 2],
    bias: Option<&Tensor>,
) -> Result<Option<Tensor>> {
    let (n, k) = weight.dims2()?;
    let (batch, _) = x.dims().split_at(x.rank().saturating_sub(1));
    let rows = batch.iter().product::<usize>();
    if !x.device().is_cuda()
        || x.dims().last() != Some(&k)
        || rows > crate::blockwise_fp8::FP8_W8A16_GEMV_MAX_ROWS
    {
        return Ok(None);
    }
    let x = x.contiguous()?.reshape((rows, k))?;
    let Some(out) = crate::blockwise_fp8::fp8_w8a16_gemv(&x, weight, scales, block)? else {
        return Ok(None);
    };
    let mut shape = batch.to_vec();
    shape.push(n);
    let out = out.reshape(shape)?;
    Ok(Some(match bias {
        Some(bias) => out.broadcast_add(bias)?,
        None => out,
    }))
}

#[cfg(test)]
mod tests {
    use float8::F8E4M3;
    use inference_tensor::{DType, Device, Result, Tensor};

    use super::{Fp8W8A8LinearArgs, PerTensorFP8Linear, fp8_w8a8_linear, fp8_w8a16_linear};
    use crate::{Fp8ActivationMode, Fp8WeightScaleLayout};

    #[cfg(feature = "cuda")]
    inference_tensor::gpu_cases!(cuda_cases, [cuda_fp8_linears_keep_e4m3_and_match_the_cpu]);

    // CUDA keeps the E4M3 bytes for every scale layout: the GEMV (up to 8 rows) and the prompt pass's dequantized matmul
    // both match the CPU's dequantized weight
    #[cfg(feature = "cuda")]
    fn cuda_fp8_linears_keep_e4m3_and_match_the_cpu() -> Result<()> {
        use crate::QuantMethod;
        // rows not a whole number of the GEMV's 4 warps; columns past one 512-wide warp step
        const N: usize = 70;
        const K: usize = 640;
        const BLOCK: [usize; 2] = [32, 128];
        let (cpu, gpu) = (Device::Cpu, Device::new_cuda(0)?);
        // magnitudes from E4M3's subnormals to near its max, both signs
        let values = (0..N * K)
            .map(|i| {
                let mantissa = ((i * 2_654_435_761) % 97) as f32 / 96.0 + 0.5;
                let sign = if (i * 40_503) % 3 == 0 { -1.0 } else { 1.0 };
                sign * mantissa * 2f32.powi(((i * 7) % 20) as i32 - 10)
            })
            .collect::<Vec<_>>();
        let weight = Tensor::from_vec(values, (N, K), &cpu)?.to_dtype(DType::F8E4M3)?;
        let scales = [
            (Fp8WeightScaleLayout::Tensor, Tensor::new(0.0123f32, &cpu)?),
            (
                Fp8WeightScaleLayout::Channel,
                Tensor::from_vec((0..N).map(|i| 0.01 + i as f32 * 1e-3).collect(), N, &cpu)?,
            ),
            (
                Fp8WeightScaleLayout::Block(BLOCK),
                Tensor::from_vec(
                    (0..15).map(|i| 0.02 + i as f32 * 3e-3).collect(),
                    (N.div_ceil(BLOCK[0]), K / BLOCK[1]),
                    &cpu,
                )?,
            ),
        ];
        for (layout, scale) in scales {
            let reference = PerTensorFP8Linear::from_w8a16(
                weight.clone(),
                scale.clone(),
                layout,
                None,
                DType::F32,
            )?;
            for (dtype, tolerance) in [(DType::F32, 1e-5f32), (DType::BF16, 1e-2)] {
                let layer = PerTensorFP8Linear::from_w8a16(
                    weight.to_device(&gpu)?,
                    scale.to_device(&gpu)?,
                    layout,
                    None,
                    dtype,
                )?;
                assert!(layer.weight.is_some(), "{layout:?}: E4M3 weight not kept");
                assert!(layer.dequantized_weight.lock().unwrap().is_none());
                for rows in [1usize, 3, 8, 12] {
                    let x = Tensor::from_vec(
                        (0..rows * K)
                            .map(|i| ((i * 31) % 17) as f32 / 8.0 - 1.0)
                            .collect(),
                        (rows, K),
                        &cpu,
                    )?;
                    let want = reference.forward(&x)?;
                    let got = layer
                        .forward(&x.to_dtype(dtype)?.to_device(&gpu)?)?
                        .to_dtype(DType::F32)?
                        .to_device(&cpu)?;
                    let peak = want.abs()?.max_all()?.to_scalar::<f32>()?;
                    let error = (&got - &want)?.abs()?.max_all()?.to_scalar::<f32>()? / peak;
                    assert!(
                        error < tolerance,
                        "{layout:?} {dtype:?} {rows} rows: {error}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn w8a16_constructor_normalizes_checkpoint_scale_ranks() -> Result<()> {
        let device = Device::Cpu;
        let weight = Tensor::from_vec(vec![F8E4M3::from_f32(1.0); 16], (4, 4), &device)?;
        let channel = Tensor::from_vec(vec![1f32, 2.0, 3.0, 4.0], (4, 1), &device)?;
        let layer = fp8_w8a16_linear(
            weight.clone(),
            channel,
            Fp8WeightScaleLayout::Channel,
            None,
            DType::F32,
        )?;
        let values = layer.dequantize_w()?.to_vec2::<f32>()?;
        assert_eq!(values[0], vec![1.0; 4]);
        assert_eq!(values[3], vec![4.0; 4]);

        let block = Tensor::from_vec(vec![1f32, 2.0, 3.0, 4.0], (2, 1, 2, 1), &device)?;
        let layer = fp8_w8a16_linear(
            weight,
            block,
            Fp8WeightScaleLayout::Block([2, 2]),
            None,
            DType::F32,
        )?;
        let values = layer.dequantize_w()?.to_vec2::<f32>()?;
        assert_eq!(values[0], vec![1.0, 1.0, 2.0, 2.0]);
        assert_eq!(values[3], vec![3.0, 3.0, 4.0, 4.0]);
        Ok(())
    }

    #[test]
    fn w8a8_constructor_enforces_activation_contract() -> Result<()> {
        let device = Device::Cpu;
        let weight = Tensor::from_vec(vec![F8E4M3::from_f32(1.0); 16], (4, 4), &device)?;
        let weight_scale = Tensor::new(1f32, &device)?;
        let args = |activation_mode, activation_scale| Fp8W8A8LinearArgs {
            weight: weight.clone(),
            weight_scale: weight_scale.clone(),
            weight_scale_layout: Fp8WeightScaleLayout::Tensor,
            activation_mode,
            activation_scale,
            bias: None,
            dequant_dtype: DType::F32,
        };
        assert!(fp8_w8a8_linear(args(Fp8ActivationMode::StaticTensor, None)).is_err());
        assert!(
            fp8_w8a8_linear(args(
                Fp8ActivationMode::DynamicToken,
                Some(Tensor::new(1f32, &device)?),
            ))
            .is_err()
        );
        assert!(fp8_w8a8_linear(args(Fp8ActivationMode::DynamicBlock(4), None)).is_err());
        Ok(())
    }

    #[test]
    fn unsupported_runtime_keeps_only_dequantized_weight() -> Result<()> {
        let device = Device::Cpu;
        let layer = PerTensorFP8Linear::from_w8a16(
            Tensor::from_vec(vec![F8E4M3::from_f32(1.0); 16], (4, 4), &device)?,
            Tensor::new(1f32, &device)?,
            Fp8WeightScaleLayout::Tensor,
            None,
            DType::F32,
        )?;
        assert!(layer.weight.is_none());
        assert!(layer.dequantized_weight.lock().unwrap().is_some());
        Ok(())
    }

    #[test]
    fn retained_fp8_linear_preserves_empty_leading_dimensions() -> Result<()> {
        let device = Device::Cpu;
        let weight = Tensor::from_vec(vec![F8E4M3::from_f32(1.0); 12], (3, 4), &device)?;
        let layer = fp8_w8a16_linear(
            weight,
            Tensor::new(1f32, &device)?,
            Fp8WeightScaleLayout::Tensor,
            Some(Tensor::zeros(3, DType::F32, &device)?),
            DType::F32,
        )?;
        let output = layer.forward(&Tensor::zeros((2, 0, 4), DType::F32, &device)?)?;
        assert_eq!(output.dims(), [2, 0, 3]);
        Ok(())
    }

    #[test]
    fn apply_isq_requantizes_the_dequantized_weight() -> Result<()> {
        let device = Device::Cpu;
        let layer = fp8_w8a16_linear(
            Tensor::from_vec(vec![F8E4M3::from_f32(1.5); 4 * 32], (4, 32), &device)?,
            Tensor::new(2f32, &device)?,
            Fp8WeightScaleLayout::Tensor,
            Some(Tensor::ones(4, DType::F32, &device)?),
            DType::F32,
        )?;
        crate::unquantized::assert_requantizes_its_dequantized_weight(layer)
    }
}
