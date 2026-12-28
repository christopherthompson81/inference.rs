use std::sync::{Arc, atomic::AtomicUsize};

use inference_tensor::{D, DType, Device, Result, Tensor, quantized::Quantizer};
use safetensors::tensor::Dtype;

use crate::gguf::iq_quantize::quantize_rows;
use crate::uqff::{UqffHeaderMatch, UqffLayerHeaderView};
use crate::{
    ImatrixLayerStats, IsqType, Mxfp4TensorNames, QuantMethod, QuantMethodConfig,
    QuantizeOntoGuard, QuantizedConfig, QuantizedSerde, QuantizedSerdeType, Shard,
    ShardedVarBuilder, UqffReader, UqffTensor,
};

#[cfg(feature = "cuda")]
pub(crate) mod ffi;
#[cfg(feature = "cuda")]
pub(crate) mod ops;

/// MXFP4 block size (32 elements per scale)
pub const MXFP4_BLOCK_SIZE: usize = 32;

pub(crate) const N_BITS: usize = 4;

#[derive(Debug)]
pub struct MXFP4Layer {
    /// Packed FP4 weights: [N, K/2] or [num_experts, N, K/2]
    /// Each byte contains 2 FP4 values (low nibble = k, high nibble = k+1)
    blocks: Tensor,
    /// E8M0 scales: [N, K/32] or [num_experts, N, K/32]
    /// Each byte is an 8-bit exponent with bias 127
    scales: Tensor,
    /// Optional bias: [N] or [num_experts, N]
    bias: Option<Tensor>,
    stats: ImatrixLayerStats,
}

impl MXFP4Layer {
    pub(crate) fn inspect_uqff_header(layer: &UqffLayerHeaderView<'_>) -> Option<UqffHeaderMatch> {
        const WEIGHT_SUFFIXES: &[&str] = &["weight", "weight.format", "weight.scales"];
        if layer.exact_weight_suffixes(WEIGHT_SUFFIXES) && layer.scalar("weight.format", Dtype::U8)
        {
            Some(UqffHeaderMatch {
                serde_type: QuantizedSerdeType::Mxfp4,
            })
        } else {
            None
        }
    }

    pub(crate) fn stored_label_from_uqff_tensors(
        _tensors: &[UqffTensor],
        _prefix: &str,
    ) -> Result<String> {
        Ok("mxfp4".to_string())
    }
}

impl QuantMethod for MXFP4Layer {
    fn new(method: QuantMethodConfig) -> inference_tensor::Result<Self>
    where
        Self: Sized,
    {
        match method {
            QuantMethodConfig::Gguf { .. }
            | QuantMethodConfig::GptqAwq { .. }
            | QuantMethodConfig::Hqq { .. }
            | QuantMethodConfig::Dummy
            | QuantMethodConfig::FP8 { .. }
            | QuantMethodConfig::Bnb { .. }
            | QuantMethodConfig::BlockwiseFP8 { .. }
            | QuantMethodConfig::PerTensorFP8 { .. }
            | QuantMethodConfig::Unquantized(_)
            | QuantMethodConfig::Afq { .. } => unreachable!(),
            QuantMethodConfig::MXFP4 {
                blocks,
                scales,
                bias,
            } => Ok(Self {
                blocks,
                scales,
                bias,
                stats: ImatrixLayerStats::empty(),
            }),
        }
    }

    fn dequantize_w(&self) -> Result<inference_tensor::Tensor> {
        self.dequantize_weights_to(self.blocks.device())
    }

    fn weight_dims(&self) -> Option<Vec<usize>> {
        let mut dims = self.blocks.dims().to_vec();
        *dims.last_mut()? *= 2;
        Some(dims)
    }

    fn embedding_forward_raw(&self, ids: &Tensor) -> Result<Tensor> {
        let (_, k_half) = self.blocks.dims2()?;
        let mut output_shape = ids.dims().to_vec();
        output_shape.push(k_half * 2);

        let ids = ids
            .to_device(self.blocks.device())?
            .flatten_all()?
            .contiguous()?;
        let blocks = self.blocks.index_select(&ids, 0)?;
        let scales = self.scales.index_select(&ids, 0)?;
        Self::dequantize_rows(&blocks, &scales)?.reshape(output_shape)
    }

    fn forward_raw(&self, x: &Tensor) -> Result<Tensor> {
        self.stats.process(x)?;
        #[cfg(feature = "cuda")]
        if matches!(x.device(), Device::Cuda(_)) && ffi::HAVE_MXFP4_GEMM_KERNELS {
            let orig_dims = x.dims().to_vec();
            let x_2d = if orig_dims.len() > 2 {
                let features = orig_dims[orig_dims.len() - 1];
                let batch_size: usize = orig_dims[..orig_dims.len() - 1].iter().product();
                x.reshape((batch_size, features))?
            } else {
                x.clone()
            };

            let result = ops::mxfp4_matmul(&x_2d, &self.blocks, &self.scales, self.bias.as_ref())?;

            if orig_dims.len() > 2 {
                let mut new_dims = orig_dims[..orig_dims.len() - 1].to_vec();
                new_dims.push(result.dim(1)?);
                return result.reshape(new_dims);
            }
            return Ok(result);
        }

        #[cfg(feature = "metal")]
        if x.device().is_metal() {
            return crate::fp4_metal::matmul(&self.metal_weight()?, x);
        }

        self.forward_dequantize(x)
    }

    // `x` holds a row per token, which each of its experts reads, or a row per route
    fn gather_forward_raw(&self, x: &Tensor, indices: &Tensor) -> Result<Tensor> {
        let (topk, cols) = (indices.dim(D::Minus1)?, x.dim(D::Minus1)?);
        let tokens = indices.elem_count() / topk;
        let mut out_dims = indices.dims().to_vec();
        out_dims.push(self.blocks.dim(1)?);
        let x = if x.elem_count() == tokens * cols {
            x.reshape((tokens, cols))?
        } else {
            x.reshape((tokens, topk, cols))?
        };
        self.gather_flat(&x, &indices.reshape((tokens, topk))?)?
            .reshape(out_dims)
    }

    fn quantized_act_type(&self) -> Option<DType> {
        None
    }

    fn add_delta_w(&self, _delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        inference_tensor::bail!("MXFP4Layer does not support add_delta_w")
    }

    fn dtype_and_device(&self) -> (DType, inference_tensor::Device) {
        (DType::BF16, self.scales.device().clone())
    }

    fn has_bias(&self) -> bool {
        self.bias.is_some()
    }

    fn begin_track_stats(&self) -> Result<()> {
        let dims = self.blocks.dims();
        let in_dim = dims[dims.len() - 1] * 2;
        if dims.len() == 3 {
            self.stats
                .enable_routed(dims[0], in_dim, self.blocks.device())
        } else {
            self.stats.enable(in_dim, self.blocks.device())
        }
    }

    fn begin_capture_inputs(&self) -> Result<()> {
        self.stats.enable_capture();
        Ok(())
    }

    fn take_captured_inputs(&self) -> Result<Vec<Tensor>> {
        self.stats.take_captured()
    }

    fn begin_track_hessian(&self) -> Result<()> {
        let dims = self.blocks.dims();
        let in_dim = dims[dims.len() - 1] * 2;
        if dims.len() == 3 {
            self.stats.enable_routed_hessian(dims[0], in_dim)
        } else {
            self.stats.enable_hessian(in_dim, self.blocks.device())
        }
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
        let mut shape = self.blocks.dims().to_vec();
        if let Some(last) = shape.last_mut() {
            *last = last.saturating_mul(2);
        }
        if shape.len() == 3 && request.ty.is_some_and(|ty| !Self::supports_stacked_isq(ty)) {
            inference_tensor::bail!(
                "Cannot requantize packed MXFP4 expert weights to {}: that target does not support stacked expert gather. Use a Q*K/Q*_0/Q*_1 target, AFQ, MXFP4, or omit ISQ.",
                request.ty.expect("rank-3 rejection requires an ISQ target")
            );
        }
        Ok(crate::plan_weight_isq(
            DType::BF16,
            self.scales.device().clone(),
            shape,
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
        if dtype.is_none() || (dtype == Some(IsqType::MXFP4) && imatrix_weight.is_none()) {
            let blocks = self.blocks.to_device(&device)?;
            let scales = self.scales.to_device(&device)?;
            let bias = self
                .bias
                .as_ref()
                .map(|bias| bias.to_device(&device))
                .transpose()?;
            return Ok(Arc::new(Self::from_parts(blocks, scales, bias)));
        }

        let weight = self.dequantize_weights_to(&Device::Cpu)?;
        let bias = self
            .bias
            .as_ref()
            .map(|bias| bias.to_device(&Device::Cpu))
            .transpose()?;

        if weight.rank() == 3 {
            let Some(dtype) = dtype else {
                return Arc::new(crate::UnquantLinear::new(QuantMethodConfig::Unquantized(
                    inference_tensor::nn::Linear::new(weight, bias),
                ))?)
                .apply_isq(None, device, n_quantized, imatrix_weight, guard);
            };

            if inference_tensor::quantized::GgmlDType::try_from(dtype).is_ok() {
                n_quantized.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let weight = crate::GgufMatMul::quantize_expert_stack(
                    &weight,
                    dtype,
                    imatrix_weight.as_deref(),
                    &device,
                    guard,
                )?;
                let bias = bias
                    .map(|bias| bias.to_dtype(DType::F32)?.to_device(&device))
                    .transpose()?;
                return Ok(Arc::new(crate::GgufMatMul::from_qtensor(weight, bias)?));
            }

            if !Self::supports_stacked_isq(dtype) {
                inference_tensor::bail!(
                    "Cannot requantize packed MXFP4 expert weights to {dtype}: that target does not support stacked expert gather. Use a Q*K/Q*_0/Q*_1 target, AFQ, MXFP4, or omit ISQ."
                );
            }
        }

        Arc::new(crate::UnquantLinear::new(QuantMethodConfig::Unquantized(
            inference_tensor::nn::Linear::new(weight, bias),
        ))?)
        .apply_isq(dtype, device, n_quantized, imatrix_weight, guard)
    }
}

impl MXFP4Layer {
    pub fn supports_stacked_isq(ty: IsqType) -> bool {
        ty.supports_stacked_gather() || ty == IsqType::MXFP4
    }

    #[cfg(all(test, feature = "metal"))]
    pub(crate) fn parts(&self) -> (&Tensor, &Tensor, Option<&Tensor>) {
        (&self.blocks, &self.scales, self.bias.as_ref())
    }

    #[cfg(feature = "metal")]
    pub(crate) fn metal_weight(&self) -> Result<crate::fp4_metal::Weight<'_>> {
        let (experts, rows, half) = match *self.blocks.dims() {
            [experts, rows, half] => (experts, rows, half),
            _ => (1, self.blocks.dim(0)?, self.blocks.dim(1)?),
        };
        Ok(crate::fp4_metal::Weight {
            format: crate::metal_kernels::Fp4Format::Mxfp4,
            codes: crate::fp4_metal::Codes::Parts {
                weight: &self.blocks,
                scales: &self.scales,
            },
            dims: (experts, rows, half * 2),
            scale: 1.0,
            scales: None,
            bias: self.bias.as_ref(),
            input_scales: None,
        })
    }

    pub fn from_parts(blocks: Tensor, scales: Tensor, bias: Option<Tensor>) -> Self {
        Self {
            blocks,
            scales,
            bias,
            stats: ImatrixLayerStats::empty(),
        }
    }

    fn from_uqff(reader: &UqffReader, key: &str, device: &Device, shard: Shard) -> Result<Self> {
        // Logical dims: blocks pack 2 FP4 input elements per byte along the last dim.
        let blocks_dims = reader.tensor_dims(&format!("{key}.weight"))?;
        let mut dims = blocks_dims.clone();
        *dims.last_mut().expect("MXFP4 blocks are non-empty") *= 2;
        let range = crate::uqff::shard_range(shard, &dims)?;
        let (blocks_range, scales_range) = match range {
            None => (None, None),
            Some((dim, start, len)) if dim == dims.len() - 1 => {
                if !start.is_multiple_of(MXFP4_BLOCK_SIZE) || !len.is_multiple_of(MXFP4_BLOCK_SIZE)
                {
                    inference_tensor::bail!(
                        "Sharding the MXFP4 packed dim requires alignment of {MXFP4_BLOCK_SIZE}: start {start}, len {len}."
                    );
                }
                (
                    Some((dim, start / 2, len / 2)),
                    Some((dim, start / MXFP4_BLOCK_SIZE, len / MXFP4_BLOCK_SIZE)),
                )
            }
            some => (some, some),
        };
        let blocks = reader.load_tensor_sharded(&format!("{key}.weight"), device, blocks_range)?;
        let scales =
            reader.load_tensor_sharded(&format!("{key}.weight.scales"), device, scales_range)?;
        let bias = reader.load_bias(key, device, range, dims.len())?;
        Ok(Self::from_parts(blocks, scales, bias))
    }

    /// Check if the device supports MXFP4 operations
    fn device_supported(_device: &Device) -> bool {
        #[cfg(feature = "cuda")]
        if matches!(_device, Device::Cuda(_)) {
            return ffi::HAVE_MXFP4_GEMM_KERNELS;
        }
        #[cfg(feature = "metal")]
        let metal = _device.is_metal();
        #[cfg(not(feature = "metal"))]
        let metal = false;
        metal
    }

    /// Quantize an unquantized weight tensor to MXFP4, with the codes and scales of the GGUF type's encoder.
    /// weight shape: `[N, K]`, bias shape: `[N]` (optional)
    pub fn quantize(
        weight: &Tensor,
        bias: Option<Tensor>,
        device: &Device,
    ) -> Result<Arc<dyn QuantMethod>> {
        let dims = weight.dims2()?;
        let (n, k) = (dims.0, dims.1);

        if k % MXFP4_BLOCK_SIZE != 0 {
            inference_tensor::bail!(
                "MXFP4 quantization requires K ({k}) divisible by block size ({MXFP4_BLOCK_SIZE})"
            );
        }

        #[cfg(feature = "cuda")]
        if let Device::Cuda(dev) = device {
            let weight_gpu = weight.to_device(device)?;
            let (blocks, scales) =
                crate::gguf::quantize_cuda::quantize_mxfp4_layer(dev, &weight_gpu)?;
            let bias = bias.map(|b| b.to_device(device)).transpose()?;
            return Ok(Arc::new(Self::from_parts(blocks, scales, bias)));
        }

        let bias = bias.map(|b| b.to_device(device)).transpose()?;
        if device.is_vulkan()
            && let Some(bytes) =
                inference_tensor::vulkan::mxfp4_quantize(&weight.to_device(device)?)?
        {
            let bytes = bytes.flatten_all()?.to_vec1::<u8>()?;
            return crate::gguf_linear_b(crate::GgufType::Mxfp4, &[n, k], bytes, bias, device);
        }

        // widened on the host: the device would dispatch a conversion only to read it back
        let values = weight
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let bytes = quantize_rows(
            crate::GgufType::Mxfp4,
            k,
            &values,
            None,
            Quantizer::LlamaCpp,
        )?;
        if device.is_vulkan() {
            return crate::gguf_linear_b(crate::GgufType::Mxfp4, &[n, k], bytes, bias, device);
        }
        let layer = Self::from_gguf_blocks(&bytes, &[n, k], bias)?;
        Ok(Arc::new(Self::from_parts(
            layer.blocks.to_device(device)?,
            layer.scales.to_device(device)?,
            layer.bias,
        )))
    }

    // Vulkan has none of this layer's kernels, where its forward would dequantize on the host each call: there the same
    // values run as GGUF MXFP4 blocks, which write this layer's UQFF back; the CPU keeps the layer (and its embedding)
    fn on_vulkan(
        blocks: Tensor,
        scales: Tensor,
        bias: Option<Tensor>,
        dims: &[usize],
        device: &Device,
    ) -> Result<Arc<dyn QuantMethod>> {
        if device.is_vulkan() {
            return Self::on_device(blocks, scales, bias, dims, device);
        }
        Ok(Arc::new(Self::from_parts(blocks, scales, bias)))
    }

    pub fn linear_b(
        in_dim: usize,
        out_dim: usize,
        config: &QuantizedConfig,
        bias: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Arc<dyn QuantMethod>> {
        let QuantizedConfig::MXFP4 {} = config else {
            inference_tensor::bail!("Unexpected quantization config.")
        };

        let blocks = vb.get_with_hints_dtype(
            (out_dim, in_dim / 2),
            "blocks",
            Default::default(),
            DType::U8,
        )?;
        let scales = vb.get_with_hints_dtype(
            (out_dim, in_dim / MXFP4_BLOCK_SIZE),
            "scales",
            Default::default(),
            DType::U8,
        )?;

        let bias = if bias {
            Some(vb.get((out_dim,), "bias")?)
        } else {
            None
        };
        Self::on_device(blocks, scales, bias, &[out_dim, in_dim], vb.device())
    }

    pub fn packed_linear_b(
        num_local_experts: usize,
        in_dim: usize,
        out_dim: usize,
        config: &QuantizedConfig,
        bias: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Arc<dyn QuantMethod>> {
        let QuantizedConfig::MXFP4 {} = config else {
            inference_tensor::bail!("Unexpected quantization config.")
        };

        let blocks = vb.get_with_hints_dtype(
            (num_local_experts, out_dim, in_dim / 2),
            "blocks",
            Default::default(),
            DType::U8,
        )?;
        let scales = vb.get_with_hints_dtype(
            (num_local_experts, out_dim, in_dim / MXFP4_BLOCK_SIZE),
            "scales",
            Default::default(),
            DType::U8,
        )?;

        let bias = if bias {
            Some(vb.get((num_local_experts, out_dim), "bias")?)
        } else {
            None
        };
        Self::on_device(
            blocks,
            scales,
            bias,
            &[num_local_experts, out_dim, in_dim],
            vb.device(),
        )
    }

    /// Loads a checkpoint's MXFP4 linear, or its plain `weight` where the format keeps codes under another name and the
    /// checkpoint has none.
    pub fn checkpoint_linear_b(
        in_dim: usize,
        out_dim: usize,
        names: Mxfp4TensorNames,
        bias: bool,
        hints: Shard,
        vb: ShardedVarBuilder,
    ) -> Result<Arc<dyn QuantMethod>> {
        if !vb.contains_tensor(names.codes) {
            if vb.contains_tensor("weight") {
                crate::fp8_config::require_plain_weight(&vb)?;
                let weight = vb.get_with_hints((out_dim, in_dim), "weight", hints)?;
                let bias = if bias {
                    Some(vb.get((out_dim,), "bias")?)
                } else {
                    None
                };
                return Ok(Arc::new(crate::UnquantLinear::new(
                    QuantMethodConfig::Unquantized(inference_tensor::nn::Linear::new(weight, bias)),
                )?));
            }
            return crate::make_dummy_or_error("mxfp4_linear", &vb, &[names.codes, "weight"]);
        }
        if !in_dim.is_multiple_of(MXFP4_BLOCK_SIZE) {
            inference_tensor::bail!(
                "MXFP4 input dimension {in_dim} must be divisible by {MXFP4_BLOCK_SIZE}"
            );
        }
        let range = crate::shard_range(hints, &[out_dim, in_dim])?;
        if let Some((1, offset, len)) = range
            && (!offset.is_multiple_of(MXFP4_BLOCK_SIZE) || !len.is_multiple_of(MXFP4_BLOCK_SIZE))
        {
            inference_tensor::bail!("MXFP4 input shards must align to {MXFP4_BLOCK_SIZE} elements");
        }
        let packed_shard = |packing| crate::uqff::packed_shard(range, 1, packing);
        let blocks = vb.get_with_hints_dtype(
            (out_dim, in_dim / 2),
            names.codes,
            packed_shard(2),
            DType::U8,
        )?;
        let scales = vb.get_with_hints_dtype(
            (out_dim, in_dim / MXFP4_BLOCK_SIZE),
            names.scale,
            packed_shard(MXFP4_BLOCK_SIZE),
            DType::U8,
        )?;
        let bias = if bias {
            crate::uqff::checkpoint_bias(&vb, &[out_dim], range)?
        } else {
            None
        };
        let (local_out, local_in_half) = blocks.dims2()?;
        Self::on_device(
            blocks,
            scales,
            bias,
            &[local_out, local_in_half * 2],
            vb.device(),
        )
    }

    /// As [`Self::checkpoint_linear_b`] for one projection of every expert, stacked `[E, out, in]`.
    pub fn checkpoint_experts(
        in_dim: usize,
        out_dim: usize,
        names: Mxfp4TensorNames,
        builders: &[ShardedVarBuilder],
        device: &Device,
    ) -> Result<Arc<dyn QuantMethod>> {
        if builders.is_empty() {
            inference_tensor::bail!("MXFP4 expert loading requires at least one expert");
        }
        if !builders[0].contains_tensor(names.codes) && builders[0].contains_tensor("weight") {
            let weights = builders
                .iter()
                .map(|vb| {
                    crate::fp8_config::require_plain_weight(vb)?;
                    vb.get((out_dim, in_dim), "weight")
                })
                .collect::<Result<Vec<_>>>()?;
            return Ok(Arc::new(crate::UnquantLinear::new(
                QuantMethodConfig::Unquantized(inference_tensor::nn::Linear::new(
                    Tensor::stack(&weights, 0)?,
                    None,
                )),
            )?));
        }
        let (blocks, scales) = Self::stacked_experts(in_dim, out_dim, names, builders)?;
        Self::on_device(
            blocks,
            scales,
            None,
            &[builders.len(), out_dim, in_dim],
            device,
        )
    }

    /// The same experts as one stack of GGUF blocks on the host; None where the checkpoint holds plain weights.
    pub(crate) fn expert_blocks(
        in_dim: usize,
        out_dim: usize,
        names: Mxfp4TensorNames,
        builders: &[ShardedVarBuilder],
    ) -> Result<Option<Vec<u8>>> {
        if !builders.iter().all(|vb| vb.contains_tensor(names.codes)) {
            return Ok(None);
        }
        let (blocks, scales) = Self::stacked_experts(in_dim, out_dim, names, builders)?;
        Self::gguf_blocks(&blocks, &scales).map(Some)
    }

    fn stacked_experts(
        in_dim: usize,
        out_dim: usize,
        names: Mxfp4TensorNames,
        builders: &[ShardedVarBuilder],
    ) -> Result<(Tensor, Tensor)> {
        if !in_dim.is_multiple_of(MXFP4_BLOCK_SIZE) {
            inference_tensor::bail!(
                "MXFP4 input dimension {in_dim} must be divisible by {MXFP4_BLOCK_SIZE}"
            );
        }
        let mut blocks = Vec::with_capacity(builders.len());
        let mut scales = Vec::with_capacity(builders.len());
        for vb in builders {
            blocks.push(vb.get_with_hints_dtype(
                (out_dim, in_dim / 2),
                names.codes,
                Shard::default(),
                DType::U8,
            )?);
            scales.push(vb.get_with_hints_dtype(
                (out_dim, in_dim / MXFP4_BLOCK_SIZE),
                names.scale,
                Shard::default(),
                DType::U8,
            )?);
        }
        Ok((Tensor::stack(&blocks, 0)?, Tensor::stack(&scales, 0)?))
    }

    /// Load GPT-OSS style MXFP4 experts (combined gate_up_proj format).
    ///
    /// GPT-OSS stores tensors as:
    /// - `{name}_blocks`: [num_experts, out_dim, num_blocks, 16] where 16 bytes = 32 FP4 values
    /// - `{name}_scales`: [num_experts, out_dim, num_blocks]
    /// - `{name}_bias`: [num_experts, out_dim]
    ///
    /// This function loads and reshapes the 4D blocks tensor to 3D [num_experts, out_dim, in_dim/2].
    pub fn packed_gptoss_linear(
        num_local_experts: usize,
        in_dim: usize,
        out_dim: usize,
        bias: bool,
        name: &str,
        vb: ShardedVarBuilder,
    ) -> Result<Arc<dyn QuantMethod>> {
        let num_blocks = in_dim / MXFP4_BLOCK_SIZE;

        let blocks_4d = vb.get_with_hints_dtype(
            (num_local_experts, out_dim, num_blocks, 16),
            &format!("{name}_blocks"),
            Default::default(),
            DType::U8,
        )?;

        let blocks = blocks_4d.reshape((num_local_experts, out_dim, num_blocks * 16))?;

        let scales = vb.get_with_hints_dtype(
            (num_local_experts, out_dim, num_blocks),
            &format!("{name}_scales"),
            Default::default(),
            DType::U8,
        )?;

        let bias = if bias {
            Some(vb.get((num_local_experts, out_dim), &format!("{name}_bias"))?)
        } else {
            None
        };
        Self::on_device(
            blocks,
            scales,
            bias,
            &[num_local_experts, out_dim, in_dim],
            vb.device(),
        )
    }

    // without this layer's kernels (CPU, Vulkan) the same values run as GGUF MXFP4 blocks on the raw kernels, where its
    // own forward would dequantize the whole weight on the host each call
    fn on_device(
        blocks: Tensor,
        scales: Tensor,
        bias: Option<Tensor>,
        dims: &[usize],
        device: &Device,
    ) -> Result<Arc<dyn QuantMethod>> {
        if Self::device_supported(device) {
            return Ok(Arc::new(Self::from_parts(blocks, scales, bias)));
        }
        let bytes = Self::gguf_blocks(&blocks, &scales)?;
        crate::gguf_linear_b(crate::GgufType::Mxfp4, dims, bytes, bias, device)
    }

    /// The layer `gguf_blocks` made `bytes` from: `dims` the weight's logical `[.., rows, cols]`.
    pub(crate) fn from_gguf_blocks(
        bytes: &[u8],
        dims: &[usize],
        bias: Option<Tensor>,
    ) -> Result<Self> {
        const FILE_BLOCK: usize = 1 + MXFP4_BLOCK_SIZE / 2;
        let Some(&cols) = dims.last() else {
            inference_tensor::bail!("MXFP4 blocks without a shape");
        };
        let count: usize = dims.iter().product();
        if !cols.is_multiple_of(MXFP4_BLOCK_SIZE)
            || bytes.len() != count / MXFP4_BLOCK_SIZE * FILE_BLOCK
        {
            inference_tensor::bail!("{} bytes are not MXFP4 blocks of {dims:?}", bytes.len());
        }
        let mut pairs = Vec::with_capacity(count / 2);
        let mut scales = Vec::with_capacity(count / MXFP4_BLOCK_SIZE);
        for block in bytes.as_chunks::<FILE_BLOCK>().0 {
            scales.push(block[0]);
            let value = |i: usize| {
                (block[1 + i % (MXFP4_BLOCK_SIZE / 2)] >> (4 * (i / (MXFP4_BLOCK_SIZE / 2)))) & 0x0f
            };
            pairs.extend((0..MXFP4_BLOCK_SIZE / 2).map(|b| value(2 * b) | (value(2 * b + 1) << 4)));
        }
        let shape = |last: usize| {
            let mut d = dims.to_vec();
            *d.last_mut().expect("checked above") = last;
            d
        };
        Ok(Self::from_parts(
            Tensor::from_vec(pairs, shape(cols / 2), &Device::Cpu)?,
            Tensor::from_vec(scales, shape(cols / MXFP4_BLOCK_SIZE), &Device::Cpu)?,
            bias,
        ))
    }

    // GGUF's MXFP4 block: the E8M0 scale, then 16 bytes holding values j and j + 16 in each byte's low and high nibble
    fn gguf_blocks(blocks: &Tensor, scales: &Tensor) -> Result<Vec<u8>> {
        let blocks = blocks
            .flatten_all()?
            .to_device(&Device::Cpu)?
            .to_vec1::<u8>()?;
        let scales = scales
            .flatten_all()?
            .to_device(&Device::Cpu)?
            .to_vec1::<u8>()?;
        let mut out = Vec::with_capacity(scales.len() * (1 + MXFP4_BLOCK_SIZE / 2));
        for (pairs, &scale) in blocks
            .as_chunks::<{ MXFP4_BLOCK_SIZE / 2 }>()
            .0
            .iter()
            .zip(&scales)
        {
            out.push(scale);
            out.extend(crate::gguf::split_nibble_pairs(pairs));
        }
        Ok(out)
    }

    /// Combined FP4 x E8M0 dequant table: `DEQUANT_LUT[scale][nibble]`.
    /// For each of the 256 possible E8M0 scale values, stores the 16 possible
    /// dequantized values (FP4_LUT[nibble] * 2^(scale - 127)).
    /// This turns dequantization into a single table lookup per element.
    const DEQUANT_LUT: [[f32; 16]; 256] = {
        let mut lut = [[0.0f32; 16]; 256];
        let fp4: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let mut s = 0u32;
        while s < 256 {
            let scale_factor = f32::from_bits(s << 23);
            let mut n = 0;
            while n < 16 {
                lut[s as usize][n] = fp4[n] * scale_factor;
                n += 1;
            }
            s += 1;
        }
        lut
    };

    /// Dequantize MXFP4 weights to f32
    /// blocks: [num_experts, N, K/2] packed bytes
    /// scales: [num_experts, N, K/32] E8M0 scales
    /// Returns: [num_experts, N, K] f32 weights
    fn dequantize_weights_to(&self, device: &Device) -> Result<Tensor> {
        let blocks_dims = self.blocks.dims();

        let (num_experts, n, k_half) = if blocks_dims.len() == 3 {
            (blocks_dims[0], blocks_dims[1], blocks_dims[2])
        } else {
            (1, blocks_dims[0], blocks_dims[1])
        };
        let k = k_half * 2;
        let num_blocks_per_row = k / MXFP4_BLOCK_SIZE;

        let blocks_cpu = self.blocks.to_device(&Device::Cpu)?;
        let scales_cpu = self.scales.to_device(&Device::Cpu)?;

        let blocks_data: Vec<u8> = blocks_cpu.flatten_all()?.to_vec1()?;
        let scales_data: Vec<u8> = scales_cpu.flatten_all()?.to_vec1()?;

        let mut weights = vec![0f32; num_experts * n * k];
        let half_block = MXFP4_BLOCK_SIZE / 2; // 16 packed bytes per block

        for expert in 0..num_experts {
            for row in 0..n {
                let blocks_row = expert * n * k_half + row * k_half;
                let scales_row = expert * n * num_blocks_per_row + row * num_blocks_per_row;
                let weights_row = expert * n * k + row * k;

                for blk in 0..num_blocks_per_row {
                    let scale = scales_data[scales_row + blk] as usize;
                    let dequant = &Self::DEQUANT_LUT[scale];
                    let blk_bytes = &blocks_data[blocks_row + blk * half_block..];
                    let w_out = &mut weights[weights_row + blk * MXFP4_BLOCK_SIZE..];

                    for byte_i in 0..half_block {
                        let packed = blk_bytes[byte_i];
                        w_out[byte_i * 2] = dequant[(packed & 0x0F) as usize];
                        w_out[byte_i * 2 + 1] = dequant[((packed >> 4) & 0x0F) as usize];
                    }
                }
            }
        }

        let shape = if blocks_dims.len() == 3 {
            vec![num_experts, n, k]
        } else {
            vec![n, k]
        };

        Tensor::from_vec(weights, shape.as_slice(), &Device::Cpu)?
            .to_dtype(DType::BF16)?
            .to_device(device)
    }

    fn dequantize_rows(blocks: &Tensor, scales: &Tensor) -> Result<Tensor> {
        use rayon::prelude::*;

        let (num_rows, k_half) = blocks.dims2()?;
        let k = k_half * 2;
        let num_blocks_per_row = k / MXFP4_BLOCK_SIZE;
        let half_block = MXFP4_BLOCK_SIZE / 2;
        let blocks_data = blocks
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<u8>()?;
        let scales_data = scales
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<u8>()?;
        let mut weights = vec![0f32; num_rows * k];

        weights
            .par_chunks_mut(k)
            .enumerate()
            .for_each(|(row, weights_row)| {
                let blocks_row = row * k_half;
                let scales_row = row * num_blocks_per_row;
                for blk in 0..num_blocks_per_row {
                    let scale = scales_data[scales_row + blk] as usize;
                    let dequant = &Self::DEQUANT_LUT[scale];
                    let block_start = blocks_row + blk * half_block;
                    let output_start = blk * MXFP4_BLOCK_SIZE;
                    for byte_i in 0..half_block {
                        let packed = blocks_data[block_start + byte_i];
                        weights_row[output_start + byte_i * 2] = dequant[(packed & 0x0F) as usize];
                        weights_row[output_start + byte_i * 2 + 1] =
                            dequant[((packed >> 4) & 0x0F) as usize];
                    }
                }
            });

        Tensor::from_vec(weights, (num_rows, k), &Device::Cpu)?
            .to_device(blocks.device())?
            .to_dtype(DType::BF16)
    }

    /// CPU forward pass: blocked dequant + matmul to avoid full weight allocation.
    /// Processes MXFP4_BLOCK_SIZE (32) input columns at a time, dequantizing only
    /// the needed weight slice before accumulating partial results.
    fn forward_dequantize(&self, x: &Tensor) -> Result<Tensor> {
        let orig_dims = x.dims().to_vec();

        let x_2d = if orig_dims.len() > 2 {
            let features = orig_dims[orig_dims.len() - 1];
            let batch_size: usize = orig_dims[..orig_dims.len() - 1].iter().product();
            x.reshape((batch_size, features))?
        } else {
            x.clone()
        };

        let x_f32 = x_2d.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
        let (m, k) = x_f32.dims2()?;

        let blocks_dims = self.blocks.dims();
        let n = if blocks_dims.len() == 3 {
            blocks_dims[1]
        } else {
            blocks_dims[0]
        };
        let num_blocks_per_row = k / MXFP4_BLOCK_SIZE;
        let half_block = MXFP4_BLOCK_SIZE / 2;

        let blocks_cpu = self.blocks.to_device(&Device::Cpu)?;
        let scales_cpu = self.scales.to_device(&Device::Cpu)?;
        let blocks_data: Vec<u8> = blocks_cpu.flatten_all()?.to_vec1()?;
        let scales_data: Vec<u8> = scales_cpu.flatten_all()?.to_vec1()?;
        let x_data: Vec<f32> = x_f32.flatten_all()?.to_vec1()?;

        // output: [m, n], accumulate x @ W^T in blocks of 32 columns
        let mut output = vec![0f32; m * n];
        let k_half = k / 2;

        for blk in 0..num_blocks_per_row {
            let col_start = blk * MXFP4_BLOCK_SIZE;

            for row in 0..n {
                let scale = scales_data[row * num_blocks_per_row + blk] as usize;
                let dequant = &Self::DEQUANT_LUT[scale];
                let blk_bytes = &blocks_data[row * k_half + blk * half_block..];

                // Dequantize this block of 32 weights for this output row
                let mut w_block = [0f32; MXFP4_BLOCK_SIZE];
                for byte_i in 0..half_block {
                    let packed = blk_bytes[byte_i];
                    w_block[byte_i * 2] = dequant[(packed & 0x0F) as usize];
                    w_block[byte_i * 2 + 1] = dequant[((packed >> 4) & 0x0F) as usize];
                }

                // Accumulate dot product for all tokens against this weight block
                for token in 0..m {
                    let x_row = &x_data[token * k + col_start..];
                    let mut acc = 0f32;
                    for i in 0..MXFP4_BLOCK_SIZE {
                        acc += x_row[i] * w_block[i];
                    }
                    output[token * n + row] += acc;
                }
            }
        }

        let mut result = Tensor::from_vec(output, (m, n), &Device::Cpu)?
            .to_device(x.device())?
            .to_dtype(x.dtype())?;

        if let Some(bias) = &self.bias {
            result = result.broadcast_add(bias)?;
        }

        if orig_dims.len() > 2 {
            let mut new_dims = orig_dims[..orig_dims.len() - 1].to_vec();
            new_dims.push(result.dim(1)?);
            result = result.reshape(new_dims)?;
        }

        Ok(result)
    }

    // `x` `[tokens, cols]` or `[tokens, topk, cols]`, `indices` `[tokens, topk]`
    fn gather_flat(&self, x: &Tensor, indices: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if matches!(x.device(), Device::Cuda(_)) && ffi::HAVE_MXFP4_GEMM_KERNELS {
            return ops::mxfp4_indexed_moe_gemm(
                x,
                &self.blocks,
                &self.scales,
                self.bias.as_ref(),
                indices,
            );
        }

        #[cfg(feature = "metal")]
        if x.device().is_metal() {
            let x = x.reshape((indices.dim(0)?, (), x.dim(D::Minus1)?))?;
            return crate::fp4_metal::gather(&self.metal_weight()?, &x, indices);
        }

        self.gather_forward_dequantize(x, indices)
    }

    /// CPU MoE forward: blocked dequant per (token, expert) pair.
    /// Avoids dequantizing all experts, only touches the needed weight blocks.
    fn gather_forward_dequantize(&self, x: &Tensor, indices: &Tensor) -> Result<Tensor> {
        let x_dims = x.dims();
        let indices_dims = indices.dims();

        let (num_tokens, topk, k, x_has_topk) = if x_dims.len() == 2 {
            (x_dims[0], indices_dims[1], x_dims[1], false)
        } else {
            (x_dims[0], x_dims[1], x_dims[2], true)
        };

        let blocks_dims = self.blocks.dims();
        let n = blocks_dims[1];
        let k_half = k / 2;
        let num_blocks_per_row = k / MXFP4_BLOCK_SIZE;
        let half_block = MXFP4_BLOCK_SIZE / 2;

        let blocks_cpu = self.blocks.to_device(&Device::Cpu)?;
        let scales_cpu = self.scales.to_device(&Device::Cpu)?;
        let blocks_data: Vec<u8> = blocks_cpu.flatten_all()?.to_vec1()?;
        let scales_data: Vec<u8> = scales_cpu.flatten_all()?.to_vec1()?;

        let x_f32 = x.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
        let x_data: Vec<f32> = x_f32.flatten_all()?.to_vec1()?;

        let indices_cpu = indices.to_device(&Device::Cpu)?.to_dtype(DType::U32)?;
        let indices_data: Vec<u32> = indices_cpu.flatten_all()?.to_vec1()?;

        let bias_data: Option<Vec<f32>> = self
            .bias
            .as_ref()
            .map(|b| {
                b.to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1()
            })
            .transpose()?;

        // output: [num_tokens * topk, n]
        let mut output = vec![0f32; num_tokens * topk * n];

        for token_idx in 0..num_tokens {
            for slot_idx in 0..topk {
                let expert_idx = indices_data[token_idx * topk + slot_idx] as usize;
                let out_row = token_idx * topk + slot_idx;

                // Get input row
                let x_offset = if x_has_topk {
                    (token_idx * topk + slot_idx) * k
                } else {
                    token_idx * k
                };

                // Blocked dequant + matmul for this (token, expert) pair
                let expert_blocks_base = expert_idx * n * k_half;
                let expert_scales_base = expert_idx * n * num_blocks_per_row;

                for blk in 0..num_blocks_per_row {
                    let col_start = blk * MXFP4_BLOCK_SIZE;

                    // Load input block
                    let x_blk =
                        &x_data[x_offset + col_start..x_offset + col_start + MXFP4_BLOCK_SIZE];

                    for row in 0..n {
                        let scale = scales_data[expert_scales_base + row * num_blocks_per_row + blk]
                            as usize;
                        let dequant = &Self::DEQUANT_LUT[scale];
                        let blk_bytes =
                            &blocks_data[expert_blocks_base + row * k_half + blk * half_block..];

                        let mut dot = 0f32;
                        for byte_i in 0..half_block {
                            let packed = blk_bytes[byte_i];
                            let w0 = dequant[(packed & 0x0F) as usize];
                            let w1 = dequant[((packed >> 4) & 0x0F) as usize];
                            dot += x_blk[byte_i * 2] * w0 + x_blk[byte_i * 2 + 1] * w1;
                        }
                        output[out_row * n + row] += dot;
                    }
                }

                // Add bias
                if let Some(ref bias) = bias_data {
                    let bias_offset = expert_idx * n;
                    for row in 0..n {
                        output[out_row * n + row] += bias[bias_offset + row];
                    }
                }
            }
        }

        let result = Tensor::from_vec(output, (num_tokens * topk, n), &Device::Cpu)?
            .to_device(x.device())?
            .to_dtype(x.dtype())?;
        result.reshape((num_tokens, topk, n))
    }
}

impl QuantizedSerde for MXFP4Layer {
    fn name(&self) -> &'static str {
        "mxfp4-layer"
    }
    fn isq_serde_supported(&self) -> bool {
        true
    }
    fn uqff_type(&self) -> Option<IsqType> {
        Some(IsqType::MXFP4)
    }
    fn serialize_uqff(&self, prefix: &str, ty: IsqType) -> Result<Vec<UqffTensor>> {
        if ty != IsqType::MXFP4 {
            inference_tensor::bail!("Cannot serialize MXFP4 layer as {ty}; actual type is MXFP4.");
        }

        let mut data = vec![
            UqffTensor::from_u8_scalar(
                format!("{prefix}.weight.format"),
                QuantizedSerdeType::Mxfp4 as u8,
            ),
            UqffTensor::from_tensor(format!("{prefix}.weight"), &self.blocks)?,
            UqffTensor::from_tensor(format!("{prefix}.weight.scales"), &self.scales)?,
        ];
        if let Some(bias) = &self.bias {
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
        let layer = Self::from_uqff(reader, prefix, device, shard)?;
        let mut dims = layer.blocks.dims().to_vec();
        *dims.last_mut().expect("MXFP4 blocks are non-empty") *= 2;
        Self::on_vulkan(layer.blocks, layer.scales, layer.bias, &dims, device)
    }
    fn isq_type_from_uqff(_reader: &UqffReader, _prefix: &str) -> Result<IsqType> {
        Ok(IsqType::MXFP4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GgufType;

    #[test]
    fn quantizing_writes_the_gguf_encoders_blocks() -> Result<()> {
        const ROWS: usize = 6;
        const COLS: usize = 96;
        // each block's largest value lands elsewhere in its octave; one block is zero
        let values = (0..ROWS * COLS)
            .map(|i| {
                let block = i / MXFP4_BLOCK_SIZE;
                ((i * 37 % 101) as f32 / 50.0 - 1.0) * block as f32 * 0.11
            })
            .collect::<Vec<_>>();
        let weight = Tensor::from_slice(&values, (ROWS, COLS), &Device::Cpu)?;
        let layer = MXFP4Layer::quantize(&weight, None, &Device::Cpu)?;
        let parts = layer.serialize_uqff("", IsqType::MXFP4)?;
        let part = |name: &str| {
            let part = parts.iter().find(|part| part.name() == name);
            safetensors::View::data(&part.expect("the layer writes it")).into_owned()
        };
        let (pairs, scales) = (part(".weight"), part(".weight.scales"));
        let ours = MXFP4Layer::gguf_blocks(
            &Tensor::from_vec(pairs, (ROWS, COLS / 2), &Device::Cpu)?,
            &Tensor::from_vec(scales, (ROWS, COLS / MXFP4_BLOCK_SIZE), &Device::Cpu)?,
        )?;
        let gguf = quantize_rows(GgufType::Mxfp4, COLS, &values, None, Quantizer::LlamaCpp)?;
        assert_eq!(ours, gguf);
        Ok(())
    }

    // the GGUF blocks a Vulkan layer keeps give back this layer's own blocks and scales, which its UQFF writes
    #[test]
    fn gguf_blocks_unpack_to_the_layers_own() -> Result<()> {
        const DIMS: [usize; 3] = [2, 8, 64];
        let cpu = Device::Cpu;
        let count: usize = DIMS.iter().product();
        let blocks = (0..count / 2)
            .map(|i| (i * 37 % 256) as u8)
            .collect::<Vec<_>>();
        let scales = (0..count / MXFP4_BLOCK_SIZE)
            .map(|i| 120 + (i % 9) as u8)
            .collect::<Vec<_>>();
        let blocks = Tensor::from_vec(blocks.clone(), (2, 8, 32), &cpu)?;
        let scales = Tensor::from_vec(scales.clone(), (2, 8, 2), &cpu)?;
        let bytes = MXFP4Layer::gguf_blocks(&blocks, &scales)?;
        let back = MXFP4Layer::from_gguf_blocks(&bytes, &DIMS, None)?;
        for (label, got, want) in [
            ("blocks", &back.blocks, &blocks),
            ("scales", &back.scales, &scales),
        ] {
            assert_eq!(got.dims(), want.dims(), "{label}");
            assert_eq!(
                got.flatten_all()?.to_vec1::<u8>()?,
                want.flatten_all()?.to_vec1::<u8>()?,
                "{label}"
            );
        }
        Ok(())
    }

    // the GGUF blocks Vulkan's experts load from, run through GGUF's own matmul, against this layer's dequantized experts
    #[test]
    fn gguf_blocks_hold_the_same_experts() -> Result<()> {
        const EXPERTS: usize = 4;
        const N: usize = 64;
        const K: usize = 256;
        const TOPK: usize = 2;
        const TOKENS: usize = 3;
        const SCALE_BASE: u8 = 124;
        const SCALE_SPAN: u8 = 5;
        // GGUF's CPU matmul rounds the activations to q8_0
        const RELATIVE_TOLERANCE: f32 = 2e-2;
        let cpu = Device::Cpu;
        let mut state = 0x2545_f491_u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state >> 8
        };
        let blocks = (0..EXPERTS * N * K / 2)
            .map(|_| (next() & 0xff) as u8)
            .collect::<Vec<_>>();
        let scales = (0..EXPERTS * N * K / MXFP4_BLOCK_SIZE)
            .map(|_| SCALE_BASE + (next() % u32::from(SCALE_SPAN)) as u8)
            .collect::<Vec<_>>();
        let blocks = Tensor::from_vec(blocks, (EXPERTS, N, K / 2), &cpu)?;
        let scales = Tensor::from_vec(scales, (EXPERTS, N, K / MXFP4_BLOCK_SIZE), &cpu)?;
        let bias = Tensor::randn(0f32, 1., (EXPERTS, N), &cpu)?;
        let layer = MXFP4Layer::from_parts(blocks.clone(), scales.clone(), Some(bias.clone()));
        let gguf = crate::gguf_linear_b(
            crate::GgufType::Mxfp4,
            &[EXPERTS, N, K],
            MXFP4Layer::gguf_blocks(&blocks, &scales)?,
            Some(bias),
            &cpu,
        )?;
        let x = Tensor::randn(0f32, 0.1, (TOKENS, K), &cpu)?;
        let indices = (0..TOKENS * TOPK)
            .map(|i| ((i * 3) % EXPERTS) as u32)
            .collect::<Vec<_>>();
        let indices = Tensor::from_vec(indices, (TOKENS, TOPK), &cpu)?;
        let expected = layer.gather_forward_dequantize(&x, &indices)?;
        let actual = gguf.gather_forward(&x.unsqueeze(1)?, &indices)?;
        assert_eq!(actual.dims(), expected.dims());
        let scale = expected.abs()?.max_all()?.to_scalar::<f32>()?;
        let diff = (actual - &expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            diff <= RELATIVE_TOLERANCE * scale,
            "max abs diff {diff} against outputs up to {scale}"
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    inference_tensor::gpu_cases!(
        cuda_cases,
        [
            cuda_expert_gather_matches_the_dequantized_experts,
            cuda_expert_gather_small_shapes_and_3d_input_match_cpu,
            cuda_expert_gathers_of_different_sizes_run_at_once,
        ]
    );

    // gpt-oss's hidden width and top-k over fewer, narrower experts: decode, verify and prefill token counts, through
    // the GEMV and the grouped GEMM, against the CPU's dequantized experts
    #[cfg(feature = "cuda")]
    fn cuda_expert_gather_matches_the_dequantized_experts() -> Result<()> {
        const EXPERTS: usize = 8;
        const N: usize = 576;
        const K: usize = 2880;
        const TOPK: usize = 4;
        // E8M0 exponents around 2^0
        const SCALE_BASE: u8 = 124;
        const SCALE_SPAN: u8 = 5;
        const RELATIVE_TOLERANCE: f32 = 2e-2;
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let mut state = 0x9e37_79b9_u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state >> 8
        };
        let blocks = (0..EXPERTS * N * K / 2)
            .map(|_| (next() & 0xff) as u8)
            .collect::<Vec<_>>();
        let scales = (0..EXPERTS * N * K / MXFP4_BLOCK_SIZE)
            .map(|_| SCALE_BASE + (next() % u32::from(SCALE_SPAN)) as u8)
            .collect::<Vec<_>>();
        let blocks = Tensor::from_vec(blocks, (EXPERTS, N, K / 2), &Device::Cpu)?;
        let scales = Tensor::from_vec(scales, (EXPERTS, N, K / MXFP4_BLOCK_SIZE), &Device::Cpu)?;
        let bias = Tensor::randn(0f32, 1., (EXPERTS, N), &Device::Cpu)?;
        let cpu = MXFP4Layer::from_parts(blocks.clone(), scales.clone(), Some(bias.clone()));
        let gpu = MXFP4Layer::from_parts(
            blocks.to_device(&device)?,
            scales.to_device(&device)?,
            Some(bias.to_dtype(DType::BF16)?.to_device(&device)?),
        );
        for tokens in [1, 4, 12] {
            let x = Tensor::randn(0f32, 0.1, (tokens, K), &Device::Cpu)?.to_dtype(DType::BF16)?;
            let indices = (0..tokens)
                .flat_map(|token| {
                    (0..TOPK).map(move |slot| ((token * 3 + slot * 5) % EXPERTS) as u32)
                })
                .collect::<Vec<_>>();
            let indices = Tensor::from_vec(indices, (tokens, TOPK), &Device::Cpu)?;
            let expected = cpu.gather_forward_dequantize(&x.to_dtype(DType::F32)?, &indices)?;
            let scale = expected.abs()?.max_all()?.to_scalar::<f32>()?;
            // the rows as they are, and each token's row once for all its experts
            for input in [x.clone(), x.unsqueeze(1)?] {
                let actual = gpu
                    .gather_forward(&input.to_device(&device)?, &indices.to_device(&device)?)?
                    .to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?;
                assert_eq!(
                    actual.dims(),
                    expected.dims(),
                    "{tokens} tokens, {:?}",
                    input.dims()
                );
                let diff = (actual - &expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(
                    diff <= RELATIVE_TOLERANCE * scale,
                    "{tokens} tokens, {:?}: max abs diff {diff} against outputs up to {scale}",
                    input.dims()
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn cuda_expert_gather_small_shapes_and_3d_input_match_cpu() -> Result<()> {
        const EXPERTS: usize = 6;
        const TOPK: usize = 2;
        const TOKENS: usize = 16;
        const SCALE_BASE: u8 = 119;
        const SCALE_SPAN: u8 = 4;
        const RELATIVE_TOLERANCE: f32 = 2e-2;
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let mut state = 0x4b33_f4f4_u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state >> 8
        };
        let indices = (0..TOKENS)
            .flat_map(|token| (0..TOPK).map(move |slot| ((token * 3 + slot * 5) % EXPERTS) as u32))
            .collect::<Vec<_>>();
        let indices = Tensor::from_vec(indices, (TOKENS, TOPK), &Device::Cpu)?;
        let indices_gpu = indices.to_device(&device)?;

        for (n, k, is_3d) in [(32usize, 64usize, false), (64usize, 32usize, true)] {
            let blocks = (0..EXPERTS * n * k / 2)
                .map(|_| (next() & 0xff) as u8)
                .collect::<Vec<_>>();
            let scales = (0..EXPERTS * n * k / MXFP4_BLOCK_SIZE)
                .map(|_| SCALE_BASE + (next() % u32::from(SCALE_SPAN)) as u8)
                .collect::<Vec<_>>();
            let blocks = Tensor::from_vec(blocks, (EXPERTS, n, k / 2), &Device::Cpu)?;
            let scales =
                Tensor::from_vec(scales, (EXPERTS, n, k / MXFP4_BLOCK_SIZE), &Device::Cpu)?;
            let cpu = MXFP4Layer::from_parts(blocks.clone(), scales.clone(), None);
            let gpu = MXFP4Layer::from_parts(
                blocks.to_device(&device)?,
                scales.to_device(&device)?,
                None,
            );
            let x_f32 = if is_3d {
                Tensor::randn(0f32, 0.5, (TOKENS, TOPK, k), &Device::Cpu)?
            } else {
                Tensor::randn(0f32, 0.5, (TOKENS, k), &Device::Cpu)?
            };
            for dtype in [DType::BF16, DType::F32] {
                let x = x_f32.to_dtype(dtype)?;
                let expected = cpu.gather_forward_dequantize(&x.to_dtype(DType::F32)?, &indices)?;
                let scale = expected.abs()?.max_all()?.to_scalar::<f32>()?;
                let actual = gpu
                    .gather_forward(&x.to_device(&device)?, &indices_gpu)?
                    .to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?;
                assert_eq!(actual.dims(), expected.dims());
                let diff = (actual - &expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
                eprintln!(
                    "mxfp4 small shape n={n} k={k} is_3d={is_3d} dtype={dtype:?}: diff={diff:.3e} scale={scale:.3e}"
                );
                assert!(
                    diff <= RELATIVE_TOLERANCE * scale,
                    "n={n} k={k} is_3d={is_3d} dtype={dtype:?}: max abs diff {diff} against outputs up to {scale}"
                );
            }
        }
        Ok(())
    }

    // engines share the process, and the kernel's shared memory grows with the prompt
    #[cfg(feature = "cuda")]
    fn cuda_expert_gathers_of_different_sizes_run_at_once() -> Result<()> {
        const EXPERTS: usize = 4;
        const N: usize = 64;
        const K: usize = 64;
        const TOPK: usize = 4;
        const SCALE: u8 = 124;
        const LAUNCHES: usize = 64;
        const ROUNDS: usize = 100;
        if Device::new_cuda(0).is_err() {
            return Ok(());
        }
        let gather = |tokens: usize| -> Result<()> {
            let device = Device::new_cuda(0)?;
            let blocks = (0..EXPERTS * N * K / 2)
                .map(|i| (i * 37 % 251) as u8)
                .collect::<Vec<_>>();
            let scales = vec![SCALE; EXPERTS * N * K / MXFP4_BLOCK_SIZE];
            let layer = MXFP4Layer::from_parts(
                Tensor::from_vec(blocks, (EXPERTS, N, K / 2), &device)?,
                Tensor::from_vec(scales, (EXPERTS, N, K / MXFP4_BLOCK_SIZE), &device)?,
                None,
            );
            let x = (0..tokens * K)
                .map(|i| (i * 29 % 31) as f32 / 31. - 0.5)
                .collect::<Vec<_>>();
            let x = Tensor::from_vec(x, (tokens, K), &device)?.to_dtype(DType::BF16)?;
            let indices = (0..tokens * TOPK)
                .map(|i| (i * 3 % EXPERTS) as u32)
                .collect::<Vec<_>>();
            let indices = Tensor::from_vec(indices, (tokens, TOPK), &device)?;
            let run = || -> Result<f32> {
                let mut out = layer.gather_forward(&x, &indices)?;
                // launches back to back: waiting for each result would keep the threads from meeting
                for _ in 1..LAUNCHES {
                    out = layer.gather_forward(&x, &indices)?.maximum(&out)?;
                }
                out.to_dtype(DType::F32)?.sqr()?.sum_all()?.to_scalar()
            };
            let expected = run()?;
            for round in 0..ROUNDS {
                assert_eq!(run()?, expected, "{tokens} tokens, round {round}");
            }
            Ok(())
        };
        std::thread::scope(|scope| {
            let threads = [32, 48].map(|tokens| scope.spawn(move || gather(tokens)));
            threads
                .into_iter()
                .try_for_each(|thread| thread.join().expect("the outputs repeat"))
        })
    }

    // MoE layers hand the experts over by the token, with the batch's dimensions or without
    #[test]
    fn expert_gather_takes_indices_of_any_leading_shape() -> Result<()> {
        const EXPERTS: usize = 5;
        // not a whole number of the kernels' 8-column tiles
        const N: usize = 50;
        // past the 1024 columns a kernel takes at a time
        const K: usize = 1056;
        const TOPK: usize = 3;
        const BATCH: usize = 2;
        const SEQ: usize = 7;
        const SCALE_BASE: u8 = 124;
        const SCALE_SPAN: usize = 5;
        const TOKENS: usize = BATCH * SEQ;
        let cpu = Device::Cpu;
        let mut devices = vec![cpu.clone()];
        if cfg!(feature = "metal") {
            devices.push(Device::new_metal(0)?);
        }
        let blocks = (0..EXPERTS * N * K / 2)
            .map(|i| (i * 37 % 251) as u8)
            .collect::<Vec<_>>();
        let scales = (0..EXPERTS * N * K / MXFP4_BLOCK_SIZE)
            .map(|i| SCALE_BASE + (i * 7 % SCALE_SPAN) as u8)
            .collect::<Vec<_>>();
        let blocks = Tensor::from_vec(blocks, (EXPERTS, N, K / 2), &cpu)?;
        let scales = Tensor::from_vec(scales, (EXPERTS, N, K / MXFP4_BLOCK_SIZE), &cpu)?;
        let bias = Tensor::randn(0f32, 1., (EXPERTS, N), &cpu)?;
        let reference = MXFP4Layer::from_parts(blocks.clone(), scales.clone(), Some(bias.clone()));
        let indices = (0..TOKENS)
            .flat_map(|token| (0..TOPK).map(move |slot| ((token * 3 + slot * 2) % EXPERTS) as u32))
            .collect::<Vec<_>>();
        let indices = Tensor::from_vec(indices, (TOKENS, TOPK), &cpu)?;
        for device in &devices {
            for (dtype, tolerance) in [(DType::F32, 1e-5), (DType::F16, 2e-3), (DType::BF16, 1e-2)]
            {
                let layer = MXFP4Layer::from_parts(
                    blocks.to_device(device)?,
                    scales.to_device(device)?,
                    Some(bias.to_dtype(dtype)?.to_device(device)?),
                );
                let a_row_each = Tensor::randn(0f32, 0.1, (TOKENS, K), &cpu)?;
                let a_row_a_route = Tensor::randn(0f32, 0.1, (TOKENS, TOPK, K), &cpu)?;
                for (x, x_dims, leading) in [
                    (&a_row_each, vec![TOKENS, K], vec![TOKENS]),
                    (&a_row_each, vec![TOKENS, 1, K], vec![TOKENS]),
                    (&a_row_each, vec![BATCH, SEQ, 1, 1, K], vec![BATCH, SEQ]),
                    (&a_row_a_route, vec![TOKENS, TOPK, K], vec![TOKENS]),
                    (&a_row_a_route, vec![BATCH, SEQ, TOPK, K], vec![BATCH, SEQ]),
                ] {
                    let label = format!("{x_dims:?} in {dtype:?} on {device:?}");
                    let x = x.to_dtype(dtype)?;
                    let expected =
                        reference.gather_forward_dequantize(&x.to_dtype(DType::F32)?, &indices)?;
                    let of = |last| [&leading[..], &[last]].concat();
                    let actual = layer.gather_forward(
                        &x.reshape(x_dims)?.to_device(device)?,
                        &indices.reshape(of(TOPK))?.to_device(device)?,
                    )?;
                    assert_eq!(actual.dims(), [of(TOPK), vec![N]].concat(), "{label}");
                    let actual = actual.to_dtype(DType::F32)?.to_device(&cpu)?;
                    let diff = (actual.reshape(expected.shape())? - &expected)?.abs()?;
                    let diff = diff.max_all()?.to_scalar::<f32>()?;
                    let scale = expected.abs()?.max_all()?.to_scalar::<f32>()?;
                    assert!(
                        diff <= tolerance * scale,
                        "{label}: off by {diff} against outputs up to {scale}"
                    );
                }
            }
        }
        Ok(())
    }

    // up to 4 rows take the kernel for decode steps, more the tiled one
    #[cfg(feature = "metal")]
    #[test]
    fn metal_matmul_in_f32_matches_the_dequantized_weight() -> Result<()> {
        const N: usize = 50;
        // a block more than the decode kernel has threads
        const K: usize = 8224;
        const RELATIVE_TOLERANCE: f32 = 1e-5;
        let (cpu, metal) = (Device::Cpu, Device::new_metal(0)?);
        let weight = Tensor::randn(0f32, 1., (N, K), &cpu)?;
        let bias = Tensor::randn(0f32, 1., N, &cpu)?;
        let layer = MXFP4Layer::quantize(&weight, Some(bias.clone()), &metal)?;
        let weight = layer
            .dequantize_w()?
            .to_device(&cpu)?
            .to_dtype(DType::F32)?;
        for rows in [1, 4, 5, 9] {
            let x = Tensor::randn(0f32, 1., (rows, K), &cpu)?;
            let expected = x.matmul(&weight.t()?)?.broadcast_add(&bias)?;
            let actual = layer.forward(&x.to_device(&metal)?)?.to_device(&cpu)?;
            let diff = (actual - &expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
            let scale = expected.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(
                diff <= RELATIVE_TOLERANCE * scale,
                "{rows} rows: off by {diff} against outputs up to {scale}"
            );
        }
        Ok(())
    }

    const TEST_HIDDEN_SIZE: usize = 64;
    const TEST_VOCAB_SIZE: usize = 7;

    fn test_layer() -> Result<Arc<dyn QuantMethod>> {
        let values = (0..TEST_VOCAB_SIZE * TEST_HIDDEN_SIZE)
            .map(|index| ((index % 29) as f32 - 14.0) / 3.0)
            .collect::<Vec<_>>();
        let weight = Tensor::from_vec(values, (TEST_VOCAB_SIZE, TEST_HIDDEN_SIZE), &Device::Cpu)?;
        MXFP4Layer::quantize(&weight, None, &Device::Cpu)
    }

    fn expected_embedding(layer: &dyn QuantMethod, ids: &Tensor) -> Result<Tensor> {
        let weight = layer.dequantize_w()?;
        let mut shape = ids.dims().to_vec();
        shape.push(TEST_HIDDEN_SIZE);
        let ids = ids
            .to_device(weight.device())?
            .flatten_all()?
            .contiguous()?;
        weight.index_select(&ids, 0)?.reshape(shape)
    }

    fn stacked_test_layer() -> Result<Arc<MXFP4Layer>> {
        const EXPERTS: usize = 2;
        const OUTPUT: usize = 4;
        let blocks = Tensor::from_vec(
            vec![0x22u8; EXPERTS * OUTPUT * TEST_HIDDEN_SIZE / 2],
            (EXPERTS, OUTPUT, TEST_HIDDEN_SIZE / 2),
            &Device::Cpu,
        )?;
        let scales = Tensor::from_vec(
            vec![127u8; EXPERTS * OUTPUT * TEST_HIDDEN_SIZE / MXFP4_BLOCK_SIZE],
            (EXPERTS, OUTPUT, TEST_HIDDEN_SIZE / MXFP4_BLOCK_SIZE),
            &Device::Cpu,
        )?;
        let bias = Tensor::from_vec(
            vec![0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            (EXPERTS, OUTPUT),
            &Device::Cpu,
        )?;
        Ok(Arc::new(MXFP4Layer::from_parts(blocks, scales, Some(bias))))
    }

    fn stacked_test_inputs() -> Result<(Tensor, Tensor)> {
        let input = Tensor::ones((2, 1, TEST_HIDDEN_SIZE), DType::F32, &Device::Cpu)?;
        let indices = Tensor::from_vec(vec![0u32, 1], (2, 1), &Device::Cpu)?;
        Ok((input, indices))
    }

    fn assert_close(actual: &Tensor, expected: &Tensor, tolerance: f32) -> Result<()> {
        let actual = actual.flatten_all()?.to_vec1::<f32>()?;
        let expected = expected.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!(
                (actual - expected).abs() <= tolerance,
                "expected {expected}, got {actual}"
            );
        }
        Ok(())
    }

    // gpt-oss hands its experts each token's row once, (tokens, 1, cols), for all of the token's experts
    #[test]
    fn a_single_row_input_feeds_every_selected_expert() -> Result<()> {
        let layer = stacked_test_layer()?;
        let input = Tensor::randn(0f32, 1., (2, TEST_HIDDEN_SIZE), &Device::Cpu)?;
        let indices = Tensor::from_vec(vec![0u32, 1, 1, 0], (2, 2), &Device::Cpu)?;
        let expected = layer.gather_forward(&input, &indices)?;
        let actual = layer.gather_forward(&input.unsqueeze(1)?, &indices)?;
        assert_eq!(actual.dims(), &[2, 2, 4]);
        assert_close(&actual, &expected, 0.0)
    }

    #[test]
    fn embedding_selects_quantized_rows() -> Result<()> {
        let layer = test_layer()?;
        let ids = Tensor::from_vec(vec![6u32, 1, 6, 3, 0, 4], (2, 3), &Device::Cpu)?;

        let output = layer.embedding_forward(&ids, DType::F32)?;
        let expected = expected_embedding(layer.as_ref(), &ids)?.to_dtype(DType::F32)?;

        assert_eq!(output.dims(), &[2, 3, TEST_HIDDEN_SIZE]);
        assert_eq!(output.dtype(), DType::F32);
        assert!(output.device().is_cpu());
        assert_eq!(
            output.flatten_all()?.to_vec1::<f32>()?,
            expected.flatten_all()?.to_vec1::<f32>()?
        );
        Ok(())
    }

    #[test]
    fn uqff_loaded_embedding_selects_quantized_rows() -> Result<()> {
        let layer = test_layer()?;
        let mut tensors = crate::uqff_version_tensors();
        tensors.extend(layer.serialize_uqff("test.embedding", IsqType::MXFP4)?);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "inference-mxfp4-embedding-uqff-{}-{stamp}.uqff",
            std::process::id()
        ));
        safetensors::serialize_to_file(
            tensors.iter().map(|tensor| (tensor.name(), tensor)),
            None,
            &path,
        )
        .map_err(inference_tensor::Error::wrap)?;

        let reader = UqffReader::open(std::slice::from_ref(&path))?;
        let loaded = reader
            .load_linear("test.embedding", &Device::Cpu, Shard::default())?
            .unwrap();
        let ids = Tensor::from_vec(vec![5u32, 2, 1, 5], (2, 2), &Device::Cpu)?;
        let output = loaded.embedding_forward(&ids, DType::BF16)?;
        let expected = expected_embedding(layer.as_ref(), &ids)?;
        drop(reader);
        let _ = std::fs::remove_file(path);

        assert_eq!(output.dims(), &[2, 2, TEST_HIDDEN_SIZE]);
        assert_eq!(output.dtype(), DType::BF16);
        assert!(output.device().is_cpu());
        assert_eq!(
            output.flatten_all()?.to_vec1::<half::bf16>()?,
            expected.flatten_all()?.to_vec1::<half::bf16>()?
        );
        Ok(())
    }

    #[test]
    fn stacked_mxfp4_requantizes_to_ggml_with_bias() -> Result<()> {
        let layer = stacked_test_layer()?;
        let (input, indices) = stacked_test_inputs()?;
        let expected = layer.gather_forward(&input, &indices)?;
        let n_quantized = AtomicUsize::new(0);
        let converted = layer.apply_isq(
            Some(IsqType::Q4_0),
            Device::Cpu,
            &n_quantized,
            None,
            QuantizeOntoGuard::new(),
        )?;
        let actual = converted.gather_forward(&input, &indices)?;

        assert_ne!(converted.name(), "mxfp4-layer");
        assert_eq!(n_quantized.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert_close(&actual, &expected, 0.01)
    }

    #[test]
    fn stacked_mxfp4_preserves_packed_capture_and_exact_target() -> Result<()> {
        let source = stacked_test_layer()? as Arc<dyn QuantMethod>;
        let n_quantized = AtomicUsize::new(0);
        let captured = source.clone().apply_isq(
            None,
            Device::Cpu,
            &n_quantized,
            None,
            QuantizeOntoGuard::new(),
        )?;
        assert_eq!(captured.uqff_type(), Some(IsqType::MXFP4));
        assert!(captured.has_bias());

        let exact = source.apply_isq(
            Some(IsqType::MXFP4),
            Device::Cpu,
            &n_quantized,
            None,
            QuantizeOntoGuard::new(),
        )?;
        assert_eq!(exact.uqff_type(), Some(IsqType::MXFP4));
        assert!(exact.has_bias());
        Ok(())
    }

    #[test]
    fn stacked_mxfp4_requantizes_to_afq_with_selected_bias() -> Result<()> {
        let layer = stacked_test_layer()?;
        let (input, indices) = stacked_test_inputs()?;
        let expected = layer.gather_forward(&input, &indices)?;
        let n_quantized = AtomicUsize::new(0);
        let converted = layer.apply_isq(
            Some(IsqType::AFQ4),
            Device::Cpu,
            &n_quantized,
            None,
            QuantizeOntoGuard::new(),
        )?;
        let actual = converted.gather_forward(&input, &indices)?;

        assert_ne!(converted.name(), "mxfp4-layer");
        assert_eq!(n_quantized.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert_close(&actual, &expected, 0.01)
    }

    #[test]
    fn stacked_mxfp4_rejects_targets_without_expert_gather() -> Result<()> {
        let layer = stacked_test_layer()?;
        let request = crate::IsqRequest {
            ty: Some(IsqType::F8Q8),
            device: Device::Cpu,
            has_imatrix: false,
            capture: crate::IsqCaptureMode::Immediate,
            consumer: crate::IsqConsumer::UqffWrite,
            module_key: "experts".to_string(),
        };
        let plan_error = layer.plan_isq(&request).unwrap_err();
        assert!(
            plan_error
                .to_string()
                .contains("does not support stacked expert gather")
        );
        let error = layer
            .apply_isq(
                Some(IsqType::F8Q8),
                Device::Cpu,
                &AtomicUsize::new(0),
                None,
                QuantizeOntoGuard::new(),
            )
            .unwrap_err();
        let message = error.to_string();
        assert!(message.contains("packed MXFP4 expert weights"));
        assert!(message.contains("does not support stacked expert gather"));
        Ok(())
    }

    #[test]
    fn compressed_tensors_mxfp4_linear_sharding_and_fallback() -> Result<()> {
        const OUT: usize = 8;
        const IN: usize = 64;
        let cpu = Device::Cpu;
        let packed_data: Vec<u8> = (0..OUT * IN / 2).map(|i| ((i * 37) % 256) as u8).collect();
        let scale_data: Vec<u8> = (0..OUT * IN / MXFP4_BLOCK_SIZE)
            .map(|i| 125 + (i % 4) as u8)
            .collect();
        let packed = Tensor::from_vec(packed_data, (OUT, IN / 2), &cpu)?;
        let scales = Tensor::from_vec(scale_data, (OUT, IN / MXFP4_BLOCK_SIZE), &cpu)?;
        let reference = MXFP4Layer::from_parts(packed.clone(), scales.clone(), None);
        let full_ref = reference.dequantize_w()?.to_dtype(DType::F32)?;

        let mut map = std::collections::HashMap::new();
        map.insert("proj.weight_packed".to_string(), packed);
        map.insert("proj.weight_scale".to_string(), scales);
        let dense_w = Tensor::randn(0f32, 0.2, (OUT, IN), &cpu)?;
        map.insert("fallback.weight".to_string(), dense_w.clone());
        let vb = crate::ShardedSafeTensors::wrap(map, DType::F32, cpu.clone());

        let full = MXFP4Layer::checkpoint_linear_b(
            IN,
            OUT,
            Mxfp4TensorNames::COMPRESSED_TENSORS,
            false,
            Shard::default(),
            vb.pp("proj"),
        )?;
        assert_close(&full.dequantize_w()?.to_dtype(DType::F32)?, &full_ref, 1e-6)?;

        let row_shard = MXFP4Layer::checkpoint_linear_b(
            IN,
            OUT,
            Mxfp4TensorNames::COMPRESSED_TENSORS,
            false,
            Shard::Simple {
                dim: 0,
                rank: 1,
                world_size: 2,
            },
            vb.pp("proj"),
        )?;
        assert_close(
            &row_shard.dequantize_w()?.to_dtype(DType::F32)?,
            &full_ref.narrow(0, 4, 4)?,
            1e-6,
        )?;

        let col_shard = MXFP4Layer::checkpoint_linear_b(
            IN,
            OUT,
            Mxfp4TensorNames::COMPRESSED_TENSORS,
            false,
            Shard::Simple {
                dim: 1,
                rank: 1,
                world_size: 2,
            },
            vb.pp("proj"),
        )?;
        assert_close(
            &col_shard.dequantize_w()?.to_dtype(DType::F32)?,
            &full_ref.narrow(1, 32, 32)?,
            1e-6,
        )?;

        let fallback = MXFP4Layer::checkpoint_linear_b(
            IN,
            OUT,
            Mxfp4TensorNames::COMPRESSED_TENSORS,
            false,
            Shard::default(),
            vb.pp("fallback"),
        )?;
        assert_close(&fallback.dequantize_w()?, &dense_w, 1e-6)?;
        Ok(())
    }

    #[test]
    fn compressed_tensors_mxfp4_experts_stack_matches_reference() -> Result<()> {
        const EXPERTS: usize = 3;
        const OUT: usize = 16;
        const IN: usize = 64;
        let cpu = Device::Cpu;
        let mut map = std::collections::HashMap::new();
        let mut all_p = Vec::new();
        let mut all_s = Vec::new();
        for e in 0..EXPERTS {
            let p_data: Vec<u8> = (0..OUT * IN / 2)
                .map(|i| ((i * 19 + e * 73) % 256) as u8)
                .collect();
            let s_data: Vec<u8> = (0..OUT * IN / MXFP4_BLOCK_SIZE)
                .map(|i| 124 + ((i + e) % 5) as u8)
                .collect();
            let p = Tensor::from_vec(p_data, (OUT, IN / 2), &cpu)?;
            let s = Tensor::from_vec(s_data, (OUT, IN / MXFP4_BLOCK_SIZE), &cpu)?;
            map.insert(format!("experts.{e}.w1.weight_packed"), p.clone());
            map.insert(format!("experts.{e}.w1.weight_scale"), s.clone());
            all_p.push(p);
            all_s.push(s);
        }
        let vb = crate::ShardedSafeTensors::wrap(map, DType::F32, cpu.clone());
        let builders: Vec<_> = (0..EXPERTS)
            .map(|e| vb.pp("experts").pp(e).pp("w1"))
            .collect();
        let layer = MXFP4Layer::checkpoint_experts(
            IN,
            OUT,
            Mxfp4TensorNames::COMPRESSED_TENSORS,
            &builders,
            &cpu,
        )?;
        let expected =
            MXFP4Layer::from_parts(Tensor::stack(&all_p, 0)?, Tensor::stack(&all_s, 0)?, None)
                .dequantize_w()?
                .to_dtype(DType::F32)?;
        assert_close(
            &layer.dequantize_w()?.to_dtype(DType::F32)?,
            &expected,
            1e-6,
        )?;
        Ok(())
    }

    #[cfg(any(feature = "cuda", feature = "metal"))]
    #[test]
    fn gpu_mxfp4_layer_collects_stats_hessian_and_inputs() -> Result<()> {
        let gpu = if cfg!(feature = "metal") {
            Device::new_metal(0)
        } else {
            Device::new_cuda(0)
        };
        let Ok(gpu) = gpu else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        const OUT: usize = 32;
        const IN: usize = 64;
        let packed_data: Vec<u8> = (0..OUT * (IN / 2)).map(|i| ((i * 7) % 256) as u8).collect();
        let scale_data: Vec<u8> = (0..OUT * (IN / MXFP4_BLOCK_SIZE))
            .map(|i| 125 + (i % 4) as u8)
            .collect();
        let packed = Tensor::from_vec(packed_data, (OUT, IN / 2), &cpu)?;
        let scales = Tensor::from_vec(scale_data, (OUT, IN / MXFP4_BLOCK_SIZE), &cpu)?;
        let x_cpu = Tensor::randn(0f32, 1.0, (4, IN), &cpu)?.to_dtype(DType::BF16)?;
        let x_gpu = x_cpu.to_device(&gpu)?;

        let layer_cpu = MXFP4Layer::from_parts(packed.clone(), scales.clone(), None);
        let layer_gpu =
            MXFP4Layer::from_parts(packed.to_device(&gpu)?, scales.to_device(&gpu)?, None);

        layer_cpu.begin_track_stats()?;
        layer_gpu.begin_track_stats()?;
        layer_cpu.forward(&x_cpu)?;
        layer_gpu.forward(&x_gpu)?;
        let im_cpu = layer_cpu.end_track_stats()?;
        let im_gpu = layer_gpu.end_track_stats()?.to_device(&cpu)?;
        assert_close(&im_gpu, &im_cpu, 1e-3)?;

        layer_cpu.begin_track_hessian()?;
        layer_gpu.begin_track_hessian()?;
        layer_cpu.forward(&x_cpu)?;
        layer_gpu.forward(&x_gpu)?;
        let h_cpu = layer_cpu.end_track_stats()?;
        let h_gpu = layer_gpu.end_track_stats()?.to_device(&cpu)?;
        assert_close(&h_gpu, &h_cpu, 1e-2)?;

        layer_gpu.begin_capture_inputs()?;
        layer_gpu.forward(&x_gpu)?;
        let captured = layer_gpu.take_captured_inputs()?;
        assert_eq!(captured.len(), 1);
        assert_close(
            &captured[0].to_dtype(DType::F32)?.to_device(&cpu)?,
            &x_cpu.to_dtype(DType::F32)?,
            1e-5,
        )?;
        Ok(())
    }
}
