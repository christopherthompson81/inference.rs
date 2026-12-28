#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

pub mod masker;
mod sectioned_rope;
pub mod utils;
mod xielu;

use std::{f32::consts::PI, ops::Mul, str::FromStr, sync::Arc};

use float8::F8E4M3;
use half::{bf16, f16};
use inference_quant::{
    ActivationQuantizationScheme, ActivationScaleLayout, ColumnParallelLayer, Convolution,
    QuantMethod, QuantMethodConfig, QuantizedActivation, QuantizedConfig, ReplicatedLayer,
    RowParallelLayer, ShardedVarBuilder, UnquantLinear, should_apply_immediate_isq,
};
use inference_tensor::nn::{
    BatchNorm, BatchNormConfig, Conv1d, Conv1dConfig, Conv2d, Conv2dConfig, Embedding, GroupNorm,
    LayerNorm, LayerNormConfig, Linear, Module,
};
use inference_tensor::{
    Context, D, DType, Device, IndexOp, Result, Tensor,
    quantized::{QMatMul, QTensor},
};
use serde::Serialize;

pub use crate::attention::Sdpa;
pub use crate::layers::masker::{CausalMaskConfig, CausalMasker};
pub use crate::layers::sectioned_rope::{RopeSection, SectionedRotaryEmbedding};
pub use crate::layers::utils::repeat_kv;
pub use crate::layers::xielu::XIelu;
use crate::{
    amoe::{AnyMoeLoraTarget, AnyMoeTrainableLayer, MlpLayer},
    ops::SplitOp,
};

pub use inference_quant::MatMul;

pub fn dense_embedding(
    in_size: usize,
    out_size: usize,
    vb: ShardedVarBuilder,
    _config: &Option<QuantizedConfig>,
) -> Result<Embedding> {
    let embeddings = vb.get_with_hints((in_size, out_size), "weight", Default::default())?;
    Ok(Embedding::new(embeddings, out_size))
}

fn contains_tensor_or_weight_source_with(
    residual_contains: bool,
    prefix: &str,
    name: &str,
    source_contains: impl Fn(&str) -> bool,
) -> bool {
    if residual_contains {
        return true;
    }
    let name = if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}.{name}")
    };
    source_contains(&name)
}

pub fn contains_tensor_or_weight_source(vb: &ShardedVarBuilder, name: &str) -> bool {
    contains_tensor_or_weight_source_with(vb.contains_tensor(name), &vb.prefix(), name, |name| {
        vb.weight_source()
            .is_some_and(|source| source.contains(name))
    })
}

pub fn contains_tensor_or_uqff(vb: &ShardedVarBuilder, name: &str) -> bool {
    contains_tensor_or_weight_source(vb, name)
}

// an f32 token table past this size stays f16 on Vulkan
const VULKAN_F16_EMBEDDING_MIN_BYTES: usize = 1 << 30;
// Newton's steps, which converge quadratically from just above the root
const SILU_INVERSE_STEPS: usize = 32;

/// Whether an f32 model's token table of `elements` values loads as f16 on Vulkan.
pub fn vulkan_embedding_reads_f16(elements: usize) -> bool {
    elements * DType::F32.size_in_bytes() > VULKAN_F16_EMBEDDING_MIN_BYTES
}

pub fn embedding(
    in_size: usize,
    out_size: usize,
    vb: ShardedVarBuilder,
    config: &Option<QuantizedConfig>,
) -> Result<Arc<dyn QuantMethod>> {
    let on_host = vb.embeddings_on_host();
    // FP8 checkpoints convert linears alone, and list only those they left out
    let plain = matches!(
        config,
        Some(
            QuantizedConfig::Fp8 { .. }
                | QuantizedConfig::CompressedTensors { .. }
                | QuantizedConfig::ModelOpt { .. }
        )
    ) && !inference_quant::has_fp8_codes(&vb);
    let config = if plain { &None } else { config };
    let layer: Arc<dyn QuantMethod> = if matches!(config, Some(QuantizedConfig::Exl3 { .. }))
        && vb.contains_tensor("signs")
        && vb.contains_tensor("trellis")
    {
        // exllamav3's rings, decoded once: a lookup table reads too few rows a token to keep them packed
        let trellis = vb.get_unchecked_dtype("trellis", DType::I16)?;
        let signs = vb.get_unchecked_dtype("signs", DType::F16)?;
        let dense = inference_quant::exl3::ring::dense_embedding(
            &trellis.flatten_all()?.to_vec1::<i16>()?,
            &signs.flatten_all()?.to_vec1::<f16>()?,
            in_size,
            out_size,
        );
        let weight = Tensor::from_vec(dense, (in_size, out_size), &Device::Cpu)?
            .to_dtype(vb.dtype())?
            .to_device(vb.device())?;
        Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
            Linear::new(weight, None),
        ))?)
    } else if matches!(config, Some(QuantizedConfig::Afq { .. }))
        || should_apply_immediate_isq(&vb)
        || vb.weight_source().is_some()
    {
        ReplicatedLayer::new(out_size, in_size, config, false, vb)?
    } else {
        // Vulkan's f32 activations would double a large vocabulary's table (past its 4 GB buffers at 248K x 5120):
        // rows are read as f16 and widened
        let weight = if vb.device().is_vulkan()
            && vb.dtype() == DType::F32
            && vulkan_embedding_reads_f16(in_size * out_size)
        {
            vb.get_with_hints_dtype(
                (in_size, out_size),
                "weight",
                Default::default(),
                DType::F16,
            )?
        } else {
            vb.get_with_hints((in_size, out_size), "weight", Default::default())?
        };
        Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
            Linear::new(weight, None),
        ))?)
    };
    if !on_host {
        return Ok(layer);
    }
    match layer.to_mapped_host()? {
        Some(mapped) => Ok(mapped),
        None => {
            tracing::warn!(
                "The token embedding stays where it loaded: a {} layer has no mapped host copy.",
                layer.name()
            );
            Ok(layer)
        }
    }
}

fn use_legacy_tied_uqff_head(
    embedding_prefix: &str,
    lm_head_prefix: &str,
    contains: impl Fn(&str) -> bool,
) -> bool {
    !contains(&format!("{embedding_prefix}.weight"))
        && contains(&format!("{lm_head_prefix}.weight"))
}

pub fn embedding_with_legacy_tied_uqff(
    in_size: usize,
    out_size: usize,
    vb: ShardedVarBuilder,
    legacy_lm_head_vb: Option<ShardedVarBuilder>,
    config: &Option<QuantizedConfig>,
) -> Result<Arc<dyn QuantMethod>> {
    if let (Some(source), Some(lm_head_vb)) = (vb.weight_source(), legacy_lm_head_vb)
        && use_legacy_tied_uqff_head(&vb.prefix(), &lm_head_vb.prefix(), |name| {
            source.contains(name)
        })
    {
        return ReplicatedLayer::new(out_size, in_size, &None, false, lm_head_vb);
    }
    embedding(in_size, out_size, vb, config)
}

pub fn layer_norm<C: Into<LayerNormConfig>>(
    size: usize,
    config: C,
    vb: ShardedVarBuilder,
) -> Result<LayerNorm> {
    let config = config.into();
    let weight = vb.get(size, "weight")?;
    if config.affine {
        let bias = vb.get(size, "bias")?;
        Ok(LayerNorm::new(weight, bias, config.eps))
    } else {
        Ok(LayerNorm::new_no_bias(weight, config.eps))
    }
}

pub fn batch_norm<C: Into<BatchNormConfig>>(
    num_features: usize,
    config: C,
    vb: ShardedVarBuilder,
) -> Result<BatchNorm> {
    let config = config.into();
    if config.eps < 0. {
        inference_tensor::bail!("batch-norm eps cannot be negative {}", config.eps)
    }
    let running_mean = vb.get(num_features, "running_mean")?;
    let running_var = vb.get(num_features, "running_var")?;

    if config.affine {
        let weight = vb.get(num_features, "weight")?;
        let bias = vb.get(num_features, "bias")?;
        BatchNorm::new(
            num_features,
            running_mean,
            running_var,
            weight,
            bias,
            config.eps,
        )
    } else {
        BatchNorm::new_no_bias(num_features, running_mean, running_var, config.eps)
    }
}

pub fn group_norm(
    num_groups: usize,
    num_channels: usize,
    eps: f64,
    vb: ShardedVarBuilder,
) -> Result<GroupNorm> {
    let weight = vb.get(num_channels, "weight")?;
    let bias = vb.get(num_channels, "bias")?;
    GroupNorm::new(weight, bias, num_channels, num_groups, eps)
}

pub fn conv2d(
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    cfg: Conv2dConfig,
    vb: ShardedVarBuilder,
) -> Result<Conv2d> {
    let ws = vb.get(
        (
            out_channels,
            in_channels / cfg.groups,
            kernel_size,
            kernel_size,
        ),
        "weight",
    )?;
    let bs = vb.get(out_channels, "bias")?;
    Ok(Conv2d::new(ws, Some(bs), cfg))
}

pub fn conv2d_no_bias(
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    cfg: Conv2dConfig,
    vb: ShardedVarBuilder,
) -> Result<Conv2d> {
    let ws = vb.get(
        (
            out_channels,
            in_channels / cfg.groups,
            kernel_size,
            kernel_size,
        ),
        "weight",
    )?;
    Ok(Conv2d::new(ws, None, cfg))
}

pub fn conv1d(
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    cfg: Conv1dConfig,
    vb: ShardedVarBuilder,
) -> Result<Conv1d> {
    let ws = vb.get(
        (out_channels, in_channels / cfg.groups, kernel_size),
        "weight",
    )?;
    let bs = vb.get(out_channels, "bias")?;
    Ok(Conv1d::new(ws, Some(bs), cfg))
}

pub fn conv1d_no_bias(
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    cfg: Conv1dConfig,
    vb: ShardedVarBuilder,
) -> Result<Conv1d> {
    let ws = vb.get(
        (out_channels, in_channels / cfg.groups, kernel_size),
        "weight",
    )?;
    Ok(Conv1d::new(ws, None, cfg))
}

pub fn linear(in_dim: usize, out_dim: usize, vb: ShardedVarBuilder) -> Result<Linear> {
    // an EXL3 checkpoint may store it as a trellis (exllamav3 quantizes vision towers too)
    if let Some((ws, bs)) = inference_quant::exl3::dense_linear_in(&vb, in_dim, out_dim, true)? {
        return Ok(Linear::new(ws, bs));
    }
    let ws = vb.get((out_dim, in_dim), "weight")?;
    let bs = vb.get(out_dim, "bias")?;
    Ok(Linear::new(ws, Some(bs)))
}

/// `linear` over `(rows, in)` then tanh GELU when `gelu`; on CUDA half types the bias and GELU ride the cuBLASLt GEMM.
pub fn linear_bias_gelu(linear: &Linear, xs: &Tensor, gelu: bool) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if matches!(xs.dtype(), DType::BF16 | DType::F16)
        && xs.rank() == 2
        && let Some(bias) = linear.bias()
    {
        inference_quant::cublaslt::maybe_init_cublas_lt_wrapper(xs.device().clone());
        if let Some(cublaslt) =
            inference_quant::cublaslt::CUBLASLT_CONTROLLER.get_for_device(xs.device())
        {
            let act = gelu.then_some(inference_tensor::nn::Activation::Gelu);
            return cublaslt
                .batch_matmul(
                    &linear.weight().unsqueeze(0)?,
                    &xs.contiguous()?.unsqueeze(0)?,
                    None,
                    None,
                    None,
                    Some(bias),
                    act,
                )?
                .squeeze(0);
        }
    }
    let ys = linear.forward(xs)?;
    if gelu { ys.gelu() } else { Ok(ys) }
}

pub fn linear_no_bias(in_dim: usize, out_dim: usize, vb: ShardedVarBuilder) -> Result<Linear> {
    if let Some((ws, _)) = inference_quant::exl3::dense_linear_in(&vb, in_dim, out_dim, false)? {
        return Ok(Linear::new(ws, None));
    }
    let ws = vb.get((out_dim, in_dim), "weight")?;
    Ok(Linear::new(ws, None))
}

pub fn linear_b(
    in_dim: usize,
    out_dim: usize,
    bias: bool,
    vb: ShardedVarBuilder,
) -> Result<Linear> {
    if bias {
        linear(in_dim, out_dim, vb)
    } else {
        linear_no_bias(in_dim, out_dim, vb)
    }
}

#[derive(Debug, Clone)]
pub struct RmsNorm {
    eps: f64,
    weight: Tensor,
}

impl RmsNorm {
    pub fn new(size: usize, eps: f64, vb: ShardedVarBuilder) -> Result<Self> {
        let w = vb.get(size, "weight")?;
        Ok(Self { eps, weight: w })
    }

    /// Gemma 3n uses weight
    pub fn new_gemma_3n(
        size: usize,
        eps: f64,
        with_scale: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let w = if with_scale {
            vb.get(size, "weight")?
        } else {
            Tensor::ones(size, vb.dtype(), vb.device())?
        };
        Ok(Self { eps, weight: w })
    }

    pub fn from_w(w: Tensor, eps: f64) -> Result<Self> {
        Ok(Self { eps, weight: w })
    }

    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    pub fn eps(&self) -> f64 {
        self.eps
    }

    pub fn forward_add_rms_norm(&self, x: &Tensor, residual: &Tensor) -> Result<(Tensor, Tensor)> {
        rms_norm_forward_add(x, residual, &self.weight, self.eps)
    }

    pub fn forward_residual(&self, x: &Tensor, residual: &Tensor) -> Result<Tensor> {
        rms_norm_forward_residual(x, residual, &self.weight, self.eps, None, false)
    }

    pub fn forward_residual_scaled(
        &self,
        x: &Tensor,
        residual: &Tensor,
        scale: &Tensor,
    ) -> Result<Tensor> {
        rms_norm_forward_residual(x, residual, &self.weight, self.eps, Some(scale), false)
    }

    pub fn forward_residual_then_rms_norm(
        &self,
        x: &Tensor,
        residual: &Tensor,
        next_norm: &Self,
    ) -> Result<(Tensor, Tensor)> {
        rms_norm_forward_residual_then_rms_norm(
            x,
            residual,
            (&self.weight, self.eps),
            None,
            (&next_norm.weight, next_norm.eps),
            false,
        )
    }

    pub fn forward_residual_scaled_then_rms_norm(
        &self,
        x: &Tensor,
        residual: &Tensor,
        scale: &Tensor,
        next_norm: &Self,
    ) -> Result<(Tensor, Tensor)> {
        rms_norm_forward_residual_then_rms_norm(
            x,
            residual,
            (&self.weight, self.eps),
            Some(scale),
            (&next_norm.weight, next_norm.eps),
            false,
        )
    }
}

fn rms_norm_forward_add(
    x: &Tensor,
    residual: &Tensor,
    weight: &Tensor,
    eps: f64,
) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    if x.device().is_cuda()
        && residual.device().same_device(x.device())
        && weight.device().same_device(x.device())
        && x.dtype() == residual.dtype()
        && x.dtype() == weight.dtype()
        && matches!(x.dtype(), DType::BF16 | DType::F16 | DType::F32)
    {
        return crate::ops::cuda_add_rms_norm(x, residual, weight, eps as f32);
    }
    if x.device().is_vulkan()
        && let Some(fused) =
            inference_tensor::vulkan::add_rms_norm(x, residual, weight, eps as f32)?
    {
        return Ok(fused);
    }

    let sum = (x + residual)?;
    let normed = crate::ops::rms_norm(&sum, weight, eps as f32)?;
    Ok((sum, normed))
}

impl Module for RmsNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        crate::ops::rms_norm(x, &self.weight, self.eps as f32)
    }
}

// `round_normed`: transformers' order, the normalized value cast to the input dtype before the weight scales it
fn rms_norm_forward_residual(
    x: &Tensor,
    residual: &Tensor,
    weight: &Tensor,
    eps: f64,
    scale: Option<&Tensor>,
    round_normed: bool,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if x.device().is_cuda()
        && residual.device().same_device(x.device())
        && weight.device().same_device(x.device())
        && scale.is_none_or(|scale| scale.device().same_device(x.device()))
        && x.dtype() == residual.dtype()
        && x.dtype() == weight.dtype()
        && scale.is_none_or(|scale| scale.dtype() == x.dtype())
        && matches!(x.dtype(), DType::BF16 | DType::F16 | DType::F32)
    {
        return crate::ops::cuda_rms_norm_residual(
            x,
            residual,
            weight,
            scale,
            eps as f32,
            round_normed,
        );
    }

    #[cfg(feature = "metal")]
    if !round_normed
        && x.device().is_metal()
        && residual.device().same_device(x.device())
        && weight.device().same_device(x.device())
        && scale.is_none_or(|scale| scale.device().same_device(x.device()))
        && x.dtype() == residual.dtype()
        && x.dtype() == weight.dtype()
        && scale.is_none_or(|scale| scale.dtype() == x.dtype())
        && matches!(x.dtype(), DType::BF16 | DType::F16 | DType::F32)
        && let Some(out) =
            crate::ops::metal_rms_norm_residual(x, residual, weight, scale, eps as f32)?
    {
        return Ok(out);
    }

    let normed = if round_normed {
        crate::ops::rms_norm_cast_then_scale(x, weight, eps as f32)?
    } else {
        crate::ops::rms_norm(x, weight, eps as f32)?
    };
    let out = (residual + normed)?;
    if let Some(scale) = scale {
        out.broadcast_mul(scale)
    } else {
        Ok(out)
    }
}

// each norm as (weight, eps)
fn rms_norm_forward_residual_then_rms_norm(
    x: &Tensor,
    residual: &Tensor,
    (residual_weight, residual_eps): (&Tensor, f64),
    scale: Option<&Tensor>,
    (norm_weight, norm_eps): (&Tensor, f64),
    round_normed: bool,
) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    if x.device().is_cuda()
        && residual.device().same_device(x.device())
        && residual_weight.device().same_device(x.device())
        && norm_weight.device().same_device(x.device())
        && scale.is_none_or(|scale| scale.device().same_device(x.device()))
        && x.dtype() == residual.dtype()
        && x.dtype() == residual_weight.dtype()
        && x.dtype() == norm_weight.dtype()
        && scale.is_none_or(|scale| scale.dtype() == x.dtype())
        && matches!(x.dtype(), DType::BF16 | DType::F16 | DType::F32)
    {
        return crate::ops::cuda_rms_norm_residual_then_rms_norm(
            x,
            residual,
            (residual_weight, residual_eps as f32),
            scale,
            (norm_weight, norm_eps as f32),
            round_normed,
        );
    }
    if !round_normed
        && x.device().is_vulkan()
        && let Some(fused) = inference_tensor::vulkan::residual_then_rms_norm(
            x,
            residual,
            (residual_weight, residual_eps as f32),
            scale,
            (norm_weight, norm_eps as f32),
        )?
    {
        return Ok(fused);
    }

    let xs = rms_norm_forward_residual(
        x,
        residual,
        residual_weight,
        residual_eps,
        scale,
        round_normed,
    )?;
    let normed = if round_normed {
        crate::ops::rms_norm_cast_then_scale(&xs, norm_weight, norm_eps as f32)?
    } else {
        crate::ops::rms_norm(&xs, norm_weight, norm_eps as f32)?
    };
    Ok((xs, normed))
}

/// Gemma-style RmsNorm that adds +1.0 to the weight during initialization.
///
/// Unlike using `RmsNorm::new_gemma()`, this type stores the original checkpoint
/// weight separately, ensuring that UQFF serialization (via `ToTensors`) always
/// returns the un-offset weight. This prevents the double-addition bug where
/// `new_gemma` would add +1.0 on both write and read.
#[derive(Debug, Clone)]
pub struct GemmaRmsNorm {
    eps: f64,
    original_weight: Tensor,
    weight: Tensor,
}

impl GemmaRmsNorm {
    pub fn new(size: usize, eps: f64, vb: ShardedVarBuilder) -> Result<Self> {
        let original_weight = vb.get(size, "weight")?;
        let weight = (&original_weight + 1.0)?;
        Ok(Self {
            eps,
            original_weight,
            weight,
        })
    }

    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    pub fn original_weight(&self) -> &Tensor {
        &self.original_weight
    }

    pub fn eps(&self) -> f64 {
        self.eps
    }

    pub fn forward_add_rms_norm(&self, x: &Tensor, residual: &Tensor) -> Result<(Tensor, Tensor)> {
        rms_norm_forward_add(x, residual, &self.weight, self.eps)
    }

    pub fn forward_residual(&self, x: &Tensor, residual: &Tensor) -> Result<Tensor> {
        rms_norm_forward_residual(x, residual, &self.weight, self.eps, None, false)
    }

    pub fn forward_residual_scaled(
        &self,
        x: &Tensor,
        residual: &Tensor,
        scale: &Tensor,
    ) -> Result<Tensor> {
        rms_norm_forward_residual(x, residual, &self.weight, self.eps, Some(scale), false)
    }

    pub fn forward_residual_then_rms_norm(
        &self,
        x: &Tensor,
        residual: &Tensor,
        next_norm: &Self,
    ) -> Result<(Tensor, Tensor)> {
        rms_norm_forward_residual_then_rms_norm(
            x,
            residual,
            (&self.weight, self.eps),
            None,
            (&next_norm.weight, next_norm.eps),
            false,
        )
    }

    pub fn forward_residual_scaled_then_rms_norm(
        &self,
        x: &Tensor,
        residual: &Tensor,
        scale: &Tensor,
        next_norm: &Self,
    ) -> Result<(Tensor, Tensor)> {
        rms_norm_forward_residual_then_rms_norm(
            x,
            residual,
            (&self.weight, self.eps),
            Some(scale),
            (&next_norm.weight, next_norm.eps),
            false,
        )
    }
}

impl Module for GemmaRmsNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        crate::ops::rms_norm(x, &self.weight, self.eps as f32)
    }
}

#[derive(Debug, Clone)]
pub struct F32RmsNorm {
    w: Tensor,
    eps: f64,
}

impl F32RmsNorm {
    pub fn new(size: usize, eps: f64, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            w: vb.get((size,), "weight")?,
            eps,
        })
    }

    pub fn weight(&self) -> &Tensor {
        &self.w
    }

    pub fn from_weight(w: Tensor, eps: f64) -> Self {
        Self { w, eps }
    }
}

impl F32RmsNorm {
    /// `self(x) + residual`, fused on CUDA.
    pub fn forward_residual(&self, x: &Tensor, residual: &Tensor) -> Result<Tensor> {
        rms_norm_forward_residual(x, residual, &self.w, self.eps, None, true)
    }

    /// `self(x) + residual` and `next` of it, fused on CUDA.
    pub fn forward_residual_then_rms_norm(
        &self,
        x: &Tensor,
        residual: &Tensor,
        next: &Self,
    ) -> Result<(Tensor, Tensor)> {
        rms_norm_forward_residual_then_rms_norm(
            x,
            residual,
            (&self.w, self.eps),
            None,
            (&next.w, next.eps),
            true,
        )
    }
}

impl Module for F32RmsNorm {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        crate::ops::rms_norm_cast_then_scale(xs, &self.w, self.eps as f32)
    }
}

#[derive(Debug, Clone)]
pub struct QRmsNorm {
    eps: f64,
    weight: Tensor,
}

impl QRmsNorm {
    pub fn new(scale: QTensor, eps: f32) -> Result<Self> {
        let scale = scale.dequantize(&scale.device())?;
        Ok(Self {
            eps: eps as f64,
            weight: scale,
        })
    }

    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    pub fn eps(&self) -> f64 {
        self.eps
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        crate::ops::rms_norm(x, &self.weight, self.eps as f32)
    }
}

/// RoPE supporting LongRope
#[derive(Debug, Clone)]
pub struct PhiRotaryEmbedding {
    short_sin: Tensor,
    short_cos: Tensor,
    long_cos: Option<Tensor>,
    long_sin: Option<Tensor>,
    original_max_position_embeddings: usize,
    is_gpt_neox: bool,
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ScaledRopeType {
    #[serde(alias = "su")]
    #[serde(alias = "longrope")]
    Su,
    #[serde(alias = "yarn", alias = "deepseek_yarn")]
    Yarn,
    #[serde(alias = "dynamic")]
    Dynamic,
    #[serde(alias = "linear")]
    Linear,
}

impl FromStr for ScaledRopeType {
    type Err = inference_tensor::Error;
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "su" | "longrope" => Ok(Self::Su),
            "yarn" => Ok(Self::Yarn),
            "linear" => Ok(Self::Linear),
            "dynamic" => Ok(Self::Dynamic),
            _ => Err(inference_tensor::Error::Msg(
                "Expected either `su` or `yarn` scaled RoPE type.".to_string(),
            )),
        }
    }
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
#[serde(untagged)]
pub enum PhiRopeScalingConfig {
    Classic {
        short_factor: Vec<f64>,
        long_factor: Vec<f64>,
        #[serde(rename = "type")]
        scaling_type: ScaledRopeType,
    },
    Scaled {
        short_factor: Vec<f64>,
        long_factor: Vec<f64>,
        #[serde(rename = "type")]
        scaling_type: ScaledRopeType,
        long_mscale: f64,
        short_mscale: f64,
    },
}

#[derive(Clone, Debug)]
pub struct PhiRopeConfig {
    pub rope_scaling: Option<PhiRopeScalingConfig>,
    pub scaling_attn_factor: Option<f64>,
    pub max_position_embeddings: usize,
    pub original_max_position_embeddings: usize,
    pub rope_theta: f64,
    pub head_dim: usize,
    pub partial_rotary_factor: Option<f64>,
}

impl PhiRotaryEmbedding {
    fn new_tensor_scaled(
        short_factor: &Tensor,
        long_factor: &Tensor,
        scaling_factor: f64,
        cfg: &PhiRopeConfig,
        dtype: DType,
        dev: &Device,
    ) -> Result<Self> {
        let max_seq_len = cfg.max_position_embeddings;
        let dim = (cfg.head_dim as f64 * cfg.partial_rotary_factor.unwrap_or(1.)) as usize;
        let factor_len = dim / 2;
        if short_factor.elem_count() != factor_len || long_factor.elem_count() != factor_len {
            inference_tensor::bail!(
                "LongRoPE factor lengths must both be {factor_len}, got {} and {}",
                short_factor.elem_count(),
                long_factor.elem_count()
            );
        }
        let inv_freq = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / cfg.rope_theta.powf(i as f64 / dim as f64) as f32)
            .collect::<Vec<_>>();
        let inv_freq = Tensor::from_vec(inv_freq, (1, factor_len), dev)?;
        let short_factor = short_factor
            .to_device(dev)?
            .to_dtype(DType::F32)?
            .reshape((1, factor_len))?;
        let long_factor = long_factor
            .to_device(dev)?
            .to_dtype(DType::F32)?
            .reshape((1, factor_len))?;
        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let short_freqs = t.matmul(&inv_freq.broadcast_div(&short_factor)?)?;
        let long_freqs = t.matmul(&inv_freq.broadcast_div(&long_factor)?)?;
        Ok(Self {
            short_sin: short_freqs.sin()?.mul(scaling_factor)?.to_dtype(dtype)?,
            short_cos: short_freqs.cos()?.mul(scaling_factor)?.to_dtype(dtype)?,
            long_sin: Some(long_freqs.sin()?.mul(scaling_factor)?.to_dtype(dtype)?),
            long_cos: Some(long_freqs.cos()?.mul(scaling_factor)?.to_dtype(dtype)?),
            original_max_position_embeddings: cfg.original_max_position_embeddings,
            is_gpt_neox: true,
        })
    }

    fn new_classic_scaled(
        short_factor: &[f64],
        long_factor: &[f64],
        scaling_type: &ScaledRopeType,
        cfg: &PhiRopeConfig,
        dtype: DType,
        dev: &Device,
    ) -> Result<Self> {
        let max_seq_len = cfg.max_position_embeddings;
        let dim = (cfg.head_dim as f64 * cfg.partial_rotary_factor.unwrap_or(1.)) as usize;

        // Calculate scale
        let scale =
            cfg.max_position_embeddings as f64 / cfg.original_max_position_embeddings as f64;
        let scaling_factor = if scale <= 1.0 {
            1.0
        } else {
            match scaling_type {
                ScaledRopeType::Su => {
                    (1.0 + scale.ln() / (cfg.original_max_position_embeddings as f64).ln()).sqrt()
                }
                ScaledRopeType::Yarn => 0.1 * scale.ln() + 1.0,
                _ => inference_tensor::bail!("Expected either `su` or `yarn` RoPE"),
            }
        };

        // Calculate inv freqs for short, long
        let inv_freq_long = (0..dim)
            .step_by(2)
            .enumerate()
            .map(|(k, i)| {
                (1f64 / (long_factor[k] * cfg.rope_theta.powf(i as f64 / dim as f64))) as f32
            })
            .collect::<Vec<_>>();
        let inv_freq_short = (0..dim)
            .step_by(2)
            .enumerate()
            .map(|(k, i)| {
                (1f64 / (short_factor[k] * cfg.rope_theta.powf(i as f64 / dim as f64))) as f32
            })
            .collect::<Vec<_>>();
        let inv_freq_len = inv_freq_long.len();

        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;

        // Calculate sin,cos for long
        let inv_freq_long = Tensor::from_vec(inv_freq_long, (1, inv_freq_len), dev)?;
        let freqs_long = t.matmul(&inv_freq_long)?;
        let long_sin = freqs_long.sin()?.mul(scaling_factor)?.to_dtype(dtype)?;
        let long_cos = freqs_long.cos()?.mul(scaling_factor)?.to_dtype(dtype)?;

        // Calculate sin,cos for short
        let inv_freq_short =
            Tensor::from_vec(inv_freq_short, (1, inv_freq_len), dev)?.to_dtype(DType::F32)?;
        let freqs_short = t.matmul(&inv_freq_short)?;
        let short_sin = freqs_short.sin()?.mul(scaling_factor)?.to_dtype(dtype)?;
        let short_cos = freqs_short.cos()?.mul(scaling_factor)?.to_dtype(dtype)?;

        Ok(Self {
            short_cos,
            short_sin,
            long_cos: Some(long_cos),
            long_sin: Some(long_sin),
            original_max_position_embeddings: cfg.original_max_position_embeddings,
            is_gpt_neox: true,
        })
    }

    fn new_unscaled(cfg: &PhiRopeConfig, dtype: DType, dev: &Device) -> Result<Self> {
        let max_seq_len = cfg.max_position_embeddings;
        let dim = (cfg.head_dim as f64 * cfg.partial_rotary_factor.unwrap_or(1.)) as usize;

        let inv_freq: Vec<_> = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / cfg.rope_theta.powf(i as f64 / dim as f64) as f32)
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?;
        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        let sin = freqs.sin()?.to_dtype(dtype)?;
        let cos = freqs.cos()?.to_dtype(dtype)?;
        Ok(Self {
            short_cos: cos,
            short_sin: sin,
            long_cos: None,
            long_sin: None,
            original_max_position_embeddings: cfg.original_max_position_embeddings,
            is_gpt_neox: true,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn new_scaled(
        short_factor: &[f64],
        long_factor: &[f64],
        scaling_type: &ScaledRopeType,
        long_mscale: f64,
        short_mscale: f64,
        cfg: &PhiRopeConfig,
        dtype: DType,
        dev: &Device,
    ) -> Result<Self> {
        let max_seq_len = cfg.max_position_embeddings;
        let dim = (cfg.head_dim as f64 * cfg.partial_rotary_factor.unwrap_or(1.)) as usize;

        if !matches!(scaling_type, ScaledRopeType::Su) {
            inference_tensor::bail!(
                "Scaled Phi3 RoPE (non-classic scaled, with mscales) must have type `su`/`longrope`."
            );
        }

        if short_factor.len() != dim / 2 {
            inference_tensor::bail!(
                "Misaligned length {}, expected {} for `su`/`longrope` short rescale factors",
                short_factor.len(),
                dim / 2
            );
        }
        if long_factor.len() != dim / 2 {
            inference_tensor::bail!(
                "Misaligned length {}, expected {} for `su`/`longrope` long rescale factors",
                long_factor.len(),
                dim / 2
            );
        }

        // Short cos/sin
        let inv_freq_short: Vec<_> = (0..dim)
            .step_by(2)
            .enumerate()
            .map(|(k, i)| {
                1f32 / (short_factor[k] * cfg.rope_theta.powf(i as f64 / dim as f64)) as f32
            })
            .collect();
        let inv_freq_len_short = inv_freq_short.len();
        let inv_freq_short = Tensor::from_vec(inv_freq_short, (1, inv_freq_len_short), dev)?;
        let t_short = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs_short = t_short.matmul(&inv_freq_short)?;
        let sin_short = (freqs_short.sin()?.to_dtype(dtype)? * short_mscale)?;
        let cos_short = (freqs_short.cos()?.to_dtype(dtype)? * short_mscale)?;

        // Long cos/sin
        let inv_freq_long: Vec<_> = (0..dim)
            .step_by(2)
            .enumerate()
            .map(|(k, i)| {
                1f32 / (long_factor[k] * cfg.rope_theta.powf(i as f64 / dim as f64)) as f32
            })
            .collect();
        let inv_freq_len_long = inv_freq_long.len();
        let inv_freq_long = Tensor::from_vec(inv_freq_long, (1, inv_freq_len_long), dev)?;
        let t_long = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs_long = t_long.matmul(&inv_freq_long)?;
        let sin_long = (freqs_long.sin()?.to_dtype(dtype)? * long_mscale)?;
        let cos_long = (freqs_long.cos()?.to_dtype(dtype)? * long_mscale)?;
        Ok(Self {
            short_cos: cos_short,
            short_sin: sin_short,
            long_cos: Some(cos_long),
            long_sin: Some(sin_long),
            original_max_position_embeddings: cfg.original_max_position_embeddings,
            is_gpt_neox: true,
        })
    }

    pub fn new(dtype: DType, cfg: impl Into<PhiRopeConfig>, dev: &Device) -> Result<Self> {
        Self::new_with_factors(dtype, cfg, dev, None, None)
    }

    pub fn new_with_factors(
        dtype: DType,
        cfg: impl Into<PhiRopeConfig>,
        dev: &Device,
        short_factor: Option<&Tensor>,
        long_factor: Option<&Tensor>,
    ) -> Result<Self> {
        let cfg: PhiRopeConfig = cfg.into();

        match (short_factor, long_factor) {
            (Some(short_factor), Some(long_factor)) => {
                return Self::new_tensor_scaled(
                    short_factor,
                    long_factor,
                    cfg.scaling_attn_factor
                        .context("GGUF LongRoPE attention factor is required")?,
                    &cfg,
                    dtype,
                    dev,
                );
            }
            (None, None) => {}
            _ => {
                inference_tensor::bail!("GGUF LongRoPE requires both short and long factor tensors")
            }
        }
        match &cfg.rope_scaling {
            Some(PhiRopeScalingConfig::Classic {
                short_factor,
                long_factor,
                scaling_type,
            }) => {
                Self::new_classic_scaled(short_factor, long_factor, scaling_type, &cfg, dtype, dev)
            }

            Some(PhiRopeScalingConfig::Scaled {
                short_factor,
                long_factor,
                scaling_type,
                long_mscale,
                short_mscale,
            }) => Self::new_scaled(
                short_factor,
                long_factor,
                scaling_type,
                *long_mscale,
                *short_mscale,
                &cfg,
                dtype,
                dev,
            ),

            None => Self::new_unscaled(&cfg, dtype, dev),
        }
    }

    /// Rotates half against half, or neighbours as a GGUF's permuted queries and keys need.
    pub fn with_pairing(mut self, is_gpt_neox: bool) -> Self {
        self.is_gpt_neox = is_gpt_neox;
        self
    }

    /// Returns (sin, cos) taking into account LongRope
    fn get_long_or_short_sin_cos(&self, position_ids: &[usize]) -> (&Tensor, &Tensor) {
        if self.long_cos.is_none() {
            return (&self.short_sin, &self.short_cos);
        }
        let seq_len = position_ids.iter().max().unwrap() + 1;
        if seq_len > self.original_max_position_embeddings {
            (
                self.long_sin.as_ref().unwrap(),
                self.long_cos.as_ref().unwrap(),
            )
        } else {
            (&self.short_sin, &self.short_cos)
        }
    }

    pub fn forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        positions: &Tensor,
        position_ids: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        let (sin, cos) = self.get_long_or_short_sin_cos(position_ids);
        apply_rotary_qk(q, k, cos, sin, positions, self.is_gpt_neox)
    }
}

/// RoPE for Llama3
#[derive(Debug, Clone)]
pub struct Llama3RotaryEmbedding(RotaryEmbedding);

#[derive(Debug, Clone, inference_json::FromJson, Serialize, Default)]
pub enum Llama3RopeType {
    #[serde(rename = "llama3")]
    Llama3,
    #[serde(rename = "linear")]
    Linear,
    #[default]
    #[serde(rename = "default")]
    Default,
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize, Default)]
pub struct Llama3RopeConfig {
    #[serde(default = "default_rope_factor")]
    pub factor: f32,
    pub low_freq_factor: Option<f32>,
    pub high_freq_factor: Option<f32>,
    pub original_max_position_embeddings: Option<usize>,
    pub rope_type: Llama3RopeType,
}

fn default_rope_factor() -> f32 {
    1.0
}

/// RoPE geometry plus optional Llama3/linear scaling, taken from each model's config.
#[derive(Debug, Clone, Copy)]
pub struct Llama3RopeSpec<'a> {
    pub rope_theta: f32,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub scaling: Option<&'a Llama3RopeConfig>,
}

fn default_inv_freq(rope_theta: f32, head_dim: usize) -> Vec<f32> {
    (0..head_dim)
        .step_by(2)
        .map(|i| 1f32 / rope_theta.powf(i as f32 / head_dim as f32))
        .collect()
}

// https://github.com/huggingface/transformers/blob/1392a6867f40a55dfabaf306745c67627598b1af/src/transformers/modeling_rope_utils.py#L298
impl Llama3RotaryEmbedding {
    pub fn new(
        dtype: DType,
        spec: Llama3RopeSpec<'_>,
        dev: &Device,
        is_gpt_neox: bool,
        freq_factors: Option<&Tensor>,
    ) -> Result<Self> {
        let Llama3RopeSpec {
            rope_theta,
            head_dim,
            max_position_embeddings,
            scaling,
        } = spec;
        let inv_freq = if let Some(freq_factors) = freq_factors {
            Tensor::from_vec(
                default_inv_freq(rope_theta, head_dim),
                (1, freq_factors.elem_count()),
                dev,
            )?
            .broadcast_div(
                &freq_factors
                    .to_device(dev)?
                    .to_dtype(DType::F32)?
                    .reshape((1, freq_factors.elem_count()))?,
            )?
        } else {
            let inv_freq = match scaling {
                None
                | Some(Llama3RopeConfig {
                    rope_type: Llama3RopeType::Default,
                    ..
                }) => {
                    return Ok(Self(RotaryEmbedding::new(
                        rope_theta,
                        head_dim,
                        max_position_embeddings,
                        dev,
                        is_gpt_neox,
                        dtype,
                    )?));
                }
                Some(Llama3RopeConfig {
                    rope_type: Llama3RopeType::Llama3,
                    factor,
                    low_freq_factor,
                    high_freq_factor,
                    original_max_position_embeddings,
                }) => {
                    let low_freq_factor = low_freq_factor.context("low_freq_factor is required")?;
                    let high_freq_factor =
                        high_freq_factor.context("high_freq_factor is required")?;
                    let original_max_position_embeddings = original_max_position_embeddings
                        .context("original_max_position_embeddings is required")?;

                    let low_freq_wavelen =
                        original_max_position_embeddings as f32 / low_freq_factor;
                    let high_freq_wavelen =
                        original_max_position_embeddings as f32 / high_freq_factor;

                    default_inv_freq(rope_theta, head_dim)
                        .into_iter()
                        .map(|freq| {
                            let wavelen = 2. * PI / freq;
                            if wavelen < high_freq_wavelen {
                                freq
                            } else if wavelen > low_freq_wavelen {
                                freq / *factor
                            } else {
                                let smooth = (original_max_position_embeddings as f32 / wavelen
                                    - low_freq_factor)
                                    / (high_freq_factor - low_freq_factor);
                                (1. - smooth) * freq / *factor + smooth * freq
                            }
                        })
                        .collect::<Vec<_>>()
                }
                Some(Llama3RopeConfig {
                    rope_type: Llama3RopeType::Linear,
                    factor,
                    ..
                }) => default_inv_freq(rope_theta, head_dim)
                    .into_iter()
                    .map(|freq| freq / *factor)
                    .collect::<Vec<_>>(),
            };
            let inv_freq_len = inv_freq.len();
            Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?
        };
        let t = Tensor::arange(0u32, max_position_embeddings as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_position_embeddings, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        Ok(Self(RotaryEmbedding {
            sin: freqs.sin()?.to_dtype(dtype)?,
            cos: freqs.cos()?.to_dtype(dtype)?,
            is_gpt_neox,
        }))
    }

    pub fn into_inner(self) -> RotaryEmbedding {
        self.0
    }

    pub fn forward(&self, q: &Tensor, k: &Tensor, positions: &Tensor) -> Result<(Tensor, Tensor)> {
        self.0.forward(q, k, positions)
    }

    pub fn forward_q_norm(
        &self,
        q: &Tensor,
        q_weight: &Tensor,
        q_eps: f64,
        positions: &Tensor,
    ) -> Result<Tensor> {
        self.0.forward_q_norm(q, q_weight, q_eps, positions)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_qk_norm(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        q_eps: f64,
        k_eps: f64,
        positions: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        self.0
            .forward_qk_norm(q, k, q_weight, k_weight, q_eps, k_eps, positions)
    }
}

// https://github.com/huggingface/transformers/blob/f2c388e3f946862f657acc1e21b272ec946fc66c/src/transformers/models/qwen2_vl/modeling_qwen2_vl.py#L107
#[derive(Debug, Clone)]
pub struct Qwen2VLRotaryEmbedding {
    inv_freq: Tensor,
    mrope_section: Vec<usize>,
    is_gpt_neox: bool,
}

impl Qwen2VLRotaryEmbedding {
    pub fn new(
        base: f32,
        head_dim: usize,
        device: &Device,
        mrope_section: Vec<usize>,
    ) -> Result<Self> {
        Self::new_with_layout(base, head_dim, device, mrope_section, true)
    }

    pub fn new_with_layout(
        base: f32,
        rotary_dim: usize,
        device: &Device,
        mrope_section: Vec<usize>,
        is_gpt_neox: bool,
    ) -> Result<Self> {
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) {
            inference_tensor::bail!("M-RoPE rotary_dim ({rotary_dim}) must be positive and even");
        }
        let section_sum: usize = mrope_section.iter().sum();
        if section_sum != rotary_dim / 2 {
            inference_tensor::bail!(
                "M-RoPE section sum ({section_sum}) must equal rotary_dim / 2 ({})",
                rotary_dim / 2
            );
        }
        let inv_freq: Vec<_> = (0..rotary_dim)
            .step_by(2)
            .map(|i| 1f32 / base.powf(i as f32 / rotary_dim as f32))
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (inv_freq_len,), device)?.to_dtype(DType::F32)?;
        Ok(Self {
            inv_freq,
            mrope_section,
            is_gpt_neox,
        })
    }

    /// (cos, sin)
    pub fn compute_cos_sin(&self, position_ids: &Tensor, dtype: DType) -> Result<(Tensor, Tensor)> {
        let (planes, batch, _) = position_ids.dims3()?;
        let inv_freq_expanded = self
            .inv_freq
            .reshape((1, 1, (), 1))?
            .repeat((planes, batch, 1, 1))?;
        // the positions live on the main device, the table on whichever device holds this layer
        let position_ids_expanded = position_ids
            .to_device(self.inv_freq.device())?
            .unsqueeze(2)?;
        let freqs = inv_freq_expanded
            .matmul(&position_ids_expanded.to_dtype(inv_freq_expanded.dtype())?)?
            .transpose(2, 3)?;
        let cos = freqs.cos()?;
        let sin = freqs.sin()?;

        let cos = Tensor::cat(
            &cos.split(&self.mrope_section, D::Minus1)?
                .into_iter()
                .enumerate()
                .map(|(i, m)| m.i(i % planes))
                .collect::<Result<Vec<_>>>()?,
            D::Minus1,
        )?
        .squeeze(0)?
        .to_dtype(dtype)?
        .contiguous()?;
        let sin = Tensor::cat(
            &sin.split(&self.mrope_section, D::Minus1)?
                .into_iter()
                .enumerate()
                .map(|(i, m)| m.i(i % planes))
                .collect::<Result<Vec<_>>>()?,
            D::Minus1,
        )?
        .squeeze(0)?
        .to_dtype(dtype)?
        .contiguous()?;

        Ok((cos, sin))
    }

    // https://github.com/huggingface/transformers/blob/f2c388e3f946862f657acc1e21b272ec946fc66c/src/transformers/models/qwen2_vl/modeling_qwen2_vl.py#L203
    pub fn forward(
        &self,
        (cos, sin): &(Tensor, Tensor),
        q: &mut Tensor,
        k: &mut Tensor,
    ) -> Result<()> {
        // A batch keeps its (batch, seq, dim) caches after the squeeze; the fused kernels take one row per token.
        let (batch, _, seq_len, _) = q.dims4()?;
        let (cos, sin) = flattened_mrope_cache(cos, sin, batch, seq_len, q)?;
        let (q_out, k_out) = apply_rotary_preselected_qk(q, k, &cos, &sin, self.is_gpt_neox)?;
        *q = q_out;
        *k = k_out;
        Ok(())
    }
}

/// Qwen3 VL uses **interleaved** MRoPE (not chunked like Qwen2 VL).
/// Frequencies are arranged as THW THW THW... TTTT pattern.
/// See `apply_interleaved_mrope` in modeling_qwen3_vl.py.
#[derive(Debug, Clone)]
pub struct Qwen3VLRotaryEmbedding {
    inv_freq: Tensor,
    attention_factor: f32,
    /// Precomputed interleave indices for H (dim=1, offset=1) and W (dim=2, offset=2).
    /// Stored as (indices_1d, dim_idx) pairs. Created once at init to avoid CPU->GPU sync per step.
    interleave_indices: Vec<(Tensor, usize)>,
}

impl Qwen3VLRotaryEmbedding {
    fn finish_cos_sin(
        &self,
        mut cos: Tensor,
        mut sin: Tensor,
        dtype: DType,
    ) -> Result<(Tensor, Tensor)> {
        if self.attention_factor != 1.0 {
            cos = (cos * self.attention_factor as f64)?;
            sin = (sin * self.attention_factor as f64)?;
        }
        Ok((
            cos.to_dtype(dtype)?.contiguous()?,
            sin.to_dtype(dtype)?.contiguous()?,
        ))
    }

    fn interleave_indices(
        head_dim: usize,
        mrope_section: &[usize],
        device: &Device,
    ) -> Result<Vec<(Tensor, usize)>> {
        if mrope_section.len() != 3 {
            inference_tensor::bail!("Qwen3 MRoPE requires three sections");
        }
        let half_dim = head_dim / 2;
        let mut interleave_indices = Vec::new();
        for (dim_idx, offset) in [(1usize, 1usize), (2usize, 2usize)] {
            let indices: Vec<u32> = (offset..)
                .step_by(3)
                .take(mrope_section[dim_idx])
                .filter(|&i| i < half_dim)
                .map(|i| i as u32)
                .collect();
            if !indices.is_empty() {
                let num = indices.len();
                let idx_tensor = Tensor::from_vec(indices, (num,), device)?;
                interleave_indices.push((idx_tensor, dim_idx));
            }
        }
        Ok(interleave_indices)
    }

    pub fn new(
        base: f32,
        head_dim: usize,
        device: &Device,
        mrope_section: Vec<usize>,
    ) -> Result<Self> {
        let inv_freq: Vec<_> = (0..head_dim)
            .step_by(2)
            .map(|i| 1f32 / base.powf(i as f32 / head_dim as f32))
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (inv_freq_len,), device)?.to_dtype(DType::F32)?;

        let interleave_indices = Self::interleave_indices(head_dim, &mrope_section, device)?;

        Ok(Self {
            inv_freq,
            attention_factor: 1.0,
            interleave_indices,
        })
    }

    pub fn new_yarn(
        cfg: &YarnRopeConfig,
        device: &Device,
        mrope_section: Vec<usize>,
    ) -> Result<Self> {
        let (inv_freq, attention_factor) = yarn_inv_freq_and_attention_factor(cfg, device)?;
        let inv_freq = inv_freq.to_dtype(DType::F32)?;
        let interleave_indices = Self::interleave_indices(cfg.head_dim, &mrope_section, device)?;

        Ok(Self {
            inv_freq,
            attention_factor,
            interleave_indices,
        })
    }

    /// Compute (cos, sin) from 3D position_ids of shape (3, batch, seq_len).
    /// Applies interleaved MRoPE: starts with temporal freqs, then overwrites
    /// H positions (slice 1::3) and W positions (slice 2::3) within their sections.
    pub fn compute_cos_sin(&self, position_ids: &Tensor, dtype: DType) -> Result<(Tensor, Tensor)> {
        // inv_freq: (head_dim/2,) -> (1, 1, head_dim/2, 1) -> expand to (3, batch, head_dim/2, 1)
        let inv_freq_expanded =
            self.inv_freq
                .reshape((1, 1, (), 1))?
                .repeat((3, position_ids.dim(1)?, 1, 1))?;
        // position_ids: (3, batch, seq_len) -> (3, batch, 1, seq_len)
        // the positions live on the main device, the table on whichever device holds this layer
        let position_ids_expanded = position_ids
            .to_device(self.inv_freq.device())?
            .unsqueeze(2)?;
        // freqs: (3, batch, head_dim/2, 1) @ (3, batch, 1, seq_len) -> (3, batch, head_dim/2, seq_len)
        // -> transpose -> (3, batch, seq_len, head_dim/2)
        let freqs = inv_freq_expanded
            .matmul(&position_ids_expanded.to_dtype(inv_freq_expanded.dtype())?)?
            .transpose(2, 3)?;

        // Apply interleaved MRoPE: start with temporal, overwrite H and W at interleaved positions
        // freqs_t = freqs[0] as base (all temporal)
        let mut freqs_t = freqs.i(0)?.contiguous()?;
        let (batch, seq_len, _) = freqs_t.dims3()?;

        // For H (dim=1) and W (dim=2), overwrite interleaved positions using precomputed indices
        for (idx_tensor, dim_idx) in &self.interleave_indices {
            let freqs_dim = freqs.i(*dim_idx)?.contiguous()?;
            let num_indices = idx_tensor.dim(0)?;
            // broadcast + one copy; repeat() would launch one copy kernel per (batch, position)
            let idx_expanded = idx_tensor
                .reshape((1, 1, num_indices))?
                .broadcast_as((batch, seq_len, num_indices))?
                .contiguous()?;
            let src_vals = freqs_dim.gather(&idx_expanded, D::Minus1)?;
            freqs_t = freqs_t.scatter(&idx_expanded, &src_vals, D::Minus1)?;
        }

        // cos/sin from freqs_t -> (batch, seq_len, head_dim/2)
        // candle's rope() expects half-dim cos/sin and handles both halves internally
        self.finish_cos_sin(freqs_t.cos()?, freqs_t.sin()?, dtype)
    }

    pub fn compute_text_cos_sin(
        &self,
        position_ids: &Tensor,
        dtype: DType,
    ) -> Result<(Tensor, Tensor)> {
        let (batch, seq_len) = position_ids.dims2()?;
        #[cfg(not(feature = "cuda"))]
        let _ = (batch, seq_len);
        #[cfg(feature = "cuda")]
        {
            let positions = position_ids.flatten_all()?.to_dtype(DType::U32)?;
            let rope_dtype = if self.attention_factor == 1.0 {
                dtype
            } else {
                DType::F32
            };
            if let Some((cos, sin)) =
                crate::ops::try_cuda_rope_sincos_positions(&positions, &self.inv_freq, rope_dtype)?
            {
                let width = self.inv_freq.dim(0)?;
                return self.finish_cos_sin(
                    cos.reshape((batch, seq_len, width))?,
                    sin.reshape((batch, seq_len, width))?,
                    dtype,
                );
            }
        }
        let positions = position_ids.to_dtype(DType::F32)?.unsqueeze(D::Minus1)?;
        let inv_freq = self.inv_freq.reshape((1, 1, self.inv_freq.dim(0)?))?;
        let freqs = positions.broadcast_mul(&inv_freq)?;
        self.finish_cos_sin(freqs.cos()?, freqs.sin()?, dtype)
    }

    pub fn forward(
        &self,
        (cos, sin): &(Tensor, Tensor),
        q: &mut Tensor,
        k: &mut Tensor,
    ) -> Result<()> {
        let (q_out, k_out) = apply_rotary_preselected_qk(q, k, cos, sin, true)?;
        *q = q_out;
        *k = k_out;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_qk_norm(
        &self,
        cos_sin: &(Tensor, Tensor),
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        q_eps: f64,
        k_eps: f64,
    ) -> Result<(Tensor, Tensor)> {
        self.forward_qk_norm_layout(cos_sin, q, k, q_weight, k_weight, q_eps, k_eps, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_qk_norm_layout(
        &self,
        (cos, sin): &(Tensor, Tensor),
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        q_eps: f64,
        k_eps: f64,
        tokens_first: bool,
    ) -> Result<(Tensor, Tensor)> {
        qk_rms_norm_mrope_layout(
            q,
            k,
            q_weight,
            k_weight,
            q_eps,
            k_eps,
            cos,
            sin,
            true,
            tokens_first,
        )
    }
}

#[derive(Debug, Clone)]
pub struct DeepSeekV2RotaryEmbedding {
    sin: Tensor,
    cos: Tensor,
    inv_freq: Tensor,
    half_split: bool,
    mrope_sections: Option<[usize; 3]>,
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
#[serde(untagged)]
pub enum DeepSeekV2RopeScaling {
    Yarn {
        original_max_position_embeddings: usize,
        beta_fast: f32,
        beta_slow: f32,
        mscale: f32,
        mscale_all_dim: f32,
        factor: f32,
        #[serde(rename = "type", alias = "rope_type")]
        scaling_type: ScaledRopeType,
    },
    LinearOrDynamic {
        #[serde(rename = "type", alias = "rope_type")]
        scaling_type: ScaledRopeType,
        factor: f64,
    },
    /// One divisor for each frequency: LongRoPE within its original context.
    Factors { factors: Vec<f32> },
    /// Interleaved 3D M-RoPE sections (Hy4-flash).
    #[serde(skip)]
    MropeInterleaved { sections: [usize; 3] },
}

pub struct DeepSeekV2RopeConfig {
    pub rope_scaling: Option<DeepSeekV2RopeScaling>,
    pub max_position_embeddings: usize,
    pub rope_theta: f32,
    pub qk_rope_head_dim: usize,
    pub half_split: bool,
}

impl DeepSeekV2RotaryEmbedding {
    /// `factors` divide the frequencies; empty for none.
    fn new_plain(
        cfg: &DeepSeekV2RopeConfig,
        factors: &[f32],
        dtype: DType,
        dev: &Device,
    ) -> Result<Self> {
        let max_seq_len = cfg.max_position_embeddings;
        let dim = cfg.qk_rope_head_dim;
        if !factors.is_empty() && factors.len() != dim / 2 {
            inference_tensor::bail!("{} rope factors for {dim} dimensions", factors.len());
        }

        let inv_freq: Vec<_> = (0..dim)
            .step_by(2)
            .enumerate()
            .map(|(k, i)| {
                let factor = factors.get(k).copied().unwrap_or(1.);
                1f32 / (factor * cfg.rope_theta.powf(i as f32 / dim as f32))
            })
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?;
        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;

        let sin = freqs.sin()?.to_dtype(dtype)?;
        let cos = freqs.cos()?.to_dtype(dtype)?;

        Ok(Self {
            sin,
            cos,
            inv_freq: inv_freq.squeeze(0)?,
            half_split: cfg.half_split,
            mrope_sections: None,
        })
    }

    fn yarn_find_correction_dim(
        num_rot: f32,
        dim: usize,
        base: f32,
        max_position_embeddings: usize,
    ) -> f32 {
        (dim as f32 * (max_position_embeddings as f32 / (num_rot * 2. * PI)).ln())
            / (2. * base.ln())
    }

    fn yarn_find_correction_range(
        low_rot: f32,
        high_rot: f32,
        dim: usize,
        base: f32,
        max_position_embeddings: usize,
        truncate: bool,
    ) -> (f32, f32) {
        let mut low = Self::yarn_find_correction_dim(low_rot, dim, base, max_position_embeddings);
        let mut high = Self::yarn_find_correction_dim(high_rot, dim, base, max_position_embeddings);
        if truncate {
            (low, high) = (low.floor(), high.ceil());
        }
        (low.max(0.), high.min(dim as f32 - 1.))
    }

    fn yarn_linear_ramp_mask(min: f32, mut max: f32, dim: usize, dev: &Device) -> Result<Tensor> {
        if min == max {
            // https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite/blob/604d5664dddd88a0433dbae533b7fe9472482de0/modeling_deepseek.py#L255
            max += 0.001;
        }
        let linear_func =
            ((Tensor::arange(0f32, dim as f32, dev)? - min as f64)? / (max as f64 - min as f64))?;
        linear_func.clamp(0., 1)
    }

    pub fn yarn_get_mscale(scale: f32, mscale: f32) -> f32 {
        if scale <= 1. {
            return 1.;
        }
        0.1 * mscale * scale.ln() + 1.
    }

    #[allow(clippy::too_many_arguments)]
    fn new_yarn(
        cfg: &DeepSeekV2RopeConfig,
        dtype: DType,
        dev: &Device,
        original_max_position_embeddings: usize,
        beta_fast: f32,
        beta_slow: f32,
        factor: f32,
        mscale: f32,
        mscale_all_dim: f32,
    ) -> Result<Self> {
        let freq_extra: Vec<_> = (0..cfg.qk_rope_head_dim)
            .step_by(2)
            .map(|i| 1f32 / cfg.rope_theta.powf(i as f32 / cfg.qk_rope_head_dim as f32))
            .collect();
        let freq_extra_len = freq_extra.len();
        let freq_extra = Tensor::from_vec(freq_extra, freq_extra_len, dev)?;
        let freq_inter: Vec<_> = (0..cfg.qk_rope_head_dim)
            .step_by(2)
            .map(|i| 1f32 / (factor * cfg.rope_theta.powf(i as f32 / cfg.qk_rope_head_dim as f32)))
            .collect();
        let freq_inter_len = freq_inter.len();
        let freq_inter = Tensor::from_vec(freq_inter, (1, freq_inter_len), dev)?;

        let (low, high) = Self::yarn_find_correction_range(
            beta_fast,
            beta_slow,
            cfg.qk_rope_head_dim,
            cfg.rope_theta,
            original_max_position_embeddings,
            true,
        );
        let inv_freq_mask =
            (1. - Self::yarn_linear_ramp_mask(low, high, cfg.qk_rope_head_dim / 2, dev)?)?;
        let inv_freq = freq_inter
            .broadcast_mul(&(1. - &inv_freq_mask)?)?
            .broadcast_add(&freq_extra.broadcast_mul(&inv_freq_mask)?)?;

        let t = Tensor::arange(0u32, cfg.max_position_embeddings as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((cfg.max_position_embeddings, 1))?;
        let freqs = t.matmul(&inv_freq)?;

        let mscale =
            Self::yarn_get_mscale(factor, mscale) / Self::yarn_get_mscale(factor, mscale_all_dim);
        let sin = (freqs.sin()? * mscale as f64)?.to_dtype(dtype)?;
        let cos = (freqs.cos()? * mscale as f64)?.to_dtype(dtype)?;

        Ok(Self {
            sin,
            cos,
            inv_freq: inv_freq.squeeze(0)?,
            half_split: cfg.half_split,
            mrope_sections: None,
        })
    }

    pub fn new(cfg: &DeepSeekV2RopeConfig, dtype: DType, dev: &Device) -> Result<Self> {
        match &cfg.rope_scaling {
            Some(DeepSeekV2RopeScaling::LinearOrDynamic {
                scaling_type: _,
                factor: _,
            }) => inference_tensor::bail!("linear and dynamic rope are not implemented yet!"),
            Some(DeepSeekV2RopeScaling::Yarn {
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                factor,
                mscale,
                mscale_all_dim,
                scaling_type: _,
            }) => Self::new_yarn(
                cfg,
                dtype,
                dev,
                *original_max_position_embeddings,
                *beta_fast,
                *beta_slow,
                *factor,
                *mscale,
                *mscale_all_dim,
            ),
            Some(DeepSeekV2RopeScaling::Factors { factors }) => {
                Self::new_plain(cfg, factors, dtype, dev)
            }
            Some(DeepSeekV2RopeScaling::MropeInterleaved { sections }) => {
                let mut rope = Self::new_plain(cfg, &[], dtype, dev)?;
                rope.mrope_sections = Some(*sections);
                Ok(rope)
            }
            None => Self::new_plain(cfg, &[], dtype, dev),
        }
    }

    pub fn mrope_sections(&self) -> Option<[usize; 3]> {
        self.mrope_sections
    }

    pub fn forward(&self, q: &Tensor, k: &Tensor, positions: &Tensor) -> Result<(Tensor, Tensor)> {
        apply_rotary_qk(q, k, &self.cos, &self.sin, positions, self.half_split)
    }

    /// Rotates by the step's own `(cos, sin)`, a row for each of `rows`, as M-RoPE needs.
    pub fn forward_tables(
        &self,
        q: &Tensor,
        k: &Tensor,
        (cos, sin): &(Tensor, Tensor),
        rows: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        apply_rotary_qk(q, k, cos, sin, rows, self.half_split)
    }

    /// Half-split (NeoX) RoPE sharing the same frequency tables, used by DeepSeek V3.2's DSA indexer.
    pub fn forward_neox(
        &self,
        q: &Tensor,
        k: &Tensor,
        positions: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        apply_rotary_qk(q, k, &self.cos, &self.sin, positions, true)
    }

    /// Rotates a single `[bs, heads, seq_len, dim]` tensor by `positions` with half-split (NeoX) pairing.
    pub fn forward_one_neox(&self, x: &Tensor, positions: &Tensor) -> Result<Tensor> {
        apply_rotary_q(x, &self.cos, &self.sin, positions, true)
    }

    /// Rotates a single `[bs, heads, seq_len, dim]` tensor by `positions`.
    pub fn forward_one(&self, x: &Tensor, positions: &Tensor) -> Result<Tensor> {
        apply_rotary_q(x, &self.cos, &self.sin, positions, self.half_split)
    }

    /// Rotates a single `[bs, heads, seq_len, dim]` tensor by per-token `(cos, sin)` tables.
    pub fn forward_one_tables(
        &self,
        x: &Tensor,
        (cos, sin): &(Tensor, Tensor),
        rows: &Tensor,
    ) -> Result<Tensor> {
        apply_rotary_q(x, cos, sin, rows, self.half_split)
    }

    /// Per-position `(cos, sin)` rows of shape `[N, dim / 2]` from the precomputed 1D tables.
    pub fn cos_sin_for_positions(&self, positions: &Tensor) -> Result<(Tensor, Tensor)> {
        let flat = positions.flatten_all()?.to_device(self.cos.device())?;
        Ok((
            self.cos.index_select(&flat, 0)?,
            self.sin.index_select(&flat, 0)?,
        ))
    }

    /// Interleaved 3D M-RoPE `(cos, sin)` of shape `[bs * seq_len, dim / 2]` from `planes: [3, bs, seq_len]`.
    pub fn mrope_interleaved_tables(
        &self,
        planes: &Tensor,
        sections: [usize; 3],
        dtype: DType,
    ) -> Result<(Tensor, Tensor)> {
        let half_dim = self.inv_freq.dim(0)?;
        if sections.iter().sum::<usize>() != half_dim {
            inference_tensor::bail!(
                "interleaved M-RoPE sections {sections:?} do not sum to {half_dim}"
            );
        }
        let dev = self.inv_freq.device();
        let (_, bs, seq_len) = planes.dims3()?;
        let flat_planes =
            planes
                .to_device(dev)?
                .to_dtype(DType::F32)?
                .reshape((3, bs * seq_len, 1))?;
        let freqs = flat_planes.broadcast_mul(&self.inv_freq.reshape((1, 1, half_dim))?)?;
        let freqs_t = freqs.i(0)?;
        let freqs_h = freqs.i(1)?;
        let freqs_w = freqs.i(2)?;
        let mut h_mask = vec![0u8; half_dim];
        let mut w_mask = vec![0u8; half_dim];
        for i in (1..(sections[1] * 3).min(half_dim)).step_by(3) {
            h_mask[i] = 1;
        }
        for i in (2..(sections[2] * 3).min(half_dim)).step_by(3) {
            w_mask[i] = 1;
        }
        let h_mask = Tensor::from_vec(h_mask, (1, half_dim), dev)?;
        let w_mask = Tensor::from_vec(w_mask, (1, half_dim), dev)?;
        let merged = h_mask
            .broadcast_as((bs * seq_len, half_dim))?
            .where_cond(&freqs_h, &freqs_t)?;
        let merged = w_mask
            .broadcast_as((bs * seq_len, half_dim))?
            .where_cond(&freqs_w, &merged)?;
        Ok((
            merged.cos()?.to_dtype(dtype)?,
            merged.sin()?.to_dtype(dtype)?,
        ))
    }
}

/// RoPE with optional linear scaling, shared by Gemma 3, Gemma 3n and EmbeddingGemma.
#[derive(Debug, Clone)]
pub struct Gemma3RotaryEmbedding(RotaryEmbedding);

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Gemma3ScaledRopeType {
    #[serde(alias = "linear")]
    Linear,
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct Gemma3RopeScalingConfig {
    factor: f64,
    rope_type: Gemma3ScaledRopeType,
}

#[derive(Debug, Clone, Copy)]
pub struct Gemma3RopeSpec<'a> {
    pub rope_theta: f64,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub scaling: Option<&'a Gemma3RopeScalingConfig>,
}

impl Gemma3RotaryEmbedding {
    pub fn new(
        is_gpt_neox: bool,
        dtype: DType,
        spec: Gemma3RopeSpec<'_>,
        dev: &Device,
    ) -> Result<Self> {
        let factor = match spec.scaling {
            Some(Gemma3RopeScalingConfig {
                rope_type: Gemma3ScaledRopeType::Linear,
                factor,
            }) => *factor,
            None => 1.0,
        };
        let max_seq_len = spec.max_position_embeddings;
        let dim = spec.head_dim;

        let inv_freq: Vec<_> = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / spec.rope_theta.powf(i as f64 / dim as f64) as f32)
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?;
        let inv_freq = (inv_freq / factor)?;

        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        let sin = freqs.sin()?.to_dtype(dtype)?;
        let cos = freqs.cos()?.to_dtype(dtype)?;
        Ok(Self(RotaryEmbedding {
            cos,
            sin,
            is_gpt_neox,
        }))
    }

    pub fn into_inner(self) -> RotaryEmbedding {
        self.0
    }

    pub fn get_cos_sin(&self) -> Result<(Tensor, Tensor)> {
        self.0.get_cos_sin()
    }

    pub fn forward(&self, q: &Tensor, k: &Tensor, positions: &Tensor) -> Result<(Tensor, Tensor)> {
        self.0.forward(q, k, positions)
    }

    pub fn forward_q_norm(
        &self,
        q: &Tensor,
        q_weight: &Tensor,
        q_eps: f64,
        positions: &Tensor,
    ) -> Result<Tensor> {
        self.0.forward_q_norm(q, q_weight, q_eps, positions)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_qk_norm(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        q_eps: f64,
        k_eps: f64,
        positions: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        self.0
            .forward_qk_norm(q, k, q_weight, k_weight, q_eps, k_eps, positions)
    }
}

pub struct DiaRotaryEmbedding {
    timescale: Tensor,
    dtype: DType,
}

impl DiaRotaryEmbedding {
    pub fn new(
        min_timescale: f32,
        max_timescale: f32,
        head_dim: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        assert_eq!(head_dim % 2, 0);
        let half_embedding_dim = head_dim / 2;

        let fraction = (0..half_embedding_dim).map(|i| 2f32 * i as f32 / head_dim as f32);
        let timescale = fraction
            .into_iter()
            .map(|x| min_timescale * (max_timescale / min_timescale).powf(x))
            .collect::<Vec<_>>();

        let timescale_len = timescale.len();
        let timescale = Tensor::from_vec(timescale, timescale_len, device)?;

        Ok(Self { timescale, dtype })
    }

    pub fn forward(&self, xs: &Tensor, positions: &Tensor) -> Result<Tensor> {
        let freqs = positions
            .unsqueeze(D::Minus1)?
            .unsqueeze(D::Minus1)?
            .broadcast_div(&self.timescale)?;

        let sin = freqs.sin()?.to_dtype(self.dtype)?;
        let cos = freqs.cos()?.to_dtype(self.dtype)?;

        let split = xs.chunk(2, D::Minus1)?;
        let first_half = &split[0];
        let second_half = &split[1];

        let first_part = (first_half.broadcast_mul(&cos)? - second_half.broadcast_mul(&sin)?)?;
        let second_part = (second_half.broadcast_mul(&cos)? + first_half.broadcast_mul(&sin)?)?;

        Tensor::cat(&[first_part, second_part], D::Minus1)
    }
}
#[derive(Debug, Clone)]
pub struct QLinear {
    inner: QMatMul,
    bias: Option<Tensor>,
    dtype: DType,
}

impl QLinear {
    pub fn from_linear(linear: Linear) -> Self {
        Self {
            inner: QMatMul::Tensor(linear.weight().clone()),
            bias: linear.bias().cloned(),
            dtype: linear.weight().dtype(),
        }
    }

    pub fn from_parts(w: Tensor, b: Option<Tensor>) -> Self {
        let dtype = w.dtype();
        Self {
            inner: QMatMul::Tensor(w),
            bias: b,
            dtype,
        }
    }

    pub fn inner(&mut self) -> &mut QMatMul {
        &mut self.inner
    }

    pub fn inner_ref(&self) -> &QMatMul {
        &self.inner
    }

    pub fn is_quant(&self) -> bool {
        matches!(self.inner, QMatMul::QTensor(_))
    }

    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }
}

impl Module for QLinear {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = if self.is_quant() {
            xs.to_dtype(DType::F32)?
        } else {
            xs.clone()
        };
        if let Some(bias) = &self.bias {
            self.inner
                .forward(&xs)?
                .broadcast_add(bias)?
                .to_dtype(self.dtype)
        } else {
            self.inner.forward(&xs)?.to_dtype(self.dtype)
        }
    }
}

#[derive(Debug, Clone)]
pub struct RotaryEmbedding {
    cos: Tensor,
    sin: Tensor,
    is_gpt_neox: bool,
}

#[derive(Debug, Clone)]
pub struct YarnRopeConfig {
    pub base: f32,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub original_max_position_embeddings: usize,
    pub factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub mscale: f32,
    pub mscale_all_dim: f32,
    pub attention_factor: Option<f32>,
    /// The interpolated range's ends rounded out to whole frequencies, as YaRN's own code has them.
    pub truncate: bool,
}

pub fn yarn_inv_freq_and_attention_factor(
    cfg: &YarnRopeConfig,
    device: &Device,
) -> Result<(Tensor, f32)> {
    if !cfg.base.is_finite() || cfg.base <= 0.0 {
        inference_tensor::bail!("YaRN base must be finite and positive");
    }
    if cfg.head_dim == 0 || !cfg.head_dim.is_multiple_of(2) {
        inference_tensor::bail!("YaRN head dimension must be positive and even");
    }
    if !cfg.factor.is_finite() || cfg.factor <= 0.0 {
        inference_tensor::bail!("YaRN factor must be finite and positive");
    }
    if cfg.original_max_position_embeddings == 0 {
        inference_tensor::bail!("YaRN original context length must be positive");
    }
    if !cfg.beta_fast.is_finite()
        || cfg.beta_fast <= 0.0
        || !cfg.beta_slow.is_finite()
        || cfg.beta_slow <= 0.0
    {
        inference_tensor::bail!("YaRN beta values must be finite and positive");
    }

    let freq_extra = (0..cfg.head_dim)
        .step_by(2)
        .map(|i| 1f32 / cfg.base.powf(i as f32 / cfg.head_dim as f32))
        .collect::<Vec<_>>();
    let freq_inter = (0..cfg.head_dim)
        .step_by(2)
        .map(|i| 1f32 / (cfg.factor * cfg.base.powf(i as f32 / cfg.head_dim as f32)))
        .collect::<Vec<_>>();
    let freq_len = freq_extra.len();
    let freq_extra = Tensor::from_vec(freq_extra, freq_len, device)?;
    let freq_inter = Tensor::from_vec(freq_inter, freq_len, device)?;
    let (low, high) = DeepSeekV2RotaryEmbedding::yarn_find_correction_range(
        cfg.beta_fast,
        cfg.beta_slow,
        cfg.head_dim,
        cfg.base,
        cfg.original_max_position_embeddings,
        cfg.truncate,
    );
    let inv_freq_mask =
        (1. - DeepSeekV2RotaryEmbedding::yarn_linear_ramp_mask(low, high, freq_len, device)?)?;
    let inv_freq = freq_inter
        .broadcast_mul(&(1. - &inv_freq_mask)?)?
        .broadcast_add(&freq_extra.broadcast_mul(&inv_freq_mask)?)?;
    let attention_factor = cfg.attention_factor.unwrap_or_else(|| {
        DeepSeekV2RotaryEmbedding::yarn_get_mscale(cfg.factor, cfg.mscale)
            / DeepSeekV2RotaryEmbedding::yarn_get_mscale(cfg.factor, cfg.mscale_all_dim)
    });
    if !attention_factor.is_finite() || attention_factor <= 0.0 {
        inference_tensor::bail!("YaRN attention factor must be finite and positive");
    }
    Ok((inv_freq, attention_factor))
}

// CUDA's flash kernels take the strided rope output as is; the eager kernels want it contiguous
fn post_rope_output(x: Tensor) -> Result<Tensor> {
    if x.device().is_cuda() && crate::utils::using_flash_attn() {
        return Ok(x);
    }
    x.contiguous()
}

pub fn apply_rotary_preselected_qk(
    q: &Tensor,
    k: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    is_gpt_neox: bool,
) -> Result<(Tensor, Tensor)> {
    let (q, k) = inference_quant::rotary::apply_rotary_qk_preselected(q, k, cos, sin, is_gpt_neox)?;
    Ok((post_rope_output(q)?, post_rope_output(k)?))
}

pub fn apply_rotary_qk(
    q: &Tensor,
    k: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    positions: &Tensor,
    is_gpt_neox: bool,
) -> Result<(Tensor, Tensor)> {
    let (q, k) = inference_quant::rotary::apply_rotary_qk(q, k, cos, sin, positions, is_gpt_neox)?;
    Ok((post_rope_output(q)?, post_rope_output(k)?))
}

pub fn apply_rotary_q(
    q: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    positions: &Tensor,
    is_gpt_neox: bool,
) -> Result<Tensor> {
    post_rope_output(inference_quant::rotary::apply_rotary_q(
        q,
        cos,
        sin,
        positions,
        is_gpt_neox,
    )?)
}

fn flatten_mrope_cache(
    cache: &Tensor,
    batch: usize,
    seq_len: usize,
    q: &Tensor,
    name: &'static str,
) -> Result<Tensor> {
    let cache = match cache.dims() {
        [cache_batch, cache_seq, _] if *cache_batch == batch && *cache_seq == seq_len => {
            cache.reshape((batch * seq_len, ()))
        }
        [cache_rows, _] if *cache_rows == seq_len || *cache_rows == batch * seq_len => {
            Ok(cache.clone())
        }
        _ => inference_tensor::bail!(
            "MRoPE {name} shape {:?} is incompatible with q shape {:?}",
            cache.shape(),
            q.shape()
        ),
    }?;
    cache.contiguous()
}

fn flattened_mrope_cache(
    cos: &Tensor,
    sin: &Tensor,
    batch: usize,
    seq_len: usize,
    q: &Tensor,
) -> Result<(Tensor, Tensor)> {
    Ok((
        flatten_mrope_cache(cos, batch, seq_len, q, "cos")?,
        flatten_mrope_cache(sin, batch, seq_len, q, "sin")?,
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn qk_rms_norm_rope(
    q: &Tensor,
    k: &Tensor,
    q_weight: &Tensor,
    k_weight: &Tensor,
    q_eps: f64,
    k_eps: f64,
    cos_cache: &Tensor,
    sin_cache: &Tensor,
    is_gpt_neox: bool,
    positions: &Tensor,
) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    if let Some((q, Some(k))) = crate::ops::try_cuda_qk_rms_norm_rope_positions(
        q,
        Some(k),
        q_weight,
        Some(k_weight),
        q_eps as f32,
        k_eps as f32,
        cos_cache,
        sin_cache,
        positions,
        is_gpt_neox,
    )? {
        return Ok((q, k));
    }

    let q = crate::ops::rms_norm(q, q_weight, q_eps as f32)?;
    let k = crate::ops::rms_norm(k, k_weight, k_eps as f32)?;
    apply_rotary_qk(&q, &k, cos_cache, sin_cache, positions, is_gpt_neox)
}

#[allow(clippy::too_many_arguments)]
pub fn qkv_rms_norm_rope(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    q_weight: &Tensor,
    k_weight: &Tensor,
    v_weight: &Tensor,
    q_eps: f64,
    k_eps: f64,
    v_eps: f64,
    cos_cache: &Tensor,
    sin_cache: &Tensor,
    is_gpt_neox: bool,
    positions: &Tensor,
) -> Result<(Tensor, Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    if let Some((q, k, v)) = crate::ops::try_cuda_qkv_rms_norm_rope_positions(
        q,
        k,
        v,
        q_weight,
        k_weight,
        v_weight,
        q_eps as f32,
        k_eps as f32,
        v_eps as f32,
        cos_cache,
        sin_cache,
        positions,
        is_gpt_neox,
    )? {
        return Ok((q, k, v));
    }
    if q.device().is_vulkan()
        && let Some(fused) =
            inference_tensor::vulkan::qkv_norm_rope(&inference_tensor::vulkan::QkvNormRope {
                q,
                k,
                v,
                q_norm: (q_weight, q_eps as f32),
                k_norm: (k_weight, k_eps as f32),
                v_norm: (v_weight, v_eps as f32),
                cos: cos_cache,
                sin: sin_cache,
                positions,
                is_neox: is_gpt_neox,
            })?
    {
        return Ok(fused);
    }

    let q = crate::ops::rms_norm(q, q_weight, q_eps as f32)?;
    let k = crate::ops::rms_norm(k, k_weight, k_eps as f32)?;
    let v = crate::ops::rms_norm(v, v_weight, v_eps as f32)?;
    let (q, k) = apply_rotary_qk(&q, &k, cos_cache, sin_cache, positions, is_gpt_neox)?;
    Ok((q, k, v))
}

#[allow(clippy::too_many_arguments)]
pub fn q_rms_norm_rope(
    q: &Tensor,
    q_weight: &Tensor,
    q_eps: f64,
    cos_cache: &Tensor,
    sin_cache: &Tensor,
    is_gpt_neox: bool,
    positions: &Tensor,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if let Some((q, None)) = crate::ops::try_cuda_qk_rms_norm_rope_positions(
        q,
        None,
        q_weight,
        None,
        q_eps as f32,
        q_eps as f32,
        cos_cache,
        sin_cache,
        positions,
        is_gpt_neox,
    )? {
        return Ok(q);
    }

    let q = crate::ops::rms_norm(q, q_weight, q_eps as f32)?;
    apply_rotary_q(&q, cos_cache, sin_cache, positions, is_gpt_neox)
}

#[allow(clippy::too_many_arguments)]
pub fn qk_rms_norm_mrope_layout(
    q: &Tensor,
    k: &Tensor,
    q_weight: &Tensor,
    k_weight: &Tensor,
    q_eps: f64,
    k_eps: f64,
    cos: &Tensor,
    sin: &Tensor,
    is_gpt_neox: bool,
    tokens_first: bool,
) -> Result<(Tensor, Tensor)> {
    let (batch, _, seq_len, _) = q.dims4()?;
    let (cos, sin) = flattened_mrope_cache(cos, sin, batch, seq_len, q)?;
    #[cfg(not(feature = "cuda"))]
    let _ = tokens_first;

    #[cfg(feature = "cuda")]
    if let Some((q, Some(k))) = crate::ops::try_cuda_qk_rms_norm_rope(
        q,
        Some(k),
        q_weight,
        Some(k_weight),
        q_eps as f32,
        k_eps as f32,
        &cos,
        &sin,
        is_gpt_neox,
        if tokens_first {
            crate::ops::QkRopeOutputLayout::TokensFirst
        } else {
            crate::ops::QkRopeOutputLayout::HeadsFirst
        },
    )? {
        return if tokens_first {
            Ok((q.transpose(1, 2)?, k.transpose(1, 2)?))
        } else {
            Ok((q, k))
        };
    }

    let q = crate::ops::rms_norm(q, q_weight, q_eps as f32)?;
    let k = crate::ops::rms_norm(k, k_weight, k_eps as f32)?;
    apply_rotary_preselected_qk(&q, &k, &cos, &sin, is_gpt_neox)
}

impl RotaryEmbedding {
    pub fn new(
        base: f32,
        head_dim: usize,
        max_position_embeddings: usize,
        device: &Device,
        is_gpt_neox: bool,
        dtype: DType,
    ) -> Result<Self> {
        let positions = 0..max_position_embeddings;
        Self::over(base, head_dim, positions, device, is_gpt_neox, dtype)
    }

    /// The table of `positions` alone, which `forward` then counts from 0: a stream has no last position to size one for.
    pub fn over(
        base: f32,
        head_dim: usize,
        positions: std::ops::Range<usize>,
        device: &Device,
        is_gpt_neox: bool,
        dtype: DType,
    ) -> Result<Self> {
        let inv_freq: Vec<_> = (0..head_dim)
            .step_by(2)
            .map(|i| 1f32 / base.powf(i as f32 / head_dim as f32))
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), device)?;
        let t = Tensor::arange(positions.start as u32, positions.end as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((positions.len(), 1))?;
        let freqs = t.matmul(&inv_freq)?;
        let sin = freqs.sin()?.to_dtype(dtype)?;
        let cos = freqs.cos()?.to_dtype(dtype)?;

        Ok(Self {
            cos,
            sin,
            is_gpt_neox,
        })
    }

    pub fn new_yarn(
        cfg: &YarnRopeConfig,
        device: &Device,
        is_gpt_neox: bool,
        dtype: DType,
    ) -> Result<Self> {
        let (inv_freq, mscale) = yarn_inv_freq_and_attention_factor(cfg, device)?;
        let inv_freq = inv_freq.reshape((1, cfg.head_dim / 2))?;
        let t = Tensor::arange(0u32, cfg.max_position_embeddings as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((cfg.max_position_embeddings, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        Ok(Self {
            sin: (freqs.sin()? * mscale as f64)?.to_dtype(dtype)?,
            cos: (freqs.cos()? * mscale as f64)?.to_dtype(dtype)?,
            is_gpt_neox,
        })
    }

    pub fn get_cos_sin(&self) -> Result<(Tensor, Tensor)> {
        Ok((self.cos.clone(), self.sin.clone()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_qk_norm(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        q_eps: f64,
        k_eps: f64,
        positions: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        qk_rms_norm_rope(
            q,
            k,
            q_weight,
            k_weight,
            q_eps,
            k_eps,
            &self.cos,
            &self.sin,
            self.is_gpt_neox,
            positions,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_qkv_norm(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        v_weight: &Tensor,
        q_eps: f64,
        k_eps: f64,
        v_eps: f64,
        positions: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        qkv_rms_norm_rope(
            q,
            k,
            v,
            q_weight,
            k_weight,
            v_weight,
            q_eps,
            k_eps,
            v_eps,
            &self.cos,
            &self.sin,
            self.is_gpt_neox,
            positions,
        )
    }

    pub fn forward_q_norm(
        &self,
        q: &Tensor,
        q_weight: &Tensor,
        q_eps: f64,
        positions: &Tensor,
    ) -> Result<Tensor> {
        q_rms_norm_rope(
            q,
            q_weight,
            q_eps,
            &self.cos,
            &self.sin,
            self.is_gpt_neox,
            positions,
        )
    }

    pub fn forward(&self, q: &Tensor, k: &Tensor, positions: &Tensor) -> Result<(Tensor, Tensor)> {
        apply_rotary_qk(q, k, &self.cos, &self.sin, positions, self.is_gpt_neox)
    }

    pub fn forward_q(&self, q: &Tensor, positions: &Tensor) -> Result<Tensor> {
        apply_rotary_q(q, &self.cos, &self.sin, positions, self.is_gpt_neox)
    }

    pub fn new_partial(
        base: f32,
        rot_dim: usize,
        max_position_embeddings: usize,
        device: &Device,
        is_gpt_neox: bool,
        dtype: DType,
    ) -> Result<Self> {
        let inv_freq: Vec<_> = (0..rot_dim)
            .step_by(2)
            .map(|i| 1f32 / base.powf(i as f32 / rot_dim as f32))
            .collect();
        Self::from_inv_freq(
            inv_freq,
            max_position_embeddings,
            device,
            is_gpt_neox,
            dtype,
        )
    }

    /// Rotates the first `2 * inv_freq.len()` features of a head, a pair by each frequency.
    pub fn from_inv_freq(
        inv_freq: Vec<f32>,
        max_position_embeddings: usize,
        device: &Device,
        is_gpt_neox: bool,
        dtype: DType,
    ) -> Result<Self> {
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), device)?;
        let t = Tensor::arange(0u32, max_position_embeddings as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((max_position_embeddings, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        let sin = freqs.sin()?.to_dtype(dtype)?;
        let cos = freqs.cos()?.to_dtype(dtype)?;

        Ok(Self {
            cos,
            sin,
            is_gpt_neox,
        })
    }
}

/// GPT-OSS style rotary embedding with YARN scaling support.
/// Uses chunked/GPT-NeoX style rotation and applies attention scaling.
#[derive(Debug, Clone)]
pub struct GptOssRotaryEmbedding {
    rotary: RotaryEmbedding,
}

impl GptOssRotaryEmbedding {
    /// Create a new GPT-OSS rotary embedding with YARN scaling.
    ///
    /// # Arguments
    /// * `base` - Base frequency for RoPE
    /// * `head_dim` - Dimension of each attention head
    /// * `max_position_embeddings` - Maximum sequence length
    /// * `factor` - YARN scaling factor
    /// * `original_max_position_embeddings` - Original max positions before scaling
    /// * `beta_fast` - YARN beta_fast parameter
    /// * `beta_slow` - YARN beta_slow parameter
    /// * `truncate` - Whether to truncate correction dimensions
    /// * `device` - Device to create tensors on
    /// * `dtype` - Data type for the embeddings
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        base: f64,
        head_dim: usize,
        max_position_embeddings: usize,
        factor: f64,
        original_max_position_embeddings: usize,
        beta_fast: f64,
        beta_slow: f64,
        truncate: bool,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let dim = head_dim;

        // Compute attention scale: 0.1 * ln(factor) + 1.0 for YARN
        let attention_scale = (0.1 * factor.ln() + 1.0) as f32;

        // Helper: find correction dimension based on number of rotations
        // HF: (dim * log(max_pos / (num_rotations * 2 * pi))) / (2 * log(base))
        let find_correction_dim = |num_rotations: f64| -> f64 {
            (dim as f64
                * (original_max_position_embeddings as f64
                    / (num_rotations * 2.0 * std::f64::consts::PI))
                    .ln())
                / (2.0 * base.ln())
        };

        // Find correction range based on beta_fast and beta_slow
        let mut low = find_correction_dim(beta_fast);
        let mut high = find_correction_dim(beta_slow);
        if truncate {
            low = low.floor();
            high = high.ceil();
        }
        low = low.max(0.0);
        high = high.min((dim - 1) as f64);

        // Compute base inverse frequencies
        let half_dim = dim / 2;
        let inv_freq_extrapolation: Vec<f64> = (0..dim)
            .step_by(2)
            .map(|i| 1.0 / base.powf(i as f64 / dim as f64))
            .collect();
        let inv_freq_interpolation: Vec<f64> =
            inv_freq_extrapolation.iter().map(|f| f / factor).collect();

        // Linear ramp factor over dimension indices
        let inv_freq: Vec<f64> = (0..half_dim)
            .map(|i| {
                let range = if (high - low).abs() < 0.001 {
                    0.001
                } else {
                    high - low
                };
                let linear = (i as f64 - low) / range;
                let ramp = linear.clamp(0.0, 1.0);
                inv_freq_interpolation[i] * ramp + inv_freq_extrapolation[i] * (1.0 - ramp)
            })
            .collect();

        let inv_freq_len = inv_freq.len();
        let inv_freq_tensor = Tensor::from_vec(
            inv_freq.iter().map(|&x| x as f32).collect::<Vec<_>>(),
            (1, inv_freq_len),
            device,
        )?;

        let t = Tensor::arange(0u32, max_position_embeddings as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((max_position_embeddings, 1))?;

        let freqs = t.matmul(&inv_freq_tensor)?;

        // Apply attention scale to sin/cos (matches HF transformers behavior)
        let sin = (freqs.sin()? * attention_scale as f64)?.to_dtype(dtype)?;
        let cos = (freqs.cos()? * attention_scale as f64)?.to_dtype(dtype)?;

        Ok(Self {
            rotary: RotaryEmbedding {
                cos,
                sin,
                is_gpt_neox: true,
            },
        })
    }

    pub fn forward(&self, q: &Tensor, k: &Tensor, positions: &Tensor) -> Result<(Tensor, Tensor)> {
        self.rotary.forward(q, k, positions)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, inference_json::FromJson, Serialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Activation {
    #[default]
    #[serde(alias = "gelu")]
    Gelu,
    #[serde(alias = "gelu_new", alias = "gelu_fast")]
    NewGelu,
    Relu,
    Relu2,
    /// `relu(c tanh(x / c))^2` over the cap `c` (NemoChonk).
    SoftcapRelu2(f64),
    Relu6,
    Silu,
    Sigmoid,
    HardSigmoid,
    Swiglu,
    Swish,
    HardSwish,
    Elu(f64),
    LeakyRelu(f64),
    #[serde(alias = "gelu_pytorch_tanh")]
    GeluPytorchTanh,
    // transformers' ACT2FN name
    #[serde(alias = "quick_gelu")]
    QuickGelu,
    /// A GLU's `g tanh(a / g) sigmoid(a) * u tanh(b / u)` over its gate `a` and up `b`, the caps `(g, u)`: it needs both
    /// halves (`crate::ops::mul_and_act`), so it is not a unary activation
    SoftcapSilu(f64, f64),
    /// A GLU's `silu(min(a, g)) * clamp(b, -u, u)` over its gate `a` and up `b`, the caps `(g, u)`: needs both halves.
    ClampedSilu(f64, f64),
    /// OpenAI-style SwiGLU `(clamp(b, -limit, limit) + 1) * g * sigmoid(g * alpha)` with `g = min(a, limit)`.
    SwigluOai(f64, f64),
}

impl Activation {
    /// `silu(min(a, limit)) * clamp(b, -limit, limit)` (DeepSeek-V4).
    pub fn silu_of_clamped(limit: f64) -> Self {
        Self::ClampedSilu(limit, limit)
    }

    /// `min(silu(a), limit) * clamp(b, -limit, limit)` (Step-3.5), SiLU being monotone past zero.
    pub fn clamp_of_silu(limit: f64) -> Self {
        let mut gate = limit + 1.;
        for _ in 0..SILU_INVERSE_STEPS {
            let sigmoid = 1. / (1. + (-gate).exp());
            let slope = sigmoid * (1. + gate * (1. - sigmoid));
            gate -= (gate * sigmoid - limit) / slope;
        }
        Self::ClampedSilu(gate, limit)
    }
}

impl Activation {
    /// The soft cap on what a squared ReLU squares, `None` within for no cap; `None` for any other activation.
    pub fn squared_relu_cap(self) -> Option<Option<f32>> {
        match self {
            Self::Relu2 => Some(None),
            Self::SoftcapRelu2(cap) => Some(Some(cap as f32)),
            _ => None,
        }
    }
}

impl Module for Activation {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Gelu => xs.gelu_erf(),
            // https://github.com/huggingface/transformers/blob/12f043eaeaabfef6f6efea411d98e6f6d3c094b7/src/transformers/activations.py#L49-L78
            Self::NewGelu => xs.gelu(),
            Self::Relu => xs.relu(),
            Self::Relu2 => inference_tensor::nn::ops::relu_sqr(xs),
            &Self::SoftcapRelu2(cap) => {
                inference_tensor::nn::ops::relu_sqr(&((xs / cap)?.tanh()? * cap)?)
            }
            Self::Relu6 => xs.clamp(0f32, 6f32),
            Self::Silu => xs.silu(),
            Self::Sigmoid => inference_tensor::nn::ops::sigmoid(xs),
            Self::HardSigmoid => inference_tensor::nn::ops::hard_sigmoid(xs),
            Self::Swiglu => inference_tensor::nn::ops::swiglu(xs),
            Self::Swish => xs * inference_tensor::nn::ops::sigmoid(xs)?,
            Self::HardSwish => xs * inference_tensor::nn::ops::hard_sigmoid(xs)?,
            &Self::Elu(alpha) => xs.elu(alpha),
            &Self::LeakyRelu(negative_slope) => {
                inference_tensor::nn::ops::leaky_relu(xs, negative_slope)
            }
            Self::GeluPytorchTanh => xs.gelu(),
            Self::QuickGelu => xs * inference_tensor::nn::ops::sigmoid(&(xs * 1.702f64)?),
            Self::SoftcapSilu(..) | Self::ClampedSilu(..) | Self::SwigluOai(..) => {
                inference_tensor::bail!("this GLU activation needs its up half")
            }
        }
    }
}

impl TryInto<inference_tensor::nn::Activation> for Activation {
    type Error = inference_tensor::Error;

    fn try_into(self) -> Result<inference_tensor::nn::Activation> {
        match self {
            Self::Gelu => Ok(inference_tensor::nn::Activation::Gelu),
            Self::Relu => Ok(inference_tensor::nn::Activation::Relu),
            Self::Silu => Ok(inference_tensor::nn::Activation::Silu),
            Self::NewGelu => Ok(inference_tensor::nn::Activation::NewGelu),
            Self::Relu2 => Ok(inference_tensor::nn::Activation::Relu2),
            Self::Relu6 => Ok(inference_tensor::nn::Activation::Relu6),
            Self::Sigmoid => Ok(inference_tensor::nn::Activation::Sigmoid),
            Self::HardSigmoid => Ok(inference_tensor::nn::Activation::HardSigmoid),
            Self::Swiglu => Ok(inference_tensor::nn::Activation::Swiglu),
            Self::Swish => Ok(inference_tensor::nn::Activation::Swish),
            Self::HardSwish => Ok(inference_tensor::nn::Activation::HardSwish),
            Self::Elu(x) => Ok(inference_tensor::nn::Activation::Elu(x)),
            Self::LeakyRelu(x) => Ok(inference_tensor::nn::Activation::LeakyRelu(x)),
            Self::GeluPytorchTanh => Ok(inference_tensor::nn::Activation::GeluPytorchTanh),
            Self::QuickGelu
            | Self::SoftcapRelu2(..)
            | Self::SoftcapSilu(..)
            | Self::ClampedSilu(..)
            | Self::SwigluOai(..) => {
                inference_tensor::bail!("No mapping to inference_tensor::nn for {self:?}")
            }
        }
    }
}

#[cfg(test)]
mod activation_tests {
    use super::*;

    #[test]
    fn clamps_after_silu() {
        for limit in [0.25, 7., 16.] {
            let Activation::ClampedSilu(gate, up) = Activation::clamp_of_silu(limit) else {
                unreachable!()
            };
            assert_eq!(up, limit);
            assert!(
                (gate / (1. + (-gate).exp()) - limit).abs() < 1e-12,
                "{limit}: {gate}"
            );
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv3dConfig {
    pub padding: usize,
    pub stride: usize,
    pub dilation: usize,
    pub groups: usize,
}

impl Default for Conv3dConfig {
    fn default() -> Self {
        Self {
            padding: 0,
            stride: 1,
            dilation: 1,
            groups: 1,
        }
    }
}

pub struct Conv3dNoBias {
    // the kernel as one (in * t * h * w, out) matrix, the layer's only copy of its weight
    flat: Tensor,
    in_channels: usize,
    kernel: [usize; 3],
    cfg: Conv2dConfig,
}

impl Conv3dNoBias {
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_sizes: [usize; 3],
        cfg: Conv3dConfig,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let expected_shape = (
            out_channels,
            in_channels / cfg.groups,
            kernel_sizes[0],
            kernel_sizes[1],
            kernel_sizes[2],
        );
        // MLX format has channels-last: (out, temporal, h, w, in)
        // PyTorch format has channels-first: (out, in, temporal, h, w)
        let mlx_shape = (
            out_channels,
            kernel_sizes[0],
            kernel_sizes[1],
            kernel_sizes[2],
            in_channels / cfg.groups,
        );
        let ws = if vb.contains_tensor("weight") {
            // Try to load with expected shape first, if it fails try MLX shape and permute
            match vb.get(expected_shape, "weight") {
                Ok(ws) => ws,
                Err(_) => {
                    // Try MLX format and permute from (out, t, h, w, in) to (out, in, t, h, w)
                    let ws = vb.get(mlx_shape, "weight")?;
                    ws.permute((0, 4, 1, 2, 3))?
                }
            }
        } else {
            vb.get(expected_shape, "weight")?
        };

        Ok(Self {
            flat: ws.flatten_from(1)?.t()?.contiguous()?,
            in_channels: in_channels / cfg.groups,
            kernel: kernel_sizes,
            cfg: Conv2dConfig {
                padding: cfg.padding,
                stride: cfg.stride,
                dilation: cfg.dilation,
                groups: cfg.groups,
            },
        })
    }

    pub fn weight(&self) -> Result<Tensor> {
        let [t, h, w] = self.kernel;
        let out = self.flat.dim(1)?;
        self.flat
            .t()?
            .contiguous()?
            .reshape((out, self.in_channels, t, h, w))
    }
}

impl Module for Conv3dNoBias {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (n, c, t, h, w) = xs.dims5()?;
        let plain = self.cfg.padding == 0 && self.cfg.groups == 1 && self.cfg.dilation == 1;
        // one kernel position (a ViT's patch embedding): a single matmul, rounded once, not after each temporal half
        if plain && [t, h, w] == self.kernel {
            let out = self.flat.dim(1)?;
            return xs
                .reshape((n, c * t * h * w))?
                .matmul(&self.flat)?
                .reshape((n, out, 1, 1, 1));
        }
        // otherwise a conv2d per temporal slice, as conv3d is slow on CUDA
        // https://github.com/pytorch/pytorch/issues/139066
        let ws = self.weight()?;
        let slice = |i: usize| -> Result<Tensor> {
            let conv = Conv2d::new(ws.i((.., .., i, .., ..))?.contiguous()?, None, self.cfg);
            Convolution.forward_2d(&conv, &xs.i((.., .., i, .., ..))?)
        };
        (slice(0)? + slice(1)?)?.unsqueeze(2)
    }
}

pub trait TensorInfExtend {
    fn is_inf(&self) -> Result<Self>
    where
        Self: Sized;
    fn any(&self) -> Result<bool>;
}

impl TensorInfExtend for Tensor {
    fn is_inf(&self) -> Result<Self> {
        self.broadcast_eq(&Tensor::new(f32::INFINITY, self.device())?.to_dtype(self.dtype())?)
    }

    fn any(&self) -> Result<bool> {
        let sum = self.sum_all()?;
        match self.dtype() {
            DType::U8 => Ok(sum.to_scalar::<u8>()? == 0),
            DType::U32 => Ok(sum.to_scalar::<u32>()? == 0),
            DType::I16 => Ok(sum.to_scalar::<i16>()? == 0),
            DType::I32 => Ok(sum.to_scalar::<i32>()? == 0),
            DType::I64 => Ok(sum.to_scalar::<i64>()? == 0),
            DType::F16 => Ok(sum.to_scalar::<half::f16>()? == half::f16::from_f32_const(0.)),
            DType::BF16 => Ok(sum.to_scalar::<half::bf16>()? == half::bf16::from_f32_const(0.)),
            DType::F32 => Ok(sum.to_scalar::<f32>()? == 0.),
            DType::F64 => Ok(sum.to_scalar::<f64>()? == 0.),
            DType::F8E4M3 => Ok(sum.to_scalar::<F8E4M3>()? == F8E4M3::ZERO),
            DType::F4 | DType::F6E3M2 | DType::F6E2M3 | DType::F8E8M0 | _ => {
                inference_tensor::bail!("dtype {:?} is not supported with .any", self.dtype())
            }
        }
    }
}

pub fn clamp_for_f16(xs: &Tensor) -> Result<Tensor> {
    let mut max = match xs.dtype() {
        DType::U8 => u8::MAX as f32 - 1000.,
        DType::U32 => u32::MAX as f32 - 1000.,
        DType::I16 => i16::MAX as f32 - 1000.,
        DType::I32 => i32::MAX as f32 - 1000.,
        DType::I64 => i64::MAX as f32 - 1000.,
        DType::F16 => half::f16::MAX.to_f32_const() - 1000.,
        DType::BF16 => half::bf16::MAX.to_f32_const() - 1000.,
        DType::F32 => f32::MAX - 1000.,
        DType::F64 => f64::MAX as f32 - 1000.,
        DType::F8E4M3 => F8E4M3::MAX.to_f32() - 1000.,
        DType::F4 | DType::F6E3M2 | DType::F6E2M3 | DType::F8E8M0 | _ => {
            inference_tensor::bail!("dtype {:?} is not supported with clamp_for_f16", xs.dtype())
        }
    };
    if xs.is_inf()?.any()? {
        max -= 1000.;
    }
    xs.clamp(-max, max)
}

pub struct FloatInfo {
    /// Minimum representable value.
    pub min: f64,
    /// Maximum representable value.
    pub max: f64,
    /// The difference between 1.0 and the next smallest representable float larger than 1.0.
    pub eps: f64,
    pub dtype: DType,
}

pub trait GetFloatInfo {
    fn finfo(&self) -> Result<FloatInfo>;
}

impl GetFloatInfo for DType {
    fn finfo(&self) -> Result<FloatInfo> {
        let finfo = match self {
            Self::BF16 => FloatInfo {
                min: bf16::MIN.to_f64(),
                max: bf16::MAX.to_f64(),
                eps: bf16::EPSILON.to_f64(),
                dtype: DType::BF16,
            },
            Self::F16 => FloatInfo {
                min: f16::MIN.to_f64(),
                max: f16::MAX.to_f64(),
                eps: f16::EPSILON.to_f64(),
                dtype: DType::F16,
            },
            Self::F32 => FloatInfo {
                min: f32::MIN as f64,
                max: f32::MAX as f64,
                eps: f32::EPSILON as f64,
                dtype: DType::F32,
            },
            Self::F64 => FloatInfo {
                min: f64::MIN,
                max: f64::MAX,
                eps: f64::EPSILON,
                dtype: DType::F64,
            },
            Self::F8E4M3 => FloatInfo {
                min: F8E4M3::MIN.to_f64(),
                max: F8E4M3::MAX.to_f64(),
                eps: F8E4M3::EPSILON.to_f64(),
                dtype: DType::F8E4M3,
            },
            other => {
                inference_tensor::bail!("Expected a float type for `GetFloatInfo`, got {other:?}");
            }
        };
        Ok(finfo)
    }
}

#[derive(Clone)]
pub struct Mlp {
    pub gate: Arc<dyn QuantMethod>,
    pub up: Arc<dyn QuantMethod>,
    pub down: Arc<dyn QuantMethod>,
    merged_gate_up: Option<crate::ops::MergedDenseProjection>,
    act: Activation,
    swiglu_clamp: Option<f64>,
    has_bias: bool,
    params: Vec<usize>,
}

impl Mlp {
    pub fn new(
        vb: ShardedVarBuilder,
        hidden_size: usize,
        intermediate_size: usize,
        quantization_config: &Option<QuantizedConfig>,
        hidden_act: Activation,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Self> {
        Self::new_with_bias(
            vb,
            hidden_size,
            intermediate_size,
            quantization_config,
            hidden_act,
            false,
            comm,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_bias(
        vb: ShardedVarBuilder,
        hidden_size: usize,
        intermediate_size: usize,
        quantization_config: &Option<QuantizedConfig>,
        hidden_act: Activation,
        bias: bool,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Self> {
        Self::build(
            vb,
            hidden_size,
            intermediate_size,
            quantization_config,
            hidden_act,
            bias,
            crate::moe::ExpertProjNames::DEFAULT,
            comm,
        )
    }

    /// As [`Mlp::new_with_bias`], with the gate, up and down projections under the checkpoint's own names.
    #[allow(clippy::too_many_arguments)]
    pub fn new_named(
        vb: ShardedVarBuilder,
        hidden_size: usize,
        intermediate_size: usize,
        quantization_config: &Option<QuantizedConfig>,
        hidden_act: Activation,
        bias: bool,
        names: crate::moe::ExpertProjNames,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Self> {
        Self::build(
            vb,
            hidden_size,
            intermediate_size,
            quantization_config,
            hidden_act,
            bias,
            names,
            comm,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        vb: ShardedVarBuilder,
        hidden_size: usize,
        intermediate_size: usize,
        quantization_config: &Option<QuantizedConfig>,
        hidden_act: Activation,
        bias: bool,
        names: crate::moe::ExpertProjNames,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Self> {
        let packed = ColumnParallelLayer::new_packed(
            hidden_size,
            &[intermediate_size, intermediate_size],
            &[names.gate, names.up],
            quantization_config,
            bias,
            comm,
            None,
            vb.clone(),
        )?;
        let (gate, up, merged_gate_up) = match &packed {
            Some(group) => (
                group.constituents[0].clone(),
                group.constituents[1].clone(),
                Some(crate::ops::MergedDenseProjection::from_packed(group)),
            ),
            None => (
                ColumnParallelLayer::new(
                    hidden_size,
                    intermediate_size,
                    quantization_config,
                    bias,
                    comm,
                    vb.pp(names.gate),
                )?,
                ColumnParallelLayer::new(
                    hidden_size,
                    intermediate_size,
                    quantization_config,
                    bias,
                    comm,
                    vb.pp(names.up),
                )?,
                None,
            ),
        };

        Ok(Self {
            gate,
            up,
            down: RowParallelLayer::new(
                intermediate_size,
                hidden_size,
                quantization_config,
                bias,
                comm,
                vb.pp(names.down),
            )?,
            merged_gate_up,
            act: hidden_act,
            swiglu_clamp: None,
            has_bias: bias,
            params: vec![hidden_size, intermediate_size],
        })
    }

    pub fn new_merged(
        vb: ShardedVarBuilder,
        hidden_size: usize,
        intermediate_size: usize,
        chunks: usize,
        quantization_config: &Option<QuantizedConfig>,
        hidden_act: Activation,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Self> {
        Self::new_merged_named(
            vb,
            hidden_size,
            intermediate_size,
            chunks,
            quantization_config,
            hidden_act,
            "gate_up_proj",
            "down_proj",
            comm,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_merged_named(
        vb: ShardedVarBuilder,
        hidden_size: usize,
        intermediate_size: usize,
        chunks: usize,
        quantization_config: &Option<QuantizedConfig>,
        hidden_act: Activation,
        gate_up_name: &'static str,
        down_name: &'static str,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Self> {
        assert!(chunks == 2, "Only gate_up_proj merge is supported!");
        let packed = ColumnParallelLayer::new_packed_from_fused(
            hidden_size,
            intermediate_size * 2,
            2,
            quantization_config,
            comm,
            vb.pp(gate_up_name),
        )?;
        let (gate, up, merged_gate_up) = match &packed {
            Some(group) => (
                group.constituents[0].clone(),
                group.constituents[1].clone(),
                Some(crate::ops::MergedDenseProjection::from_packed(group)),
            ),
            None => {
                let gate_up_projs = ColumnParallelLayer::new_merged(
                    hidden_size,
                    intermediate_size * 2,
                    2,
                    quantization_config,
                    false,
                    comm,
                    vb.pp(gate_up_name),
                )?;
                (
                    gate_up_projs[0].to_owned(),
                    gate_up_projs[1].to_owned(),
                    None,
                )
            }
        };

        Ok(Self {
            gate,
            up,
            down: RowParallelLayer::new(
                intermediate_size,
                hidden_size,
                quantization_config,
                false,
                comm,
                vb.pp(down_name),
            )?,
            merged_gate_up,
            act: hidden_act,
            swiglu_clamp: None,
            has_bias: false,
            params: vec![hidden_size, intermediate_size],
        })
    }

    pub fn replicate(
        params: &[usize],
        vb: ShardedVarBuilder,
        act: Activation,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Self> {
        Self::new(vb, params[0], params[1], &None, act, comm)
    }

    pub fn with_swiglu_clamp(mut self, limit: Option<f64>) -> Self {
        self.swiglu_clamp = limit.filter(|&v| v > 0.0);
        self
    }

    fn forward_gate_up(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor> {
        let (gate_clamped, up_clamped);
        let (gate, up) = if let Some(limit) = self.swiglu_clamp {
            gate_clamped = gate.minimum(limit)?;
            up_clamped = up.clamp(-limit, limit)?;
            (&gate_clamped, &up_clamped)
        } else {
            (gate, up)
        };
        if let Some(output) =
            crate::ops::try_fused_gated_projection(gate, up, self.act, &*self.down)?
        {
            return Ok(output);
        }
        let inter = crate::ops::mul_and_act(gate, up, self.act)?;
        self.down.forward(&inter)
    }

    fn forward_packed_gate_up(&self, gate_up: Tensor) -> Result<Tensor> {
        let split_size = gate_up.dim(D::Minus1)? / 2;
        if self.swiglu_clamp.is_some() {
            let gate = gate_up.narrow(D::Minus1, 0, split_size)?;
            let up = gate_up.narrow(D::Minus1, split_size, split_size)?;
            return self.forward_gate_up(&gate, &up);
        }
        match crate::ops::try_fused_split_glu_quantized_forward(
            &gate_up,
            split_size,
            self.act,
            &*self.down,
        )? {
            Some(output) => Ok(output),
            _ => {
                let inter = crate::ops::split_mul_and_act(&gate_up, split_size, self.act)?;
                self.down.forward(&inter)
            }
        }
    }

    pub fn activation_quantization_scheme_for(
        &self,
        xs: &Tensor,
    ) -> Option<ActivationQuantizationScheme> {
        if let Some(merged_gate_up) = &self.merged_gate_up {
            return merged_gate_up.activation_quantization_scheme_for(xs);
        }
        let scheme = self.gate.activation_quantization_scheme_for(xs)?;
        (self.up.activation_quantization_scheme_for(xs) == Some(scheme)).then_some(scheme)
    }

    pub fn preferred_activation_scale_layout_for(
        &self,
        xs: &Tensor,
    ) -> Option<ActivationScaleLayout> {
        if let Some(merged_gate_up) = &self.merged_gate_up {
            return merged_gate_up.preferred_activation_scale_layout_for(xs);
        }
        let layout = self.gate.preferred_activation_scale_layout_for(xs)?;
        (self.up.preferred_activation_scale_layout_for(xs) == Some(layout)).then_some(layout)
    }

    pub fn forward_quantized(&self, activation: &QuantizedActivation) -> Result<Tensor> {
        if let Some(merged_gate_up) = &self.merged_gate_up {
            let gate_up = merged_gate_up.forward_quantized_packed(activation)?;
            return self.forward_packed_gate_up(gate_up);
        }
        let gate = self.gate.forward_quantized(activation)?;
        let up = self.up.forward_quantized(activation)?;
        self.forward_gate_up(&gate, &up)
    }

    pub fn forward_with_add_rms_norm(
        &self,
        branch: &Tensor,
        residual: &Tensor,
        norm: &GemmaRmsNorm,
    ) -> Result<(Tensor, Tensor)> {
        let layout = self.preferred_activation_scale_layout_for(branch);
        if let Some(layout @ ActivationScaleLayout::GroupMajor { .. }) = layout {
            let scheme = self
                .activation_quantization_scheme_for(branch)
                .expect("activation scale layout requires a quantization scheme");
            let fused = inference_quant::fused_add_rms_norm_quantized(
                branch,
                residual,
                norm.weight(),
                norm.eps() as f32,
                scheme,
                layout,
            )?;
            let (residual, activation) = fused.into_parts();
            let output = self.forward_quantized(&activation)?;
            Ok((residual, output))
        } else {
            let (residual, normalized) = norm.forward_add_rms_norm(branch, residual)?;
            let output = self.forward(&normalized)?;
            Ok((residual, output))
        }
    }

    /// Computes `down(act(gate(xs)) * up(xs))` in F32 without overflowing F16, keeping `down`'s
    /// weights in F16 by per-row rescaling the F32 gated intermediate before `down` and restoring
    /// the scale in F32 afterwards.
    pub fn forward_f16_wide(&self, xs: &Tensor) -> Result<Option<Tensor>> {
        if xs.dtype() != DType::F16 || self.has_bias {
            return Ok(None);
        }
        let (gate, up) = if let Some(merged_gate_up) = &self.merged_gate_up {
            match merged_gate_up.forward_packed(xs)? {
                Some(gate_up) => {
                    let split = gate_up.dim(D::Minus1)? / 2;
                    (
                        gate_up.narrow(D::Minus1, 0, split)?,
                        gate_up.narrow(D::Minus1, split, split)?,
                    )
                }
                None => {
                    let mut gate_up = merged_gate_up.forward(xs)?.into_iter();
                    (gate_up.next().unwrap(), gate_up.next().unwrap())
                }
            }
        } else {
            inference_quant::with_shared_input(|| {
                Ok((self.gate.forward(xs)?, self.up.forward(xs)?))
            })?
        };
        let (mut gate, mut up) = (gate.to_dtype(DType::F32)?, up.to_dtype(DType::F32)?);
        if let Some(limit) = self.swiglu_clamp {
            gate = gate.minimum(limit)?;
            up = up.clamp(-limit, limit)?;
        }
        let inter = (self.act.forward(&gate)? * up)?;
        // Cap each row's peak entering F16 `down` so the matmul cannot exceed f16::MAX (65504).
        const F16_DOWN_CAP: f64 = 32.0;
        let scale = (inter.abs()?.max_keepdim(D::Minus1)? / F16_DOWN_CAP)?.maximum(1.0f64)?;
        let inter_f16 = inter.broadcast_div(&scale)?.to_dtype(DType::F16)?;
        let out_f32 = self
            .down
            .forward(&inter_f16)?
            .to_dtype(DType::F32)?
            .broadcast_mul(&scale)?;
        Ok(Some(out_f32))
    }

    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let res = if let Some(merged_gate_up) = &self.merged_gate_up {
            match merged_gate_up.forward_packed(xs)? {
                Some(gate_up) => self.forward_packed_gate_up(gate_up)?,
                _ => {
                    let mut gate_up = merged_gate_up.forward(xs)?.into_iter();
                    let gate = gate_up.next().unwrap();
                    let up = gate_up.next().unwrap();
                    self.forward_gate_up(&gate, &up)?
                }
            }
        } else if self.swiglu_clamp.is_some() {
            let gate = self.gate.forward(xs)?;
            let up = self.up.forward(xs)?;
            self.forward_gate_up(&gate, &up)?
        } else {
            crate::ops::quantized_ffn(xs, &*self.gate, &*self.up, &*self.down, self.act)?
        };
        Ok(res)
    }
}

impl AnyMoeTrainableLayer for Mlp {}

impl MlpLayer for Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let res = self.forward(xs)?;
        Ok(res)
    }
    fn forward_f16_wide(&self, xs: &Tensor) -> Result<Option<Tensor>> {
        self.forward_f16_wide(xs)
    }
    fn clone(&self) -> Box<dyn MlpLayer> {
        Box::new(Clone::clone(self))
    }
    fn get_params(&self) -> &[usize] {
        &self.params
    }
    fn hidden_act(&self) -> Activation {
        self.act
    }
    // gate, up, down; or gate_up, down when the checkpoint fuses gate and up
    fn new_added_delta(&self, mut deltas: Vec<Option<Tensor>>) -> Result<Box<dyn MlpLayer>> {
        if let [gate_up, down] = &mut deltas[..] {
            let (gate, up) = match gate_up.take() {
                Some(delta) => {
                    let half = delta.dim(0)? / 2;
                    (
                        Some(delta.narrow(0, 0, half)?),
                        Some(delta.narrow(0, half, half)?),
                    )
                }
                None => (None, None),
            };
            deltas = vec![gate, up, down.take()];
        }
        let gate = if let Some(ref delta) = deltas[0] {
            self.gate.add_delta_w(delta)?
        } else {
            self.gate.clone()
        };
        let up = if let Some(ref delta) = deltas[1] {
            self.up.add_delta_w(delta)?
        } else {
            self.up.clone()
        };
        let down = if let Some(ref delta) = deltas[2] {
            self.down.add_delta_w(delta)?
        } else {
            self.down.clone()
        };

        Ok(Box::new(Self {
            gate,
            up,
            down,
            // Delta-modified copies no longer alias the packed weight; run the projections separately
            merged_gate_up: None,
            act: self.act,
            swiglu_clamp: self.swiglu_clamp,
            has_bias: self.has_bias,
            params: self.params.clone(),
        }))
    }

    fn dtype_device(&self) -> (DType, Device) {
        self.gate.dtype_and_device()
    }
}

/// A gated MLP over one replicated `gate_up_proj`, split into gate then up after a single matmul.
#[derive(Clone)]
pub struct FusedGateUpMlp {
    gate_up: Arc<dyn QuantMethod>,
    down: Arc<dyn QuantMethod>,
    act: Activation,
    params: Vec<usize>,
}

impl FusedGateUpMlp {
    /// `linear` builds each unbiased projection from (in, out, its weights).
    pub fn new(
        vb: ShardedVarBuilder,
        hidden_size: usize,
        intermediate_size: usize,
        act: Activation,
        linear: impl Fn(usize, usize, ShardedVarBuilder) -> Result<Arc<dyn QuantMethod>>,
    ) -> Result<Self> {
        Self::new_named(
            vb,
            hidden_size,
            intermediate_size,
            act,
            "gate_up_proj",
            "down_proj",
            linear,
        )
    }

    pub fn new_named(
        vb: ShardedVarBuilder,
        hidden_size: usize,
        intermediate_size: usize,
        act: Activation,
        gate_up_name: &'static str,
        down_name: &'static str,
        linear: impl Fn(usize, usize, ShardedVarBuilder) -> Result<Arc<dyn QuantMethod>>,
    ) -> Result<Self> {
        Ok(Self {
            gate_up: linear(hidden_size, 2 * intermediate_size, vb.pp(gate_up_name))?,
            down: linear(intermediate_size, hidden_size, vb.pp(down_name))?,
            act,
            params: vec![hidden_size, intermediate_size],
        })
    }
}

impl AnyMoeTrainableLayer for FusedGateUpMlp {}

impl MlpLayer for FusedGateUpMlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let gate_up = self.gate_up.forward(xs)?;
        let xs = crate::ops::split_mul_and_act(&gate_up, self.params[1], self.act)?;
        self.down.forward(&xs)
    }
    fn clone(&self) -> Box<dyn MlpLayer> {
        Box::new(Clone::clone(self))
    }
    fn get_params(&self) -> &[usize] {
        &self.params
    }
    fn hidden_act(&self) -> Activation {
        self.act
    }
    // gate_up, down
    fn new_added_delta(&self, deltas: Vec<Option<Tensor>>) -> Result<Box<dyn MlpLayer>> {
        let added = |layer: &Arc<dyn QuantMethod>, delta: &Option<Tensor>| match delta {
            Some(delta) => layer.add_delta_w(delta),
            None => Ok(layer.clone()),
        };
        Ok(Box::new(Self {
            gate_up: added(&self.gate_up, &deltas[0])?,
            down: added(&self.down, &deltas[1])?,
            act: self.act,
            params: self.params.clone(),
        }))
    }
    fn dtype_device(&self) -> (DType, Device) {
        self.gate_up.dtype_and_device()
    }
}

/// An ungated MLP, `down(act(up(x)))`, with its projections named by the AnyMoE targets.
#[derive(Clone)]
pub struct PlainMlp {
    up: Arc<dyn QuantMethod>,
    down: Arc<dyn QuantMethod>,
    act: Activation,
    /// In place of `act`.
    xielu: Option<XIelu>,
    params: Vec<usize>,
}

impl PlainMlp {
    /// `params` is `[hidden_size, intermediate_size]`, as [`MlpLayer::get_params`] reports it.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vb: ShardedVarBuilder,
        params: &[usize],
        projections: &[AnyMoeLoraTarget; 2],
        bias: bool,
        quantization_config: &Option<QuantizedConfig>,
        act: Activation,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Self> {
        let (hidden_size, intermediate_size) = (params[0], params[1]);
        let [up, down] = projections;
        Ok(Self {
            up: ColumnParallelLayer::new(
                hidden_size,
                intermediate_size,
                quantization_config,
                bias,
                comm,
                vb.pp(up.name),
            )?,
            down: RowParallelLayer::new(
                intermediate_size,
                hidden_size,
                quantization_config,
                bias,
                comm,
                vb.pp(down.name),
            )?,
            act,
            xielu: None,
            params: params.to_vec(),
        })
    }

    pub fn with_xielu(mut self, xielu: Option<XIelu>) -> Self {
        self.xielu = xielu;
        self
    }
}

impl AnyMoeTrainableLayer for PlainMlp {}

impl MlpLayer for PlainMlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let up = self.up.forward(xs)?;
        self.down.forward(&match &self.xielu {
            Some(xielu) => xielu.forward(&up)?,
            None => up.apply(&self.act)?,
        })
    }
    fn clone(&self) -> Box<dyn MlpLayer> {
        Box::new(Clone::clone(self))
    }
    fn get_params(&self) -> &[usize] {
        &self.params
    }
    fn hidden_act(&self) -> Activation {
        self.act
    }
    // up, down
    fn new_added_delta(&self, deltas: Vec<Option<Tensor>>) -> Result<Box<dyn MlpLayer>> {
        let added = |layer: &Arc<dyn QuantMethod>, delta: &Option<Tensor>| match delta {
            Some(delta) => layer.add_delta_w(delta),
            None => Ok(layer.clone()),
        };
        Ok(Box::new(Self {
            up: added(&self.up, &deltas[0])?,
            down: added(&self.down, &deltas[1])?,
            act: self.act,
            xielu: self.xielu,
            params: self.params.clone(),
        }))
    }
    fn dtype_device(&self) -> (DType, Device) {
        self.up.dtype_and_device()
    }
    fn add_residual(&self, uvb: &crate::utils::unvarbuilder::UnVarBuilder) {
        if let Some(xielu) = &self.xielu {
            xielu.add_residual(uvb);
        }
    }
}

pub struct AvgPool2d {
    kernel_size: usize,
    stride: usize,
}

impl AvgPool2d {
    pub fn new(kernel_size: usize, stride: usize) -> Self {
        Self {
            kernel_size,
            stride,
        }
    }

    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        xs.avg_pool2d_with_stride(self.kernel_size, self.stride)
    }
}

/// Applies 2D reflection padding to a tensor of shape (N, C, H, W).
///
/// The `padding` argument is a 4-tuple (pad_left, pad_right, pad_top, pad_bottom).
/// For left padding, it reflects the values from column 1 up to pad_left (in reverse order);
/// for right padding, it reflects from the second-to-last column backwards, and similarly for
/// vertical (height) padding.
pub struct ReflectionPad2d {
    padding: (usize, usize, usize, usize),
}

impl ReflectionPad2d {
    pub fn new(padding: (usize, usize, usize, usize)) -> Self {
        Self { padding }
    }
}

impl Module for ReflectionPad2d {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (pad_left, pad_right, pad_top, pad_bottom) = self.padding;

        let (_n, _c, h, w) = xs.dims4()?;

        // Horizontal Padding (along width, axis = 3)
        // For left padding, we reflect columns 1..=pad_left (in reverse order).
        let left_pad = if pad_left > 0 {
            // Create indices: [pad_left, pad_left-1, ..., 1]
            let indices: Vec<i64> = (1..=pad_left as i64).rev().collect();
            Some(xs.index_select(&Tensor::new(indices, &Device::Cpu)?, 3)?)
        } else {
            None
        };

        // For right padding, we reflect from the right side (excluding the last column).
        let right_pad = if pad_right > 0 {
            // For pad_right == 2, generate indices: [w-2, w-3, ... , w-1-pad_right]
            let start = w as i64 - 2;
            let indices: Vec<i64> = (0..pad_right as i64).map(|i| start - i).collect();
            Some(xs.index_select(&Tensor::new(indices, &Device::Cpu)?, 3)?)
        } else {
            None
        };

        // Concatenate horizontally (along width, dim=3)
        let x_padded_width = match (left_pad, right_pad) {
            (Some(l), Some(r)) => Tensor::cat(&[l, xs.clone(), r], 3)?,
            (Some(l), None) => Tensor::cat(&[l, xs.clone()], 3)?,
            (None, Some(r)) => Tensor::cat(&[xs.clone(), r], 3)?,
            (None, None) => xs.clone(),
        };

        // Vertical Padding (along height, axis = 2)
        // For top padding, reflect rows 1..=pad_top (in reverse order)
        let top_pad = if pad_top > 0 {
            let indices: Vec<i64> = (1..=pad_top as i64).rev().collect();
            Some(x_padded_width.index_select(&Tensor::new(indices, &Device::Cpu)?, 2)?)
        } else {
            None
        };

        // For bottom padding, reflect from the bottom (excluding the last row)
        let bottom_pad = if pad_bottom > 0 {
            let start = h as i64 - 2;
            let indices: Vec<i64> = (0..pad_bottom as i64).map(|i| start - i).collect();
            Some(x_padded_width.index_select(&Tensor::new(indices, &Device::Cpu)?, 2)?)
        } else {
            None
        };

        // Concatenate vertically (along height, dim=2)
        let x_padded = match (top_pad, bottom_pad) {
            (Some(t), Some(b)) => Tensor::cat(&[t, x_padded_width, b], 2)?,
            (Some(t), None) => Tensor::cat(&[t, x_padded_width], 2)?,
            (None, Some(b)) => Tensor::cat(&[x_padded_width, b], 2)?,
            (None, None) => x_padded_width,
        };

        Ok(x_padded)
    }
}

pub struct ScaledEmbedding {
    scale: f64,
    pub embedding: Tensor,
}

impl ScaledEmbedding {
    pub fn new(scale: f64, embedding: Embedding) -> Self {
        Self {
            scale,
            embedding: embedding.embeddings().clone(),
        }
    }

    pub fn embeddings(&self) -> &Tensor {
        &self.embedding
    }
}

impl Module for ScaledEmbedding {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let embedding = Embedding::new(self.embedding.clone(), self.embedding.dim(D::Minus1)?);
        xs.apply(&embedding)? * self.scale
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Activation, Qwen3VLRotaryEmbedding, YarnRopeConfig, contains_tensor_or_weight_source_with,
        use_legacy_tied_uqff_head, yarn_inv_freq_and_attention_factor,
    };
    use inference_tensor::{DType, Device, Tensor};
    use std::collections::HashSet;

    #[test]
    fn rope_output_is_contiguous_off_cuda() -> inference_tensor::Result<()> {
        let strided = Tensor::zeros((1, 2, 3, 4), DType::F32, &Device::Cpu)?.transpose(1, 2)?;
        assert!(!strided.is_contiguous());
        assert!(super::post_rope_output(strided)?.is_contiguous());
        Ok(())
    }

    #[test]
    fn activations_parse_by_their_transformers_names() {
        for (name, act) in [
            ("quick_gelu", Activation::QuickGelu),
            ("quickgelu", Activation::QuickGelu),
            ("gelu_pytorch_tanh", Activation::GeluPytorchTanh),
            ("silu", Activation::Silu),
        ] {
            let parsed: Activation = serde_json::from_str(&format!("\"{name}\"")).unwrap();
            assert_eq!(parsed, act, "{name}");
        }
    }

    #[test]
    fn legacy_tied_uqff_head_is_only_used_without_a_packed_embedding() {
        let embedding = "model.embed_tokens.weight";
        let lm_head = "lm_head.weight";

        for (names, expected) in [
            (HashSet::from([lm_head]), true),
            (HashSet::from([embedding, lm_head]), false),
            (HashSet::from([embedding]), false),
            (HashSet::new(), false),
        ] {
            assert_eq!(
                use_legacy_tied_uqff_head("model.embed_tokens", "lm_head", |name| {
                    names.contains(name)
                }),
                expected
            );
        }
    }

    #[test]
    fn tensor_presence_checks_residual_and_prefixed_weight_source_names() {
        assert!(contains_tensor_or_weight_source_with(
            true,
            "model",
            "embed_tokens.weight",
            |_| false,
        ));
        assert!(contains_tensor_or_weight_source_with(
            false,
            "model",
            "embed_tokens.weight",
            |name| name == "model.embed_tokens.weight",
        ));
        assert!(!contains_tensor_or_weight_source_with(
            false,
            "model",
            "embed_tokens.weight",
            |name| name == "embed_tokens.weight",
        ));
    }

    #[test]
    fn qwen_mrope_yarn_factor_one_matches_default() -> inference_tensor::Result<()> {
        let device = Device::Cpu;
        let sections = vec![1, 1, 2];
        let default = Qwen3VLRotaryEmbedding::new(10_000.0, 8, &device, sections.clone())?;
        let yarn = Qwen3VLRotaryEmbedding::new_yarn(
            &YarnRopeConfig {
                base: 10_000.0,
                head_dim: 8,
                max_position_embeddings: 128,
                original_max_position_embeddings: 128,
                factor: 1.0,
                beta_fast: 32.0,
                beta_slow: 1.0,
                mscale: 1.0,
                mscale_all_dim: 0.0,
                attention_factor: None,
                truncate: true,
            },
            &device,
            sections,
        )?;
        let position_ids =
            Tensor::from_vec(vec![0u32, 1, 2, 0, 1, 2, 0, 1, 2], (3, 1, 3), &device)?;
        let (default_cos, default_sin) = default.compute_cos_sin(&position_ids, DType::F32)?;
        let (yarn_cos, yarn_sin) = yarn.compute_cos_sin(&position_ids, DType::F32)?;
        for (default, yarn) in default_cos
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .zip(yarn_cos.flatten_all()?.to_vec1::<f32>()?)
        {
            assert!((default - yarn).abs() < 1e-6);
        }
        for (default, yarn) in default_sin
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .zip(yarn_sin.flatten_all()?.to_vec1::<f32>()?)
        {
            assert!((default - yarn).abs() < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn qwen_text_rope_matches_repeated_mrope() -> inference_tensor::Result<()> {
        let device = Device::Cpu;
        let rope = Qwen3VLRotaryEmbedding::new_yarn(
            &YarnRopeConfig {
                base: 10_000.0,
                head_dim: 8,
                max_position_embeddings: 512,
                original_max_position_embeddings: 128,
                factor: 4.0,
                beta_fast: 32.0,
                beta_slow: 1.0,
                mscale: 1.0,
                mscale_all_dim: 0.0,
                attention_factor: None,
                truncate: true,
            },
            &device,
            vec![1, 1, 2],
        )?;
        let text_positions = Tensor::from_vec(vec![0u32, 1, 2, 17, 31, 63], (2, 3), &device)?;
        let repeated_positions = text_positions.unsqueeze(0)?.repeat((3, 1, 1))?;
        let (expected_cos, expected_sin) = rope.compute_cos_sin(&repeated_positions, DType::F32)?;
        let (actual_cos, actual_sin) = rope.compute_text_cos_sin(&text_positions, DType::F32)?;

        assert_eq!(actual_cos.dims(), &[2, 3, 4]);
        assert_eq!(actual_sin.dims(), &[2, 3, 4]);
        for (expected, actual) in expected_cos
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .zip(actual_cos.flatten_all()?.to_vec1::<f32>()?)
        {
            assert!((expected - actual).abs() < 1e-5);
        }
        for (expected, actual) in expected_sin
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .zip(actual_sin.flatten_all()?.to_vec1::<f32>()?)
        {
            assert!((expected - actual).abs() < 1e-5);
        }
        Ok(())
    }

    // the cuBLASLt bias and GELU epilogues against matmul + broadcast add + tanh GELU
    #[cfg(feature = "cuda")]
    #[test]
    fn fused_linear_bias_gelu_matches_the_unfused_layer() -> inference_tensor::Result<()> {
        use inference_tensor::Module;
        // bf16 output rounding, relative to the largest output
        const FUSED_LINEAR_TOLERANCE: f32 = 0.02;
        skip_without_cuda!();
        let device = Device::new_cuda(0)?;
        let (rows, d_in, d_out) = (300, 1152, 4304);
        let rand = |shape: (usize, usize)| {
            Tensor::randn(0f32, 0.05, shape, &device)?.to_dtype(DType::BF16)
        };
        let linear = inference_tensor::nn::Linear::new(
            rand((d_out, d_in))?,
            Some(Tensor::randn(0f32, 0.5, d_out, &device)?.to_dtype(DType::BF16)?),
        );
        let xs = Tensor::randn(0f32, 1., (rows, d_in), &device)?.to_dtype(DType::BF16)?;
        inference_quant::cublaslt::maybe_init_cublas_lt_wrapper(device.clone());
        assert!(
            inference_quant::cublaslt::CUBLASLT_CONTROLLER
                .get_for_device(&device)
                .is_some(),
            "the fused path needs cuBLASLt"
        );
        for gelu in [false, true] {
            let fused = super::linear_bias_gelu(&linear, &xs, gelu)?.to_dtype(DType::F32)?;
            let reference = linear.forward(&xs)?;
            let reference =
                if gelu { reference.gelu()? } else { reference }.to_dtype(DType::F32)?;
            assert_eq!(fused.dims(), [rows, d_out]);
            let diff = (fused - &reference)?.abs()?.max_all()?.to_scalar::<f32>()?;
            let scale = reference.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(
                diff <= FUSED_LINEAR_TOLERANCE * scale,
                "gelu {gelu}: max diff {diff} of {scale}"
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn qwen_cuda_text_rope_matches_repeated_mrope() -> inference_tensor::Result<()> {
        skip_without_cuda!();
        let device = Device::new_cuda(0)?;
        let rope = Qwen3VLRotaryEmbedding::new_yarn(
            &YarnRopeConfig {
                base: 10_000_000.0,
                head_dim: 128,
                max_position_embeddings: 1_000_000,
                original_max_position_embeddings: 262_144,
                factor: 4.0,
                beta_fast: 32.0,
                beta_slow: 1.0,
                mscale: 1.0,
                mscale_all_dim: 0.0,
                attention_factor: None,
                truncate: true,
            },
            &device,
            vec![11, 11, 42],
        )?;
        let text_positions = Tensor::from_vec(
            vec![0u32, 63, 65_535, 100_000, 500_000, 890_000],
            (2, 3),
            &device,
        )?;
        let repeated_positions = text_positions.unsqueeze(0)?.repeat((3, 1, 1))?;
        for (dtype, tolerance) in [(DType::F32, 2e-3f32), (DType::BF16, 2e-2f32)] {
            let (expected_cos, expected_sin) = rope.compute_cos_sin(&repeated_positions, dtype)?;
            let (actual_cos, actual_sin) = rope.compute_text_cos_sin(&text_positions, dtype)?;
            device.synchronize()?;
            for (expected, actual) in expected_cos
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .zip(
                    actual_cos
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?,
                )
            {
                assert!((expected - actual).abs() < tolerance);
            }
            for (expected, actual) in expected_sin
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .zip(
                    actual_sin
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?,
                )
            {
                assert!((expected - actual).abs() < tolerance);
            }
        }
        Ok(())
    }

    #[test]
    fn yarn_uses_hf_default_attention_factor() -> inference_tensor::Result<()> {
        let (_, attention_factor) = yarn_inv_freq_and_attention_factor(
            &YarnRopeConfig {
                base: 10_000.0,
                head_dim: 8,
                max_position_embeddings: 512,
                original_max_position_embeddings: 128,
                factor: 4.0,
                beta_fast: 32.0,
                beta_slow: 1.0,
                mscale: 1.0,
                mscale_all_dim: 0.0,
                attention_factor: None,
                truncate: true,
            },
            &Device::Cpu,
        )?;
        let expected = 1.0 + 0.1 * 4.0f32.ln();
        assert!((attention_factor - expected).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn untruncated_yarn_ramps_between_whole_frequencies() -> inference_tensor::Result<()> {
        let third = |truncate| -> inference_tensor::Result<f32> {
            let cfg = YarnRopeConfig {
                base: 1_000_000.0,
                head_dim: 32,
                max_position_embeddings: 4096,
                original_max_position_embeddings: 512,
                factor: 8.0,
                beta_fast: 32.0,
                beta_slow: 1.0,
                mscale: 1.0,
                mscale_all_dim: 0.0,
                attention_factor: None,
                truncate,
            };
            let (inv_freq, _) = yarn_inv_freq_and_attention_factor(&cfg, &Device::Cpu)?;
            inv_freq.get(2)?.to_scalar::<f32>()
        };
        // the ramp runs from 1.083 to 5.096, or from 1 to 6
        assert!((third(false)? - 0.142_259_7).abs() < 1e-6);
        assert!((third(true)? - 0.146_708_1).abs() < 1e-6);
        Ok(())
    }
}
