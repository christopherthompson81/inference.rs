#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use crate::paged_attention::PagedAttentionInputMetadata;
use std::{
    collections::HashMap,
    ops::Range,
    sync::{Arc, Mutex},
};

use inference_quant::{
    ColumnParallelLayer, Convolution, QuantMethod, QuantizedConfig, ReplicatedLayer,
    RowParallelLayer, ShardedVarBuilder,
};
use inference_tensor::nn::{Conv1d, Conv1dConfig, Linear};
use inference_tensor::{D, DType, Device, Module, Result, Tensor};
use serde::Serialize;

use crate::gdn::RecurrentBatchKind;
use crate::kv_cache::EitherCache;
use crate::kv_cache::KvCache;
use crate::model::ForwardMaskCache;
use crate::model::IsqModel;
use crate::model::ModelForwardContext;
use crate::model::NormalLoadingMetadata;
use crate::model::{LayerStream, NormalModel, StreamedLayer};
use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, FlashParams, SdpaParams},
    decoder::{GateAct, GateShape, LoadedGate, OutputGate},
    device_map::{DeviceMappedMask, DeviceMapper, DummyDeviceMapper},
    kv_cache::{
        HybridCache, HybridCacheConfig, HybridLayerCache, HybridLayerType, RecurrentLayerConfig,
    },
    layers::masker::{CausalMaskConfig, NotACache, PastKvLenCache},
    layers::{
        self, Activation, CausalMasker, RmsNorm, RotaryEmbedding, Sdpa,
        embedding_with_legacy_tied_uqff,
    },
    moe::{MoEExperts, MoEExpertsConfig},
    paged_attention::{
        AttentionImplementation, HybridPagedKvCacheConfig, ModelConfigLike, ModelConfigMetadata,
        PagedAttention,
    },
    serde_default_fn,
    utils::{progress::NiceProgressBar, unvarbuilder::UnVarBuilder},
};

serde_default_fn!(bool, default_true, true);
serde_default_fn!(bool, default_false, false);
serde_default_fn!(usize, default_vocab_size, 65536);
serde_default_fn!(usize, default_hidden_size, 1024);
serde_default_fn!(usize, default_intermediate_size, 2560);
serde_default_fn!(usize, default_num_hidden_layers, 14);
serde_default_fn!(usize, default_num_attention_heads, 16);
serde_default_fn!(usize, default_num_key_value_heads, 8);
serde_default_fn!(usize, default_max_position_embeddings, 128000);
serde_default_fn!(usize, default_conv_l_cache, 3);
serde_default_fn!(usize, default_block_multiple_of, 256);
serde_default_fn!(usize, default_moe_intermediate_size, 1792);
serde_default_fn!(usize, default_num_dense_layers, 2);
serde_default_fn!(usize, default_num_experts, 32);
serde_default_fn!(usize, default_num_experts_per_tok, 4);
serde_default_fn!(f64, default_norm_eps, 1e-5);
serde_default_fn!(f64, default_block_ffn_dim_multiplier, 1.0);
serde_default_fn!(f64, default_rope_theta, 1_000_000.0);
serde_default_fn!(f64, default_routed_scaling_factor, 1.0);

const KV_SEQ_DIM: usize = 2;
const LFM3_MODEL_TYPE: &str = "lfm3";
pub(crate) const POST_OPERATOR_NORM: &str = "post_operator_norm";
pub(crate) const POST_FFN_NORM: &str = "post_ffn_norm";
const LFM3_CLASS: &str = "Lfm3ForCausalLM";
// a GGUF's divisors of LFM3's full-attention frequencies, huge where the head does not rotate
const ROPE_FREQS: &str = "rope_freqs.weight";

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct RopeParameters {
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub rope_type: String,
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
}

/// LFM2's one RoPE, or LFM3's two by layer type.
#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct LayerRopeParameters {
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub rope_type: String,
    #[serde(default)]
    pub full_attention: Option<RopeParameters>,
    #[serde(default)]
    pub sliding_attention: Option<RopeParameters>,
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct Config {
    #[serde(default)]
    pub model_type: Option<String>,
    /// null in a config that sits in another one
    #[serde(default)]
    pub architectures: Option<Vec<String>>,
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default)]
    pub block_ff_dim: Option<usize>,
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_num_key_value_heads")]
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub use_sandwich_norm: bool,
    /// whether the full-attention layers see only what came before; the sliding ones and the convolutions always do
    #[serde(default = "default_true")]
    pub is_causal: bool,
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f64,
    #[serde(default)]
    pub rope_parameters: Option<LayerRopeParameters>,
    /// where configs older than `rope_parameters` keep it
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default = "default_false")]
    pub conv_bias: bool,
    #[serde(default = "default_conv_l_cache", rename = "conv_L_cache")]
    pub conv_l_cache: usize,
    #[serde(default = "default_block_multiple_of")]
    pub block_multiple_of: usize,
    #[serde(default = "default_block_ffn_dim_multiplier")]
    pub block_ffn_dim_multiplier: f64,
    #[serde(default = "default_true")]
    pub block_auto_adjust_ff_dim: bool,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub tie_embedding: Option<bool>,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default)]
    pub full_attn_idxs: Option<Vec<usize>>,
    #[serde(default = "default_moe_intermediate_size")]
    pub moe_intermediate_size: usize,
    #[serde(default = "default_num_dense_layers")]
    pub num_dense_layers: usize,
    #[serde(default = "default_num_experts")]
    pub num_experts: usize,
    #[serde(default = "default_num_experts_per_tok")]
    pub num_experts_per_tok: usize,
    #[serde(default = "default_true")]
    pub use_expert_bias: bool,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_routed_scaling_factor")]
    pub routed_scaling_factor: f64,
    pub quantization_config: Option<QuantizedConfig>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayerType {
    Attention,
    SlidingAttention,
    Conv,
}

/// The attention's tensors that LFM3 renamed.
struct AttentionNames {
    out_proj: &'static str,
    q_norm: &'static str,
    k_norm: &'static str,
}

const LFM2_ATTENTION: AttentionNames = AttentionNames {
    out_proj: "out_proj",
    q_norm: "q_layernorm",
    k_norm: "k_layernorm",
};
const LFM3_ATTENTION: AttentionNames = AttentionNames {
    out_proj: "o_proj",
    q_norm: "q_norm",
    k_norm: "k_norm",
};
const LFM3_GATE: OutputGate = OutputGate {
    proj: "gate_proj",
    act: GateAct::Sigmoid,
    per_head: true,
    bias: None,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeedForwardType {
    Dense,
    Moe,
}

impl Config {
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    fn is_class(&self, class: &str) -> bool {
        self.architectures
            .iter()
            .flatten()
            .any(|name| name == class)
    }

    pub fn is_lfm3(&self) -> bool {
        self.model_type.as_deref() == Some(LFM3_MODEL_TYPE) || self.is_class(LFM3_CLASS)
    }

    fn attention_names(&self) -> &'static AttentionNames {
        match self.is_lfm3() {
            true => &LFM3_ATTENTION,
            false => &LFM2_ATTENTION,
        }
    }

    pub fn intermediate_size(&self) -> usize {
        if self.is_moe() || self.is_lfm3() {
            return self.intermediate_size;
        }
        let mut intermediate_size = self.block_ff_dim.unwrap_or(self.intermediate_size);
        if self.block_auto_adjust_ff_dim {
            intermediate_size = 2 * intermediate_size / 3;
            intermediate_size = (self.block_ffn_dim_multiplier * intermediate_size as f64) as usize;
            intermediate_size =
                self.block_multiple_of * intermediate_size.div_ceil(self.block_multiple_of);
        }
        intermediate_size
    }

    pub fn rope_theta(&self) -> f32 {
        self.rope_parameters
            .as_ref()
            .and_then(|rope| rope.rope_theta)
            .or(self.rope_theta)
            .unwrap_or_else(default_rope_theta) as f32
    }

    /// The RoPE base of the layers of this type.
    pub(crate) fn layer_rope_theta(&self, layer_type: LayerType) -> f32 {
        self.rope(layer_type)
            .map_or_else(|_| self.rope_theta(), |rope| rope.rope_theta as f32)
    }

    /// The part of each head that RoPE turns in the layers of this type.
    pub(crate) fn rotated(&self, layer_type: LayerType) -> f64 {
        self.rope(layer_type)
            .ok()
            .and_then(|rope| rope.partial_rotary_factor)
            .unwrap_or(1.0)
    }

    /// The RoPE of the layers of this type.
    fn rope(&self, layer_type: LayerType) -> Result<RopeParameters> {
        let layered = self
            .rope_parameters
            .as_ref()
            .and_then(|rope| match layer_type {
                LayerType::SlidingAttention => rope.sliding_attention.clone(),
                _ => rope.full_attention.clone(),
            });
        let rope = match layered {
            Some(rope) => rope,
            None if self.is_lfm3() => {
                inference_tensor::bail!(
                    "LFM3 has no `rope_parameters` for its {layer_type:?} layers"
                )
            }
            None => RopeParameters {
                rope_theta: self.rope_theta().into(),
                rope_type: match &self.rope_parameters {
                    Some(rope) => rope.rope_type.clone(),
                    None => String::new(),
                },
                partial_rotary_factor: None,
            },
        };
        if !matches!(rope.rope_type.as_str(), "" | "default") {
            inference_tensor::bail!("LFM rope type `{}` is not supported", rope.rope_type);
        }
        Ok(rope)
    }

    /// The RoPE of the layers of this type, none for a convolution. `freqs` is a GGUF's `ROPE_FREQS`.
    fn rotary(
        &self,
        layer_type: LayerType,
        freqs: Option<&Tensor>,
        device: &Device,
        is_gptx: bool,
        dtype: DType,
    ) -> Result<Option<Arc<RotaryEmbedding>>> {
        if layer_type == LayerType::Conv {
            return Ok(None);
        }
        let factors = freqs
            .filter(|_| layer_type == LayerType::Attention)
            .map(Tensor::to_vec1::<f32>)
            .transpose()?;
        let rope = RotaryEmbedding::from_inv_freq(
            inv_freq(&self.rope(layer_type)?, self.head_dim(), factors.as_deref()),
            self.max_position_embeddings,
            device,
            is_gptx,
            dtype,
        )?;
        Ok(Some(Arc::new(rope)))
    }

    /// Each layer's attention window, `None` where it attends its whole context or is a convolution.
    pub fn layer_windows(&self) -> Vec<Option<usize>> {
        self.layer_types()
            .into_iter()
            .map(|layer_type| match layer_type {
                LayerType::SlidingAttention => self.sliding_window,
                _ => None,
            })
            .collect()
    }

    /// What each layer's weights take, the linears packed by `weight_pack_factor`.
    pub fn layer_sizes_in_bytes(
        &self,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
    ) -> Vec<usize> {
        let hidden = self.hidden_size;
        let head_dim = self.head_dim();
        let norms = if self.use_sandwich_norm { 4 } else { 2 } * hidden;
        self.layer_types()
            .into_iter()
            .enumerate()
            .map(|(layer_idx, layer_type)| {
                let feed_forward = match self.feed_forward_type(layer_idx) {
                    FeedForwardType::Dense => {
                        3 * hidden * self.intermediate_size() / weight_pack_factor
                    }
                    FeedForwardType::Moe => {
                        let gate = hidden * self.num_experts;
                        let expert_bias = if self.use_expert_bias {
                            self.num_experts
                        } else {
                            0
                        };
                        let experts = 3 * self.num_experts * hidden * self.moe_intermediate_size
                            / weight_pack_factor;
                        gate + expert_bias + experts
                    }
                };
                let operator = match layer_type {
                    LayerType::Attention | LayerType::SlidingAttention => {
                        let q_dim = self.num_attention_heads * head_dim;
                        let kv_dim = self.num_key_value_heads * head_dim;
                        let gate = if self.is_lfm3() {
                            hidden * self.num_attention_heads
                        } else {
                            0
                        };
                        (2 * hidden * (q_dim + kv_dim) + gate) / weight_pack_factor + 2 * head_dim
                    }
                    LayerType::Conv => {
                        let bias = if self.conv_bias { 5 * hidden } else { 0 };
                        4 * hidden * hidden / weight_pack_factor + hidden * self.conv_l_cache + bias
                    }
                };
                (norms + operator + feed_forward) * dtype.size_in_bytes()
            })
            .collect()
    }

    /// The model's shape on one rank.
    pub fn base_config(&self) -> ModelConfigMetadata {
        ModelConfigMetadata {
            max_seq_len: self.max_position_embeddings,
            num_layers: self.num_hidden_layers,
            hidden_size: self.hidden_size,
            num_kv_heads: self.num_key_value_heads,
            num_attn_heads: self.num_attention_heads,
            sliding_window: self.layer_windows().into_iter().flatten().next(),
            k_head_dim: self.head_dim(),
            v_head_dim: self.head_dim(),
            kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
        }
    }

    /// The paged cache's view of `base`: the convolutions keep none.
    pub fn paged_config(&self, base: ModelConfigMetadata) -> HybridPagedKvCacheConfig {
        let paged = self
            .layer_types()
            .into_iter()
            .map(|layer_type| layer_type != LayerType::Conv)
            .collect();
        HybridPagedKvCacheConfig::new(base, paged)
    }

    pub fn tie_word_embeddings(&self) -> bool {
        self.tie_embedding.unwrap_or(self.tie_word_embeddings)
    }

    pub fn layer_types(&self) -> Vec<LayerType> {
        if self.layer_types.is_empty() {
            // older LFM2 configs list attention layers via full_attn_idxs instead of layer_types
            if let Some(full_attn_idxs) = &self.full_attn_idxs {
                return (0..self.num_hidden_layers)
                    .map(|idx| {
                        if full_attn_idxs.contains(&idx) {
                            LayerType::Attention
                        } else {
                            LayerType::Conv
                        }
                    })
                    .collect();
            }
            return vec![LayerType::Attention; self.num_hidden_layers];
        }
        self.layer_types
            .iter()
            .map(|layer_type| match layer_type.as_str() {
                "full_attention" => LayerType::Attention,
                "sliding_attention" => LayerType::SlidingAttention,
                "conv" => LayerType::Conv,
                _ => LayerType::Attention,
            })
            .collect()
    }

    pub fn is_moe(&self) -> bool {
        self.model_type.as_deref() == Some("lfm2_moe") || self.is_class("Lfm2MoeForCausalLM")
    }

    pub fn feed_forward_type(&self, layer_idx: usize) -> FeedForwardType {
        if self.is_moe() && layer_idx >= self.num_dense_layers {
            FeedForwardType::Moe
        } else {
            FeedForwardType::Dense
        }
    }
}

struct Mlp {
    w1: Arc<dyn QuantMethod>,
    w2: Arc<dyn QuantMethod>,
    w3: Arc<dyn QuantMethod>,
}

impl Mlp {
    fn new(
        cfg: &Config,
        vb: ShardedVarBuilder,
        loading_isq: bool,
        mapper: &dyn DeviceMapper,
        layer_idx: usize,
    ) -> Result<Self> {
        let intermediate_size = cfg.intermediate_size();
        let vb = mapper.set_device(layer_idx, vb, loading_isq);
        let w1 = inference_quant::linear_no_bias(
            cfg.hidden_size,
            intermediate_size,
            &cfg.quantization_config,
            vb.pp("w1"),
        )?;
        let w2 = inference_quant::linear_no_bias(
            intermediate_size,
            cfg.hidden_size,
            &cfg.quantization_config,
            vb.pp("w2"),
        )?;
        let w3 = inference_quant::linear_no_bias(
            cfg.hidden_size,
            intermediate_size,
            &cfg.quantization_config,
            vb.pp("w3"),
        )?;
        Ok(Self { w1, w2, w3 })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate = self.w1.forward(x)?.silu()?;
        let up = self.w3.forward(x)?;
        self.w2.forward(&(gate * up)?)
    }
}

struct MoeMlp {
    gate: Linear,
    gate_lora: Option<Arc<inference_quant::LoraSiteHandle>>,
    experts: MoEExperts,
    expert_bias: Option<Tensor>,
    num_experts_per_tok: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
}

impl MoeMlp {
    fn new(
        cfg: &Config,
        vb: ShardedVarBuilder,
        mapper: &dyn DeviceMapper,
        layer_idx: usize,
        loading_isq: bool,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Self> {
        let layer_device = mapper
            .device_for(layer_idx, false)
            .cloned()
            .unwrap_or_else(|| vb.device().clone());
        let gate_vb = vb.pp("gate").set_device(layer_device.clone());
        let gate = layers::linear_no_bias(cfg.hidden_size, cfg.num_experts, gate_vb.clone())?;
        let gate_lora = inference_quant::register_dynamic_lora_site(
            &gate_vb,
            inference_quant::LoraLinearSpec::replicated(cfg.hidden_size, cfg.num_experts),
        )?;
        let expert_bias = if cfg.use_expert_bias {
            Some(
                mapper
                    .set_device(layer_idx, vb.clone(), false)
                    .get((cfg.num_experts,), "expert_bias")?
                    .to_dtype(DType::F32)?,
            )
        } else {
            None
        };
        let moe_cfg = MoEExpertsConfig {
            num_experts: cfg.num_experts,
            num_experts_per_tok: cfg.num_experts_per_tok,
            hidden_size: cfg.hidden_size,
            moe_intermediate_size: cfg.moe_intermediate_size,
            expert_proj_names: crate::moe::ExpertProjNames::MIXTRAL,
            gated: true,
        };
        let experts = MoEExperts::new(
            &moe_cfg,
            vb,
            layer_device,
            comm,
            loading_isq,
            &cfg.quantization_config,
            Activation::Silu,
        )?;

        Ok(Self {
            gate,
            gate_lora,
            experts,
            expert_bias,
            num_experts_per_tok: cfg.num_experts_per_tok,
            norm_topk_prob: cfg.norm_topk_prob,
            routed_scaling_factor: cfg.routed_scaling_factor as f32,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b_size, seq_len, hidden_dim) = xs.dims3()?;
        let xs_flat = xs.reshape(((), hidden_dim))?;
        let router_logits = self.gate.forward(&xs_flat)?;
        let router_logits = match &self.gate_lora {
            Some(site) => inference_quant::apply_dynamic_lora_delta(site, &xs_flat, router_logits)?,
            None => router_logits,
        };
        let topk = crate::ops::moe_router_topk(
            &router_logits,
            crate::ops::MoeRouterTopKConfig {
                top_k: self.num_experts_per_tok,
                score_function: crate::ops::MoeRouterScoreFunction::Sigmoid,
                selected_weight: crate::ops::MoeRouterSelectedWeight::Score,
                renormalize: false,
                norm_min: 0.0,
                output_scale: 1.0,
                logit_clip: None,
            },
            self.expert_bias.as_ref(),
            None,
        )?;
        let mut routing_weights = topk.values;
        if self.norm_topk_prob {
            let denominator = (routing_weights.sum_keepdim(D::Minus1)? + 1e-6)?;
            routing_weights = routing_weights.broadcast_div(&denominator)?;
        }
        if self.routed_scaling_factor != 1.0 {
            routing_weights = (routing_weights * self.routed_scaling_factor as f64)?;
        }

        let ys = self.experts.forward(xs, routing_weights, &topk.indices)?;
        ys.reshape((b_size, seq_len, hidden_dim))
    }

    fn gate(&self) -> &Linear {
        &self.gate
    }
}

enum FeedForward {
    Dense(Mlp),
    Moe(MoeMlp),
}

impl FeedForward {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(mlp) => mlp.forward(xs),
            Self::Moe(moe) => moe.forward(xs),
        }
    }
}

/// The mask of a prompt of `tokens` that ends in `groups`, each of which reads itself and what comes before them all.
fn grouped_sight(tokens: usize, groups: &[usize], dtype: DType, device: &Device) -> Result<Tensor> {
    let shared = tokens
        .checked_sub(groups.iter().sum())
        .ok_or_else(|| inference_tensor::Error::msg("the groups are longer than the prompt"))?;
    let mut mask = vec![0f32; tokens * tokens];
    let mut start = shared;
    for group in groups {
        let end = start + group;
        for row in mask[start * tokens..end * tokens].chunks_exact_mut(tokens) {
            row[shared..start].fill(f32::NEG_INFINITY);
            row[end..].fill(f32::NEG_INFINITY);
        }
        start = end;
    }
    Tensor::from_vec(mask, (tokens, tokens), &Device::Cpu)?
        .to_dtype(dtype)?
        .to_device(device)
}

/// What a layer's tokens may attend to.
#[derive(Clone, Copy)]
struct Sight<'a> {
    mask: &'a AttentionMask,
    /// the pass's own when absent
    flash_params: Option<&'a FlashParams>,
}

struct Attention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    out_proj: Arc<dyn QuantMethod>,
    q_layernorm: RmsNorm,
    k_layernorm: RmsNorm,
    gate: Option<LoadedGate>,
    names: &'static AttentionNames,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_emb: Arc<RotaryEmbedding>,
    paged_attn: Option<PagedAttention>,
    sdpa_params: SdpaParams,
}

impl Attention {
    #[allow(clippy::too_many_arguments)]
    fn new(
        cfg: &Config,
        vb: ShardedVarBuilder,
        mapper: &dyn DeviceMapper,
        layer_idx: usize,
        sliding_window: Option<usize>,
        loading_isq: bool,
        rotary_emb: Arc<RotaryEmbedding>,
        paged_attn: Option<PagedAttention>,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Self> {
        let vb_attn = mapper.set_device(layer_idx, vb.pp("self_attn"), loading_isq);
        let head_dim = cfg.head_dim();
        let names = cfg.attention_names();
        let q_proj = ColumnParallelLayer::new(
            cfg.hidden_size,
            cfg.num_attention_heads * head_dim,
            &cfg.quantization_config,
            false,
            comm,
            vb_attn.pp("q_proj"),
        )?;
        let kv_shard = inference_quant::compute_kv_shard(cfg.num_key_value_heads, head_dim, comm)?;
        let k_proj = ColumnParallelLayer::new_with_shard(
            cfg.hidden_size,
            cfg.num_key_value_heads * head_dim,
            &cfg.quantization_config,
            false,
            comm,
            kv_shard,
            vb_attn.pp("k_proj"),
        )?;
        let v_proj = ColumnParallelLayer::new_with_shard(
            cfg.hidden_size,
            cfg.num_key_value_heads * head_dim,
            &cfg.quantization_config,
            false,
            comm,
            kv_shard,
            vb_attn.pp("v_proj"),
        )?;
        let out_proj = RowParallelLayer::new(
            cfg.num_attention_heads * head_dim,
            cfg.hidden_size,
            &cfg.quantization_config,
            false,
            comm,
            vb_attn.pp(names.out_proj),
        )?;
        let vb_norms = mapper.set_device(layer_idx, vb.pp("self_attn"), false);
        let q_layernorm = RmsNorm::new(head_dim, cfg.norm_eps, vb_norms.pp(names.q_norm))?;
        let k_layernorm = RmsNorm::new(head_dim, cfg.norm_eps, vb_norms.pp(names.k_norm))?;
        let gate = cfg
            .is_lfm3()
            .then(|| {
                let shape = GateShape {
                    input: cfg.hidden_size,
                    heads: cfg.num_attention_heads,
                    head_dim,
                    replicated: false,
                };
                let place = |isq| {
                    if isq {
                        vb_attn.clone()
                    } else {
                        vb_norms.clone()
                    }
                };
                LoadedGate::new(LFM3_GATE, shape, &cfg.quantization_config, comm, place)
            })
            .transpose()?;
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            out_proj,
            q_layernorm,
            k_layernorm,
            gate,
            names,
            num_heads: cfg.num_attention_heads / comm.world_size(),
            num_kv_heads: (cfg.num_key_value_heads / comm.world_size()).max(1),
            head_dim,
            rotary_emb,
            paged_attn,
            sdpa_params: SdpaParams {
                n_kv_groups: inference_quant::compute_n_kv_groups(
                    cfg.num_key_value_heads,
                    cfg.num_attention_heads,
                    comm,
                )?,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window,
                sinks: None,
                chunk: None,
            },
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        sight: Sight<'_>,
        kv_cache: &mut KvCache,
        ctx: &mut ModelForwardContext<'_>,
        layer_idx: usize,
    ) -> Result<Tensor> {
        let (b_sz, seq_len, _) = x.dims3()?;
        let (mut q, mut k, mut v) =
            crate::ops::qkv_projections(x, &*self.q_proj, &*self.k_proj, &*self.v_proj)?;
        (q, k, v) = if seq_len != 1 {
            let q = q
                .reshape((b_sz, seq_len, self.num_heads, self.head_dim))?
                .transpose(1, 2)?;
            let k = k
                .reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?
                .transpose(1, 2)?;
            let v = v
                .reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?
                .transpose(1, 2)?;
            (q, k, v)
        } else {
            let q = q.reshape((b_sz, self.num_heads, seq_len, self.head_dim))?;
            let k = k.reshape((b_sz, self.num_kv_heads, seq_len, self.head_dim))?;
            let v = v.reshape((b_sz, self.num_kv_heads, seq_len, self.head_dim))?;
            (q, k, v)
        };

        let rope_positions = ctx
            .text_positions(q.device(), q.dim(2)?)?
            .ok_or_else(|| inference_tensor::Error::msg("missing RoPE positions"))?;
        (q, k) = self.rotary_emb.forward_qk_norm(
            &q,
            &k,
            self.q_layernorm.weight(),
            self.k_layernorm.weight(),
            self.q_layernorm.eps(),
            self.k_layernorm.eps(),
            rope_positions,
        )?;

        let attention_mask = sight.mask;
        let flash_params = sight.flash_params.unwrap_or(ctx.flash_params());
        let metadata = ctx.paged_layer(layer_idx);
        let y = match &self.paged_attn {
            Some(paged_attn) => match metadata {
                Some(((key_cache, value_cache), input_metadata)) => paged_attn.forward(
                    &q,
                    &k,
                    &v,
                    attention_mask,
                    Some(key_cache),
                    Some(value_cache),
                    input_metadata,
                    &self.sdpa_params,
                    Some(flash_params),
                )?,
                None => {
                    let input_metadata = PagedAttentionInputMetadata::dummy(q.device())?;
                    paged_attn.forward(
                        &q,
                        &k,
                        &v,
                        attention_mask,
                        None,
                        None,
                        &input_metadata,
                        &self.sdpa_params,
                        Some(flash_params),
                    )?
                }
            },
            None => {
                let (k, v) = kv_cache.append(&k, &v)?;
                Sdpa.run_attention(
                    &q,
                    &k,
                    &v,
                    attention_mask,
                    Some(flash_params),
                    &self.sdpa_params,
                )?
            }
        };

        let y = if !matches!(attention_mask, AttentionMask::None) {
            y.transpose(1, 2)?.reshape((b_sz, seq_len, ()))?
        } else {
            y.reshape((b_sz, seq_len, ()))?
        };
        let y = match &self.gate {
            Some(gate) => gate.forward(x, &y)?,
            None => y,
        };
        self.out_proj.forward(&y)
    }
}

/// A short convolution's widths.
pub(crate) struct ShortConvShape<'a> {
    pub hidden_size: usize,
    pub l_cache: usize,
    pub bias: bool,
    pub quantization: &'a Option<QuantizedConfig>,
}

pub(crate) struct ShortConv {
    conv: Conv1d,
    in_proj: Arc<dyn QuantMethod>,
    out_proj: Arc<dyn QuantMethod>,
    l_cache: usize,
}

#[derive(Clone, Copy)]
struct PackedShortConvShape {
    physical_batch: usize,
    physical_tokens: usize,
    hidden_size: usize,
    state_batch: usize,
    state_hidden_size: usize,
    state_cache_len: usize,
    expected_cache_len: usize,
}

fn packed_query_ranges(
    physical_batch: usize,
    physical_tokens: usize,
    query_lens: &[usize],
) -> Result<Vec<Range<usize>>> {
    if physical_batch != 1 {
        inference_tensor::bail!(
            "packed ShortConv requires physical batch size 1, got {}",
            physical_batch
        );
    }
    if query_lens.is_empty() {
        inference_tensor::bail!("packed ShortConv requires at least one logical sequence");
    }
    let mut offset = 0usize;
    let mut ranges = Vec::with_capacity(query_lens.len());
    for (sequence_index, &query_len) in query_lens.iter().enumerate() {
        if query_len == 0 {
            inference_tensor::bail!(
                "packed ShortConv logical sequence {sequence_index} has zero tokens"
            );
        }
        let end = offset.checked_add(query_len).ok_or_else(|| {
            inference_tensor::Error::msg("packed ShortConv query length overflow")
        })?;
        ranges.push(offset..end);
        offset = end;
    }
    if offset != physical_tokens {
        inference_tensor::bail!(
            "packed ShortConv has {offset} logical tokens but {} physical tokens",
            physical_tokens
        );
    }
    Ok(ranges)
}

fn packed_short_conv_ranges(
    shape: PackedShortConvShape,
    query_lens: &[usize],
) -> Result<Vec<Range<usize>>> {
    if shape.state_batch != query_lens.len() {
        inference_tensor::bail!(
            "packed ShortConv has {} recurrent state rows but {} logical sequences",
            shape.state_batch,
            query_lens.len()
        );
    }
    if shape.state_hidden_size != shape.hidden_size {
        inference_tensor::bail!(
            "packed ShortConv hidden size mismatch: tokens have {}, state has {}",
            shape.hidden_size,
            shape.state_hidden_size
        );
    }
    if shape.state_cache_len != shape.expected_cache_len {
        inference_tensor::bail!(
            "packed ShortConv state length mismatch: expected {}, got {}",
            shape.expected_cache_len,
            shape.state_cache_len
        );
    }
    packed_query_ranges(shape.physical_batch, shape.physical_tokens, query_lens)
}

impl ShortConv {
    /// `vb` holds the projections and `vb_conv` the convolution.
    pub(crate) fn new(
        shape: &ShortConvShape<'_>,
        vb: ShardedVarBuilder,
        vb_conv: ShardedVarBuilder,
    ) -> Result<Self> {
        let &ShortConvShape {
            hidden_size,
            l_cache,
            bias,
            quantization,
        } = shape;
        let in_proj = inference_quant::linear_b(
            hidden_size,
            3 * hidden_size,
            bias,
            quantization,
            vb.pp("in_proj"),
        )?;
        let out_proj = inference_quant::linear_b(
            hidden_size,
            hidden_size,
            bias,
            quantization,
            vb.pp("out_proj"),
        )?;
        let conv_cfg = Conv1dConfig {
            padding: l_cache - 1,
            groups: hidden_size,
            ..Default::default()
        };
        let conv = if bias {
            layers::conv1d(hidden_size, hidden_size, l_cache, conv_cfg, vb_conv)?
        } else {
            layers::conv1d_no_bias(hidden_size, hidden_size, l_cache, conv_cfg, vb_conv)?
        };
        Ok(Self {
            conv,
            in_proj,
            out_proj,
            l_cache,
        })
    }

    pub(crate) fn conv(&self) -> &Conv1d {
        &self.conv
    }

    fn prefill_state(&self, bx: &Tensor) -> Result<Tensor> {
        let (batch, hidden, seq_len) = bx.dims3()?;
        if seq_len >= self.l_cache {
            bx.narrow(2, seq_len - self.l_cache, self.l_cache)
        } else {
            let pad = Tensor::zeros(
                (batch, hidden, self.l_cache - seq_len),
                bx.dtype(),
                bx.device(),
            )?;
            Tensor::cat(&[pad, bx.clone()], 2)
        }
    }

    fn prefill_state_from_existing(&self, bx: &Tensor, conv_state: &Tensor) -> Result<Tensor> {
        let seq_len = bx.dim(2)?;
        if seq_len >= self.l_cache {
            bx.narrow(2, seq_len - self.l_cache, self.l_cache)
        } else {
            let kept = conv_state.narrow(2, seq_len, self.l_cache - seq_len)?;
            Tensor::cat(&[kept, bx.clone()], 2)
        }
    }

    fn cached_prefill_conv(&self, bx: &Tensor, conv_state: &mut Tensor) -> Result<Tensor> {
        let seq_len = bx.dim(2)?;
        let combined = Tensor::cat(&[conv_state.clone(), bx.clone()], 2)?;
        let next_state = self.prefill_state_from_existing(bx, conv_state)?;
        *conv_state = next_state;
        Convolution
            .forward_1d(&self.conv, &combined)?
            .narrow(2, self.l_cache, seq_len)
    }

    fn decode_conv(&self, bx: &Tensor, conv_state: &mut Tensor) -> Result<Tensor> {
        let new_col = bx.narrow(2, bx.dim(2)? - 1, 1)?;
        *conv_state = if self.l_cache > 1 {
            let kept = conv_state.narrow(2, 1, self.l_cache - 1)?;
            Tensor::cat(&[kept, new_col], 2)?
        } else {
            new_col
        };
        let weight = self.conv.weight().squeeze(1)?.unsqueeze(0)?;
        let mut conv_out = conv_state.broadcast_mul(&weight)?.sum(D::Minus1)?;
        if let Some(bias) = self.conv.bias() {
            conv_out = conv_out.broadcast_add(&bias.reshape((1, bias.dim(0)?))?)?;
        }
        conv_out.unsqueeze(2)
    }

    pub(crate) fn forward(
        &self,
        x: &Tensor,
        conv_state: &mut Tensor,
        batch_kind: RecurrentBatchKind,
        use_existing_state: bool,
    ) -> Result<Tensor> {
        let (_, seq_len, hidden) = x.dims3()?;
        let projected = self.in_proj.forward(x)?.transpose(1, 2)?;
        let b_proj = projected.narrow(1, 0, hidden)?;
        let c_proj = projected.narrow(1, hidden, hidden)?;
        let x_proj = projected.narrow(1, 2 * hidden, hidden)?;
        let bx = (b_proj * x_proj)?;

        let conv_out = if matches!(batch_kind, RecurrentBatchKind::Decode) && seq_len == 1 {
            self.decode_conv(&bx, conv_state)?
        } else if use_existing_state {
            self.cached_prefill_conv(&bx, conv_state)?
        } else {
            *conv_state = self.prefill_state(&bx)?;
            Convolution
                .forward_1d(&self.conv, &bx)?
                .narrow(2, 0, seq_len)?
        };

        let y = (c_proj * conv_out)?.transpose(1, 2)?.contiguous()?;
        self.out_proj.forward(&y)
    }

    pub(crate) fn forward_packed_prefill(
        &self,
        x: &Tensor,
        conv_state: &mut Tensor,
        query_lens: &[usize],
        use_existing_state: bool,
    ) -> Result<Tensor> {
        let (physical_batch, physical_tokens, hidden_size) = x.dims3()?;
        let (state_batch, state_hidden_size, state_cache_len) = conv_state.dims3()?;
        let ranges = packed_short_conv_ranges(
            PackedShortConvShape {
                physical_batch,
                physical_tokens,
                hidden_size,
                state_batch,
                state_hidden_size,
                state_cache_len,
                expected_cache_len: self.l_cache,
            },
            query_lens,
        )?;
        if x.dtype() != conv_state.dtype() {
            inference_tensor::bail!(
                "packed ShortConv dtype mismatch: tokens are {:?}, state is {:?}",
                x.dtype(),
                conv_state.dtype()
            );
        }
        if !x.device().same_device(conv_state.device()) {
            inference_tensor::bail!("packed ShortConv tokens and state are on different devices");
        }

        let mut outputs = Vec::with_capacity(ranges.len());
        let mut next_states = Vec::with_capacity(ranges.len());
        for (state_index, range) in ranges.into_iter().enumerate() {
            let segment = x.narrow(1, range.start, range.len())?;
            let mut segment_state = conv_state.narrow(0, state_index, 1)?;
            outputs.push(inference_quant::with_lora_execution_row_range(
                range,
                || {
                    self.forward(
                        &segment,
                        &mut segment_state,
                        RecurrentBatchKind::Prefill,
                        use_existing_state,
                    )
                },
            )?);
            next_states.push(segment_state);
        }
        *conv_state = Tensor::cat(&next_states, 0)?;
        Tensor::cat(&outputs, 1)
    }
}

enum LayerImpl {
    Attention(Box<Attention>),
    Conv(ShortConv),
}

struct DecoderLayer {
    layer_impl: LayerImpl,
    feed_forward: FeedForward,
    operator_norm: RmsNorm,
    ffn_norm: RmsNorm,
    // LFM3's norms of what the operator and the feed-forward give
    post_norms: Option<(RmsNorm, RmsNorm)>,
}

impl DecoderLayer {
    #[allow(clippy::too_many_arguments)]
    fn new(
        cfg: &Config,
        layer_type: LayerType,
        vb: ShardedVarBuilder,
        mapper: &dyn DeviceMapper,
        layer_idx: usize,
        loading_isq: bool,
        rotary_emb: Option<Arc<RotaryEmbedding>>,
        paged_attn: Option<PagedAttention>,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Self> {
        let layer_impl = match layer_type {
            LayerType::Attention | LayerType::SlidingAttention => {
                LayerImpl::Attention(Box::new(Attention::new(
                    cfg,
                    vb.clone(),
                    mapper,
                    layer_idx,
                    cfg.sliding_window
                        .filter(|_| layer_type == LayerType::SlidingAttention),
                    loading_isq,
                    rotary_emb.expect("attention layers require RoPE"),
                    paged_attn,
                    comm,
                )?))
            }
            LayerType::Conv => LayerImpl::Conv(ShortConv::new(
                &ShortConvShape {
                    hidden_size: cfg.hidden_size,
                    l_cache: cfg.conv_l_cache,
                    bias: cfg.conv_bias,
                    quantization: &cfg.quantization_config,
                },
                mapper.set_device(layer_idx, vb.pp("conv"), loading_isq),
                mapper.set_device(layer_idx, vb.pp("conv").pp("conv"), false),
            )?),
        };
        let feed_forward = match cfg.feed_forward_type(layer_idx) {
            FeedForwardType::Dense => FeedForward::Dense(Mlp::new(
                cfg,
                vb.pp("feed_forward"),
                loading_isq,
                mapper,
                layer_idx,
            )?),
            FeedForwardType::Moe => FeedForward::Moe(MoeMlp::new(
                cfg,
                vb.pp("feed_forward"),
                mapper,
                layer_idx,
                loading_isq,
                comm,
            )?),
        };
        let norm = |name| {
            let vb = mapper.set_device(layer_idx, vb.pp(name), false);
            RmsNorm::new(cfg.hidden_size, cfg.norm_eps, vb)
        };
        Ok(Self {
            layer_impl,
            feed_forward,
            operator_norm: norm("operator_norm")?,
            ffn_norm: norm("ffn_norm")?,
            post_norms: match cfg.use_sandwich_norm {
                true => Some((norm(POST_OPERATOR_NORM)?, norm(POST_FFN_NORM)?)),
                false => None,
            },
        })
    }

    /// The rest of a layer whose operator gave `out` for `residual`.
    fn finish(&self, out: Tensor, residual: &Tensor) -> Result<Tensor> {
        let out = match &self.post_norms {
            Some((norm, _)) => norm.forward(&out)?,
            None => out,
        };
        let x = (out + residual)?;
        let out = self.feed_forward.forward(&self.ffn_norm.forward(&x)?)?;
        let out = match &self.post_norms {
            Some((_, norm)) => norm.forward(&out)?,
            None => out,
        };
        out + x
    }

    fn forward_attention(
        &self,
        x: &Tensor,
        sight: Sight<'_>,
        kv_cache: &mut KvCache,
        ctx: &mut ModelForwardContext<'_>,
        layer_idx: usize,
    ) -> Result<Tensor> {
        let LayerImpl::Attention(attn) = &self.layer_impl else {
            inference_tensor::bail!("expected attention layer")
        };
        let attn_out = attn.forward(
            &self.operator_norm.forward(x)?,
            sight,
            kv_cache,
            ctx,
            layer_idx,
        )?;
        self.finish(attn_out, x)
    }

    fn forward_conv(
        &self,
        x: &Tensor,
        conv_state: &mut Tensor,
        batch_kind: RecurrentBatchKind,
        use_existing_state: bool,
        packed_query_lens: Option<&[usize]>,
    ) -> Result<Tensor> {
        let LayerImpl::Conv(conv) = &self.layer_impl else {
            inference_tensor::bail!("expected conv layer")
        };
        let normalized = self.operator_norm.forward(x)?;
        let conv_out = if let Some(query_lens) = packed_query_lens {
            if batch_kind != RecurrentBatchKind::Prefill {
                inference_tensor::bail!("packed ShortConv cannot run a decode batch");
            }
            conv.forward_packed_prefill(&normalized, conv_state, query_lens, use_existing_state)?
        } else {
            conv.forward(&normalized, conv_state, batch_kind, use_existing_state)?
        };
        self.finish(conv_out, x)
    }
}

pub struct Model {
    bidirectional_prompt: bool,
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<DecoderLayer>,
    layer_types: Vec<LayerType>,
    embedding_norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    dtype: DType,
    cache: EitherCache,
    device: Device,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
    cfg: ModelConfigMetadata,
    paged_cfg: Arc<HybridPagedKvCacheConfig>,
    sliding_window: Option<usize>,
    rope_freqs: Option<Tensor>,
    max_seq_len: usize,
    rebuild: Rebuild,
}

/// What builds the layers and the head again on a device a converter chooses.
struct Rebuild {
    cfg: Config,
    vb_m: ShardedVarBuilder,
    head_prefix: String,
    is_gptx: bool,
    // the final norm where a streamed run's states are
    device_norm: Mutex<Option<RmsNorm>>,
}

impl Rebuild {
    fn layer(
        &self,
        layer_idx: usize,
        device: &Device,
        vb_m: &ShardedVarBuilder,
        rope_freqs: Option<&Tensor>,
    ) -> Result<LoneLayer> {
        let cfg = &self.cfg;
        let mapper = DummyDeviceMapper::new(device.clone());
        let vb_m = vb_m.clone().set_device(device.clone());
        let layer_type = cfg.layer_types()[layer_idx];
        let before = vb_m.tracker().get().len();
        let layer = DecoderLayer::new(
            cfg,
            layer_type,
            vb_m.pp("layers").pp(layer_idx),
            &mapper,
            layer_idx,
            false,
            cfg.rotary(layer_type, rope_freqs, device, self.is_gptx, vb_m.dtype())?,
            None,
            &mapper.get_comm_for(layer_idx)?,
        )?;
        Ok(LoneLayer {
            layer,
            sliding_window: cfg
                .sliding_window
                .filter(|_| layer_type == LayerType::SlidingAttention),
            modules: vb_m.tracker().get().split_off(before),
        })
    }

    /// The embedding, which is the head where the config ties them, of another checkpoint of the model.
    fn embed_tokens(&self, weights: &ShardedVarBuilder) -> Result<Arc<dyn QuantMethod>> {
        let cfg = &self.cfg;
        embedding_with_legacy_tied_uqff(
            cfg.vocab_size,
            cfg.hidden_size,
            weights.pp(self.vb_m.prefix()).pp("embed_tokens"),
            cfg.tie_word_embeddings()
                .then(|| weights.pp(&self.head_prefix)),
            &cfg.quantization_config,
        )
    }
}

/// A layer run alone over whole sequences, from no state.
struct LoneLayer {
    layer: DecoderLayer,
    sliding_window: Option<usize>,
    modules: Vec<inference_quant::TrackedModule>,
}

impl StreamedLayer for LoneLayer {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (batch, tokens, _) = xs.dims3()?;
        if matches!(self.layer.layer_impl, LayerImpl::Conv(_)) {
            // a prefill from no state only writes it
            let mut state = xs.clone();
            return self.layer.forward_conv(
                xs,
                &mut state,
                RecurrentBatchKind::Prefill,
                false,
                None,
            );
        }
        let ids = Tensor::zeros((batch, tokens), DType::U32, xs.device())?;
        let mask = CausalMasker.make_causal_mask(
            &ids,
            &NotACache,
            xs.dtype(),
            &CausalMaskConfig {
                sliding_window: self.sliding_window,
                ..Default::default()
            },
        )?;
        let mask = DeviceMappedMask::from_single(mask).get(xs.device());
        let (offsets, context_lens, position_ids) = (
            vec![0; batch],
            vec![(0, tokens); batch],
            vec![tokens; batch],
        );
        let flash = FlashParams::empty(true);
        let mut ctx =
            ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
        let mut kv_cache = KvCache::new_normal(KV_SEQ_DIM, tokens, tokens);
        let sight = Sight {
            mask: &mask,
            flash_params: None,
        };
        self.layer
            .forward_attention(xs, sight, &mut kv_cache, &mut ctx, 0)
    }

    fn modules(&self) -> &[inference_quant::TrackedModule] {
        &self.modules
    }
}

/// The first `partial_rotary_factor` of the frequencies over the whole head, and zeros, which rotate nothing;
/// `factors` divides them.
pub(crate) fn inv_freq(
    rope: &RopeParameters,
    head_dim: usize,
    factors: Option<&[f32]>,
) -> Vec<f32> {
    let rotated = (rope.partial_rotary_factor.unwrap_or(1.0) * head_dim as f64) as usize / 2;
    (0..head_dim / 2)
        .map(|pair| {
            if pair >= rotated {
                return 0.0;
            }
            let freq = 1.0 / (rope.rope_theta as f32).powf((2 * pair) as f32 / head_dim as f32);
            freq / factors.map_or(1.0, |factors| factors[pair])
        })
        .collect()
}

impl Model {
    pub fn new(
        cfg: &Config,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        Self::new_inner(
            cfg,
            vb.pp("model"),
            vb.pp("lm_head"),
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )
    }

    pub fn new_inner(
        cfg: &Config,
        vb_m: ShardedVarBuilder,
        vb_lm_head: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        if let Some(quant_cfg) = &cfg.quantization_config {
            tracing::info!(
                "Using {} quantization: {}.",
                quant_cfg.name(),
                quant_cfg.get_bits_name(&vb_m)
            );
        }

        let mapper = normal_loading_metadata.mapper;
        let dtype = vb_m.dtype();
        let head_prefix = vb_lm_head.prefix();
        let embed_tokens = embedding_with_legacy_tied_uqff(
            cfg.vocab_size,
            cfg.hidden_size,
            mapper.set_nm_device(vb_m.pp("embed_tokens"), normal_loading_metadata.loading_isq),
            cfg.tie_word_embeddings().then(|| {
                mapper.set_nm_device(vb_lm_head.clone(), normal_loading_metadata.loading_isq)
            }),
            &cfg.quantization_config,
        )?;
        let embedding_norm = RmsNorm::new(
            cfg.hidden_size,
            cfg.norm_eps,
            mapper.set_nm_device(vb_m.pp("embedding_norm"), false),
        )?;
        let lm_head = if cfg.tie_word_embeddings() {
            embed_tokens.clone()
        } else {
            ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.vocab_size,
                &cfg.quantization_config,
                false,
                mapper.set_nm_device(vb_lm_head, normal_loading_metadata.loading_isq),
            )?
        };

        let layer_types = cfg.layer_types();
        let rope_freqs = vb_m
            .contains_tensor(ROPE_FREQS)
            .then(|| vb_m.get_unchecked_dtype(ROPE_FREQS, DType::F32))
            .transpose()?;
        let mut ropes = HashMap::new();
        for (layer_idx, layer_type) in layer_types.iter().enumerate() {
            let device = mapper
                .device_for(layer_idx, false)
                .unwrap_or(&normal_loading_metadata.real_device);
            if let std::collections::hash_map::Entry::Vacant(entry) =
                ropes.entry((*layer_type, device.location()))
            {
                entry.insert(cfg.rotary(
                    *layer_type,
                    rope_freqs.as_ref(),
                    device,
                    is_gptx,
                    dtype,
                )?);
            }
        }

        let rebuild = Rebuild {
            cfg: cfg.clone(),
            vb_m: vb_m.clone(),
            head_prefix,
            is_gptx,
            device_norm: Mutex::new(None),
        };
        let vb_l = vb_m.pp("layers");
        // a converter streaming the model builds each layer on its device, so the host load builds none
        let built = match crate::decoder::layers_streamed() {
            true => 0,
            false => cfg.num_hidden_layers,
        };
        let layers = NiceProgressBar::<_, 'b'>(
            0..built,
            "Loading repeating layers",
            &normal_loading_metadata.multi_progress,
        )
        .par_iter_if_isq(|layer_idx| {
            let comm = mapper.get_comm_for(layer_idx)?;
            let device = mapper
                .device_for(layer_idx, false)
                .unwrap_or(&normal_loading_metadata.real_device);
            let rotary_emb = ropes
                .get(&(layer_types[layer_idx], device.location()))
                .cloned()
                .flatten();
            let paged_attn = match (&attention_mechanism, layer_types[layer_idx]) {
                (AttentionImplementation::Eager, _) | (_, LayerType::Conv) => None,
                (AttentionImplementation::PagedAttention, _) => Some(PagedAttention::new(device)?),
            };
            DecoderLayer::new(
                cfg,
                layer_types[layer_idx],
                vb_l.pp(layer_idx),
                &*mapper,
                layer_idx,
                normal_loading_metadata.loading_isq,
                rotary_emb,
                paged_attn,
                &comm,
            )
        })?;

        let hybrid_layer_types = layer_types
            .iter()
            .map(|layer_type| match layer_type {
                LayerType::Attention | LayerType::SlidingAttention => HybridLayerType::Attention,
                LayerType::Conv => HybridLayerType::Recurrent,
            })
            .collect::<Vec<_>>();
        let layer_devices = (0..hybrid_layer_types.len())
            .map(|layer_idx| {
                mapper
                    .device_for(layer_idx, false)
                    .unwrap_or(&normal_loading_metadata.real_device)
                    .clone()
            })
            .collect::<Vec<_>>();
        let cache = Arc::new(Mutex::new(HybridCache::new(
            HybridCacheConfig {
                initial_capacity: None,
                layer_types: hybrid_layer_types,
                max_seq_len: cfg.max_position_embeddings,
                recurrent: RecurrentLayerConfig {
                    conv_dim: cfg.hidden_size,
                    conv_width: cfg.conv_l_cache,
                    state: crate::kv_cache::RecurrentStateSpec::Opaque { dims: Vec::new() },
                    recurrent_dtype: None,
                },
                auxiliary: Vec::new(),
            },
            vb_m.dtype(),
            &layer_devices,
        )?));

        let base = cfg.base_config();
        let world_size = mapper.get_comm_for(0)?.world_size();
        let base = ModelConfigMetadata {
            num_kv_heads: (base.num_kv_heads / world_size).max(1),
            num_attn_heads: base.num_attn_heads / world_size,
            ..base
        };
        Ok(Self {
            embed_tokens,
            layers,
            sliding_window: base.sliding_window,
            rope_freqs,
            layer_types,
            embedding_norm,
            lm_head,
            dtype,
            cache: EitherCache::Hybrid(cache),
            device: normal_loading_metadata.real_device,
            paged_cfg: Arc::new(cfg.paged_config(base.clone())),
            cfg: base,
            mapper,
            max_seq_len: cfg.max_position_embeddings,
            bidirectional_prompt: !cfg.is_causal,
            rebuild,
        })
    }

    pub fn embed(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.embed_tokens.embedding_forward(input_ids, self.dtype)
    }

    pub fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        self.forward_embeds(input_ids, self.embed(input_ids)?, ctx)
    }

    pub fn forward_embeds(
        &self,
        input_ids: &Tensor,
        input_embeds: Tensor,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let hidden = self.hidden_embeds(input_ids, input_embeds, ctx)?;
        ctx.lm_head_scoring(&*self.lm_head, &hidden, None)
    }

    /// The normed hidden states the head reads: the positions of `ctx` that need logits.
    pub(crate) fn hidden_embeds(
        &self,
        input_ids: &Tensor,
        input_embeds: Tensor,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let mut x = input_embeds;
        let recurrent_metadata = ctx.recurrent_metadata().cloned();
        let has_conv_layers = self
            .layer_types
            .iter()
            .any(|layer_type| matches!(layer_type, LayerType::Conv));
        let packed_query_lens = if ctx.flash_params().packed {
            Some(
                ctx.paged_input_metadata()
                    .and_then(|metadata| metadata.query_lens.clone())
                    .ok_or_else(|| {
                        inference_tensor::Error::msg(
                            "packed ShortConv requires logical query lengths",
                        )
                    })?,
            )
        } else {
            None
        };
        if has_conv_layers && recurrent_metadata.is_none() {
            inference_tensor::bail!("Hybrid recurrent metadata is required for LFM2 conv layers");
        }
        if has_conv_layers && let Some(query_lens) = packed_query_lens.as_deref() {
            let recurrent_metadata = recurrent_metadata
                .as_ref()
                .expect("checked above: LFM2 conv layers require recurrent metadata");
            if recurrent_metadata.batch_kind() != RecurrentBatchKind::Prefill {
                inference_tensor::bail!("packed ShortConv cannot run a decode batch");
            }
            let (physical_batch, physical_tokens, _) = x.dims3()?;
            packed_query_ranges(physical_batch, physical_tokens, query_lens)?;
            let index_count = recurrent_metadata.state_indices().dims1()?;
            if index_count != query_lens.len() {
                inference_tensor::bail!(
                    "packed ShortConv has {index_count} recurrent state indices but {} logical sequences",
                    query_lens.len()
                );
            }
            if let Some(host_indices) = recurrent_metadata.state_indices_host()
                && host_indices.len() != query_lens.len()
            {
                inference_tensor::bail!(
                    "packed ShortConv has {} host state indices but {} logical sequences",
                    host_indices.len(),
                    query_lens.len()
                );
            }
        }
        let mut hybrid_cache = self.cache.hybrid();

        let paged_offsets = ForwardMaskCache::Paged(ctx.seqlen_offsets());
        let past = match ctx.is_paged() {
            true => &paged_offsets as &dyn PastKvLenCache,
            false => &*hybrid_cache,
        };
        // later chunks attend through the paged cache, so only the first needs a mask
        let masked = !ctx.is_paged() || ctx.is_first_prompt_chunk();
        let mask = |sliding_window| {
            let mask = match masked {
                true => CausalMasker.make_causal_mask(
                    input_ids,
                    past,
                    x.dtype(),
                    &CausalMaskConfig {
                        sliding_window,
                        ..Default::default()
                    },
                )?,
                false => AttentionMask::None,
            };
            DeviceMappedMask::new(mask, &*self.mapper)
        };
        let reads_ahead = self.bidirectional_prompt && x.dim(1)? > 1;
        let full_mask = if reads_ahead {
            // every row sees the whole prompt, which must then arrive in one pass with nothing cached before it
            if !ctx.is_first_prompt_chunk() || ctx.seqlen_offsets().iter().any(|&past| past > 0) {
                inference_tensor::bail!(
                    "a bidirectional LFM3 prompt runs in one pass, without a cached prefix or chunks"
                );
            }
            let tokens = x.dim(1)?;
            let sight = match ctx.prompt_groups() {
                [] => Tensor::zeros((tokens, tokens), x.dtype(), x.device())?,
                groups => grouped_sight(tokens, groups, x.dtype(), x.device())?,
            };
            DeviceMappedMask::new(AttentionMask::Custom(sight), &*self.mapper)?
        } else {
            mask(None)?
        };
        let reading_ahead = reads_ahead.then(|| FlashParams {
            causal: false,
            ..ctx.flash_params().clone()
        });
        let sliding_mask = self
            .sliding_window
            .map(|window| mask(Some(window)))
            .transpose()?;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            x = self.mapper.map(x, layer_idx)?;
            match &layer.layer_impl {
                LayerImpl::Attention(_) => {
                    let Some(HybridLayerCache::Attention(kv_cache)) =
                        hybrid_cache.get_mut(layer_idx)
                    else {
                        inference_tensor::bail!(
                            "Hybrid cache layer {layer_idx} is not attention for LFM2"
                        );
                    };
                    let (mask, flash_params) = match (&self.layer_types[layer_idx], &sliding_mask) {
                        (LayerType::SlidingAttention, Some(mask)) => (mask, None),
                        _ => (&full_mask, reading_ahead.as_ref()),
                    };
                    x = layer.forward_attention(
                        &x,
                        Sight {
                            mask: &mask.get(x.device()),
                            flash_params,
                        },
                        kv_cache,
                        ctx,
                        layer_idx,
                    )?;
                }
                LayerImpl::Conv(_) => {
                    let recurrent_metadata = recurrent_metadata
                        .as_ref()
                        .expect("checked above: LFM2 conv layers require recurrent metadata");
                    let indices = hybrid_cache
                        .state_indices_for_layer(layer_idx)?
                        .ok_or_else(|| {
                            inference_tensor::Error::msg(format!(
                                "Hybrid cache layer {layer_idx} is missing recurrent state indices"
                            ))
                        })?;
                    let Some(HybridLayerCache::Recurrent(pool)) = hybrid_cache.get_mut(layer_idx)
                    else {
                        inference_tensor::bail!(
                            "Hybrid cache layer {layer_idx} is not recurrent for LFM2"
                        );
                    };
                    let mut conv_state = pool.gather_conv_state(&indices)?;
                    let use_existing_state = recurrent_metadata.batch_kind()
                        == RecurrentBatchKind::Decode
                        || !ctx.starts_sequences();
                    x = layer.forward_conv(
                        &x,
                        &mut conv_state,
                        recurrent_metadata.batch_kind(),
                        use_existing_state,
                        packed_query_lens.as_deref(),
                    )?;
                    pool.scatter_conv_state_with_host_indices(
                        &indices,
                        recurrent_metadata.state_indices_host(),
                        &conv_state,
                    )?;
                }
            }
        }

        let x = self.mapper.cast_nm_device(&x, false)?;
        let x = self.embedding_norm.forward(&x)?;
        ctx.logits(&x)
    }

    pub(crate) fn head(&self) -> &dyn QuantMethod {
        &*self.lm_head
    }

    fn add_norms(&self, uvb_m: &UnVarBuilder) {
        uvb_m.pp("embedding_norm").add(&self.embedding_norm);
        if let Some(factors) = &self.rope_freqs {
            uvb_m.add_tensor(ROPE_FREQS, factors.clone());
        }
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let uvb_l = uvb_m.pp("layers").pp(layer_idx);
            uvb_l.pp("operator_norm").add(&layer.operator_norm);
            uvb_l.pp("ffn_norm").add(&layer.ffn_norm);
            if let Some((operator, ffn)) = &layer.post_norms {
                uvb_l.pp(POST_OPERATOR_NORM).add(operator);
                uvb_l.pp(POST_FFN_NORM).add(ffn);
            }
        }
    }

    pub fn residual_tensors_m(&self, uvb_m: UnVarBuilder) -> Vec<(String, Tensor)> {
        uvb_m.pp("embed_tokens").add(&self.embed_tokens);
        self.add_norms(&uvb_m);
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let uvb_l = uvb_m.pp("layers").pp(layer_idx);
            match &layer.layer_impl {
                LayerImpl::Attention(attn) => {
                    let uvb_attn = uvb_l.pp("self_attn");
                    uvb_attn.pp(attn.names.q_norm).add(&attn.q_layernorm);
                    uvb_attn.pp(attn.names.k_norm).add(&attn.k_layernorm);
                }
                LayerImpl::Conv(conv) => {
                    uvb_l.pp("conv").pp("conv").add(&conv.conv);
                }
            }
            if let FeedForward::Moe(moe) = &layer.feed_forward {
                uvb_l.pp("feed_forward").pp("gate").add(moe.gate());
                if let Some(expert_bias) = &moe.expert_bias {
                    uvb_l
                        .pp("feed_forward")
                        .add_tensor("expert_bias", expert_bias.clone());
                }
            }
        }
        uvb_m.to_safetensors()
    }
}

impl IsqModel for Model {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        self.residual_tensors_m(UnVarBuilder::new().pp("model"))
    }

    fn residual_tensors_moe_experts_only(&self) -> Option<Vec<(String, Tensor)>> {
        let uvb = UnVarBuilder::new();
        let uvb_m = uvb.pp("model");

        uvb_m.pp("embed_tokens").add(&self.embed_tokens);
        self.add_norms(&uvb_m);
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let uvb_l = uvb_m.pp("layers").pp(layer_idx);

            match &layer.layer_impl {
                LayerImpl::Attention(attn) => {
                    let uvb_attn = uvb_l.pp("self_attn");
                    uvb_attn.pp("q_proj").add(&attn.q_proj);
                    uvb_attn.pp("k_proj").add(&attn.k_proj);
                    uvb_attn.pp("v_proj").add(&attn.v_proj);
                    uvb_attn.pp(attn.names.out_proj).add(&attn.out_proj);
                    uvb_attn.pp(attn.names.q_norm).add(&attn.q_layernorm);
                    uvb_attn.pp(attn.names.k_norm).add(&attn.k_layernorm);
                    if let Some(gate) = &attn.gate {
                        gate.add_projection(&uvb_attn);
                    }
                }
                LayerImpl::Conv(conv) => {
                    let uvb_conv = uvb_l.pp("conv");
                    uvb_conv.pp("in_proj").add(&conv.in_proj);
                    uvb_conv.pp("out_proj").add(&conv.out_proj);
                    uvb_conv.pp("conv").add(&conv.conv);
                }
            }

            let uvb_ffn = uvb_l.pp("feed_forward");
            match &layer.feed_forward {
                FeedForward::Dense(mlp) => {
                    uvb_ffn.pp("w1").add(&mlp.w1);
                    uvb_ffn.pp("w2").add(&mlp.w2);
                    uvb_ffn.pp("w3").add(&mlp.w3);
                }
                FeedForward::Moe(moe) => {
                    uvb_ffn.pp("gate").add(moe.gate());
                    if let Some(expert_bias) = &moe.expert_bias {
                        uvb_ffn.add_tensor("expert_bias", expert_bias.clone());
                    }
                }
            }
        }

        Some(uvb.to_safetensors())
    }
}

impl crate::speculative::SpeculativeTargetMixin for Model {}

impl NormalModel for Model {
    fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        self.forward(input_ids, ctx)
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn cache(&self) -> &EitherCache {
        &self.cache
    }

    fn layer_stream(&self) -> Option<&dyn LayerStream> {
        (!self.bidirectional_prompt).then_some(self as &dyn LayerStream)
    }

    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    fn config(&self) -> &ModelConfigMetadata {
        &self.cfg
    }

    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        self.paged_cfg.clone()
    }

    fn supports_packed_prefill(&self) -> bool {
        !self.bidirectional_prompt
    }

    fn bidirectional_prompt(&self) -> bool {
        self.bidirectional_prompt
    }
}

impl LayerStream for Model {
    fn num_layers(&self) -> usize {
        self.layer_types.len()
    }

    fn embed(&self, ids: &Tensor) -> Result<Tensor> {
        Model::embed(self, ids)
    }

    fn build_layer(&self, layer: usize, device: &Device) -> Result<Box<dyn StreamedLayer>> {
        let vb_m = &self.rebuild.vb_m;
        let layer = self
            .rebuild
            .layer(layer, device, vb_m, self.rope_freqs.as_ref())?;
        Ok(Box::new(layer))
    }

    fn build_layer_from(
        &self,
        layer: usize,
        device: &Device,
        weights: &ShardedVarBuilder,
    ) -> Result<Box<dyn StreamedLayer>> {
        let vb_m = weights.pp(self.rebuild.vb_m.prefix());
        let layer = self
            .rebuild
            .layer(layer, device, &vb_m, self.rope_freqs.as_ref())?;
        Ok(Box::new(layer))
    }

    fn embed_from(&self, ids: &[Tensor], weights: &ShardedVarBuilder) -> Result<Vec<Tensor>> {
        let embed_tokens = self.rebuild.embed_tokens(weights)?;
        ids.iter()
            .map(|ids| embed_tokens.embedding_forward(ids, self.dtype))
            .collect()
    }

    fn head_from(
        &self,
        device: &Device,
        weights: &ShardedVarBuilder,
    ) -> Result<Arc<dyn QuantMethod>> {
        let cfg = &self.rebuild.cfg;
        let vb = weights.clone().set_device(device.clone());
        if cfg.tie_word_embeddings() {
            return self.rebuild.embed_tokens(&vb);
        }
        ReplicatedLayer::new(
            cfg.hidden_size,
            cfg.vocab_size,
            &cfg.quantization_config,
            false,
            vb.pp(&self.rebuild.head_prefix),
        )
    }

    fn final_norm(&self, xs: &Tensor) -> Result<Tensor> {
        if self.device.same_device(xs.device()) {
            return self.embedding_norm.forward(xs);
        }
        let Rebuild {
            cfg,
            vb_m,
            device_norm,
            ..
        } = &self.rebuild;
        let mut norm = device_norm.lock().expect("device norm poisoned");
        if norm.is_none() {
            let vb = vb_m.pp("embedding_norm").set_device(xs.device().clone());
            *norm = Some(RmsNorm::new(cfg.hidden_size, cfg.norm_eps, vb)?);
        }
        norm.as_ref().expect("built above").forward(xs)
    }

    fn head(&self) -> Arc<dyn QuantMethod> {
        self.lm_head.clone()
    }
}

impl AnyMoeBaseModelMixin for Model {}

#[cfg(test)]
mod tests {
    use inference_tensor::{DType, Device};

    use super::{PackedShortConvShape, grouped_sight, packed_short_conv_ranges};

    #[test]
    fn a_group_of_a_prompt_reads_itself_and_what_all_share() {
        let mask = grouped_sight(6, &[1, 2], DType::F32, &Device::Cpu).unwrap();
        let sees = mask.to_vec2::<f32>().unwrap().into_iter().map(|row| {
            let row = row.into_iter().map(|bias| match bias {
                0.0 => 'x',
                f32::NEG_INFINITY => '.',
                _ => '?',
            });
            row.collect::<String>()
        });
        assert_eq!(
            sees.collect::<Vec<_>>(),
            ["xxxxxx", "xxxxxx", "xxxxxx", "xxxx..", "xxx.xx", "xxx.xx"]
        );
        assert!(grouped_sight(2, &[1, 2], DType::F32, &Device::Cpu).is_err());
    }

    fn shape() -> PackedShortConvShape {
        PackedShortConvShape {
            physical_batch: 1,
            physical_tokens: 7,
            hidden_size: 4,
            state_batch: 3,
            state_hidden_size: 4,
            state_cache_len: 3,
            expected_cache_len: 3,
        }
    }

    #[test]
    fn packed_short_conv_maps_tokens_to_state_rows() {
        assert_eq!(
            packed_short_conv_ranges(shape(), &[2, 1, 4]).unwrap(),
            vec![0..2, 2..3, 3..7]
        );
    }

    #[test]
    fn packed_short_conv_rejects_token_and_state_cardinality_mismatches() {
        let mut wrong_state_batch = shape();
        wrong_state_batch.state_batch = 2;
        assert!(packed_short_conv_ranges(wrong_state_batch, &[2, 1, 4]).is_err());

        let mut wrong_token_count = shape();
        wrong_token_count.state_batch = 2;
        assert!(packed_short_conv_ranges(wrong_token_count, &[2, 4]).is_err());
        assert!(packed_short_conv_ranges(shape(), &[2, 0, 5]).is_err());
    }

    #[test]
    fn packed_short_conv_rejects_incompatible_shapes() {
        let mut non_packed_batch = shape();
        non_packed_batch.physical_batch = 3;
        assert!(packed_short_conv_ranges(non_packed_batch, &[2, 1, 4]).is_err());

        let mut wrong_hidden_size = shape();
        wrong_hidden_size.state_hidden_size = 5;
        assert!(packed_short_conv_ranges(wrong_hidden_size, &[2, 1, 4]).is_err());

        let mut wrong_cache_len = shape();
        wrong_cache_len.state_cache_len = 2;
        assert!(packed_short_conv_ranges(wrong_cache_len, &[2, 1, 4]).is_err());
    }
}
