//! LLaDA-MoE (7B-A1B) masked-diffusion text model (`LLaDAMoEModel` / `LLaDAMoEModelLM`).
//!
//! Qwen3-MoE-shaped backbone (per-head Q/K RMSNorm before RoPE, softmax top-k router,
//! no shared expert) run bidirectionally with no logit shift (`shift_logits = false`).

use inference_quant::{QuantizedConfig, ShardedVarBuilder};
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{CausalLm, DecoderSpec, MLP, MoeRouting, MoeSpec, QkNorm, RopeKind},
    layers::Activation,
    masked_diffusion::{DenoisingSchedule, MaskedDiffusionLm, MaskedDiffusionSpec},
    model::NormalLoadingMetadata,
    moe::ExpertProjNames,
    paged_attention::AttentionImplementation,
    serde_default_fn,
};

pub const LLADA_MOE_MASK_TOKEN_ID: u32 = 156_895;

serde_default_fn!(bool, default_false, false);
serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(f64, default_rope_theta, 50_000.0);
serde_default_fn!(usize, default_max_pos, 4096);
serde_default_fn!(u32, default_mask_token_id, LLADA_MOE_MASK_TOKEN_ID);

#[derive(Debug, Clone, Default, Serialize, inference_json::FromJson)]
pub struct LladaMoeConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    /// The width of a dense layer, `dense_intermediate_size` as published
    #[serde(default, alias = "dense_intermediate_size")]
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default)]
    pub hidden_act: Activation,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_false")]
    pub tie_word_embeddings: bool,
    /// `expert_intermediate_size` as published
    #[serde(alias = "expert_intermediate_size")]
    pub moe_intermediate_size: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    /// Per layer, zero where it is dense
    #[serde(default)]
    pub moe_layer_freq: Vec<usize>,
    #[serde(default)]
    pub clip_qkv: Option<f64>,
    #[serde(default)]
    pub shared_expert_intermediate_size: Option<usize>,
    #[serde(default)]
    pub moe_router_enable_expert_bias: Option<bool>,
    #[serde(default = "default_mask_token_id")]
    pub mask_token_id: u32,
    #[serde(default)]
    pub shift_logits: Option<bool>,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl LladaMoeConfig {
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    #[allow(clippy::cast_possible_truncation)]
    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        if self.shared_expert_intermediate_size.is_some()
            || self.moe_router_enable_expert_bias == Some(true)
        {
            inference_tensor::bail!(
                "LLaDA-MoE with a shared expert or an expert bias is not supported"
            );
        }
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads,
            head_dim: self.head_dim(),
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope: RopeKind::Default {
                theta: self.rope_theta as f32,
            },
            max_position_embeddings: self.max_position_embeddings,
            qk_norm: Some(QkNorm::BEFORE_ROPE),
            layer_windows: vec![None; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            moe: Some(MoeSpec {
                num_experts: self.num_experts,
                intermediate_size: self.moe_intermediate_size,
                routing: MoeRouting::TopK {
                    k: self.num_experts_per_tok,
                    // the reference sets its `norm_topk_prob` to false whatever the config says
                    renormalize: false,
                },
                quantized_router: false,
                expert_names: ExpertProjNames::DEFAULT,
                name: MLP,
                dense_layers: (0..self.num_hidden_layers)
                    .filter(|&layer| self.moe_layer_freq.get(layer) == Some(&0))
                    .collect(),
                cuda_decode_graphs: false,
                shared_expert: None,
            }),
            clip_qkv: self.clip_qkv,
            ..Default::default()
        })
    }
}

/// The published decoder as the engine runs it.
pub fn load(
    cfg: &LladaMoeConfig,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<MaskedDiffusionLm> {
    let lm = CausalLm::new(
        &cfg.decoder_spec()?,
        vb,
        is_gptx,
        normal_loading_metadata,
        attention_mechanism,
    )?;
    Ok(MaskedDiffusionLm::new(
        lm,
        MaskedDiffusionSpec {
            mask_token_id: cfg.mask_token_id,
            shift_logits: cfg.shift_logits.unwrap_or(false),
            schedule: DenoisingSchedule::llada(),
            closing_token: None,
        },
    ))
}
