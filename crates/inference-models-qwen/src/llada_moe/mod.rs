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
    masked_diffusion::{MaskedDiffusionLm, MaskedDiffusionSpec},
    model::NormalLoadingMetadata,
    moe::ExpertProjNames,
    paged_attention::AttentionImplementation,
    serde_default_fn,
};

pub const LLADA_MOE_MASK_TOKEN_ID: u32 = 156_895;

serde_default_fn!(bool, default_false, false);
serde_default_fn!(bool, default_true, true);
serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f64, default_rope_theta, 50_000.0);
serde_default_fn!(usize, default_max_pos, 4096);
serde_default_fn!(u32, default_mask_token_id, LLADA_MOE_MASK_TOKEN_ID);

#[derive(Debug, Clone, Default, Serialize, inference_json::FromJson)]
pub struct LladaMoeConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    #[serde(default)]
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
    pub moe_intermediate_size: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default)]
    pub mlp_only_layers: Vec<usize>,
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
    pub fn decoder_spec(&self) -> DecoderSpec {
        DecoderSpec {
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
                    renormalize: self.norm_topk_prob,
                },
                quantized_router: false,
                expert_names: ExpertProjNames::DEFAULT,
                name: MLP,
                dense_layers: self.mlp_only_layers.clone(),
                cuda_decode_graphs: false,
                shared_expert: None,
            }),
            ..Default::default()
        }
    }
}

pub struct LladaMoeModel(pub MaskedDiffusionLm);

impl LladaMoeModel {
    pub fn new(
        cfg: &LladaMoeConfig,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let spec = cfg.decoder_spec();
        let lm = CausalLm::new(
            &spec,
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?;
        Ok(Self(MaskedDiffusionLm::new(
            lm,
            MaskedDiffusionSpec {
                mask_token_id: cfg.mask_token_id,
                shift_logits: cfg.shift_logits.unwrap_or(false),
            },
        )))
    }
}
