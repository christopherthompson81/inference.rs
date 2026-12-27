//! PLM (`PLMForCausalLM`): DeepSeek-style MLA (without Q-LoRA) and plain squared-ReLU MLPs.

use inference_quant::{QuantizedConfig, ShardedVarBuilder};
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    deepseek_family::{
        FamilyConfig, FamilyModel, MlaAttention, MlaConfig, mla_softmax_scale,
        new_family_model_plain_mlp,
    },
    layers::Activation,
    model::NormalLoadingMetadata,
    paged_attention::AttentionImplementation,
    serde_default_fn,
};

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f32, default_rope_theta, 100_000.0);
serde_default_fn!(bool, default_tie_word_embeddings, true);
serde_default_fn!(Activation, default_hidden_act, Activation::Relu2);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct PlmConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub kv_lora_rank: usize,
    #[serde(default)]
    pub q_lora_rank: Option<usize>,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_tie_word_embeddings")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl PlmConfig {
    pub fn q_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    fn family(&self) -> FamilyConfig<MlaConfig> {
        FamilyConfig {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            mtp_layers: 0,
            num_attention_heads: self.num_attention_heads,
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            tie_word_embeddings: self.tie_word_embeddings,
            embed_scale: None,
            logit_scale: None,
            streams: None,
            mtp_names: None,
            hidden_act: self.hidden_act,
            quantization_config: self.quantization_config.clone(),
            moe: None,
            window: None,
            windowed: None,
            attn: MlaConfig {
                q_lora_rank: self.q_lora_rank,
                kv_lora_rank: self.kv_lora_rank,
                qk_nope_head_dim: self.qk_nope_head_dim,
                qk_rope_head_dim: self.qk_rope_head_dim,
                v_head_dim: self.v_head_dim,
                attention_bias: false,
                softmax_scale: mla_softmax_scale(self.q_head_dim(), None),
                rope_theta: self.rope_theta,
                rope_scaling: None,
                half_split_rope: false,
                qk_norm_eps: Some(self.rms_norm_eps),
                dsa: None,
                dsa_full_layers: Vec::new(),
                output_gate: None,
                sinks: None,
                rescaled_latents: false,
                rope_key_norm: false,
                attention_temperature: None,
                o_proj_name: crate::deepseek_family::O_PROJ,
                label: "PLM",
            },
        }
    }
}

pub fn load(
    cfg: &PlmConfig,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<FamilyModel<MlaAttention>> {
    new_family_model_plain_mlp(
        &cfg.family(),
        vb,
        is_gptx,
        normal_loading_metadata,
        attention_mechanism,
    )
}
