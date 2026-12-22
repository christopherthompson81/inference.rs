use inference_quant::QuantizedConfig;
use serde::Serialize;

use crate::serde_default_fn;

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f64, default_rope_theta, 10_000.0);
serde_default_fn!(f64, default_partial_rotary_factor, 1.0);
serde_default_fn!(f64, default_routed_scaling, 1.0);
serde_default_fn!(usize, default_n_group, 1);
serde_default_fn!(usize, default_topk_group, 1);
serde_default_fn!(bool, default_norm_topk_prob, true);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct BailingMoeConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub head_dim: Option<usize>,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f64,
    #[serde(default)]
    pub use_qk_norm: bool,
    #[serde(default)]
    pub use_qkv_bias: bool,
    #[serde(default)]
    pub norm_head: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,

    // MoE fields
    #[serde(default, alias = "n_routed_experts")]
    pub num_experts: usize,
    #[serde(default, alias = "num_experts_per_tok")]
    pub top_k: usize,
    #[serde(default, alias = "n_shared_experts")]
    pub num_shared_experts: usize,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(default = "default_routed_scaling")]
    pub routed_scaling_factor: f64,
    #[serde(default = "default_norm_topk_prob")]
    pub norm_topk_prob: bool,
    #[serde(default)]
    pub use_sigmoid_router: bool,
    #[serde(default = "default_n_group")]
    pub n_group: usize,
    #[serde(default = "default_topk_group")]
    pub topk_group: usize,
    #[serde(default)]
    pub zero_mean_expert_bias: bool,
    #[serde(default)]
    pub num_nextn_predict_layers: usize,

    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl BailingMoeConfig {
    pub fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .filter(|&d| d > 0)
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        self.num_experts > 1 && layer_idx >= self.first_k_dense_replace
    }

    pub fn expert_intermediate_size(&self) -> usize {
        self.moe_intermediate_size.unwrap_or(self.intermediate_size)
    }
}
