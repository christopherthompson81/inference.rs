use inference_quant::QuantizedConfig;
use serde::Serialize;

use crate::serde_default_fn;

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f64, default_rope_theta, 10_000.0);
serde_default_fn!(f64, default_routed_scaling, 1.0);
serde_default_fn!(usize, default_shared_experts, 1);
serde_default_fn!(usize, default_index_n_heads, 32);
serde_default_fn!(usize, default_index_head_dim, 128);
serde_default_fn!(usize, default_index_topk, 2048);
serde_default_fn!(bool, default_norm_topk_prob, true);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct Dots3NoteConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub sliding_rope_theta: Option<f64>,
    #[serde(default)]
    pub tie_word_embeddings: bool,

    // Dual-geometry MLA parameters
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    #[serde(default)]
    pub sliding_kv_lora_rank: Option<usize>,
    #[serde(default)]
    pub sliding_num_attention_heads: Option<usize>,
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,

    // DSA indexer on full-attention layers only
    #[serde(default)]
    pub use_dsa: bool,
    #[serde(default = "default_index_n_heads")]
    pub index_n_heads: usize,
    #[serde(default = "default_index_head_dim")]
    pub index_head_dim: usize,
    #[serde(default = "default_index_topk")]
    pub index_topk: usize,

    // MoE fields (no grouped routing)
    #[serde(default, alias = "num_experts")]
    pub n_routed_experts: usize,
    #[serde(default, alias = "top_k")]
    pub num_experts_per_tok: usize,
    #[serde(default = "default_shared_experts", alias = "num_shared_experts")]
    pub n_shared_experts: usize,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(default = "default_routed_scaling")]
    pub routed_scaling_factor: f64,
    #[serde(default = "default_norm_topk_prob")]
    pub norm_topk_prob: bool,
    #[serde(default)]
    pub num_nextn_predict_layers: usize,

    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl Dots3NoteConfig {
    pub fn is_sliding_layer(&self, layer_idx: usize) -> bool {
        if let Some(types) = &self.layer_types {
            return types
                .get(layer_idx)
                .is_some_and(|t| t == "sliding_attention");
        }
        false
    }

    pub fn heads_for_layer(&self, layer_idx: usize) -> usize {
        if self.is_sliding_layer(layer_idx) {
            self.sliding_num_attention_heads
                .unwrap_or(self.num_attention_heads)
        } else {
            self.num_attention_heads
        }
    }

    pub fn kv_lora_rank_for_layer(&self, layer_idx: usize) -> usize {
        if self.is_sliding_layer(layer_idx) {
            self.sliding_kv_lora_rank.unwrap_or(self.kv_lora_rank)
        } else {
            self.kv_lora_rank
        }
    }

    pub fn window_for_layer(&self, layer_idx: usize) -> Option<usize> {
        self.is_sliding_layer(layer_idx)
            .then_some(self.sliding_window)
            .flatten()
    }

    pub fn rope_theta_for_layer(&self, layer_idx: usize) -> f64 {
        if self.is_sliding_layer(layer_idx) {
            self.sliding_rope_theta.unwrap_or(self.rope_theta)
        } else {
            self.rope_theta
        }
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        self.n_routed_experts > 1 && layer_idx >= self.first_k_dense_replace
    }

    pub fn expert_intermediate_size(&self) -> usize {
        self.moe_intermediate_size.unwrap_or(self.intermediate_size)
    }
}
