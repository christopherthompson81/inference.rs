use inference_quant::QuantizedConfig;
use serde::Serialize;

use crate::serde_default_fn;

serde_default_fn!(f64, default_layer_norm_eps, 1e-5);
serde_default_fn!(f64, default_rope_theta, 10_000.0);
serde_default_fn!(f64, default_logit_scale, 1.0);
serde_default_fn!(bool, default_tie_word_embeddings, true);
serde_default_fn!(usize, default_max_pos, 8192);
serde_default_fn!(String, default_expert_selection_fn, "sigmoid".to_string());
serde_default_fn!(String, default_shared_strategy, "average".to_string());
serde_default_fn!(bool, default_norm_topk_prob, true);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct CohereConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,
    #[serde(default)]
    pub model_max_length: Option<usize>,
    #[serde(default = "default_layer_norm_eps", alias = "rms_norm_eps")]
    pub layer_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub use_qk_norm: bool,
    #[serde(default = "default_logit_scale")]
    pub logit_scale: f64,
    #[serde(default = "default_tie_word_embeddings")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub sliding_window_pattern: Option<usize>,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    // Cohere2 MoE fields
    #[serde(default, alias = "n_routed_experts")]
    pub num_experts: usize,
    #[serde(default, alias = "num_experts_per_tok")]
    pub top_k: usize,
    #[serde(default, alias = "n_shared_experts")]
    pub num_shared_experts: usize,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    #[serde(default = "default_expert_selection_fn")]
    pub expert_selection_fn: String,
    #[serde(default = "default_norm_topk_prob")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_shared_strategy")]
    pub shared_expert_combination_strategy: String,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(default)]
    pub prefix_dense_intermediate_size: Option<usize>,
    #[serde(default)]
    pub num_nextn_predict_layers: usize,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl CohereConfig {
    pub fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn max_seq_len(&self) -> usize {
        self.model_max_length
            .or(self.max_position_embeddings)
            .unwrap_or_else(default_max_pos)
    }

    /// Returns `Some(window)` for sliding-window layers, `None` for global attention layers.
    pub fn layer_sliding_window(&self, layer_idx: usize) -> Option<usize> {
        let window = self.sliding_window?;
        if let Some(types) = &self.layer_types {
            return match types.get(layer_idx).map(String::as_str) {
                Some("sliding_attention") => Some(window),
                _ => None,
            };
        }
        if let Some(pattern) = self.sliding_window_pattern.filter(|&p| p > 0) {
            return (!(layer_idx + 1).is_multiple_of(pattern)).then_some(window);
        }
        None
    }

    /// For Cohere2 (interleaved SWA/global), global layers omit RoPE (NoPE).
    pub fn layer_uses_rope(&self, layer_idx: usize, is_cohere2: bool) -> bool {
        if !is_cohere2 {
            return true;
        }
        self.layer_sliding_window(layer_idx).is_some()
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        self.num_experts > 1 && layer_idx >= self.first_k_dense_replace
    }

    pub fn dense_intermediate_size(&self) -> usize {
        self.prefix_dense_intermediate_size
            .unwrap_or(self.intermediate_size)
    }

    pub fn expert_intermediate_size(&self) -> usize {
        self.moe_intermediate_size.unwrap_or(self.intermediate_size)
    }

    pub fn averages_shared_expert(&self) -> bool {
        self.shared_expert_combination_strategy == "average"
    }
}
