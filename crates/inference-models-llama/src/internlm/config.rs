use inference_quant::QuantizedConfig;
use serde::Serialize;

use crate::serde_default_fn;

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f64, default_rope_theta, 10_000.0);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct InternLmConfig {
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
    #[serde(default)]
    pub bias: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Dynamic NTK `rope_scaling` is accepted and intentionally ignored at load time.
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl InternLmConfig {
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }
}
