use inference_quant::QuantizedConfig;
use serde::Serialize;

use crate::serde_default_fn;

serde_default_fn!(usize, default_rel_buckets, 32);
serde_default_fn!(usize, default_rel_max_dist, 128);
serde_default_fn!(f64, default_ln_eps, 1e-6);
serde_default_fn!(String, default_ff_proj, "relu".to_string());
serde_default_fn!(bool, default_tie_word_embeddings, true);
serde_default_fn!(usize, default_decoder_start_token_id, 0);
serde_default_fn!(usize, default_max_seq_len, 4096);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct T5Config {
    pub vocab_size: usize,
    #[serde(alias = "hidden_size")]
    pub d_model: usize,
    #[serde(alias = "intermediate_size")]
    pub d_ff: usize,
    #[serde(default)]
    pub d_kv: Option<usize>,
    #[serde(alias = "num_hidden_layers")]
    pub num_layers: usize,
    #[serde(default)]
    pub num_decoder_layers: Option<usize>,
    #[serde(alias = "num_attention_heads")]
    pub num_heads: usize,
    #[serde(default = "default_rel_buckets")]
    pub relative_attention_num_buckets: usize,
    #[serde(default = "default_rel_max_dist")]
    pub relative_attention_max_distance: usize,
    #[serde(default = "default_ln_eps", alias = "rms_norm_eps")]
    pub layer_norm_epsilon: f64,
    #[serde(default = "default_ff_proj")]
    pub feed_forward_proj: String,
    #[serde(default = "default_tie_word_embeddings")]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_decoder_start_token_id")]
    pub decoder_start_token_id: usize,
    #[serde(default = "default_max_seq_len")]
    pub max_position_embeddings: usize,
    /// `true` for UMT5, where every layer owns its own relative attention bias table.
    #[serde(default)]
    pub per_layer_rel_bias: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl T5Config {
    pub fn d_kv(&self) -> usize {
        self.d_kv.unwrap_or(self.d_model / self.num_heads)
    }

    pub fn decoder_layers(&self) -> usize {
        self.num_decoder_layers.unwrap_or(self.num_layers)
    }

    pub fn is_gated_ffn(&self) -> bool {
        self.feed_forward_proj.starts_with("gated-")
    }

    pub fn use_gelu(&self) -> bool {
        self.feed_forward_proj.contains("gelu")
    }

    pub fn use_silu(&self) -> bool {
        self.feed_forward_proj.contains("silu")
    }
}
