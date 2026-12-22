use inference_quant::QuantizedConfig;
use serde::Serialize;

use crate::serde_default_fn;

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f64, default_sliding_rope_theta, 10_000.0);
serde_default_fn!(f64, default_full_rope_theta, 1_000_000.0);
serde_default_fn!(usize, default_sliding_window, 512);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct EmbeddingGemma2TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub global_num_key_value_heads: Option<usize>,
    pub head_dim: usize,
    #[serde(default)]
    pub global_head_dim: Option<usize>,
    #[serde(default)]
    pub hidden_size_per_layer_input: usize,
    #[serde(default = "default_sliding_window")]
    pub sliding_window: usize,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    #[serde(default = "default_sliding_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_full_rope_theta")]
    pub rope_global_theta: f64,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    /// Built-in output projection dimension after final norm (e.g. 768 from hidden 512).
    #[serde(default)]
    pub embedding_dim: Option<usize>,
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl EmbeddingGemma2TextConfig {
    pub fn is_full_layer(&self, layer_idx: usize) -> bool {
        if let Some(types) = &self.layer_types {
            return types.get(layer_idx).is_some_and(|t| t == "full_attention");
        }
        (layer_idx + 1).is_multiple_of(6)
    }

    pub fn kv_heads_for_layer(&self, layer_idx: usize) -> usize {
        if self.is_full_layer(layer_idx) {
            self.global_num_key_value_heads
                .unwrap_or(self.num_key_value_heads)
        } else {
            self.num_key_value_heads
        }
    }

    pub fn head_dim_for_layer(&self, layer_idx: usize) -> usize {
        if self.is_full_layer(layer_idx) {
            self.global_head_dim.unwrap_or(self.head_dim)
        } else {
            self.head_dim
        }
    }

    pub fn rope_theta_for_layer(&self, layer_idx: usize) -> f64 {
        if self.is_full_layer(layer_idx) {
            self.rope_global_theta
        } else {
            self.rope_theta
        }
    }

    pub fn window_for_layer(&self, layer_idx: usize) -> Option<usize> {
        (!self.is_full_layer(layer_idx)).then_some(self.sliding_window)
    }

    pub fn output_dim(&self) -> usize {
        self.embedding_dim.unwrap_or(self.hidden_size)
    }
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct EmbeddingGemma2TowerConfig {
    pub input_dim: usize,
    pub hidden_size: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct EmbeddingGemma2Config {
    #[serde(alias = "text_config")]
    pub text_config: EmbeddingGemma2TextConfig,
    #[serde(default)]
    pub vision_config: Option<EmbeddingGemma2TowerConfig>,
    #[serde(default)]
    pub audio_config: Option<EmbeddingGemma2TowerConfig>,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl EmbeddingGemma2Config {
    pub fn propagate_quantization_config(&mut self) {
        if self.text_config.quantization_config.is_none() && self.quantization_config.is_some() {
            self.text_config.quantization_config = self.quantization_config.clone();
        }
    }
}
