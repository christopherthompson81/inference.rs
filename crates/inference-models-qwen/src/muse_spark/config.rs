use inference_quant::QuantizedConfig;

use crate::muse_glimmer::config::{Config as MuseGlimmerConfig, TextAttentionType};
use crate::serde_default_fn;

serde_default_fn!(usize, default_vocab_size, 202_048);
serde_default_fn!(usize, default_max_position_embeddings, 131_072);
serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(f64, default_post_norm_eps, 1e-8);
serde_default_fn!(f64, default_rope_theta, 500_000.0);
serde_default_fn!(f64, default_qk_scale_factor, 3.87);
serde_default_fn!(f64, default_output_multiplier, 0.196_116_135_138_184_04);
serde_default_fn!(f64, default_final_logit_softcapping, 20.0);
serde_default_fn!(f64, default_residual_gate_temperature, 1.0);
serde_default_fn!(f64, default_routed_scaling, 1.0);
serde_default_fn!(bool, default_norm_topk_prob, true);
serde_default_fn!(usize, default_audio_kernel_size, 3);
serde_default_fn!(usize, default_audio_mlp_ratio, 4);
serde_default_fn!(usize, default_audio_input_channels, 1);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct MuseSparkTextConfig {
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub layer_types: Option<Vec<TextAttentionType>>,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_post_norm_eps")]
    pub post_norm_eps: f64,
    #[serde(default = "default_qk_scale_factor")]
    pub qk_scale_factor: f64,
    #[serde(default = "default_output_multiplier")]
    pub output_multiplier: f64,
    #[serde(default = "default_final_logit_softcapping")]
    pub final_logit_softcapping: f64,
    #[serde(default = "default_residual_gate_temperature")]
    pub residual_gate_temperature: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,

    // Latent-space MoE on every layer
    #[serde(alias = "n_routed_experts", alias = "num_experts")]
    pub moe_num_experts: usize,
    #[serde(alias = "num_experts_per_tok", alias = "top_k")]
    pub moe_top_k: usize,
    pub moe_hidden_size: usize,
    pub moe_intermediate_size: usize,
    #[serde(default = "default_routed_scaling")]
    pub routed_scaling_factor: f64,
    #[serde(default = "default_norm_topk_prob")]
    pub norm_topk_prob: bool,

    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl MuseSparkTextConfig {
    pub fn is_sliding_layer(&self, layer_idx: usize) -> bool {
        self.layer_types
            .as_ref()
            .and_then(|t| t.get(layer_idx))
            .is_some_and(|t| matches!(t, TextAttentionType::SlidingAttention))
    }

    pub fn window_for_layer(&self, layer_idx: usize) -> Option<usize> {
        self.is_sliding_layer(layer_idx)
            .then_some(self.sliding_window)
            .flatten()
    }
}

/// Causal conv pyramid over raw audio waveform (no spectrogram, no attention).
#[derive(Debug, Clone, inference_json::FromJson)]
pub struct MuseSparkAudioConfig {
    pub patch_sizes: Vec<usize>,
    pub channels: Vec<usize>,
    pub depths: Vec<usize>,
    #[serde(default = "default_audio_kernel_size")]
    pub kernel_size: usize,
    #[serde(default = "default_audio_mlp_ratio")]
    pub mlp_ratio: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_audio_input_channels")]
    pub input_channels: usize,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct MuseSparkConfig {
    #[serde(default)]
    pub image_token_id: u32,
    #[serde(default)]
    pub audio_token_id: Option<u32>,
    /// Optional Muse Glimmer vision config; when present, reuses `muse_glimmer::vision::VisionModel`.
    #[serde(default)]
    pub vision_config: Option<MuseGlimmerConfig>,
    #[serde(default)]
    pub audio_config: Option<MuseSparkAudioConfig>,
    pub text_config: MuseSparkTextConfig,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl MuseSparkConfig {
    pub fn propagate_quantization_config(&mut self) {
        if self.text_config.quantization_config.is_none() && self.quantization_config.is_some() {
            self.text_config.quantization_config = self.quantization_config.clone();
        }
    }
}
