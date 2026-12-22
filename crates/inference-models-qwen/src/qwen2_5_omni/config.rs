//! Qwen2.5-Omni thinker configuration (`Qwen2_5OmniModel` / `Qwen2_5OmniForConditionalGeneration`).

use inference_quant::QuantizedConfig;

use crate::layers::Activation;
use crate::qwen2vl::config::{AttentionType, MRopeScaling};
use crate::serde_default_fn;
pub use crate::vision::qwen2_5_vl::VisionConfig;

serde_default_fn!(bool, default_false, false);
serde_default_fn!(usize, default_n_window, 100);
serde_default_fn!(usize, default_max_window_layers, 28);
serde_default_fn!(f64, default_seconds_per_chunk, 2.0);
serde_default_fn!(f64, default_position_id_per_seconds, 25.0);
serde_default_fn!(Activation, default_gelu, Activation::Gelu);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct AudioConfig {
    pub d_model: usize,
    pub encoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    pub num_mel_bins: usize,
    pub output_dim: usize,
    #[serde(default = "default_n_window")]
    pub n_window: usize,
    #[serde(default = "default_gelu")]
    pub activation_function: Activation,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub rope_scaling: MRopeScaling,
    #[serde(default)]
    pub use_sliding_window: bool,
    pub sliding_window: Option<usize>,
    #[serde(default = "default_max_window_layers")]
    pub max_window_layers: usize,
    #[serde(default)]
    pub layer_types: Option<Vec<AttentionType>>,
    #[serde(default = "default_false")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl TextConfig {
    pub fn qwen_vl_config(
        &self,
        vision_config: VisionConfig,
        image_token_id: u32,
        video_token_id: u32,
        tie_word_embeddings: bool,
        quantization_config: Option<QuantizedConfig>,
    ) -> crate::qwen2_5_vl::Config {
        crate::qwen2_5_vl::Config {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_key_value_heads,
            hidden_act: self.hidden_act,
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            tie_word_embeddings: tie_word_embeddings || self.tie_word_embeddings,
            rope_theta: self.rope_theta,
            use_sliding_window: self.use_sliding_window,
            sliding_window: self.sliding_window,
            max_window_layers: self.max_window_layers,
            layer_types: self.layer_types.clone(),
            vision_config,
            rope_scaling: self.rope_scaling.clone(),
            quantization_config: quantization_config.or_else(|| self.quantization_config.clone()),
            image_token_id,
            video_token_id,
        }
    }
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct ThinkerConfig {
    pub audio_config: AudioConfig,
    pub vision_config: VisionConfig,
    pub text_config: TextConfig,
    pub audio_token_id: u32,
    pub image_token_id: u32,
    pub video_token_id: u32,
    #[serde(default)]
    pub audio_start_token_id: Option<u32>,
    #[serde(default)]
    pub audio_end_token_id: Option<u32>,
    #[serde(default)]
    pub vision_start_token_id: Option<u32>,
    #[serde(default)]
    pub vision_end_token_id: Option<u32>,
    #[serde(default = "default_seconds_per_chunk")]
    pub seconds_per_chunk: f64,
    #[serde(default = "default_position_id_per_seconds")]
    pub position_id_per_seconds: f64,
    #[serde(default = "default_false")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Config {
    pub thinker_config: ThinkerConfig,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}
