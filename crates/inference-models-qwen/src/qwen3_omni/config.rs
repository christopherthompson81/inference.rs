//! Qwen3-Omni thinker configuration (`Qwen3OmniMoeForConditionalGeneration`).

use inference_quant::QuantizedConfig;

use crate::qwen3_asr::config::AudioConfig;
use crate::serde_default_fn;
pub use crate::vision::qwen3_vl::VisionConfig;
pub use inference_nn::decoder::qwen3_vl::{MRopeScaling, TextConfig};

serde_default_fn!(bool, default_false, false);
serde_default_fn!(f64, default_position_id_per_seconds, 13.0);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct ThinkerConfig {
    pub audio_config: AudioConfig,
    pub vision_config: VisionConfig,
    pub text_config: TextConfig,
    pub audio_token_id: u32,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub audio_start_token_id: u32,
    pub audio_end_token_id: u32,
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
