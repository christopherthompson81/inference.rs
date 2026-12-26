use inference_quant::QuantizedConfig;

use crate::qwen2_audio::config::AudioConfig;
use crate::qwen3_asr::config::TextConfig;

// the only projector the release and llama.cpp have: a stride-2 depthwise convolution, then two linears
const PROJECTOR: &str = "mlp";
const PROJECTOR_STRIDE: usize = 2;

/// Higgs Audio v3 STT's config (`HiggsAudio3Model`).
#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Config {
    pub audio_encoder_config: AudioConfig,
    pub text_config: TextConfig,
    pub audio_in_token_idx: u32,
    pub chunk_size_seconds: f64,
    pub projector_type: String,
    pub projector_temporal_downsample: usize,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl Config {
    pub fn parse(json: &str) -> anyhow::Result<Self> {
        let config = Self::from_json(json)?;
        anyhow::ensure!(
            config.projector_type == PROJECTOR
                && config.projector_temporal_downsample == PROJECTOR_STRIDE,
            "Higgs Audio with a `{}` projector over {} positions is not supported",
            config.projector_type,
            config.projector_temporal_downsample
        );
        anyhow::ensure!(
            config.chunk_size_seconds > 0.0,
            "Higgs Audio's `chunk_size_seconds` is {}",
            config.chunk_size_seconds
        );
        Ok(config)
    }

    /// The Qwen3 decoder. Its config says the head is tied, but the checkpoint holds one of its own.
    pub fn text(&self) -> crate::qwen3::Config {
        crate::qwen3::Config {
            tie_word_embeddings: false,
            quantization_config: self.quantization_config.clone(),
            ..self.text_config.qwen3()
        }
    }
}
