use inference_quant::QuantizedConfig;

use crate::qwen3_5::TextConfig;
use crate::qwen3_asr::config::{AudioAttention, AudioConfig};

pub const ENCODER_TYPE: &str = "fish_qwen3_audio_encoder";
const ROTARY: &str = "rope";
const WHOLE_CLIP: &str = "sample";

#[derive(inference_json::FromJson)]
struct EncoderAttention {
    model_type: String,
    pe_mode: String,
    rope_base: f32,
    // how many tokens before and after itself one sees
    attention_window_size: [usize; 2],
    attention_segment_mode: String,
    first_layer_attention_window_size: Option<serde_json::Value>,
}

#[derive(inference_json::FromJson)]
struct RawConfig {
    audio_encoder_config: serde_json::Value,
    // Fish's text-to-speech models share the class and have one
    audio_decoder_config: Option<serde_json::Value>,
    audio_pad_token_id: u32,
    text_config: TextConfig,
    quantization_config: Option<QuantizedConfig>,
    #[serde(default, rename = "_inference_mtp")]
    mtp: bool,
    #[serde(default, rename = "_inference_mtp_checkpoint")]
    mtp_checkpoint: Option<String>,
}

#[derive(Debug, Clone)]
pub struct FishRealtimeConfig {
    pub audio_config: AudioConfig,
    pub text_config: TextConfig,
    pub audio_token_id: u32,
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
    pub mtp: bool,
    pub mtp_checkpoint: Option<String>,
}

impl EncoderAttention {
    fn causal(&self) -> anyhow::Result<AudioAttention> {
        let [before, after] = self.attention_window_size;
        anyhow::ensure!(
            self.model_type == ENCODER_TYPE
                && self.pe_mode == ROTARY
                && self.attention_segment_mode == WHOLE_CLIP
                && self.first_layer_attention_window_size.is_none()
                && before > 0
                && after == 0,
            "Fish Realtime runs a `{ENCODER_TYPE}` with rotary positions and one causal window over the clip, not \
             `{}` with `{}` positions, `{}` segments and a window of {before} before and {after} after",
            self.model_type,
            self.pe_mode,
            self.attention_segment_mode,
        );
        Ok(AudioAttention::Causal {
            window: before + 1,
            theta: self.rope_base,
        })
    }
}

impl FishRealtimeConfig {
    pub fn parse(json: &str) -> anyhow::Result<Self> {
        let raw: RawConfig = serde_json::from_str(json)?;
        anyhow::ensure!(
            raw.audio_decoder_config.is_none(),
            "this `FishOmniModel` speaks (it has an `audio_decoder_config`); only Fish Realtime's thinker, which hears \
             and writes, is supported"
        );
        let attention: EncoderAttention = serde_json::from_value(raw.audio_encoder_config.clone())?;
        let mut audio_config: AudioConfig = serde_json::from_value(raw.audio_encoder_config)?;
        audio_config.attention = attention.causal()?;
        let mut text_config = raw.text_config;
        text_config.check_experts(text_config.is_moe())?;
        if raw.quantization_config.is_some() {
            text_config
                .quantization_config
                .clone_from(&raw.quantization_config);
        }
        Ok(Self {
            audio_config,
            audio_token_id: raw.audio_pad_token_id,
            tie_word_embeddings: text_config.tie_word_embeddings,
            text_config,
            quantization_config: raw.quantization_config,
            mtp: raw.mtp,
            mtp_checkpoint: raw.mtp_checkpoint,
        })
    }
}
