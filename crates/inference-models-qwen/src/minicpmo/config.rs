use inference_nn::audio::whisper::{
    WhisperEncoderConfig, WhisperLayerConfig, WhisperLayerNames, WhisperPositions,
};
use inference_quant::QuantizedConfig;

use crate::{
    layers::Activation,
    minicpm_v::config::{DownsampleMode, MiniCpmVConfig, MropeMode},
    qwen2,
    qwen3_5::TextConfig,
    serde_default_fn,
    vision::siglip,
};

serde_default_fn!(bool, default_true, true);
serde_default_fn!(usize, default_insert_layer_id, 6);
serde_default_fn!(usize, default_audio_pool_step, 5);
serde_default_fn!(f32, default_audio_chunk_length, 1.0);
serde_default_fn!(usize, default_scale_resolution, 448);
serde_default_fn!(usize, default_max_slice_nums, 9);
serde_default_fn!(usize, default_num_mel_bins, 80);
serde_default_fn!(usize, default_max_source_positions, 1500);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct MiniCpmOConfig {
    #[serde(flatten)]
    pub text_config: qwen2::Config,
    pub vision_config: siglip::SiglipVisionConfig,
    pub vision_batch_size: usize,
    pub query_num: usize,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct MiniCpmO5SliceConfig {
    #[serde(default = "default_scale_resolution")]
    pub scale_resolution: usize,
    #[serde(default = "default_max_slice_nums")]
    pub max_slice_nums: usize,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct MiniCpmO5AudioConfig {
    pub d_model: usize,
    pub encoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    #[serde(default = "default_num_mel_bins")]
    pub num_mel_bins: usize,
    #[serde(default = "default_max_source_positions")]
    pub max_source_positions: usize,
}

impl MiniCpmO5AudioConfig {
    pub fn encoder(&self) -> WhisperEncoderConfig {
        WhisperEncoderConfig {
            layer: WhisperLayerConfig {
                d_model: self.d_model,
                num_heads: self.encoder_attention_heads,
                ffn_dim: self.encoder_ffn_dim,
                activation: Activation::Gelu,
                layer_norm_eps: 1e-5,
                k_bias: false,
                names: WhisperLayerNames::Whisper,
            },
            num_layers: self.encoder_layers,
            num_mel_bins: self.num_mel_bins,
            max_source_positions: self.max_source_positions,
            positions: WhisperPositions::Learned,
        }
    }

    pub fn weight_elems(&self) -> usize {
        let conv = (self.num_mel_bins * self.d_model + self.d_model * self.d_model) * 3;
        let pos = self.max_source_positions * self.d_model;
        let layer = 4 * self.d_model * self.d_model + 2 * self.d_model * self.encoder_ffn_dim;
        conv + pos + self.encoder_layers * layer
    }
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct MiniCpmO5Config {
    #[serde(flatten)]
    pub text_config: TextConfig,
    pub vision_config: siglip::SiglipVisionConfig,
    #[serde(default)]
    pub audio_config: Option<MiniCpmO5AudioConfig>,
    #[serde(default = "default_true")]
    pub init_vision: bool,
    #[serde(default = "default_true")]
    pub init_audio: bool,
    #[serde(default = "default_insert_layer_id")]
    pub insert_layer_id: usize,
    #[serde(default)]
    pub downsample_mode: DownsampleMode,
    #[serde(default)]
    pub mrope_mode: Option<MropeMode>,
    #[serde(default)]
    pub slice_config: Option<MiniCpmO5SliceConfig>,
    #[serde(default = "default_audio_pool_step")]
    pub audio_pool_step: usize,
    #[serde(default = "default_audio_chunk_length")]
    pub audio_chunk_length: f32,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
    #[serde(default, rename = "_inference_mtp")]
    pub mtp: bool,
    #[serde(default, rename = "_inference_mtp_checkpoint")]
    pub mtp_checkpoint: Option<String>,
}

impl MiniCpmO5Config {
    pub fn scale_resolution(&self) -> usize {
        self.slice_config
            .as_ref()
            .map_or(default_scale_resolution(), |c| c.scale_resolution)
    }

    pub fn max_slice_nums(&self) -> usize {
        self.slice_config
            .as_ref()
            .map_or(default_max_slice_nums(), |c| c.max_slice_nums)
    }

    /// Constructs the equivalent `MiniCpmVConfig` for reusing `MiniCpmVTower` and `MiniCpmVImagePrompt`.
    pub fn as_vision_config(&self, image_token_id: u32) -> MiniCpmVConfig {
        MiniCpmVConfig {
            text_config: self.text_config.clone(),
            vision_config: self.vision_config.clone(),
            insert_layer_id: self.insert_layer_id,
            downsample_mode: self.downsample_mode,
            mrope_mode: self.mrope_mode,
            image_token_id,
            video_token_id: None,
            newline_id: None,
            scale_resolution: self.scale_resolution(),
            max_slice_nums: self.max_slice_nums(),
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            mtp: self.mtp,
            mtp_checkpoint: self.mtp_checkpoint.clone(),
        }
    }

    pub fn tower_elems(&self) -> usize {
        let vision = if self.init_vision {
            self.as_vision_config(0).tower_elems()
        } else {
            0
        };
        let audio = if self.init_audio {
            self.audio_config.as_ref().map_or(0, |a| {
                let proj = a.d_model * self.text_config.hidden_size
                    + self.text_config.hidden_size * self.text_config.hidden_size;
                a.weight_elems() + proj
            })
        } else {
            0
        };
        vision + audio
    }

    pub fn tower_act_elems(&self) -> usize {
        self.as_vision_config(0).tower_act_elems()
    }
}

/// Distinguishes MiniCPM-o 5.x (Qwen3.5/MoE + MiniCPM-V 4.7 vision + Whisper audio) from MiniCPM-o 2.6 (Qwen2).
pub fn is_minicpmo_v5(config: &str) -> bool {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(config) else {
        return false;
    };
    if value
        .get("text_model_type")
        .and_then(|v| v.as_str())
        .is_some_and(|s| s.starts_with("qwen3_5"))
    {
        return true;
    }
    if value
        .get("vision_config")
        .and_then(|v| v.get("model_type"))
        .and_then(|v| v.as_str())
        == Some("minicpmv4_7_vision")
    {
        return true;
    }
    value.get("mrope_mode").and_then(|v| v.as_str()) == Some("canvas")
}
