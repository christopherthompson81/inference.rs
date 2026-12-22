//! Configuration types for OmniVoice and the Higgs Audio v2 codec.

use serde::{Deserialize, Serialize};

fn default_num_codebooks() -> usize {
    8
}

fn default_audio_vocab_size() -> usize {
    1025
}

fn default_audio_mask_id() -> usize {
    1024
}

fn default_audio_codebook_weights() -> Vec<f32> {
    vec![8.0, 8.0, 6.0, 6.0, 4.0, 4.0, 2.0, 2.0]
}

fn default_hidden_size() -> usize {
    1024
}

fn default_intermediate_size() -> usize {
    3072
}

fn default_num_hidden_layers() -> usize {
    28
}

fn default_num_attention_heads() -> usize {
    16
}

fn default_num_key_value_heads() -> usize {
    8
}

fn default_head_dim() -> usize {
    128
}

fn default_vocab_size() -> usize {
    151_676
}

fn default_max_pos() -> usize {
    32_768
}

fn default_rms_norm_eps() -> f64 {
    1e-6
}

fn default_rope_theta() -> f32 {
    1_000_000.0
}

fn default_sample_rate() -> usize {
    24_000
}

fn default_hop_length() -> usize {
    960
}

fn default_codebook_size() -> usize {
    1024
}

fn default_codebook_dim() -> usize {
    64
}

fn default_codec_channels() -> usize {
    512
}

fn default_codec_ratios() -> Vec<usize> {
    vec![8, 5, 4, 2, 3]
}

fn default_num_steps() -> usize {
    32
}

fn default_guidance_scale() -> f32 {
    2.0
}

fn default_class_temp() -> f32 {
    0.0
}

fn default_position_temp() -> f32 {
    5.0
}

fn default_t_shift() -> f32 {
    0.1
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct OmniVoiceLlmConfig {
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_num_key_value_heads")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

impl Default for OmniVoiceLlmConfig {
    fn default() -> Self {
        Self {
            vocab_size: default_vocab_size(),
            hidden_size: default_hidden_size(),
            intermediate_size: default_intermediate_size(),
            num_hidden_layers: default_num_hidden_layers(),
            num_attention_heads: default_num_attention_heads(),
            num_key_value_heads: default_num_key_value_heads(),
            head_dim: default_head_dim(),
            max_position_embeddings: default_max_pos(),
            rms_norm_eps: default_rms_norm_eps(),
            rope_theta: default_rope_theta(),
            tie_word_embeddings: true,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct HiggsCodecConfig {
    #[serde(default = "default_sample_rate")]
    pub sample_rate: usize,
    #[serde(default = "default_hop_length")]
    pub hop_length: usize,
    #[serde(default = "default_num_codebooks")]
    pub num_codebooks: usize,
    #[serde(default = "default_codebook_size")]
    pub codebook_size: usize,
    #[serde(default = "default_codebook_dim")]
    pub codebook_dim: usize,
    #[serde(default = "default_codec_channels")]
    pub hidden_size: usize,
    #[serde(default = "default_codec_ratios")]
    pub ratios: Vec<usize>,
    #[serde(default)]
    pub semantic_hidden_size: Option<usize>,
}

impl Default for HiggsCodecConfig {
    fn default() -> Self {
        Self {
            sample_rate: default_sample_rate(),
            hop_length: default_hop_length(),
            num_codebooks: default_num_codebooks(),
            codebook_size: default_codebook_size(),
            codebook_dim: default_codebook_dim(),
            hidden_size: default_codec_channels(),
            ratios: default_codec_ratios(),
            semantic_hidden_size: None,
        }
    }
}

impl HiggsCodecConfig {
    pub fn frame_rate(&self) -> f32 {
        #[allow(clippy::cast_precision_loss)]
        let sr = self.sample_rate as f32;
        #[allow(clippy::cast_precision_loss)]
        let hop = self.hop_length.max(1) as f32;
        sr / hop
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct OmniVoiceConfig {
    #[serde(default)]
    pub llm_config: OmniVoiceLlmConfig,
    #[serde(default = "default_num_codebooks")]
    pub num_audio_codebooks: usize,
    #[serde(default = "default_audio_vocab_size")]
    pub audio_vocab_size: usize,
    #[serde(default = "default_audio_mask_id")]
    pub audio_mask_id: usize,
    #[serde(default = "default_audio_codebook_weights")]
    pub audio_codebook_weights: Vec<f32>,
    #[serde(default)]
    pub audio_tokenizer: HiggsCodecConfig,
}

impl Default for OmniVoiceConfig {
    fn default() -> Self {
        Self {
            llm_config: OmniVoiceLlmConfig::default(),
            num_audio_codebooks: default_num_codebooks(),
            audio_vocab_size: default_audio_vocab_size(),
            audio_mask_id: default_audio_mask_id(),
            audio_codebook_weights: default_audio_codebook_weights(),
            audio_tokenizer: HiggsCodecConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
pub struct OmniVoiceSampling {
    #[serde(default = "default_num_steps")]
    pub num_step: usize,
    #[serde(default = "default_guidance_scale")]
    pub guidance_scale: f32,
    #[serde(default = "default_class_temp")]
    pub class_temperature: f32,
    #[serde(default = "default_position_temp")]
    pub position_temperature: f32,
    #[serde(default = "default_t_shift")]
    pub t_shift: f32,
    #[serde(default)]
    pub top_k: Option<usize>,
}

impl Default for OmniVoiceSampling {
    fn default() -> Self {
        Self {
            num_step: default_num_steps(),
            guidance_scale: default_guidance_scale(),
            class_temperature: default_class_temp(),
            position_temperature: default_position_temp(),
            t_shift: default_t_shift(),
            top_k: None,
        }
    }
}
