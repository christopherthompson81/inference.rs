//! Configuration types for Chatterbox TTS (T3 speech-token LM and S3Gen decoder/vocoder).

use serde::{Deserialize, Serialize};

fn default_t3_hidden() -> usize {
    1024
}
fn default_t3_inter() -> usize {
    4096
}
fn default_t3_layers() -> usize {
    30
}
fn default_t3_heads() -> usize {
    16
}
fn default_t3_head_dim() -> usize {
    64
}
fn default_text_vocab() -> usize {
    704
}
fn default_speech_vocab() -> usize {
    6563
}
fn default_start_speech_token() -> u32 {
    6561
}
fn default_stop_speech_token() -> u32 {
    6562
}
fn default_max_text_len() -> usize {
    2048
}
fn default_max_speech_len() -> usize {
    4096
}
fn default_speaker_dim() -> usize {
    256
}
fn default_perceiver_queries() -> usize {
    32
}
fn default_rms_eps() -> f64 {
    1e-5
}
fn default_rope_theta() -> f32 {
    500_000.0
}
fn default_mel_bins() -> usize {
    80
}
fn default_xvec_dim() -> usize {
    192
}
fn default_sample_rate() -> usize {
    24_000
}
fn default_hop_size() -> usize {
    480
}
fn default_n_fft() -> usize {
    16
}
fn default_s3_hidden() -> usize {
    512
}
fn default_s3_layers() -> usize {
    4
}
fn default_cfm_steps() -> usize {
    10
}
fn default_cfg_weight() -> f32 {
    0.5
}
fn default_temperature() -> f32 {
    0.8
}
fn default_top_p() -> f32 {
    1.0
}
fn default_min_p() -> f32 {
    0.05
}
fn default_repetition_penalty() -> f32 {
    1.2
}
fn default_exaggeration() -> f32 {
    0.5
}
fn default_max_new_tokens() -> usize {
    1000
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct T3Config {
    #[serde(default = "default_t3_hidden")]
    pub hidden_size: usize,
    #[serde(default = "default_t3_inter")]
    pub intermediate_size: usize,
    #[serde(default = "default_t3_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_t3_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_t3_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_text_vocab")]
    pub text_tokens_dict_size: usize,
    #[serde(default = "default_speech_vocab")]
    pub speech_tokens_dict_size: usize,
    #[serde(default = "default_start_speech_token")]
    pub start_speech_token: u32,
    #[serde(default = "default_stop_speech_token")]
    pub stop_speech_token: u32,
    #[serde(default = "default_max_text_len")]
    pub max_text_tokens: usize,
    #[serde(default = "default_max_speech_len")]
    pub max_speech_tokens: usize,
    #[serde(default = "default_speaker_dim")]
    pub speaker_embed_size: usize,
    #[serde(default = "default_perceiver_queries")]
    pub perceiver_query_tokens: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub alignment_layer: Option<usize>,
}

impl Default for T3Config {
    fn default() -> Self {
        Self {
            hidden_size: default_t3_hidden(),
            intermediate_size: default_t3_inter(),
            num_hidden_layers: default_t3_layers(),
            num_attention_heads: default_t3_heads(),
            head_dim: default_t3_head_dim(),
            text_tokens_dict_size: default_text_vocab(),
            speech_tokens_dict_size: default_speech_vocab(),
            start_speech_token: default_start_speech_token(),
            stop_speech_token: default_stop_speech_token(),
            max_text_tokens: default_max_text_len(),
            max_speech_tokens: default_max_speech_len(),
            speaker_embed_size: default_speaker_dim(),
            perceiver_query_tokens: default_perceiver_queries(),
            rms_norm_eps: default_rms_eps(),
            rope_theta: default_rope_theta(),
            alignment_layer: None,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct S3GenConfig {
    #[serde(default = "default_speech_vocab")]
    pub speech_vocab_size: usize,
    #[serde(default = "default_s3_hidden")]
    pub hidden_size: usize,
    #[serde(default = "default_s3_layers")]
    pub num_cfm_layers: usize,
    #[serde(default = "default_mel_bins")]
    pub n_mels: usize,
    #[serde(default = "default_xvec_dim")]
    pub xvector_dim: usize,
    #[serde(default = "default_sample_rate")]
    pub sample_rate: usize,
    #[serde(default = "default_hop_size")]
    pub hop_size: usize,
    #[serde(default = "default_n_fft")]
    pub istft_n_fft: usize,
    #[serde(default = "default_cfm_steps")]
    pub cfm_steps: usize,
    #[serde(default)]
    pub meanflow: bool,
}

impl Default for S3GenConfig {
    fn default() -> Self {
        Self {
            speech_vocab_size: default_speech_vocab(),
            hidden_size: default_s3_hidden(),
            num_cfm_layers: default_s3_layers(),
            n_mels: default_mel_bins(),
            xvector_dim: default_xvec_dim(),
            sample_rate: default_sample_rate(),
            hop_size: default_hop_size(),
            istft_n_fft: default_n_fft(),
            cfm_steps: default_cfm_steps(),
            meanflow: false,
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ChatterboxConfig {
    #[serde(default)]
    pub t3: T3Config,
    #[serde(default)]
    pub s3gen: S3GenConfig,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
pub struct ChatterboxSampling {
    #[serde(default = "default_max_new_tokens")]
    pub max_new_tokens: usize,
    #[serde(default = "default_cfg_weight")]
    pub cfg_weight: f32,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default = "default_min_p")]
    pub min_p: f32,
    #[serde(default = "default_repetition_penalty")]
    pub repetition_penalty: f32,
    #[serde(default = "default_exaggeration")]
    pub exaggeration: f32,
    #[serde(default = "default_cfm_steps")]
    pub cfm_steps: usize,
}

impl Default for ChatterboxSampling {
    fn default() -> Self {
        Self {
            max_new_tokens: default_max_new_tokens(),
            cfg_weight: default_cfg_weight(),
            temperature: default_temperature(),
            top_p: default_top_p(),
            min_p: default_min_p(),
            repetition_penalty: default_repetition_penalty(),
            exaggeration: default_exaggeration(),
            cfm_steps: default_cfm_steps(),
        }
    }
}
