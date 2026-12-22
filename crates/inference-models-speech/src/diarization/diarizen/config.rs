//! Configuration types for DiariZen (WavLM-Conformer segmentation, WeSpeaker ResNet34
//! speaker embeddings, and VBx clustering).

use serde::{Deserialize, Serialize};

fn default_sample_rate() -> u32 {
    16_000
}
fn default_max_speakers_per_chunk() -> usize {
    4
}
fn default_max_overlap() -> usize {
    2
}
fn default_chunk_seconds() -> f64 {
    16.0
}
fn default_step_ratio() -> f64 {
    0.1
}
fn default_frame_seconds() -> f64 {
    0.02
}
fn default_embed_dim() -> usize {
    256
}
fn default_lda_dim() -> usize {
    128
}
fn default_fa() -> f64 {
    0.07
}
fn default_fb() -> f64 {
    0.8
}
fn default_ahc_threshold() -> f64 {
    0.6
}
fn default_max_iters() -> usize {
    20
}
fn default_min_speakers() -> usize {
    1
}
fn default_max_speakers() -> usize {
    20
}
fn default_min_active_frames() -> usize {
    10
}
fn default_median_filter() -> usize {
    5
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct WavLmLayerShape {
    pub q_dim: usize,
    pub ffn_dim: usize,
    pub num_heads: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct WavLmConformerConfig {
    pub feat_dim: usize,
    pub conformer_dim: usize,
    pub conformer_ffn: usize,
    pub conformer_heads: usize,
    pub conformer_layers: usize,
    pub layer_shapes: Vec<WavLmLayerShape>,
    #[serde(default = "default_max_speakers_per_chunk")]
    pub max_speakers_per_chunk: usize,
    #[serde(default = "default_max_overlap")]
    pub max_overlap: usize,
}

impl WavLmConformerConfig {
    /// Powerset class count for `max_speakers_per_chunk` and `max_overlap`
    /// (`1 + 4 + 6 = 11` for 4 speakers, max 2 overlapping).
    pub fn powerset_classes(&self) -> usize {
        let mut total = 1usize; // silence
        if self.max_overlap >= 1 {
            total += self.max_speakers_per_chunk;
        }
        if self.max_overlap >= 2 && self.max_speakers_per_chunk >= 2 {
            total += self.max_speakers_per_chunk * (self.max_speakers_per_chunk - 1) / 2;
        }
        total
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct WeSpeakerConfig {
    #[serde(default = "default_embed_dim")]
    pub embed_dim: usize,
    #[serde(default)]
    pub fbank_bins: usize,
    #[serde(default)]
    pub hidden_dim: usize,
}

impl Default for WeSpeakerConfig {
    fn default() -> Self {
        Self {
            embed_dim: default_embed_dim(),
            fbank_bins: 80,
            hidden_dim: 64,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VbxConfig {
    #[serde(default = "default_ahc_threshold")]
    pub ahc_threshold: f64,
    #[serde(default = "default_fa")]
    pub fa: f64,
    #[serde(default = "default_fb")]
    pub fb: f64,
    #[serde(default = "default_max_iters")]
    pub max_iters: usize,
    #[serde(default = "default_min_speakers")]
    pub min_speakers: usize,
    #[serde(default = "default_max_speakers")]
    pub max_speakers: usize,
    #[serde(default = "default_lda_dim")]
    pub lda_dim: usize,
    #[serde(default = "default_min_active_frames")]
    pub min_active_frames: usize,
}

impl Default for VbxConfig {
    fn default() -> Self {
        Self {
            ahc_threshold: default_ahc_threshold(),
            fa: default_fa(),
            fb: default_fb(),
            max_iters: default_max_iters(),
            min_speakers: default_min_speakers(),
            max_speakers: default_max_speakers(),
            lda_dim: default_lda_dim(),
            min_active_frames: default_min_active_frames(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DiariZenConfig {
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,
    #[serde(default = "default_chunk_seconds")]
    pub chunk_seconds: f64,
    #[serde(default = "default_step_ratio")]
    pub step_ratio: f64,
    #[serde(default = "default_frame_seconds")]
    pub frame_seconds: f64,
    #[serde(default = "default_median_filter")]
    pub median_filter: usize,
    pub segmentation: WavLmConformerConfig,
    #[serde(default)]
    pub wespeaker: WeSpeakerConfig,
    #[serde(default)]
    pub clustering: VbxConfig,
}
