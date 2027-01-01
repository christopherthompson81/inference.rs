//! MAGI-2 (Sand AI) unified audio-video Diffusion Transformer (DiT) with Multi-Head Latent MoE,
//! Manifold-Constrained Hyper-Connections (mHC), TurboVAED 3D video decoder, EAR-VAE stereo audio
//! decoder, and `comfy_quant` W3A8/W4A8/W5A8/W6A8 + mmap shard streaming support.

pub mod ear_vae;
pub mod pipeline;
pub mod rope;
pub mod streaming;
pub mod text_encoder;
pub mod transformer;
pub mod turbo_vaed;
pub mod w3a8;

use inference_tensor::{Device, Result, Tensor};
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const VIDEO_MODALITY: u32 = 0;
pub const AUDIO_MODALITY: u32 = 1;
pub const TEXT_MODALITY: u32 = 2;
pub const NUM_MODALITY: usize = 3;

/// Manifold-constrained hyper-connections (`mhc_config`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Magi2MhcConfig {
    #[serde(default = "default_num_stream")]
    pub num_stream: usize,
}

fn default_num_stream() -> usize {
    4
}

impl Default for Magi2MhcConfig {
    fn default() -> Self {
        Self {
            num_stream: default_num_stream(),
        }
    }
}

/// Multi-head latent MoE configuration (`moe_config`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Magi2MoEConfig {
    #[serde(default = "default_num_experts")]
    pub num_experts: usize,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default = "default_route_scale")]
    pub route_scale: f32,
    #[serde(default = "default_moe_num_heads")]
    pub num_heads: usize,
    #[serde(default = "default_moe_layers")]
    pub moe_layers: Vec<usize>,
    #[serde(default = "default_expert_intermediate_size")]
    pub expert_intermediate_size: usize,
    #[serde(default = "default_expert_intermediate_size")]
    pub shared_expert_intermediate_size: usize,
    #[serde(default = "default_expert_intermediate_size")]
    pub modality_specific_expert_intermediate_size: usize,
    #[serde(default)]
    pub split_merge_intermediate_size: Option<usize>,
}

fn default_num_experts() -> usize {
    256
}
fn default_top_k() -> usize {
    8
}
fn default_route_scale() -> f32 {
    5.16
}
fn default_moe_num_heads() -> usize {
    16
}
fn default_moe_layers() -> Vec<usize> {
    (2..38).collect()
}
fn default_expert_intermediate_size() -> usize {
    2048
}

impl Default for Magi2MoEConfig {
    fn default() -> Self {
        Self {
            num_experts: default_num_experts(),
            top_k: default_top_k(),
            route_scale: default_route_scale(),
            num_heads: default_moe_num_heads(),
            moe_layers: default_moe_layers(),
            expert_intermediate_size: default_expert_intermediate_size(),
            shared_expert_intermediate_size: default_expert_intermediate_size(),
            modality_specific_expert_intermediate_size: default_expert_intermediate_size(),
            split_merge_intermediate_size: Some(8192),
        }
    }
}

/// Core MAGI-2 DiT architecture config (`config.json`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Magi2Config {
    #[serde(default = "default_num_layers")]
    pub num_layers: usize,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_num_heads_q")]
    pub num_heads_q: usize,
    #[serde(default = "default_num_heads_kv")]
    pub num_heads_kv: usize,
    #[serde(default = "default_video_in_channels")]
    pub video_in_channels: usize,
    #[serde(default = "default_audio_in_channels")]
    pub audio_in_channels: usize,
    #[serde(default = "default_text_in_channels")]
    pub text_in_channels: usize,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_mm_layers")]
    pub mm_layers: Vec<usize>,
    #[serde(default = "default_true")]
    pub use_multimodal_rope: bool,
    #[serde(default)]
    pub mhc_config: Magi2MhcConfig,
    #[serde(default)]
    pub moe_config: Magi2MoEConfig,
}

fn default_num_layers() -> usize {
    40
}
fn default_hidden_size() -> usize {
    6144
}
fn default_head_dim() -> usize {
    128
}
fn default_num_heads_q() -> usize {
    64
}
fn default_num_heads_kv() -> usize {
    8
}
fn default_video_in_channels() -> usize {
    48
}
fn default_audio_in_channels() -> usize {
    64
}
fn default_text_in_channels() -> usize {
    5120
}
fn default_intermediate_size() -> usize {
    16384
}
fn default_mm_layers() -> Vec<usize> {
    vec![0, 1, 38, 39]
}
fn default_true() -> bool {
    true
}

impl Default for Magi2Config {
    fn default() -> Self {
        Self {
            num_layers: default_num_layers(),
            hidden_size: default_hidden_size(),
            head_dim: default_head_dim(),
            num_heads_q: default_num_heads_q(),
            num_heads_kv: default_num_heads_kv(),
            video_in_channels: default_video_in_channels(),
            audio_in_channels: default_audio_in_channels(),
            text_in_channels: default_text_in_channels(),
            intermediate_size: default_intermediate_size(),
            mm_layers: default_mm_layers(),
            use_multimodal_rope: true,
            mhc_config: Magi2MhcConfig::default(),
            moe_config: Magi2MoEConfig::default(),
        }
    }
}

impl Magi2Config {
    pub fn is_mm_layer(&self, layer_idx: usize) -> bool {
        self.mm_layers.contains(&layer_idx)
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        self.moe_config.moe_layers.contains(&layer_idx)
    }

    pub fn residual_width(&self) -> usize {
        self.hidden_size * self.mhc_config.num_stream
    }

    pub fn split_merge_width(&self) -> usize {
        self.moe_config
            .split_merge_intermediate_size
            .unwrap_or(self.hidden_size)
    }
}

/// Token sequence timing layout (`data_proxy_config`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Magi2DataProxyConfig {
    #[serde(default = "default_time_channel_dim")]
    pub time_channel_dim: usize,
    #[serde(default = "default_audio_latent_fps")]
    pub audio_latent_fps: f64,
    #[serde(default = "default_time_pos_fps")]
    pub time_pos_fps: f64,
}

fn default_time_channel_dim() -> usize {
    64
}
fn default_audio_latent_fps() -> f64 {
    44100.0 / 1024.0
}
fn default_time_pos_fps() -> f64 {
    5.0
}

impl Default for Magi2DataProxyConfig {
    fn default() -> Self {
        Self {
            time_channel_dim: default_time_channel_dim(),
            audio_latent_fps: default_audio_latent_fps(),
            time_pos_fps: default_time_pos_fps(),
        }
    }
}

/// Sampling and VAE stride parameters.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Magi2SamplingConfig {
    pub vae_stride: (usize, usize, usize),
    pub num_inference_steps: usize,
    pub video_shift: f32,
    pub audio_shift: f32,
    pub data_proxy: Magi2DataProxyConfig,
}

impl Default for Magi2SamplingConfig {
    fn default() -> Self {
        Self {
            vae_stride: (4, 16, 16),
            num_inference_steps: 16,
            video_shift: 7.0,
            audio_shift: 3.0,
            data_proxy: Magi2DataProxyConfig::default(),
        }
    }
}

/// Canonical `(width, height)` pairs for MAGI-2 `540p` and `720p` presets.
pub fn preset_dimensions(resolution: &str, aspect_ratio: &str) -> Option<(usize, usize)> {
    match (resolution, aspect_ratio) {
        ("540p", "16:9") => Some((896, 512)),
        ("540p", "9:16") => Some((512, 896)),
        ("540p", "4:3") => Some((832, 624)),
        ("540p", "3:4") => Some((624, 832)),
        ("540p", "1:1") => Some((720, 720)),
        ("540p", "21:9") => Some((1120, 480)),
        ("720p", "16:9") => Some((1280, 720)),
        ("720p", "9:16") => Some((720, 1280)),
        ("720p", "4:3") => Some((1120, 832)),
        ("720p", "3:4") => Some((832, 1120)),
        ("720p", "1:1") => Some((960, 960)),
        ("720p", "21:9") => Some((1472, 640)),
        _ => None,
    }
}

/// Copies of the last decoded frame appended to a clip (1 at 25 fps, 0 at 12.5 fps).
pub fn tail_frames(fps: f64) -> usize {
    if (fps - 25.0).abs() < 1e-6 { 1 } else { 0 }
}

/// `(video_latent_frames, audio_latent_frames)` for `seconds` at `fps` and temporal VAE `stride`.
pub fn latent_lengths(seconds: f64, fps: f64, stride: usize) -> Result<(usize, usize)> {
    if !seconds.is_finite() || seconds <= 0.0 || !fps.is_finite() || fps <= 0.0 || stride == 0 {
        inference_tensor::bail!("MAGI-2 duration, fps, and stride must be positive and finite");
    }
    let raw_frames = seconds * fps;
    let rounded = raw_frames.round();
    let snapped = if (raw_frames - rounded).abs() <= 1e-6 {
        rounded
    } else {
        raw_frames
    };
    let tail = tail_frames(fps) as f64;
    let video = (((snapped - 1.0 - tail) / stride as f64).ceil() as isize + 1).max(1) as usize;
    let clip_seconds = (1.0 + (stride * (video - 1)) as f64 + tail) / fps;
    let audio = ((clip_seconds * 44100.0 / 1024.0).ceil() as usize).max(1);
    Ok((video, audio))
}

/// Deterministic host-generated standard normal noise seeded by `SHA-256("{seed}:{stream}")`.
pub fn sample_noise(shape: &[usize], seed: u64, stream: &str, device: &Device) -> Result<Tensor> {
    let mut hasher = Sha256::new();
    hasher.update(format!("{seed}:{stream}").as_bytes());
    let digest = hasher.finalize();
    let mut key = [0u8; 8];
    key.copy_from_slice(&digest[..8]);
    let rng_seed = u64::from_le_bytes(key) & ((1u64 << 63) - 1);
    let mut rng = rand::rngs::StdRng::seed_from_u64(rng_seed);
    let count: usize = shape.iter().product();
    let mut data = Vec::with_capacity(count);
    for _ in 0..count {
        let v: f32 = StandardNormal.sample(&mut rng);
        data.push(v);
    }
    Tensor::from_vec(data, shape, device)
}
