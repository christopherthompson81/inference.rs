//! Configuration for DeepSeek-V4 multimodal checkpoints (`vision_n_layers > 0`).

use inference_json::FromJson;
use inference_nn::serde_default_fn;

use crate::deepseek_v4::DeepseekV4Config;

const DEFAULT_VISION_N_LAYERS: usize = 32;
const DEFAULT_VISION_DIM: usize = 1024;
const DEFAULT_VISION_N_HEADS: usize = 16;
const DEFAULT_VISION_INTER_DIM: usize = 2816;
const DEFAULT_VISION_PATCH_SIZE: usize = 14;
const DEFAULT_VISION_ROPE_THETA: f64 = 10_000.0;
const DEFAULT_VISION_DOWNSAMPLE_RATIO: usize = 3;
const DEFAULT_VISION_MAX_N_TOKEN: usize = 384;
const DEFAULT_VISION_MIN_PIXELS: usize = 147_456;
const DEFAULT_VISION_MAX_WH_RATIO: usize = 8;
pub const VISION_RMS_NORM_EPS: f64 = 1e-6;

serde_default_fn!(usize, default_vision_n_layers, DEFAULT_VISION_N_LAYERS);
serde_default_fn!(usize, default_vision_dim, DEFAULT_VISION_DIM);
serde_default_fn!(usize, default_vision_n_heads, DEFAULT_VISION_N_HEADS);
serde_default_fn!(usize, default_vision_inter_dim, DEFAULT_VISION_INTER_DIM);
serde_default_fn!(usize, default_vision_patch_size, DEFAULT_VISION_PATCH_SIZE);
serde_default_fn!(f64, default_vision_rope_theta, DEFAULT_VISION_ROPE_THETA);
serde_default_fn!(
    usize,
    default_vision_downsample_ratio,
    DEFAULT_VISION_DOWNSAMPLE_RATIO
);
serde_default_fn!(
    usize,
    default_vision_max_n_token,
    DEFAULT_VISION_MAX_N_TOKEN
);
serde_default_fn!(usize, default_vision_min_pixels, DEFAULT_VISION_MIN_PIXELS);
serde_default_fn!(
    usize,
    default_vision_max_wh_ratio,
    DEFAULT_VISION_MAX_WH_RATIO
);
serde_default_fn!(f64, default_vision_rms_norm_eps, VISION_RMS_NORM_EPS);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct DeepseekV4VisionConfig {
    #[serde(default = "default_vision_n_layers")]
    pub vision_n_layers: usize,
    #[serde(default = "default_vision_dim")]
    pub vision_dim: usize,
    #[serde(default = "default_vision_n_heads")]
    pub vision_n_heads: usize,
    #[serde(default = "default_vision_inter_dim")]
    pub vision_inter_dim: usize,
    #[serde(default = "default_vision_patch_size")]
    pub vision_patch_size: usize,
    #[serde(default = "default_vision_rope_theta")]
    pub vision_rope_theta: f64,
    #[serde(default = "default_vision_downsample_ratio")]
    pub vision_downsample_ratio: usize,
    #[serde(default = "default_vision_max_n_token")]
    pub vision_max_n_token: usize,
    #[serde(default = "default_vision_min_pixels")]
    pub vision_min_pixels: usize,
    #[serde(default = "default_vision_max_wh_ratio")]
    pub vision_max_wh_ratio: usize,
    #[serde(default = "default_vision_rms_norm_eps")]
    pub vision_rms_norm_eps: f64,
    pub hidden_size: usize,
}

impl DeepseekV4VisionConfig {
    pub fn head_dim(&self) -> usize {
        self.vision_dim / self.vision_n_heads
    }

    pub fn patch_features(&self) -> usize {
        3 * self.vision_patch_size * self.vision_patch_size
    }

    pub fn aligner_in_dim(&self) -> usize {
        self.vision_dim * self.vision_downsample_ratio * self.vision_downsample_ratio
    }
}

#[derive(Debug, Clone)]
pub struct Config {
    pub text: DeepseekV4Config,
    pub vision: DeepseekV4VisionConfig,
}

impl Config {
    pub fn parse(config: &str) -> anyhow::Result<Self> {
        let text = DeepseekV4Config::from_json(config)?;
        let value: serde_json::Value = serde_json::from_str(config)?;
        let vision = DeepseekV4VisionConfig::from_json(&value)?;
        if text.vision_n_layers == 0 {
            anyhow::bail!("DeepSeek-V4 vision loader requires `vision_n_layers > 0`");
        }
        Ok(Self { text, vision })
    }
}
