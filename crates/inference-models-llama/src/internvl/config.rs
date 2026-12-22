use inference_quant::QuantizedConfig;

use crate::internlm::InternLmConfig;
use crate::serde_default_fn;

serde_default_fn!(usize, default_channels, 3);
serde_default_fn!(usize, default_patch_size, 14);
serde_default_fn!(usize, default_image_size, 448);
serde_default_fn!(f64, default_ln_eps, 1e-6);
serde_default_fn!(f64, default_downsample_ratio, 0.5);
serde_default_fn!(usize, default_max_dynamic_patch, 12);
serde_default_fn!(usize, default_image_token_id, 92_546);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct InternVitConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_channels")]
    pub num_channels: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_image_size")]
    pub image_size: usize,
    #[serde(default = "default_ln_eps")]
    pub layer_norm_eps: f64,
    /// `false` for 300M ViT (LayerNorm), `true` for 6B ViT (RMSNorm).
    #[serde(default)]
    pub use_rms_norm: bool,
    /// `true` for 6B ViT (QK RMSNorm inside attention).
    #[serde(default)]
    pub qk_normalization: bool,
    #[serde(default = "default_downsample_ratio")]
    pub downsample_ratio: f64,
}

impl InternVitConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn grid_side(&self) -> usize {
        self.image_size / self.patch_size
    }

    /// Spatial pixel-shuffle reduction factor (e.g. `downsample_ratio = 0.5` -> `2`).
    pub fn shuffle_factor(&self) -> usize {
        let inv = (1.0 / self.downsample_ratio.max(1e-6)).round();
        #[allow(clippy::cast_possible_truncation)]
        let f = inv as usize;
        f.max(1)
    }

    pub fn merged_dim(&self) -> usize {
        let f = self.shuffle_factor();
        self.hidden_size * f * f
    }
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct InternVlConfig {
    #[serde(default = "default_image_token_id", alias = "img_context_token_id")]
    pub image_token_id: usize,
    #[serde(default = "default_max_dynamic_patch")]
    pub max_dynamic_patch: usize,
    pub vision_config: InternVitConfig,
    #[serde(alias = "text_config")]
    pub llm_config: InternLmConfig,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl InternVlConfig {
    pub fn propagate_quantization_config(&mut self) {
        if self.llm_config.quantization_config.is_none() && self.quantization_config.is_some() {
            self.llm_config.quantization_config = self.quantization_config.clone();
        }
    }
}
