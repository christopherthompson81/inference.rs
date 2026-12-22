use inference_quant::QuantizedConfig;

use crate::serde_default_fn;

serde_default_fn!(usize, default_channels, 3);
serde_default_fn!(usize, default_patch_size, 16);
serde_default_fn!(usize, default_base_grid_side, 16);
serde_default_fn!(f64, default_ln_eps, 1e-6);
serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(f64, default_rope_theta, 500_000.0);
serde_default_fn!(usize, default_image_token_id, 100_260);
serde_default_fn!(usize, default_min_patches, 256);
serde_default_fn!(usize, default_max_patches, 3600);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Siglip2VisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_channels")]
    pub num_channels: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    /// Side length of the learned square position embedding grid (e.g. 16 for 256 base patches).
    #[serde(default = "default_base_grid_side")]
    pub base_grid_side: usize,
    #[serde(default = "default_min_patches")]
    pub min_num_patches: usize,
    #[serde(default = "default_max_patches")]
    pub max_num_patches: usize,
    #[serde(default = "default_ln_eps")]
    pub layer_norm_eps: f64,
}

impl Siglip2VisionConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn patch_dim(&self) -> usize {
        self.patch_size * self.patch_size * self.num_channels
    }

    /// Number of encoder blocks executed to produce `hidden_states[-2]`.
    pub fn active_layers(&self) -> usize {
        self.num_hidden_layers.saturating_sub(1)
    }
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Phi4TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl Phi4TextConfig {
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Phi4VisionConfig {
    #[serde(default = "default_image_token_id")]
    pub image_token_id: usize,
    pub vision_config: Siglip2VisionConfig,
    pub text_config: Phi4TextConfig,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl Phi4VisionConfig {
    pub fn propagate_quantization_config(&mut self) {
        if self.text_config.quantization_config.is_none() && self.quantization_config.is_some() {
            self.text_config.quantization_config = self.quantization_config.clone();
        }
    }
}
