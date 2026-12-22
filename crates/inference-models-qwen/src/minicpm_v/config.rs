use inference_quant::QuantizedConfig;

use crate::serde_default_fn;

serde_default_fn!(usize, default_channels, 3);
serde_default_fn!(usize, default_patch_size, 14);
serde_default_fn!(usize, default_image_size, 448);
serde_default_fn!(f64, default_ln_eps, 1e-6);
serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f64, default_rope_theta, 1_000_000.0);
serde_default_fn!(usize, default_scale_resolution, 448);
serde_default_fn!(usize, default_max_slice_nums, 9);
serde_default_fn!(usize, default_image_token_id, 151_655);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct MiniCpmVVisionConfig {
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
    /// Layer index after which the mid-ViT 2x2 window + downsample merger is inserted.
    #[serde(default)]
    pub insert_layer_id: Option<usize>,
    /// When `true`, skip the mid-layer merger (`"4x"` mode).
    #[serde(default)]
    pub four_x_mode: bool,
}

impl MiniCpmVVisionConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn grid_side(&self) -> usize {
        self.image_size / self.patch_size
    }

    pub fn has_mid_merger(&self) -> bool {
        !self.four_x_mode && self.insert_layer_id.is_some()
    }
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct MiniCpmVTextConfig {
    #[serde(default)]
    pub model_type: Option<String>,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub head_dim: Option<usize>,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    // Optional MoE fields for MiniCPM-V 4.7 (qwen3_5_moe_text)
    #[serde(default, alias = "num_experts")]
    pub n_routed_experts: usize,
    #[serde(default, alias = "top_k")]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl MiniCpmVTextConfig {
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn is_moe(&self) -> bool {
        self.n_routed_experts > 1
            || self
                .model_type
                .as_deref()
                .is_some_and(|t| t == "qwen3_5_moe_text")
    }

    pub fn expert_intermediate_size(&self) -> usize {
        self.moe_intermediate_size.unwrap_or(self.intermediate_size)
    }
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct MiniCpmVConfig {
    #[serde(default = "default_image_token_id")]
    pub image_token_id: usize,
    #[serde(default = "default_scale_resolution")]
    pub scale_resolution: usize,
    #[serde(default = "default_max_slice_nums")]
    pub max_slice_nums: usize,
    /// MiniCPM-V 4.7 ZYXT rope section order flag.
    #[serde(default)]
    pub rope_zyxt: bool,
    pub vision_config: MiniCpmVVisionConfig,
    pub text_config: MiniCpmVTextConfig,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl MiniCpmVConfig {
    pub fn propagate_quantization_config(&mut self) {
        if self.text_config.quantization_config.is_none() && self.quantization_config.is_some() {
            self.text_config.quantization_config = self.quantization_config.clone();
        }
    }
}
