use crate::{hunyuan_v1_dense, serde_default_fn};
use inference_quant::QuantizedConfig;
use serde::Serialize;

serde_default_fn!(usize, default_channels, 3);
serde_default_fn!(usize, default_patch_size, 16);
serde_default_fn!(usize, default_spatial_merge_size, 2);
serde_default_fn!(f64, default_ln_eps, 1e-5);
serde_default_fn!(usize, default_add_newline, 1);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct HunYuanVLVisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_channels")]
    pub num_channels: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    pub image_size: usize,
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: usize,
    #[serde(default = "default_ln_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub out_hidden_size: Option<usize>,
    #[serde(default = "default_add_newline")]
    pub add_newline: usize,
}

impl HunYuanVLVisionConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn grid_size(&self) -> usize {
        self.image_size / self.patch_size
    }
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct HunYuanVLConfig {
    pub image_token_id: u32,
    #[serde(default)]
    pub image_start_token_id: Option<u32>,
    #[serde(default)]
    pub image_end_token_id: Option<u32>,
    pub vision_config: HunYuanVLVisionConfig,
    pub text_config: hunyuan_v1_dense::Config,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl HunYuanVLConfig {
    pub fn propagate_quantization_config(&mut self) {
        if self.text_config.quantization_config.is_none() && self.quantization_config.is_some() {
            self.text_config.quantization_config = self.quantization_config.clone();
        }
    }

    pub fn out_hidden_size(&self) -> usize {
        self.vision_config
            .out_hidden_size
            .unwrap_or(self.text_config.hidden_size)
    }
}
