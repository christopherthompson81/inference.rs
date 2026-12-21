//! Configuration types for MiniMax-M3 multimodal (`MiniMaxM3SparseForConditionalGeneration`).

use inference_nn::serde_default_fn;
use serde::Serialize;

const DEFAULT_VISION_HIDDEN: usize = 1280;
const DEFAULT_VISION_INTER: usize = 5120;
const DEFAULT_VISION_LAYERS: usize = 32;
const DEFAULT_VISION_HEADS: usize = 16;
const DEFAULT_NUM_CHANNELS: usize = 3;
const DEFAULT_IMAGE_SIZE: usize = 2016;
const DEFAULT_PATCH_SIZE: usize = 14;
const DEFAULT_SPATIAL_MERGE_SIZE: usize = 2;
const DEFAULT_TEMPORAL_PATCH_SIZE: usize = 2;
const DEFAULT_LAYER_NORM_EPS: f64 = 1e-5;
const DEFAULT_ROPE_THETA: f64 = 10_000.0;
const DEFAULT_IMAGE_TOKEN_ID: u32 = 200_025;
const DEFAULT_VIDEO_TOKEN_ID: u32 = 200_026;

serde_default_fn!(usize, default_vision_hidden, DEFAULT_VISION_HIDDEN);
serde_default_fn!(usize, default_vision_inter, DEFAULT_VISION_INTER);
serde_default_fn!(usize, default_vision_layers, DEFAULT_VISION_LAYERS);
serde_default_fn!(usize, default_vision_heads, DEFAULT_VISION_HEADS);
serde_default_fn!(usize, default_num_channels, DEFAULT_NUM_CHANNELS);
serde_default_fn!(usize, default_image_size, DEFAULT_IMAGE_SIZE);
serde_default_fn!(usize, default_patch_size, DEFAULT_PATCH_SIZE);
serde_default_fn!(f64, default_layer_norm_eps, DEFAULT_LAYER_NORM_EPS);
serde_default_fn!(u32, default_image_token_id, DEFAULT_IMAGE_TOKEN_ID);
serde_default_fn!(u32, default_video_token_id, DEFAULT_VIDEO_TOKEN_ID);

#[derive(Debug, Clone, Default, Serialize, inference_json::FromJson)]
pub struct ImgTokenCompressionConfig {
    pub spatial_merge_size: Option<usize>,
    pub temporal_patch_size: Option<usize>,
}

#[derive(Debug, Clone, Default, Serialize, inference_json::FromJson)]
pub struct VisionRopeParameters {
    pub rope_type: Option<String>,
    pub rope_theta: Option<f64>,
}

#[derive(Debug, Clone, Default, Serialize, inference_json::FromJson)]
pub struct VisionConfig {
    #[serde(default = "default_vision_hidden")]
    pub hidden_size: usize,
    #[serde(default = "default_vision_inter")]
    pub intermediate_size: usize,
    #[serde(default = "default_vision_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_vision_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_num_channels")]
    pub num_channels: usize,
    #[serde(default = "default_image_size")]
    pub image_size: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    pub temporal_patch_size: Option<usize>,
    pub spatial_merge_size: Option<usize>,
    pub projection_dim: Option<usize>,
    #[serde(default = "default_layer_norm_eps")]
    pub layer_norm_eps: f64,
    pub rope_theta: Option<f64>,
    pub rope_parameters: Option<VisionRopeParameters>,
    pub img_token_compression_config: Option<ImgTokenCompressionConfig>,
}

impl VisionConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads.max(1)
    }

    pub fn effective_spatial_merge_size(&self) -> usize {
        self.spatial_merge_size
            .or_else(|| {
                self.img_token_compression_config
                    .as_ref()
                    .and_then(|c| c.spatial_merge_size)
            })
            .unwrap_or(DEFAULT_SPATIAL_MERGE_SIZE)
    }

    pub fn effective_temporal_patch_size(&self) -> usize {
        self.temporal_patch_size
            .or_else(|| {
                self.img_token_compression_config
                    .as_ref()
                    .and_then(|c| c.temporal_patch_size)
            })
            .unwrap_or(DEFAULT_TEMPORAL_PATCH_SIZE)
    }

    pub fn effective_rope_theta(&self) -> f64 {
        self.rope_parameters
            .as_ref()
            .and_then(|p| p.rope_theta)
            .or(self.rope_theta)
            .unwrap_or(DEFAULT_ROPE_THETA)
    }
}

#[derive(Debug, Clone, Default, Serialize, inference_json::FromJson)]
pub struct Config {
    pub text_config: crate::minimax_m3::TextConfig,
    pub vision_config: VisionConfig,
    pub img_token_compression_config: Option<ImgTokenCompressionConfig>,
    #[serde(default = "default_image_token_id", alias = "image_token_id")]
    pub image_token_index: u32,
    #[serde(default = "default_video_token_id", alias = "video_token_id")]
    pub video_token_index: u32,
    pub projector_hidden_size: Option<usize>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<inference_quant::QuantizedConfig>,
}

impl Config {
    pub fn effective_spatial_merge_size(&self) -> usize {
        self.vision_config
            .spatial_merge_size
            .or_else(|| {
                self.vision_config
                    .img_token_compression_config
                    .as_ref()
                    .and_then(|c| c.spatial_merge_size)
            })
            .or_else(|| {
                self.img_token_compression_config
                    .as_ref()
                    .and_then(|c| c.spatial_merge_size)
            })
            .unwrap_or(DEFAULT_SPATIAL_MERGE_SIZE)
    }

    pub fn effective_temporal_patch_size(&self) -> usize {
        self.vision_config
            .temporal_patch_size
            .or_else(|| {
                self.vision_config
                    .img_token_compression_config
                    .as_ref()
                    .and_then(|c| c.temporal_patch_size)
            })
            .or_else(|| {
                self.img_token_compression_config
                    .as_ref()
                    .and_then(|c| c.temporal_patch_size)
            })
            .unwrap_or(DEFAULT_TEMPORAL_PATCH_SIZE)
    }

    pub fn effective_projector_hidden_size(&self) -> usize {
        self.projector_hidden_size
            .or(self.vision_config.projection_dim)
            .unwrap_or(self.text_config.hidden_size)
    }

    pub fn effective_text_config(&self) -> crate::minimax_m3::Config {
        let mut flat = self.text_config.clone();
        if self.tie_word_embeddings {
            flat.tie_word_embeddings = true;
        }
        if flat.quantization_config.is_none() {
            flat.quantization_config = self.quantization_config.clone();
        }
        crate::minimax_m3::Config {
            text_config: None,
            flat,
        }
    }

    pub fn vision_weight_elems(&self) -> usize {
        let v = &self.vision_config;
        let h = v.hidden_size;
        let inter = v.intermediate_size;
        let th = self.text_config.hidden_size;
        let ph = self.effective_projector_hidden_size();
        let m = self.effective_spatial_merge_size();
        let kt = self.effective_temporal_patch_size();
        let patch = v.num_channels * kt * v.patch_size * v.patch_size * h;
        let pre_ln = 2 * h;
        let per_layer = 4 * (h * h + h) + 2 * (h * inter) + inter + h + 4 * h;
        let proj1 = h * ph + ph + ph * th + th;
        let merged = th * m * m;
        let proj2 = merged * ph + ph + ph * th + th;
        patch + pre_ln + v.num_hidden_layers * per_layer + proj1 + proj2
    }
}
