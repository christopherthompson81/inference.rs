//! Configuration for GLM-5.3-Flash multimodal (`Glm5NextForConditionalGeneration`).

use inference_nn::vision::glm4v::Glm4vVisionConfig;
use inference_quant::QuantizedConfig;

use crate::serde_default_fn;

serde_default_fn!(usize, default_depth, 24);
serde_default_fn!(usize, default_hidden_size, 1024);
serde_default_fn!(usize, default_intermediate_size, 4096);
serde_default_fn!(usize, default_num_heads, 16);
serde_default_fn!(usize, default_in_channels, 3);
serde_default_fn!(usize, default_patch_size, 14);
serde_default_fn!(usize, default_temporal_patch_size, 2);
serde_default_fn!(usize, default_spatial_merge_size, 2);
serde_default_fn!(usize, default_out_hidden_size, 4096);
serde_default_fn!(usize, default_projection_intermediate_size, 10240);
serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(bool, default_true, true);
serde_default_fn!(String, default_hidden_act, "silu".to_string());
serde_default_fn!(u32, default_image_token_id, 154_854);
serde_default_fn!(u32, default_image_start_token_id, 154_830);
serde_default_fn!(u32, default_image_end_token_id, 154_831);
serde_default_fn!(u32, default_video_start_token_id, 154_832);
serde_default_fn!(u32, default_video_end_token_id, 154_833);

#[derive(Debug, Clone, Default, inference_json::FromJson)]
pub struct RopeParameters {
    #[serde(default)]
    pub rope_theta: Option<f64>,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Glm5NextVisionConfig {
    #[serde(default = "default_depth")]
    pub depth: usize,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_num_heads")]
    pub num_heads: usize,
    #[serde(default = "default_in_channels")]
    pub in_channels: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_temporal_patch_size")]
    pub temporal_patch_size: usize,
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: usize,
    #[serde(default = "default_out_hidden_size")]
    pub out_hidden_size: usize,
    #[serde(default = "default_projection_intermediate_size")]
    pub projection_intermediate_size: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub swiglu_limit: Option<f64>,
    #[serde(default = "default_true")]
    pub attention_bias: bool,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    #[serde(default)]
    pub rope_parameters: Option<RopeParameters>,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub image_size: Option<usize>,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Config {
    pub vision_config: Glm5NextVisionConfig,
    pub text_config: crate::glm5_next::Config,
    #[serde(default = "default_image_token_id")]
    pub image_token_id: u32,
    #[serde(default = "default_image_start_token_id")]
    pub image_start_token_id: u32,
    #[serde(default = "default_image_end_token_id")]
    pub image_end_token_id: u32,
    #[serde(default = "default_video_start_token_id")]
    pub video_start_token_id: u32,
    #[serde(default = "default_video_end_token_id")]
    pub video_end_token_id: u32,
    #[serde(default)]
    pub tie_word_embeddings: Option<bool>,
    #[serde(default, alias = "quantization")]
    pub quantization_config: Option<QuantizedConfig>,
    #[serde(default, rename = "_inference_mtp")]
    pub mtp: bool,
}

impl Config {
    pub fn from_json(json: &str) -> serde_json::Result<Self> {
        inference_json::from_str(json).map_err(serde::de::Error::custom)
    }

    pub fn effective_text_config(&self) -> crate::glm5_next::Config {
        let mut cfg = self.text_config.clone();
        if cfg.quantization_config.is_none() {
            cfg.quantization_config = self.quantization_config.clone();
        }
        if let Some(tie) = self.tie_word_embeddings {
            cfg.tie_word_embeddings = tie;
        }
        cfg.mtp |= self.mtp;
        cfg
    }

    pub fn glm4v_vision_config(&self) -> Glm4vVisionConfig {
        let v = &self.vision_config;
        let rope_theta = v
            .rope_theta
            .or_else(|| v.rope_parameters.as_ref().and_then(|r| r.rope_theta))
            .unwrap_or_else(Glm4vVisionConfig::default_rope_theta);
        Glm4vVisionConfig {
            depth: v.depth,
            hidden_size: v.hidden_size,
            intermediate_size: v.intermediate_size,
            num_heads: v.num_heads,
            in_channels: v.in_channels,
            patch_size: v.patch_size,
            temporal_patch_size: v.temporal_patch_size,
            spatial_merge_size: v.spatial_merge_size,
            out_hidden_size: v.out_hidden_size,
            projection_intermediate_size: v.projection_intermediate_size,
            rms_norm_eps: v.rms_norm_eps,
            layer_norm_eps: Glm4vVisionConfig::default_layer_norm_eps(),
            swiglu_limit: v.swiglu_limit,
            attention_bias: v.attention_bias,
            attn_proj_bias: v.attention_bias,
            mlp_bias: v.attention_bias,
            rope_theta,
            init_pos_emb_side: None,
        }
    }

    pub fn merged_token_count(&self, grid_h: usize, grid_w: usize) -> usize {
        let m = self.vision_config.spatial_merge_size.max(1);
        (grid_h / m) * (grid_w / m)
    }
}
