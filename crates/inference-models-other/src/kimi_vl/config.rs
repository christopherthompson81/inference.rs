//! Configuration for Kimi-VL (`KimiVLForConditionalGeneration`) and Kimi-K2.5 (`KimiK25ForConditionalGeneration`).

use inference_nn::vision::moonvit::{
    MoonVitConfig, MoonVitNormType, MoonVitRopeLayout, PosInterpMode,
};
use inference_quant::QuantizedConfig;

use crate::deepseek::DeepSeekConfig;
use crate::serde_default_fn;

serde_default_fn!(usize, default_patch_size, 14);
serde_default_fn!(usize, default_num_channels, 3);
serde_default_fn!(usize, default_hidden_size, 1152);
serde_default_fn!(usize, default_intermediate_size, 4304);
serde_default_fn!(usize, default_num_hidden_layers, 27);
serde_default_fn!(usize, default_num_attention_heads, 16);
serde_default_fn!(usize, default_pos_emb_side, 64);
serde_default_fn!(Vec<usize>, default_merge_kernel_size, vec![2, 2]);
serde_default_fn!(f64, default_layer_norm_eps, 1e-5);
serde_default_fn!(u32, default_media_placeholder_token_id, 163_605);
serde_default_fn!(
    String,
    default_video_placeholder,
    "<|kimi_k25_video_placeholder|>".to_string()
);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KimiVlVariant {
    KimiVl,
    KimiK25,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct VisionConfigRaw {
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_num_channels")]
    pub num_channels: usize,
    #[serde(default = "default_hidden_size", alias = "vt_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_intermediate_size", alias = "vt_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_num_hidden_layers", alias = "vt_num_hidden_layers")]
    pub num_hidden_layers: usize,
    #[serde(
        default = "default_num_attention_heads",
        alias = "vt_num_attention_heads"
    )]
    pub num_attention_heads: usize,
    pub head_dim: Option<usize>,
    #[serde(default = "default_pos_emb_side", alias = "pos_emb_height")]
    pub init_pos_emb_height: usize,
    #[serde(default = "default_pos_emb_side", alias = "pos_emb_width")]
    pub init_pos_emb_width: usize,
    #[serde(default, alias = "pos_emb_time")]
    pub init_pos_emb_time: Option<usize>,
    #[serde(default = "default_merge_kernel_size")]
    pub merge_kernel_size: Vec<usize>,
    #[serde(default = "default_layer_norm_eps")]
    pub layer_norm_eps: f64,
    #[serde(default)]
    pub projector_ln_eps: Option<f64>,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    /// Set by native GGUF config synthesis for `kimik25` mmproj whose Q/K weights were pre-permuted.
    #[serde(default)]
    pub vision_rope_layout: Option<String>,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Config {
    pub vision_config: VisionConfigRaw,
    pub text_config: DeepSeekConfig,
    #[serde(
        default = "default_media_placeholder_token_id",
        alias = "image_token_id"
    )]
    pub media_placeholder_token_id: u32,
    #[serde(default = "default_video_placeholder")]
    pub video_placeholder: String,
    #[serde(default)]
    pub projection_layer_norm_eps: Option<f64>,
    #[serde(default)]
    pub model_type: Option<String>,
    #[serde(default, alias = "quantization")]
    pub quantization_config: Option<QuantizedConfig>,
}

impl Config {
    pub fn variant(&self, fallback: KimiVlVariant) -> KimiVlVariant {
        match self.model_type.as_deref() {
            Some("kimi_k25") => KimiVlVariant::KimiK25,
            Some("kimi_vl") => KimiVlVariant::KimiVl,
            _ => {
                if self.vision_config.init_pos_emb_time.is_some() {
                    KimiVlVariant::KimiK25
                } else {
                    fallback
                }
            }
        }
    }

    pub fn merge_kernel_size(&self) -> (usize, usize) {
        let m = &self.vision_config.merge_kernel_size;
        let kh = m.first().copied().unwrap_or(2).max(1);
        let kw = m.get(1).copied().unwrap_or(kh).max(1);
        (kh, kw)
    }

    pub fn projector_ln_eps(&self) -> f64 {
        self.vision_config
            .projector_ln_eps
            .or(self.projection_layer_norm_eps)
            .unwrap_or(self.vision_config.layer_norm_eps)
    }

    pub fn effective_text_config(&self) -> DeepSeekConfig {
        let mut cfg = self.text_config.clone();
        if cfg.quantization_config.is_none() {
            cfg.quantization_config = self.quantization_config.clone();
        }
        cfg
    }

    pub fn moonvit_config(&self, variant: KimiVlVariant) -> MoonVitConfig {
        let v = &self.vision_config;
        let head_dim = v.head_dim.unwrap_or(v.hidden_size / v.num_attention_heads);
        let rope_layout = match v.vision_rope_layout.as_deref() {
            Some("split_axis_adjacent") => MoonVitRopeLayout::SplitAxisAdjacent,
            Some("interleaved_axis_half_split") => MoonVitRopeLayout::InterleavedAxisHalfSplit,
            _ => MoonVitRopeLayout::InterleavedAxisAdjacent,
        };
        let init_pos_emb_time = match variant {
            KimiVlVariant::KimiVl => None,
            KimiVlVariant::KimiK25 => Some(v.init_pos_emb_time.unwrap_or(4)),
        };
        MoonVitConfig {
            hidden_size: v.hidden_size,
            intermediate_size: v.intermediate_size,
            num_hidden_layers: v.num_hidden_layers,
            num_attention_heads: v.num_attention_heads,
            head_dim,
            patch_size: v.patch_size,
            num_channels: v.num_channels,
            init_pos_emb_height: v.init_pos_emb_height,
            init_pos_emb_width: v.init_pos_emb_width,
            init_pos_emb_time,
            merge_kernel_size: self.merge_kernel_size(),
            layer_norm_eps: v.layer_norm_eps,
            rope_theta: v
                .rope_theta
                .unwrap_or_else(MoonVitConfig::default_rope_theta),
            rope_layout,
            pos_interp_mode: PosInterpMode::Bicubic,
            norm_type: MoonVitNormType::LayerNorm,
            patch_embed_proj_bias: true,
            attn_bias: true,
            linear_bias: true,
        }
    }

    pub fn merged_token_count(&self, grid_h: usize, grid_w: usize) -> usize {
        let (kh, kw) = self.merge_kernel_size();
        (grid_h / kh) * (grid_w / kw)
    }
}
