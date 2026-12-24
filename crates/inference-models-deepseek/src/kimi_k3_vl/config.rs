//! Configuration for Kimi-K3 multimodal (`KimiK3ForConditionalGeneration`).

use inference_nn::vision::moonvit::{
    MoonVitConfig, MoonVitNormType, MoonVitRopeLayout, PosInterpMode,
};
use inference_quant::QuantizedConfig;

use crate::kimi_k3::Config as TextConfig;
use crate::serde_default_fn;

serde_default_fn!(usize, default_patch_size, 14);
serde_default_fn!(usize, default_num_channels, 3);
serde_default_fn!(usize, default_pos_emb_side, 64);
serde_default_fn!(usize, default_pos_emb_time, 4);
serde_default_fn!(usize, default_vt_heads, 12);
serde_default_fn!(usize, default_vt_layers, 27);
serde_default_fn!(usize, default_vt_hidden, 1024);
serde_default_fn!(usize, default_vt_inter, 4096);
serde_default_fn!(Vec<usize>, default_merge_kernel_size, vec![2, 2]);
serde_default_fn!(String, default_norm_type, "rmsnorm".to_string());
serde_default_fn!(String, default_pos_interp_mode, "bilinear".to_string());
serde_default_fn!(String, default_projector_type, "patchmergerv2".to_string());
serde_default_fn!(f64, default_projector_ln_eps, 1e-5);
serde_default_fn!(u32, default_media_placeholder_token_id, 163_605);
serde_default_fn!(
    String,
    default_image_placeholder,
    "<|kimi_image_placeholder|>".to_string()
);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct VisionConfigRaw {
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_num_channels")]
    pub num_channels: usize,
    #[serde(default = "default_pos_emb_side")]
    pub init_pos_emb_height: usize,
    #[serde(default = "default_pos_emb_side")]
    pub init_pos_emb_width: usize,
    #[serde(default = "default_pos_emb_time")]
    pub init_pos_emb_time: usize,
    #[serde(default = "default_vt_heads", alias = "num_attention_heads")]
    pub vt_num_attention_heads: usize,
    #[serde(default = "default_vt_layers", alias = "num_hidden_layers")]
    pub vt_num_hidden_layers: usize,
    #[serde(default = "default_vt_hidden", alias = "hidden_size")]
    pub vt_hidden_size: usize,
    #[serde(default = "default_vt_inter", alias = "intermediate_size")]
    pub vt_intermediate_size: usize,
    #[serde(default)]
    pub qkv_hidden_size: Option<usize>,
    #[serde(default = "default_merge_kernel_size")]
    pub merge_kernel_size: Vec<usize>,
    #[serde(default = "default_norm_type")]
    pub norm_type: String,
    #[serde(default)]
    pub attn_bias: bool,
    #[serde(default)]
    pub patch_embed_proj_bias: bool,
    #[serde(default)]
    pub linear_bias: bool,
    #[serde(default = "default_pos_interp_mode")]
    pub pos_emb_interpolation_mode: String,
    #[serde(default)]
    pub mm_hidden_size: Option<usize>,
    #[serde(default = "default_projector_type")]
    pub mm_projector_type: String,
    #[serde(default = "default_projector_ln_eps")]
    pub projector_ln_eps: f64,
    #[serde(default)]
    pub layer_norm_eps: Option<f64>,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    /// Set when the tower comes from a `kimik3` mmproj, whose Q/K weights are stored permuted.
    #[serde(default)]
    pub vision_rope_layout: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub vision_config: VisionConfigRaw,
    pub text_config: TextConfig,
    pub media_placeholder_token_id: u32,
    pub image_placeholder: String,
    pub quantization_config: Option<QuantizedConfig>,
}

impl Config {
    pub fn from_json(json: &str) -> serde_json::Result<Self> {
        let root: serde_json::Value = serde_json::from_str(json)?;
        let vision_val = root
            .get("vision_config")
            .cloned()
            .ok_or_else(|| serde::de::Error::missing_field("vision_config"))?;
        let vision_config: VisionConfigRaw = serde_json::from_value(vision_val)?;
        let text_config = TextConfig::from_json(json)?;
        let quantization_config = root
            .get("quantization_config")
            .filter(|v| !v.is_null())
            .cloned()
            .map(serde_json::from_value)
            .transpose()?
            .or_else(|| text_config.quantization_config.clone());
        let media_placeholder_token_id = root
            .get("media_placeholder_token_id")
            .and_then(serde_json::Value::as_u64)
            .map(|v| u32::try_from(v).map_err(serde::de::Error::custom))
            .transpose()?
            .unwrap_or_else(default_media_placeholder_token_id);
        let image_placeholder = root
            .get("image_placeholder")
            .and_then(serde_json::Value::as_str)
            .map_or_else(default_image_placeholder, str::to_string);
        Ok(Self {
            vision_config,
            text_config,
            media_placeholder_token_id,
            image_placeholder,
            quantization_config,
        })
    }

    pub fn merge_kernel_size(&self) -> (usize, usize) {
        let m = &self.vision_config.merge_kernel_size;
        let kh = m.first().copied().unwrap_or(2).max(1);
        let kw = m.get(1).copied().unwrap_or(kh).max(1);
        (kh, kw)
    }

    pub fn merged_token_count(&self, grid_h: usize, grid_w: usize) -> usize {
        let (kh, kw) = self.merge_kernel_size();
        (grid_h / kh) * (grid_w / kw)
    }

    pub fn projector_ln_eps(&self) -> f64 {
        self.vision_config.projector_ln_eps
    }

    pub fn effective_text_config(&self) -> TextConfig {
        let mut cfg = self.text_config.clone();
        if cfg.quantization_config.is_none() {
            cfg.quantization_config = self.quantization_config.clone();
        }
        cfg
    }

    pub fn moonvit_config(&self) -> MoonVitConfig {
        let v = &self.vision_config;
        let qkv_hidden = v.qkv_hidden_size.unwrap_or(v.vt_hidden_size);
        let head_dim = qkv_hidden / v.vt_num_attention_heads;
        let norm_type = if v.norm_type.eq_ignore_ascii_case("rmsnorm") {
            MoonVitNormType::RmsNorm
        } else {
            MoonVitNormType::LayerNorm
        };
        // PyTorch nn.RMSNorm(dim) with eps=None uses torch.finfo(x.dtype).eps.
        let layer_norm_eps = v.layer_norm_eps.unwrap_or(match norm_type {
            MoonVitNormType::RmsNorm => f64::from(f32::EPSILON),
            MoonVitNormType::LayerNorm => 1e-5,
        });
        let pos_interp_mode = if v.pos_emb_interpolation_mode.eq_ignore_ascii_case("bicubic") {
            PosInterpMode::Bicubic
        } else {
            PosInterpMode::Bilinear
        };
        MoonVitConfig {
            hidden_size: v.vt_hidden_size,
            intermediate_size: v.vt_intermediate_size,
            num_hidden_layers: v.vt_num_hidden_layers,
            num_attention_heads: v.vt_num_attention_heads,
            head_dim,
            patch_size: v.patch_size,
            num_channels: v.num_channels,
            init_pos_emb_height: v.init_pos_emb_height,
            init_pos_emb_width: v.init_pos_emb_width,
            init_pos_emb_time: Some(v.init_pos_emb_time),
            merge_kernel_size: self.merge_kernel_size(),
            layer_norm_eps,
            rope_theta: v
                .rope_theta
                .unwrap_or_else(MoonVitConfig::default_rope_theta),
            rope_layout: match v.vision_rope_layout.as_deref() {
                Some("split_axis_adjacent") => MoonVitRopeLayout::SplitAxisAdjacent,
                _ => MoonVitRopeLayout::InterleavedAxisAdjacent,
            },
            pos_interp_mode,
            norm_type,
            patch_embed_proj_bias: v.patch_embed_proj_bias,
            attn_bias: v.attn_bias,
            linear_bias: v.linear_bias,
        }
    }
}
