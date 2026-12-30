//! Configuration for GLM-4V / GLM-4.6V-Flash / GLM-OCR (`Glm4vConfig`) and
//! GLM-4.5V / GLM-4.6V (`Glm4vMoeConfig`).

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use inference_nn::vision::glm4v::Glm4vVisionConfig;
use inference_quant::QuantizedConfig;

use crate::decoder::{DecoderSpec, MlpKind, ModuleNames, RopeKind, RopeParameters};
use crate::glm4::SANDWICH_NORMS;
use crate::glm4_moe::Glm4MoeConfig;
use crate::layers::Activation;
use crate::serde_default_fn;

serde_default_fn!(usize, default_depth, 24);
serde_default_fn!(usize, default_hidden_size, 1536);
serde_default_fn!(usize, default_intermediate_size, 13_696);
serde_default_fn!(usize, default_num_heads, 12);
serde_default_fn!(usize, default_in_channels, 3);
serde_default_fn!(usize, default_patch_size, 14);
serde_default_fn!(usize, default_temporal_patch_size, 2);
serde_default_fn!(usize, default_spatial_merge_size, 2);
serde_default_fn!(usize, default_out_hidden_size, 4096);
serde_default_fn!(usize, default_image_size, 336);
serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(Activation, default_hidden_act, Activation::Silu);
serde_default_fn!(usize, default_max_position_embeddings, 32_768);
serde_default_fn!(u32, default_image_token_id, 151_343);
serde_default_fn!(u32, default_video_token_id, 151_344);
serde_default_fn!(u32, default_image_start_token_id, 151_339);
serde_default_fn!(u32, default_image_end_token_id, 151_340);
serde_default_fn!(u32, default_video_start_token_id, 151_341);
serde_default_fn!(u32, default_video_end_token_id, 151_342);

// GLM-4.6V's configs say `glm4v` and `glm4v_moe` as GLM-4.1V's and GLM-4.5V's do, and differ in the text window
const GLM4V_WINDOW: usize = 65_536;

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Glm4vVisionJsonConfig {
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
    #[serde(default)]
    pub image_size: Option<usize>,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub attention_bias: Option<bool>,
    #[serde(default)]
    pub hidden_act: Option<String>,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub rope_parameters: Option<RopeParameters>,
    // Explicit overrides emitted by native GGUF config synthesis.
    #[serde(default)]
    pub mlp_intermediate_size: Option<usize>,
    #[serde(default)]
    pub projection_intermediate_size: Option<usize>,
    #[serde(default)]
    pub attn_proj_bias: Option<bool>,
    #[serde(default)]
    pub mlp_bias: Option<bool>,
    #[serde(default)]
    pub has_position_embedding: Option<bool>,
}

impl Glm4vVisionJsonConfig {
    pub fn to_vision_config(&self, is_glm_ocr: bool) -> Glm4vVisionConfig {
        let rope_theta = self
            .rope_theta
            .or_else(|| {
                self.rope_parameters
                    .as_ref()
                    .and_then(|r| r.rope_theta.map(f64::from))
            })
            .unwrap_or_else(Glm4vVisionConfig::default_rope_theta);

        let (mlp_inter, proj_inter, attn_bias, proj_bias, mlp_bias, has_pos_emb) = if is_glm_ocr {
            let attn_bias = self.attention_bias.unwrap_or(true);
            (
                self.mlp_intermediate_size.unwrap_or(self.intermediate_size),
                self.projection_intermediate_size
                    .unwrap_or(self.out_hidden_size * self.in_channels),
                attn_bias,
                self.attn_proj_bias.unwrap_or(attn_bias),
                self.mlp_bias.unwrap_or(true),
                self.has_position_embedding.unwrap_or(false),
            )
        } else {
            // In transformers Glm4v, block MLP width is out_hidden_size and merger width is intermediate_size;
            // attn.proj never has a bias even if attention_bias is true.
            (
                self.mlp_intermediate_size.unwrap_or(self.out_hidden_size),
                self.projection_intermediate_size
                    .unwrap_or(self.intermediate_size),
                self.attention_bias.unwrap_or(false),
                self.attn_proj_bias.unwrap_or(false),
                self.mlp_bias.unwrap_or(false),
                self.has_position_embedding.unwrap_or(true),
            )
        };

        let init_pos_emb_side = has_pos_emb.then(|| {
            let side = self.image_size.unwrap_or_else(default_image_size) / self.patch_size.max(1);
            side.max(1)
        });

        Glm4vVisionConfig {
            depth: self.depth,
            hidden_size: self.hidden_size,
            intermediate_size: mlp_inter,
            num_heads: self.num_heads,
            in_channels: self.in_channels,
            patch_size: self.patch_size,
            temporal_patch_size: self.temporal_patch_size,
            spatial_merge_size: self.spatial_merge_size,
            out_hidden_size: self.out_hidden_size,
            projection_intermediate_size: proj_inter,
            rms_norm_eps: self.rms_norm_eps,
            layer_norm_eps: Glm4vVisionConfig::default_layer_norm_eps(),
            swiglu_limit: None,
            attention_bias: attn_bias,
            attn_proj_bias: proj_bias,
            mlp_bias,
            rope_theta,
            init_pos_emb_side,
        }
    }
}

pub(crate) fn default_mrope_section(rotary_dim: usize) -> Vec<usize> {
    let half = rotary_dim / 2;
    match rotary_dim {
        64 => vec![8, 12, 12],
        128 => vec![16, 24, 24],
        _ => {
            let t = half / 4;
            let h = (half * 3) / 8;
            let w = half - t - h;
            vec![t, h, w]
        }
    }
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Glm4vTextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: Activation,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub partial_rotary_factor: Option<f32>,
    #[serde(default)]
    pub rope_parameters: Option<RopeParameters>,
    #[serde(default)]
    pub rope_scaling: Option<RopeParameters>,
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub attention_bias: Option<bool>,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub num_nextn_predict_layers: Option<usize>,
    #[serde(default, alias = "quantization")]
    pub quantization_config: Option<QuantizedConfig>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

impl Glm4vTextConfig {
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn effective_rope_theta(&self) -> f64 {
        self.rope_theta
            .or_else(|| {
                self.rope_parameters
                    .as_ref()
                    .and_then(|r| r.rope_theta.map(f64::from))
            })
            .or_else(|| {
                self.rope_scaling
                    .as_ref()
                    .and_then(|r| r.rope_theta.map(f64::from))
            })
            .unwrap_or(10_000.0)
    }

    pub fn effective_partial_rotary_factor(&self, is_glm_ocr: bool) -> f32 {
        self.partial_rotary_factor
            .or_else(|| {
                self.rope_parameters
                    .as_ref()
                    .and_then(|r| r.partial_rotary_factor)
            })
            .or_else(|| {
                self.rope_scaling
                    .as_ref()
                    .and_then(|r| r.partial_rotary_factor)
            })
            .unwrap_or(if is_glm_ocr { 1.0 } else { 0.5 })
    }

    pub fn mrope_section(&self, is_glm_ocr: bool) -> Vec<usize> {
        let rotary_dim =
            (self.effective_partial_rotary_factor(is_glm_ocr) * self.head_dim() as f32) as usize;
        self.rope_parameters
            .as_ref()
            .and_then(|r| r.mrope_section.clone())
            .or_else(|| {
                self.rope_scaling
                    .as_ref()
                    .and_then(|r| r.mrope_section.clone())
            })
            .unwrap_or_else(|| default_mrope_section(rotary_dim))
    }

    pub fn decoder_spec(
        &self,
        is_glm_ocr: bool,
        model_prefix: &'static str,
        top_tie: Option<bool>,
        top_quant: Option<&QuantizedConfig>,
    ) -> DecoderSpec {
        let head_dim = self.head_dim();
        let rotary_dim =
            (self.effective_partial_rotary_factor(is_glm_ocr) * head_dim as f32) as usize;
        let sections = self.mrope_section(is_glm_ocr);
        DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads,
            head_dim,
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope: RopeKind::MRope {
                theta: self.effective_rope_theta() as f32,
                sections,
                interleaved: false,
                rotary_dim: Some(rotary_dim),
                // Follow loader pairing: HF is adjacent (false), GGUF NormalToNeox is half-split (true).
                is_gpt_neox: None,
            },
            max_position_embeddings: self.max_position_embeddings,
            qkv_bias: self.attention_bias.unwrap_or(false),
            layer_windows: vec![self.sliding_window; self.num_hidden_layers],
            tie_word_embeddings: top_tie.unwrap_or(self.tie_word_embeddings),
            quantization_config: self
                .quantization_config
                .clone()
                .or_else(|| top_quant.cloned()),
            norm_names: SANDWICH_NORMS,
            module_names: ModuleNames {
                model: model_prefix,
                ..ModuleNames::HF
            },
            mlp: MlpKind::MergedGateUp,
            ..Default::default()
        }
    }
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Glm4vConfig {
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default)]
    pub model_type: Option<String>,
    pub vision_config: Glm4vVisionJsonConfig,
    pub text_config: Glm4vTextConfig,
    #[serde(default = "default_image_token_id")]
    pub image_token_id: u32,
    #[serde(default = "default_video_token_id")]
    pub video_token_id: u32,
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
}

impl Glm4vConfig {
    pub fn from_json(json: &str) -> serde_json::Result<Self> {
        inference_json::from_str(json).map_err(serde::de::Error::custom)
    }

    pub fn is_glm_ocr(&self) -> bool {
        self.model_type.as_deref() == Some("glm_ocr")
            || self
                .architectures
                .iter()
                .any(|arch| arch == "GlmOcrForConditionalGeneration")
    }

    /// Whether a checkpoint without a processor config is GLM-4.6V-Flash or GLM-OCR.
    pub fn uses_seconds_timestamps(&self) -> bool {
        self.is_glm_ocr() || self.text_config.max_position_embeddings > GLM4V_WINDOW
    }

    pub fn glm4v_vision_config(&self) -> Glm4vVisionConfig {
        self.vision_config.to_vision_config(self.is_glm_ocr())
    }
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Glm4vMoeConfig {
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default)]
    pub model_type: Option<String>,
    pub vision_config: Glm4vVisionJsonConfig,
    pub text_config: Glm4MoeConfig,
    #[serde(default = "default_image_token_id")]
    pub image_token_id: u32,
    #[serde(default = "default_video_token_id")]
    pub video_token_id: u32,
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
}

impl Glm4vMoeConfig {
    pub fn from_json(json: &str) -> serde_json::Result<Self> {
        inference_json::from_str(json).map_err(serde::de::Error::custom)
    }

    pub fn glm4v_vision_config(&self) -> Glm4vVisionConfig {
        self.vision_config.to_vision_config(false)
    }

    /// Whether a checkpoint without a processor config is GLM-4.6V.
    pub fn uses_seconds_timestamps(&self) -> bool {
        self.text_config.max_position_embeddings > GLM4V_WINDOW
    }

    pub fn effective_text_config(&self) -> Glm4MoeConfig {
        let mut cfg = self.text_config.clone();
        if cfg.quantization_config.is_none() {
            cfg.quantization_config = self.quantization_config.clone();
        }
        if let Some(tie) = self.tie_word_embeddings {
            cfg.tie_word_embeddings = tie;
        }
        cfg
    }

    pub fn mrope_section(&self) -> Vec<usize> {
        let head_dim = self.text_config.head_dim();
        let rotary_dim =
            (self.text_config.effective_partial_rotary_factor() * head_dim as f32) as usize;
        self.text_config
            .mrope_section()
            .unwrap_or_else(|| default_mrope_section(rotary_dim))
    }
}
