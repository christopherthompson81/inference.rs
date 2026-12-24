//! OpenBMB MiniCPM 1 and 4 (`MiniCPMForCausalLM`): Llama's decoder with scaled embeddings, residuals and logits, and
//! optionally LongRoPE.

use inference_quant::QuantizedConfig;
use serde::Serialize;

use crate::{
    decoder::{CausalLm, DecoderSpec, FoldedResiduals, RopeKind},
    layers::{Activation, PhiRopeConfig, PhiRopeScalingConfig, ScaledRopeType},
    serde_default_fn,
};

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f64, default_rope_theta, 10_000.0);
serde_default_fn!(f64, default_scale, 1.0);
serde_default_fn!(bool, default_tie_word_embeddings, true);
serde_default_fn!(Activation, default_hidden_act, Activation::Silu);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct LongRope {
    pub short_factor: Vec<f64>,
    pub long_factor: Vec<f64>,
    pub original_max_position_embeddings: usize,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct MiniCpmConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub rope_scaling: Option<LongRope>,
    #[serde(default = "default_tie_word_embeddings")]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_scale")]
    pub scale_emb: f64,
    #[serde(default = "default_scale")]
    pub scale_depth: f64,
    #[serde(default = "default_scale")]
    pub dim_model_base: f64,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl MiniCpmConfig {
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    #[allow(clippy::cast_precision_loss)]
    fn long_rope_magnitude(&self, scaling: &LongRope) -> f64 {
        let original = scaling.original_max_position_embeddings as f64;
        let stretch = self.max_position_embeddings as f64 / original;
        (1.0 + stretch.max(1.0).ln() / original.ln()).sqrt()
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn decoder_spec(&self) -> DecoderSpec {
        let folded = FoldedResiduals::new(
            self.scale_emb,
            self.scale_depth / (self.num_hidden_layers as f64).sqrt(),
            self.rms_norm_eps,
        );
        let rope = match &self.rope_scaling {
            Some(scaling) => RopeKind::Phi(PhiRopeConfig {
                rope_scaling: Some(PhiRopeScalingConfig::Classic {
                    short_factor: scaling.short_factor.clone(),
                    long_factor: scaling.long_factor.clone(),
                    scaling_type: ScaledRopeType::Su,
                }),
                scaling_attn_factor: Some(self.long_rope_magnitude(scaling)),
                max_position_embeddings: self.max_position_embeddings,
                original_max_position_embeddings: scaling.original_max_position_embeddings,
                rope_theta: self.rope_theta,
                head_dim: self.head_dim(),
                partial_rotary_factor: None,
            }),
            None => RopeKind::Default {
                theta: self.rope_theta as f32,
            },
        };
        DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.kv_heads(),
            head_dim: self.head_dim(),
            hidden_act: self.hidden_act,
            rms_norm_eps: folded.rms_norm_eps,
            rope,
            max_position_embeddings: self.max_position_embeddings,
            layer_windows: vec![None; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            embed_scale: Some(folded.embed_scale),
            logit_scale: Some(self.dim_model_base / self.hidden_size as f64),
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        }
    }
}

pub type Model = CausalLm;
