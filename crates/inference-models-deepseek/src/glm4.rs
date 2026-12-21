//! GLM4: the shared decoder with sandwich norms, partial adjacent-pair RoPE, q/k/v bias and a fused gate/up MLP.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use inference_quant::QuantizedConfig;
use serde::Serialize;

use crate::{
    decoder::{DecoderSpec, MlpKind, NormNames, RopeKind},
    layers::Activation,
    serde_default_fn,
};

#[derive(Debug, Clone, Default, Serialize, inference_json::FromJson)]
pub struct Glm4RopeParameters {
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub partial_rotary_factor: Option<f32>,
    #[serde(default)]
    pub mrope_section: Option<Vec<usize>>,
}

pub const SANDWICH_NORMS: NormNames = NormNames {
    input: Some("input_layernorm"),
    pre_ffn: Some("post_attention_layernorm"),
    post_attn: Some("post_self_attn_layernorm"),
    post_ffn: Some("post_mlp_layernorm"),
    last: "norm",
};

serde_default_fn!(bool, tie_word_embeddings, false);
serde_default_fn!(usize, max_position_embeddings, 32768);

#[derive(Debug, Clone, Default, Serialize, inference_json::FromJson)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub hidden_act: Activation,
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    pub sliding_window: Option<usize>,
    pub partial_rotary_factor: Option<f32>,
    #[serde(default)]
    pub rope_parameters: Option<Glm4RopeParameters>,
    #[serde(default)]
    pub rope_scaling: Option<Glm4RopeParameters>,
    #[serde(default)]
    pub num_nextn_predict_layers: Option<usize>,
    #[serde(default = "max_position_embeddings")]
    pub max_position_embeddings: usize,
    pub attention_bias: Option<bool>,
    pub head_dim: Option<usize>,
    pub quantization_config: Option<QuantizedConfig>,
    #[serde(default = "tie_word_embeddings")]
    pub tie_word_embeddings: bool,
}

impl Config {
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn effective_rope_theta(&self) -> f64 {
        self.rope_theta
            .or_else(|| self.rope_parameters.as_ref().and_then(|r| r.rope_theta))
            .or_else(|| self.rope_scaling.as_ref().and_then(|r| r.rope_theta))
            .unwrap_or(10_000.0)
    }

    pub fn effective_partial_rotary_factor(&self) -> f32 {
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
            .unwrap_or(1.0)
    }

    pub fn decoder_spec(&self) -> DecoderSpec {
        let head_dim = self.head_dim();
        let rotary_dim = (self.effective_partial_rotary_factor() * head_dim as f32) as usize;
        let bias = self.attention_bias.unwrap_or(false);
        DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads,
            head_dim,
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            // Follow the loader's pairing: HF and plain GGUF are adjacent; M-RoPE GGUF is permuted to half-split.
            rope: RopeKind::Partial {
                theta: self.effective_rope_theta() as f32,
                rotary_dim,
                is_gpt_neox: None,
            },
            max_position_embeddings: self.max_position_embeddings,
            qkv_bias: bias,
            layer_windows: vec![self.sliding_window; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            norm_names: SANDWICH_NORMS,
            mlp: MlpKind::MergedGateUp,
            ..Default::default()
        }
    }
}

pub type Model = crate::decoder::CausalLm;
