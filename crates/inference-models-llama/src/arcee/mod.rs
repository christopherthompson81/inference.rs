//! Arcee AFM (`ArceeForCausalLM`): Llama decoder with an ungated ReLU^2 MLP.

use inference_quant::QuantizedConfig;
use serde::Serialize;

use crate::{
    amoe::AnyMoeLoraTarget,
    decoder::{DecoderSpec, MlpKind, RopeParameters, RopeShape},
    layers::Activation,
    serde_default_fn,
};

const ARCEE_MLP: &[AnyMoeLoraTarget; 2] = &[
    AnyMoeLoraTarget::up("up_proj"),
    AnyMoeLoraTarget::down("down_proj"),
];

serde_default_fn!(bool, default_false, false);
serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(f32, default_rope_theta, 10_000.0);
serde_default_fn!(usize, default_max_pos, 4096);
serde_default_fn!(Activation, default_relu2, Activation::Relu2);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct ArceeConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(alias = "rope_parameters")]
    pub rope_scaling: Option<RopeParameters>,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub mlp_bias: bool,
    #[serde(default = "default_relu2")]
    pub hidden_act: Activation,
    #[serde(default = "default_false")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl ArceeConfig {
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn decoder_spec(&self) -> inference_tensor::Result<DecoderSpec> {
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.kv_heads(),
            head_dim: self.head_dim(),
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope: RopeParameters::kind(
                self.rope_scaling.as_ref(),
                RopeShape {
                    theta: self.rope_theta,
                    head_dim: self.head_dim(),
                    max_position_embeddings: self.max_position_embeddings,
                },
            )?,
            max_position_embeddings: self.max_position_embeddings,
            qkv_bias: self.attention_bias,
            o_bias: self.attention_bias,
            layer_windows: vec![None; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            mlp: MlpKind::Plain {
                projections: ARCEE_MLP,
                bias: self.mlp_bias,
            },
            ..Default::default()
        })
    }
}

pub type ArceeModel = crate::decoder::CausalLm;
