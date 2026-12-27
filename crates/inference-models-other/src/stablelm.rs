//! StableLM (`StableLmForCausalLM`) and Orion (`OrionForCausalLM`): Llama's blocks with LayerNorms. StableLM rotates a part of
//! each head, and its 12B norms each head's queries and keys and reads the attention's norm in the feed-forward too.

use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{DecoderSpec, NormKind, NormNames, QkNorm, RopeKind, RopeParameters, RopeShape},
    layers::Activation,
    serde_default_fn,
};

serde_default_fn!(Activation, default_activation, Activation::Silu);
serde_default_fn!(f64, default_layer_norm_eps, 1e-5);
serde_default_fn!(f32, default_rope_theta, 10_000.);
serde_default_fn!(f32, default_partial_rotary_factor, 0.25);
serde_default_fn!(usize, default_positions, 4096);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct StableLmConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: Option<usize>,
    #[serde(default = "default_activation")]
    pub hidden_act: Activation,
    #[serde(default = "default_layer_norm_eps")]
    pub layer_norm_eps: f64,
    #[serde(default = "default_positions")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f32,
    pub rope_scaling: Option<RopeParameters>,
    pub rope_parameters: Option<RopeParameters>,
    #[serde(default)]
    pub use_qkv_bias: bool,
    #[serde(default)]
    pub qk_layernorm: bool,
    #[serde(default)]
    pub use_parallel_residual: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl StableLmConfig {
    fn rope(&self) -> Result<RopeKind> {
        let params = self.rope_parameters.as_ref().or(self.rope_scaling.as_ref());
        let mut params = params.cloned().unwrap_or_default();
        params
            .partial_rotary_factor
            .get_or_insert(self.partial_rotary_factor);
        RopeParameters::kind(
            Some(&params),
            RopeShape {
                theta: self.rope_theta,
                head_dim: self.hidden_size / self.num_attention_heads,
                max_position_embeddings: self.max_position_embeddings,
            },
        )
    }

    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads.unwrap_or(self.num_attention_heads),
            head_dim: self.hidden_size / self.num_attention_heads,
            hidden_act: self.hidden_act,
            rms_norm_eps: self.layer_norm_eps,
            rope: self.rope()?,
            max_position_embeddings: self.max_position_embeddings,
            qkv_bias: self.use_qkv_bias,
            qk_norm: self.qk_layernorm.then_some(QkNorm::BeforeRope {
                q: "q_layernorm",
                k: "k_layernorm",
            }),
            qk_norm_kind: Some(NormKind::LayerPerHeadNoBias),
            norm: NormKind::Layer,
            norm_names: if self.use_parallel_residual {
                NormNames {
                    pre_ffn: None,
                    ..NormNames::PRE
                }
            } else {
                NormNames::PRE
            },
            layer_windows: vec![None; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        })
    }
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct OrionConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: Option<usize>,
    #[serde(default = "default_activation")]
    pub hidden_act: Activation,
    /// A LayerNorm's, whatever its name.
    #[serde(default = "default_layer_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_positions")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    pub rope_scaling: Option<RopeParameters>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl OrionConfig {
    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        let head_dim = self.hidden_size / self.num_attention_heads;
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads.unwrap_or(self.num_attention_heads),
            head_dim,
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope: RopeParameters::kind(
                self.rope_scaling.as_ref(),
                RopeShape {
                    theta: self.rope_theta,
                    head_dim,
                    max_position_embeddings: self.max_position_embeddings,
                },
            )?,
            max_position_embeddings: self.max_position_embeddings,
            norm: NormKind::Layer,
            layer_windows: vec![None; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        })
    }
}
