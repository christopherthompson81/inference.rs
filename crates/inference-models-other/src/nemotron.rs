//! Nemotron 4 and Minitron (`NemotronForCausalLM`): LayerNorm1p, partial RoPE and an ungated squared-ReLU MLP.

use inference_nn::amoe::AnyMoeLoraTarget;
use inference_quant::{QuantizedConfig, ShardedVarBuilder};
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{DecoderSpec, MlpKind, NormKind, RopeKind, RopeParameters, RopeShape},
    layers::Activation,
    serde_default_fn,
};

const NEMOTRON_MLP: &[AnyMoeLoraTarget; 2] = &[
    AnyMoeLoraTarget::up("up_proj"),
    AnyMoeLoraTarget::down("down_proj"),
];

serde_default_fn!(Activation, default_activation, Activation::Relu2);
serde_default_fn!(f64, default_norm_eps, 1e-5);
serde_default_fn!(f32, default_rope_theta, 10_000.);
serde_default_fn!(f32, default_partial_rotary_factor, 0.5);
serde_default_fn!(usize, default_positions, 4096);
serde_default_fn!(bool, default_true, true);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct NemotronConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: Option<usize>,
    pub head_dim: Option<usize>,
    #[serde(default = "default_activation")]
    pub hidden_act: Activation,
    #[serde(default = "default_norm_eps", alias = "layer_norm_eps")]
    pub norm_eps: f64,
    #[serde(default = "default_positions")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f32,
    pub rope_scaling: Option<RopeParameters>,
    pub rope_parameters: Option<RopeParameters>,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub mlp_bias: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Safetensors stores LayerNorm1p (`weight + 1`); llama.cpp folds `+ 1` at GGUF conversion time.
    #[serde(default = "default_true")]
    pub norm_1p: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl NemotronConfig {
    fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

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
                head_dim: self.head_dim(),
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
            head_dim: self.head_dim(),
            hidden_act: self.hidden_act,
            rms_norm_eps: self.norm_eps,
            rope: self.rope()?,
            max_position_embeddings: self.max_position_embeddings,
            qkv_bias: self.attention_bias,
            o_bias: self.attention_bias,
            norm: if self.norm_1p {
                NormKind::Layer1p
            } else {
                NormKind::Layer
            },
            mlp: MlpKind::Plain {
                projections: NEMOTRON_MLP,
                bias: self.mlp_bias,
            },
            layer_windows: vec![None; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        })
    }

    pub fn place(
        &self,
        mut spec: DecoderSpec,
        vb: ShardedVarBuilder,
    ) -> (DecoderSpec, ShardedVarBuilder) {
        if vb.weight_source().is_some() {
            spec.norm = NormKind::Layer;
        }
        (spec, vb)
    }
}
