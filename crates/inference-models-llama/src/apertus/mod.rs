//! Apertus (`ApertusForCausalLM`): a Llama decoder with q/k norms and an ungated MLP under the learned xIELU.

use inference_quant::{QuantizedConfig, ShardedVarBuilder};
use serde::Serialize;

use crate::{
    amoe::AnyMoeLoraTarget,
    decoder::{DecoderSpec, MlpKind, NormNames, QkNorm, RopeKind, RopeParameters, RopeShape},
    layers::XIelu,
    serde_default_fn,
};

const ACTIVATION: &str = "xielu";
const APERTUS_MLP: &[AnyMoeLoraTarget; 2] = &[
    AnyMoeLoraTarget::up("up_proj"),
    AnyMoeLoraTarget::down("down_proj"),
];

serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(f32, default_rope_theta, 12_000_000.0);
serde_default_fn!(usize, default_max_pos, 65_536);
serde_default_fn!(bool, default_true, true);
serde_default_fn!(String, default_hidden_act, ACTIVATION.to_string());

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct ApertusConfig {
    pub vocab_size: usize,
    /// Apertus 1.5 projects logits to the text subset of the vocabulary and pads the tail.
    #[serde(default)]
    pub output_vocab_size: Option<usize>,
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
    #[serde(default)]
    pub rope_scaling: Option<RopeParameters>,
    #[serde(default)]
    pub rope_parameters: Option<RopeParameters>,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub mlp_bias: bool,
    #[serde(default = "default_true")]
    pub qk_norm: bool,
    #[serde(default)]
    pub post_norm: bool,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
    /// Each layer's activation from a GGUF's metadata; a checkpoint has them as `mlp.act_fn` tensors.
    #[serde(default)]
    pub xielu_alpha_n: Option<Vec<f32>>,
    #[serde(default)]
    pub xielu_alpha_p: Option<Vec<f32>>,
    #[serde(default)]
    pub xielu_beta: Option<Vec<f32>>,
    #[serde(default)]
    pub xielu_eps: Option<Vec<f32>>,
}

impl ApertusConfig {
    pub fn parse_json(config: &str) -> serde_json::Result<Self> {
        let value: serde_json::Value = serde_json::from_str(config)?;
        if let Some(text) = value.get("text_config") {
            let mut text_obj = text.clone();
            if let (Some(dst), Some(src)) = (text_obj.as_object_mut(), value.as_object()) {
                for key in ["output_vocab_size", "quantization_config"] {
                    if !dst.contains_key(key)
                        && let Some(v) = src.get(key)
                    {
                        dst.insert(key.to_string(), v.clone());
                    }
                }
            }
            return serde_json::from_value(text_obj);
        }
        serde_json::from_value(value)
    }

    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    fn xielu_from_config(&self, layer: usize) -> Option<XIelu> {
        let of = |values: &Option<Vec<f32>>| values.as_ref()?.get(layer).copied();
        Some(XIelu {
            alpha_p: of(&self.xielu_alpha_p)?,
            alpha_n: of(&self.xielu_alpha_n)?,
            beta: of(&self.xielu_beta)?,
            eps: of(&self.xielu_eps)?,
        })
    }

    fn rope(&self) -> inference_tensor::Result<RopeKind> {
        let params = self.rope_scaling.as_ref().or(self.rope_parameters.as_ref());
        match params {
            // a GGUF has the scaling as `rope_freqs.weight`
            None => Ok(RopeKind::Llama3 {
                theta: self.rope_theta,
                scaling: None,
            }),
            Some(_) => RopeParameters::kind(
                params,
                RopeShape {
                    theta: self.rope_theta,
                    head_dim: self.head_dim(),
                    max_position_embeddings: self.max_position_embeddings,
                },
            ),
        }
    }

    /// `vb` is the checkpoint's root, which the activations' parameters are read from.
    pub fn decoder_spec(&self, vb: &ShardedVarBuilder) -> inference_tensor::Result<DecoderSpec> {
        if self.hidden_act != ACTIVATION || !self.qk_norm || self.post_norm {
            inference_tensor::bail!(
                "Apertus runs with xIELU, q/k norms and pre-norm layers, not `{}`, qk_norm={} and post_norm={}",
                self.hidden_act,
                self.qk_norm,
                self.post_norm
            );
        }
        let layers = vb.pp("model.layers");
        let xielu = (0..self.num_hidden_layers)
            .map(|layer| match self.xielu_from_config(layer) {
                Some(xielu) => Ok(xielu),
                None => XIelu::stored(&layers.pp(layer).pp("mlp"))?.ok_or_else(|| {
                    inference_tensor::Error::msg(format!(
                        "layer {layer} has no xIELU parameters in the checkpoint or the config"
                    ))
                }),
            })
            .collect::<inference_tensor::Result<Vec<_>>>()?;
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            output_vocab_size: self.output_vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.kv_heads(),
            head_dim: self.head_dim(),
            rms_norm_eps: self.rms_norm_eps,
            rope: self.rope()?,
            max_position_embeddings: self.max_position_embeddings,
            qkv_bias: self.attention_bias,
            o_bias: self.attention_bias,
            qk_norm: Some(QkNorm::BEFORE_ROPE),
            norm_names: NormNames {
                input: Some("attention_layernorm"),
                pre_ffn: Some("feedforward_layernorm"),
                ..NormNames::PRE
            },
            mlp: MlpKind::Plain {
                projections: APERTUS_MLP,
                bias: self.mlp_bias,
            },
            xielu,
            layer_windows: vec![None; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        })
    }
}

pub type ApertusModel = crate::decoder::CausalLm;
