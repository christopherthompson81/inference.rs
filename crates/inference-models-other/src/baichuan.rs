//! Baichuan 1 and 2 (`BaichuanForCausalLM`): Llama's decoder with q, k and v in one projection; the 7Bs rotate and the
//! 13Bs bias their scores by ALiBi. Baichuan 2's head has rows of unit length.

use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{Alibi, AlibiScaling, DecoderSpec, HeadWeights, ModuleNames, RopeKind},
    layers::Activation,
    serde_default_fn,
};

const MAX_ALIBI_BIAS: f64 = 8.0;
// the published configs have nothing else to tell the generations apart by
const FIRST_GENERATION_VOCAB: usize = 64_000;

serde_default_fn!(Activation, default_activation, Activation::Silu);
serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f32, default_rope_theta, 10_000.);
serde_default_fn!(usize, default_context, 4096);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct BaichuanConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_activation")]
    pub hidden_act: Activation,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    /// The rotating models' alone.
    pub max_position_embeddings: Option<usize>,
    #[serde(default = "default_context")]
    pub model_max_length: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Whether the head's rows are to be normalized; by the vocabulary when unset.
    pub norm_head: Option<bool>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl BaichuanConfig {
    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        let norm_head = self
            .norm_head
            .unwrap_or(self.vocab_size != FIRST_GENERATION_VOCAB);
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_attention_heads,
            head_dim: self.hidden_size / self.num_attention_heads,
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope: RopeKind::Default {
                theta: self.rope_theta,
            },
            alibi: self.max_position_embeddings.is_none().then_some(Alibi {
                max_bias: MAX_ALIBI_BIAS,
                scaling: AlibiScaling::None,
            }),
            max_position_embeddings: self
                .max_position_embeddings
                .unwrap_or(self.model_max_length),
            fused_qkv: true,
            module_names: ModuleNames {
                qkv_proj: "W_pack",
                ..ModuleNames::HF
            },
            head_weights: if norm_head {
                HeadWeights::UnitRows
            } else {
                HeadWeights::Stored
            },
            layer_windows: vec![None; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_second_generation_has_a_head_of_unit_rows() {
        let head = |vocab: usize| {
            let config = serde_json::json!({
                "vocab_size": vocab, "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 2,
                "num_attention_heads": 4,
            });
            let config: BaichuanConfig = serde_json::from_value(config).unwrap();
            config.decoder_spec().unwrap().head_weights
        };
        assert!(matches!(head(FIRST_GENERATION_VOCAB), HeadWeights::Stored));
        assert!(matches!(head(125_696), HeadWeights::UnitRows));
    }
}
