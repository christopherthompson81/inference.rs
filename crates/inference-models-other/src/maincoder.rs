//! Maincoder (`MaincoderForCausalLM`): Llama's blocks with heads of their own width, whose queries and keys are normed after
//! the rotation.

use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{DecoderSpec, ModuleNames, QkNorm, RopeParameters, RopeShape},
    layers::Activation,
    serde_default_fn,
};

serde_default_fn!(bool, default_true, true);
serde_default_fn!(f32, default_rope_theta, 1_000_000.);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct MaincoderConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    /// The MLP's width, where it is not `intermediate_size`.
    pub intermediate_size_mlp: Option<usize>,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub hidden_act: Activation,
    pub rms_norm_eps: f64,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    pub rope_scaling: Option<RopeParameters>,
    #[serde(default = "default_true")]
    pub use_qk_norm: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl MaincoderConfig {
    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size_mlp.unwrap_or(self.intermediate_size),
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope: RopeParameters::kind(
                self.rope_scaling.as_ref(),
                RopeShape {
                    theta: self.rope_theta,
                    head_dim: self.head_dim,
                    max_position_embeddings: self.max_position_embeddings,
                },
            )?,
            adjacent_rope: true,
            max_position_embeddings: self.max_position_embeddings,
            qk_norm: self.use_qk_norm.then_some(QkNorm::AfterRope {
                q: "q_norm",
                k: "k_norm",
            }),
            module_names: ModuleNames {
                ffn: "feed_forward",
                ..ModuleNames::HF
            },
            layer_windows: vec![None; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        })
    }
}
