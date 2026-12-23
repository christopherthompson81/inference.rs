//! Nanbeige 4.2 (`NanbeigeForCausalLM`): a Llama stack run `num_loops` times, each pass with K/V of its own.

use inference_quant::QuantizedConfig;
use serde::Serialize;

use crate::{
    decoder::{DecoderSpec, LayerLoops, RopeParameters, RopeShape},
    layers::Activation,
    serde_default_fn,
};

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f32, default_rope_theta, 10_000.0);
serde_default_fn!(usize, default_max_pos, 32_768);
serde_default_fn!(usize, default_num_loops, 1);
serde_default_fn!(Activation, default_hidden_act, Activation::Silu);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct NanbeigeConfig {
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
    #[serde(default)]
    pub rope_scaling: Option<RopeParameters>,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: Activation,
    #[serde(default = "default_num_loops")]
    pub num_loops: usize,
    #[serde(default)]
    pub skip_loop_final_norm: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
    // switches of the published code that no published checkpoint sets
    #[serde(default)]
    pub enable_double_loop_split: bool,
    #[serde(default)]
    pub loop_share_kv: bool,
}

impl NanbeigeConfig {
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn loops(&self) -> LayerLoops {
        LayerLoops {
            count: self.num_loops.max(1),
            norm_each: !self.skip_loop_final_norm,
        }
    }

    pub fn decoder_spec(&self) -> inference_tensor::Result<DecoderSpec> {
        if self.enable_double_loop_split || self.loop_share_kv {
            inference_tensor::bail!(
                "Nanbeige's `enable_double_loop_split` and `loop_share_kv` are not supported"
            );
        }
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
            loops: self.loops(),
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        })
    }
}

pub type NanbeigeModel = crate::decoder::CausalLm;
