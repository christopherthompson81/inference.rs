//! Spark 2.5 and 2.6 (`Spark2_5ForCausalLM`): a gated attention with a fused q/k/v, and a RoPE of its own for each kind of
//! layer.

use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{
        DecoderSpec, GateAct, LayerRopeParameters, ModuleNames, OutputGate, RopeKind,
        RopeParameters, RopeShape, windows_by_type,
    },
    layers::Activation,
    serde_default_fn,
};

const DEFAULT_THETA: f32 = 10_000.;

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(Activation, default_act, Activation::Gelu);
serde_default_fn!(GateFunc, default_gate, GateFunc::Sigmoid);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, inference_json::FromJson)]
#[serde(rename_all = "lowercase")]
pub enum GateFunc {
    Sigmoid,
    Silu,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct Spark2_5Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: Option<usize>,
    pub head_dim: Option<usize>,
    #[serde(default = "default_act")]
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    pub rope_parameters: Option<LayerRopeParameters>,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub mlp_bias: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub headwise_attn_output_gate: bool,
    #[serde(default = "default_gate")]
    pub gate_attn_act_mode: GateFunc,
    pub sliding_window: Option<usize>,
    pub layer_types: Option<Vec<String>>,
    pub quantization_config: Option<QuantizedConfig>,
}

impl Spark2_5Config {
    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        if self.attention_bias && self.headwise_attn_output_gate {
            inference_tensor::bail!("Spark 2.5 with biases on its attention gate is not supported");
        }
        let head_dim = self
            .head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads);
        let rope = |params: Option<&RopeParameters>| -> Result<RopeKind> {
            RopeParameters::kind(
                params,
                RopeShape {
                    theta: DEFAULT_THETA,
                    head_dim,
                    max_position_embeddings: self.max_position_embeddings,
                },
            )
        };
        let ropes = self.rope_parameters.clone().unwrap_or_default();
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads.unwrap_or(self.num_attention_heads),
            head_dim,
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope: rope(ropes.full_attention.as_ref())?,
            local_rope: Some(rope(ropes.sliding_attention.as_ref())?),
            max_position_embeddings: self.max_position_embeddings,
            qkv_bias: self.attention_bias,
            o_bias: self.attention_bias,
            fused_qkv: true,
            o_proj_name: Some("out_proj"),
            output_gate: self.headwise_attn_output_gate.then_some(OutputGate {
                proj: "g_proj",
                act: match self.gate_attn_act_mode {
                    GateFunc::Sigmoid => GateAct::Sigmoid,
                    GateFunc::Silu => GateAct::Silu,
                },
                per_head: true,
                bias: None,
            }),
            module_names: ModuleNames {
                embed_tokens: "embedding",
                qkv_proj: "q_k_v_proj",
                ..ModuleNames::HF
            },
            mlp_bias: self.mlp_bias,
            layer_windows: match &self.layer_types {
                Some(types) => windows_by_type(types, self.num_hidden_layers, self.sliding_window)?,
                None => vec![None; self.num_hidden_layers],
            },
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        })
    }
}
