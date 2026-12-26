//! Flint (`FlintForCausalLM`): sliding layers beside NoPE global ones, a learned sink on every head, and sigmoid-routed
//! experts with a shared one after the leading dense layers.

use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{
        DecoderSpec, MLP, MoeRouting, MoeSpec, QkNorm, RopeKind, RouterScore, ScoredRouting,
        SelectionBias, SharedExpertSpec, SinkSpec, windows_by_type,
    },
    layers::Activation,
    moe::ExpertProjNames,
};

const LEARNED_SINKS: &str = "learnable";
const SINKS: SinkSpec = SinkSpec {
    name: "softmax_offset",
    full: true,
    sliding: true,
};
const EXPERT_BIAS: &str = "gate.expert_bias";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, inference_json::FromJson)]
#[serde(rename_all = "lowercase")]
pub enum RouterScoreFunction {
    Sigmoid,
    Softmax,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct FlintConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f32,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub layer_types: Vec<String>,
    pub sliding_window: Option<usize>,
    pub no_rope_layer_indices: Vec<usize>,
    pub softmax_type: String,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub norm_topk_prob: bool,
    pub router_score_function: RouterScoreFunction,
    #[serde(default)]
    pub router_expert_bias: bool,
    pub mlp_only_layers: Vec<usize>,
    pub quantization_config: Option<QuantizedConfig>,
}

impl FlintConfig {
    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        if self.softmax_type != LEARNED_SINKS {
            inference_tensor::bail!(
                "Flint's `softmax_type` `{}` is not supported",
                self.softmax_type
            );
        }
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope: RopeKind::Default {
                theta: self.rope_theta,
            },
            max_position_embeddings: self.max_position_embeddings,
            qkv_bias: self.attention_bias,
            o_bias: self.attention_bias,
            qk_norm: Some(QkNorm::BEFORE_ROPE),
            sinks: Some(SINKS),
            no_rope_layers: self.no_rope_layer_indices.clone(),
            layer_windows: windows_by_type(
                &self.layer_types,
                self.num_hidden_layers,
                self.sliding_window,
            )?,
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            moe: Some(MoeSpec {
                num_experts: self.num_experts,
                intermediate_size: self.moe_intermediate_size,
                routing: MoeRouting::Scored(ScoredRouting {
                    k: self.num_experts_per_tok,
                    score: match self.router_score_function {
                        RouterScoreFunction::Sigmoid => RouterScore::Sigmoid,
                        RouterScoreFunction::Softmax => RouterScore::Softmax,
                    },
                    renormalize: self.norm_topk_prob,
                    scale: 1.,
                    softcap: None,
                    bias: self
                        .router_expert_bias
                        .then_some(SelectionBias::At(EXPERT_BIAS)),
                }),
                quantized_router: false,
                expert_names: ExpertProjNames::DEFAULT,
                name: MLP,
                dense_layers: self.mlp_only_layers.clone(),
                cuda_decode_graphs: true,
                shared_expert: Some(SharedExpertSpec {
                    intermediate_size: self.shared_expert_intermediate_size,
                    name: "shared_expert",
                    gated: false,
                    averaged: false,
                }),
            }),
            ..Default::default()
        })
    }
}
