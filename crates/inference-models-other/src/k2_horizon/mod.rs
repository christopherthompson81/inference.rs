//! K2 Horizon: norms over groups of features, gated attention, and in the MoVA models routed experts for the values too.

use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{
        DecoderSpec, GateAct, MLP, MoeRouting, MoeSpec, NormKind, OutputGate, QkNorm, RopeKind,
        RopeParameters, RopeShape, RouterScore, ScoredRouting, SelectionBias, SharedExpertSpec,
        ValueExpertsSpec,
    },
    layers::Activation,
    moe::ExpertProjNames,
    serde_default_fn,
};

const SHARED_EXPERTS: &str = "shared_experts";
const DEFAULT_THETA: f32 = 10_000.;

// the published config class's defaults
serde_default_fn!(Activation, default_act, Activation::Silu);
serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(usize, default_one, 1);
serde_default_fn!(usize, default_head_dim, 128);
serde_default_fn!(bool, default_true, true);
serde_default_fn!(ScoreFunc, default_score, ScoreFunc::Softmax);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, inference_json::FromJson)]
#[serde(rename_all = "lowercase")]
pub enum ScoreFunc {
    Softmax,
    Sigmoid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, inference_json::FromJson)]
#[serde(rename_all = "lowercase")]
pub enum GateFunc {
    Softplus,
    Silu,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct K2HorizonConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_act")]
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    pub rope_theta: Option<f32>,
    #[serde(alias = "rope_scaling")]
    pub rope_parameters: Option<RopeParameters>,
    /// The features of a head that rotate, by the fastest of the whole head's frequencies.
    pub rope_head_dim: Option<usize>,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub use_sliding_window: bool,
    #[serde(default = "default_one")]
    pub layernorm_num_groups: usize,
    #[serde(default = "default_true")]
    pub query_key_norm: bool,
    pub attention_gate_func: Option<GateFunc>,
    #[serde(default)]
    pub num_experts: usize,
    #[serde(default)]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub num_shared_experts: usize,
    #[serde(default)]
    pub mlp_only_layers: Option<Vec<usize>>,
    #[serde(default = "default_one")]
    pub decoder_sparse_step: usize,
    #[serde(default)]
    pub norm_topk_prob: bool,
    #[serde(default)]
    pub moe_gate_bias: bool,
    #[serde(default = "default_score")]
    pub router_score_func: ScoreFunc,
    pub router_scaling_factor: Option<f32>,
    #[serde(default)]
    pub mova_num_experts: usize,
    #[serde(default)]
    pub mova_num_experts_per_tok: usize,
    pub quantization_config: Option<QuantizedConfig>,
}

impl K2HorizonConfig {
    fn is_dense(&self, layer: usize) -> bool {
        let listed = self.mlp_only_layers.as_ref();
        self.num_experts == 0
            || listed.is_some_and(|layers| layers.contains(&layer))
            || !(layer + 1).is_multiple_of(self.decoder_sparse_step)
    }

    fn rope(&self) -> Result<RopeKind> {
        let rotary_dim = self.rope_head_dim.unwrap_or(self.head_dim);
        let kind = RopeParameters::kind(
            self.rope_parameters.as_ref(),
            RopeShape {
                theta: self.rope_theta.unwrap_or(DEFAULT_THETA),
                head_dim: self.head_dim,
                max_position_embeddings: self.max_position_embeddings,
            },
        )?;
        match kind {
            kind if rotary_dim == self.head_dim => Ok(kind),
            RopeKind::Default { theta } => Ok(RopeKind::FastestPairs { theta, rotary_dim }),
            _ => inference_tensor::bail!(
                "K2 Horizon with `rope_head_dim` below `head_dim` and scaled RoPE is not supported"
            ),
        }
    }

    fn norm(&self) -> NormKind {
        match self.layernorm_num_groups {
            1 => NormKind::Rms,
            groups => NormKind::GroupedRms {
                width: self.hidden_size / groups,
            },
        }
    }

    fn routing(&self, k: usize, renormalize: bool, bias: &'static str) -> ScoredRouting {
        ScoredRouting {
            k,
            score: match self.router_score_func {
                ScoreFunc::Softmax => RouterScore::Softmax,
                ScoreFunc::Sigmoid => RouterScore::Sigmoid,
            },
            renormalize,
            scale: self.router_scaling_factor.unwrap_or(1.),
            softcap: None,
            bias: self.moe_gate_bias.then_some(SelectionBias::At(bias)),
        }
    }

    fn output_gate(&self) -> Option<OutputGate> {
        Some(OutputGate {
            proj: "gate_proj",
            act: match self.attention_gate_func? {
                // log2(1 + 2^x)
                GateFunc::Softplus => GateAct::Softplus {
                    beta: std::f64::consts::LN_2,
                },
                GateFunc::Silu => GateAct::Silu,
            },
            per_head: false,
            bias: None,
        })
    }

    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        if self.use_sliding_window {
            inference_tensor::bail!("K2 Horizon with sliding attention is not supported");
        }
        if !self.hidden_size.is_multiple_of(self.layernorm_num_groups) {
            inference_tensor::bail!("`layernorm_num_groups` does not divide `hidden_size`");
        }
        let layers = 0..self.num_hidden_layers;
        let dense_layers: Vec<_> = layers.filter(|&layer| self.is_dense(layer)).collect();
        let sparse = dense_layers.len() < self.num_hidden_layers;
        let shared_size = self.num_shared_experts * self.moe_intermediate_size;
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            norm: self.norm(),
            rope: self.rope()?,
            max_position_embeddings: self.max_position_embeddings,
            qkv_bias: self.attention_bias,
            o_bias: self.attention_bias,
            qk_norm: self.query_key_norm.then_some(QkNorm::FullWidth {
                q: "q_norm",
                k: "k_norm",
            }),
            qk_norm_kind: Some(NormKind::GroupedRms {
                width: self.head_dim,
            }),
            layer_windows: vec![None; self.num_hidden_layers],
            output_gate: self.output_gate(),
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            value_experts: (sparse && self.mova_num_experts > 0).then(|| ValueExpertsSpec {
                num_experts: self.mova_num_experts,
                routing: self.routing(
                    self.mova_num_experts_per_tok,
                    self.mova_num_experts_per_tok > 1,
                    "bias",
                ),
                act: self.hidden_act,
            }),
            moe: sparse.then(|| MoeSpec {
                num_experts: self.num_experts,
                intermediate_size: self.moe_intermediate_size,
                routing: MoeRouting::Scored(self.routing(
                    self.num_experts_per_tok,
                    self.norm_topk_prob,
                    "gate.bias",
                )),
                quantized_router: false,
                expert_names: ExpertProjNames::DEFAULT,
                name: MLP,
                dense_layers,
                cuda_decode_graphs: true,
                shared_expert: (shared_size > 0).then_some(SharedExpertSpec {
                    intermediate_size: shared_size,
                    name: SHARED_EXPERTS,
                    gated: false,
                    averaged: false,
                }),
            }),
            ..Default::default()
        })
    }
}
