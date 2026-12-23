//! MiniMax-M2 (`MiniMaxM2ForCausalLM`): GQA with partial RoPE, full-width QK RMSNorm, and
//! bias-routed sigmoid MoE over Mixtral-named experts (`w1`/`w3`/`w2`).

use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{
        BLOCK_SPARSE_MOE, DecoderSpec, MoeRouting, MoeSpec, QkNorm, RopeKind, SelectionBias,
    },
    layers::Activation,
    moe::ExpertProjNames,
    serde_default_fn,
};

const DEFAULT_RMS_NORM_EPS: f64 = 1e-6;
const DEFAULT_ROPE_THETA: f64 = 5_000_000.0;

serde_default_fn!(Activation, default_silu, Activation::Silu);
serde_default_fn!(f64, default_rms_norm_eps, DEFAULT_RMS_NORM_EPS);

#[derive(Debug, Clone, Default, Serialize, inference_json::FromJson)]
pub struct MiniMaxM2RopeParameters {
    pub rope_type: Option<String>,
    pub rope_theta: Option<f64>,
    pub partial_rotary_factor: Option<f64>,
}

#[derive(Debug, Clone, Default, Serialize, inference_json::FromJson)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: Option<usize>,
    #[serde(default = "default_silu")]
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    pub rope_theta: Option<f64>,
    pub rotary_dim: Option<usize>,
    pub rope_parameters: Option<MiniMaxM2RopeParameters>,
    pub rope_scaling: Option<MiniMaxM2RopeParameters>,
    #[serde(alias = "num_experts")]
    pub num_local_experts: usize,
    pub num_experts_per_tok: usize,
    pub scoring_func: Option<String>,
    pub use_qk_norm: Option<bool>,
    pub qk_norm_type: Option<String>,
    pub use_routing_bias: Option<bool>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl Config {
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn effective_rope_theta(&self) -> f64 {
        self.rope_parameters
            .as_ref()
            .and_then(|p| p.rope_theta)
            .or_else(|| self.rope_scaling.as_ref().and_then(|p| p.rope_theta))
            .or(self.rope_theta)
            .unwrap_or(DEFAULT_ROPE_THETA)
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub fn effective_rotary_dim(&self) -> usize {
        let head_dim = self.head_dim();
        if let Some(dim) = self.rotary_dim {
            return dim;
        }
        self.rope_parameters
            .as_ref()
            .and_then(|p| p.partial_rotary_factor)
            .or_else(|| {
                self.rope_scaling
                    .as_ref()
                    .and_then(|p| p.partial_rotary_factor)
            })
            .map(|factor| (head_dim as f64 * factor).round() as usize)
            .unwrap_or(head_dim)
    }

    #[allow(clippy::cast_possible_truncation)]
    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        let head_dim = self.head_dim();
        let rotary_dim = self.effective_rotary_dim();
        if rotary_dim == 0 || rotary_dim > head_dim || !rotary_dim.is_multiple_of(2) {
            inference_tensor::bail!(
                "MiniMax-M2 rotary_dim ({rotary_dim}) must be positive, even, and <= head_dim ({head_dim})"
            );
        }
        let theta = self.effective_rope_theta() as f32;
        let rope = if rotary_dim < head_dim {
            RopeKind::Partial {
                theta,
                rotary_dim,
                is_gpt_neox: None,
            }
        } else {
            RopeKind::Default { theta }
        };
        let qk_norm = if self.use_qk_norm.unwrap_or(true) {
            match self.qk_norm_type.as_deref() {
                Some("per_head") => Some(QkNorm::BEFORE_ROPE),
                _ => Some(QkNorm::FullWidth {
                    q: "q_norm",
                    k: "k_norm",
                }),
            }
        } else {
            None
        };
        let scoring = self.scoring_func.as_deref().unwrap_or("sigmoid");
        let biased = self.use_routing_bias.unwrap_or(true);
        let routing = match (scoring, biased) {
            ("sigmoid", true) => MoeRouting::SigmoidBiasedTopK {
                k: self.num_experts_per_tok,
                renormalize: true,
                scale: 1.0,
                groups: None,
                bias: SelectionBias::InFeedForward,
            },
            ("softmax", false) => MoeRouting::TopK {
                k: self.num_experts_per_tok,
                renormalize: true,
            },
            _ => inference_tensor::bail!(
                "MiniMax-M2 unsupported routing combination: scoring_func={scoring}, use_routing_bias={biased}"
            ),
        };
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads,
            head_dim,
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope,
            max_position_embeddings: self.max_position_embeddings,
            qk_norm,
            layer_windows: vec![None; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            moe: Some(MoeSpec {
                num_experts: self.num_local_experts,
                intermediate_size: self.intermediate_size,
                routing,
                quantized_router: false,
                expert_names: ExpertProjNames::MIXTRAL,
                name: BLOCK_SPARSE_MOE,
                dense_layers: Vec::new(),
                cuda_decode_graphs: true,
                shared_expert: None,
            }),
            ..Default::default()
        })
    }
}

pub type Model = crate::decoder::CausalLm;
