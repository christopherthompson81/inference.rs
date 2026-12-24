//! Ling and Ring 1 and 2.0 (`BailingMoeForCausalLM`, `BailingMoeV2ForCausalLM`) and Sarvam-30B, which has Ling 2.0's
//! layers over all of its experts.

use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{
        DecoderSpec, HeadWeights, ModuleNames, MoeRouting, MoeSpec, QkNorm, RopeKind,
        SelectionBias, SharedExpertSpec,
    },
    layers::Activation,
    moe::ExpertProjNames,
    ops::ExpertGroups,
    serde_default_fn,
};

const SIGMOID: &str = "sigmoid";
const MLP: &str = "mlp";

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f32, default_rope_theta, 10_000.0);
serde_default_fn!(f32, default_routed_scaling, 1.0);
serde_default_fn!(usize, default_groups, 1);
serde_default_fn!(bool, default_norm_topk_prob, true);
serde_default_fn!(Activation, default_hidden_act, Activation::Silu);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct BailingMoeConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: Option<usize>,
    pub head_dim: Option<usize>,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    pub rope_scaling: Option<serde_json::Value>,
    /// The rotated features of a head: Ling-1T has them as `rotary_dim`, its siblings as a share.
    pub rotary_dim: Option<usize>,
    pub partial_rotary_factor: Option<f64>,
    #[serde(default)]
    pub use_qk_norm: bool,
    #[serde(default)]
    pub use_qkv_bias: bool,
    #[serde(default)]
    pub use_bias: bool,
    #[serde(default)]
    pub norm_head: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub num_shared_experts: usize,
    pub moe_intermediate_size: usize,
    pub moe_shared_expert_intermediate_size: Option<usize>,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(default = "default_norm_topk_prob")]
    pub norm_topk_prob: bool,
    /// Softmax when unset, as in the first Ling.
    pub score_function: Option<String>,
    #[serde(default = "default_routed_scaling")]
    pub routed_scaling_factor: f32,
    #[serde(default = "default_groups")]
    pub n_group: usize,
    #[serde(default = "default_groups")]
    pub topk_group: usize,
    pub quantization_config: Option<QuantizedConfig>,
}

impl BailingMoeConfig {
    fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )]
    fn rotary_dim(&self) -> usize {
        let head = self.head_dim();
        self.rotary_dim
            .unwrap_or_else(|| (head as f64 * self.partial_rotary_factor.unwrap_or(1.0)) as usize)
    }

    fn routing(&self) -> Result<MoeRouting> {
        let k = self.num_experts_per_tok;
        let renormalize = self.norm_topk_prob && k > 1;
        match self.score_function.as_deref() {
            None => Ok(MoeRouting::TopK { k, renormalize }),
            Some(SIGMOID) => Ok(MoeRouting::SigmoidBiasedTopK {
                k,
                renormalize,
                scale: self.routed_scaling_factor,
                groups: (self.n_group > 1).then_some(ExpertGroups {
                    count: self.n_group,
                    kept: self.topk_group,
                }),
                bias: SelectionBias::At("gate.expert_bias"),
            }),
            Some(other) => inference_tensor::bail!("unsupported Ling score_function `{other}`"),
        }
    }

    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        if self.rope_scaling.as_ref().is_some_and(|s| !s.is_null()) {
            inference_tensor::bail!("Ling with a rope_scaling is not supported");
        }
        let (theta, rotary_dim) = (self.rope_theta, self.rotary_dim());
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads.unwrap_or(self.num_attention_heads),
            head_dim: self.head_dim(),
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope: if rotary_dim == self.head_dim() {
                RopeKind::Default { theta }
            } else {
                RopeKind::Partial {
                    theta,
                    rotary_dim,
                    is_gpt_neox: None,
                }
            },
            max_position_embeddings: self.max_position_embeddings,
            qkv_bias: self.use_qkv_bias,
            o_bias: self.use_bias,
            o_proj_name: Some("dense"),
            fused_qkv: true,
            qk_norm: self.use_qk_norm.then_some(QkNorm::BeforeRope {
                q: "query_layernorm",
                k: "key_layernorm",
            }),
            module_names: ModuleNames {
                embed_tokens: "word_embeddings",
                self_attn: "attention",
                qkv_proj: "query_key_value",
                ..ModuleNames::HF
            },
            layer_windows: vec![None; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            head_weights: if self.norm_head {
                HeadWeights::UnitColumns
            } else {
                HeadWeights::Stored
            },
            quantization_config: self.quantization_config.clone(),
            moe: Some(MoeSpec {
                num_experts: self.num_experts,
                intermediate_size: self.moe_intermediate_size,
                routing: self.routing()?,
                quantized_router: false,
                expert_names: ExpertProjNames::DEFAULT,
                name: MLP,
                dense_layers: (0..self.first_k_dense_replace).collect(),
                cuda_decode_graphs: true,
                shared_expert: (self.num_shared_experts > 0).then_some(SharedExpertSpec {
                    intermediate_size: self
                        .moe_shared_expert_intermediate_size
                        .unwrap_or(self.moe_intermediate_size)
                        * self.num_shared_experts,
                    name: "shared_experts",
                    gated: false,
                    averaged: false,
                }),
            }),
            ..Default::default()
        })
    }
}
