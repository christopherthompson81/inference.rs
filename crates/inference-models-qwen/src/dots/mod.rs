//! rednote dots.llm1 (`Dots1ForCausalLM`): Qwen3's attention (q/k norms) in layers whose feed-forward is DeepSeek V3's MoE
//! (sigmoid routing with a selection bias, a shared expert, dense leading layers).

pub mod ocr;

use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{
        DecoderSpec, MoeRouting, MoeSpec, QkNorm, RopeParameters, RopeShape, SelectionBias,
        SharedExpertSpec,
    },
    layers::Activation,
    moe::ExpertProjNames,
    serde_default_fn,
};

const MLP: &str = "mlp";
const SHARED_EXPERTS: &str = "shared_experts";

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f32, default_routed_scaling, 1.0);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct Dots1Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: Option<usize>,
    pub head_dim: Option<usize>,
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    pub rope_theta: f32,
    pub rope_scaling: Option<RopeParameters>,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub n_shared_experts: usize,
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(default = "default_routed_scaling")]
    pub routed_scaling_factor: f32,
    #[serde(default)]
    pub norm_topk_prob: bool,
    #[serde(default)]
    pub n_group: Option<usize>,
    pub quantization_config: Option<QuantizedConfig>,
}

impl Dots1Config {
    pub fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        if self.n_group.is_some_and(|groups| groups > 1) {
            inference_tensor::bail!(
                "dots.llm1 with grouped expert routing (`n_group` > 1) is not supported"
            );
        }
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_kv_heads(),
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
            qk_norm: Some(QkNorm::BEFORE_ROPE),
            layer_windows: vec![None; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            moe: Some(MoeSpec {
                num_experts: self.n_routed_experts,
                intermediate_size: self.moe_intermediate_size,
                routing: MoeRouting::SigmoidBiasedTopK {
                    k: self.num_experts_per_tok,
                    renormalize: self.norm_topk_prob,
                    scale: self.routed_scaling_factor,
                    groups: None,
                    bias: SelectionBias::InRouter,
                },
                quantized_router: false,
                expert_names: ExpertProjNames::DEFAULT,
                name: MLP,
                dense_layers: (0..self.first_k_dense_replace).collect(),
                cuda_decode_graphs: true,
                shared_expert: (self.n_shared_experts > 0).then_some(SharedExpertSpec {
                    intermediate_size: self.moe_intermediate_size * self.n_shared_experts,
                    name: SHARED_EXPERTS,
                    gated: false,
                    averaged: false,
                }),
            }),
            ..Default::default()
        })
    }
}

pub type Dots1Model = crate::decoder::CausalLm;
