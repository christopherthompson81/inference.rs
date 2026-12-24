//! Tencent Hy3 (`HYV3ForCausalLM`): a pre-norm decoder with q/k norms and DeepSeek V3's MoE (sigmoid routing with a
//! selection bias, a shared expert, dense leading layers) under names of its own, with MTP layers after the stack.

use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{
        DecoderSpec, MoeRouting, MoeSpec, MtpSpec, QkNorm, RopeParameters, RopeShape, RouterSpec,
        SelectionBias, SharedExpertSpec,
    },
    layers::Activation,
    moe::ExpertProjNames,
    serde_default_fn,
};

// transformers' defaults
serde_default_fn!(f32, default_rope_theta, 11_158_840.0);
serde_default_fn!(f32, default_router_scaling_factor, 1.0);
serde_default_fn!(usize, default_num_shared_experts, 1);
serde_default_fn!(bool, default_route_norm, true);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: Option<usize>,
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_parameters: Option<RopeParameters>,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    #[serde(default = "default_num_shared_experts")]
    pub num_shared_experts: usize,
    #[serde(default = "default_router_scaling_factor")]
    pub router_scaling_factor: f32,
    /// The chosen experts' weights sum to one before the scale.
    #[serde(default = "default_route_norm")]
    pub route_norm: bool,
    #[serde(default)]
    pub num_nextn_predict_layers: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
    /// Injected by the loader when `--mtp` asks for the checkpoint's MTP layers.
    #[serde(default, rename = "_inference_mtp")]
    pub mtp: bool,
}

impl Config {
    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        let head_dim = self
            .head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads);
        if self.mtp && self.num_nextn_predict_layers == 0 {
            inference_tensor::bail!(
                "`--mtp` asked for Hy3's MTP layers, which this config has none of"
            );
        }
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads,
            head_dim,
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope: RopeParameters::kind(
                self.rope_parameters.as_ref(),
                RopeShape {
                    theta: self.rope_theta,
                    head_dim,
                    max_position_embeddings: self.max_position_embeddings,
                },
            )?,
            max_position_embeddings: self.max_position_embeddings,
            qk_norm: Some(QkNorm::BEFORE_ROPE),
            layer_windows: vec![None; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            router: RouterSpec {
                name: "router.gate",
                ..Default::default()
            },
            moe: Some(MoeSpec {
                num_experts: self.num_experts,
                intermediate_size: self.moe_intermediate_size,
                routing: MoeRouting::SigmoidBiasedTopK {
                    k: self.num_experts_per_tok,
                    renormalize: self.route_norm,
                    scale: self.router_scaling_factor,
                    groups: None,
                    bias: SelectionBias::At("expert_bias"),
                },
                quantized_router: false,
                expert_names: ExpertProjNames::DEFAULT,
                name: "mlp",
                dense_layers: (0..self.first_k_dense_replace).collect(),
                cuda_decode_graphs: true,
                shared_expert: (self.num_shared_experts > 0).then_some(SharedExpertSpec {
                    intermediate_size: self.moe_intermediate_size * self.num_shared_experts,
                    name: "shared_mlp",
                    gated: false,
                    averaged: false,
                }),
            }),
            mtp: self.mtp.then_some(MtpSpec {
                final_norm: Some("final_layernorm"),
                mask_first_position: true,
                heads: self.num_nextn_predict_layers,
                ..MtpSpec::DEEPSEEK
            }),
            ..Default::default()
        })
    }
}

pub type Model = crate::decoder::CausalLm;
