//! Snowflake Arctic (`ArcticForCausalLM`): Llama attention with a dense residual MLP in parallel with a 128-expert MoE.

use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{
        BLOCK_SPARSE_MOE, DecoderSpec, MoeRouting, MoeSpec, ResidualMlpSpec, RopeKind, RouterScore,
        RouterSpec, ScoredRouting,
    },
    layers::Activation,
    moe::ExpertProjNames,
    serde_default_fn,
};

serde_default_fn!(Activation, default_activation, Activation::Silu);
serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(f32, default_rope_theta, 10_000.);
serde_default_fn!(usize, default_positions, 4096);
serde_default_fn!(usize, default_moe_freq, 1);
serde_default_fn!(bool, default_true, true);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct ArcticConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: Option<usize>,
    pub num_local_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default = "default_moe_freq")]
    pub moe_layer_frequency: usize,
    #[serde(default = "default_true")]
    pub parallel_attn_mlp_res: bool,
    #[serde(default = "default_activation")]
    pub hidden_act: Activation,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_positions")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl ArcticConfig {
    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        let freq = self.moe_layer_frequency.max(1);
        let dense_layers = (0..self.num_hidden_layers)
            .filter(|layer| (layer + 1) % freq != 0)
            .collect();
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads.unwrap_or(self.num_attention_heads),
            head_dim: self.hidden_size / self.num_attention_heads,
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope: RopeKind::Default {
                theta: self.rope_theta,
            },
            max_position_embeddings: self.max_position_embeddings,
            parallel_residual: self.parallel_attn_mlp_res,
            residual_mlp: self.parallel_attn_mlp_res.then_some(ResidualMlpSpec {
                name: "residual_mlp",
                norm: "residual_layernorm",
                intermediate_size: self.hidden_size,
                projections: ExpertProjNames::MIXTRAL,
            }),
            router: RouterSpec::default(),
            moe: Some(MoeSpec {
                num_experts: self.num_local_experts,
                intermediate_size: self.intermediate_size,
                routing: MoeRouting::Scored(ScoredRouting {
                    k: self.num_experts_per_tok,
                    score: RouterScore::Softmax,
                    renormalize: true,
                    scale: 1.,
                    softcap: None,
                    bias: None,
                }),
                quantized_router: false,
                expert_names: ExpertProjNames::MIXTRAL,
                name: BLOCK_SPARSE_MOE,
                dense_layers,
                cuda_decode_graphs: true,
                shared_expert: None,
            }),
            layer_windows: vec![None; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        })
    }
}
