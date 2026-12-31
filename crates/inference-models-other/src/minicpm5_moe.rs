//! MiniCPM5 MoE (`MiniCPM5MoEForCausalLM`): Llama's decoder with a sigmoid gate on what the attention gives and, past its
//! first layers, experts under DeepSeek V3's router beside a shared one.

use inference_quant::{QuantizedConfig, ShardedVarBuilder, StoredPart};
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{
        DecoderSpec, GateAct, MoeRouting, MoeSpec, OutputGate, RopeParameters, RopeShape,
        SelectionBias, SharedExpertSpec,
    },
    layers::Activation,
    moe::ExpertProjNames,
    serde_default_fn,
};

const QUERY: &str = "q_proj";
const GATE: &str = "gate_proj";
const FIRST_QUERY: &str = "model.layers.0.self_attn.q_proj.weight";

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f32, default_rope_theta, 10_000.0);
serde_default_fn!(bool, default_norm_topk_prob, true);
serde_default_fn!(Activation, default_hidden_act, Activation::Silu);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct MiniCpm5MoeConfig {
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
    #[serde(alias = "rope_scaling")]
    pub rope_parameters: Option<RopeParameters>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub use_gated_attention: bool,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub n_shared_experts: usize,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(default = "default_norm_topk_prob")]
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
    pub quantization_config: Option<QuantizedConfig>,
}

impl MiniCpm5MoeConfig {
    fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// The published checkpoint keeps each head's gate in `q_proj`, after its query.
    pub fn weights(&self, vb: ShardedVarBuilder) -> ShardedVarBuilder {
        let heads = self.num_attention_heads;
        let fused = 2 * heads * self.head_dim();
        if vb.tensor_shape(FIRST_QUERY) != Some(&[fused, self.hidden_size]) {
            return vb;
        }
        let part = |module, index| StoredPart {
            module,
            within: QUERY,
            index,
            of: 2,
            runs: heads,
        };
        vb.with_stored_parts(&[part(QUERY, 0), part(GATE, 1)])
    }

    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        if !self.use_gated_attention {
            inference_tensor::bail!("MiniCPM5 MoE without `use_gated_attention` is not supported");
        }
        let (layers, head_dim) = (self.num_hidden_layers, self.head_dim());
        let rope = RopeParameters::kind(
            self.rope_parameters.as_ref(),
            RopeShape {
                theta: self.rope_theta,
                head_dim,
                max_position_embeddings: self.max_position_embeddings,
            },
        )?;
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads.unwrap_or(self.num_attention_heads),
            head_dim,
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope,
            max_position_embeddings: self.max_position_embeddings,
            layer_windows: vec![None; layers],
            tie_word_embeddings: self.tie_word_embeddings,
            output_gate: Some(OutputGate {
                proj: GATE,
                act: GateAct::Sigmoid,
                per_head: false,
                bias: None,
            }),
            quantization_config: self.quantization_config.clone(),
            moe: Some(MoeSpec {
                num_experts: self.n_routed_experts,
                intermediate_size: self.moe_intermediate_size,
                routing: MoeRouting::SigmoidBiasedTopK {
                    k: self.num_experts_per_tok,
                    renormalize: self.norm_topk_prob && self.num_experts_per_tok > 1,
                    scale: self.routed_scaling_factor,
                    groups: None,
                    bias: SelectionBias::InRouter,
                },
                quantized_router: false,
                expert_names: ExpertProjNames::DEFAULT,
                name: "mlp",
                dense_layers: (0..self.first_k_dense_replace.min(layers)).collect(),
                cuda_decode_graphs: true,
                shared_expert: (self.n_shared_experts > 0).then_some(SharedExpertSpec {
                    intermediate_size: self.moe_intermediate_size * self.n_shared_experts,
                    name: "shared_experts",
                    gated: false,
                    averaged: false,
                }),
            }),
            ..Default::default()
        })
    }
}
