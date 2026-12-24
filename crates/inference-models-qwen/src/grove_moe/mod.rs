//! GroveMoE: Qwen3-MoE with a small expert beside each pair of its experts.

use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{
        DecoderSpec, GroupExpertsSpec, MLP, MoeRouting, MoeSpec, QkNorm, RopeParameters, RopeShape,
    },
    layers::Activation,
    moe::ExpertProjNames,
    serde_default_fn,
};

// fixed in the published modeling code, and named only by GGUF metadata
serde_default_fn!(usize, default_chunk_size, 128);
serde_default_fn!(usize, default_group, 2);
serde_default_fn!(f64, default_group_scale, 0.05);

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f32, default_rope_theta, 10_000.);
serde_default_fn!(usize, default_step, 1);
serde_default_fn!(Activation, default_act, Activation::Silu);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct GroveMoeConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: Option<usize>,
    #[serde(default = "default_act")]
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    pub rope_scaling: Option<RopeParameters>,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub use_sliding_window: bool,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub mlp_only_layers: Vec<usize>,
    #[serde(default = "default_step")]
    pub decoder_sparse_step: usize,
    #[serde(default = "default_chunk_size")]
    pub chunk_expert_intermediate_size: usize,
    #[serde(default = "default_group")]
    pub experts_per_group: usize,
    #[serde(default = "default_group_scale")]
    pub expert_group_scale: f64,
    pub quantization_config: Option<QuantizedConfig>,
}

impl GroveMoeConfig {
    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        if self.use_sliding_window {
            inference_tensor::bail!("GroveMoE with sliding attention is not supported");
        }
        let head_dim = self
            .head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads);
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
                self.rope_scaling.as_ref(),
                RopeShape {
                    theta: self.rope_theta,
                    head_dim,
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
                num_experts: self.num_experts,
                intermediate_size: self.moe_intermediate_size,
                // renormalized whatever `norm_topk_prob` says
                routing: MoeRouting::TopK {
                    k: self.num_experts_per_tok,
                    renormalize: true,
                },
                quantized_router: false,
                expert_names: ExpertProjNames::DEFAULT,
                name: MLP,
                dense_layers: (0..self.num_hidden_layers)
                    .filter(|layer| {
                        self.mlp_only_layers.contains(layer)
                            || !(layer + 1).is_multiple_of(self.decoder_sparse_step)
                    })
                    .collect(),
                cuda_decode_graphs: true,
                shared_expert: None,
            }),
            group_experts: Some(GroupExpertsSpec {
                name: "chunk_experts",
                group: self.experts_per_group,
                intermediate_size: self.chunk_expert_intermediate_size,
                scale: self.expert_group_scale,
            }),
            ..Default::default()
        })
    }
}
