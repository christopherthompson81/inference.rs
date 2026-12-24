//! Maple (`MapleForCausalLM`, deepgrove): a ternary-weight MoE with q/k norm, sliding-window layers whose RoPE turns half
//! of each head, full-attention layers with no RoPE, and experts whose SwiGLU halves are clamped.

use inference_quant::QuantizedConfig;
use serde::Serialize;

use crate::{
    decoder::{DecoderSpec, MLP, ModuleNames, MoeRouting, MoeSpec, QkNorm, RopeKind},
    layers::Activation,
    moe::ExpertProjNames,
    serde_default_fn,
};

const SLIDING_ATTENTION: &str = "sliding_attention";

// modeling_maple.py hardcodes the clamp; llama.cpp's converter writes it as `swiglu_clamp_exp`
serde_default_fn!(f64, default_swiglu_limit, 7.0);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct MapleConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f32,
    pub partial_rotary_factor: f64,
    pub sliding_window: usize,
    pub layer_types: Vec<String>,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default = "default_swiglu_limit")]
    pub swiglu_limit: f64,
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl MapleConfig {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn rotary_dim(&self) -> usize {
        (self.head_dim as f64 * self.partial_rotary_factor) as usize
    }

    pub fn decoder_spec(&self) -> inference_tensor::Result<DecoderSpec> {
        if self.layer_types.len() != self.num_hidden_layers {
            inference_tensor::bail!(
                "Maple's `layer_types` has {} entries for {} layers",
                self.layer_types.len(),
                self.num_hidden_layers
            );
        }
        let layer_windows: Vec<_> = self
            .layer_types
            .iter()
            .map(|kind| (kind == SLIDING_ATTENTION).then_some(self.sliding_window))
            .collect();
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.moe_intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            hidden_act: Activation::silu_of_clamped(self.swiglu_limit),
            rms_norm_eps: self.rms_norm_eps,
            rope: RopeKind::Partial {
                theta: self.rope_theta,
                rotary_dim: self.rotary_dim(),
                is_gpt_neox: None,
            },
            max_position_embeddings: self.max_position_embeddings,
            qk_norm: Some(QkNorm::BEFORE_ROPE),
            no_rope_layers: (0..self.num_hidden_layers)
                .filter(|&layer| layer_windows[layer].is_none())
                .collect(),
            layer_windows,
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            module_names: ModuleNames {
                embed_tokens: "word_embeddings",
                ..ModuleNames::HF
            },
            moe: Some(MoeSpec {
                num_experts: self.num_experts,
                intermediate_size: self.moe_intermediate_size,
                routing: MoeRouting::TopK {
                    k: self.num_experts_per_tok,
                    renormalize: true,
                },
                quantized_router: false,
                expert_names: ExpertProjNames::DEFAULT,
                name: MLP,
                dense_layers: Vec::new(),
                cuda_decode_graphs: true,
                shared_expert: None,
            }),
            ..Default::default()
        })
    }
}

pub type MapleModel = crate::decoder::CausalLm;
