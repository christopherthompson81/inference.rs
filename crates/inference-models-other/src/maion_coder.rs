//! MAI-Code (llama.cpp's `maion-coder`; published as a GGUF alone): sliding layers beside NoPE global ones, every norm of
//! a sandwich, and in every `moe_layer_step`th layer experts in a latent space, routed on the full hidden state.

use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{
        DecoderSpec, FULL_ATTENTION, LatentExpertsSpec, MLP, MoeRouting, MoeSpec, NormNames,
        QkNorm, RopeKind, RouterScore, ScoredRouting, windows_by_type,
    },
    layers::Activation,
    moe::ExpertProjNames,
};

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct MaionCoderConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f32,
    pub layer_types: Vec<String>,
    pub sliding_window: Option<usize>,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub moe_latent_size: usize,
    pub moe_layer_step: usize,
    pub quantization_config: Option<QuantizedConfig>,
}

impl MaionCoderConfig {
    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        if self.moe_layer_step == 0 {
            inference_tensor::bail!("`moe_layer_step` has to be positive");
        }
        let layers = 0..self.num_hidden_layers;
        let is_moe = |layer: &usize| (layer + 1).is_multiple_of(self.moe_layer_step);
        let layer_windows = windows_by_type(
            &self.layer_types,
            self.num_hidden_layers,
            self.sliding_window,
        )?;
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            hidden_act: Activation::Silu,
            rms_norm_eps: self.rms_norm_eps,
            rope: RopeKind::Default {
                theta: self.rope_theta,
            },
            max_position_embeddings: self.max_position_embeddings,
            qk_norm: Some(QkNorm::BEFORE_ROPE),
            no_rope_layers: layers
                .clone()
                .filter(|&layer| self.layer_types[layer] == FULL_ATTENTION)
                .collect(),
            layer_windows,
            norm_names: NormNames::SANDWICH,
            quantization_config: self.quantization_config.clone(),
            latent_experts: Some(LatentExpertsSpec {
                width: self.moe_latent_size,
                down: "latent_down_proj",
                up: "latent_up_proj",
                norms: None,
            }),
            moe: Some(MoeSpec {
                num_experts: self.num_experts,
                intermediate_size: self.moe_intermediate_size,
                routing: MoeRouting::Scored(ScoredRouting {
                    k: self.num_experts_per_tok,
                    score: RouterScore::Softmax,
                    renormalize: true,
                    scale: 1.,
                    softcap: None,
                    bias: None,
                }),
                quantized_router: false,
                expert_names: ExpertProjNames::DEFAULT,
                name: MLP,
                dense_layers: layers.filter(|layer| !is_moe(layer)).collect(),
                cuda_decode_graphs: true,
                shared_expert: None,
            }),
            ..Default::default()
        })
    }
}
