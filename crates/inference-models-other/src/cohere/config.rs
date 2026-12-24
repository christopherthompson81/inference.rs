use inference_nn::decoder::{RopeParameters, RopeShape};
use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{
        DecoderSpec, MLP, MoeRouting, MoeSpec, NormKind, NormNames, QkNorm, SharedExpertSpec,
    },
    layers::Activation,
    moe::ExpertProjNames,
    serde_default_fn,
};

const SLIDING_ATTENTION: &str = "sliding_attention";
const DENSE: &str = "dense";
const SHARED_EXPERTS: &str = "shared_experts";
const MOE_HEAD_DIM: usize = 128;
// attention and the feed-forward read one norm
const NORMS: NormNames = NormNames {
    input: Some("input_layernorm"),
    pre_ffn: None,
    post_attn: None,
    post_ffn: None,
    last: "norm",
};

// transformers' defaults
serde_default_fn!(f64, default_layer_norm_eps, 1e-5);
serde_default_fn!(f64, default_logit_scale, 0.0625);
serde_default_fn!(bool, default_true, true);
serde_default_fn!(usize, default_max_pos, 8192);
serde_default_fn!(usize, default_pattern, 4);
serde_default_fn!(usize, default_prefix_pattern, 1);
serde_default_fn!(Activation, default_act, Activation::Silu);
serde_default_fn!(ExpertSelection, default_selection, ExpertSelection::Softmax);
serde_default_fn!(SharedExperts, default_shared, SharedExperts::Average);
serde_default_fn!(Option<usize>, default_window, Some(4096));

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, inference_json::FromJson)]
#[serde(rename_all = "lowercase")]
pub enum ExpertSelection {
    Softmax,
    Sigmoid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, inference_json::FromJson)]
#[serde(rename_all = "lowercase")]
pub enum SharedExperts {
    Average,
    Sum,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Generation {
    /// Command R and R+: every layer rotates and sees everything.
    One,
    /// Command R7B, Command A and the MoE models: sliding layers rotate, global ones have no positions.
    Two,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct CohereConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    /// An expert's size where there are experts.
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: Option<usize>,
    pub head_dim: Option<usize>,
    #[serde(default = "default_act")]
    pub hidden_act: Activation,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    /// The context of the first Command R and R+, whose `max_position_embeddings` is short of it.
    pub model_max_length: Option<usize>,
    #[serde(default = "default_layer_norm_eps")]
    pub layer_norm_eps: f64,
    /// Set where the norms are RMS ones (North Mini Code).
    pub rms_norm_eps: Option<f64>,
    pub rope_theta: Option<f32>,
    pub rope_scaling: Option<RopeParameters>,
    pub rope_parameters: Option<RopeParameters>,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub use_qk_norm: bool,
    #[serde(default = "default_logit_scale")]
    pub logit_scale: f64,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_window")]
    pub sliding_window: Option<usize>,
    #[serde(default = "default_pattern", alias = "_sliding_window_pattern")]
    pub sliding_window_pattern: usize,
    pub layer_types: Option<Vec<String>>,
    #[serde(default)]
    pub num_experts: usize,
    #[serde(default)]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub num_shared_experts: usize,
    #[serde(default = "default_selection")]
    pub expert_selection_fn: ExpertSelection,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_shared")]
    pub shared_expert_combination_strategy: SharedExperts,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    /// `dense` or `sparse` per layer, over `first_k_dense_replace`.
    pub mlp_layer_types: Option<Vec<String>>,
    pub prefix_dense_intermediate_size: Option<usize>,
    #[serde(default = "default_prefix_pattern")]
    pub prefix_dense_sliding_window_pattern: usize,
    pub quantization_config: Option<QuantizedConfig>,
}

impl CohereConfig {
    pub fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim.unwrap_or(match self.num_experts {
            0 => self.hidden_size / self.num_attention_heads,
            _ => MOE_HEAD_DIM,
        })
    }

    pub fn max_seq_len(&self) -> usize {
        self.model_max_length
            .unwrap_or(self.max_position_embeddings)
    }

    pub fn dense_intermediate_size(&self) -> usize {
        self.prefix_dense_intermediate_size
            .unwrap_or(self.intermediate_size)
    }

    pub fn shared_intermediate_size(&self) -> usize {
        self.num_shared_experts * self.intermediate_size
    }

    pub fn is_dense(&self, layer: usize) -> bool {
        match &self.mlp_layer_types {
            _ if self.num_experts == 0 => true,
            Some(types) => types.get(layer).is_some_and(|kind| kind == DENSE),
            None => layer < self.first_k_dense_replace,
        }
    }

    fn slides(&self, layer: usize) -> bool {
        if let Some(types) = &self.layer_types {
            return types
                .get(layer)
                .is_some_and(|kind| kind == SLIDING_ATTENTION);
        }
        // the dense layers in front have a cycle of their own
        let (at, pattern) = match layer.checked_sub(self.first_k_dense_replace) {
            Some(at) => (at, self.sliding_window_pattern),
            None => (layer, self.prefix_dense_sliding_window_pattern),
        };
        !(at + 1).is_multiple_of(pattern)
    }

    pub fn layer_windows(&self, generation: Generation) -> Vec<Option<usize>> {
        (0..self.num_hidden_layers)
            .map(|layer| {
                self.sliding_window
                    .filter(|_| generation == Generation::Two && self.slides(layer))
            })
            .collect()
    }

    fn no_rope_layers(&self, generation: Generation) -> Vec<usize> {
        if generation == Generation::One {
            return Vec::new();
        }
        let rotated_prefix = self.num_experts > 0 && self.prefix_dense_sliding_window_pattern == 1;
        self.layer_windows(generation)
            .into_iter()
            .enumerate()
            .filter(|&(layer, window)| {
                window.is_none() && !(rotated_prefix && self.is_dense(layer))
            })
            .map(|(layer, _)| layer)
            .collect()
    }

    fn moe(&self) -> Option<MoeSpec> {
        let k = self.num_experts_per_tok;
        (self.num_experts > 0).then(|| MoeSpec {
            num_experts: self.num_experts,
            intermediate_size: self.intermediate_size,
            routing: match self.expert_selection_fn {
                // a softmax over the chosen logits alone
                ExpertSelection::Softmax => MoeRouting::TopK {
                    k,
                    renormalize: true,
                },
                ExpertSelection::Sigmoid => MoeRouting::SigmoidTopK {
                    k,
                    renormalize: self.norm_topk_prob,
                },
            },
            quantized_router: false,
            expert_names: ExpertProjNames::DEFAULT,
            name: MLP,
            dense_layers: (0..self.num_hidden_layers)
                .filter(|&layer| self.is_dense(layer))
                .collect(),
            cuda_decode_graphs: true,
            shared_expert: (self.num_shared_experts > 0).then(|| SharedExpertSpec {
                intermediate_size: self.shared_intermediate_size(),
                name: SHARED_EXPERTS,
                gated: false,
                averaged: self.shared_expert_combination_strategy == SharedExperts::Average,
            }),
        })
    }

    pub fn decoder_spec(&self, generation: Generation) -> Result<DecoderSpec> {
        let (norm, eps) = match self.rms_norm_eps {
            Some(eps) => (NormKind::Rms, eps),
            None => (NormKind::LayerNoBias, self.layer_norm_eps),
        };
        let default_theta = match generation {
            Generation::One => 500_000.,
            Generation::Two => 10_000.,
        };
        let scaling = self.rope_parameters.as_ref().or(self.rope_scaling.as_ref());
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.dense_intermediate_size(),
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_kv_heads(),
            head_dim: self.head_dim(),
            hidden_act: self.hidden_act,
            rms_norm_eps: eps,
            norm,
            norm_names: NORMS,
            rope: RopeParameters::kind(
                scaling,
                RopeShape {
                    theta: self.rope_theta.unwrap_or(default_theta),
                    head_dim: self.head_dim(),
                    max_position_embeddings: self.max_seq_len(),
                },
            )?,
            max_position_embeddings: self.max_seq_len(),
            qkv_bias: self.attention_bias,
            o_bias: self.attention_bias,
            qk_norm: self.use_qk_norm.then_some(QkNorm::BEFORE_ROPE),
            qk_norm_kind: Some(NormKind::LayerPerHeadNoBias),
            no_rope_layers: self.no_rope_layers(generation),
            layer_windows: self.layer_windows(generation),
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            logit_scale: Some(self.logit_scale),
            moe: self.moe(),
            ..Default::default()
        })
    }
}
