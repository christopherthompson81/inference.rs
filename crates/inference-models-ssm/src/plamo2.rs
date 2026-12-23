//! PLaMo 2 (`Plamo2ForCausalLM`): Mamba and sliding-window attention layers in turn, each mixer and MLP between RMS
//! norms. Its Mamba selects B, C and dt after the conv as Mamba 1 does and scans per head as Mamba-2. Runs as
//! Granite's hybrid model.

#![allow(clippy::cast_precision_loss)]

use inference_quant::{QuantizedConfig, ShardedVarBuilder, StoredLayout};
use serde::Serialize;

use crate::granite::{
    BlockNames, DtBcNorm, FfnKind, FfnNames, GraniteLayerType, HybridBlock, HybridLayout,
    Mamba1Spec,
};
use crate::serde_default_fn;

const EMBEDDINGS: &str = "embed_tokens";
const FINAL_NORM: &str = "norm";
const MIN_DT_RANK: usize = 64;
const DT_RANK_DIVISOR: usize = 16;
const QK_NORM_EPS: f64 = 1e-6;
// the config allows 10M positions, whose RoPE tables alone would take gigabytes
const MAX_POSITIONS: usize = 131_072;
// what each norm adds to its stored weight: 1, 1/5, 1 and 1/5^1.5 around the mixer and the MLP
const NORM_OFFSETS: &[(&str, StoredLayout)] = &[
    ("pre_mixer_norm", StoredLayout::Offset(1.0)),
    ("post_mixer_norm", StoredLayout::Offset(0.2)),
    ("pre_mlp_norm", StoredLayout::Offset(1.0)),
    (
        "post_mlp_norm",
        StoredLayout::Offset(0.089_442_719_099_991_59),
    ),
    (FINAL_NORM, StoredLayout::Offset(1.0)),
];

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f32, default_rope_theta, 10_000.0);
serde_default_fn!(usize, default_head_dim, 128);
serde_default_fn!(usize, default_kv_heads, 4);
serde_default_fn!(usize, default_window, 2048);
serde_default_fn!(usize, default_d_state, 64);
serde_default_fn!(usize, default_d_conv, 4);
serde_default_fn!(usize, default_mamba_heads, 64);
serde_default_fn!(usize, default_mamba_step, 2);
serde_default_fn!(usize, default_max_position_embeddings, 10 * 1024 * 1024);
serde_default_fn!(bool, default_true, true);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_kv_heads")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub hidden_size_per_head: usize,
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_window")]
    pub attention_window_size: usize,
    #[serde(default)]
    pub full_attention_idx: Option<Vec<usize>>,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_local_theta: f32,
    #[serde(default = "default_d_state")]
    pub mamba_d_state: usize,
    #[serde(default = "default_d_conv")]
    pub mamba_d_conv: usize,
    #[serde(default = "default_mamba_heads")]
    pub mamba_num_heads: usize,
    #[serde(default = "default_mamba_step")]
    pub mamba_step: usize,
    #[serde(default = "default_true")]
    pub mamba_enabled: bool,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl Config {
    pub fn is_mamba(&self, layer: usize) -> bool {
        if !self.mamba_enabled {
            return false;
        }
        let attention = self.mamba_step / 2;
        if self.num_hidden_layers <= attention {
            return layer + 1 != self.num_hidden_layers;
        }
        layer % self.mamba_step != attention
    }

    fn is_full_attention(&self, layer: usize) -> bool {
        self.full_attention_idx
            .as_ref()
            .is_some_and(|layers| layers.contains(&layer))
    }

    /// The keys a windowed layer attends over: `attention_window_size` before the token's own.
    pub fn window(&self) -> usize {
        self.attention_window_size + 1
    }

    pub fn max_positions(&self) -> usize {
        self.max_position_embeddings.min(MAX_POSITIONS)
    }

    pub fn inner_size(&self) -> usize {
        self.mamba_num_heads * self.hidden_size_per_head
    }

    pub fn dt_rank(&self) -> usize {
        (self.hidden_size / DT_RANK_DIVISOR).max(MIN_DT_RANK)
    }

    fn mixer(&self, layer: usize) -> GraniteLayerType {
        if self.is_mamba(layer) {
            GraniteLayerType::Mamba
        } else if self.is_full_attention(layer) {
            GraniteLayerType::Attention
        } else {
            GraniteLayerType::SlidingAttention
        }
    }

    pub fn layout(&self) -> HybridLayout {
        let blocks = (0..self.num_hidden_layers)
            .map(|i| {
                let layer = format!("layers.layers.{i}");
                HybridBlock {
                    mixer: self.mixer(i),
                    names: BlockNames {
                        norm: format!("{layer}.pre_mixer_norm"),
                        post_norm: Some(format!("{layer}.post_mixer_norm")),
                        mixer: format!("{layer}.mixer"),
                        mamba: None,
                        ffn: Some(FfnNames {
                            norm: format!("{layer}.pre_mlp_norm"),
                            post_norm: Some(format!("{layer}.post_mlp_norm")),
                            module: format!("{layer}.mlp"),
                            kind: FfnKind::FusedSwiGlu,
                            moe: None,
                        }),
                    },
                }
            })
            .collect();
        HybridLayout {
            blocks,
            embeddings: EMBEDDINGS,
            final_norm: FINAL_NORM,
        }
    }

    pub fn weights(&self, vb: ShardedVarBuilder) -> ShardedVarBuilder {
        vb.with_stored_layouts(NORM_OFFSETS)
    }

    pub fn granite(&self) -> crate::granite::Config {
        let layers = 0..self.num_hidden_layers;
        crate::granite::Config {
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            shared_intermediate_size: None,
            vocab_size: self.vocab_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: Some(self.num_key_value_heads),
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            max_position_embeddings: self.max_positions(),
            rope_scaling: None,
            quantization_config: self.quantization_config.clone(),
            tie_word_embeddings: self.tie_word_embeddings,
            layer_types: layers.clone().map(|i| self.mixer(i)).collect(),
            attention_multiplier: 1.0 / (self.hidden_size_per_head as f32).sqrt(),
            embedding_multiplier: 1.0,
            residual_multiplier: 1.0,
            logits_scaling: 1.0,
            mamba_n_heads: Some(self.mamba_num_heads),
            mamba_n_groups: 1,
            mamba_d_state: self.mamba_d_state,
            mamba_d_head: Some(self.hidden_size_per_head),
            mamba_d_conv: self.mamba_d_conv,
            mamba_expand: 0,
            mamba_chunk_size: 0,
            mamba_conv_bias: false,
            mamba_proj_bias: false,
            num_local_experts: 0,
            num_experts_per_tok: 0,
            position_embedding_type: "rope".to_string(),
            sliding_window: Some(self.window()),
            layer_rope_theta: Some(
                layers
                    .map(|i| match self.is_full_attention(i) {
                        true => self.rope_theta,
                        false => self.rope_local_theta,
                    })
                    .collect(),
            ),
            no_rope_layers: None,
            rope_parameters: None,
            head_dim: Some(self.hidden_size_per_head),
            mamba_inner_size: Some(self.inner_size()),
            mamba_norm_group_size: None,
            mamba_dt_limit: None,
            mamba_f32_state: true,
            mamba_gated_norm: false,
            mup: None,
            mamba1: Some(Mamba1Spec {
                dt_rank: self.dt_rank(),
                dt_b_c_norm: Some(DtBcNorm {
                    eps: self.rms_norm_eps,
                    weighted: true,
                }),
                per_head: true,
            }),
            head_qk_norm: Some(QK_NORM_EPS),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attention_layers_follow_the_mamba_step() {
        let config = |layers: usize, step: usize| {
            Config::from_json(&format!(
                r#"{{"vocab_size": 16, "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": {layers},
                    "num_attention_heads": 4, "mamba_step": {step}, "full_attention_idx": [3]}}"#
            ))
            .unwrap()
        };
        let attention = |config: &Config| {
            (0..config.num_hidden_layers)
                .filter(|&i| !config.is_mamba(i))
                .collect::<Vec<_>>()
        };
        assert_eq!(attention(&config(6, 2)), [1, 3, 5]);
        assert_eq!(attention(&config(8, 4)), [2, 6]);
        assert_eq!(attention(&config(3, 8)), [2]);
        let mixers = config(4, 2).granite().layer_types;
        assert_eq!(mixers[1], GraniteLayerType::SlidingAttention);
        assert_eq!(mixers[3], GraniteLayerType::Attention);
    }
}
