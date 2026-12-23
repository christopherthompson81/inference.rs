//! PLaMo 3 (`Plamo3ForCausalLM`): sandwich norms stored as offsets, fused QKV and gate/up projections, and sliding
//! layers with a RoPE base of their own.

use inference_quant::{QuantizedConfig, ShardedVarBuilder, StoredLayout};
use serde::Serialize;

use crate::{
    decoder::{DecoderSpec, MlpKind, ModuleNames, NormNames, QkNorm, RopeKind},
    layers::{Activation, YarnRopeConfig},
    serde_default_fn,
};

const YARN_BETA_FAST: f32 = 32.0;
const YARN_BETA_SLOW: f32 = 1.0;
/// What each norm adds to its stored weight.
const NORM_OFFSETS: [(&str, f64); 7] = [
    ("pre_mixer_norm", 1.0),
    ("post_mixer_norm", 1.0 / 5.0),
    ("pre_mlp_norm", 1.0),
    // 5^-1.5
    ("post_mlp_norm", 0.089_442_719_099_991_59),
    ("q_norm", 1.0),
    ("k_norm", 1.0),
    ("norm", 1.0),
];

serde_default_fn!(bool, default_true, true);
serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f32, default_rope_theta, 1_000_000.0);
serde_default_fn!(f32, default_rope_local_theta, 10_000.0);
serde_default_fn!(f32, default_rope_scaling_factor, 1.0);
serde_default_fn!(usize, default_max_pos, 2048);
serde_default_fn!(usize, default_window_size, 2048);
serde_default_fn!(usize, default_sliding_window_pattern, 8);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct Plamo3Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_rope_local_theta")]
    pub rope_local_theta: f32,
    /// YaRN on the full-attention layers when over 1, from `initial_context_length`.
    #[serde(default = "default_rope_scaling_factor")]
    pub rope_scaling_factor: f32,
    #[serde(default)]
    pub initial_context_length: Option<usize>,
    #[serde(default = "default_window_size")]
    pub window_size: usize,
    /// Every `sliding_window_pattern`th layer attends in full.
    #[serde(default = "default_sliding_window_pattern")]
    pub sliding_window_pattern: usize,
    #[serde(default)]
    pub scale_embedding: bool,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl Plamo3Config {
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    fn global_rope(&self) -> inference_tensor::Result<RopeKind> {
        let theta = self.rope_theta;
        #[allow(clippy::float_cmp)]
        if self.rope_scaling_factor == 1.0 {
            return Ok(RopeKind::Default { theta });
        }
        let Some(original) = self.initial_context_length else {
            inference_tensor::bail!("`rope_scaling_factor` needs `initial_context_length`");
        };
        Ok(RopeKind::Yarn(YarnRopeConfig {
            base: theta,
            head_dim: self.head_dim(),
            max_position_embeddings: self.max_position_embeddings,
            original_max_position_embeddings: original,
            factor: self.rope_scaling_factor,
            beta_fast: YARN_BETA_FAST,
            beta_slow: YARN_BETA_SLOW,
            mscale: 1.0,
            mscale_all_dim: 0.0,
            attention_factor: None,
            truncate: false,
        }))
    }

    #[allow(clippy::cast_precision_loss)]
    pub fn decoder_spec(&self) -> inference_tensor::Result<DecoderSpec> {
        if self.sliding_window_pattern == 0 {
            inference_tensor::bail!("`sliding_window_pattern` must not be 0");
        }
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.kv_heads(),
            head_dim: self.head_dim(),
            hidden_act: Activation::Silu,
            rms_norm_eps: self.rms_norm_eps,
            rope: self.global_rope()?,
            local_rope: Some(RopeKind::Default {
                theta: self.rope_local_theta,
            }),
            max_position_embeddings: self.max_position_embeddings,
            qk_norm: Some(QkNorm::BEFORE_ROPE),
            fused_qkv: true,
            norm_names: NormNames {
                input: Some("pre_mixer_norm"),
                pre_ffn: Some("pre_mlp_norm"),
                post_attn: Some("post_mixer_norm"),
                post_ffn: Some("post_mlp_norm"),
                last: "norm",
            },
            module_names: ModuleNames {
                layers: "layers.layers",
                self_attn: "mixer",
                ..ModuleNames::HF
            },
            mlp: MlpKind::MergedGateUp,
            embed_scale: self
                .scale_embedding
                .then(|| (self.hidden_size as f64).sqrt()),
            layer_windows: (1..=self.num_hidden_layers)
                .map(|layer| {
                    (!layer.is_multiple_of(self.sliding_window_pattern)).then_some(self.window_size)
                })
                .collect(),
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        })
    }

    /// GGUFs have the offsets added in.
    pub fn weights(&self, vb: ShardedVarBuilder) -> ShardedVarBuilder {
        vb.with_stored_layouts(
            &NORM_OFFSETS.map(|(norm, offset)| (norm, StoredLayout::Offset(offset))),
        )
    }
}

pub type Plamo3Model = crate::decoder::CausalLm;
