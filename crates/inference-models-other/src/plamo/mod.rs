//! PLaMo 1 (`PlamoForCausalLM`): attention and a gated MLP in parallel off one norm, K/V heads tiled under the queries.

use inference_quant::{QuantizedConfig, ShardedVarBuilder, StoredLayout};
use serde::Serialize;

use crate::{
    decoder::{DecoderSpec, ModuleNames, NormNames, RopeKind},
    layers::Activation,
    serde_default_fn,
};

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f32, default_rope_theta, 10_000.0);
serde_default_fn!(usize, default_max_pos, 4096);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct PlamoConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    /// Read only without `n_shared_head`: the published config has the query heads here.
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    /// Query heads for each K/V head. Its checkpoints tile the K/V heads (query `i` reads `i % kv_heads`), while GGUFs
    /// have the queries in groups and no such field.
    #[serde(default)]
    pub n_shared_head: Option<usize>,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl PlamoConfig {
    pub fn kv_heads(&self) -> usize {
        match self.n_shared_head {
            Some(shared) => self.num_attention_heads.div_ceil(shared),
            None => self.num_key_value_heads.unwrap_or(self.num_attention_heads),
        }
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn decoder_spec(&self) -> inference_tensor::Result<DecoderSpec> {
        if !self.num_attention_heads.is_multiple_of(self.kv_heads()) {
            inference_tensor::bail!(
                "PLaMo's {} heads do not split over {} K/V heads",
                self.num_attention_heads,
                self.kv_heads()
            );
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
            rope: RopeKind::Default {
                theta: self.rope_theta,
            },
            max_position_embeddings: self.max_position_embeddings,
            norm_names: NormNames {
                input: Some("norm"),
                pre_ffn: None,
                ..NormNames::PRE
            },
            module_names: ModuleNames {
                layers: "layers.layers",
                ..ModuleNames::HF
            },
            layer_windows: vec![None; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        })
    }

    /// Reads tiled query heads in groups that share a K/V head.
    pub fn weights(&self, vb: ShardedVarBuilder) -> ShardedVarBuilder {
        let Some(repeats) = self.n_shared_head else {
            return vb;
        };
        let tiled = |dim| StoredLayout::TiledHeads {
            dim,
            repeats,
            groups: self.kv_heads(),
        };
        vb.with_stored_layouts(&[("q_proj", tiled(0)), ("o_proj", tiled(1))])
    }
}

pub type PlamoModel = crate::decoder::CausalLm;
