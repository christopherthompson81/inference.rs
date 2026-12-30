//! The decoder stacks speech models run inside themselves, over the shared one with caches of their own.

use inference_nn::decoder::{DecoderSpec, DecoderStack, ModuleNames, QkNorm, RopeKind};
use inference_nn::kv_cache::KvCache;
use inference_nn::model::NormalLoadingMetadata;
use inference_nn::paged_attention::AttentionImplementation;
use inference_quant::ShardedVarBuilder;
use inference_tensor::{Device, Result};

use crate::layers::Activation;

// the cache's first allocation, in positions; it grows past this on demand
const CACHE_CAPACITY: usize = 512;
const KV_DIM: usize = 2;

/// One Qwen3 stack's shape, read from its model's config.
pub struct Qwen3Stack {
    pub layers: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub act: Activation,
    pub eps: f64,
    pub theta: f64,
    pub max_positions: usize,
    pub vocab: usize,
}

impl Qwen3Stack {
    /// The stack's token embedding is `embed` under its prefix, `embed_dim` wide when not the stack's width.
    pub fn spec(&self, embed: &'static str, embed_dim: Option<usize>) -> DecoderSpec {
        DecoderSpec {
            vocab_size: self.vocab,
            hidden_size: self.hidden,
            embed_dim,
            intermediate_size: self.intermediate,
            num_heads: self.heads,
            num_kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            hidden_act: self.act,
            rms_norm_eps: self.eps,
            #[allow(clippy::cast_possible_truncation)]
            rope: RopeKind::Default {
                theta: self.theta as f32,
            },
            max_position_embeddings: self.max_positions,
            qk_norm: Some(QkNorm::BEFORE_ROPE),
            layer_windows: vec![None; self.layers],
            module_names: ModuleNames {
                embed_tokens: embed,
                ..ModuleNames::HF
            },
            ..Default::default()
        }
    }
}

/// One stack's KV cache, a layer each.
pub struct StackCache(pub Vec<KvCache>);

impl StackCache {
    pub fn new(layers: usize, max_positions: usize) -> Self {
        Self(
            (0..layers)
                .map(|_| KvCache::new_normal(KV_DIM, max_positions, CACHE_CAPACITY))
                .collect(),
        )
    }

    pub fn reset(&mut self) {
        self.0.iter_mut().for_each(KvCache::reset);
    }
}

/// A stack of `spec` on one device, with nothing tied to its embedding.
pub(crate) fn load(
    spec: &DecoderSpec,
    vb: ShardedVarBuilder,
    device: &Device,
) -> Result<DecoderStack> {
    DecoderStack::new(
        spec,
        vb,
        None,
        !spec.adjacent_rope,
        NormalLoadingMetadata::single_device(device),
        &AttentionImplementation::Eager,
    )
}
