//! The text decoder: pre-norm blocks of grouped-query self-attention, cross-attention over the encoder and SwiGLU, its
//! head tied to its embedding.

use std::sync::Arc;

use inference_nn::attention::{AttentionMask, FlashParams, SdpaParams};
use inference_nn::kv_cache::KvCache;
use inference_nn::layers::{CausalMaskConfig, CausalMasker, Mlp, RmsNorm, Sdpa, embedding};
use inference_quant::{QuantMethod, ShardedVarBuilder, linear_b};
use inference_tensor::nn::Module;
use inference_tensor::{DType, Device, Result, Tensor};

use super::DecoderConfig;
use super::layers::{QkNorm, Rope, swiglu};
use crate::bidirectional::{attend, split_heads};

const KV_DIM: usize = 2;

struct Attention {
    q: Arc<dyn QuantMethod>,
    k: Arc<dyn QuantMethod>,
    v: Arc<dyn QuantMethod>,
    out: Arc<dyn QuantMethod>,
    norm: QkNorm,
    heads: usize,
    kv_heads: usize,
    sdpa: SdpaParams,
}

impl Attention {
    fn new(cfg: &DecoderConfig, kv_heads: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let (h, head_dim) = (cfg.hidden_size, cfg.head_dim);
        let linear = |i, o, name: &str| linear_b(i, o, false, &None, vb.pp(name));
        Ok(Self {
            q: linear(h, cfg.num_attention_heads * head_dim, "q_proj")?,
            k: linear(h, kv_heads * head_dim, "k_proj")?,
            v: linear(h, kv_heads * head_dim, "v_proj")?,
            out: linear(cfg.num_attention_heads * head_dim, h, "o_proj")?,
            norm: QkNorm::new(head_dim, cfg.rms_norm_eps, &vb)?,
            heads: cfg.num_attention_heads,
            kv_heads,
            sdpa: SdpaParams {
                n_kv_groups: cfg.num_attention_heads / kv_heads,
                sliding_window: None,
                softcap: None,
                #[allow(clippy::cast_precision_loss)]
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sinks: None,
                chunk: None,
            },
        })
    }

    fn causal(
        &self,
        xs: &Tensor,
        mask: &AttentionMask,
        rope: &Rope,
        cache: &mut KvCache,
    ) -> Result<Tensor> {
        let (batch, steps, _) = xs.dims3()?;
        let q = split_heads(&self.q.forward(xs)?, self.heads)?;
        let k = split_heads(&self.k.forward(xs)?, self.kv_heads)?;
        let v = split_heads(&self.v.forward(xs)?, self.kv_heads)?;
        let (q, k) = self.norm.rotate(&q, &k, rope, cache.current_seq_len())?;
        let (k, v) = cache.append(&k.contiguous()?, &v)?;
        let ys = Sdpa
            .run_attention(
                &q,
                &k,
                &v,
                mask,
                Some(&FlashParams::empty(steps > 1)),
                &self.sdpa,
            )?
            .transpose(1, 2)?
            .reshape((batch, steps, ()))?;
        self.out.forward(&ys)
    }

    fn encoder_kv(&self, encoded: &Tensor) -> Result<(Tensor, Tensor)> {
        let k = split_heads(&self.k.forward(encoded)?, self.kv_heads)?;
        let v = split_heads(&self.v.forward(encoded)?, self.kv_heads)?;
        Ok((self.norm.k.forward(&k)?, v))
    }

    fn cross(&self, xs: &Tensor, (k, v): &(Tensor, Tensor)) -> Result<Tensor> {
        let q = split_heads(&self.q.forward(xs)?, self.heads)?;
        self.out.forward(&attend(&self.norm.q.forward(&q)?, k, v)?)
    }
}

struct Layer {
    self_norm: RmsNorm,
    self_attention: Attention,
    cross_norm: RmsNorm,
    cross_attention: Attention,
    ffn_norm: RmsNorm,
    ffn: Mlp,
}

/// One chunk's state: each layer's keys and values so far, and the encoder's.
pub struct DecoderCache {
    own: Vec<KvCache>,
    encoder: Vec<(Tensor, Tensor)>,
}

pub struct Decoder {
    embedding: Arc<dyn QuantMethod>,
    layers: Vec<Layer>,
    norm: RmsNorm,
    rope: Rope,
    device: Device,
    dtype: DType,
}

impl Decoder {
    /// A decoder of at most `max_tokens` a chunk.
    pub fn new(cfg: &DecoderConfig, max_tokens: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| {
                let vb = vb.pp("layers").pp(i);
                let norm = |name: &str| RmsNorm::new(h, cfg.rms_norm_eps, vb.pp(name));
                Ok(Layer {
                    self_norm: norm("self_norm")?,
                    self_attention: Attention::new(
                        cfg,
                        cfg.num_key_value_heads,
                        vb.pp("self_attention"),
                    )?,
                    cross_norm: norm("cross_norm")?,
                    cross_attention: Attention::new(
                        cfg,
                        cfg.num_attention_heads,
                        vb.pp("cross_attention"),
                    )?,
                    ffn_norm: norm("ffn_norm")?,
                    ffn: swiglu(vb.pp("ffn"), h, cfg.intermediate_size, false)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            embedding: embedding(
                cfg.vocab_size,
                h,
                vb.pp("embedding").pp("token_embedding"),
                &None,
            )?,
            layers,
            norm: RmsNorm::new(h, cfg.rms_norm_eps, vb.pp("final_norm"))?,
            rope: Rope::new(cfg.rope_theta(), cfg.head_dim, max_tokens, &vb)?,
            device: vb.device().clone(),
            dtype: vb.dtype(),
        })
    }

    pub fn max_tokens(&self) -> usize {
        self.rope.max_positions()
    }

    /// The state to decode an encoder output `(1, frames, hidden)`, bridged to the decoder's width, from.
    pub fn cache(&self, encoded: &Tensor) -> Result<DecoderCache> {
        let max = self.max_tokens();
        Ok(DecoderCache {
            own: vec![KvCache::new_normal(KV_DIM, max, max); self.layers.len()],
            encoder: self
                .layers
                .iter()
                .map(|layer| layer.cross_attention.encoder_kv(encoded))
                .collect::<Result<_>>()?,
        })
    }

    /// The logits `(tokens, vocab)` after each of `tokens`, which join the cache.
    pub fn forward(&self, tokens: &[u32], cache: &mut DecoderCache) -> Result<Tensor> {
        let ids = Tensor::new(tokens, &self.device)?.unsqueeze(0)?;
        let mask = CausalMasker.make_causal_mask(
            &ids,
            &cache.own,
            self.dtype,
            &CausalMaskConfig {
                sliding_window: None,
                force_custom: false,
            },
        )?;
        let mut xs = self.embedding.embedding_forward(&ids, self.dtype)?;
        for ((layer, own), encoder) in self.layers.iter().zip(&mut cache.own).zip(&cache.encoder) {
            let ys = layer.self_attention.causal(
                &layer.self_norm.forward(&xs)?,
                &mask,
                &self.rope,
                own,
            )?;
            xs = (xs + ys)?;
            let ys = layer
                .cross_attention
                .cross(&layer.cross_norm.forward(&xs)?, encoder)?;
            xs = (xs + ys)?;
            let ys = layer.ffn.forward(&layer.ffn_norm.forward(&xs)?)?;
            xs = (xs + ys)?;
        }
        self.embedding
            .forward(&self.norm.forward(&xs)?)?
            .squeeze(0)?
            .to_dtype(DType::F32)
    }
}
