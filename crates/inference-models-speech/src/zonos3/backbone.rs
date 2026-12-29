//! ZONOS3-Mini's language model: gated DeltaNet and attention layers whose every sublayer reads a mix of all the outputs
//! before it, with feed-forwards of routed experts in a narrower space.

use inference_nn::attention::{FlashParams, SdpaParams};
use inference_nn::device_map::DummyDeviceMapper;
use inference_nn::gdn::{GatedDeltaNet, GdnInputProjectionKind, GdnLayerCache, RecurrentBatchKind};
use inference_nn::kv_cache::KvCache;
use inference_nn::layers::masker::{CausalMaskConfig, CausalMasker};
use inference_nn::layers::{
    Activation, RmsNorm, RotaryEmbedding, Sdpa, apply_rotary_preselected_qk,
};
use inference_nn::moe::{ExpertProjNames, MoEExperts, MoEExpertsConfig};
use inference_nn::ops::TopKLastDimOp;
use inference_quant::{Comm, Shard, ShardedVarBuilder};
use inference_tensor::nn::{Embedding, Linear, Module, ops};
use inference_tensor::{D, DType, Device, Result, Tensor};
use std::sync::Arc;

use super::config::{FeedForward, Mixer, Zonos3Config};
use crate::mimi::linear;

const KV_DIM: usize = 2;
// the published weights rotate neighbouring numbers; Transformers reorders them to rotate halves as it loads
const ROPE_HALVES: bool = false;
// the cache's first allocation, in positions; it grows past this on demand
const CACHE_CAPACITY: usize = 512;

/// `xs` over its root mean square.
fn unit_rms(xs: &Tensor, eps: f64) -> Result<Tensor> {
    let mean = xs.sqr()?.mean_keepdim(D::Minus1)?;
    xs.broadcast_div(&(mean + eps)?.sqrt()?)
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    gate: Linear,
    // (heads, 1), f32
    temperature: Tensor,
    eps: f64,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
}

impl Attention {
    fn new(cfg: &Zonos3Config, vb: &ShardedVarBuilder) -> Result<Self> {
        let (width, heads, kv_heads) = (
            cfg.hidden_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
        );
        let inner = heads * cfg.head_dim;
        let kv = kv_heads * cfg.head_dim;
        Ok(Self {
            q: linear(width, inner, false, &vb.pp("q_proj"))?,
            k: linear(width, kv, false, &vb.pp("k_proj"))?,
            v: linear(width, kv, false, &vb.pp("v_proj"))?,
            out: linear(inner, width, false, &vb.pp("o_proj"))?,
            gate: linear(width, heads, false, &vb.pp("g_proj"))?,
            temperature: vb
                .get(heads, "temperature")?
                .to_dtype(DType::F32)?
                .abs()?
                .reshape((heads, 1))?,
            eps: cfg.qk_norm_eps,
            heads,
            kv_heads,
            head_dim: cfg.head_dim,
        })
    }

    fn forward(&self, xs: &Tensor, cos_sin: &(Tensor, Tensor), kv: &mut KvCache) -> Result<Tensor> {
        let (b, seq, _) = xs.dims3()?;
        let dtype = xs.dtype();
        let past = [kv.current_seq_len()];
        let mask = CausalMasker.make_causal_mask(
            &Tensor::zeros((b, seq), DType::U32, xs.device())?,
            &past.as_slice(),
            dtype,
            &CausalMaskConfig {
                sliding_window: None,
                force_custom: true,
            },
        )?;
        let split = |xs: Tensor| xs.reshape((b, seq, (), self.head_dim));
        let normed = |proj: &Linear| -> Result<Tensor> {
            unit_rms(&split(proj.forward(xs)?)?.to_dtype(DType::F32)?, self.eps)
        };
        let q = normed(&self.q)?.broadcast_mul(&self.temperature)?;
        let (q, k) = apply_rotary_preselected_qk(
            &q.transpose(1, 2)?.contiguous()?,
            &normed(&self.k)?.transpose(1, 2)?.contiguous()?,
            &cos_sin.0,
            &cos_sin.1,
            ROPE_HALVES,
        )?;
        let v = split(self.v.forward(xs)?)?.transpose(1, 2)?.contiguous()?;
        let (k, v) = kv.append(&k.to_dtype(dtype)?, &v)?;
        #[allow(clippy::cast_precision_loss)]
        let params = SdpaParams {
            n_kv_groups: self.heads / self.kv_heads,
            sliding_window: None,
            softcap: None,
            softmax_scale: 1.0 / (self.head_dim as f32).sqrt(),
            sinks: None,
            chunk: None,
        };
        let ys = Sdpa.run_attention(
            &q.to_dtype(dtype)?,
            &k,
            &v,
            &mask,
            Some(&FlashParams::empty(true)),
            &params,
        )?;
        let gate = ops::sigmoid(&self.gate.forward(xs)?)?.unsqueeze(D::Minus1)?;
        let ys = ys.transpose(1, 2)?.broadcast_mul(&gate)?.reshape((
            b,
            seq,
            self.heads * self.head_dim,
        ))?;
        self.out.forward(&ys)
    }
}

/// Experts between two projections, routed over the wider side.
struct RoutedExperts {
    norm: RmsNorm,
    gate: Linear,
    // what the selection alone takes off each expert's logit
    biases: Tensor,
    down: Linear,
    up: Linear,
    experts: MoEExperts,
    top_k: usize,
}

impl RoutedExperts {
    fn new(cfg: &Zonos3Config, vb: &ShardedVarBuilder, comm: &Arc<Comm>) -> Result<Self> {
        let (width, latent, gate) = (cfg.hidden_size, cfg.moe_latent_size, vb.pp("gate"));
        let experts = MoEExperts::new(
            &MoEExpertsConfig {
                num_experts: cfg.num_experts,
                num_experts_per_tok: cfg.num_experts_per_tok,
                hidden_size: latent,
                moe_intermediate_size: cfg.moe_intermediate_size,
                expert_proj_names: ExpertProjNames::DEFAULT,
                gated: true,
            },
            vb.clone(),
            vb.device().clone(),
            comm,
            false,
            &cfg.quantization_config,
            Activation::Silu,
        )?;
        Ok(Self {
            norm: RmsNorm::new(width, cfg.rms_norm_eps, gate.pp("norm"))?,
            gate: linear(width, cfg.num_experts, false, &gate)?,
            biases: gate.get_with_hints_dtype(
                cfg.num_experts,
                "balancing_biases",
                Shard::default(),
                DType::F32,
            )?,
            down: linear(width, latent, false, &vb.pp("fc1_latent_proj"))?,
            up: linear(latent, width, false, &vb.pp("fc2_latent_proj"))?,
            experts,
            top_k: cfg.num_experts_per_tok,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let logits = self
            .gate
            .forward(&self.norm.forward(xs)?)?
            .flatten_to(1)?
            .to_dtype(DType::F32)?;
        let ids = logits
            .broadcast_sub(&self.biases)?
            .topk(self.top_k)?
            .indices;
        let weights = ops::softmax_last_dim(&logits.gather(&ids, D::Minus1)?)?;
        let ys = self
            .experts
            .forward(&self.down.forward(xs)?, weights, &ids)?;
        self.up.forward(&ys)
    }
}

struct Dense {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Dense {
    fn new(cfg: &Zonos3Config, vb: &ShardedVarBuilder) -> Result<Self> {
        let (width, inner) = (cfg.hidden_size, cfg.intermediate_size);
        Ok(Self {
            gate: linear(width, inner, false, &vb.pp("gate_proj"))?,
            up: linear(width, inner, false, &vb.pp("up_proj"))?,
            down: linear(inner, width, false, &vb.pp("down_proj"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.down
            .forward(&(self.gate.forward(xs)?.silu()? * self.up.forward(xs)?)?)
    }
}

enum Mixing {
    Linear(Box<GatedDeltaNet>),
    Full(Attention),
}

enum Feeding {
    Dense(Dense),
    Sparse(RoutedExperts),
}

struct Layer {
    input_norm: RmsNorm,
    post_norm: RmsNorm,
    mixing: Mixing,
    feeding: Feeding,
}

enum LayerCache {
    Linear(Box<GdnLayerCache>),
    Full(KvCache),
}

/// What the layers keep of the positions they have read.
pub struct Cache {
    layers: Vec<LayerCache>,
    read: usize,
}

impl Cache {
    pub fn len(&self) -> usize {
        self.read
    }

    pub fn is_empty(&self) -> bool {
        self.read == 0
    }
}

/// The outputs a sublayer's input is mixed from, `(tokens, outputs, width)`.
struct Outputs {
    raw: Tensor,
    // over their root mean squares, f32
    unit: Tensor,
    eps: f64,
}

impl Outputs {
    fn new(xs: &Tensor, eps: f64) -> Result<Self> {
        let (_, tokens, width) = xs.dims3()?;
        let raw = xs.reshape((tokens, 1, width))?;
        Ok(Self {
            unit: unit_rms(&raw.to_dtype(DType::F32)?, eps)?,
            raw,
            eps,
        })
    }

    fn push(&mut self, xs: &Tensor) -> Result<()> {
        let one = Self::new(xs, self.eps)?;
        self.raw = Tensor::cat(&[&self.raw, &one.raw], 1)?;
        self.unit = Tensor::cat(&[&self.unit, &one.unit], 1)?;
        Ok(())
    }

    /// Their mean `(1, tokens, width)`, weighed by how well each fits `query` `(width, 1)`.
    fn mixed(&self, query: &Tensor) -> Result<Tensor> {
        let scores = self.unit.broadcast_matmul(query)?.squeeze(2)?;
        let weights = ops::softmax_last_dim(&scores)?.to_dtype(self.raw.dtype())?;
        weights
            .unsqueeze(1)?
            .contiguous()?
            .matmul(&self.raw)?
            .transpose(0, 1)
    }
}

pub struct Backbone {
    text: Embedding,
    // the codebooks' ids one after another
    audio: Embedding,
    // each codebook's first id
    offsets: Tensor,
    speaker: Linear,
    layers: Vec<Layer>,
    // each sublayer's, and the head's, `(width, 1)`, f32
    queries: Vec<Tensor>,
    norm: RmsNorm,
    head: Linear,
    rotary: RotaryEmbedding,
    cfg: Zonos3Config,
    dtype: DType,
    device: Device,
}

impl Backbone {
    pub fn new(cfg: &Zonos3Config, vb: &ShardedVarBuilder) -> Result<Self> {
        let (width, eps, device) = (cfg.hidden_size, cfg.rms_norm_eps, vb.device().clone());
        let (model, comm) = (
            vb.pp("model"),
            Arc::new(Comm::from_device(
                inference_quant::Id::new(),
                &device,
                0,
                1,
            )?),
        );
        let mapper = DummyDeviceMapper::new(device.clone());
        let layers = cfg
            .layer_types
            .iter()
            .zip(&cfg.mlp_layer_types)
            .enumerate()
            .map(|(i, (mixer, feed_forward))| {
                let vb = model.pp("layers").pp(i);
                let norm = |name: &str| RmsNorm::new(width, eps, vb.pp(name));
                Ok(Layer {
                    input_norm: norm("input_layernorm")?,
                    post_norm: norm("post_attention_layernorm")?,
                    mixing: match mixer {
                        Mixer::LinearAttention => Mixing::Linear(Box::new(GatedDeltaNet::load(
                            vb.clone(),
                            cfg,
                            &mapper,
                            i,
                            false,
                            &comm,
                            GdnInputProjectionKind::Split,
                        )?)),
                        Mixer::FullAttention => {
                            Mixing::Full(Attention::new(cfg, &vb.pp("self_attn"))?)
                        }
                    },
                    feeding: match feed_forward {
                        FeedForward::Dense => Feeding::Dense(Dense::new(cfg, &vb.pp("mlp"))?),
                        FeedForward::Sparse => {
                            Feeding::Sparse(RoutedExperts::new(cfg, &vb.pp("mlp"), &comm)?)
                        }
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let rows = 2 * layers.len() + 1;
        let queries = model
            .get((rows, width), "depth_queries")?
            .to_dtype(DType::F32)?
            .unsqueeze(2)?;
        let audio = cfg.num_codebooks * cfg.audio_vocab();
        let embedding = |rows: usize, vb: ShardedVarBuilder| -> Result<Embedding> {
            Ok(Embedding::new(vb.get((rows, width), "weight")?, width))
        };
        #[allow(clippy::cast_possible_truncation)]
        let offsets = (0..cfg.num_codebooks)
            .map(|i| (i * cfg.audio_vocab()) as u32)
            .collect::<Vec<_>>();
        #[allow(clippy::cast_possible_truncation)]
        let theta = cfg.rope_parameters.rope_theta as f32;
        Ok(Self {
            text: embedding(cfg.vocab_size, model.pp("embed_tokens"))?,
            audio: embedding(audio, model.pp("embed_audio_tokens.embed_audio_tokens"))?,
            offsets: Tensor::new(offsets, &device)?,
            speaker: linear(
                cfg.speaker_encoder_config.embedding_size,
                width,
                true,
                &model.pp("speaker_proj"),
            )?,
            layers,
            queries: (0..rows).map(|i| queries.get(i)).collect::<Result<_>>()?,
            norm: RmsNorm::new(width, eps, model.pp("norm"))?,
            head: linear(width, audio, false, &vb.pp("lm_head"))?,
            rotary: RotaryEmbedding::new(
                theta,
                cfg.head_dim,
                cfg.max_position_embeddings,
                &device,
                ROPE_HALVES,
                DType::F32,
            )?,
            cfg: cfg.clone(),
            dtype: vb.dtype(),
            device,
        })
    }

    pub fn cache(&self) -> Result<Cache> {
        let layers = self
            .cfg
            .layer_types
            .iter()
            .map(|mixer| {
                Ok(match mixer {
                    Mixer::LinearAttention => LayerCache::Linear(Box::new(GdnLayerCache::new(
                        &self.cfg,
                        self.dtype,
                        &self.device,
                    )?)),
                    Mixer::FullAttention => LayerCache::Full(KvCache::new_normal(
                        KV_DIM,
                        self.cfg.max_position_embeddings,
                        CACHE_CAPACITY,
                    )),
                })
            })
            .collect::<Result<_>>()?;
        Ok(Cache { layers, read: 0 })
    }

    /// The rows `(1, tokens, width)` of text.
    pub fn embed_text(&self, ids: &[u32]) -> Result<Tensor> {
        self.text
            .forward(&Tensor::new(ids, &self.device)?)?
            .unsqueeze(0)
    }

    /// The rows `(1, frames, width)` of frames, a code for each codebook.
    pub fn embed_frames(&self, frames: &[Vec<u32>]) -> Result<Tensor> {
        let ids = Tensor::new(frames.concat(), &self.device)?
            .reshape((frames.len(), self.cfg.num_codebooks))?
            .broadcast_add(&self.offsets)?;
        self.audio.forward(&ids)?.sum(1)?.unsqueeze(0)
    }

    /// The row `(1, 1, width)` of a speaker's embedding `(1, embedding)`.
    pub fn embed_speaker(&self, speaker: &Tensor) -> Result<Tensor> {
        self.speaker
            .forward(&speaker.to_dtype(self.dtype)?)?
            .unsqueeze(1)
    }

    /// The logits `(codebooks, ids)` of the frame after `rows` `(1, tokens, width)`, which follow what `cache` holds.
    pub fn read(&self, rows: &Tensor, cache: &mut Cache) -> Result<Tensor> {
        let seq = rows.dim(1)?;
        let kind = if cache.is_empty() || seq > 1 {
            RecurrentBatchKind::Prefill
        } else {
            RecurrentBatchKind::Decode
        };
        let (cos, sin) = self.rotary.get_cos_sin()?;
        let at = |table: Tensor| table.narrow(0, cache.read, seq);
        let cos_sin = (at(cos)?, at(sin)?);
        let eps = self.cfg.rms_norm_eps;
        let rows = unit_rms(&rows.to_dtype(DType::F32)?, eps)?.to_dtype(self.dtype)?;
        let mut outputs = Outputs::new(&rows, eps)?;
        let layers = self.layers.iter().zip(&mut cache.layers);
        for ((layer, cache), queries) in layers.zip(self.queries.chunks(2)) {
            let xs = layer.input_norm.forward(&outputs.mixed(&queries[0])?)?;
            let ys = match (&layer.mixing, cache) {
                (Mixing::Linear(gdn), LayerCache::Linear(cache)) => {
                    gdn.forward(&xs, cache, kind)?
                }
                (Mixing::Full(attention), LayerCache::Full(cache)) => {
                    attention.forward(&xs, &cos_sin, cache)?
                }
                _ => inference_tensor::bail!("the cache is another model's"),
            };
            outputs.push(&ys)?;
            let xs = layer.post_norm.forward(&outputs.mixed(&queries[1])?)?;
            outputs.push(&match &layer.feeding {
                Feeding::Dense(mlp) => mlp.forward(&xs)?,
                Feeding::Sparse(experts) => experts.forward(&xs)?,
            })?;
        }
        cache.read += seq;
        let last = Outputs {
            raw: outputs.raw.narrow(0, seq - 1, 1)?,
            unit: outputs.unit.narrow(0, seq - 1, 1)?,
            eps,
        };
        let state = self
            .norm
            .forward(&last.mixed(&self.queries[2 * self.layers.len()])?)?;
        let logits = self
            .head
            .forward(&state)?
            .to_dtype(DType::F32)?
            .reshape((self.cfg.num_codebooks, self.cfg.audio_vocab()))?;
        let cap = self.cfg.final_logit_softcapping;
        (logits / cap)?.tanh()? * cap
    }
}
