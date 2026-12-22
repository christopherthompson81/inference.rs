//! Tencent Hy4 preview (`HYV4ForCausalLM`, `hy_v4`):
//! gated MLA with learnable attention sinks, DSA (`"full"` vs `"shared"` indexer layers),
//! independent hyper-connections (without Sinkhorn), and MoE with clamped SwiGLU (`swiglu_limit`).

pub mod config;

use std::sync::Arc;

use inference_nn::dsa::{DsaSharedSelection, DsaSharedState};
use inference_quant::{QuantMethod, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, IndexOp, Module, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, Sdpa, SdpaParams},
    kv_cache::{EitherCache, NormalCache},
    layers::{RmsNorm, embedding},
    model::{IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel},
    paged_attention::{AttentionImplementation, ModelConfigMetadata},
    utils::unvarbuilder::UnVarBuilder,
};

pub use config::Hy4Config;

/// Independent hyper-connection mixing without Sinkhorn normalization.
struct Hy4Ihc {
    pre_gate: Tensor,
    post_scale: Tensor,
    hc_mult: usize,
}

impl Hy4Ihc {
    fn new(hc_mult: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let pre_gate = vb.get(hc_mult, "pre_gate")?;
        let post_scale = vb.get(hc_mult, "post_scale")?;
        Ok(Self {
            pre_gate,
            post_scale,
            hc_mult,
        })
    }

    /// Collapses `[b, s, hc_mult, hidden]` into `[b, s, hidden]`.
    fn collapse(&self, streams: &Tensor) -> Result<Tensor> {
        let w =
            inference_tensor::nn::ops::softmax_last_dim(&self.pre_gate.to_dtype(streams.dtype())?)?
                .reshape((1, 1, self.hc_mult, 1))?;
        streams.broadcast_mul(&w)?.sum(2)
    }

    /// Broadcasts `[b, s, hidden]` delta back onto `[b, s, hc_mult, hidden]` streams.
    fn scatter_add(&self, streams: &Tensor, delta: &Tensor) -> Result<Tensor> {
        let scale = self
            .post_scale
            .to_dtype(streams.dtype())?
            .reshape((1, 1, self.hc_mult, 1))?;
        streams + delta.unsqueeze(2)?.broadcast_mul(&scale)?
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.add_tensor("pre_gate", self.pre_gate.clone());
        uvb.add_tensor("post_scale", self.post_scale.clone());
    }
}

/// Lightweight DSA indexer scoring keys and publishing top-k selections via `DsaSharedState`.
struct Hy4DsaIndexer {
    wq: Arc<dyn QuantMethod>,
    wk: Arc<dyn QuantMethod>,
    index_n_heads: usize,
    index_head_dim: usize,
    index_topk: usize,
}

impl Hy4DsaIndexer {
    fn new(cfg: &Hy4Config, vb: ShardedVarBuilder) -> Result<Self> {
        let q_out = cfg.index_n_heads * cfg.index_head_dim;
        let wq = ReplicatedLayer::new(
            cfg.hidden_size,
            q_out,
            &cfg.quantization_config,
            false,
            vb.pp("wq"),
        )?;
        let wk = ReplicatedLayer::new(
            cfg.hidden_size,
            cfg.index_head_dim,
            &cfg.quantization_config,
            false,
            vb.pp("wk"),
        )?;
        Ok(Self {
            wq,
            wk,
            index_n_heads: cfg.index_n_heads,
            index_head_dim: cfg.index_head_dim,
            index_topk: cfg.index_topk,
        })
    }

    fn select(&self, xs: &Tensor, total_len: usize, shared: &DsaSharedState) -> Result<()> {
        if total_len <= self.index_topk {
            shared.set(DsaSharedSelection::Dense);
            return Ok(());
        }
        let (b, s, _) = xs.dims3()?;
        let q = self
            .wq
            .forward(xs)?
            .reshape((b, s, self.index_n_heads, self.index_head_dim))?
            .mean(2)?;
        let k = self.wk.forward(xs)?;
        let scores = q.matmul(&k.transpose(1, 2)?)?;
        let neg_inf = Tensor::full(f32::NEG_INFINITY, (b, s, s), scores.device())?
            .to_dtype(scores.dtype())?;
        let causal = causal_bool_mask(s, scores.device())?
            .broadcast_as((b, s, s))?
            .where_cond(&scores, &neg_inf)?;
        let add_mask = select_topk_additive_mask(&causal, self.index_topk)?;
        shared.set(DsaSharedSelection::AdditiveMask(add_mask.unsqueeze(1)?));
        Ok(())
    }
}

fn causal_bool_mask(seq_len: usize, device: &Device) -> Result<Tensor> {
    let mut data = vec![0u8; seq_len * seq_len];
    for r in 0..seq_len {
        for c in 0..=r {
            data[r * seq_len + c] = 1;
        }
    }
    Tensor::from_vec(data, (1, seq_len, seq_len), device)
}

fn select_topk_additive_mask(scores: &Tensor, topk: usize) -> Result<Tensor> {
    let (b, s, t) = scores.dims3()?;
    let k = topk.min(t);
    let rows = scores.to_dtype(DType::F32)?.to_vec3::<f32>()?;
    let mut mask = vec![f32::NEG_INFINITY; b * s * t];
    for (bi, b_rows) in rows.iter().enumerate() {
        for (si, row) in b_rows.iter().enumerate() {
            let mut idxs: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
            idxs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            for &(ci, val) in idxs.iter().take(k) {
                if val.is_finite() {
                    mask[(bi * s + si) * t + ci] = 0.0;
                }
            }
        }
    }
    Tensor::from_vec(mask, (b, s, t), scores.device())?.to_dtype(scores.dtype())
}

struct Hy4GatedMla {
    q_a_proj: Arc<dyn QuantMethod>,
    q_a_layernorm: RmsNorm,
    q_b_proj: Arc<dyn QuantMethod>,
    kv_a_proj: Arc<dyn QuantMethod>,
    kv_a_layernorm: RmsNorm,
    kv_b_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    o_gate_proj: Option<Arc<dyn QuantMethod>>,
    sinks: Option<Tensor>,
    indexer: Option<Hy4DsaIndexer>,
    use_shared_dsa: bool,
    num_heads: usize,
    q_head_dim: usize,
    qk_nope_head_dim: usize,
    v_head_dim: usize,
    kv_lora_rank: usize,
    scale: f32,
}

impl Hy4GatedMla {
    fn new(cfg: &Hy4Config, layer_idx: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let q_head_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
        let q_out = cfg.num_attention_heads * q_head_dim;
        let kv_out = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
        let kv_b_out = cfg.num_attention_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim);
        let o_in = cfg.num_attention_heads * cfg.v_head_dim;
        let scale_f64 = 1.0
            / f64::from(u32::try_from(q_head_dim).map_err(inference_tensor::Error::wrap)?).sqrt();
        #[allow(clippy::cast_possible_truncation)]
        let scale = scale_f64 as f32;

        let o_gate_proj = if cfg.gated_mla {
            Some(ReplicatedLayer::new(
                cfg.hidden_size,
                o_in,
                &cfg.quantization_config,
                false,
                vb.pp("o_gate_proj"),
            )?)
        } else {
            None
        };
        let sinks = if cfg.use_attention_sinks {
            Some(vb.get(cfg.num_attention_heads, "sinks")?)
        } else {
            None
        };
        let is_full = cfg.is_dsa_full_layer(layer_idx);
        let indexer = if is_full {
            Some(Hy4DsaIndexer::new(cfg, vb.pp("indexer"))?)
        } else {
            None
        };
        Ok(Self {
            q_a_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.q_lora_rank,
                &cfg.quantization_config,
                false,
                vb.pp("q_a_proj"),
            )?,
            q_a_layernorm: RmsNorm::new(cfg.q_lora_rank, cfg.rms_norm_eps, vb.pp("q_a_layernorm"))?,
            q_b_proj: ReplicatedLayer::new(
                cfg.q_lora_rank,
                q_out,
                &cfg.quantization_config,
                false,
                vb.pp("q_b_proj"),
            )?,
            kv_a_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                kv_out,
                &cfg.quantization_config,
                false,
                vb.pp("kv_a_proj_with_mqa"),
            )?,
            kv_a_layernorm: RmsNorm::new(
                cfg.kv_lora_rank,
                cfg.rms_norm_eps,
                vb.pp("kv_a_layernorm"),
            )?,
            kv_b_proj: ReplicatedLayer::new(
                cfg.kv_lora_rank,
                kv_b_out,
                &cfg.quantization_config,
                false,
                vb.pp("kv_b_proj"),
            )?,
            o_proj: ReplicatedLayer::new(
                o_in,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                vb.pp("o_proj"),
            )?,
            o_gate_proj,
            sinks,
            indexer,
            use_shared_dsa: cfg.use_dsa && !is_full,
            num_heads: cfg.num_attention_heads,
            q_head_dim,
            qk_nope_head_dim: cfg.qk_nope_head_dim,
            v_head_dim: cfg.v_head_dim,
            kv_lora_rank: cfg.kv_lora_rank,
            scale,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        dsa_shared: &DsaSharedState,
        kv_cache: &mut crate::kv_cache::KvCache,
    ) -> Result<Tensor> {
        let (b, s, _) = xs.dims3()?;
        let q = self
            .q_b_proj
            .forward(&self.q_a_layernorm.forward(&self.q_a_proj.forward(xs)?)?)?
            .reshape((b, s, self.num_heads, self.q_head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let kv_raw = self.kv_a_proj.forward(xs)?;
        let c_kv =
            self.kv_a_layernorm
                .forward(&kv_raw.narrow(D::Minus1, 0, self.kv_lora_rank)?)?;
        let k_rope = kv_raw
            .narrow(
                D::Minus1,
                self.kv_lora_rank,
                self.q_head_dim - self.qk_nope_head_dim,
            )?
            .unsqueeze(1)?
            .expand((
                b,
                self.num_heads,
                s,
                self.q_head_dim - self.qk_nope_head_dim,
            ))?;
        let kv_b = self
            .kv_b_proj
            .forward(&c_kv)?
            .reshape((
                b,
                s,
                self.num_heads,
                self.qk_nope_head_dim + self.v_head_dim,
            ))?
            .transpose(1, 2)?;
        let k_nope = kv_b.narrow(D::Minus1, 0, self.qk_nope_head_dim)?;
        let v = kv_b
            .narrow(D::Minus1, self.qk_nope_head_dim, self.v_head_dim)?
            .contiguous()?;
        let k = Tensor::cat(&[k_nope, k_rope], D::Minus1)?.contiguous()?;
        let (k, v) = kv_cache.append(&k, &v)?;
        let k_len = k.dim(2)?;

        let dsa_mask = if s == k_len {
            if let Some(indexer) = &self.indexer {
                indexer.select(xs, s, dsa_shared)?;
            }
            if self.indexer.is_some() || self.use_shared_dsa {
                match dsa_shared.get()? {
                    DsaSharedSelection::AdditiveMask(m) => Some(m),
                    _ => None,
                }
            } else {
                None
            }
        } else {
            None
        };
        let mask_tensor = match dsa_mask {
            Some(m) => m,
            None => causal_additive_mask(s, k_len, q.dtype(), q.device())?,
        };
        let mask = AttentionMask::Custom(mask_tensor);

        let sdpa_params = SdpaParams {
            n_kv_groups: 1,
            softcap: None,
            softmax_scale: self.scale,
            sliding_window: None,
            sinks: self.sinks.clone(),
            chunk: None,
        };
        let attn = Sdpa
            .run_attention(&q, &k, &v, &mask, None, &sdpa_params)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.num_heads * self.v_head_dim))?;
        let gated = if let Some(gate_proj) = &self.o_gate_proj {
            let g = inference_tensor::nn::ops::sigmoid(&gate_proj.forward(xs)?)?;
            (attn * g)?
        } else {
            attn
        };
        self.o_proj.forward(&gated)
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("q_a_layernorm").add(&self.q_a_layernorm);
        uvb.pp("kv_a_layernorm").add(&self.kv_a_layernorm);
        if let Some(sinks) = &self.sinks {
            uvb.add_tensor("sinks", sinks.clone());
        }
    }
}

struct ClampedSwiGlu {
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
    limit: Option<f64>,
}

impl ClampedSwiGlu {
    fn new(
        hidden_size: usize,
        intermediate_size: usize,
        limit: Option<f64>,
        cfg: &Hy4Config,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            gate_proj: ReplicatedLayer::new(
                hidden_size,
                intermediate_size,
                &cfg.quantization_config,
                false,
                vb.pp("gate_proj"),
            )?,
            up_proj: ReplicatedLayer::new(
                hidden_size,
                intermediate_size,
                &cfg.quantization_config,
                false,
                vb.pp("up_proj"),
            )?,
            down_proj: ReplicatedLayer::new(
                intermediate_size,
                hidden_size,
                &cfg.quantization_config,
                false,
                vb.pp("down_proj"),
            )?,
            limit,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let mut gate = self.gate_proj.forward(xs)?.silu()?;
        let mut up = self.up_proj.forward(xs)?;
        if let Some(limit) = self.limit {
            gate = gate.clamp(-limit, limit)?;
            up = up.clamp(-limit, limit)?;
        }
        self.down_proj.forward(&(gate * up)?)
    }
}

struct Hy4Moe {
    gate: Arc<dyn QuantMethod>,
    experts: Vec<ClampedSwiGlu>,
    shared: Option<ClampedSwiGlu>,
    top_k: usize,
    scaling: f64,
    norm_topk: bool,
}

impl Hy4Moe {
    fn new(cfg: &Hy4Config, vb: ShardedVarBuilder) -> Result<Self> {
        let gate = ReplicatedLayer::new(
            cfg.hidden_size,
            cfg.n_routed_experts,
            &None,
            false,
            vb.pp("gate"),
        )?;
        let limit = (cfg.swiglu_limit > 0.0).then_some(cfg.swiglu_limit);
        let mut experts = Vec::with_capacity(cfg.n_routed_experts);
        for e in 0..cfg.n_routed_experts {
            experts.push(ClampedSwiGlu::new(
                cfg.hidden_size,
                cfg.moe_intermediate_size,
                limit,
                cfg,
                vb.pp("experts").pp(e),
            )?);
        }
        let shared = if cfg.n_shared_experts > 0 {
            Some(ClampedSwiGlu::new(
                cfg.hidden_size,
                cfg.moe_intermediate_size * cfg.n_shared_experts,
                None,
                cfg,
                vb.pp("shared_experts"),
            )?)
        } else {
            None
        };
        Ok(Self {
            gate,
            experts,
            shared,
            top_k: cfg.num_experts_per_tok.min(cfg.n_routed_experts),
            scaling: cfg.routed_scaling_factor,
            norm_topk: cfg.norm_topk_prob,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, s, h) = xs.dims3()?;
        let flat = xs.reshape((b * s, h))?;
        let logits = self.gate.forward(&flat)?.to_dtype(DType::F32)?;
        let probs = inference_tensor::nn::ops::sigmoid(&logits)?.to_vec2::<f32>()?;
        let mut acc = Tensor::zeros((b * s, h), xs.dtype(), xs.device())?;
        for (tok, row) in probs.iter().enumerate() {
            let mut order: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
            order.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let picked = &order[..self.top_k];
            let sum: f32 = if self.norm_topk {
                picked.iter().map(|p| p.1).sum::<f32>().max(1e-12)
            } else {
                1.0
            };
            let t_in = flat.i(tok)?.unsqueeze(0)?;
            let mut t_out = Tensor::zeros((1, h), xs.dtype(), xs.device())?;
            for &(ei, w) in picked {
                let scale = f64::from(w / sum) * self.scaling;
                t_out = (t_out + (self.experts[ei].forward(&t_in)? * scale)?)?;
            }
            acc = acc.slice_assign(&[tok..tok + 1, 0..h], &t_out)?;
        }
        let mut out = acc.reshape((b, s, h))?;
        if let Some(shared) = &self.shared {
            out = (out + shared.forward(xs)?)?;
        }
        Ok(out)
    }
}

enum Hy4Mlp {
    Dense(ClampedSwiGlu),
    Moe(Hy4Moe),
}

impl Hy4Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(d) => d.forward(xs),
            Self::Moe(m) => m.forward(xs),
        }
    }
}

struct Hy4Layer {
    input_layernorm: RmsNorm,
    attn: Hy4GatedMla,
    post_attention_layernorm: RmsNorm,
    mlp: Hy4Mlp,
    ihc_attn: Option<Hy4Ihc>,
    ihc_mlp: Option<Hy4Ihc>,
}

impl Hy4Layer {
    fn new(cfg: &Hy4Config, layer_idx: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let input_layernorm =
            RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?;
        let attn = Hy4GatedMla::new(cfg, layer_idx, vb.pp("self_attn"))?;
        let post_attention_layernorm = RmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("post_attention_layernorm"),
        )?;
        let mlp = if cfg.is_moe_layer(layer_idx) {
            Hy4Mlp::Moe(Hy4Moe::new(cfg, vb.pp("mlp"))?)
        } else {
            Hy4Mlp::Dense(ClampedSwiGlu::new(
                cfg.hidden_size,
                cfg.dense_intermediate_size(),
                None,
                cfg,
                vb.pp("mlp"),
            )?)
        };
        let (ihc_attn, ihc_mlp) = if cfg.enable_ihc {
            let hc = cfg.effective_hc_mult();
            (
                Some(Hy4Ihc::new(hc, vb.pp("ihc_attn"))?),
                Some(Hy4Ihc::new(hc, vb.pp("ihc_mlp"))?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            input_layernorm,
            attn,
            post_attention_layernorm,
            mlp,
            ihc_attn,
            ihc_mlp,
        })
    }

    fn forward(
        &self,
        streams: Tensor,
        dsa_shared: &DsaSharedState,
        kv_cache: &mut crate::kv_cache::KvCache,
    ) -> Result<Tensor> {
        let streams = if let Some(ihc) = &self.ihc_attn {
            let h = ihc.collapse(&streams)?;
            let delta =
                self.attn
                    .forward(&self.input_layernorm.forward(&h)?, dsa_shared, kv_cache)?;
            ihc.scatter_add(&streams, &delta)?
        } else {
            let delta = self.attn.forward(
                &self.input_layernorm.forward(&streams)?,
                dsa_shared,
                kv_cache,
            )?;
            (&streams + delta)?
        };
        if let Some(ihc) = &self.ihc_mlp {
            let h = ihc.collapse(&streams)?;
            let delta = self
                .mlp
                .forward(&self.post_attention_layernorm.forward(&h)?)?;
            ihc.scatter_add(&streams, &delta)
        } else {
            let delta = self
                .mlp
                .forward(&self.post_attention_layernorm.forward(&streams)?)?;
            &streams + delta
        }
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("input_layernorm").add(&self.input_layernorm);
        self.attn.residual_tensors(uvb.pp("self_attn"));
        uvb.pp("post_attention_layernorm")
            .add(&self.post_attention_layernorm);
        if let Some(ihc) = &self.ihc_attn {
            ihc.residual_tensors(uvb.pp("ihc_attn"));
        }
        if let Some(ihc) = &self.ihc_mlp {
            ihc.residual_tensors(uvb.pp("ihc_mlp"));
        }
    }
}

pub struct Hy4Model {
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<Hy4Layer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    hc_mult: usize,
    dsa_shared: DsaSharedState,
    dtype: DType,
    device: Device,
    cache: EitherCache,
    max_seq_len: usize,
    cfg: ModelConfigMetadata,
}

impl Hy4Model {
    pub fn new(
        cfg: &Hy4Config,
        vb: ShardedVarBuilder,
        _is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        _attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let vb_m = vb.pp("model");
        let embed_tokens = embedding(
            cfg.vocab_size,
            cfg.hidden_size,
            vb_m.pp("embed_tokens"),
            &cfg.quantization_config,
        )?;
        let vb_l = vb_m.pp("layers");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(Hy4Layer::new(cfg, i, vb_l.pp(i))?);
        }
        let norm = RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb_m.pp("norm"))?;
        let lm_head = ReplicatedLayer::new(
            cfg.hidden_size,
            cfg.vocab_size,
            &cfg.quantization_config,
            false,
            vb.pp("lm_head"),
        )?;
        let k_head_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            hc_mult: cfg.effective_hc_mult(),
            dsa_shared: DsaSharedState::default(),
            dtype: vb.dtype(),
            device: normal_loading_metadata.real_device,
            cache: EitherCache::Normal(NormalCache::new(
                cfg.num_hidden_layers,
                cfg.max_position_embeddings,
            )),
            max_seq_len: cfg.max_position_embeddings,
            cfg: ModelConfigMetadata {
                max_seq_len: cfg.max_position_embeddings,
                num_layers: cfg.num_hidden_layers,
                hidden_size: cfg.hidden_size,
                num_kv_heads: cfg.num_attention_heads,
                num_attn_heads: cfg.num_attention_heads,
                sliding_window: None,
                k_head_dim,
                v_head_dim: cfg.v_head_dim,
                kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
            },
        })
    }

    pub fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let mut xs = self.embed_tokens.embedding_forward(input_ids, self.dtype)?;
        let (b, s, h) = xs.dims3()?;
        if self.hc_mult > 1 {
            xs = xs
                .unsqueeze(2)?
                .expand((b, s, self.hc_mult, h))?
                .contiguous()?;
        }
        self.dsa_shared.set(DsaSharedSelection::Dense);
        let cache = &mut self.cache.normal().0;
        for (i, layer) in self.layers.iter().enumerate() {
            xs = layer.forward(xs, &self.dsa_shared, &mut cache[i])?;
        }
        if self.hc_mult > 1 {
            xs = xs.mean(2)?;
        }
        let xs = self.norm.forward(&xs)?;
        let xs = ctx.logits(&xs)?;
        ctx.lm_head(&*self.lm_head, &xs)
    }
}

fn causal_additive_mask(
    q_len: usize,
    k_len: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let offset = k_len.saturating_sub(q_len);
    let mut data = vec![f32::NEG_INFINITY; q_len * k_len];
    for r in 0..q_len {
        let q_pos = offset + r;
        for c in 0..=q_pos.min(k_len.saturating_sub(1)) {
            data[r * k_len + c] = 0.0;
        }
    }
    Tensor::from_vec(data, (1, 1, q_len, k_len), device)?.to_dtype(dtype)
}

impl crate::speculative::SpeculativeTargetMixin for Hy4Model {}

impl crate::model::BlockDiffusionMixin for Hy4Model {}

impl NormalModel for Hy4Model {
    fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        self.forward(input_ids, ctx)
    }

    fn cache(&self) -> &EitherCache {
        &self.cache
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    fn config(&self) -> &ModelConfigMetadata {
        &self.cfg
    }
}

impl IsqModel for Hy4Model {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_m = uvb.pp("model");
        uvb_m.pp("norm").add(&self.norm);
        for (i, layer) in self.layers.iter().enumerate() {
            layer.residual_tensors(uvb_m.pp("layers").pp(i));
        }
        uvb.to_safetensors()
    }
}

impl AnyMoeBaseModelMixin for Hy4Model {}
