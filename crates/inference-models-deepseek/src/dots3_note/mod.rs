//! rednote dots3-note (`Dots3NoteForCausalLM` / `Dots3NoteTextForCausalLM`):
//! dual-geometry MLA (full vs sliding-window layers with independent `kv_lora_rank`, head
//! count, and `rope_theta`), DSA lightning indexer on full-attention layers only, head-wise
//! sigmoid output gate, `k_rope_layernorm`, and sigmoid `noaux_tc` MoE (no grouped routing).

pub mod config;

use std::sync::Arc;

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

pub use config::Dots3NoteConfig;

fn causal_mask(
    q_len: usize,
    k_len: usize,
    window: Option<usize>,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let offset = k_len.saturating_sub(q_len);
    let mut data = vec![f32::NEG_INFINITY; q_len * k_len];
    for r in 0..q_len {
        let q_pos = offset + r;
        let start = window.map_or(0, |w| (q_pos + 1).saturating_sub(w));
        for c in start..=q_pos.min(k_len.saturating_sub(1)) {
            data[r * k_len + c] = 0.0;
        }
    }
    Tensor::from_vec(data, (1, 1, q_len, k_len), device)?.to_dtype(dtype)
}

fn apply_rope(xs: &Tensor, rope_theta: f64, offset: usize) -> Result<Tensor> {
    let (_, _, s, d) = xs.dims4()?;
    let half = d / 2;
    let d_f64 = f64::from(u32::try_from(d).map_err(inference_tensor::Error::wrap)?);
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| {
            let idx = f64::from(u32::try_from(i * 2).expect("rope_dim fits u32"));
            #[allow(clippy::cast_possible_truncation)]
            {
                (1.0 / rope_theta.powf(idx / d_f64)) as f32
            }
        })
        .collect();
    let mut cos = Vec::with_capacity(s * half);
    let mut sin = Vec::with_capacity(s * half);
    for pos in offset..(offset + s) {
        let p = f64::from(u32::try_from(pos).map_err(inference_tensor::Error::wrap)?);
        for &f in &inv_freq {
            let angle = p * f64::from(f);
            #[allow(clippy::cast_possible_truncation)]
            {
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
    }
    let cos = Tensor::from_vec(cos, (1, 1, s, half), xs.device())?.to_dtype(xs.dtype())?;
    let sin = Tensor::from_vec(sin, (1, 1, s, half), xs.device())?.to_dtype(xs.dtype())?;
    let x1 = xs.narrow(D::Minus1, 0, half)?;
    let x2 = xs.narrow(D::Minus1, half, half)?;
    let r1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
    let r2 = (x1.broadcast_mul(&sin)? + x2.broadcast_mul(&cos)?)?;
    Tensor::cat(&[r1, r2], D::Minus1)
}

/// Lightning indexer active on full-attention layers only.
struct Dots3DsaIndexer {
    wq: Arc<dyn QuantMethod>,
    wk: Arc<dyn QuantMethod>,
    index_n_heads: usize,
    index_head_dim: usize,
    index_topk: usize,
}

impl Dots3DsaIndexer {
    fn new(cfg: &Dots3NoteConfig, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            wq: ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.index_n_heads * cfg.index_head_dim,
                &cfg.quantization_config,
                false,
                vb.pp("wq"),
            )?,
            wk: ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.index_head_dim,
                &cfg.quantization_config,
                false,
                vb.pp("wk"),
            )?,
            index_n_heads: cfg.index_n_heads,
            index_head_dim: cfg.index_head_dim,
            index_topk: cfg.index_topk,
        })
    }

    fn sparse_causal_mask(&self, xs: &Tensor) -> Result<Option<Tensor>> {
        let (b, s, _) = xs.dims3()?;
        if s <= self.index_topk {
            return Ok(None);
        }
        let q = self
            .wq
            .forward(xs)?
            .reshape((b, s, self.index_n_heads, self.index_head_dim))?
            .mean(2)?;
        let k = self.wk.forward(xs)?;
        let scores = q.matmul(&k.transpose(1, 2)?)?.to_dtype(DType::F32)?;
        let rows = scores.to_vec3::<f32>()?;
        let mut mask = vec![f32::NEG_INFINITY; b * s * s];
        for (bi, b_rows) in rows.iter().enumerate() {
            for (r, row) in b_rows.iter().enumerate() {
                let mut cands: Vec<(usize, f32)> = row
                    .iter()
                    .enumerate()
                    .take(r + 1)
                    .map(|(c, &v)| (c, v))
                    .collect();
                cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                for &(c, _) in cands.iter().take(self.index_topk) {
                    mask[(bi * s + r) * s + c] = 0.0;
                }
            }
        }
        Ok(Some(
            Tensor::from_vec(mask, (b, 1, s, s), xs.device())?.to_dtype(xs.dtype())?,
        ))
    }
}

struct Dots3NoteMla {
    q_a_proj: Arc<dyn QuantMethod>,
    q_a_layernorm: RmsNorm,
    q_b_proj: Arc<dyn QuantMethod>,
    kv_a_proj: Arc<dyn QuantMethod>,
    kv_a_layernorm: RmsNorm,
    k_rope_layernorm: RmsNorm,
    kv_b_proj: Arc<dyn QuantMethod>,
    o_gate_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    indexer: Option<Dots3DsaIndexer>,
    num_heads: usize,
    q_head_dim: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    kv_lora_rank: usize,
    window: Option<usize>,
    rope_theta: f64,
    scale: f32,
}

impl Dots3NoteMla {
    fn new(cfg: &Dots3NoteConfig, layer_idx: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let num_heads = cfg.heads_for_layer(layer_idx);
        let kv_lora_rank = cfg.kv_lora_rank_for_layer(layer_idx);
        let q_head_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
        let q_out = num_heads * q_head_dim;
        let kv_out = kv_lora_rank + cfg.qk_rope_head_dim;
        let kv_b_out = num_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim);
        let o_in = num_heads * cfg.v_head_dim;
        let scale_f64 = 1.0
            / f64::from(u32::try_from(q_head_dim).map_err(inference_tensor::Error::wrap)?).sqrt();
        #[allow(clippy::cast_possible_truncation)]
        let scale = scale_f64 as f32;
        let is_sliding = cfg.is_sliding_layer(layer_idx);
        let indexer = if cfg.use_dsa && !is_sliding {
            Some(Dots3DsaIndexer::new(cfg, vb.pp("indexer"))?)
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
            kv_a_layernorm: RmsNorm::new(kv_lora_rank, cfg.rms_norm_eps, vb.pp("kv_a_layernorm"))?,
            k_rope_layernorm: RmsNorm::new(
                cfg.qk_rope_head_dim,
                cfg.rms_norm_eps,
                vb.pp("k_rope_layernorm"),
            )?,
            kv_b_proj: ReplicatedLayer::new(
                kv_lora_rank,
                kv_b_out,
                &cfg.quantization_config,
                false,
                vb.pp("kv_b_proj"),
            )?,
            o_gate_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                num_heads,
                &cfg.quantization_config,
                false,
                vb.pp("o_gate_proj"),
            )?,
            o_proj: ReplicatedLayer::new(
                o_in,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                vb.pp("o_proj"),
            )?,
            indexer,
            num_heads,
            q_head_dim,
            qk_nope_head_dim: cfg.qk_nope_head_dim,
            qk_rope_head_dim: cfg.qk_rope_head_dim,
            v_head_dim: cfg.v_head_dim,
            kv_lora_rank,
            window: cfg.window_for_layer(layer_idx),
            rope_theta: cfg.rope_theta_for_layer(layer_idx),
            scale,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        kv_cache: &mut crate::kv_cache::KvCache,
        offset: usize,
    ) -> Result<Tensor> {
        let (b, s, _) = xs.dims3()?;
        let q_raw = self
            .q_b_proj
            .forward(&self.q_a_layernorm.forward(&self.q_a_proj.forward(xs)?)?)?
            .reshape((b, s, self.num_heads, self.q_head_dim))?
            .transpose(1, 2)?;
        let q_nope = q_raw.narrow(D::Minus1, 0, self.qk_nope_head_dim)?;
        let q_rope = apply_rope(
            &q_raw.narrow(D::Minus1, self.qk_nope_head_dim, self.qk_rope_head_dim)?,
            self.rope_theta,
            offset,
        )?;
        let q = Tensor::cat(&[q_nope, q_rope], D::Minus1)?.contiguous()?;

        let kv_raw = self.kv_a_proj.forward(xs)?;
        let c_kv =
            self.kv_a_layernorm
                .forward(&kv_raw.narrow(D::Minus1, 0, self.kv_lora_rank)?)?;
        let k_rope = self
            .k_rope_layernorm
            .forward(&kv_raw.narrow(D::Minus1, self.kv_lora_rank, self.qk_rope_head_dim)?)?
            .unsqueeze(1)?
            .expand((b, self.num_heads, s, self.qk_rope_head_dim))?;
        let k_rope = apply_rope(&k_rope, self.rope_theta, offset)?;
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
            self.indexer
                .as_ref()
                .and_then(|idx| idx.sparse_causal_mask(xs).transpose())
        } else {
            None
        };
        let mask_tensor = match dsa_mask {
            Some(m) => m?,
            None => causal_mask(s, k_len, self.window, q.dtype(), q.device())?,
        };
        let mask = AttentionMask::Custom(mask_tensor);
        let sdpa_params = SdpaParams {
            n_kv_groups: 1,
            softcap: None,
            softmax_scale: self.scale,
            sliding_window: self.window,
            sinks: None,
            chunk: None,
        };
        let attn = Sdpa
            .run_attention(&q, &k, &v, &mask, None, &sdpa_params)?
            .transpose(1, 2)?
            .contiguous()?;
        let gate = inference_tensor::nn::ops::sigmoid(&self.o_gate_proj.forward(xs)?)?
            .reshape((b, s, self.num_heads, 1))?;
        let gated = attn
            .broadcast_mul(&gate)?
            .reshape((b, s, self.num_heads * self.v_head_dim))?;
        self.o_proj.forward(&gated)
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("q_a_layernorm").add(&self.q_a_layernorm);
        uvb.pp("kv_a_layernorm").add(&self.kv_a_layernorm);
        uvb.pp("k_rope_layernorm").add(&self.k_rope_layernorm);
    }
}

struct Dots3Mlp {
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
}

impl Dots3Mlp {
    fn new(
        hidden_size: usize,
        intermediate_size: usize,
        qcfg: &Option<inference_quant::QuantizedConfig>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            gate_proj: ReplicatedLayer::new(
                hidden_size,
                intermediate_size,
                qcfg,
                false,
                vb.pp("gate_proj"),
            )?,
            up_proj: ReplicatedLayer::new(
                hidden_size,
                intermediate_size,
                qcfg,
                false,
                vb.pp("up_proj"),
            )?,
            down_proj: ReplicatedLayer::new(
                intermediate_size,
                hidden_size,
                qcfg,
                false,
                vb.pp("down_proj"),
            )?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = (self.gate_proj.forward(xs)?.silu()? * self.up_proj.forward(xs)?)?;
        self.down_proj.forward(&h)
    }
}

struct Dots3Moe {
    gate: Arc<dyn QuantMethod>,
    bias: Option<Vec<f32>>,
    experts: Vec<Dots3Mlp>,
    shared: Option<Dots3Mlp>,
    top_k: usize,
    scaling: f64,
    norm_topk: bool,
}

impl Dots3Moe {
    fn new(cfg: &Dots3NoteConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let gate = ReplicatedLayer::new(
            cfg.hidden_size,
            cfg.n_routed_experts,
            &None,
            false,
            vb.pp("gate"),
        )?;
        let bias = if crate::layers::contains_tensor_or_weight_source(
            &vb.pp("gate"),
            "e_score_correction_bias",
        ) {
            Some(
                vb.pp("gate")
                    .set_dtype(DType::F32)
                    .get(cfg.n_routed_experts, "e_score_correction_bias")?
                    .to_vec1::<f32>()?,
            )
        } else {
            None
        };
        let exp_inter = cfg.expert_intermediate_size();
        let mut experts = Vec::with_capacity(cfg.n_routed_experts);
        for e in 0..cfg.n_routed_experts {
            experts.push(Dots3Mlp::new(
                cfg.hidden_size,
                exp_inter,
                &cfg.quantization_config,
                vb.pp("experts").pp(e),
            )?);
        }
        let shared = if cfg.n_shared_experts > 0 {
            Some(Dots3Mlp::new(
                cfg.hidden_size,
                exp_inter * cfg.n_shared_experts,
                &cfg.quantization_config,
                vb.pp("shared_experts"),
            )?)
        } else {
            None
        };
        Ok(Self {
            gate,
            bias,
            experts,
            shared,
            top_k: cfg.num_experts_per_tok.max(1).min(cfg.n_routed_experts),
            scaling: cfg.routed_scaling_factor,
            norm_topk: cfg.norm_topk_prob,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, s, h) = xs.dims3()?;
        let flat = xs.reshape((b * s, h))?;
        let logits = self.gate.forward(&flat)?.to_dtype(DType::F32)?;
        let raw_probs = inference_tensor::nn::ops::sigmoid(&logits)?.to_vec2::<f32>()?;
        let mut acc = Tensor::zeros((b * s, h), xs.dtype(), xs.device())?;
        for (tok, raw) in raw_probs.iter().enumerate() {
            let mut order: Vec<(usize, f32)> = raw
                .iter()
                .enumerate()
                .map(|(i, &r)| (i, r + self.bias.as_ref().map_or(0.0, |b| b[i])))
                .collect();
            order.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let picked = &order[..self.top_k];
            let sum: f32 = if self.norm_topk {
                picked
                    .iter()
                    .map(|&(ei, _)| raw[ei])
                    .sum::<f32>()
                    .max(1e-12)
            } else {
                1.0
            };
            let t_in = flat.i(tok)?.unsqueeze(0)?;
            let mut t_out = Tensor::zeros((1, h), xs.dtype(), xs.device())?;
            for &(ei, _) in picked {
                let scale = f64::from(raw[ei] / sum) * self.scaling;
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

enum Dots3Ffn {
    Dense(Dots3Mlp),
    Moe(Dots3Moe),
}

impl Dots3Ffn {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(d) => d.forward(xs),
            Self::Moe(m) => m.forward(xs),
        }
    }
}

struct Dots3Layer {
    input_layernorm: RmsNorm,
    attn: Dots3NoteMla,
    post_attention_layernorm: RmsNorm,
    mlp: Dots3Ffn,
}

impl Dots3Layer {
    fn new(cfg: &Dots3NoteConfig, layer_idx: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let mlp = if cfg.is_moe_layer(layer_idx) {
            Dots3Ffn::Moe(Dots3Moe::new(cfg, vb.pp("mlp"))?)
        } else {
            Dots3Ffn::Dense(Dots3Mlp::new(
                cfg.hidden_size,
                cfg.intermediate_size,
                &cfg.quantization_config,
                vb.pp("mlp"),
            )?)
        };
        Ok(Self {
            input_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("input_layernorm"),
            )?,
            attn: Dots3NoteMla::new(cfg, layer_idx, vb.pp("self_attn"))?,
            post_attention_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            mlp,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        kv_cache: &mut crate::kv_cache::KvCache,
        offset: usize,
    ) -> Result<Tensor> {
        let h = (xs
            + self
                .attn
                .forward(&self.input_layernorm.forward(xs)?, kv_cache, offset)?)?;
        &h + self
            .mlp
            .forward(&self.post_attention_layernorm.forward(&h)?)?
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("input_layernorm").add(&self.input_layernorm);
        self.attn.residual_tensors(uvb.pp("self_attn"));
        uvb.pp("post_attention_layernorm")
            .add(&self.post_attention_layernorm);
    }
}

pub struct Dots3NoteModel {
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<Dots3Layer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    dtype: DType,
    device: Device,
    cache: EitherCache,
    max_seq_len: usize,
    cfg: ModelConfigMetadata,
}

impl Dots3NoteModel {
    pub fn new(
        cfg: &Dots3NoteConfig,
        vb: ShardedVarBuilder,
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
            layers.push(Dots3Layer::new(cfg, i, vb_l.pp(i))?);
        }
        let norm = RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb_m.pp("norm"))?;
        let lm_head = if cfg.tie_word_embeddings {
            embed_tokens.clone()
        } else {
            ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.vocab_size,
                &cfg.quantization_config,
                false,
                vb.pp("lm_head"),
            )?
        };
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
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
                sliding_window: cfg.sliding_window,
                k_head_dim: cfg.qk_nope_head_dim + cfg.qk_rope_head_dim,
                v_head_dim: cfg.v_head_dim,
                kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
            },
        })
    }

    pub fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let offset = ctx.seqlen_offsets()[0];
        let cache = &mut self.cache.normal().0;
        let mut xs = self.embed_tokens.embedding_forward(input_ids, self.dtype)?;
        for (i, layer) in self.layers.iter().enumerate() {
            xs = layer.forward(&xs, &mut cache[i], offset)?;
        }
        let xs = self.norm.forward(&xs)?;
        let xs = ctx.logits(&xs)?;
        ctx.lm_head(&*self.lm_head, &xs)
    }
}

impl crate::speculative::SpeculativeTargetMixin for Dots3NoteModel {}

impl crate::model::BlockDiffusionMixin for Dots3NoteModel {}

impl NormalModel for Dots3NoteModel {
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

impl IsqModel for Dots3NoteModel {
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

impl AnyMoeBaseModelMixin for Dots3NoteModel {}
