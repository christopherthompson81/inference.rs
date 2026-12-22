//! OpenBMB MiniCPM 1 / 4 (`MiniCPMForCausalLM`) and MiniCPM3 (`MiniCPM3ForCausalLM`):
//! - MiniCPM 1/4: Llama-style GQA block with muP scalars (`scale_emb`, `scale_depth / sqrt(n)`,
//!   `dim_model_base / hidden_size`) and optional LongRoPE (`short_factor` / `long_factor`).
//! - MiniCPM3: DeepSeek-V2 style MLA (`q_lora_rank`, `kv_lora_rank`, nope/rope split) with
//!   dense SwiGLU FFN, muP scalars, and optional LongRoPE.

pub mod config;

use std::sync::Arc;

use inference_quant::{QuantMethod, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, Module, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, Sdpa, SdpaParams},
    kv_cache::{EitherCache, NormalCache},
    layers::{RmsNorm, embedding},
    model::{IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel},
    paged_attention::{AttentionImplementation, ModelConfigMetadata},
    utils::unvarbuilder::UnVarBuilder,
};

pub use config::MiniCpmConfig;

fn causal_mask(q_len: usize, k_len: usize, dtype: DType, device: &Device) -> Result<Tensor> {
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

fn apply_long_rope(
    xs: &Tensor,
    rope_theta: f64,
    factors: Option<&[f64]>,
    offset: usize,
) -> Result<Tensor> {
    let (_, _, s, d) = xs.dims4()?;
    let half = d / 2;
    let d_f64 = f64::from(u32::try_from(d).map_err(inference_tensor::Error::wrap)?);
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| {
            let idx = f64::from(u32::try_from(i * 2).expect("rope_dim fits u32"));
            let factor = factors.and_then(|f| f.get(i).copied()).unwrap_or(1.0);
            #[allow(clippy::cast_possible_truncation)]
            {
                (1.0 / (factor * rope_theta.powf(idx / d_f64))) as f32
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

struct SwiGluMlp {
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
}

impl SwiGluMlp {
    fn new(cfg: &MiniCpmConfig, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            gate_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.intermediate_size,
                &cfg.quantization_config,
                false,
                vb.pp("gate_proj"),
            )?,
            up_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.intermediate_size,
                &cfg.quantization_config,
                false,
                vb.pp("up_proj"),
            )?,
            down_proj: ReplicatedLayer::new(
                cfg.intermediate_size,
                cfg.hidden_size,
                &cfg.quantization_config,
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

struct MiniCpmAttn {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rope_theta: f64,
    scale: f32,
}

impl MiniCpmAttn {
    fn new(cfg: &MiniCpmConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let num_q_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.kv_heads();
        let head_dim = cfg.head_dim();
        let scale_f64 =
            1.0 / f64::from(u32::try_from(head_dim).map_err(inference_tensor::Error::wrap)?).sqrt();
        #[allow(clippy::cast_possible_truncation)]
        let scale = scale_f64 as f32;
        Ok(Self {
            q_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                num_q_heads * head_dim,
                &cfg.quantization_config,
                false,
                vb.pp("q_proj"),
            )?,
            k_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                num_kv_heads * head_dim,
                &cfg.quantization_config,
                false,
                vb.pp("k_proj"),
            )?,
            v_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                num_kv_heads * head_dim,
                &cfg.quantization_config,
                false,
                vb.pp("v_proj"),
            )?,
            o_proj: ReplicatedLayer::new(
                num_q_heads * head_dim,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                vb.pp("o_proj"),
            )?,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rope_theta: cfg.rope_theta,
            scale,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        factors: Option<&[f64]>,
        kv_cache: &mut crate::kv_cache::KvCache,
        offset: usize,
    ) -> Result<Tensor> {
        let (b, s, _) = xs.dims3()?;
        let q = self
            .q_proj
            .forward(xs)?
            .reshape((b, s, self.num_q_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = self
            .k_proj
            .forward(xs)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = self
            .v_proj
            .forward(xs)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let q = apply_long_rope(&q, self.rope_theta, factors, offset)?.contiguous()?;
        let k = apply_long_rope(&k, self.rope_theta, factors, offset)?.contiguous()?;
        let (k, v) = kv_cache.append(&k, &v)?;
        let k_len = k.dim(2)?;
        let mask = AttentionMask::Custom(causal_mask(s, k_len, q.dtype(), q.device())?);
        let params = SdpaParams {
            n_kv_groups: (self.num_q_heads / self.num_kv_heads).max(1),
            softcap: None,
            softmax_scale: self.scale,
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        let attn = Sdpa
            .run_attention(&q, &k, &v, &mask, None, &params)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.num_q_heads * self.head_dim))?;
        self.o_proj.forward(&attn)
    }
}

struct MiniCpmLayer {
    input_layernorm: RmsNorm,
    attn: MiniCpmAttn,
    post_attention_layernorm: RmsNorm,
    mlp: SwiGluMlp,
    res_scale: f64,
}

impl MiniCpmLayer {
    fn new(cfg: &MiniCpmConfig, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            input_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("input_layernorm"),
            )?,
            attn: MiniCpmAttn::new(cfg, vb.pp("self_attn"))?,
            post_attention_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            mlp: SwiGluMlp::new(cfg, vb.pp("mlp"))?,
            res_scale: cfg.residual_scale(),
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        factors: Option<&[f64]>,
        kv_cache: &mut crate::kv_cache::KvCache,
        offset: usize,
    ) -> Result<Tensor> {
        let a = (self.attn.forward(
            &self.input_layernorm.forward(xs)?,
            factors,
            kv_cache,
            offset,
        )? * self.res_scale)?;
        let h = (xs + a)?;
        let m = (self
            .mlp
            .forward(&self.post_attention_layernorm.forward(&h)?)?
            * self.res_scale)?;
        h + m
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("input_layernorm").add(&self.input_layernorm);
        uvb.pp("post_attention_layernorm")
            .add(&self.post_attention_layernorm);
    }
}

pub struct MiniCpmModel {
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<MiniCpmLayer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    scale_emb: f64,
    logit_scale: f64,
    cfg_raw: MiniCpmConfig,
    dtype: DType,
    device: Device,
    cache: EitherCache,
    max_seq_len: usize,
    cfg: ModelConfigMetadata,
}

impl MiniCpmModel {
    pub fn new(
        cfg: &MiniCpmConfig,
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
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(MiniCpmLayer::new(cfg, vb_m.pp("layers").pp(i))?);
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
            scale_emb: cfg.scale_emb,
            logit_scale: cfg.logit_scale(),
            cfg_raw: cfg.clone(),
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
                num_kv_heads: cfg.kv_heads(),
                num_attn_heads: cfg.num_attention_heads,
                sliding_window: None,
                k_head_dim: cfg.head_dim(),
                v_head_dim: cfg.head_dim(),
                kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
            },
        })
    }

    pub fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let s = input_ids.dim(1)?;
        let offset = ctx.seqlen_offsets()[0];
        let factors = self.cfg_raw.rope_factors(offset + s);
        let cache = &mut self.cache.normal().0;
        let mut xs =
            (self.embed_tokens.embedding_forward(input_ids, self.dtype)? * self.scale_emb)?;
        for (i, layer) in self.layers.iter().enumerate() {
            xs = layer.forward(&xs, factors, &mut cache[i], offset)?;
        }
        let xs = self.norm.forward(&xs)?;
        let xs = ctx.logits(&xs)?;
        let logits = ctx.lm_head(&*self.lm_head, &xs)?;
        logits * self.logit_scale
    }
}

impl crate::speculative::SpeculativeTargetMixin for MiniCpmModel {}
impl crate::model::BlockDiffusionMixin for MiniCpmModel {}

impl NormalModel for MiniCpmModel {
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

impl IsqModel for MiniCpmModel {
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

impl AnyMoeBaseModelMixin for MiniCpmModel {}

struct MiniCpm3Mla {
    q_a_proj: Arc<dyn QuantMethod>,
    q_a_layernorm: RmsNorm,
    q_b_proj: Arc<dyn QuantMethod>,
    kv_a_proj: Arc<dyn QuantMethod>,
    kv_a_layernorm: RmsNorm,
    kv_b_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    num_heads: usize,
    kv_lora_rank: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    rope_theta: f64,
    scale: f32,
}

impl MiniCpm3Mla {
    fn new(cfg: &MiniCpmConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let num_heads = cfg.num_attention_heads;
        let q_lora_rank = cfg.q_lora_rank.unwrap_or(cfg.hidden_size / 2);
        let kv_lora_rank = cfg.kv_lora_rank.unwrap_or(cfg.hidden_size / 4);
        let qk_nope_head_dim = cfg.qk_nope_head_dim.unwrap_or(cfg.head_dim() / 2);
        let qk_rope_head_dim = cfg.qk_rope_head_dim.unwrap_or(cfg.head_dim() / 2);
        let v_head_dim = cfg.v_head_dim.unwrap_or(cfg.head_dim());
        let q_head_dim = qk_nope_head_dim + qk_rope_head_dim;
        let scale_f64 = 1.0
            / f64::from(u32::try_from(q_head_dim).map_err(inference_tensor::Error::wrap)?).sqrt();
        #[allow(clippy::cast_possible_truncation)]
        let scale = scale_f64 as f32;
        Ok(Self {
            q_a_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                q_lora_rank,
                &cfg.quantization_config,
                false,
                vb.pp("q_a_proj"),
            )?,
            q_a_layernorm: RmsNorm::new(q_lora_rank, cfg.rms_norm_eps, vb.pp("q_a_layernorm"))?,
            q_b_proj: ReplicatedLayer::new(
                q_lora_rank,
                num_heads * q_head_dim,
                &cfg.quantization_config,
                false,
                vb.pp("q_b_proj"),
            )?,
            kv_a_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                kv_lora_rank + qk_rope_head_dim,
                &cfg.quantization_config,
                false,
                vb.pp("kv_a_proj_with_mqa"),
            )?,
            kv_a_layernorm: RmsNorm::new(kv_lora_rank, cfg.rms_norm_eps, vb.pp("kv_a_layernorm"))?,
            kv_b_proj: ReplicatedLayer::new(
                kv_lora_rank,
                num_heads * (qk_nope_head_dim + v_head_dim),
                &cfg.quantization_config,
                false,
                vb.pp("kv_b_proj"),
            )?,
            o_proj: ReplicatedLayer::new(
                num_heads * v_head_dim,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                vb.pp("o_proj"),
            )?,
            num_heads,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            rope_theta: cfg.rope_theta,
            scale,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        factors: Option<&[f64]>,
        kv_cache: &mut crate::kv_cache::KvCache,
        offset: usize,
    ) -> Result<Tensor> {
        let (b, s, _) = xs.dims3()?;
        let q_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim;
        let q_raw = self
            .q_b_proj
            .forward(&self.q_a_layernorm.forward(&self.q_a_proj.forward(xs)?)?)?
            .reshape((b, s, self.num_heads, q_head_dim))?
            .transpose(1, 2)?;
        let q_nope = q_raw.narrow(D::Minus1, 0, self.qk_nope_head_dim)?;
        let q_rope = apply_long_rope(
            &q_raw.narrow(D::Minus1, self.qk_nope_head_dim, self.qk_rope_head_dim)?,
            self.rope_theta,
            factors,
            offset,
        )?;
        let q = Tensor::cat(&[q_nope, q_rope], D::Minus1)?.contiguous()?;

        let kv_raw = self.kv_a_proj.forward(xs)?;
        let c_kv =
            self.kv_a_layernorm
                .forward(&kv_raw.narrow(D::Minus1, 0, self.kv_lora_rank)?)?;
        let k_rope = kv_raw
            .narrow(D::Minus1, self.kv_lora_rank, self.qk_rope_head_dim)?
            .unsqueeze(1)?
            .expand((b, self.num_heads, s, self.qk_rope_head_dim))?;
        let k_rope = apply_long_rope(&k_rope, self.rope_theta, factors, offset)?;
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

        let mask = AttentionMask::Custom(causal_mask(s, k_len, q.dtype(), q.device())?);
        let params = SdpaParams {
            n_kv_groups: 1,
            softcap: None,
            softmax_scale: self.scale,
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        let attn = Sdpa
            .run_attention(&q, &k, &v, &mask, None, &params)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.num_heads * self.v_head_dim))?;
        self.o_proj.forward(&attn)
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("q_a_layernorm").add(&self.q_a_layernorm);
        uvb.pp("kv_a_layernorm").add(&self.kv_a_layernorm);
    }
}

struct MiniCpm3Layer {
    input_layernorm: RmsNorm,
    attn: MiniCpm3Mla,
    post_attention_layernorm: RmsNorm,
    mlp: SwiGluMlp,
    res_scale: f64,
}

impl MiniCpm3Layer {
    fn new(cfg: &MiniCpmConfig, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            input_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("input_layernorm"),
            )?,
            attn: MiniCpm3Mla::new(cfg, vb.pp("self_attn"))?,
            post_attention_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            mlp: SwiGluMlp::new(cfg, vb.pp("mlp"))?,
            res_scale: cfg.residual_scale(),
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        factors: Option<&[f64]>,
        kv_cache: &mut crate::kv_cache::KvCache,
        offset: usize,
    ) -> Result<Tensor> {
        let a = (self.attn.forward(
            &self.input_layernorm.forward(xs)?,
            factors,
            kv_cache,
            offset,
        )? * self.res_scale)?;
        let h = (xs + a)?;
        let m = (self
            .mlp
            .forward(&self.post_attention_layernorm.forward(&h)?)?
            * self.res_scale)?;
        h + m
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("input_layernorm").add(&self.input_layernorm);
        self.attn.residual_tensors(uvb.pp("self_attn"));
        uvb.pp("post_attention_layernorm")
            .add(&self.post_attention_layernorm);
    }
}

pub struct MiniCpm3Model {
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<MiniCpm3Layer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    scale_emb: f64,
    logit_scale: f64,
    cfg_raw: MiniCpmConfig,
    dtype: DType,
    device: Device,
    cache: EitherCache,
    max_seq_len: usize,
    cfg: ModelConfigMetadata,
}

impl MiniCpm3Model {
    pub fn new(
        cfg: &MiniCpmConfig,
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
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(MiniCpm3Layer::new(cfg, vb_m.pp("layers").pp(i))?);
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
        let qk_dim = cfg.qk_nope_head_dim.unwrap_or(cfg.head_dim() / 2)
            + cfg.qk_rope_head_dim.unwrap_or(cfg.head_dim() / 2);
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            scale_emb: cfg.scale_emb,
            logit_scale: cfg.logit_scale(),
            cfg_raw: cfg.clone(),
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
                k_head_dim: qk_dim,
                v_head_dim: cfg.v_head_dim.unwrap_or(cfg.head_dim()),
                kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
            },
        })
    }

    pub fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let s = input_ids.dim(1)?;
        let offset = ctx.seqlen_offsets()[0];
        let factors = self.cfg_raw.rope_factors(offset + s);
        let cache = &mut self.cache.normal().0;
        let mut xs =
            (self.embed_tokens.embedding_forward(input_ids, self.dtype)? * self.scale_emb)?;
        for (i, layer) in self.layers.iter().enumerate() {
            xs = layer.forward(&xs, factors, &mut cache[i], offset)?;
        }
        let xs = self.norm.forward(&xs)?;
        let xs = ctx.logits(&xs)?;
        let logits = ctx.lm_head(&*self.lm_head, &xs)?;
        logits * self.logit_scale
    }
}

impl crate::speculative::SpeculativeTargetMixin for MiniCpm3Model {}
impl crate::model::BlockDiffusionMixin for MiniCpm3Model {}

impl NormalModel for MiniCpm3Model {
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

impl IsqModel for MiniCpm3Model {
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

impl AnyMoeBaseModelMixin for MiniCpm3Model {}
