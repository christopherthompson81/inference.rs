//! Shanghai AI Lab InternLM 2 / 2.5 (`InternLM2ForCausalLM`) and InternLM 3 (`InternLM3ForCausalLM`):
//! - InternLM2: Llama-shaped GQA decoder with renamed weights and per-KV-group fused `wqkv`
//!   laid out as `[num_kv_heads, q_per_kv + 2, head_dim, hidden]`.
//! - InternLM3: Llama layout with explicit `head_dim`, no biases, ignoring `rope_scaling`.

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

pub use config::InternLmConfig;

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

fn apply_rope(xs: &Tensor, rope_theta: f64, offset: usize) -> Result<Tensor> {
    let (_, _, s, d) = xs.dims4()?;
    let half = d / 2;
    let d_f64 = f64::from(u32::try_from(d).map_err(inference_tensor::Error::wrap)?);
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| {
            let idx = f64::from(u32::try_from(i * 2).expect("head_dim fits u32"));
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

#[allow(clippy::too_many_arguments)]
fn run_gqa_sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rope_theta: f64,
    kv_cache: &mut crate::kv_cache::KvCache,
    offset: usize,
) -> Result<Tensor> {
    let (b, _, s, _) = q.dims4()?;
    let q = apply_rope(q, rope_theta, offset)?.contiguous()?;
    let k = apply_rope(k, rope_theta, offset)?.contiguous()?;
    let v = v.contiguous()?;
    let (k, v) = kv_cache.append(&k, &v)?;
    let k_len = k.dim(2)?;
    let scale_f64 =
        1.0 / f64::from(u32::try_from(head_dim).map_err(inference_tensor::Error::wrap)?).sqrt();
    #[allow(clippy::cast_possible_truncation)]
    let scale = scale_f64 as f32;
    let mask = AttentionMask::Custom(causal_mask(s, k_len, q.dtype(), q.device())?);
    let params = SdpaParams {
        n_kv_groups: (num_q_heads / num_kv_heads).max(1),
        softcap: None,
        softmax_scale: scale,
        sliding_window: None,
        sinks: None,
        chunk: None,
    };
    Sdpa.run_attention(&q, &k, &v, &mask, None, &params)?
        .transpose(1, 2)?
        .contiguous()?
        .reshape((b, s, num_q_heads * head_dim))
}

struct SwiGluMlp {
    gate: Arc<dyn QuantMethod>,
    up: Arc<dyn QuantMethod>,
    down: Arc<dyn QuantMethod>,
}

impl SwiGluMlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = (self.gate.forward(xs)?.silu()? * self.up.forward(xs)?)?;
        self.down.forward(&h)
    }
}

struct InternLm2Attn {
    wqkv: Arc<dyn QuantMethod>,
    wo: Arc<dyn QuantMethod>,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rope_theta: f64,
}

impl InternLm2Attn {
    fn new(cfg: &InternLmConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let num_q_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.kv_heads();
        let head_dim = cfg.head_dim();
        let total = (num_q_heads + 2 * num_kv_heads) * head_dim;
        Ok(Self {
            wqkv: ReplicatedLayer::new(
                cfg.hidden_size,
                total,
                &cfg.quantization_config,
                cfg.bias,
                vb.pp("wqkv"),
            )?,
            wo: ReplicatedLayer::new(
                num_q_heads * head_dim,
                cfg.hidden_size,
                &cfg.quantization_config,
                cfg.bias,
                vb.pp("wo"),
            )?,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rope_theta: cfg.rope_theta,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        kv_cache: &mut crate::kv_cache::KvCache,
        offset: usize,
    ) -> Result<Tensor> {
        let (b, s, _) = xs.dims3()?;
        let g = self.num_kv_heads;
        let q_per_kv = self.num_q_heads / g;
        // wqkv is fused per KV group: [g, q_per_kv + 2, head_dim]
        let qkv = self
            .wqkv
            .forward(xs)?
            .reshape((b, s, g, q_per_kv + 2, self.head_dim))?;
        let q = qkv
            .narrow(3, 0, q_per_kv)?
            .reshape((b, s, self.num_q_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = qkv
            .narrow(3, q_per_kv, 1)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = qkv
            .narrow(3, q_per_kv + 1, 1)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let attn = run_gqa_sdpa(
            &q,
            &k,
            &v,
            self.num_q_heads,
            self.num_kv_heads,
            self.head_dim,
            self.rope_theta,
            kv_cache,
            offset,
        )?;
        self.wo.forward(&attn)
    }
}

struct InternLm2Layer {
    attention_norm: RmsNorm,
    attention: InternLm2Attn,
    ffn_norm: RmsNorm,
    feed_forward: SwiGluMlp,
}

impl InternLm2Layer {
    fn new(cfg: &InternLmConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let ff = vb.pp("feed_forward");
        Ok(Self {
            attention_norm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("attention_norm"),
            )?,
            attention: InternLm2Attn::new(cfg, vb.pp("attention"))?,
            ffn_norm: RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("ffn_norm"))?,
            feed_forward: SwiGluMlp {
                gate: ReplicatedLayer::new(
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    &cfg.quantization_config,
                    false,
                    ff.pp("w1"),
                )?,
                up: ReplicatedLayer::new(
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    &cfg.quantization_config,
                    false,
                    ff.pp("w3"),
                )?,
                down: ReplicatedLayer::new(
                    cfg.intermediate_size,
                    cfg.hidden_size,
                    &cfg.quantization_config,
                    false,
                    ff.pp("w2"),
                )?,
            },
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
                .attention
                .forward(&self.attention_norm.forward(xs)?, kv_cache, offset)?)?;
        &h + self.feed_forward.forward(&self.ffn_norm.forward(&h)?)?
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("attention_norm").add(&self.attention_norm);
        uvb.pp("ffn_norm").add(&self.ffn_norm);
    }
}

pub struct InternLm2Model {
    tok_embeddings: Arc<dyn QuantMethod>,
    layers: Vec<InternLm2Layer>,
    norm: RmsNorm,
    output: Arc<dyn QuantMethod>,
    dtype: DType,
    device: Device,
    cache: EitherCache,
    max_seq_len: usize,
    cfg: ModelConfigMetadata,
}

impl InternLm2Model {
    pub fn new(
        cfg: &InternLmConfig,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        _attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let vb_m = vb.pp("model");
        let tok_embeddings = embedding(
            cfg.vocab_size,
            cfg.hidden_size,
            vb_m.pp("tok_embeddings"),
            &cfg.quantization_config,
        )?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(InternLm2Layer::new(cfg, vb_m.pp("layers").pp(i))?);
        }
        let norm = RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb_m.pp("norm"))?;
        let output = if cfg.tie_word_embeddings {
            tok_embeddings.clone()
        } else {
            ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.vocab_size,
                &cfg.quantization_config,
                false,
                vb.pp("output"),
            )?
        };
        Ok(Self {
            tok_embeddings,
            layers,
            norm,
            output,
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

    pub fn get_input_embeddings(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.tok_embeddings.embedding_forward(input_ids, self.dtype)
    }

    pub fn forward_embeds(
        &self,
        mut xs: Tensor,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let offset = ctx.seqlen_offsets()[0];
        let cache = &mut self.cache.normal().0;
        for (i, layer) in self.layers.iter().enumerate() {
            xs = layer.forward(&xs, &mut cache[i], offset)?;
        }
        let xs = self.norm.forward(&xs)?;
        let xs = ctx.logits(&xs)?;
        ctx.lm_head(&*self.output, &xs)
    }

    pub fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let xs = self.get_input_embeddings(input_ids)?;
        self.forward_embeds(xs, ctx)
    }
}

impl crate::speculative::SpeculativeTargetMixin for InternLm2Model {}
impl crate::model::BlockDiffusionMixin for InternLm2Model {}

impl NormalModel for InternLm2Model {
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

impl IsqModel for InternLm2Model {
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

impl AnyMoeBaseModelMixin for InternLm2Model {}

struct InternLm3Attn {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rope_theta: f64,
}

impl InternLm3Attn {
    fn new(cfg: &InternLmConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let num_q_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.kv_heads();
        let head_dim = cfg.head_dim();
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
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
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
            .transpose(1, 2)?;
        let attn = run_gqa_sdpa(
            &q,
            &k,
            &v,
            self.num_q_heads,
            self.num_kv_heads,
            self.head_dim,
            self.rope_theta,
            kv_cache,
            offset,
        )?;
        self.o_proj.forward(&attn)
    }
}

struct InternLm3Layer {
    input_layernorm: RmsNorm,
    attn: InternLm3Attn,
    post_attention_layernorm: RmsNorm,
    mlp: SwiGluMlp,
}

impl InternLm3Layer {
    fn new(cfg: &InternLmConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let mlp = vb.pp("mlp");
        Ok(Self {
            input_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("input_layernorm"),
            )?,
            attn: InternLm3Attn::new(cfg, vb.pp("self_attn"))?,
            post_attention_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            mlp: SwiGluMlp {
                gate: ReplicatedLayer::new(
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    &cfg.quantization_config,
                    false,
                    mlp.pp("gate_proj"),
                )?,
                up: ReplicatedLayer::new(
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    &cfg.quantization_config,
                    false,
                    mlp.pp("up_proj"),
                )?,
                down: ReplicatedLayer::new(
                    cfg.intermediate_size,
                    cfg.hidden_size,
                    &cfg.quantization_config,
                    false,
                    mlp.pp("down_proj"),
                )?,
            },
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
        uvb.pp("post_attention_layernorm")
            .add(&self.post_attention_layernorm);
    }
}

pub struct InternLm3Model {
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<InternLm3Layer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    dtype: DType,
    device: Device,
    cache: EitherCache,
    max_seq_len: usize,
    cfg: ModelConfigMetadata,
}

impl InternLm3Model {
    pub fn new(
        cfg: &InternLmConfig,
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
            layers.push(InternLm3Layer::new(cfg, vb_m.pp("layers").pp(i))?);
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

impl crate::speculative::SpeculativeTargetMixin for InternLm3Model {}
impl crate::model::BlockDiffusionMixin for InternLm3Model {}

impl NormalModel for InternLm3Model {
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

impl IsqModel for InternLm3Model {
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

impl AnyMoeBaseModelMixin for InternLm3Model {}
