//! Cohere Command R / R+ (`CohereForCausalLM`) and Command R7B / Command A (`Cohere2ForCausalLM`):
//! parallel residual block (attention and MLP share one bias-free LayerNorm output and add to
//! the residual), optional per-head q/k LayerNorm (`use_qk_norm`), adjacent-pair GPT-J RoPE,
//! Cohere2 interleaved sliding-window + global NoPE layers, tied embeddings, and `logit_scale`.

pub mod config;
pub mod vision;

use std::sync::Arc;

use inference_quant::{QuantMethod, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::nn::LayerNorm;
use inference_tensor::{D, DType, Device, IndexOp, Module, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, Sdpa, SdpaParams},
    kv_cache::{EitherCache, NormalCache},
    layers::embedding,
    model::{IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel},
    paged_attention::{AttentionImplementation, ModelConfigMetadata},
    utils::unvarbuilder::UnVarBuilder,
};

pub use config::CohereConfig;

fn layer_norm_no_bias(size: usize, eps: f64, vb: ShardedVarBuilder) -> Result<LayerNorm> {
    let weight = vb.get(size, "weight")?;
    Ok(LayerNorm::new_no_bias(weight, eps))
}

/// Applies adjacent-pair (GPT-J) RoPE to `xs` shaped `[b, heads, s, head_dim]`.
fn apply_gptj_rope(xs: &Tensor, rope_theta: f64, offset: usize) -> Result<Tensor> {
    let (b, h, s, d) = xs.dims4()?;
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
    let pairs = xs.reshape((b, h, s, half, 2))?;
    let x0 = pairs.narrow(D::Minus1, 0, 1)?.squeeze(D::Minus1)?;
    let x1 = pairs.narrow(D::Minus1, 1, 1)?.squeeze(D::Minus1)?;
    let r0 = (x0.broadcast_mul(&cos)? - x1.broadcast_mul(&sin)?)?;
    let r1 = (x0.broadcast_mul(&sin)? + x1.broadcast_mul(&cos)?)?;
    Tensor::stack(&[r0, r1], D::Minus1)?.reshape((b, h, s, d))
}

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

struct CohereAttention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    q_norm: Option<LayerNorm>,
    k_norm: Option<LayerNorm>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    use_rope: bool,
    rope_theta: f64,
    sliding_window: Option<usize>,
    scale: f32,
}

impl CohereAttention {
    fn new(
        cfg: &CohereConfig,
        layer_idx: usize,
        is_cohere2: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_kv_heads();
        let head_dim = cfg.head_dim();
        let q_out = num_heads * head_dim;
        let kv_out = num_kv_heads * head_dim;
        let scale_f64 =
            1.0 / f64::from(u32::try_from(head_dim).map_err(inference_tensor::Error::wrap)?).sqrt();
        #[allow(clippy::cast_possible_truncation)]
        let scale = scale_f64 as f32;
        let (q_norm, k_norm) = if cfg.use_qk_norm {
            (
                Some(layer_norm_no_bias(
                    head_dim,
                    cfg.layer_norm_eps,
                    vb.pp("q_norm"),
                )?),
                Some(layer_norm_no_bias(
                    head_dim,
                    cfg.layer_norm_eps,
                    vb.pp("k_norm"),
                )?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            q_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                q_out,
                &cfg.quantization_config,
                false,
                vb.pp("q_proj"),
            )?,
            k_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                kv_out,
                &cfg.quantization_config,
                false,
                vb.pp("k_proj"),
            )?,
            v_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                kv_out,
                &cfg.quantization_config,
                false,
                vb.pp("v_proj"),
            )?,
            o_proj: ReplicatedLayer::new(
                q_out,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                vb.pp("o_proj"),
            )?,
            q_norm,
            k_norm,
            num_heads,
            num_kv_heads,
            head_dim,
            use_rope: cfg.layer_uses_rope(layer_idx, is_cohere2),
            rope_theta: cfg.rope_theta,
            sliding_window: cfg.layer_sliding_window(layer_idx),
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
        let mut q = self
            .q_proj
            .forward(xs)?
            .reshape((b, s, self.num_heads, self.head_dim))?;
        let mut k = self
            .k_proj
            .forward(xs)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?;
        let v = self
            .v_proj
            .forward(xs)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        if let Some(qn) = &self.q_norm {
            q = qn.forward(&q)?;
        }
        if let Some(kn) = &self.k_norm {
            k = kn.forward(&k)?;
        }
        let mut q = q.transpose(1, 2)?.contiguous()?;
        let mut k = k.transpose(1, 2)?.contiguous()?;
        if self.use_rope {
            q = apply_gptj_rope(&q, self.rope_theta, offset)?;
            k = apply_gptj_rope(&k, self.rope_theta, offset)?;
        }
        let (k, v) = kv_cache.append(&k.contiguous()?, &v.contiguous()?)?;
        let k_len = k.dim(2)?;
        let mask = AttentionMask::Custom(causal_mask(
            s,
            k_len,
            self.sliding_window,
            q.dtype(),
            q.device(),
        )?);
        let sdpa_params = SdpaParams {
            n_kv_groups: self.num_heads / self.num_kv_heads,
            softcap: None,
            softmax_scale: self.scale,
            sliding_window: self.sliding_window,
            sinks: None,
            chunk: None,
        };
        let attn = Sdpa
            .run_attention(&q, &k, &v, &mask, None, &sdpa_params)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.num_heads * self.head_dim))?;
        self.o_proj.forward(&attn)
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        if let Some(qn) = &self.q_norm {
            uvb.pp("q_norm").add(qn);
        }
        if let Some(kn) = &self.k_norm {
            uvb.pp("k_norm").add(kn);
        }
    }
}

struct CohereMlp {
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
}

impl CohereMlp {
    fn new_sized(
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

struct Cohere2Moe {
    gate: Arc<dyn QuantMethod>,
    experts: Vec<CohereMlp>,
    shared: Option<CohereMlp>,
    top_k: usize,
    use_sigmoid: bool,
    norm_topk: bool,
    average_shared: bool,
}

impl Cohere2Moe {
    fn new(cfg: &CohereConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let gate = ReplicatedLayer::new(
            cfg.hidden_size,
            cfg.num_experts,
            &None,
            false,
            vb.pp("gate"),
        )?;
        let exp_inter = cfg.expert_intermediate_size();
        let mut experts = Vec::with_capacity(cfg.num_experts);
        for e in 0..cfg.num_experts {
            experts.push(CohereMlp::new_sized(
                cfg.hidden_size,
                exp_inter,
                &cfg.quantization_config,
                vb.pp("experts").pp(e),
            )?);
        }
        let shared = if cfg.num_shared_experts > 0 {
            Some(CohereMlp::new_sized(
                cfg.hidden_size,
                exp_inter * cfg.num_shared_experts,
                &cfg.quantization_config,
                vb.pp("shared_experts"),
            )?)
        } else {
            None
        };
        Ok(Self {
            gate,
            experts,
            shared,
            top_k: cfg.top_k.max(1).min(cfg.num_experts),
            use_sigmoid: cfg.expert_selection_fn != "softmax",
            norm_topk: cfg.norm_topk_prob,
            average_shared: cfg.averages_shared_expert(),
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, s, h) = xs.dims3()?;
        let flat = xs.reshape((b * s, h))?;
        let logits = self.gate.forward(&flat)?.to_dtype(DType::F32)?;
        let scores = if self.use_sigmoid {
            inference_tensor::nn::ops::sigmoid(&logits)?
        } else {
            inference_tensor::nn::ops::softmax_last_dim(&logits)?
        }
        .to_vec2::<f32>()?;
        let mut acc = Tensor::zeros((b * s, h), xs.dtype(), xs.device())?;
        for (tok, row) in scores.iter().enumerate() {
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
                let scale = f64::from(w / sum);
                t_out = (t_out + (self.experts[ei].forward(&t_in)? * scale)?)?;
            }
            acc = acc.slice_assign(&[tok..tok + 1, 0..h], &t_out)?;
        }
        let routed = acc.reshape((b, s, h))?;
        if let Some(shared) = &self.shared {
            let sum = (routed + shared.forward(xs)?)?;
            if self.average_shared {
                sum * 0.5
            } else {
                Ok(sum)
            }
        } else {
            Ok(routed)
        }
    }
}

enum CohereFfn {
    Dense(CohereMlp),
    Moe(Cohere2Moe),
}

impl CohereFfn {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(d) => d.forward(xs),
            Self::Moe(m) => m.forward(xs),
        }
    }
}

struct CohereLayer {
    input_layernorm: LayerNorm,
    attn: CohereAttention,
    mlp: CohereFfn,
}

impl CohereLayer {
    fn new(
        cfg: &CohereConfig,
        layer_idx: usize,
        is_cohere2: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let mlp = if cfg.is_moe_layer(layer_idx) {
            CohereFfn::Moe(Cohere2Moe::new(cfg, vb.pp("mlp"))?)
        } else {
            CohereFfn::Dense(CohereMlp::new_sized(
                cfg.hidden_size,
                cfg.dense_intermediate_size(),
                &cfg.quantization_config,
                vb.pp("mlp"),
            )?)
        };
        Ok(Self {
            input_layernorm: layer_norm_no_bias(
                cfg.hidden_size,
                cfg.layer_norm_eps,
                vb.pp("input_layernorm"),
            )?,
            attn: CohereAttention::new(cfg, layer_idx, is_cohere2, vb.pp("self_attn"))?,
            mlp,
        })
    }

    /// Parallel residual block: attention and MLP read the same LayerNorm output and add to `xs`.
    fn forward(
        &self,
        xs: &Tensor,
        kv_cache: &mut crate::kv_cache::KvCache,
        offset: usize,
    ) -> Result<Tensor> {
        let normed = self.input_layernorm.forward(xs)?;
        let attn_out = self.attn.forward(&normed, kv_cache, offset)?;
        let mlp_out = self.mlp.forward(&normed)?;
        (xs + attn_out)? + mlp_out
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("input_layernorm").add(&self.input_layernorm);
        self.attn.residual_tensors(uvb.pp("self_attn"));
    }
}

pub struct CohereModel {
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<CohereLayer>,
    norm: LayerNorm,
    lm_head: Arc<dyn QuantMethod>,
    logit_scale: f64,
    dtype: DType,
    device: Device,
    cache: EitherCache,
    max_seq_len: usize,
    cfg: ModelConfigMetadata,
}

impl CohereModel {
    pub fn new(
        cfg: &CohereConfig,
        vb: ShardedVarBuilder,
        is_cohere2: bool,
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
            layers.push(CohereLayer::new(cfg, i, is_cohere2, vb_l.pp(i))?);
        }
        let norm = layer_norm_no_bias(cfg.hidden_size, cfg.layer_norm_eps, vb_m.pp("norm"))?;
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
        let max_seq_len = cfg.max_seq_len();
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            logit_scale: cfg.logit_scale,
            dtype: vb.dtype(),
            device: normal_loading_metadata.real_device,
            cache: EitherCache::Normal(NormalCache::new(cfg.num_hidden_layers, max_seq_len)),
            max_seq_len,
            cfg: ModelConfigMetadata {
                max_seq_len,
                num_layers: cfg.num_hidden_layers,
                hidden_size: cfg.hidden_size,
                num_kv_heads: cfg.num_kv_heads(),
                num_attn_heads: cfg.num_attention_heads,
                sliding_window: cfg.sliding_window,
                k_head_dim: cfg.head_dim(),
                v_head_dim: cfg.head_dim(),
                kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
            },
        })
    }

    pub fn get_input_embeddings(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.embed_tokens.embedding_forward(input_ids, self.dtype)
    }

    pub fn forward_embeds(
        &self,
        embeds: Tensor,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let offset = ctx.seqlen_offsets()[0];
        let cache = &mut self.cache.normal().0;
        let mut xs = embeds;
        for (i, layer) in self.layers.iter().enumerate() {
            xs = layer.forward(&xs, &mut cache[i], offset)?;
        }
        let xs = self.norm.forward(&xs)?;
        let xs = ctx.logits(&xs)?;
        let logits = ctx.lm_head(&*self.lm_head, &xs)?;
        if (self.logit_scale - 1.0).abs() > f64::EPSILON {
            logits * self.logit_scale
        } else {
            Ok(logits)
        }
    }

    pub fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let xs = self.get_input_embeddings(input_ids)?;
        self.forward_embeds(xs, ctx)
    }
}

impl crate::speculative::SpeculativeTargetMixin for CohereModel {}

impl crate::model::BlockDiffusionMixin for CohereModel {}

impl NormalModel for CohereModel {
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

impl IsqModel for CohereModel {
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

impl AnyMoeBaseModelMixin for CohereModel {}
