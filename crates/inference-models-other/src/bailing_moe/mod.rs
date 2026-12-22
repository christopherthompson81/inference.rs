//! inclusionAI Ling / Bailing MoE v1 (`BailingMoeForCausalLM`), v2 (`BailingMoeV2ForCausalLM`),
//! and Sarvam MoE (`SarvamMoEForCausalLM`): fused `query_key_value`, optional QK-norm, partial
//! RoPE, optional L2-normalized `norm_head`, softmax or group-limited sigmoid routing with
//! expert bias (zero-centered at load time for Sarvam), shared experts, and dense prefix layers.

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

pub use config::BailingMoeConfig;

fn apply_partial_rope(
    xs: &Tensor,
    rope_theta: f64,
    partial_factor: f64,
    offset: usize,
) -> Result<Tensor> {
    let (_, _, s, d) = xs.dims4()?;
    let rotary_dim = {
        let d_f = f64::from(u32::try_from(d).map_err(inference_tensor::Error::wrap)?);
        let raw = (d_f * partial_factor.clamp(0.0, 1.0)).floor();
        #[allow(clippy::cast_possible_truncation)]
        let r = (raw as usize) & !1;
        r.min(d)
    };
    if rotary_dim == 0 {
        return Ok(xs.clone());
    }
    let half = rotary_dim / 2;
    let r_f64 = f64::from(u32::try_from(rotary_dim).map_err(inference_tensor::Error::wrap)?);
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| {
            let idx = f64::from(u32::try_from(i * 2).expect("rotary_dim fits u32"));
            #[allow(clippy::cast_possible_truncation)]
            {
                (1.0 / rope_theta.powf(idx / r_f64)) as f32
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
    let x_rot = xs.narrow(D::Minus1, 0, rotary_dim)?;
    let x1 = x_rot.narrow(D::Minus1, 0, half)?;
    let x2 = x_rot.narrow(D::Minus1, half, half)?;
    let r1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
    let r2 = (x1.broadcast_mul(&sin)? + x2.broadcast_mul(&cos)?)?;
    let rotated = Tensor::cat(&[r1, r2], D::Minus1)?;
    if rotary_dim == d {
        Ok(rotated)
    } else {
        let pass = xs.narrow(D::Minus1, rotary_dim, d - rotary_dim)?;
        Tensor::cat(&[rotated, pass], D::Minus1)
    }
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BailingVariant {
    V1,
    V2,
    Sarvam,
}

struct BailingAttention {
    qkv_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    q_norm: Option<RmsNorm>,
    k_norm: Option<RmsNorm>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rope_theta: f64,
    partial_rotary_factor: f64,
    scale: f32,
}

impl BailingAttention {
    fn new(cfg: &BailingMoeConfig, variant: BailingVariant, vb: ShardedVarBuilder) -> Result<Self> {
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_kv_heads();
        let head_dim = cfg.head_dim();
        let q_out = num_heads * head_dim;
        let kv_out = num_kv_heads * head_dim;
        let scale_f64 =
            1.0 / f64::from(u32::try_from(head_dim).map_err(inference_tensor::Error::wrap)?).sqrt();
        #[allow(clippy::cast_possible_truncation)]
        let scale = scale_f64 as f32;
        let use_qk =
            cfg.use_qk_norm || matches!(variant, BailingVariant::V2 | BailingVariant::Sarvam);
        let (q_norm, k_norm) = if use_qk {
            (
                Some(RmsNorm::new(
                    head_dim,
                    cfg.rms_norm_eps,
                    vb.pp("query_layernorm"),
                )?),
                Some(RmsNorm::new(
                    head_dim,
                    cfg.rms_norm_eps,
                    vb.pp("key_layernorm"),
                )?),
            )
        } else {
            (None, None)
        };
        let partial_rotary_factor = if variant == BailingVariant::Sarvam {
            1.0
        } else {
            cfg.partial_rotary_factor
        };
        Ok(Self {
            qkv_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                q_out + 2 * kv_out,
                &cfg.quantization_config,
                cfg.use_qkv_bias,
                vb.pp("query_key_value"),
            )?,
            o_proj: ReplicatedLayer::new(
                q_out,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                vb.pp("dense"),
            )?,
            q_norm,
            k_norm,
            num_heads,
            num_kv_heads,
            head_dim,
            rope_theta: cfg.rope_theta,
            partial_rotary_factor,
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
        let qkv = self.qkv_proj.forward(xs)?;
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let mut q =
            qkv.narrow(D::Minus1, 0, q_dim)?
                .reshape((b, s, self.num_heads, self.head_dim))?;
        let mut k = qkv.narrow(D::Minus1, q_dim, kv_dim)?.reshape((
            b,
            s,
            self.num_kv_heads,
            self.head_dim,
        ))?;
        let v = qkv
            .narrow(D::Minus1, q_dim + kv_dim, kv_dim)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        if let Some(qn) = &self.q_norm {
            q = qn.forward(&q)?;
        }
        if let Some(kn) = &self.k_norm {
            k = kn.forward(&k)?;
        }
        let q = apply_partial_rope(
            &q.transpose(1, 2)?.contiguous()?,
            self.rope_theta,
            self.partial_rotary_factor,
            offset,
        )?;
        let k = apply_partial_rope(
            &k.transpose(1, 2)?.contiguous()?,
            self.rope_theta,
            self.partial_rotary_factor,
            offset,
        )?;
        let (k, v) = kv_cache.append(&k.contiguous()?, &v.contiguous()?)?;
        let k_len = k.dim(2)?;
        let mask = AttentionMask::Custom(causal_mask(s, k_len, q.dtype(), q.device())?);
        let sdpa_params = SdpaParams {
            n_kv_groups: self.num_heads / self.num_kv_heads,
            softcap: None,
            softmax_scale: self.scale,
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        let attn = Sdpa
            .run_attention(&q, &k, &v, &mask, None, &sdpa_params)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, q_dim))?;
        self.o_proj.forward(&attn)
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        if let Some(qn) = &self.q_norm {
            uvb.pp("query_layernorm").add(qn);
        }
        if let Some(kn) = &self.k_norm {
            uvb.pp("key_layernorm").add(kn);
        }
    }
}

struct BailingMlp {
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
}

impl BailingMlp {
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

/// Softmax (v1) or group-limited sigmoid (v2 / Sarvam) MoE with optional zero-centered `expert_bias`.
struct BailingMoeBlock {
    gate: Arc<dyn QuantMethod>,
    expert_bias: Option<Vec<f32>>,
    experts: Vec<BailingMlp>,
    shared: Option<BailingMlp>,
    top_k: usize,
    use_sigmoid: bool,
    n_group: usize,
    topk_group: usize,
    scaling: f64,
    norm_topk: bool,
}

impl BailingMoeBlock {
    fn new(cfg: &BailingMoeConfig, variant: BailingVariant, vb: ShardedVarBuilder) -> Result<Self> {
        let gate = ReplicatedLayer::new(
            cfg.hidden_size,
            cfg.num_experts,
            &None,
            false,
            vb.pp("gate"),
        )?;
        let use_sigmoid = cfg.use_sigmoid_router
            || matches!(variant, BailingVariant::V2 | BailingVariant::Sarvam);
        let zero_mean = cfg.zero_mean_expert_bias || variant == BailingVariant::Sarvam;
        let expert_bias =
            if crate::layers::contains_tensor_or_weight_source(&vb.pp("gate"), "expert_bias") {
                let mut vals = vb
                    .pp("gate")
                    .set_dtype(DType::F32)
                    .get(cfg.num_experts, "expert_bias")?
                    .to_vec1::<f32>()?;
                if zero_mean && !vals.is_empty() {
                    #[allow(clippy::cast_precision_loss)]
                    let mean = vals.iter().sum::<f32>() / (vals.len() as f32);
                    for v in &mut vals {
                        *v -= mean;
                    }
                }
                Some(vals)
            } else {
                None
            };
        let exp_inter = cfg.expert_intermediate_size();
        let mut experts = Vec::with_capacity(cfg.num_experts);
        for e in 0..cfg.num_experts {
            experts.push(BailingMlp::new(
                cfg.hidden_size,
                exp_inter,
                &cfg.quantization_config,
                vb.pp("experts").pp(e),
            )?);
        }
        let shared = if cfg.num_shared_experts > 0 {
            Some(BailingMlp::new(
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
            expert_bias,
            experts,
            shared,
            top_k: cfg.top_k.max(1).min(cfg.num_experts),
            use_sigmoid,
            n_group: cfg.n_group.max(1),
            topk_group: cfg.topk_group.max(1),
            scaling: cfg.routed_scaling_factor,
            norm_topk: cfg.norm_topk_prob,
        })
    }

    fn select_experts(&self, raw: &[f32]) -> Vec<usize> {
        let n = raw.len();
        let biased: Vec<f32> = match &self.expert_bias {
            Some(bias) => raw.iter().zip(bias).map(|(r, b)| r + b).collect(),
            None => raw.to_vec(),
        };
        let n_group = self.n_group.min(n).max(1);
        let group_size = n / n_group;
        let allowed: Vec<usize> = if n_group > 1 && self.topk_group < n_group && group_size > 0 {
            let mut g_scores: Vec<(usize, f32)> = (0..n_group)
                .map(|g| {
                    let slice = &biased[g * group_size..(g + 1) * group_size];
                    let max_v = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    (g, max_v)
                })
                .collect();
            g_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let mut ids = Vec::with_capacity(self.topk_group * group_size);
            for &(g, _) in g_scores.iter().take(self.topk_group) {
                ids.extend(g * group_size..(g + 1) * group_size);
            }
            ids
        } else {
            (0..n).collect()
        };
        let mut candidates: Vec<(usize, f32)> =
            allowed.into_iter().map(|i| (i, biased[i])).collect();
        candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        candidates
            .into_iter()
            .take(self.top_k)
            .map(|(i, _)| i)
            .collect()
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, s, h) = xs.dims3()?;
        let flat = xs.reshape((b * s, h))?;
        let logits = self.gate.forward(&flat)?.to_dtype(DType::F32)?;
        let raw_probs = if self.use_sigmoid {
            inference_tensor::nn::ops::sigmoid(&logits)?
        } else {
            inference_tensor::nn::ops::softmax_last_dim(&logits)?
        }
        .to_vec2::<f32>()?;
        let mut acc = Tensor::zeros((b * s, h), xs.dtype(), xs.device())?;
        for (tok, raw) in raw_probs.iter().enumerate() {
            let picked = self.select_experts(raw);
            let sum: f32 = if self.norm_topk {
                picked.iter().map(|&ei| raw[ei]).sum::<f32>().max(1e-12)
            } else {
                1.0
            };
            let t_in = flat.i(tok)?.unsqueeze(0)?;
            let mut t_out = Tensor::zeros((1, h), xs.dtype(), xs.device())?;
            for &ei in &picked {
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

enum BailingFfn {
    Dense(BailingMlp),
    Moe(BailingMoeBlock),
}

impl BailingFfn {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(d) => d.forward(xs),
            Self::Moe(m) => m.forward(xs),
        }
    }
}

struct BailingLayer {
    input_layernorm: RmsNorm,
    attn: BailingAttention,
    post_attention_layernorm: RmsNorm,
    mlp: BailingFfn,
}

impl BailingLayer {
    fn new(
        cfg: &BailingMoeConfig,
        layer_idx: usize,
        variant: BailingVariant,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let mlp = if cfg.is_moe_layer(layer_idx) {
            BailingFfn::Moe(BailingMoeBlock::new(cfg, variant, vb.pp("mlp"))?)
        } else {
            BailingFfn::Dense(BailingMlp::new(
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
            attn: BailingAttention::new(cfg, variant, vb.pp("attention"))?,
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
        self.attn.residual_tensors(uvb.pp("attention"));
        uvb.pp("post_attention_layernorm")
            .add(&self.post_attention_layernorm);
    }
}

pub struct BailingMoeModel {
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<BailingLayer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    norm_head: bool,
    dtype: DType,
    device: Device,
    cache: EitherCache,
    max_seq_len: usize,
    cfg: ModelConfigMetadata,
}

impl BailingMoeModel {
    pub fn new(
        cfg: &BailingMoeConfig,
        vb: ShardedVarBuilder,
        variant: BailingVariant,
        normal_loading_metadata: NormalLoadingMetadata,
        _attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let vb_m = vb.pp("model");
        let embed_tokens = embedding(
            cfg.vocab_size,
            cfg.hidden_size,
            vb_m.pp("word_embeddings"),
            &cfg.quantization_config,
        )?;
        let vb_l = vb_m.pp("layers");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(BailingLayer::new(cfg, i, variant, vb_l.pp(i))?);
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
            norm_head: cfg.norm_head,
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
                num_kv_heads: cfg.num_kv_heads(),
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
        let mut xs = self.norm.forward(&xs)?;
        if self.norm_head {
            let norm = (xs.sqr()?.sum_keepdim(D::Minus1)?.sqrt()? + 1e-6)?;
            xs = xs.broadcast_div(&norm)?;
        }
        let xs = ctx.logits(&xs)?;
        ctx.lm_head(&*self.lm_head, &xs)
    }
}

impl crate::speculative::SpeculativeTargetMixin for BailingMoeModel {}

impl crate::model::BlockDiffusionMixin for BailingMoeModel {}

impl NormalModel for BailingMoeModel {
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

impl IsqModel for BailingMoeModel {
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

impl AnyMoeBaseModelMixin for BailingMoeModel {}
