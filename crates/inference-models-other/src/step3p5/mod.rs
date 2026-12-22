//! StepFun Step 3.5 / 3.7 text decoder (`Step3p5ForCausalLM`):
//! hybrid full/sliding attention with per-layer head counts, `rope_theta`, and
//! `partial_rotary_factors`; head-wise sigmoid attention gate (`self_attn.g_proj`);
//! Q/K RMSNorm with optional zero-centered weights; sigmoid MoE with expert selection bias
//! and optional per-layer SwiGLU clamps (`swiglu_limits`, `swiglu_limits_shared`).

pub mod config;
pub mod vision;

use std::sync::Arc;

use inference_quant::{QuantMethod, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, IndexOp, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, Sdpa, SdpaParams},
    kv_cache::{EitherCache, NormalCache},
    layers::embedding,
    model::{IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel},
    paged_attention::{AttentionImplementation, ModelConfigMetadata},
    utils::unvarbuilder::UnVarBuilder,
};

pub use config::Step3p5Config;

/// RMSNorm supporting both standard (`w`) and zero-centered (`1 + w`) weight parameterization.
struct StepRmsNorm {
    weight: Tensor,
    eps: f64,
    zero_centered: bool,
}

impl StepRmsNorm {
    fn new(size: usize, eps: f64, zero_centered: bool, vb: ShardedVarBuilder) -> Result<Self> {
        let weight = vb.get(size, "weight")?;
        Ok(Self {
            weight,
            eps,
            zero_centered,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let dtype = xs.dtype();
        let x = xs.to_dtype(DType::F32)?;
        let mean_sq = x.sqr()?.mean_keepdim(D::Minus1)?;
        let inv_rms = (mean_sq + self.eps)?.sqrt()?.recip()?;
        let normed = x.broadcast_mul(&inv_rms)?;
        let w = if self.zero_centered {
            (self.weight.to_dtype(DType::F32)? + 1.0)?
        } else {
            self.weight.to_dtype(DType::F32)?
        };
        normed.broadcast_mul(&w)?.to_dtype(dtype)
    }

    fn residual_tensor(&self) -> Tensor {
        self.weight.clone()
    }
}

/// Applies partial half-split RoPE to the first `rotary_dim` channels of `xs` (`[b, h, s, d]`).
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

struct Step3p5Attention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    g_proj: Option<Arc<dyn QuantMethod>>,
    q_norm: StepRmsNorm,
    k_norm: StepRmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sliding_window: Option<usize>,
    rope_theta: f64,
    partial_rotary_factor: f64,
    scale: f32,
}

impl Step3p5Attention {
    fn new(cfg: &Step3p5Config, layer_idx: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let num_heads = cfg.num_heads_for_layer(layer_idx);
        let num_kv_heads = cfg.num_attention_groups;
        let head_dim = cfg.head_dim();
        let q_out = num_heads * head_dim;
        let kv_out = num_kv_heads * head_dim;
        let scale_f64 =
            1.0 / f64::from(u32::try_from(head_dim).map_err(inference_tensor::Error::wrap)?).sqrt();
        #[allow(clippy::cast_possible_truncation)]
        let scale = scale_f64 as f32;
        let g_proj = if cfg.use_head_wise_attn_gate {
            Some(ReplicatedLayer::new(
                cfg.hidden_size,
                num_heads,
                &cfg.quantization_config,
                false,
                vb.pp("g_proj"),
            )?)
        } else {
            None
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
            g_proj,
            q_norm: StepRmsNorm::new(
                head_dim,
                cfg.rms_norm_eps,
                cfg.zero_centered,
                vb.pp("q_norm"),
            )?,
            k_norm: StepRmsNorm::new(
                head_dim,
                cfg.rms_norm_eps,
                cfg.zero_centered,
                vb.pp("k_norm"),
            )?,
            num_heads,
            num_kv_heads,
            head_dim,
            sliding_window: cfg.sliding_window_for_layer(layer_idx),
            rope_theta: cfg.rope_theta_for_layer(layer_idx),
            partial_rotary_factor: cfg.partial_rotary_factor_for_layer(layer_idx),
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
        let q = self
            .q_norm
            .forward(
                &self
                    .q_proj
                    .forward(xs)?
                    .reshape((b, s, self.num_heads, self.head_dim))?,
            )?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_norm
            .forward(&self.k_proj.forward(xs)?.reshape((
                b,
                s,
                self.num_kv_heads,
                self.head_dim,
            ))?)?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(xs)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let q = apply_partial_rope(&q, self.rope_theta, self.partial_rotary_factor, offset)?;
        let k = apply_partial_rope(&k, self.rope_theta, self.partial_rotary_factor, offset)?;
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
        let mut attn = Sdpa
            .run_attention(&q, &k, &v, &mask, None, &sdpa_params)?
            .transpose(1, 2)?
            .contiguous()?;
        if let Some(g_proj) = &self.g_proj {
            let head_gate = inference_tensor::nn::ops::sigmoid(&g_proj.forward(xs)?)?.reshape((
                b,
                s,
                self.num_heads,
                1,
            ))?;
            attn = attn.broadcast_mul(&head_gate)?;
        }
        let attn = attn.reshape((b, s, self.num_heads * self.head_dim))?;
        self.o_proj.forward(&attn)
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("q_norm")
            .add_tensor("weight", self.q_norm.residual_tensor());
        uvb.pp("k_norm")
            .add_tensor("weight", self.k_norm.residual_tensor());
    }
}

struct StepSwiGlu {
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
    limit: Option<f64>,
}

impl StepSwiGlu {
    fn new(
        hidden_size: usize,
        intermediate_size: usize,
        limit: Option<f64>,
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

struct Step3p5Moe {
    gate: Arc<dyn QuantMethod>,
    bias: Option<Tensor>,
    experts: Vec<StepSwiGlu>,
    shared: Option<StepSwiGlu>,
    top_k: usize,
    scaling: f64,
    norm_topk: bool,
}

impl Step3p5Moe {
    fn new(cfg: &Step3p5Config, layer_idx: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let gate = ReplicatedLayer::new(
            cfg.hidden_size,
            cfg.moe_num_experts,
            &None,
            false,
            vb.pp("gate").set_dtype(DType::F32),
        )?;
        let bias = if crate::layers::contains_tensor_or_weight_source(
            &vb.pp("gate"),
            "e_score_correction_bias",
        ) {
            Some(
                vb.pp("gate")
                    .set_dtype(DType::F32)
                    .get(cfg.moe_num_experts, "e_score_correction_bias")?,
            )
        } else {
            None
        };
        let exp_inter = cfg.expert_intermediate_size();
        let limit = cfg.swiglu_limit_for_layer(layer_idx);
        let mut experts = Vec::with_capacity(cfg.moe_num_experts);
        for e in 0..cfg.moe_num_experts {
            experts.push(StepSwiGlu::new(
                cfg.hidden_size,
                exp_inter,
                limit,
                &cfg.quantization_config,
                vb.pp("experts").pp(e),
            )?);
        }
        let shared = if cfg.moe_num_shared_experts > 0 {
            Some(StepSwiGlu::new(
                cfg.hidden_size,
                cfg.shared_intermediate_size(),
                cfg.swiglu_limit_shared_for_layer(layer_idx),
                &cfg.quantization_config,
                vb.pp("share_expert"),
            )?)
        } else {
            None
        };
        Ok(Self {
            gate,
            bias,
            experts,
            shared,
            top_k: cfg.moe_top_k.max(1).min(cfg.moe_num_experts),
            scaling: cfg.moe_router_scaling_factor,
            norm_topk: cfg.norm_topk_prob,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, s, h) = xs.dims3()?;
        let flat = xs.reshape((b * s, h))?;
        let logits = self.gate.forward(&flat.to_dtype(DType::F32)?)?;
        let raw_probs = inference_tensor::nn::ops::sigmoid(&logits)?;
        let selection_scores = if let Some(bias) = &self.bias {
            raw_probs.broadcast_add(&bias.unsqueeze(0)?)?
        } else {
            raw_probs.clone()
        };
        let raw_rows = raw_probs.to_vec2::<f32>()?;
        let sel_rows = selection_scores.to_vec2::<f32>()?;
        let mut acc = Tensor::zeros((b * s, h), xs.dtype(), xs.device())?;
        for (tok, (raw, sel)) in raw_rows.iter().zip(&sel_rows).enumerate() {
            let mut order: Vec<(usize, f32)> = sel.iter().copied().enumerate().collect();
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

enum Step3p5Ffn {
    Dense(StepSwiGlu),
    Moe(Step3p5Moe),
}

impl Step3p5Ffn {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(d) => d.forward(xs),
            Self::Moe(m) => m.forward(xs),
        }
    }
}

struct Step3p5Layer {
    input_layernorm: StepRmsNorm,
    attn: Step3p5Attention,
    post_attention_layernorm: StepRmsNorm,
    mlp: Step3p5Ffn,
}

impl Step3p5Layer {
    fn new(cfg: &Step3p5Config, layer_idx: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let mlp = if cfg.is_moe_layer(layer_idx) {
            Step3p5Ffn::Moe(Step3p5Moe::new(cfg, layer_idx, vb.pp("moe"))?)
        } else {
            Step3p5Ffn::Dense(StepSwiGlu::new(
                cfg.hidden_size,
                cfg.intermediate_size,
                None,
                &cfg.quantization_config,
                vb.pp("mlp"),
            )?)
        };
        Ok(Self {
            input_layernorm: StepRmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                cfg.zero_centered,
                vb.pp("input_layernorm"),
            )?,
            attn: Step3p5Attention::new(cfg, layer_idx, vb.pp("self_attn"))?,
            post_attention_layernorm: StepRmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                cfg.zero_centered,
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
        uvb.pp("input_layernorm")
            .add_tensor("weight", self.input_layernorm.residual_tensor());
        self.attn.residual_tensors(uvb.pp("self_attn"));
        uvb.pp("post_attention_layernorm")
            .add_tensor("weight", self.post_attention_layernorm.residual_tensor());
    }
}

pub struct Step3p5Model {
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<Step3p5Layer>,
    norm: StepRmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    dtype: DType,
    device: Device,
    cache: EitherCache,
    max_seq_len: usize,
    cfg: ModelConfigMetadata,
}

impl Step3p5Model {
    pub fn new(
        cfg: &Step3p5Config,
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
            layers.push(Step3p5Layer::new(cfg, i, vb_l.pp(i))?);
        }
        let norm = StepRmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            cfg.zero_centered,
            vb_m.pp("norm"),
        )?;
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
                num_kv_heads: cfg.num_attention_groups,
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
        ctx.lm_head(&*self.lm_head, &xs)
    }

    pub fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let xs = self.get_input_embeddings(input_ids)?;
        self.forward_embeds(xs, ctx)
    }
}

impl crate::speculative::SpeculativeTargetMixin for Step3p5Model {}

impl crate::model::BlockDiffusionMixin for Step3p5Model {}

impl NormalModel for Step3p5Model {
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

impl IsqModel for Step3p5Model {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_m = uvb.pp("model");
        uvb_m
            .pp("norm")
            .add_tensor("weight", self.norm.residual_tensor());
        for (i, layer) in self.layers.iter().enumerate() {
            layer.residual_tensors(uvb_m.pp("layers").pp(i));
        }
        uvb.to_safetensors()
    }
}

impl AnyMoeBaseModelMixin for Step3p5Model {}
