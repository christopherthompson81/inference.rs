//! Xiaomi MiMo V2 (`MiMoV2FlashForCausalLM` / `MiMoV2ForCausalLM`):
//! hybrid full/sliding-window GQA per `hybrid_layer_pattern` with asymmetric head dims
//! (Q/K vs V), partial rotary, optional `attention_value_scale`, fused `qkv_proj` (V2.5)
//! or split `q_proj`/`k_proj`/`v_proj` (V2-Flash), learned per-head attention sinks on SWA
//! layers, and sigmoid `noaux_tc` MoE.

pub mod audio;
pub mod config;
pub mod multimodal;
pub mod vision;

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

pub use config::MimoV2Config;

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

fn apply_partial_rope(
    xs: &Tensor,
    rotary_dim: usize,
    rope_theta: f64,
    offset: usize,
) -> Result<Tensor> {
    let (_, _, s, d) = xs.dims4()?;
    if rotary_dim == 0 || rotary_dim > d {
        return Ok(xs.clone());
    }
    let half = rotary_dim / 2;
    let rd_f64 = f64::from(u32::try_from(rotary_dim).map_err(inference_tensor::Error::wrap)?);
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| {
            let idx = f64::from(u32::try_from(i * 2).expect("rope_dim fits u32"));
            #[allow(clippy::cast_possible_truncation)]
            {
                (1.0 / rope_theta.powf(idx / rd_f64)) as f32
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
    let rot = xs.narrow(D::Minus1, 0, rotary_dim)?;
    let x1 = rot.narrow(D::Minus1, 0, half)?;
    let x2 = rot.narrow(D::Minus1, half, half)?;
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

enum QkvProj {
    Split {
        q_proj: Arc<dyn QuantMethod>,
        k_proj: Arc<dyn QuantMethod>,
        v_proj: Arc<dyn QuantMethod>,
    },
    Fused(Arc<dyn QuantMethod>),
}

struct MimoV2Attention {
    qkv: QkvProj,
    o_proj: Arc<dyn QuantMethod>,
    sinks: Option<Tensor>,
    num_q_heads: usize,
    num_kv_heads: usize,
    qk_head_dim: usize,
    v_head_dim: usize,
    rotary_dim: usize,
    rope_theta: f64,
    window: Option<usize>,
    scale: f32,
    value_scale: Option<f64>,
}

impl MimoV2Attention {
    fn new(cfg: &MimoV2Config, layer_idx: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let num_q_heads = cfg.num_q_heads(layer_idx);
        let num_kv_heads = cfg.num_kv_heads(layer_idx);
        let qk_head_dim = cfg.qk_head_dim(layer_idx);
        let v_head_dim = cfg.v_head_dim_for_layer(layer_idx);
        let q_out = num_q_heads * qk_head_dim;
        let k_out = num_kv_heads * qk_head_dim;
        let v_out = num_kv_heads * v_head_dim;

        let qkv = if crate::layers::contains_tensor_or_weight_source(&vb.pp("qkv_proj"), "weight") {
            QkvProj::Fused(ReplicatedLayer::new(
                cfg.hidden_size,
                q_out + k_out + v_out,
                &cfg.quantization_config,
                cfg.attention_bias,
                vb.pp("qkv_proj"),
            )?)
        } else {
            QkvProj::Split {
                q_proj: ReplicatedLayer::new(
                    cfg.hidden_size,
                    q_out,
                    &cfg.quantization_config,
                    cfg.attention_bias,
                    vb.pp("q_proj"),
                )?,
                k_proj: ReplicatedLayer::new(
                    cfg.hidden_size,
                    k_out,
                    &cfg.quantization_config,
                    cfg.attention_bias,
                    vb.pp("k_proj"),
                )?,
                v_proj: ReplicatedLayer::new(
                    cfg.hidden_size,
                    v_out,
                    &cfg.quantization_config,
                    cfg.attention_bias,
                    vb.pp("v_proj"),
                )?,
            }
        };

        let o_proj = ReplicatedLayer::new(
            num_q_heads * v_head_dim,
            cfg.hidden_size,
            &cfg.quantization_config,
            cfg.attention_bias,
            vb.pp("o_proj"),
        )?;

        let sinks = if cfg.is_swa_layer(layer_idx)
            && crate::layers::contains_tensor_or_weight_source(&vb, "attention_sinks")
        {
            Some(
                vb.set_dtype(DType::F32)
                    .get(num_q_heads, "attention_sinks")?,
            )
        } else {
            None
        };

        let scale_f64 = 1.0
            / f64::from(u32::try_from(qk_head_dim).map_err(inference_tensor::Error::wrap)?).sqrt();
        #[allow(clippy::cast_possible_truncation)]
        let scale = scale_f64 as f32;

        Ok(Self {
            qkv,
            o_proj,
            sinks,
            num_q_heads,
            num_kv_heads,
            qk_head_dim,
            v_head_dim,
            rotary_dim: cfg.rotary_dim_for_layer(layer_idx),
            rope_theta: cfg.rope_theta_for_layer(layer_idx),
            window: cfg.window_for_layer(layer_idx),
            scale,
            value_scale: cfg.attention_value_scale,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        kv_cache: &mut crate::kv_cache::KvCache,
        offset: usize,
    ) -> Result<Tensor> {
        let (b, s, _) = xs.dims3()?;
        let q_out = self.num_q_heads * self.qk_head_dim;
        let k_out = self.num_kv_heads * self.qk_head_dim;
        let v_out = self.num_kv_heads * self.v_head_dim;

        let (q, k, v) = match &self.qkv {
            QkvProj::Split {
                q_proj,
                k_proj,
                v_proj,
            } => (
                q_proj.forward(xs)?,
                k_proj.forward(xs)?,
                v_proj.forward(xs)?,
            ),
            QkvProj::Fused(qkv_proj) => {
                let fused = qkv_proj.forward(xs)?;
                (
                    fused.narrow(D::Minus1, 0, q_out)?,
                    fused.narrow(D::Minus1, q_out, k_out)?,
                    fused.narrow(D::Minus1, q_out + k_out, v_out)?,
                )
            }
        };

        let q = q
            .reshape((b, s, self.num_q_heads, self.qk_head_dim))?
            .transpose(1, 2)?;
        let k = k
            .reshape((b, s, self.num_kv_heads, self.qk_head_dim))?
            .transpose(1, 2)?;
        let v = v
            .reshape((b, s, self.num_kv_heads, self.v_head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = apply_partial_rope(&q, self.rotary_dim, self.rope_theta, offset)?.contiguous()?;
        let k = apply_partial_rope(&k, self.rotary_dim, self.rope_theta, offset)?.contiguous()?;
        let (k, v) = kv_cache.append(&k, &v)?;
        let k_len = k.dim(2)?;

        let mask_tensor = causal_mask(s, k_len, self.window, q.dtype(), q.device())?;
        let mask = AttentionMask::Custom(mask_tensor);
        let n_kv_groups = (self.num_q_heads / self.num_kv_heads).max(1);
        let sdpa_params = SdpaParams {
            n_kv_groups,
            softcap: None,
            softmax_scale: self.scale,
            sliding_window: self.window,
            sinks: self.sinks.clone(),
            chunk: None,
        };
        let mut attn = Sdpa
            .run_attention(&q, &k, &v, &mask, None, &sdpa_params)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.num_q_heads * self.v_head_dim))?;
        if let Some(vs) = self.value_scale {
            attn = (attn * vs)?;
        }
        self.o_proj.forward(&attn)
    }
}

struct MimoV2Mlp {
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
}

impl MimoV2Mlp {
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

struct MimoV2Moe {
    gate: Arc<dyn QuantMethod>,
    bias: Option<Vec<f32>>,
    experts: Vec<MimoV2Mlp>,
    shared: Option<MimoV2Mlp>,
    top_k: usize,
    scaling: f64,
    norm_topk: bool,
    n_group: Option<usize>,
    topk_group: Option<usize>,
}

impl MimoV2Moe {
    fn new(cfg: &MimoV2Config, vb: ShardedVarBuilder) -> Result<Self> {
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
            experts.push(MimoV2Mlp::new(
                cfg.hidden_size,
                exp_inter,
                &cfg.quantization_config,
                vb.pp("experts").pp(e),
            )?);
        }
        let shared = if cfg.n_shared_experts > 0 {
            Some(MimoV2Mlp::new(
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
            n_group: cfg.n_group,
            topk_group: cfg.topk_group,
        })
    }

    fn select_experts(&self, raw: &[f32]) -> Vec<usize> {
        let scores: Vec<f32> = raw
            .iter()
            .enumerate()
            .map(|(i, &r)| r + self.bias.as_ref().map_or(0.0, |b| b[i]))
            .collect();
        let mut candidates: Vec<(usize, f32)> = match (self.n_group, self.topk_group) {
            (Some(ng), Some(kg))
                if ng > 1 && kg > 0 && kg < ng && scores.len().is_multiple_of(ng) =>
            {
                let gsize = scores.len() / ng;
                let mut gscores: Vec<(usize, f32)> = (0..ng)
                    .map(|g| {
                        let slice = &scores[g * gsize..(g + 1) * gsize];
                        let mut sorted = slice.to_vec();
                        sorted
                            .sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                        let gs: f32 = sorted.iter().take(2).sum();
                        (g, gs)
                    })
                    .collect();
                gscores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                gscores
                    .into_iter()
                    .take(kg)
                    .flat_map(|(g, _)| (g * gsize..(g + 1) * gsize).map(|i| (i, scores[i])))
                    .collect()
            }
            _ => scores.iter().copied().enumerate().collect(),
        };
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
        let raw_probs = inference_tensor::nn::ops::sigmoid(&logits)?.to_vec2::<f32>()?;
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

enum MimoV2Ffn {
    Dense(MimoV2Mlp),
    Moe(MimoV2Moe),
}

impl MimoV2Ffn {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(d) => d.forward(xs),
            Self::Moe(m) => m.forward(xs),
        }
    }
}

struct MimoV2Layer {
    input_layernorm: RmsNorm,
    attn: MimoV2Attention,
    post_attention_layernorm: RmsNorm,
    mlp: MimoV2Ffn,
}

impl MimoV2Layer {
    fn new(cfg: &MimoV2Config, layer_idx: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let mlp = if cfg.is_moe_layer(layer_idx) {
            MimoV2Ffn::Moe(MimoV2Moe::new(cfg, vb.pp("mlp"))?)
        } else {
            MimoV2Ffn::Dense(MimoV2Mlp::new(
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
            attn: MimoV2Attention::new(cfg, layer_idx, vb.pp("self_attn"))?,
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
        uvb.pp("post_attention_layernorm")
            .add(&self.post_attention_layernorm);
    }
}

struct MimoV2MtpLayer {
    enorm: RmsNorm,
    hnorm: RmsNorm,
    eh_proj: Arc<dyn QuantMethod>,
    layer: MimoV2Layer,
    shared_head_norm: RmsNorm,
}

impl MimoV2MtpLayer {
    fn new(cfg: &MimoV2Config, layer_idx: usize, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            enorm: RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("enorm"))?,
            hnorm: RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("hnorm"))?,
            eh_proj: ReplicatedLayer::new(
                cfg.hidden_size * 2,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                vb.pp("eh_proj"),
            )?,
            layer: MimoV2Layer::new(cfg, layer_idx, vb.pp("mtp_block"))?,
            shared_head_norm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("shared_head").pp("norm"),
            )?,
        })
    }

    fn forward(&self, token_embeds: &Tensor, hidden: &Tensor) -> Result<Tensor> {
        let e = self.enorm.forward(token_embeds)?;
        let h = self.hnorm.forward(hidden)?;
        let fused = self.eh_proj.forward(&Tensor::cat(&[e, h], D::Minus1)?)?;
        let mtp_cache = EitherCache::Normal(NormalCache::new(1, fused.dim(1)?));
        let out = self
            .layer
            .forward(&fused, &mut mtp_cache.normal().0[0], 0)?;
        self.shared_head_norm.forward(&out)
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("enorm").add(&self.enorm);
        uvb.pp("hnorm").add(&self.hnorm);
        self.layer.residual_tensors(uvb.pp("mtp_block"));
        uvb.pp("shared_head").pp("norm").add(&self.shared_head_norm);
    }
}

pub struct MimoV2Model {
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<MimoV2Layer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    mtp_layers: Vec<MimoV2MtpLayer>,
    dtype: DType,
    device: Device,
    cache: EitherCache,
    max_seq_len: usize,
    cfg: ModelConfigMetadata,
}

impl MimoV2Model {
    pub fn new(
        cfg: &MimoV2Config,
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
            layers.push(MimoV2Layer::new(cfg, i, vb_l.pp(i))?);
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
        // Discover MTP layers under model.mtp.layers.{0,1,2,...} even when undeclared in config.
        let mut mtp_layers = Vec::new();
        let vb_mtp = vb_m.pp("mtp").pp("layers");
        let max_probe = cfg.num_nextn_predict_layers.max(8);
        for i in 0..max_probe {
            let vb_i = vb_mtp.pp(i);
            if !crate::layers::contains_tensor_or_weight_source(&vb_i.pp("eh_proj"), "weight") {
                break;
            }
            mtp_layers.push(MimoV2MtpLayer::new(cfg, cfg.num_hidden_layers + i, vb_i)?);
        }
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            mtp_layers,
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
                num_kv_heads: cfg.num_key_value_heads,
                num_attn_heads: cfg.num_attention_heads,
                sliding_window: cfg.sliding_window_size,
                k_head_dim: cfg.head_dim,
                v_head_dim: cfg.v_head_dim.unwrap_or(cfg.head_dim),
                kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
            },
        })
    }

    pub fn num_mtp_layers(&self) -> usize {
        self.mtp_layers.len()
    }

    pub fn get_input_embeddings(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.embed_tokens.embedding_forward(input_ids, self.dtype)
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
        ctx.lm_head(&*self.lm_head, &xs)
    }

    pub fn forward_mtp(
        &self,
        layer_idx: usize,
        token_ids: &Tensor,
        hidden: &Tensor,
    ) -> Result<Tensor> {
        let mtp = self.mtp_layers.get(layer_idx).ok_or_else(|| {
            inference_tensor::Error::msg(format!("MTP layer {layer_idx} missing"))
        })?;
        let embeds = self.get_input_embeddings(token_ids)?;
        let h = mtp.forward(&embeds, hidden)?;
        self.lm_head.forward(&h)
    }

    pub fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let xs = self.get_input_embeddings(input_ids)?;
        self.forward_embeds(xs, ctx)
    }
}

impl crate::speculative::SpeculativeTargetMixin for MimoV2Model {}

impl crate::model::BlockDiffusionMixin for MimoV2Model {}

impl NormalModel for MimoV2Model {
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

impl IsqModel for MimoV2Model {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_m = uvb.pp("model");
        uvb_m.pp("norm").add(&self.norm);
        for (i, layer) in self.layers.iter().enumerate() {
            layer.residual_tensors(uvb_m.pp("layers").pp(i));
        }
        for (i, mtp) in self.mtp_layers.iter().enumerate() {
            mtp.residual_tensors(uvb_m.pp("mtp").pp("layers").pp(i));
        }
        uvb.to_safetensors()
    }
}

impl AnyMoeBaseModelMixin for MimoV2Model {}
