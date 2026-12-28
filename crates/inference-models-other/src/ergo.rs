//! Ergo (`ErgoForCausalLM`, `ergo`): GQA with per-head Q/K RMSNorm, sliding-window layers with
//! RoPE interleaved with full-attention NoPE layers, ReLU^2 ungated FFN and MoE experts with
//! sigmoid bias-routing, per-expert and shared-expert post-RMSNorm, and gated residuals.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::sync::Arc;

use inference_quant::{
    QuantMethod, QuantMethodConfig, QuantizedConfig, ReplicatedLayer, ShardedVarBuilder,
    UnquantLinear, linear_no_bias,
};
use inference_tensor::{D, DType, Device, Module, Result, Tensor};
use serde::Serialize;

use crate::{
    attention::{AttentionMask, SdpaParams},
    device_map::{DeviceMappedMask, DeviceMapper},
    kv_cache::{EitherCache, NormalCache},
    layers::{
        Activation, CausalMasker, RmsNorm, RotaryEmbedding, Sdpa, embedding_with_legacy_tied_uqff,
        masker::{CausalMaskConfig, PastKvLenCache},
    },
    model::{IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel},
    moe::{ExpertProjNames, MoEExperts, MoEExpertsConfig},
    ops::{MoeRouterScoreFunction, MoeRouterSelectedWeight, MoeRouterTopKConfig},
    paged_attention::{
        AttentionImplementation, ModelConfigLike, ModelConfigMetadata, PagedAttention,
        WindowedModelConfig,
    },
    serde_default_fn,
    utils::{progress::NiceProgressBar, unvarbuilder::UnVarBuilder},
};

serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(f32, default_rope_theta, 10_000.0);
serde_default_fn!(f32, default_routed_scaling, 1.0);
serde_default_fn!(bool, default_true, true);
serde_default_fn!(usize, default_every_n, 4);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct ErgoConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: Option<usize>,
    pub head_dim: Option<usize>,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    pub max_position_embeddings: usize,
    pub rope_theta: Option<f32>,
    pub rope_parameters: Option<serde_json::Value>,
    #[serde(alias = "local_attention_window")]
    pub sliding_window: Option<usize>,
    #[serde(default = "default_every_n")]
    pub global_attention_every_n_layers: usize,
    pub layer_types: Option<Vec<String>>,
    #[serde(default, alias = "leading_dense_block_count")]
    pub num_dense_blocks: usize,
    #[serde(alias = "intermediate_size")]
    pub first_dense_intermediate_size: Option<usize>,
    #[serde(alias = "num_experts")]
    pub num_local_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    #[serde(alias = "shared_expert_intermediate_size")]
    pub shared_intermediate_size: usize,
    #[serde(default = "default_routed_scaling")]
    pub moe_routed_scaling_factor: f32,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl ErgoConfig {
    pub fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn dense_intermediate_size(&self) -> usize {
        self.first_dense_intermediate_size
            .unwrap_or(self.moe_intermediate_size)
    }

    pub fn rope_theta(&self) -> f32 {
        if let Some(params) = &self.rope_parameters {
            let sub = params.get("sliding_attention").unwrap_or(params);
            if let Some(theta) = sub.get("rope_theta").and_then(|v| v.as_f64()) {
                return theta as f32;
            }
        }
        self.rope_theta.unwrap_or_else(default_rope_theta)
    }

    /// Sliding window per layer (`Some(w)` for SWA+RoPE layers, `None` for full-attention NoPE layers).
    pub fn layer_windows(&self) -> Vec<Option<usize>> {
        if let Some(types) = &self.layer_types {
            return (0..self.num_hidden_layers)
                .map(|i| {
                    let is_swa = types.get(i).is_some_and(|t| t == "sliding_attention");
                    is_swa.then_some(self.sliding_window).flatten()
                })
                .collect();
        }
        let every_n = self.global_attention_every_n_layers.max(1);
        (0..self.num_hidden_layers)
            .map(|i| {
                (!(i + 1).is_multiple_of(every_n))
                    .then_some(self.sliding_window)
                    .flatten()
            })
            .collect()
    }

    pub fn is_swa_layer(&self, layer: usize) -> bool {
        if let Some(types) = &self.layer_types {
            return types.get(layer).is_some_and(|t| t == "sliding_attention");
        }
        let every_n = self.global_attention_every_n_layers.max(1);
        !(layer + 1).is_multiple_of(every_n)
    }
}

fn load_tensor_any(vb: &ShardedVarBuilder, shape: &[usize], names: &[&str]) -> Result<Tensor> {
    for &name in names {
        if vb.contains_tensor(name) {
            return vb.get(shape, name);
        }
    }
    vb.get(shape, names[0])
}

fn load_rms_norm_any(vb: &ShardedVarBuilder, dim: usize, eps: f64, base: &str) -> Result<RmsNorm> {
    let sub = vb.pp(base);
    if sub.contains_tensor("weight") {
        return RmsNorm::new(dim, eps, sub);
    }
    if sub.contains_tensor("scale") {
        let w = sub.get(dim, "scale")?;
        return RmsNorm::from_w(w, eps);
    }
    if vb.contains_tensor(base) {
        let w = vb.get(dim, base)?;
        return RmsNorm::from_w(w, eps);
    }
    RmsNorm::new(dim, eps, sub)
}

/// Computes Ergo's gated residual parameters:
/// `branch_scale = sigmoid(w)`, `resid_scale = sqrt(1 + sigmoid(w)) * exp(-0.5 * softplus(w))`.
/// When loading from GGUF, `branch_scale` is already merged into `post_norm` and `resid_scale`
/// is stored directly.
fn load_gated_post_norm(
    vb: &ShardedVarBuilder,
    dim: usize,
    eps: f64,
    gguf_norm: &str,
    gguf_resid: &str,
    hf_norm: &str,
    hf_resid: &str,
) -> Result<(RmsNorm, Tensor)> {
    if vb.pp(gguf_resid).contains_tensor("weight") {
        let post_norm = RmsNorm::new(dim, eps, vb.pp(gguf_norm))?;
        let resid = vb.pp(gguf_resid).get(dim, "weight")?.to_dtype(DType::F32)?;
        return Ok((post_norm, resid));
    }
    let norm_w = {
        let sub = vb.pp(hf_norm);
        if sub.contains_tensor("weight") {
            sub.get(dim, "weight")?
        } else if sub.contains_tensor("scale") {
            sub.get(dim, "scale")?
        } else {
            vb.get(dim, hf_norm)?
        }
    };
    let dtype = norm_w.dtype();
    let w = {
        let sub = vb.pp(hf_resid);
        if sub.contains_tensor("weight") {
            sub.get(dim, "weight")?
        } else {
            vb.get(dim, hf_resid)?
        }
    }
    .to_dtype(DType::F32)?;
    let branch_scale = inference_tensor::nn::ops::sigmoid(&w)?;
    // softplus(w) = log(1 + exp(w)) = max(w, 0) + log(1 + exp(-|w|))
    let zero = w.zeros_like()?;
    let softplus = (w.maximum(&zero)? + (w.abs()?.neg()?.exp()? + 1.0)?.log()?)?;
    let resid_scale = ((&branch_scale + 1.0)?.sqrt()? * (softplus * (-0.5))?.exp()?)?;
    let merged_norm = (norm_w.to_dtype(DType::F32)? * branch_scale)?.to_dtype(dtype)?;
    Ok((RmsNorm::from_w(merged_norm, eps)?, resid_scale))
}

fn load_linear_maybe_transposed(
    vb: &ShardedVarBuilder,
    in_dim: usize,
    out_dim: usize,
    gguf_name: &str,
    hf_name: &str,
    hf_transposed: bool,
    quantization_config: &Option<QuantizedConfig>,
) -> Result<Arc<dyn QuantMethod>> {
    if vb.pp(gguf_name).contains_tensor("weight") {
        return linear_no_bias(in_dim, out_dim, quantization_config, vb.pp(gguf_name));
    }
    let w = if vb.pp(hf_name).contains_tensor("weight") {
        if hf_transposed {
            vb.pp(hf_name)
                .get((in_dim, out_dim), "weight")?
                .t()?
                .contiguous()?
        } else {
            vb.pp(hf_name).get((out_dim, in_dim), "weight")?
        }
    } else if hf_transposed {
        vb.get((in_dim, out_dim), hf_name)?.t()?.contiguous()?
    } else {
        vb.get((out_dim, in_dim), hf_name)?
    };
    Ok(Arc::new(UnquantLinear::new(
        QuantMethodConfig::Unquantized(inference_tensor::nn::Linear::new(w, None)),
    )?))
}

enum QkvProj {
    Fused {
        wqkv: Arc<dyn QuantMethod>,
        q_dim: usize,
        kv_dim: usize,
    },
    Split {
        q_proj: Arc<dyn QuantMethod>,
        k_proj: Arc<dyn QuantMethod>,
        v_proj: Arc<dyn QuantMethod>,
    },
}

struct ErgoAttention {
    qkv: QkvProj,
    o_proj: Arc<dyn QuantMethod>,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_emb: Option<Arc<RotaryEmbedding>>,
    paged_attn: Option<PagedAttention>,
    sdpa_params: SdpaParams,
}

impl ErgoAttention {
    #[allow(clippy::too_many_arguments)]
    fn load(
        vb: ShardedVarBuilder,
        cfg: &ErgoConfig,
        rotary_emb: Option<Arc<RotaryEmbedding>>,
        sliding_window: Option<usize>,
        paged_attn: Option<PagedAttention>,
    ) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_kv_heads();
        let head_dim = cfg.head_dim();
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let eps = cfg.rms_norm_eps;
        let qc = &cfg.quantization_config;

        let vb_attn = if vb.pp("self_attn").contains_tensor("q_proj.weight")
            || vb.pp("self_attn").contains_tensor("qkv_proj.weight")
        {
            vb.pp("self_attn")
        } else {
            vb.pp("attention")
        };

        let qkv = if vb_attn.pp("q_proj").contains_tensor("weight") {
            QkvProj::Split {
                q_proj: linear_no_bias(hidden, q_dim, qc, vb_attn.pp("q_proj"))?,
                k_proj: linear_no_bias(hidden, kv_dim, qc, vb_attn.pp("k_proj"))?,
                v_proj: linear_no_bias(hidden, kv_dim, qc, vb_attn.pp("v_proj"))?,
            }
        } else if vb_attn.pp("qkv_proj").contains_tensor("weight") {
            QkvProj::Fused {
                wqkv: linear_no_bias(hidden, q_dim + 2 * kv_dim, qc, vb_attn.pp("qkv_proj"))?,
                q_dim,
                kv_dim,
            }
        } else {
            QkvProj::Fused {
                wqkv: linear_no_bias(hidden, q_dim + 2 * kv_dim, qc, vb_attn.pp("wqkv"))?,
                q_dim,
                kv_dim,
            }
        };

        let o_proj = if vb_attn.pp("o_proj").contains_tensor("weight") {
            linear_no_bias(q_dim, hidden, qc, vb_attn.pp("o_proj"))?
        } else {
            linear_no_bias(q_dim, hidden, qc, vb_attn.pp("wo"))?
        };
        let q_norm = load_rms_norm_any(&vb_attn, head_dim, eps, "q_norm")?;
        let k_norm = load_rms_norm_any(&vb_attn, head_dim, eps, "k_norm")?;

        Ok(Self {
            qkv,
            o_proj,
            q_norm,
            k_norm,
            num_heads,
            num_kv_heads,
            head_dim,
            rotary_emb,
            paged_attn,
            sdpa_params: SdpaParams {
                n_kv_groups: num_heads / num_kv_heads,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window,
                sinks: None,
                chunk: None,
            },
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        xs: &Tensor,
        attention_mask: &AttentionMask,
        positions: &Tensor,
        kv_cache: Option<&mut crate::kv_cache::KvCache>,
        metadata: Option<(
            (Tensor, Tensor),
            &crate::paged_attention::PagedAttentionInputMetadata,
        )>,
        flash_params: &crate::attention::FlashParams,
    ) -> Result<Tensor> {
        let (b_sz, q_len, _) = xs.dims3()?;
        let (q, k, v) = match &self.qkv {
            QkvProj::Fused {
                wqkv,
                q_dim,
                kv_dim,
            } => {
                let qkv = wqkv.forward(xs)?;
                let q = qkv.narrow(D::Minus1, 0, *q_dim)?;
                let k = qkv.narrow(D::Minus1, *q_dim, *kv_dim)?;
                let v = qkv.narrow(D::Minus1, *q_dim + *kv_dim, *kv_dim)?;
                (q, k, v)
            }
            QkvProj::Split {
                q_proj,
                k_proj,
                v_proj,
            } => (
                q_proj.forward(xs)?,
                k_proj.forward(xs)?,
                v_proj.forward(xs)?,
            ),
        };

        let q = q
            .reshape((b_sz, q_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = k
            .reshape((b_sz, q_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = v
            .reshape((b_sz, q_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;

        let q = self.q_norm.forward(&q)?;
        let k = self.k_norm.forward(&k)?;

        let (q, k) = match &self.rotary_emb {
            Some(rope) => rope.forward(&q, &k, positions)?,
            None => (q, k),
        };

        let attn_out = match &self.paged_attn {
            Some(paged_attn) => {
                let ((key_cache, value_cache), input_metadata) = metadata.ok_or_else(|| {
                    inference_tensor::Error::msg("Ergo paged attention requires metadata")
                })?;
                paged_attn.forward(
                    &q,
                    &k,
                    &v,
                    attention_mask,
                    Some(key_cache),
                    Some(value_cache),
                    input_metadata,
                    &self.sdpa_params,
                    Some(flash_params),
                )?
            }
            None => {
                let (k, v) = match kv_cache {
                    Some(cache) => cache.append(&k, &v)?,
                    None => (k, v),
                };
                Sdpa.run_attention(
                    &q,
                    &k,
                    &v,
                    attention_mask,
                    Some(flash_params),
                    &self.sdpa_params,
                )?
            }
        };

        let attn_out = if attn_out.rank() == 4 {
            attn_out
                .transpose(1, 2)?
                .reshape((b_sz, q_len, self.num_heads * self.head_dim))?
        } else {
            attn_out.reshape((b_sz, q_len, self.num_heads * self.head_dim))?
        };
        self.o_proj.forward(&attn_out)
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp("q_norm").add(&self.q_norm);
        uvb.pp("k_norm").add(&self.k_norm);
    }
}

struct DenseRelu2Mlp {
    up: Arc<dyn QuantMethod>,
    down: Arc<dyn QuantMethod>,
}

impl DenseRelu2Mlp {
    fn load(vb: ShardedVarBuilder, cfg: &ErgoConfig) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let inter = cfg.dense_intermediate_size();
        let qc = &cfg.quantization_config;
        let vb_ffn = if vb.pp("mlp").contains_tensor("up_proj.weight") {
            vb.pp("mlp")
        } else {
            vb.pp("feed_forward")
        };
        let up = load_linear_maybe_transposed(&vb_ffn, hidden, inter, "up_proj", "up", false, qc)?;
        let down =
            load_linear_maybe_transposed(&vb_ffn, inter, hidden, "down_proj", "down", false, qc)?;
        Ok(Self { up, down })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = Activation::Relu2.forward(&self.up.forward(xs)?)?;
        self.down.forward(&h)
    }
}

enum ErgoExperts {
    Gguf(MoEExperts),
    Hf { up: Tensor, down: Tensor },
}

struct ErgoMoe {
    gate: Arc<dyn QuantMethod>,
    router_bias: Tensor,
    experts: ErgoExperts,
    post_exp_norm: Tensor,
    shared_up: Arc<dyn QuantMethod>,
    shared_down: Arc<dyn QuantMethod>,
    shared_post_norm: RmsNorm,
    top_k: usize,
    routed_scaling: f32,
    norm_topk_prob: bool,
    eps: f64,
}

impl ErgoMoe {
    fn load(
        vb: ShardedVarBuilder,
        cfg: &ErgoConfig,
        comm: &Arc<inference_quant::Comm>,
        loading_isq: bool,
        real_device: Device,
    ) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let n_exp = cfg.num_local_experts;
        let moe_inter = cfg.moe_intermediate_size;
        let shared_inter = cfg.shared_intermediate_size;
        let eps = cfg.rms_norm_eps;
        let qc = &cfg.quantization_config;

        let is_gguf = vb.pp("mlp").pp("gate").contains_tensor("weight");
        let vb_ffn = if is_gguf {
            vb.pp("mlp")
        } else {
            vb.pp("feed_forward")
        };

        let gate =
            load_linear_maybe_transposed(&vb_ffn, hidden, n_exp, "gate", "gate_kernel", true, qc)?;
        let router_bias = if is_gguf {
            vb_ffn
                .pp("gate")
                .get(n_exp, "e_score_correction_bias")?
                .to_dtype(DType::F32)?
        } else {
            load_tensor_any(&vb_ffn, &[n_exp], &["router_bias.bias", "router_bias"])?
                .to_dtype(DType::F32)?
        };

        let experts_cfg = MoEExpertsConfig {
            num_experts: n_exp,
            // Run with k=1 on repeated rows so each expert's output gets its own post_exp_norm before weighting.
            num_experts_per_tok: 1,
            hidden_size: hidden,
            moe_intermediate_size: moe_inter,
            expert_proj_names: ExpertProjNames::DEFAULT,
            gated: false,
        };
        let experts = if is_gguf {
            ErgoExperts::Gguf(MoEExperts::new(
                &experts_cfg,
                vb_ffn.clone(),
                real_device,
                comm,
                loading_isq,
                qc,
                Activation::Relu2,
            )?)
        } else {
            // HF checkpoints store stacked experts as [n_exp, in, out]; transpose to [n_exp, out, in].
            let up = load_tensor_any(
                &vb_ffn,
                &[n_exp, hidden, moe_inter],
                &["up_proj.weight", "up_proj"],
            )?
            .transpose(1, 2)?
            .contiguous()?;
            let down = load_tensor_any(
                &vb_ffn,
                &[n_exp, moe_inter, hidden],
                &["down_proj.weight", "down_proj"],
            )?
            .transpose(1, 2)?
            .contiguous()?;
            ErgoExperts::Hf { up, down }
        };

        let post_exp_norm = if is_gguf {
            vb_ffn
                .pp("experts")
                .get((n_exp, hidden), "post_expert_norm.weight")?
                .to_dtype(DType::F32)?
        } else {
            load_tensor_any(
                &vb_ffn,
                &[n_exp, hidden],
                &[
                    "expert_output_norm.weight",
                    "expert_output_norm.scale",
                    "expert_output_norm",
                ],
            )?
            .to_dtype(DType::F32)?
        };

        let shared_up = if is_gguf {
            linear_no_bias(
                hidden,
                shared_inter,
                qc,
                vb_ffn.pp("shared_experts").pp("up_proj"),
            )?
        } else {
            load_linear_maybe_transposed(
                &vb_ffn,
                hidden,
                shared_inter,
                "shared_up_proj",
                "shared_up_proj",
                true,
                qc,
            )?
        };
        let shared_down = if is_gguf {
            linear_no_bias(
                shared_inter,
                hidden,
                qc,
                vb_ffn.pp("shared_experts").pp("down_proj"),
            )?
        } else {
            load_linear_maybe_transposed(
                &vb_ffn,
                shared_inter,
                hidden,
                "shared_down_proj",
                "shared_down_proj",
                true,
                qc,
            )?
        };
        let shared_post_norm = if is_gguf {
            RmsNorm::new(hidden, eps, vb_ffn.pp("shared_expert").pp("post_norm"))?
        } else {
            load_rms_norm_any(&vb_ffn, hidden, eps, "shared_expert_output_norm")?
        };

        Ok(Self {
            gate,
            router_bias,
            experts,
            post_exp_norm,
            shared_up,
            shared_down,
            shared_post_norm,
            top_k: cfg.num_experts_per_tok,
            routed_scaling: cfg.moe_routed_scaling_factor,
            norm_topk_prob: cfg.norm_topk_prob,
            eps,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b_sz, seq_len, hidden) = xs.dims3()?;
        let rows = b_sz * seq_len;
        let flat = xs.reshape((rows, hidden))?;

        let logits = self.gate.forward(&flat)?.to_dtype(DType::F32)?;
        let topk = crate::ops::moe_router_topk(
            &logits,
            MoeRouterTopKConfig {
                top_k: self.top_k,
                score_function: MoeRouterScoreFunction::Sigmoid,
                selected_weight: MoeRouterSelectedWeight::Score,
                renormalize: self.norm_topk_prob,
                norm_min: 1e-20,
                output_scale: self.routed_scaling,
                logit_clip: None,
            },
            Some(&self.router_bias),
            None,
        )?;
        let (weights, ids) = (topk.values, topk.indices);

        // Run each selected expert independently so its per-expert RMSNorm applies before summing.
        let k = self.top_k;
        let ids_flat = ids.contiguous()?.reshape((rows * k,))?;
        let exp_out = match &self.experts {
            ErgoExperts::Gguf(experts) => {
                let repeated = xs
                    .reshape((rows, 1, hidden))?
                    .broadcast_as((rows, k, hidden))?
                    .contiguous()?
                    .reshape((b_sz * k, seq_len, hidden))?;
                let ones = weights.ones_like()?.reshape((rows * k, 1))?;
                experts
                    .forward(&repeated, ones, &ids_flat.reshape((rows * k, 1))?)?
                    .reshape((rows * k, hidden))?
            }
            ErgoExperts::Hf { up, down } => {
                let x_rep = flat
                    .reshape((rows, 1, hidden))?
                    .broadcast_as((rows, k, hidden))?
                    .contiguous()?
                    .reshape((rows * k, 1, hidden))?;
                let up_w = up.index_select(&ids_flat, 0)?;
                let down_w = down.index_select(&ids_flat, 0)?;
                let h = Activation::Relu2.forward(&x_rep.matmul(&up_w.transpose(1, 2)?)?)?;
                h.matmul(&down_w.transpose(1, 2)?)?
                    .reshape((rows * k, hidden))?
            }
        }
        .to_dtype(DType::F32)?;

        let rms = (exp_out.sqr()?.mean_keepdim(D::Minus1)? + self.eps)?.sqrt()?;
        let normed = exp_out.broadcast_div(&rms)?;
        let exp_scale = self.post_exp_norm.index_select(&ids_flat, 0)?;
        let normed = (normed * exp_scale)?.reshape((rows, k, hidden))?;
        let moe_out = weights
            .to_dtype(DType::F32)?
            .reshape((rows, 1, k))?
            .contiguous()?
            .matmul(&normed)?
            .reshape((b_sz, seq_len, hidden))?
            .to_dtype(xs.dtype())?;

        let shared_h = Activation::Relu2.forward(&self.shared_up.forward(xs)?)?;
        let shared_out = self
            .shared_post_norm
            .forward(&self.shared_down.forward(&shared_h)?)?;

        moe_out + shared_out
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp("gate")
            .add_tensor("e_score_correction_bias", self.router_bias.clone());
        uvb.pp("experts")
            .add_tensor("post_expert_norm.weight", self.post_exp_norm.clone());
        uvb.pp("shared_expert")
            .pp("post_norm")
            .add(&self.shared_post_norm);
    }
}

enum ErgoFfn {
    Dense(DenseRelu2Mlp),
    Moe(Box<ErgoMoe>),
}

impl ErgoFfn {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(mlp) => mlp.forward(xs),
            Self::Moe(moe) => moe.forward(xs),
        }
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        if let Self::Moe(moe) = self {
            moe.add_residual(uvb);
        }
    }
}

struct ErgoLayer {
    attn_norm: RmsNorm,
    attn: ErgoAttention,
    attn_post_norm: RmsNorm,
    attn_resid_scale: Tensor,
    ffn_norm: RmsNorm,
    ffn: ErgoFfn,
    ffn_post_norm: RmsNorm,
    ffn_resid_scale: Tensor,
}

impl ErgoLayer {
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        xs: &Tensor,
        attention_mask: &AttentionMask,
        positions: &Tensor,
        kv_cache: Option<&mut crate::kv_cache::KvCache>,
        metadata: Option<(
            (Tensor, Tensor),
            &crate::paged_attention::PagedAttentionInputMetadata,
        )>,
        flash_params: &crate::attention::FlashParams,
    ) -> Result<Tensor> {
        let dtype = xs.dtype();
        let attn_out = self.attn.forward(
            &self.attn_norm.forward(xs)?,
            attention_mask,
            positions,
            kv_cache,
            metadata,
            flash_params,
        )?;
        let attn_out = self.attn_post_norm.forward(&attn_out)?;
        let scaled_res = (xs
            .to_dtype(DType::F32)?
            .broadcast_mul(&self.attn_resid_scale))?
        .to_dtype(dtype)?;
        let ffn_inp = (attn_out + scaled_res)?;

        let ffn_out = self.ffn.forward(&self.ffn_norm.forward(&ffn_inp)?)?;
        let ffn_out = self.ffn_post_norm.forward(&ffn_out)?;
        let scaled_ffn_res = (ffn_inp
            .to_dtype(DType::F32)?
            .broadcast_mul(&self.ffn_resid_scale))?
        .to_dtype(dtype)?;
        ffn_out + scaled_ffn_res
    }
}

pub struct ErgoModel {
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<ErgoLayer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    cache: EitherCache,
    device: Device,
    dtype: DType,
    cfg: ModelConfigMetadata,
    layer_windows: Vec<Option<usize>>,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
    max_seq_len: usize,
}

impl ErgoModel {
    pub fn new(
        cfg: &ErgoConfig,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let mapper = normal_loading_metadata.mapper;
        let real_device = normal_loading_metadata.real_device;
        let loading_isq = normal_loading_metadata.loading_isq;
        let dtype = vb.dtype();
        let hidden = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;

        let vb_m = if vb.pp("model").contains_tensor("embed_tokens.weight") {
            vb.pp("model")
        } else {
            vb.clone()
        };
        let embed_name = if vb_m.pp("embed_tokens").contains_tensor("weight") {
            "embed_tokens"
        } else {
            "tok_embeddings"
        };
        let embed_tokens = embedding_with_legacy_tied_uqff(
            cfg.vocab_size,
            hidden,
            mapper.set_nm_device(vb_m.pp(embed_name), false),
            None,
            &cfg.quantization_config,
        )?;
        let norm = load_rms_norm_any(
            &mapper.set_nm_device(vb_m.clone(), false),
            hidden,
            eps,
            "norm",
        )?;
        let lm_head = if cfg.tie_word_embeddings {
            embed_tokens.clone()
        } else {
            let head_vb = if vb.pp("lm_head").contains_tensor("weight") {
                vb.pp("lm_head")
            } else {
                vb.pp("output")
            };
            ReplicatedLayer::new(
                hidden,
                cfg.vocab_size,
                &cfg.quantization_config,
                false,
                mapper.set_nm_device(head_vb, loading_isq),
            )?
        };

        let rope_theta = cfg.rope_theta();
        let head_dim = cfg.head_dim();
        let mut ropes = std::collections::HashMap::new();
        for layer_idx in 0..cfg.num_hidden_layers {
            if cfg.is_swa_layer(layer_idx) {
                let device = mapper.device_for(layer_idx, false).unwrap_or(&real_device);
                if let std::collections::hash_map::Entry::Vacant(e) = ropes.entry(device.location())
                {
                    e.insert(Arc::new(RotaryEmbedding::new(
                        rope_theta,
                        head_dim,
                        cfg.max_position_embeddings,
                        device,
                        is_gptx,
                        dtype,
                    )?));
                }
            }
        }

        let layer_windows = cfg.layer_windows();
        let vb_l = vb_m.pp("layers");
        let layers = NiceProgressBar::<_, 'b'>(
            0..cfg.num_hidden_layers,
            "Loading repeating layers",
            &normal_loading_metadata.multi_progress,
        )
        .par_iter_if_isq(|layer_idx| {
            let device = mapper
                .device_for(layer_idx, false)
                .unwrap_or(&real_device)
                .clone();
            let comm = mapper.get_comm_for(layer_idx)?;
            let vb_layer = mapper.set_device(layer_idx, vb_l.pp(layer_idx), loading_isq);
            let vb_norm = mapper.set_device(layer_idx, vb_l.pp(layer_idx), false);

            let attn_norm = if vb_norm.pp("input_layernorm").contains_tensor("weight") {
                RmsNorm::new(hidden, eps, vb_norm.pp("input_layernorm"))?
            } else {
                load_rms_norm_any(&vb_norm, hidden, eps, "attention_norm")?
            };
            let (attn_post_norm, attn_resid_scale) = load_gated_post_norm(
                &vb_norm,
                hidden,
                eps,
                "post_attention_layernorm",
                "attn_resid_scale",
                "post_attention_norm",
                "post_attention_residual",
            )?;
            let ffn_norm = if vb_norm
                .pp("pre_feedforward_layernorm")
                .contains_tensor("weight")
            {
                RmsNorm::new(hidden, eps, vb_norm.pp("pre_feedforward_layernorm"))?
            } else {
                load_rms_norm_any(&vb_norm, hidden, eps, "ffn_norm")?
            };
            let (ffn_post_norm, ffn_resid_scale) = load_gated_post_norm(
                &vb_norm,
                hidden,
                eps,
                "post_feedforward_layernorm",
                "ffn_resid_scale",
                "post_ffn_norm",
                "post_ffn_residual",
            )?;

            let rotary_emb = cfg
                .is_swa_layer(layer_idx)
                .then(|| ropes[&device.location()].clone());
            let paged_attn = match attention_mechanism {
                AttentionImplementation::Eager => None,
                AttentionImplementation::PagedAttention => Some(PagedAttention::new(&device)?),
            };
            let attn = ErgoAttention::load(
                vb_layer.clone(),
                cfg,
                rotary_emb,
                layer_windows[layer_idx],
                paged_attn,
            )?;
            let ffn = if layer_idx < cfg.num_dense_blocks {
                ErgoFfn::Dense(DenseRelu2Mlp::load(vb_layer, cfg)?)
            } else {
                ErgoFfn::Moe(Box::new(ErgoMoe::load(
                    vb_layer,
                    cfg,
                    &comm,
                    loading_isq,
                    real_device.clone(),
                )?))
            };

            Ok(ErgoLayer {
                attn_norm,
                attn,
                attn_post_norm,
                attn_resid_scale,
                ffn_norm,
                ffn,
                ffn_post_norm,
                ffn_resid_scale,
            })
        })?;

        let cache = EitherCache::Normal(NormalCache::new(
            cfg.num_hidden_layers,
            cfg.max_position_embeddings,
        ));
        let model_cfg = ModelConfigMetadata {
            max_seq_len: cfg.max_position_embeddings,
            num_layers: cfg.num_hidden_layers,
            hidden_size: hidden,
            num_kv_heads: cfg.num_kv_heads(),
            num_attn_heads: cfg.num_attention_heads,
            sliding_window: cfg.sliding_window,
            k_head_dim: head_dim,
            v_head_dim: head_dim,
            kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
        };

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            cache,
            device: real_device,
            dtype,
            cfg: model_cfg,
            layer_windows,
            mapper,
            max_seq_len: cfg.max_position_embeddings,
        })
    }

    pub fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let mut x = self.embed_tokens.embedding_forward(input_ids, self.dtype)?;
        let (_, q_len, _) = x.dims3()?;
        let mut cache = self.cache.normal();
        let mask_cache = ctx.mask_cache(&cache.0);
        let full_mask = CausalMasker.make_causal_mask(
            input_ids,
            &mask_cache as &dyn PastKvLenCache,
            x.dtype(),
            &CausalMaskConfig::default(),
        )?;
        let swa_mask = if let Some(window) = self.cfg.sliding_window {
            Some(CausalMasker.make_causal_mask(
                input_ids,
                &mask_cache as &dyn PastKvLenCache,
                x.dtype(),
                &CausalMaskConfig {
                    sliding_window: Some(window),
                    ..Default::default()
                },
            )?)
        } else {
            None
        };
        let full_mapped = DeviceMappedMask::new(full_mask, &*self.mapper)?;
        let swa_mapped = swa_mask
            .map(|m| DeviceMappedMask::new(m, &*self.mapper))
            .transpose()?;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            x = self.mapper.map(x, layer_idx)?;
            let mask = if self.layer_windows[layer_idx].is_some() {
                match &swa_mapped {
                    Some(m) => m.get(x.device()),
                    None => full_mapped.get(x.device()),
                }
            } else {
                full_mapped.get(x.device())
            };
            let positions =
                ctx.text_positions_from_offsets(ctx.seqlen_offsets(), q_len, x.device())?;
            let meta = ctx.paged_layer(layer_idx);
            let kv = if meta.is_some() {
                None
            } else {
                Some(&mut cache.0[layer_idx])
            };
            x = layer.forward(&x, &mask, &positions, kv, meta, ctx.flash_params())?;
        }

        let x = self.mapper.cast_nm_device(&x, false)?;
        let x = self.norm.forward(&x)?;
        let x = ctx.logits(&x)?;
        ctx.lm_head(&*self.lm_head, &x)
    }
}

impl IsqModel for ErgoModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_m = uvb.pp("model");
        uvb_m.pp("embed_tokens").add(&self.embed_tokens);
        uvb_m.pp("norm").add(&self.norm);
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let uvb_l = uvb_m.pp("layers").pp(layer_idx);
            uvb_l.pp("input_layernorm").add(&layer.attn_norm);
            uvb_l
                .pp("post_attention_layernorm")
                .add(&layer.attn_post_norm);
            uvb_l
                .pp("attn_resid_scale")
                .add_tensor("weight", layer.attn_resid_scale.clone());
            uvb_l.pp("pre_feedforward_layernorm").add(&layer.ffn_norm);
            uvb_l
                .pp("post_feedforward_layernorm")
                .add(&layer.ffn_post_norm);
            uvb_l
                .pp("ffn_resid_scale")
                .add_tensor("weight", layer.ffn_resid_scale.clone());
            layer.attn.add_residual(&uvb_l.pp("self_attn"));
            layer.ffn.add_residual(&uvb_l.pp("mlp"));
        }
        uvb.to_safetensors()
    }
}

impl crate::speculative::SpeculativeTargetMixin for ErgoModel {}

impl NormalModel for ErgoModel {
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

    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        if self.layer_windows.iter().any(Option::is_some) {
            Arc::new(WindowedModelConfig {
                base: self.cfg.clone(),
                windowed: None,
                windowed_tail: false,
                layer_windows: self.layer_windows.clone(),
                prefix_features: None,
            })
        } else {
            Arc::new(self.cfg.clone())
        }
    }
}

impl crate::amoe::AnyMoeBaseModelMixin for ErgoModel {}
