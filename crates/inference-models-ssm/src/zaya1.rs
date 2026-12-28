//! Zyphra's ZAYA1 (`ZayaForCausalLM` / `zaya1`):
//! Compressed Convolutional Attention (CCA) with 2-stage Q/K causal conv1d (depthwise + grouped,
//! kernel 2), Q/K residual mix, L2-normed Q/K with per-KV-head temperature, partial RoPE,
//! 2 KV heads where V head 0 is current token and V head 1 is previous token (`v_del`),
//! learned input/post-attention/post-MLP residual scales, and a stateful cross-layer MLP router
//! selecting 1 SwiGLU expert per token with an optional skip class.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, Mutex};

use inference_quant::{QuantMethod, QuantizedConfig, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, IndexOp, Module, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, SdpaParams},
    device_map::{DeviceMappedMask, DeviceMapper},
    gdn::RecurrentBatchKind,
    kv_cache::{
        EitherCache, HybridCache, HybridCacheConfig, HybridLayerCache, HybridLayerType, KvCache,
        RecurrentLayerConfig, RecurrentStateSpec,
    },
    layers::{
        Activation, CausalMasker, RmsNorm, RotaryEmbedding, Sdpa, embedding, linear,
        linear_no_bias, masker::CausalMaskConfig,
    },
    model::{ForwardMaskCache, IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel},
    moe::{ExpertProjNames, MoEExperts, MoEExpertsConfig},
    paged_attention::{
        AttentionImplementation, ModelConfigLike, ModelConfigMetadata, PagedAttention,
    },
    serde_default_fn,
    speculative::SpeculativeTargetMixin,
    utils::{progress::NiceProgressBar, unvarbuilder::UnVarBuilder},
};

fn packed_ranges(
    physical_batch: usize,
    physical_tokens: usize,
    query_lens: &[usize],
) -> Result<Vec<Range<usize>>> {
    if physical_batch != 1 {
        inference_tensor::bail!(
            "zaya1: packed prefill requires batch size 1, got {physical_batch}"
        );
    }
    let mut ranges = Vec::with_capacity(query_lens.len());
    let mut start = 0;
    for &len in query_lens {
        let end = start + len;
        if end > physical_tokens {
            inference_tensor::bail!("zaya1: packed query lengths exceed physical tokens");
        }
        ranges.push(start..end);
        start = end;
    }
    Ok(ranges)
}

const DEFAULT_RMS_NORM_EPS: f64 = 1e-6;
const DEFAULT_MAX_POS: usize = 32_768;
const DEFAULT_ROPE_THETA: f32 = 10_000.0;
const L2_NORM_EPS: f64 = 1e-6;

serde_default_fn!(f64, default_rms_norm_eps, DEFAULT_RMS_NORM_EPS);
serde_default_fn!(usize, default_max_pos, DEFAULT_MAX_POS);

#[derive(Debug, Clone, serde::Serialize, inference_json::FromJson)]
pub struct Zaya1Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: Option<usize>,
    pub moe_intermediate_size: Option<usize>,
    pub intermediate_size: Option<usize>,
    pub num_local_experts: Option<usize>,
    pub num_experts: Option<usize>,
    pub num_experts_per_tok: Option<usize>,
    pub router_hidden_size: usize,
    pub cca_time0: Option<usize>,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    pub rope_theta: Option<f32>,
    pub partial_rotary_factor: Option<f64>,
    pub rope_parameters: Option<serde_json::Value>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl Zaya1Config {
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn moe_intermediate_size(&self) -> usize {
        self.moe_intermediate_size
            .or(self.intermediate_size)
            .unwrap_or(self.hidden_size * 2)
    }

    pub fn num_experts(&self) -> usize {
        self.num_local_experts.or(self.num_experts).unwrap_or(1)
    }

    pub fn conv_kernel(&self) -> usize {
        self.cca_time0.unwrap_or(2)
    }

    pub fn rope_theta(&self) -> f32 {
        self.rope_parameters
            .as_ref()
            .and_then(|rp| {
                rp.get("hybrid")
                    .and_then(|h| h.get("rope_theta"))
                    .or_else(|| rp.get("rope_theta"))
                    .and_then(serde_json::Value::as_f64)
            })
            .map(|v| v as f32)
            .or(self.rope_theta)
            .unwrap_or(DEFAULT_ROPE_THETA)
    }

    pub fn rot_dim(&self) -> usize {
        let factor = self
            .rope_parameters
            .as_ref()
            .and_then(|rp| {
                rp.get("hybrid")
                    .and_then(|h| h.get("partial_rotary_factor"))
                    .or_else(|| rp.get("partial_rotary_factor"))
                    .and_then(serde_json::Value::as_f64)
            })
            .or(self.partial_rotary_factor)
            .unwrap_or(1.0);
        ((self.head_dim() as f64) * factor).round() as usize
    }

    pub fn model_config_metadata(&self) -> ModelConfigMetadata {
        ModelConfigMetadata {
            max_seq_len: self.max_position_embeddings,
            num_layers: self.num_hidden_layers,
            hidden_size: self.hidden_size,
            num_kv_heads: self.num_key_value_heads,
            num_attn_heads: self.num_attention_heads,
            sliding_window: None,
            k_head_dim: self.head_dim(),
            v_head_dim: self.head_dim(),
            kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
        }
    }
}

fn load_1d_f32(
    vb: &ShardedVarBuilder,
    len: usize,
    primary: &str,
    fallback: Option<&str>,
) -> Result<Tensor> {
    if vb.contains_tensor(primary) {
        vb.get_with_hints_dtype(len, primary, Default::default(), DType::F32)
    } else if let Some(fb) = fallback {
        vb.get_with_hints_dtype(len, fb, Default::default(), DType::F32)
    } else {
        vb.get_with_hints_dtype(len, primary, Default::default(), DType::F32)
    }
}

struct ResidualScale {
    s_hs: Tensor,
    s_res: Tensor,
    bias: Tensor,
}

impl ResidualScale {
    fn load(vb: ShardedVarBuilder, hidden: usize) -> Result<Self> {
        if vb.contains_tensor("hidden_states_scale") {
            let s_hs = vb.get_with_hints_dtype(
                hidden,
                "hidden_states_scale",
                Default::default(),
                DType::F32,
            )?;
            let b_hs = vb.get_with_hints_dtype(
                hidden,
                "hidden_states_bias",
                Default::default(),
                DType::F32,
            )?;
            let s_res =
                vb.get_with_hints_dtype(hidden, "residual_scale", Default::default(), DType::F32)?;
            let b_res =
                vb.get_with_hints_dtype(hidden, "residual_bias", Default::default(), DType::F32)?;
            let bias = ((&b_hs * &s_hs)? + (&b_res * &s_res)?)?;
            Ok(Self { s_hs, s_res, bias })
        } else {
            let s_hs = vb.pp("hs_scale").get_with_hints_dtype(
                hidden,
                "weight",
                Default::default(),
                DType::F32,
            )?;
            let s_res = vb.pp("res_scale").get_with_hints_dtype(
                hidden,
                "weight",
                Default::default(),
                DType::F32,
            )?;
            let bias = vb.pp("res_scale").get_with_hints_dtype(
                hidden,
                "bias",
                Default::default(),
                DType::F32,
            )?;
            Ok(Self { s_hs, s_res, bias })
        }
    }

    fn apply(&self, hs: &Tensor, res: &Tensor) -> Result<Tensor> {
        let dtype = hs.dtype();
        let hs_f = hs.to_dtype(DType::F32)?;
        let res_f = res.to_dtype(DType::F32)?;
        let out = (hs_f.broadcast_mul(&self.s_hs)?
            + res_f
                .broadcast_mul(&self.s_res)?
                .broadcast_add(&self.bias)?)?;
        out.to_dtype(dtype)
    }
}

enum VProj {
    Fused(Arc<dyn QuantMethod>),
    Split {
        current: Arc<dyn QuantMethod>,
        delayed: Arc<dyn QuantMethod>,
    },
}

struct Zaya1Cca {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: VProj,
    o_proj: Arc<dyn QuantMethod>,
    // `(n_qk, 2)` F32
    conv_dw_w: Tensor,
    // `(n_qk,)` F32
    conv_dw_b: Tensor,
    // `(n_group, head_dim, head_dim)` F32 for tap 0 (prev) and tap 1 (cur)
    conv_grp_w_prev: Tensor,
    conv_grp_w_cur: Tensor,
    // `(n_qk,)` F32
    conv_grp_b: Tensor,
    // `(1, 2, 1, 1)` F32
    cca_temp: Tensor,
    rotary_emb: Arc<RotaryEmbedding>,
    paged_attn: Option<PagedAttention>,
    sdpa_params: SdpaParams,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

impl Zaya1Cca {
    fn load(
        cfg: &Zaya1Config,
        vb: ShardedVarBuilder,
        rotary_emb: Arc<RotaryEmbedding>,
        paged_attn: Option<PagedAttention>,
    ) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_key_value_heads;
        let head_dim = cfg.head_dim();
        let n_group = num_heads + num_kv_heads;
        let n_qk = n_group * head_dim;
        let qc = &cfg.quantization_config;

        let qkv_vb = vb.pp("qkv_proj");
        let q_proj =
            ReplicatedLayer::new(hidden, num_heads * head_dim, qc, false, qkv_vb.pp("q_proj"))?;
        let k_proj = ReplicatedLayer::new(
            hidden,
            num_kv_heads * head_dim,
            qc,
            false,
            qkv_vb.pp("k_proj"),
        )?;
        let v_proj = if qkv_vb.pp("v_proj").contains_tensor("weight") {
            VProj::Fused(ReplicatedLayer::new(
                hidden,
                num_kv_heads * head_dim,
                qc,
                false,
                qkv_vb.pp("v_proj"),
            )?)
        } else {
            VProj::Split {
                current: ReplicatedLayer::new(
                    hidden,
                    head_dim,
                    qc,
                    false,
                    qkv_vb.pp("v_proj_current"),
                )?,
                delayed: ReplicatedLayer::new(
                    hidden,
                    head_dim,
                    qc,
                    false,
                    qkv_vb.pp("v_proj_delayed"),
                )?,
            }
        };
        let o_proj =
            ReplicatedLayer::new(num_heads * head_dim, hidden, qc, false, vb.pp("o_proj"))?;

        let dw_vb = qkv_vb.pp("conv_qk_depthwise");
        let dw_shape = dw_vb.tensor_shape("weight").unwrap_or(&[]);
        let conv_dw_w = if dw_shape.len() == 3 {
            dw_vb
                .get_with_hints_dtype((n_qk, 1, 2), "weight", Default::default(), DType::F32)?
                .squeeze(1)?
        } else {
            dw_vb.get_with_hints_dtype((n_qk, 2), "weight", Default::default(), DType::F32)?
        };
        let conv_dw_b = dw_vb.get_with_hints_dtype(n_qk, "bias", Default::default(), DType::F32)?;

        let grp_vb = qkv_vb.pp("conv_qk_grouped");
        let grp_shape = grp_vb.tensor_shape("weight").unwrap_or(&[]);
        let conv_grp_w = if grp_shape.len() == 3 {
            // HF: `[n_group * head_dim, head_dim, 2]` -> `[2, n_group, head_dim, head_dim]`
            grp_vb
                .get_with_hints_dtype(
                    (n_qk, head_dim, 2),
                    "weight",
                    Default::default(),
                    DType::F32,
                )?
                .reshape((n_group, head_dim, head_dim, 2))?
                .permute((3, 0, 1, 2))?
                .contiguous()?
        } else {
            // GGUF: `[2, n_group, head_dim, head_dim]`
            grp_vb.get_with_hints_dtype(
                (2, n_group, head_dim, head_dim),
                "weight",
                Default::default(),
                DType::F32,
            )?
        };
        let conv_grp_w_prev = conv_grp_w.i(0)?.contiguous()?;
        let conv_grp_w_cur = conv_grp_w.i(1)?.contiguous()?;
        let conv_grp_b =
            grp_vb.get_with_hints_dtype(n_qk, "bias", Default::default(), DType::F32)?;

        let qk_norm_vb = vb.pp("qk_norm");
        let cca_temp = load_1d_f32(&qk_norm_vb, num_kv_heads, "temp", Some("temp.weight"))?
            .reshape((1, num_kv_heads, 1, 1))?;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            conv_dw_w,
            conv_dw_b,
            conv_grp_w_prev,
            conv_grp_w_cur,
            conv_grp_b,
            cca_temp,
            rotary_emb,
            paged_attn,
            sdpa_params: SdpaParams {
                n_kv_groups: num_heads / num_kv_heads,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: None,
                sinks: None,
                chunk: None,
            },
            num_heads,
            num_kv_heads,
            head_dim,
        })
    }

    fn apply_conv_and_delay(
        &self,
        qk_raw: &Tensor,
        v_raw: &Tensor,
        conv_state: &Tensor,
        v_state: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let (b_sz, seq_len, n_qk) = qk_raw.dims3()?;
        let n_group = self.num_heads + self.num_kv_heads;
        let hd = self.head_dim;

        // conv_state: `[B, n_qk, 2]`, qk_t: `[B, n_qk, T]` -> qk_ext: `[B, n_qk, T + 2]`
        let qk_t = qk_raw.to_dtype(DType::F32)?.transpose(1, 2)?;
        let qk_ext = Tensor::cat(&[conv_state, &qk_t], 2)?.contiguous()?;
        let new_conv_state = qk_ext.narrow(2, seq_len, 2)?.contiguous()?;

        // Depthwise conv1d (kernel=2): output length T + 1
        let w0 = self.conv_dw_w.narrow(1, 0, 1)?.unsqueeze(0)?; // `[1, n_qk, 1]`
        let w1 = self.conv_dw_w.narrow(1, 1, 1)?.unsqueeze(0)?;
        let b_dw = self.conv_dw_b.reshape((1, n_qk, 1))?;
        let dw = (qk_ext.narrow(2, 0, seq_len + 1)?.broadcast_mul(&w0)?
            + qk_ext.narrow(2, 1, seq_len + 1)?.broadcast_mul(&w1)?)?
        .broadcast_add(&b_dw)?;

        // Grouped conv1d (kernel=2): `[B, n_group, hd, T + 1]`
        let dw_g = dw.reshape((b_sz, n_group, hd, seq_len + 1))?;
        let dw_prev = dw_g.narrow(3, 0, seq_len)?.contiguous()?;
        let dw_cur = dw_g.narrow(3, 1, seq_len)?.contiguous()?;
        let w_prev = self.conv_grp_w_prev.unsqueeze(0)?; // `[1, n_group, hd, hd]`
        let w_cur = self.conv_grp_w_cur.unsqueeze(0)?;
        let y_g = (w_prev.broadcast_matmul(&dw_prev)? + w_cur.broadcast_matmul(&dw_cur)?)?;
        // `[B, n_group, hd, T]` -> `[B, T, n_qk]`
        let qk_conv = y_g
            .reshape((b_sz, n_qk, seq_len))?
            .transpose(1, 2)?
            .broadcast_add(&self.conv_grp_b)?;

        // Delayed value head: v_raw `[B, T, 2*hd]` -> head 0 = v_cur, head 1 = shifted v_del
        let v_cur = v_raw.narrow(2, 0, hd)?.to_dtype(DType::F32)?;
        let v_del_raw = v_raw.narrow(2, hd, hd)?.to_dtype(DType::F32)?;
        let v_del_ext = Tensor::cat(&[&v_state.unsqueeze(1)?, &v_del_raw], 1)?.contiguous()?;
        let new_v_state = v_del_ext.narrow(1, seq_len, 1)?.squeeze(1)?.contiguous()?;
        let v_prev = v_del_ext.narrow(1, 0, seq_len)?;
        let v_out = Tensor::stack(&[&v_cur, &v_prev], 2)?; // `[B, T, 2, hd]`

        Ok((qk_conv, v_out, new_conv_state, new_v_state))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        xs: &Tensor,
        attention_mask: &AttentionMask,
        kv_cache: &mut KvCache,
        conv_state: &mut Tensor,
        v_state: &mut Tensor,
        use_existing_state: bool,
        packed_query_lens: Option<&[usize]>,
        ctx: &mut ModelForwardContext<'_>,
        layer_idx: usize,
    ) -> Result<Tensor> {
        let (b_sz, seq_len, _) = xs.dims3()?;
        let dtype = xs.dtype();
        let hd = self.head_dim;
        let n_q = self.num_heads * hd;
        let n_rep = self.num_heads / self.num_kv_heads;

        let q_proj = self.q_proj.forward(xs)?;
        let k_proj = self.k_proj.forward(xs)?;
        let v_raw = match &self.v_proj {
            VProj::Fused(v) => v.forward(xs)?,
            VProj::Split { current, delayed } => {
                Tensor::cat(&[&current.forward(xs)?, &delayed.forward(xs)?], D::Minus1)?
            }
        };
        let qk_raw = Tensor::cat(&[&q_proj, &k_proj], D::Minus1)?;

        // Q/K residual mix before conv
        let q_raw =
            q_proj
                .to_dtype(DType::F32)?
                .reshape((b_sz, seq_len, self.num_kv_heads, n_rep, hd))?;
        let k_raw =
            k_proj
                .to_dtype(DType::F32)?
                .reshape((b_sz, seq_len, self.num_kv_heads, 1, hd))?;
        let q_res_4d = (q_raw.broadcast_add(&k_raw)? * 0.5)?;
        let k_res = q_res_4d.mean(3)?; // `[B, T, 2, hd]`
        let q_res = q_res_4d.reshape((b_sz, seq_len, self.num_heads, hd))?;

        let init_conv = if use_existing_state {
            conv_state.clone()
        } else {
            conv_state.zeros_like()?
        };
        let init_v = if use_existing_state {
            v_state.clone()
        } else {
            v_state.zeros_like()?
        };

        let (qk_conv, v_out) = if let Some(query_lens) = packed_query_lens {
            let ranges = packed_ranges(b_sz, seq_len, query_lens)?;
            let mut qk_parts = Vec::with_capacity(ranges.len());
            let mut v_parts = Vec::with_capacity(ranges.len());
            let mut new_convs = Vec::with_capacity(ranges.len());
            let mut new_vs = Vec::with_capacity(ranges.len());
            for (seq_i, range) in ranges.into_iter().enumerate() {
                let len = range.end - range.start;
                let qk_s = qk_raw.narrow(1, range.start, len)?;
                let v_s = v_raw.narrow(1, range.start, len)?;
                let c_s = init_conv.narrow(0, seq_i, 1)?;
                let vs_s = init_v.narrow(0, seq_i, 1)?;
                let (qkc, vo, nc, nv) = self.apply_conv_and_delay(&qk_s, &v_s, &c_s, &vs_s)?;
                qk_parts.push(qkc);
                v_parts.push(vo);
                new_convs.push(nc);
                new_vs.push(nv);
            }
            *conv_state = Tensor::cat(&new_convs, 0)?;
            *v_state = Tensor::cat(&new_vs, 0)?;
            (Tensor::cat(&qk_parts, 1)?, Tensor::cat(&v_parts, 1)?)
        } else {
            let (qkc, vo, nc, nv) =
                self.apply_conv_and_delay(&qk_raw, &v_raw, &init_conv, &init_v)?;
            *conv_state = nc;
            *v_state = nv;
            (qkc, vo)
        };

        let q = (qk_conv
            .narrow(2, 0, n_q)?
            .reshape((b_sz, seq_len, self.num_heads, hd))?
            + q_res)?;
        let k = (qk_conv.narrow(2, n_q, self.num_kv_heads * hd)?.reshape((
            b_sz,
            seq_len,
            self.num_kv_heads,
            hd,
        ))? + k_res)?;

        // L2 norm to sqrt(head_dim), then per-KV-head key temperature
        let head_scale = (hd as f64).sqrt();
        let l2_norm = |t: &Tensor| -> Result<Tensor> {
            let denom = (t.sqr()?.sum_keepdim(D::Minus1)? + L2_NORM_EPS)?.sqrt()?;
            t.broadcast_div(&denom)? * head_scale
        };
        let q = l2_norm(&q)?
            .transpose(1, 2)?
            .contiguous()?
            .to_dtype(dtype)?;
        let k = l2_norm(&k)?
            .transpose(1, 2)?
            .broadcast_mul(&self.cca_temp)?
            .contiguous()?
            .to_dtype(dtype)?;
        let v = v_out.transpose(1, 2)?.contiguous()?.to_dtype(dtype)?;

        let positions = ctx
            .text_positions(q.device(), q.dim(2)?)?
            .ok_or_else(|| inference_tensor::Error::msg("zaya1: missing RoPE positions"))?;
        let (q, k) = self.rotary_emb.forward(&q, &k, positions)?;

        let flash_params = ctx.flash_params();
        let metadata = ctx.paged_layer(layer_idx);
        let mut attn_output = match (&self.paged_attn, metadata) {
            (Some(paged_attn), Some(((key_cache, value_cache), input_metadata))) => paged_attn
                .forward(
                    &q,
                    &k,
                    &v,
                    attention_mask,
                    Some(key_cache),
                    Some(value_cache),
                    input_metadata,
                    &self.sdpa_params,
                    Some(flash_params),
                )?,
            _ => {
                let (k, v) = kv_cache.append(&k.contiguous()?, &v.contiguous()?)?;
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

        let tokens_first = matches!(attention_mask, AttentionMask::None)
            && (seq_len == 1 || (self.paged_attn.is_some() && ctx.is_paged()));
        attn_output = if tokens_first {
            attn_output.reshape((b_sz, seq_len, self.num_heads * hd))?
        } else {
            attn_output.transpose(1, 2)?.contiguous()?.reshape((
                b_sz,
                seq_len,
                self.num_heads * hd,
            ))?
        };
        self.o_proj.forward(&attn_output)
    }
}

struct Zaya1Router {
    down_proj: inference_tensor::nn::Linear,
    router_eda: Option<Tensor>,
    router_norm: RmsNorm,
    fc1: inference_tensor::nn::Linear,
    fc2: inference_tensor::nn::Linear,
    out_proj: inference_tensor::nn::Linear,
    balancing_biases: Tensor,
    num_experts: usize,
}

impl Zaya1Router {
    fn load(cfg: &Zaya1Config, vb: ShardedVarBuilder, layer_idx: usize) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let r_dim = cfg.router_hidden_size;
        let n_exp = cfg.num_experts();
        let vb_f32 = vb.clone().set_dtype(DType::F32);

        let down_proj = linear(hidden, r_dim, vb_f32.pp("down_proj"))?;
        let router_eda = if layer_idx > 0
            || vb.contains_tensor("router_states_scale")
            || vb.contains_tensor("router_states_scale.weight")
        {
            Some(load_1d_f32(
                &vb,
                r_dim,
                "router_states_scale",
                Some("router_states_scale.weight"),
            )?)
        } else {
            None
        };
        let mlp_vb = vb_f32.pp("router_mlp");
        let router_norm = RmsNorm::new(r_dim, cfg.rms_norm_eps, mlp_vb.pp("norm"))?;
        let fc1 = linear(r_dim, r_dim, mlp_vb.pp("fc1"))?;
        let fc2 = linear(r_dim, r_dim, mlp_vb.pp("fc2"))?;
        let out_proj = linear_no_bias(r_dim, n_exp + 1, mlp_vb.pp("out_proj"))?;
        let balancing_biases = load_1d_f32(
            &vb,
            n_exp + 1,
            "balancing_biases",
            Some("balancing_biases.bias"),
        )?;

        Ok(Self {
            down_proj,
            router_eda,
            router_norm,
            fc1,
            fc2,
            out_proj,
            balancing_biases,
            num_experts: n_exp,
        })
    }

    /// Returns `(topk_weights, topk_ids)` of shape `[B * T, 1]`, with `topk_weights` zeroed on skip tokens.
    fn forward(&self, xs: &Tensor, router_state: &mut Option<Tensor>) -> Result<(Tensor, Tensor)> {
        let (b_sz, seq_len, hidden) = xs.dims3()?;
        let n_rows = b_sz * seq_len;
        let xs_f = xs.to_dtype(DType::F32)?.reshape((n_rows, hidden))?;

        let mut r = self.down_proj.forward(&xs_f)?;
        if let (Some(prev), Some(eda)) = (router_state.as_ref(), self.router_eda.as_ref()) {
            r = (r + prev.broadcast_mul(eda)?)?;
        }
        *router_state = Some(r.clone());

        let r = self.router_norm.forward(&r)?;
        let r = self.fc1.forward(&r)?.gelu_erf()?;
        let r = self.fc2.forward(&r)?.gelu_erf()?;
        let logits = self.out_proj.forward(&r)?; // `[n_rows, n_exp + 1]`
        let probs = inference_tensor::nn::ops::softmax_last_dim(&logits)?;
        let scores = probs.broadcast_add(&self.balancing_biases)?;

        let real_scores = scores.narrow(1, 0, self.num_experts)?.contiguous()?;
        let skip_score = scores.narrow(1, self.num_experts, 1)?.contiguous()?;
        let topk_ids = real_scores.argmax_keepdim(1)?.contiguous()?; // `[n_rows, 1]` u32
        let best_score = real_scores.gather(&topk_ids, 1)?; // `[n_rows, 1]`
        let selected_prob = probs.contiguous()?.gather(&topk_ids, 1)?; // `[n_rows, 1]`

        // keep = 1.0 iff best_score >= skip_score (matches `1.0 - ggml_step(skip - best)`)
        let keep = best_score.ge(&skip_score)?.to_dtype(DType::F32)?;
        let topk_weights = (selected_prob * keep)?;
        Ok((topk_weights, topk_ids))
    }
}

struct Zaya1Layer {
    attn_norm: RmsNorm,
    cca: Zaya1Cca,
    post_attn_res: ResidualScale,
    ffn_norm: RmsNorm,
    router: Zaya1Router,
    experts: MoEExperts,
    post_mlp_res: ResidualScale,
}

pub struct Zaya1Model {
    embed_tokens: Arc<dyn QuantMethod>,
    res_scale_in: Tensor,
    res_scale_in_b: Tensor,
    layers: Vec<Zaya1Layer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    cache: EitherCache,
    device: Device,
    cfg: ModelConfigMetadata,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
    max_seq_len: usize,
    dtype: DType,
}

impl Zaya1Model {
    pub fn new(
        cfg: &Zaya1Config,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        if cfg.conv_kernel() != 2 {
            inference_tensor::bail!("zaya1: only cca_time0 == 2 is supported");
        }
        if cfg.num_key_value_heads != 2 {
            inference_tensor::bail!(
                "zaya1: only num_key_value_heads == 2 is supported, got {}",
                cfg.num_key_value_heads
            );
        }
        let mapper = normal_loading_metadata.mapper;
        let dtype = vb.dtype();
        let vb_m = vb.pp("model");

        let embed_vb = mapper.set_nm_device(vb_m.pp("embed_tokens"), false);
        let embed_tokens = embedding(
            cfg.vocab_size,
            cfg.hidden_size,
            embed_vb,
            &cfg.quantization_config,
        )?;

        let nm_vb = mapper.set_nm_device(vb_m.clone(), false);
        let res_scale_in = load_1d_f32(
            &nm_vb,
            cfg.hidden_size,
            "input_hidden_states_scale",
            Some("input_hidden_states.weight"),
        )?;
        let res_scale_in_b = load_1d_f32(
            &nm_vb,
            cfg.hidden_size,
            "input_hidden_states_bias",
            Some("input_hidden_states.bias"),
        )?;

        let mut ropes: HashMap<inference_tensor::DeviceLocation, Arc<RotaryEmbedding>> =
            HashMap::new();
        for layer_idx in 0..cfg.num_hidden_layers {
            let dev = mapper
                .device_for(layer_idx, false)
                .unwrap_or(&normal_loading_metadata.real_device);
            if let std::collections::hash_map::Entry::Vacant(e) = ropes.entry(dev.location()) {
                e.insert(Arc::new(RotaryEmbedding::new_partial(
                    cfg.rope_theta(),
                    cfg.rot_dim(),
                    cfg.max_position_embeddings,
                    dev,
                    is_gptx,
                    dtype,
                )?));
            }
        }

        let vb_l = vb_m.pp("layers");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for layer_idx in NiceProgressBar::<_, 'b'>(
            0..cfg.num_hidden_layers,
            "Loading repeating layers",
            &normal_loading_metadata.multi_progress,
        ) {
            let dev = mapper
                .device_for(layer_idx, false)
                .unwrap_or(&normal_loading_metadata.real_device);
            let comm = mapper.get_comm_for(layer_idx)?;
            let vb_i = vb_l.pp(layer_idx);
            let vb_i_norm = mapper.set_device(layer_idx, vb_i.clone(), false);
            let vb_i_proj =
                mapper.set_device(layer_idx, vb_i.clone(), normal_loading_metadata.loading_isq);

            let attn_norm = RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb_i_norm.pp("input_layernorm"),
            )?;
            let paged_attn = match attention_mechanism {
                AttentionImplementation::Eager => None,
                AttentionImplementation::PagedAttention => Some(PagedAttention::new(dev)?),
            };
            let rotary_emb = ropes[&dev.location()].clone();
            let cca = Zaya1Cca::load(cfg, vb_i_proj.pp("self_attn"), rotary_emb, paged_attn)?;
            let post_attn_res = ResidualScale::load(
                vb_i_norm.pp("post_attention_residual_scale"),
                cfg.hidden_size,
            )?;
            let ffn_norm = RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb_i_norm.pp("post_attention_layernorm"),
            )?;
            let router = Zaya1Router::load(cfg, vb_i_norm.pp("mlp").pp("gate"), layer_idx)?;
            let experts = MoEExperts::new(
                &MoEExpertsConfig {
                    num_experts: cfg.num_experts(),
                    num_experts_per_tok: 1,
                    hidden_size: cfg.hidden_size,
                    moe_intermediate_size: cfg.moe_intermediate_size(),
                    expert_proj_names: ExpertProjNames::DEFAULT,
                    gated: true,
                },
                vb_i_proj.pp("mlp"),
                dev.clone(),
                &comm,
                normal_loading_metadata.loading_isq,
                &cfg.quantization_config,
                Activation::Silu,
            )?;
            let post_mlp_res =
                ResidualScale::load(vb_i_norm.pp("post_mlp_residual_scale"), cfg.hidden_size)?;

            layers.push(Zaya1Layer {
                attn_norm,
                cca,
                post_attn_res,
                ffn_norm,
                router,
                experts,
                post_mlp_res,
            });
        }

        let norm = RmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            mapper.set_nm_device(vb_m.pp("norm"), false),
        )?;
        let lm_head: Arc<dyn QuantMethod> = if cfg.tie_word_embeddings {
            embed_tokens.clone()
        } else {
            ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.vocab_size,
                &cfg.quantization_config,
                false,
                mapper.set_nm_device(vb.pp("lm_head"), normal_loading_metadata.loading_isq),
            )?
        };

        let n_layers = cfg.num_hidden_layers;
        let head_dim = cfg.head_dim();
        let n_qk = (cfg.num_attention_heads + cfg.num_key_value_heads) * head_dim;
        let mut layer_types = Vec::with_capacity(2 * n_layers);
        layer_types.extend(std::iter::repeat_n(HybridLayerType::Attention, n_layers));
        layer_types.extend(std::iter::repeat_n(HybridLayerType::Recurrent, n_layers));

        let mut layer_devices = Vec::with_capacity(2 * n_layers);
        for i in 0..n_layers {
            layer_devices.push(
                mapper
                    .device_for(i, false)
                    .unwrap_or(&normal_loading_metadata.real_device)
                    .clone(),
            );
        }
        for i in 0..n_layers {
            layer_devices.push(layer_devices[i].clone());
        }

        let cache = HybridCache::new(
            HybridCacheConfig {
                initial_capacity: None,
                layer_types,
                max_seq_len: cfg.max_position_embeddings,
                recurrent: RecurrentLayerConfig {
                    conv_dim: n_qk,
                    conv_width: 2 * (cfg.conv_kernel() - 1),
                    state: RecurrentStateSpec::Opaque {
                        dims: vec![head_dim],
                    },
                    recurrent_dtype: Some(DType::F32),
                },
                auxiliary: Vec::new(),
            },
            dtype,
            &layer_devices,
        )?;

        Ok(Self {
            embed_tokens,
            res_scale_in,
            res_scale_in_b,
            layers,
            norm,
            lm_head,
            cache: EitherCache::Hybrid(Arc::new(Mutex::new(cache))),
            device: normal_loading_metadata.real_device,
            cfg: cfg.model_config_metadata(),
            mapper,
            max_seq_len: cfg.max_position_embeddings,
            dtype,
        })
    }

    pub fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let mut x = self.embed_tokens.embedding_forward(input_ids, self.dtype)?;
        x = x
            .to_dtype(DType::F32)?
            .broadcast_add(&self.res_scale_in_b)?
            .broadcast_mul(&self.res_scale_in)?
            .to_dtype(self.dtype)?;

        let recurrent_metadata = ctx.recurrent_metadata().cloned();
        let packed_query_lens = if ctx.flash_params().packed {
            ctx.paged_input_metadata()
                .and_then(|metadata| metadata.query_lens.clone())
        } else {
            None
        };
        let use_existing_state = recurrent_metadata
            .as_ref()
            .is_some_and(|m| m.batch_kind() == RecurrentBatchKind::Decode)
            || !ctx.starts_sequences();

        let mut hybrid_cache = self.cache.hybrid();
        let paged_offsets = ForwardMaskCache::Paged(ctx.seqlen_offsets());
        let past = match ctx.is_paged() {
            true => &paged_offsets as &dyn crate::layers::masker::PastKvLenCache,
            false => &*hybrid_cache,
        };
        let masked = !ctx.is_paged() || ctx.is_first_prompt_chunk();
        let mask = match masked {
            true => CausalMasker.make_causal_mask(
                input_ids,
                past,
                x.dtype(),
                &CausalMaskConfig::default(),
            )?,
            false => AttentionMask::None,
        };
        let mask = DeviceMappedMask::new(mask, &*self.mapper)?;

        let n_layers = self.layers.len();
        let mut router_state: Option<Tensor> = None;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            x = self.mapper.map(x, layer_idx)?;
            if let Some(rs) = router_state.take() {
                router_state = Some(self.mapper.map(rs, layer_idx)?);
            }

            let recr_slot = n_layers + layer_idx;
            let indices = hybrid_cache.state_indices_for_layer(recr_slot)?;
            let (mut conv_state, mut v_state) = if let Some(indices) = indices.as_ref() {
                let Some(HybridLayerCache::Recurrent(pool)) = hybrid_cache.get_mut(recr_slot)
                else {
                    inference_tensor::bail!("zaya1: missing recurrent pool at slot {recr_slot}");
                };
                (
                    pool.gather_conv_state(indices)?,
                    pool.gather_recurrent_state(indices)?,
                )
            } else {
                let b_sz = x.dim(0)?;
                let n_qk = (layer.cca.num_heads + layer.cca.num_kv_heads) * layer.cca.head_dim;
                (
                    Tensor::zeros((b_sz, n_qk, 2), DType::F32, x.device())?,
                    Tensor::zeros((b_sz, layer.cca.head_dim), DType::F32, x.device())?,
                )
            };

            let residual = x.clone();
            let normed = layer.attn_norm.forward(&x)?;
            let attn_out = {
                let Some(HybridLayerCache::Attention(kv_cache)) = hybrid_cache.get_mut(layer_idx)
                else {
                    inference_tensor::bail!("zaya1: missing attention cache at slot {layer_idx}");
                };
                layer.cca.forward(
                    &normed,
                    &mask.get(x.device()),
                    kv_cache,
                    &mut conv_state,
                    &mut v_state,
                    use_existing_state,
                    packed_query_lens.as_deref(),
                    ctx,
                    layer_idx,
                )?
            };

            if let Some(indices) = indices.as_ref()
                && let Some(HybridLayerCache::Recurrent(pool)) = hybrid_cache.get_mut(recr_slot)
            {
                pool.scatter_conv_state(indices, &conv_state)?;
                pool.scatter_recurrent_state(indices, &v_state)?;
            }

            let residual = layer.post_attn_res.apply(&attn_out, &residual)?;
            let ffn_in = layer.ffn_norm.forward(&residual)?;
            let (topk_weights, topk_ids) = layer.router.forward(&ffn_in, &mut router_state)?;
            let moe_out = layer.experts.forward(&ffn_in, topk_weights, &topk_ids)?;
            x = layer.post_mlp_res.apply(&moe_out, &residual)?;
        }

        let x = self.mapper.cast_nm_device(&x, false)?;
        let x = self.norm.forward(&x)?;
        let x = ctx.logits(&x)?;
        self.lm_head.forward(&x)
    }
}

impl IsqModel for Zaya1Model {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_m = uvb.pp("model");
        uvb_m.pp("embed_tokens").add(&self.embed_tokens);
        uvb_m.add_tensor("input_hidden_states.weight", self.res_scale_in.clone());
        uvb_m.add_tensor("input_hidden_states.bias", self.res_scale_in_b.clone());
        uvb_m.pp("norm").add(&self.norm);
        uvb.to_safetensors()
    }
}

impl AnyMoeBaseModelMixin for Zaya1Model {}
impl SpeculativeTargetMixin for Zaya1Model {}

impl NormalModel for Zaya1Model {
    fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        self.forward(input_ids, ctx)
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn cache(&self) -> &EitherCache {
        &self.cache
    }

    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    fn config(&self) -> &ModelConfigMetadata {
        &self.cfg
    }
}

impl ModelConfigLike for Zaya1Config {
    fn max_seq_len(&self) -> usize {
        self.max_position_embeddings
    }
    fn num_layers(&self) -> usize {
        self.num_hidden_layers
    }
    fn hidden_size(&self) -> usize {
        self.hidden_size
    }
    fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads
    }
    fn num_attn_heads(&self) -> usize {
        self.num_attention_heads
    }
    fn k_head_dim(&self) -> usize {
        self.head_dim()
    }
    fn v_head_dim(&self) -> usize {
        self.head_dim()
    }
}
