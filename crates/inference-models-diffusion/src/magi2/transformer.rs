//! MAGI-2 Diffusion Transformer (`Magi2Transformer`) with:
//! - Manifold-Constrained Hyper-Connections (mHC, 20-iter Sinkhorn doubly-stochastic mixing)
//! - Grouped-Query Attention with QK-norm, sigmoid output gate, attention sinks, and 4-axis Fourier RoPE
//! - Dense SwiGLU7 MLP layers (`mm_layers`, per-modality weights)
//! - Multi-Head Latent MoE layers (`moe_layers`: 16 heads x 256 experts, sigmoid router with
//!   `expert_bias`, L1 normalization * `route_scale`, shared + modality-specific experts)
//! - Both **Resident** (in-memory) and **Streaming** (layer-by-layer + expert-sliced directly from
//!   `Magi2ShardStore` mmap so 215 GB W3A8 / 965 GB BF16 checkpoints run in low VRAM).

use std::sync::Arc;

use inference_tensor::{DType, Device, Result, Tensor};

use crate::magi2::rope::{FourierRope, apply_rope};
use crate::magi2::streaming::Magi2ShardStore;
use crate::magi2::w3a8::{Magi2Linear, rotate_groups};
use crate::magi2::{AUDIO_MODALITY, Magi2Config, NUM_MODALITY, TEXT_MODALITY, VIDEO_MODALITY};

/// Execution mode for `Magi2Transformer`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Magi2ExecutionMode {
    /// Keep all transformer layers and experts resident on `device`.
    Resident,
    /// Stream one transformer layer at a time from mmap'd safetensors shards, slicing only the
    /// active routed experts per MoE head so peak VRAM stays tiny.
    Streaming,
}

/// Modality-sorting permutation for one forward pass (`VIDEO`, `AUDIO`, `TEXT` contiguous slices).
pub struct ForwardContext {
    pub perm: Tensor,
    pub inv_perm: Tensor,
    pub sizes: [usize; NUM_MODALITY],
    pub valid: usize,
}

impl ForwardContext {
    pub fn new(modality: &[u32], valid: usize, device: &Device) -> Result<Self> {
        let n = modality.len();
        let mut buckets: [Vec<u32>; NUM_MODALITY] = [Vec::new(), Vec::new(), Vec::new()];
        for (idx, &m) in modality.iter().enumerate() {
            let b = (m as usize).min(NUM_MODALITY - 1);
            buckets[b].push(idx as u32);
        }
        let sizes = [buckets[0].len(), buckets[1].len(), buckets[2].len()];
        let mut perm_vec = Vec::with_capacity(n);
        for b in &buckets {
            perm_vec.extend_from_slice(b);
        }
        let mut inv_vec = vec![0u32; n];
        for (sorted_pos, &orig_pos) in perm_vec.iter().enumerate() {
            inv_vec[orig_pos as usize] = sorted_pos as u32;
        }
        let perm = Tensor::from_vec(perm_vec, (n,), device)?;
        let inv_perm = Tensor::from_vec(inv_vec, (n,), device)?;
        Ok(Self {
            perm,
            inv_perm,
            sizes,
            valid,
        })
    }
}

/// RMSNorm over the last dim in FP32; supports unscaled (`weight = None`) or per-modality `[E * dim]`.
pub fn rms_norm(
    x: &Tensor,
    weight: Option<&Tensor>,
    sizes: &[usize],
    eps: f64,
    out_dtype: DType,
) -> Result<Tensor> {
    let t = x.to_dtype(DType::F32)?;
    let last_dim = *t.dims().last().unwrap();
    let mean_sq = t.sqr()?.mean_keepdim(t.rank() - 1)?;
    let normed = t.broadcast_div(&(mean_sq + eps)?.sqrt()?)?;
    let Some(w) = weight else {
        return normed.to_dtype(out_dtype);
    };
    let wf = w.to_dtype(DType::F32)?;
    let num_mod = wf.elem_count() / last_dim;
    if num_mod == 1 {
        let mut shape = vec![1usize; normed.rank()];
        shape[normed.rank() - 1] = last_dim;
        return normed
            .broadcast_mul(&wf.reshape(shape)?)?
            .to_dtype(out_dtype);
    }
    let wf = wf.reshape((num_mod, last_dim))?;
    let mut parts = Vec::with_capacity(num_mod);
    let mut offset = 0usize;
    for (m, &sz) in sizes.iter().enumerate() {
        if sz == 0 {
            continue;
        }
        let slice = normed.narrow(0, offset, sz)?;
        let mut w_shape = vec![1usize; normed.rank()];
        w_shape[normed.rank() - 1] = last_dim;
        let wm = wf.narrow(0, m, 1)?.reshape(w_shape)?;
        parts.push(slice.broadcast_mul(&wm)?);
        offset += sz;
    }
    let refs: Vec<&Tensor> = parts.iter().collect();
    Tensor::cat(&refs, 0)?.to_dtype(out_dtype)
}

/// Clamped SwiGLU in FP32: `gate.clamp(max=7) * sigmoid(1.702 * gate) * (linear.clamp(-7, 7) + 1)`.
pub fn swiglu7_pair(gate: &Tensor, linear: &Tensor) -> Result<Tensor> {
    let g = gate.to_dtype(DType::F32)?.minimum(7.0f32)?;
    let l = linear.to_dtype(DType::F32)?.clamp(-7.0f32, 7.0f32)?;
    let sig = inference_tensor::nn::ops::sigmoid(&(&g * 1.702f64)?)?;
    (g * sig)? * (l + 1.0f64)?
}

/// `swiglu7_pair` over `[gate | linear]` concatenated along the last dimension.
pub fn swiglu7(x: &Tensor) -> Result<Tensor> {
    let last = *x.dims().last().unwrap();
    let half = last / 2;
    let gate = x.narrow(x.rank() - 1, 0, half)?;
    let linear = x.narrow(x.rank() - 1, half, half)?;
    swiglu7_pair(&gate, &linear)
}

/// Grouped-query softmax attention with per-head attention sinks (`sinks [H]` fp32).
///
/// Each sink joins every row's softmax denominator with no value (`exp(sink)` added to the
/// partition function), rescaling the attention output by `sum(exp(logits)) / (sum(exp(logits)) + exp(sink))`.
/// Padding rows `>= valid` output zeros.
pub fn attention_with_sinks(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    sinks: &Tensor,
    valid: usize,
) -> Result<Tensor> {
    let (s, h, d) = q.dims3()?;
    let g = k.dim(1)?;
    let rep = h / g;
    let scale = (d as f64).powf(-0.5);
    let out_dtype = q.dtype();

    if valid == 0 {
        return Tensor::zeros((s, h, d), out_dtype, q.device());
    }

    let qv = q
        .narrow(0, 0, valid)?
        .transpose(0, 1)?
        .to_dtype(DType::F32)?; // [H, valid, D]
    let kv_base = k
        .narrow(0, 0, valid)?
        .transpose(0, 1)?
        .to_dtype(DType::F32)?; // [G, valid, D]
    let vv_base = v
        .narrow(0, 0, valid)?
        .transpose(0, 1)?
        .to_dtype(DType::F32)?; // [G, valid, D]
    let (kv, vv) = if rep == 1 {
        (kv_base, vv_base)
    } else {
        let kv = kv_base
            .unsqueeze(1)?
            .expand((g, rep, valid, d))?
            .reshape((h, valid, d))?
            .contiguous()?;
        let vv = vv_base
            .unsqueeze(1)?
            .expand((g, rep, valid, d))?
            .reshape((h, valid, d))?
            .contiguous()?;
        (kv, vv)
    };
    let kt = kv.transpose(1, 2)?.contiguous()?; // [H, D, valid]
    let sink_col = sinks.to_dtype(DType::F32)?.reshape((h, 1, 1))?;

    const CHUNK_Q: usize = 512;
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < valid {
        let len = (valid - start).min(CHUNK_Q);
        let q_chunk = qv.narrow(1, start, len)?.contiguous()?; // [H, len, D]
        let logits = (q_chunk.matmul(&kt)? * scale)?; // [H, len, valid]
        let row_max = logits.max_keepdim(2)?;
        let max_l = row_max.broadcast_maximum(&sink_col)?;
        let exp_l = logits.broadcast_sub(&max_l)?.exp()?;
        let exp_sink = sink_col.broadcast_sub(&max_l)?.exp()?;
        let denom = (exp_l.sum_keepdim(2)? + exp_sink)?;
        let probs = exp_l.broadcast_div(&denom)?;
        let ctx = probs.matmul(&vv)?; // [H, len, D]
        chunks.push(ctx.transpose(0, 1)?.to_dtype(out_dtype)?); // [len, H, D]
        start += len;
    }
    if valid < s {
        chunks.push(Tensor::zeros((s - valid, h, d), out_dtype, q.device())?);
    }
    if chunks.len() == 1 {
        Ok(chunks.remove(0))
    } else {
        let refs: Vec<&Tensor> = chunks.iter().collect();
        Tensor::cat(&refs, 0)
    }
}

/// Manifold-constrained hyper-connection (`HyperConnection`) around one branch.
pub struct HyperConnection {
    pub n: usize,
    pub proj: Magi2Linear,
    pub bias: Tensor,
}

impl HyperConnection {
    const SINKHORN_ITERS: usize = 20;
    const EPS: f64 = 1e-12;

    pub fn load(
        store: &Magi2ShardStore,
        prefix: &str,
        n: usize,
        num_modality: usize,
        device: &Device,
    ) -> Result<Self> {
        let proj =
            store.load_linear(&format!("{prefix}.proj"), num_modality, device, DType::F32)?;
        let bias = store.load_tensor(&format!("{prefix}.bias"), device, DType::F32)?;
        Ok(Self { n, proj, bias })
    }

    /// `s [T, n, c]` -> `(h_post [T, n], h_res [T, n, n], mixed [T, c])`.
    pub fn pre(&self, s: &Tensor, ctx: &ForwardContext) -> Result<(Tensor, Tensor, Tensor)> {
        let (t, n, c) = s.dims3()?;
        debug_assert_eq!(n, self.n);
        let flat = s.reshape((t, n * c))?;
        let x = rms_norm(&flat, None, &[], 1e-6, DType::F32)?;
        let h = self
            .proj
            .forward(&x, &ctx.sizes)?
            .broadcast_add(&self.bias)?;
        let pre = h.narrow(1, 0, n)?;
        let post = h.narrow(1, n, n)?;
        let res = h.narrow(1, 2 * n, n * n)?.reshape((t, n, n))?;

        let mut m = (inference_tensor::nn::ops::softmax_last_dim(&res)? + Self::EPS)?;
        for _ in 0..Self::SINKHORN_ITERS {
            let col_sum = (m.sum_keepdim(1)? + Self::EPS)?;
            m = m.broadcast_div(&col_sum)?;
            let row_sum = (m.sum_keepdim(2)? + Self::EPS)?;
            m = m.broadcast_div(&row_sum)?;
        }

        let sf = s.to_dtype(DType::F32)?;
        let pre_w = inference_tensor::nn::ops::sigmoid(&pre)?
            .to_dtype(s.dtype())?
            .to_dtype(DType::F32)?
            .reshape((t, 1, n))?;
        let mixed = pre_w.matmul(&sf)?.reshape((t, c))?.to_dtype(s.dtype())?;
        let h_post = (inference_tensor::nn::ops::sigmoid(&post)? * 2.0)?.to_dtype(s.dtype())?;
        Ok((h_post, m.to_dtype(s.dtype())?, mixed))
    }

    /// `s [T, n, c]`, `out [T, c]`, `h_post [T, n]`, `h_res [T, n, n]` -> `[T, n, c]`.
    pub fn post(s: &Tensor, out: &Tensor, h_post: &Tensor, h_res: &Tensor) -> Result<Tensor> {
        let (t, n, c) = s.dims3()?;
        let sf = s.to_dtype(DType::F32)?;
        let out_f = out.to_dtype(DType::F32)?.reshape((t, 1, c))?;
        let hp = h_post.to_dtype(DType::F32)?.reshape((t, n, 1))?;
        let hr = h_res.to_dtype(DType::F32)?;
        let spread = hp.matmul(&out_f)?; // [T, n, c]
        let mixed = hr.matmul(&sf)?; // [T, n, c]
        (mixed + spread)?.to_dtype(s.dtype())
    }
}

pub struct Magi2Attention {
    num_heads_q: usize,
    num_heads_kv: usize,
    head_dim: usize,
    q_size: usize,
    kv_size: usize,
    pre_norm: Tensor,
    linear_g: Magi2Linear,
    linear_qkv: Magi2Linear,
    linear_proj: Magi2Linear,
    sinks: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
}

impl Magi2Attention {
    pub fn load(
        store: &Magi2ShardStore,
        prefix: &str,
        cfg: &Magi2Config,
        num_modality: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let q_size = cfg.num_heads_q * cfg.head_dim;
        let kv_size = cfg.num_heads_kv * cfg.head_dim;
        Ok(Self {
            num_heads_q: cfg.num_heads_q,
            num_heads_kv: cfg.num_heads_kv,
            head_dim: cfg.head_dim,
            q_size,
            kv_size,
            pre_norm: store.load_tensor(
                &format!("{prefix}.pre_norm.weight"),
                device,
                DType::F32,
            )?,
            linear_g: store.load_linear(
                &format!("{prefix}.linear_g"),
                num_modality,
                device,
                DType::F32,
            )?,
            linear_qkv: store.load_linear(
                &format!("{prefix}.linear_qkv"),
                num_modality,
                device,
                dtype,
            )?,
            linear_proj: store.load_linear(
                &format!("{prefix}.linear_proj"),
                num_modality,
                device,
                dtype,
            )?,
            sinks: store.load_tensor(&format!("{prefix}.sinks"), device, DType::F32)?,
            q_norm: store.load_tensor(&format!("{prefix}.q_norm.weight"), device, DType::F32)?,
            k_norm: store.load_tensor(&format!("{prefix}.k_norm.weight"), device, DType::F32)?,
        })
    }

    pub fn forward(&self, x: &Tensor, rope: &Tensor, ctx: &ForwardContext) -> Result<Tensor> {
        let rows = x.dim(0)?;
        let dtype = x.dtype();
        let x = rms_norm(x, Some(&self.pre_norm), &ctx.sizes, 1e-6, dtype)?;
        let g = self
            .linear_g
            .forward(&x.to_dtype(DType::F32)?, &ctx.sizes)?;
        let qkv = self.linear_qkv.forward(&x, &ctx.sizes)?;
        let q = qkv.narrow(1, 0, self.q_size)?;
        let k = qkv.narrow(1, self.q_size, self.kv_size)?;
        let v = qkv.narrow(1, self.q_size + self.kv_size, self.kv_size)?;

        let q = rms_norm(
            &q.contiguous()?
                .reshape((rows, self.num_heads_q, self.head_dim))?,
            Some(&self.q_norm),
            &ctx.sizes,
            1e-6,
            DType::F32,
        )?
        .contiguous()?
        .index_select(&ctx.inv_perm, 0)?;
        let k = rms_norm(
            &k.contiguous()?
                .reshape((rows, self.num_heads_kv, self.head_dim))?,
            Some(&self.k_norm),
            &ctx.sizes,
            1e-6,
            DType::F32,
        )?
        .contiguous()?
        .index_select(&ctx.inv_perm, 0)?;
        let v = v
            .contiguous()?
            .reshape((rows, self.num_heads_kv, self.head_dim))?
            .index_select(&ctx.inv_perm, 0)?;

        let q = apply_rope(&q, rope, dtype)?;
        let k = apply_rope(&k, rope, dtype)?;
        let out = attention_with_sinks(&q, &k, &v, &self.sinks, ctx.valid)?;

        let gate = inference_tensor::nn::ops::sigmoid(&g)?.reshape((rows, self.num_heads_q, 1))?;
        let out_sorted = out
            .contiguous()?
            .index_select(&ctx.perm, 0)?
            .to_dtype(DType::F32)?
            .broadcast_mul(&gate)?
            .reshape((rows, self.q_size))?
            .to_dtype(dtype)?;
        self.linear_proj.forward(&out_sorted, &ctx.sizes)
    }
}

pub struct Magi2DenseMlp {
    pre_norm: Tensor,
    gate_up_proj: Magi2Linear,
    down_proj: Magi2Linear,
}

impl Magi2DenseMlp {
    pub fn load(
        store: &Magi2ShardStore,
        prefix: &str,
        num_modality: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        Ok(Self {
            pre_norm: store.load_tensor(
                &format!("{prefix}.pre_norm.weight"),
                device,
                DType::F32,
            )?,
            gate_up_proj: store.load_linear(
                &format!("{prefix}.gate_up_proj"),
                num_modality,
                device,
                dtype,
            )?,
            down_proj: store.load_linear(
                &format!("{prefix}.down_proj"),
                num_modality,
                device,
                dtype,
            )?,
        })
    }

    pub fn forward(&self, x: &Tensor, ctx: &ForwardContext) -> Result<Tensor> {
        let dtype = x.dtype();
        let x = rms_norm(x, Some(&self.pre_norm), &ctx.sizes, 1e-6, dtype)?;
        let h = swiglu7(&self.gate_up_proj.forward(&x, &ctx.sizes)?)?.to_dtype(dtype)?;
        self.down_proj.forward(&h, &ctx.sizes)
    }
}

enum ExpertBankStorage {
    /// All experts loaded in memory (`W_gate_up [H*E, 2*f, d]`, `W_down [H*E, d, f]`).
    Resident {
        w_gate_up: Tensor,
        gu_convrot: usize,
        w_down: Tensor,
        dn_convrot: usize,
    },
    /// Stream individual routed experts on demand directly from the memory-mapped `Magi2ShardStore`.
    Streaming {
        store: Arc<Magi2ShardStore>,
        gu_prefix: String,
        dn_prefix: String,
        gu_convrot: usize,
        dn_convrot: usize,
    },
}

pub struct MultiHeadMoE {
    num_heads: usize,
    num_experts: usize,
    top_k: usize,
    route_scale: f32,
    d_head: usize,
    d_expert: usize,
    router_weight: Tensor,      // [num_heads * num_experts, d_head] F32
    router_expert_bias: Tensor, // [num_heads * num_experts] F32
    experts: ExpertBankStorage,
}

impl MultiHeadMoE {
    pub fn load(
        store: &Arc<Magi2ShardStore>,
        prefix: &str,
        mid: usize,
        cfg: &Magi2Config,
        mode: Magi2ExecutionMode,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let moe = &cfg.moe_config;
        let d_head = mid / moe.num_heads;
        let router_weight =
            store.load_tensor(&format!("{prefix}.router.weight"), device, DType::F32)?;
        let router_expert_bias =
            store.load_tensor(&format!("{prefix}.router.expert_bias"), device, DType::F32)?;
        let gu_prefix = format!("{prefix}.W_gate_up");
        let dn_prefix = format!("{prefix}.W_down");

        let gu_convrot = store
            .read_comfy_quant(&gu_prefix)?
            .map_or(0, |m| m.convrot_groupsize);
        let dn_convrot = store
            .read_comfy_quant(&dn_prefix)?
            .map_or(0, |m| m.convrot_groupsize);

        let experts = match mode {
            Magi2ExecutionMode::Streaming => ExpertBankStorage::Streaming {
                store: Arc::clone(store),
                gu_prefix,
                dn_prefix,
                gu_convrot,
                dn_convrot,
            },
            Magi2ExecutionMode::Resident => {
                let total_e = moe.num_heads * moe.num_experts;
                let mut gu_list = Vec::with_capacity(total_e);
                let mut dn_list = Vec::with_capacity(total_e);
                for i in 0..total_e {
                    let (gu, _) = store.load_expert_slice(&gu_prefix, i, device, dtype)?;
                    let (dn, _) = store.load_expert_slice(&dn_prefix, i, device, dtype)?;
                    gu_list.push(gu);
                    dn_list.push(dn);
                }
                let gu_refs: Vec<&Tensor> = gu_list.iter().collect();
                let dn_refs: Vec<&Tensor> = dn_list.iter().collect();
                ExpertBankStorage::Resident {
                    w_gate_up: Tensor::stack(&gu_refs, 0)?,
                    gu_convrot,
                    w_down: Tensor::stack(&dn_refs, 0)?,
                    dn_convrot,
                }
            }
        };

        Ok(Self {
            num_heads: moe.num_heads,
            num_experts: moe.num_experts,
            top_k: moe.top_k,
            route_scale: moe.route_scale,
            d_head,
            d_expert: moe.expert_intermediate_size,
            router_weight,
            router_expert_bias,
            experts,
        })
    }

    fn load_expert(
        &self,
        global_expert_idx: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<(Tensor, Tensor)> {
        match &self.experts {
            ExpertBankStorage::Resident {
                w_gate_up, w_down, ..
            } => Ok((
                w_gate_up.narrow(0, global_expert_idx, 1)?.squeeze(0)?,
                w_down.narrow(0, global_expert_idx, 1)?.squeeze(0)?,
            )),
            ExpertBankStorage::Streaming {
                store,
                gu_prefix,
                dn_prefix,
                ..
            } => {
                let (gu, _) =
                    store.load_expert_slice(gu_prefix, global_expert_idx, device, dtype)?;
                let (dn, _) =
                    store.load_expert_slice(dn_prefix, global_expert_idx, device, dtype)?;
                Ok((gu, dn))
            }
        }
    }

    fn convrot_sizes(&self) -> (usize, usize) {
        match &self.experts {
            ExpertBankStorage::Resident {
                gu_convrot,
                dn_convrot,
                ..
            }
            | ExpertBankStorage::Streaming {
                gu_convrot,
                dn_convrot,
                ..
            } => (*gu_convrot, *dn_convrot),
        }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let s = x.dim(0)?;
        let dtype = x.dtype();
        let device = x.device();
        let (gu_rot, dn_rot) = self.convrot_sizes();
        let heads = x.reshape((s, self.num_heads, self.d_head))?;
        let heads_f = heads.to_dtype(DType::F32)?;

        let mut head_outputs = Vec::with_capacity(self.num_heads);
        for h in 0..self.num_heads {
            let x_h = heads.narrow(1, h, 1)?.squeeze(1)?.contiguous()?; // [S, d_head]
            let x_hf = heads_f.narrow(1, h, 1)?.squeeze(1)?.contiguous()?; // [S, d_head] F32

            let gate_w = self
                .router_weight
                .narrow(0, h * self.num_experts, self.num_experts)?; // [E, d_head]
            let bias_h = self
                .router_expert_bias
                .narrow(0, h * self.num_experts, self.num_experts)?
                .reshape((1, self.num_experts))?;

            // Sigmoid router with expert_bias steering selection only (not weights).
            let scores = inference_tensor::nn::ops::sigmoid(&x_hf.matmul(&gate_w.t()?)?)?; // [S, E]
            let biased = scores.broadcast_add(&bias_h)?;
            let scores_vec = scores.flatten_all()?.to_vec1::<f32>()?;
            let biased_vec = biased.flatten_all()?.to_vec1::<f32>()?;

            // Group token assignments by expert on host (exact top-k + L1 norm * route_scale).
            let mut per_expert: Vec<Vec<(u32, f32)>> = vec![Vec::new(); self.num_experts];
            for tok in 0..s {
                let row_b = &biased_vec[tok * self.num_experts..(tok + 1) * self.num_experts];
                let row_s = &scores_vec[tok * self.num_experts..(tok + 1) * self.num_experts];
                let mut idx_vals: Vec<(usize, f32)> = row_b.iter().copied().enumerate().collect();
                idx_vals.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let chosen = &idx_vals[..self.top_k.min(self.num_experts)];
                let norm: f32 = chosen
                    .iter()
                    .map(|&(e, _)| row_s[e].abs())
                    .sum::<f32>()
                    .max(1e-12);
                for &(e, _) in chosen {
                    let w = (row_s[e] / norm) * self.route_scale;
                    per_expert[e].push((tok as u32, w));
                }
            }

            // Pre-rotate head activations once if expert W_gate_up uses ConvRot.
            let x_h_rot = if gu_rot > 0 {
                rotate_groups(&x_h, gu_rot)?
            } else {
                x_h
            }
            .contiguous()?;

            let mut acc = Tensor::zeros((s, self.d_head), DType::F32, device)?;
            for (e, assigns) in per_expert.iter().enumerate() {
                if assigns.is_empty() {
                    continue;
                }
                let tok_ids: Vec<u32> = assigns.iter().map(|&(t, _)| t).collect();
                let weights: Vec<f32> = assigns.iter().map(|&(_, w)| w).collect();
                let n_tok = tok_ids.len();
                let tok_t = Tensor::from_vec(tok_ids, (n_tok,), device)?;
                let w_t = Tensor::from_vec(weights, (n_tok, 1), device)?;

                let rows = x_h_rot.index_select(&tok_t, 0)?;
                let (w_gu, w_dn) = self.load_expert(h * self.num_experts + e, device, dtype)?;
                let gu = rows.matmul(&w_gu.t()?)?; // [n_tok, 2 * d_expert]
                let gate = gu.narrow(1, 0, self.d_expert)?;
                let up = gu.narrow(1, self.d_expert, self.d_expert)?;
                let hidden = swiglu7_pair(&gate, &up)?.to_dtype(dtype)?;
                let hidden_rot = if dn_rot > 0 {
                    rotate_groups(&hidden, dn_rot)?
                } else {
                    hidden
                };
                let out_e = hidden_rot
                    .matmul(&w_dn.t()?)?
                    .to_dtype(DType::F32)?
                    .broadcast_mul(&w_t)?;
                acc = acc.index_add(&tok_t, &out_e, 0)?;
            }
            head_outputs.push(acc.to_dtype(dtype)?);
        }

        let refs: Vec<&Tensor> = head_outputs.iter().collect();
        Tensor::cat(&refs, 1)
    }
}

pub struct Magi2MoELayer {
    pre_norm: Tensor,
    split_linear: Magi2Linear,
    merge_linear: Magi2Linear,
    moe_mlp: MultiHeadMoE,
    shared_gate_up_proj: Magi2Linear,
    shared_down_proj: Magi2Linear,
    modality_gate_up_proj: Magi2Linear,
    modality_down_proj: Magi2Linear,
}

impl Magi2MoELayer {
    pub fn load(
        store: &Arc<Magi2ShardStore>,
        prefix: &str,
        cfg: &Magi2Config,
        mode: Magi2ExecutionMode,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let mid = cfg.split_merge_width();
        Ok(Self {
            pre_norm: store.load_tensor(
                &format!("{prefix}.pre_norm.weight"),
                device,
                DType::F32,
            )?,
            split_linear: store.load_linear(&format!("{prefix}.split_linear"), 1, device, dtype)?,
            merge_linear: store.load_linear(&format!("{prefix}.merge_linear"), 1, device, dtype)?,
            moe_mlp: MultiHeadMoE::load(
                store,
                &format!("{prefix}.moe_mlp"),
                mid,
                cfg,
                mode,
                device,
                dtype,
            )?,
            shared_gate_up_proj: store.load_linear(
                &format!("{prefix}.shared_gate_up_proj"),
                1,
                device,
                dtype,
            )?,
            shared_down_proj: store.load_linear(
                &format!("{prefix}.shared_down_proj"),
                1,
                device,
                dtype,
            )?,
            modality_gate_up_proj: store.load_linear(
                &format!("{prefix}.modality_gate_up_proj"),
                NUM_MODALITY,
                device,
                dtype,
            )?,
            modality_down_proj: store.load_linear(
                &format!("{prefix}.modality_down_proj"),
                NUM_MODALITY,
                device,
                dtype,
            )?,
        })
    }

    pub fn forward(&self, x: &Tensor, ctx: &ForwardContext) -> Result<Tensor> {
        let dtype = x.dtype();
        let x = rms_norm(x, Some(&self.pre_norm), &ctx.sizes, 1e-6, dtype)?;
        let split = self.split_linear.forward(&x, &ctx.sizes)?;
        let routed = self
            .merge_linear
            .forward(&self.moe_mlp.forward(&split)?, &ctx.sizes)?;
        let shared = self.shared_down_proj.forward(
            &swiglu7(&self.shared_gate_up_proj.forward(&x, &ctx.sizes)?)?.to_dtype(dtype)?,
            &ctx.sizes,
        )?;
        let specific = self.modality_down_proj.forward(
            &swiglu7(&self.modality_gate_up_proj.forward(&x, &ctx.sizes)?)?.to_dtype(dtype)?,
            &ctx.sizes,
        )?;
        routed + (shared + specific)?
    }
}

enum LayerMlp {
    Dense(Magi2DenseMlp),
    MoE(Box<Magi2MoELayer>),
}

pub struct Magi2TransformerLayer {
    n_streams: usize,
    attention: Magi2Attention,
    mlp: LayerMlp,
    mhc_attn: HyperConnection,
    mhc_mlp: HyperConnection,
}

impl Magi2TransformerLayer {
    pub fn load(
        store: &Arc<Magi2ShardStore>,
        layer_idx: usize,
        cfg: &Magi2Config,
        mode: Magi2ExecutionMode,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let prefix = format!("block.layers.{layer_idx}");
        let num_modality = if cfg.is_mm_layer(layer_idx) {
            NUM_MODALITY
        } else {
            1
        };
        let n = cfg.mhc_config.num_stream;
        let attention = Magi2Attention::load(
            store,
            &format!("{prefix}.attention"),
            cfg,
            num_modality,
            device,
            dtype,
        )?;
        let mlp = if cfg.is_moe_layer(layer_idx) {
            LayerMlp::MoE(Box::new(Magi2MoELayer::load(
                store,
                &format!("{prefix}.mlp"),
                cfg,
                mode,
                device,
                dtype,
            )?))
        } else {
            LayerMlp::Dense(Magi2DenseMlp::load(
                store,
                &format!("{prefix}.mlp"),
                num_modality,
                device,
                dtype,
            )?)
        };
        let mhc_attn = HyperConnection::load(
            store,
            &format!("{prefix}.mhc_attn"),
            n,
            num_modality,
            device,
        )?;
        let mhc_mlp =
            HyperConnection::load(store, &format!("{prefix}.mhc_mlp"), n, num_modality, device)?;
        Ok(Self {
            n_streams: n,
            attention,
            mlp,
            mhc_attn,
            mhc_mlp,
        })
    }

    pub fn forward(&self, x: &Tensor, rope: &Tensor, ctx: &ForwardContext) -> Result<Tensor> {
        let (rows, width) = x.dims2()?;
        let c = width / self.n_streams;
        let s = x.reshape((rows, self.n_streams, c))?;
        let (h_post, h_res, inp) = self.mhc_attn.pre(&s, ctx)?;
        let attn_out = self.attention.forward(&inp, rope, ctx)?;
        let s = HyperConnection::post(&s, &attn_out, &h_post, &h_res)?;
        let (h_post, h_res, inp) = self.mhc_mlp.pre(&s, ctx)?;
        let mlp_out = match &self.mlp {
            LayerMlp::Dense(m) => m.forward(&inp, ctx)?,
            LayerMlp::MoE(m) => m.forward(&inp, ctx)?,
        };
        let s = HyperConnection::post(&s, &mlp_out, &h_post, &h_res)?;
        s.reshape((rows, width))
    }
}

struct LinearWithBias {
    weight: Tensor,
    bias: Option<Tensor>,
}

impl LinearWithBias {
    fn load(
        store: &Magi2ShardStore,
        prefix: &str,
        has_bias: bool,
        device: &Device,
    ) -> Result<Self> {
        let weight = store.load_tensor(&format!("{prefix}.weight"), device, DType::F32)?;
        let bias = if has_bias {
            Some(store.load_tensor(&format!("{prefix}.bias"), device, DType::F32)?)
        } else {
            None
        };
        Ok(Self { weight, bias })
    }

    fn in_features(&self) -> Result<usize> {
        self.weight.dim(1)
    }

    fn out_features(&self) -> Result<usize> {
        self.weight.dim(0)
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = x.to_dtype(DType::F32)?.matmul(&self.weight.t()?)?;
        match &self.bias {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }
}

/// Complete MAGI-2 Diffusion Transformer supporting both Resident and disk-Streaming execution.
pub struct Magi2Transformer {
    pub config: Magi2Config,
    pub mode: Magi2ExecutionMode,
    pub dtype: DType,
    pub device: Device,
    store: Arc<Magi2ShardStore>,
    video_embedder: LinearWithBias,
    text_embedder: LinearWithBias,
    audio_embedder: LinearWithBias,
    final_linear_video: LinearWithBias,
    final_linear_audio: LinearWithBias,
    rope: FourierRope,
    resident_layers: Option<Vec<Magi2TransformerLayer>>,
}

impl Magi2Transformer {
    pub fn load(
        config: Magi2Config,
        store: Arc<Magi2ShardStore>,
        mode: Magi2ExecutionMode,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let video_embedder =
            LinearWithBias::load(&store, "pre_adapter.video_embedder", true, device)?;
        let text_embedder =
            LinearWithBias::load(&store, "pre_adapter.text_embedder", true, device)?;
        let audio_embedder =
            LinearWithBias::load(&store, "pre_adapter.audio_embedder", true, device)?;
        let final_linear_video =
            LinearWithBias::load(&store, "post_adapter.final_linear_video", false, device)?;
        let final_linear_audio =
            LinearWithBias::load(&store, "post_adapter.final_linear_audio", false, device)?;
        let rope = FourierRope::new(
            config.hidden_size / config.num_heads_q,
            config.use_multimodal_rope,
            device,
        )?;

        let resident_layers = match mode {
            Magi2ExecutionMode::Resident => {
                let mut layers = Vec::with_capacity(config.num_layers);
                for i in 0..config.num_layers {
                    layers.push(Magi2TransformerLayer::load(
                        &store, i, &config, mode, device, dtype,
                    )?);
                }
                Some(layers)
            }
            Magi2ExecutionMode::Streaming => None,
        };

        Ok(Self {
            config,
            mode,
            dtype,
            device: device.clone(),
            store,
            video_embedder,
            text_embedder,
            audio_embedder,
            final_linear_video,
            final_linear_audio,
            rope,
            resident_layers,
        })
    }

    fn pre_adapt(&self, x: &Tensor, text: &Tensor, modality: &[u32]) -> Result<Tensor> {
        let n = x.dim(0)?;
        let width = self.config.residual_width();
        let mut out = Tensor::zeros((n, width), self.dtype, &self.device)?;

        let mut text_rows = Vec::new();
        let mut video_rows = Vec::new();
        let mut audio_rows = Vec::new();
        for (i, &m) in modality.iter().enumerate() {
            match m {
                VIDEO_MODALITY => video_rows.push(i as u32),
                AUDIO_MODALITY => audio_rows.push(i as u32),
                TEXT_MODALITY => text_rows.push(i as u32),
                _ => {}
            }
        }

        if !text_rows.is_empty() {
            let idx = Tensor::from_vec(text_rows, (text.dim(0)?,), &self.device)?;
            let proj = self.text_embedder.forward(text)?.to_dtype(self.dtype)?;
            out = out.index_add(&idx, &proj, 0)?;
        }
        if !audio_rows.is_empty() {
            let cnt = audio_rows.len();
            let idx = Tensor::from_vec(audio_rows, (cnt,), &self.device)?;
            let rows = x
                .index_select(&idx, 0)?
                .narrow(1, 0, self.audio_embedder.in_features()?)?
                .contiguous()?;
            let proj = self.audio_embedder.forward(&rows)?.to_dtype(self.dtype)?;
            out = out.index_add(&idx, &proj, 0)?;
        }
        if !video_rows.is_empty() {
            let cnt = video_rows.len();
            let idx = Tensor::from_vec(video_rows, (cnt,), &self.device)?;
            let rows = x
                .index_select(&idx, 0)?
                .narrow(1, 0, self.video_embedder.in_features()?)?
                .contiguous()?;
            let proj = self.video_embedder.forward(&rows)?.to_dtype(self.dtype)?;
            out = out.index_add(&idx, &proj, 0)?;
        }
        Ok(out)
    }

    fn post_adapt(&self, hidden: &Tensor, modality: &[u32]) -> Result<Tensor> {
        let n = hidden.dim(0)?;
        let out_dim = self
            .config
            .video_in_channels
            .max(self.config.audio_in_channels);
        let mut out = Tensor::zeros((n, out_dim), DType::F32, &self.device)?;

        let mut video_rows = Vec::new();
        let mut audio_rows = Vec::new();
        for (i, &m) in modality.iter().enumerate() {
            if m == VIDEO_MODALITY {
                video_rows.push(i as u32);
            } else if m == AUDIO_MODALITY {
                audio_rows.push(i as u32);
            }
        }

        for (rows_vec, linear) in [
            (video_rows, &self.final_linear_video),
            (audio_rows, &self.final_linear_audio),
        ] {
            if rows_vec.is_empty() {
                continue;
            }
            let cnt = rows_vec.len();
            let idx = Tensor::from_vec(rows_vec, (cnt,), &self.device)?;
            let h_rows = hidden.index_select(&idx, 0)?;
            let normed = rms_norm(&h_rows, None, &[], 1e-6, DType::F32)?;
            let y = linear.forward(&normed)?;
            let y_out = linear.out_features()?;
            let y_padded = if y_out < out_dim {
                let pad = Tensor::zeros((cnt, out_dim - y_out), DType::F32, &self.device)?;
                Tensor::cat(&[&y, &pad], 1)?
            } else {
                y
            };
            out = out.index_add(&idx, &y_padded, 0)?;
        }
        Ok(out)
    }

    /// One denoising forward pass. Returns `[L, max(video_in_channels, audio_in_channels)]` in F32.
    pub fn forward(
        &self,
        x: &Tensor,
        text: &Tensor,
        coords: &Tensor,
        modality: &[u32],
        time_features: &Tensor,
        valid: usize,
    ) -> Result<Tensor> {
        let rope = self.rope.forward(coords)?;
        let mut hidden = self.pre_adapt(x, text, modality)?;

        // Overwrite first `time_channel_dim` channels with sinusoidal diffusion-time features.
        let t_dim = time_features.dim(1)?;
        let width = hidden.dim(1)?;
        let tf = time_features.to_dtype(self.dtype)?;
        hidden = if t_dim < width {
            Tensor::cat(&[&tf, &hidden.narrow(1, t_dim, width - t_dim)?], 1)?
        } else {
            tf.narrow(1, 0, width)?
        };

        let ctx = ForwardContext::new(modality, valid, &self.device)?;
        hidden = hidden.index_select(&ctx.perm, 0)?;

        match &self.resident_layers {
            Some(layers) => {
                for layer in layers {
                    hidden = layer.forward(&hidden, &rope, &ctx)?;
                }
            }
            None => {
                for i in 0..self.config.num_layers {
                    let layer = Magi2TransformerLayer::load(
                        &self.store,
                        i,
                        &self.config,
                        Magi2ExecutionMode::Streaming,
                        &self.device,
                        self.dtype,
                    )?;
                    hidden = layer.forward(&hidden, &rope, &ctx)?;
                    // `layer` drops here, immediately freeing its VRAM before loading layer `i + 1`.
                }
            }
        }

        hidden = hidden.index_select(&ctx.inv_perm, 0)?;
        self.post_adapt(&hidden, modality)
    }
}
