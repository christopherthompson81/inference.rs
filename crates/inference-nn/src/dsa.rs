//! DeepSeek Sparse Attention (DSA) lightning indexer, shared by DeepSeek-V3.2 and GLM-5.
//!
//! Each layer scores every cached key with a lightweight multi-head indexer (`wq_b`, `wk`, `k_norm`,
//! `weights_proj`) and restricts main MLA attention to the top `index_topk` causal tokens per query.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::sync::{Arc, Mutex};

use inference_quant::{QuantMethod, QuantizedConfig, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, IndexOp, Module, Result, Tensor, nn::LayerNorm};

use crate::{
    layers::{DeepSeekV2RotaryEmbedding, RmsNorm, layer_norm},
    mla::{MlaKvBProjection, MlaWeights},
    paged_attention::{
        _PAD_SLOT_ID, AuxiliaryPagedLayers, PagedAttention, PagedAttentionInputMetadata, as_cached,
        gather_quantized_kv,
    },
    utils::unvarbuilder::UnVarBuilder,
};

const INDEXER_LAYER_NORM_EPS: f64 = 1e-6;
// Query chunk size for indexer scoring and gathered sparse attention, bounding peak scratch memory.
const DSA_QUERY_SLICE: usize = 128;
const DSA_ATTN_SLICE: usize = 64;

/// Tensor names under a layer's DSA indexer prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DsaNames {
    pub prefix: &'static str,
    pub wq_b: &'static str,
    pub wk: &'static str,
    pub k_norm: &'static str,
    pub weights_proj: &'static str,
    pub kpool_value: Option<&'static str>,
    pub kpool_gate: &'static str,
    pub kpool_ape: &'static str,
    pub kpool_comp_norm: Option<&'static str>,
}

impl DsaNames {
    pub const DEEPSEEK: Self = Self {
        prefix: "indexer",
        wq_b: "wq_b",
        wk: "wk",
        k_norm: "k_norm",
        weights_proj: "weights_proj",
        kpool_value: None,
        kpool_gate: "index_kpool_compress_gate",
        kpool_ape: "index_kpool_compress_ape",
        kpool_comp_norm: None,
    };

    pub const HY4_FLASH: Self = Self {
        prefix: "compressed_indexer",
        wq_b: "query_projection",
        wk: "token_key_projection",
        k_norm: "token_key_norm",
        weights_proj: "head_weight_projection",
        kpool_value: Some("key_value_projection"),
        kpool_gate: "key_gate_projection",
        kpool_ape: "intra_group_ape",
        kpool_comp_norm: Some("key_norm"),
    };
}

/// Hyperparameters of a DSA lightning indexer layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DsaConfig {
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub qk_rope_head_dim: usize,
    /// `false` for DeepSeek-V3.2 (half-split / NeoX RoPE on the indexer), `true` for interleaved RoPE.
    pub interleaved_rope: bool,
    /// Group size for k-pool indexer compression (GLM-5.3-Flash and Hy4-flash use 4); 0 or 1 disables pooling.
    pub index_kpool: usize,
    /// When pooling, always append the incomplete trailing pool (or own group) as raw tokens.
    pub index_kpool_always_select_tail: bool,
    pub norm_eps: f64,
    /// The rotated dims are a head's last (Hy4), not its first.
    pub rope_last: bool,
    /// Weight-only RMSNorm on `k_norm` instead of LayerNorm with bias (Hy4-flash).
    pub k_norm_rms: bool,
    /// Pool unrotated `(value, gate)` from normed keys, then RMSNorm and rotate each pooled key at its first member's position (Hy4-flash).
    pub kpool_post_norm_rope: bool,
    pub names: DsaNames,
}

impl DsaConfig {
    /// What DeepSeek-V3.2 and its followers share.
    pub const DEEPSEEK: Self = Self {
        index_n_heads: 0,
        index_head_dim: 0,
        index_topk: 0,
        qk_rope_head_dim: 0,
        interleaved_rope: false,
        index_kpool: 0,
        index_kpool_always_select_tail: false,
        norm_eps: INDEXER_LAYER_NORM_EPS,
        rope_last: false,
        k_norm_rms: false,
        kpool_post_norm_rope: false,
        names: DsaNames::DEEPSEEK,
    };

    pub fn uses_kpool(&self) -> bool {
        self.index_kpool > 1
    }

    pub fn sparse_threshold(&self) -> usize {
        if self.uses_kpool() {
            if self.kpool_post_norm_rope {
                self.index_topk
            } else if self.index_kpool_always_select_tail {
                self.index_topk + self.index_kpool - 1
            } else {
                0
            }
        } else {
            self.index_topk
        }
    }

    /// Width of each cached auxiliary key/gate vector (includes per-token `(cos, sin)` when post-pool RoPE is enabled).
    pub fn aux_head_dim(&self) -> usize {
        if self.kpool_post_norm_rope && self.qk_rope_head_dim > 0 {
            (self.index_head_dim + self.qk_rope_head_dim / 2).next_multiple_of(8)
        } else {
            self.index_head_dim
        }
    }

    /// Geometry of the auxiliary paged KV layers holding each full DSA layer's indexer keys (and pool gates).
    pub fn auxiliary_paged_layers(&self, num_full_layers: usize) -> AuxiliaryPagedLayers {
        AuxiliaryPagedLayers {
            count: num_full_layers,
            num_attn_heads: 1,
            num_kv_heads: 1,
            head_dim: self.aux_head_dim(),
            attended: false,
            on_fattn: false,
            gathers_kept_cells: false,
            pooled_ratio: 0,
        }
    }
}

/// Top-k selection produced by a `"full"` DSA layer and reused by subsequent `"shared"` DSA layers.
#[derive(Clone)]
pub enum DsaSharedSelection {
    /// Every sequence in the step fits inside `index_topk`; shared layers take the dense fast path.
    Dense,
    /// Non-paged or uncached additive sparse+causal mask `[bs, 1, seq_len, total_len]`.
    AdditiveMask(Tensor),
    /// Paged per-sequence logical top-k indices (`[cur_len, K]` `U32`), one entry per batch item.
    PagedTopk(Vec<Option<Tensor>>),
}

/// Per-model slot passing the most recent `"full"` DSA layer's selection to `"shared"` layers.
#[derive(Default)]
pub struct DsaSharedState {
    inner: Mutex<Option<DsaSharedSelection>>,
}

impl DsaSharedState {
    pub fn set(&self, selection: DsaSharedSelection) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some(selection);
    }

    pub fn get(&self) -> Result<DsaSharedSelection> {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.clone().ok_or_else(|| {
            inference_tensor::Error::msg(
                "shared DSA layer requires top-k indices from a preceding full indexer layer",
            )
        })
    }
}

/// Projected indexer tensors for the current forward step.
pub struct DsaStepInputs {
    /// Rotated indexer queries `[bs, seq_len, index_n_heads, index_head_dim]`.
    pub q: Tensor,
    /// Normed and rotated indexer keys `[bs, seq_len, index_head_dim]` (or unrotated pool values when `kpool_post_norm_rope`).
    pub k: Tensor,
    /// Per-head scaling weights `[bs, seq_len, index_n_heads]` in F32 (already divided by `sqrt(index_n_heads)`).
    pub weights: Tensor,
    /// K-pool compression gate logits `[bs, seq_len, index_head_dim]` when pooling is enabled.
    pub gate: Option<Tensor>,
    /// Rotary embedding for post-pool key rotation (`kpool_post_norm_rope`).
    pub rotary_emb: Option<Arc<DeepSeekV2RotaryEmbedding>>,
    /// Optional 3D M-RoPE position planes `[3, bs, seq_len]` and sections for post-pool key rotation.
    pub mrope: Option<(Tensor, [usize; 3])>,
}

/// Per-sequence lengths and block table rows resolved for a paged DSA step.
pub struct DsaPagedBatch {
    pub cached_lens: Vec<usize>,
    pub cur_lens: Vec<usize>,
    pub block_size: usize,
    pub block_tables: Option<Vec<Vec<u32>>>,
}

impl DsaPagedBatch {
    pub fn max_total_len(&self) -> usize {
        self.cached_lens
            .iter()
            .zip(&self.cur_lens)
            .map(|(&c, &q)| c + q)
            .max()
            .unwrap_or(0)
    }

    pub fn seq_blocks(&self, batch_idx: usize, total_len: usize) -> Result<Vec<u32>> {
        let tables = self.block_tables.as_ref().ok_or_else(|| {
            inference_tensor::Error::msg("DSA paged attention needs block_tables")
        })?;
        let row = tables.get(batch_idx).ok_or_else(|| {
            inference_tensor::Error::msg(format!("missing block_tables row for batch {batch_idx}"))
        })?;
        let num_blocks = total_len.div_ceil(self.block_size).max(1);
        if row.len() < num_blocks {
            inference_tensor::bail!(
                "DSA block_tables row length {} is smaller than needed {} blocks",
                row.len(),
                num_blocks
            );
        }
        Ok(row[..num_blocks].to_vec())
    }

    pub fn seq_cells(&self, batch_idx: usize, total_len: usize) -> Result<Vec<u32>> {
        let blocks = self.seq_blocks(batch_idx, total_len)?;
        let bs_blk = self.block_size;
        let mut cells = Vec::with_capacity(total_len);
        for t in 0..total_len {
            let blk = blocks[t / bs_blk] as usize;
            let cell = blk * bs_blk + (t % bs_blk);
            cells.push(u32::try_from(cell).map_err(inference_tensor::Error::wrap)?);
        }
        Ok(cells)
    }
}

enum KpoolGate {
    Linear(Arc<dyn QuantMethod>),
    Param(Tensor),
}

impl KpoolGate {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Linear(proj) => proj.forward(x),
            Self::Param(w) => {
                let (bs, seq_len, h) = x.dims3()?;
                let out_dim = w.dim(0)?;
                let w = if w.dtype() == x.dtype() {
                    w.clone()
                } else {
                    w.to_dtype(x.dtype())?
                };
                x.reshape((bs * seq_len, h))?
                    .matmul(&w.t()?.contiguous()?)?
                    .reshape((bs, seq_len, out_dim))
            }
        }
    }
}

enum IndexerNorm {
    Layer(LayerNorm),
    Rms(RmsNorm),
}

impl IndexerNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Layer(n) => n.forward(x),
            Self::Rms(n) => n.forward(x),
        }
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        match self {
            Self::Layer(n) => {
                uvb.add_tensor("weight", n.weight().clone());
                if let Some(bias) = n.bias() {
                    uvb.add_tensor("bias", bias.clone());
                }
            }
            Self::Rms(n) => uvb.add(n),
        }
    }
}

/// Lightweight top-k token selector for DeepSeek Sparse Attention.
pub struct DsaIndexer {
    wq_b: Arc<dyn QuantMethod>,
    wk: Arc<dyn QuantMethod>,
    k_norm: IndexerNorm,
    weights_proj: Arc<dyn QuantMethod>,
    kpool_value: Option<Arc<dyn QuantMethod>>,
    kpool_gate: Option<KpoolGate>,
    kpool_ape: Option<Tensor>,
    kpool_comp_norm: Option<RmsNorm>,
    cfg: DsaConfig,
}

impl DsaIndexer {
    pub fn load(
        hidden_size: usize,
        q_lora_rank: usize,
        cfg: DsaConfig,
        quantization_config: &Option<QuantizedConfig>,
        vb: ShardedVarBuilder,
        vb_norms: ShardedVarBuilder,
    ) -> Result<Self> {
        if cfg.qk_rope_head_dim > cfg.index_head_dim {
            inference_tensor::bail!(
                "DSA qk_rope_head_dim ({}) exceeds index_head_dim ({})",
                cfg.qk_rope_head_dim,
                cfg.index_head_dim
            );
        }
        let names = cfg.names;
        let wq_b = ReplicatedLayer::new(
            q_lora_rank,
            cfg.index_n_heads * cfg.index_head_dim,
            quantization_config,
            false,
            vb.pp(names.wq_b),
        )?;
        let wk = ReplicatedLayer::new(
            hidden_size,
            cfg.index_head_dim,
            quantization_config,
            false,
            vb.pp(names.wk),
        )?;
        let k_norm = if cfg.k_norm_rms {
            IndexerNorm::Rms(RmsNorm::new(
                cfg.index_head_dim,
                cfg.norm_eps,
                vb_norms.pp(names.k_norm),
            )?)
        } else {
            IndexerNorm::Layer(layer_norm(
                cfg.index_head_dim,
                cfg.norm_eps,
                vb_norms.pp(names.k_norm),
            )?)
        };
        let weights_proj = ReplicatedLayer::new(
            hidden_size,
            cfg.index_n_heads,
            quantization_config,
            false,
            vb.pp(names.weights_proj),
        )?;
        let (kpool_value, kpool_gate, kpool_ape, kpool_comp_norm) = if cfg.uses_kpool() {
            let value = names
                .kpool_value
                .map(|name| {
                    ReplicatedLayer::new(
                        cfg.index_head_dim,
                        cfg.index_head_dim,
                        quantization_config,
                        false,
                        vb.pp(name),
                    )
                })
                .transpose()?;
            let gate_in_dim = if cfg.kpool_post_norm_rope {
                cfg.index_head_dim
            } else {
                hidden_size
            };
            let gate_sub = vb.pp(names.kpool_gate);
            let gate = if cfg.kpool_post_norm_rope || gate_sub.contains_tensor("weight") {
                KpoolGate::Linear(ReplicatedLayer::new(
                    gate_in_dim,
                    cfg.index_head_dim,
                    quantization_config,
                    false,
                    gate_sub,
                )?)
            } else {
                KpoolGate::Param(vb_norms.get((cfg.index_head_dim, gate_in_dim), names.kpool_gate)?)
            };
            let ape_sub = vb_norms.pp(names.kpool_ape);
            let ape = if ape_sub.contains_tensor("weight") {
                ape_sub.get((cfg.index_kpool, cfg.index_head_dim), "weight")?
            } else {
                vb_norms.get((cfg.index_kpool, cfg.index_head_dim), names.kpool_ape)?
            };
            let comp_norm = names
                .kpool_comp_norm
                .map(|name| RmsNorm::new(cfg.index_head_dim, cfg.norm_eps, vb_norms.pp(name)))
                .transpose()?;
            (
                value,
                Some(gate),
                Some(ape.to_dtype(DType::F32)?),
                comp_norm,
            )
        } else {
            (None, None, None, None)
        };
        Ok(Self {
            wq_b,
            wk,
            k_norm,
            weights_proj,
            kpool_value,
            kpool_gate,
            kpool_ape,
            kpool_comp_norm,
            cfg,
        })
    }

    pub fn cfg(&self) -> DsaConfig {
        self.cfg
    }

    pub fn add_residual(&self, uvb: &UnVarBuilder) {
        let names = self.cfg.names;
        self.k_norm.add_residual(&uvb.pp(names.k_norm));
        if let Some(KpoolGate::Param(w)) = &self.kpool_gate {
            uvb.add_tensor(names.kpool_gate, w.clone());
        }
        if let Some(ape) = &self.kpool_ape {
            uvb.add_tensor(names.kpool_ape, ape.clone());
        }
        if let (Some(norm), Some(name)) = (&self.kpool_comp_norm, names.kpool_comp_norm) {
            uvb.pp(name).add(norm);
        }
    }

    pub fn add_projections(&self, uvb: &UnVarBuilder) {
        let names = self.cfg.names;
        uvb.pp(names.wq_b).add(&self.wq_b);
        uvb.pp(names.wk).add(&self.wk);
        uvb.pp(names.weights_proj).add(&self.weights_proj);
        if let (Some(proj), Some(name)) = (&self.kpool_value, names.kpool_value) {
            uvb.pp(name).add(proj);
        }
        if let Some(KpoolGate::Linear(proj)) = &self.kpool_gate {
            uvb.pp(names.kpool_gate).add(proj);
        }
    }

    fn rotate_single(
        &self,
        x: &Tensor,
        rotary_emb: &DeepSeekV2RotaryEmbedding,
        positions: Option<&Tensor>,
        tables: Option<(&(Tensor, Tensor), &Tensor)>,
    ) -> Result<Tensor> {
        let head_dim = self.cfg.index_head_dim;
        let rope_dim = self.cfg.qk_rope_head_dim;
        let apply = |rot: &Tensor| -> Result<Tensor> {
            let rot = rot.transpose(1, 2)?.contiguous()?;
            let out = if let Some((tbl, rows)) = tables {
                rotary_emb.forward_one_tables(&rot, tbl, rows)?
            } else if let Some(pos) = positions {
                if self.cfg.interleaved_rope {
                    rotary_emb.forward_one(&rot, pos)?
                } else {
                    rotary_emb.forward_one_neox(&rot, pos)?
                }
            } else {
                rot
            };
            out.transpose(1, 2)
        };
        if rope_dim < head_dim {
            let still = head_dim - rope_dim;
            let (rot_at, still_at) = match self.cfg.rope_last {
                true => (still, 0),
                false => (0, rope_dim),
            };
            let rot = apply(&x.narrow(D::Minus1, rot_at, rope_dim)?)?;
            let kept = x.narrow(D::Minus1, still_at, still)?;
            match self.cfg.rope_last {
                true => Tensor::cat(&[&kept, &rot], D::Minus1),
                false => Tensor::cat(&[&rot, &kept], D::Minus1),
            }
        } else {
            apply(x)
        }
    }

    /// Computes rotated indexer queries, normed+rotated keys, per-head F32 weights, and optional k-pool gates.
    pub fn project_and_rotate(
        &self,
        hidden_states: &Tensor,
        q_resid: &Tensor,
        rotary_emb: Option<&DeepSeekV2RotaryEmbedding>,
        rope_positions: Option<&Tensor>,
    ) -> Result<DsaStepInputs> {
        self.project_and_rotate_mrope(
            hidden_states,
            q_resid,
            rotary_emb.cloned().map(Arc::new),
            rope_positions,
            None,
            None,
        )
    }

    /// Like [`Self::project_and_rotate`], with optional per-token M-RoPE `(cos, sin)` tables and position planes.
    pub fn project_and_rotate_mrope(
        &self,
        hidden_states: &Tensor,
        q_resid: &Tensor,
        rotary_emb: Option<Arc<DeepSeekV2RotaryEmbedding>>,
        rope_positions: Option<&Tensor>,
        mrope_tables: Option<(&(Tensor, Tensor), &Tensor)>,
        mrope_planes: Option<(Tensor, [usize; 3])>,
    ) -> Result<DsaStepInputs> {
        let (bs, seq_len, _) = hidden_states.dims3()?;
        let n_heads = self.cfg.index_n_heads;
        let head_dim = self.cfg.index_head_dim;
        let rope_dim = self.cfg.qk_rope_head_dim;

        let q = self
            .wq_b
            .forward(q_resid)?
            .reshape((bs, seq_len, n_heads, head_dim))?;
        let ik = self.k_norm.forward(&self.wk.forward(hidden_states)?)?;

        let (q, k, gate) = if self.cfg.kpool_post_norm_rope {
            let q = if rope_dim > 0
                && let Some(rotary) = rotary_emb.as_deref()
            {
                self.rotate_single(&q, rotary, rope_positions, mrope_tables)?
            } else {
                q
            };
            let iv = match &self.kpool_value {
                Some(proj) => proj.forward(&ik)?,
                None => ik.clone(),
            };
            let ig = match &self.kpool_gate {
                Some(proj) => Some(proj.forward(&ik)?.contiguous()?),
                None => None,
            };
            let (iv, ig) = if rope_dim > 0
                && let Some(rotary) = rotary_emb.as_deref()
            {
                let half_rot = rope_dim / 2;
                let (cos, sin) = if let Some(((cos, sin), _)) = mrope_tables {
                    (
                        cos.to_dtype(iv.dtype())?.reshape((bs, seq_len, half_rot))?,
                        sin.to_dtype(iv.dtype())?.reshape((bs, seq_len, half_rot))?,
                    )
                } else if let Some(positions) = rope_positions {
                    let (cos, sin) = rotary.cos_sin_for_positions(positions)?;
                    (
                        cos.to_dtype(iv.dtype())?.reshape((bs, seq_len, half_rot))?,
                        sin.to_dtype(iv.dtype())?.reshape((bs, seq_len, half_rot))?,
                    )
                } else {
                    (
                        Tensor::ones((bs, seq_len, half_rot), iv.dtype(), iv.device())?,
                        Tensor::zeros((bs, seq_len, half_rot), iv.dtype(), iv.device())?,
                    )
                };
                let pad = self.cfg.aux_head_dim() - head_dim - half_rot;
                let pack = |base: &Tensor, trig: &Tensor| -> Result<Tensor> {
                    if pad > 0 {
                        let zeros = Tensor::zeros((bs, seq_len, pad), base.dtype(), base.device())?;
                        Tensor::cat(&[base, trig, &zeros], D::Minus1)
                    } else {
                        Tensor::cat(&[base, trig], D::Minus1)
                    }
                };
                let iv_packed = pack(&iv, &cos)?;
                let ig_packed = match &ig {
                    Some(g) => Some(pack(g, &sin)?),
                    None => None,
                };
                (iv_packed, ig_packed)
            } else {
                (iv, ig)
            };
            (q.contiguous()?, iv.contiguous()?, ig)
        } else {
            let k = ik.unsqueeze(2)?;
            let (q, k) = if rope_dim > 0
                && let Some(rotary) = rotary_emb.as_deref()
            {
                if let Some((tbl, rows)) = mrope_tables {
                    (
                        self.rotate_single(&q, rotary, None, Some((tbl, rows)))?,
                        self.rotate_single(&k, rotary, None, Some((tbl, rows)))?,
                    )
                } else if let Some(positions) = rope_positions {
                    (
                        self.rotate_single(&q, rotary, Some(positions), None)?,
                        self.rotate_single(&k, rotary, Some(positions), None)?,
                    )
                } else {
                    (q, k)
                }
            } else {
                (q, k)
            };
            let gate = match &self.kpool_gate {
                Some(proj) => Some(proj.forward(hidden_states)?.contiguous()?),
                None => None,
            };
            (q.contiguous()?, k.squeeze(2)?.contiguous()?, gate)
        };

        let weight_scale = (n_heads as f64).powf(-0.5);
        let weights = (self
            .weights_proj
            .forward(hidden_states)?
            .to_dtype(DType::F32)?
            * weight_scale)?;

        Ok(DsaStepInputs {
            q,
            k,
            weights,
            gate,
            rotary_emb,
            mrope: mrope_planes,
        })
    }

    /// `k` (`[bs, heads, seq_len, head_dim]`) with this step's indexer keys and gates as extra heads, so a non-paged cache
    /// keeps them with their sequence.
    pub fn with_riders(&self, step: &DsaStepInputs, k: &Tensor) -> Result<Tensor> {
        match &step.gate {
            Some(gate) => add_rider_heads(k, &Tensor::cat(&[&step.k, gate], D::Minus1)?),
            None => add_rider_heads(k, &step.k),
        }
    }

    /// Splits what the cache returned for `with_riders`' keys into the attention's keys and, past `sparse_threshold()`, an
    /// additive `[bs, 1, seq_len, total_len]` sparse+causal mask.
    pub fn split_riders(
        &self,
        step: &DsaStepInputs,
        cached: &Tensor,
        prev_len: usize,
        mask_dtype: DType,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let width = self.cfg.aux_head_dim();
        let gate_width = if self.cfg.uses_kpool() { width } else { 0 };
        let (k, riders) = split_rider_heads(cached, width + gate_width)?;
        if riders.dim(1)? <= self.cfg.sparse_threshold() {
            return Ok((k, None));
        }
        let keys = riders.narrow(D::Minus1, 0, width)?;
        let gate = match gate_width {
            0 => None,
            _ => Some(riders.narrow(D::Minus1, width, gate_width)?),
        };
        let mask = self.sparse_mask(step, &keys, gate.as_ref(), prev_len, mask_dtype)?;
        Ok((k, mask))
    }

    /// Computes an additive sparse+causal mask `[bs, 1, seq_len, seq_len]` without touching any cache
    /// (used when paged metadata is absent, e.g. imatrix calibration prompts).
    pub fn uncached_mask(&self, step: &DsaStepInputs, mask_dtype: DType) -> Result<Option<Tensor>> {
        self.sparse_mask(step, &step.k, step.gate.as_ref(), 0, mask_dtype)
    }

    fn sparse_mask(
        &self,
        step: &DsaStepInputs,
        keys: &Tensor,
        gates: Option<&Tensor>,
        prev_len: usize,
        mask_dtype: DType,
    ) -> Result<Option<Tensor>> {
        let (bs, seq_len, _) = step.k.dims3()?;
        let total_len = keys.dim(1)?;
        if total_len <= self.cfg.sparse_threshold() {
            return Ok(None);
        }
        let mut masks = Vec::with_capacity(bs);
        for b in 0..bs {
            let q_b = step.q.i(b)?;
            let k_b = keys.i(b)?;
            let w_b = step.weights.i(b)?;
            let topk_b = if self.cfg.uses_kpool() {
                let g_b = gates
                    .ok_or_else(|| {
                        inference_tensor::Error::msg("DSA k-pool gate missing for selection")
                    })?
                    .i(b)?;
                self.select_topk_seq_kpool_with_step(step, b, &q_b, &k_b, &g_b, &w_b, prev_len)?
            } else {
                self.select_topk_seq(&q_b, &k_b, &w_b, prev_len)?
            };
            let mask_b =
                build_sparse_causal_mask(&topk_b, seq_len, total_len, prev_len, mask_dtype)?;
            masks.push(mask_b.unsqueeze(0)?.unsqueeze(1)?);
        }
        let mask = if masks.len() == 1 {
            masks.pop().unwrap()
        } else {
            Tensor::cat(&masks, 0)?
        };
        Ok(Some(mask))
    }

    /// Writes the current step's indexer keys (and optional k-pool gates) into the auxiliary paged cache.
    pub fn write_paged_keys(
        &self,
        k: &Tensor,
        gate: Option<&Tensor>,
        aux_key_cache: &Tensor,
        aux_value_cache: &Tensor,
        paged_attn: &PagedAttention,
        input_metadata: &PagedAttentionInputMetadata,
    ) -> Result<()> {
        let slots = input_metadata
            .slot_mappings
            .get(&k.device().location())
            .ok_or_else(|| {
                inference_tensor::Error::msg("DSA auxiliary write missing slot_mapping")
            })?;
        let k_4d = k.unsqueeze(1)?;
        let v_4d = gate.unwrap_or(k).unsqueeze(1)?;
        paged_attn.write_rows(&k_4d, &v_4d, aux_key_cache, aux_value_cache, slots)
    }

    /// Resolves per-sequence cached/current lengths and block tables for a paged DSA forward.
    pub fn paged_batch_layout(
        bs: usize,
        seq_len: usize,
        seqlen_offsets: &[usize],
        device: &Device,
        input_metadata: &PagedAttentionInputMetadata,
    ) -> Result<DsaPagedBatch> {
        let device_location = device.location();
        let slot_mapping = input_metadata
            .slot_mappings
            .get(&device_location)
            .ok_or_else(|| inference_tensor::Error::msg("DSA paged layout missing slot_mapping"))?;
        let slot_cpu = slot_mapping.to_device(&Device::Cpu)?;
        let slot_cpu = if slot_cpu.dims().len() == 2 {
            slot_cpu
        } else {
            slot_cpu.reshape((bs, seq_len))?
        };
        let slot_rows = slot_cpu.to_vec2::<i64>()?;
        let cur_lens: Vec<usize> = slot_rows
            .iter()
            .map(|row| row.iter().filter(|&&s| s != _PAD_SLOT_ID).count())
            .collect();
        let cached_lens: Vec<usize> = (0..bs)
            .map(|b| {
                seqlen_offsets
                    .get(b)
                    .copied()
                    .or_else(|| seqlen_offsets.first().copied())
                    .unwrap_or(0)
            })
            .collect();
        let block_size = input_metadata.block_size.unwrap_or(16);

        let block_tables = if let Some(tables_map) = input_metadata
            .full_block_tables
            .as_ref()
            .or(input_metadata.block_tables.as_ref())
        {
            if let Some(tables_t) = tables_map.get(&device_location) {
                let tables_cpu = tables_t.to_device(&Device::Cpu)?;
                let (rows, stride) = tables_cpu.dims2()?;
                let raw = tables_cpu.to_vec2::<u32>()?;
                let expected_tokens: usize = cur_lens.iter().sum();
                let mut per_seq = Vec::with_capacity(bs);
                if rows == bs {
                    per_seq.extend(raw.into_iter().take(bs));
                } else if rows == expected_tokens {
                    let mut offset = 0usize;
                    for &len in &cur_lens {
                        if offset < raw.len() {
                            per_seq.push(raw[offset].clone());
                        } else {
                            per_seq.push(vec![0; stride]);
                        }
                        offset = offset.saturating_add(len);
                    }
                } else {
                    inference_tensor::bail!(
                        "unexpected DSA block_tables rows: got {rows}, expected {bs} or {expected_tokens}"
                    );
                }
                Some(per_seq)
            } else {
                None
            }
        } else {
            None
        };

        Ok(DsaPagedBatch {
            cached_lens,
            cur_lens,
            block_size,
            block_tables,
        })
    }

    /// Gathers one sequence's `[total_len, index_head_dim]` indexer keys from its auxiliary paged cache.
    pub fn gather_paged_indexer_keys(
        &self,
        aux_key_cache: &Tensor,
        aux_value_cache: &Tensor,
        batch: &DsaPagedBatch,
        batch_idx: usize,
        total_len: usize,
    ) -> Result<Tensor> {
        gather_paged_indexer_keys_raw(
            aux_key_cache,
            aux_value_cache,
            batch,
            batch_idx,
            total_len,
            self.cfg.aux_head_dim(),
        )
    }

    /// Gathers one sequence's `[total_len, aux_head_dim]` k-pool gates from `aux_value_cache`.
    fn gather_paged_indexer_gates(
        &self,
        aux_key_cache: &Tensor,
        aux_value_cache: &Tensor,
        batch: &DsaPagedBatch,
        batch_idx: usize,
        total_len: usize,
    ) -> Result<Tensor> {
        let blocks = batch.seq_blocks(batch_idx, total_len)?;
        let n_blk = blocks.len();
        let block_ids = Tensor::from_vec(blocks, (n_blk,), &Device::Cpu)?
            .to_device(aux_value_cache.device())?;
        let d = self.cfg.aux_head_dim();
        let flat = if aux_key_cache.dims().len() == 4 {
            let (_, _, blk_size, _) = aux_value_cache.dims4()?;
            aux_value_cache
                .index_select(&block_ids, 0)?
                .squeeze(1)?
                .contiguous()?
                .reshape((n_blk * blk_size, d))?
        } else {
            let (_, _, _, blk_size) = aux_value_cache.dims4()?;
            aux_value_cache
                .index_select(&block_ids, 0)?
                .squeeze(1)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((n_blk * blk_size, d))?
        };
        flat.narrow(0, 0, total_len)
    }

    /// Scores compressed k-pool keys and expands selected pools (plus optional tail) to token indices.
    /// Unused slots carry sentinel `total_len as u32` so scatter and causal masking discard them cleanly.
    pub fn select_topk_seq_kpool(
        &self,
        q: &Tensor,
        k: &Tensor,
        gate: &Tensor,
        weights: &Tensor,
        offset: usize,
    ) -> Result<Tensor> {
        self.select_topk_seq_kpool_inner(q, k, gate, weights, offset, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn select_topk_seq_kpool_with_step(
        &self,
        step: &DsaStepInputs,
        batch_idx: usize,
        q: &Tensor,
        k: &Tensor,
        gate: &Tensor,
        weights: &Tensor,
        offset: usize,
    ) -> Result<Tensor> {
        let mrope = match &step.mrope {
            Some((planes, sections)) if offset == 0 => {
                // planes: [3, bs, seq_len] -> [3, 1, seq_len] for this batch item
                let p_b = planes.narrow(1, batch_idx, 1)?;
                Some((p_b, *sections))
            }
            _ => None,
        };
        self.select_topk_seq_kpool_inner(
            q,
            k,
            gate,
            weights,
            offset,
            step.rotary_emb.as_deref(),
            mrope.as_ref().map(|(p, s)| (p, *s)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn select_topk_seq_kpool_inner(
        &self,
        q: &Tensor,
        k: &Tensor,
        gate: &Tensor,
        weights: &Tensor,
        offset: usize,
        rotary_emb: Option<&DeepSeekV2RotaryEmbedding>,
        _mrope: Option<(&Tensor, [usize; 3])>,
    ) -> Result<Tensor> {
        let (cur_len, _, d) = q.dims3()?;
        let total_len = k.dim(0)?;
        let kpool = self.cfg.index_kpool;
        let n_pools = total_len / kpool;
        let own_group_tail =
            self.cfg.kpool_post_norm_rope && self.cfg.index_kpool_always_select_tail;
        let select_k = if own_group_tail {
            (self.cfg.index_topk / kpool).saturating_sub(1).min(n_pools)
        } else {
            (self.cfg.index_topk / kpool).min(n_pools)
        };
        let tail_width = if own_group_tail {
            kpool
        } else if self.cfg.index_kpool_always_select_tail {
            kpool - 1
        } else {
            0
        };
        let pool_out_w = select_k * kpool;
        let out_w = pool_out_w + tail_width;
        let device = q.device();
        let sentinel = total_len as u32;

        if out_w == 0 {
            return Tensor::from_vec(vec![sentinel; cur_len], (cur_len, 1), &Device::Cpu)?
                .to_device(device);
        }

        let top_pools = if select_k > 0 {
            let ape = self
                .kpool_ape
                .as_ref()
                .ok_or_else(|| inference_tensor::Error::msg("DSA k-pool APE missing"))?;
            let k_val = if self.cfg.kpool_post_norm_rope && self.cfg.qk_rope_head_dim > 0 {
                k.narrow(D::Minus1, 0, d)?
            } else {
                k.clone()
            };
            let g_val = if self.cfg.kpool_post_norm_rope && self.cfg.qk_rope_head_dim > 0 {
                gate.narrow(D::Minus1, 0, d)?
            } else {
                gate.clone()
            };
            let k_full = k_val
                .narrow(0, 0, n_pools * kpool)?
                .to_dtype(DType::F32)?
                .reshape((n_pools, kpool, d))?;
            let g_full = g_val
                .narrow(0, 0, n_pools * kpool)?
                .to_dtype(DType::F32)?
                .reshape((n_pools, kpool, d))?;
            let logits = g_full.broadcast_add(&ape.unsqueeze(0)?)?;
            let probs = inference_tensor::nn::ops::softmax_last_dim(
                &logits.transpose(1, 2)?.contiguous()?,
            )?
            .transpose(1, 2)?;
            let mut pool_keys = (probs * k_full)?.sum(1)?;
            if let Some(norm) = &self.kpool_comp_norm {
                pool_keys = norm
                    .forward(&pool_keys.to_dtype(q.dtype())?)?
                    .to_dtype(DType::F32)?;
            }
            if self.cfg.kpool_post_norm_rope
                && self.cfg.qk_rope_head_dim > 0
                && let Some(rotary) = rotary_emb
            {
                let half_rot = self.cfg.qk_rope_head_dim / 2;
                let pk_4d = pool_keys.to_dtype(q.dtype())?.reshape((1, n_pools, 1, d))?;
                let first_idx: Vec<u32> = (0..n_pools).map(|g| (g * kpool) as u32).collect();
                let first_idx = Tensor::from_vec(first_idx, (n_pools,), device)?;
                let pool_cos = k
                    .narrow(D::Minus1, d, half_rot)?
                    .contiguous()?
                    .index_select(&first_idx, 0)?
                    .to_dtype(q.dtype())?;
                let pool_sin = gate
                    .narrow(D::Minus1, d, half_rot)?
                    .contiguous()?
                    .index_select(&first_idx, 0)?
                    .to_dtype(q.dtype())?;
                let rows = Tensor::arange(0u32, n_pools as u32, device)?;
                let rotated =
                    self.rotate_single(&pk_4d, rotary, None, Some((&(pool_cos, pool_sin), &rows)))?;
                pool_keys = rotated.reshape((n_pools, d))?.to_dtype(DType::F32)?;
            }
            let pk_t = pool_keys.t()?.contiguous()?.unsqueeze(0)?;
            let softmax_scale = (self.cfg.index_head_dim as f64).powf(-0.5);

            let mut rows = Vec::with_capacity(cur_len);
            let mut r0 = 0usize;
            while r0 < cur_len {
                let m = (cur_len - r0).min(DSA_QUERY_SLICE);
                let q_slice = q.narrow(0, r0, m)?.to_dtype(DType::F32)?;
                let w_slice = weights.narrow(0, r0, m)?.unsqueeze(1)?;
                let scores = (q_slice.broadcast_matmul(&pk_t)? * softmax_scale)?.relu()?;
                let mut index_scores = w_slice.matmul(&scores)?.squeeze(1)?;

                let mut mask_data = vec![0f32; m * n_pools];
                let mut any_masked = false;
                for r in 0..m {
                    let valid_pools = if own_group_tail {
                        (offset + r0 + r) / kpool
                    } else {
                        (offset + r0 + r + 1) / kpool
                    };
                    if valid_pools < n_pools {
                        any_masked = true;
                        for p in valid_pools..n_pools {
                            mask_data[r * n_pools + p] = f32::NEG_INFINITY;
                        }
                    }
                }
                if any_masked {
                    let pool_mask = Tensor::from_vec(mask_data, (m, n_pools), &Device::Cpu)?
                        .to_device(device)?;
                    index_scores = index_scores.broadcast_add(&pool_mask)?;
                }

                let topk_chunk = index_scores
                    .arg_sort_last_dim(false)?
                    .narrow(D::Minus1, 0, select_k)?
                    .contiguous()?
                    .to_device(&Device::Cpu)?
                    .to_vec2::<u32>()?;
                rows.extend(topk_chunk);
                r0 += m;
            }
            Some(rows)
        } else {
            None
        };

        let mut expanded = vec![sentinel; cur_len * out_w];
        for r in 0..cur_len {
            let pos = offset + r;
            let visible = pos + 1;
            let valid_pools = if own_group_tail {
                pos / kpool
            } else {
                visible / kpool
            };
            let row = &mut expanded[r * out_w..(r + 1) * out_w];
            if let Some(pool_rows) = &top_pools {
                for (slot, &pool) in pool_rows[r].iter().enumerate() {
                    let p = pool as usize;
                    if p < valid_pools {
                        let base = p * kpool;
                        for j in 0..kpool {
                            row[slot * kpool + j] = (base + j) as u32;
                        }
                    }
                }
            }
            if own_group_tail {
                let tail_start = (pos / kpool) * kpool;
                let tail_count = visible - tail_start;
                for t in 0..tail_count {
                    row[pool_out_w + t] = (tail_start + t) as u32;
                }
            } else if tail_width > 0 {
                let tail_count = visible % kpool;
                let tail_start = visible - tail_count;
                for t in 0..tail_count {
                    row[pool_out_w + t] = (tail_start + t) as u32;
                }
            }
        }
        Tensor::from_vec(expanded, (cur_len, out_w), &Device::Cpu)?.to_device(device)
    }

    /// Scores one sequence's indexer queries `q` (`[cur_len, index_n_heads, index_head_dim]`)
    /// against all keys `k` (`[total_len, index_head_dim]`) with `weights` (`[cur_len, index_n_heads]`),
    /// returning `U32` top-k logical indices of shape `[cur_len, min(index_topk, total_len)]`.
    pub fn select_topk_seq(
        &self,
        q: &Tensor,
        k: &Tensor,
        weights: &Tensor,
        offset: usize,
    ) -> Result<Tensor> {
        let (cur_len, _, _) = q.dims3()?;
        let total_len = k.dim(0)?;
        let topk = self.cfg.index_topk.min(total_len);
        let device = q.device();

        if total_len <= topk {
            let row = Tensor::arange(0u32, total_len as u32, device)?;
            return row
                .unsqueeze(0)?
                .broadcast_as((cur_len, total_len))?
                .contiguous();
        }

        let softmax_scale = (self.cfg.index_head_dim as f64).powf(-0.5);
        // [1, index_head_dim, total_len] in F32
        let k_t = k.to_dtype(DType::F32)?.t()?.contiguous()?.unsqueeze(0)?;

        let mut chunks = Vec::new();
        let mut r0 = 0usize;
        while r0 < cur_len {
            let m = (cur_len - r0).min(DSA_QUERY_SLICE);
            let q_slice = q.narrow(0, r0, m)?.to_dtype(DType::F32)?;
            let w_slice = weights.narrow(0, r0, m)?.unsqueeze(1)?; // [m, 1, H]

            // [m, H, D] @ [1, D, T] -> [m, H, T]
            let scores = (q_slice.broadcast_matmul(&k_t)? * softmax_scale)?.relu()?;
            // [m, 1, H] @ [m, H, T] -> [m, T]
            let mut index_scores = w_slice.matmul(&scores)?.squeeze(1)?;

            if cur_len > 1 || offset + r0 + m < total_len {
                let causal = causal_additive_mask(m, total_len, offset + r0, device)?;
                index_scores = index_scores.broadcast_add(&causal)?;
            }

            let topk_chunk = index_scores
                .arg_sort_last_dim(false)?
                .narrow(D::Minus1, 0, topk)?
                .contiguous()?;
            chunks.push(topk_chunk);
            r0 += m;
        }

        if chunks.len() == 1 {
            Ok(chunks.pop().unwrap())
        } else {
            Tensor::cat(&chunks, 0)
        }
    }

    /// Selects per-sequence logical top-k key indices (`[cur_len, K]` `U32`) for a paged DSA step,
    /// gathering historical indexer keys from the auxiliary paged layer when `cached_len > 0`.
    pub fn select_topk_paged(
        &self,
        step: &DsaStepInputs,
        aux_key_cache: &Tensor,
        aux_value_cache: &Tensor,
        batch: &DsaPagedBatch,
    ) -> Result<Vec<Option<Tensor>>> {
        let bs = batch.cur_lens.len();
        let mut topk_per_seq = Vec::with_capacity(bs);
        for b in 0..bs {
            let cur_len = batch.cur_lens[b];
            let cached_len = batch.cached_lens[b];
            let total_len = cached_len + cur_len;
            if cur_len == 0 {
                topk_per_seq.push(None);
                continue;
            }
            let q_idx_b = step.q.i((b, 0..cur_len))?;
            let w_idx_b = step.weights.i((b, 0..cur_len))?;
            let k_idx_seq = if cached_len == 0 {
                as_cached(&step.k.i((b, 0..cur_len))?, aux_key_cache)?
            } else {
                self.gather_paged_indexer_keys(aux_key_cache, aux_value_cache, batch, b, total_len)?
            };
            let topk_b = if self.cfg.uses_kpool() {
                let g_idx_seq = if cached_len == 0 {
                    let gate = step
                        .gate
                        .as_ref()
                        .ok_or_else(|| inference_tensor::Error::msg("DSA k-pool gate missing"))?;
                    as_cached(&gate.i((b, 0..cur_len))?, aux_value_cache)?
                } else {
                    self.gather_paged_indexer_gates(
                        aux_key_cache,
                        aux_value_cache,
                        batch,
                        b,
                        total_len,
                    )?
                };
                self.select_topk_seq_kpool_with_step(
                    step, b, &q_idx_b, &k_idx_seq, &g_idx_seq, &w_idx_b, cached_len,
                )?
            } else {
                self.select_topk_seq(&q_idx_b, &k_idx_seq, &w_idx_b, cached_len)?
            };
            topk_per_seq.push(Some(topk_b));
        }
        Ok(topk_per_seq)
    }

    /// Runs sparse absorbed-MLA attention over the MLA paged cache (`[blocks, block_size, kv_lora_rank]`
    /// and `[blocks, block_size, qk_rope_head_dim]`), writing the current step's `(ckv, k_pe)` first.
    /// Returns `[bs, num_heads, seq_len, v_head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mla_paged_forward(
        &self,
        q_nope: &Tensor,
        q_pe: &Tensor,
        ckv: &Tensor,
        k_pe: &Tensor,
        step: &DsaStepInputs,
        key_cache: &Tensor,
        value_cache: &Tensor,
        aux_key_cache: &Tensor,
        aux_value_cache: &Tensor,
        input_metadata: &PagedAttentionInputMetadata,
        batch: &DsaPagedBatch,
        mla_weights: &MlaWeights,
        kv_b_proj: &MlaKvBProjection,
        qk_nope_head_dim: usize,
        v_head_dim: usize,
        softmax_scale: f32,
    ) -> Result<Tensor> {
        let topk_per_seq = self.select_topk_paged(step, aux_key_cache, aux_value_cache, batch)?;
        sparse_mla_paged_attend(
            q_nope,
            q_pe,
            ckv,
            k_pe,
            &topk_per_seq,
            key_cache,
            value_cache,
            input_metadata,
            batch,
            mla_weights,
            kv_b_proj,
            qk_nope_head_dim,
            v_head_dim,
            softmax_scale,
            None,
        )
    }

    /// Runs sparse attention over a Standard/HND paged KV cache (Vulkan, CPU, Metal, or `INFERENCE_RS_NO_MLA=1`)
    /// after caching the current step's `(k, v_padded)`. Returns `[bs, num_heads, seq_len, v_head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_standard_paged_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        step: &DsaStepInputs,
        key_cache: &Tensor,
        value_cache: &Tensor,
        aux_key_cache: &Tensor,
        aux_value_cache: &Tensor,
        batch: &DsaPagedBatch,
        v_head_dim: usize,
        softmax_scale: f32,
    ) -> Result<Tensor> {
        let topk_per_seq = self.select_topk_paged(step, aux_key_cache, aux_value_cache, batch)?;
        sparse_standard_paged_attend(
            q,
            k,
            v,
            &topk_per_seq,
            key_cache,
            value_cache,
            batch,
            v_head_dim,
            softmax_scale,
            None,
        )
    }
}

/// Runs sparse absorbed-MLA attention over the MLA paged cache using pre-selected `topk_per_seq`
/// (computed by this layer's indexer or reused from a preceding `"full"` DSA layer).
#[allow(clippy::too_many_arguments)]
pub fn sparse_mla_paged_attend(
    q_nope: &Tensor,
    q_pe: &Tensor,
    ckv: &Tensor,
    k_pe: &Tensor,
    topk_per_seq: &[Option<Tensor>],
    key_cache: &Tensor,
    value_cache: &Tensor,
    input_metadata: &PagedAttentionInputMetadata,
    batch: &DsaPagedBatch,
    mla_weights: &MlaWeights,
    kv_b_proj: &MlaKvBProjection,
    qk_nope_head_dim: usize,
    v_head_dim: usize,
    softmax_scale: f32,
    sinks: Option<&Tensor>,
) -> Result<Tensor> {
    let (bs, num_heads, seq_len, _) = q_nope.dims4()?;
    let kv_lora_rank = ckv.dim(2)?;
    let kpe_dim = k_pe.dim(3)?;
    let dtype = q_nope.dtype();
    let device = q_nope.device();

    #[cfg(all(feature = "cuda", target_family = "unix"))]
    {
        let slot_mapping = input_metadata
            .slot_mappings
            .get(&device.location())
            .ok_or_else(|| inference_tensor::Error::msg("DSA MLA write missing slot_mapping"))?;
        let slot_mapping = if slot_mapping.dims().len() > 1 {
            slot_mapping.flatten(0, slot_mapping.dims().len())?
        } else {
            slot_mapping.clone()
        };
        let ckv_flat = ckv.contiguous()?.reshape((bs * seq_len, kv_lora_rank))?;
        let k_pe_flat = k_pe
            .squeeze(1)?
            .contiguous()?
            .reshape((bs * seq_len, kpe_dim))?;
        inference_paged_attn::concat_and_cache_mla(
            &ckv_flat,
            &k_pe_flat,
            key_cache,
            value_cache,
            &slot_mapping,
        )?;
    }
    #[cfg(not(all(feature = "cuda", target_family = "unix")))]
    let _ = input_metadata;

    let (q_nope_abs, w_uv_t) = if kv_b_proj.is_split() {
        (kv_b_proj.project_query(q_nope)?, None)
    } else {
        let fused = kv_b_proj
            .fused_layer()
            .ok_or_else(|| inference_tensor::Error::msg("MLA kv_b_proj layer missing"))?;
        let (w_uk, w_uv_t) = mla_weights.get_or_compute(
            fused.as_ref(),
            device,
            num_heads,
            kv_lora_rank,
            qk_nope_head_dim,
            v_head_dim,
        )?;
        let q_abs = q_nope
            .contiguous()?
            .broadcast_matmul(&w_uk.to_dtype(dtype)?.unsqueeze(0)?)?;
        (q_abs, Some(w_uv_t.to_dtype(dtype)?.unsqueeze(0)?))
    };
    let q_absorbed = Tensor::cat(&[&q_nope_abs, q_pe], D::Minus1)?;

    let project_v = |latent: &Tensor| -> Result<Tensor> {
        match &w_uv_t {
            Some(w_uv_t) => latent.contiguous()?.broadcast_matmul(w_uv_t),
            None => kv_b_proj.project_value(latent),
        }
    };

    let (num_blocks, block_size, _) = key_cache.dims3()?;
    let key_cache_flat = key_cache.reshape((num_blocks * block_size, kv_lora_rank))?;
    let val_cache_flat = value_cache.reshape((num_blocks * block_size, kpe_dim))?;

    let mut seq_outputs = Vec::with_capacity(bs);
    for b in 0..bs {
        let cur_len = batch.cur_lens[b];
        let cached_len = batch.cached_lens[b];
        let total_len = cached_len + cur_len;
        if cur_len == 0 {
            let z = Tensor::zeros((1, num_heads, seq_len, kv_lora_rank), dtype, device)?;
            seq_outputs.push(project_v(&z)?);
            continue;
        }

        let topk_b = topk_per_seq
            .get(b)
            .and_then(|t| t.as_ref())
            .ok_or_else(|| {
                inference_tensor::Error::msg("DSA top-k indices missing for sequence")
            })?;
        let topk_b = if topk_b.device().same_device(device) {
            topk_b.clone()
        } else {
            topk_b.to_device(device)?
        };
        let cells_t = if cached_len == 0 {
            None
        } else {
            let cells = batch.seq_cells(b, total_len)?;
            Some(Tensor::from_vec(cells, (total_len,), &Device::Cpu)?.to_device(device)?)
        };

        let q_b = q_absorbed.i((b, .., 0..cur_len, ..))?;
        let (ckv_src, kpe_src) = if cached_len == 0 {
            (
                ckv.i((b, 0..cur_len))?.contiguous()?,
                k_pe.i((b, 0, 0..cur_len))?.contiguous()?,
            )
        } else {
            (key_cache_flat.clone(), val_cache_flat.clone())
        };

        let out_latent = sparse_mla_attend_seq(
            &q_b,
            &ckv_src,
            &kpe_src,
            &topk_b,
            cells_t.as_ref(),
            cached_len,
            softmax_scale,
            sinks,
        )?;
        let out_latent = pad_seq_output(out_latent, seq_len)?;
        seq_outputs.push(project_v(&out_latent.unsqueeze(0)?)?);
    }

    if seq_outputs.len() == 1 {
        Ok(seq_outputs.pop().unwrap())
    } else {
        Tensor::cat(&seq_outputs, 0)
    }
}

/// Runs sparse attention over a Standard/HND paged KV cache using pre-selected `topk_per_seq`
/// (computed by this layer's indexer or reused from a preceding `"full"` DSA layer).
#[allow(clippy::too_many_arguments)]
pub fn sparse_standard_paged_attend(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    topk_per_seq: &[Option<Tensor>],
    key_cache: &Tensor,
    value_cache: &Tensor,
    batch: &DsaPagedBatch,
    v_head_dim: usize,
    softmax_scale: f32,
    sinks: Option<&Tensor>,
) -> Result<Tensor> {
    let (bs, num_heads, seq_len, q_dim) = q.dims4()?;
    let dtype = q.dtype();
    let device = q.device();

    let mut seq_outputs = Vec::with_capacity(bs);
    for b in 0..bs {
        let cur_len = batch.cur_lens[b];
        let cached_len = batch.cached_lens[b];
        let total_len = cached_len + cur_len;
        if cur_len == 0 {
            seq_outputs.push(Tensor::zeros(
                (1, num_heads, seq_len, v_head_dim),
                dtype,
                device,
            )?);
            continue;
        }

        let topk_b = topk_per_seq
            .get(b)
            .and_then(|t| t.as_ref())
            .ok_or_else(|| {
                inference_tensor::Error::msg("DSA top-k indices missing for sequence")
            })?;
        let topk_b = if topk_b.device().same_device(device) {
            topk_b.clone()
        } else {
            topk_b.to_device(device)?
        };
        let (k_seq_thd, v_seq_thd) = if cached_len == 0 {
            let rows = |t: &Tensor, cache: &Tensor| {
                let rows = t.i((b, .., 0..cur_len, ..))?.transpose(0, 1)?;
                as_cached(&rows, cache)?.contiguous()
            };
            (rows(k, key_cache)?, rows(v, value_cache)?)
        } else {
            gather_standard_paged_kv(
                (key_cache, value_cache),
                batch,
                b,
                total_len,
                [q_dim, v_head_dim],
            )?
        };

        let q_b = q.i((b, .., 0..cur_len, ..))?;
        let out_b = sparse_standard_attend_seq(
            &q_b,
            &k_seq_thd,
            &v_seq_thd,
            &topk_b,
            cached_len,
            softmax_scale,
            sinks,
        )?;
        let out_b = pad_seq_output(out_b, seq_len)?;
        seq_outputs.push(out_b.unsqueeze(0)?);
    }

    if seq_outputs.len() == 1 {
        Ok(seq_outputs.pop().unwrap())
    } else {
        Tensor::cat(&seq_outputs, 0)
    }
}

pub fn swa_causal_additive_mask(
    query_len: usize,
    win_len: usize,
    offset: usize,
    win_start: usize,
    swa_window: usize,
    device: &Device,
) -> Result<Tensor> {
    let mut data = vec![f32::NEG_INFINITY; query_len * win_len];
    for r in 0..query_len {
        let q_pos = offset + r;
        let lo = (q_pos + 1).saturating_sub(swa_window);
        for t in 0..win_len {
            let k_pos = win_start + t;
            if k_pos >= lo && k_pos <= q_pos {
                data[r * win_len + t] = 0.0;
            }
        }
    }
    Tensor::from_vec(data, (query_len, win_len), &Device::Cpu)?.to_device(device)
}

/// Two-bank MLA paged attention for GLM-5.4's second loop pass: one unified softmax over
/// Pass 1's sparse-indexed MLA cache concatenated with Pass 2's sliding-window MLA cache.
#[allow(clippy::too_many_arguments)]
pub fn loop_mla_paged_attend(
    q_nope: &Tensor,
    q_pe: &Tensor,
    ckv: &Tensor,
    k_pe: &Tensor,
    topk_per_seq: Option<&[Option<Tensor>]>,
    base_cache: (&Tensor, &Tensor),
    swa_cache: (&Tensor, &Tensor),
    input_metadata: &PagedAttentionInputMetadata,
    batch: &DsaPagedBatch,
    mla_weights: &MlaWeights,
    kv_b_proj: &MlaKvBProjection,
    qk_nope_head_dim: usize,
    v_head_dim: usize,
    softmax_scale: f32,
    swa_window: usize,
) -> Result<Tensor> {
    let (bs, num_heads, seq_len, _) = q_nope.dims4()?;
    let kv_lora_rank = ckv.dim(2)?;
    let kpe_dim = k_pe.dim(3)?;
    let dtype = q_nope.dtype();
    let device = q_nope.device();
    let (base_kc, base_vc) = base_cache;
    let (swa_kc, swa_vc) = swa_cache;

    #[cfg(all(feature = "cuda", target_family = "unix"))]
    {
        let slot_mapping = input_metadata
            .slot_mappings
            .get(&device.location())
            .ok_or_else(|| {
                inference_tensor::Error::msg("GLM loop MLA write missing slot_mapping")
            })?;
        let slot_mapping = if slot_mapping.dims().len() > 1 {
            slot_mapping.flatten(0, slot_mapping.dims().len())?
        } else {
            slot_mapping.clone()
        };
        let ckv_flat = ckv.contiguous()?.reshape((bs * seq_len, kv_lora_rank))?;
        let k_pe_flat = k_pe
            .squeeze(1)?
            .contiguous()?
            .reshape((bs * seq_len, kpe_dim))?;
        inference_paged_attn::concat_and_cache_mla(
            &ckv_flat,
            &k_pe_flat,
            swa_kc,
            swa_vc,
            &slot_mapping,
        )?;
    }
    #[cfg(not(all(feature = "cuda", target_family = "unix")))]
    let _ = input_metadata;

    let (q_nope_abs, w_uv_t) = if kv_b_proj.is_split() {
        (kv_b_proj.project_query(q_nope)?, None)
    } else {
        let fused = kv_b_proj
            .fused_layer()
            .ok_or_else(|| inference_tensor::Error::msg("MLA kv_b_proj layer missing"))?;
        let (w_uk, w_uv_t) = mla_weights.get_or_compute(
            fused.as_ref(),
            device,
            num_heads,
            kv_lora_rank,
            qk_nope_head_dim,
            v_head_dim,
        )?;
        let q_abs = q_nope
            .contiguous()?
            .broadcast_matmul(&w_uk.to_dtype(dtype)?.unsqueeze(0)?)?;
        (q_abs, Some(w_uv_t.to_dtype(dtype)?.unsqueeze(0)?))
    };
    let q_absorbed = Tensor::cat(&[&q_nope_abs, q_pe], D::Minus1)?;

    let project_v = |latent: &Tensor| -> Result<Tensor> {
        match &w_uv_t {
            Some(w_uv_t) => latent.contiguous()?.broadcast_matmul(w_uv_t),
            None => kv_b_proj.project_value(latent),
        }
    };

    let (num_blocks, block_size, _) = base_kc.dims3()?;
    let base_kc_flat = base_kc.reshape((num_blocks * block_size, kv_lora_rank))?;
    let base_vc_flat = base_vc.reshape((num_blocks * block_size, kpe_dim))?;
    let swa_kc_flat = swa_kc.reshape((num_blocks * block_size, kv_lora_rank))?;
    let swa_vc_flat = swa_vc.reshape((num_blocks * block_size, kpe_dim))?;

    let mut seq_outputs = Vec::with_capacity(bs);
    for b in 0..bs {
        let cur_len = batch.cur_lens[b];
        let cached_len = batch.cached_lens[b];
        let total_len = cached_len + cur_len;
        if cur_len == 0 {
            let z = Tensor::zeros((1, num_heads, seq_len, kv_lora_rank), dtype, device)?;
            seq_outputs.push(project_v(&z)?);
            continue;
        }

        let cells = batch.seq_cells(b, total_len)?;
        let cells_t = Tensor::from_vec(cells, (total_len,), &Device::Cpu)?.to_device(device)?;
        let base_ckv = base_kc_flat.index_select(&cells_t, 0)?;
        let base_kpe = base_vc_flat.index_select(&cells_t, 0)?;
        let base_k = Tensor::cat(&[&base_ckv, &base_kpe], D::Minus1)?;

        let win_start = cached_len.saturating_sub(swa_window.saturating_sub(1));
        let win_len = total_len - win_start;
        let swa_cells_t = cells_t.narrow(0, win_start, win_len)?;
        let swa_ckv = swa_kc_flat.index_select(&swa_cells_t, 0)?;
        let swa_kpe = swa_vc_flat.index_select(&swa_cells_t, 0)?;
        let swa_k = Tensor::cat(&[&swa_ckv, &swa_kpe], D::Minus1)?;

        let mask_base = match topk_per_seq.and_then(|s| s.get(b)).and_then(Option::as_ref) {
            Some(topk_b) => {
                let topk_b = if topk_b.device().same_device(device) {
                    topk_b.clone()
                } else {
                    topk_b.to_device(device)?
                };
                build_sparse_causal_mask(&topk_b, cur_len, total_len, cached_len, DType::F32)?
            }
            None => causal_additive_mask(cur_len, total_len, cached_len, device)?,
        };
        let mask_swa =
            swa_causal_additive_mask(cur_len, win_len, cached_len, win_start, swa_window, device)?;

        let k_all = Tensor::cat(&[&base_k, &swa_k], 0)?.to_dtype(DType::F32)?;
        let v_all = Tensor::cat(&[&base_ckv, &swa_ckv], 0)?.to_dtype(DType::F32)?;
        let mask_all = Tensor::cat(&[&mask_base, &mask_swa], 1)?.unsqueeze(0)?;

        let q_b = q_absorbed
            .i((b, .., 0..cur_len, ..))?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let scores = (q_b.broadcast_matmul(&k_all.t()?.contiguous()?)? * f64::from(softmax_scale))?
            .broadcast_add(&mask_all)?;
        let probs = inference_tensor::nn::ops::softmax_last_dim(&scores)?;
        let out_latent = probs.broadcast_matmul(&v_all)?.to_dtype(dtype)?;
        let out_b = project_v(&out_latent.unsqueeze(0)?)?.squeeze(0)?;
        let out_b = pad_seq_output(out_b, seq_len)?;
        seq_outputs.push(out_b.unsqueeze(0)?);
    }

    if seq_outputs.len() == 1 {
        Ok(seq_outputs.pop().unwrap())
    } else {
        Tensor::cat(&seq_outputs, 0)
    }
}

/// Two-bank standard paged attention for GLM-5.4's second loop pass (CPU / non-MLA paged cache).
#[allow(clippy::too_many_arguments)]
pub fn loop_standard_paged_attend(
    q: &Tensor,
    topk_per_seq: Option<&[Option<Tensor>]>,
    base_cache: (&Tensor, &Tensor),
    swa_cache: (&Tensor, &Tensor),
    batch: &DsaPagedBatch,
    v_head_dim: usize,
    softmax_scale: f32,
    swa_window: usize,
) -> Result<Tensor> {
    let (bs, num_heads, seq_len, q_dim) = q.dims4()?;
    let dtype = q.dtype();
    let device = q.device();

    let mut seq_outputs = Vec::with_capacity(bs);
    for b in 0..bs {
        let cur_len = batch.cur_lens[b];
        let cached_len = batch.cached_lens[b];
        let total_len = cached_len + cur_len;
        if cur_len == 0 {
            seq_outputs.push(Tensor::zeros(
                (1, num_heads, seq_len, v_head_dim),
                dtype,
                device,
            )?);
            continue;
        }

        let (base_k_thd, base_v_thd) =
            gather_standard_paged_kv(base_cache, batch, b, total_len, [q_dim, v_head_dim])?;
        let (swa_k_full, swa_v_full) =
            gather_standard_paged_kv(swa_cache, batch, b, total_len, [q_dim, v_head_dim])?;
        let win_start = cached_len.saturating_sub(swa_window.saturating_sub(1));
        let win_len = total_len - win_start;
        let swa_k_thd = swa_k_full.narrow(0, win_start, win_len)?;
        let swa_v_thd = swa_v_full.narrow(0, win_start, win_len)?;

        let mask_base = match topk_per_seq.and_then(|s| s.get(b)).and_then(Option::as_ref) {
            Some(topk_b) => {
                let topk_b = if topk_b.device().same_device(device) {
                    topk_b.clone()
                } else {
                    topk_b.to_device(device)?
                };
                build_sparse_causal_mask(&topk_b, cur_len, total_len, cached_len, DType::F32)?
            }
            None => causal_additive_mask(cur_len, total_len, cached_len, device)?,
        };
        let mask_swa =
            swa_causal_additive_mask(cur_len, win_len, cached_len, win_start, swa_window, device)?;

        // [total_len + win_len, H, dim] -> [H, total_len + win_len, dim]
        let k_all = Tensor::cat(&[&base_k_thd, &swa_k_thd], 0)?
            .transpose(0, 1)?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let v_all = Tensor::cat(&[&base_v_thd, &swa_v_thd], 0)?
            .transpose(0, 1)?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let mask_all = Tensor::cat(&[&mask_base, &mask_swa], 1)?.unsqueeze(0)?;

        let q_b = q
            .i((b, .., 0..cur_len, ..))?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let scores = (q_b.matmul(&k_all.transpose(1, 2)?.contiguous()?)?
            * f64::from(softmax_scale))?
        .broadcast_add(&mask_all)?;
        let probs = inference_tensor::nn::ops::softmax_last_dim(&scores)?;
        let out_b = probs.matmul(&v_all)?.to_dtype(dtype)?;
        let out_b = pad_seq_output(out_b, seq_len)?;
        seq_outputs.push(out_b.unsqueeze(0)?);
    }

    if seq_outputs.len() == 1 {
        Ok(seq_outputs.pop().unwrap())
    } else {
        Tensor::cat(&seq_outputs, 0)
    }
}

/// Writes compressed MLA `(ckv, k_pe)` into a paged MLA cache `(key_cache, value_cache)`.
pub fn write_mla_paged(
    ckv: &Tensor,
    k_pe: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    input_metadata: &PagedAttentionInputMetadata,
) -> Result<()> {
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    {
        let (bs, seq_len, kv_lora_rank) = ckv.dims3()?;
        let kpe_dim = k_pe.dim(3)?;
        let device = ckv.device();
        let slots = input_metadata
            .slot_mappings
            .get(&device.location())
            .ok_or_else(|| inference_tensor::Error::msg("MLA write missing slot_mapping"))?;
        let slots = if slots.dims().len() > 1 {
            slots.flatten(0, slots.dims().len())?
        } else {
            slots.clone()
        };
        let ckv_flat = ckv.contiguous()?.reshape((bs * seq_len, kv_lora_rank))?;
        let kpe_flat = k_pe
            .squeeze(1)?
            .contiguous()?
            .reshape((bs * seq_len, kpe_dim))?;
        inference_paged_attn::concat_and_cache_mla(
            &ckv_flat,
            &kpe_flat,
            key_cache,
            value_cache,
            &slots,
        )?;
    }
    #[cfg(not(all(feature = "cuda", target_family = "unix")))]
    let _ = (ckv, k_pe, key_cache, value_cache, input_metadata);
    Ok(())
}

fn causal_additive_mask(
    query_len: usize,
    total_len: usize,
    offset: usize,
    device: &Device,
) -> Result<Tensor> {
    let mut data = vec![0f32; query_len * total_len];
    for r in 0..query_len {
        let max_valid = (offset + r + 1).min(total_len);
        for t in max_valid..total_len {
            data[r * total_len + t] = f32::NEG_INFINITY;
        }
    }
    Tensor::from_vec(data, (query_len, total_len), &Device::Cpu)?.to_device(device)
}

fn build_sparse_causal_mask(
    topk_indices: &Tensor,
    query_len: usize,
    total_len: usize,
    offset: usize,
    dtype: DType,
) -> Result<Tensor> {
    let device = topk_indices.device();
    let k = topk_indices.dim(1)?;
    // One trailing dump column absorbs k-pool sentinel index `total_len`.
    let base = Tensor::new(f32::NEG_INFINITY, device)?
        .broadcast_as((query_len, total_len + 1))?
        .contiguous()?;
    let zeros = Tensor::zeros((query_len, k), DType::F32, device)?;
    let mut mask = base
        .scatter(topk_indices, &zeros, D::Minus1)?
        .narrow(D::Minus1, 0, total_len)?
        .contiguous()?;
    if query_len > 1 && offset + 1 < k {
        let causal = causal_additive_mask(query_len, total_len, offset, device)?;
        mask = mask.broadcast_add(&causal)?;
    }
    mask.to_dtype(dtype)
}

#[allow(clippy::too_many_arguments)]
fn sparse_mla_attend_seq(
    q_b: &Tensor,             // [H, cur_len, kv_lora_rank + kpe_dim]
    ckv_src: &Tensor,         // [N, kv_lora_rank]
    kpe_src: &Tensor,         // [N, kpe_dim]
    topk_b: &Tensor,          // [cur_len, K] U32 logical positions
    cells_t: Option<&Tensor>, // [total_len] U32 logical -> physical cell (None when cached_len == 0)
    offset: usize,
    softmax_scale: f32,
    sinks: Option<&Tensor>,
) -> Result<Tensor> {
    let (num_heads, cur_len, q_dim) = q_b.dims3()?;
    let k = topk_b.dim(1)?;
    let total_len = cells_t.map_or_else(|| ckv_src.dim(0), |c| c.dim(0))?;
    let kv_lora_rank = ckv_src.dim(1)?;
    let kpe_dim = kpe_src.dim(1)?;
    let dtype = q_b.dtype();
    let device = q_b.device();

    let mut out_slices = Vec::new();
    let mut r0 = 0usize;
    while r0 < cur_len {
        let m = (cur_len - r0).min(DSA_ATTN_SLICE);
        let topk_slice = topk_b.narrow(0, r0, m)?.contiguous()?;
        let logical_flat = topk_slice
            .reshape((m * k,))?
            .clamp(0u32, total_len.saturating_sub(1) as u32)?;
        let gather_idx = match cells_t {
            Some(cells) => cells.index_select(&logical_flat, 0)?,
            None => logical_flat,
        };

        let sel_ckv = ckv_src
            .index_select(&gather_idx, 0)?
            .reshape((m, k, kv_lora_rank))?;
        let sel_kpe = kpe_src
            .index_select(&gather_idx, 0)?
            .reshape((m, k, kpe_dim))?;
        let sel_k = Tensor::cat(&[&sel_ckv, &sel_kpe], D::Minus1)?
            .to_dtype(DType::F32)?
            .unsqueeze(1)?; // [m, 1, K, q_dim]

        let q_slice = q_b
            .narrow(1, r0, m)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((m, num_heads, 1, q_dim))?
            .to_dtype(DType::F32)?;

        let scores = (q_slice.broadcast_matmul(&sel_k.transpose(2, 3)?)? * softmax_scale as f64)?; // [m, H, 1, K]
        let scores = apply_selected_causal_mask(&scores, &topk_slice, offset + r0)?;
        let probs = selected_probs(&scores, sinks)?;
        let sel_v = sel_ckv.to_dtype(DType::F32)?.unsqueeze(1)?; // [m, 1, K, kv_lora_rank]
        let out_slice = probs
            .broadcast_matmul(&sel_v)?
            .squeeze(2)?
            .to_dtype(dtype)?
            .transpose(0, 1)?; // [H, m, kv_lora_rank]
        out_slices.push(out_slice);
        r0 += m;
    }

    if out_slices.len() == 1 {
        Ok(out_slices.pop().unwrap())
    } else {
        let _ = device;
        Tensor::cat(&out_slices, 1)
    }
}

fn sparse_standard_attend_seq(
    q_b: &Tensor,       // [H, cur_len, q_dim]
    k_seq_thd: &Tensor, // [total_len, kv heads, q_dim], H a multiple of the kv heads
    v_seq_thd: &Tensor, // [total_len, kv heads, v_dim]
    topk_b: &Tensor,    // [cur_len, K] U32
    offset: usize,
    softmax_scale: f32,
    sinks: Option<&Tensor>,
) -> Result<Tensor> {
    let (num_heads, cur_len, q_dim) = q_b.dims3()?;
    let k = topk_b.dim(1)?;
    let (total_len, kv_heads, _) = k_seq_thd.dims3()?;
    let group = num_heads / kv_heads;
    let v_dim = v_seq_thd.dim(2)?;
    let dtype = q_b.dtype();

    let mut out_slices = Vec::new();
    let mut r0 = 0usize;
    while r0 < cur_len {
        let m = (cur_len - r0).min(DSA_ATTN_SLICE);
        let topk_slice = topk_b.narrow(0, r0, m)?.contiguous()?;
        let idx_flat = topk_slice
            .reshape((m * k,))?
            .clamp(0u32, total_len.saturating_sub(1) as u32)?;

        let sel_k = k_seq_thd
            .index_select(&idx_flat, 0)?
            .reshape((m, k, kv_heads, q_dim))?
            .transpose(1, 2)?
            .contiguous()?
            .to_dtype(DType::F32)?; // [m, kv heads, K, q_dim]
        let sel_v = v_seq_thd
            .index_select(&idx_flat, 0)?
            .reshape((m, k, kv_heads, v_dim))?
            .transpose(1, 2)?
            .contiguous()?
            .to_dtype(DType::F32)?; // [m, kv heads, K, v_dim]

        let q_slice = q_b
            .narrow(1, r0, m)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((m, kv_heads, group, q_dim))?
            .to_dtype(DType::F32)?;

        let scores = (q_slice.matmul(&sel_k.transpose(2, 3)?)? * softmax_scale as f64)?;
        let scores = apply_selected_causal_mask(&scores, &topk_slice, offset + r0)?;
        let probs = selected_probs(&scores, sinks)?;
        let out_slice = probs
            .matmul(&sel_v)?
            .reshape((m, num_heads, v_dim))?
            .to_dtype(dtype)?
            .transpose(0, 1)?; // [H, m, v_dim]
        out_slices.push(out_slice);
        r0 += m;
    }

    if out_slices.len() == 1 {
        Ok(out_slices.pop().unwrap())
    } else {
        Tensor::cat(&out_slices, 1)
    }
}

// the softmax over the selected keys and, with sinks (`[heads]` logits), over a key of no value a head
fn selected_probs(scores: &Tensor, sinks: Option<&Tensor>) -> Result<Tensor> {
    let Some(sinks) = sinks else {
        return inference_tensor::nn::ops::softmax_last_dim(scores);
    };
    let (rows, heads, queries, keys) = scores.dims4()?;
    let sinks = sinks
        .to_dtype(scores.dtype())?
        .reshape((1, heads, queries, 1))?
        .broadcast_as((rows, heads, queries, 1))?;
    let scores = Tensor::cat(&[scores, &sinks], D::Minus1)?.contiguous()?;
    inference_tensor::nn::ops::softmax_last_dim(&scores)?.narrow(D::Minus1, 0, keys)
}

fn apply_selected_causal_mask(
    scores: &Tensor,     // [m, H, 1, K] F32
    topk_slice: &Tensor, // [m, K] U32
    start_pos: usize,
) -> Result<Tensor> {
    let (m, k) = topk_slice.dims2()?;
    let device = scores.device();
    let q_pos_next = Tensor::arange((start_pos + 1) as u32, (start_pos + m + 1) as u32, device)?
        .reshape((m, 1))?;
    let future = topk_slice
        .broadcast_ge(&q_pos_next)?
        .reshape((m, 1, 1, k))?
        .broadcast_as(scores.shape())?;
    let neg_inf = Tensor::new(f32::NEG_INFINITY, device)?.broadcast_as(scores.shape())?;
    future.where_cond(&neg_inf, scores)
}

fn pad_seq_output(out: Tensor, seq_len: usize) -> Result<Tensor> {
    let cur_len = out.dim(1)?;
    if cur_len < seq_len {
        out.pad_with_zeros(1, 0, seq_len - cur_len)
    } else {
        Ok(out)
    }
}

/// `k` (`[bs, heads, seq_len, head_dim]`) with `riders` (`[bs, seq_len, width]`) as extra heads, so a non-paged cache keeps
/// a value per token with its sequence.
pub fn add_rider_heads(k: &Tensor, riders: &Tensor) -> Result<Tensor> {
    let (bs, _, seq_len, head_dim) = k.dims4()?;
    let width = riders.dim(D::Minus1)?;
    let heads = width.div_ceil(head_dim);
    let riders = riders
        .pad_with_zeros(D::Minus1, 0, heads * head_dim - width)?
        .reshape((bs, seq_len, heads, head_dim))?
        .transpose(1, 2)?
        .to_dtype(k.dtype())?;
    Tensor::cat(&[k, &riders], 1)
}

/// What the cache returned for [`add_rider_heads`]' keys, as the attention's keys and the `[bs, total_len, width]` riders.
pub fn split_rider_heads(cached: &Tensor, width: usize) -> Result<(Tensor, Tensor)> {
    let (bs, all_heads, total_len, head_dim) = cached.dims4()?;
    let heads = width.div_ceil(head_dim);
    let mut k = cached.narrow(1, 0, all_heads - heads)?;
    if bs > 1 {
        // a matmul strides over batch and heads as one dim
        k = k.contiguous()?;
    }
    let riders = cached
        .narrow(1, all_heads - heads, heads)?
        .transpose(1, 2)?
        .reshape((bs, total_len, heads * head_dim))?
        .narrow(D::Minus1, 0, width)?;
    Ok((k, riders))
}

/// Gathers one sequence's `[total_len, index_head_dim]` indexer keys from an auxiliary paged cache.
pub fn gather_paged_indexer_keys_raw(
    aux_key_cache: &Tensor,
    aux_value_cache: &Tensor,
    batch: &DsaPagedBatch,
    batch_idx: usize,
    total_len: usize,
    index_head_dim: usize,
) -> Result<Tensor> {
    let blocks = batch.seq_blocks(batch_idx, total_len)?;
    let n_blk = blocks.len();
    let block_ids =
        Tensor::from_vec(blocks, (n_blk,), &Device::Cpu)?.to_device(aux_key_cache.device())?;
    let flat = if aux_key_cache.dims().len() == 4 {
        let (_, _, blk_size, _) = aux_key_cache.dims4()?;
        aux_key_cache
            .index_select(&block_ids, 0)?
            .squeeze(1)?
            .contiguous()?
            .reshape((n_blk * blk_size, index_head_dim))?
    } else if aux_key_cache.dims().len() == 5 {
        let (_, _, d_div_x, blk_size, x) = aux_key_cache.dims5()?;
        aux_key_cache
            .index_select(&block_ids, 0)?
            .reshape((n_blk, d_div_x, blk_size, x))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((n_blk * blk_size, index_head_dim))?
    } else {
        let (_, _, _, blk_size) = aux_value_cache.dims4()?;
        aux_value_cache
            .index_select(&block_ids, 0)?
            .squeeze(1)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((n_blk * blk_size, index_head_dim))?
    };
    flat.narrow(0, 0, total_len)
}

/// One sequence's first `total_len` keys and values, `[total_len, kv heads, head_dim]`, whose head dims are
/// `[k_head_dim, v_head_dim]`.
pub fn gather_standard_paged_kv(
    (key_cache, value_cache): (&Tensor, &Tensor),
    batch: &DsaPagedBatch,
    batch_idx: usize,
    total_len: usize,
    [k_head_dim, v_head_dim]: [usize; 2],
) -> Result<(Tensor, Tensor)> {
    if inference_paged_attn::kv_quant::is_quant_cache(key_cache.dtype()) {
        let blocks = batch.seq_blocks(batch_idx, total_len)?;
        let device = key_cache.device();
        let table = Tensor::from_vec(blocks.clone(), (1, blocks.len()), &Device::Cpu)?;
        let ends = [
            0,
            u32::try_from(total_len).map_err(inference_tensor::Error::wrap)?,
        ];
        let (k, v) = gather_quantized_kv(
            key_cache,
            value_cache,
            &table.to_device(device)?,
            &Tensor::new(&ends, device)?,
            total_len,
            k_head_dim,
        )?;
        // values narrower than the keys are stored padded to them
        return Ok((k, v.narrow(D::Minus1, 0, v_head_dim)?.contiguous()?));
    }
    let blocks = batch.seq_blocks(batch_idx, total_len)?;
    let n_blk = blocks.len();
    let block_ids =
        Tensor::from_vec(blocks, (n_blk,), &Device::Cpu)?.to_device(key_cache.device())?;

    let k_thd = if key_cache.dims().len() == 5 {
        // Standard 5D: [num_blocks, num_kv_heads, head_dim / x, block_size, x]
        let (_, num_kv_heads, d_div_x, blk_size, x) = key_cache.dims5()?;
        let head_dim = d_div_x * x;
        key_cache
            .index_select(&block_ids, 0)?
            .reshape((n_blk * num_kv_heads, d_div_x, blk_size, x))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((n_blk, num_kv_heads, blk_size, head_dim))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((n_blk * blk_size, num_kv_heads, head_dim))?
            .narrow(0, 0, total_len)?
    } else {
        // HND 4D: [num_blocks, num_kv_heads, block_size, head_dim]
        let (_, num_kv_heads, blk_size, head_dim) = key_cache.dims4()?;
        key_cache
            .index_select(&block_ids, 0)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((n_blk * blk_size, num_kv_heads, head_dim))?
            .narrow(0, 0, total_len)?
    };

    let v_thd = if key_cache.dims().len() == 5 {
        // Standard 4D: [num_blocks, num_kv_heads, head_dim, block_size]
        let (_, num_kv_heads, head_dim, blk_size) = value_cache.dims4()?;
        let v_full = value_cache
            .index_select(&block_ids, 0)?
            .transpose(2, 3)?
            .contiguous()?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((n_blk * blk_size, num_kv_heads, head_dim))?
            .narrow(0, 0, total_len)?;
        if head_dim > v_head_dim {
            v_full.narrow(2, 0, v_head_dim)?.contiguous()?
        } else {
            v_full
        }
    } else {
        // HND 4D: [num_blocks, num_kv_heads, block_size, head_dim]
        let (_, num_kv_heads, blk_size, head_dim) = value_cache.dims4()?;
        let v_full = value_cache
            .index_select(&block_ids, 0)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((n_blk * blk_size, num_kv_heads, head_dim))?
            .narrow(0, 0, total_len)?;
        if head_dim > v_head_dim {
            v_full.narrow(2, 0, v_head_dim)?.contiguous()?
        } else {
            v_full
        }
    };

    Ok((k_thd, v_thd))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    use crate::layers::DeepSeekV2RopeConfig;

    fn make_test_indexer(cfg: DsaConfig) -> Result<DsaIndexer> {
        let dev = Device::Cpu;
        let hidden = 16usize;
        let q_lora = 12usize;
        let mut tensors = HashMap::new();
        let make = |rows: usize, cols: usize, seed: f32| -> Result<Tensor> {
            let n = rows * cols;
            let data: Vec<f32> = (0..n)
                .map(|i| ((i as f32 * 0.37 + seed).sin()) * 0.5)
                .collect();
            Tensor::from_vec(data, (rows, cols), &dev)
        };
        tensors.insert(
            "wq_b.weight".to_string(),
            make(cfg.index_n_heads * cfg.index_head_dim, q_lora, 0.1)?,
        );
        tensors.insert(
            "wk.weight".to_string(),
            make(cfg.index_head_dim, hidden, 0.7)?,
        );
        tensors.insert(
            "k_norm.weight".to_string(),
            Tensor::ones((cfg.index_head_dim,), DType::F32, &dev)?,
        );
        tensors.insert(
            "k_norm.bias".to_string(),
            Tensor::zeros((cfg.index_head_dim,), DType::F32, &dev)?,
        );
        tensors.insert(
            "weights_proj.weight".to_string(),
            make(cfg.index_n_heads, hidden, 1.3)?,
        );
        let vb = inference_quant::ShardedSafeTensors::wrap(tensors, DType::F32, dev);
        DsaIndexer::load(hidden, q_lora, cfg, &None, vb.clone(), vb)
    }

    #[test]
    fn select_topk_respects_causality_and_exact_score_order() -> Result<()> {
        let cfg = DsaConfig {
            index_n_heads: 2,
            index_head_dim: 4,
            index_topk: 3,
            qk_rope_head_dim: 2,
            interleaved_rope: false,
            index_kpool: 0,
            index_kpool_always_select_tail: false,
            ..DsaConfig::DEEPSEEK
        };
        let indexer = make_test_indexer(cfg)?;
        let dev = Device::Cpu;

        // 5 keys; query at pos 4 sees all 5 keys and prefers keys 2, 0, 4 in order.
        let q = Tensor::from_vec(
            vec![
                // query 0 (pos 0): only key 0 is causal
                1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                // query 1 (pos 1): keys 0, 1 are causal
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, // query 2 (pos 2)
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, // query 3 (pos 3)
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, // query 4 (pos 4)
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            ],
            (5, 2, 4),
            &dev,
        )?;
        let k = Tensor::from_vec(
            vec![
                3.0f32, 0.0, 0.0, 0.0, // key 0 -> score 3/2 * 1 = 1.5
                0.5, 0.0, 0.0, 0.0, // key 1 -> score 0.25
                5.0, 0.0, 0.0, 0.0, // key 2 -> score 2.5
                -2.0, 0.0, 0.0, 0.0, // key 3 -> relu(-1) = 0.0
                2.0, 0.0, 0.0, 0.0, // key 4 -> score 1.0
            ],
            (5, 4),
            &dev,
        )?;
        let weights = Tensor::ones((5, 2), DType::F32, &dev)?;

        let topk = indexer.select_topk_seq(&q, &k, &weights, 0)?;
        let rows = topk.to_vec2::<u32>()?;
        assert_eq!(rows[4], vec![2, 0, 4]);
        // Query 0 only has key 0 causal; mask must forbid keys 1..5 even though topk=3.
        let mask = build_sparse_causal_mask(&topk, 5, 5, 0, DType::F32)?.to_vec2::<f32>()?;
        assert_eq!(mask[0][0], 0.0);
        for &v in &mask[0][1..5] {
            assert!(v.is_infinite() && v.is_sign_negative());
        }
        // Query 4 keeps only {0, 2, 4}.
        assert_eq!(mask[4][0], 0.0);
        assert!(mask[4][1].is_infinite());
        assert_eq!(mask[4][2], 0.0);
        assert!(mask[4][3].is_infinite());
        assert_eq!(mask[4][4], 0.0);
        Ok(())
    }

    #[test]
    fn non_paged_dense_fast_path_and_sparse_mask_match_gathered_attention() -> Result<()> {
        let cfg = DsaConfig {
            index_n_heads: 4,
            index_head_dim: 8,
            index_topk: 4,
            qk_rope_head_dim: 4,
            interleaved_rope: false,
            index_kpool: 0,
            index_kpool_always_select_tail: false,
            ..DsaConfig::DEEPSEEK
        };
        let indexer = make_test_indexer(cfg)?;
        let dev = Device::Cpu;
        let rope = DeepSeekV2RotaryEmbedding::new(
            &DeepSeekV2RopeConfig {
                rope_scaling: None,
                max_position_embeddings: 64,
                rope_theta: 10_000.0,
                qk_rope_head_dim: 4,
                half_split: false,
            },
            DType::F32,
            &dev,
        )?;

        // First call: 3 tokens <= index_topk -> fast path returns None.
        let hs0 = Tensor::randn(0f32, 1.0, (1, 3, 16), &dev)?;
        let qr0 = Tensor::randn(0f32, 1.0, (1, 3, 12), &dev)?;
        let pos0 = Tensor::arange(0u32, 3, &dev)?;
        let step0 = indexer.project_and_rotate(&hs0, &qr0, Some(&rope), Some(&pos0))?;
        // attention heads narrower than an indexer key, which then takes two of them
        let k0 = Tensor::randn(0f32, 1.0, (1, 2, 3, 6), &dev)?;
        let cached = indexer.with_riders(&step0, &k0)?;
        assert_eq!(cached.dims(), &[1, 4, 3, 6]);
        let (k, mask) = indexer.split_riders(&step0, &cached, 0, DType::F32)?;
        assert_eq!(
            k.flatten_all()?.to_vec1::<f32>()?,
            k0.flatten_all()?.to_vec1::<f32>()?
        );
        assert!(mask.is_none());

        // Second call: 4 more tokens -> total_len = 7 > index_topk (4) -> returns [1, 1, 4, 7] mask.
        let hs1 = Tensor::randn(0f32, 1.0, (1, 4, 16), &dev)?;
        let qr1 = Tensor::randn(0f32, 1.0, (1, 4, 12), &dev)?;
        let pos1 = Tensor::arange(3u32, 7, &dev)?;
        let step1 = indexer.project_and_rotate(&hs1, &qr1, Some(&rope), Some(&pos1))?;
        let k1 = Tensor::randn(0f32, 1.0, (1, 2, 4, 6), &dev)?;
        let cached = Tensor::cat(&[&cached, &indexer.with_riders(&step1, &k1)?], 2)?;
        let (_, mask) = indexer.split_riders(&step1, &cached, 3, DType::F32)?;
        let mask = mask.expect("sparse mask expected past index_topk");
        assert_eq!(mask.dims(), &[1, 1, 4, 7]);
        let rows = mask.i((0, 0))?.to_vec2::<f32>()?;
        for (r, row) in rows.iter().enumerate() {
            let finite = row.iter().filter(|v| v.is_finite()).count();
            assert_eq!(
                finite, 4,
                "row {r} should attend to exactly index_topk keys"
            );
            // Future positions strictly greater than 3 + r must be -inf.
            for (t, &v) in row.iter().enumerate().skip(3 + r + 1) {
                assert!(
                    v.is_infinite() && v.is_sign_negative(),
                    "row {r} col {t} leaked future"
                );
            }
        }
        Ok(())
    }

    // Index keys that tie once rounded to the cache's f16: a cold prompt that scored them unrounded would keep others.
    #[test]
    fn a_kept_prefix_attends_as_a_cold_prompt_over_a_half_cache() -> Result<()> {
        const TOKENS: usize = 40;
        const KEPT: usize = 32;
        const BLOCK: usize = 8;
        const HEADS: usize = 2;
        const DIM: usize = 8;
        const NEAR_TIE: f64 = 1e-5;
        const TOLERANCE: f32 = 1e-5;
        let dev = &Device::Cpu;
        let cfg = DsaConfig {
            index_n_heads: 2,
            index_head_dim: DIM,
            index_topk: 6,
            qk_rope_head_dim: 4,
            interleaved_rope: false,
            index_kpool: 0,
            index_kpool_always_select_tail: false,
            ..DsaConfig::DEEPSEEK
        };
        let indexer = make_test_indexer(cfg)?;
        let paged_attn = PagedAttention::new(dev)?;
        let index_keys = Tensor::ones((1, TOKENS, DIM), DType::F32, dev)?;
        let index_keys =
            (index_keys + (Tensor::randn(0f32, 1.0, (1, TOKENS, DIM), dev)? * NEAR_TIE)?)?;
        let step = DsaStepInputs {
            q: Tensor::ones((1, TOKENS, 2, DIM), DType::F32, dev)?,
            k: index_keys,
            weights: Tensor::ones((1, TOKENS, 2), DType::F32, dev)?,
            gate: None,
            rotary_emb: None,
            mrope: None,
        };
        let [q, k, v] = [(); 3].map(|()| Tensor::randn(0f32, 1.0, (1, HEADS, TOKENS, DIM), dev));
        let (q, k, v) = (q?, k?, v?);
        let cache = |heads| Tensor::zeros((TOKENS / BLOCK, heads, BLOCK, DIM), DType::F16, dev);
        let (keys, values, aux_keys, aux_values) =
            (cache(HEADS)?, cache(HEADS)?, cache(1)?, cache(1)?);
        let slots = Tensor::arange(0i64, TOKENS as i64, dev)?;
        paged_attn.write_rows(&k, &v, &keys, &values, &slots)?;
        let index_rows = step.k.unsqueeze(1)?;
        paged_attn.write_rows(&index_rows, &index_rows, &aux_keys, &aux_values, &slots)?;

        let attend = |cached: usize| -> Result<Tensor> {
            let len = TOKENS - cached;
            let step = DsaStepInputs {
                q: step.q.narrow(1, cached, len)?,
                k: step.k.narrow(1, cached, len)?,
                weights: step.weights.narrow(1, cached, len)?,
                gate: None,
                rotary_emb: None,
                mrope: None,
            };
            let batch = DsaPagedBatch {
                cached_lens: vec![cached],
                cur_lens: vec![len],
                block_size: BLOCK,
                block_tables: Some(vec![(0..(TOKENS / BLOCK) as u32).collect()]),
            };
            let rows = |t: &Tensor| t.narrow(2, cached, len)?.contiguous();
            indexer.sparse_standard_paged_forward(
                &rows(&q)?,
                &rows(&k)?,
                &rows(&v)?,
                &step,
                &keys,
                &values,
                &aux_keys,
                &aux_values,
                &batch,
                DIM,
                1.0,
            )
        };
        let cold = attend(0)?.narrow(2, KEPT, TOKENS - KEPT)?;
        let diff = (cold - attend(KEPT)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(diff < TOLERANCE, "{diff}");
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[test]
    fn sparse_attention_on_metal_matches_the_cpu() -> Result<()> {
        const TOLERANCE: f32 = 1e-5;
        const HEADS: usize = 4;
        const HEAD_DIM: usize = 16;
        const TOPK: usize = 6;
        const SCALE: f32 = 0.25;
        let (cpu, metal) = (Device::Cpu, Device::new_metal(0)?);
        for kv_heads in [1, 2, HEADS] {
            for (queries, offset) in [(1, 39), (40, 0), (5, 35)] {
                let total = offset + queries;
                let q = Tensor::randn(0f32, 1., (HEADS, queries, HEAD_DIM), &cpu)?;
                let k = Tensor::randn(0f32, 1., (total, kv_heads, HEAD_DIM), &cpu)?;
                let v = Tensor::randn(0f32, 1., (total, kv_heads, HEAD_DIM), &cpu)?;
                let picked = (0..queries)
                    .flat_map(|row| {
                        (0..TOPK).map(move |slot| (row + slot * 7) % (offset + row + 1))
                    })
                    .map(|key| key as u32)
                    .collect::<Vec<_>>();
                let picked = Tensor::from_vec(picked, (queries, TOPK), &cpu)?;
                let attend = |on: &Device| -> Result<Tensor> {
                    let [q, k, v, picked] = [&q, &k, &v, &picked].map(|t| t.to_device(on));
                    sparse_standard_attend_seq(&q?, &k?, &v?, &picked?, offset, SCALE, None)?
                        .to_device(&cpu)
                };
                let diff = (attend(&metal)? - attend(&cpu)?)?.abs()?.max_all()?;
                let diff = diff.to_scalar::<f32>()?;
                assert!(
                    diff < TOLERANCE,
                    "{kv_heads} kv heads, {queries} queries after {offset}: off by {diff}"
                );
            }
        }
        Ok(())
    }
}
