//! Qwen3.8-Flash-Next's QSA: a small indexer scores each complete block of `compress_ratio` keys by its pooled key,
//! and a query past the budget attends only to its top blocks plus the incomplete tail. The indexer's per-token rows
//! live in an auxiliary paged layer (host memory under CUDA): raw keys in K, each token's cos | sin in V. A second,
//! pooled layer keeps each block's pooled key across the block's cells, its first half in K and its second in V.

use std::sync::Arc;

use inference_nn::cuda::qsa::{
    QSA_PADDED_ROW, qsa_cells_width, qsa_decode_plan, qsa_index_queries, qsa_scores,
    qsa_select_cells, qsa_select_mask,
};
use inference_quant::{QuantMethod, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, Result, Tensor};

use super::config::{QsaCacheLayers, QsaConfig, TextConfig};
use crate::{
    attention::SdpaParams,
    layers::GemmaRmsNorm,
    paged_attention::{
        GatheredAttention, PagedAttention, PagedAttentionInputMetadata, SelectedAttention,
    },
    utils::unvarbuilder::UnVarBuilder,
};

// query rows scored and attended at once: bounds the score and mask buffers of a long prefill chunk
const QSA_QUERY_SLICE: usize = 128;
// Vulkan's masked attention: a slice is a dispatch and its reduce, and 128 rows leave most of the GPU idle; up to this
// many rows, as long as a slice's scores (per head, then summed) and kept bits fit QSA_SLICE_BYTES (Qwen4's 4 heads
// over a 12K context: ~2,000 rows; long contexts fall back to 128)
const QSA_QUERY_SLICE_VULKAN: usize = 1024;
const QSA_SLICE_BYTES: usize = 128 << 20;
// steps with at most this many query rows (decode, verification) gather each row's kept cells instead of masking
const QSA_GATHER_ROWS: usize = 16;
// from this many rows a sequence, scores run as one GEMM over its gathered pooled keys rather than the fused kernel,
// which reads them a pool a warp: a prompt chunk scores every pool for every row, decode for one
const QSA_GEMM_SCORE_ROWS: usize = 16;
// past this many budgets of keys a prompt chunk gathers its rows' kept cells too, a slice of rows at a time: masking
// scans the whole context for every row and stages or converts all of it, past the device's memory at long contexts
const QSA_GATHERED_PREFILL_BUDGETS: usize = 16;
// rows a gathered prefill slice attends at once: its compact cache is this many rows of kept cells
const QSA_GATHERED_PREFILL_SLICE: usize = 64;
// Vulkan's gathered rows read the cache in place, so a slice is bounded by its scores (QSA_SLICE_BYTES) within these
const QSA_ROWS_SLICE_MIN: usize = 64;
const QSA_ROWS_SLICE_MAX: usize = 1024;

enum IndexerProjection {
    // the checkpoint's `index_qk_proj`: the queries' heads, then the key
    Fused(Arc<dyn QuantMethod>),
    Split {
        q: Arc<dyn QuantMethod>,
        k: Arc<dyn QuantMethod>,
    },
}

pub(super) struct QsaIndexer {
    projection: IndexerProjection,
    q_norm: GemmaRmsNorm,
    // q_norm's weight in f32, as the fused query kernel reads it
    q_norm_f32: Tensor,
    k_norm: GemmaRmsNorm,
    cfg: QsaConfig,
    cache_layers: QsaCacheLayers,
}

/// What one full-attention layer's QSA needs from the step: the plan and its indexer caches (K and V of each).
#[derive(Clone, Copy)]
pub(super) struct QsaLayerInput<'a> {
    pub(super) step: &'a QsaStep,
    pub(super) cache: (&'a Tensor, &'a Tensor),
    pub(super) pooled: (&'a Tensor, &'a Tensor),
}

/// One forward's QSA plan, shared by every QSA layer: the blocks this step completes and, past the budget, the
/// pooled keys to score and each query row's position.
pub(super) struct QsaStep {
    pooling: Option<Pooling>,
    selection: Option<Selection>,
    // the rows each layer writes to its indexer's V (cos | sin | 0), made by the first layer
    rotation: std::sync::OnceLock<Tensor>,
}

struct Pooling {
    // the members' cells in block order, where the pooled cache keeps the block's key
    members: Tensor,
}

// What Vulkan's masked prompt attention reads of an attend call.
struct KeptAttention<'a> {
    query: &'a Tensor,
    key_cache: &'a Tensor,
    value_cache: &'a Tensor,
    table: &'a Tensor,
    selection: &'a Selection,
    positions: &'a Tensor,
    scores: &'a dyn Fn(usize, usize) -> Result<Tensor>,
    scale: f32,
    k: usize,
}

struct Selection {
    // (batch, pools) each sequence's pooled-key rows (a block's cells over the ratio)
    pool_cells: Tensor,
    // (batch, query_len) positions, QSA_PADDED_ROW on padding
    positions: Tensor,
    seq_lens: Tensor,
    // each sequence's real rows this step and its length, on the host (Vulkan's masked prompt attention)
    row_lens: Vec<(usize, usize)>,
    n_kv: usize,
    // the mask path's block table, its pages up to the longest row's tokens
    table: Option<Tensor>,
    // (batch, query_len) each row's kept cells, where a long prompt chunk gathers them
    prefill_kept: Option<Tensor>,
    gather: Option<Gather>,
}

// Per query row (batch-major): its sequence's block table row, the cells it keeps, and the compact cache's table.
struct Gather {
    table: Tensor,
    kept: Tensor,
    compact_table: Tensor,
}

/// A batch row of this step: its first position and how many real tokens it carries.
#[derive(Clone, Copy, Debug)]
pub(super) struct QsaRow {
    pub(super) start: usize,
    pub(super) len: usize,
}

impl QsaIndexer {
    pub(super) fn load(
        vb: ShardedVarBuilder,
        vb_norms: ShardedVarBuilder,
        cfg: &TextConfig,
        qsa: QsaConfig,
        cache_layers: QsaCacheLayers,
    ) -> Result<Self> {
        let linear = |name: &str, outputs: usize| {
            inference_quant::ReplicatedLayer::new(
                cfg.hidden_size,
                outputs,
                &cfg.quantization_config,
                false,
                vb.pp(name),
            )
        };
        let q_width = qsa.n_heads * qsa.head_dim;
        // EXL3 stores the fused projection as a trellis; only it is asked, as a recording checkpoint holds any name
        let exl3 = matches!(
            cfg.quantization_config,
            Some(inference_quant::QuantizedConfig::Exl3 { .. })
        );
        let names: &[&str] = if exl3 {
            &["weight", "trellis"]
        } else {
            &["weight"]
        };
        let projection = if names.iter().any(|name| {
            crate::layers::contains_tensor_or_uqff(&vb, &format!("index_qk_proj.{name}"))
        }) {
            IndexerProjection::Fused(linear(
                "index_qk_proj",
                q_width + qsa.kv_heads * qsa.head_dim,
            )?)
        } else {
            IndexerProjection::Split {
                q: linear("index_q_proj", q_width)?,
                k: linear("index_k_proj", qsa.kv_heads * qsa.head_dim)?,
            }
        };
        let q_norm = GemmaRmsNorm::new(qsa.head_dim, cfg.rms_norm_eps, vb_norms.pp("q_layernorm"))?;
        Ok(Self {
            projection,
            q_norm_f32: q_norm.weight().to_dtype(DType::F32)?,
            q_norm,
            k_norm: GemmaRmsNorm::new(qsa.head_dim, cfg.rms_norm_eps, vb_norms.pp("k_layernorm"))?,
            cfg: qsa,
            cache_layers,
        })
    }

    pub(super) fn cache_layers(&self) -> QsaCacheLayers {
        self.cache_layers
    }

    // `(b, s, heads, d)` queries and `(b, s, 1, d)` raw keys
    fn project(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, s, _) = x.dims3()?;
        let d = self.cfg.head_dim;
        let q_width = self.cfg.n_heads * d;
        let (q, k) = match &self.projection {
            IndexerProjection::Fused(qk) => {
                let qk = qk.forward(x)?;
                (
                    qk.narrow(D::Minus1, 0, q_width)?,
                    qk.narrow(D::Minus1, q_width, d)?,
                )
            }
            IndexerProjection::Split { q, k } => (q.forward(x)?, k.forward(x)?),
        };
        Ok((
            q.reshape((b, s, self.cfg.n_heads, d))?,
            k.reshape((b, s, 1, d))?,
        ))
    }

    /// Writes this step's raw keys, pools the blocks it completes, and past the budget returns the normed, rotated
    /// `(b, s, heads, d)` queries that score them (f32 on CUDA).
    pub(super) fn prepare(
        &self,
        x: &Tensor,
        cos_sin: &(Tensor, Tensor),
        input: QsaLayerInput<'_>,
        paged_attn: &PagedAttention,
        input_metadata: &PagedAttentionInputMetadata,
    ) -> Result<Option<Tensor>> {
        let (q, raw) = self.project(x)?;
        let (k_cache, v_cache) = input.cache;
        let device = x.device();
        let slots = input_metadata
            .slot_mappings
            .get(&device.location())
            .ok_or_else(|| {
                inference_tensor::Error::msg("QSA has no slot mapping for its device")
            })?;
        // each V row holds its token's cos | sin until its block completes and takes the pooled key, so pooling
        // rotates to the block's first position as the step placed it, M-RoPE included
        let half = cos_sin.0.dim(D::Minus1)?;
        let (b, s, _) = x.dims3()?;
        let made = input
            .step
            .rotation
            .get()
            .filter(|r| r.device().same_device(device) && r.dtype() == raw.dtype());
        let rotation = match made {
            Some(rotation) => rotation.clone(),
            None => {
                let rotation = Tensor::cat(
                    &[
                        &cos_sin.0.to_device(device)?.to_dtype(raw.dtype())?,
                        &cos_sin.1.to_device(device)?.to_dtype(raw.dtype())?,
                        &Tensor::zeros((b, s, self.cfg.head_dim - 2 * half), raw.dtype(), device)?,
                    ],
                    D::Minus1,
                )?
                .unsqueeze(1)?;
                let _ = input.step.rotation.set(rotation.clone());
                rotation
            }
        };
        paged_attn.write_rows(&raw.transpose(1, 2)?, &rotation, k_cache, v_cache, slots)?;
        if let Some(pooling) = &input.step.pooling {
            self.pool(pooling, half, paged_attn, input)?;
        }
        if input.step.selection.is_none() {
            return Ok(None);
        }
        let eps = self.q_norm.eps() as f32;
        if device.is_cuda() {
            let rotation = rotation.reshape((b * s, self.cfg.head_dim))?;
            return Ok(Some(qsa_index_queries(
                &q,
                &self.q_norm_f32,
                &rotation,
                half,
                eps,
            )?));
        }
        let q = crate::ops::rms_norm(&q, self.q_norm.weight(), eps)?;
        let cos_sin = (cos_sin.0.to_device(device)?, cos_sin.1.to_device(device)?);
        Ok(Some(
            rope_prefix(&q.transpose(1, 2)?, &cos_sin)?.transpose(1, 2)?,
        ))
    }

    fn pool(
        &self,
        pooling: &Pooling,
        half: usize,
        paged_attn: &PagedAttention,
        input: QsaLayerInput<'_>,
    ) -> Result<()> {
        let (k_cache, v_cache) = input.cache;
        let d = self.cfg.head_dim;
        let ratio = self.cfg.compress_ratio;
        let cells = pooling.members.to_device(k_cache.device())?;
        let members = cache_rows(k_cache, d)?.index_select(&cells, 0)?;
        let blocks = members.dim(0)? / self.cfg.compress_ratio;
        let rotation = cache_rows(v_cache, d)?
            .index_select(&cells, 0)?
            .reshape((blocks, self.cfg.compress_ratio, d))?
            .narrow(1, 0, 1)?
            .reshape((1, blocks, d))?;
        // the reference means in f32, then norms and rotates to the block's first position (in f32 off CUDA, whose
        // norm takes the cache's dtype; the write rounds to it)
        let dtype = if members.device().is_cuda() {
            members.dtype()
        } else {
            DType::F32
        };
        let pooled = members
            .to_dtype(DType::F32)?
            .reshape((blocks, self.cfg.compress_ratio, d))?
            .mean(1)?
            .to_dtype(dtype)?
            .reshape((1, 1, blocks, d))?;
        let rotation = rotation.to_dtype(dtype)?;
        let k_norm = self.k_norm.weight().to_dtype(dtype)?;
        let pooled = crate::ops::rms_norm(&pooled, &k_norm, self.k_norm.eps() as f32)?;
        let pooled = rope_prefix(
            &pooled,
            &(
                rotation.narrow(D::Minus1, 0, half)?,
                rotation.narrow(D::Minus1, half, half)?,
            ),
        )?;
        // across the block's cells: the first half in K, the second in V
        let split = |part: usize| -> Result<Tensor> {
            pooled
                .narrow(D::Minus1, part * d / 2, d / 2)?
                .contiguous()?
                .reshape((1, 1, blocks * ratio, d / (2 * ratio)))
        };
        let (pooled_k, pooled_v) = input.pooled;
        paged_attn.write_rows(
            &split(0)?,
            &split(1)?,
            pooled_k,
            pooled_v,
            &cells.to_dtype(DType::I64)?,
        )
    }

    /// Attention over the cells QSA keeps for each query: scores, the mask, then fattn, a slice of rows at a time.
    pub(super) fn attend(&self, call: QsaAttention<'_>) -> Result<Tensor> {
        let QsaAttention {
            q_index,
            query,
            input,
            key_cache,
            value_cache,
            paged_attn,
            input_metadata,
            sdpa_params,
        } = call;
        let selection = input
            .step
            .selection
            .as_ref()
            .expect("prepare returned queries only with a selection");
        let device = query.device();
        let d = self.cfg.head_dim;
        let (b, s, heads, _) = q_index.dims4()?;
        let ratio = self.cfg.compress_ratio;
        // a pooled key's half: `ratio` consecutive cells
        let pooled_half = |cache: &Tensor| -> Result<Tensor> {
            let rows = cache_rows(cache, d / (2 * ratio))?;
            rows.reshape((rows.dim(0)? / ratio, d / 2))
        };
        let (keys, keys_hi) = (pooled_half(input.pooled.0)?, pooled_half(input.pooled.1)?);
        let pool_cells = selection.pool_cells.to_device(device)?;
        let positions = selection.positions.to_device(device)?;
        let scale = (1. / (d as f64).sqrt()) as f32;
        let scores = |start: usize, rows: usize| -> Result<Tensor> {
            let q = q_index
                .narrow(1, start, rows)?
                .contiguous()?
                .reshape((b * rows, heads, d))?;
            // fused on CUDA and Vulkan; elsewhere its CPU fallback would copy every pooled key off the device
            if rows >= QSA_GEMM_SCORE_ROWS || !(device.is_cuda() || device.is_vulkan()) {
                return scores_gemm(&q, (&keys, &keys_hi), &pool_cells, rows, scale);
            }
            qsa_scores(&q, &keys, Some(&keys_hi), &pool_cells, rows, scale)
        };
        let k = self.cfg.budget / self.cfg.compress_ratio;
        if let Some(gather) = &selection.gather {
            let cells = qsa_select_cells(
                &scores(0, s)?,
                &positions.flatten_all()?,
                k,
                self.cfg.compress_ratio,
            )?;
            // each query row attends alone, as its own one-token sequence
            let (_, q_heads, _, q_dim) = query.dims4()?;
            let rows_query = query
                .transpose(1, 2)?
                .reshape((b * s, 1, q_heads, q_dim))?
                .transpose(1, 2)?;
            let out = paged_attn.attend_gathered(GatheredAttention {
                query: &rows_query,
                cells: &cells,
                kept: &gather.kept.to_device(device)?,
                block_table: &gather.table.to_device(device)?,
                compact_table: &gather.compact_table.to_device(device)?,
                key_cache,
                value_cache,
                sdpa_params,
                shared_rows: false,
            })?;
            return out
                .transpose(1, 2)?
                .reshape((b, s, q_heads, ()))?
                .transpose(1, 2);
        }
        let table = selection
            .table
            .as_ref()
            .expect("a selection without a gather has its table");
        if let Some(prefill_kept) = &selection.prefill_kept {
            // a Vulkan host K/V's pages, staged once for every slice's gather
            let contexts = selection
                .row_lens
                .iter()
                .map(|&(_, c)| c)
                .collect::<Vec<_>>();
            let staged = if device.is_vulkan() {
                inference_nn::paged_attention::stage_vulkan_host_pages(
                    key_cache,
                    value_cache,
                    table,
                    &contexts,
                )?
            } else {
                None
            };
            let (key_cache, value_cache, table) = match &staged {
                Some((k, v, t)) => (k, v, t),
                None => (key_cache, value_cache, table),
            };
            let (_, q_heads, _, q_dim) = query.dims4()?;
            // `(pages, heads, block_size, row)`, or vLLM's `(pages, heads, parts, block_size, run)`
            let block_size = key_cache.dim(if key_cache.rank() == 5 { 3 } else { 2 })?;
            let pages = qsa_cells_width(k, ratio).div_ceil(block_size);
            // Vulkan's matrix cores read each row's kept cells in place: no compact cache, so larger slices
            let rows_kernel = device.is_vulkan()
                && sdpa_params.sinks.is_none()
                && sdpa_params.softcap.is_none()
                && ratio.is_multiple_of(4)
                && inference_tensor::vulkan::takes_qsa_rows(key_cache, value_cache, q_dim);
            let slice = if rows_kernel {
                let pools = selection.pool_cells.dim(1)?;
                (QSA_SLICE_BYTES / (pools * 4).max(1)).clamp(QSA_ROWS_SLICE_MIN, QSA_ROWS_SLICE_MAX)
            } else {
                QSA_GATHERED_PREFILL_SLICE
            };
            let mut outputs = Vec::with_capacity(s.div_ceil(slice));
            for start in (0..s).step_by(slice) {
                let rows = slice.min(s - start);
                let cells = qsa_select_cells(
                    &scores(start, rows)?,
                    &positions.narrow(1, start, rows)?.flatten_all()?,
                    k,
                    ratio,
                )?;
                let kept = prefill_kept
                    .narrow(1, start, rows)?
                    .flatten_all()?
                    .contiguous()?;
                if rows_kernel {
                    // a lone sequence's table row serves all its rows; several sequences' rows each take theirs
                    let row_table = if b == 1 {
                        table.narrow(0, 0, 1)?
                    } else {
                        let sequence_of =
                            (0..b * rows).map(|r| (r / rows) as u32).collect::<Vec<_>>();
                        table.index_select(&Tensor::new(sequence_of.as_slice(), device)?, 0)?
                    };
                    let q_rows = query
                        .narrow(2, start, rows)?
                        .transpose(1, 2)?
                        .reshape((b * rows, q_heads, q_dim))?
                        .to_dtype(attention_dtype(query))?;
                    let out = inference_tensor::vulkan::qsa_rows_attention(
                        &inference_tensor::vulkan::QsaRows {
                            q: &q_rows,
                            key_cache,
                            value_cache,
                            block_tables: &row_table,
                            cells: &cells,
                            kept: &kept,
                            scale: sdpa_params.softmax_scale,
                        },
                    )?
                    .ok_or_else(|| {
                        inference_tensor::Error::msg("QSA rows kernel declined its caches")
                    })?;
                    outputs.push(
                        out.to_dtype(query.dtype())?
                            .reshape((b, rows, q_heads, q_dim))?
                            .transpose(1, 2)?,
                    );
                    continue;
                }
                // each sequence's table row for each of its rows, batch-major as the cells are
                let sequence_of = (0..b * rows).map(|r| (r / rows) as u32).collect::<Vec<_>>();
                let row_table = table
                    .index_select(&Tensor::new(sequence_of.as_slice(), device)?, 0)?
                    .contiguous()?;
                let compact = (0..(b * rows * pages) as u32).collect::<Vec<_>>();
                let rows_query = query
                    .narrow(2, start, rows)?
                    .transpose(1, 2)?
                    .reshape((b * rows, 1, q_heads, q_dim))?
                    .transpose(1, 2)?;
                let out = paged_attn.attend_gathered(GatheredAttention {
                    query: &rows_query,
                    cells: &cells,
                    kept: &kept,
                    block_table: &row_table,
                    compact_table: &Tensor::from_vec(compact, (b * rows, pages), device)?,
                    key_cache,
                    value_cache,
                    sdpa_params,
                    shared_rows: true,
                })?;
                outputs.push(
                    out.transpose(1, 2)?
                        .reshape((b, rows, q_heads, ()))?
                        .transpose(1, 2)?,
                );
            }
            return Tensor::cat(&outputs, 2);
        }
        if device.is_vulkan() {
            return self.attend_kept_vulkan(KeptAttention {
                query,
                key_cache,
                value_cache,
                table,
                selection,
                positions: &positions,
                scores: &scores,
                scale: sdpa_params.softmax_scale,
                k,
            });
        }
        let seq_lens = selection.seq_lens.to_device(device)?;
        // a host K/V's pages staged once for every slice
        let staged = paged_attn.stage_for_selected(key_cache, value_cache, table)?;
        let (key_cache, value_cache, block_table) = match &staged {
            Some((k, v, table)) => (k, v, table),
            None => (key_cache, value_cache, table),
        };
        let mut outputs = Vec::with_capacity(s.div_ceil(QSA_QUERY_SLICE));
        for start in (0..s).step_by(QSA_QUERY_SLICE) {
            let rows = QSA_QUERY_SLICE.min(s - start);
            let scores = scores(start, rows)?;
            let row_positions = positions.narrow(1, start, rows)?.flatten_all()?;
            let mask = qsa_select_mask(
                &scores,
                &row_positions,
                selection.n_kv,
                k,
                self.cfg.compress_ratio,
            )?;
            outputs.push(paged_attn.attend_selected(SelectedAttention {
                query: &query.narrow(2, start, rows)?,
                mask: &mask,
                key_cache,
                value_cache,
                input_metadata,
                seq_lens: &seq_lens,
                sdpa_params,
                block_table: Some(block_table),
            })?);
        }
        Tensor::cat(&outputs, 2)
    }

    // Vulkan's masked prompt attention: each slice of rows keeps its selection as bits, and each sequence's rows attend
    // over its cache in place through them (no per-row gather)
    fn attend_kept_vulkan(&self, call: KeptAttention<'_>) -> Result<Tensor> {
        let KeptAttention {
            query,
            key_cache,
            value_cache,
            table,
            selection,
            positions,
            scores,
            scale,
            k,
        } = call;
        let (b, q_heads, s, q_dim) = query.dims4()?;
        let ratio = self.cfg.compress_ratio;
        // a row's f32 pool scores, each head's and their sum, and its kept bits
        let row_bytes = selection.n_kv.div_ceil(ratio) * 4 * (self.cfg.n_heads + 1)
            + selection.n_kv.div_ceil(8);
        let slice =
            (QSA_SLICE_BYTES / row_bytes.max(1)).clamp(QSA_QUERY_SLICE, QSA_QUERY_SLICE_VULKAN);
        // a host K/V's pages, staged once for every slice
        let contexts = selection
            .row_lens
            .iter()
            .map(|&(_, c)| c)
            .collect::<Vec<_>>();
        let staged = inference_nn::paged_attention::stage_vulkan_host_pages(
            key_cache,
            value_cache,
            table,
            &contexts,
        )?;
        let (key_cache, value_cache, table) = match &staged {
            Some((k, v, t)) => (k, v, t),
            None => (key_cache, value_cache, table),
        };
        let mut outputs = Vec::with_capacity(s.div_ceil(slice));
        for start in (0..s).step_by(slice) {
            let rows = slice.min(s - start);
            let cells = qsa_select_cells(
                &scores(start, rows)?,
                &positions.narrow(1, start, rows)?.flatten_all()?,
                k,
                ratio,
            )?;
            let keep = inference_tensor::vulkan::qsa_keep_bits(&cells, selection.n_kv)?;
            let mut seqs = Vec::with_capacity(b);
            for (seq, &(len, context)) in selection.row_lens.iter().enumerate() {
                // the slice's real rows of this sequence, the last of them at `context - (len - start - real)`
                let real = len.saturating_sub(start).min(rows);
                let act = attention_dtype(query);
                let mut out = Tensor::zeros((q_heads, rows, q_dim), act, query.device())?;
                if real > 0 {
                    let q = query
                        .get(seq)?
                        .narrow(1, start, real)?
                        .transpose(0, 1)?
                        .to_dtype(act)?;
                    let attended = inference_tensor::vulkan::paged_prefill(
                        &inference_tensor::vulkan::PagedPrefill {
                            q: &q,
                            window: None,
                            key_cache,
                            value_cache,
                            block_table: &table.get(seq)?,
                            context: context - (len - start - real),
                            scale,
                            keep: Some(&keep.narrow(0, seq * rows, real)?),
                            sinks: None,
                            softcap: None,
                            bidirectional: false,
                        },
                    )?
                    .transpose(0, 1)?;
                    out = if real == rows {
                        attended
                    } else {
                        Tensor::cat(&[&attended, &out.narrow(1, real, rows - real)?], 1)?
                    };
                }
                seqs.push(out);
            }
            outputs.push(Tensor::stack(&seqs, 0)?);
        }
        Tensor::cat(&outputs, 2)?.to_dtype(query.dtype())
    }

    pub(super) fn residual_tensors(&self, uvb: &UnVarBuilder) {
        uvb.pp("q_layernorm")
            .add_tensor("weight", self.q_norm.original_weight().clone());
        uvb.pp("k_layernorm")
            .add_tensor("weight", self.k_norm.original_weight().clone());
    }
}

/// One full-attention layer's QSA attention: its indexer queries, its own queries `(b, heads, s, head_dim)` and caches.
pub(super) struct QsaAttention<'a> {
    pub(super) q_index: &'a Tensor,
    pub(super) query: &'a Tensor,
    pub(super) input: QsaLayerInput<'a>,
    pub(super) key_cache: &'a Tensor,
    pub(super) value_cache: &'a Tensor,
    pub(super) paged_attn: &'a PagedAttention,
    pub(super) input_metadata: &'a PagedAttentionInputMetadata,
    pub(super) sdpa_params: &'a SdpaParams,
}

// NeoX rotation of the leading `2 * cos.dim(-1)` dims of `(b, heads, s, d)`, with `(b, s, half)` cos/sin.
fn rope_prefix(x: &Tensor, (cos, sin): &(Tensor, Tensor)) -> Result<Tensor> {
    let half = cos.dim(D::Minus1)?;
    let d = x.dim(D::Minus1)?;
    // one rope dispatch on Vulkan, its columns past the rotated ones passed through, for the dozen ops below
    if x.device().is_vulkan() {
        let rows = |t: &Tensor| t.reshape(((), half));
        if let Some(out) = inference_tensor::vulkan::rope(x, &rows(cos)?, &rows(sin)?, None, true)?
        {
            return Ok(out);
        }
    }
    let cos = Tensor::cat(&[cos, cos], D::Minus1)?
        .unsqueeze(1)?
        .to_dtype(x.dtype())?;
    let sin = Tensor::cat(&[sin, sin], D::Minus1)?
        .unsqueeze(1)?
        .to_dtype(x.dtype())?;
    let rotated = x.narrow(D::Minus1, 0, 2 * half)?;
    let turned = Tensor::cat(
        &[
            &rotated.narrow(D::Minus1, half, half)?.neg()?,
            &rotated.narrow(D::Minus1, 0, half)?,
        ],
        D::Minus1,
    )?;
    let rotated = (rotated.broadcast_mul(&cos)? + turned.broadcast_mul(&sin)?)?;
    Tensor::cat(
        &[&rotated, &x.narrow(D::Minus1, 2 * half, d - 2 * half)?],
        D::Minus1,
    )
}

// An indexer cache as one row per cell: QSA's single key head in the HND layout, `(blocks, 1, block_size, d)`.
fn cache_rows(cache: &Tensor, head_dim: usize) -> Result<Tensor> {
    let (blocks, heads, block_size, d) = cache.dims4()?;
    if heads != 1 || d != head_dim {
        inference_tensor::bail!(
            "QSA's indexer cache must be one {head_dim}-wide head in the HND layout, got {:?}",
            cache.shape()
        );
    }
    cache.reshape((blocks * block_size, d))
}

// [`qsa_scores`] as one f32 GEMM a sequence: its pooled keys gathered from their two halves, every row's heads
// against them, relu, summed over the heads
fn scores_gemm(
    q: &Tensor,
    (keys, keys_hi): (&Tensor, &Tensor),
    pool_cells: &Tensor,
    rows_per_seq: usize,
    scale: f32,
) -> Result<Tensor> {
    let (_, heads, d) = q.dims3()?;
    let (seqs, pools) = pool_cells.dims2()?;
    let mut out = Vec::with_capacity(seqs);
    for seq in 0..seqs {
        let cells = pool_cells.get(seq)?;
        let pooled = Tensor::cat(
            &[
                keys.index_select(&cells, 0)?,
                keys_hi.index_select(&cells, 0)?,
            ],
            1,
        )?
        .to_dtype(DType::F32)?;
        let rows = q
            .narrow(0, seq * rows_per_seq, rows_per_seq)?
            .reshape((rows_per_seq * heads, d))?
            .to_dtype(DType::F32)?;
        out.push(
            (rows
                .matmul(&pooled.t()?)?
                .relu()?
                .reshape((rows_per_seq, heads, pools))?
                .sum(1)?
                * f64::from(scale))?,
        );
    }
    Tensor::cat(&out, 0)
}

/// Each listed `(row, position)`'s paged cell over `per` (1: the cell), through the device block table.
fn cells(table: &Tensor, block_size: usize, per: usize, at: &[(usize, usize)]) -> Result<Tensor> {
    let width = table.dim(1)?;
    let device = table.device();
    let (entries, offsets): (Vec<u32>, Vec<u32>) = at
        .iter()
        .map(|&(row, position)| {
            (
                (row * width + position / block_size) as u32,
                (position % block_size / per) as u32,
            )
        })
        .unzip();
    let blocks = table
        .flatten_all()?
        .index_select(&Tensor::new(entries.as_slice(), device)?, 0)?;
    blocks.affine((block_size / per) as f64, 0.)? + Tensor::new(offsets.as_slice(), device)?
}

/// What [`QsaStep::new`] reads from the forward.
pub(super) struct QsaStepInput<'a> {
    pub(super) cfg: QsaConfig,
    pub(super) rows: &'a [QsaRow],
    pub(super) query_len: usize,
    pub(super) input_metadata: &'a PagedAttentionInputMetadata,
    pub(super) device: &'a Device,
}

impl QsaStep {
    pub(super) fn new(input: QsaStepInput<'_>) -> Result<Self> {
        let QsaStepInput {
            cfg,
            rows,
            query_len,
            input_metadata,
            device,
        } = input;
        let ratio = cfg.compress_ratio;
        let block_size = input_metadata
            .block_size
            .ok_or_else(|| inference_tensor::Error::msg("QSA needs the paged block size"))?;
        if block_size % ratio != 0 {
            inference_tensor::bail!(
                "QSA's {ratio}-cell blocks must tile the {block_size}-cell pages"
            );
        }
        let table = input_metadata
            .block_tables
            .as_ref()
            .and_then(|tables| {
                tables
                    .get(&device.location())
                    .or_else(|| tables.values().next())
            })
            .ok_or_else(|| inference_tensor::Error::msg("QSA needs the paged block tables"))?
            .to_device(device)?;
        let context_lens = input_metadata.context_lens.as_ref().and_then(|lens| {
            lens.get(&device.location())
                .or_else(|| lens.values().next())
        });
        // a prompt's context lens leave out its own tokens, so only a completion step's count this one
        let completion =
            !input_metadata.is_first_prompt_chunk && input_metadata.num_cached_tokens.is_none();
        // a verify step gives each query token its own table row, each covering up to its token; a sequence's last
        // row covers all of it
        let per_token = query_len > 1 && table.dim(0)? == rows.len() * query_len;
        if completion
            && (query_len == 1 || per_token)
            && rows.iter().all(|r| r.len == query_len)
            && let Some(context_lens) = context_lens
        {
            return Self::decode(
                &cfg,
                &table,
                &context_lens.to_device(device)?,
                block_size,
                query_len,
            );
        }
        let table_row = move |row: usize| {
            if per_token {
                row * query_len + query_len - 1
            } else {
                row
            }
        };

        // blocks whose last cell this step writes
        let completed = rows
            .iter()
            .enumerate()
            .flat_map(|(row, r)| {
                (r.start.saturating_sub(ratio - 1).div_ceil(ratio)..(r.start + r.len) / ratio)
                    .map(move |block| (table_row(row), block))
            })
            .collect::<Vec<_>>();
        let pooling = if completed.is_empty() {
            None
        } else {
            let members = completed
                .iter()
                .flat_map(|&(row, block)| (0..ratio).map(move |m| (row, block * ratio + m)))
                .collect::<Vec<_>>();
            Some(Pooling {
                members: cells(&table, block_size, 1, &members)?,
            })
        };

        let longest = rows.iter().map(|r| r.start + r.len).max().unwrap_or(0);
        let selection = if longest > cfg.dense_context_len() {
            let pools = longest / ratio;
            let pool_cells = (0..rows.len())
                .flat_map(|row| {
                    let complete = (rows[row].start + rows[row].len) / ratio;
                    // past a row's own blocks, any valid cell: the kernel never reads them
                    (0..pools).map(move |block| {
                        (
                            if block < complete { table_row(row) } else { 0 },
                            block * ratio + ratio - 1,
                        )
                    })
                })
                .collect::<Vec<_>>();
            let pool_cells =
                cells(&table, block_size, ratio, &pool_cells)?.reshape((rows.len(), pools))?;
            let positions = rows
                .iter()
                .flat_map(|r| {
                    (0..query_len).map(move |c| {
                        if c < r.len {
                            (r.start + c) as u32
                        } else {
                            QSA_PADDED_ROW
                        }
                    })
                })
                .collect::<Vec<_>>();
            let seq_lens = rows
                .iter()
                .map(|r| (r.start + r.len) as u32)
                .collect::<Vec<_>>();
            let (selected_table, n_kv) =
                PagedAttention::selected_table(input_metadata, longest, device)?;
            // only CUDA and Vulkan have a masked attention
            let masked = device.is_cuda() || device.is_vulkan();
            let prefill_kept = (!masked || n_kv > QSA_GATHERED_PREFILL_BUDGETS * cfg.budget)
                .then(|| {
                    Tensor::new(kept_cells(&cfg, &positions).as_slice(), device)?
                        .reshape((rows.len(), query_len))
                })
                .transpose()?;
            // the mask path reads one table row per sequence
            let gather = (per_token || rows.len() * query_len <= QSA_GATHER_ROWS)
                .then(|| gather_plan(&cfg, &table, block_size, &positions, query_len, per_token))
                .transpose()?;
            Some(Selection {
                pool_cells,
                positions: Tensor::new(positions.as_slice(), device)?
                    .reshape((rows.len(), query_len))?,
                seq_lens: Tensor::new(seq_lens.as_slice(), device)?,
                row_lens: rows.iter().map(|r| (r.len, r.start + r.len)).collect(),
                n_kv,
                table: Some(selected_table),
                prefill_kept,
                gather,
            })
        } else {
            None
        };
        Ok(Self {
            pooling,
            selection,
            rotation: std::sync::OnceLock::new(),
        })
    }
}

impl QsaStep {
    // A decode or verify step's plan, all on the device: the same for every step of a table width, so a graph
    // replays it. A verify's query tokens are rows of their own; tokens of one block pool it alike, from the cells
    // the step has written.
    fn decode(
        cfg: &QsaConfig,
        table: &Tensor,
        context_lens: &Tensor,
        block_size: usize,
        query_len: usize,
    ) -> Result<Self> {
        let ratio = cfg.compress_ratio;
        let k = cfg.budget / ratio;
        let (rows, width) = table.dims2()?;
        let batch = rows / query_len;
        let capacity = width * block_size;
        let pools = capacity / ratio;
        let plan = qsa_decode_plan(table, context_lens, block_size, ratio, k, pools)?;
        let pooling = Pooling {
            members: plan.narrow(1, 0, ratio)?.flatten_all()?,
        };
        // a table this short never reaches the budget, so every step of its width attends densely
        let selection = if capacity > cfg.dense_context_len() {
            let positions = plan
                .narrow(1, ratio, 1)?
                .contiguous()?
                .reshape((batch, query_len))?;
            let pages = qsa_cells_width(k, ratio).div_ceil(block_size);
            // a sequence's pooled keys and length are its last query token's
            let last = |t: &Tensor, cols: usize| -> Result<Tensor> {
                t.reshape((batch, query_len, cols))?
                    .narrow(1, query_len - 1, 1)?
                    .reshape((batch, cols))?
                    .contiguous()
            };
            Some(Selection {
                pool_cells: last(&plan.narrow(1, ratio + 2, pools)?.contiguous()?, pools)?,
                seq_lens: last(context_lens, 1)?.flatten_all()?,
                // decode gathers; only a prompt's masked attention reads these
                row_lens: Vec::new(),
                n_kv: capacity,
                table: None,
                prefill_kept: None,
                gather: Some(Gather {
                    table: table.clone(),
                    kept: plan.narrow(1, ratio + 1, 1)?.flatten_all()?,
                    compact_table: compact_table(rows, pages, table.device())?,
                }),
                positions,
            })
        } else {
            None
        };
        Ok(Self {
            pooling: Some(pooling),
            selection,
            rotation: std::sync::OnceLock::new(),
        })
    }
}

// A decode gather's compact table, in order and the same every step: Vulkan's a cached identity, so a captured step
// takes it without a host upload
fn compact_table(rows: usize, pages: usize, device: &Device) -> Result<Tensor> {
    if device.is_vulkan() {
        return inference_tensor::vulkan::identity_u32(device, rows * pages)?
            .reshape((rows, pages));
    }
    let compact = (0..(rows * pages) as u32).collect::<Vec<_>>();
    Tensor::from_vec(compact, (rows, pages), device)
}

// The cells a row at each position keeps: past the budget exactly k blocks and its tail, before it everything up to it
fn kept_cells(cfg: &QsaConfig, positions: &[u32]) -> Vec<u32> {
    let ratio = cfg.compress_ratio;
    let k = cfg.budget / ratio;
    positions
        .iter()
        .map(|&p| {
            if p == QSA_PADDED_ROW {
                return 1;
            }
            let seen = p as usize + 1;
            (if seen / ratio <= k {
                seen
            } else {
                k * ratio + seen % ratio
            }) as u32
        })
        .collect()
}

// The gather's per-row inputs for `positions` (batch-major, `query_len` per sequence), whose `table` rows are the
// sequences' or, `per_token`, the query tokens' own.
fn gather_plan(
    cfg: &QsaConfig,
    table: &Tensor,
    block_size: usize,
    positions: &[u32],
    query_len: usize,
    per_token: bool,
) -> Result<Gather> {
    let ratio = cfg.compress_ratio;
    let k = cfg.budget / ratio;
    let device = table.device();
    let kept = kept_cells(cfg, positions);
    let sequence_of = (0..positions.len())
        .map(|row| (if per_token { row } else { row / query_len }) as u32)
        .collect::<Vec<_>>();
    let pages = qsa_cells_width(k, ratio).div_ceil(block_size);
    let compact = (0..(positions.len() * pages) as u32).collect::<Vec<_>>();
    Ok(Gather {
        table: table
            .index_select(&Tensor::new(sequence_of.as_slice(), device)?, 0)?
            .contiguous()?,
        kept: Tensor::new(kept.as_slice(), device)?,
        compact_table: Tensor::from_vec(compact, (positions.len(), pages), device)?,
    })
}

// Vulkan's attention takes a bf16 query as it is (its output bf16), anything else as f32
fn attention_dtype(query: &Tensor) -> DType {
    match query.dtype() {
        DType::BF16 => DType::BF16,
        _ => DType::F32,
    }
}
