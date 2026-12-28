//! CPU paged attention over float caches of whole rows, HND (`[blocks, kv_heads, block_size, head_size]`), which the
//! plain cache's kernels read.

use inference_tensor::cpu::attention::{DecodeAttention, Operands, RowRun, ScoreTerms};
use inference_tensor::{
    CpuStorage, Device, InplaceOp1, Layout, Result, Storage, Tensor, WithDType,
};

use super::{NO_SOFTCAP, Scoring, contiguous_offset};

// rows a thread gathers at a time
const GATHER_ROWS: usize = 64;

/// Whether a float key cache holds whole rows rather than vLLM's chunks.
pub(super) fn holds_rows(key_cache: &Tensor) -> bool {
    key_cache.rank() == 4
}

pub(super) struct RowGeom {
    pub(super) kv_heads: usize,
    pub(super) block_size: usize,
    pub(super) head_size: usize,
}

impl RowGeom {
    pub(super) fn of(key_cache: &Tensor, value_cache: &Tensor) -> Result<Self> {
        let (_, kv_heads, block_size, head_size) = key_cache.dims4()?;
        if value_cache.dims() != key_cache.dims() || value_cache.dtype() != key_cache.dtype() {
            inference_tensor::bail!(
                "mismatched key_cache {:?} and value_cache {:?}",
                key_cache.shape(),
                value_cache.shape()
            );
        }
        Ok(Self {
            kv_heads,
            block_size,
            head_size,
        })
    }

    // where `head`'s row of position `t` in `block` starts
    fn at(&self, block: usize, head: usize, t: usize) -> usize {
        ((block * self.kv_heads + head) * self.block_size + t) * self.head_size
    }
}

macro_rules! by_float {
    ($storage:expr, $op:expr, |$slice:ident| $body:expr) => {
        match $storage {
            CpuStorage::F32($slice) => $body,
            CpuStorage::F16($slice) => $body,
            CpuStorage::BF16($slice) => $body,
            _ => inference_tensor::bail!("{}: unsupported cache dtype", $op),
        }
    };
}

struct WriteRows<'a> {
    geom: &'a RowGeom,
    // `[tokens, kv_heads, head_size]`, contiguous and in the cache's dtype
    rows: &'a Tensor,
    slots: &'a [i64],
}

impl WriteRows<'_> {
    fn write<T: WithDType>(&self, dst: &mut [T]) -> Result<()> {
        let (rows, layout) = self.rows.storage_and_layout();
        let Storage::Cpu(rows) = &*rows else {
            inference_tensor::bail!("{}: the rows are not on the CPU", self.name());
        };
        let rows = &rows.as_slice::<T>()?[layout.start_offset()..];
        let g = self.geom;
        let token_len = g.kv_heads * g.head_size;
        for (&slot, token) in self.slots.iter().zip(rows.chunks_exact(token_len)) {
            let Ok(slot) = usize::try_from(slot) else {
                continue;
            };
            for (head, row) in token.chunks_exact(g.head_size).enumerate() {
                let at = g.at(slot / g.block_size, head, slot % g.block_size);
                dst[at..at + g.head_size].copy_from_slice(row);
            }
        }
        Ok(())
    }
}

impl InplaceOp1 for WriteRows<'_> {
    fn name(&self) -> &'static str {
        "cpu-reshape-and-cache-rows"
    }
    fn cpu_fwd(&self, dst: &mut CpuStorage, dst_l: &Layout) -> Result<()> {
        let offset = contiguous_offset(self.name(), dst_l)?;
        by_float!(dst, self.name(), |s| self.write(&mut s[offset..]))
    }
}

pub(super) fn write(
    geom: &RowGeom,
    key: &Tensor,
    value: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    slots: &[i64],
) -> Result<()> {
    for (rows, cache) in [(key, key_cache), (value, value_cache)] {
        let rows = rows.to_dtype(cache.dtype())?.contiguous()?;
        cache.inplace_op1(&WriteRows {
            geom,
            rows: &rows,
            slots,
        })?;
    }
    Ok(())
}

/// One query row per sequence, as `paged_attention` takes them.
pub(super) struct RowDecode<'a> {
    pub(super) geom: RowGeom,
    pub(super) q: &'a Tensor,
    pub(super) num_heads: usize,
    pub(super) block_tables: Vec<u32>,
    pub(super) max_blocks: usize,
    pub(super) context_lens: Vec<u32>,
    pub(super) scoring: Scoring,
}

impl RowDecode<'_> {
    pub(super) fn run(&self, key_cache: &Tensor, value_cache: &Tensor) -> Result<Vec<f32>> {
        let g = &self.geom;
        let heads_per_kv = self.num_heads / g.kv_heads;
        let lens: Vec<usize> = self.context_lens.iter().map(|&len| len as usize).collect();
        let run_at = |seq: usize, head: usize, pos: usize| {
            let block = self.block_tables[seq * self.max_blocks + pos / g.block_size] as usize;
            let t = pos % g.block_size;
            let at = g.at(block, head / heads_per_kv, t);
            RowRun {
                k: at,
                v: at,
                len: g.block_size - t,
            }
        };
        let attention = DecodeAttention {
            heads: self.num_heads,
            heads_per_kv,
            d: g.head_size,
            dv: g.head_size,
            scale: self.scoring.softmax_scale,
            lens: &lens,
            k_stride: g.head_size,
            v_stride: g.head_size,
            run_at: &run_at,
            terms: ScoreTerms {
                softcap: (self.scoring.softcapping != NO_SOFTCAP)
                    .then_some(self.scoring.softcapping),
                slopes: self.scoring.alibi_slopes.as_deref(),
                sinks: self.scoring.sinks.as_deref(),
            },
        };
        let q = self.q.to_dtype(key_cache.dtype())?.contiguous()?;
        let (q, q_l) = q.storage_and_layout();
        let (k, k_l) = key_cache.storage_and_layout();
        let (v, v_l) = value_cache.storage_and_layout();
        let starts = [
            q_l.start_offset(),
            contiguous_offset("paged_attention", k_l)?,
            contiguous_offset("paged_attention", v_l)?,
        ];
        let operands = match (&*q, &*k, &*v) {
            (
                Storage::Cpu(CpuStorage::F32(q)),
                Storage::Cpu(CpuStorage::F32(k)),
                Storage::Cpu(CpuStorage::F32(v)),
            ) => Operands::F32(from_starts([q, k, v], starts)),
            (
                Storage::Cpu(CpuStorage::F16(q)),
                Storage::Cpu(CpuStorage::F16(k)),
                Storage::Cpu(CpuStorage::F16(v)),
            ) => Operands::F16(from_starts([q, k, v], starts)),
            (
                Storage::Cpu(CpuStorage::BF16(q)),
                Storage::Cpu(CpuStorage::BF16(k)),
                Storage::Cpu(CpuStorage::BF16(v)),
            ) => Operands::BF16(from_starts([q, k, v], starts)),
            _ => inference_tensor::bail!("paged_attention: unsupported cache dtype"),
        };
        Ok(attention.attend(operands))
    }
}

fn from_starts<T>(slices: [&[T]; 3], starts: [usize; 3]) -> [&[T]; 3] {
    let [q, k, v] = slices;
    [&q[starts[0]..], &k[starts[1]..], &v[starts[2]..]]
}

/// Every sequence's rows end to end, `[num_tokens, kv_heads, head_size]` in the cache's dtype.
pub(super) fn gather(
    geom: &RowGeom,
    cache: &Tensor,
    table: &[u32],
    stride: usize,
    cu: &[u32],
    num_tokens: usize,
) -> Result<Tensor> {
    let (storage, layout) = cache.storage_and_layout();
    let Storage::Cpu(storage) = &*storage else {
        inference_tensor::bail!("gather_kv_cache: the cache is not on the CPU");
    };
    let offset = contiguous_offset("gather_kv_cache", layout)?;
    let from = GatherRows {
        geom,
        table,
        stride,
        cu,
        num_tokens,
    };
    by_float!(storage, "gather_kv_cache", |s| from.gather(&s[offset..]))
}

struct GatherRows<'a> {
    geom: &'a RowGeom,
    table: &'a [u32],
    stride: usize,
    cu: &'a [u32],
    num_tokens: usize,
}

impl GatherRows<'_> {
    fn gather<T: WithDType>(&self, cache: &[T]) -> Result<Tensor> {
        let g = self.geom;
        let token_len = g.kv_heads * g.head_size;
        let mut out = vec![T::zero(); self.num_tokens * token_len];
        let out_ptr = out.as_mut_ptr() as usize;
        let chunks = self.num_tokens.div_ceil(GATHER_ROWS);
        inference_tensor::utils::barrier_pool().execute_chunked(chunks, |range| {
            let tokens = range.start * GATHER_ROWS..self.num_tokens.min(range.end * GATHER_ROWS);
            // SAFETY: the ranges of tokens are disjoint
            let out = unsafe {
                let start = (out_ptr as *mut T).add(tokens.start * token_len);
                std::slice::from_raw_parts_mut(start, tokens.len() * token_len)
            };
            for (token, out) in tokens.zip(out.chunks_exact_mut(token_len)) {
                let seq = self.cu.partition_point(|&start| start as usize <= token) - 1;
                let pos = token - self.cu[seq] as usize;
                let block = self.table[seq * self.stride + pos / g.block_size] as usize;
                for (head, row) in out.chunks_exact_mut(g.head_size).enumerate() {
                    let at = g.at(block, head, pos % g.block_size);
                    row.copy_from_slice(&cache[at..at + g.head_size]);
                }
            }
        });
        Tensor::from_vec(
            out,
            (self.num_tokens, g.kv_heads, g.head_size),
            &Device::Cpu,
        )
    }
}
