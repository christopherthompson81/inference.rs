//! CPU paged attention over quantized caches: `kv_quant`'s rows, HND (`[blocks, kv_heads, block_size, row]`) as
//! CUDA's and Vulkan's kernels read them, u8 at a uniform width or NVFP4's i16 units.

use inference_tensor::{CpuStorage, InplaceOp1, Layout, Result, Storage, Tensor};
use rayon::prelude::*;

use super::{Scoring, contiguous_offset, f32_rows, host_vec};
use crate::kv_quant;

pub(super) struct QuantGeom {
    pub(super) kv_heads: usize,
    head_size: usize,
    block_size: usize,
    k_bits: u32,
    v_bits: u32,
    k_row: usize,
    v_row: usize,
}

impl QuantGeom {
    pub(super) fn of(key_cache: &Tensor, value_cache: &Tensor, head_size: usize) -> Result<Self> {
        let (blocks, kv_heads, block_size, k_len) = key_cache.dims4()?;
        let (v_blocks, v_heads, v_block_size, v_len) = value_cache.dims4()?;
        if (blocks, kv_heads, block_size) != (v_blocks, v_heads, v_block_size)
            || key_cache.dtype() != value_cache.dtype()
        {
            inference_tensor::bail!(
                "shape mismatch key_cache {:?} and value_cache {:?}",
                key_cache.shape(),
                value_cache.shape()
            );
        }
        let bits = |cache: &Tensor, len| {
            kv_quant::cache_bits(cache.dtype(), len, head_size).ok_or_else(|| {
                inference_tensor::Error::msg(format!(
                    "a {:?} cache's rows {:?} hold no {head_size}-value quantized row",
                    cache.dtype(),
                    cache.shape()
                ))
            })
        };
        let unit = key_cache.dtype().size_in_bytes();
        Ok(Self {
            kv_heads,
            head_size,
            block_size,
            k_bits: bits(key_cache, k_len)?,
            v_bits: bits(value_cache, v_len)?,
            k_row: k_len * unit,
            v_row: v_len * unit,
        })
    }

    // the cache row (in rows) of `head`'s position `t` in `block`
    fn row(&self, block: usize, head: usize, t: usize) -> usize {
        (block * self.kv_heads + head) * self.block_size + t
    }
}

// NVFP4 rows hold K and V as they are; every other width holds them rotated
fn rotated(bits: u32) -> bool {
    bits != kv_quant::NVFP4_BITS
}

fn read_row(row: &[u8], bits: u32, out: &mut [f32]) {
    if rotated(bits) {
        kv_quant::dequantize_row(row, bits, out);
    } else {
        kv_quant::nvfp4_dequantize_into(row, out);
    }
}

fn write_row(values: &[f32], bits: u32, row: &mut [u8]) {
    if rotated(bits) {
        kv_quant::quantize_row(values, bits, row);
    } else {
        row.copy_from_slice(&kv_quant::nvfp4_quantize(values));
    }
}

fn bytes(s: &CpuStorage) -> Option<&[u8]> {
    match s {
        CpuStorage::U8(v) => Some(v),
        // SAFETY: an i16 slice's memory read as bytes, all of whose values are valid
        CpuStorage::I16(v) => {
            Some(unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), 2 * v.len()) })
        }
        _ => None,
    }
}

fn bytes_mut(s: &mut CpuStorage) -> Option<&mut [u8]> {
    match s {
        CpuStorage::U8(v) => Some(v),
        // SAFETY: as `bytes`; every byte pattern is a valid i16
        CpuStorage::I16(v) => {
            Some(unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), 2 * v.len()) })
        }
        _ => None,
    }
}

// a cache's bytes from its first element on
fn cache_bytes<'a>(op: &str, s: &'a CpuStorage, l: &Layout, unit: usize) -> Result<&'a [u8]> {
    let offset = contiguous_offset(op, l)? * unit;
    bytes(s)
        .map(|b| &b[offset..])
        .ok_or_else(|| inference_tensor::Error::msg(format!("{op}: unsupported cache dtype")))
}

struct WriteRows<'a> {
    // every token's rows, quantized: `[tokens, kv_heads, row]`
    rows: &'a [u8],
    row_bytes: usize,
    geom: &'a QuantGeom,
    slots: &'a [i64],
}

impl InplaceOp1 for WriteRows<'_> {
    fn name(&self) -> &'static str {
        "cpu-reshape-and-cache-quant"
    }
    fn cpu_fwd(&self, dst: &mut CpuStorage, dst_l: &Layout) -> Result<()> {
        let unit = if matches!(dst, CpuStorage::I16(_)) {
            2
        } else {
            1
        };
        let offset = contiguous_offset(self.name(), dst_l)? * unit;
        let Some(dst) = bytes_mut(dst) else {
            inference_tensor::bail!("{}: unsupported cache dtype", self.name());
        };
        let dst = &mut dst[offset..];
        let g = self.geom;
        let token_bytes = g.kv_heads * self.row_bytes;
        for (token, &slot) in self.slots.iter().enumerate() {
            if slot < 0 {
                continue;
            }
            let (block, t) = (slot as usize / g.block_size, slot as usize % g.block_size);
            for h in 0..g.kv_heads {
                let at = g.row(block, h, t) * self.row_bytes;
                let src = token * token_bytes + h * self.row_bytes;
                dst[at..at + self.row_bytes].copy_from_slice(&self.rows[src..src + self.row_bytes]);
            }
        }
        Ok(())
    }
}

fn quantize_rows(rows: &[f32], head_size: usize, bits: u32, row_bytes: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows.len() / head_size * row_bytes];
    out.par_chunks_mut(row_bytes)
        .zip(rows.par_chunks(head_size))
        .for_each(|(row, values)| write_row(values, bits, row));
    out
}

/// `reshape_and_cache` into quantized caches: each `[tokens, kv_heads, head_size]` row quantized into its slot.
pub(super) fn write(
    key: &Tensor,
    value: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    slot_mapping: &Tensor,
) -> Result<()> {
    let (tokens, kv_heads, head_size) = key.dims3()?;
    let geom = QuantGeom::of(key_cache, value_cache, head_size)?;
    if kv_heads != geom.kv_heads || value.dims3()? != key.dims3()? {
        inference_tensor::bail!(
            "reshape_and_cache: rows {:?} / {:?} do not fit the cache {:?}",
            key.shape(),
            value.shape(),
            key_cache.shape()
        );
    }
    let slots = host_vec::<i64>(slot_mapping, inference_tensor::DType::I64)?;
    if slots.len() < tokens {
        inference_tensor::bail!("reshape_and_cache: {} slots for {tokens} rows", slots.len());
    }
    let slots = &slots[..tokens];
    for (rows, cache, bits, row_bytes) in [
        (key, key_cache, geom.k_bits, geom.k_row),
        (value, value_cache, geom.v_bits, geom.v_row),
    ] {
        let rows = quantize_rows(&f32_rows(rows)?, head_size, bits, row_bytes);
        cache.inplace_op1(&WriteRows {
            rows: &rows,
            row_bytes,
            geom: &geom,
            slots,
        })?;
    }
    Ok(())
}

/// One query row per sequence over quantized caches, as `paged_attention`'s CPU kernel: a kv head's query heads
/// together, so each cached row is dequantized once for all of them.
pub(super) struct QuantDecode {
    pub(super) geom: QuantGeom,
    pub(super) q: Vec<f32>,
    pub(super) num_heads: usize,
    pub(super) block_tables: Vec<u32>,
    pub(super) max_blocks: usize,
    pub(super) context_lens: Vec<u32>,
    pub(super) scoring: Scoring,
}

impl QuantDecode {
    fn run(&self, kc: &[u8], vc: &[u8]) -> Vec<f32> {
        let g = &self.geom;
        let hs = g.head_size;
        let group = self.num_heads / g.kv_heads;
        let mut out = vec![0f32; self.q.len()];
        out.par_chunks_mut(group * hs)
            .enumerate()
            .for_each(|(at, out)| {
                let (seq, kv_head) = (at / g.kv_heads, at % g.kv_heads);
                let ctx = self.context_lens[seq] as usize;
                let table = &self.block_tables[seq * self.max_blocks..(seq + 1) * self.max_blocks];
                let mut qs = self.q[at * group * hs..(at + 1) * group * hs].to_vec();
                if rotated(g.k_bits) {
                    kv_quant::hadamard_groups(&mut qs);
                }
                let row_at =
                    |t: usize| g.row(table[t / g.block_size] as usize, kv_head, t % g.block_size);
                let mut row = vec![0f32; hs];
                let mut logits = vec![0f32; group * ctx];
                for t in 0..ctx {
                    let r = row_at(t);
                    read_row(&kc[r * g.k_row..(r + 1) * g.k_row], g.k_bits, &mut row);
                    for (j, q) in qs.chunks_exact(hs).enumerate() {
                        logits[j * ctx + t] = q.iter().zip(&row).map(|(a, b)| a * b).sum();
                    }
                }
                let inv: Vec<f32> = logits
                    .chunks_exact_mut(ctx.max(1))
                    .enumerate()
                    .map(|(j, l)| self.scoring.weights(l, kv_head * group + j))
                    .collect();
                for t in 0..ctx {
                    let r = row_at(t);
                    read_row(&vc[r * g.v_row..(r + 1) * g.v_row], g.v_bits, &mut row);
                    for (j, o) in out.chunks_exact_mut(hs).enumerate() {
                        let p = logits[j * ctx + t];
                        o.iter_mut().zip(&row).for_each(|(o, v)| *o += p * v);
                    }
                }
                for (o, inv) in out.chunks_exact_mut(hs).zip(inv) {
                    o.iter_mut().for_each(|o| *o *= inv);
                }
                if rotated(g.v_bits) {
                    kv_quant::hadamard_groups(out);
                }
            });
        out
    }

    pub(super) fn dispatch(&self, key_cache: &Tensor, value_cache: &Tensor) -> Result<Vec<f32>> {
        let (kc, kc_l) = key_cache.storage_and_layout();
        let (vc, vc_l) = value_cache.storage_and_layout();
        let (Storage::Cpu(kc), Storage::Cpu(vc)) = (&*kc, &*vc) else {
            inference_tensor::bail!("paged_attention: the caches are not on the CPU");
        };
        let unit = key_cache.dtype().size_in_bytes();
        Ok(self.run(
            cache_bytes("paged_attention", kc, kc_l, unit)?,
            cache_bytes("paged_attention", vc, vc_l, unit)?,
        ))
    }
}

/// Every sequence's cached rows end to end, dequantized and rotated back: `[num_tokens, kv_heads, head_size]` f32
/// keys and values.
pub(super) fn gather(
    geom: &QuantGeom,
    key_cache: &Tensor,
    value_cache: &Tensor,
    table: &[u32],
    stride: usize,
    cu: &[u32],
    num_tokens: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let (kc, kc_l) = key_cache.storage_and_layout();
    let (vc, vc_l) = value_cache.storage_and_layout();
    let (Storage::Cpu(kc), Storage::Cpu(vc)) = (&*kc, &*vc) else {
        inference_tensor::bail!("gather_kv_cache: the caches are not on the CPU");
    };
    let unit = key_cache.dtype().size_in_bytes();
    let kc = cache_bytes("gather_kv_cache", kc, kc_l, unit)?;
    let vc = cache_bytes("gather_kv_cache", vc, vc_l, unit)?;
    let g = geom;
    let width = g.kv_heads * g.head_size;
    let mut keys = vec![0f32; num_tokens * width];
    let mut values = vec![0f32; num_tokens * width];
    keys.par_chunks_mut(width)
        .zip(values.par_chunks_mut(width))
        .enumerate()
        .for_each(|(token, (kr, vr))| {
            let batch = cu.partition_point(|&start| start as usize <= token) - 1;
            let offset = token - cu[batch] as usize;
            let block = table[batch * stride + offset / g.block_size] as usize;
            let t = offset % g.block_size;
            for h in 0..g.kv_heads {
                let r = g.row(block, h, t);
                let (k, v) = (
                    &mut kr[h * g.head_size..(h + 1) * g.head_size],
                    &mut vr[h * g.head_size..(h + 1) * g.head_size],
                );
                read_row(&kc[r * g.k_row..(r + 1) * g.k_row], g.k_bits, k);
                read_row(&vc[r * g.v_row..(r + 1) * g.v_row], g.v_bits, v);
                if rotated(g.k_bits) {
                    kv_quant::hadamard_groups(k);
                }
                if rotated(g.v_bits) {
                    kv_quant::hadamard_groups(v);
                }
            }
        });
    Ok((keys, values))
}
