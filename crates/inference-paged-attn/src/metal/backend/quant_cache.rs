//! Metal's paged attention over quantized caches: `kv_quant`'s rows, HND (`[blocks, kv_heads, block_size, row]`), u8 at
//! a uniform width or NVFP4's i16 units.

use std::ops::Deref;

use inference_tensor::{DType, Layout, MetalStorage, Result, Shape, Storage, Tensor};

use crate::kv_quant::QuantGeom;
use crate::metal::kernels::{
    PagedAttentionDType,
    quant::{self, At, AttentionArgs, RowShape, RowsArgs},
};

// `softcapping` of exactly this value means no capping
const NO_SOFTCAP: f32 = 1.0;

struct Buffered<'a, S: Deref<Target = Storage>>(S, &'a Layout, DType);

impl<S: Deref<Target = Storage>> Buffered<'_, S> {
    fn at(&self) -> Result<At<'_>> {
        let Storage::Metal(storage) = &*self.0 else {
            inference_tensor::bail!("a quantized Metal cache needs every tensor on Metal");
        };
        Ok(At(
            storage.buffer(),
            self.1.start_offset() * self.2.size_in_bytes(),
        ))
    }
}

macro_rules! buffered {
    ($tensor:expr) => {{
        let tensor: &Tensor = $tensor;
        let (storage, layout) = tensor.storage_and_layout();
        Buffered(storage, layout, tensor.dtype())
    }};
}

fn float_type(dtype: DType) -> Result<PagedAttentionDType> {
    Ok(match dtype {
        DType::F16 => PagedAttentionDType::F16,
        DType::BF16 => PagedAttentionDType::BF16,
        DType::F32 => PagedAttentionDType::F32,
        other => inference_tensor::bail!("dtype {other:?} is not supported"),
    })
}

fn check_index(what: &str, tensor: &Tensor) -> Result<()> {
    if !matches!(tensor.dtype(), DType::I32 | DType::U32) || !tensor.is_contiguous() {
        inference_tensor::bail!(
            "{what} must be contiguous i32 or u32, got {:?}",
            tensor.dtype()
        );
    }
    Ok(())
}

fn row_shape(geom: &QuantGeom, caches: [&Tensor; 2]) -> Result<RowShape> {
    if !caches.iter().all(|cache| cache.is_contiguous()) {
        inference_tensor::bail!("quantized caches must be contiguous");
    }
    Ok(RowShape {
        head_size: u16::try_from(geom.head_size)?,
        block_size: u16::try_from(geom.block_size)?,
    })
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
    if slot_mapping.dims1()? < tokens
        || slot_mapping.dtype() != DType::I64
        || !slot_mapping.is_contiguous()
    {
        inference_tensor::bail!(
            "reshape_and_cache: {tokens} rows need as many i64 slots, got {slot_mapping:?}"
        );
    }
    if tokens == 0 {
        return Ok(());
    }
    let shape = row_shape(&geom, [key_cache, value_cache])?;
    let device = key_cache.device().as_metal_device()?;
    let encoder = device.command_encoder()?;
    encoder.set_label("reshape-and-cache-quant");
    let slots = buffered!(slot_mapping);
    for (rows, cache, bits) in [
        (key, key_cache, geom.k_bits),
        (value, value_cache, geom.v_bits),
    ] {
        if rows.stride()[1..] != [head_size, 1] {
            inference_tensor::bail!("reshape_and_cache: a token's rows must be contiguous");
        }
        let (rows, cache, ty, stride) = (
            buffered!(rows),
            buffered!(cache),
            float_type(rows.dtype())?,
            rows.stride()[0],
        );
        quant::call_write(
            device.device(),
            encoder.as_ref(),
            shape,
            &quant::Write {
                rows: rows.at()?,
                cache: cache.at()?,
                slots: slots.at()?,
                ty,
                bits: u16::try_from(bits)?,
                tokens,
                args: RowsArgs {
                    kv_heads: i32::try_from(kv_heads)?,
                    src_stride: i32::try_from(stride)?,
                    num_seqs: 0,
                    table_stride: 0,
                },
            },
        )
        .map_err(inference_tensor::Error::wrap)?;
    }
    Ok(())
}

/// Every sequence's quantized rows end to end, dequantized and rotated back: `[num_tokens, kv_heads, head_dim]`.
pub fn gather_kv_cache_quant(
    key_cache: &Tensor,
    value_cache: &Tensor,
    block_table: &Tensor,
    cu_seq_lens: &Tensor,
    num_tokens: usize,
    head_dim: usize,
    out_dtype: DType,
) -> Result<(Tensor, Tensor)> {
    let geom = QuantGeom::of(key_cache, value_cache, head_dim)?;
    let shape = row_shape(&geom, [key_cache, value_cache])?;
    let (block_table, cu_seq_lens) = (block_table.contiguous()?, cu_seq_lens.contiguous()?);
    check_index("gather_kv_cache: block_table", &block_table)?;
    check_index("gather_kv_cache: cu_seq_lens", &cu_seq_lens)?;
    let (_, table_stride) = block_table.dims2()?;
    let num_seqs = cu_seq_lens.dims1()?.saturating_sub(1);
    let device = key_cache.device();
    let out_shape = (num_tokens, geom.kv_heads, head_dim);
    if num_tokens == 0 {
        let empty = Tensor::zeros(out_shape, out_dtype, device)?;
        return Ok((empty.clone(), empty));
    }
    let gather = |cache: &Tensor, bits: u32| -> Result<Tensor> {
        let device = device.as_metal_device()?;
        let count = Shape::from(out_shape).elem_count();
        let out = device.new_buffer(count, out_dtype, "gather-kv-cache-quant")?;
        let (cache, table, ends) = (
            buffered!(cache),
            buffered!(&block_table),
            buffered!(&cu_seq_lens),
        );
        let encoder = device.command_encoder()?;
        encoder.set_label("gather-kv-cache-quant");
        quant::call_gather(
            device.device(),
            encoder.as_ref(),
            shape,
            &quant::Gather {
                cache: cache.at()?,
                out: At(&out, 0),
                block_table: table.at()?,
                cu_seq_lens: ends.at()?,
                ty: float_type(out_dtype)?,
                bits: u16::try_from(bits)?,
                tokens: num_tokens,
                args: RowsArgs {
                    kv_heads: i32::try_from(geom.kv_heads)?,
                    src_stride: 0,
                    num_seqs: i32::try_from(num_seqs)?,
                    table_stride: i32::try_from(table_stride)?,
                },
            },
        )
        .map_err(inference_tensor::Error::wrap)?;
        let storage = MetalStorage::new(out.clone(), device.clone(), count, out_dtype);
        Ok(Tensor::from((
            Storage::Metal(storage),
            Shape::from(out_shape),
        )))
    };
    Ok((
        gather(key_cache, geom.k_bits)?,
        gather(value_cache, geom.v_bits)?,
    ))
}

/// `paged_attention`'s call over quantized caches.
pub(super) struct QuantDecode<'a> {
    pub(super) q: &'a Tensor,
    pub(super) key_cache: &'a Tensor,
    pub(super) value_cache: &'a Tensor,
    pub(super) block_tables: &'a Tensor,
    pub(super) context_lens: &'a Tensor,
    pub(super) alibi_slopes: Option<&'a Tensor>,
    pub(super) max_context_len: usize,
    pub(super) softmax_scale: f32,
    pub(super) softcapping: f32,
    pub(super) sinks: Option<&'a Tensor>,
}

pub(super) fn attend(call: &QuantDecode<'_>) -> Result<Tensor> {
    let q = call.q.contiguous()?;
    let (num_seqs, heads, head_size) = q.dims3()?;
    let geom = QuantGeom::of(call.key_cache, call.value_cache, head_size)?;
    if !heads.is_multiple_of(geom.kv_heads) {
        inference_tensor::bail!(
            "paged_attention: {heads} query heads over {} kv heads",
            geom.kv_heads
        );
    }
    if head_size > quant::MAX_HEAD_SIZE {
        inference_tensor::bail!(
            "paged_attention: heads of {head_size} are over the kernel's {}",
            quant::MAX_HEAD_SIZE
        );
    }
    let shape = row_shape(&geom, [call.key_cache, call.value_cache])?;
    check_index("paged_attention: block_tables", call.block_tables)?;
    check_index("paged_attention: context_lens", call.context_lens)?;
    let (table_rows, table_stride) = call.block_tables.dims2()?;
    if table_rows != num_seqs || call.context_lens.dims1()? != num_seqs {
        inference_tensor::bail!(
            "paged_attention: {num_seqs} queries, block tables {:?}, context lens {:?}",
            call.block_tables.shape(),
            call.context_lens.shape()
        );
    }
    let per_head = |t: Option<&Tensor>| {
        t.map(|t| t.to_dtype(DType::F32)?.flatten_all()?.contiguous())
            .transpose()
    };
    let (slopes, sinks) = (per_head(call.alibi_slopes)?, per_head(call.sinks)?);
    let partitions = call.max_context_len.div_ceil(quant::PARTITION).max(1);

    let device = q.device().as_metal_device()?;
    let parts = num_seqs * heads * partitions;
    let partials = device.new_buffer(parts * head_size, DType::F32, "quant-attention-partials")?;
    let stats = device.new_buffer(parts * 2, DType::F32, "quant-attention-stats")?;
    let out = device.new_buffer(q.elem_count(), q.dtype(), "quant-attention-out")?;
    {
        let (q_s, k_s, v_s, table_s, lens_s) = (
            buffered!(&q),
            buffered!(call.key_cache),
            buffered!(call.value_cache),
            buffered!(call.block_tables),
            buffered!(call.context_lens),
        );
        let slopes_s = slopes.as_ref().map(|t| buffered!(t));
        let sinks_s = sinks.as_ref().map(|t| buffered!(t));
        let encoder = device.command_encoder()?;
        encoder.set_label("paged-attention-quant");
        quant::call_attention(
            device.device(),
            encoder.as_ref(),
            shape,
            &quant::Attention {
                q: q_s.at()?,
                key_cache: k_s.at()?,
                value_cache: v_s.at()?,
                block_tables: table_s.at()?,
                context_lens: lens_s.at()?,
                alibi_slopes: slopes_s.as_ref().map(Buffered::at).transpose()?,
                sinks: sinks_s.as_ref().map(Buffered::at).transpose()?,
                partials: &partials,
                stats: &stats,
                out: &out,
                ty: float_type(q.dtype())?,
                k_bits: u16::try_from(geom.k_bits)?,
                v_bits: u16::try_from(geom.v_bits)?,
                num_seqs,
                use_softcap: call.softcapping != NO_SOFTCAP,
                args: AttentionArgs {
                    kv_heads: i32::try_from(geom.kv_heads)?,
                    heads: i32::try_from(heads)?,
                    table_stride: i32::try_from(table_stride)?,
                    partitions: i32::try_from(partitions)?,
                    scale: call.softmax_scale,
                    softcap: call.softcapping,
                },
            },
        )
        .map_err(inference_tensor::Error::wrap)?;
    }
    let storage = MetalStorage::new(out, device.clone(), q.elem_count(), q.dtype());
    Ok(Tensor::from((Storage::Metal(storage), q.shape().clone())))
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use inference_tensor::{DType, Device, Result, Tensor};

    use super::NO_SOFTCAP;
    use crate::kv_quant::{self, NVFP4_BITS, NVFP4_CACHE_DTYPE};
    use crate::{gather_kv_cache_quant, paged_attention, reshape_and_cache};

    const HEADS: usize = 32;
    const KV_HEADS: usize = 8;
    const HEAD_SIZE: usize = 128;
    const BLOCK: usize = 32;

    fn caches(
        device: &Device,
        blocks: usize,
        bits: Option<(u32, u32)>,
    ) -> Result<(Tensor, Tensor)> {
        let Some((k, v)) = bits else {
            let vector = 16 / DType::BF16.size_in_bytes();
            let k = (blocks, KV_HEADS, HEAD_SIZE / vector, BLOCK, vector);
            let v = (blocks, KV_HEADS, HEAD_SIZE, BLOCK);
            return Ok((
                Tensor::zeros(k, DType::BF16, device)?,
                Tensor::zeros(v, DType::BF16, device)?,
            ));
        };
        let rows = |bits| {
            let (units, dtype) = if bits == NVFP4_BITS {
                (kv_quant::nvfp4_row_bytes(HEAD_SIZE) / 2, NVFP4_CACHE_DTYPE)
            } else {
                (kv_quant::row_bytes(HEAD_SIZE, bits), DType::U8)
            };
            Tensor::zeros((blocks, KV_HEADS, BLOCK, units), dtype, device)
        };
        Ok((rows(k)?, rows(v)?))
    }

    // Decode, verify, write and gather times by cache type against a BF16 cache's:
    // cargo nextest run --release -p inference-paged-attn --features metal --run-ignored only --no-capture cache_speed
    #[test]
    #[ignore]
    fn quant_cache_speed() -> Result<()> {
        const CALLS: usize = 40;
        const ROUNDS: usize = 5;
        const VERIFY_ROWS: usize = 4;
        let device = Device::new_metal(0)?;
        let nvfp4 = Some((NVFP4_BITS, NVFP4_BITS));
        for context in [1024, 8192, 32768] {
            let rows = |std: f32| {
                Tensor::randn(0f32, std, (context, KV_HEADS, HEAD_SIZE), &device)?
                    .to_dtype(DType::BF16)
            };
            let (k, v) = (rows(1.0)?, rows(1.0)?);
            let slots = Tensor::arange(0i64, context as i64, &device)?;
            let blocks = context / BLOCK;
            for (name, bits) in [
                ("bf16", None),
                ("q8", Some((8, 8))),
                ("q8q4", Some((8, 4))),
                ("q4", Some((4, 4))),
                ("q3", Some((3, 3))),
                ("nvfp4", nvfp4),
            ] {
                let (kc, vc) = caches(&device, blocks, bits)?;
                let bytes = [&kc, &vc].map(|c| c.elem_count() * c.dtype().size_in_bytes());
                // the best round of `calls` calls, each reading the one before it
                let time = |calls: usize, call: &dyn Fn() -> Result<()>| -> Result<f64> {
                    let mut best = f64::MAX;
                    for _ in 0..ROUNDS {
                        device.synchronize()?;
                        let start = Instant::now();
                        for _ in 0..calls {
                            call()?;
                        }
                        device.synchronize()?;
                        best = best.min(start.elapsed().as_secs_f64() * 1e6 / calls as f64);
                    }
                    Ok(best)
                };
                let write = time(1, &|| {
                    reshape_and_cache(&k, &v, None, None, &kc, &vc, &slots)
                })?;
                let attend = |rows: usize| {
                    let table = Tensor::arange(0u32, blocks as u32, &device)?
                        .reshape((1, blocks))?
                        .repeat((rows, 1))?;
                    let lens = Tensor::new(vec![context as u32; rows], &device)?;
                    let q = Tensor::randn(0f32, 1f32, (rows, HEADS, HEAD_SIZE), &device)?;
                    let q = std::cell::RefCell::new(q.to_dtype(DType::BF16)?);
                    time(CALLS, &|| {
                        let out = paged_attention(
                            &q.borrow(),
                            None,
                            None,
                            &kc,
                            &vc,
                            &table,
                            &lens,
                            None,
                            context,
                            1.0 / (HEAD_SIZE as f32).sqrt(),
                            NO_SOFTCAP,
                            None,
                            None,
                        )?;
                        *q.borrow_mut() = out;
                        Ok(())
                    })
                };
                let (decode, verify) = (attend(1)?, attend(VERIFY_ROWS)?);
                let table = Tensor::arange(0u32, blocks as u32, &device)?.reshape((1, blocks))?;
                let ends = Tensor::new(&[0u32, context as u32], &device)?;
                let gather = time(1, &|| {
                    if bits.is_some() {
                        gather_kv_cache_quant(
                            &kc,
                            &vc,
                            &table,
                            &ends,
                            context,
                            HEAD_SIZE,
                            DType::BF16,
                        )?;
                    } else {
                        crate::gather_kv_cache(
                            &kc,
                            &vc,
                            None,
                            None,
                            &table,
                            &ends,
                            context,
                            DType::BF16,
                        )?;
                    }
                    Ok(())
                })?;
                println!(
                    "{context:>6} {name:>6} {:>7.1} MB  decode {decode:>7.0} us  verify {verify:>7.0} us  \
                     write {write:>7.0} us  gather {gather:>7.0} us",
                    bytes.iter().sum::<usize>() as f64 / 1e6
                );
            }
        }
        Ok(())
    }
}
