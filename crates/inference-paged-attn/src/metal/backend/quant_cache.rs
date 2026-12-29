//! Metal's paged attention over quantized caches: `kv_quant`'s rows, HND (`[blocks, kv_heads, block_size, row]`), u8 at
//! a uniform width or NVFP4's i16 units.

use inference_tensor::{DType, MetalStorage, Result, Shape, Storage, Tensor};

use crate::kv_quant::QuantGeom;
use crate::metal::{
    backend::{buffered, check_index, float_type},
    kernels::{
        quant::{self, RowsArgs},
        utils::{At, RowShape},
    },
};

fn row_shape(geom: &QuantGeom, caches: [&Tensor; 2]) -> Result<RowShape> {
    if !caches.iter().all(|cache| cache.is_contiguous()) {
        inference_tensor::bail!("quantized caches must be contiguous");
    }
    Ok(RowShape::new(geom.head_size, geom.block_size)?)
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

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use inference_tensor::{DType, Device, Result, Tensor};

    use crate::kv_quant::{self, NVFP4_BITS, NVFP4_CACHE_DTYPE};
    use crate::{gather_kv_cache_quant, paged_attention, reshape_and_cache};

    const HEADS: [usize; 3] = [8, 16, 32];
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
                let attend = |heads: usize, rows: usize| {
                    let table = Tensor::arange(0u32, blocks as u32, &device)?
                        .reshape((1, blocks))?
                        .repeat((rows, 1))?;
                    let lens = Tensor::new(vec![context as u32; rows], &device)?;
                    let q = Tensor::randn(0f32, 1f32, (rows, heads, HEAD_SIZE), &device)?;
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
                            1.0,
                            None,
                            None,
                        )?;
                        *q.borrow_mut() = out;
                        Ok(())
                    })
                };
                let attended = HEADS
                    .into_iter()
                    .map(|heads| {
                        let (decode, verify) = (attend(heads, 1)?, attend(heads, VERIFY_ROWS)?);
                        Ok(format!(
                            "{heads} heads decode {decode:>5.0} us, verify {verify:>5.0} us"
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?;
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
                    "{context:>6} {name:>6} {:>7.1} MB  {}  write {write:>7.0} us  gather {gather:>7.0} us",
                    bytes.iter().sum::<usize>() as f64 / 1e6,
                    attended.join("  ")
                );
            }
        }
        Ok(())
    }
}
