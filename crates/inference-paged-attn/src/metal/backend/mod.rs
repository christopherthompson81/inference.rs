mod cache;
mod gather_kv;
mod paged_attention;
mod quant_cache;

use std::ops::Deref;

use inference_tensor::{DType, Layout, Result, Storage, Tensor};

use crate::metal::kernels::{PagedAttentionDType, utils::At};

/// A tensor's Metal buffer, held for as long as its offset is used.
struct Buffered<'a, S: Deref<Target = Storage>>(S, &'a Layout, DType);

impl<S: Deref<Target = Storage>> Buffered<'_, S> {
    fn at(&self) -> Result<At<'_>> {
        let Storage::Metal(storage) = &*self.0 else {
            inference_tensor::bail!("a Metal cache needs every tensor on Metal");
        };
        Ok(At(
            storage.buffer(),
            self.1.start_offset() * self.2.size_in_bytes(),
        ))
    }
}

macro_rules! buffered {
    ($tensor:expr) => {{
        let tensor: &inference_tensor::Tensor = $tensor;
        let (storage, layout) = tensor.storage_and_layout();
        $crate::metal::backend::Buffered(storage, layout, tensor.dtype())
    }};
}

use buffered;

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

fn validate_kv_cache_scales(
    cache_dtype: DType,
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    op: &str,
) -> Result<()> {
    match (cache_dtype, k_scale, v_scale) {
        (DType::F8E4M3, Some(k_scale), Some(v_scale)) => {
            if k_scale.dtype() != DType::F32
                || v_scale.dtype() != DType::F32
                || k_scale.elem_count() != 1
                || v_scale.elem_count() != 1
            {
                inference_tensor::bail!("{op} requires scalar f32 K/V scales for an f8e4m3 cache");
            }
        }
        (DType::F8E4M3, _, _) => {
            inference_tensor::bail!("{op} requires explicit K/V scales for an f8e4m3 cache");
        }
        (_, None, None) => {}
        (_, _, _) => inference_tensor::bail!("{op} only accepts K/V scales for an f8e4m3 cache"),
    }
    Ok(())
}

pub use cache::copy_blocks;
pub use gather_kv::gather_kv_cache;
pub use paged_attention::{paged_attention, reshape_and_cache};
pub use quant_cache::gather_kv_cache_quant;

#[cfg(test)]
mod tests {
    use inference_tensor::{DType, Device, Result, Tensor};

    use super::{gather_kv_cache, reshape_and_cache};

    const TOKENS: usize = 6;
    const KV_HEADS: usize = 2;
    const HEAD_SIZE: usize = 64;
    const BLOCK_SIZE: usize = 4;
    const BLOCKS: usize = 3;
    // both exact in every dtype, FP8 included, so a cached row reads back bit for bit
    const K_SCALE: f32 = 0.5;
    const V_SCALE: f32 = 2.0;

    #[test]
    fn metal_gather_recovers_the_written_rows() -> Result<()> {
        let device = Device::new_metal(0)?;
        let row = |sign: f32| {
            let values = (0..TOKENS * KV_HEADS * HEAD_SIZE)
                .map(|i| sign * (8 + i % 8) as f32 * ((i / 8 % 4) as f32).exp2())
                .collect::<Vec<_>>();
            Tensor::from_vec(values, (TOKENS, KV_HEADS, HEAD_SIZE), &device)
        };
        let (keys, values) = (row(1.0)?, row(-1.0)?);
        // blocks 2 then 0
        let slots = Tensor::new(&[8i64, 9, 10, 11, 0, 1], &device)?;
        let table = Tensor::new(&[[2u32, 0]], &device)?;
        let lens = Tensor::new(&[0u32, TOKENS as u32], &device)?;
        let fp8_scales = Some((K_SCALE, V_SCALE));
        for (cache_dtype, kv_dtype, scales) in [
            (DType::F32, DType::F32, None),
            (DType::BF16, DType::BF16, None),
            (DType::F16, DType::F16, None),
            (DType::F8E4M3, DType::F32, fp8_scales),
            (DType::F8E4M3, DType::BF16, fp8_scales),
            (DType::F8E4M3, DType::F16, fp8_scales),
        ] {
            let scales = scales
                .map(|(k, v)| {
                    Ok::<_, inference_tensor::Error>((
                        Tensor::new(&[k], &device)?,
                        Tensor::new(&[v], &device)?,
                    ))
                })
                .transpose()?;
            let (k_scale, v_scale) = scales.as_ref().map(|(k, v)| (k, v)).unzip();
            let x = 16 / cache_dtype.size_in_bytes();
            let key_cache = Tensor::zeros(
                (BLOCKS, KV_HEADS, HEAD_SIZE / x, BLOCK_SIZE, x),
                cache_dtype,
                &device,
            )?;
            let value_cache = Tensor::zeros(
                (BLOCKS, KV_HEADS, HEAD_SIZE, BLOCK_SIZE),
                cache_dtype,
                &device,
            )?;
            reshape_and_cache(
                &keys.to_dtype(kv_dtype)?,
                &values.to_dtype(kv_dtype)?,
                k_scale,
                v_scale,
                &key_cache,
                &value_cache,
                &slots,
            )?;
            let (k, v) = gather_kv_cache(
                &key_cache,
                &value_cache,
                k_scale,
                v_scale,
                &table,
                &lens,
                TOKENS,
                kv_dtype,
            )?;
            for (got, want) in [(k, &keys), (v, &values)] {
                assert_eq!(
                    got.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
                    want.flatten_all()?.to_vec1::<f32>()?,
                    "{cache_dtype:?} as {kv_dtype:?}"
                );
            }
        }
        Ok(())
    }
}
