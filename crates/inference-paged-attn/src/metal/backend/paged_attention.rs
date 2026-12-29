use inference_tensor::{DType, MetalStorage, Result, Storage, Tensor};

use crate::kv_quant::{QuantGeom, is_quant_cache};
use crate::metal::{
    backend::{buffered, check_index, float_type, quant_cache, validate_kv_cache_scales},
    kernels::{
        self, PagedAttentionDType,
        attention::{self, Attention, AttentionArgs, RowFormat},
        utils::RowShape,
    },
};

// `softcapping` of exactly this value means no capping
const NO_SOFTCAP: f32 = 1.0;
// what the kernel reads of a key at a time: the `x` of the cache's layout, in bytes
const KEY_VECTOR_BYTES: usize = 16;
const BLOCK_SIZES: [usize; 3] = [8, 16, 32];

struct CacheRows {
    kv_heads: usize,
    shape: RowShape,
    k_format: RowFormat,
    v_format: RowFormat,
}

impl CacheRows {
    fn of(key_cache: &Tensor, value_cache: &Tensor, q: &Tensor) -> Result<Self> {
        let head_size = q.dim(2)?;
        if !key_cache.is_contiguous() || !value_cache.is_contiguous() {
            inference_tensor::bail!("paged_attention: the caches must be contiguous");
        }
        if is_quant_cache(key_cache.dtype()) {
            if head_size > attention::MAX_HEAD_SIZE {
                inference_tensor::bail!(
                    "paged_attention: heads of {head_size} are over the kernel's {}",
                    attention::MAX_HEAD_SIZE
                );
            }
            let geom = QuantGeom::of(key_cache, value_cache, head_size)?;
            return Ok(Self {
                kv_heads: geom.kv_heads,
                shape: RowShape::new(head_size, geom.block_size)?,
                k_format: RowFormat(u16::try_from(geom.k_bits)?),
                v_format: RowFormat(u16::try_from(geom.v_bits)?),
            });
        }
        let format = match key_cache.dtype() {
            DType::F16 => RowFormat::F16,
            DType::BF16 => RowFormat::BF16,
            DType::F32 => RowFormat::F32,
            DType::F8E4M3 => RowFormat::E4M3,
            other => inference_tensor::bail!("dtype {other:?} is not supported"),
        };
        let dtypes = [q.dtype(), DType::F8E4M3];
        if !dtypes.contains(&key_cache.dtype()) || value_cache.dtype() != key_cache.dtype() {
            inference_tensor::bail!(
                "paged_attention: {:?} queries over {:?} keys and {:?} values",
                q.dtype(),
                key_cache.dtype(),
                value_cache.dtype()
            );
        }
        if !crate::METAL_PAGED_HEAD_SIZES.contains(&head_size) {
            inference_tensor::bail!(
                "`head_size` must be one of {:?}, got {head_size}",
                crate::METAL_PAGED_HEAD_SIZES
            );
        }
        let (blocks, kv_heads, _, block_size, _) = key_cache.dims5()?;
        if !BLOCK_SIZES.contains(&block_size) {
            inference_tensor::bail!("block size must be one of {BLOCK_SIZES:?}, got {block_size}");
        }
        let x = KEY_VECTOR_BYTES / key_cache.dtype().size_in_bytes();
        let keys = (blocks, kv_heads, head_size / x, block_size, x);
        let values = (blocks, kv_heads, head_size, block_size);
        if key_cache.dims5()? != keys || value_cache.dims4()? != values {
            inference_tensor::bail!(
                "shape mismatch key_cache {:?} and value_cache {:?}, expected {keys:?} and {values:?}",
                key_cache.shape(),
                value_cache.shape()
            );
        }
        Ok(Self {
            kv_heads,
            shape: RowShape::new(head_size, block_size)?,
            k_format: format,
            v_format: format,
        })
    }
}

/// PagedAttention layer.
///
/// This implements scaled dot-product attention, `softmax(Q @ K^T . softmax_scale) @ V`.
/// Multi-query and grouped-query attention are supported by using tensors key_cache and value_cache
/// with fewer heads than q; the number of heads in q has to be divisible by the number of heads in k and v.
///
/// # Arguments
///
/// * `q` - Query tensor with shape `(num_sequences, num_heads_q, head_size)`.
/// * `key_cache` - Key cache paged tensor of shape `(num_blocks, num_heads_kv, head_size / x, block_size, x)`
///   with `x` elements taking 16 bytes, or rows of `kv_quant`.
/// * `value_cache` - Value cache paged tensor of shape `(num_blocks, num_heads_kv, head_size, block_size)`, or rows.
/// * `block_tables` - Padded table associating blocks to each sequence of shape `(num_sequences, max_context_len // block_size)`
/// * `context_lens` - Tensor associating lengths to each sequence of shape `(num_sequences)`
/// * `max_context_len` - Max of `context_len`
/// * `softmax_scale` - scaling factor
/// * `softcapping`- Softcapping value as in Gemma 2. Using 1.0 means do nothing.
/// * `alibi_slopes`- Optional alibi slopes, `(num_heads_q)`.
/// * `sliding_window` - Must be `None`: windowed layers decode through the gather path on Metal.
///
/// The resulting tensor has dimensions `(num_sequences, num_heads_q, head_size)`.
#[allow(clippy::too_many_arguments)]
pub fn paged_attention(
    q: &Tensor,
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    key_cache: &Tensor,
    value_cache: &Tensor,
    block_tables: &Tensor,
    context_lens: &Tensor,
    alibi_slopes: Option<&Tensor>,
    max_context_len: usize,
    softmax_scale: f32,
    softcapping: f32,
    sinks: Option<&Tensor>,
    sliding_window: Option<usize>,
) -> Result<Tensor> {
    if sliding_window.is_some() {
        inference_tensor::bail!("paged_attention: the Metal kernel takes no sliding window");
    }
    validate_kv_cache_scales(key_cache.dtype(), k_scale, v_scale, "paged_attention")?;
    let q = q.contiguous()?;
    let (num_seqs, heads, head_size) = q.dims3()?;
    let rows = CacheRows::of(key_cache, value_cache, &q)?;
    if heads == 0 || !heads.is_multiple_of(rows.kv_heads) {
        inference_tensor::bail!(
            "paged_attention: {heads} query heads over {} kv heads",
            rows.kv_heads
        );
    }
    check_index("paged_attention: block_tables", block_tables)?;
    check_index("paged_attention: context_lens", context_lens)?;
    let (table_rows, table_stride) = block_tables.dims2()?;
    if table_rows != num_seqs || context_lens.dims1()? != num_seqs {
        inference_tensor::bail!(
            "paged_attention: {num_seqs} queries, block tables {:?}, context lens {:?}",
            block_tables.shape(),
            context_lens.shape()
        );
    }
    let per_head = |t: Option<&Tensor>| {
        t.map(|t| t.to_dtype(DType::F32)?.flatten_all()?.contiguous())
            .transpose()
    };
    let (slopes, sinks) = (per_head(alibi_slopes)?, per_head(sinks)?);
    let partitions = max_context_len.div_ceil(attention::PARTITION).max(1);

    let device = q.device().as_metal_device()?;
    let out = device.new_buffer(q.elem_count(), q.dtype(), "paged-attention-out")?;
    let partials = if partitions > 1 {
        let parts = num_seqs * heads * partitions;
        let new = |len, name| device.new_buffer(parts * len, DType::F32, name);
        Some((
            new(head_size, "paged-attention-partials")?,
            new(2, "paged-attention-stats")?,
        ))
    } else {
        None
    };
    {
        let (q_s, k_s, v_s, table_s, lens_s) = (
            buffered!(&q),
            buffered!(key_cache),
            buffered!(value_cache),
            buffered!(block_tables),
            buffered!(context_lens),
        );
        let slopes_s = slopes.as_ref().map(|t| buffered!(t));
        let sinks_s = sinks.as_ref().map(|t| buffered!(t));
        let scales_s = k_scale
            .zip(v_scale)
            .map(|(k, v)| [buffered!(k), buffered!(v)]);
        let scales = match &scales_s {
            Some([k, v]) => Some([k.at()?, v.at()?]),
            None => None,
        };
        let encoder = device.command_encoder()?;
        encoder.set_label("paged-attention");
        attention::call_attention(
            device.device(),
            encoder.as_ref(),
            rows.shape,
            &Attention {
                q: q_s.at()?,
                key_cache: k_s.at()?,
                value_cache: v_s.at()?,
                block_tables: table_s.at()?,
                context_lens: lens_s.at()?,
                scales,
                alibi_slopes: slopes_s.as_ref().map(|s| s.at()).transpose()?,
                sinks: sinks_s.as_ref().map(|s| s.at()).transpose()?,
                partials: partials.as_ref().map(|(o, s)| [o.as_ref(), s.as_ref()]),
                out: &out,
                ty: float_type(q.dtype())?,
                k_format: rows.k_format,
                v_format: rows.v_format,
                num_seqs,
                use_softcap: softcapping != NO_SOFTCAP,
                args: AttentionArgs {
                    kv_heads: i32::try_from(rows.kv_heads)?,
                    heads: i32::try_from(heads)?,
                    table_stride: i32::try_from(table_stride)?,
                    partitions: i32::try_from(partitions)?,
                    scale: softmax_scale,
                    softcap: softcapping,
                },
            },
        )
        .map_err(inference_tensor::Error::wrap)?;
    }
    let storage = MetalStorage::new(out, device.clone(), q.elem_count(), q.dtype());
    Ok(Tensor::from((Storage::Metal(storage), q.shape().clone())))
}

/// Insert key and values at the provided slot mapping inside the key value paged cache
///
/// # Arguments
///
/// * `key` - Key tensor of shape `(num_tokens, num_heads, head_size)`.
/// * `value` - Value tensor of shape `(num_tokens, num_heads, head_size)`.
/// * `key_cache` - Key cache paged tensor of shape `(num_blocks, num_heads, head_size / x, block_size, x)`
///   with `x` being the size of an element in bytes.
/// * `value_cache` - Value cache paged tensor of shape `(num_blocks, num_heads, head_size, block_size)`.
/// * `slot_mapping` - Mapping associating a slot to each token of shape `(num_tokens)`.
pub fn reshape_and_cache(
    key: &Tensor,
    value: &Tensor,
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    key_cache: &Tensor,
    value_cache: &Tensor,
    slot_mapping: &Tensor,
) -> Result<()> {
    validate_kv_cache_scales(key_cache.dtype(), k_scale, v_scale, "reshape_and_cache")?;
    if is_quant_cache(key_cache.dtype()) {
        return quant_cache::write(key, value, key_cache, value_cache, slot_mapping);
    }
    let kv_ty = match key.dtype() {
        DType::F16 => PagedAttentionDType::F16,
        DType::BF16 => PagedAttentionDType::BF16,
        DType::F32 => PagedAttentionDType::F32,
        dtype => inference_tensor::bail!("dtype {dtype:?} is not supported"),
    };
    let cache_ty = match key_cache.dtype() {
        DType::F16 => PagedAttentionDType::F16,
        DType::BF16 => PagedAttentionDType::BF16,
        DType::F32 => PagedAttentionDType::F32,
        DType::F8E4M3 => PagedAttentionDType::F8E4M3,
        dtype => inference_tensor::bail!("dtype {dtype:?} is not supported"),
    };

    let (k, k_l) = key.storage_and_layout();
    let k = match &*k {
        Storage::Metal(k) => k,
        _ => inference_tensor::bail!("key must be a metal tensor"),
    };

    let (v, v_l) = value.storage_and_layout();
    let v = match &*v {
        Storage::Metal(v) => v,
        _ => inference_tensor::bail!("value must be a metal tensor"),
    };

    let (kc, kc_l) = key_cache.storage_and_layout();
    let kc = match &*kc {
        Storage::Metal(kc) => kc,
        _ => inference_tensor::bail!("key_cache must be a metal tensor"),
    };

    let (vc, vc_l) = value_cache.storage_and_layout();
    let vc = match &*vc {
        Storage::Metal(vc) => vc,
        _ => inference_tensor::bail!("value_cache must be a metal tensor"),
    };

    let (s, s_l) = slot_mapping.storage_and_layout();
    let s = match &*s {
        Storage::Metal(s) => s,
        _ => inference_tensor::bail!("slot_mapping must be a metal tensor"),
    };

    let k_v_scale = if let (Some(k_scale), Some(v_scale)) = (k_scale, v_scale) {
        if k_scale.elem_count() != 1 || v_scale.elem_count() != 1 {
            inference_tensor::bail!("k_scale and v_scale must be scalars");
        }
        if k_scale.dtype() != DType::F32 || v_scale.dtype() != DType::F32 {
            inference_tensor::bail!("k_scale and v_scale must be f32");
        }

        let (k_scale, _) = k_scale.storage_and_layout();
        let k_scale = match &*k_scale {
            Storage::Metal(k_scale) => k_scale,
            _ => inference_tensor::bail!("k_scale must be a metal tensor"),
        };

        let (v_scale, _) = v_scale.storage_and_layout();
        let v_scale = match &*v_scale {
            Storage::Metal(v_scale) => v_scale,
            _ => inference_tensor::bail!("v_scale must be a metal tensor"),
        };

        Some((k_scale.buffer().clone(), v_scale.buffer().clone()))
    } else {
        None
    };

    let k_rank = k_l.stride().len();
    let v_rank = v_l.stride().len();
    let kc_rank = kc_l.stride().len();
    let vc_rank = vc_l.stride().len();

    if k_rank != 3 || v_rank != 3 {
        inference_tensor::bail!(
            "paged-attention expects input tensors of rank 3 (k: {k_l:?}, v: {v_l:?})"
        )
    }

    if kc_rank != 5 {
        inference_tensor::bail!(
            "paged-attention expects `key_cache` tensor to be of rank 5 \
                (key_cache: {kc_l:?})"
        )
    }

    if vc_rank != 4 {
        inference_tensor::bail!(
            "paged-attention expects `value_cache` tensor to be of rank 4 \
                (value_cache: {vc_l:?})"
        )
    }

    let (num_tokens, num_heads, head_size) = k_l.shape().dims3()?;
    if (num_tokens, num_heads, head_size) != v_l.shape().dims3()? {
        inference_tensor::bail!("shape mismatch k {:?} and v {:?}", k_l.shape(), v_l.shape())
    }

    let (num_blocks, num_heads_kc, head_size_kc, block_size, x) = kc_l.shape().dims5()?;
    if num_heads_kc != num_heads || head_size_kc != head_size / x {
        inference_tensor::bail!(
            "shape mismatch value_cache {:?}, expected {:?}",
            vc_l.shape(),
            (num_blocks, num_heads, head_size / x, block_size, x)
        )
    }

    if (num_blocks, num_heads, head_size, block_size) != vc_l.shape().dims4()? {
        inference_tensor::bail!(
            "shape mismatch key_cache {:?} and value_cache {:?}",
            kc_l.shape(),
            vc_l.shape()
        )
    }

    if (num_tokens) != s_l.shape().dims1()? {
        inference_tensor::bail!(
            "shape mismatch slot_mapping {:?}, expected {:?}",
            s_l.shape(),
            (num_tokens)
        )
    }

    let key_stride = k_l.stride()[0] as i32;
    let value_stride = v_l.stride()[0] as i32;

    let dev = key.device().as_metal_device()?;

    let encoder = dev.command_encoder()?;
    encoder.set_label("reshape-and-cache");

    kernels::call_reshape_and_cache(
        dev.device(),
        &encoder,
        kernels::Kernels::shared(),
        kv_ty,
        cache_ty,
        k.buffer(),
        k_l.start_offset() * key.dtype().size_in_bytes(),
        v.buffer(),
        v_l.start_offset() * value.dtype().size_in_bytes(),
        kc.buffer(),
        kc_l.start_offset() * key_cache.dtype().size_in_bytes(),
        vc.buffer(),
        vc_l.start_offset() * value_cache.dtype().size_in_bytes(),
        s.buffer(),
        s_l.start_offset() * slot_mapping.dtype().size_in_bytes(),
        k_v_scale,
        num_tokens as i32,
        num_heads as i32,
        head_size as i32,
        block_size as i32,
        x as i32,
        key_stride,
        value_stride,
    )
    .map_err(inference_tensor::Error::wrap)?;

    Ok(())
}
