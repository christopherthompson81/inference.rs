//! MLA forward pass functions for decode and cache operations.

use crate::attention::FlashParams;
use crate::paged_attention::PagedAttentionInputMetadata;
#[cfg(any(all(feature = "cuda", target_family = "unix"), test))]
use inference_tensor::D;
use inference_tensor::{Device, Result, Tensor};

use crate::attention::{AttentionMask, SdpaParams};

use super::{MlaKvBProjection, MlaWeights};

#[cfg(any(all(feature = "cuda", target_family = "unix"), test))]
fn supports_cached_mla_weights(kv_b_proj: &MlaKvBProjection) -> bool {
    !kv_b_proj.is_dynamic_lora_active()
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
use inference_tensor::DType;

#[cfg(all(feature = "cuda", target_family = "unix"))]
use crate::layers::Sdpa;

#[cfg(all(feature = "cuda", target_family = "unix"))]
use crate::ops::SplitOp;

/// Environment variable to disable MLA optimization.
#[cfg(all(feature = "cuda", target_family = "unix"))]
const INFERENCE_RS_NO_MLA: &str = "INFERENCE_RS_NO_MLA";

#[cfg(any(all(feature = "cuda", target_family = "unix"), test))]
fn pad_mla_value_for_flash(value: &Tensor, target_head_dim: usize) -> Result<(Tensor, usize)> {
    let value_head_dim = value.dim(D::Minus1)?;
    if value_head_dim > target_head_dim {
        inference_tensor::bail!(
            "MLA value head dim {value_head_dim} exceeds attention head dim {target_head_dim}"
        );
    }
    let value = if value_head_dim < target_head_dim {
        value.pad_with_zeros(D::Minus1, 0, target_head_dim - value_head_dim)?
    } else {
        value.clone()
    };
    Ok((value, value_head_dim))
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
fn mla_direct_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attention_mask: &AttentionMask,
    flash_params: &FlashParams,
    sdpa_params: &SdpaParams,
) -> Result<Tensor> {
    let (v, value_head_dim) = pad_mla_value_for_flash(v, q.dim(D::Minus1)?)?;
    Sdpa.run_attention(q, k, &v, attention_mask, Some(flash_params), sdpa_params)?
        .narrow(D::Minus1, 0, value_head_dim)
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
fn project_split_mla_value(output: Tensor, kv_b_proj: &MlaKvBProjection) -> Result<Tensor> {
    if kv_b_proj.is_split() {
        kv_b_proj.project_value(&output)
    } else {
        Ok(output)
    }
}

/// Check if MLA is disabled via environment variable.
#[cfg(all(feature = "cuda", target_family = "unix"))]
fn is_mla_disabled() -> bool {
    std::env::var(INFERENCE_RS_NO_MLA).is_ok_and(|x| x == "1")
}

/// Check if MLA decode should be used for single-token generation.
///
/// MLA decode is used when:
/// - `INFERENCE_RS_NO_MLA` is not set to "1"
/// - No attention mask (single-token decode)
/// - Sequence length is 1
/// - Paged attention is enabled
/// - Running on CUDA
/// - Paged KV indptr metadata is available
/// - The KV projection does not have dynamic LoRA weights active
#[cfg(all(feature = "cuda", target_family = "unix"))]
pub fn should_use_mla_decode(
    attention_mask: &AttentionMask,
    seq_len: usize,
    paged_attn_enabled: bool,
    device: &Device,
    metadata: &Option<((Tensor, Tensor), &PagedAttentionInputMetadata)>,
    kv_b_proj: &MlaKvBProjection,
) -> bool {
    uses_mla_paged_cache(paged_attn_enabled, matches!(device, Device::Cuda(_)))
        && matches!(attention_mask, AttentionMask::None)
        && seq_len == 1
        && supports_cached_mla_weights(kv_b_proj)
        && metadata
            .as_ref()
            .and_then(|(_, meta)| meta.flashinfer.as_ref())
            .is_some()
}

#[cfg(not(all(feature = "cuda", target_family = "unix")))]
pub fn should_use_mla_decode(
    _attention_mask: &AttentionMask,
    _seq_len: usize,
    _paged_attn_enabled: bool,
    _device: &Device,
    _metadata: &Option<((Tensor, Tensor), &PagedAttentionInputMetadata)>,
    _kv_b_proj: &MlaKvBProjection,
) -> bool {
    false
}

/// Check if MLA cache forward should be used for prefill with prefix caching.
///
/// MLA cache is used when:
/// - `INFERENCE_RS_NO_MLA` is not set to "1"
/// - Paged attention is enabled
/// - Running on CUDA
/// - The KV projection has no active dynamic LoRA weights
#[cfg(all(feature = "cuda", target_family = "unix"))]
pub fn should_use_mla_cache(
    paged_attn_enabled: bool,
    device: &Device,
    kv_b_proj: &MlaKvBProjection,
) -> bool {
    uses_mla_paged_cache(paged_attn_enabled, matches!(device, Device::Cuda(_)))
        && supports_cached_mla_weights(kv_b_proj)
}

/// Whether paged MLA layers keep the compact latent cache rather than per-head K/V; KV planning reads it too.
#[cfg(all(feature = "cuda", target_family = "unix"))]
pub fn uses_mla_paged_cache(paged_attn_enabled: bool, on_cuda_device: bool) -> bool {
    !is_mla_disabled() && paged_attn_enabled && on_cuda_device
}

#[cfg(not(all(feature = "cuda", target_family = "unix")))]
pub fn uses_mla_paged_cache(_paged_attn_enabled: bool, _on_cuda_device: bool) -> bool {
    false
}

#[cfg(not(all(feature = "cuda", target_family = "unix")))]
pub fn should_use_mla_cache(
    _paged_attn_enabled: bool,
    _device: &Device,
    _kv_b_proj: &MlaKvBProjection,
) -> bool {
    false
}

/// MLA decode forward pass for single-token generation.
///
/// Uses FlashInfer MLA kernels for efficient decode with latent attention.
///
/// # Arguments
/// * `q_nope` - Non-positional query tensor [bs, num_heads, seq_len, qk_nope_head_dim]
/// * `q_pe` - Positional query tensor [bs, num_heads, seq_len, qk_rope_head_dim]
/// * `ckv` - Compressed KV tensor [bs, seq_len, kv_lora_rank]
/// * `k_pe` - Positional key tensor [bs, 1, seq_len, qk_rope_head_dim]
/// * `metadata` - PagedAttention cache and metadata
/// * `mla_weights` - Cached MLA weight matrices
/// * `kv_b_proj` - KV B projection layer for weight computation
/// * `sdpa_params` - SDPA parameters including softmax scale
/// * `num_attention_heads` - Number of attention heads
/// * `kv_lora_rank` - KV latent dimension
/// * `qk_rope_head_dim` - Rope head dimension
/// * `qk_nope_head_dim` - Non-positional head dimension
/// * `v_head_dim` - Value head dimension
/// * `bs` - Batch size
/// * `seq_len` - Sequence length (should be 1)
#[cfg(all(feature = "cuda", target_family = "unix"))]
#[allow(clippy::too_many_arguments)]
pub fn mla_decode_forward(
    q_nope: &Tensor,
    q_pe: &Tensor,
    ckv: &Tensor,
    k_pe: &Tensor,
    metadata: &Option<((Tensor, Tensor), &PagedAttentionInputMetadata)>,
    mla_weights: &MlaWeights,
    kv_b_proj: &MlaKvBProjection,
    sdpa_params: &SdpaParams,
    num_attention_heads: usize,
    kv_lora_rank: usize,
    qk_rope_head_dim: usize,
    qk_nope_head_dim: usize,
    v_head_dim: usize,
    bs: usize,
    seq_len: usize,
) -> Result<Tensor> {
    let ((key_cache, value_cache), input_metadata) = metadata
        .as_ref()
        .ok_or_else(|| inference_tensor::Error::msg("paged attention metadata missing"))?;
    let device_location = q_nope.device().location();
    let slot_mapping = input_metadata
        .slot_mappings
        .get(&device_location)
        .ok_or_else(|| inference_tensor::Error::msg("slot mapping missing"))?;
    let slot_mapping = if slot_mapping.dims().len() > 1 {
        slot_mapping.flatten(0, slot_mapping.dims().len())?
    } else {
        slot_mapping.clone()
    };
    let flashinfer = input_metadata
        .flashinfer
        .as_ref()
        .ok_or_else(|| inference_tensor::Error::msg("FlashInfer metadata missing"))?;
    let view = flashinfer.decode_view(sdpa_params.sliding_window);
    let paged_kv_indptr = view
        .paged_kv
        .indptr
        .get(&device_location)
        .ok_or_else(|| inference_tensor::Error::msg("paged_kv_indptr missing"))?;
    let paged_kv_indices = view
        .paged_kv
        .indices
        .get(&device_location)
        .ok_or_else(|| inference_tensor::Error::msg("paged_kv_indices missing"))?;
    let paged_kv_last_page_len = view
        .paged_kv
        .last_page_len
        .get(&device_location)
        .ok_or_else(|| inference_tensor::Error::msg("paged_kv_last_page_len missing"))?;
    let paged_kv_request_indices = view
        .tile_plan
        .request_indices
        .get(&device_location)
        .ok_or_else(|| inference_tensor::Error::msg("paged_kv_request_indices missing"))?;
    let paged_kv_tile_indices = view
        .tile_plan
        .kv_tile_indices
        .get(&device_location)
        .ok_or_else(|| inference_tensor::Error::msg("paged_kv_tile_indices missing"))?;
    let paged_kv_o_indptr = view
        .tile_plan
        .o_indptr
        .get(&device_location)
        .ok_or_else(|| inference_tensor::Error::msg("paged_kv_o_indptr missing"))?;
    let paged_kv_chunk_size = view
        .tile_plan
        .kv_chunk_size
        .get(&device_location)
        .ok_or_else(|| inference_tensor::Error::msg("paged_kv_chunk_size missing"))?;

    let ckv_flat = ckv.contiguous()?.reshape((bs * seq_len, kv_lora_rank))?;
    let k_pe_flat = k_pe
        .squeeze(1)?
        .contiguous()?
        .reshape((bs * seq_len, qk_rope_head_dim))?;

    inference_paged_attn::concat_and_cache_mla(
        &ckv_flat,
        &k_pe_flat,
        key_cache,
        value_cache,
        &slot_mapping,
    )?;

    let q_nope = q_nope.squeeze(2)?.contiguous()?;
    let q_pe = q_pe.squeeze(2)?.contiguous()?;
    let (ql_nope, w_uv_t) = match kv_b_proj.fused_projection() {
        Some(fused) => {
            let (w_uk, w_uv_t) = mla_weights.get_or_compute(
                fused,
                q_nope.device(),
                num_attention_heads,
                kv_lora_rank,
                qk_nope_head_dim,
                v_head_dim,
            )?;
            let ql_nope = q_nope
                .unsqueeze(D::Minus2)?
                .broadcast_matmul(&w_uk.unsqueeze(0)?)?
                .squeeze(D::Minus2)?
                .contiguous()?;
            (ql_nope, Some(w_uv_t))
        }
        None => (
            kv_b_proj
                .project_query(&q_nope.unsqueeze(D::Minus2)?)?
                .squeeze(D::Minus2)?
                .contiguous()?,
            None,
        ),
    };

    let attn_latent = inference_paged_attn::flashinfer_mla_decode(
        &ql_nope,
        &q_pe,
        key_cache,
        value_cache,
        paged_kv_indptr,
        paged_kv_indices,
        paged_kv_last_page_len,
        paged_kv_request_indices,
        paged_kv_tile_indices,
        paged_kv_o_indptr,
        paged_kv_chunk_size,
        sdpa_params.softmax_scale,
    )?;

    match w_uv_t {
        Some(w_uv_t) => attn_latent
            .unsqueeze(D::Minus2)?
            .broadcast_matmul(&w_uv_t.unsqueeze(0)?)?
            .squeeze(D::Minus2),
        None => kv_b_proj
            .project_value(&attn_latent.unsqueeze(D::Minus2)?)?
            .squeeze(D::Minus2),
    }
}

#[cfg(not(all(feature = "cuda", target_family = "unix")))]
#[allow(clippy::too_many_arguments)]
pub fn mla_decode_forward(
    _q_nope: &Tensor,
    _q_pe: &Tensor,
    _ckv: &Tensor,
    _k_pe: &Tensor,
    _metadata: &Option<((Tensor, Tensor), &PagedAttentionInputMetadata)>,
    _mla_weights: &MlaWeights,
    _kv_b_proj: &MlaKvBProjection,
    _sdpa_params: &SdpaParams,
    _num_attention_heads: usize,
    _kv_lora_rank: usize,
    _qk_rope_head_dim: usize,
    _qk_nope_head_dim: usize,
    _v_head_dim: usize,
    _bs: usize,
    _seq_len: usize,
) -> Result<Tensor> {
    inference_tensor::bail!("MLA decode requires CUDA support")
}

/// MLA cache forward pass for prefill with prefix caching support.
///
/// Handles both fresh prefill and prefix-cached scenarios.
///
/// # Arguments
/// * `q` - Query tensor [bs, num_heads, seq_len, head_dim]
/// * `k` - Key tensor [bs, num_heads, seq_len, head_dim]
/// * `v` - Value tensor [bs, num_heads, seq_len, v_head_dim]
/// * `ckv` - Compressed KV tensor [bs, seq_len, kv_lora_rank]
/// * `k_pe` - Positional key tensor [bs, 1, seq_len, qk_rope_head_dim]
/// * `attention_mask` - Optional attention mask
/// * `seqlen_offsets` - Prefix lengths for each sequence
/// * `metadata` - PagedAttention cache and metadata
/// * `flash_params` - Flash attention parameters
/// * `kv_b_proj` - KV B projection layer
/// * `sdpa_params` - SDPA parameters
/// * `num_attention_heads` - Number of attention heads
/// * `kv_lora_rank` - KV latent dimension
/// * `qk_rope_head_dim` - Rope head dimension
/// * `qk_nope_head_dim` - Non-positional head dimension
/// * `v_head_dim` - Value head dimension
/// * `bs` - Batch size
/// * `seq_len` - Sequence length
#[cfg(all(feature = "cuda", target_family = "unix"))]
#[allow(clippy::too_many_arguments)]
pub fn mla_cache_forward(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    ckv: &Tensor,
    k_pe: &Tensor,
    attention_mask: &AttentionMask,
    seqlen_offsets: &[usize],
    metadata: &Option<((Tensor, Tensor), &PagedAttentionInputMetadata)>,
    flash_params: &FlashParams,
    kv_b_proj: &MlaKvBProjection,
    sdpa_params: &SdpaParams,
    num_attention_heads: usize,
    kv_lora_rank: usize,
    qk_rope_head_dim: usize,
    qk_nope_head_dim: usize,
    v_head_dim: usize,
    bs: usize,
    seq_len: usize,
) -> Result<Tensor> {
    if !supports_cached_mla_weights(kv_b_proj) {
        inference_tensor::bail!(
            "MLA cache cannot be used with an active dynamic LoRA KV projection"
        );
    }
    let mut key_cache = None;
    let mut value_cache = None;
    let mut input_metadata = None;
    if let Some(((key_cache_tensor, value_cache_tensor), meta)) = metadata.as_ref() {
        key_cache = Some(key_cache_tensor);
        value_cache = Some(value_cache_tensor);
        input_metadata = Some(*meta);

        let device_location = q.device().location();
        let slot_mapping = meta
            .slot_mappings
            .get(&device_location)
            .ok_or_else(|| inference_tensor::Error::msg("slot mapping missing"))?;
        let slot_mapping = if slot_mapping.dims().len() > 1 {
            slot_mapping.flatten(0, slot_mapping.dims().len())?
        } else {
            slot_mapping.clone()
        };
        let ckv_flat = ckv.contiguous()?.reshape((bs * seq_len, kv_lora_rank))?;
        let k_pe_flat = k_pe
            .squeeze(1)?
            .contiguous()?
            .reshape((bs * seq_len, qk_rope_head_dim))?;
        inference_paged_attn::concat_and_cache_mla(
            &ckv_flat,
            &k_pe_flat,
            key_cache_tensor,
            value_cache_tensor,
            &slot_mapping,
        )?;
    }

    let prefix_lens = seqlen_offsets;
    let needs_prefix = prefix_lens.iter().any(|&len| len > 0);
    // a cached prefix attends as the one latent head, every head's q absorbed into it (split k_b/v_b absorb it before)
    let absorbed = needs_prefix && latent_flash_supported(q, kv_lora_rank, qk_rope_head_dim)?;
    if !needs_prefix && !matches!(attention_mask, AttentionMask::None) {
        project_split_mla_value(
            mla_direct_attention(q, k, v, attention_mask, flash_params, sdpa_params)?,
            kv_b_proj,
        )
    } else {
        let ((key_cache, value_cache), input_metadata) =
            match (key_cache, value_cache, input_metadata) {
                (Some(k), Some(v), Some(m)) => ((k, v), m),
                _ => {
                    return project_split_mla_value(
                        mla_direct_attention(q, k, v, attention_mask, flash_params, sdpa_params)?,
                        kv_b_proj,
                    );
                }
            };

        let device_location = q.device().location();
        let slot_mapping = input_metadata
            .slot_mappings
            .get(&device_location)
            .ok_or_else(|| inference_tensor::Error::msg("slot mapping missing"))?;
        let slot_mapping_cpu = slot_mapping.to_device(&Device::Cpu)?;
        let slot_mapping_cpu = if slot_mapping_cpu.dims().len() == 2 {
            slot_mapping_cpu
        } else {
            slot_mapping_cpu.reshape((bs, seq_len))?
        };
        let slot_mapping_vec = slot_mapping_cpu.to_vec2::<i64>()?;
        let cur_lens: Vec<usize> = slot_mapping_vec
            .iter()
            .map(|row| {
                row.iter()
                    .filter(|&&v| v != crate::paged_attention::_PAD_SLOT_ID)
                    .count()
            })
            .collect();

        // `block_tables` are the windowed layers' where the model has some
        let block_tables = input_metadata
            .full_block_tables
            .as_ref()
            .or(input_metadata.block_tables.as_ref())
            .and_then(|m| m.get(&device_location))
            .ok_or_else(|| inference_tensor::Error::msg("block tables missing"))?;
        let block_tables_cpu = block_tables.to_device(&Device::Cpu)?;
        let (block_rows, block_stride) = block_tables_cpu.dims2()?;
        let block_tables_vec = block_tables_cpu.to_vec2::<u32>()?;
        let expected_rows: usize = cur_lens.iter().sum();
        let mut block_tables_seq: Vec<i32> = Vec::with_capacity(bs * block_stride);
        if block_rows == bs {
            for row in block_tables_vec.iter().take(bs) {
                block_tables_seq.extend(row.iter().map(|&v| v as i32));
            }
        } else if block_rows == expected_rows {
            let mut offset = 0usize;
            for len in cur_lens.iter() {
                if offset < block_tables_vec.len() {
                    block_tables_seq.extend(block_tables_vec[offset].iter().map(|&v| v as i32));
                } else {
                    block_tables_seq.extend(std::iter::repeat_n(0, block_stride));
                }
                offset = offset.saturating_add(*len);
            }
        } else {
            inference_tensor::bail!(
                "unexpected block_tables rows: got {block_rows}, expected {bs} or {expected_rows}"
            );
        }

        let block_tables_seq =
            Tensor::from_vec(block_tables_seq, (bs, block_stride), &Device::Cpu)?
                .to_device(q.device())?;

        let total_prefix_tokens: usize = prefix_lens.iter().sum();
        let mut latent_prefix = None;
        let mut k_prefix = None;
        let mut v_prefix = None;
        let mut prefix_offsets = Vec::with_capacity(bs + 1);
        prefix_offsets.push(0usize);
        for len in prefix_lens {
            let next = *prefix_offsets.last().unwrap() + *len;
            prefix_offsets.push(next);
        }

        if total_prefix_tokens > 0 {
            let mut cu_seq_lens = Vec::with_capacity(bs + 1);
            cu_seq_lens.push(0i32);
            let mut token_to_seq = Vec::with_capacity(total_prefix_tokens);
            #[allow(clippy::cast_possible_truncation)]
            for (seq_idx, len) in prefix_lens.iter().enumerate() {
                let next = *cu_seq_lens.last().unwrap() + *len as i32;
                cu_seq_lens.push(next);
                token_to_seq.extend(std::iter::repeat_n(seq_idx as i32, *len));
            }

            let cu_seq_lens =
                Tensor::from_vec(cu_seq_lens, (bs + 1,), &Device::Cpu)?.to_device(q.device())?;
            let token_to_seq =
                Tensor::from_vec(token_to_seq, (total_prefix_tokens,), &Device::Cpu)?
                    .to_device(q.device())?;

            let (ckv_prefix, kpe_prefix) = inference_paged_attn::gather_mla_cache(
                key_cache,
                value_cache,
                &block_tables_seq,
                &cu_seq_lens,
                &token_to_seq,
            )?;
            if absorbed {
                // one latent head; per-head copies of the prefix grow with the context
                latent_prefix = Some(Tensor::cat(&[&ckv_prefix, &kpe_prefix], D::Minus1)?);
            } else {
                let (k_nope_prefix, v_prefix_full) = if let Some(fused) =
                    kv_b_proj.fused_projection()
                {
                    let kv_prefix = fused.forward(&ckv_prefix)?.reshape((
                        total_prefix_tokens,
                        num_attention_heads,
                        qk_nope_head_dim + v_head_dim,
                    ))?;
                    let kv_prefix = kv_prefix.split(&[qk_nope_head_dim, v_head_dim], D::Minus1)?;
                    (kv_prefix[0].clone(), kv_prefix[1].clone())
                } else {
                    let latent = ckv_prefix.unsqueeze(1)?.expand((
                        total_prefix_tokens,
                        num_attention_heads,
                        kv_lora_rank,
                    ))?;
                    (latent.clone(), latent)
                };
                let kpe_prefix = kpe_prefix.unsqueeze(1)?.expand((
                    total_prefix_tokens,
                    num_attention_heads,
                    qk_rope_head_dim,
                ))?;
                k_prefix = Some(Tensor::cat(&[&k_nope_prefix, &kpe_prefix], D::Minus1)?);
                v_prefix = Some(v_prefix_full);
            }
        }

        let mut outputs = Vec::with_capacity(bs);
        for (seq_idx, cur_len) in cur_lens.iter().enumerate() {
            let cur_len = (*cur_len).min(seq_len);
            if cur_len == 0 {
                let output = Tensor::zeros(
                    (1, num_attention_heads, seq_len, v_head_dim),
                    q.dtype(),
                    q.device(),
                )?;
                outputs.push(
                    project_split_mla_value(output, kv_b_proj)?
                        .squeeze(0)?
                        .transpose(0, 1)?,
                );
                continue;
            }
            let mut q_i = q.narrow(0, seq_idx, 1)?;
            let mut k_i = k.narrow(0, seq_idx, 1)?;
            let mut v_i = v.narrow(0, seq_idx, 1)?;
            if cur_len < seq_len {
                q_i = q_i.narrow(D::Minus2, 0, cur_len)?;
                k_i = k_i.narrow(D::Minus2, 0, cur_len)?;
                v_i = v_i.narrow(D::Minus2, 0, cur_len)?;
            }

            let prefix_len = prefix_lens[seq_idx];
            if absorbed {
                let latent_prefix_i = latent_prefix
                    .as_ref()
                    .filter(|_| prefix_len > 0)
                    .map(|t| t.narrow(0, prefix_offsets[seq_idx], prefix_len))
                    .transpose()?;
                let cur = Tensor::cat(
                    &[
                        &ckv.narrow(0, seq_idx, 1)?
                            .squeeze(0)?
                            .narrow(0, 0, cur_len)?,
                        &k_pe
                            .narrow(0, seq_idx, 1)?
                            .reshape((seq_len, qk_rope_head_dim))?
                            .narrow(0, 0, cur_len)?,
                    ],
                    D::Minus1,
                )?;
                let latent = match latent_prefix_i {
                    Some(prefix) => Tensor::cat(&[&prefix, &cur], 0)?,
                    None => cur,
                };
                let q_latent = if kv_b_proj.is_split() {
                    q_i
                } else {
                    Tensor::cat(
                        &[
                            &kv_b_proj.absorb_query(&q_i.narrow(
                                D::Minus1,
                                0,
                                qk_nope_head_dim,
                            )?)?,
                            &q_i.narrow(D::Minus1, qk_nope_head_dim, qk_rope_head_dim)?,
                        ],
                        D::Minus1,
                    )?
                };
                let out = latent_flash_attention(
                    &q_latent,
                    &latent,
                    kv_lora_rank,
                    sdpa_params.softmax_scale,
                )?;
                let mut out = kv_b_proj
                    .latent_value(&out, qk_nope_head_dim)?
                    .squeeze(0)?
                    .transpose(0, 1)?;
                if cur_len < seq_len {
                    out = out.pad_with_zeros(D::Minus(3), 0, seq_len - cur_len)?;
                }
                outputs.push(out);
                continue;
            }
            let k_full = if let Some(k_prefix_full) = &k_prefix {
                let start = prefix_offsets[seq_idx];
                let k_prefix_i = if prefix_len > 0 {
                    Some(k_prefix_full.narrow(0, start, prefix_len)?)
                } else {
                    None
                };
                let k_i = k_i.squeeze(0)?.contiguous()?;
                if let Some(k_prefix_i) = k_prefix_i {
                    let k_prefix_i = k_prefix_i.transpose(0, 1)?.contiguous()?;
                    Tensor::cat(&[&k_prefix_i, &k_i], 1)?
                } else {
                    k_i
                }
            } else {
                k_i.squeeze(0)?.contiguous()?
            };

            let v_full = if let Some(v_prefix_full) = &v_prefix {
                let start = prefix_offsets[seq_idx];
                let v_prefix_i = if prefix_len > 0 {
                    Some(v_prefix_full.narrow(0, start, prefix_len)?)
                } else {
                    None
                };
                let v_i = v_i.squeeze(0)?.contiguous()?;
                if let Some(v_prefix_i) = v_prefix_i {
                    let v_prefix_i = v_prefix_i.transpose(0, 1)?.contiguous()?;
                    Tensor::cat(&[&v_prefix_i, &v_i], 1)?
                } else {
                    v_i
                }
            } else {
                v_i.squeeze(0)?.contiguous()?
            };

            let mask = if cur_len > 1 {
                let offset = cur_len + prefix_len;
                let mask: Vec<_> = (0..cur_len)
                    .flat_map(|i| (0..offset).map(move |j| u8::from(j + cur_len > i + offset)))
                    .collect();
                let mask = Tensor::from_slice(&mask, (cur_len, offset), q.device())?
                    .to_dtype(DType::U8)?;
                let zero = Tensor::new(0.0f32, q.device())?;
                let mask = crate::layers::masker::masked_fill(
                    &zero.to_dtype(q.dtype())?.broadcast_as(mask.shape())?,
                    &mask,
                    f32::NEG_INFINITY,
                )?;
                Some(mask)
            } else {
                None
            };

            let attn_out_i = Sdpa.run_attention_noflash(
                &q_i,
                &k_full.unsqueeze(0)?,
                &v_full.unsqueeze(0)?,
                mask.as_ref(),
                sdpa_params,
                flash_params.causal,
            )?;
            let attn_out_i = project_split_mla_value(attn_out_i, kv_b_proj)?;
            let mut attn_out_i = attn_out_i.squeeze(0)?.transpose(0, 1)?;
            if cur_len < seq_len {
                attn_out_i = attn_out_i.pad_with_zeros(D::Minus(3), 0, seq_len - cur_len)?;
            }
            outputs.push(attn_out_i);
        }
        Tensor::cat(&outputs, 0)
    }
}

// fattn's GQA path, the one that runs MLA's head dim, takes K/V lengths in multiples of this (FATTN_KQ_STRIDE)
#[cfg(all(feature = "cuda", target_family = "unix"))]
const LATENT_KV_STRIDE: usize = 256;

// whether flash attention runs every head of `q` against one latent head (MLA's 512 + 64)
#[cfg(all(feature = "cuda", target_family = "unix"))]
fn latent_flash_supported(q: &Tensor, kv_lora_rank: usize, rope: usize) -> Result<bool> {
    let (_, heads, _, _) = q.dims4()?;
    let width = kv_lora_rank + rope;
    let probe_q = Tensor::zeros((1, 1, heads, width), q.dtype(), q.device())?;
    let probe_k = Tensor::zeros((1, LATENT_KV_STRIDE, 1, width), q.dtype(), q.device())?;
    let probe_v = probe_k.narrow(D::Minus1, 0, kv_lora_rank)?;
    inference_fattn::supported(
        &probe_q,
        &probe_k,
        &probe_v,
        &inference_fattn::FattnOptions {
            scale: 1.0,
            mask: Some(inference_fattn::causal_mask(
                1,
                LATENT_KV_STRIDE,
                q.device(),
            )?),
            ..Default::default()
        },
    )
}

// `q (1, heads, seq, latent + rope)` against `latent (ctx, latent + rope)` as one head whose values are its first
// `kv_lora_rank` columns, causal from the end through a mask (fattn runs MLA's width only with its GQA path, which
// reads one), the keys padded to LATENT_KV_STRIDE behind `-inf` columns; `(1, heads, seq, kv_lora_rank)`
#[cfg(all(feature = "cuda", target_family = "unix"))]
fn latent_flash_attention(
    q: &Tensor,
    latent: &Tensor,
    kv_lora_rank: usize,
    scale: f32,
) -> Result<Tensor> {
    let (ctx, width) = latent.dims2()?;
    let q = q.transpose(1, 2)?.contiguous()?;
    let seq = q.dim(1)?;
    let padded = ctx.div_ceil(LATENT_KV_STRIDE) * LATENT_KV_STRIDE;
    let k = latent
        .to_dtype(q.dtype())?
        .pad_with_zeros(0, 0, padded - ctx)?
        .contiguous()?
        .reshape((1, padded, 1, width))?;
    let v = k.narrow(D::Minus1, 0, kv_lora_rank)?;
    let mask = inference_fattn::causal_mask(seq, ctx, q.device())?;
    let mask = if padded > ctx {
        let hidden = Tensor::full(f32::NEG_INFINITY, (1, seq, padded - ctx), q.device())?
            .to_dtype(mask.dtype())?;
        Tensor::cat(&[&mask, &hidden], 2)?.contiguous()?
    } else {
        mask
    };
    let opts = inference_fattn::FattnOptions {
        scale,
        mask: Some(mask),
        ..Default::default()
    };
    inference_fattn::flash_attn(&q, &k, &v, &opts)?.transpose(1, 2)
}

#[cfg(not(all(feature = "cuda", target_family = "unix")))]
#[allow(clippy::too_many_arguments)]
pub fn mla_cache_forward(
    _q: &Tensor,
    _k: &Tensor,
    _v: &Tensor,
    _ckv: &Tensor,
    _k_pe: &Tensor,
    _attention_mask: &AttentionMask,
    _seqlen_offsets: &[usize],
    _metadata: &Option<((Tensor, Tensor), &PagedAttentionInputMetadata)>,
    _flash_params: &FlashParams,
    _kv_b_proj: &MlaKvBProjection,
    _sdpa_params: &SdpaParams,
    _num_attention_heads: usize,
    _kv_lora_rank: usize,
    _qk_rope_head_dim: usize,
    _qk_nope_head_dim: usize,
    _v_head_dim: usize,
    _bs: usize,
    _seq_len: usize,
) -> Result<Tensor> {
    inference_tensor::bail!("MLA cache requires CUDA support")
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, sync::Arc};

    use inference_quant::{
        LoraExecution, LoraLayerRegistry, LoraLinearSpec, LoraWeights, QuantMethod,
        QuantMethodConfig, ShardedSafeTensors, UnquantLinear, maybe_wrap_dynamic_lora,
        with_lora_execution,
    };
    use inference_tensor::nn::Linear;
    use inference_tensor::{D, DType, Device, Tensor};

    use super::{pad_mla_value_for_flash, supports_cached_mla_weights};
    use crate::mla::MlaKvBProjection;

    #[test]
    fn flash_attention_value_padding_preserves_the_output_width() -> inference_tensor::Result<()> {
        let value = Tensor::ones((1, 2, 3, 4), DType::F32, &Device::Cpu)?;
        let (padded, output_head_dim) = pad_mla_value_for_flash(&value, 6)?;

        assert_eq!(padded.dims(), &[1, 2, 3, 6]);
        assert_eq!(output_head_dim, 4);
        assert_eq!(
            padded
                .narrow(D::Minus1, 0, output_head_dim)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            value.flatten_all()?.to_vec1::<f32>()?
        );
        assert!(pad_mla_value_for_flash(&value, 2).is_err());
        Ok(())
    }

    #[test]
    fn cached_mla_weights_are_disabled_for_a_mixed_dynamic_lora_batch()
    -> inference_tensor::Result<()> {
        let registry = Arc::new(LoraLayerRegistry::new());
        let vb =
            ShardedSafeTensors::wrap(HashMap::<String, Tensor>::new(), DType::F32, Device::Cpu)
                .with_lora_registry(registry.clone())
                .pp("kv_b_proj");
        let base: Arc<dyn QuantMethod> =
            Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
                Linear::new(Tensor::new(&[[1f32, 0.], [0., 1.]], &Device::Cpu)?, None),
            ))?);
        let projection = maybe_wrap_dynamic_lora(&vb, base, LoraLinearSpec::replicated(2, 2))?;
        registry.finalize()?;
        let site = registry
            .sites()
            .into_iter()
            .next()
            .expect("registered KV projection");

        let projection = MlaKvBProjection::fused(projection);
        assert!(supports_cached_mla_weights(&projection));
        let inactive_execution = LoraExecution::new(registry.runtime_id(), vec![Some(0), None]);
        let supported = with_lora_execution(Some(Arc::new(inactive_execution)), || {
            supports_cached_mla_weights(&projection)
        });
        assert!(supported);

        let mut execution = LoraExecution::new(registry.runtime_id(), vec![Some(0), None]);
        execution.insert(
            &site,
            0,
            LoraWeights::new(
                Tensor::new(&[[1f32, 0.]], &Device::Cpu)?,
                Tensor::new(&[[1f32], [0.]], &Device::Cpu)?,
                1.0,
            )?,
        )?;
        let supported = with_lora_execution(Some(Arc::new(execution)), || {
            supports_cached_mla_weights(&projection)
        });
        assert!(!supported);
        Ok(())
    }
}
