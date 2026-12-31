#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use crate::attention::backends::cpu;

use inference_tensor::{D, DType, Device, Result, Tensor};

/// Attention mask passed to [`Sdpa::run_attention`].
///
/// Encodes both the mask data and the *intent*, whether the attention layer
/// should use flash attention (causal handled by the kernel), eager attention
/// with an explicit mask tensor, or no masking at all.
#[derive(Clone, Debug)]
pub enum AttentionMask {
    /// No masking. Used for single-token decode or truly unmasked attention.
    None,
    /// Flash attention with `is_causal = true`. No mask tensor is needed;
    /// the flash kernel applies causal masking internally. Also signals
    /// "this is a prefill" to the paged attention layer.
    CausalFlash,
    /// An explicit mask tensor (causal, sliding window, bidirectional, etc).
    /// CPU fused attention can consume it directly; other backends route to eager as needed.
    Custom(Tensor),
}

impl AttentionMask {
    /// Extract the inner tensor as `Option<&Tensor>`.
    ///
    /// Returns `Some(&tensor)` for [`Custom`](Self::Custom), `None` otherwise.
    /// Useful for interfacing with paged-attention and MLA helpers that still
    /// accept `Option<&Tensor>`.
    pub fn as_option_tensor(&self) -> Option<&Tensor> {
        match self {
            Self::Custom(t) => Some(t),
            _ => None,
        }
    }

    /// Returns `true` when the mask carries an explicit tensor
    /// ([`Custom`](Self::Custom) variant), mirroring the old
    /// `Option<Tensor>::is_some()` semantics.
    pub fn is_custom(&self) -> bool {
        matches!(self, Self::Custom(_))
    }

    pub fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }
}

mod alibi;
mod backends;
mod dispatch;
pub mod flash_params;

pub use flash_params::{FlashKMeta, FlashParams};

pub use alibi::{Alibi, AlibiBias, AlibiScaling, paged_alibi_runs_on};
pub use dispatch::AttentionDispatch;

pub use backends::cpu::fast_exp;
#[cfg(feature = "cuda")]
pub use backends::fattn_sinks;
#[cfg(feature = "cuda")]
use backends::naive::maybe_synchronize;
pub use backends::{
    fattn_paged_supports, fattn_supports, fattn_takes_narrow_values, flash_attn,
    flash_backend_supports, flash_backend_supports_dense_sdpa, flash_backend_supports_sdpa,
    naive_sdpa, sinks_attn, sinks_backend_is_available, sinks_backend_supports,
};

// One additive mask for every head runs on fattn; per-head masks, F32 and head dims fattn lacks take the unfused path
#[cfg(feature = "cuda")]
fn masked_flash_attn(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: &Tensor,
    sdpa_params: &SdpaParams,
) -> Result<Option<Tensor>> {
    if !q.device().is_cuda()
        || !crate::utils::using_flash_attn()
        || q.dtype() == DType::F32
        || !fattn_supports(q.dim(3)?, sdpa_params.softcap.is_some())
    {
        return Ok(None);
    }
    let (q, k, v) = (q.transpose(1, 2)?, k.transpose(1, 2)?, v.transpose(1, 2)?);
    backends::fattn_masked(&q, &k, &v, mask, sdpa_params)?
        .map(|out| out.transpose(1, 2))
        .transpose()
}

/// Chunk size for attention computation to avoid OOM on long sequences
pub const ATTENTION_CHUNK_SIZE: usize = 1024;
pub const FLASH_ATTN_NATIVE_MAX_GQA_GROUP: usize = 8;

#[cfg(any(
    feature = "flash-attn-v3",
    all(feature = "cuda", target_family = "unix")
))]
pub fn sliding_window_left(sliding_window: Option<usize>) -> Option<usize> {
    sliding_window.map(|window| window.saturating_sub(1))
}

// the cap Vulkan's fused kernels put on each scaled score: a softcap of 1.0 is none, as the other fused kernels take it
pub(crate) fn vulkan_softcap(sdpa_params: &SdpaParams) -> Option<f32> {
    sdpa_params.softcap.filter(|&cap| cap != 1.0)
}

// Vulkan's fused attention, or None where the device or shape isn't one its kernels take
fn vulkan_flash_attn(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    sdpa_params: &SdpaParams,
    causal: bool,
) -> Result<Option<Tensor>> {
    let head_dim = q.dim(3)?;
    if !q.device().is_vulkan() || k.dim(3)? != head_dim || v.dim(3)? != head_dim {
        return Ok(None);
    }
    // an encoder's: the paged prompt kernels take the head sizes the flash ones don't, and on cm2 beat them
    if mask.is_none()
        && !causal
        && sdpa_params.sliding_window.is_none()
        && q.dim(2)? > 1
        && let Some(out) = inference_tensor::vulkan::paged_prompt_attn(
            &inference_tensor::vulkan::PagedPromptAttn {
                q,
                k,
                v,
                scale: sdpa_params.softmax_scale,
                window: None,
                sinks: sdpa_params.sinks.as_ref(),
                softcap: vulkan_softcap(sdpa_params),
                bidirectional: true,
            },
        )?
    {
        return Ok(Some(out));
    }
    inference_tensor::vulkan::flash_attn(&inference_tensor::vulkan::FlashAttn {
        q,
        k,
        v,
        mask,
        scale: sdpa_params.softmax_scale,
        causal,
        sinks: sdpa_params.sinks.as_ref(),
        softcap: vulkan_softcap(sdpa_params),
    })
}

// Vulkan's fused sinks attention: a causal prompt through the paged prompt kernels, a decode through the split decode
// (over its window's keys); None elsewhere
fn vulkan_sinks_attn(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    sinks: &Tensor,
    mask: &AttentionMask,
    flash_params: Option<&FlashParams>,
    sdpa_params: &SdpaParams,
) -> Result<Option<Tensor>> {
    if !q.device().is_vulkan()
        || mask.is_custom()
        || k.dim(3)? != q.dim(3)?
        || v.dim(3)? != q.dim(3)?
    {
        return Ok(None);
    }
    let positions = q.dim(2)?;
    let causal =
        matches!(mask, AttentionMask::CausalFlash) || flash_params.is_some_and(|p| p.causal);
    if positions > 1 && causal {
        return inference_tensor::vulkan::paged_prompt_attn(
            &inference_tensor::vulkan::PagedPromptAttn {
                q,
                k,
                v,
                scale: sdpa_params.softmax_scale,
                window: sdpa_params.sliding_window,
                sinks: Some(sinks),
                softcap: vulkan_softcap(sdpa_params),
                bidirectional: false,
            },
        );
    }
    if positions == 1 {
        let (k, v) = decode_window_keys(k, v, sdpa_params.sliding_window)?;
        return inference_tensor::vulkan::flash_attn(&inference_tensor::vulkan::FlashAttn {
            q,
            k: &k,
            v: &v,
            mask: None,
            scale: sdpa_params.softmax_scale,
            causal: false,
            sinks: Some(sinks),
            softcap: vulkan_softcap(sdpa_params),
        });
    }
    Ok(None)
}

// a decode's window as the keys it sees, the last `window` of them, so the fused decode needs no window of its own
fn decode_window_keys(k: &Tensor, v: &Tensor, window: Option<usize>) -> Result<(Tensor, Tensor)> {
    let keys = k.dim(2)?;
    let seen = window.map_or(keys, |w| w.min(keys));
    Ok((
        k.narrow(2, keys - seen, seen)?,
        v.narrow(2, keys - seen, seen)?,
    ))
}

fn eager_attention_mask(
    query_len: usize,
    key_len: usize,
    causal: bool,
    sliding_window: Option<usize>,
    dtype: DType,
    device: &Device,
) -> Result<Option<Tensor>> {
    if !causal && sliding_window.is_none() {
        return Ok(None);
    }
    let prefix_len = key_len.saturating_sub(query_len);
    let mut mask = Vec::with_capacity(query_len * key_len);
    for query_idx in 0..query_len {
        let query_pos = prefix_len + query_idx;
        for key_idx in 0..key_len {
            let future = causal && key_idx > query_pos;
            let too_old = sliding_window
                .is_some_and(|window| query_pos >= window && key_idx <= query_pos - window);
            mask.push(if future || too_old {
                f32::NEG_INFINITY
            } else {
                0.0
            });
        }
    }
    Tensor::from_vec(mask, (query_len, key_len), device)
        .and_then(|mask| mask.to_dtype(dtype))
        .map(Some)
}

/// `mask` over its newest `keys` columns: a window's cache drops keys that the mask still counts.
pub(crate) fn mask_of_newest_keys(mask: &Tensor, keys: usize) -> Result<Tensor> {
    match mask.dims() {
        &[.., columns] if columns > keys => mask.narrow(D::Minus1, columns - keys, keys),
        _ => Ok(mask.clone()),
    }
}

/// Generic chunked attention computation that can be used by different backends
pub fn chunked_attention<F>(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    attention_fn: F,
) -> Result<Tensor>
where
    F: Fn(&Tensor, &Tensor, &Tensor, Option<&Tensor>) -> Result<Tensor>,
{
    chunked_attention_with_offset(q, k, v, mask, |q, k, v, mask, _offset| {
        attention_fn(q, k, v, mask)
    })
}

pub fn chunked_attention_with_offset<F>(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    attention_fn: F,
) -> Result<Tensor>
where
    F: Fn(&Tensor, &Tensor, &Tensor, Option<&Tensor>, usize) -> Result<Tensor>,
{
    let seq_len = q.dim(2)?;

    if seq_len <= ATTENTION_CHUNK_SIZE {
        return attention_fn(q, k, v, mask, 0);
    }

    let num_chunks = seq_len.div_ceil(ATTENTION_CHUNK_SIZE);
    let mut attn_chunks = Vec::with_capacity(num_chunks);

    for chunk_idx in 0..num_chunks {
        let offset = chunk_idx * ATTENTION_CHUNK_SIZE;
        let chunk_len = ATTENTION_CHUNK_SIZE.min(seq_len - offset);

        // Extract query chunk
        let q_chunk = q.narrow(2, offset, chunk_len)?;

        // Extract mask chunk if present
        let mask_chunk = mask
            .map(|m| {
                match m.rank() {
                    2 => {
                        // For 2D masks (seq_len, seq_len), narrow along dimension 0
                        m.narrow(0, offset, chunk_len)
                    }
                    3 => {
                        // For 3D masks (batch, seq_len, seq_len), narrow along dimension 1
                        m.narrow(1, offset, chunk_len)
                    }
                    4 => {
                        // For 4D masks (batch, heads, seq_len, seq_len), narrow along dimension 2
                        m.narrow(2, offset, chunk_len)
                    }
                    _ => m.narrow(2, offset, chunk_len), // Default to dimension 2
                }
            })
            .transpose()?;

        let att_chunk = attention_fn(&q_chunk, k, v, mask_chunk.as_ref(), offset)?;

        attn_chunks.push(att_chunk);
    }

    Tensor::cat(&attn_chunks, 2)
}

pub(crate) fn repeat_kv(x: Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        Ok(x)
    } else {
        let (b_sz, n_kv_head, seq_len, head_dim) = x.dims4()?;
        Tensor::cat(&vec![&x; n_rep], 2)?.reshape((b_sz, n_kv_head * n_rep, seq_len, head_dim))
    }
}

fn run_flash_attn_cpu_for_dtype(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    sdpa_params: &SdpaParams,
) -> Result<Tensor> {
    // KV may be stored at lower precision than the activations (f16 CPU KV cache);
    // kernels accumulate in f32 either way, so convert q down and the output back up.
    let out_dtype = q.dtype();
    let q_conv;
    let q = if q.dtype() != k.dtype() {
        q_conv = q.to_dtype(k.dtype())?;
        &q_conv
    } else {
        q
    };
    let res = match k.dtype() {
        DType::F32 => cpu::run_flash_attn_cpu::<f32>(q, k, v, mask, sdpa_params),
        DType::F16 => cpu::run_flash_attn_cpu::<half::f16>(q, k, v, mask, sdpa_params),
        DType::BF16 => cpu::run_flash_attn_cpu::<half::bf16>(q, k, v, mask, sdpa_params),
        other => inference_tensor::bail!("Unsupported dtype for CPU flash attn: {other:?}"),
    }?;
    if res.dtype() != out_dtype {
        res.to_dtype(out_dtype)
    } else {
        Ok(res)
    }
}

fn packed_attention_backend_is_available(
    q: &Tensor,
    v: &Tensor,
    sdpa_params: &SdpaParams,
) -> Result<bool> {
    let head_dim = q.dim(3)?;
    let has_softcap = sdpa_params.softcap.is_some();
    if sdpa_params.sinks.is_some() && !q.device().is_cuda() {
        // Metal's varlen sinks kernel takes the packed query padded out per sequence
        return Ok(q.dim(0)? > 1 && sinks_backend_is_available(q, head_dim, v.dim(D::Minus1)?));
    }
    Ok(q.device().is_cuda()
        && crate::utils::using_flash_attn()
        && matches!(q.dtype(), DType::F16 | DType::BF16)
        && if sdpa_params.sinks.is_some() {
            fattn_supports(head_dim, has_softcap)
        } else {
            flash_backend_supports_sdpa(head_dim, has_softcap, sdpa_params.sliding_window.is_some())
        })
}

#[derive(Clone)]
pub struct SdpaParams {
    pub n_kv_groups: usize,
    pub softcap: Option<f32>,
    pub softmax_scale: f32,
    pub sliding_window: Option<usize>,
    pub sinks: Option<Tensor>,
    /// Llama 4's chunked attention: each query sees only keys in its own chunk of this many positions.
    pub chunk: Option<usize>,
}

pub struct Sdpa;

impl Sdpa {
    /// Computes softmax(QK^T*sqrt(d_k))V
    ///
    /// Inputs:
    /// - q: (b_sz, n_attn_heads, q_len, head_dim)
    /// - k: (b_sz, n_kv_heads, q_len, head_dim)
    /// - v: (b_sz, n_kv_heads, q_len, head_dim)
    ///
    /// Dispatch attention based on the `AttentionMask` variant:
    ///
    /// - `AttentionMask::CausalFlash`: flash attention with `is_causal = true`
    /// - `AttentionMask::None`: flash if available (decode), else eager without mask
    /// - `AttentionMask::Custom`: CPU fused attention, fattn on CUDA for one mask over every head, else eager
    #[allow(clippy::too_many_arguments)]
    pub fn run_attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: &AttentionMask,
        flash_params: Option<&FlashParams>,
        sdpa_params: &SdpaParams,
    ) -> Result<Tensor> {
        if flash_params.is_some_and(|params| params.packed)
            && (!matches!(mask, AttentionMask::CausalFlash)
                || !flash_params.is_some_and(|params| params.causal)
                || !packed_attention_backend_is_available(q, v, sdpa_params)?)
        {
            inference_tensor::bail!("packed prefill requires causal varlen attention support");
        }
        // fattn takes 16-bit operands: an F32 prompt rounds to f16 for it (~1e-3 against exact F32, as Vulkan's F32
        // prompt kernels do; bf16's ~6e-3 is too coarse) rather than run unfused at 8-10x the time
        if q.device().is_cuda()
            && crate::utils::using_flash_attn()
            && q.dtype() == DType::F32
            && q.dim(2)? > 1
            && !mask.is_custom()
        {
            let half = DType::F16;
            let out = self.run_attention(
                &q.to_dtype(half)?,
                &k.to_dtype(half)?,
                &v.to_dtype(half)?,
                mask,
                flash_params,
                sdpa_params,
            )?;
            return out.to_dtype(DType::F32);
        }

        // chunks run on fattn alone; a custom mask carries them itself
        if sdpa_params.chunk.is_some() && !mask.is_custom() {
            #[cfg(feature = "cuda")]
            if q.device().is_cuda() {
                let (qt, kt, vt) = (q.transpose(1, 2)?, k.transpose(1, 2)?, v.transpose(1, 2)?);
                if let Some(out) = flash_attn(&qt, &kt, &vt, flash_params, sdpa_params)? {
                    return out.transpose(1, 2);
                }
            }
            inference_tensor::bail!("chunked attention without a mask runs only on fattn");
        }

        if let Some(sinks) = &sdpa_params.sinks {
            #[cfg(feature = "cuda")]
            if q.device().is_cuda() && !mask.is_custom() {
                let (qt, kt, vt) = (q.transpose(1, 2)?, k.transpose(1, 2)?, v.transpose(1, 2)?);
                if let Some(out) = flash_attn(&qt, &kt, &vt, flash_params, sdpa_params)? {
                    return out.transpose(1, 2);
                }
                if flash_params.is_some_and(|params| params.packed) {
                    inference_tensor::bail!(
                        "no FlashAttention kernel takes this packed sinks prefill"
                    );
                }
            }
            if let Some(out) = vulkan_sinks_attn(q, k, v, sinks, mask, flash_params, sdpa_params)? {
                return Ok(out);
            }
            // the unfused path needs CausalFlash and the window as an explicit mask; Metal's kernels apply them
            let fused =
                q.device().is_metal() && sinks_backend_is_available(q, q.dim(3)?, v.dim(3)?);
            let causal_mask = match mask {
                AttentionMask::CausalFlash if q.dim(2)? > 1 && !fused => eager_attention_mask(
                    q.dim(2)?,
                    k.dim(2)?,
                    true,
                    sdpa_params.sliding_window,
                    q.dtype(),
                    q.device(),
                )?,
                _ => None,
            };
            let mask_tensor = match mask {
                AttentionMask::Custom(t) => Some(mask_of_newest_keys(t, k.dim(2)?)?),
                _ => causal_mask,
            };
            let (k, v) = match (mask, q.dim(2)?) {
                (AttentionMask::None, 1) => decode_window_keys(k, v, sdpa_params.sliding_window)?,
                _ => (k.clone(), v.clone()),
            };
            return sinks_attn(
                q,
                &k,
                &v,
                sinks,
                mask_tensor.as_ref(),
                flash_params,
                sdpa_params,
            );
        }

        // The mask carries causality already; the kernel-level do_causal
        // early-exit is safe to enable only when the request is known causal.
        let do_causal = flash_params.is_some_and(|p| p.causal);

        if let AttentionMask::Custom(mask_tensor) = mask {
            let mask_tensor = &mask_of_newest_keys(mask_tensor, k.dim(2)?)?;
            if q.device().is_cpu() {
                let q = q.transpose(1, 2)?;
                let k = k.transpose(1, 2)?;
                let v = v.transpose(1, 2)?;
                return run_flash_attn_cpu_for_dtype(&q, &k, &v, Some(mask_tensor), sdpa_params);
            }
            #[cfg(feature = "cuda")]
            if let Some(out) = masked_flash_attn(q, k, v, mask_tensor, sdpa_params)? {
                return Ok(out);
            }

            return self.run_attention_noflash(q, k, v, Some(mask_tensor), sdpa_params, do_causal);
        }

        // CausalFlash or None: try flash attention, fall back to eager
        let needs_mask = matches!(mask, AttentionMask::CausalFlash) && q.dim(2)? > 1
            || sdpa_params.sliding_window.is_some();
        let can_use_flash = q.device().is_cpu()
            || q.device().is_cuda() && crate::utils::using_flash_attn() && q.dtype() != DType::F32;

        if can_use_flash {
            let head_dim = q.dim(3)?;
            let packed = flash_params.is_some_and(|params| params.packed);
            let has_softcap = sdpa_params.softcap.is_some();
            let has_window = sdpa_params.sliding_window.is_some();
            let flash_takes = if packed {
                flash_backend_supports_sdpa(head_dim, has_softcap, has_window)
            } else {
                flash_backend_supports_dense_sdpa(head_dim, has_softcap, has_window)
                    || !has_softcap && fattn_takes_narrow_values(q, k, v)?
            };
            if q.device().is_cuda() && !flash_takes {
                if flash_params.is_some_and(|params| params.packed) {
                    inference_tensor::bail!(
                        "packed prefill requires FlashAttention support for head_dim={head_dim} \
                         with softcap={}, sliding_window={}",
                        sdpa_params.softcap.is_some(),
                        sdpa_params.sliding_window.is_some()
                    );
                }
                let causal = matches!(mask, AttentionMask::CausalFlash) || do_causal;
                let fallback_mask = eager_attention_mask(
                    q.dim(2)?,
                    k.dim(2)?,
                    causal,
                    sdpa_params.sliding_window,
                    q.dtype(),
                    q.device(),
                )?;
                return self.run_attention_noflash(
                    q,
                    k,
                    v,
                    fallback_mask.as_ref(),
                    sdpa_params,
                    causal,
                );
            }

            // the flash kernels take (b_sz, seq_len, nheads, head_dim)
            let q = q.transpose(1, 2)?;
            let k = k.transpose(1, 2)?;
            let v = v.transpose(1, 2)?;

            // a CPU-mapped layer of a CUDA model gets the model's CausalFlash mask, which the CPU kernel cannot apply
            if q.device().is_cpu() && !needs_mask {
                return run_flash_attn_cpu_for_dtype(&q, &k, &v, None, sdpa_params);
            }
            if q.device().is_cpu() {
                let (q, k, v) = (q.transpose(1, 2)?, k.transpose(1, 2)?, v.transpose(1, 2)?);
                let causal = matches!(mask, AttentionMask::CausalFlash) || do_causal;
                let fallback_mask = eager_attention_mask(
                    q.dim(2)?,
                    k.dim(2)?,
                    causal,
                    sdpa_params.sliding_window,
                    q.dtype(),
                    q.device(),
                )?;
                return self.run_attention_noflash(
                    &q,
                    &k,
                    &v,
                    fallback_mask.as_ref(),
                    sdpa_params,
                    causal,
                );
            }
            if let Some(out) = flash_attn(&q, &k, &v, flash_params, sdpa_params)? {
                return out.transpose(1, 2);
            }
            if flash_params.is_some_and(|params| params.packed) {
                inference_tensor::bail!("no FlashAttention kernel takes this packed prefill");
            }
            let (q, k, v) = (q.transpose(1, 2)?, k.transpose(1, 2)?, v.transpose(1, 2)?);
            let causal = matches!(mask, AttentionMask::CausalFlash) || do_causal;
            let fallback_mask = eager_attention_mask(
                q.dim(2)?,
                k.dim(2)?,
                causal,
                sdpa_params.sliding_window,
                q.dtype(),
                q.device(),
            )?;
            return self.run_attention_noflash(
                &q,
                &k,
                &v,
                fallback_mask.as_ref(),
                sdpa_params,
                causal,
            );
        }

        // CausalFlash carries no tensor, and the eager kernels apply neither its causality nor a window themselves
        if needs_mask {
            let causal = matches!(mask, AttentionMask::CausalFlash) || do_causal;
            // Vulkan's fused kernels hide the keys past each diagonal themselves: no dense mask to build and upload.
            // The paged prompt kernels, over a cache of the call's own, take wider heads and windows, and on cm2 beat
            // the contiguous flash ones
            if causal
                && q.device().is_vulkan()
                && let Some(out) = inference_tensor::vulkan::paged_prompt_attn(
                    &inference_tensor::vulkan::PagedPromptAttn {
                        q,
                        k,
                        v,
                        scale: sdpa_params.softmax_scale,
                        window: sdpa_params.sliding_window,
                        sinks: None,
                        softcap: vulkan_softcap(sdpa_params),
                        bidirectional: false,
                    },
                )?
            {
                return Ok(out);
            }
            if causal
                && sdpa_params.sliding_window.is_none()
                && let Some(out) = vulkan_flash_attn(q, k, v, None, sdpa_params, causal)?
            {
                return Ok(out);
            }
            if q.dim(2)? == 1 && q.device().is_vulkan() {
                let (k, v) = decode_window_keys(k, v, sdpa_params.sliding_window)?;
                if let Some(out) = vulkan_flash_attn(q, &k, &v, None, sdpa_params, false)? {
                    return Ok(out);
                }
            }
            let fallback_mask = eager_attention_mask(
                q.dim(2)?,
                k.dim(2)?,
                causal,
                sdpa_params.sliding_window,
                q.dtype(),
                q.device(),
            )?;
            return self.run_attention_noflash(
                q,
                k,
                v,
                fallback_mask.as_ref(),
                sdpa_params,
                causal,
            );
        }
        self.run_attention_noflash(q, k, v, None, sdpa_params, do_causal)
    }

    /// Same as `run_attention`, but skips the flash-attention dispatch.
    ///
    /// `causal` tells the Metal SDPA-full kernel to enable its upper-triangle skip (`do_causal=true`).
    /// Pass `true` only when the caller's mask is causal-or-stricter.
    /// Pass false` for bidirectional masks (e.g. vision attention).
    #[allow(clippy::too_many_arguments)]
    pub fn run_attention_noflash(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        sdpa_params: &SdpaParams,
        causal: bool,
    ) -> Result<Tensor> {
        let (b_sz, n_attn_heads, seq_len, head_dim) = q.dims4()?;
        let (_, _, _, k_head_dim) = k.dims4()?;
        let (_, _, _, v_head_dim) = v.dims4()?;

        // We can use Metal SDPA (vector/full) if the mask is the correct size and head dims match.
        // If the mask is provided, then softcapping isn't allowed - default back to naive SDPA
        // Softcapping is implemented for vector SDPA.
        let all_head_dims_match = head_dim == k_head_dim && k_head_dim == v_head_dim;
        if let Some(out) = vulkan_flash_attn(q, k, v, mask, sdpa_params, causal)? {
            return Ok(out);
        }
        let tgt_mask_shape = vec![b_sz, n_attn_heads, seq_len, k.dim(2)?];
        let can_use_mask = mask.is_none_or(|mask| {
            mask.layout().broadcast_as(tgt_mask_shape.clone()).is_ok()
                && sdpa_params.softcap.is_none_or(|x| x == 1.0)
        });
        let valid_head_dims: &[usize] = &[32, 64, 72, 80, 96, 128, 256, 512];
        // A mask needs Metal's full kernel, which takes q_seq <= k_seq and more than one query; the vector one has none.
        let metal_supports_mask = mask.is_none() || (seq_len > 1 && seq_len <= k.dim(2)?);

        // Metal FA path for DK=512 BF16 with a mask. Two specializations:
        // prefill (seq_len > 8) goes through the BlockMMA kernel; decode
        // (seq_len == 1) uses a vector FA kernel ported from llama.cpp.
        if [q, k, v].into_iter().all(|x| x.device().is_metal())
            && head_dim == 512
            && k_head_dim == 512
            && v_head_dim == 512
            && q.dtype() == DType::BF16
            && k.dtype() == DType::BF16
            && v.dtype() == DType::BF16
            && seq_len == 1
            && mask.is_some()
            && sdpa_params.softcap.is_none_or(|x| x == 1.0)
            && let Some(out) =
                crate::attention::backends::metal_flash_attn::try_flash_attn_ext_vec_bf16_dk512(
                    q,
                    k,
                    v,
                    mask,
                    sdpa_params.softmax_scale,
                )?
        {
            return Ok(out);
        }
        if [q, k, v].into_iter().all(|x| x.device().is_metal())
            && head_dim == 512
            && k_head_dim == 512
            && v_head_dim == 512
            && q.dtype() == DType::BF16
            && k.dtype() == DType::BF16
            && v.dtype() == DType::BF16
            && seq_len > 8
            && sdpa_params.softcap.is_none_or(|x| x == 1.0)
            && let Some(mask) = mask
            && let Some(out) =
                crate::attention::backends::metal_flash_attn::try_flash_attn_ext_bf16_dk512(
                    q,
                    k,
                    v,
                    mask,
                    sdpa_params.softmax_scale,
                )?
        {
            return Ok(out);
        }

        if [q, k, v].into_iter().all(|x| x.device().is_metal())
            && all_head_dims_match
            && valid_head_dims.contains(&head_dim)
            && can_use_mask
            && metal_supports_mask
            && !(head_dim == 512 && seq_len > 8)
            && (seq_len == 1
                || inference_tensor::nn::ops::metal_full_sdpa_fits(head_dim, q.dtype()))
        {
            let mask = match mask {
                Some(mask) => Some(mask.broadcast_as(tgt_mask_shape)?),
                None => None,
            };
            // do_causal lets the steel_attention kernel bound its kb-loop to
            // the per-query position, skipping the upper triangle of Q*K^T
            // entirely (roughly halves matmul cost for prefill).
            let do_causal = seq_len > 1 && causal;
            return inference_tensor::nn::ops::sdpa(
                q,
                k,
                v,
                mask.as_ref(),
                do_causal,
                sdpa_params.softmax_scale,
                sdpa_params.softcap.unwrap_or(1.0),
            );
        }

        // a causal call without a mask relies on the cuBLASLt path's own causal masking
        let unmasked_causal = causal && mask.is_none() && seq_len > 1;
        if !unmasked_causal && let Some(out) = backends::grouped_sdpa(q, k, v, mask, sdpa_params)? {
            return Ok(out);
        }
        let k = repeat_kv(k.clone(), sdpa_params.n_kv_groups)?;
        let v = repeat_kv(v.clone(), sdpa_params.n_kv_groups)?;

        if mask.is_some_and(|x| x.rank() == 2) || inference_quant::distributed::use_nccl() {
            return naive_sdpa(
                &q.contiguous()?,
                &k.contiguous()?,
                &v.contiguous()?,
                mask,
                sdpa_params,
            );
        }

        #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
        if let (Device::Cuda(_), Some(cublaslt)) = (
            q.device(),
            inference_quant::cublaslt::CUBLASLT_CONTROLLER.get_for_device(q.device()),
        ) {
            #[cfg(feature = "cuda")]
            {
                maybe_synchronize(q.device())?;

                // Use chunked attention for cuBLASLt path
                let k_flat = k.flatten(0, 1)?;
                let v_flat = v.flatten(0, 1)?;

                let kv_len = k.dim(2)?;
                let prefix_len = kv_len.saturating_sub(seq_len);
                chunked_attention_with_offset(
                    q,
                    &k,
                    &v,
                    mask,
                    |q_chunk, _k, _v, mask_chunk, q_offset| {
                        // cuBLASLt batch matmul implementation requires inputs to be dims3
                        let (chunk_b_sz, chunk_n_heads, chunk_seq_len, _) = q_chunk.dims4()?;
                        let q_flat = q_chunk.flatten(0, 1)?;

                        let attention_bias = match mask_chunk {
                            Some(mask) if mask.rank() == 3 && mask.dims()[0] == 1 => {
                                Some(mask.repeat((chunk_n_heads, 1, 1))?)
                            }
                            Some(mask) if mask.rank() == 3 => Some(mask.clone()),
                            Some(mask) if mask.rank() == 4 => {
                                let tgt_shape =
                                    vec![chunk_b_sz, chunk_n_heads, chunk_seq_len, k.dim(2)?];
                                Some(mask.broadcast_as(tgt_shape)?.flatten(0, 1)?)
                            }
                            Some(_) => {
                                inference_tensor::bail!("cublaslt attn mask: rank must be 3 or 4")
                            }
                            None => None,
                        };

                        let mut attention_scores = backends::attention_scores(
                            &q_flat,
                            &k_flat.t()?,
                            (sdpa_params.softmax_scale / sdpa_params.softcap.unwrap_or(1.0)) as f64,
                        )?;
                        if let Some(softcap) = sdpa_params.softcap {
                            attention_scores = (attention_scores.tanh()? * softcap as f64)?;
                        }
                        if let Some(bias) = attention_bias {
                            attention_scores = (attention_scores + bias.to_dtype(DType::F32)?)?;
                        }
                        let scores_dtype = q_flat.dtype();
                        if causal && mask_chunk.is_none() {
                            crate::ops::cuda_apply_causal_mask_f32(
                                &attention_scores,
                                q_offset,
                                prefix_len,
                            )?;
                        }
                        attention_scores =
                            inference_tensor::nn::ops::softmax_last_dim(&attention_scores)?;
                        if attention_scores.dtype() != scores_dtype {
                            attention_scores = attention_scores.to_dtype(scores_dtype)?;
                        }

                        let context_layer = cublaslt.batch_matmul(
                            &v_flat.t()?.contiguous()?,
                            &attention_scores,
                            None,
                            None,
                            None,
                            None,
                            None,
                        )?;

                        // Reshape to dims4
                        context_layer.reshape((
                            chunk_b_sz,
                            chunk_n_heads,
                            chunk_seq_len,
                            v_head_dim,
                        ))
                    },
                )
            }
            #[cfg(not(feature = "cuda"))]
            {
                inference_tensor::bail!("`cuda` feature is not enabled")
            }
        } else {
            naive_sdpa(
                &q.contiguous()?,
                &k.contiguous()?,
                &v.contiguous()?,
                mask,
                sdpa_params,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inference_tensor::{D, Result as CandleResult};

    const EPS: f32 = 1e-4;
    const CAUSAL_FLASH_TOLERANCE: f32 = 1e-2;
    // bf16 rounding of an O(1) output, a few ulps
    #[cfg(feature = "cuda")]
    const SINKS_BF16_TOLERANCE: f32 = 3e-2;

    fn assert_close(lhs: &Tensor, rhs: &Tensor) -> CandleResult<()> {
        let lhs = lhs.flatten_all()?.to_vec1::<f32>()?;
        let rhs = rhs.flatten_all()?.to_vec1::<f32>()?;
        for (lhs, rhs) in lhs.iter().zip(rhs.iter()) {
            assert!((lhs - rhs).abs() < EPS, "{lhs} != {rhs}");
        }
        Ok(())
    }

    #[test]
    fn causal_flash_has_attention_intent_without_a_custom_tensor() {
        let mask = AttentionMask::CausalFlash;

        assert!(!mask.is_none());
        assert!(!mask.is_custom());
    }

    #[test]
    fn test_custom_cpu_mask_uses_attention_dispatch() -> CandleResult<()> {
        let (b, h, q_len, kv_len, d) = (1, 2, 3, 3, 4);
        let q = Tensor::from_vec(
            (0..b * h * q_len * d)
                .map(|x| x as f32 / 31.0)
                .collect::<Vec<_>>(),
            (b, h, q_len, d),
            &Device::Cpu,
        )?;
        let k = Tensor::from_vec(
            (0..b * h * kv_len * d)
                .map(|x| x as f32 / 37.0)
                .collect::<Vec<_>>(),
            (b, h, kv_len, d),
            &Device::Cpu,
        )?;
        let v = Tensor::from_vec(
            (0..b * h * kv_len * d)
                .map(|x| x as f32 / 41.0)
                .collect::<Vec<_>>(),
            (b, h, kv_len, d),
            &Device::Cpu,
        )?;
        let mask = Tensor::from_vec(
            vec![
                0.0,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                0.0,
                0.0,
                f32::NEG_INFINITY,
                0.0,
                0.0,
                0.0,
            ],
            (q_len, kv_len),
            &Device::Cpu,
        )?;
        let sdpa_params = SdpaParams {
            n_kv_groups: 1,
            softcap: None,
            softmax_scale: 1.0,
            sliding_window: None,
            sinks: None,
            chunk: None,
        };

        let out = Sdpa.run_attention(
            &q,
            &k,
            &v,
            &AttentionMask::Custom(mask.clone()),
            Some(&FlashParams::empty(true)),
            &sdpa_params,
        )?;
        let logits = q.matmul(&k.transpose(2, 3)?)?.broadcast_add(&mask)?;
        let expected = inference_tensor::nn::ops::softmax(&logits, D::Minus1)?.matmul(&v)?;

        assert_eq!(out.shape().dims(), &[b, h, q_len, d]);
        assert_close(&out, &expected)
    }

    // a rotating cache holds the newest keys, a causal mask every key's columns
    #[test]
    fn a_mask_wider_than_the_keys_masks_the_newest() -> CandleResult<()> {
        let (b, h, q_len, kv_len, dropped, d) = (1, 2, 3, 6, 4, 8);
        let rand = |len: usize| Tensor::randn(0f32, 1., (b, h, len, d), &Device::Cpu);
        let (q, k, v) = (rand(q_len)?, rand(kv_len)?, rand(kv_len)?);
        let mask = (0..q_len * (dropped + kv_len))
            .map(|i| if i % 3 == 0 { f32::NEG_INFINITY } else { 0.0 })
            .collect::<Vec<_>>();
        let mask = Tensor::from_vec(mask, (q_len, dropped + kv_len), &Device::Cpu)?;
        let sdpa_params = SdpaParams {
            n_kv_groups: 1,
            softcap: None,
            softmax_scale: 1.0,
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        let flash = FlashParams::empty(true);
        let wide = AttentionMask::Custom(mask.clone());
        let out = Sdpa.run_attention(&q, &k, &v, &wide, Some(&flash), &sdpa_params)?;
        let newest = mask.narrow(1, dropped, kv_len)?;
        let logits = q.matmul(&k.transpose(2, 3)?)?.broadcast_add(&newest)?;
        let expected = inference_tensor::nn::ops::softmax(&logits, D::Minus1)?.matmul(&v)?;
        assert_close(&out, &expected)
    }

    // softmax(q k^T + mask) v with an explicit causal (and optionally windowed) mask, the reference for CausalFlash
    fn causal_reference(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        window: Option<usize>,
    ) -> CandleResult<Tensor> {
        let mask =
            eager_attention_mask(q.dim(2)?, k.dim(2)?, true, window, DType::F32, q.device())?
                .unwrap();
        let logits = q.matmul(&k.transpose(2, 3)?)?.broadcast_add(&mask)?;
        inference_tensor::nn::ops::softmax(&logits, D::Minus1)?.matmul(v)
    }

    fn causal_flash_case(device: &Device, window: Option<usize>) -> CandleResult<()> {
        let (b, h, len, d) = (1, 2, 6, 64);
        let rand = || Tensor::randn(0f32, 1., (b, h, len, d), device);
        let (q, k, v) = (rand()?, rand()?, rand()?);
        let sdpa_params = SdpaParams {
            n_kv_groups: 1,
            softcap: None,
            softmax_scale: 1.0,
            sliding_window: window,
            sinks: None,
            chunk: None,
        };
        // unscaled d = 64 random logits are peaky enough that rounding drifted past the tolerance in ~1 run of 100
        let q = (q / (d as f64).sqrt())?;
        let out = Sdpa.run_attention(
            &q,
            &k,
            &v,
            &AttentionMask::CausalFlash,
            Some(&FlashParams::empty(true)),
            &sdpa_params,
        )?;
        let expected = causal_reference(&q, &k, &v, window)?;
        let diff = (out - expected)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        // a dropped causal mask moves outputs by O(1); the eager paths round within this
        assert!(diff < CAUSAL_FLASH_TOLERANCE, "max abs diff {diff}");
        Ok(())
    }

    #[test]
    fn causal_flash_masks_a_cpu_mapped_layer() -> CandleResult<()> {
        // a CUDA model's CausalFlash mask reaches the layers a device map puts on the CPU
        causal_flash_case(&Device::Cpu, None)?;
        causal_flash_case(&Device::Cpu, Some(3))
    }

    #[test]
    fn causal_flash_with_sinks_masks_the_unfused_path() -> CandleResult<()> {
        let (h, kv_h, len, d) = (4, 2, 12, 16);
        let rand = |heads| Tensor::randn(0f32, 1., (1, heads, len, d), &Device::Cpu);
        let (q, k, v) = (rand(h)?, rand(kv_h)?, rand(kv_h)?);
        for window in [None, Some(4)] {
            let sdpa_params = SdpaParams {
                n_kv_groups: h / kv_h,
                softcap: None,
                softmax_scale: 1. / (d as f32).sqrt(),
                sliding_window: window,
                sinks: Some(Tensor::new(&[0.5f32, -1., 2., 0.], &Device::Cpu)?),
                chunk: None,
            };
            let mask = eager_attention_mask(len, len, true, window, DType::F32, &Device::Cpu)?;
            let expected = Sdpa.run_attention(
                &q,
                &k,
                &v,
                &AttentionMask::Custom(mask.unwrap()),
                None,
                &sdpa_params,
            )?;
            let out = Sdpa.run_attention(
                &q,
                &k,
                &v,
                &AttentionMask::CausalFlash,
                Some(&FlashParams::empty(true)),
                &sdpa_params,
            )?;
            let diff = (out - expected)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            assert!(
                diff < CAUSAL_FLASH_TOLERANCE,
                "window {window:?}: max abs diff {diff}"
            );
        }
        Ok(())
    }

    // as a prompt has them where nothing between the projections and the attention packs them
    #[test]
    fn a_batch_of_head_transposed_inputs_is_attended_as_packed_ones() -> CandleResult<()> {
        let (batch, heads, len, d) = (2, 4, 4, 16);
        let rand =
            || Tensor::randn(0f32, 1., (batch, len, heads, d), &Device::Cpu)?.transpose(1, 2);
        let (q, k, v) = (rand()?, rand()?, rand()?);
        for sinks in [
            None,
            Some(Tensor::new(&[0.5f32, -1., 0., 2.], &Device::Cpu)?),
        ] {
            let sdpa_params = SdpaParams {
                n_kv_groups: 1,
                softcap: None,
                softmax_scale: 1. / (d as f32).sqrt(),
                sliding_window: None,
                sinks,
                chunk: None,
            };
            let run = |q: &Tensor, k: &Tensor, v: &Tensor| {
                let (flash, mask) = (FlashParams::empty(true), AttentionMask::CausalFlash);
                Sdpa.run_attention(q, k, v, &mask, Some(&flash), &sdpa_params)
            };
            let packed = run(&q.contiguous()?, &k.contiguous()?, &v.contiguous()?)?;
            let diff = (run(&q, &k, &v)? - packed)?.abs()?.flatten_all()?;
            let diff = diff.max(0)?.to_scalar::<f32>()?;
            assert!(diff < CAUSAL_FLASH_TOLERANCE, "max abs diff {diff}");
        }
        Ok(())
    }

    // a cache that keeps every key hands a decode more of them than its window
    #[test]
    fn a_decode_with_sinks_sees_its_window() -> CandleResult<()> {
        let (heads, keys, window, d) = (2, 12, 4, 16);
        let rand = |len| Tensor::randn(0f32, 1., (1, heads, len, d), &Device::Cpu);
        let (q, k, v) = (rand(1)?, rand(keys)?, rand(keys)?);
        let sdpa_params = SdpaParams {
            n_kv_groups: 1,
            softcap: None,
            softmax_scale: 1. / (d as f32).sqrt(),
            sliding_window: Some(window),
            sinks: Some(Tensor::new(&[0.5f32, -1.], &Device::Cpu)?),
            chunk: None,
        };
        let run = |k: &Tensor, v: &Tensor| {
            let flash = FlashParams::empty(true);
            Sdpa.run_attention(&q, k, v, &AttentionMask::None, Some(&flash), &sdpa_params)
        };
        let newest = |xs: &Tensor| xs.narrow(2, keys - window, window);
        let diff = (run(&k, &v)? - run(&newest(&k)?, &newest(&v)?)?)?;
        let diff = diff.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
        assert!(diff < CAUSAL_FLASH_TOLERANCE, "max abs diff {diff}");
        Ok(())
    }

    #[cfg(feature = "cuda")]
    inference_tensor::gpu_cases!(
        cuda_cases,
        [
            bidirectional_attention_at_padded_head_dims_runs_on_cuda_and_matches_the_cpu,
            causal_flash_masks_f32_on_cuda,
            eager_queries_past_their_buffers_start_on_cuda_match_the_cpu,
            custom_masks_at_unaligned_key_lengths_match_the_cpu,
            custom_masks_on_cuda_run_fattn_and_match_the_cpu,
            head_512_maskless_on_cuda_runs_fattn_and_matches_the_cpu,
            queries_behind_a_cache_with_narrower_values_match_the_cpu,
            sinks_prefill_on_cuda_matches_the_cpu
        ]
    );

    // MiMo V2's widths. One prompt's tail behind its cache, and two requests' chunks over packed keys, as the paged
    // layer gathers them for requests that share a step
    #[cfg(feature = "cuda")]
    fn queries_behind_a_cache_with_narrower_values_match_the_cpu() -> CandleResult<()> {
        crate::skip_without_cuda!();
        let dev = Device::new_cuda(0)?;
        let (h, kv_h, d, v_d) = (16, 2, 192, 128);
        let rand = |heads, len, d| {
            Tensor::randn(0f32, 1., (1, heads, len, d), &Device::Cpu)?
                .to_dtype(DType::BF16)?
                .to_dtype(DType::F32)
        };
        let sdpa_params = SdpaParams {
            n_kv_groups: h / kv_h,
            softcap: None,
            softmax_scale: 1. / (d as f32).sqrt(),
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        let with_start = |lens: &[usize]| -> Vec<u32> {
            std::iter::once(0)
                .chain(lens.iter().map(|&len| len as u32))
                .collect()
        };
        for (tail, key_lens) in [(20, vec![95]), (4, vec![95, 60])] {
            let (mut queries, mut keys, mut values, mut expected) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for &len in &key_lens {
                let (q, k, v) = (
                    rand(h, tail, d)?,
                    rand(kv_h, len, d)?,
                    rand(kv_h, len, v_d)?,
                );
                let mask = eager_attention_mask(tail, len, true, None, DType::F32, &Device::Cpu)?;
                let mask = AttentionMask::Custom(mask.unwrap());
                expected.push(Sdpa.run_attention(&q, &k, &v, &mask, None, &sdpa_params)?);
                queries.push(q);
                keys.push(k);
                values.push(v);
            }
            let on_gpu = |rows: &[Tensor], dim| {
                Tensor::cat(rows, dim)?
                    .to_device(&dev)?
                    .to_dtype(DType::BF16)
            };
            let flash_params = flash_params::make_flash_params(
                &dev,
                None,
                &with_start(&vec![tail; key_lens.len()]),
                &with_start(&key_lens),
                None,
                true,
                false,
            )
            .map_err(inference_tensor::Error::wrap)?;
            let out = Sdpa.run_attention(
                &on_gpu(&queries, 0)?,
                &on_gpu(&keys, 2)?,
                &on_gpu(&values, 2)?,
                &AttentionMask::CausalFlash,
                Some(&flash_params),
                &sdpa_params,
            )?;
            assert_eq!(out.dims(), [key_lens.len(), h, tail, v_d]);
            let expected = Tensor::cat(&expected, 0)?;
            let diff = (out.to_dtype(DType::F32)?.to_device(&Device::Cpu)? - expected)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            assert!(
                diff < SINKS_BF16_TOLERANCE,
                "keys {key_lens:?}: max abs diff {diff}"
            );
        }
        Ok(())
    }

    // gpt-oss's prompt shape: GQA at head dim 64, a sink per head, every other layer windowed
    #[cfg(feature = "cuda")]
    fn sinks_prefill_on_cuda_matches_the_cpu() -> CandleResult<()> {
        crate::skip_without_cuda!();
        let dev = Device::new_cuda(0)?;
        // past one 64-query tile
        let (h, kv_h, len, d) = (8, 2, 81, 64);
        // (b, s, heads, d) rows viewed as (b, heads, s, d), as the projections leave them; rounded to bf16 first so
        // the reference sees the GPU's inputs
        let rand = |heads| {
            Tensor::randn(0f32, 1., (1, len, heads, d), &Device::Cpu)?
                .to_dtype(DType::BF16)?
                .to_dtype(DType::F32)?
                .transpose(1, 2)
        };
        let (q, k, v) = (rand(h)?, rand(kv_h)?, rand(kv_h)?);
        for (window, sink) in [(None, 0.5), (Some(8), 0.5), (Some(8), 8.)] {
            let sdpa_params = |device: &Device| -> CandleResult<SdpaParams> {
                Ok(SdpaParams {
                    n_kv_groups: h / kv_h,
                    softcap: None,
                    softmax_scale: 1. / (d as f32).sqrt(),
                    sliding_window: window,
                    sinks: Some(Tensor::arange(0f32, h as f32, device)?.affine(0.25, sink)?),
                    chunk: None,
                })
            };
            let cpu_mask =
                eager_attention_mask(len, len, true, window, DType::F32, &Device::Cpu)?.unwrap();
            let expected = Sdpa.run_attention(
                &q,
                &k,
                &v,
                &AttentionMask::Custom(cpu_mask),
                None,
                &sdpa_params(&Device::Cpu)?,
            )?;
            let on_gpu = |t: &Tensor| {
                t.transpose(1, 2)?
                    .contiguous()?
                    .to_device(&dev)?
                    .to_dtype(DType::BF16)?
                    .transpose(1, 2)
            };
            let out = Sdpa.run_attention(
                &on_gpu(&q)?,
                &on_gpu(&k)?,
                &on_gpu(&v)?,
                &AttentionMask::CausalFlash,
                Some(&FlashParams::empty(true)),
                &sdpa_params(&dev)?,
            )?;
            let diff = (out.to_dtype(DType::F32)?.to_device(&Device::Cpu)? - expected)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            assert!(
                diff < SINKS_BF16_TOLERANCE,
                "window {window:?} sink {sink}: max abs diff {diff}"
            );
        }
        Ok(())
    }

    // SigLIP-style vision attention: bidirectional, no mask, at the head dims fattn runs padded to an mma one
    #[cfg(feature = "cuda")]
    fn bidirectional_attention_at_padded_head_dims_runs_on_cuda_and_matches_the_cpu()
    -> CandleResult<()> {
        crate::skip_without_cuda!();
        let dev = Device::new_cuda(0)?;
        let (h, len) = (16, 300);
        for d in [40, 72] {
            assert!(flash_backend_supports_dense_sdpa(d, false, false));
            assert!(
                !flash_backend_supports_sdpa(d, false, false),
                "{d} has no paged or packed kernel"
            );
            let sdpa_params = SdpaParams {
                n_kv_groups: 1,
                softcap: None,
                softmax_scale: 1. / (d as f32).sqrt(),
                sliding_window: None,
                sinks: None,
                chunk: None,
            };
            let flash = FlashParams::empty(false);
            // seq-major storage as a text model's projections give it, heads-major as a vision tower's
            for heads_major in [false, true] {
                let rand = || {
                    let t = Tensor::randn(0f32, 1., (1, len, h, d), &Device::Cpu)?
                        .to_dtype(DType::BF16)?
                        .to_dtype(DType::F32)?;
                    if heads_major {
                        t.transpose(1, 2)?.contiguous()
                    } else {
                        t.transpose(1, 2)
                    }
                };
                let (q, k, v) = (rand()?, rand()?, rand()?);
                let expected = naive_sdpa(
                    &q.contiguous()?,
                    &k.contiguous()?,
                    &v.contiguous()?,
                    None,
                    &sdpa_params,
                )?;
                let on_gpu = |t: &Tensor| t.to_device(&dev)?.to_dtype(DType::BF16);
                let out = Sdpa.run_attention(
                    &on_gpu(&q)?,
                    &on_gpu(&k)?,
                    &on_gpu(&v)?,
                    &AttentionMask::None,
                    Some(&flash),
                    &sdpa_params,
                )?;
                let diff = (out.to_dtype(DType::F32)?.to_device(&Device::Cpu)? - expected)?
                    .abs()?
                    .flatten_all()?
                    .max(0)?
                    .to_scalar::<f32>()?;
                assert!(
                    diff < SINKS_BF16_TOLERANCE,
                    "head dim {d} heads-major {heads_major}: max abs diff {diff}"
                );
            }
        }
        Ok(())
    }

    // An encoder's mask at a key length off fattn's 16-byte row alignment: its mask rows get a padded stride
    #[cfg(feature = "cuda")]
    fn custom_masks_at_unaligned_key_lengths_match_the_cpu() -> CandleResult<()> {
        crate::skip_without_cuda!();
        let dev = Device::new_cuda(0)?;
        // bidirectional encoder attention at head dim 64, one KV head per query head
        let (h, d, window) = (12, 64, 65);
        let sdpa_params = SdpaParams {
            n_kv_groups: 1,
            softcap: None,
            softmax_scale: 1. / (d as f32).sqrt(),
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        for len in [201, 381] {
            let masks = [
                ("full", Tensor::zeros((len, len), DType::F32, &Device::Cpu)?),
                (
                    "window",
                    Tensor::from_vec(
                        (0..len * len)
                            .map(|x| {
                                let (i, j) = (x / len, x % len);
                                if i.abs_diff(j) < window {
                                    0.
                                } else {
                                    f32::NEG_INFINITY
                                }
                            })
                            .collect::<Vec<f32>>(),
                        (len, len),
                        &Device::Cpu,
                    )?,
                ),
            ];
            for (label, mask) in masks {
                let rand = || {
                    Tensor::randn(0f32, 1., (1, h, len, d), &Device::Cpu)?
                        .to_dtype(DType::BF16)?
                        .to_dtype(DType::F32)
                };
                let (q, k, v) = (rand()?, rand()?, rand()?);
                let expected = Sdpa.run_attention(
                    &q,
                    &k,
                    &v,
                    &AttentionMask::Custom(mask.clone()),
                    None,
                    &sdpa_params,
                )?;
                let on_gpu = |t: &Tensor| t.to_device(&dev)?.to_dtype(DType::BF16);
                let gpu_mask = mask.to_device(&dev)?.to_dtype(DType::BF16)?;
                let (q, k, v) = (on_gpu(&q)?, on_gpu(&k)?, on_gpu(&v)?);
                assert!(
                    masked_flash_attn(&q, &k, &v, &gpu_mask, &sdpa_params)?.is_some(),
                    "{label} {len}: fattn declined"
                );
                let out = Sdpa
                    .run_attention(
                        &q,
                        &k,
                        &v,
                        &AttentionMask::Custom(gpu_mask),
                        None,
                        &sdpa_params,
                    )?
                    .to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?;
                let diff = (out - &expected)?
                    .abs()?
                    .flatten_all()?
                    .max(0)?
                    .to_scalar::<f32>()?;
                assert!(
                    diff < SINKS_BF16_TOLERANCE,
                    "{label} {len}: max abs diff {diff}"
                );
            }
        }
        Ok(())
    }

    // A custom mask on CUDA runs fattn when one mask serves every head; the CPU's fused path is the reference
    #[cfg(feature = "cuda")]
    fn custom_masks_on_cuda_run_fattn_and_match_the_cpu() -> CandleResult<()> {
        crate::skip_without_cuda!();
        let dev = Device::new_cuda(0)?;
        // past several 64-query tiles, GQA at head dim 128
        let (h, kv_h, len, d) = (8, 2, 300, 128);
        // a bidirectional span, as Gemma 3 gives an image's tokens
        let span = 40..120;
        // the second sequence is left-padded: its first keys are hidden from every query, as expand_mask does
        let pad = 50;
        // a prefix-cached prefill: the last queries over every key
        let suffix = 100;
        let visible = |b: usize, i: usize, j: usize| {
            let causal = j <= i || (span.contains(&i) && span.contains(&j));
            causal && (b == 0 || j >= pad)
        };
        // (batch, 1, rows, len) for query positions rows
        let mask =
            |batch: usize, fill: f32, rows: std::ops::Range<usize>| -> CandleResult<Tensor> {
                let n = rows.len();
                let values: Vec<f32> = (0..batch)
                    .flat_map(|b| {
                        rows.clone()
                            .flat_map(move |i| (0..len).map(move |j| (b, i, j)))
                    })
                    .map(|(b, i, j)| if visible(b, i, j) { 0. } else { fill })
                    .collect();
                Tensor::from_vec(values, (batch, 1, n, len), &Device::Cpu)
            };
        let key_padding = Tensor::from_vec(
            (0..2 * len)
                .map(|x| {
                    if x / len == 1 && x % len < pad {
                        f32::MIN
                    } else {
                        0.
                    }
                })
                .collect::<Vec<f32>>(),
            (2, 1, 1, len),
            &Device::Cpu,
        )?;
        let sdpa_params = SdpaParams {
            n_kv_groups: h / kv_h,
            softcap: None,
            softmax_scale: 1. / (d as f32).sqrt(),
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        let full = mask(1, f32::NEG_INFINITY, 0..len)?;
        // label, batch, query rows, mask, dtype, whether fattn takes it, the padded queries to leave out
        let cases = [
            (
                "span, 2d mask",
                1,
                len,
                full.squeeze(0)?.squeeze(0)?,
                DType::BF16,
                true,
                0,
            ),
            (
                "padded batch",
                2,
                len,
                mask(2, f32::MIN, 0..len)?,
                DType::BF16,
                true,
                pad,
            ),
            (
                "prefix-cached suffix",
                2,
                suffix,
                mask(2, f32::MIN, len - suffix..len)?,
                DType::BF16,
                true,
                0,
            ),
            ("key padding, f16", 2, len, key_padding, DType::F16, true, 0),
            (
                "heads broadcast",
                1,
                len,
                full.clone(),
                DType::BF16,
                true,
                0,
            ),
            (
                "per-head mask",
                1,
                len,
                full.repeat((1, h, 1, 1))?,
                DType::BF16,
                false,
                0,
            ),
        ];
        for (label, batch, q_len, mask, dtype, flash, skipped) in cases {
            let rand = |rows, heads| {
                Tensor::randn(0f32, 1., (batch, rows, heads, d), &Device::Cpu)?
                    .to_dtype(dtype)?
                    .to_dtype(DType::F32)?
                    .transpose(1, 2)
            };
            let on_gpu = |t: &Tensor| {
                t.transpose(1, 2)?
                    .contiguous()?
                    .to_device(&dev)?
                    .to_dtype(dtype)?
                    .transpose(1, 2)
            };
            let (q, k, v) = (rand(q_len, h)?, rand(len, kv_h)?, rand(len, kv_h)?);
            let expected = Sdpa.run_attention(
                &q.contiguous()?,
                &k.contiguous()?,
                &v.contiguous()?,
                &AttentionMask::Custom(mask.contiguous()?),
                None,
                &sdpa_params,
            )?;
            let (q, k, v) = (on_gpu(&q)?, on_gpu(&k)?, on_gpu(&v)?);
            let mut gpu_mask = mask.to_device(&dev)?.to_dtype(dtype)?;
            // a mask broadcast over heads keeps a zero stride there, as models build it
            if label == "heads broadcast" {
                gpu_mask = gpu_mask.broadcast_as((1, h, len, len))?;
            }
            assert_eq!(
                masked_flash_attn(&q, &k, &v, &gpu_mask, &sdpa_params)?.is_some(),
                flash,
                "{label}"
            );
            let out = Sdpa
                .run_attention(
                    &q,
                    &k,
                    &v,
                    &AttentionMask::Custom(gpu_mask),
                    None,
                    &sdpa_params,
                )?
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?;
            // padded queries see no key: fattn's rows stay finite, and only the rows a model keeps are compared
            assert!(
                out.flatten_all()?
                    .to_vec1::<f32>()?
                    .iter()
                    .all(|x| x.is_finite()),
                "{label}"
            );
            for b in 0..batch {
                let rows = if b == 0 { 0 } else { skipped };
                let diff = (out.get(b)?.narrow(1, rows, q_len - rows)?
                    - expected.get(b)?.narrow(1, rows, q_len - rows)?)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
                assert!(
                    diff < SINKS_BF16_TOLERANCE,
                    "{label} batch {b}: max abs diff {diff}"
                );
            }
        }
        Ok(())
    }

    // Head-512 maskless GQA decode (q16/kv1, aligned and unaligned KV) and MHA bidirectional prompt (q8/kv8)
    // must hit fattn directly in BF16 and F16 without expanding K/V or falling back to unfused SDPA.
    #[cfg(feature = "cuda")]
    fn head_512_maskless_on_cuda_runs_fattn_and_matches_the_cpu() -> CandleResult<()> {
        crate::skip_without_cuda!();
        let dev = Device::new_cuda(0)?;
        let d = 512;
        let cases = [
            ("decode_aligned", 16, 1, 1, 512),
            ("decode_unaligned", 16, 1, 1, 300),
            ("bidirectional_aligned", 8, 8, 128, 128),
            ("bidirectional_unaligned", 8, 8, 128, 300),
        ];
        for dtype in [DType::BF16, DType::F16] {
            for (label, h, kv_h, q_len, k_len) in cases {
                let rand = |heads, seq| {
                    Tensor::randn(0f32, 0.5, (1, heads, seq, d), &Device::Cpu)?
                        .to_dtype(dtype)?
                        .to_dtype(DType::F32)
                };
                let (q, k, v) = (rand(h, q_len)?, rand(kv_h, k_len)?, rand(kv_h, k_len)?);
                let sdpa_params = SdpaParams {
                    n_kv_groups: h / kv_h,
                    softcap: None,
                    softmax_scale: 1. / (d as f32).sqrt(),
                    sliding_window: None,
                    sinks: None,
                    chunk: None,
                };
                let flash = FlashParams::empty(false);
                let expected = Sdpa.run_attention(
                    &q,
                    &k,
                    &v,
                    &AttentionMask::None,
                    Some(&flash),
                    &sdpa_params,
                )?;
                let on_gpu = |t: &Tensor| t.to_device(&dev)?.to_dtype(dtype);
                let (gq, gk, gv) = (on_gpu(&q)?, on_gpu(&k)?, on_gpu(&v)?);
                assert!(
                    flash_attn(
                        &gq.transpose(1, 2)?,
                        &gk.transpose(1, 2)?,
                        &gv.transpose(1, 2)?,
                        Some(&flash),
                        &sdpa_params,
                    )?
                    .is_some(),
                    "{label} {dtype:?}: fattn declined"
                );
                let out = Sdpa
                    .run_attention(
                        &gq,
                        &gk,
                        &gv,
                        &AttentionMask::None,
                        Some(&flash),
                        &sdpa_params,
                    )?
                    .to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?;
                let diff = (out - &expected)?
                    .abs()?
                    .flatten_all()?
                    .max(0)?
                    .to_scalar::<f32>()?;
                assert!(
                    diff < SINKS_BF16_TOLERANCE,
                    "{label} {dtype:?}: max abs diff {diff}"
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn causal_flash_masks_f32_on_cuda() -> CandleResult<()> {
        crate::skip_without_cuda!();
        let dev = Device::new_cuda(0)?;
        // f32 never takes the flash kernels, so its eager path has to build the causal and window mask
        causal_flash_case(&dev, None)?;
        causal_flash_case(&dev, Some(3))
    }

    #[cfg(feature = "cuda")]
    fn eager_queries_past_their_buffers_start_on_cuda_match_the_cpu() -> CandleResult<()> {
        crate::skip_without_cuda!();
        let dev = Device::new_cuda(0)?;
        inference_quant::cublaslt::maybe_init_cublas_lt_wrapper(dev.clone());
        let (heads, head_dim, held, queries) = (2usize, 8usize, 5usize, 3usize);
        let states = Tensor::randn(0f32, 1f32, (1, heads, held, head_dim), &Device::Cpu)?;
        let k = Tensor::randn(0f32, 1f32, (1, heads, held, head_dim), &Device::Cpu)?;
        let v = Tensor::randn(0f32, 1f32, (1, heads, held, head_dim), &Device::Cpu)?;
        let run = |device: &Device, heads: usize| -> CandleResult<(Tensor, Tensor)> {
            let held_queries = states
                .narrow(1, 0, heads)?
                .contiguous()?
                .to_device(device)?;
            let q = held_queries.narrow(2, held - queries, queries)?;
            let out = Sdpa.run_attention_noflash(
                &q,
                &k.narrow(1, 0, heads)?.contiguous()?.to_device(device)?,
                &v.narrow(1, 0, heads)?.contiguous()?.to_device(device)?,
                None,
                &SdpaParams {
                    n_kv_groups: 1,
                    softcap: None,
                    softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                    sliding_window: None,
                    sinks: None,
                    chunk: None,
                },
                false,
            )?;
            Ok((
                out.to_device(&Device::Cpu)?,
                held_queries.to_device(&Device::Cpu)?,
            ))
        };
        // one head keeps the narrowed queries contiguous, at an offset into their buffer
        for heads in [1, heads] {
            let (out, held_after) = run(&dev, heads)?;
            assert_close(&out, &run(&Device::Cpu, heads)?.0)?;
            assert_close(&held_after, &states.narrow(1, 0, heads)?)?;
        }
        Ok(())
    }

    #[cfg(any(
        feature = "flash-attn-v3",
        all(feature = "cuda", target_family = "unix")
    ))]
    #[test]
    fn sliding_window_capacity_converts_to_left_distance() {
        assert_eq!(sliding_window_left(None), None);
        assert_eq!(sliding_window_left(Some(1)), Some(0));
        assert_eq!(sliding_window_left(Some(4096)), Some(4095));
    }

    #[test]
    fn eager_mask_combines_suffix_causality_and_sliding_capacity() -> CandleResult<()> {
        let mask = eager_attention_mask(3, 8, true, Some(4), DType::F32, &Device::Cpu)?
            .expect("causal sliding mask");
        let mask = mask.to_vec2::<f32>()?;

        for (row, values) in mask.iter().enumerate() {
            let query_pos = row + 5;
            for (key_pos, &value) in values.iter().enumerate() {
                let visible = key_pos <= query_pos && key_pos + 4 > query_pos;
                assert_eq!(value == 0.0, visible);
            }
        }
        Ok(())
    }

    // A single query takes Metal's vector kernel, which has no mask input: a masked one must not reach it
    #[cfg(feature = "metal")]
    #[test]
    fn metal_masked_single_query_matches_cpu() -> CandleResult<()> {
        const KV_LEN: usize = 16;
        const VISIBLE: usize = 4;
        let metal = Device::new_metal(0)?;
        let (q, k, v) = (
            Tensor::randn(0f32, 1f32, (1, 2, 1, 64), &Device::Cpu)?,
            Tensor::randn(0f32, 1f32, (1, 2, KV_LEN, 64), &Device::Cpu)?,
            Tensor::randn(0f32, 1f32, (1, 2, KV_LEN, 64), &Device::Cpu)?,
        );
        let mask = (0..KV_LEN)
            .map(|i| {
                if i + VISIBLE < KV_LEN {
                    f32::NEG_INFINITY
                } else {
                    0.0
                }
            })
            .collect::<Vec<_>>();
        let mask = Tensor::from_vec(mask, (1, 1, 1, KV_LEN), &Device::Cpu)?;
        let params = SdpaParams {
            n_kv_groups: 1,
            softcap: None,
            softmax_scale: 0.125,
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        let run = |device: &Device| -> CandleResult<Tensor> {
            let mask = AttentionMask::Custom(mask.to_device(device)?);
            Sdpa.run_attention(
                &q.to_device(device)?,
                &k.to_device(device)?,
                &v.to_device(device)?,
                &mask,
                None,
                &params,
            )?
            .to_device(&Device::Cpu)
        };
        assert_close(&run(&metal)?, &run(&Device::Cpu)?)
    }

    // The full kernel's F32 tiles outgrow threadgroup memory past 128, where the eager path takes over
    #[cfg(feature = "metal")]
    #[test]
    fn metal_f32_attention_matches_cpu_at_every_head_width() -> CandleResult<()> {
        const HEADS: usize = 4;
        let metal = Device::new_metal(0)?;
        for head_dim in [32, 64, 72, 80, 96, 128, 256, 512] {
            let params = SdpaParams {
                n_kv_groups: 2,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: None,
                sinks: None,
                chunk: None,
            };
            for seq_len in [3, 40] {
                let states =
                    |heads| Tensor::randn(0f32, 1f32, (2, heads, seq_len, head_dim), &Device::Cpu);
                let (q, k, v) = (states(HEADS)?, states(HEADS / 2)?, states(HEADS / 2)?);
                let window = eager_attention_mask(
                    seq_len,
                    seq_len,
                    true,
                    Some(2),
                    DType::F32,
                    &Device::Cpu,
                )?;
                for mask in [None, window] {
                    let run = |device: &Device| -> CandleResult<Tensor> {
                        let mask = mask
                            .as_ref()
                            .map(|mask| mask.to_device(device))
                            .transpose()?;
                        Sdpa.run_attention_noflash(
                            &q.to_device(device)?,
                            &k.to_device(device)?,
                            &v.to_device(device)?,
                            mask.as_ref(),
                            &params,
                            false,
                        )?
                        .to_device(&Device::Cpu)
                    };
                    assert_close(&run(&metal)?, &run(&Device::Cpu)?)?;
                }
            }
        }
        Ok(())
    }

    // the largest distance of a bf16 attention from `softmax(q k^T scale + mask) v` in f64, over one rounding of it
    #[cfg(feature = "metal")]
    fn roundings_off_exact(
        shape: (usize, usize, usize, usize, usize),
        hidden: impl Fn(usize, usize, usize) -> bool,
        metal: &Device,
    ) -> CandleResult<f64> {
        const HEADS: usize = 4;
        const HALF_STEP: f64 = 1.0 / 256.0;
        // f32's own error, mostly in the scores' exponents
        const FLOOR: f64 = 2e-5;
        let (batch, kv_heads, queries, keys, dim) = shape;
        let states = |heads, rows| {
            Tensor::randn(0f32, 1.5, (batch, heads, rows, dim), &Device::Cpu)?.to_dtype(DType::BF16)
        };
        let (q, k, v) = (
            states(HEADS, queries)?,
            states(kv_heads, keys)?,
            states(kv_heads, keys)?,
        );
        let mut bias = Vec::with_capacity(batch * queries * keys);
        for b in 0..batch {
            for query in 0..queries {
                for key in 0..keys {
                    let hides = hidden(b, query, key);
                    bias.push(if hides { f32::NEG_INFINITY } else { 0.0 });
                }
            }
        }
        let bias = Tensor::from_vec(bias, (batch, 1, queries, keys), &Device::Cpu)?;
        let scale = 1.0 / (dim as f32).sqrt();
        let params = SdpaParams {
            n_kv_groups: HEADS / kv_heads,
            softcap: None,
            softmax_scale: scale,
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        let wide = |t: &Tensor| t.to_device(&Device::Cpu)?.to_dtype(DType::F64);
        let repeated = |t: &Tensor| wide(&repeat_kv(t.clone(), HEADS / kv_heads)?);
        let scores = (wide(&q)?.matmul(&repeated(&k)?.t()?)? * f64::from(scale))?;
        let probs =
            inference_tensor::nn::ops::softmax_last_dim(&scores.broadcast_add(&wide(&bias)?)?)?;
        let want = probs.matmul(&repeated(&v)?)?;
        let got = Sdpa.run_attention_noflash(
            &q.to_device(metal)?,
            &k.to_device(metal)?,
            &v.to_device(metal)?,
            Some(&bias.to_dtype(DType::BF16)?.to_device(metal)?),
            &params,
            false,
        )?;
        let allowed = ((want.abs()? * HALF_STEP)? + FLOOR)?;
        (wide(&got)? - want)?
            .abs()?
            .div(&allowed)?
            .max_all()?
            .to_scalar()
    }

    // the kernels of flash_attn.metal: prompts, and one query whose mask hides some keys
    #[cfg(feature = "metal")]
    fn wide_heads_round_once() -> CandleResult<()> {
        const DIM: usize = 512;
        const PAD: usize = 200;
        // one rounding, and the f32 arithmetic before it
        const LIMIT: f64 = 1.02;
        let metal = Device::new_metal(0)?;
        for (batch, kv_heads, queries, keys) in [
            (1, 1, 70, 70),
            (2, 2, 16, 640),
            (1, 4, 40, 8192),
            (1, 1, 1, 300),
            (2, 2, 1, 1030),
            (1, 4, 1, 8192),
        ] {
            let shape = (batch, kv_heads, queries, keys, DIM);
            // causal, and a batch's second row padded on its left
            let hidden = |b: usize, query: usize, key: usize| {
                key + queries > keys + query || (b == 1 && key < PAD)
            };
            let off = roundings_off_exact(shape, hidden, &metal)?;
            assert!(off <= LIMIT, "{shape:?}: {off} roundings");
        }
        Ok(())
    }

    #[cfg(feature = "metal")]
    inference_tensor::gpu_cases!(metal_cases, [wide_heads_round_once]);

    // head 512 in BF16 has kernels of its own: one for a masked query, one for a masked prompt
    #[cfg(feature = "metal")]
    #[test]
    fn metal_masked_head_512_attention_matches_the_cpu() -> CandleResult<()> {
        const HEAD_DIM: usize = 512;
        const HEADS: usize = 4;
        const BATCH: usize = 2;
        // a bf16 rounding of the values and of the output
        const TOLERANCE: f32 = 1.5e-2;
        let metal = Device::new_metal(0)?;
        let params = SdpaParams {
            n_kv_groups: 2,
            softcap: None,
            softmax_scale: 1.0 / (HEAD_DIM as f32).sqrt(),
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        // key counts on and off the kernels' steps of 32 and 64
        for (q_len, k_len) in [(1, 64), (1, 70), (1, 7), (12, 64), (16, 70), (13, 70)] {
            let states = |heads, len| {
                Tensor::randn(0f32, 1f32, (BATCH, heads, len, HEAD_DIM), &Device::Cpu)?
                    .to_dtype(DType::BF16)
            };
            let (q, k, v) = (
                states(HEADS, q_len)?,
                states(HEADS / 2, k_len)?,
                states(HEADS / 2, k_len)?,
            );
            // each sequence of the batch hides other keys
            let mask: Vec<f32> = (0..BATCH * q_len * k_len)
                .map(|i| {
                    let (row, key) = (i / k_len, i % k_len);
                    let hidden = key % (row / q_len + 2) == 1 || key < row / q_len;
                    if hidden { f32::NEG_INFINITY } else { 0. }
                })
                .collect();
            let mask = Tensor::from_vec(mask, (BATCH, 1, q_len, k_len), &Device::Cpu)?;
            let run = |device: &Device, dtype| -> CandleResult<Tensor> {
                let on = |t: &Tensor| t.to_device(device)?.to_dtype(dtype);
                Sdpa.run_attention_noflash(
                    &on(&q)?,
                    &on(&k)?,
                    &on(&v)?,
                    Some(&on(&mask)?),
                    &params,
                    false,
                )?
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)
            };
            let (got, want) = (run(&metal, DType::BF16)?, run(&Device::Cpu, DType::F32)?);
            let off = (got - &want)?.sqr()?.mean_all()?.to_scalar::<f32>()?.sqrt();
            let size = want.sqr()?.mean_all()?.to_scalar::<f32>()?.sqrt();
            assert!(
                off <= TOLERANCE * size,
                "{q_len} queries, {k_len} keys: off by {off} of {size}"
            );
        }
        Ok(())
    }

    #[test]
    fn eager_mask_unit_window_keeps_only_current_token() -> CandleResult<()> {
        let mask = eager_attention_mask(1, 3, true, Some(1), DType::F32, &Device::Cpu)?
            .expect("unit sliding mask");

        assert_eq!(
            mask.flatten_all()?.to_vec1::<f32>()?,
            vec![f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0]
        );
        Ok(())
    }
}
