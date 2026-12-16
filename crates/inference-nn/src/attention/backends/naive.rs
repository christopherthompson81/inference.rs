#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use crate::utils::memory_usage::MemoryUsage;

use inference_quant::MatMul;
use inference_tensor::{DType, Device, Result, Tensor};

use crate::attention::{ATTENTION_CHUNK_SIZE, SdpaParams, chunked_attention};

/// Not *really* sure why this is necessary but it is.
pub fn maybe_synchronize(device: &Device) -> Result<()> {
    if matches!(device, Device::Cpu) {
        return Ok(());
    }

    // If less that 4 GB available, synchronize
    #[cfg(target_pointer_width = "64")]
    const FOUR_GIB: usize = 4 * 1024 * 1024 * 1024;
    #[cfg(not(target_pointer_width = "64"))]
    const FOUR_GIB: usize = usize::MAX;
    if MemoryUsage.query(device)?.available() < FOUR_GIB {
        device.synchronize()?;
    }
    Ok(())
}

/// Computes softmax(QK^T*sqrt(d_k))V
pub fn naive_sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    sdpa_params: &SdpaParams,
) -> Result<Tensor> {
    maybe_synchronize(q.device())?;

    // Use chunked attention with a closure that captures the necessary parameters
    chunked_attention(q, k, v, mask, |q_chunk, k, v, mask_chunk| {
        let mut att = attention_scores(q_chunk, &k.t()?, sdpa_params.softmax_scale.into())?;

        if let Some(softcap) = sdpa_params.softcap {
            att = (att / softcap as f64)?;
            att = att.tanh()?;
            att = (att * softcap as f64)?;
        }

        if let Some(mask) = mask_chunk {
            att = att.broadcast_add(&mask.to_dtype(att.dtype())?)?;
        }

        att = inference_tensor::nn::ops::softmax_last_dim(&att)?;
        MatMul.matmul(&att.to_dtype(q_chunk.dtype())?, v)
    })
}

/// [`naive_sdpa`] over grouped-query K/V as stored: each kv head's query heads stack into one matrix of rows, so the
/// cache is read once a kv head rather than copied once a query head. `None` (nothing computed) without grouping,
/// for a mask that differs by batch or head, or for queries that would need chunking.
pub(crate) fn grouped_sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    sdpa_params: &SdpaParams,
) -> Result<Option<Tensor>> {
    let group = sdpa_params.n_kv_groups;
    let (b_sz, heads, seq_len, head_dim) = q.dims4()?;
    let (_, kv_heads, keys, _) = k.dims4()?;
    let v_head_dim = v.dim(3)?;
    if group <= 1 || kv_heads * group != heads || group * seq_len > ATTENTION_CHUNK_SIZE {
        return Ok(None);
    }
    let mask = match mask {
        Some(m) => {
            let rank = m.rank();
            if rank < 2 || m.dims()[..rank - 2].iter().any(|&d| d != 1) {
                return Ok(None);
            }
            Some(m.reshape((m.dim(rank - 2)?, m.dim(rank - 1)?))?)
        }
        None => None,
    };
    // query head h attends kv head h / group, so a kv head's queries are consecutive rows
    let q = q
        .contiguous()?
        .reshape((b_sz, kv_heads, group * seq_len, head_dim))?;
    let mut att = attention_scores(&q, &k.contiguous()?.t()?, sdpa_params.softmax_scale.into())?;
    if let Some(softcap) = sdpa_params.softcap {
        att = ((att / softcap as f64)?.tanh()? * softcap as f64)?;
    }
    if let Some(mask) = mask {
        att = att
            .reshape((b_sz, kv_heads, group, seq_len, keys))?
            .broadcast_add(&mask.to_dtype(att.dtype())?)?
            .reshape((b_sz, kv_heads, group * seq_len, keys))?;
    }
    let att = inference_tensor::nn::ops::softmax_last_dim(&att)?;
    let out = MatMul.matmul(&att.to_dtype(q.dtype())?, &v.contiguous()?)?;
    out.reshape((b_sz, heads, seq_len, v_head_dim)).map(Some)
}

/// `q k_t * scale`, f32 from 16-bit operands: scores rounded to bf16 put ~1% into each exp (5x the fused kernels' error)
pub(crate) fn attention_scores(q: &Tensor, k_t: &Tensor, scale: f64) -> Result<Tensor> {
    if matches!(q.dtype(), DType::BF16 | DType::F16) && k_t.dtype() == q.dtype() {
        q.matmul_f32(k_t)? * scale
    } else {
        MatMul.matmul_affine_mul(q, k_t, scale)
    }
}
