#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use crate::utils::memory_usage::MemoryUsage;

use inference_quant::MatMul;
use inference_tensor::{DType, Device, Result, Tensor};

use crate::attention::{SdpaParams, chunked_attention};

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

/// `q k_t * scale`, f32 from 16-bit operands: scores rounded to bf16 put ~1% into each exp (5x the fused kernels' error)
pub(crate) fn attention_scores(q: &Tensor, k_t: &Tensor, scale: f64) -> Result<Tensor> {
    if matches!(q.dtype(), DType::BF16 | DType::F16) && k_t.dtype() == q.dtype() {
        q.matmul_f32(k_t)? * scale
    } else {
        MatMul.matmul_affine_mul(q, k_t, scale)
    }
}
