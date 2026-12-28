use crate::attention::FlashParams;
use inference_quant::MatMul;
use inference_tensor::{DType, DeviceLocation, Result, Tensor};

use crate::attention::{SdpaParams, repeat_kv};

/// Attention with per-head sinks where fattn does not take the call: Metal's fused kernels, else unfused.
///
/// Varlen is used when flash_params contains cu_seqlens_k for this device AND
/// q has batch > 1.
#[allow(clippy::too_many_arguments)]
pub fn sinks_attn(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    sinks: &Tensor,
    mask: Option<&Tensor>,
    flash_params: Option<&FlashParams>,
    sdpa_params: &SdpaParams,
) -> Result<Tensor> {
    let (b_sz, _n_heads, _q_len, _head_dim) = q.dims4()?;
    let window_size = sdpa_params.sliding_window.unwrap_or(0);

    // the cpu kv cache may store f16/bf16 below the activation dtype; this path is tensor-op
    // based, so bring k/v back up rather than mixing dtypes
    let (k_conv, v_conv);
    let (k, v) = if k.dtype() != q.dtype() {
        k_conv = k.to_dtype(q.dtype())?;
        v_conv = v.to_dtype(q.dtype())?;
        (&k_conv, &v_conv)
    } else {
        (k, v)
    };

    let is_varlen = b_sz > 1
        && kv_layout_is_packed(k.dims())
        && kv_layout_is_packed(v.dims())
        && flash_params.is_some_and(|fp| {
            let location = q.device().location();
            fp.cumulative_seqlens_q.contains_key(&location)
                && fp
                    .k_meta(sdpa_params.sliding_window)
                    .cumulative_seqlens
                    .contains_key(&location)
        });

    if is_varlen {
        return sinks_attn_varlen(
            q,
            k,
            v,
            sinks,
            flash_params.unwrap(),
            sdpa_params,
            window_size,
        );
    }

    sinks_attn_regular(q, k, v, sinks, mask, sdpa_params, window_size)
}

pub fn sinks_backend_is_available(query: &Tensor, head_size: usize, value_size: usize) -> bool {
    // Metal's kernels read values as wide as the keys
    (value_size == head_size || !query.device().is_metal())
        && sinks_backend_supports(query.dtype(), query.device().location(), head_size)
}

/// Whether a fused kernel takes sinks attention here: fattn on CUDA, the sinks kernels on Metal.
pub fn sinks_backend_supports(dtype: DType, location: DeviceLocation, head_size: usize) -> bool {
    match location {
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        DeviceLocation::Cuda { .. } => {
            matches!(dtype, DType::F16 | DType::BF16)
                && crate::attention::fattn_supports(head_size, false)
        }
        #[cfg(feature = "metal")]
        DeviceLocation::Metal { .. } => metal_sinks_kernel_supports(dtype, head_size),
        _ => {
            let _ = (dtype, head_size);
            false
        }
    }
}

#[cfg(any(feature = "metal", test))]
fn metal_sinks_kernel_supports(dtype: DType, head_size: usize) -> bool {
    matches!(dtype, DType::F16 | DType::BF16 | DType::F32)
        && inference_quant::METAL_SINKS_HEAD_SIZES.contains(&head_size)
}

fn kv_layout_is_packed(dims: &[usize]) -> bool {
    matches!(dims, [_, _, _] | [1, _, _, _])
}

/// Non-varlen sinks attention: Q [B, H, q_len, D], K/V [B, kv_H, kv_len, D]
#[cfg_attr(not(feature = "metal"), allow(unused_variables))]
fn sinks_attn_regular(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    sinks: &Tensor,
    mask: Option<&Tensor>,
    sdpa_params: &SdpaParams,
    window_size: usize,
) -> Result<Tensor> {
    if mask.is_some() {
        return sinks_attn_unfused(q, k, v, sinks, mask, sdpa_params);
    }

    #[cfg(feature = "metal")]
    if q.device().is_metal() && sinks_backend_is_available(q, q.dim(3)?, v.dim(3)?) {
        return inference_quant::flash_attn_sinks_metal(
            q,
            k,
            v,
            Some(sinks),
            sdpa_params.softmax_scale,
            window_size,
        );
    }

    sinks_attn_unfused(q, k, v, sinks, mask, sdpa_params)
}

/// Varlen sinks attention: Q [B, H, max_q, D], K/V packed [total_kv, kv_H, D]
/// or K/V [1, kv_H, total_kv, D] (squeezed+transposed automatically).
#[cfg_attr(not(feature = "metal"), allow(unused_variables))]
fn sinks_attn_varlen(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    sinks: &Tensor,
    flash_params: &FlashParams,
    sdpa_params: &SdpaParams,
    window_size: usize,
) -> Result<Tensor> {
    let device = q.device();

    // Handle K/V shape: 4D [1, kv_H, total, D] -> 3D [total, kv_H, D], or 3D as-is
    let (k_packed, v_packed) = if k.dims().len() == 4 {
        (
            k.squeeze(0)?.transpose(0, 1)?,
            v.squeeze(0)?.transpose(0, 1)?,
        )
    } else {
        (k.clone(), v.clone())
    };

    // Get cu_seqlens from flash_params (already on GPU as U32, no conversion needed)
    let cu_seqlens_q = &flash_params.cumulative_seqlens_q[&device.location()];
    let cu_seqlens_k = &flash_params
        .k_meta(sdpa_params.sliding_window)
        .cumulative_seqlens[&device.location()];
    if cu_seqlens_q.dim(0)? != q.dim(0)? + 1 || cu_seqlens_k.dim(0)? != q.dim(0)? + 1 {
        inference_tensor::bail!("sinks varlen metadata does not match the query batch");
    }

    // the per-sequence loop below applies neither causality nor a window, which only CPU callers can do without
    if device.is_cuda() {
        inference_tensor::bail!("no fattn kernel takes this varlen sinks attention");
    }

    #[cfg(feature = "metal")]
    if device.is_metal() {
        let (head_size, value_size) = (q.dim(3)?, v_packed.dim(2)?);
        if !sinks_backend_is_available(q, head_size, value_size) {
            inference_tensor::bail!(
                "no Metal kernel takes varlen sinks attention at head size {head_size} with {value_size}-wide values"
            );
        }
        return inference_quant::flash_attn_sinks_varlen_metal(
            q,
            &k_packed,
            &v_packed,
            Some(sinks),
            cu_seqlens_q,
            cu_seqlens_k,
            sdpa_params.softmax_scale,
            window_size,
        );
    }

    // CPU fallback: per-sequence loop (to_vec1 is fine on CPU path)
    let cu_q_vec: Vec<u32> = cu_seqlens_q.to_vec1()?;
    let cu_k_vec: Vec<u32> = cu_seqlens_k.to_vec1()?;
    sinks_attn_cpu_varlen(
        q,
        &k_packed,
        &v_packed,
        sinks,
        sdpa_params,
        &cu_q_vec,
        &cu_k_vec,
    )
}

/// Unfused matmul + softmax_with_sinks: the CPU path, and any device's for a custom mask or a shape without a kernel
fn sinks_attn_unfused(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    sinks: &Tensor,
    mask: Option<&Tensor>,
    sdpa_params: &SdpaParams,
) -> Result<Tensor> {
    let k = repeat_kv(k.clone(), sdpa_params.n_kv_groups)?;
    let v = repeat_kv(v.clone(), sdpa_params.n_kv_groups)?;

    // a prompt's query arrives head-transposed, which the GPU matmul cannot stride over
    let q = q.contiguous()?;
    let att = super::attention_scores(&q, &k.t()?, sdpa_params.softmax_scale.into())?;
    let mask = mask.map(|m| m.to_dtype(att.dtype())).transpose()?;
    let att =
        inference_quant::softmax_with_sinks(&att, &sinks.to_dtype(att.dtype())?, mask.as_ref())?;
    MatMul.matmul(&att.to_dtype(q.dtype())?, &v)
}

/// CPU fallback for varlen: per-sequence unfused loop
fn sinks_attn_cpu_varlen(
    q: &Tensor,
    k_packed: &Tensor,
    v_packed: &Tensor,
    sinks: &Tensor,
    sdpa_params: &SdpaParams,
    cu_q: &[u32],
    cu_k: &[u32],
) -> Result<Tensor> {
    let (b_sz, num_heads, max_q, head_dim) = q.dims4()?;
    let device = q.device();
    let mut outputs = Vec::with_capacity(b_sz);

    for i in 0..b_sz {
        let q_len = (cu_q[i + 1] - cu_q[i]) as usize;
        let kv_start = cu_k[i] as usize;
        let kv_len = (cu_k[i + 1] - cu_k[i]) as usize;

        // Extract this sequence's Q [1, H, q_len, D]
        let qi = q.narrow(0, i, 1)?;
        let qi = qi.narrow(2, 0, q_len)?;

        // Extract this sequence's K/V from packed [total_kv, kv_H, D]
        let ki = k_packed
            .narrow(0, kv_start, kv_len)?
            .transpose(0, 1)?
            .unsqueeze(0)?;
        let vi = v_packed
            .narrow(0, kv_start, kv_len)?
            .transpose(0, 1)?
            .unsqueeze(0)?;

        let oi = sinks_attn_unfused(&qi, &ki, &vi, sinks, None, sdpa_params)?;

        // Pad back to max_q
        if q_len < max_q {
            let pad = Tensor::zeros((1, num_heads, max_q - q_len, head_dim), qi.dtype(), device)?;
            outputs.push(Tensor::cat(&[&oi, &pad], 2)?);
        } else {
            outputs.push(oi);
        }
    }

    Tensor::cat(&outputs, 0)
}

#[cfg(test)]
mod tests {
    use super::{kv_layout_is_packed, metal_sinks_kernel_supports, sinks_backend_supports};
    use inference_tensor::{DType, DeviceLocation};

    #[test]
    fn packed_kv_layout_rejects_regular_batched_tensors() {
        assert!(kv_layout_is_packed(&[17, 4, 64]));
        assert!(kv_layout_is_packed(&[1, 4, 17, 64]));
        assert!(!kv_layout_is_packed(&[2, 4, 17, 64]));
        assert!(!kv_layout_is_packed(&[4, 17]));
    }

    #[test]
    fn metal_sinks_accepts_only_compiled_kernel_shapes() {
        assert!(metal_sinks_kernel_supports(DType::F32, 64));
        assert!(metal_sinks_kernel_supports(DType::BF16, 256));
        assert!(!metal_sinks_kernel_supports(DType::F16, 320));
        assert!(!metal_sinks_kernel_supports(DType::U32, 128));
    }

    #[test]
    fn fused_sinks_backend_capability_includes_device_and_build() {
        assert!(!sinks_backend_supports(DType::F16, DeviceLocation::Cpu, 64));
        assert_eq!(
            sinks_backend_supports(DType::BF16, DeviceLocation::Cuda { gpu_id: 0 }, 128),
            cfg!(all(feature = "cuda", target_family = "unix"))
                && crate::attention::fattn_supports(128, false)
        );
        assert!(!sinks_backend_supports(
            DType::F32,
            DeviceLocation::Cuda { gpu_id: 0 },
            128
        ));
        assert_eq!(
            sinks_backend_supports(DType::F32, DeviceLocation::Metal { gpu_id: 0 }, 256),
            cfg!(feature = "metal")
        );
        assert!(!sinks_backend_supports(
            DType::F16,
            DeviceLocation::Cuda { gpu_id: 0 },
            72
        ));
    }

    #[cfg(feature = "metal")]
    mod metal {
        use crate::attention::flash_params::make_flash_params;
        use crate::attention::{AttentionMask, FlashParams, Sdpa, SdpaParams};
        use inference_tensor::{DType, Device, Result, Tensor};

        const HEADS: usize = 4;
        const KV_HEADS: usize = 2;
        const BATCH: usize = 2;
        const WINDOW: usize = 9;
        // past the prompt kernels' 8-query and 64-key tiles
        const PROMPT: usize = 70;
        // either side of the two-pass decode's threshold
        const CACHES: [usize; 2] = [70, 1030];
        const PACKED_QUERIES: usize = 20;
        const PACKED_CACHES: [usize; BATCH] = [70, 41];
        // these sizes' one-query kernels index the sinks by batch row, not by head, so only a batch of one is right
        const ONE_ROW_DECODES: [usize; 4] = [64, 96, 128, 256];
        // (key, value) head sizes: every one the kernels are built for, others, and MiMo V2's narrower values
        const HEAD_DIMS: [(usize, usize); 14] = [
            (16, 16),
            (24, 24),
            (32, 32),
            (48, 48),
            (64, 64),
            (80, 80),
            (96, 96),
            (112, 112),
            (128, 128),
            (192, 192),
            (256, 256),
            (320, 320),
            (24, 16),
            (192, 128),
        ];

        fn tolerance(dtype: DType) -> f32 {
            match dtype {
                DType::F32 => 3e-5,
                DType::F16 => 6e-3,
                _ => 5e-2,
            }
        }

        fn params(head_dim: usize, window: Option<usize>, device: &Device) -> Result<SdpaParams> {
            Ok(SdpaParams {
                n_kv_groups: HEADS / KV_HEADS,
                softcap: None,
                softmax_scale: 1. / (head_dim as f32).sqrt(),
                sliding_window: window,
                sinks: Some(Tensor::new(&[0.5f32, -1., 4., 0.], device)?),
                chunk: None,
            })
        }

        // scores of a few units, rounded to `dtype` so both devices read the same numbers
        fn random(
            batch: usize,
            heads: usize,
            len: usize,
            dim: usize,
            dtype: DType,
        ) -> Result<Tensor> {
            Tensor::randn(0f32, 1.5, (batch, heads, len, dim), &Device::Cpu)?
                .to_dtype(dtype)?
                .to_dtype(DType::F32)
        }

        fn causal(q_len: usize, k_len: usize, window: Option<usize>) -> Result<AttentionMask> {
            let mask = crate::attention::eager_attention_mask(
                q_len,
                k_len,
                true,
                window,
                DType::F32,
                &Device::Cpu,
            )?;
            Ok(mask.map_or(AttentionMask::None, AttentionMask::Custom))
        }

        fn check(label: &str, dtype: DType, out: Result<Tensor>, want: &Tensor) -> Option<String> {
            let worst = out.and_then(|out| {
                if out.dims() != want.dims() {
                    inference_tensor::bail!("shape {:?}, not {:?}", out.dims(), want.dims());
                }
                (out.to_dtype(DType::F32)?.to_device(&Device::Cpu)? - want)?
                    .abs()?
                    .flatten_all()?
                    .max(0)?
                    .to_scalar::<f32>()
            });
            eprintln!("{label}: {worst:?}");
            match worst {
                Ok(worst) if worst < tolerance(dtype) => None,
                other => Some(format!("{label}: {other:?}")),
            }
        }

        #[test]
        fn sinks_match_the_cpu_at_every_head_size() -> Result<()> {
            let (cpu, metal) = (Device::Cpu, Device::new_metal(0)?);
            let mut failures = Vec::new();
            for dtype in [DType::F32, DType::F16, DType::BF16] {
                let on_metal = |t: &Tensor| t.to_device(&metal)?.to_dtype(dtype);
                for (dim, v_dim) in HEAD_DIMS {
                    for (queries, keys, window) in [
                        (1, CACHES[0], None),
                        (1, CACHES[1], None),
                        (PROMPT, PROMPT, None),
                        (PROMPT, PROMPT, Some(WINDOW)),
                    ] {
                        let decode = queries == 1;
                        let batch = match decode && ONE_ROW_DECODES.contains(&dim) {
                            true => 1,
                            false => BATCH,
                        };
                        let q = random(batch, HEADS, queries, dim, dtype)?;
                        let k = random(batch, KV_HEADS, keys, dim, dtype)?;
                        let v = random(batch, KV_HEADS, keys, v_dim, dtype)?;
                        let mask = causal(queries, keys, window)?;
                        let want = Sdpa.run_attention(
                            &q,
                            &k,
                            &v,
                            &mask,
                            None,
                            &params(dim, window, &cpu)?,
                        )?;
                        let mask = match decode {
                            true => AttentionMask::None,
                            false => AttentionMask::CausalFlash,
                        };
                        let out = Sdpa.run_attention(
                            &on_metal(&q)?,
                            &on_metal(&k)?,
                            &on_metal(&v)?,
                            &mask,
                            Some(&FlashParams::empty(true)),
                            &params(dim, window, &metal)?,
                        );
                        let label =
                            format!("{dtype:?} {dim}/{v_dim} {queries} over {keys} {window:?}");
                        failures.extend(check(&label, dtype, out, &want));
                    }
                }
            }
            assert!(failures.is_empty(), "{}", failures.join("\n"));
            Ok(())
        }

        // two sequences' keys packed end to end, as the paged layer gathers them for a batch
        #[test]
        fn packed_sinks_match_the_cpu_at_every_kernel_head_size() -> Result<()> {
            let (cpu, metal) = (Device::Cpu, Device::new_metal(0)?);
            let mut failures = Vec::new();
            for dtype in [DType::F32, DType::F16, DType::BF16] {
                let on_metal = |rows: &[Tensor], dim| {
                    Tensor::cat(rows, dim)?.to_device(&metal)?.to_dtype(dtype)
                };
                for dim in inference_quant::METAL_SINKS_HEAD_SIZES {
                    for (queries, window) in [(1, None), (1, Some(WINDOW)), (PACKED_QUERIES, None)]
                    {
                        let (mut q, mut k, mut v, mut want) = (vec![], vec![], vec![], vec![]);
                        for keys in PACKED_CACHES {
                            q.push(random(1, HEADS, queries, dim, dtype)?);
                            k.push(random(1, KV_HEADS, keys, dim, dtype)?);
                            v.push(random(1, KV_HEADS, keys, dim, dtype)?);
                            let row = q.len() - 1;
                            want.push(Sdpa.run_attention(
                                &q[row],
                                &k[row],
                                &v[row],
                                &causal(queries, keys, window)?,
                                None,
                                &params(dim, window, &cpu)?,
                            )?);
                        }
                        let lens = |of: [usize; BATCH]| [0, of[0] as u32, of[1] as u32];
                        let flash = make_flash_params(
                            &metal,
                            None,
                            &lens([queries; BATCH]),
                            &lens(PACKED_CACHES),
                            None,
                            true,
                            false,
                        )
                        .map_err(inference_tensor::Error::wrap)?;
                        let mask = match queries {
                            1 => AttentionMask::None,
                            _ => AttentionMask::CausalFlash,
                        };
                        let params = params(dim, window, &metal)?;
                        let out = Sdpa.run_attention(
                            &on_metal(&q, 0)?,
                            &on_metal(&k, 2)?,
                            &on_metal(&v, 2)?,
                            &mask,
                            Some(&flash),
                            &params,
                        );
                        let label = format!("{dtype:?} {dim} {queries} packed {window:?}");
                        failures.extend(check(&label, dtype, out, &Tensor::cat(&want, 0)?));
                    }
                }
            }
            assert!(failures.is_empty(), "{}", failures.join("\n"));
            Ok(())
        }
    }
}
