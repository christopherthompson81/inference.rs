#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::{collections::HashMap, sync::Arc};

use inference_quant::{
    LoraExecution, LoraLayerRegistry, LoraLinearSpec, LoraWeights, QuantMethod, QuantMethodConfig,
    ShardedSafeTensors, UnquantLinear, maybe_wrap_dynamic_lora, with_lora_execution,
};
use inference_tensor::nn::Linear;
use inference_tensor::{DType, Device, Tensor};

use super::MergedDenseProjection;

#[cfg(feature = "cuda")]
const CUDA_F32_REL_TOLERANCE: f32 = 1e-5;
#[cfg(feature = "cuda")]
const CUDA_BF16_ABS_TOLERANCE: f32 = 2e-2;
#[cfg(feature = "cuda")]
const CUDA_LOGPROB_REL_TOLERANCE: f32 = 1e-4;

#[cfg(feature = "cuda")]
fn assert_close(actual: f32, expected: f32, relative_tolerance: f32) {
    let tolerance = relative_tolerance * expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected}, got {actual}"
    );
}

#[cfg(feature = "cuda")]
fn topk_sampling_reference(
    logits: &[f32],
    inverse_temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    uniform: f32,
) -> u32 {
    let mut indices = (0..logits.len()).collect::<Vec<_>>();
    indices.sort_unstable_by(|&left, &right| {
        logits[right]
            .partial_cmp(&logits[left])
            .unwrap()
            .then_with(|| left.cmp(&right))
    });
    indices.truncate(top_k.min(logits.len()));

    let scaled_max = logits[indices[0]] * inverse_temperature;
    let mut probabilities = indices
        .iter()
        .map(|&index| (logits[index] * inverse_temperature - scaled_max).exp())
        .collect::<Vec<_>>();
    let denominator = probabilities.iter().sum::<f32>();
    for probability in &mut probabilities {
        *probability /= denominator;
    }
    if top_p > 0.0 && top_p < 1.0 {
        let cutoff = top_p * probabilities.iter().sum::<f32>();
        let mut cumulative = 0.0f32;
        for probability in &mut probabilities {
            if cumulative >= cutoff {
                *probability = 0.0;
            } else {
                cumulative += *probability;
            }
        }
    }
    if min_p > 0.0 && min_p < 1.0 {
        let threshold = probabilities[0] * min_p;
        for probability in &mut probabilities {
            if threshold >= *probability {
                *probability = 0.0;
            }
        }
    }

    let chosen = uniform * probabilities.iter().sum::<f32>();
    let mut cumulative = 0.0f32;
    let mut selected = None;
    for (rank, &probability) in probabilities.iter().enumerate() {
        cumulative += probability;
        if probability > 0.0 {
            selected = Some(rank);
        }
        if cumulative > chosen {
            selected = Some(rank);
            break;
        }
    }
    indices[selected.unwrap()] as u32
}

#[cfg(feature = "cuda")]
fn ranked_topk(packed: Tensor, k: usize) -> super::RankedTopKPackedOutput {
    super::RankedTopKPackedOutput {
        packed,
        k,
        _workspace: Vec::new(),
    }
}

#[cfg(feature = "cuda")]
struct DFlashSelectorReference<'a> {
    packed_topk: &'a [f32],
    hidden: &'a [f32],
    predecessor_codebook: &'a [f32],
    successor_codebook: &'a [f32],
    anchors: &'a [u32],
    positions: usize,
    rank: usize,
    vocab: usize,
    k: usize,
}

#[cfg(feature = "cuda")]
fn dflash_selector_reference(input: DFlashSelectorReference<'_>) -> Vec<u32> {
    let packed_width = 2 * input.k;
    let mut selected = Vec::with_capacity(input.anchors.len() * input.positions);
    for (batch, anchor) in input.anchors.iter().enumerate() {
        let mut predecessor = *anchor as usize;
        for position in 0..input.positions {
            let row = batch * input.positions + position;
            let packed = &input.packed_topk[row * packed_width..(row + 1) * packed_width];
            let hidden = &input.hidden[row * input.rank..(row + 1) * input.rank];
            let pred = &input.predecessor_codebook
                [predecessor * input.rank..(predecessor + 1) * input.rank];
            let mut best_score = f32::NEG_INFINITY;
            let mut best_token = packed[input.k] as u32;
            for candidate_slot in 0..input.k {
                let candidate = packed[input.k + candidate_slot] as usize;
                assert!(candidate < input.vocab);
                let succ =
                    &input.successor_codebook[candidate * input.rank..(candidate + 1) * input.rank];
                let dot = pred
                    .iter()
                    .zip(hidden)
                    .zip(succ)
                    .map(|((pred, hidden), succ)| pred * hidden * succ)
                    .sum::<f32>();
                let score = packed[candidate_slot] + dot;
                if score > best_score {
                    best_score = score;
                    best_token = candidate as u32;
                }
            }
            selected.push(best_token);
            predecessor = best_token as usize;
        }
    }
    selected
}

#[cfg(feature = "cuda")]
fn dflash_sample_selector_reference(
    input: DFlashSelectorReference<'_>,
    inverse_temperatures: &[f32],
    uniforms: &[f32],
    softcap: Option<f32>,
) -> (Vec<u32>, Vec<u32>, Vec<f32>) {
    let packed_width = 2 * input.k;
    let mut selected = Vec::with_capacity(input.anchors.len() * input.positions);
    let mut candidate_ids = Vec::with_capacity(selected.capacity() * input.k);
    let mut candidate_probs = Vec::with_capacity(candidate_ids.capacity());
    for (batch, anchor) in input.anchors.iter().enumerate() {
        let mut predecessor = *anchor as usize;
        for position in 0..input.positions {
            let row = batch * input.positions + position;
            let packed = &input.packed_topk[row * packed_width..(row + 1) * packed_width];
            let hidden = &input.hidden[row * input.rank..(row + 1) * input.rank];
            let pred = &input.predecessor_codebook
                [predecessor * input.rank..(predecessor + 1) * input.rank];
            let mut scores = Vec::with_capacity(input.k);
            for candidate_slot in 0..input.k {
                let candidate = packed[input.k + candidate_slot] as usize;
                let succ =
                    &input.successor_codebook[candidate * input.rank..(candidate + 1) * input.rank];
                let dot = pred
                    .iter()
                    .zip(hidden)
                    .zip(succ)
                    .map(|((pred, hidden), succ)| pred * hidden * succ)
                    .sum::<f32>();
                candidate_ids.push(candidate as u32);
                let score = packed[candidate_slot] + dot;
                scores.push(softcap.map_or(score, |cap| cap * (score / cap).tanh()));
            }

            let inverse_temperature = inverse_temperatures[batch];
            let selected_slot = if inverse_temperature <= 0.0 {
                let mut selected_slot = 0;
                let mut best_score = f32::NEG_INFINITY;
                for (candidate_slot, score) in scores.iter().enumerate() {
                    if *score > best_score {
                        best_score = *score;
                        selected_slot = candidate_slot;
                    }
                }
                candidate_probs.extend((0..input.k).map(|candidate_slot| {
                    if candidate_slot == selected_slot {
                        1.0
                    } else {
                        0.0
                    }
                }));
                selected_slot
            } else {
                let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weights = scores
                    .iter()
                    .map(|score| ((score - max_score) * inverse_temperature).exp())
                    .collect::<Vec<_>>();
                let denominator = weights.iter().sum::<f32>();
                candidate_probs.extend(weights.iter().map(|weight| weight / denominator));
                let target = uniforms[row] * denominator;
                let mut cumulative = 0.0f32;
                weights
                    .iter()
                    .position(|weight| {
                        cumulative += weight;
                        target < cumulative
                    })
                    .unwrap()
            };
            predecessor = packed[input.k + selected_slot] as usize;
            selected.push(predecessor as u32);
        }
    }
    (selected, candidate_ids, candidate_probs)
}

// Speculative verify rows go through the same kernel as one decode row, so a draft never moves the greedy output
#[cfg(feature = "cuda")]
fn cuda_decode_qk_norm_rope_matches_its_verify_rows() -> inference_tensor::Result<()> {
    let dev = Device::new_cuda(0)?;
    let (rows, heads, kv_heads, head_dim, rot) = (3, 4, 2, 64, 16);
    let bf16 = |dims: &[usize]| -> inference_tensor::Result<Tensor> {
        Tensor::randn(0f32, 1., dims, &dev)?.to_dtype(DType::BF16)
    };
    let (q, k) = (
        bf16(&[1, rows, heads, head_dim])?,
        bf16(&[1, rows, kv_heads, head_dim])?,
    );
    let (q_w, k_w) = (bf16(&[head_dim])?, bf16(&[head_dim])?);
    let (cos, sin) = (bf16(&[1, rows, rot])?, bf16(&[1, rows, rot])?);
    let norm_rope = |q: &Tensor, k: &Tensor, cos: &Tensor, sin: &Tensor| {
        crate::layers::qk_rms_norm_mrope_layout(
            &q.transpose(1, 2)?,
            &k.transpose(1, 2)?,
            &q_w,
            &k_w,
            1e-6,
            1e-6,
            cos,
            sin,
            true,
            true,
        )
    };
    let (q_all, k_all) = norm_rope(&q, &k, &cos, &sin)?;
    for r in 0..rows {
        let row = |t: &Tensor| t.narrow(1, r, 1);
        let (q_one, k_one) = norm_rope(&row(&q)?, &row(&k)?, &row(&cos)?, &row(&sin)?)?;
        for (all, one) in [(&q_all, &q_one), (&k_all, &k_one)] {
            let all = all
                .narrow(2, r, 1)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let one = one.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            assert_eq!(all, one, "row {r}");
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
inference_tensor::gpu_cases!(
    cuda_cases,
    [
        cast_then_scale_rms_norms_on_cuda_match_the_composite,
        cuda_decode_qk_norm_rope_matches_its_verify_rows,
        cuda_add_rms_norm_matches_separate_ops,
        cuda_afq_gathers_match_the_exact_products,
        cuda_async_top1_device_and_host_tokens_match,
        cuda_async_top1_marks_nan_token_invalid,
        cuda_async_top1_queues_two_submissions_and_reuses_slots,
        cuda_async_top1_releases_resident_target_before_host_completion,
        cuda_async_top1_resizes_after_completion,
        cuda_batched_categorical_marks_invalid_distribution,
        cuda_batched_categorical_matches_reference_across_chunks,
        cuda_batched_categorical_selects_at_upper_boundary,
        cuda_batched_topk_matches_cpu_with_offsets_and_mixed_temperatures,
        cuda_batched_topk_orders_ties_by_lowest_index,
        cuda_batched_topk_rejects_nan_distribution,
        cuda_batched_topk_workspace_reuses_and_grows,
        cuda_cached_batched_top1_tracks_batch_shape,
        cuda_cached_top1_honors_view_offset,
        cuda_cached_top1_marks_nan_distribution,
        cuda_dflash_sample_selector_caps_the_corrected_scores,
        cuda_dflash_sample_selector_marks_invalid_sampling_params,
        cuda_dflash_sample_selector_matches_sequential_reference,
        cuda_dflash_selector_matches_reference_with_bf16_codebooks,
        cuda_dflash_selector_supports_max_k_and_stable_ties,
        cuda_low_precision_top1_matches_f32_across_ties_and_nonfinite_values,
        cuda_moe_router_with_fewer_experts_than_lanes_picks_only_experts,
        cuda_selective_scan_matches_the_cpu_scan_gathered_and_in_a_pool,
        cuda_chunked_ssd_scan_matches_the_cpu_scan,
        cuda_chunked_ssd_scan_holds_a_steep_decay,
        cuda_checkpoint_nvfp4_experts_keep_each_experts_scale,
        cuda_fp8_checkpoint_linears_keep_e4m3,
        cuda_selective_scan_with_a_per_state_item_matches_the_cpu_scan,
        cuda_rwkv7_wkv_matches_the_cpu_recurrence,
        cuda_rwkv7_fused_time_mix_matches_the_composite,
        cuda_rwkv6_fused_time_mix_matches_the_composite,
        cuda_qrwkv6_fused_time_mix_matches_the_composite,
        cuda_kda_matches_the_composite,
        cuda_mamba_gated_rmsnorm_matches_the_composite,
        cuda_qk_norm_rope_positions_preserves_projection_layout,
        cuda_qk_norm_rope_writes_token_major_from_packed_projection,
        cuda_ranked_topk_cooperative_boundaries_and_fallback_match_cpu,
        cuda_ranked_topk_matches_cpu_across_dtypes_ties_and_offsets,
        cuda_ranked_topk_radix_matches_realistic_vocab_and_cross_chunk_ties,
        cuda_ranked_topk_radix_preserves_special_value_contract,
        cuda_resident_nucleus_sampling_matches_full_vocab_reference,
        cuda_resident_topk_sampling_matches_filtered_reference,
        cuda_resident_topk_sampling_reuses_ring_and_destination,
        cuda_top1_uses_first_maximum_across_lanes_and_chunks,
        cuda_topk_ranks_every_row,
        rms_norm_on_cuda_matches_the_cpu_for_every_rank_and_layout
    ]
);

#[cfg(feature = "cuda")]
fn cuda_add_rms_norm_matches_separate_ops() -> inference_tensor::Result<()> {
    const ROWS: usize = 2;
    const COLS: usize = 16;
    const EPS: f32 = 1e-6;

    let device = Device::new_cuda(0)?;
    let input = Tensor::from_vec(
        (0..ROWS * COLS)
            .map(|index| index as f32 * 0.03125 - 0.4)
            .collect::<Vec<_>>(),
        (ROWS, COLS),
        &device,
    )?
    .to_dtype(DType::BF16)?;
    let residual = Tensor::from_vec(
        (0..ROWS * COLS)
            .map(|index| 0.25 - index as f32 * 0.015625)
            .collect::<Vec<_>>(),
        (ROWS, COLS),
        &device,
    )?
    .to_dtype(DType::BF16)?;
    let weight = Tensor::from_vec(
        (0..COLS)
            .map(|index| 0.75 + index as f32 * 0.01)
            .collect::<Vec<_>>(),
        COLS,
        &device,
    )?
    .to_dtype(DType::BF16)?;

    let expected_sum = (&input + &residual)?;
    let expected_norm = super::rms_norm(&expected_sum.contiguous()?, &weight, EPS)?;
    let (actual_sum, actual_norm) = super::cuda_add_rms_norm(&input, &residual, &weight, EPS)?;

    let expected_sum = expected_sum
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let actual_sum = actual_sum
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert_eq!(actual_sum, expected_sum);

    let expected_norm = expected_norm
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let actual_norm = actual_norm
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    for (actual, expected) in actual_norm.into_iter().zip(expected_norm) {
        assert!((actual - expected).abs() <= CUDA_BF16_ABS_TOLERANCE);
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[allow(clippy::cast_precision_loss)]
fn cuda_qk_norm_rope_writes_token_major_from_packed_projection() -> inference_tensor::Result<()> {
    const BATCH: usize = 2;
    const SEQ_LEN: usize = 3;
    const Q_HEADS: usize = 2;
    const K_HEADS: usize = 1;
    const HEAD_DIM: usize = 8;
    const EPS: f32 = 1e-6;

    let device = Device::new_cuda(0)?;
    let packed_width = (Q_HEADS + K_HEADS + K_HEADS) * HEAD_DIM;
    let packed = Tensor::arange(0f32, (BATCH * SEQ_LEN * packed_width) as f32, &device)?
        .affine(0.003, -0.4)?
        .to_dtype(DType::BF16)?
        .reshape((BATCH, SEQ_LEN, packed_width))?;
    let q = packed
        .narrow(2, 0, Q_HEADS * HEAD_DIM)?
        .reshape((BATCH, SEQ_LEN, Q_HEADS, HEAD_DIM))?
        .transpose(1, 2)?;
    let k = packed
        .narrow(2, Q_HEADS * HEAD_DIM, K_HEADS * HEAD_DIM)?
        .reshape((BATCH, SEQ_LEN, K_HEADS, HEAD_DIM))?
        .transpose(1, 2)?;
    let q_weight = Tensor::arange(0f32, HEAD_DIM as f32, &device)?
        .affine(0.02, 0.8)?
        .to_dtype(DType::BF16)?;
    let k_weight = Tensor::arange(0f32, HEAD_DIM as f32, &device)?
        .affine(-0.015, 1.1)?
        .to_dtype(DType::BF16)?;
    let angles = Tensor::arange(0f32, (BATCH * SEQ_LEN * HEAD_DIM / 2) as f32, &device)?
        .affine(0.01, 0.0)?
        .reshape((BATCH, SEQ_LEN, HEAD_DIM / 2))?;
    let cos = angles.cos()?.to_dtype(DType::BF16)?;
    let sin = angles.sin()?.to_dtype(DType::BF16)?;

    let (expected_q, expected_k) = inference_quant::rotary::apply_rotary_qk_preselected(
        &super::rms_norm(&q.contiguous()?, &q_weight, EPS)?,
        &super::rms_norm(&k.contiguous()?, &k_weight, EPS)?,
        &cos,
        &sin,
        true,
    )?;
    let expected_q = expected_q.transpose(1, 2)?.contiguous()?;
    let expected_k = expected_k.transpose(1, 2)?.contiguous()?;
    let (actual_q, actual_k) = super::try_cuda_qk_rms_norm_rope(
        &q,
        Some(&k),
        &q_weight,
        Some(&k_weight),
        EPS,
        EPS,
        &cos.reshape((BATCH * SEQ_LEN, HEAD_DIM / 2))?,
        &sin.reshape((BATCH * SEQ_LEN, HEAD_DIM / 2))?,
        true,
        super::QkRopeOutputLayout::TokensFirst,
    )?
    .expect("supported CUDA Q/K fusion");
    let actual_k = actual_k.expect("K output");
    assert_eq!(actual_q.dims4()?, (BATCH, SEQ_LEN, Q_HEADS, HEAD_DIM));
    assert_eq!(actual_k.dims4()?, (BATCH, SEQ_LEN, K_HEADS, HEAD_DIM));

    for (actual, expected) in actual_q
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?
        .into_iter()
        .zip(
            expected_q
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
        )
        .chain(
            actual_k
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .zip(
                    expected_k
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?,
                ),
        )
    {
        assert!((actual - expected).abs() <= CUDA_BF16_ABS_TOLERANCE);
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_qk_norm_rope_positions_preserves_projection_layout() -> inference_tensor::Result<()> {
    const BATCH: usize = 2;
    const SEQ_LEN: usize = 3;
    const Q_HEADS: usize = 3;
    const K_HEADS: usize = 2;
    const HEAD_DIM: usize = 64;
    const PADDING_HEADS: usize = 1;
    const CACHE_ROWS: usize = 11;
    const EPS: f32 = 1e-6;
    const BF16_TOLERANCE: f32 = 0.008;
    const F16_TOLERANCE: f32 = 0.001;
    const F32_TOLERANCE: f32 = 1e-5;
    const POSITIONS: [u32; BATCH * SEQ_LEN] = [9, 2, 7, 1, 10, 4];

    let device = Device::new_cuda(0)?;
    let packed_heads = PADDING_HEADS + Q_HEADS + K_HEADS;
    let width = packed_heads * HEAD_DIM;
    let raw = (0..BATCH * SEQ_LEN * width)
        .map(|index| ((index * 29 + index / 7) % 277) as f32 / 71.0 - 1.7)
        .collect::<Vec<_>>();
    for dtype in [DType::BF16, DType::F16, DType::F32] {
        let packed = Tensor::from_vec(
            raw.clone(),
            (BATCH, SEQ_LEN, packed_heads, HEAD_DIM),
            &device,
        )?
        .to_dtype(dtype)?;
        let q = packed.narrow(2, PADDING_HEADS, Q_HEADS)?.transpose(1, 2)?;
        let k = packed
            .narrow(2, PADDING_HEADS + Q_HEADS, K_HEADS)?
            .transpose(1, 2)?;
        for projection in [&q, &k] {
            assert!(projection.storage_and_layout().1.start_offset() > 0);
            assert_eq!(projection.stride()[2], width);
        }
        let weight = Tensor::from_vec(
            (0..HEAD_DIM)
                .map(|index| 0.7 + index as f32 / 211.0)
                .collect::<Vec<_>>(),
            HEAD_DIM,
            &device,
        )?
        .to_dtype(dtype)?;
        let positions = Tensor::new(POSITIONS.as_slice(), &device)?;
        for rot_dim in [HEAD_DIM / 4, HEAD_DIM / 2] {
            let angles = Tensor::from_vec(
                (0..CACHE_ROWS * rot_dim)
                    .map(|index| index as f32 * 0.023)
                    .collect::<Vec<_>>(),
                (CACHE_ROWS, rot_dim),
                &device,
            )?;
            let cos = angles.cos()?.to_dtype(dtype)?;
            let sin = angles.sin()?.to_dtype(dtype)?;
            let values = |tensor: &Tensor| -> inference_tensor::Result<Vec<f32>> {
                tensor
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1()
            };
            let weights = values(&weight)?;
            let cos_values = values(&cos)?;
            let sin_values = values(&sin)?;
            for is_neox in [false, true] {
                let reference = |input: &Tensor| -> inference_tensor::Result<Vec<f32>> {
                    let input_values = values(input)?;
                    let heads = input.dim(1)?;
                    let mut expected = vec![0f32; input_values.len()];
                    for batch in 0..BATCH {
                        for head in 0..heads {
                            for seq in 0..SEQ_LEN {
                                let row = ((batch * heads + head) * SEQ_LEN + seq) * HEAD_DIM;
                                let squares = input_values[row..row + HEAD_DIM]
                                    .iter()
                                    .map(|x| f64::from(*x).powi(2))
                                    .sum::<f64>();
                                let inv_rms =
                                    (squares / HEAD_DIM as f64 + f64::from(EPS)).sqrt().recip();
                                let normalized = (0..HEAD_DIM)
                                    .map(|col| {
                                        f64::from(input_values[row + col])
                                            * inv_rms
                                            * f64::from(weights[col])
                                    })
                                    .collect::<Vec<_>>();
                                for col in 0..HEAD_DIM {
                                    expected[row + col] = normalized[col] as f32;
                                }
                                let cache_row = POSITIONS[batch * SEQ_LEN + seq] as usize * rot_dim;
                                for col in 0..rot_dim {
                                    let (left, right) = if is_neox {
                                        (col, col + rot_dim)
                                    } else {
                                        (2 * col, 2 * col + 1)
                                    };
                                    let c = f64::from(cos_values[cache_row + col]);
                                    let s = f64::from(sin_values[cache_row + col]);
                                    expected[row + left] =
                                        (normalized[left] * c - normalized[right] * s) as f32;
                                    expected[row + right] =
                                        (normalized[right] * c + normalized[left] * s) as f32;
                                }
                            }
                        }
                    }
                    values(
                        &Tensor::from_vec(expected, input.shape(), &Device::Cpu)?
                            .to_dtype(dtype)?,
                    )
                };
                let expected_q = reference(&q)?;
                let expected_k = reference(&k)?;
                for token_major in [false, true] {
                    let q = if token_major {
                        q.clone()
                    } else {
                        q.contiguous()?
                    };
                    let k = if token_major {
                        k.clone()
                    } else {
                        k.contiguous()?
                    };
                    for with_k in [false, true] {
                        let (actual_q, actual_k) = super::try_cuda_qk_rms_norm_rope_positions(
                            &q,
                            with_k.then_some(&k),
                            &weight,
                            with_k.then_some(&weight),
                            EPS,
                            EPS,
                            &cos,
                            &sin,
                            &positions,
                            is_neox,
                        )?
                        .expect("supported CUDA Q/K normalization and RoPE");
                        assert_eq!(actual_q.shape(), q.shape());
                        assert_eq!(actual_k.is_some(), with_k);
                        let outputs = std::iter::once((&actual_q, &expected_q))
                            .chain(actual_k.as_ref().map(|tensor| (tensor, &expected_k)));
                        for (actual, expected) in outputs {
                            if token_major {
                                assert!(actual.transpose(1, 2)?.is_contiguous());
                            } else {
                                assert!(actual.is_contiguous());
                            }
                            let tolerance = match dtype {
                                DType::BF16 => BF16_TOLERANCE,
                                DType::F16 => F16_TOLERANCE,
                                _ => F32_TOLERANCE,
                            };
                            for (index, (actual, expected)) in
                                values(actual)?.into_iter().zip(expected).enumerate()
                            {
                                assert!(
                                    (actual - expected).abs()
                                        <= tolerance * expected.abs().max(1.0),
                                    "{dtype:?} token_major={token_major} neox={is_neox} with_k={with_k} output[{index}]={actual}, expected={expected}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn packed_reference(logits: &[f32], k: usize, inverse_temperature: f32) -> Vec<f32> {
    let mut indices = (0..logits.len()).collect::<Vec<_>>();
    indices.sort_unstable_by(|&lhs, &rhs| logits[rhs].total_cmp(&logits[lhs]));
    indices.truncate(k.min(logits.len()));

    let global_max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) * inverse_temperature;
    let denominator = logits
        .iter()
        .map(|value| (value * inverse_temperature - global_max).exp())
        .sum::<f32>();
    let mut packed = indices
        .iter()
        .map(|&index| logits[index])
        .collect::<Vec<_>>();
    packed.extend(
        indices
            .into_iter()
            .map(|index| f32::from(u16::try_from(index).expect("test vocabulary fits u16"))),
    );
    packed.extend([denominator, global_max]);
    packed
}

#[cfg(feature = "cuda")]
fn categorical_reference(logits: &[f32], inverse_temperature: f32, uniform: f32) -> [f32; 2] {
    let global_max = logits
        .iter()
        .map(|value| value * inverse_temperature)
        .fold(f32::NEG_INFINITY, f32::max);
    let weights = logits
        .iter()
        .map(|value| (value * inverse_temperature - global_max).exp())
        .collect::<Vec<_>>();
    let denominator = weights.iter().sum::<f32>();
    let target = uniform * denominator;
    let mut cumulative = 0.0f32;
    let token = weights
        .iter()
        .position(|weight| {
            cumulative += weight;
            target < cumulative
        })
        .expect("valid categorical distribution");
    [
        f32::from(u16::try_from(token).expect("test vocabulary fits u16")),
        logits[token] * inverse_temperature - global_max - denominator.ln(),
    ]
}

#[test]
fn merged_projection_uses_dynamic_lora_constituents_when_active() -> inference_tensor::Result<()> {
    let registry = Arc::new(LoraLayerRegistry::new());
    let vb = ShardedSafeTensors::wrap(HashMap::<String, Tensor>::new(), DType::F32, Device::Cpu)
        .with_lora_registry(registry.clone());
    let packed_weight = Tensor::new(&[[1f32, 0.], [0., 1.], [1., 1.], [1., -1.]], &Device::Cpu)?;
    let packed = Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
        Linear::new(packed_weight.clone(), None),
    ))?) as Arc<dyn QuantMethod>;
    let gate_view = Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
        Linear::new(packed_weight.narrow(0, 0, 2)?, None),
    ))?) as Arc<dyn QuantMethod>;
    let up_view = Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
        Linear::new(packed_weight.narrow(0, 2, 2)?, None),
    ))?) as Arc<dyn QuantMethod>;
    let gate =
        maybe_wrap_dynamic_lora(&vb.pp("gate"), gate_view, LoraLinearSpec::replicated(2, 2))?;
    let up = maybe_wrap_dynamic_lora(&vb.pp("up"), up_view, LoraLinearSpec::replicated(2, 2))?;
    registry.finalize()?;
    let merged = MergedDenseProjection::from_packed(&inference_quant::PackedColumnParallel {
        packed,
        constituents: vec![gate, up],
        rows_per_rank: vec![2, 2],
    });
    let input = Tensor::new(&[[2f32, 3.]], &Device::Cpu)?;
    let base = merged.forward(&input)?;
    assert_eq!(base[0].to_vec2::<f32>()?, vec![vec![2., 3.]]);
    assert_eq!(base[1].to_vec2::<f32>()?, vec![vec![5., -1.]]);

    let gate_site = registry
        .sites()
        .into_iter()
        .find(|site| site.key().path() == "gate")
        .expect("gate site");
    let mut execution = LoraExecution::new(registry.runtime_id(), vec![Some(0)]);
    execution.insert(
        &gate_site,
        0,
        LoraWeights::new(
            Tensor::new(&[[1f32, 0.]], &Device::Cpu)?,
            Tensor::new(&[[1f32], [0.]], &Device::Cpu)?,
            2.0,
        )?,
    )?;
    let active = with_lora_execution(Some(Arc::new(execution)), || merged.forward(&input))?;
    assert_eq!(active[0].to_vec2::<f32>()?, vec![vec![6., 3.]]);
    assert_eq!(active[1].to_vec2::<f32>()?, vec![vec![5., -1.]]);
    Ok(())
}

#[test]
fn merged_projection_keeps_multirow_gate_up_packed() -> inference_tensor::Result<()> {
    let packed_weight = Tensor::new(&[[1f32, 0.], [0., 1.], [1., 1.], [1., -1.]], &Device::Cpu)?;
    let packed = Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
        Linear::new(packed_weight, None),
    ))?) as Arc<dyn QuantMethod>;
    let dummy = || {
        Arc::new(inference_quant::DummyLayer::placeholder(
            inference_quant::DummyLayerInfo::unknown(),
        )) as Arc<dyn QuantMethod>
    };
    let merged = MergedDenseProjection::from_packed(&inference_quant::PackedLinear {
        packed,
        constituents: vec![dummy(), dummy()],
        rows_per_rank: vec![2, 2],
    });
    let input = Tensor::new(&[[2f32, 3.], [4., 5.]], &Device::Cpu)?;
    let packed_output = merged
        .forward_packed(&input)?
        .expect("inactive constituents keep the packed path");
    assert_eq!(packed_output.dims(), &[2, 4]);
    let actual = super::split_mul_and_act(&packed_output, 2, crate::layers::Activation::Silu)?;
    let gate = packed_output
        .narrow(inference_tensor::D::Minus1, 0, 2)?
        .contiguous()?;
    let up = packed_output
        .narrow(inference_tensor::D::Minus1, 2, 2)?
        .contiguous()?;
    let expected = super::mul_and_act(&gate, &up, crate::layers::Activation::Silu)?;
    assert_eq!(actual.to_vec2::<f32>()?, expected.to_vec2::<f32>()?);
    Ok(())
}

#[test]
fn test_topk() {
    use crate::ops::{TopKLastDimOp, TopKOutput};
    use inference_tensor::Tensor;
    let device = inference_tensor::Device::Cpu;
    //  [[1, 3, 5],
    //   [2, 4, 6]]
    let x = Tensor::arange(1f32, 7f32, &device)
        .unwrap()
        .reshape((3, 2))
        .unwrap()
        .t()
        .unwrap()
        .contiguous()
        .unwrap();
    let TopKOutput { values, indices } = x.topk(2).unwrap();
    assert_eq!(
        x.to_vec2::<f32>().unwrap(),
        vec![vec![1f32, 3f32, 5f32], vec![2f32, 4f32, 6f32]]
    );
    assert_eq!(
        values.to_vec2::<f32>().unwrap(),
        vec![vec![5f32, 3f32], vec![6f32, 4f32]]
    );
    assert_eq!(
        indices.to_vec2::<u32>().unwrap(),
        vec![vec![2u32, 1u32], vec![2u32, 1u32]]
    );
}

#[test]
fn test_repeat_interleave() -> inference_tensor::Result<()> {
    use crate::ops::RepeatInterleaveOp;
    use inference_tensor::{Device, Tensor};

    let input = Tensor::new(
        vec![vec![vec![1f32, 2., 3.], vec![4f32, 5., 6.]]],
        &Device::Cpu,
    )?;

    let repeat_interleaved = input.repeat_interleave(2, 2)?;
    assert_eq!(
        repeat_interleaved.to_vec3::<f32>()?,
        vec![vec![
            vec![1., 1., 2., 2., 3., 3.],
            vec![4., 4., 5., 5., 6., 6.]
        ]]
    );

    Ok(())
}

#[test]
fn test_repeat_interleave_flat() -> inference_tensor::Result<()> {
    use crate::ops::RepeatInterleaveOp;
    use inference_tensor::{Device, Tensor};

    let input = Tensor::new(vec![1., 2., 3., 4.], &Device::Cpu)?;

    let repeat_interleaved = input.repeat_interleave_flat(vec![1u32, 2u32, 3u32, 4u32])?;
    assert_eq!(
        repeat_interleaved.to_vec1::<f64>()?,
        vec![1., 2., 2., 3., 3., 3., 4., 4., 4., 4.]
    );

    Ok(())
}

// the CUDA scan (B and C by group, a state not a whole number of warp lanes) against the CPU scan, on a gathered state
// and on rows of a recurrent pool it updates in place, where a padding slot scores 0 and leaves the pool alone
#[cfg(feature = "cuda")]
fn cuda_selective_scan_matches_the_cpu_scan_gathered_and_in_a_pool() -> inference_tensor::Result<()>
{
    const BATCH: usize = 2;
    const SEQ: usize = 5;
    const HEADS: usize = 4;
    const GROUPS: usize = 2;
    const HEAD_DIM: usize = 8;
    const STATE: usize = 40;
    const POOL_ROWS: usize = 5;
    const SLOTS: [u32; BATCH] = [3, 1];
    const TOLERANCE: f32 = 1e-4;
    let device = Device::new_cuda(0)?;
    let rand = |shape: &[usize]| Tensor::randn(0f32, 0.5, shape, &Device::Cpu);
    let (x, dt, b, c) = (
        rand(&[BATCH, SEQ, HEADS, HEAD_DIM])?,
        rand(&[BATCH, SEQ, HEADS])?,
        rand(&[BATCH, SEQ, GROUPS, STATE])?,
        rand(&[BATCH, SEQ, GROUPS, STATE])?,
    );
    let (a, d, dt_bias) = (
        (rand(&[HEADS])?.abs()? * -1.0)?,
        rand(&[HEADS])?,
        rand(&[HEADS])?,
    );
    let pool = rand(&[POOL_ROWS, HEADS, HEAD_DIM, STATE])?;
    let scan = |on: &Device| -> inference_tensor::Result<[Tensor; 7]> {
        let moved = [&x, &dt, &a, &b, &c, &d, &dt_bias]
            .iter()
            .map(|t| t.to_device(on))
            .collect::<inference_tensor::Result<Vec<_>>>()?;
        Ok(moved.try_into().expect("seven scan inputs"))
    };
    fn inputs(t: &[Tensor; 7]) -> super::SelectiveScan<'_> {
        super::SelectiveScan {
            x: &t[0],
            dt: &t[1],
            a: &t[2],
            b: &t[3],
            c: &t[4],
            d: &t[5],
            dt_bias: &t[6],
            dt_min: 0.0,
            dt_max: f32::MAX,
        }
    }
    let host = scan(&Device::Cpu)?;
    let gathered = Tensor::stack(&SLOTS.map(|s| pool.get(s as usize).unwrap()), 0)?;
    let mut expected_state = gathered.clone();
    let expected = super::selective_scan_cpu(inputs(&host), &mut expected_state)?;

    let on_gpu = scan(&device)?;
    let mut gpu_state = gathered.to_device(&device)?;
    let y = crate::cuda::ssm::selective_scan_cuda(inputs(&on_gpu), &mut gpu_state, None)?;
    let close = |label: &str, actual: &Tensor, expected: &Tensor| -> inference_tensor::Result<()> {
        let error = (actual.to_device(&Device::Cpu)? - expected)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(error < TOLERANCE, "{label}: max error {error}");
        Ok(())
    };
    close("gathered output", &y, &expected)?;
    close("gathered state", &gpu_state, &expected_state)?;

    // the same rows in place in a pool, with a third, padding row
    let padded = |t: &Tensor| -> inference_tensor::Result<Tensor> {
        Tensor::cat(&[t.clone(), t.narrow(0, 0, 1)?], 0)?.to_device(&device)
    };
    let pooled = [&x, &dt, &b, &c]
        .iter()
        .map(|t| padded(t))
        .collect::<inference_tensor::Result<Vec<_>>>()?;
    let mut gpu_pool = pool.to_device(&device)?;
    let slots = Tensor::new(&[SLOTS[0], SLOTS[1], u32::MAX], &device)?;
    let y = crate::cuda::ssm::selective_scan_cuda(
        super::SelectiveScan {
            x: &pooled[0],
            dt: &pooled[1],
            b: &pooled[2],
            c: &pooled[3],
            ..inputs(&on_gpu)
        },
        &mut gpu_pool,
        Some(&slots),
    )?;
    close("pooled output", &y.narrow(0, 0, BATCH)?, &expected)?;
    let padding_row = y.narrow(0, BATCH, 1)?.flatten_all()?.to_vec1::<f32>()?;
    assert!(
        padding_row.iter().all(|&v| v == 0.0),
        "a padding row scores 0"
    );
    let gpu_pool = gpu_pool.to_device(&Device::Cpu)?;
    for row in 0..POOL_ROWS {
        let want = match SLOTS.iter().position(|&s| s as usize == row) {
            Some(i) => expected_state.get(i)?,
            None => pool.get(row)?,
        };
        close(&format!("pool row {row}"), &gpu_pool.get(row)?, &want)?;
    }
    Ok(())
}

// a prompt long enough for the chunked SSD path (two windows, a part chunk, groups of 3 heads, the dt clamp) against
// the CPU scan
#[cfg(feature = "cuda")]
fn cuda_chunked_ssd_scan_matches_the_cpu_scan() -> inference_tensor::Result<()> {
    const BATCH: usize = 2;
    const SEQ: usize = 700;
    const HEADS: usize = 6;
    const GROUPS: usize = 2;
    const HEAD_DIM: usize = 16;
    const STATE: usize = 32;
    const DT_RANGE: [f32; 2] = [0.01, 1.5];
    // the matmuls run on TF32 tensor cores (10-bit mantissa)
    const TOLERANCE: f32 = 2e-3;
    let device = Device::new_cuda(0)?;
    let rand = |shape: &[usize]| Tensor::randn(0f32, 0.5, shape, &Device::Cpu);
    let host = [
        rand(&[BATCH, SEQ, HEADS, HEAD_DIM])?,
        rand(&[BATCH, SEQ, HEADS])?,
        (rand(&[HEADS])?.abs()? * -1.0)?,
        rand(&[BATCH, SEQ, GROUPS, STATE])?,
        rand(&[BATCH, SEQ, GROUPS, STATE])?,
        rand(&[HEADS])?,
        rand(&[HEADS])?,
    ];
    let state = rand(&[BATCH, HEADS, HEAD_DIM, STATE])?;
    let gpu = host
        .iter()
        .map(|t| t.to_device(&device))
        .collect::<inference_tensor::Result<Vec<_>>>()?;
    fn inputs(t: &[Tensor]) -> super::SelectiveScan<'_> {
        super::SelectiveScan {
            x: &t[0],
            dt: &t[1],
            a: &t[2],
            b: &t[3],
            c: &t[4],
            d: &t[5],
            dt_bias: &t[6],
            dt_min: DT_RANGE[0],
            dt_max: DT_RANGE[1],
        }
    }
    let mut expected_state = state.clone();
    let expected = super::selective_scan_cpu(inputs(&host), &mut expected_state)?;
    let mut gpu_state = state.to_device(&device)?;
    let y = crate::cuda::ssm::selective_scan_cuda(inputs(&gpu), &mut gpu_state, None)?;
    for (label, actual, expected) in [
        ("output", &y, &expected),
        ("state", &gpu_state, &expected_state),
    ] {
        let error = (actual.to_device(&Device::Cpu)? - expected)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        let scale = expected.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            error < TOLERANCE * scale,
            "{label}: max error {error} at scale {scale}"
        );
    }
    Ok(())
}

// Falcon-H1's steepest heads (A near -1e8) with near-zero steps between ordinary ones: the chunk's prefix sums round
// a later position a few ulp under an earlier one, which must not turn into exp of a positive exponent
#[cfg(feature = "cuda")]
fn cuda_chunked_ssd_scan_holds_a_steep_decay() -> inference_tensor::Result<()> {
    const SEQ: usize = 300;
    const HEADS: usize = 4;
    const HEAD_DIM: usize = 16;
    const STATE: usize = 32;
    const STEEP: [f32; HEADS] = [-2.0e8, -2.4e6, -80.0, -0.5];
    // every other step's softplus about 1e-13, the rest random around 3 so the prefix sums round
    const TINY_DT: f32 = -30.0;
    const TOLERANCE: f32 = 2e-3;
    let device = Device::new_cuda(0)?;
    let rand = |shape: &[usize]| Tensor::randn(0f32, 0.5, shape, &Device::Cpu);
    let ordinary = Tensor::rand(1f32, 5.0, SEQ * HEADS, &Device::Cpu)?.to_vec1::<f32>()?;
    let dt = ordinary
        .into_iter()
        .enumerate()
        .map(|(i, raw)| {
            if (i / HEADS).is_multiple_of(2) {
                TINY_DT
            } else {
                raw
            }
        })
        .collect::<Vec<_>>();
    let host = [
        rand(&[1, SEQ, HEADS, HEAD_DIM])?,
        Tensor::from_vec(dt, (1, SEQ, HEADS), &Device::Cpu)?,
        Tensor::new(&STEEP, &Device::Cpu)?,
        rand(&[1, SEQ, 1, STATE])?,
        rand(&[1, SEQ, 1, STATE])?,
        rand(&[HEADS])?,
        Tensor::zeros(HEADS, DType::F32, &Device::Cpu)?,
    ];
    let state = rand(&[1, HEADS, HEAD_DIM, STATE])?;
    let gpu = host
        .iter()
        .map(|t| t.to_device(&device))
        .collect::<inference_tensor::Result<Vec<_>>>()?;
    fn inputs(t: &[Tensor]) -> super::SelectiveScan<'_> {
        super::SelectiveScan {
            x: &t[0],
            dt: &t[1],
            a: &t[2],
            b: &t[3],
            c: &t[4],
            d: &t[5],
            dt_bias: &t[6],
            dt_min: 0.0,
            dt_max: f32::INFINITY,
        }
    }
    let mut expected_state = state.clone();
    let expected = super::selective_scan_cpu(inputs(&host), &mut expected_state)?;
    let mut gpu_state = state.to_device(&device)?;
    let y = crate::cuda::ssm::selective_scan_cuda(inputs(&gpu), &mut gpu_state, None)?;
    for (label, actual, expected) in [
        ("output", &y, &expected),
        ("state", &gpu_state, &expected_state),
    ] {
        let actual = actual.to_device(&Device::Cpu)?;
        let sum = actual.sum_all()?.to_scalar::<f32>()?;
        assert!(sum.is_finite(), "{label} is not finite");
        let error = (actual - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
        let scale = expected.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            error < TOLERANCE * scale,
            "{label}: max error {error} at scale {scale}"
        );
    }
    Ok(())
}

// Mamba 1's A, one per (channel, state item): a prompt past the chunked scan's threshold takes a sequential kernel, the
// thread-per-channel one at 16 state items (a part block of channels), the warp-per-channel one at others
#[cfg(feature = "cuda")]
fn cuda_selective_scan_with_a_per_state_item_matches_the_cpu_scan() -> inference_tensor::Result<()>
{
    const SEQ: usize = 300;
    const CHANNELS: usize = 96;
    const STATES: [usize; 2] = [16, 24];
    const TOLERANCE: f32 = 1e-4;
    let device = Device::new_cuda(0)?;
    let rand = |shape: &[usize]| Tensor::randn(0f32, 0.5, shape, &Device::Cpu);
    for state_size in STATES {
        let host = [
            rand(&[1, SEQ, CHANNELS, 1])?,
            rand(&[1, SEQ, CHANNELS])?,
            (rand(&[CHANNELS, state_size])?.abs()? * -1.0)?,
            rand(&[1, SEQ, 1, state_size])?,
            rand(&[1, SEQ, 1, state_size])?,
            rand(&[CHANNELS])?,
            rand(&[CHANNELS])?,
        ];
        let state = rand(&[1, CHANNELS, 1, state_size])?;
        let gpu = host
            .iter()
            .map(|t| t.to_device(&device))
            .collect::<inference_tensor::Result<Vec<_>>>()?;
        fn inputs(t: &[Tensor]) -> super::SelectiveScan<'_> {
            super::SelectiveScan {
                x: &t[0],
                dt: &t[1],
                a: &t[2],
                b: &t[3],
                c: &t[4],
                d: &t[5],
                dt_bias: &t[6],
                dt_min: 0.0,
                dt_max: f32::INFINITY,
            }
        }
        let mut expected_state = state.clone();
        let expected = super::selective_scan_cpu(inputs(&host), &mut expected_state)?;
        let mut gpu_state = state.to_device(&device)?;
        let y = crate::cuda::ssm::selective_scan_cuda(inputs(&gpu), &mut gpu_state, None)?;
        for (label, actual, expected) in [
            ("output", &y, &expected),
            ("state", &gpu_state, &expected_state),
        ] {
            let error = (actual.to_device(&Device::Cpu)? - expected)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            let scale = expected.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(
                error < TOLERANCE * scale,
                "{state_size} items, {label}: max error {error} at scale {scale}"
            );
        }
    }
    Ok(())
}

// RWKV-7's WKV recurrence: the CUDA kernel (a thread per value row) against the CPU op, two sequences of 40 steps
#[cfg(feature = "cuda")]
fn cuda_rwkv7_wkv_matches_the_cpu_recurrence() -> inference_tensor::Result<()> {
    const B: usize = 2;
    const T: usize = 40;
    const H: usize = 3;
    const N: usize = 64;
    const TOLERANCE: f32 = 1e-4;
    let device = Device::new_cuda(0)?;
    let rand = |shape: &[usize]| Tensor::randn(0f32, 0.3, shape, &Device::Cpu);
    let mut host = Vec::new();
    for i in 0..6 {
        let t = rand(&[B, T, H, N])?;
        // the decay in (0, 1)
        host.push(if i == 1 { t.abs()?.neg()?.exp()? } else { t });
    }
    let state = rand(&[B, H, N, N])?;
    let gpu = host
        .iter()
        .map(|t| t.to_device(&device))
        .collect::<inference_tensor::Result<Vec<_>>>()?;
    fn view(t: &[Tensor]) -> super::Wkv7<'_> {
        super::Wkv7 {
            r: &t[0],
            w: &t[1],
            k: &t[2],
            v: &t[3],
            a: &t[4],
            b: &t[5],
        }
    }
    let cpu_state = state.copy()?;
    let expected = super::rwkv7_wkv(view(&host), &cpu_state)?;
    let gpu_state = state.to_device(&device)?;
    let y = super::rwkv7_wkv(view(&gpu), &gpu_state)?;
    for (label, actual, expected) in [("output", &y, &expected), ("state", &gpu_state, &cpu_state)]
    {
        let error = (actual.to_device(&Device::Cpu)? - expected)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        let scale = expected.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            error < TOLERANCE * scale.max(1.0),
            "{label}: max error {error} at scale {scale}"
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_rwkv7_fused_time_mix_matches_the_composite() -> inference_tensor::Result<()> {
    rwkv7_fused_time_mix_matches_the_composite(&Device::new_cuda(0)?)
}

// each test process builds every pipeline, so these share one
inference_tensor::gpu_cases!(
    vulkan_cases,
    [
        vulkan_rwkv7_fused_time_mix_matches_the_composite,
        vulkan_rwkv6_fused_time_mix_matches_the_composite,
        vulkan_qrwkv6_fused_time_mix_matches_the_composite,
        vulkan_kda_matches_the_composite,
        vulkan_rope_matches_the_cpu_kernel,
        vulkan_fused_glu_matches_the_cpu,
        vulkan_add_rms_norm_matches_the_cpu,
        vulkan_residual_then_rms_norm_matches_the_cpu,
        vulkan_qkv_norm_rope_matches_the_cpu,
        vulkan_fp8_checkpoint_linears_keep_e4m3,
        vulkan_isq_mxfp4_runs_on_the_device_and_round_trips_uqff,
        vulkan_afq_linears_match_the_cpu,
        vulkan_afq_gathers_match_the_exact_products,
        vulkan_bnb_dequantization_matches_the_cpu,
        vulkan_hqq_codes_match_the_cpu,
        vulkan_fp8_kernels_decode_every_e4m3_value,
        vulkan_raw_gguf_matmuls_match_the_dequantized_weight,
        vulkan_checkpoint_nvfp4_experts_keep_each_experts_scale,
    ]
);

// Metal has no such kernels: the host path reads its tensors and writes the state back
#[cfg(feature = "metal")]
#[test]
fn metal_recurrences_match_the_host() -> inference_tensor::Result<()> {
    let metal = Device::new_metal(0)?;
    rwkv7_fused_time_mix_matches_the_composite(&metal)?;
    rwkv6_fused_time_mix_matches_the_composite(&metal)?;
    qrwkv6_fused_time_mix_matches_the_composite(&metal)?;
    kda_matches_the_composite(&metal)
}

fn vulkan_rwkv7_fused_time_mix_matches_the_composite() -> inference_tensor::Result<()> {
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    rwkv7_fused_time_mix_matches_the_composite(&vk)?;
    no_host_time_mix();
    Ok(())
}

// the time-mixes ran their kernels: the host path's state write took no round trip
fn no_host_time_mix() {
    let host = inference_tensor::vulkan::cpu_fallbacks()
        .into_iter()
        .filter(|f| f.op == super::rwkv::STATE_WRITE)
        .collect::<Vec<_>>();
    assert!(host.is_empty(), "the time-mix ran on the host: {host:?}");
}

// the activations' dtypes the RWKV time-mix kernels take, and their tolerances against the composite on the same values
const RWKV_DTYPES: [(DType, f32); 3] =
    [(DType::F32, 1e-4), (DType::BF16, 2e-2), (DType::F16, 4e-3)];

// a device result within `tolerance` of the host's, relative to the host's largest magnitude (at least 1)
fn rwkv_close(
    label: &str,
    actual: &Tensor,
    expected: &Tensor,
    tolerance: f32,
) -> inference_tensor::Result<()> {
    let f32 = |t: &Tensor| t.to_device(&Device::Cpu)?.to_dtype(DType::F32);
    let expected = f32(expected)?;
    let error = (f32(actual)? - &expected)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    let scale = expected.abs()?.max_all()?.to_scalar::<f32>()?;
    assert!(
        error < tolerance * scale.max(1.0),
        "{label}: max error {error} at scale {scale}"
    );
    Ok(())
}

// the fused token shift and time-mix kernels against the CPU composites, the time-mix with and without the value mix
// and in ARWKV's form (no gate, no group norm), over two sequences of 30 steps in each activation dtype
fn rwkv7_fused_time_mix_matches_the_composite(device: &Device) -> inference_tensor::Result<()> {
    const B: usize = 2;
    const T: usize = 30;
    const H: usize = 2;
    const N: usize = 64;
    const C: usize = H * N;
    const MIXES: usize = 6;
    const NORM_EPS: f64 = 64e-5;
    let rand = |shape: &[usize]| Tensor::randn(0f32, 0.5, shape, &Device::Cpu);
    let gpu = |t: &[Tensor]| {
        t.iter()
            .map(|t| t.to_device(device))
            .collect::<inference_tensor::Result<Vec<_>>>()
    };
    let (x, last, mixes) = (rand(&[B, T, C])?, rand(&[B, C])?, rand(&[MIXES, C])?);
    let (want_mixed, want_last) = super::rwkv_token_shift(&x, &last, &mixes, None)?;
    let (mixed, new_last) = super::rwkv_token_shift(
        &x.to_device(device)?,
        &last.to_device(device)?,
        &mixes.to_device(device)?,
        None,
    )?;
    rwkv_close("token shift", &mixed, &want_mixed, RWKV_DTYPES[0].1)?;
    rwkv_close("last token", &new_last, &want_last, RWKV_DTYPES[0].1)?;

    let vectors = (0..5)
        .map(|_| rand(&[C]))
        .collect::<inference_tensor::Result<Vec<_>>>()?;
    let state = rand(&[B, H, N, N])?;
    for (dtype, tolerance) in RWKV_DTYPES {
        let inputs = (0..8)
            .map(|_| rand(&[B, T, C])?.to_dtype(dtype))
            .collect::<inference_tensor::Result<Vec<_>>>()?;
        for (with_mix, gated) in [(false, true), (true, true), (true, false)] {
            fn view<'a>(
                t: &'a [Tensor],
                v: &'a [Tensor],
                with_mix: bool,
                gated: bool,
            ) -> super::TimeMix7<'a> {
                super::TimeMix7 {
                    r: &t[0],
                    w: &t[1],
                    k: &t[2],
                    v: &t[3],
                    a: &t[4],
                    g: gated.then_some(&t[5]),
                    v_mix: with_mix.then_some((&t[6], &t[7])),
                    k_k: &v[0],
                    k_a: &v[1],
                    r_k: &v[2],
                    norm: gated.then_some((&v[3], &v[4])),
                    norm_eps: NORM_EPS,
                    heads: H,
                    head_dim: N,
                }
            }
            let cpu_state = state.copy()?;
            let expected =
                super::rwkv7_time_mix(view(&inputs, &vectors, with_mix, gated), &cpu_state)?;
            let (gpu_inputs, gpu_vectors) = (gpu(&inputs)?, gpu(&vectors)?);
            let gpu_state = state.to_device(device)?;
            let y = super::rwkv7_time_mix(
                view(&gpu_inputs, &gpu_vectors, with_mix, gated),
                &gpu_state,
            )?;
            let case = format!("{dtype:?}, value mix {with_mix}, gated {gated}");
            rwkv_close(&format!("time-mix ({case})"), &y, &expected, tolerance)?;
            rwkv_close(
                &format!("state ({case})"),
                &gpu_state,
                &cpu_state,
                RWKV_DTYPES[0].1,
            )?;
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_rwkv6_fused_time_mix_matches_the_composite() -> inference_tensor::Result<()> {
    rwkv6_fused_time_mix_matches_the_composite(&Device::new_cuda(0)?)
}

fn vulkan_rwkv6_fused_time_mix_matches_the_composite() -> inference_tensor::Result<()> {
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    rwkv6_fused_time_mix_matches_the_composite(&vk)?;
    no_host_time_mix();
    Ok(())
}

// RWKV-6: the fused time-mix kernel (a thread per value column) and the token shift with data-dependent offsets
// against the CPU composites, two sequences of 30 steps in each activation dtype
fn rwkv6_fused_time_mix_matches_the_composite(device: &Device) -> inference_tensor::Result<()> {
    const B: usize = 2;
    const T: usize = 30;
    const H: usize = 2;
    const N: usize = 64;
    const C: usize = H * N;
    const MIXES: usize = 5;
    const NORM_EPS: f64 = 64e-5;
    let rand = |shape: &[usize]| Tensor::randn(0f32, 0.5, shape, &Device::Cpu);
    let (x, last, mixes, extra) = (
        rand(&[B, T, C])?,
        rand(&[B, C])?,
        rand(&[MIXES, C])?,
        rand(&[MIXES, B, T, C])?,
    );
    let (want, _) = super::rwkv_token_shift(&x, &last, &mixes, Some(&extra))?;
    let gpu = |t: &Tensor| t.to_device(device);
    let (mixed, _) =
        super::rwkv_token_shift(&gpu(&x)?, &gpu(&last)?, &gpu(&mixes)?, Some(&gpu(&extra)?))?;
    rwkv_close("token shift with offsets", &mixed, &want, RWKV_DTYPES[0].1)?;

    let vectors = (0..3)
        .map(|_| rand(&[C]))
        .collect::<inference_tensor::Result<Vec<_>>>()?;
    let state = rand(&[B, H, N, N])?;
    fn view<'a>(t: &'a [Tensor], v: &'a [Tensor]) -> super::TimeMix6<'a> {
        super::TimeMix6 {
            r: &t[0],
            k: &t[1],
            v: &t[2],
            w: &t[3],
            g: &t[4],
            u: &v[0],
            norm_w: &v[1],
            norm_b: &v[2],
            norm_eps: NORM_EPS,
            heads: H,
            head_dim: N,
        }
    }
    let all = |t: &[Tensor]| {
        t.iter()
            .map(|t| t.to_device(device))
            .collect::<inference_tensor::Result<Vec<_>>>()
    };
    for (dtype, tolerance) in RWKV_DTYPES {
        let inputs = (0..5)
            .map(|_| rand(&[B, T, C])?.to_dtype(dtype))
            .collect::<inference_tensor::Result<Vec<_>>>()?;
        let cpu_state = state.copy()?;
        let expected = super::rwkv6_time_mix(view(&inputs, &vectors), &cpu_state)?;
        let (gpu_inputs, gpu_vectors) = (all(&inputs)?, all(&vectors)?);
        let gpu_state = state.to_device(device)?;
        let y = super::rwkv6_time_mix(view(&gpu_inputs, &gpu_vectors), &gpu_state)?;
        rwkv_close(
            &format!("rwkv6 time-mix {dtype:?}"),
            &y,
            &expected,
            tolerance,
        )?;
        rwkv_close(
            &format!("rwkv6 state {dtype:?}"),
            &gpu_state,
            &cpu_state,
            RWKV_DTYPES[0].1,
        )?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_qrwkv6_fused_time_mix_matches_the_composite() -> inference_tensor::Result<()> {
    qrwkv6_fused_time_mix_matches_the_composite(&Device::new_cuda(0)?)
}

fn vulkan_qrwkv6_fused_time_mix_matches_the_composite() -> inference_tensor::Result<()> {
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    qrwkv6_fused_time_mix_matches_the_composite(&vk)?;
    no_host_time_mix();
    Ok(())
}

// QRWKV6's GLA kernel against the CPU composite at both head sizes, four heads over two key/value heads, decays that
// reach the clamp, in each activation dtype
fn qrwkv6_fused_time_mix_matches_the_composite(device: &Device) -> inference_tensor::Result<()> {
    const B: usize = 2;
    const T: usize = 30;
    const H: usize = 4;
    const KV: usize = 2;
    for (dtype, tolerance) in RWKV_DTYPES {
        for n in [64, 128] {
            let rand = |shape: &[usize], std: f32| {
                Tensor::randn(0f32, std, shape, &Device::Cpu)?.to_dtype(dtype)
            };
            let (r, k, v, g) = (
                rand(&[B, T, H * n], 0.5)?,
                rand(&[B, T, KV * n], 0.5)?,
                rand(&[B, T, KV * n], 0.5)?,
                rand(&[B, T, H * n], 1.0)?,
            );
            let w = rand(&[B, T, H * n], 1.5)?;
            let state = Tensor::randn(0f32, 0.5, &[B, H, n, n], &Device::Cpu)?;
            fn view<'a>(t: [&'a Tensor; 5], n: usize) -> super::TimeMixQrwkv6<'a> {
                super::TimeMixQrwkv6 {
                    r: t[0],
                    k: t[1],
                    v: t[2],
                    w: t[3],
                    g: t[4],
                    heads: H,
                    kv_heads: KV,
                    head_dim: n,
                }
            }
            let cpu_state = state.copy()?;
            let expected = super::qrwkv6_time_mix(view([&r, &k, &v, &w, &g], n), &cpu_state)?;
            let gpu = [&r, &k, &v, &w, &g].map(|t| t.to_device(device).unwrap());
            let gpu_state = state.to_device(device)?;
            let y = super::qrwkv6_time_mix(
                view([&gpu[0], &gpu[1], &gpu[2], &gpu[3], &gpu[4]], n),
                &gpu_state,
            )?;
            let case = format!("{dtype:?} at head size {n}");
            rwkv_close(&format!("qrwkv6 output {case}"), &y, &expected, tolerance)?;
            rwkv_close(
                &format!("qrwkv6 state {case}"),
                &gpu_state,
                &cpu_state,
                RWKV_DTYPES[0].1,
            )?;
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_kda_matches_the_composite() -> inference_tensor::Result<()> {
    kda_matches_the_composite(&Device::new_cuda(0)?)
}

fn vulkan_kda_matches_the_composite() -> inference_tensor::Result<()> {
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    kda_matches_the_composite(&vk)
}

// KDA's kernel against the CPU composite at both head sizes: two sequences of 30 steps whose states are rows 2 and 0
// of a three-row pool, as the hybrid cache's checkout hands them over
fn kda_matches_the_composite(device: &Device) -> inference_tensor::Result<()> {
    const B: usize = 2;
    const T: usize = 30;
    const H: usize = 2;
    const POOL: usize = 3;
    const NORM_EPS: f64 = 1e-5;
    const TOLERANCE: f32 = 1e-4;
    for n in [64, 128] {
        for gate_lower_bound in [None, Some(-5.0)] {
            let rand = |shape: &[usize], std: f32| Tensor::randn(0f32, std, shape, &Device::Cpu);
            let inputs = [0, 1, 2, 3, 4]
                .map(|i| rand(&[B, T, H * n], if i == 3 { 2.0 } else { 0.5 }).unwrap());
            let b = rand(&[B, T, H], 1.0)?;
            let (dt_bias, a_log, norm_w) =
                (rand(&[H * n], 0.5)?, rand(&[H], 0.5)?, rand(&[n], 0.5)?);
            let state = rand(&[POOL, H, n, n], 0.5)?;
            let slots = Tensor::new(&[2u32, 0], &Device::Cpu)?;
            let run = |device: &Device| -> inference_tensor::Result<(Tensor, Tensor)> {
                let on = |t: &Tensor| t.to_device(device);
                let [q, k, v, f, gate] = inputs.each_ref().map(|t| on(t).unwrap());
                let (b, dt_bias, a_log, norm_w) =
                    (on(&b)?, on(&dt_bias)?, on(&a_log)?, on(&norm_w)?);
                let (state, slots) = (on(&state)?.copy()?, on(&slots)?);
                let y = super::kda(
                    super::Kda {
                        q: &q,
                        k: &k,
                        v: &v,
                        f: &f,
                        gate: &gate,
                        b: &b,
                        dt_bias: &dt_bias,
                        a_log: &a_log,
                        norm_w: &norm_w,
                        norm_eps: NORM_EPS,
                        heads: H,
                        head_dim: n,
                        slots: Some(&slots),
                        gate_lower_bound,
                    },
                    &state,
                )?;
                Ok((y.to_device(&Device::Cpu)?, state.to_device(&Device::Cpu)?))
            };
            let (want_y, want_state) = run(&Device::Cpu)?;
            let (y, gpu_state) = run(device)?;
            for (label, actual, want) in
                [("output", &y, &want_y), ("state", &gpu_state, &want_state)]
            {
                let error = (actual - want)?.abs()?.max_all()?.to_scalar::<f32>()?;
                let scale = want.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(
                    error < TOLERANCE * scale.max(1.0),
                    "kda {label} at head size {n} lb={gate_lower_bound:?}: max error {error} at scale {scale}"
                );
            }
            // the pool row no sequence names stays as it was
            let untouched = (gpu_state.get(1)? - state.get(1)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert_eq!(untouched, 0.0, "kda wrote pool row 1 at head size {n}");
        }
    }
    Ok(())
}

// the gate a slice of a wider bf16 projection, as Mamba's in_proj output is
#[cfg(feature = "cuda")]
fn cuda_mamba_gated_rmsnorm_matches_the_composite() -> inference_tensor::Result<()> {
    const ROWS: [usize; 2] = [3, 37];
    const WIDTH: usize = 384;
    const GROUP: usize = 96;
    const PROJECTED: usize = 1000;
    const EPS: f64 = 1e-5;
    // bf16 output rounding
    const TOLERANCE: f32 = 1e-2;
    let device = Device::new_cuda(0)?;
    let x = Tensor::randn(0f32, 2.0, (ROWS[0], ROWS[1], WIDTH), &Device::Cpu)?;
    let projected = Tensor::randn(0f32, 3.0, (ROWS[0], ROWS[1], PROJECTED), &Device::Cpu)?
        .to_dtype(DType::BF16)?;
    let gate = projected.narrow(2, 0, WIDTH)?;
    let weight = Tensor::randn(1f32, 0.3, WIDTH, &Device::Cpu)?;

    let gated = (&x * inference_tensor::nn::ops::silu(&gate.to_dtype(DType::F32)?)?)?.reshape((
        ROWS[0],
        ROWS[1],
        WIDTH / GROUP,
        GROUP,
    ))?;
    let rms = (gated.sqr()?.mean_keepdim(inference_tensor::D::Minus1)? + EPS)?.sqrt()?;
    let expected = gated
        .broadcast_div(&rms)?
        .reshape((ROWS[0], ROWS[1], WIDTH))?
        .broadcast_mul(&weight)?;

    let actual = crate::cuda::ssm::mamba_gated_rmsnorm_cuda(
        &x.to_device(&device)?,
        &projected.to_device(&device)?.narrow(2, 0, WIDTH)?,
        &weight.to_device(&device)?,
        EPS,
        GROUP,
    )?;
    assert_eq!(actual.dtype(), DType::BF16);
    let error = (actual.to_dtype(DType::F32)?.to_device(&Device::Cpu)? - &expected)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    let scale = expected.abs()?.max_all()?.to_scalar::<f32>()?;
    assert!(
        error < TOLERANCE * scale,
        "max error {error} at scale {scale}"
    );
    Ok(())
}

// Nemotron-H's routing (sigmoid scores, a selection bias) over 4 experts: with every expert's biased score below 0, the
// fused router still picks experts, and the same ones and weights as the composite path
#[cfg(feature = "cuda")]
fn cuda_moe_router_with_fewer_experts_than_lanes_picks_only_experts() -> inference_tensor::Result<()>
{
    use super::{
        MoeRouterScoreFunction, MoeRouterSelectedWeight, MoeRouterTopKConfig, moe_router_topk,
    };
    let device = Device::new_cuda(0)?;
    let config = MoeRouterTopKConfig {
        top_k: 2,
        score_function: MoeRouterScoreFunction::Sigmoid,
        selected_weight: MoeRouterSelectedWeight::Score,
        renormalize: true,
        norm_min: 1e-20,
        output_scale: 2.5,
        logit_clip: None,
    };
    let logits = Tensor::new(
        &[[0.3f32, -1.2, 2.0, 0.1], [-0.5, 0.4, -2.0, 1.5]],
        &Device::Cpu,
    )?;
    let bias = Tensor::new(&[-1.5f32, -2.0, -3.0, -1.2], &Device::Cpu)?;
    let expected = moe_router_topk(&logits, config, Some(&bias), None)?;
    let actual = moe_router_topk(
        &logits.to_device(&device)?,
        config,
        Some(&bias.to_device(&device)?),
        None,
    )?;
    assert_eq!(
        actual.indices.to_device(&Device::Cpu)?.to_vec2::<u32>()?,
        expected.indices.to_vec2::<u32>()?
    );
    let (actual, expected) = (
        actual.values.to_device(&Device::Cpu)?.to_vec2::<f32>()?,
        expected.values.to_vec2::<f32>()?,
    );
    for (actual_row, expected_row) in actual.iter().zip(&expected) {
        for (&actual, &expected) in actual_row.iter().zip(expected_row) {
            assert_close(actual, expected, CUDA_F32_REL_TOLERANCE);
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_topk_ranks_every_row() -> inference_tensor::Result<()> {
    crate::skip_without_cuda!();
    use super::TopKLastDimOp;
    // a router's logits, one row per token; 48 experts take the generic path, not the fused router
    // and an indexer's scores, more of them than a block's shared memory holds
    for columns in [48, 20_000] {
        let logits = Tensor::rand(0f32, 1f32, (5, columns), &Device::Cpu)?;
        let expected = logits.topk(4)?;
        let actual = logits.to_device(&Device::new_cuda(0)?)?.topk(4)?;
        assert_eq!(actual.indices.dims(), &[5, 4]);
        assert_eq!(
            actual.values.to_device(&Device::Cpu)?.to_vec2::<f32>()?,
            expected.values.to_vec2::<f32>()?,
            "{columns} columns"
        );
        // equal values may come in either order
        let pointed = logits.gather(
            &actual.indices.to_device(&Device::Cpu)?,
            inference_tensor::D::Minus1,
        )?;
        assert_eq!(
            pointed.to_vec2::<f32>()?,
            expected.values.to_vec2::<f32>()?,
            "{columns} columns"
        );
        for mut row in actual.indices.to_device(&Device::Cpu)?.to_vec2::<u32>()? {
            row.sort_unstable();
            row.dedup();
            assert_eq!(row.len(), 4, "{columns} columns: a repeated index");
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_batched_topk_matches_cpu_with_offsets_and_mixed_temperatures()
-> inference_tensor::Result<()> {
    let device = Device::new_cuda(0)?;
    let logits = Tensor::new(
        &[
            [90.0f32, 91.0, 92.0, 93.0],
            [-1.0, 4.0, 0.0, 2.0],
            [3.0, 1.0, 5.0, -2.0],
        ],
        &device,
    )?
    .narrow(0, 1, 2)?;
    let inverse_temperatures = Tensor::new(&[99.0f32, 1.0, 0.5], &device)?.narrow(0, 1, 2)?;

    let output = super::cuda_topk_logits_f32_packed_batched(&logits, 8, &inverse_temperatures)?;
    assert_eq!(output.k, 4);
    let actual = output.packed.to_device(&Device::Cpu)?.to_vec2::<f32>()?;
    let expected = [
        packed_reference(&[-1.0, 4.0, 0.0, 2.0], 4, 1.0),
        packed_reference(&[3.0, 1.0, 5.0, -2.0], 4, 0.5),
    ];

    for (actual_row, expected_row) in actual.iter().zip(expected.iter()) {
        for (&actual, &expected) in actual_row.iter().zip(expected_row.iter()) {
            assert_close(actual, expected, CUDA_F32_REL_TOLERANCE);
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_batched_topk_rejects_nan_distribution() -> inference_tensor::Result<()> {
    let device = Device::new_cuda(0)?;
    let logits = Tensor::new(&[[1.0f32, f32::NAN, 3.0, 2.0]], &device)?;
    let inverse_temperatures = Tensor::new(&[1.0f32], &device)?;
    let output = super::cuda_topk_logits_f32_packed_batched(&logits, 2, &inverse_temperatures)?;
    let packed = output.packed.to_device(&Device::Cpu)?.to_vec2::<f32>()?;
    assert!(packed[0][2 * output.k].is_nan());
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_resident_topk_sampling_matches_filtered_reference() -> inference_tensor::Result<()> {
    const BATCH: usize = 4;
    const VOCAB: usize = 2051;

    let device = Device::new_cuda(0)?;
    let mut rows = Vec::with_capacity(BATCH * VOCAB);
    for row in 0..BATCH {
        rows.extend((0..VOCAB).map(|column| {
            let shuffled = (column * 977 + row * 131) % VOCAB;
            shuffled as f32 * 0.0031 + column as f32 * 1e-7 - row as f32 * 0.17
        }));
    }
    let inverse_temperatures = [1.0f32, 0.5, 1.7, 0.9];
    let top_ks = [20u32, 7, 13, 3];
    let top_ps = [0.95f32, 0.55, 1.0, 0.2];
    let min_ps = [0.0f32, 0.1, 0.05, 0.0];
    let uniforms = [0.0f32, 0.347, 0.891, 0.777];
    let params = (0..BATCH)
        .map(|row| super::CudaTopKSamplingParams {
            inverse_temperature: inverse_temperatures[row],
            top_k: top_ks[row] as usize,
            top_p: top_ps[row],
            min_p: min_ps[row],
            uniform: uniforms[row],
        })
        .collect::<Vec<_>>();
    let expected = (0..BATCH)
        .map(|row| {
            topk_sampling_reference(
                &rows[row * VOCAB..(row + 1) * VOCAB],
                inverse_temperatures[row],
                top_ks[row] as usize,
                top_ps[row],
                min_ps[row],
                uniforms[row],
            )
        })
        .collect::<Vec<_>>();
    let logits = Tensor::from_vec(rows, (BATCH, VOCAB), &device)?;
    let mut workspace = None;
    let submission = super::cuda_topk_sampling_submit_batched(&logits, &params, &mut workspace)?;
    let actual =
        super::cuda_topk_sampling_submission_complete(workspace.as_mut().unwrap(), &submission)?
            .token_ids()
            .to_vec();

    assert_eq!(actual, expected);
    Ok(())
}

#[cfg(feature = "cuda")]
fn nucleus_reference_weights(
    logits: &[f32],
    inverse_temperature: f32,
    top_p: f32,
    min_p: f32,
) -> Vec<f32> {
    let mut order = (0..logits.len()).collect::<Vec<_>>();
    order.sort_unstable_by(|&left, &right| logits[right].partial_cmp(&logits[left]).unwrap());
    let scaled_max = logits[order[0]] * inverse_temperature;
    let mut weights = logits
        .iter()
        .map(|logit| (logit * inverse_temperature - scaled_max).exp())
        .collect::<Vec<_>>();
    if top_p > 0.0 && top_p < 1.0 {
        let cutoff =
            f64::from(top_p) * weights.iter().map(|weight| f64::from(*weight)).sum::<f64>();
        let mut cumulative = 0.0f64;
        for &index in &order {
            if cumulative >= cutoff {
                weights[index] = 0.0;
            } else {
                cumulative += f64::from(weights[index]);
            }
        }
    }
    if min_p > 0.0 && min_p < 1.0 {
        for weight in &mut weights {
            if min_p >= *weight {
                *weight = 0.0;
            }
        }
    }
    weights
}

#[cfg(feature = "cuda")]
fn cuda_resident_nucleus_sampling_matches_full_vocab_reference() -> inference_tensor::Result<()> {
    const VOCAB: usize = 20_000;
    const CDF_TOLERANCE: f64 = 1e-3;

    let device = Device::new_cuda(0)?;
    // (logit scale, inverse temperature, top-k, top-p, min-p, uniform); scale 2e-5 makes a nucleus far wider than 128
    let cases = [
        (0.05f32, 1.0f32, 0usize, 0.9f32, 0.0f32, 0.42f32),
        (2e-5, 1.0, 0, 0.9, 0.0, 0.73),
        (2e-5, 0.8, 0, 0.0, 0.5, 0.11),
        (2e-5, 1.3, 0, 0.6, 0.7, 0.95),
        (0.05, 0.7, 0, 0.0, 0.05, 0.5),
        (0.002, 1.0, 40, 0.95, 0.0, 0.3),
        (2e-5, 1.0, 0, 0.9, 0.0, 0.05),
    ];
    // The last row ascends, so tokens outside the nucleus come first, and masks every seventh to -inf.
    let masked_row = cases.len() - 1;
    let mut rows = Vec::with_capacity(cases.len() * VOCAB);
    for (row, (scale, ..)) in cases.iter().enumerate() {
        rows.extend((0..VOCAB).map(|column| {
            if row == masked_row && column % 7 == 0 {
                f32::NEG_INFINITY
            } else if row == masked_row {
                column as f32 * scale
            } else {
                ((column * 7919 + row * 131) % VOCAB) as f32 * scale
            }
        }));
    }
    let params = cases
        .iter()
        .map(|&(_, inverse_temperature, top_k, top_p, min_p, uniform)| {
            super::CudaTopKSamplingParams {
                inverse_temperature,
                top_k,
                top_p,
                min_p,
                uniform,
            }
        })
        .collect::<Vec<_>>();
    let logits = Tensor::from_vec(rows.clone(), (cases.len(), VOCAB), &device)?;
    let mut workspace = None;
    let submission = super::cuda_topk_sampling_submit_batched(&logits, &params, &mut workspace)?;
    let actual =
        super::cuda_topk_sampling_submission_complete(workspace.as_mut().unwrap(), &submission)?
            .token_ids()
            .to_vec();

    let mut wide_rows = 0;
    for (row, &(_, inverse_temperature, top_k, top_p, min_p, uniform)) in cases.iter().enumerate() {
        let row_logits = &rows[row * VOCAB..(row + 1) * VOCAB];
        let token = actual[row] as usize;
        let reference_k = if top_k == 0 { VOCAB } else { top_k };
        let weights = nucleus_reference_weights(row_logits, inverse_temperature, top_p, min_p);
        let kept = weights.iter().filter(|weight| **weight > 0.0).count();
        if top_k > 0 || kept <= 128 {
            let expected = topk_sampling_reference(
                row_logits,
                inverse_temperature,
                reference_k,
                top_p,
                min_p,
                uniform,
            );
            assert_eq!(token as u32, expected, "row {row}");
            continue;
        }
        wide_rows += 1;
        assert!(
            weights[token] > 0.0,
            "row {row}: token {token} is outside the nucleus"
        );
        let total = weights.iter().map(|weight| f64::from(*weight)).sum::<f64>();
        let before = weights[..token]
            .iter()
            .map(|weight| f64::from(*weight))
            .sum::<f64>()
            / total;
        let after = before + f64::from(weights[token]) / total;
        let uniform = f64::from(uniform);
        assert!(
            before <= uniform + CDF_TOLERANCE && after >= uniform - CDF_TOLERANCE,
            "row {row}: token {token} covers [{before}, {after}) but the draw was {uniform}"
        );
    }
    assert_eq!(
        wide_rows, 4,
        "rows 1-3 and the masked row have nuclei wider than the ranked top-k"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_resident_topk_sampling_reuses_ring_and_destination() -> inference_tensor::Result<()> {
    const BATCH: usize = 2;

    let device = Device::new_cuda(0)?;
    let stream = device.as_cuda_device()?.cuda_stream();
    let resident_input = Tensor::zeros((4, 1), DType::U32, &device)?;
    let first_logits = Tensor::new(&[[9.0f32, 8.0, 1.0, 0.0], [0.0, 1.0, 9.0, 8.0]], &device)?;
    let second_logits = Tensor::new(&[[8.0f32, 9.0, 0.0, 1.0], [1.0, 0.0, 8.0, 9.0]], &device)?;
    let inverse_temperatures = [1.0f32; BATCH];
    let top_ks = [2u32; BATCH];
    let top_ps = [1.0f32; BATCH];
    let min_ps = [0.0f32; BATCH];
    let first_uniforms = [0.01f32; BATCH];
    let second_uniforms = [0.99f32; BATCH];
    let first_params = (0..BATCH)
        .map(|row| super::CudaTopKSamplingParams {
            inverse_temperature: inverse_temperatures[row],
            top_k: top_ks[row] as usize,
            top_p: top_ps[row],
            min_p: min_ps[row],
            uniform: first_uniforms[row],
        })
        .collect::<Vec<_>>();
    let second_params = (0..BATCH)
        .map(|row| super::CudaTopKSamplingParams {
            inverse_temperature: inverse_temperatures[row],
            top_k: top_ks[row] as usize,
            top_p: top_ps[row],
            min_p: min_ps[row],
            uniform: second_uniforms[row],
        })
        .collect::<Vec<_>>();
    let mut workspace = None;
    let first = super::cuda_topk_sampling_submit_batched_into(
        &first_logits,
        &resident_input,
        &first_params,
        &mut workspace,
    )?;
    let first_slot = first.token.reservation.slot;
    super::cuda_topk_sampling_device_tokens_wait_on(workspace.as_mut().unwrap(), &first, &stream)?;
    super::cuda_topk_sampling_device_tokens_release_after(
        workspace.as_mut().unwrap(),
        &first,
        &stream,
    )?;
    let second = super::cuda_topk_sampling_submit_batched_into(
        &second_logits,
        &resident_input,
        &second_params,
        &mut workspace,
    )?;
    assert_ne!(first_slot, second.token.reservation.slot);
    assert!(
        super::cuda_topk_sampling_submit_batched(
            &Tensor::zeros((BATCH, 4), DType::F32, &device)?,
            &first_params,
            &mut workspace,
        )
        .is_err()
    );
    super::cuda_topk_sampling_device_tokens_release_after(
        workspace.as_mut().unwrap(),
        &second,
        &stream,
    )?;

    let first_tokens =
        super::cuda_topk_sampling_submission_complete(workspace.as_mut().unwrap(), &first)?
            .token_ids()
            .to_vec();
    let second_tokens =
        super::cuda_topk_sampling_submission_complete(workspace.as_mut().unwrap(), &second)?
            .token_ids()
            .to_vec();
    assert_eq!(first_tokens, [0, 2]);
    assert_eq!(second_tokens, [0, 2]);

    let third =
        super::cuda_topk_sampling_submit_batched(&first_logits, &first_params, &mut workspace)?;
    assert_eq!(third.token.reservation.slot, first_slot);
    super::cuda_topk_sampling_submission_cancel(workspace.as_mut().unwrap(), &third)?;
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_cached_batched_top1_tracks_batch_shape() -> inference_tensor::Result<()> {
    let device = Device::new_cuda(0)?;
    let mut workspace = None;
    let first = Tensor::new(&[[1.0f32, 4.0, 3.0], [8.0, 2.0, 5.0]], &device)?;
    let actual = super::cuda_top1_logits_f32_packed_batched_cached(&first, &mut workspace)?;
    assert_eq!(actual, vec![[4.0, 1.0], [8.0, 0.0]]);
    assert_eq!(workspace.as_ref().unwrap().capacity_rows, 2);

    let second = Tensor::new(&[[0.0f32, -2.0, 7.0]], &device)?;
    let actual = super::cuda_top1_logits_f32_packed_batched_cached(&second, &mut workspace)?;
    assert_eq!(actual, vec![[7.0, 2.0]]);
    assert_eq!(workspace.as_ref().unwrap().capacity_rows, 2);
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_async_top1_device_and_host_tokens_match() -> inference_tensor::Result<()> {
    let device = Device::new_cuda(0)?;
    let logits = Tensor::new(&[[1.0f32, 7.0, 3.0], [9.0, 2.0, 5.0]], &device)?;
    let resident_input = Tensor::zeros((4, 1), DType::U32, &device)?;
    let mut workspace = None;
    let submission =
        super::cuda_top1_logits_submit_batched_into(&logits, &resident_input, &mut workspace)?;

    assert_eq!(submission.batch_size(), 2);
    assert_eq!(submission.device_tokens().dims(), &[4, 1]);
    let device_tokens = submission
        .device_tokens()
        .narrow(0, 0, 2)?
        .to_vec2::<u32>()?;
    let completion =
        super::cuda_top1_submission_complete(workspace.as_mut().unwrap(), &submission)?;

    assert_eq!(device_tokens, [[1], [0]]);
    assert_eq!(completion.token_ids(), &[1, 0]);
    assert!(completion.packed().is_none());
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_async_top1_queues_two_submissions_and_reuses_slots() -> inference_tensor::Result<()> {
    let device = Device::new_cuda(0)?;
    let first = Tensor::new(&[[1.0f32, 4.0, 3.0], [8.0, 2.0, 5.0]], &device)?;
    let second = Tensor::new(&[[6.0f32, 4.0, 3.0], [1.0, 2.0, 9.0]], &device)?;
    let mut workspace = None;
    let first = super::cuda_top1_logits_submit_batched(&first, &mut workspace)?;
    let first_slot = first.token.reservation.slot;
    let second = super::cuda_top1_logits_submit_batched(&second, &mut workspace)?;

    assert_ne!(first_slot, second.token.reservation.slot);
    assert!(
        super::cuda_top1_logits_submit_batched(
            &Tensor::zeros((2, 3), DType::F32, &device)?,
            &mut workspace,
        )
        .is_err()
    );
    let first_tokens = super::cuda_top1_submission_complete(workspace.as_mut().unwrap(), &first)?
        .token_ids()
        .to_vec();
    let second_tokens = super::cuda_top1_submission_complete(workspace.as_mut().unwrap(), &second)?
        .token_ids()
        .to_vec();
    assert_eq!(first_tokens, [1, 0]);
    assert_eq!(second_tokens, [0, 2]);

    let third = Tensor::new(&[[1.0f32, 2.0, 8.0], [3.0, 7.0, 4.0]], &device)?;
    let third = super::cuda_top1_logits_submit_batched(&third, &mut workspace)?;
    assert_eq!(third.token.reservation.slot, first_slot);
    let third_tokens = super::cuda_top1_submission_complete(workspace.as_mut().unwrap(), &third)?
        .token_ids()
        .to_vec();
    assert_eq!(third_tokens, [2, 1]);
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_async_top1_releases_resident_target_before_host_completion() -> inference_tensor::Result<()>
{
    let device = Device::new_cuda(0)?;
    let stream = device.as_cuda_device()?.cuda_stream();
    let resident_input = Tensor::zeros((2, 1), DType::U32, &device)?;
    let first_logits = Tensor::new(&[[1.0f32, 7.0], [9.0, 2.0]], &device)?;
    let second_logits = Tensor::new(&[[8.0f32, 1.0], [3.0, 6.0]], &device)?;
    let mut workspace = None;
    let first = super::cuda_top1_logits_submit_batched_into(
        &first_logits,
        &resident_input,
        &mut workspace,
    )?;
    super::cuda_top1_device_tokens_wait_on(workspace.as_mut().unwrap(), &first, &stream)?;
    super::cuda_top1_device_tokens_release_after(workspace.as_mut().unwrap(), &first, &stream)?;
    let second = super::cuda_top1_logits_submit_batched_into(
        &second_logits,
        &resident_input,
        &mut workspace,
    )?;
    super::cuda_top1_device_tokens_release_after(workspace.as_mut().unwrap(), &second, &stream)?;

    let first_tokens = super::cuda_top1_submission_complete(workspace.as_mut().unwrap(), &first)?
        .token_ids()
        .to_vec();
    let second_tokens = super::cuda_top1_submission_complete(workspace.as_mut().unwrap(), &second)?
        .token_ids()
        .to_vec();
    assert_eq!(first_tokens, [1, 0]);
    assert_eq!(second_tokens, [0, 1]);
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_async_top1_resizes_after_completion() -> inference_tensor::Result<()> {
    let device = Device::new_cuda(0)?;
    let mut workspace = None;
    let first = Tensor::new(&[[1.0f32, 4.0], [8.0, 2.0]], &device)?;
    let submission = super::cuda_top1_logits_submit_batched(&first, &mut workspace)?;
    super::cuda_top1_submission_complete(workspace.as_mut().unwrap(), &submission)?;
    let first_workspace_id = workspace.as_ref().unwrap().token_ring.id;

    let second = Tensor::new(&[[1.0f32, 9.0]], &device)?;
    let submission = super::cuda_top1_logits_submit_batched(&second, &mut workspace)?;
    assert_eq!(
        workspace.as_ref().unwrap().token_ring.id,
        first_workspace_id
    );
    assert_eq!(submission.batch_size(), 1);
    let completion =
        super::cuda_top1_submission_complete(workspace.as_mut().unwrap(), &submission)?;
    assert_eq!(completion.token_ids(), &[1]);
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_async_top1_marks_nan_token_invalid() -> inference_tensor::Result<()> {
    let device = Device::new_cuda(0)?;
    let logits = Tensor::new(&[[1.0f32, f32::NAN, 3.0]], &device)?;
    let mut workspace = None;
    let submission = super::cuda_top1_logits_submit_batched(&logits, &mut workspace)?;
    let completion =
        super::cuda_top1_submission_complete(workspace.as_mut().unwrap(), &submission)?;

    assert_eq!(completion.token_ids(), &[super::CUDA_TOP1_INVALID_TOKEN]);
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_low_precision_top1_matches_f32_across_ties_and_nonfinite_values()
-> inference_tensor::Result<()> {
    const BACKING_ROWS: usize = 6;
    const ROWS: usize = 5;
    const VOCAB: usize = 4097;

    let device = Device::new_cuda(0)?;
    let mut values = vec![-32.0f32; BACKING_ROWS * VOCAB];
    let row = |row: usize, column: usize| row * VOCAB + column;
    for column in [1, 256, 2048, 3000] {
        values[row(1, column)] = 7.0;
    }
    values[row(2, 2047)] = -2.0;
    values[row(2, 2048)] = 3.5;
    values[row(3, 17)] = f32::NAN;
    values[row(4, 9)] = f32::INFINITY;
    for value in &mut values[row(5, 0)..row(5, VOCAB)] {
        *value = f32::NEG_INFINITY;
    }
    let logits = Tensor::from_vec(values, (BACKING_ROWS, VOCAB), &device)?;

    for dtype in [DType::BF16, DType::F16] {
        let native = logits.to_dtype(dtype)?.narrow(0, 1, ROWS)?;
        let reference = native.to_dtype(DType::F32)?.contiguous()?;
        let mut workspace = None;

        let native_submission =
            super::cuda_top1_logits_submit_batched_packed(&native, &mut workspace)?;
        let (native_tokens, native_packed) = {
            let completion = super::cuda_top1_submission_complete(
                workspace.as_mut().unwrap(),
                &native_submission,
            )?;
            (
                completion.token_ids().to_vec(),
                completion.packed().unwrap().to_vec(),
            )
        };
        let reference_submission =
            super::cuda_top1_logits_submit_batched_packed(&reference, &mut workspace)?;
        let (reference_tokens, reference_packed) = {
            let completion = super::cuda_top1_submission_complete(
                workspace.as_mut().unwrap(),
                &reference_submission,
            )?;
            (
                completion.token_ids().to_vec(),
                completion.packed().unwrap().to_vec(),
            )
        };

        assert_eq!(native_tokens, reference_tokens);
        assert_eq!(native_tokens[0], 1);
        assert_eq!(native_tokens[1], 2048);
        assert_eq!(native_tokens[2], super::CUDA_TOP1_INVALID_TOKEN);
        assert_eq!(native_tokens[3], 9);
        assert_eq!(native_tokens[4], 0);
        for (native, reference) in native_packed.iter().zip(reference_packed) {
            assert!(native == &reference || (native.is_nan() && reference.is_nan()));
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_batched_topk_orders_ties_by_lowest_index() -> inference_tensor::Result<()> {
    const VOCAB: usize = 4097;

    let device = Device::new_cuda(0)?;
    let mut row = vec![-10.0f32; VOCAB];
    for index in [1, 256, 300, 2048] {
        row[index] = 5.0;
    }
    let logits = Tensor::from_vec(row, (1, VOCAB), &device)?;
    let inverse_temperatures = Tensor::new(&[1.0f32], &device)?;
    let output = super::cuda_topk_logits_f32_packed_batched(&logits, 4, &inverse_temperatures)?;
    let packed = output.packed.to_vec2::<f32>()?;

    assert_eq!(
        &packed[0][output.k..2 * output.k],
        &[1.0, 256.0, 300.0, 2048.0]
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_batched_topk_workspace_reuses_and_grows() -> inference_tensor::Result<()> {
    skip_without_cuda!();
    const ROWS: usize = 4;
    const VOCAB: usize = 4097;

    let device = Device::new_cuda(0)?;
    let values = (0..ROWS * VOCAB)
        .map(|index| (((index * 37) % 257) as f32 - 128.0) / 8.0)
        .collect::<Vec<_>>();
    let logits = Tensor::from_vec(values, (ROWS, VOCAB), &device)?;
    let inverse_temperatures = Tensor::new(&[1.0f32, 0.75, 0.5, 0.25], &device)?;
    let mut workspace = None;

    let first_logits = logits.narrow(0, 0, 2)?;
    let first_temperatures = inverse_temperatures.narrow(0, 0, 2)?;
    let first = super::cuda_topk_logits_packed_batched_with_workspace(
        &first_logits,
        17,
        &first_temperatures,
        &mut workspace,
    )?;
    let expected = super::cuda_topk_logits_packed_batched(&first_logits, 17, &first_temperatures)?;
    assert_eq!(
        first.packed.to_vec2::<f32>()?,
        expected.packed.to_vec2::<f32>()?
    );
    drop(first);
    drop(expected);
    let first_workspace = workspace.as_ref().expect("workspace was allocated");
    let first_id = first_workspace.id;
    assert_eq!(first_workspace.capacity_rows, 2);
    assert_eq!(first_workspace.capacity_k, 32);

    let smaller_logits = logits.narrow(0, 1, 1)?;
    let smaller_temperatures = inverse_temperatures.narrow(0, 1, 1)?;
    super::cuda_topk_logits_packed_batched_with_workspace(
        &smaller_logits,
        8,
        &smaller_temperatures,
        &mut workspace,
    )?;
    assert_eq!(
        workspace.as_ref().expect("workspace was reused").id,
        first_id
    );

    let grown = super::cuda_topk_logits_packed_batched_with_workspace(
        &logits,
        33,
        &inverse_temperatures,
        &mut workspace,
    )?;
    let expected = super::cuda_topk_logits_packed_batched(&logits, 33, &inverse_temperatures)?;
    assert_eq!(
        grown.packed.to_vec2::<f32>()?,
        expected.packed.to_vec2::<f32>()?
    );
    let grown_workspace = workspace.as_ref().expect("workspace was grown");
    assert_ne!(grown_workspace.id, first_id);
    assert_eq!(grown_workspace.capacity_rows, 4);
    assert_eq!(grown_workspace.capacity_k, 64);

    let changed_vocab = Tensor::zeros((1, 2049), DType::F32, &device)?;
    let one_temperature = inverse_temperatures.narrow(0, 0, 1)?;
    let grown_id = grown_workspace.id;
    super::cuda_topk_logits_packed_batched_with_workspace(
        &changed_vocab,
        20,
        &one_temperature,
        &mut workspace,
    )?;
    assert_ne!(
        workspace.as_ref().expect("shape change was applied").id,
        grown_id
    );

    let wrong_temperatures = inverse_temperatures.narrow(0, 0, 2)?;
    let error = match super::cuda_topk_logits_packed_batched_with_workspace(
        &changed_vocab,
        20,
        &wrong_temperatures,
        &mut workspace,
    ) {
        Ok(_) => inference_tensor::bail!("row temperature shape mismatch must fail"),
        Err(error) => error,
    };
    assert!(
        error
            .to_string()
            .contains("inverse temperatures with shape")
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_ranked_topk_matches_cpu_across_dtypes_ties_and_offsets() -> inference_tensor::Result<()> {
    const BACKING_ROWS: usize = 4;
    const ROWS: usize = 2;
    const VOCAB: usize = 4097;
    const K: usize = 8;

    let device = Device::new_cuda(0)?;
    let mut values = (0..BACKING_ROWS * VOCAB)
        .map(|index| ((index % VOCAB) % 127) as f32 / 8.0)
        .collect::<Vec<_>>();
    for (row, peaks) in [
        &[
            (1, 50.0),
            (256, 50.0),
            (300, 50.0),
            (2048, 50.0),
            (4096, 50.0),
        ][..],
        &[(0, 60.0), (255, 60.0), (1023, 60.0), (3000, 60.0)][..],
    ]
    .into_iter()
    .enumerate()
    {
        let row = row + 1;
        for &(index, value) in peaks {
            values[row * VOCAB + index] = value;
        }
    }
    let logits = Tensor::from_vec(values, (BACKING_ROWS, VOCAB), &device)?;

    for dtype in [DType::F32, DType::BF16, DType::F16] {
        let input = logits.to_dtype(dtype)?.narrow(0, 1, ROWS)?;
        let (_storage, layout) = input.storage_and_layout();
        assert!(layout.start_offset() > 0);
        let reference = input
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .to_vec2::<f32>()?;
        let output = super::cuda_topk_ranked_packed_batched(&input, K)?;
        assert_eq!(output.k, K);
        assert_eq!(output.packed.dims(), &[ROWS, 2 * K]);
        let packed = output.packed.to_device(&Device::Cpu)?.to_vec2::<f32>()?;

        for (packed_row, reference_row) in packed.iter().zip(&reference) {
            let mut indices = (0..VOCAB).collect::<Vec<_>>();
            indices.sort_unstable_by(|&left, &right| {
                reference_row[right]
                    .total_cmp(&reference_row[left])
                    .then_with(|| left.cmp(&right))
            });
            for (slot, &index) in indices.iter().take(K).enumerate() {
                assert_eq!(packed_row[slot], reference_row[index]);
                assert_eq!(packed_row[K + slot], index as f32);
            }
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_ranked_topk_radix_matches_realistic_vocab_and_cross_chunk_ties()
-> inference_tensor::Result<()> {
    const BACKING_ROWS: usize = 3;
    const ROWS: usize = 2;
    const VOCAB: usize = 248_320;

    let device = Device::new_cuda(0)?;
    let mut values = vec![-32.0f32; BACKING_ROWS * VOCAB];
    for index in 0..VOCAB {
        values[VOCAB + index] = ((index * 37) % 4096) as f32 / 32.0 - 64.0;
        values[2 * VOCAB + index] = 3.0;
    }
    for index in [
        1, 82_775, 82_776, 120_001, 165_551, 165_552, 220_003, 248_319,
    ] {
        values[VOCAB + index] = 256.0;
    }
    let logits = Tensor::from_vec(values, (BACKING_ROWS, VOCAB), &device)?;

    for dtype in [DType::F32, DType::BF16, DType::F16] {
        let input = logits.to_dtype(dtype)?.narrow(0, 1, ROWS)?;
        let reference = input
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .to_vec2::<f32>()?;
        for k in [20, 32] {
            let output = super::cuda_topk_ranked_packed_batched(&input, k)?;
            let packed = output.packed.to_device(&Device::Cpu)?.to_vec2::<f32>()?;

            for (packed_row, reference_row) in packed.iter().zip(&reference) {
                let mut indices = (0..VOCAB).collect::<Vec<_>>();
                indices.sort_unstable_by(|&left, &right| {
                    reference_row[right]
                        .total_cmp(&reference_row[left])
                        .then_with(|| left.cmp(&right))
                });
                for (slot, &index) in indices.iter().take(k).enumerate() {
                    assert_eq!(packed_row[slot], reference_row[index]);
                    assert_eq!(packed_row[k + slot], index as f32);
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_ranked_topk_radix_preserves_special_value_contract() -> inference_tensor::Result<()> {
    const VOCAB: usize = 4097;
    const K: usize = 16;

    let device = Device::new_cuda(0)?;
    let mut row = vec![f32::NEG_INFINITY; VOCAB];
    row[1] = f32::NAN;
    row[2] = f32::INFINITY;
    row[3] = -0.0;
    row[4] = 0.0;
    row[5] = -1.0;
    row[6] = 1.0;
    row[1024] = 7.0;
    row[2048] = 7.0;
    row[4096] = 7.0;
    let logits = Tensor::from_vec(row, (1, VOCAB), &device)?;

    for dtype in [DType::F32, DType::BF16, DType::F16] {
        let input = logits.to_dtype(dtype)?;
        let output = super::cuda_topk_ranked_packed_batched(&input, K)?;
        let packed = output.packed.to_device(&Device::Cpu)?.to_vec2::<f32>()?;
        let values = &packed[0][..K];
        let indices = &packed[0][K..];

        assert_eq!(
            &indices[..8],
            &[2.0, 1024.0, 2048.0, 4096.0, 6.0, 4.0, 3.0, 5.0]
        );
        assert!(values[0].is_infinite() && values[0].is_sign_positive());
        assert_eq!(&indices[8..], &[0.0; K - 8]);
        assert!(
            values[8..]
                .iter()
                .all(|value| value.is_infinite() && value.is_sign_negative())
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_ranked_topk_cooperative_boundaries_and_fallback_match_cpu() -> inference_tensor::Result<()>
{
    const VOCAB: usize = 248_320;

    let device = Device::new_cuda(0)?;
    let values = (0..VOCAB)
        .map(|index| ((index * 104_729) % VOCAB) as f32 / 64.0)
        .collect::<Vec<_>>();
    let logits = Tensor::from_vec(values.clone(), (1, VOCAB), &device)?;
    let mut expected_indices = (0..VOCAB).collect::<Vec<_>>();
    expected_indices.sort_unstable_by(|&left, &right| {
        values[right]
            .total_cmp(&values[left])
            .then_with(|| left.cmp(&right))
    });

    for k in [7, 8, 16, 17, 20, 32, 33, 128] {
        let output = super::cuda_topk_ranked_packed_batched(&logits, k)?;
        let packed = output.packed.to_device(&Device::Cpu)?.to_vec2::<f32>()?;
        for (slot, &index) in expected_indices.iter().take(k).enumerate() {
            assert_eq!(packed[0][slot], values[index]);
            assert_eq!(packed[0][k + slot], index as f32);
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_dflash_selector_matches_reference_with_bf16_codebooks() -> inference_tensor::Result<()> {
    skip_without_cuda!();
    const BATCH: usize = 2;
    const POSITIONS: usize = 3;
    const K: usize = 4;
    const RANK: usize = 7;
    const VOCAB: usize = 13;

    let rows = BATCH * POSITIONS;
    let packed_width = 2 * K;
    let mut packed = vec![0.0f32; rows * packed_width];
    for row in 0..rows {
        for candidate_slot in 0..K {
            packed[row * packed_width + candidate_slot] =
                ((row * 3 + candidate_slot * 5) % 7) as f32 * 0.25 - 0.75;
            packed[row * packed_width + K + candidate_slot] =
                ((row * 3 + candidate_slot * 2 + 1) % VOCAB) as f32;
        }
    }
    let hidden = (0..rows * RANK)
        .map(|index| ((index * 7) % 9) as f32 * 0.25 - 1.0)
        .collect::<Vec<_>>();
    let predecessor = (0..VOCAB * RANK)
        .map(|index| ((index * 5) % 11) as f32 * 0.125 - 0.625)
        .collect::<Vec<_>>();
    let successor = (0..VOCAB * RANK)
        .map(|index| ((index * 3) % 13) as f32 * 0.125 - 0.75)
        .collect::<Vec<_>>();
    let anchors = [2u32, 7];
    let expected = dflash_selector_reference(DFlashSelectorReference {
        packed_topk: &packed,
        hidden: &hidden,
        predecessor_codebook: &predecessor,
        successor_codebook: &successor,
        anchors: &anchors,
        positions: POSITIONS,
        rank: RANK,
        vocab: VOCAB,
        k: K,
    });

    let device = Device::new_cuda(0)?;
    let topk = ranked_topk(Tensor::from_vec(packed, (rows, packed_width), &device)?, K);
    let actual = super::cuda_dflash_greedy_select(
        &topk,
        &Tensor::from_vec(hidden, (rows, RANK), &device)?,
        &Tensor::from_vec(predecessor, (VOCAB, RANK), &device)?.to_dtype(DType::BF16)?,
        &Tensor::from_vec(successor, (VOCAB, RANK), &device)?.to_dtype(DType::BF16)?,
        &Tensor::new(&anchors, &device)?,
    )?
    .to_vec2::<u32>()?
    .into_iter()
    .flatten()
    .collect::<Vec<_>>();

    assert_eq!(actual, expected);
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_dflash_selector_supports_max_k_and_stable_ties() -> inference_tensor::Result<()> {
    skip_without_cuda!();
    const POSITIONS: usize = 2;
    const K: usize = super::CUDA_DFLASH_SELECTOR_MAX_K;
    const RANK: usize = 3;
    const VOCAB: usize = K;

    let packed_width = 2 * K;
    let mut packed = vec![0.0f32; POSITIONS * packed_width];
    for position in 0..POSITIONS {
        for candidate_slot in 0..K {
            packed[position * packed_width + candidate_slot] = 1.0;
            packed[position * packed_width + K + candidate_slot] = (K - candidate_slot - 1) as f32;
        }
    }

    let device = Device::new_cuda(0)?;
    let topk = ranked_topk(
        Tensor::from_vec(packed, (POSITIONS, packed_width), &device)?,
        K,
    );
    let actual = super::cuda_dflash_greedy_select(
        &topk,
        &Tensor::zeros((POSITIONS, RANK), DType::BF16, &device)?,
        &Tensor::zeros((VOCAB, RANK), DType::F32, &device)?,
        &Tensor::zeros((VOCAB, RANK), DType::F32, &device)?,
        &Tensor::new(&[0u32], &device)?,
    )?
    .to_vec2::<u32>()?;

    assert_eq!(actual, [vec![(K - 1) as u32; POSITIONS]]);
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_dflash_sample_selector_matches_sequential_reference() -> inference_tensor::Result<()> {
    sample_selector_matches_reference(None)
}

// a cap small enough to reorder nothing yet flatten the sampling distribution
#[cfg(feature = "cuda")]
fn cuda_dflash_sample_selector_caps_the_corrected_scores() -> inference_tensor::Result<()> {
    sample_selector_matches_reference(Some(0.75))
}

#[cfg(feature = "cuda")]
fn sample_selector_matches_reference(softcap: Option<f32>) -> inference_tensor::Result<()> {
    skip_without_cuda!();
    const BATCH: usize = 2;
    const POSITIONS: usize = 3;
    const K: usize = 3;
    const RANK: usize = 2;
    const VOCAB: usize = 7;

    let rows = BATCH * POSITIONS;
    let packed_width = 2 * K;
    let mut packed = vec![0.0f32; rows * packed_width];
    for row in 0..rows {
        for candidate_slot in 0..K {
            packed[row * packed_width + candidate_slot] =
                ((row * 5 + candidate_slot * 3) % 11) as f32 * 0.2 - 0.8;
            packed[row * packed_width + K + candidate_slot] =
                ((row + candidate_slot * 2 + 1) % VOCAB) as f32;
        }
    }
    let hidden = (0..rows * RANK)
        .map(|index| ((index * 3) % 7) as f32 * 0.25 - 0.5)
        .collect::<Vec<_>>();
    let predecessor = (0..VOCAB * RANK)
        .map(|index| ((index * 5) % 9) as f32 * 0.125 - 0.375)
        .collect::<Vec<_>>();
    let successor = (0..VOCAB * RANK)
        .map(|index| ((index * 7) % 11) as f32 * 0.1 - 0.4)
        .collect::<Vec<_>>();
    let anchors = [2u32, 5];
    let inverse_temperatures = [0.0f32, 0.75];
    let uniforms = [f32::NAN, f32::NAN, f32::NAN, 0.1, 0.7, 0.4];
    let (expected_tokens, expected_ids, expected_probs) = dflash_sample_selector_reference(
        DFlashSelectorReference {
            packed_topk: &packed,
            hidden: &hidden,
            predecessor_codebook: &predecessor,
            successor_codebook: &successor,
            anchors: &anchors,
            positions: POSITIONS,
            rank: RANK,
            vocab: VOCAB,
            k: K,
        },
        &inverse_temperatures,
        &uniforms,
        softcap,
    );

    let device = Device::new_cuda(0)?;
    let topk = ranked_topk(Tensor::from_vec(packed, (rows, packed_width), &device)?, K);
    let output = super::cuda_dflash_sample_select(super::DFlashSelectorSampleInput {
        topk: &topk,
        projected_hidden: &Tensor::from_vec(hidden, (rows, RANK), &device)?,
        predecessor_codebook: &Tensor::from_vec(predecessor, (VOCAB, RANK), &device)?,
        successor_codebook: &Tensor::from_vec(successor, (VOCAB, RANK), &device)?,
        anchors: &Tensor::new(&anchors, &device)?,
        inverse_temperatures: &Tensor::new(&inverse_temperatures, &device)?,
        uniforms: &Tensor::from_vec(uniforms.to_vec(), (BATCH, POSITIONS), &device)?,
        softcap,
    })?;
    let actual_tokens = output
        .tokens
        .to_vec2::<u32>()?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    let actual_ids = output
        .candidate_ids
        .to_vec3::<u32>()?
        .into_iter()
        .flatten()
        .flatten()
        .collect::<Vec<_>>();
    let actual_probs = output
        .candidate_probs
        .to_vec3::<f32>()?
        .into_iter()
        .flatten()
        .flatten()
        .collect::<Vec<_>>();

    assert_eq!(actual_tokens, expected_tokens);
    assert_eq!(actual_ids, expected_ids);
    for (actual, expected) in actual_probs.into_iter().zip(expected_probs) {
        assert_close(actual, expected, CUDA_LOGPROB_REL_TOLERANCE);
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_dflash_sample_selector_marks_invalid_sampling_params() -> inference_tensor::Result<()> {
    skip_without_cuda!();
    const K: usize = 2;
    const VOCAB: usize = 2;
    const PACKED_WIDTH: usize = 2 * K;

    let device = Device::new_cuda(0)?;
    let topk = ranked_topk(
        Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 1.0], (1, PACKED_WIDTH), &device)?,
        K,
    );
    let output = super::cuda_dflash_sample_select(super::DFlashSelectorSampleInput {
        topk: &topk,
        projected_hidden: &Tensor::zeros((1, 1), DType::F32, &device)?,
        predecessor_codebook: &Tensor::zeros((VOCAB, 1), DType::F32, &device)?,
        successor_codebook: &Tensor::zeros((VOCAB, 1), DType::F32, &device)?,
        anchors: &Tensor::new(&[0u32], &device)?,
        inverse_temperatures: &Tensor::new(&[f32::INFINITY], &device)?,
        uniforms: &Tensor::new(&[[0.5f32]], &device)?,
        softcap: None,
    })?;

    assert_eq!(
        output.tokens.to_vec2::<u32>()?,
        [vec![super::CUDA_DFLASH_SELECTOR_INVALID_TOKEN]]
    );
    assert!(
        output.candidate_probs.to_vec3::<f32>()?[0][0]
            .iter()
            .all(|probability| probability.is_nan())
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_batched_categorical_matches_reference_across_chunks() -> inference_tensor::Result<()> {
    const VOCAB: usize = 2051;

    let device = Device::new_cuda(0)?;
    let mut backing = vec![90.0f32; 3 * VOCAB];
    let mut first = vec![-10.0f32; VOCAB];
    first[..3].copy_from_slice(&[0.0, 1.0, 2.0]);
    let mut second = vec![-20.0f32; VOCAB];
    second[2049] = 4.0;
    backing[VOCAB..2 * VOCAB].copy_from_slice(&first);
    backing[2 * VOCAB..].copy_from_slice(&second);
    let logits = Tensor::from_vec(backing, (3, VOCAB), &device)?.narrow(0, 1, 2)?;
    let inverse_temperatures = Tensor::new(&[99.0f32, 1.0, 0.5], &device)?.narrow(0, 1, 2)?;
    let uniforms = Tensor::new(&[0.99f32, 0.2, 0.5], &device)?.narrow(0, 1, 2)?;

    let output = super::cuda_categorical_logits_f32_packed_batched(
        &logits,
        &inverse_temperatures,
        &uniforms,
    )?;
    let actual = output.packed.to_device(&Device::Cpu)?.to_vec2::<f32>()?;
    let expected = [
        categorical_reference(&first, 1.0, 0.2),
        categorical_reference(&second, 0.5, 0.5),
    ];

    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual[0], expected[0]);
        assert_close(actual[1], expected[1], CUDA_LOGPROB_REL_TOLERANCE);
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_batched_categorical_marks_invalid_distribution() -> inference_tensor::Result<()> {
    let device = Device::new_cuda(0)?;
    let logits = Tensor::new(&[[1.0f32, f32::NAN, 3.0]], &device)?;
    let inverse_temperatures = Tensor::new(&[1.0f32], &device)?;
    let uniforms = Tensor::new(&[0.5f32], &device)?;
    let output = super::cuda_categorical_logits_f32_packed_batched(
        &logits,
        &inverse_temperatures,
        &uniforms,
    )?;
    let packed = output.packed.to_device(&Device::Cpu)?.to_vec2::<f32>()?;

    assert!(packed[0].iter().all(|value| value.is_nan()));
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_batched_categorical_selects_at_upper_boundary() -> inference_tensor::Result<()> {
    const VOCAB: usize = 2048;

    let device = Device::new_cuda(0)?;
    let logits = Tensor::zeros((1, VOCAB), DType::F32, &device)?;
    let inverse_temperatures = Tensor::new(&[1.0f32], &device)?;
    let upper = f32::from_bits(1.0f32.to_bits() - 1);
    let uniforms = Tensor::new(&[upper], &device)?;
    let output = super::cuda_categorical_logits_f32_packed_batched(
        &logits,
        &inverse_temperatures,
        &uniforms,
    )?;
    let packed = output.packed.to_device(&Device::Cpu)?.to_vec2::<f32>()?;

    assert_eq!(packed[0][0], 2047.0);
    assert_close(packed[0][1], -(2048.0f32).ln(), CUDA_LOGPROB_REL_TOLERANCE);
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_cached_top1_honors_view_offset() -> inference_tensor::Result<()> {
    let device = Device::new_cuda(0)?;
    let logits = Tensor::new(
        &[[90.0f32, 91.0, 92.0, 93.0], [-1.0, 4.0, 0.0, 2.0]],
        &device,
    )?
    .narrow(0, 1, 1)?;
    let mut workspace = None;
    let actual = super::cuda_top1_logits_f32_cached(&logits, &mut workspace)?;

    assert_eq!(actual, [4.0, 1.0]);
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_top1_uses_first_maximum_across_lanes_and_chunks() -> inference_tensor::Result<()> {
    const VOCAB: usize = 4097;

    let device = Device::new_cuda(0)?;
    let mut first = vec![-10.0f32; VOCAB];
    first[1] = 5.0;
    first[256] = 5.0;
    first[300] = 5.0;
    let mut second = vec![-10.0f32; VOCAB];
    second[2047] = 7.0;
    second[2048] = 7.0;
    second[3000] = 7.0;

    let mut workspace = None;
    let single = Tensor::from_vec(first.clone(), VOCAB, &device)?;
    let single = super::cuda_top1_logits_f32_cached(&single, &mut workspace)?;
    assert_eq!(single, [5.0, 1.0]);

    first.extend(second);
    let batched = Tensor::from_vec(first, (2, VOCAB), &device)?;
    let packed = super::cuda_top1_logits_f32_packed_batched(&batched)?
        .packed
        .to_vec2::<f32>()?;
    assert_eq!(packed, [[5.0, 1.0], [7.0, 2047.0]]);
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_cached_top1_marks_nan_distribution() -> inference_tensor::Result<()> {
    let device = Device::new_cuda(0)?;
    let logits = Tensor::new(&[1.0f32, f32::NAN, 3.0], &device)?;
    let mut workspace = None;
    let actual = super::cuda_top1_logits_f32_cached(&logits, &mut workspace)?;

    assert!(actual.iter().all(|value| value.is_nan()));
    Ok(())
}

#[cfg(feature = "cuda")]
fn rms_norm_on_cuda_matches_the_cpu_for_every_rank_and_layout() -> inference_tensor::Result<()> {
    const EPS: f32 = 1e-6;
    const BF16_TOLERANCE: f32 = 0.02;
    const F32_TOLERANCE: f32 = 1e-5;
    const F16_TOLERANCE: f32 = 0.004;

    let device = Device::new_cuda(0)?;
    // 36 and 4100 take the scalar kernel, 40 and 8200 the vec8 one; 4100 and 8200 loop past one pass of the block
    for dim in [36usize, 40, 4100, 8200] {
        let weight = Tensor::arange(0f32, dim as f32, &Device::Cpu)?.affine(0.001, 0.7)?;
        let base = Tensor::arange(0f32, (2 * 3 * 5 * dim) as f32, &Device::Cpu)?
            .affine(0.0007, -1.1)?
            .sin()?;
        let inputs = [
            base.narrow(0, 0, dim)?,
            base.reshape((30, dim))?,
            base.reshape((2, 15, dim))?,
            base.reshape((2, 3, 5, dim))?,
            base.reshape((2, 5, 3, dim))?.transpose(1, 2)?,
            base.reshape((2, 15, dim))?.narrow(1, 1, 7)?,
            base.reshape((2, 15, dim))?.transpose(0, 1)?,
            base.reshape((2, dim, 3, 5))?.permute((0, 2, 3, 1))?,
            base.reshape((2, 3, 5, dim))?.narrow(1, 1, 2)?,
            base.narrow(0, 3, 7 * dim)?.reshape((7, dim))?,
        ];
        let dtypes = [
            (DType::F32, F32_TOLERANCE),
            (DType::BF16, BF16_TOLERANCE),
            (DType::F16, F16_TOLERANCE),
        ];
        for (dtype, tolerance) in dtypes {
            let weight = weight.to_dtype(dtype)?;
            let cuda_weight = weight.to_device(&device)?;
            for input in &inputs {
                let input = input.to_dtype(dtype)?;
                let expected = super::rms_norm(&input, &weight, EPS)?;
                let actual = super::rms_norm(&input.to_device(&device)?, &cuda_weight, EPS)?;
                assert_eq!(actual.dims(), input.dims());
                let expected = expected
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let actual = actual
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                for (a, e) in actual.iter().zip(&expected) {
                    assert!(
                        (a - e).abs() <= tolerance * (1.0 + e.abs()),
                        "{dtype:?} {:?}: {a} vs {e}",
                        input.dims()
                    );
                }
            }
        }
    }
    Ok(())
}

// transformers' order (normalise in F32, cast, then scale) fused on CUDA against the composite ops; a flipped first
// rounding (rsqrtf against sqrt of the reciprocal) carries through the weight, so two ulps
#[cfg(feature = "cuda")]
fn cast_then_scale_rms_norms_on_cuda_match_the_composite() -> inference_tensor::Result<()> {
    const EPS: f32 = 1e-6;
    const OPERAND_SCALE: f32 = 1.0;
    let device = Device::new_cuda(0)?;
    let to_vec = |t: &Tensor| t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>();
    // ulps relative to the output: 2^-7 for bf16, 2^-10 for f16; f32 allows reduction-order noise, ~8 of its ulps
    let check = |label: &str,
                 ulp: f32,
                 actual: &Tensor,
                 expected: &Tensor|
     -> inference_tensor::Result<()> {
        for (a, e) in to_vec(actual)?.iter().zip(to_vec(expected)?) {
            // sums cancel their operands (about 1 to 5 here), so errors scale with those, not the result
            assert!(
                (a - e).abs() <= ulp * e.abs().max(OPERAND_SCALE),
                "{label}: {a} vs {e}"
            );
        }
        Ok(())
    };
    // 36 and 4100 take the scalar kernels, 40 and 8200 the vec8 ones
    for dim in [36usize, 40, 4100, 8200] {
        let rows = 6;
        let values = |phase: f32, scale: f32| {
            Tensor::arange(0f32, (rows * dim) as f32, &Device::Cpu)?
                .affine(0.0007, f64::from(phase))?
                .sin()?
                .affine(f64::from(scale), 0.)?
                .reshape((rows, dim))
        };
        let weight = |phase: f32| {
            Tensor::arange(0f32, dim as f32, &Device::Cpu)?.affine(0.001, f64::from(phase))
        };
        for (dtype, ulp) in [
            (DType::BF16, 1.0 / 128.0),
            (DType::F16, 1.0 / 1024.0),
            (DType::F32, 1e-6),
        ] {
            let (x, residual) = (
                values(-1.1, 3.0)?.to_dtype(dtype)?,
                values(0.4, 2.0)?.to_dtype(dtype)?,
            );
            let (w1, w2) = (
                weight(0.7)?.to_dtype(dtype)?,
                weight(-0.2)?.to_dtype(dtype)?,
            );
            let gpu = |t: &Tensor| t.to_device(&device);
            let label = format!("{dtype:?} dim {dim}");

            let expected = super::rms_norm_cast_then_scale(&x, &w1, EPS)?;
            let actual = super::rms_norm_cast_then_scale(&gpu(&x)?, &gpu(&w1)?, EPS)?;
            check(&format!("{label} norm"), 2.0 * ulp, &actual, &expected)?;

            let expected_sum = (&residual + &expected)?;
            let actual = super::cuda_rms_norm_residual(
                &gpu(&x)?,
                &gpu(&residual)?,
                &gpu(&w1)?,
                None,
                EPS,
                true,
            )?;
            check(
                &format!("{label} residual"),
                2.0 * ulp,
                &actual,
                &expected_sum,
            )?;

            let expected_next = super::rms_norm_cast_then_scale(&expected_sum, &w2, EPS)?;
            let (sum, next) = super::cuda_rms_norm_residual_then_rms_norm(
                &gpu(&x)?,
                &gpu(&residual)?,
                (&gpu(&w1)?, EPS),
                None,
                (&gpu(&w2)?, EPS),
                true,
            )?;
            check(
                &format!("{label} residual then norm, sum"),
                2.0 * ulp,
                &sum,
                &expected_sum,
            )?;
            check(
                &format!("{label} residual then norm, norm"),
                3.0 * ulp,
                &next,
                &expected_next,
            )?;
        }
    }
    Ok(())
}

// Dense projections that loaded apart (a GGUF's ssm_beta/ssm_alpha) merge into one matmul; their views compute as before
#[test]
fn unquantized_projections_merge_into_one_matmul() -> inference_tensor::Result<()> {
    let dense =
        |rows: usize, scale: f32, bias: bool| -> inference_tensor::Result<Arc<dyn QuantMethod>> {
            let weight = (Tensor::arange(0f32, (rows * 8) as f32, &Device::Cpu)?
                .reshape((rows, 8))?
                * f64::from(scale))?;
            let bias = bias
                .then(|| Tensor::ones(rows, DType::F32, &Device::Cpu))
                .transpose()?;
            Ok(Arc::new(UnquantLinear::new(
                QuantMethodConfig::Unquantized(Linear::new(weight, bias)),
            )?))
        };
    let (b, a) = (dense(3, 0.1, false)?, dense(5, -0.2, false)?);
    let xs = Tensor::arange(0f32, 16f32, &Device::Cpu)?.reshape((2, 8))?;
    let (merged, views) = MergedDenseProjection::merge_unquantized(&[b.clone(), a.clone()])?
        .expect("dense, bias-free");
    let parts = merged.forward(&xs)?;
    for ((part, view), original) in parts.iter().zip(&views).zip([&b, &a]) {
        let expected = original.forward(&xs)?;
        for got in [part, &view.forward(&xs)?] {
            let diff = (got - &expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(diff < 1e-5, "merged projection differs by {diff}");
        }
    }
    assert!(
        MergedDenseProjection::merge_unquantized(&[b.clone(), dense(4, 0.3, true)?])?.is_none()
    );
    let wider = Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
        Linear::new(Tensor::zeros((2, 9), DType::F32, &Device::Cpu)?, None),
    ))?) as Arc<dyn QuantMethod>;
    assert!(MergedDenseProjection::merge_unquantized(&[b, wider])?.is_none());
    Ok(())
}

// Vulkan's RoPE kernel against the CPU kernel: both layouts, a partial rotation, positions and each cache row form; in
// bf16 too, against the CPU's f32 over the same rounded values
fn vulkan_rope_matches_the_cpu_kernel() -> inference_tensor::Result<()> {
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    const BATCH: usize = 2;
    const SEQ: usize = 5;
    const CACHE_ROWS: usize = 11;
    const TOLERANCE: f32 = 1e-5;
    // one bf16 rounding of a value up to 2
    const BF16_TOLERANCE: f32 = 8e-3;
    let cpu = Device::Cpu;
    for (dtype, tolerance) in [(DType::F32, TOLERANCE), (DType::BF16, BF16_TOLERANCE)] {
        let ramp = |shape: &[usize], scale: f64, offset: f64| -> inference_tensor::Result<Tensor> {
            let n: usize = shape.iter().product();
            Tensor::arange(0f32, n as f32, &cpu)?
                .affine(scale, offset)?
                .sin()?
                .to_dtype(dtype)?
                .to_dtype(DType::F32)?
                .reshape(shape)
        };
        let on_vk = |t: &Tensor| t.to_dtype(dtype)?.to_device(&vk);
        let max_diff = |a: &Tensor, b: &Tensor| -> inference_tensor::Result<f32> {
            assert_eq!(a.dtype(), dtype);
            (a.to_device(&cpu)?.to_dtype(DType::F32)? - b)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()
        };
        for (head, rot) in [(16usize, 8usize), (16, 3)] {
            let q = ramp(&[BATCH, 4, SEQ, head], 0.07, 0.1)?;
            let k = ramp(&[BATCH, 2, SEQ, head], 0.05, 0.4)?;
            for is_neox in [true, false] {
                let (cos, sin) = (
                    ramp(&[CACHE_ROWS, rot], 0.11, 0.2)?,
                    ramp(&[CACHE_ROWS, rot], 0.13, 0.5)?,
                );
                let positions = Tensor::new(&[3u32, 0, 7, 10, 2, 9, 1, 4, 8, 5], &cpu)?;
                let (want_q, want_k) = inference_quant::rotary::apply_rotary_qk(
                    &q, &k, &cos, &sin, &positions, is_neox,
                )?;
                let (got_q, got_k) = inference_quant::rotary::apply_rotary_qk(
                    &on_vk(&q)?,
                    &on_vk(&k)?,
                    &on_vk(&cos)?,
                    &on_vk(&sin)?,
                    &positions,
                    is_neox,
                )?;
                assert!(
                    max_diff(&got_q, &want_q)? < tolerance
                        && max_diff(&got_k, &want_k)? < tolerance,
                    "{dtype:?}"
                );
                for rows in [
                    vec![BATCH, SEQ, rot],
                    vec![BATCH * SEQ, rot],
                    vec![SEQ, rot],
                ] {
                    let (cos, sin) = (ramp(&rows, 0.11, 0.2)?, ramp(&rows, 0.13, 0.5)?);
                    let want = inference_quant::rotary::apply_rotary_q_preselected(
                        &q, &cos, &sin, is_neox,
                    )?;
                    let got = inference_quant::rotary::apply_rotary_q_preselected(
                        &on_vk(&q)?,
                        &on_vk(&cos)?,
                        &on_vk(&sin)?,
                        is_neox,
                    )?;
                    assert!(
                        max_diff(&got, &want)? < tolerance,
                        "{dtype:?} {rows:?} neox {is_neox}"
                    );
                }
            }
        }
    }
    Ok(())
}

// the GLU on Vulkan (the device's elementwise kernels) against the CPU's fused op, every activation
fn vulkan_fused_glu_matches_the_cpu() -> inference_tensor::Result<()> {
    use inference_quant::GluActivationType as A;
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    const TOLERANCE: f32 = 1e-5;
    let cpu = Device::Cpu;
    let a = Tensor::randn(0f32, 2.0, (7, 96), &cpu)?;
    let b = Tensor::randn(0f32, 1.0, (7, 96), &cpu)?;
    for act in [A::Silu, A::Gelu, A::Relu, A::GeluErf, A::Sigmoid] {
        let want = inference_quant::fused_glu(&a, &b, act)?;
        let got = inference_quant::fused_glu(&a.to_device(&vk)?, &b.to_device(&vk)?, act)?;
        let diff = (got.to_device(&cpu)? - &want)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        assert!(diff < TOLERANCE, "{act:?}: {diff}");
    }
    Ok(())
}

// a residual add and the RMS norm of its sum on Vulkan, fused for a decode's rows (one, a verify step's three, a
// 4096-wide row) and unfused past them, against the CPU's add and norm
fn vulkan_add_rms_norm_matches_the_cpu() -> inference_tensor::Result<()> {
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    const TOLERANCE: f32 = 1e-5;
    const EPS: f64 = 1e-6;
    let cpu = Device::Cpu;
    let max_diff = |got: &Tensor, want: &Tensor| -> inference_tensor::Result<f32> {
        (got.to_device(&cpu)? - want)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()
    };
    for (rows, cols) in [(1usize, 1024usize), (3, 2048), (1, 4096), (9, 1024)] {
        let x = Tensor::randn(0f32, 1.0, (1, rows, cols), &cpu)?;
        let residual = Tensor::randn(0f32, 3.0, (1, rows, cols), &cpu)?;
        let weight = Tensor::randn(1f32, 0.2, cols, &cpu)?;
        let sum = (&x + &residual)?;
        let want = crate::ops::rms_norm(&sum, &weight, EPS as f32)?;
        let (xv, rv, wv) = (
            x.to_device(&vk)?,
            residual.to_device(&vk)?,
            weight.to_device(&vk)?,
        );
        let fused = inference_tensor::vulkan::add_rms_norm(&xv, &rv, &wv, EPS as f32)?;
        assert_eq!(fused.is_some(), rows <= 8, "{rows} rows of {cols}");
        let norm = crate::layers::RmsNorm::from_w(wv, EPS)?;
        let (got_sum, got) = norm.forward_add_rms_norm(&xv, &rv)?;
        assert_eq!(
            max_diff(&got_sum, &sum)?,
            0.0,
            "{rows} rows of {cols}: the sum"
        );
        let diff = max_diff(&got, &want)?;
        assert!(diff < TOLERANCE, "{rows} rows of {cols}: {diff}");
    }
    Ok(())
}

// a norm, a residual add (times a scalar or not) and the next norm of the sum on Vulkan, fused for a decode's rows and
// unfused past them, against the CPU's
fn vulkan_residual_then_rms_norm_matches_the_cpu() -> inference_tensor::Result<()> {
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    const TOLERANCE: f32 = 1e-4;
    const EPS: f64 = 1e-6;
    const PRE_EPS: f64 = 1e-5;
    let cpu = Device::Cpu;
    let max_diff = |got: &Tensor, want: &Tensor| -> inference_tensor::Result<f32> {
        (got.to_device(&cpu)? - want)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()
    };
    for (rows, cols, scaled) in [
        (1usize, 3840usize, false),
        (1, 3840, true),
        (3, 2048, true),
        (1, 5120, false),
        (9, 1024, true),
    ] {
        let x = Tensor::randn(0f32, 4.0, (1, rows, cols), &cpu)?;
        let residual = Tensor::randn(0f32, 3.0, (1, rows, cols), &cpu)?;
        let pre_weight = Tensor::randn(1f32, 0.2, cols, &cpu)?;
        let weight = Tensor::randn(1f32, 0.2, cols, &cpu)?;
        let scale = Tensor::new(&[0.75f32], &cpu)?;
        let mut want_sum = (crate::ops::rms_norm(&x, &pre_weight, PRE_EPS as f32)? + &residual)?;
        if scaled {
            want_sum = want_sum.broadcast_mul(&scale)?;
        }
        let want = crate::ops::rms_norm(&want_sum, &weight, EPS as f32)?;
        let (xv, rv, sv) = (
            x.to_device(&vk)?,
            residual.to_device(&vk)?,
            scale.to_device(&vk)?,
        );
        let (pre_v, next_v) = (
            crate::layers::RmsNorm::from_w(pre_weight.to_device(&vk)?, PRE_EPS)?,
            crate::layers::RmsNorm::from_w(weight.to_device(&vk)?, EPS)?,
        );
        let fused = inference_tensor::vulkan::residual_then_rms_norm(
            &xv,
            &rv,
            (pre_v.weight(), PRE_EPS as f32),
            scaled.then_some(&sv),
            (next_v.weight(), EPS as f32),
        )?;
        assert_eq!(fused.is_some(), rows <= 8, "{rows} rows of {cols}");
        let (got_sum, got) = if scaled {
            pre_v.forward_residual_scaled_then_rms_norm(&xv, &rv, &sv, &next_v)?
        } else {
            pre_v.forward_residual_then_rms_norm(&xv, &rv, &next_v)?
        };
        let sum_diff = max_diff(&got_sum, &want_sum)?;
        assert!(
            sum_diff < TOLERANCE,
            "{rows} rows of {cols}, scaled {scaled}: the sum {sum_diff}"
        );
        let diff = max_diff(&got, &want)?;
        assert!(
            diff < TOLERANCE,
            "{rows} rows of {cols}, scaled {scaled}: {diff}"
        );
    }
    Ok(())
}

// per-head q/k/v norms and q/k RoPE in one Vulkan dispatch against the CPU's separate norms and rotation: Gemma 4's
// sliding (256) and global (512) heads, adjacent-pair rotation, a partial rotation and a few tokens
fn vulkan_qkv_norm_rope_matches_the_cpu() -> inference_tensor::Result<()> {
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    const TOLERANCE: f32 = 1e-4;
    const EPS: [f64; 3] = [1e-6, 1e-5, 1e-6];
    const TABLE_ROWS: usize = 64;
    let cpu = Device::Cpu;
    let max_diff = |got: &Tensor, want: &Tensor| -> inference_tensor::Result<f32> {
        (got.to_device(&cpu)? - want)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()
    };
    for (seq, q_heads, kv_heads, head_dim, rot, neox) in [
        (1usize, 16usize, 8usize, 256usize, 128usize, true),
        (1, 16, 1, 512, 256, true),
        (3, 4, 2, 128, 64, false),
        (2, 4, 4, 128, 32, true),
    ] {
        let x = |heads: usize| Tensor::randn(0f32, 2.0, (1, heads, seq, head_dim), &cpu);
        let (q, k, v) = (x(q_heads)?, x(kv_heads)?, x(kv_heads)?);
        let w = || Tensor::randn(1f32, 0.2, head_dim, &cpu);
        let (wq, wk, wv) = (w()?, w()?, w()?);
        let angles = Tensor::randn(0f32, 3.0, (TABLE_ROWS, rot), &cpu)?;
        let (cos, sin) = (angles.cos()?, angles.sin()?);
        let positions: Vec<u32> = (0..seq as u32).map(|t| 17 + 5 * t).collect();
        let positions = Tensor::new(positions.as_slice(), &cpu)?;
        let run = |d: &Device| -> inference_tensor::Result<(Tensor, Tensor, Tensor)> {
            crate::layers::qkv_rms_norm_rope(
                &q.to_device(d)?,
                &k.to_device(d)?,
                &v.to_device(d)?,
                &wq.to_device(d)?,
                &wk.to_device(d)?,
                &wv.to_device(d)?,
                EPS[0],
                EPS[1],
                EPS[2],
                &cos.to_device(d)?,
                &sin.to_device(d)?,
                neox,
                &positions.to_device(d)?,
            )
        };
        let want = run(&cpu)?;
        let fused =
            inference_tensor::vulkan::qkv_norm_rope(&inference_tensor::vulkan::QkvNormRope {
                q: &q.to_device(&vk)?,
                k: &k.to_device(&vk)?,
                v: &v.to_device(&vk)?,
                q_norm: (&wq.to_device(&vk)?, EPS[0] as f32),
                k_norm: (&wk.to_device(&vk)?, EPS[1] as f32),
                v_norm: (&wv.to_device(&vk)?, EPS[2] as f32),
                cos: &cos.to_device(&vk)?,
                sin: &sin.to_device(&vk)?,
                positions: &positions.to_device(&vk)?,
                is_neox: neox,
            })?;
        let Some(fused) = fused else {
            panic!("head {head_dim}, rot {rot}: the fused kernel declined");
        };
        let got = run(&vk)?;
        for (name, a, b, c) in [
            ("q", &fused.0, &got.0, &want.0),
            ("k", &fused.1, &got.1, &want.1),
            ("v", &fused.2, &got.2, &want.2),
        ] {
            for (via, t) in [("fused", a), ("layer", b)] {
                let diff = max_diff(t, c)?;
                assert!(
                    diff < TOLERANCE,
                    "seq {seq}, head {head_dim}, rot {rot}, neox {neox}: {name} {via} {diff}"
                );
            }
        }
    }
    Ok(())
}

// a per-tensor FP8 checkpoint linear keeps its E4M3 bytes on Vulkan and CUDA and matches the FP8 layer's own output on
// the CPU: the matvec to summation order, Vulkan's prompt matmul to its f16 weights; 16-bit activations to their
// output's rounding, with no conversion around the layer
fn vulkan_fp8_checkpoint_linears_keep_e4m3() -> inference_tensor::Result<()> {
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    fp8_checkpoint_linears_match_the_cpu(
        &vk,
        "pertensor-fp8-linear",
        &[(DType::F32, 1e-3), (DType::BF16, 1e-2), (DType::F16, 3e-3)],
    )?;
    let converted = inference_tensor::vulkan::cpu_fallbacks();
    assert!(converted.is_empty(), "host round trips: {converted:?}");
    Ok(())
}

// MXFP4 from ISQ on Vulkan runs as GGUF blocks on the device, matches the CPU's MXFP4 layer, writes the same UQFF
// bytes, and that UQFF loads back on Vulkan to the same output
fn vulkan_isq_mxfp4_runs_on_the_device_and_round_trips_uqff() -> inference_tensor::Result<()> {
    use inference_quant::{IsqType, QuantizeOntoGuard, Shard, UqffReader};
    use std::sync::atomic::AtomicUsize;
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    const ROWS: usize = 48;
    const COLS: usize = 256;
    const BLOCK: usize = 32;
    const PREFIX: &str = "layer";
    // the device's matvec takes its activations as q8_1 int8 blocks, the CPU layer's as they are
    const TOLERANCE: f32 = 1e-2;
    let cpu = Device::Cpu;
    let values = (0..ROWS * COLS)
        .map(|i| ((i * 2_654_435_761) % 1009) as f32 / 504.5 - 1.0)
        // the first row's blocks peak at whole powers of two and its first block is zero
        .enumerate()
        .map(|(i, v)| match (i / BLOCK, i % BLOCK) {
            (0, _) => 0.0,
            (block, 0) if i < COLS => (-(block as f32)).exp2(),
            (block, _) if i < COLS => v * (-(block as f32)).exp2(),
            _ => v * (1.0 + (i / BLOCK % 7) as f32 / 7.0),
        })
        .collect::<Vec<_>>();
    let dense = Tensor::from_vec(values, (ROWS, COLS), &cpu)?;
    let isq = |device: &Device| {
        Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
            Linear::new(dense.to_device(device)?, None),
        ))?)
        .apply_isq(
            Some(IsqType::MXFP4),
            device.clone(),
            &AtomicUsize::new(0),
            None,
            QuantizeOntoGuard::new(),
        )
    };
    let (on_cpu, on_vk) = (isq(&cpu)?, isq(&vk)?);
    assert_eq!(on_vk.name(), "gguf-raw");
    let x = Tensor::from_vec(
        (0..3 * COLS)
            .map(|i| ((i * 40_503) % 97) as f32 / 48.5 - 1.0)
            .collect(),
        (3, COLS),
        &cpu,
    )?;
    let want = on_cpu.forward(&x)?;
    let close = |label: &str, got: &Tensor| -> inference_tensor::Result<()> {
        let got = got.to_device(&cpu)?;
        let peak = want.abs()?.max_all()?.to_scalar::<f32>()?;
        let error = (&got - &want)?.abs()?.max_all()?.to_scalar::<f32>()? / peak;
        assert!(error < TOLERANCE, "{label}: {error}");
        Ok(())
    };
    #[cfg(feature = "vulkan")]
    let count = inference_tensor::vulkan::count_dispatches();
    close("isq on vulkan", &on_vk.forward(&x.to_device(&vk)?)?)?;
    #[cfg(feature = "vulkan")]
    assert!(
        count
            .counts()
            .iter()
            .any(|(name, _)| name.contains("mxfp4")),
        "no MXFP4 kernel ran: {:?}",
        count.counts()
    );
    let (cpu_uqff, vk_uqff) = (
        on_cpu.serialize_uqff(PREFIX, IsqType::MXFP4)?,
        on_vk.serialize_uqff(PREFIX, IsqType::MXFP4)?,
    );
    assert_eq!(cpu_uqff.len(), vk_uqff.len());
    for (a, b) in cpu_uqff.iter().zip(&vk_uqff) {
        use safetensors::View;
        assert_eq!((a.name(), a.shape()), (b.name(), b.shape()));
        assert_eq!(a.data(), b.data(), "{} differs", a.name());
    }
    let mut tensors = inference_quant::uqff_version_tensors();
    tensors.extend(vk_uqff);
    let file = tempfile::Builder::new().suffix(".uqff").tempfile()?;
    safetensors::serialize_to_file(tensors.iter().map(|t| (t.name(), t)), None, file.path())
        .map_err(inference_tensor::Error::wrap)?;
    let reader = UqffReader::open(&[file.path().to_path_buf()])?;
    let loaded = reader
        .load_linear(PREFIX, &vk, Shard::default())?
        .expect("the layer is in the file");
    assert_eq!(loaded.name(), "gguf-raw");
    close("uqff on vulkan", &loaded.forward(&x.to_device(&vk)?)?)
}

// AFQ checkpoint linears at every width dequantize on Vulkan to the CPU's exact values in each model dtype (the 3- and
// 6-bit codes straddling words), and their forward matches the CPU's with the activations in that dtype
fn vulkan_afq_linears_match_the_cpu() -> inference_tensor::Result<()> {
    use inference_quant::{IsqType, QuantizeOntoGuard};
    use std::sync::atomic::AtomicUsize;
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    const ROWS: usize = 48;
    const COLS: usize = 256;
    const TOKENS: [usize; 2] = [1, 33];
    let cpu = Device::Cpu;
    let values = (0..ROWS * COLS)
        .map(|i| ((i * 2_654_435_761) % 1009) as f32 / 504.5 - 1.0)
        .collect::<Vec<_>>();
    let dense = Tensor::from_vec(values, (ROWS, COLS), &cpu)?;
    for (ty, bits) in [
        (IsqType::AFQ2, 2),
        (IsqType::AFQ3, 3),
        (IsqType::AFQ4, 4),
        (IsqType::AFQ6, 6),
        (IsqType::AFQ8, 8),
    ] {
        let layer = Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
            Linear::new(dense.clone(), None),
        ))?)
        .apply_isq(
            Some(ty),
            cpu.clone(),
            &AtomicUsize::new(0),
            None,
            QuantizeOntoGuard::new(),
        )?;
        let inner = layer.afq_inner().expect("AFQ ISQ makes an AFQ layer");
        let tensors = HashMap::from([
            ("layer.weight".to_string(), inner.w_q),
            ("layer.scales".to_string(), inner.scales),
            ("layer.biases".to_string(), inner.biases),
        ]);
        let config = Some(inference_quant::QuantizedConfig::Afq {
            bits,
            group_size: inner.group_size as usize,
        });
        for (dtype, tolerance) in [(DType::F32, 1e-3), (DType::BF16, 1e-2), (DType::F16, 3e-3)] {
            let layer = |device: &Device| {
                let vb =
                    ShardedSafeTensors::wrap(tensors.clone(), dtype, device.clone()).pp("layer");
                inference_quant::ReplicatedLayer::new(COLS, ROWS, &config, false, vb)
            };
            let (on_cpu, on_vk) = (layer(&cpu)?, layer(&vk)?);
            let want = on_cpu.dequantize_w()?;
            #[cfg(feature = "vulkan")]
            let count = inference_tensor::vulkan::count_dispatches();
            let got = on_vk.dequantize_w()?.to_device(&cpu)?;
            #[cfg(feature = "vulkan")]
            assert_eq!(
                count.of("afq_dequant"),
                1,
                "AFQ{bits} {dtype:?} dequantized off the device"
            );
            assert_eq!(got.dtype(), want.dtype());
            let diff = (got.to_dtype(DType::F32)? - want.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert_eq!(
                diff, 0.0,
                "AFQ{bits} {dtype:?}: dequantized weights differ by {diff}"
            );
            for tokens in TOKENS {
                let x = Tensor::from_vec(
                    (0..tokens * COLS)
                        .map(|i| ((i * 40_503) % 97) as f32 / 48.5 - 1.0)
                        .collect(),
                    (tokens, COLS),
                    &cpu,
                )?
                .to_dtype(dtype)?;
                let want = on_cpu.forward(&x)?.to_dtype(DType::F32)?;
                let got = on_vk.forward(&x.to_device(&vk)?)?;
                assert_eq!(got.dtype(), dtype);
                let got = got.to_device(&cpu)?.to_dtype(DType::F32)?;
                let peak = want.abs()?.max_all()?.to_scalar::<f32>()?;
                let error = (&got - &want)?.abs()?.max_all()?.to_scalar::<f32>()? / peak;
                assert!(
                    error < tolerance,
                    "AFQ{bits} {dtype:?}, {tokens} tokens: {error}"
                );
            }
        }
    }
    Ok(())
}

// bitsandbytes weights (NF4, FP4, and NF4 under an int8 nested absmax) dequantize on Vulkan to the CPU's exact values,
// every byte value present, as f32, bf16 and f16
fn vulkan_bnb_dequantization_matches_the_cpu() -> inference_tensor::Result<()> {
    use inference_quant::{BnbDType, BnbLinear, BnbQuantParams, BnbQuantType};
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    const OUT: usize = 64;
    const COLS: usize = 512;
    const BLOCK: usize = 64;
    const NESTED_BLOCK: usize = 256;
    const NESTED_OFFSET: f64 = 0.05;
    let cpu = Device::Cpu;
    let n = OUT * COLS;
    let blocks = n / BLOCK;
    let bytes = |count: usize, seed: usize| -> Vec<u8> {
        (0..count)
            .map(|i| ((i * 2_654_435_761 + seed) % 256) as u8)
            .collect()
    };
    let weight = Tensor::from_vec(bytes(n / 2, 1), (n / 2, 1), &cpu)?;
    let absmax: Vec<f32> = (0..blocks).map(|i| 0.5 + (i % 7) as f32 * 0.25).collect();
    let nf4_map: Vec<f32> = (0u8..16).map(|i| f32::from(i) / 7.5 - 1.0).collect();
    let nested_map: Vec<f32> = (0u16..256).map(|i| f32::from(i) / 255.0 - 0.3).collect();
    let nested_absmax: Vec<f32> = (0..blocks / NESTED_BLOCK)
        .map(|i| 0.75 + i as f32 * 0.5)
        .collect();
    let layer = |device: &Device, ty: BnbQuantType, nested: bool, dtype: BnbDType| {
        let code = Tensor::from_vec(nf4_map.clone(), 16, device)?;
        let params = if nested {
            BnbQuantParams {
                absmax: Tensor::from_vec(bytes(blocks, 5), blocks, device)?,
                code,
                blocksize: BLOCK,
                shape: Some((OUT, COLS).into()),
                nested: Some(Arc::new(BnbQuantParams {
                    absmax: Tensor::from_vec(nested_absmax.clone(), nested_absmax.len(), device)?,
                    code: Tensor::from_vec(nested_map.clone(), 256, device)?,
                    blocksize: NESTED_BLOCK,
                    shape: None,
                    nested: None,
                    offset: None,
                    dtype: BnbDType::F32,
                })),
                offset: Some(NESTED_OFFSET),
                dtype,
            }
        } else {
            BnbQuantParams {
                absmax: Tensor::from_vec(absmax.clone(), blocks, device)?,
                code,
                blocksize: BLOCK,
                shape: Some((OUT, COLS).into()),
                nested: None,
                offset: None,
                dtype,
            }
        };
        <BnbLinear as QuantMethod>::new(QuantMethodConfig::Bnb {
            weight: weight.to_device(device)?,
            bias: None,
            params,
            quant_ty: ty,
        })
    };
    for (ty, nested) in [
        (BnbQuantType::Nf4, false),
        (BnbQuantType::Fp4, false),
        (BnbQuantType::Nf4, true),
    ] {
        for dtype in [BnbDType::F32, BnbDType::BF16, BnbDType::F16] {
            let want = layer(&cpu, ty, nested, dtype)?
                .dequantize_w()?
                .to_dtype(DType::F32)?;
            let got = layer(&vk, ty, nested, dtype)?.dequantize_w()?;
            let got = got.to_device(&cpu)?.to_dtype(DType::F32)?;
            assert_eq!(got.dims(), want.dims());
            let (got, want) = (
                got.flatten_all()?.to_vec1::<f32>()?,
                want.flatten_all()?.to_vec1::<f32>()?,
            );
            let differ = got
                .iter()
                .zip(&want)
                .filter(|(g, w)| g.to_bits() != w.to_bits())
                .count();
            assert_eq!(
                differ, 0,
                "{ty:?} nested {nested} {dtype:?}: {differ} of {n} values differ"
            );
        }
    }
    Ok(())
}

// HQQ codes cast and packed on Vulkan as the CPU casts (`as u8`) and packs them, and dequantized to the CPU's values
// in f32, bf16 and f16 scales (each step rounded in the scales' dtype)
fn vulkan_hqq_codes_match_the_cpu() -> inference_tensor::Result<()> {
    use inference_tensor::vulkan::{hqq_dequantize, pack_nibbles};
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    const ROWS: usize = 64;
    const COLS: usize = 96;
    let cpu = Device::Cpu;
    let edges = [-3.0f32, 0.0, 0.99, 3.7, 254.9, 255.0, 300.0, f32::NAN];
    let floats: Vec<f32> = (0..ROWS * COLS)
        .map(|i| {
            edges
                .get(i)
                .copied()
                .unwrap_or(((i * 2_654_435_761) % 256) as f32)
        })
        .collect();
    let cast: Vec<u8> = floats.iter().map(|&v| v as u8).collect();
    let got = Tensor::from_vec(floats, (ROWS, COLS), &vk)?.to_dtype(DType::U8)?;
    assert_eq!(got.flatten_all()?.to_vec1::<u8>()?, cast);

    let nibbles: Vec<f32> = (0..ROWS * COLS)
        .map(|i| ((i * 7 + i / 5) % 16) as f32)
        .collect();
    let half = ROWS / 2 * COLS;
    let want: Vec<u8> = (0..half)
        .map(|i| ((nibbles[i] as u8) << 4) | nibbles[i + half] as u8)
        .collect();
    let packed = pack_nibbles(&Tensor::from_vec(nibbles.clone(), (ROWS, COLS), &vk)?)?
        .expect("the kernel takes the codes");
    assert_eq!(packed.dims(), &[ROWS / 2, COLS]);
    assert_eq!(packed.flatten_all()?.to_vec1::<u8>()?, want);

    let codes8 = Tensor::from_vec(cast, (ROWS, COLS), &cpu)?;
    let scales: Vec<f32> = (0..COLS).map(|j| 0.01 + j as f32 * 0.0137).collect();
    let zeros: Vec<f32> = (0..COLS).map(|j| 3.3 + (j % 11) as f32 * 0.71).collect();
    for dtype in [DType::F32, DType::BF16, DType::F16] {
        let s = Tensor::from_vec(scales.clone(), COLS, &cpu)?.to_dtype(dtype)?;
        let z = Tensor::from_vec(zeros.clone(), COLS, &cpu)?.to_dtype(dtype)?;
        let level = |codes: &Tensor| codes.to_dtype(dtype)?.broadcast_sub(&z)?.broadcast_mul(&s);
        let nibble_codes = Tensor::from_vec(nibbles.clone(), (ROWS, COLS), &cpu)?;
        for (bits, codes, want) in [
            (8, codes8.clone(), level(&codes8.to_dtype(DType::F32)?)?),
            (4, packed.to_device(&cpu)?, level(&nibble_codes)?),
        ] {
            let got = hqq_dequantize(
                &codes.to_device(&vk)?,
                &s.to_device(&vk)?,
                &z.to_device(&vk)?,
                bits,
            )?
            .expect("the kernel takes the codes");
            assert_eq!(got.dims(), want.dims());
            let bits_of = |t: &Tensor| -> inference_tensor::Result<Vec<u32>> {
                Ok(t.to_device(&cpu)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?
                    .into_iter()
                    .map(f32::to_bits)
                    .collect())
            };
            assert_eq!(bits_of(&got)?, bits_of(&want)?, "{bits}-bit {dtype:?}");
        }
    }
    Ok(())
}

// every E4M3 byte but NaN (subnormals and zeros included) under a block scale grid, through Vulkan's matvec at each row
// count it takes and its dequantization to f32, bf16 and f16, against the CPU's conversion
fn vulkan_fp8_kernels_decode_every_e4m3_value() -> inference_tensor::Result<()> {
    use inference_tensor::vulkan::{FP8_MATVEC_MAX_ROWS, fp8_dequantize, fp8_mat_vec};
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    const ROWS: usize = 40;
    const COLS: usize = 512;
    const BLOCK: [usize; 2] = [16, 128];
    const NANS: [u8; 2] = [0x7f, 0xff];
    const TOLERANCE: f32 = 1e-5;
    let cpu = Device::Cpu;
    let values: Vec<float8::F8E4M3> = (0..ROWS * COLS)
        .map(|i| ((i * 2_654_435_761) % 256) as u8)
        .map(|b| float8::F8E4M3::from_bits(if NANS.contains(&b) { 0 } else { b }))
        .collect();
    let grid = (ROWS.div_ceil(BLOCK[0]), COLS.div_ceil(BLOCK[1]));
    let scale_of =
        |row: usize, col: usize| ((row / BLOCK[0]) * grid.1 + col / BLOCK[1] + 1) as f32 * 0.25;
    let dense: Vec<f32> = (0..ROWS * COLS)
        .map(|i| values[i].to_f32() * scale_of(i / COLS, i % COLS))
        .collect();
    let scales: Vec<f32> = (0..grid.0 * grid.1)
        .map(|i| scale_of(i / grid.1 * BLOCK[0], i % grid.1 * BLOCK[1]))
        .collect();
    let weight = Tensor::from_vec(values, (ROWS, COLS), &cpu)?;
    let scales = Tensor::from_vec(scales, grid, &cpu)?;
    let dense = Tensor::from_vec(dense, (ROWS, COLS), &cpu)?;
    let (w, s) = (weight.to_device(&vk)?, scales.to_device(&vk)?);
    let relative = |got: &Tensor, want: &Tensor| -> inference_tensor::Result<f32> {
        let peak = want.abs()?.max_all()?.to_scalar::<f32>()?;
        Ok((got - want)?.abs()?.max_all()?.to_scalar::<f32>()? / peak)
    };
    for dtype in [DType::F32, DType::BF16, DType::F16] {
        let got = fp8_dequantize(&w, &s, BLOCK, dtype)?.expect("the kernel takes the grid");
        let want = dense.to_dtype(dtype)?.to_dtype(DType::F32)?;
        let error = relative(&got.to_device(&cpu)?.to_dtype(DType::F32)?, &want)?;
        assert!(error == 0.0, "{dtype:?}: {error}");
    }
    for rows in 1..=FP8_MATVEC_MAX_ROWS {
        let x = Tensor::randn(0f32, 1.0, (rows, COLS), &cpu)?;
        let got =
            fp8_mat_vec(&x.to_device(&vk)?, &w, &s, BLOCK)?.expect("the kernel takes the rows");
        let want = x.matmul(&dense.t()?)?;
        let error = relative(&got.to_device(&cpu)?, &want)?;
        assert!(error < TOLERANCE, "{rows} rows: {error}");
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_fp8_checkpoint_linears_keep_e4m3() -> inference_tensor::Result<()> {
    // a cuTile build registers its own FP8 kernels
    if cfg!(feature = "cutile") {
        return Ok(());
    }
    fp8_checkpoint_linears_match_the_cpu(
        &Device::new_cuda(0)?,
        "pertensor-fp8-linear",
        &[(DType::F32, 1e-5)],
    )
}

// `dtypes` the activations' dtypes and each one's tolerance, the CPU taking the same values as f32
fn fp8_checkpoint_linears_match_the_cpu(
    gpu: &Device,
    kept_as: &str,
    dtypes: &[(DType, f32)],
) -> inference_tensor::Result<()> {
    const ROWS: usize = 63;
    const COLS: usize = 512;
    let cpu = Device::Cpu;
    // seeded draws: whole multiples of 1/8 within +-16, E4M3's grid
    let draw = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 2_654_435_761 + salt) % 257) as f32 / 8.0 - 16.0)
            .collect()
    };
    let weight =
        Tensor::from_vec(draw(ROWS * COLS, 7), (ROWS, COLS), &cpu)?.to_dtype(DType::F8E4M3)?;
    let tensors = HashMap::from([
        ("layer.weight".to_string(), weight),
        (
            "layer.weight_scale".to_string(),
            Tensor::new(0.01f32, &cpu)?,
        ),
    ]);
    let config = Some(inference_quant::QuantizedConfig::Fp8 {
        weight_block_size: None,
        activation_scheme: None,
        fmt: None,
        modules_to_not_convert: Vec::new(),
        mxfp4_experts: None,
    });
    let layer = |device: &Device| {
        let vb = ShardedSafeTensors::wrap(tensors.clone(), DType::F32, device.clone()).pp("layer");
        inference_quant::ReplicatedLayer::new(COLS, ROWS, &config, false, vb)
    };
    let (on_cpu, on_gpu) = (layer(&cpu)?, layer(gpu)?);
    assert_eq!(on_gpu.name(), kept_as);
    for &(dtype, tolerance) in dtypes {
        for tokens in [1usize, 5, 33] {
            let x = Tensor::from_vec(draw(tokens * COLS, tokens), (tokens, COLS), &cpu)?
                .to_dtype(dtype)?;
            let want = on_cpu.forward(&x.to_dtype(DType::F32)?)?;
            let got = on_gpu.forward(&x.to_device(gpu)?)?;
            assert_eq!(got.dtype(), dtype);
            let got = got.to_device(&cpu)?.to_dtype(DType::F32)?;
            let peak = want.abs()?.max_all()?.to_scalar::<f32>()?;
            let error = (&got - &want)?.abs()?.max_all()?.to_scalar::<f32>()? / peak;
            assert!(error < tolerance, "{dtype:?}, {tokens} tokens: {error}");
        }
    }
    Ok(())
}

// raw GGUF weights on Vulkan (the int8 matvec at 1-2 tokens, its unrolled build at 3-8 or the verify matvec on
// matrix cores, the prompt matmul past 8) against the CPU's dequantization, with the activations rounded as the
// kernels take them (quantize_q8_1's int8 blocks, or f16 for the matrix-core kernels); IQ4_KS's row scale is copied into each block at upload, IQ4_XS and
// IQ4_NL share its table
fn vulkan_raw_gguf_matmuls_match_the_dequantized_weight() -> inference_tensor::Result<()> {
    use inference_quant::{GgufRawMatMul, GgufType, RawGgufTensor};
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    // an odd row count leaves a matvec workgroup's second row past the matrix
    const ROWS: usize = 63;
    const COLS: usize = 512;
    const QK: usize = 32;
    // the largest error over the largest output: the matvecs' summation order, the prompt matmul's f16 weights too
    const MATVEC_TOLERANCE: f32 = 1e-5;
    const MATMUL_TOLERANCE: f32 = 1e-3;
    const MATVEC_MAX_TOKENS: usize = 8;
    // the types and fewest tokens the Vulkan verify matvec on matrix cores takes (f16 activations)
    const MVC_TYPES: [GgufType; 1] = [GgufType::Iq4Ks];
    const MVC_MIN_TOKENS: usize = 6;
    const MVC_MIN_VALUES: usize = 40 << 20;
    const MVC_ROWS: usize = 8193;
    const MVC_COLS: usize = 5120;
    let cpu = Device::Cpu;
    let mut state = 0x2545_f491_u32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    // the activations' own stream: `next` is Copy, so a moved copy would repeat the weights' draws
    fn xorshift(state: &mut u32) -> u32 {
        *state ^= *state << 13;
        *state ^= *state >> 17;
        *state ^= *state << 5;
        *state
    }
    let mut x_state = 0x9e37_79b9_u32;
    // whole multiples of a power-of-two block scale with a +-127 a block, which int8 blocks and f16 hold exactly: a
    // random value within the GPU reciprocal's last bit of a half rounds the other way, moving its row past the int8 bar
    let mut activations = move |batch: usize, cols: usize| -> Vec<f32> {
        let mut next = || xorshift(&mut x_state);
        let mut x = Vec::with_capacity(batch * cols);
        for block in 0..batch * cols / QK {
            let d = 1.0 / f32::from(1u8 << (3 + block % 4));
            let peak = (next() as usize) % QK;
            for j in 0..QK {
                let q = if j == peak {
                    127
                } else {
                    (next() % 255) as i32 - 127
                };
                let sign = if j == peak && next() % 2 == 0 {
                    -1.0
                } else {
                    1.0
                };
                #[allow(clippy::cast_precision_loss)]
                x.push(sign * q as f32 * d);
            }
        }
        x
    };
    // the small shape through every kernel (63 rows: a partial workgroup), then a large shape at verify widths: IQ4_KS
    // past the matrix-core verify matvec's weight size, Q6_K through the int8 multi-row matvec
    let cases: [(GgufType, usize, usize, &[usize]); 7] = [
        (GgufType::Iq4Ks, ROWS, COLS, &[1, 2, 3, 5, 8, 33]),
        (GgufType::Nvfp4, ROWS, COLS, &[1, 2, 3, 5, 8, 33]),
        (GgufType::Iq4Xs, ROWS, COLS, &[1, 2, 3, 5, 8, 33]),
        (GgufType::Iq4Nl, ROWS, COLS, &[1, 2, 3, 5, 8, 33]),
        (GgufType::Q6K, ROWS, COLS, &[1, 2, 3, 5, 8, 33]),
        (GgufType::Iq4Ks, MVC_ROWS, MVC_COLS, &[5, 6, 8]),
        (GgufType::Q6K, MVC_ROWS, MVC_COLS, &[5, 6, 8]),
    ];
    for (ty, rows, cols, batches) in cases {
        let row_bytes = ty.row_bytes(cols).expect("whole blocks");
        let mut bytes: Vec<u8> = (0..rows * row_bytes).map(|_| next() as u8).collect();
        for (i, row) in bytes.chunks_exact_mut(row_bytes).enumerate() {
            let scale = 0.0005 + 0.0002 * (i % 5) as f32;
            if ty.has_row_scale() {
                row[..4].copy_from_slice(&scale.to_le_bytes());
                continue;
            }
            // NVFP4's four UE4M3 sub-block scales lead each block: subnormals (2^-9 steps) up to 2^0
            if ty == GgufType::Nvfp4 {
                for block in row.chunks_exact_mut(ty.type_size()) {
                    block[..4].iter_mut().for_each(|s| *s = 1 + *s % 0x38);
                }
                continue;
            }
            // Q6_K keeps its d last
            let d_at = if ty == GgufType::Q6K {
                ty.type_size() - 2
            } else {
                0
            };
            for block in row.chunks_exact_mut(ty.type_size()) {
                block[d_at..d_at + 2].copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
            }
        }
        let weight =
            RawGgufTensor::new(ty, &[rows, cols], bytes.clone(), &cpu)?.dequantize(&cpu)?;
        let gpu = GgufRawMatMul::new(RawGgufTensor::new(ty, &[rows, cols], bytes, &vk)?, None);
        for &batch in batches {
            let xs = Tensor::from_vec(activations(batch, cols), (batch, cols), &cpu)?;
            let got = gpu.forward(&xs.to_device(&vk)?)?.to_device(&cpu)?;
            let want = xs.matmul(&weight.t()?)?;
            let peak = want.abs()?.max_all()?.to_scalar::<f32>()?;
            let error = (&got - &want)?.abs()?.max_all()?.to_scalar::<f32>()? / peak;
            // the int8 matvecs within MATVEC_TOLERANCE; the f16 kernels (the prompt matmuls; the verify matvec on
            // matrix cores where the type and device have one) within MATMUL_TOLERANCE
            let int8_ok = error < MATVEC_TOLERANCE;
            let f16_ok = error < MATMUL_TOLERANCE;
            let within = if batch > MATVEC_MAX_TOKENS {
                f16_ok
            } else if batch >= MVC_MIN_TOKENS
                && MVC_TYPES.contains(&ty)
                && rows * cols >= MVC_MIN_VALUES
            {
                int8_ok || f16_ok
            } else {
                int8_ok
            };
            assert!(within, "{ty:?} batch {batch}: error {error:e}");
        }
    }
    Ok(())
}

// ModelOpt NVFP4 experts with a second-level scale apiece run as one Vulkan stack of llama.cpp blocks, each expert's
// scale on its outputs: decode and prompt routes against the CPU's stack of the same checkpoint
fn vulkan_checkpoint_nvfp4_experts_keep_each_experts_scale() -> inference_tensor::Result<()> {
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    checkpoint_nvfp4_experts_case(&vk)
}

// CUDA below Blackwell reads them as the same GGUF stack, its expert scales on the GGUF expert kernels
#[cfg(feature = "cuda")]
fn cuda_checkpoint_nvfp4_experts_keep_each_experts_scale() -> inference_tensor::Result<()> {
    checkpoint_nvfp4_experts_case(&Device::new_cuda(0)?)
}

#[cfg_attr(not(any(feature = "cuda", feature = "vulkan")), allow(dead_code))]
fn checkpoint_nvfp4_experts_case(gpu: &Device) -> inference_tensor::Result<()> {
    use crate::moe::{ExpertProjNames, MoEExperts, MoEExpertsConfig};
    const EXPERTS: usize = 4;
    const TOP_K: usize = 2;
    const HIDDEN: usize = 128;
    const INTERMEDIATE: usize = 64;
    const NVFP4_GROUP: usize = 16;
    // activations go through int8 blocks on the device: 0.5-1.1 % on these inputs
    const TOLERANCE: f32 = 2e-2;
    let cpu = Device::Cpu;
    let mut tensors = HashMap::new();
    for e in 0..EXPERTS {
        for (p, (name, rows, cols)) in [
            ("gate_proj", INTERMEDIATE, HIDDEN),
            ("up_proj", INTERMEDIATE, HIDDEN),
            ("down_proj", HIDDEN, INTERMEDIATE),
        ]
        .into_iter()
        .enumerate()
        {
            let seed = e * 3 + p;
            let prefix = format!("experts.{e}.{name}");
            let codes = (0..rows * cols / 2)
                .map(|i| ((i * 2_654_435_761 + seed * 97) >> 7) as u8)
                .collect();
            tensors.insert(
                format!("{prefix}.weight"),
                Tensor::from_vec(codes, (rows, cols / 2), &cpu)?,
            );
            let scales = (0..rows * cols / NVFP4_GROUP)
                .map(|i| 0.25 + ((i + seed) % 7) as f32 / 8.0)
                .collect();
            tensors.insert(
                format!("{prefix}.weight_scale"),
                Tensor::from_vec(scales, (rows, cols / NVFP4_GROUP), &cpu)?
                    .to_dtype(DType::F8E4M3)?,
            );
            // unlike across experts and projections, so a scale read from the wrong expert shows
            let global = 0.01 * (1 + seed) as f32;
            tensors.insert(
                format!("{prefix}.weight_scale_2"),
                Tensor::new(&[global], &cpu)?,
            );
        }
    }
    let config = serde_json::from_value::<inference_quant::QuantizedConfig>(serde_json::json!({
        "quant_method": "modelopt",
        "quant_algo": "W4A16_NVFP4",
        "group_size": NVFP4_GROUP
    }))
    .map_err(inference_tensor::Error::msg)?;
    let cfg = MoEExpertsConfig {
        num_experts: EXPERTS,
        num_experts_per_tok: TOP_K,
        hidden_size: HIDDEN,
        moe_intermediate_size: INTERMEDIATE,
        expert_proj_names: ExpertProjNames::DEFAULT,
        gated: true,
    };
    let experts = |device: &Device| {
        let comm = Arc::new(inference_quant::Comm::from_device(
            inference_quant::Id::new(),
            device,
            0,
            1,
        )?);
        MoEExperts::new(
            &cfg,
            ShardedSafeTensors::wrap(tensors.clone(), DType::F32, device.clone()),
            device.clone(),
            &comm,
            false,
            &Some(config.clone()),
            crate::layers::Activation::Silu,
        )
    };
    let (on_gpu, on_cpu) = (experts(gpu)?, experts(&cpu)?);
    assert!(
        !gpu.is_vulkan() || on_gpu.is_vulkan_stack(),
        "checkpoint NVFP4 experts take the Vulkan stack"
    );
    // seeded inputs: a tolerance near the int8 activations' error needs the same draws every run
    let wave = |n: usize, phase: f32| (0..n).map(move |i| (i as f32 * 0.7393 + phase).sin());
    let mut errors = Vec::new();
    for tokens in [1usize, 2, 40] {
        let x =
            Tensor::from_iter(wave(tokens * HIDDEN, 0.3), &cpu)?.reshape((1, tokens, HIDDEN))?;
        let ids = (0..tokens * TOP_K)
            .map(|s| ((s * 3 + s / TOP_K) % EXPERTS) as u32)
            .collect::<Vec<_>>();
        let ids = Tensor::from_vec(ids, (tokens, TOP_K), &cpu)?;
        let weights = Tensor::from_iter(wave(tokens * TOP_K, 1.1).map(f32::abs), &cpu)?
            .reshape((tokens, TOP_K))?;
        let want = on_cpu.forward(&x, weights.clone(), &ids)?;
        let got = on_gpu.forward(
            &x.to_device(gpu)?,
            weights.to_device(gpu)?,
            &ids.to_device(gpu)?,
        )?;
        let peak = want.abs()?.max_all()?.to_scalar::<f32>()?;
        let error = (got.to_device(&cpu)? - &want)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?
            / peak;
        errors.push((tokens, error));
    }
    assert!(errors.iter().all(|&(_, e)| e < TOLERANCE), "{errors:?}");
    Ok(())
}

// AFQ experts packed from known codes: `[experts, out, cols]`, a scale and an offset a group, a bias an output
struct PackedExperts {
    layer: inference_quant::AfqLayer,
    // the f64 weights and biases the codes stand for
    weights: Vec<f64>,
    biases: Vec<f64>,
    out: usize,
    cols: usize,
}

const AFQ_EXPERTS: usize = 5;
// batch, tokens, experts a token
const AFQ_ROUTED: (usize, usize, usize) = (2, 3, 2);
// a token that names expert 1 twice, and none that names expert 3
const AFQ_ROUTES: [u32; 12] = [4, 0, 1, 1, 0, 2, 2, 4, 0, 1, 4, 2];

// a fixed scramble of `i`
fn scrambled(i: usize) -> u32 {
    ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 33) as u32
}

// 201 values in steps of `step`, exact in every float dtype for a power of two
fn stepped(
    shape: &[usize],
    seed: usize,
    step: f32,
    dtype: DType,
    device: &Device,
) -> inference_tensor::Result<Tensor> {
    let values = (0..shape.iter().product())
        .map(|i| ((scrambled(i * 31 + seed) % 201) as f32 - 100.0) * step)
        .collect::<Vec<_>>();
    Tensor::from_vec(values, shape, device)?.to_dtype(dtype)
}

fn host_f64(t: &Tensor) -> inference_tensor::Result<Vec<f64>> {
    let values = t.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
    let values = values.flatten_all()?.to_vec1::<f32>()?;
    Ok(values.into_iter().map(f64::from).collect())
}

impl PackedExperts {
    fn new(
        (bits, group): (inference_quant::AfqBits, inference_quant::AfqGroupSize),
        (out, cols): (usize, usize),
        with_bias: bool,
        dtype: DType,
        device: &Device,
    ) -> inference_tensor::Result<Self> {
        const WORD: usize = u32::BITS as usize;
        let (width, g) = (bits as usize, group as usize);
        let rows = AFQ_EXPERTS * out;
        let words = cols * width / WORD;
        let codes = (0..rows * cols)
            .map(|i| scrambled(i) & ((1 << width) - 1))
            .collect::<Vec<_>>();
        // a row's codes back to back, the lowest bits first
        let mut packed = vec![0u32; rows * words];
        for (i, code) in codes.iter().enumerate() {
            for bit in 0..width {
                let at = i % cols * width + bit;
                packed[i / cols * words + at / WORD] |= ((code >> bit) & 1) << (at % WORD);
            }
        }
        let groups = [AFQ_EXPERTS, out, cols / g];
        let scales = stepped(&groups, 1, 1.0 / 1024.0, dtype, device)?;
        let offsets = stepped(&groups, 2, 1.0 / 256.0, dtype, device)?;
        let bias = stepped(&[AFQ_EXPERTS, out], 3, 1.0 / 64.0, dtype, device)?;
        let (host_scales, host_offsets) = (host_f64(&scales)?, host_f64(&offsets)?);
        Ok(Self {
            weights: codes
                .iter()
                .enumerate()
                .map(|(i, &code)| host_offsets[i / g] + f64::from(code) * host_scales[i / g])
                .collect(),
            biases: if with_bias {
                host_f64(&bias)?
            } else {
                vec![0.0; rows]
            },
            layer: inference_quant::AfqLayer::from_parts(
                Tensor::from_vec(packed, (AFQ_EXPERTS, out, words), device)?,
                scales,
                offsets,
                with_bias.then_some(bias),
                bits,
                group,
            ),
            out,
            cols,
        })
    }

    // each route's outputs for its row of `x` (`k` rows a token, or one its experts share), with the terms' summed size
    fn products(&self, x: &[f64]) -> Vec<(f64, f64)> {
        let shared = AFQ_ROUTES.len() * self.cols / x.len();
        let mut products = Vec::with_capacity(AFQ_ROUTES.len() * self.out);
        for (slot, &expert) in AFQ_ROUTES.iter().enumerate() {
            let x = &x[slot / shared * self.cols..][..self.cols];
            for row in (expert as usize * self.out..).take(self.out) {
                let terms = x.iter().zip(&self.weights[row * self.cols..]);
                let start = (self.biases[row], self.biases[row].abs());
                products.push(terms.fold(start, |(sum, size), (x, w)| {
                    (sum + x * w, size + (x * w).abs())
                }));
            }
        }
        products
    }
}

// every width, group and dtype: each token's row through the experts its ids name, in each shape callers pass
fn afq_gathers_match_the_exact_products(device: &Device) -> inference_tensor::Result<()> {
    use inference_quant::{AfqBits, AfqGroupSize};
    let (b, s, k) = AFQ_ROUTED;
    let dtypes = [
        (DType::F32, f64::from(f32::EPSILON)),
        (DType::BF16, half::bf16::EPSILON.to_f64()),
        (DType::F16, half::f16::EPSILON.to_f64()),
    ];
    let quants = [
        AfqBits::Two,
        AfqBits::Three,
        AfqBits::Four,
        AfqBits::Six,
        AfqBits::Eight,
    ]
    .into_iter()
    .flat_map(|bits| {
        [AfqGroupSize::Low, AfqGroupSize::Med, AfqGroupSize::High].map(|group| (bits, group))
    });
    for (quant, (dtype, unit)) in quants.flat_map(|quant| dtypes.map(|dtype| (quant, dtype))) {
        for (dims, with_bias) in [
            ((13, 3 * quant.1 as usize), true),
            ((24, 512), false),
            ((9, 128), true),
        ] {
            let experts = PackedExperts::new(quant, dims, with_bias, dtype, device)?;
            let (out, cols) = dims;
            for (x_dims, ids) in [
                (vec![b * s, 1, cols], vec![b * s, k]),
                (vec![b, s, 1, 1, cols], vec![b, s, k]),
                (vec![b * s, k, cols], vec![b * s, k]),
                (vec![b, s, k, cols], vec![b, s, k]),
                (vec![b, s, k, 1, cols], vec![b, s, k]),
            ] {
                let case = format!("{quant:?} {dtype:?} to {out}, {x_dims:?} through {ids:?}");
                let x = stepped(&x_dims, 4, 1.0 / 128.0, dtype, device)?;
                let mut want_dims = ids.clone();
                want_dims.extend((x_dims.len() == ids.len() + 2).then_some(1));
                want_dims.push(out);
                let ids = Tensor::from_vec(AFQ_ROUTES.to_vec(), ids, device)?;
                let got = experts.layer.gather_forward_raw(&x, &ids)?;
                assert_eq!((got.dims(), got.dtype()), (&want_dims[..], dtype), "{case}");
                let want = experts.products(&host_f64(&x)?);
                for (i, (got, (want, size))) in host_f64(&got)?.into_iter().zip(want).enumerate() {
                    assert!(
                        (got - want).abs() <= unit * size,
                        "{case} at {i}: {got} for {want}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn cpu_afq_gathers_match_the_exact_products() -> inference_tensor::Result<()> {
    afq_gathers_match_the_exact_products(&Device::Cpu)
}

#[cfg(feature = "cuda")]
fn cuda_afq_gathers_match_the_exact_products() -> inference_tensor::Result<()> {
    afq_gathers_match_the_exact_products(&Device::new_cuda(0)?)
}

fn vulkan_afq_gathers_match_the_exact_products() -> inference_tensor::Result<()> {
    let Ok(vk) = Device::new_vulkan(0) else {
        return Ok(());
    };
    afq_gathers_match_the_exact_products(&vk)
}
