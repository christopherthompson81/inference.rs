//! The paged KV cache by storage type, allocated as the loader allocates it (`CacheEngine`): a prompt written through
//! `PagedAttention::forward`, then a decode or verify step read back over it, against attention in F32 over the
//! unrounded K/V.

use std::sync::Arc;

use inference_tensor::op_matrix::{Case, Inputs};
use inference_tensor::{DType, Result, Tensor};

use super::attention::{HEADS, Mask, SHARPEN, reference, shape};
use crate::attention::{AttentionMask, FlashParams, SdpaParams};
use crate::layers::{CausalMaskConfig, CausalMasker};
use crate::paged_attention::block_table_rows::BlockTableSnapshot;
use crate::paged_attention::input_metadata::DecodePagedRows;
use crate::paged_attention::{
    AttentionBackendKind, CacheConfig, CacheEngine, DEFAULT_PAGED_ATTENTION_BLOCK_SIZE,
    KvCacheLayout, ModelConfigMetadata, PagedAttention, PagedAttentionInputMetadata,
    PagedCacheType,
};

const GROUPS: usize = 4;
// a prompt spanning blocks unevenly, and the steps after it
const PROMPT: usize = 300;
const STEPS: [usize; 2] = [1, 4];
const HEAD_DIMS: [usize; 2] = [128, 256];
const Q_SEED: u64 = 51;
const K_SEED: u64 = 52;
const V_SEED: u64 = 53;
const SINK_SEED: u64 = 54;
// gpt-oss's head, the sinks model
const SINKS_HEAD_DIM: usize = 64;
// an unquantized F32 cache's largest error on the exact path is 1.2e-6; K/V rounded to f16 leave 2e-4
const EXACT_F32_TOLERANCE: f32 = 1e-5;
// each type with its tolerance: the error its own rounding leaves at these sharp scores (CUDA and Vulkan alike), x1.6
const CACHE_TYPES: [(&str, PagedCacheType, f32); 7] = [
    ("dense", PagedCacheType::Unquantized, 5e-3),
    ("f8e4m3", PagedCacheType::F8E4M3, 5e-2),
    ("q8", PagedCacheType::Quant { k: 8, v: 8 }, 1.5e-2),
    ("q8q4", PagedCacheType::Quant { k: 8, v: 4 }, 0.15),
    ("q4", PagedCacheType::Quant { k: 4, v: 4 }, 0.25),
    ("q3", PagedCacheType::Quant { k: 3, v: 3 }, 0.45),
    ("nvfp4", PagedCacheType::Nvfp4, 0.3),
];

fn to_i64(n: usize) -> i64 {
    i64::try_from(n).expect("a slot")
}

fn run(
    head_dim: usize,
    step: usize,
    cache_type: PagedCacheType,
    with_sinks: bool,
    i: &Inputs,
) -> Result<Tensor> {
    let total = PROMPT + step;
    let kv_heads = HEADS / GROUPS;
    let q = (i.x(&[1, HEADS, total, head_dim], Q_SEED)? * SHARPEN)?;
    let k = (i.x(&[1, kv_heads, total, head_dim], K_SEED)? * SHARPEN)?;
    let v = i.x(&[1, kv_heads, total, head_dim], V_SEED)?;
    let tail = |t: &Tensor| t.narrow(2, PROMPT, step)?.contiguous();
    let s = shape(head_dim, GROUPS, step, total, Mask::Causal);
    let sinks = with_sinks.then(|| i.x(&[HEADS], SINK_SEED)).transpose()?;
    if i.is_reference() {
        // (1, step, heads * head_dim), as the decoder merges heads
        let out = reference(&s, &tail(&q)?, &k, &v, sinks.as_ref())?;
        return out.transpose(1, 2)?.reshape((1, step, ()));
    }
    let device = i.device();
    let block_size = DEFAULT_PAGED_ATTENTION_BLOCK_SIZE;
    let blocks = total.div_ceil(block_size);
    let model = ModelConfigMetadata {
        max_seq_len: total,
        num_layers: 1,
        hidden_size: HEADS * head_dim,
        num_kv_heads: kv_heads,
        num_attn_heads: HEADS,
        sliding_window: None,
        k_head_dim: head_dim,
        v_head_dim: head_dim,
        kv_cache_layout: KvCacheLayout::Standard,
    };
    let config = CacheConfig {
        block_size,
        num_gpu_blocks: blocks,
        sliding: None,
        cache_type,
        layer_types: Vec::new(),
        kv_cache_group_ids: vec![0],
    };
    let engine = CacheEngine::new(&model, &config, i.dtype(), device, vec![None], false)?;
    let (k_cache, v_cache) = engine.get_kv_cache()[0].clone();
    let layer = PagedAttention::new(device)?;
    let params = SdpaParams {
        n_kv_groups: GROUPS,
        softcap: None,
        softmax_scale: s.scale(),
        sliding_window: None,
        sinks,
        chunk: None,
    };
    let prompt_mask = || {
        let ids = Tensor::zeros((1, PROMPT), DType::U32, device)?;
        let config = CausalMaskConfig {
            sliding_window: None,
            force_custom: false,
        };
        CausalMasker.make_causal_mask(&ids, &&[0][..], i.dtype(), &config)
    };

    // the prompt, a first chunk: written to the cache, its own output unused
    let mut prompt = PagedAttentionInputMetadata::dummy(device)?;
    let slots: Vec<i64> = (0..PROMPT).map(to_i64).collect();
    prompt.slot_mappings = [(device.location(), Tensor::new(slots.as_slice(), device)?)].into();
    prompt.block_size = Some(block_size);
    prompt.query_lens = Some(vec![PROMPT]);
    prompt.prefill_attention_heads = HEADS;
    prompt.prefill_key_value_heads = kv_heads;
    prompt.prefill_head_dim = head_dim;
    let head = |t: &Tensor| t.narrow(2, 0, PROMPT)?.contiguous();
    layer.forward(
        &head(&q)?,
        &head(&k)?,
        &head(&v)?,
        &prompt_mask()?,
        Some(k_cache.clone()),
        Some(v_cache.clone()),
        &prompt,
        &params,
        Some(&FlashParams::empty(true)),
    )?;

    // the step: one row a query position, each seeing the keys up to its own
    let rows = Arc::new(DecodePagedRows {
        slot_mappings: vec![(PROMPT..total).map(to_i64).collect()],
        block_tables: BlockTableSnapshot::from_owned_sequence_tables(
            vec![(0..blocks).collect()],
            step,
        ),
        context_lens: (PROMPT + 1..=total).collect(),
        full_context_lens: (PROMPT + 1..=total).collect(),
        query_len: step,
        block_size,
        use_standard_metadata: AttentionBackendKind::from_cache(&k_cache, &v_cache)
            == AttentionBackendKind::Standard,
        max_paged_context_len: blocks * block_size,
        sliding_window: None,
        decode_window: step,
        devices: vec![device.clone()],
        num_kv_heads: kv_heads,
        keep_lens: Vec::new(),
        sliding: None,
    });
    let metadata = rows
        .build_materialized()
        .map_err(inference_tensor::Error::msg)?;
    let out = layer.forward(
        &tail(&q)?,
        &tail(&k)?,
        &tail(&v)?,
        // decoders mask only a first prompt chunk; the metadata's per-row lengths mask the rest
        &AttentionMask::None,
        Some(k_cache),
        Some(v_cache),
        &metadata,
        &params,
        Some(&FlashParams::empty(true)),
    )?;
    out.reshape((1, step, ()))
}

pub(super) fn paged_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for (name, cache_type, tolerance) in CACHE_TYPES {
        for head_dim in HEAD_DIMS {
            for step in STEPS {
                let kind = if step == 1 { "decode" } else { "verify" };
                cases.push(
                    Case::new(format!("kv_{name}_{kind}_d{head_dim}"), move |i| {
                        run(head_dim, step, cache_type, false, i)
                    })
                    .with_tolerance(tolerance),
                );
            }
        }
    }
    let (_, dense, tolerance) = CACHE_TYPES[0];
    for step in STEPS {
        let kind = if step == 1 { "decode" } else { "verify" };
        cases.push(
            Case::new(
                format!("kv_dense_sinks_{kind}_d{SINKS_HEAD_DIM}"),
                move |i| run(SINKS_HEAD_DIM, step, dense, true, i),
            )
            .with_tolerance(tolerance),
        );
    }
    cases
}

/// [`paged_cases`] for the exact path: unquantized caches at each dtype's own limit, quantized ones at their type's.
pub(super) fn exact_paged_cases() -> Vec<Case> {
    let mut cases = paged_cases();
    for case in &mut cases {
        if case.name.starts_with("kv_dense_") {
            case.tolerance = None;
            case.dtype_tolerances = vec![(DType::F32, EXACT_F32_TOLERANCE)];
        }
    }
    cases
}
