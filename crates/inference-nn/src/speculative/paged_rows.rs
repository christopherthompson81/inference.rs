//! Paged-attention metadata for proposer forwards where every row is an independent single-token
//! query with its own context length (one row per sequence for decode-style drafting, or several rows
//! per sequence when refreshing a drafter over accepted tokens).

use crate::paged_attention::input_metadata::{DecodePagedRows, SlidingRows};
use crate::paged_attention::{AttentionBackendKind, PagedAttentionInputMetadata};
use std::{collections::HashMap, sync::Arc};

use inference_tensor::{Device, Result, Tensor};

use crate::paged_attention::PagedAttentionMeta;
use crate::{
    flashinfer::{
        FlashInferMetadata, FlashInferPagedAttentionView, FlashInferPagedAttentionViews,
        FlashInferPagedKv, FlashInferTilePlan,
    },
    get_mut_arcmutex,
    paged_attention::block_table_rows::{BlockTableRanges, BlockTableRows, BlockTableSnapshot},
};

/// `seq_ids[i]` may repeat; `context_lens[i]` is the row's position plus one, and the row's K/V
/// are written to that position's slot.
pub fn make_paged_rows_metadata(
    seq_ids: &[usize],
    context_lens: &[usize],
    paged_meta: &PagedAttentionMeta,
    device: &Device,
) -> Result<PagedAttentionInputMetadata> {
    if seq_ids.len() != context_lens.len() {
        inference_tensor::bail!(
            "paged rows metadata batch mismatch: seq_ids={}, context_lens={}",
            seq_ids.len(),
            context_lens.len()
        );
    }

    let (full_tables, sliding_tables) = row_tables(seq_ids, paged_meta)?;
    let windowed_source = sliding_tables
        .as_ref()
        .map_or(&full_tables, |(tables, _)| tables);

    let mut block_table_ranges = Vec::with_capacity(seq_ids.len());
    let mut context_lens_windowed = Vec::with_capacity(seq_ids.len());
    let mut slot_mappings = Vec::with_capacity(seq_ids.len());
    let mut sliding_slots = Vec::new();
    for (row, context_len) in context_lens.iter().copied().enumerate() {
        let full_table = full_tables.row(row);
        if let Some((sliding, null)) = &sliding_tables {
            sliding_slots.push(sliding_row_slot(
                sliding.row(row),
                *null,
                context_len,
                paged_meta.block_size,
            )?);
        }
        let (block_range, context_len_windowed) = paged_row_window(
            full_table.len(),
            context_len,
            paged_meta.sliding_window,
            paged_meta.block_size,
        );
        block_table_ranges.push(block_range);
        context_lens_windowed.push(context_len_windowed);

        slot_mappings.push(row_slot(full_table, context_len, paged_meta.block_size)?);
    }
    let windowed_block_tables = BlockTableRanges::new(windowed_source, block_table_ranges);

    let batch = seq_ids.len();
    let slot_mappings = Tensor::from_vec(slot_mappings, (batch,), device)?;
    let sliding_slot_mappings = sliding_tables
        .is_some()
        .then(|| Tensor::from_vec(sliding_slots, (batch,), device))
        .transpose()?;

    let block_tables = table_tensor(&windowed_block_tables, device)?;
    let full_block_tables = if paged_meta.sliding_window.is_some() {
        table_tensor(&full_tables, device)?
    } else {
        block_tables.clone()
    };
    let context_lens_tensor = Tensor::from_vec(
        context_lens_windowed
            .iter()
            .map(|len| usize_to_u32(*len, "windowed context length"))
            .collect::<Result<Vec<_>>>()?,
        (batch,),
        device,
    )?;
    let full_context_lens_tensor = if paged_meta.sliding_window.is_some() {
        Tensor::from_vec(
            context_lens
                .iter()
                .map(|len| usize_to_u32(*len, "full context length"))
                .collect::<Result<Vec<_>>>()?,
            (batch,),
            device,
        )?
    } else {
        context_lens_tensor.clone()
    };

    let (paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len) = paged_kv_tensors(
        &windowed_block_tables,
        &context_lens_windowed,
        paged_meta.block_size,
        device,
    )?;
    let (full_paged_kv_indptr, full_paged_kv_indices, full_paged_kv_last_page_len) =
        if paged_meta.sliding_window.is_some() {
            paged_kv_tensors(&full_tables, context_lens, paged_meta.block_size, device)?
        } else {
            (
                paged_kv_indptr.clone(),
                paged_kv_indices.clone(),
                paged_kv_last_page_len.clone(),
            )
        };
    let batch_i32 = usize_to_i32(batch, "paged rows batch size")?;
    let request_indices = Tensor::from_vec((0..batch_i32).collect::<Vec<_>>(), (batch,), device)?;
    let kv_tile_indices = Tensor::from_vec(vec![0i32; batch], (batch,), device)?;
    let o_indptr = Tensor::from_vec((0..=batch_i32).collect::<Vec<_>>(), (batch + 1,), device)?;
    let kv_chunk_size = Tensor::from_vec(
        vec![usize_to_i32(paged_meta.block_size, "paged block size")?],
        (1,),
        device,
    )?;
    let block_valid_mask = Tensor::from_vec(vec![1u8; batch], (batch,), device)?;

    let location = device.location();
    let block_tables_map = HashMap::from([(location, block_tables)]);
    let context_lens_map = HashMap::from([(location, context_lens_tensor)]);
    let full_block_tables_map = HashMap::from([(location, full_block_tables)]);
    let full_context_lens_map = HashMap::from([(location, full_context_lens_tensor)]);
    let paged_kv = FlashInferPagedKv {
        indptr: HashMap::from([(location, paged_kv_indptr)]),
        indices: HashMap::from([(location, paged_kv_indices)]),
        last_page_len: HashMap::from([(location, paged_kv_last_page_len)]),
    };
    let full_paged_kv = FlashInferPagedKv {
        indptr: HashMap::from([(location, full_paged_kv_indptr)]),
        indices: HashMap::from([(location, full_paged_kv_indices)]),
        last_page_len: HashMap::from([(location, full_paged_kv_last_page_len)]),
    };
    let tile_plan = FlashInferTilePlan {
        request_indices: HashMap::from([(location, request_indices.clone())]),
        kv_tile_indices: HashMap::from([(location, kv_tile_indices.clone())]),
        o_indptr: HashMap::from([(location, o_indptr.clone())]),
        kv_chunk_size: HashMap::from([(location, kv_chunk_size.clone())]),
        block_valid_mask: HashMap::from([(location, block_valid_mask.clone())]),
    };
    let full_tile_plan = FlashInferTilePlan {
        request_indices: HashMap::from([(location, request_indices)]),
        kv_tile_indices: HashMap::from([(location, kv_tile_indices)]),
        o_indptr: HashMap::from([(location, o_indptr)]),
        kv_chunk_size: HashMap::from([(location, kv_chunk_size)]),
        block_valid_mask: HashMap::from([(location, block_valid_mask)]),
    };
    let flashinfer = Some(FlashInferMetadata {
        views: FlashInferPagedAttentionViews {
            logical: FlashInferPagedAttentionView {
                block_tables: Some(full_block_tables_map.clone()),
                context_lens: Some(full_context_lens_map.clone()),
                paged_kv: full_paged_kv,
                tile_plan: full_tile_plan,
            },
            sliding: Some(FlashInferPagedAttentionView {
                block_tables: Some(block_tables_map.clone()),
                context_lens: Some(context_lens_map.clone()),
                paged_kv,
                tile_plan,
            }),
        },
        fa3_decode: None,
        #[cfg(feature = "cuda")]
        decode_tile_plan_used: None,
    });

    Ok(PagedAttentionInputMetadata {
        block_tables: Some(block_tables_map),
        context_lens: Some(context_lens_map),
        block_size: Some(paged_meta.block_size),
        paged_context_lens_cpu: Some(context_lens_windowed.to_vec()),
        full_paged_context_lens_cpu: Some(context_lens.to_vec()),
        slot_mappings: HashMap::from([(location, slot_mappings)]),
        max_context_len: Some(context_lens_windowed.iter().copied().max().unwrap_or(0)),
        full_block_tables: Some(full_block_tables_map),
        full_context_lens: Some(full_context_lens_map),
        full_max_context_len: Some(context_lens.iter().copied().max().unwrap_or(0)),
        is_first_prompt_chunk: false,
        is_final_prompt_chunk: true,
        needs_logits: true,
        row_scorer: None,
        prompt_chunk_attention_policy:
            crate::paged_attention::block_hash::MultimodalAttentionPolicy::Causal,
        has_noncausal_mm_context: false,
        prefix_gather_workspace_limit: None,
        mm_prefix_ranges: None,
        full_mm_prefix_ranges: None,
        prefill_attention_heads: 1,
        prefill_key_value_heads: 1,
        prefill_head_dim: 1,
        flashinfer,
        rope_positions: None,
        num_cached_tokens: None,
        query_lens: None,
        cu_seqlens_q: None,
        cu_seqlens_kv: None,
        decode_rows: None,
        prompt_keep_lens_cpu: None,
        prompt_keep_lens: None,
        speculative_tree: None,
        sliding_slot_mappings: sliding_slot_mappings
            .map(|slots| HashMap::from([(location, slots)])),
    })
}

// Each row's sequence block table, a sequence listed more than once sharing one, and the same in the sliding group's
// blocks for a model with one
fn row_tables(
    seq_ids: &[usize],
    paged_meta: &PagedAttentionMeta,
) -> Result<(BlockTableSnapshot, Option<(BlockTableSnapshot, usize)>)> {
    let mut kv_mgr = get_mut_arcmutex!(paged_meta.kv_cache_manager);
    let mut table_indices_by_seq = HashMap::new();
    let mut tables = Vec::new();
    let mut sliding_tables = Vec::new();
    let mut row_table_indices = Vec::with_capacity(seq_ids.len());
    for seq_id in seq_ids {
        let table_idx = if let Some(&table_idx) = table_indices_by_seq.get(seq_id) {
            table_idx
        } else {
            kv_mgr.advance_sliding(*seq_id, usize::MAX);
            let table = Arc::<[usize]>::from(kv_mgr.get_block_ids(*seq_id).ok_or_else(|| {
                inference_tensor::Error::Msg(format!(
                    "sequence {seq_id} has no paged attention blocks"
                ))
            })?);
            let table_idx = tables.len();
            tables.push(table);
            if let Some(sliding) = kv_mgr.sliding_table(*seq_id) {
                sliding_tables.push(Arc::<[usize]>::from(sliding));
            }
            table_indices_by_seq.insert(*seq_id, table_idx);
            table_idx
        };
        row_table_indices.push(table_idx);
    }
    let tables = BlockTableSnapshot::from_mapped_tables(tables, row_table_indices);
    let sliding = kv_mgr
        .sliding_null_block()
        .map(|null| (tables.with_tables(sliding_tables), null));
    drop(kv_mgr);
    Ok((tables, sliding))
}

// As `row_slot` in a sliding group's table: a padding slot where the position is outside the window (`null`)
fn sliding_row_slot(
    table: &[usize],
    null: usize,
    context_len: usize,
    block_size: usize,
) -> Result<i64> {
    let block_pos = context_len.saturating_sub(1);
    match table.get(block_pos / block_size) {
        Some(&block) if block != null => row_slot(table, context_len, block_size),
        _ => Ok(crate::paged_attention::_PAD_SLOT_ID),
    }
}

// The cache slot a row's K/V go to: its position's cell in its block table
fn row_slot(table: &[usize], context_len: usize, block_size: usize) -> Result<i64> {
    let block_pos = context_len.saturating_sub(1);
    let block_number = table.get(block_pos / block_size).copied().ok_or_else(|| {
        inference_tensor::Error::Msg(format!(
            "paged rows block table is too small: position={block_pos}, block_size={block_size}, table_len={}",
            table.len()
        ))
    })?;
    Ok((block_number * block_size + block_pos % block_size) as i64)
}

/// As [`make_paged_rows_metadata`], as decode rows: what a captured graph's metadata buffers take on each replay,
/// with block tables as wide as the paged context.
pub fn make_paged_rows_decode_rows(
    seq_ids: &[usize],
    context_lens: &[usize],
    paged_meta: &PagedAttentionMeta,
    device: &Device,
) -> Result<Arc<DecodePagedRows>> {
    if seq_ids.len() != context_lens.len() {
        inference_tensor::bail!(
            "paged rows metadata batch mismatch: seq_ids={}, context_lens={}",
            seq_ids.len(),
            context_lens.len()
        );
    }
    let (block_tables, sliding_tables) = row_tables(seq_ids, paged_meta)?;
    let mut slot_mappings = Vec::with_capacity(seq_ids.len());
    let mut sliding_slots = Vec::new();
    let mut windowed = Vec::with_capacity(seq_ids.len());
    for (row, &context_len) in context_lens.iter().enumerate() {
        let table = block_tables.row(row);
        slot_mappings.push(vec![row_slot(table, context_len, paged_meta.block_size)?]);
        if let Some((sliding, null)) = &sliding_tables {
            sliding_slots.push(vec![sliding_row_slot(
                sliding.row(row),
                *null,
                context_len,
                paged_meta.block_size,
            )?]);
        }
        windowed.push(
            paged_row_window(
                table.len(),
                context_len,
                paged_meta.sliding_window,
                paged_meta.block_size,
            )
            .1,
        );
    }
    Ok(Arc::new(DecodePagedRows {
        slot_mappings,
        block_tables,
        context_lens: windowed,
        full_context_lens: context_lens.to_vec(),
        query_len: 1,
        block_size: paged_meta.block_size,
        use_standard_metadata: paged_meta.attention_backend == AttentionBackendKind::Standard,
        max_paged_context_len: paged_meta.max_paged_context_len,
        sliding_window: paged_meta.sliding_window,
        decode_window: 1,
        devices: vec![device.clone()],
        num_kv_heads: paged_meta.prefill_key_value_heads,
        // drafters' rows carry no prompt lengths; a prompt-keeping layer refuses them
        keep_lens: Vec::new(),
        sliding: sliding_tables.map(|(block_tables, _)| SlidingRows {
            block_tables,
            slot_mappings: sliding_slots,
        }),
    }))
}

fn paged_row_window(
    table_len: usize,
    context_len: usize,
    sliding_window: Option<usize>,
    block_size: usize,
) -> (std::ops::Range<usize>, usize) {
    let Some(sliding_window) = sliding_window else {
        return (0..table_len, context_len);
    };
    // Keep paged MTP aligned with the normal-cache inclusive SWA mask.
    let window_start = context_len.saturating_sub(sliding_window.saturating_add(1));
    let slide_idx = window_start / block_size;
    let block_aligned_start = slide_idx * block_size;
    (
        slide_idx.min(table_len)..table_len,
        context_len.saturating_sub(block_aligned_start),
    )
}

fn table_tensor<T: BlockTableRows + ?Sized>(rows: &T, device: &Device) -> Result<Tensor> {
    let max_len = (0..rows.len())
        .map(|row| rows.row(row).len())
        .max()
        .unwrap_or(0)
        .max(1);
    let mut values = Vec::with_capacity(rows.len() * max_len);
    for row in 0..rows.len() {
        let row = rows.row(row);
        for value in row {
            values.push(usize_to_u32(*value, "block table entry")?);
        }
        values.extend(std::iter::repeat_n(0u32, max_len.saturating_sub(row.len())));
    }
    Tensor::from_vec(values, (rows.len(), max_len), device)
}

fn paged_kv_tensors<T: BlockTableRows + ?Sized>(
    tables: &T,
    context_lens: &[usize],
    block_size: usize,
    device: &Device,
) -> Result<(Tensor, Tensor, Tensor)> {
    let mut indptr = Vec::with_capacity(tables.len() + 1);
    let mut indices = Vec::new();
    let mut last_page_len = Vec::with_capacity(tables.len());
    indptr.push(0i32);
    let mut nnz = 0i32;
    if tables.len() != context_lens.len() {
        inference_tensor::bail!(
            "paged rows table/context mismatch: tables={}, context_lens={}",
            tables.len(),
            context_lens.len()
        );
    }
    for (row, context_len) in context_lens.iter().copied().enumerate() {
        let table = tables.row(row);
        // FlashInfer derives kv_len from the page count, so blocks reserved past the row's context must not be listed
        let num_blocks = context_len.div_ceil(block_size);
        if num_blocks > table.len() {
            inference_tensor::bail!(
                "paged rows block table is too small: context_len={context_len}, block_size={block_size}, table_len={}",
                table.len()
            );
        }
        nnz = nnz
            .checked_add(usize_to_i32(num_blocks, "paged table length")?)
            .ok_or_else(|| {
                inference_tensor::Error::Msg("paged table nnz overflowed".to_string())
            })?;
        indptr.push(nnz);
        for value in table.iter().take(num_blocks) {
            indices.push(usize_to_i32(*value, "paged block index")?);
        }
        let len = if num_blocks == 0 {
            0
        } else {
            usize_to_i32(
                context_len - (num_blocks - 1) * block_size,
                "paged last page length",
            )?
        };
        last_page_len.push(len);
    }
    let indptr = Tensor::from_vec(indptr, (tables.len() + 1,), device)?;
    let indices_len = indices.len();
    let indices = Tensor::from_vec(indices, (indices_len,), device)?;
    let last_page_len = Tensor::from_vec(last_page_len, (tables.len(),), device)?;
    Ok((indptr, indices, last_page_len))
}

fn usize_to_u32(value: usize, name: &str) -> Result<u32> {
    u32::try_from(value)
        .map_err(|_| inference_tensor::Error::Msg(format!("{name} exceeds u32::MAX: {value}")))
}

fn usize_to_i32(value: usize, name: &str) -> Result<i32> {
    i32::try_from(value)
        .map_err(|_| inference_tensor::Error::Msg(format!("{name} exceeds i32::MAX: {value}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speculative_rows_keep_inclusive_sliding_layout() {
        assert_eq!(paged_row_window(8, 9, Some(4), 4), (1..8, 5));
        assert_eq!(paged_row_window(8, 10, Some(4), 4), (1..8, 6));
        assert_eq!(paged_row_window(8, 3, Some(4), 4), (0..8, 3));
        assert_eq!(paged_row_window(8, 10, None, 4), (0..8, 10));
    }

    #[test]
    fn speculative_table_materialization_preserves_mapped_row_order() {
        let tables = BlockTableSnapshot::from_mapped_tables(
            vec![vec![10, 11, 12].into(), vec![20, 21].into()],
            vec![0, 1, 0],
        );
        let ranges = BlockTableRanges::new(&tables, vec![1..3, 0..2, 0..3]);
        let tensor = table_tensor(&ranges, &Device::Cpu).unwrap();

        assert_eq!(
            tensor.to_vec2::<u32>().unwrap(),
            vec![vec![11, 12, 0], vec![20, 21, 0], vec![10, 11, 12]]
        );
    }
}
