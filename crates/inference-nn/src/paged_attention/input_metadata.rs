#![allow(clippy::cast_possible_truncation)]

use std::{collections::HashMap, fmt::Debug, sync::Arc};

use anyhow::Result;
use inference_tensor::{Device, DeviceLocation, Tensor, WithDType};

use crate::{
    flashinfer::{
        FlashInferMetadata, FlashInferPagedAttentionView, FlashInferPagedAttentionViews,
        decode_split_capacity_pages as flashinfer_decode_split_capacity_pages,
        decode_split_pages as flashinfer_decode_split_pages, flashinfer_metadata,
        flashinfer_paged_kv, flashinfer_tile_plan, flashinfer_view, make_paged_kv_decode_tensors,
        make_paged_kv_decode_tensors_from_lens, make_paged_kv_tensors,
    },
    paged_attention::{
        _PAD_SLOT_ID, AttentionBackendKind, KVCacheManager,
        block_hash::MultimodalAttentionPolicy,
        block_table_rows::{BlockTableRanges, BlockTableRows, BlockTableSnapshot},
    },
};

pub const CUDA_GRAPH_CONTEXT_BUCKET_MIN_TOKENS: usize = 512;
pub const CUDA_GRAPH_DECODE_CONTEXT_FLOOR_TOKENS: usize = 2048;

pub fn cuda_graph_context_bucket_tokens(
    required_tokens: usize,
    max_context_len: Option<usize>,
) -> usize {
    let required_tokens = required_tokens.max(1);
    let bucket = required_tokens
        .max(CUDA_GRAPH_CONTEXT_BUCKET_MIN_TOKENS)
        .checked_next_power_of_two()
        .unwrap_or(usize::MAX);
    max_context_len
        .map(|limit| bucket.min(limit.max(required_tokens)))
        .unwrap_or(bucket)
}

pub fn cuda_graph_block_table_len_with_cap(
    blocks: usize,
    block_size: usize,
    enable_cuda_graph_padding: bool,
    live_context_len: usize,
    max_context_len: Option<usize>,
) -> usize {
    if !enable_cuda_graph_padding || !crate::perf_flags::cuda_graphs_enabled() {
        return blocks;
    }
    let required_tokens = live_context_len.max(blocks.saturating_mul(block_size));
    cuda_graph_context_bucket_tokens(required_tokens, max_context_len)
        .div_ceil(block_size)
        .max(blocks)
        .max(1)
}

pub fn _make_tensor_with_pad<D: WithDType>(
    x: Vec<Vec<D>>,
    max_len: usize,
    pad: D,
    device: &Device,
) -> Result<Tensor> {
    let mut padded_x = Vec::new();
    for mut x_i in x {
        assert!(x_i.len() <= max_len);
        x_i.extend([pad].repeat(max_len - x_i.len()));
        let shape = (x_i.len(),);
        padded_x.push(Tensor::from_vec(x_i, shape, device)?);
    }
    Tensor::cat(&padded_x[..], 0).map_err(anyhow::Error::msg)
}

pub fn make_block_table_tensor<T: BlockTableRows + ?Sized>(
    rows: &T,
    max_len: usize,
) -> Result<Tensor> {
    let mut values = Vec::with_capacity(rows.len() * max_len);
    for row in 0..rows.len() {
        let table = rows.row(row);
        assert!(table.len() <= max_len);
        values.extend(table.iter().map(|&block| block as u32));
        values.extend(std::iter::repeat_n(0, max_len - table.len()));
    }
    Ok(Tensor::from_vec(
        values,
        (rows.len(), max_len),
        &Device::Cpu,
    )?)
}

pub fn decode_metadata_tensor(
    tensor: &Tensor,
    device: &Device,
    stage_on_host: bool,
) -> inference_tensor::Result<Tensor> {
    if stage_on_host {
        Ok(tensor.clone())
    } else {
        tensor.to_device(device)
    }
}

#[derive(Clone, Debug)]
pub struct PagedAttentionInputMetadata {
    /// Takes the final head's logits a slice at a time on the device (prompt scoring), in place of returning them.
    pub row_scorer: Option<crate::logits_reference::RowScorerHandle>,
    /// Block tables, windowed when a global sliding_window is set.
    pub block_tables: Option<HashMap<DeviceLocation, Tensor>>,
    /// Context lens, capped by sliding_window when set.
    pub context_lens: Option<HashMap<DeviceLocation, Tensor>>,
    pub block_size: Option<usize>,
    pub paged_context_lens_cpu: Option<Vec<usize>>,
    pub full_paged_context_lens_cpu: Option<Vec<usize>>,
    pub slot_mappings: HashMap<DeviceLocation, Tensor>,
    /// Where the sliding group's layers write, in their own pool's blocks; `None` without a sliding group, where
    /// every layer writes through `slot_mappings`. `block_tables` then holds the group's blocks too.
    pub sliding_slot_mappings: Option<HashMap<DeviceLocation, Tensor>>,
    pub max_context_len: Option<usize>,
    /// Full (unwindowed) block tables, always covering the entire context.
    /// For models with per-layer sliding windows (GPT-OSS, Gemma2), layers
    /// without a sliding window should use these instead of `block_tables`.
    pub full_block_tables: Option<HashMap<DeviceLocation, Tensor>>,
    /// Full context lens (not capped by sliding_window).
    pub full_context_lens: Option<HashMap<DeviceLocation, Tensor>>,
    pub full_max_context_len: Option<usize>,
    pub is_first_prompt_chunk: bool,
    pub is_final_prompt_chunk: bool,
    pub needs_logits: bool,
    pub prompt_chunk_attention_policy: MultimodalAttentionPolicy,
    pub has_noncausal_mm_context: bool,
    pub prefix_gather_workspace_limit: Option<usize>,
    pub mm_prefix_ranges: Option<HashMap<DeviceLocation, Tensor>>,
    pub full_mm_prefix_ranges: Option<HashMap<DeviceLocation, Tensor>>,
    pub prefill_attention_heads: usize,
    pub prefill_key_value_heads: usize,
    pub prefill_head_dim: usize,
    pub flashinfer: Option<FlashInferMetadata>,
    pub rope_positions: Option<HashMap<DeviceLocation, Tensor>>,
    /// Number of cached tokens per sequence (from prefix cache hits).
    /// When present and > 0, gather_kv_cache + Sdpa is used during prefill
    /// instead of flash attention. The Q/K/V tensors should only contain
    /// the NEW (non-cached) tokens.
    pub num_cached_tokens: Option<Vec<usize>>,
    /// Number of new tokens per sequence (query lengths).
    pub query_lens: Option<Vec<usize>>,
    /// Cumulative query lengths [batch+1], u32, for Sdpa varlen flash path.
    /// Precomputed to avoid Tensor::new in the forward hot path.
    pub cu_seqlens_q: Option<HashMap<DeviceLocation, Tensor>>,
    /// Cumulative KV lengths [batch+1], u32, for gather_kv_cache and flash_attn_varlen.
    /// Each entry is sum of (cached + new) tokens.
    pub cu_seqlens_kv: Option<HashMap<DeviceLocation, Tensor>>,
    /// Host rows this decode metadata was built from (decode steps only).
    pub decode_rows: Option<Arc<DecodePagedRows>>,
    /// Per query row, the keys a prompt-keeping window spares (its sequence's prompt), when the model has one.
    pub prompt_keep_lens_cpu: Option<Vec<usize>>,
    /// `prompt_keep_lens_cpu` as u32 per device, for decode kernels.
    pub prompt_keep_lens: Option<HashMap<DeviceLocation, Tensor>>,
    /// A tree verify step's rows; their RoPE positions are in `rope_positions`.
    pub speculative_tree: Option<Arc<crate::speculative::SpeculativeTreeStep>>,
}

impl PagedAttentionInputMetadata {
    pub fn is_decode_step(&self) -> bool {
        !self.is_first_prompt_chunk && self.query_lens.is_none()
    }

    pub fn has_host_staged_decode_tensors(&self) -> bool {
        self.decode_rows.is_some()
            && self
                .slot_mappings
                .iter()
                .any(|(location, tensor)| *location != tensor.device().location())
    }

    pub fn materialize_decode_tensors(&self) -> Result<Self> {
        if !self.has_host_staged_decode_tensors() {
            return Ok(self.clone());
        }
        let mut built = self
            .decode_rows
            .as_ref()
            .expect("host-staged decode metadata requires source rows")
            .build_materialized()?;
        // a tree step's rows and positions are not the rows'
        if self.speculative_tree.is_some() {
            built.speculative_tree = self.speculative_tree.clone();
            built.rope_positions = self.rope_positions.clone();
        }
        Ok(built)
    }

    /// Create a dummy input metadata, assuming that this will NOT be used for decoding.
    /// This is used for the case of imatrix generation.
    pub fn dummy(dev: &Device) -> inference_tensor::Result<Self> {
        Ok(PagedAttentionInputMetadata {
            block_tables: None,
            context_lens: None,
            block_size: None,
            paged_context_lens_cpu: None,
            full_paged_context_lens_cpu: None,
            max_context_len: None,
            full_block_tables: None,
            full_context_lens: None,
            full_max_context_len: None,
            slot_mappings: HashMap::from([(dev.location(), Tensor::new(&[0f32], dev)?)]),
            is_first_prompt_chunk: true,
            is_final_prompt_chunk: true,
            needs_logits: true,
            row_scorer: None,
            prompt_chunk_attention_policy: MultimodalAttentionPolicy::Causal,
            has_noncausal_mm_context: false,
            prefix_gather_workspace_limit: None,
            mm_prefix_ranges: None,
            full_mm_prefix_ranges: None,
            prefill_attention_heads: 1,
            prefill_key_value_heads: 1,
            prefill_head_dim: 1,
            flashinfer: None,
            rope_positions: None,
            num_cached_tokens: None,
            query_lens: None,
            cu_seqlens_q: None,
            cu_seqlens_kv: None,
            decode_rows: None,
            prompt_keep_lens_cpu: None,
            prompt_keep_lens: None,
            speculative_tree: None,
            sliding_slot_mappings: None,
        })
    }

    /// Build metadata for a prefill whose query tensor has been reduced to
    /// selected logits positions while K/V still live in the original paged
    /// cache. This is used by KV-sharing models that can skip hidden-state
    /// work for prompt tokens that will not produce logits.
    pub fn for_reduced_prefill_queries(
        &self,
        devices: &[Device],
        num_cached_tokens: &[usize],
        query_lens: &[usize],
    ) -> Result<Self> {
        if num_cached_tokens.len() != query_lens.len() {
            anyhow::bail!(
                "reduced prefill metadata length mismatch: cached={} query={}",
                num_cached_tokens.len(),
                query_lens.len()
            );
        }
        if query_lens.is_empty() || query_lens.contains(&0) {
            anyhow::bail!("reduced prefill metadata requires at least one query token");
        }

        let batch_size = query_lens.len();
        let max_query_len = query_lens.iter().copied().max().unwrap_or(0);
        let slot_mappings_cpu = _make_tensor_with_pad(
            query_lens.iter().map(|len| vec![0i64; *len]).collect(),
            max_query_len,
            _PAD_SLOT_ID,
            &Device::Cpu,
        )?
        .reshape((batch_size, max_query_len))?;

        let context_lens = num_cached_tokens
            .iter()
            .zip(query_lens.iter())
            .map(|(cached, query)| cached + query)
            .collect::<Vec<_>>();
        let context_lens_cpu = Tensor::from_vec(
            context_lens
                .iter()
                .map(|len| *len as u32)
                .collect::<Vec<_>>(),
            (batch_size,),
            &Device::Cpu,
        )?;
        let mut rope_positions = Vec::with_capacity(batch_size * max_query_len);
        for (&cached, &query_len) in num_cached_tokens.iter().zip(query_lens.iter()) {
            for seq_idx in 0..max_query_len {
                let seq_idx = seq_idx.min(query_len - 1);
                rope_positions.push((cached + seq_idx) as u32);
            }
        }
        let rope_positions_cpu =
            Tensor::from_vec(rope_positions, (batch_size * max_query_len,), &Device::Cpu)?;

        let mut cu_q = Vec::with_capacity(batch_size + 1);
        cu_q.push(0u32);
        for &query_len in query_lens {
            cu_q.push(cu_q.last().copied().unwrap_or(0) + query_len as u32);
        }
        let cu_q_cpu = Tensor::from_vec(cu_q, (batch_size + 1,), &Device::Cpu)?;

        let mut cu_kv = Vec::with_capacity(batch_size + 1);
        cu_kv.push(0u32);
        for (&cached, &query_len) in num_cached_tokens.iter().zip(query_lens.iter()) {
            cu_kv.push(cu_kv.last().copied().unwrap_or(0) + (cached + query_len) as u32);
        }
        let cu_kv_cpu = Tensor::from_vec(cu_kv, (batch_size + 1,), &Device::Cpu)?;
        let block_size = self
            .block_size
            .ok_or_else(|| anyhow::anyhow!("missing paged attention block size"))?;
        let paged_decode_context_lens = self
            .paged_context_lens_cpu
            .as_deref()
            .unwrap_or(&context_lens);
        let full_decode_context_lens = self
            .full_paged_context_lens_cpu
            .as_deref()
            .unwrap_or(paged_decode_context_lens);
        let (
            decode_request_indices_cpu,
            decode_kv_tile_indices_cpu,
            decode_o_indptr_cpu,
            decode_kv_chunk_size_cpu,
            decode_block_valid_mask_cpu,
        ) = make_paged_kv_decode_tensors_from_lens(
            paged_decode_context_lens,
            block_size,
            Some(flashinfer_decode_split_pages(
                block_size,
                batch_size,
                self.prefill_key_value_heads,
                paged_decode_context_lens.iter().copied().max().unwrap_or(0),
            )),
        )?;
        let (
            full_decode_request_indices_cpu,
            full_decode_kv_tile_indices_cpu,
            full_decode_o_indptr_cpu,
            full_decode_kv_chunk_size_cpu,
            full_decode_block_valid_mask_cpu,
        ) = make_paged_kv_decode_tensors_from_lens(
            full_decode_context_lens,
            block_size,
            Some(flashinfer_decode_split_pages(
                block_size,
                batch_size,
                self.prefill_key_value_heads,
                full_decode_context_lens.iter().copied().max().unwrap_or(0),
            )),
        )?;

        let mut slot_mappings = HashMap::new();
        let mut context_lens_map = HashMap::new();
        let mut rope_positions = HashMap::new();
        let mut cu_q_map = HashMap::new();
        let mut cu_kv_map = HashMap::new();
        let mut decode_request_indices_map = HashMap::new();
        let mut decode_kv_tile_indices_map = HashMap::new();
        let mut decode_o_indptr_map = HashMap::new();
        let mut decode_kv_chunk_size_map = HashMap::new();
        let mut decode_block_valid_mask_map = HashMap::new();
        let mut full_decode_request_indices_map = HashMap::new();
        let mut full_decode_kv_tile_indices_map = HashMap::new();
        let mut full_decode_o_indptr_map = HashMap::new();
        let mut full_decode_kv_chunk_size_map = HashMap::new();
        let mut full_decode_block_valid_mask_map = HashMap::new();
        for device in devices {
            slot_mappings.insert(device.location(), slot_mappings_cpu.to_device(device)?);
            context_lens_map.insert(device.location(), context_lens_cpu.to_device(device)?);
            rope_positions.insert(device.location(), rope_positions_cpu.to_device(device)?);
            cu_q_map.insert(device.location(), cu_q_cpu.to_device(device)?);
            cu_kv_map.insert(device.location(), cu_kv_cpu.to_device(device)?);
            decode_request_indices_map.insert(
                device.location(),
                decode_request_indices_cpu.to_device(device)?,
            );
            decode_kv_tile_indices_map.insert(
                device.location(),
                decode_kv_tile_indices_cpu.to_device(device)?,
            );
            decode_o_indptr_map.insert(device.location(), decode_o_indptr_cpu.to_device(device)?);
            decode_kv_chunk_size_map.insert(
                device.location(),
                decode_kv_chunk_size_cpu.to_device(device)?,
            );
            decode_block_valid_mask_map.insert(
                device.location(),
                decode_block_valid_mask_cpu.to_device(device)?,
            );
            full_decode_request_indices_map.insert(
                device.location(),
                full_decode_request_indices_cpu.to_device(device)?,
            );
            full_decode_kv_tile_indices_map.insert(
                device.location(),
                full_decode_kv_tile_indices_cpu.to_device(device)?,
            );
            full_decode_o_indptr_map.insert(
                device.location(),
                full_decode_o_indptr_cpu.to_device(device)?,
            );
            full_decode_kv_chunk_size_map.insert(
                device.location(),
                full_decode_kv_chunk_size_cpu.to_device(device)?,
            );
            full_decode_block_valid_mask_map.insert(
                device.location(),
                full_decode_block_valid_mask_cpu.to_device(device)?,
            );
        }
        let full_context_lens = self
            .full_block_tables
            .as_ref()
            .map(|_| context_lens_map.clone());
        let full_max_context_len = self
            .full_block_tables
            .as_ref()
            .and_then(|_| context_lens.iter().copied().max());
        let flashinfer = self.flashinfer.as_ref().map(|flashinfer| {
            let decode_tile_plan = flashinfer_tile_plan(
                decode_request_indices_map.clone(),
                decode_kv_tile_indices_map.clone(),
                decode_o_indptr_map.clone(),
                decode_kv_chunk_size_map.clone(),
                decode_block_valid_mask_map.clone(),
            );
            let full_decode_tile_plan = flashinfer_tile_plan(
                full_decode_request_indices_map.clone(),
                full_decode_kv_tile_indices_map.clone(),
                full_decode_o_indptr_map.clone(),
                full_decode_kv_chunk_size_map.clone(),
                full_decode_block_valid_mask_map.clone(),
            );
            let logical_tile_plan = if flashinfer.views.sliding.is_some() {
                full_decode_tile_plan
            } else {
                decode_tile_plan.clone()
            };
            let logical = FlashInferPagedAttentionView {
                tile_plan: logical_tile_plan,
                ..flashinfer.views.logical.clone()
            };
            let sliding =
                flashinfer
                    .views
                    .sliding
                    .as_ref()
                    .map(|view| FlashInferPagedAttentionView {
                        tile_plan: decode_tile_plan,
                        ..view.clone()
                    });
            FlashInferMetadata {
                views: FlashInferPagedAttentionViews { logical, sliding },
                fa3_decode: None,
                #[cfg(feature = "cuda")]
                decode_tile_plan_used: None,
            }
        });

        Ok(PagedAttentionInputMetadata {
            block_tables: self.block_tables.clone(),
            context_lens: Some(context_lens_map),
            block_size: self.block_size,
            paged_context_lens_cpu: Some(paged_decode_context_lens.to_vec()),
            full_paged_context_lens_cpu: Some(full_decode_context_lens.to_vec()),
            slot_mappings,
            max_context_len: context_lens.iter().copied().max(),
            full_block_tables: self.full_block_tables.clone(),
            full_context_lens,
            full_max_context_len,
            is_first_prompt_chunk: false,
            is_final_prompt_chunk: self.is_final_prompt_chunk,
            needs_logits: self.needs_logits,
            row_scorer: None,
            prompt_chunk_attention_policy: MultimodalAttentionPolicy::Causal,
            has_noncausal_mm_context: self.has_noncausal_mm_context,
            prefix_gather_workspace_limit: self.prefix_gather_workspace_limit,
            mm_prefix_ranges: self.mm_prefix_ranges.clone(),
            full_mm_prefix_ranges: self.full_mm_prefix_ranges.clone(),
            prefill_attention_heads: self.prefill_attention_heads,
            prefill_key_value_heads: self.prefill_key_value_heads,
            prefill_head_dim: self.prefill_head_dim,
            flashinfer,
            rope_positions: Some(rope_positions),
            num_cached_tokens: Some(num_cached_tokens.to_vec()),
            query_lens: Some(query_lens.to_vec()),
            cu_seqlens_q: Some(cu_q_map),
            cu_seqlens_kv: Some(cu_kv_map),
            decode_rows: None,
            prompt_keep_lens_cpu: self.prompt_keep_lens_cpu.clone(),
            prompt_keep_lens: self.prompt_keep_lens.clone(),
            speculative_tree: None,
            sliding_slot_mappings: None,
        })
    }
}

/// Host-side per-row decode inputs plus everything needed to materialize the paged-attention
/// metadata from them. Kept on the metadata so the CUDA graph layer can rebuild a batch-padded
/// twin through the same code path.
/// A decode step's rows in a sliding group's pool: the tables and slots translated through the manager's map.
#[derive(Clone, Debug)]
pub struct SlidingRows {
    pub block_tables: BlockTableSnapshot,
    pub slot_mappings: Vec<Vec<i64>>,
}

#[derive(Clone, Debug)]
pub struct DecodePagedRows {
    /// The sliding group's view of the rows, for a model with one ([`Self::with_sliding_tables`]).
    pub sliding: Option<SlidingRows>,
    pub slot_mappings: Vec<Vec<i64>>,
    pub block_tables: BlockTableSnapshot,
    pub context_lens: Vec<usize>,
    pub full_context_lens: Vec<usize>,
    pub query_len: usize,
    pub block_size: usize,
    pub use_standard_metadata: bool,
    pub max_paged_context_len: usize,
    pub sliding_window: Option<usize>,
    pub decode_window: usize,
    pub devices: Vec<Device>,
    pub num_kv_heads: usize,
    /// Per row, the keys a prompt-keeping window spares; empty when the model has none.
    pub keep_lens: Vec<usize>,
}

#[derive(Clone, Copy, Debug)]
pub struct PagedDecodeMetadataRequirements {
    pub block_tables: bool,
    pub context_lens: bool,
    pub flashinfer_paged_kv: bool,
    pub flashinfer_tile_plan: bool,
}

impl PagedDecodeMetadataRequirements {
    // the padded tables serve fattn and the gather (Metal's paged kernel too); the CSR page lists FA3, the tile plan MLA
    fn conservative() -> Self {
        Self {
            block_tables: true,
            context_lens: true,
            flashinfer_paged_kv: true,
            flashinfer_tile_plan: true,
        }
    }

    pub fn graph(
        block_tables: bool,
        context_lens: bool,
        flashinfer_paged_kv: bool,
        flashinfer_tile_plan: bool,
    ) -> Self {
        Self {
            block_tables: block_tables || context_lens,
            context_lens,
            flashinfer_paged_kv: flashinfer_paged_kv || flashinfer_tile_plan,
            flashinfer_tile_plan,
        }
    }
}

#[cfg(feature = "cuda")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodePagedRowsGraphKey {
    batch_size: usize,
    query_len: usize,
    block_size: usize,
    use_standard_metadata: bool,
    sliding_window: Option<usize>,
    decode_window: usize,
    devices: Vec<DeviceLocation>,
    num_kv_heads: usize,
    paged_block_table_len: usize,
    full_block_table_len: usize,
    keeps_prompt: bool,
}

pub struct DecodeViewHostTensors {
    block_tables: Option<Tensor>,
    context_lens: Option<Tensor>,
    paged_kv: Option<(Tensor, Tensor, Tensor)>,
    tile_plan: Option<(Tensor, Tensor, Tensor, Tensor, Tensor)>,
}

#[derive(Default)]
pub struct DecodeViewDeviceMaps {
    block_tables: HashMap<DeviceLocation, Tensor>,
    context_lens: HashMap<DeviceLocation, Tensor>,
    paged_kv_indptr: HashMap<DeviceLocation, Tensor>,
    paged_kv_indices: HashMap<DeviceLocation, Tensor>,
    paged_kv_last_page_len: HashMap<DeviceLocation, Tensor>,
    request_indices: HashMap<DeviceLocation, Tensor>,
    kv_tile_indices: HashMap<DeviceLocation, Tensor>,
    o_indptr: HashMap<DeviceLocation, Tensor>,
    kv_chunk_size: HashMap<DeviceLocation, Tensor>,
    block_valid_mask: HashMap<DeviceLocation, Tensor>,
}

impl DecodeViewDeviceMaps {
    fn insert(
        &mut self,
        host: &DecodeViewHostTensors,
        device: &Device,
        stage_on_host: bool,
    ) -> inference_tensor::Result<()> {
        let location = device.location();
        if let Some(tensor) = host.block_tables.as_ref() {
            self.block_tables.insert(
                location,
                decode_metadata_tensor(tensor, device, stage_on_host)?,
            );
        }
        if let Some(tensor) = host.context_lens.as_ref() {
            self.context_lens.insert(
                location,
                decode_metadata_tensor(tensor, device, stage_on_host)?,
            );
        }
        if let Some((indptr, indices, last_page_len)) = host.paged_kv.as_ref() {
            self.paged_kv_indptr.insert(
                location,
                decode_metadata_tensor(indptr, device, stage_on_host)?,
            );
            self.paged_kv_indices.insert(
                location,
                decode_metadata_tensor(indices, device, stage_on_host)?,
            );
            self.paged_kv_last_page_len.insert(
                location,
                decode_metadata_tensor(last_page_len, device, stage_on_host)?,
            );
        }
        if let Some((request, tile, output, chunk, valid)) = host.tile_plan.as_ref() {
            self.request_indices.insert(
                location,
                decode_metadata_tensor(request, device, stage_on_host)?,
            );
            self.kv_tile_indices.insert(
                location,
                decode_metadata_tensor(tile, device, stage_on_host)?,
            );
            self.o_indptr.insert(
                location,
                decode_metadata_tensor(output, device, stage_on_host)?,
            );
            self.kv_chunk_size.insert(
                location,
                decode_metadata_tensor(chunk, device, stage_on_host)?,
            );
            self.block_valid_mask.insert(
                location,
                decode_metadata_tensor(valid, device, stage_on_host)?,
            );
        }
        Ok(())
    }
}

/// A slot of a sequence's whole-context table `full` in the sliding group's `sliding` table (the same positions), a
/// padding slot where the position is outside the window (`null`) or the slot is one already.
pub fn sliding_slot(
    full: &[usize],
    sliding: &[usize],
    null: usize,
    slot: i64,
    block_size: usize,
) -> i64 {
    let Ok(at) = usize::try_from(slot) else {
        return slot;
    };
    let block = at / block_size;
    match full
        .iter()
        .rposition(|&b| b == block)
        .and_then(|idx| sliding.get(idx))
    {
        Some(&id) if id != null => {
            i64::try_from(id * block_size + at % block_size).expect("sliding slots fit i64")
        }
        _ => _PAD_SLOT_ID,
    }
}

/// A step's sliding-group tables, one a sequence's in the order of its whole-context ones, and the pool's null block.
pub struct SlidingTables {
    pub tables: Vec<Arc<[usize]>>,
    pub null: usize,
}

impl DecodePagedRows {
    pub fn batch_size(&self) -> usize {
        self.slot_mappings.len()
    }

    /// The rows with their sliding group's view, over each sequence's sliding table, for a model with one.
    pub fn with_sliding_tables(mut self, sliding: Option<SlidingTables>) -> Self {
        self.sliding = sliding.map(|SlidingTables { tables, null }| {
            let slot_mappings = self
                .slot_mappings
                .iter()
                .enumerate()
                .map(|(seq, slots)| {
                    // a sequence's slots are its `query_len` rows, each a row of the tables
                    let table = self.block_tables.row_table_index(seq * self.query_len);
                    let full = self.block_tables.table(table);
                    slots
                        .iter()
                        .map(|&slot| {
                            sliding_slot(full, &tables[table], null, slot, self.block_size)
                        })
                        .collect()
                })
                .collect();
            SlidingRows {
                block_tables: self.block_tables.with_tables(tables),
                slot_mappings,
            }
        });
        self
    }

    // the sliding group's slots, padded as the rows' and one tensor a device; `None` without a sliding group
    fn sliding_slot_mapping_tensors(
        &self,
        stage_on_host: bool,
    ) -> Result<Option<HashMap<DeviceLocation, Tensor>>> {
        let Some(sliding) = &self.sliding else {
            return Ok(None);
        };
        let width = sliding
            .slot_mappings
            .iter()
            .map(Vec::len)
            .max()
            .unwrap_or(1);
        let slots = _make_tensor_with_pad(
            sliding.slot_mappings.clone(),
            width,
            _PAD_SLOT_ID,
            &Device::Cpu,
        )?;
        self.devices
            .iter()
            .map(|device| {
                Ok((
                    device.location(),
                    decode_metadata_tensor(&slots, device, stage_on_host)?,
                ))
            })
            .collect::<Result<HashMap<_, _>>>()
            .map(Some)
    }

    fn paged_block_tables(&self) -> BlockTableRanges<'_> {
        let ranges = self
            .context_lens
            .iter()
            .zip(&self.full_context_lens)
            .enumerate()
            .map(|(row, (&context_len, &full_context_len))| {
                let table = self.windowed_tables().row(row);
                if self.sliding_window.is_none() {
                    return 0..table.len();
                }
                let block_start = full_context_len.saturating_sub(context_len) / self.block_size;
                let block_end = block_start
                    .saturating_add(context_len.div_ceil(self.block_size))
                    .min(table.len());
                block_start.min(block_end)..block_end
            })
            .collect();
        BlockTableRanges::new(self.windowed_tables(), ranges)
    }

    // the tables the windowed layers read: their own pool's where they have one
    fn windowed_tables(&self) -> &BlockTableSnapshot {
        self.sliding
            .as_ref()
            .map_or(&self.block_tables, |sliding| &sliding.block_tables)
    }

    pub fn full_block_table(&self, row: usize) -> &[usize] {
        self.block_tables.row(row)
    }

    /// The first `real_batch` rows one decoded token on, unpadded: each row's next slot (within its blocks already
    /// allocated) and its lengths one longer. `None` where a row's next slot needs a block it does not hold yet, or
    /// where a sliding group's row leaves its block, as its next one comes from the manager.
    pub fn advance_one_token(&self, real_batch: usize) -> Option<Self> {
        if self.query_len != 1
            || self.decode_window != 1
            || real_batch == 0
            || real_batch > self.batch_size()
        {
            return None;
        }
        let mut slot_mappings = Vec::with_capacity(real_batch);
        let mut block_tables = Vec::with_capacity(real_batch);
        let mut context_lens = Vec::with_capacity(real_batch);
        let mut full_context_lens = Vec::with_capacity(real_batch);
        let mut sliding_slots = Vec::with_capacity(real_batch);
        for row in 0..real_batch {
            let current_slot = usize::try_from(*self.slot_mappings[row].first()?).ok()?;
            if let Some(sliding) = &self.sliding {
                if current_slot % self.block_size + 1 == self.block_size {
                    return None;
                }
                // within the block the sliding slot moves with the full one, through the same block's entry
                let slot = *sliding.slot_mappings[row].first()?;
                if slot < 0 {
                    return None;
                }
                sliding_slots.push(vec![slot + 1]);
            }
            let full_table = self.full_block_table(row);
            let current_block = current_slot / self.block_size;
            let current_block_idx = full_table
                .iter()
                .position(|&block| block == current_block)?;
            let next_slot = if current_slot % self.block_size + 1 < self.block_size {
                current_slot + 1
            } else {
                full_table
                    .get(current_block_idx + 1)?
                    .checked_mul(self.block_size)?
            };
            let next_full_context_len = self.full_context_lens[row].checked_add(1)?;
            let paged_context_len = match self.sliding_window {
                Some(window) => {
                    let window_start = next_full_context_len.saturating_sub(window);
                    let block_aligned_start = window_start / self.block_size * self.block_size;
                    next_full_context_len - block_aligned_start
                }
                None => next_full_context_len,
            };
            slot_mappings.push(vec![i64::try_from(next_slot).ok()?]);
            block_tables.push(
                self.block_tables
                    .table_arc(self.block_tables.row_table_index(row)),
            );
            context_lens.push(paged_context_len);
            full_context_lens.push(next_full_context_len);
        }
        Some(Self {
            slot_mappings,
            block_tables: BlockTableSnapshot::from_sequence_tables(block_tables, 1),
            context_lens,
            full_context_lens,
            query_len: 1,
            block_size: self.block_size,
            use_standard_metadata: self.use_standard_metadata,
            max_paged_context_len: self.max_paged_context_len,
            sliding_window: self.sliding_window,
            decode_window: self.decode_window,
            devices: self.devices.clone(),
            num_kv_heads: self.num_kv_heads,
            // a row's prompt does not move as it decodes
            keep_lens: self.keep_lens.iter().take(real_batch).copied().collect(),
            sliding: self.sliding.as_ref().map(|sliding| SlidingRows {
                block_tables: BlockTableSnapshot::from_sequence_tables(
                    (0..real_batch)
                        .map(|row| {
                            sliding
                                .block_tables
                                .table_arc(sliding.block_tables.row_table_index(row))
                        })
                        .collect(),
                    1,
                ),
                slot_mappings: sliding_slots,
            }),
        })
    }

    pub fn materialized_block_tables(&self) -> Vec<Vec<usize>> {
        let tables = self.paged_block_tables();
        (0..tables.len())
            .map(|row| tables.row(row).to_vec())
            .collect()
    }

    /// Pad to `batch_size` rows. Pad rows alias row 0 for every read (same block table and context)
    /// and carry `_PAD_SLOT_ID` slot mappings, so the cache kernels skip their KV writes.
    pub fn padded(&self, batch_size: usize) -> Self {
        let mut rows = self.clone();
        let q = self.query_len;
        while rows.slot_mappings.len() < batch_size {
            rows.slot_mappings
                .push(vec![_PAD_SLOT_ID; self.slot_mappings[0].len()]);
            rows.block_tables
                .push_rows_for_table(self.block_tables.row_table_index(0), q);
            rows.context_lens.extend_from_slice(&self.context_lens[..q]);
            rows.full_context_lens
                .extend_from_slice(&self.full_context_lens[..q]);
            if !self.keep_lens.is_empty() {
                rows.keep_lens.extend_from_slice(&self.keep_lens[..q]);
            }
            if let (Some(padded), Some(source)) = (&mut rows.sliding, &self.sliding) {
                padded
                    .slot_mappings
                    .push(vec![_PAD_SLOT_ID; source.slot_mappings[0].len()]);
                padded
                    .block_tables
                    .push_rows_for_table(source.block_tables.row_table_index(0), q);
            }
        }
        rows
    }

    // the split KV chunk and the tiles a row may take: the standard backend's MLA decode reads one unsplit tile a row
    fn decode_tiles(
        &self,
        block_size: usize,
        batch_size: usize,
        max_context_len: usize,
        max_block_table_len: usize,
    ) -> (Option<usize>, usize) {
        if self.use_standard_metadata {
            return (None, 1);
        }
        let split_pages = flashinfer_decode_split_pages(
            block_size,
            batch_size,
            self.num_kv_heads,
            max_context_len,
        );
        let tiles_per_row = max_block_table_len
            .max(1)
            .div_ceil(flashinfer_decode_split_capacity_pages(block_size));
        (Some(split_pages), tiles_per_row)
    }

    fn graph_block_table_len(
        &self,
        blocks: usize,
        live_context_len: usize,
        capacity: Option<usize>,
    ) -> usize {
        let minimum_blocks = if crate::perf_flags::cuda_graphs_enabled()
            && !self.use_standard_metadata
            && self.query_len == 1
            && self.decode_window == 1
        {
            capacity
                .unwrap_or(CUDA_GRAPH_DECODE_CONTEXT_FLOOR_TOKENS)
                .min(CUDA_GRAPH_DECODE_CONTEXT_FLOOR_TOKENS)
                .div_ceil(self.block_size)
        } else {
            0
        };
        cuda_graph_block_table_len_with_cap(
            blocks.max(minimum_blocks),
            self.block_size,
            true,
            live_context_len,
            capacity,
        )
    }

    #[cfg(feature = "cuda")]
    pub fn graph_key(&self) -> DecodePagedRowsGraphKey {
        let batch_size = self.batch_size();
        assert!(
            self.slot_mappings
                .iter()
                .all(|slots| slots.len() == self.query_len)
        );
        assert_eq!(self.block_tables.len(), batch_size * self.query_len);
        assert_eq!(self.context_lens.len(), batch_size * self.query_len);
        assert_eq!(self.full_context_lens.len(), batch_size * self.query_len);
        let paged_block_tables = self.paged_block_tables();
        let max_context_len = self.context_lens.iter().copied().max().unwrap_or(0);
        let full_max_context_len = self.full_context_lens.iter().copied().max().unwrap_or(0);
        let graph_capacity = (!self.use_standard_metadata).then_some(self.max_paged_context_len);
        let paged_graph_capacity = self
            .sliding_window
            .map(|window| {
                window
                    .saturating_add(self.query_len.saturating_sub(1))
                    .saturating_add(self.block_size.saturating_sub(1))
                    .min(self.max_paged_context_len)
            })
            .or(graph_capacity);
        let paged_block_table_len = self.graph_block_table_len(
            (0..paged_block_tables.len())
                .map(|row| paged_block_tables.row(row).len())
                .max()
                .unwrap_or(1),
            max_context_len,
            paged_graph_capacity,
        );
        let full_block_table_len = self.graph_block_table_len(
            (0..self.block_tables.len())
                .map(|row| self.block_tables.row(row).len())
                .max()
                .unwrap_or(1),
            full_max_context_len,
            graph_capacity,
        );
        DecodePagedRowsGraphKey {
            batch_size,
            query_len: self.query_len,
            block_size: self.block_size,
            use_standard_metadata: self.use_standard_metadata,
            sliding_window: self.sliding_window,
            decode_window: self.decode_window,
            devices: self.devices.iter().map(Device::location).collect(),
            num_kv_heads: self.num_kv_heads,
            paged_block_table_len,
            full_block_table_len,
            keeps_prompt: !self.keep_lens.is_empty(),
        }
    }

    pub fn build(self: &Arc<Self>) -> Result<PagedAttentionInputMetadata> {
        // a replayed step writes its inputs from the host rows, so the device tensors are made only if it runs eagerly
        let stage_on_host = (crate::perf_flags::cuda_graphs_enabled()
            && self.devices.iter().all(Device::is_cuda))
            || (crate::perf_flags::vulkan_replay_enabled()
                && self.devices.iter().all(Device::is_vulkan));
        if stage_on_host {
            self.build_graph_staged()
        } else {
            self.build_inner(false, PagedDecodeMetadataRequirements::conservative())
        }
    }

    pub fn build_materialized(self: &Arc<Self>) -> Result<PagedAttentionInputMetadata> {
        self.build_inner(false, PagedDecodeMetadataRequirements::conservative())
    }

    pub fn build_graph_update(
        self: &Arc<Self>,
        requirements: PagedDecodeMetadataRequirements,
    ) -> Result<PagedAttentionInputMetadata> {
        self.build_inner(true, requirements)
    }

    pub fn build_graph_staged(self: &Arc<Self>) -> Result<PagedAttentionInputMetadata> {
        let max_slot_mapping_len = self.slot_mappings.iter().map(Vec::len).max().unwrap_or(1);
        let slot_mappings = _make_tensor_with_pad(
            self.slot_mappings.clone(),
            max_slot_mapping_len,
            _PAD_SLOT_ID,
            &Device::Cpu,
        )?;
        let slot_mappings = self
            .devices
            .iter()
            .map(|device| (device.location(), slot_mappings.clone()))
            .collect();
        let max_context_len = self.context_lens.iter().copied().max().unwrap_or(0);
        let full_max_context_len = self.full_context_lens.iter().copied().max().unwrap_or(0);
        Ok(PagedAttentionInputMetadata {
            block_tables: None,
            context_lens: None,
            block_size: Some(self.block_size),
            paged_context_lens_cpu: Some(self.context_lens.clone()),
            full_paged_context_lens_cpu: Some(self.full_context_lens.clone()),
            slot_mappings,
            sliding_slot_mappings: self.sliding_slot_mapping_tensors(true)?,
            max_context_len: self.use_standard_metadata.then_some(max_context_len),
            full_block_tables: None,
            full_context_lens: None,
            full_max_context_len: self.use_standard_metadata.then_some(full_max_context_len),
            is_first_prompt_chunk: false,
            is_final_prompt_chunk: true,
            needs_logits: true,
            row_scorer: None,
            prompt_chunk_attention_policy: MultimodalAttentionPolicy::Causal,
            has_noncausal_mm_context: false,
            prefix_gather_workspace_limit: None,
            mm_prefix_ranges: None,
            full_mm_prefix_ranges: None,
            prefill_attention_heads: 1,
            prefill_key_value_heads: 1,
            prefill_head_dim: 1,
            flashinfer: None,
            rope_positions: None,
            num_cached_tokens: None,
            query_lens: None,
            cu_seqlens_q: None,
            cu_seqlens_kv: None,
            decode_rows: Some(self.clone()),
            prompt_keep_lens_cpu: (!self.keep_lens.is_empty()).then(|| self.keep_lens.clone()),
            prompt_keep_lens: None,
            speculative_tree: None,
        })
    }

    fn build_inner(
        self: &Arc<Self>,
        stage_on_host: bool,
        requirements: PagedDecodeMetadataRequirements,
    ) -> Result<PagedAttentionInputMetadata> {
        // Create paged attention tensors on CPU first (see make_prompt_chunk for explanation)
        let max_slot_mapping_len = self.slot_mappings.iter().map(Vec::len).max().unwrap_or(1);
        let slot_mappings = _make_tensor_with_pad(
            self.slot_mappings.clone(),
            max_slot_mapping_len,
            _PAD_SLOT_ID,
            &Device::Cpu,
        )?;

        let block_tables = self.paged_block_tables();
        let paged_attn_context_lens = &self.context_lens;
        let full_block_tables = &self.block_tables;
        let full_paged_attn_context_lens = &self.full_context_lens;
        let block_size = self.block_size;
        let use_standard_metadata = self.use_standard_metadata;
        let max_block_table_len = (0..block_tables.len())
            .map(|row| block_tables.row(row).len())
            .max()
            .expect("block_tables should not be empty when paged attention is enabled");
        let full_max_block_table_len = (0..full_block_tables.len())
            .map(|row| full_block_tables.row(row).len())
            .max()
            .unwrap_or(0)
            .max(1);
        let max_context_len = paged_attn_context_lens.iter().copied().max().unwrap_or(0);
        let full_max_context_len = full_paged_attn_context_lens
            .iter()
            .copied()
            .max()
            .unwrap_or(0);
        let graph_capacity = (!use_standard_metadata).then_some(self.max_paged_context_len);
        let paged_graph_capacity = self
            .sliding_window
            .map(|window| {
                window
                    .saturating_add(self.query_len.saturating_sub(1))
                    .saturating_add(block_size.saturating_sub(1))
                    .min(self.max_paged_context_len)
            })
            .or(graph_capacity);
        let max_block_table_len =
            self.graph_block_table_len(max_block_table_len, max_context_len, paged_graph_capacity);

        let batch_size = block_tables.len();
        let paged_kv = requirements
            .flashinfer_paged_kv
            .then(|| {
                make_paged_kv_tensors(
                    &block_tables,
                    paged_attn_context_lens,
                    block_size,
                    batch_size * max_block_table_len,
                )
            })
            .transpose()?;
        let tile_plan = requirements
            .flashinfer_tile_plan
            .then(|| {
                let (split_pages, tiles_per_row) =
                    self.decode_tiles(block_size, batch_size, max_context_len, max_block_table_len);
                make_paged_kv_decode_tensors(
                    &block_tables,
                    paged_attn_context_lens,
                    block_size,
                    split_pages,
                    batch_size * tiles_per_row,
                )
            })
            .transpose()?;
        let block_tables_tensor = if requirements.block_tables {
            Some(
                make_block_table_tensor(&block_tables, max_block_table_len)?
                    .reshape(((), max_block_table_len))?,
            )
        } else {
            None
        };
        let context_lens_tensor = requirements
            .context_lens
            .then(|| {
                Tensor::from_vec(
                    paged_attn_context_lens
                        .iter()
                        .map(|x| *x as u32)
                        .collect::<Vec<_>>(),
                    (paged_attn_context_lens.len(),),
                    &Device::Cpu,
                )
            })
            .transpose()?;
        let paged_tensors = DecodeViewHostTensors {
            block_tables: block_tables_tensor,
            context_lens: context_lens_tensor,
            paged_kv,
            tile_plan,
        };
        let full_matches_paged = self.sliding_window.is_none();
        let full_tensors = if full_matches_paged {
            None
        } else {
            let full_max_block_table_len = self.graph_block_table_len(
                full_max_block_table_len,
                full_max_context_len,
                graph_capacity,
            );
            let block_tables_tensor = if requirements.block_tables {
                Some(
                    make_block_table_tensor(full_block_tables, full_max_block_table_len)?
                        .reshape(((), full_max_block_table_len))?,
                )
            } else {
                None
            };
            let context_lens_tensor = requirements
                .context_lens
                .then(|| {
                    Tensor::from_vec(
                        full_paged_attn_context_lens
                            .iter()
                            .map(|x| *x as u32)
                            .collect::<Vec<_>>(),
                        (full_paged_attn_context_lens.len(),),
                        &Device::Cpu,
                    )
                })
                .transpose()?;
            let paged_kv = requirements
                .flashinfer_paged_kv
                .then(|| {
                    make_paged_kv_tensors(
                        full_block_tables,
                        full_paged_attn_context_lens,
                        block_size,
                        full_block_tables.len() * full_max_block_table_len,
                    )
                })
                .transpose()?;
            let tile_plan = requirements
                .flashinfer_tile_plan
                .then(|| {
                    let (split_pages, tiles_per_row) = self.decode_tiles(
                        block_size,
                        batch_size,
                        full_max_context_len,
                        full_max_block_table_len,
                    );
                    make_paged_kv_decode_tensors(
                        full_block_tables,
                        full_paged_attn_context_lens,
                        block_size,
                        split_pages,
                        full_block_tables.len() * tiles_per_row,
                    )
                })
                .transpose()?;
            Some(DecodeViewHostTensors {
                block_tables: block_tables_tensor,
                context_lens: context_lens_tensor,
                paged_kv,
                tile_plan,
            })
        };

        let keep_lens = (!self.keep_lens.is_empty())
            .then(|| {
                Tensor::from_vec(
                    self.keep_lens.iter().map(|&x| x as u32).collect::<Vec<_>>(),
                    (self.keep_lens.len(),),
                    &Device::Cpu,
                )
            })
            .transpose()?;
        let mut keep_lens_map = HashMap::new();
        let mut slot_mappings_map = HashMap::new();
        let mut paged_maps = DecodeViewDeviceMaps::default();
        let mut full_maps = DecodeViewDeviceMaps::default();
        for device in &self.devices {
            slot_mappings_map.insert(
                device.location(),
                decode_metadata_tensor(&slot_mappings, device, stage_on_host)?,
            );
            paged_maps.insert(&paged_tensors, device, stage_on_host)?;
            if let Some(keep_lens) = keep_lens.as_ref() {
                keep_lens_map.insert(
                    device.location(),
                    decode_metadata_tensor(keep_lens, device, stage_on_host)?,
                );
            }
            if let Some(full_tensors) = full_tensors.as_ref() {
                full_maps.insert(full_tensors, device, stage_on_host)?;
            }
        }
        if full_matches_paged {
            full_maps = DecodeViewDeviceMaps {
                block_tables: paged_maps.block_tables.clone(),
                context_lens: paged_maps.context_lens.clone(),
                paged_kv_indptr: paged_maps.paged_kv_indptr.clone(),
                paged_kv_indices: paged_maps.paged_kv_indices.clone(),
                paged_kv_last_page_len: paged_maps.paged_kv_last_page_len.clone(),
                request_indices: paged_maps.request_indices.clone(),
                kv_tile_indices: paged_maps.kv_tile_indices.clone(),
                o_indptr: paged_maps.o_indptr.clone(),
                kv_chunk_size: paged_maps.kv_chunk_size.clone(),
                block_valid_mask: paged_maps.block_valid_mask.clone(),
            };
        }

        let flashinfer = requirements.flashinfer_paged_kv.then(|| {
            let sliding = (!full_matches_paged).then(|| {
                flashinfer_view(
                    requirements
                        .context_lens
                        .then_some(paged_maps.block_tables.clone()),
                    requirements
                        .context_lens
                        .then_some(paged_maps.context_lens.clone()),
                    flashinfer_paged_kv(
                        paged_maps.paged_kv_indptr.clone(),
                        paged_maps.paged_kv_indices.clone(),
                        paged_maps.paged_kv_last_page_len.clone(),
                    ),
                    flashinfer_tile_plan(
                        paged_maps.request_indices.clone(),
                        paged_maps.kv_tile_indices.clone(),
                        paged_maps.o_indptr.clone(),
                        paged_maps.kv_chunk_size.clone(),
                        paged_maps.block_valid_mask.clone(),
                    ),
                )
            });
            let logical = flashinfer_view(
                requirements
                    .context_lens
                    .then_some(full_maps.block_tables.clone()),
                requirements
                    .context_lens
                    .then_some(full_maps.context_lens.clone()),
                flashinfer_paged_kv(
                    full_maps.paged_kv_indptr.clone(),
                    full_maps.paged_kv_indices.clone(),
                    full_maps.paged_kv_last_page_len.clone(),
                ),
                flashinfer_tile_plan(
                    full_maps.request_indices.clone(),
                    full_maps.kv_tile_indices.clone(),
                    full_maps.o_indptr.clone(),
                    full_maps.kv_chunk_size.clone(),
                    full_maps.block_valid_mask.clone(),
                ),
            );
            flashinfer_metadata(logical, sliding)
        });

        Ok(PagedAttentionInputMetadata {
            slot_mappings: slot_mappings_map,
            sliding_slot_mappings: self.sliding_slot_mapping_tensors(stage_on_host)?,
            block_tables: requirements.block_tables.then_some(paged_maps.block_tables),
            context_lens: requirements.context_lens.then_some(paged_maps.context_lens),
            block_size: Some(block_size),
            paged_context_lens_cpu: Some(paged_attn_context_lens.clone()),
            full_paged_context_lens_cpu: Some(full_paged_attn_context_lens.clone()),
            max_context_len: requirements.context_lens.then_some(max_context_len),
            full_block_tables: requirements.block_tables.then_some(full_maps.block_tables),
            full_context_lens: requirements.context_lens.then_some(full_maps.context_lens),
            full_max_context_len: requirements.context_lens.then_some(full_max_context_len),
            is_first_prompt_chunk: false,
            is_final_prompt_chunk: true,
            needs_logits: true,
            row_scorer: None,
            prompt_chunk_attention_policy: MultimodalAttentionPolicy::Causal,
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
            decode_rows: Some(self.clone()),
            prompt_keep_lens_cpu: (!self.keep_lens.is_empty()).then(|| self.keep_lens.clone()),
            prompt_keep_lens: keep_lens.is_some().then_some(keep_lens_map),
            speculative_tree: None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptChunkPlan {
    pub start: usize,
    pub end: usize,
    pub attention_policy: MultimodalAttentionPolicy,
}

#[derive(Clone)]
pub struct PagedAttentionMeta {
    pub sliding_window: Option<usize>,
    /// Decode rows carry their sequence's prompt length, which the model's windows spare.
    pub window_keeps_prompt: bool,
    pub block_size: usize,
    pub max_paged_context_len: usize,
    pub attention_backend: AttentionBackendKind,
    pub prefill_attention_heads: usize,
    pub prefill_key_value_heads: usize,
    pub prefill_head_dim: usize,
    pub kv_cache_manager: Arc<tokio::sync::Mutex<KVCacheManager>>,
    pub prompt_chunk_size: Option<usize>,
    pub scheduled_prompt_chunks: Option<Vec<PromptChunkPlan>>,
    pub prompt_chunk_attention_policy: MultimodalAttentionPolicy,
    pub has_noncausal_mm_context: bool,
    pub prefix_gather_workspace_limit: Option<usize>,
    pub mm_prefix_ranges_by_seq_id: HashMap<usize, Vec<(usize, usize)>>,
    pub full_mm_prefix_ranges_by_seq_id: HashMap<usize, Vec<(usize, usize)>>,
    pub enable_packed_prefill: bool,
    /// False only for non-final chunks of a chunked prompt; block-diffusion models skip
    /// canvas generation until the prompt is fully encoded.
    pub is_final_prompt_chunk: bool,
    /// False when the pipeline discards this forward's logits, so models skip the lm_head.
    pub needs_logits: bool,
    /// Which scheduled rows' chunks end their sequence, in a scheduler-visible prompt step: those sample, a mixed
    /// step's other prompt rows do not. Empty otherwise.
    pub final_prompt_rows: Vec<bool>,
    /// A scoring request's scorer, which takes the final head's logits in place of the response.
    pub row_scorer: Option<crate::logits_reference::RowScorerHandle>,
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLOCK: usize = 4;
    const NULL: usize = 0;

    fn rows(slot: i64, full: &[usize], sliding: &[usize]) -> DecodePagedRows {
        let len = usize::try_from(slot).unwrap() % BLOCK + BLOCK + 1;
        DecodePagedRows {
            slot_mappings: vec![vec![slot]],
            block_tables: BlockTableSnapshot::from_sequence_tables(vec![full.into()], 1),
            context_lens: vec![len],
            full_context_lens: vec![len],
            query_len: 1,
            block_size: BLOCK,
            use_standard_metadata: false,
            max_paged_context_len: 64,
            sliding_window: Some(BLOCK),
            decode_window: 1,
            devices: vec![Device::Cpu],
            num_kv_heads: 1,
            keep_lens: Vec::new(),
            sliding: None,
        }
        .with_sliding_tables(Some(SlidingTables {
            tables: vec![sliding.into()],
            null: NULL,
        }))
    }

    #[test]
    fn a_sliding_row_advances_within_its_block_as_a_rebuild_would() {
        let (full, sliding) = ([3, 5], [NULL, 7]);
        let advanced = rows(21, &full, &sliding).advance_one_token(1).unwrap();
        let rebuilt = rows(22, &full, &sliding);
        assert_eq!(advanced.slot_mappings, rebuilt.slot_mappings);
        let (a, r) = (advanced.sliding.unwrap(), rebuilt.sliding.unwrap());
        assert_eq!(a.slot_mappings, r.slot_mappings);
        assert_eq!(a.block_tables.row(0), r.block_tables.row(0));
    }

    #[test]
    fn a_sliding_row_leaving_its_block_does_not_advance() {
        assert!(rows(23, &[3, 5], &[NULL, 7]).advance_one_token(1).is_none());
    }

    #[test]
    fn each_verify_sequence_translates_through_its_own_sliding_table() {
        const ROWS: usize = 3;
        let full: [&[usize]; 2] = [&[3, 5], &[6, 8]];
        let sliding: [&[usize]; 2] = [&[NULL, 7], &[NULL, 9]];
        let slots = |table: &[usize]| {
            (0..ROWS)
                .map(|row| (table[1] * BLOCK + row) as i64)
                .collect()
        };
        let verify = DecodePagedRows {
            slot_mappings: full.iter().map(|table| slots(table)).collect(),
            block_tables: BlockTableSnapshot::from_sequence_tables(
                full.iter().map(|&table| table.into()).collect(),
                ROWS,
            ),
            context_lens: vec![BLOCK + ROWS; full.len() * ROWS],
            full_context_lens: vec![BLOCK + ROWS; full.len() * ROWS],
            query_len: ROWS,
            block_size: BLOCK,
            use_standard_metadata: false,
            max_paged_context_len: 64,
            sliding_window: Some(BLOCK),
            decode_window: 1,
            devices: vec![Device::Cpu],
            num_kv_heads: 1,
            keep_lens: Vec::new(),
            sliding: None,
        }
        .with_sliding_tables(Some(SlidingTables {
            tables: sliding.iter().map(|&table| table.into()).collect(),
            null: NULL,
        }));
        let expected: Vec<Vec<i64>> = sliding.iter().map(|table| slots(table)).collect();
        assert_eq!(verify.sliding.unwrap().slot_mappings, expected);
    }
}
