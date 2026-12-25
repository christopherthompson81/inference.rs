//! Vulkan decode steps captured once per input shape and replayed after their inputs are copied into the captured ones.

use crate::paged_attention::PagedAttentionInputMetadata;
use crate::paged_attention::input_metadata::DecodePagedRows;
use inference_nn::model::DeviceTensorMap;
use inference_tensor::vulkan::Capture;
use inference_tensor::{DType, Result, Tensor};

// captures kept at once: a sequence's table widths step through a few buckets, batches change the rest
const MAX_ENTRIES: usize = 16;
/// Decode steps captured, and steps replayed from a capture (`/metrics`; `scripts/vulkan_replay_check.py` reads them).
const CAPTURES_METRIC: &str = "inference_vulkan_decode_captures_total";
const REPLAYS_METRIC: &str = "inference_vulkan_decode_replays_total";

/// A decode step's attention metadata built on the host from its rows, with its positions: what a replay writes into its
/// capture's inputs, without device tensors made and copied for each.
pub(crate) fn host_metadata(
    rows: &std::sync::Arc<DecodePagedRows>,
    position_ids: &[usize],
    query_len: usize,
) -> Result<PagedAttentionInputMetadata> {
    let cpu = inference_tensor::Device::Cpu;
    let host_rows = std::sync::Arc::new(DecodePagedRows {
        devices: vec![cpu.clone()],
        ..(**rows).clone()
    });
    let mut meta = host_rows
        .build_materialized()
        .map_err(inference_tensor::Error::msg)?;
    meta.rope_positions = Some(std::collections::HashMap::from([(
        cpu.location(),
        crate::model::decode_positions_tensor(position_ids, query_len, &cpu)?,
    )]));
    Ok(meta)
}

type Key = Vec<(&'static str, Vec<usize>, DType)>;

/// A replayed decode step, for the step one token on: the capture's token input (where a device sampler writes the
/// next tokens), the step's rows and positions, and its inputs from outside the metadata.
pub struct VulkanDecodeLaunch {
    pub(crate) resident_input: Tensor,
    pub(crate) rows: std::sync::Arc<DecodePagedRows>,
    pub(crate) position_ids: Vec<usize>,
    pub(crate) extra: Vec<(&'static str, Tensor)>,
    pub(crate) state_row: Option<u32>,
    // what a token-window model reads before the step's tokens, its rows' tokens up to the step's input
    pub(crate) window: Option<LaunchWindow>,
}

/// The token window a launched step's model reads: known on the host, or kept by the model's gather thread, which
/// advanced it past the step's input tokens once they were read back.
pub(crate) enum LaunchWindow {
    Host(crate::model::TokenWindow),
    Gathered,
}

impl VulkanDecodeLaunch {
    pub(crate) fn real_batch(&self) -> usize {
        self.position_ids.len()
    }

    pub(crate) fn resident_input(&self) -> &Tensor {
        &self.resident_input
    }
}

struct Entry {
    key: Key,
    inputs: Vec<Tensor>,
    logits: Tensor,
    capture: Capture,
    // the capture's serial, which names what the model kept from its forward for the replays
    serial: u64,
}

/// The model's host work around each replay: what a captured step leaves to its replays (`before`), and what follows
/// the replay of a capture, by its serial (`after`).
pub(crate) struct ReplayHooks<'a> {
    pub before: &'a dyn Fn() -> Result<()>,
    pub after: &'a dyn Fn(u64) -> Result<()>,
}

#[derive(Default)]
pub(crate) struct VulkanDecodeReplay {
    entries: Vec<Entry>,
    disabled: bool,
}

/// A decode step's device inputs: the token ids and every tensor of its attention metadata, in a fixed order.
pub(crate) struct StepTensors {
    key: Key,
    tensors: Vec<Tensor>,
    // how many of `tensors` (the last) are from outside the metadata
    extra: usize,
}

impl StepTensors {
    /// `None` when the metadata spans more than one device or is a tree verify's. `extra` are inputs outside the
    /// metadata (a recurrent cache's state slots), last. `state_row` is a lone sequence's state slot: its forward works
    /// on that row of the state in place, so a capture serves only the slot it was made on.
    pub(crate) fn of(
        input_ids: &Tensor,
        meta: &mut PagedAttentionInputMetadata,
        extra: &[(&'static str, Tensor)],
        state_row: Option<u32>,
    ) -> Option<Self> {
        if meta.speculative_tree.is_some() {
            return None;
        }
        let mut step = Self {
            key: vec![("input_ids", input_ids.dims().to_vec(), input_ids.dtype())],
            tensors: vec![input_ids.clone()],
            extra: extra.len(),
        };
        let mut single = true;
        visit(
            meta,
            &mut |name, t| {
                step.key.push((name, t.dims().to_vec(), t.dtype()));
                step.tensors.push(t.clone());
            },
            &mut single,
        );
        for (name, t) in extra {
            step.key.push((name, t.dims().to_vec(), t.dtype()));
            step.tensors.push(t.clone());
        }
        if let Some(row) = state_row {
            step.key.push(("state_row", vec![row as usize], DType::U32));
        }
        single.then_some(step)
    }
}

// each tensor map of `meta` in a fixed order; `single` turns false on a map spanning several devices
fn visit(
    meta: &mut PagedAttentionInputMetadata,
    f: &mut dyn FnMut(&'static str, &mut Tensor),
    single: &mut bool,
) {
    let mut maps: Vec<(&'static str, Option<&mut DeviceTensorMap>)> = vec![
        ("slot_mappings", Some(&mut meta.slot_mappings)),
        ("sliding_slot_mappings", meta.sliding_slot_mappings.as_mut()),
        ("block_tables", meta.block_tables.as_mut()),
        ("context_lens", meta.context_lens.as_mut()),
        ("full_block_tables", meta.full_block_tables.as_mut()),
        ("full_context_lens", meta.full_context_lens.as_mut()),
        ("rope_positions", meta.rope_positions.as_mut()),
        ("prompt_keep_lens", meta.prompt_keep_lens.as_mut()),
        ("cu_seqlens_q", meta.cu_seqlens_q.as_mut()),
        ("cu_seqlens_kv", meta.cu_seqlens_kv.as_mut()),
        ("mm_prefix_ranges", meta.mm_prefix_ranges.as_mut()),
        ("full_mm_prefix_ranges", meta.full_mm_prefix_ranges.as_mut()),
    ];
    if let Some(flashinfer) = meta.flashinfer.as_mut() {
        let views = &mut flashinfer.views;
        for view in std::iter::once(&mut views.logical).chain(views.sliding.as_mut()) {
            let (kv, plan) = (&mut view.paged_kv, &mut view.tile_plan);
            maps.extend([
                ("view_block_tables", view.block_tables.as_mut()),
                ("view_context_lens", view.context_lens.as_mut()),
                ("paged_kv_indptr", Some(&mut kv.indptr)),
                ("paged_kv_indices", Some(&mut kv.indices)),
                ("paged_kv_last_page_len", Some(&mut kv.last_page_len)),
                ("request_indices", Some(&mut plan.request_indices)),
                ("kv_tile_indices", Some(&mut plan.kv_tile_indices)),
                ("o_indptr", Some(&mut plan.o_indptr)),
                ("kv_chunk_size", Some(&mut plan.kv_chunk_size)),
                ("block_valid_mask", Some(&mut plan.block_valid_mask)),
            ]);
        }
    }
    for (name, map) in maps.into_iter() {
        let Some(map) = map else { continue };
        *single &= map.len() <= 1;
        for t in map.values_mut() {
            f(name, t);
        }
    }
}

impl VulkanDecodeReplay {
    pub(crate) fn disabled(&self) -> bool {
        self.disabled
    }

    pub(crate) fn disable(&mut self) {
        self.disabled = true;
        self.entries.clear();
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    /// Replays the capture of `step`'s shapes with its inputs copied in, returning a copy of the logits and the
    /// capture's token input; `None` when nothing captured these shapes. With `resident`, the token ids are left to
    /// what a device sampler already wrote into the token input.
    pub(crate) fn replay(
        &mut self,
        step: &StepTensors,
        resident: bool,
        hooks: &ReplayHooks<'_>,
    ) -> Result<Option<(Tensor, Tensor)>> {
        self.replay_after(step, resident, hooks, || Ok(true))
    }

    /// As [`Self::replay`], running `before_submit` between writing the inputs and submitting the replay (a step
    /// waiting on its token for what it stages from it); `false` from it leaves the capture unreplayed.
    pub(crate) fn replay_after(
        &mut self,
        step: &StepTensors,
        resident: bool,
        hooks: &ReplayHooks<'_>,
        before_submit: impl FnOnce() -> Result<bool>,
    ) -> Result<Option<(Tensor, Tensor)>> {
        let Some(at) = self.entries.iter().position(|e| e.key == step.key) else {
            return Ok(None);
        };
        // most recent last, so the eviction below drops the least recently replayed
        let entry = self.entries.remove(at);
        let skip = usize::from(resident);
        let inputs = inference_tensor::vulkan::host_span("replay inputs");
        // host inputs (the metadata) go in together from one staging buffer; device ones (token ids, slots) by a copy
        let mut host = Vec::new();
        for (dst, src) in entry.inputs.iter().zip(&step.tensors).skip(skip) {
            if src.device().is_cpu() {
                host.push((dst, src));
            } else {
                dst.slice_set(&src.contiguous()?, 0, 0)?;
            }
        }
        inference_tensor::vulkan::write_from_host(&host)?;
        drop(inputs);
        if !before_submit()? {
            self.entries.push(entry);
            return Ok(None);
        }
        {
            let _hooks = inference_tensor::vulkan::host_span("replay model hooks");
            (hooks.before)()?;
        }
        inference_tensor::vulkan::replay(&entry.capture)?;
        metrics::counter!(REPLAYS_METRIC).increment(1);
        {
            let _hooks = inference_tensor::vulkan::host_span("replay model hooks");
            (hooks.after)(entry.serial)?;
        }
        let _logits = inference_tensor::vulkan::host_span("replay logits copy");
        let logits = entry.logits.copy()?;
        let resident_input = entry.inputs[0].clone();
        self.entries.push(entry);
        Ok(Some((logits, resident_input)))
    }

    /// Runs `forward` on copies of `step`'s inputs (the token ids and `meta`, which `step` was taken from) under a
    /// capture of `device`'s stream, keeps the capture and replays it once (the capture itself ran nothing). The
    /// metadata `forward` gets holds the copies; `install` puts the copies of the extra inputs where the model reads
    /// them, before the capture begins.
    pub(crate) fn capture(
        &mut self,
        device: &inference_tensor::Device,
        step: StepTensors,
        meta: &PagedAttentionInputMetadata,
        install: impl FnOnce(&[Tensor]) -> Result<()>,
        hooks: &ReplayHooks<'_>,
        forward: impl FnOnce(&Tensor, &PagedAttentionInputMetadata) -> Result<Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let input_ids = step.tensors[0].contiguous()?.copy()?;
        let mut meta = meta.clone();
        let mut inputs = vec![input_ids.clone()];
        let mut failed = None;
        visit(
            &mut meta,
            &mut |_, t| match t.contiguous().and_then(|c| c.copy()) {
                Ok(copy) => {
                    *t = copy.clone();
                    inputs.push(copy);
                }
                Err(err) => failed = Some(err),
            },
            &mut true,
        );
        if let Some(err) = failed {
            return Err(err);
        }
        let extra = step.tensors[step.tensors.len() - step.extra..]
            .iter()
            .map(|t| t.contiguous()?.copy())
            .collect::<Result<Vec<_>>>()?;
        inputs.extend(extra.iter().cloned());
        install(&extra)?;
        let capturing = inference_tensor::vulkan::begin_capture(device)?;
        let serial = inference_tensor::vulkan::capture_serial();
        let logits = forward(&input_ids, &meta)?;
        let capture = capturing.finish()?;
        metrics::counter!(CAPTURES_METRIC).increment(1);
        tracing::debug!(
            "Captured a Vulkan decode step: {} dispatches, inputs {:?}",
            capture.dispatches(),
            step.key
        );
        if self.entries.len() >= MAX_ENTRIES {
            self.entries.remove(0);
        }
        (hooks.before)()?;
        inference_tensor::vulkan::replay(&capture)?;
        (hooks.after)(serial)?;
        let out = logits.copy()?;
        let resident_input = inputs[0].clone();
        self.entries.push(Entry {
            key: step.key,
            inputs,
            logits,
            capture,
            serial,
        });
        Ok((out, resident_input))
    }
}
