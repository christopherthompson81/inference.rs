mod amoe;
pub(crate) mod audiocpp;
mod auto;
pub(crate) mod cache_manager;
pub(crate) use crate::model::{ModelForwardContext, recurrent_batch_kind_for_input};
pub mod chat_template;
mod class_head;
#[cfg(feature = "cuda")]
pub(crate) mod cuda_graph;
mod d1_decision;
mod decoder;
mod decoder_core;
mod joint_decision;
#[cfg(feature = "vulkan")]
mod vulkan_replay;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use cuda_graph::CudaDecodeGraphLaunch;
mod diffusion;
mod diffusion_processor;
mod embedding;
pub(crate) mod execution;
mod ggml;
mod gguf;
pub(crate) mod hf;
mod hf_config;
mod inputs_processor;
mod isq;
mod isq_flow;
pub use isq_flow::CalibrationStatus;
pub(crate) mod llg;
mod loaders;
mod loading;
mod multimodal;
mod nemotron_decision;
mod normal;
mod paths;
mod phonemizer_data;
pub(crate) mod processing;
pub(crate) mod prompt_chunks;
#[cfg(test)]
mod prompt_sweep_tests;
#[cfg(test)]
mod prompt_text_tests;
#[cfg(test)]
mod tool_prompt_tests;
pub(crate) use prompt_chunks::CheckpointHints;
mod response;
pub(crate) mod sampling;
mod speech;
mod speech_backbone;
mod step;
pub(crate) mod tokenizer;
mod tokens;
mod transcription;

use crate::IntervalLogger;
use crate::PagedAttentionConfig;
use crate::amoe::{AnyMoeConfig, AnyMoeExpertType, AnyMoeTrainingInputs, AnyMoeTrainingResult};
use crate::attention::FlashParams;
use crate::device_map::DeviceMapper;
use crate::kv_cache::{GdnDeferredStateSpec, PagedAuxiliaryPrefixState};
pub use crate::model::{DiffusionGenerationParams, MAX_REFERENCE_IMAGES, ReferenceImages};
use crate::paged_attention::PagedAttentionInputMetadata;
use crate::paged_attention::{
    AttentionBackendKind, CacheConfig, CacheEngine, MemoryGpuConfig, ModelConfigLike,
};
use crate::prefix_cacher::PrefixCacheManagerV2;
pub use amoe::{AnyMoeLoader, AnyMoePipeline};
pub use audiocpp::local_package_ggufs;
pub use auto::{
    AutoLoader, AutoLoaderBuilder, DetectedModel, DetectedModelKind, detect_local_model,
};
pub use diffusion::{DiffusionLoader, DiffusionLoaderBuilder};
pub(crate) use embedding::EmbeddingLoadContext;
pub use embedding::{
    EmbeddingCapabilities, EmbeddingLoader, EmbeddingLoaderBuilder, EmbeddingSpecificConfig,
};
#[doc(hidden)]
pub use execution::{StepLookahead, StepSubmission};
use futures::future::BoxFuture;
pub use ggml::{GGMLLoader, GGMLLoaderBuilder, GGMLSpecificConfig};
pub use gguf::{
    GGUFLoader, GGUFLoaderBuilder, GGUFSpecificConfig, gguf_answers_decisions, gguf_reranks,
    gguf_tensor_names,
};
pub use hf_config::HfConfigOverrides;
use image::DynamicImage;
pub use inference_nn::loaders::{Modalities, MultimodalPromptPrefixer, SupportedModality};
use inference_protocol::chat_template::ChatTemplate;
pub use inputs_processor::InputProcessorOutput;
pub(crate) use isq::IsqModelLoader;
#[cfg(feature = "utoipa")]
pub use isq::UqffWriteSpec;
pub use isq::{
    DEFAULT_CALIBRATION_CHUNK, Exl3WriteConfig, HessiansConfig, InOrderQuantizeConfig,
    KldScoreConfig, LayersNotStreamed, MeasureConfig,
};
pub use isq::{
    IsqOrganization, UQFF_MULTI_FILE_DELIMITER, UqffWriteConfig, expand_isq_value,
    expand_uqff_shards, parse_uqff_shard, resolve_uqff_report_output, resolve_uqff_shorthand,
};
pub use isq_flow::{MODEL_RUN, report_kld_runs};
use llguidance::toktrie::TokEnv;
#[cfg(feature = "models-gemma")]
pub use loaders::GemmaLoader;
pub(crate) use loaders::MultimodalProcessorFactory;
#[cfg(feature = "models-qwen")]
pub use loaders::Qwen2Loader;
#[cfg(feature = "models-other")]
pub use loaders::Starcoder2Loader;
pub use loaders::{
    AutoDeviceMapParams, AutoEmbeddingLoader, AutoMultimodalLoader, AutoNormalLoader,
    DeviceMappedModelLoader, DiffusionLoaderType, DiffusionModel, DiffusionModelLoader,
    EmbeddingLoaderType, EmbeddingModel, EmbeddingModelLoader, EmbeddingModelPaths,
    EmbeddingModule, EmbeddingModulePaths, EmbeddingModuleType, FluxLoader, HiDreamO1Loader,
    Ideogram46Loader, LoadOptions, Loader, LocalModelPaths, ModelKind, ModelPaths,
    MultimodalLoaderType, MultimodalModel, MultimodalModelLoader, NormalLoaderType,
    NormalLoadingMetadata, NormalModel, NormalModelLoader, QuantizationKind, TokenSource,
    write_hidream_gguf,
};
#[cfg(feature = "models-llama")]
pub use loaders::{
    Idefics2Loader, LLaVALoader, LLaVANextLoader, LlamaLoader, MistralLoader, MixtralLoader,
};
#[cfg(feature = "models-phi")]
pub use loaders::{Phi2Loader, Phi3Loader, Phi3VLoader};
pub use loaders::{checkpoint_answers_decisions, checkpoint_reranks};
pub(crate) use loaders::{checkpoint_runtime_size, checkpoint_runtime_size_where};
pub(crate) use step::start_decoding_prompt_rows;
#[allow(clippy::too_many_arguments)]
pub fn get_device_layers_for_loader(
    loader: &dyn loaders::DeviceMappedModelLoader,
    config: &str,
    num_layers: usize,
    layer_sizes_in_bytes: Vec<usize>,
    non_mapped_size_in_bytes: usize,
    total_model_size_in_bytes: usize,
    devices: &[Device],
    dtype: DType,
    params: &loaders::AutoDeviceMapParams,
    paged_attn_config: Option<&mut PagedAttentionConfig>,
) -> Result<crate::device_map::DeviceMapMetadata> {
    loaders::auto_device_map::get_device_layers(
        loader,
        config,
        num_layers,
        None,
        layer_sizes_in_bytes,
        non_mapped_size_in_bytes,
        total_model_size_in_bytes,
        devices,
        dtype,
        params,
        paged_attn_config,
    )
}

pub(crate) fn finish_dynamic_lora_runtime(
    paths: &dyn ModelPaths,
    layers: Arc<inference_quant::LoraLayerRegistry>,
    runtime_config: crate::LoraRuntimeConfig,
    live_updates: bool,
) -> Result<Arc<crate::DynamicLoraRuntime>> {
    let AdapterPaths::Lora(adapter_paths) = paths.get_adapter_paths() else {
        unreachable!("LoRA loaders require resolved LoRA adapter paths")
    };

    layers.finalize()?;
    let runtime = Arc::new(crate::DynamicLoraRuntime::new(
        layers,
        runtime_config,
        live_updates,
    )?);
    for adapter in adapter_paths {
        let info = runtime.load_from_safetensors(
            adapter.alias.clone(),
            adapter.source.clone(),
            adapter.revision.clone(),
            &adapter.config_path,
            &adapter.weights_path,
        )?;
        tracing::info!(
            alias = %info.alias,
            generation = %info.generation,
            rank = info.rank,
            bytes = info.bytes,
            "LoRA adapter preloaded"
        );
    }
    Ok(runtime)
}

use inference_quant::IsqType;
pub use multimodal::{MultimodalLoader, MultimodalLoaderBuilder, MultimodalSpecificConfig};
pub use normal::{NormalLoader, NormalLoaderBuilder, NormalSpecificConfig};
pub(crate) use paths::get_chat_template;
pub use paths::{AdapterPaths, ResolvedLoraAdapter};
#[cfg(feature = "models-llama")]
pub(crate) use processing::apply_chat_template;
pub(crate) use processing::{BasicProcessor, MessagesAction, Processor};
use rand_isaac::Isaac64Rng;
pub use speech::{SpeechLoader, SpeechLoaderType, SpeechPipeline};
use std::any::Any;
use std::fmt::Debug;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::time::Duration;
pub use transcription::{
    DiarizationLoader, DiarizationLoaderType, LanguageIdLoader, TranscriptionLoader,
    TranscriptionLoaderType, TranscriptionPipeline, VoiceActivityLoader, write_asr_gguf,
};

pub type SpeechPreparation = Box<dyn FnOnce() -> std::result::Result<(), String> + Send>;

use tokenizers::Tokenizer;

use anyhow::Result;
use inference_tensor::{DType, Device, IndexOp, Tensor, Var};

use crate::paged_attention::block_hash::{MultimodalAttentionPolicy, compute_block_hashes};
use crate::sequence::Sequence;

use prompt_chunks::{PromptChunkPlan, next_prompt_chunk_group};

pub(crate) use self::inputs_processor::is_inputs_processor_validation_error;
pub use self::inputs_processor::{
    InputsProcessor, InputsProcessorType, text_models_inputs_processor,
};
use crate::paged_attention::PagedAttentionMeta;

#[cfg(feature = "cuda")]
pub(crate) fn synchronize_cuda_contexts(primary: &Device, mapper: &dyn DeviceMapper) -> Result<()> {
    let mut devices = mapper.get_unique_devices();
    if !devices.iter().any(|device| device.same_device(primary)) {
        devices.push(primary.clone());
    }
    let _context = inference_tensor::cuda_backend::context_wide_scope();
    for device in devices {
        if let Device::Cuda(cuda) = device {
            cuda.cuda_stream().context().synchronize()?;
        }
    }
    Ok(())
}

pub(crate) fn resolve_lora_execution(
    runtime: Option<&crate::DynamicLoraRuntime>,
    input_ids: &Tensor,
    paged_attn_meta: Option<&PagedAttentionInputMetadata>,
    flash_meta: &FlashParams,
    adapter_leases: &[Option<crate::AdapterLease>],
) -> inference_tensor::Result<Option<Arc<inference_quant::LoraExecution>>> {
    let (batch, sequence_length) = input_ids.dims2()?;
    let query_lens = if flash_meta.packed {
        if batch != 1 {
            inference_tensor::bail!("packed adapter routing requires a flat physical batch");
        }
        let query_lens = paged_attn_meta
            .and_then(|metadata| metadata.query_lens.as_deref())
            .ok_or_else(|| {
                inference_tensor::Error::msg(
                    "packed adapter routing requires logical query lengths",
                )
            })?;
        if adapter_leases.len() != query_lens.len() {
            inference_tensor::bail!(
                "adapter lease count {} does not match packed logical sequence count {}",
                adapter_leases.len(),
                query_lens.len()
            );
        }
        let logical_tokens = query_lens.iter().sum::<usize>();
        if logical_tokens != sequence_length {
            inference_tensor::bail!(
                "packed logical query lengths total {logical_tokens} does not match physical sequence length {sequence_length}"
            );
        }
        Some(query_lens)
    } else {
        if adapter_leases.len() != batch {
            inference_tensor::bail!(
                "adapter lease count {} does not match model batch size {batch}",
                adapter_leases.len()
            );
        }
        None
    };
    if adapter_leases.iter().all(Option::is_none) {
        return Ok(None);
    }
    let runtime = runtime.ok_or_else(|| {
        inference_tensor::Error::msg(
            "request selected an adapter on a pipeline without dynamic LoRA",
        )
    })?;
    match query_lens {
        Some(query_lens) => runtime
            .ragged_execution(adapter_leases, query_lens)
            .map(Some),
        None => runtime.execution(adapter_leases, sequence_length).map(Some),
    }
}

pub(crate) fn validate_lora_loader_config(
    adapters: Option<&[crate::LoraAdapterSpec]>,
    runtime_config: Option<crate::LoraRuntimeConfig>,
) -> anyhow::Result<()> {
    if let Some(runtime_config) = runtime_config {
        runtime_config.validate()?;
    }
    let Some(adapters) = adapters else {
        return Ok(());
    };
    let mut aliases = std::collections::HashSet::new();
    for adapter in adapters {
        let alias = adapter.alias.trim();
        if alias.is_empty() {
            anyhow::bail!("LoRA adapter alias must not be empty");
        }
        if alias.len() > crate::MAX_LORA_ALIAS_BYTES {
            anyhow::bail!(
                "LoRA adapter alias must not exceed {} bytes",
                crate::MAX_LORA_ALIAS_BYTES
            );
        }
        if adapter.source.trim().is_empty() {
            anyhow::bail!(
                "LoRA adapter source for alias `{}` must not be empty",
                adapter.alias
            );
        }
        if adapter.revision().is_empty() {
            anyhow::bail!(
                "LoRA adapter revision for alias `{}` must not be empty",
                adapter.alias
            );
        }
        if adapter
            .base_model_name
            .as_deref()
            .is_some_and(|model| model.trim().is_empty())
        {
            anyhow::bail!(
                "LoRA adapter `{}` has an empty base_model_name",
                adapter.alias
            );
        }
        if !aliases.insert(alias) {
            anyhow::bail!(
                "LoRA adapter alias `{}` is specified more than once",
                adapter.alias
            );
        }
    }
    if let Some(config) = runtime_config.filter(|config| aliases.len() > config.max_adapters) {
        anyhow::bail!(
            "LoRA adapter preload count {} exceeds the configured maximum {}",
            aliases.len(),
            config.max_adapters
        );
    }
    Ok(())
}

pub use crate::kv_cache::{Cache, EitherCache, KvCache, LayerCaches, NormalCache};

pub(crate) use crate::kv_cache::RECURRENT_GRAPH_PAD_SLOTS;
const AUTO_RECURRENT_KV_FLOOR_FRACTION: f64 = 0.05;
const BYTES_PER_MIB: usize = 1024 * 1024;
const NOT_A_RECOGNISER: &str = "this model does not transcribe speech";

#[derive(Clone, Copy)]
struct RecurrentCheckpointBudget {
    requested_lanes: usize,
    capacity: usize,
    snapshot_bytes: usize,
    current_capacity: usize,
    current_lanes: usize,
    memory_total: usize,
    memory_available: usize,
    allocation_available: usize,
    future_reserved_bytes: usize,
    kv_floor_bytes: usize,
    memory_utilization: Option<f32>,
}

fn effective_recurrent_checkpoint_lanes(requested: usize, supported: bool) -> usize {
    if supported { requested } else { 1 }
}

// Steady bytes for the recurrent layout: free (or utilization) memory plus the current layout, less reservations and KV.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn steady_recurrent_layout_budget(
    budget: &RecurrentCheckpointBudget,
    current_layout_bytes: usize,
) -> usize {
    match budget.memory_utilization {
        Some(fraction) => {
            let target_used = (budget.memory_total as f64 * f64::from(fraction)) as usize;
            let current_used_without_layout = budget
                .memory_total
                .saturating_sub(budget.memory_available)
                .saturating_sub(current_layout_bytes);
            target_used
                .saturating_sub(current_used_without_layout)
                .saturating_sub(budget.future_reserved_bytes)
                .saturating_sub(budget.kv_floor_bytes)
        }
        None => budget
            .allocation_available
            .saturating_add(current_layout_bytes)
            .saturating_sub(budget.future_reserved_bytes)
            .saturating_sub(budget.kv_floor_bytes),
    }
}

// Per slot: the recurrent layout at `layout_lanes` lanes, and the deferred storage reserved after it.
#[derive(Clone, Copy)]
struct RecurrentSlotBytes {
    layout_lanes: usize,
    deferred: usize,
}

/// Recurrent slots that fit, at least one serving slot plus the graph pad.
fn automatic_recurrent_capacity_budget(
    budget: RecurrentCheckpointBudget,
    slot: RecurrentSlotBytes,
) -> Result<usize> {
    let overflow = || anyhow::anyhow!("recurrent slot size overflow");
    let current_layout_bytes = budget
        .snapshot_bytes
        .checked_mul(budget.current_capacity)
        .and_then(|bytes| bytes.checked_mul(budget.current_lanes))
        .ok_or_else(overflow)?;
    let layout_bytes = budget
        .snapshot_bytes
        .checked_mul(slot.layout_lanes)
        .ok_or_else(overflow)?;
    let slot_bytes = layout_bytes
        .checked_add(slot.deferred)
        .ok_or_else(overflow)?;
    if layout_bytes == 0 {
        anyhow::bail!("recurrent slot size must be nonzero");
    }
    let steady_slots = steady_recurrent_layout_budget(&budget, current_layout_bytes) / slot_bytes;
    // the new layout is allocated beside the current one, which is freed before the deferred storage is allocated
    let layout_peak_slots = budget.allocation_available / layout_bytes;
    let deferred_peak_slots = budget
        .allocation_available
        .saturating_add(current_layout_bytes)
        / slot_bytes;
    let fitted = steady_slots.min(layout_peak_slots).min(deferred_peak_slots);
    // slot_bytes misses allocator rounding and the small per-pool tensors, so a binding budget keeps one slot spare
    let fitted = if fitted < budget.capacity {
        fitted.saturating_sub(1)
    } else {
        budget.capacity
    };
    Ok(fitted.max(RECURRENT_GRAPH_PAD_SLOTS + 1))
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn automatic_recurrent_checkpoint_lane_budget(budget: RecurrentCheckpointBudget) -> Result<usize> {
    let current_layout_bytes = budget
        .snapshot_bytes
        .checked_mul(budget.current_capacity)
        .and_then(|bytes| bytes.checked_mul(budget.current_lanes))
        .ok_or_else(|| anyhow::anyhow!("current recurrent layout size overflow"))?;
    let capacity = budget.capacity.max(budget.current_capacity);
    let bytes_per_lane = budget
        .snapshot_bytes
        .checked_mul(capacity)
        .ok_or_else(|| anyhow::anyhow!("recurrent checkpoint lane size overflow"))?;
    if bytes_per_lane == 0 {
        anyhow::bail!("recurrent checkpoint lane size must be nonzero");
    }
    let steady_lanes =
        steady_recurrent_layout_budget(&budget, current_layout_bytes) / bytes_per_lane;
    let allocation_lanes = budget.allocation_available / bytes_per_lane;
    let checkpoint_lanes = budget
        .requested_lanes
        .min(steady_lanes)
        .min(allocation_lanes);
    Ok(if checkpoint_lanes >= 2 {
        checkpoint_lanes
    } else {
        1
    })
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn recurrent_kv_floor_bytes(
    memory_config: MemoryGpuConfig,
    memory_total: usize,
    kv_bytes_per_token: usize,
) -> Result<usize> {
    let bytes = match memory_config {
        MemoryGpuConfig::MbAmount(mb) => mb
            .checked_mul(BYTES_PER_MIB)
            .ok_or_else(|| anyhow::anyhow!("PagedAttention memory size overflow"))?,
        MemoryGpuConfig::BestEffortMbAmount { target_mb, min_mb } => {
            let mb = min_mb.unwrap_or_else(|| {
                ((memory_total as f64 * AUTO_RECURRENT_KV_FLOOR_FRACTION) as usize / BYTES_PER_MIB)
                    .min(target_mb)
            });
            mb.checked_mul(BYTES_PER_MIB)
                .ok_or_else(|| anyhow::anyhow!("PagedAttention memory size overflow"))?
        }
        MemoryGpuConfig::Utilization(fraction) => {
            let floor_fraction = f64::from(fraction).min(AUTO_RECURRENT_KV_FLOOR_FRACTION);
            (memory_total as f64 * floor_fraction) as usize
        }
        MemoryGpuConfig::ContextSize(tokens) => {
            let bytes = tokens
                .checked_mul(kv_bytes_per_token)
                .ok_or_else(|| anyhow::anyhow!("PagedAttention context memory size overflow"))?;
            bytes
                .div_ceil(BYTES_PER_MIB)
                .checked_mul(BYTES_PER_MIB)
                .ok_or_else(|| anyhow::anyhow!("PagedAttention context memory size overflow"))?
        }
    };
    Ok(bytes)
}

fn paged_kv_bytes_per_token(
    paged_attn_config: PagedAttentionConfig,
    dtype: DType,
    device: &Device,
    model_config: &dyn ModelConfigLike,
) -> Result<usize> {
    let plan = inference_nn::paged_attention::cache_plan(
        paged_attn_config.cache_type,
        &paged_attn_config.cache_layers,
        model_config,
    );
    let (numerator, denominator) = inference_nn::paged_attention::kv_bytes_per_token(
        &plan,
        dtype,
        device,
        model_config,
        paged_attn_config.kv_on_host,
    );
    Ok(numerator.div_ceil(denominator))
}

struct RecurrentBudgetContext<'a> {
    cache: &'a EitherCache,
    paged_attn_config: PagedAttentionConfig,
    primary_device: &'a Device,
    kv_bytes_per_token: usize,
    model_dtype: DType,
    deferred_spec: Option<GdnDeferredStateSpec>,
}

// A batched prompt step's activations: each served sequence brings a chunk, up to the scheduler's batched tokens.
#[derive(Clone, Copy, Default)]
struct PromptStepBytes {
    per_token: usize,
    chunk_tokens: usize,
}

impl PromptStepBytes {
    fn bytes(&self, serving_capacity: usize) -> usize {
        let tokens = serving_capacity
            .saturating_mul(self.chunk_tokens)
            .min(crate::scheduler::DEFAULT_MAX_NUM_BATCHED_TOKENS);
        self.per_token.saturating_mul(tokens)
    }
}

// One device's budget, its deferred bytes per slot, whether the slot count may be capped there, and whether it is the
// primary device (which holds a drafter's windows and the step activations).
struct DeviceRecurrentBudget {
    budget: RecurrentCheckpointBudget,
    deferred_slot_bytes: usize,
    capped: bool,
    primary: bool,
}

impl DeviceRecurrentBudget {
    // The budget with what the slots being fitted bring held back on the primary device.
    fn beside(&self, held_back: usize) -> RecurrentCheckpointBudget {
        let mut budget = self.budget;
        if self.primary {
            budget.future_reserved_bytes = budget.future_reserved_bytes.saturating_add(held_back);
        }
        budget
    }
}

// One budget per device that holds recurrent state, for a layout of `capacity` slots.
fn recurrent_budgets(
    context: &RecurrentBudgetContext<'_>,
    capacity: usize,
) -> Result<Vec<DeviceRecurrentBudget>> {
    let RecurrentBudgetContext {
        cache,
        paged_attn_config,
        primary_device,
        kv_bytes_per_token,
        model_dtype,
        deferred_spec,
    } = *context;
    let hybrid = cache.hybrid();
    let snapshot_bytes_by_device = hybrid.recurrent_snapshot_bytes_by_device()?;
    let deferred_bytes_by_device = deferred_spec
        .map(|spec| hybrid.gdn_deferred_state_slot_bytes_by_device(spec))
        .transpose()?
        .unwrap_or_default();
    let recurrent_devices = hybrid.recurrent_devices();
    let current_capacity = hybrid.recurrent_capacity();
    let current_lanes = hybrid.checkpoint_lanes();
    drop(hybrid);
    let reservations = paged_attn_config
        .memory_reservations()
        .map_err(inference_tensor::Error::msg)?;
    let mut budgets = Vec::with_capacity(recurrent_devices.len());
    for device in recurrent_devices {
        #[cfg(feature = "cuda")]
        if device.is_cuda() {
            crate::utils::memory_usage::MemoryUsage.trim_cuda_memory_pool(&device, 0)?;
        }
        let memory = crate::utils::memory_usage::MemoryUsage.query_for_load(&device)?;
        let snapshot_bytes = snapshot_bytes_by_device
            .get(&device.location())
            .copied()
            .ok_or_else(|| {
                inference_tensor::Error::msg(
                    "recurrent device is missing from the snapshot memory inventory",
                )
            })?;
        let primary = device.same_device(primary_device);
        let reserved_bytes = if primary {
            reservations.primary_device_bytes
        } else {
            reservations.secondary_device_bytes
        };
        // the KV planner holds back the CUDA GGUF affine repack budget too
        let future_reserved_bytes = if device.is_cuda() {
            reserved_bytes + inference_quant::gguf_affine_budget_bytes(&device, model_dtype)
        } else {
            reserved_bytes
        };
        let kv_floor_bytes = recurrent_kv_floor_bytes(
            paged_attn_config.mem_gpu,
            memory.total(),
            kv_bytes_per_token,
        )?;
        let deferred_slot_bytes = deferred_bytes_by_device
            .get(&device.location())
            .copied()
            .unwrap_or_default();
        let capped = device.is_cuda();
        let budget = RecurrentCheckpointBudget {
            requested_lanes: paged_attn_config.recurrent_checkpoint_lanes,
            capacity,
            snapshot_bytes,
            current_capacity,
            current_lanes,
            memory_total: memory.total(),
            memory_available: memory.available(),
            allocation_available: crate::paged_attention::device_memory_cap(
                memory.available(),
                &device,
            ),
            future_reserved_bytes,
            kv_floor_bytes,
            memory_utilization: match paged_attn_config.mem_gpu {
                MemoryGpuConfig::Utilization(fraction) => Some(fraction),
                _ => None,
            },
        };
        budgets.push(DeviceRecurrentBudget {
            budget,
            deferred_slot_bytes,
            capped,
            primary,
        });
    }
    Ok(budgets)
}

/// A model whose recurrent state pools are reserved before any KV blocks are sized.
pub(crate) struct RecurrentReservation<'a> {
    pub target: &'a dyn inference_nn::speculative::SpeculativeTargetMixin,
    pub cache: &'a EitherCache,
    pub paged_attn_config: Option<PagedAttentionConfig>,
    pub dtype: DType,
    pub model_config: &'a dyn ModelConfigLike,
    pub device: &'a Device,
    pub prompt_activation_bytes_per_token: Option<usize>,
    pub prompt_chunk_tokens: Option<usize>,
}

impl RecurrentReservation<'_> {
    pub fn reserve(self, mapper: &dyn DeviceMapper) -> Result<()> {
        let checkpoints = self.target.supports_recurrent_speculative_checkpoints();
        let transitions = self.target.supports_recurrent_speculative_transitions();
        let mut grew = self
            .paged_attn_config
            .map(|config| {
                let kv_bytes_per_token =
                    paged_kv_bytes_per_token(config, self.dtype, self.device, self.model_config)?;
                reserve_recurrent_serving_capacity(
                    self.cache,
                    config,
                    RecurrentReservationInputs {
                        checkpoints,
                        transitions,
                        deferred_spec: self.target.recurrent_decode_deferred_state_spec()?,
                        model_dtype: self.dtype,
                        prompt_step: PromptStepBytes {
                            per_token: self.prompt_activation_bytes_per_token.unwrap_or_default(),
                            chunk_tokens: self
                                .prompt_chunk_tokens
                                .unwrap_or(crate::scheduler::DEFAULT_MAX_PREFILL_CHUNK_TOKENS),
                        },
                    },
                    self.device,
                    kv_bytes_per_token,
                )
            })
            .transpose()?
            .unwrap_or(false);
        if transitions && uses_recurrent_transition_log(self.cache) {
            grew = self
                .target
                .reserve_recurrent_speculative_transition_storage()?
                || grew;
        }
        grew = self.target.reserve_recurrent_decode_deferred_storage()? || grew;
        #[cfg(feature = "cuda")]
        if grew {
            synchronize_cuda_contexts(self.device, mapper)?;
        }
        #[cfg(not(feature = "cuda"))]
        let _ = (grew, mapper);
        Ok(())
    }
}

/// The number of layers a model's cache holds.
pub(crate) fn cache_layer_count(cache: &EitherCache) -> usize {
    match cache {
        EitherCache::Full(full) => full.lock().len(),
        EitherCache::Normal(normal) => normal.lock().unwrap().0.len(),
        EitherCache::Hybrid(hybrid) => hybrid.lock().unwrap().num_layers(),
    }
}

// The model's recurrent support, the deferred storage reserved after the pool, and the dtype the KV planner budgets.
struct RecurrentReservationInputs {
    checkpoints: bool,
    transitions: bool,
    deferred_spec: Option<GdnDeferredStateSpec>,
    model_dtype: DType,
    prompt_step: PromptStepBytes,
}

// The most sequence slots (with the graph pad) up to `requested` that fit, at least one sequence and the pad.
fn largest_fitting_capacity(
    requested: usize,
    mut fits: impl FnMut(usize) -> Result<bool>,
) -> Result<usize> {
    let mut capacity = requested;
    while capacity > RECURRENT_GRAPH_PAD_SLOTS + 1 && !fits(capacity)? {
        capacity -= 1;
    }
    Ok(capacity)
}

fn reserve_recurrent_serving_capacity(
    cache: &EitherCache,
    paged_attn_config: PagedAttentionConfig,
    support: RecurrentReservationInputs,
    primary_device: &Device,
    kv_bytes_per_token: usize,
) -> Result<bool> {
    let RecurrentReservationInputs {
        checkpoints: recurrent_checkpoints_supported,
        transitions: recurrent_transitions_supported,
        deferred_spec,
        model_dtype,
        prompt_step,
    } = support;
    if !cache.is_hybrid() {
        return Ok(false);
    }
    let requested_lanes = effective_recurrent_checkpoint_lanes(
        paged_attn_config.recurrent_checkpoint_lanes,
        recurrent_checkpoints_supported || recurrent_transitions_supported,
    );
    let transition_log = recurrent_transitions_supported
        && requested_lanes > 1
        && requested_lanes <= crate::cuda::gdn::GDN_SPEC_FUSED_MAX_TOKENS;
    let Some(serving_capacity) = paged_attn_config.serving_capacity else {
        return Ok(if transition_log {
            cache.hybrid().configure_transition_lanes(requested_lanes)?
        } else {
            cache.hybrid().configure_checkpoint_lanes(requested_lanes)?
        });
    };
    let requested_capacity = serving_capacity
        .checked_add(RECURRENT_GRAPH_PAD_SLOTS)
        .ok_or_else(|| inference_tensor::Error::msg("recurrent serving capacity overflow"))?;
    let context = RecurrentBudgetContext {
        cache,
        paged_attn_config,
        primary_device,
        kv_bytes_per_token,
        model_dtype,
        deferred_spec,
    };
    let budget = |capacity| recurrent_budgets(&context, capacity);
    let auto_lanes =
        !transition_log && paged_attn_config.recurrent_checkpoint_lanes_auto && requested_lanes > 1;
    // sequences fit first at one lane, then automatic checkpoint depth takes what is left; fixed depth fits at once
    let layout_lanes = if transition_log || auto_lanes {
        1
    } else {
        requested_lanes
    };
    // prefix snapshots never take a sequence's slot: a set count comes on top of the sequences; without one the initial
    // pool's spare slots serve them
    let pool_of = |capacity: usize| match paged_attn_config.recurrent_snapshot_slots {
        Some(slots) => crate::kv_cache::recurrent_pool_capacity(
            capacity - RECURRENT_GRAPH_PAD_SLOTS,
            Some(slots),
        ),
        None => capacity,
    };
    // the whole pool, the drafter's windows and a batched prompt step fit beside the KV floor, so sequences give way
    // before any of them overruns the requested context or a step runs out of memory
    let held_back_of = |capacity: usize| {
        let serving = capacity - RECURRENT_GRAPH_PAD_SLOTS;
        paged_attn_config
            .drafter_window_extra_bytes(serving, pool_of(capacity))
            .saturating_add(prompt_step.bytes(serving))
    };
    let devices = budget(pool_of(requested_capacity))?;
    let fits = |capacity: usize| -> Result<bool> {
        for device in devices.iter().filter(|device| device.capped) {
            let slot = RecurrentSlotBytes {
                layout_lanes,
                deferred: device.deferred_slot_bytes,
            };
            let fitted_pool =
                automatic_recurrent_capacity_budget(device.beside(held_back_of(capacity)), slot)?;
            if pool_of(capacity) > fitted_pool {
                return Ok(false);
            }
        }
        Ok(true)
    };
    let capacity = largest_fitting_capacity(requested_capacity, fits)?;
    if capacity < requested_capacity {
        tracing::warn!(
            max_num_seqs = serving_capacity,
            fitted_seqs = capacity - RECURRENT_GRAPH_PAD_SLOTS,
            "Recurrent state for every sequence slot does not fit beside the weights and KV floor; serving fewer \
             sequences at once"
        );
    }
    cache
        .hybrid()
        .set_fitted_serving_capacity(capacity - RECURRENT_GRAPH_PAD_SLOTS);
    let pool_capacity = pool_of(capacity);
    if paged_attn_config.recurrent_snapshot_slots.is_some() {
        cache.hybrid().set_recurrent_capacity_floor(pool_capacity);
    }
    let checkpoint_lanes = if auto_lanes {
        let mut lanes = paged_attn_config.recurrent_checkpoint_lanes;
        for device in budget(pool_capacity)? {
            lanes = lanes.min(automatic_recurrent_checkpoint_lane_budget(
                device.beside(held_back_of(capacity)),
            )?);
        }
        lanes
    } else {
        requested_lanes
    };
    if checkpoint_lanes != paged_attn_config.recurrent_checkpoint_lanes {
        tracing::info!(
            requested_lanes = paged_attn_config.recurrent_checkpoint_lanes,
            checkpoint_lanes,
            serving_capacity = capacity - RECURRENT_GRAPH_PAD_SLOTS,
            "Adjusted recurrent speculative checkpoint depth for the serving memory budget"
        );
    }
    Ok(if transition_log {
        cache
            .hybrid()
            .reserve_recurrent_transition_layout(pool_capacity, checkpoint_lanes)?
    } else {
        cache
            .hybrid()
            .reserve_recurrent_layout(pool_capacity, checkpoint_lanes)?
    })
}

/// Drafter window bytes past the base reservation for the sequences and recurrent slots the load fitted.
pub(crate) fn fitted_drafter_window_extra_bytes(
    cache: &EitherCache,
    paged_attn_config: PagedAttentionConfig,
) -> usize {
    if !cache.is_hybrid() {
        return paged_attn_config.requested_drafter_window_extra_bytes();
    }
    let hybrid = cache.hybrid();
    let recurrent = hybrid.recurrent_capacity();
    let serving = hybrid
        .fitted_serving_capacity()
        .unwrap_or_else(|| recurrent.saturating_sub(RECURRENT_GRAPH_PAD_SLOTS));
    paged_attn_config.drafter_window_extra_bytes(serving, recurrent)
}

fn uses_recurrent_transition_log(cache: &EitherCache) -> bool {
    cache.is_hybrid() && cache.hybrid().uses_recurrent_transition_log()
}

pub struct GeneralMetadata {
    pub max_seq_len: usize,
    /// The rate a speech model (recogniser, VAD, diarizer, language identifier) takes its audio at, so a request's
    /// audio can be decoded straight to it.
    pub speech_sample_rate: Option<u32>,
    /// The prompt chunk the load reserved activations for, the scheduler's unless one is configured.
    pub prompt_chunk_tokens: Option<usize>,
    /// Only None if it doesn't make sense for the model
    pub llg_factory: Option<Arc<llguidance::ParserFactory>>,
    pub no_kv_cache: bool,
    pub no_prefix_cache: bool,
    pub num_hidden_layers: usize,
    pub eos_tok: Vec<u32>,
    pub kind: ModelKind,
    pub activation_dtype: DType,
    pub sliding_window: Option<usize>,
    /// The model's windows spare each sequence's prompt (`MultimodalModel::window_keeps_prompt`).
    pub window_keeps_prompt: bool,
    // PagedAttention stuff
    pub cache_config: Option<CacheConfig>,
    pub cache_engine: Option<CacheEngine>,
    pub model_metadata: Option<Arc<dyn ModelConfigLike + Send + Sync>>,
    pub modalities: Modalities,
    // a load that only wrote a file (UQFF kept on the host, an EXL3 conversion streamed) skips the warm-up run
    pub loaded_only_to_write: bool,
    /// How the model answers decision questions by label logits, from its GGUF.
    pub label_decision: Option<Arc<crate::decision::LabelDecision>>,
    /// The length of the vector a late-interaction model gives each token.
    pub token_vector_width: Option<usize>,
    /// How an audio-in decoder serves transcription requests.
    pub audio_transcriber: Option<inference_nn::loaders::AudioTranscriber>,
    /// What a prompt token's activations take beyond the attention workspace, for a model whose loader reports it.
    pub prompt_activation_bytes_per_token: Option<usize>,
    /// Whether the model's large CPU f32 matmuls may take bf16 inputs (`inference_tensor::cpu::with_bf16_matmuls`):
    /// set by a loader for a model measured to hold its outputs under them, f32 otherwise.
    pub bf16_matmuls: bool,
    /// Whether the model's quantized matmuls take residual activation blocks (`inference_tensor::residual`).
    pub residual_activations: bool,
    /// Special tokens are part of the reply's text (`MultimodalModelLoader::output_special_tokens`).
    pub output_special_tokens: bool,
}

impl GeneralMetadata {
    pub fn tok_env(&self) -> Option<TokEnv> {
        self.llg_factory.as_ref().map(|f| f.tok_env().clone())
    }
}

#[derive(Clone, Copy)]
pub enum CacheInstruction {
    In,
    Out,
    /// load_preallocated_cache means to load the preallocated cache, if applicable.
    Reset {
        load_preallocated_cache: bool,
    },
    Nothing,
}

pub trait PreProcessingMixin: MetadataMixin {
    fn get_processor(&self) -> Arc<dyn Processor> {
        Arc::new(BasicProcessor)
    }
    /// Only None if it doesnt make sense for the model
    fn get_chat_template(&self) -> Option<Arc<ChatTemplate>>;
    fn get_input_processor_config(&self) -> Option<Arc<dyn Any>>;
}

pub trait IsqPipelineMixin {
    fn re_isq_model(&mut self, dtype: IsqType) -> Result<()>;

    /// Start collecting activation statistics from live traffic on every ISQ-tracked layer.
    fn begin_calibration(&mut self) -> Result<()> {
        anyhow::bail!("This pipeline does not support online calibration.")
    }

    fn calibration_status(&self) -> Result<isq_flow::CalibrationStatus> {
        anyhow::bail!("This pipeline does not support online calibration.")
    }

    /// Requantize with the collected statistics and swap the layers into the live model.
    fn apply_calibration(
        &mut self,
        _save_cimatrix: Option<std::path::PathBuf>,
    ) -> Result<isq_flow::CalibrationStatus> {
        anyhow::bail!("This pipeline does not support online calibration.")
    }
}

pub trait CacheManagerMixin {
    /// Clone the cache FROM the sequences' cache TO the model cache. Only called for completion seqs.
    /// It is not a guarantee that this will be called for each completion step.
    fn clone_in_cache(&self, seqs: &mut [&mut Sequence]) -> inference_tensor::Result<()>;
    /// Clone the cache FROM the model cache TO the sequences. Called for prompt and completion seqs.
    /// It is not a guarantee that this will be called for each step.
    fn clone_out_cache(&self, seqs: &mut [&mut Sequence]);
    /// Set the model cache to all None. Only called for prompt seqs.
    /// It is not a guarantee that this will be called for each prompt step.
    fn set_none_cache(
        &self,
        seqs: &mut [&mut Sequence],
        modify_draft_cache: bool,
        load_preallocated_cache: bool,
    ) -> inference_tensor::Result<()>;
    fn cache(&self) -> &EitherCache;
}

pub trait MetadataMixin {
    fn device(&self) -> Device;
    /// Only None if it doesnt make sense for the model
    fn tokenizer(&self) -> Option<Arc<Tokenizer>>;
    fn name(&self) -> String;
    /// Drops model state kept per sequence, such as cached audio embeddings, once the sequence is done.
    fn release_sequence_state(&self, _sequence_id: usize) {}
    /// Destroy decode graphs at teardown, while the engine thread's cuTile modules are still loaded.
    fn cleanup_cuda_graphs(&self) {}
    /// Evict least-recently-used decode graphs without disturbing recurrent state.
    fn reclaim_cuda_graph_memory(&self, _max_entries: usize) -> usize {
        0
    }
    /// Capture the decode graphs for the common batch sizes up front, so live requests never pay for
    /// an eager step plus a capture when the batch composition changes.
    fn precapture_cuda_decode_graphs(&self, _ctx: &DecodeGraphPrecaptureCtx) {}
    fn get_metadata(&self) -> Arc<GeneralMetadata>;
    fn generation_defaults(&self) -> Option<crate::ModelGenerationDefaults> {
        None
    }
    /// See [`crate::model::BlockDiffusionMixin::denoiser_sampling`].
    fn denoiser_sampling(&self) -> Option<crate::model::DenoiserSampling> {
        None
    }
    fn device_mapper(&self) -> Option<&dyn DeviceMapper>;
    fn execution_devices(&self) -> Vec<Device> {
        let primary = self.device();
        let mut devices = self
            .device_mapper()
            .map(DeviceMapper::get_unique_devices)
            .unwrap_or_default();
        if !devices.iter().any(|device| device.same_device(&primary)) {
            devices.push(primary);
        }
        devices
    }
}

/// Implemented by the base model of an AnyMoe.
pub trait AnyMoePipelineMixin {
    /// Get vars for each gating layer
    fn amoe_layer_vars(&self) -> Vec<Vec<Var>> {
        unreachable!()
    }
    fn amoe_finish_training(
        &mut self,
        _gate_model_id: Option<String>,
    ) -> inference_tensor::Result<()> {
        unreachable!()
    }
    fn amoe_base_model_trainable_params(&self) -> usize {
        unreachable!()
    }
    fn amoe_supported(&self) -> bool {
        false
    }
    /// Per-layer cached outputs.
    fn amoe_take_cached_gating_outputs(&mut self) -> Vec<Tensor> {
        unreachable!()
    }
    /// Inject the MoE layers
    #[allow(clippy::too_many_arguments)]
    fn amoe_create_layers(
        &mut self,
        _model_ids: Vec<String>,
        _token: &TokenSource,
        _revision: Option<String>,
        _match_regex: &str,
        _config: AnyMoeConfig,
        _dtype: DType,
        _dev: &Device,
        (_prefix, _mlp): (String, String),
        _layers: Vec<usize>,
        _expert_type: AnyMoeExpertType,
        _silent: bool,
        _gate_model_id: Option<String>,
    ) -> inference_tensor::Result<()> {
        unreachable!()
    }
    /// Pre-train the gating layers
    #[allow(clippy::too_many_arguments)]
    fn amoe_pre_train(
        &self,
        _inputs: AnyMoeTrainingInputs,
        (_prefix, _mlp): (String, String),
        _model_ids: Vec<String>,
        _token: TokenSource,
        _revision: Option<String>,
        _layers: Vec<usize>,
        _silent: bool,
    ) -> Result<Option<AnyMoeTrainingResult>, inference_tensor::Error> {
        unreachable!()
    }
}

/// Category of the model. This can also be used to extract model-category specific tools,
/// such as the multimodal model prompt prefixer.
#[derive(Clone)]
pub enum ModelCategory {
    Text,
    Multimodal {
        prefixer: Arc<dyn MultimodalPromptPrefixer>,
        video_sampling: crate::VideoFrameSampling,
    },
    Diffusion,
    Transcription,
    VoiceActivity,
    Diarization,
    LanguageId,
    Speech,
    Music,
    Embedding,
}

impl std::fmt::Debug for ModelCategory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelCategory::Text => write!(f, "ModelCategory::Text"),
            ModelCategory::Multimodal { .. } => {
                write!(f, "ModelCategory::Multimodal {{ prefixer: .. }}")
            }
            ModelCategory::Diffusion => write!(f, "ModelCategory::Diffusion"),
            ModelCategory::Transcription => write!(f, "ModelCategory::Transcription"),
            ModelCategory::VoiceActivity => write!(f, "ModelCategory::VoiceActivity"),
            ModelCategory::Diarization => write!(f, "ModelCategory::Diarization"),
            ModelCategory::LanguageId => write!(f, "ModelCategory::LanguageId"),
            ModelCategory::Speech => write!(f, "ModelCategory::Speech"),
            ModelCategory::Music => write!(f, "ModelCategory::Music"),
            ModelCategory::Embedding => write!(f, "ModelCategory::Embedding"),
        }
    }
}

impl PartialEq for ModelCategory {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Text, Self::Text) => true,
            (Self::Multimodal { .. }, Self::Multimodal { .. }) => true,
            (Self::Transcription, Self::Transcription) => true,
            (Self::VoiceActivity, Self::VoiceActivity) => true,
            (Self::Diarization, Self::Diarization) => true,
            (Self::LanguageId, Self::LanguageId) => true,
            (Self::Speech, Self::Speech) => true,
            (Self::Music, Self::Music) => true,
            (Self::Diffusion, Self::Diffusion) => true,
            (Self::Embedding, Self::Embedding) => true,
            (
                Self::Text
                | Self::Multimodal { .. }
                | Self::Diffusion
                | Self::Transcription
                | Self::VoiceActivity
                | Self::Diarization
                | Self::LanguageId
                | Self::Speech
                | Self::Music
                | Self::Embedding,
                _,
            ) => false,
        }
    }
}

/// Paged-attention facts the engine knows once the KV cache exists, needed to fabricate a decode step.
#[derive(Clone, Debug)]
pub struct DecodeGraphPrecaptureCtx {
    pub block_size: usize,
    pub max_batch_size: usize,
    pub max_paged_context_len: usize,
    pub attention_backend: AttentionBackendKind,
    pub sliding_window: Option<usize>,
    pub window_keeps_prompt: bool,
    pub num_kv_heads: usize,
    /// The windowed layers keep their blocks in a pool of their own (`KVCacheManager::has_sliding`).
    pub has_sliding_pool: bool,
}

#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
pub enum CacheBackendMetadata {
    DefaultInstructions {
        pre_op: CacheInstruction,
        post_op: CacheInstruction,
    },
    PagedAttention {
        metadata: PagedAttentionMeta,
    },
}

/// A transcription sequence's result: a whole recording's transcript, or one step of a streamed session.
#[derive(Clone, Debug)]
pub enum TranscriptionOutcome {
    Whole(inference_models_speech::Transcription),
    Stream(crate::TranscriptionStreamUpdate),
}

#[derive(Clone, Debug)]
pub enum ForwardInputsResult {
    RawLogits {
        logits: Tensor,
    },
    Embeddings {
        embeddings: Tensor,
    },
    CausalGeneration {
        logits: Tensor,
    },
    Image {
        images: Vec<DynamicImage>,
    },
    Speech {
        outputs: Vec<inference_models_speech::SpeechGenerationOutput>,
    },
    BlockGeneration {
        token_blocks: Vec<Vec<u32>>,
        denoise_time: std::time::Duration,
    },
    /// One result per sequence: audio a model refuses fails only its own request.
    Transcription {
        transcripts: Vec<Result<TranscriptionOutcome, String>>,
    },
    /// One result per sequence, as for transcripts.
    VoiceActivity {
        results: Vec<Result<inference_models_speech::silero::VoiceActivity, String>>,
    },
    /// One result per sequence, as for transcripts.
    Diarization {
        results: Vec<Result<inference_models_speech::diarization::Diarization, String>>,
    },
    /// One result per sequence, as for transcripts.
    LanguageId {
        results: Vec<Result<inference_models_speech::voxlingua::LanguageIdentification, String>>,
    },
    /// One result per sequence, as for transcripts.
    Music {
        results: Vec<Result<inference_models_speech::GeneratedMusic, String>>,
    },
}

impl ForwardInputsResult {
    fn index_bs(&self, bs_idx: usize) -> inference_tensor::Result<Self> {
        match self {
            Self::CausalGeneration { logits } => Ok(Self::CausalGeneration {
                logits: logits.i(bs_idx)?,
            }),
            Self::Embeddings { embeddings } => Ok(Self::Embeddings {
                embeddings: embeddings.i(bs_idx)?,
            }),
            Self::RawLogits { logits } => Ok(Self::RawLogits {
                logits: logits.i(bs_idx)?,
            }),
            Self::Image { images } => Ok(Self::Image {
                images: vec![images[bs_idx].clone()],
            }),
            Self::Speech { outputs } => Ok(Self::Speech {
                outputs: vec![outputs[bs_idx].clone()],
            }),
            Self::BlockGeneration {
                token_blocks,
                denoise_time,
            } => Ok(Self::BlockGeneration {
                token_blocks: vec![token_blocks[bs_idx].clone()],
                denoise_time: *denoise_time,
            }),
            Self::Transcription { transcripts } => Ok(Self::Transcription {
                transcripts: vec![transcripts[bs_idx].clone()],
            }),
            Self::VoiceActivity { results } => Ok(Self::VoiceActivity {
                results: vec![results[bs_idx].clone()],
            }),
            Self::Diarization { results } => Ok(Self::Diarization {
                results: vec![results[bs_idx].clone()],
            }),
            Self::LanguageId { results } => Ok(Self::LanguageId {
                results: vec![results[bs_idx].clone()],
            }),
            Self::Music { results } => Ok(Self::Music {
                results: vec![results[bs_idx].clone()],
            }),
        }
    }

    fn to_device(&self, device: &Device) -> inference_tensor::Result<Self> {
        match self {
            Self::CausalGeneration { logits } => Ok(Self::CausalGeneration {
                logits: logits.to_device(device)?,
            }),
            Self::RawLogits { logits } => Ok(Self::RawLogits {
                logits: logits.to_device(device)?,
            }),
            Self::Embeddings { embeddings } => Ok(Self::Embeddings {
                embeddings: embeddings.to_device(device)?,
            }),
            Self::Image { .. } => Ok(self.clone()),
            Self::Speech { .. } => Ok(self.clone()),
            Self::BlockGeneration { .. }
            | Self::Transcription { .. }
            | Self::VoiceActivity { .. }
            | Self::Diarization { .. }
            | Self::LanguageId { .. }
            | Self::Music { .. } => Ok(self.clone()),
        }
    }

    fn into_cpu_for_batch(
        self,
        batch_size: usize,
        preserve_causal_generation: bool,
    ) -> inference_tensor::Result<Self> {
        if batch_size <= 1
            || preserve_causal_generation && matches!(&self, Self::CausalGeneration { .. })
        {
            return Ok(self);
        }
        self.to_device(&Device::Cpu)
    }
}

#[doc(hidden)]
pub struct ForwardStepResult {
    pub output: ForwardInputsResult,
    #[cfg(device_decode)]
    pub(crate) device_decode: Option<execution::DecodeLaunch>,
}

impl ForwardStepResult {
    pub fn eager(output: ForwardInputsResult) -> Self {
        Self {
            output,
            #[cfg(device_decode)]
            device_decode: None,
        }
    }

    #[cfg(device_decode)]
    pub(crate) fn device_decode(
        output: ForwardInputsResult,
        launch: Option<execution::DecodeLaunch>,
    ) -> Self {
        Self {
            output,
            device_decode: launch,
        }
    }
}

/// One sequence's slice of a prompt chunk the target just processed, for proposers that keep their
/// own KV cache; `tokens` is the full prompt so the shifted next token is available past `range`.
pub struct SpeculativePromptRow {
    pub seq_idx: usize,
    pub range: (usize, usize),
    pub tokens: Vec<u32>,
}

pub struct SpeculativePromptChunk {
    /// In forward-batch order (row `i` of the batch is `rows[i].seq_idx`)
    pub rows: Vec<SpeculativePromptRow>,
    pub is_final_prompt_chunk: bool,
}

fn should_sample_step(
    is_prompt: bool,
    scheduler_visible_prompt_step: bool,
    is_final_prompt_chunk: bool,
) -> bool {
    !is_prompt || !scheduler_visible_prompt_step || is_final_prompt_chunk
}

fn should_try_speculative_sampling(
    is_prompt: bool,
    scheduler_visible_prompt_step: bool,
    is_final_prompt_chunk: bool,
    return_raw_logits: bool,
    supports_prompt_bootstrap: bool,
) -> bool {
    !return_raw_logits
        && (!is_prompt || supports_prompt_bootstrap)
        && should_sample_step(
            is_prompt,
            scheduler_visible_prompt_step,
            is_final_prompt_chunk,
        )
}

fn prompt_chunk_is_final(
    scheduler_visible_prompt_step: bool,
    scheduler_visible_prompt_is_final: bool,
    planned_final_prompt_chunk: bool,
) -> bool {
    if scheduler_visible_prompt_step {
        scheduler_visible_prompt_is_final
    } else {
        planned_final_prompt_chunk
    }
}

fn next_pipeline_prompt_chunk_group(
    plan_indices: &[usize],
    chunk_plans: &[Vec<PromptChunkPlan>],
    requires_uniform_prompt_batch: bool,
    supports_packed_prefill: bool,
    hybrid_recurrent: bool,
) -> Option<(Vec<usize>, MultimodalAttentionPolicy, bool)> {
    let planned_final_prompt_chunk = plan_indices
        .iter()
        .zip(chunk_plans)
        .find_map(|(&plan_idx, plan)| plan.get(plan_idx).map(|_| plan_idx + 1 == plan.len()))?;
    let require_uniform_query_len = requires_uniform_prompt_batch
        || !supports_packed_prefill
        || (hybrid_recurrent && !planned_final_prompt_chunk);
    next_prompt_chunk_group(plan_indices, chunk_plans, require_uniform_query_len)
}

pub trait Pipeline:
    Send
    + Sync
    + PreProcessingMixin
    + IsqPipelineMixin
    + CacheManagerMixin
    + MetadataMixin
    + AnyMoePipelineMixin
{
    fn requires_uniform_prompt_batch(&self) -> bool {
        true
    }

    fn requires_uniform_completion_batch(&self) -> bool {
        true
    }

    fn requires_uniform_media_batch(&self) -> bool {
        false
    }

    fn supports_device_sampling(&self) -> bool {
        false
    }

    /// Whether Vulkan replays this pipeline's decode steps (its model's default, or `INFERENCE_VULKAN_REPLAY`).
    fn replays_vulkan_decode(&self) -> bool {
        false
    }

    fn supports_packed_prefill(&self) -> bool {
        false
    }

    /// Whether a prompt step may also carry decode rows as one-token final chunks: packed prefill over cached
    /// prefixes, no recurrent state, no proposer and no sliding window.
    fn supports_mixed_paged_steps(&self) -> bool {
        false
    }

    /// A hybrid model's prompt chunks may run past a recurrent checkpoint, which the forward captures in passing.
    fn captures_recurrent_state_mid_chunk(&self) -> bool {
        false
    }

    /// The model's encoding of a request's media whose token count it decides, before the prompt is expanded.
    fn encode_prompt_media(&self, _seq: &mut Sequence) -> Result<(), inference_tensor::Error> {
        Ok(())
    }

    /// `MultimodalModel::causal_audio`.
    fn causal_audio(&self) -> Option<&dyn inference_nn::model::CausalAudio> {
        None
    }

    /// `MultimodalModel::speech_needs`.
    fn speech_needs(&self) -> Option<&'static str> {
        None
    }

    /// The state of a spoken reply (`MultimodalModel::start_audio_reply`); `None` for a model that only writes.
    fn start_audio_reply(
        &self,
        _options: &crate::AudioReplyOptions,
    ) -> Result<
        Option<inference_nn::media_inputs::audio_reply::AudioReplyHandle>,
        inference_tensor::Error,
    > {
        Ok(None)
    }

    fn adapter_runtime(&self) -> Option<Arc<crate::DynamicLoraRuntime>> {
        None
    }

    /// Steers the model by `set` from its next step, or stops with an empty one.
    fn set_control_vectors(
        &mut self,
        _set: inference_nn::control_vectors::ControlVectorSet,
    ) -> Result<()> {
        anyhow::bail!("this pipeline takes no control vectors")
    }

    /// Stores the paged K/V by `layers`' types from the next step; no sequence may hold blocks.
    fn set_paged_cache_layers(
        &mut self,
        _layers: &crate::paged_attention::PagedCacheLayers,
    ) -> Result<()> {
        anyhow::bail!("this pipeline has no paged KV cache")
    }

    /// What each of the model's own layers stores its paged K/V as.
    fn paged_cache_layers(&self) -> Result<crate::request::PagedCacheLayersState> {
        let metadata = self.get_metadata();
        let (Some(engine), Some(model)) = (&metadata.cache_engine, &metadata.model_metadata) else {
            anyhow::bail!("this model runs without a paged KV cache");
        };
        let config = engine.config();
        let own_layers = model.num_layers() - model.auxiliary_paged_layers();
        Ok(crate::request::PagedCacheLayersState {
            fingerprint: crate::paged_attention::KvFingerprint::of(&**model),
            layers: (0..own_layers)
                .filter(|&layer| model.layer_has_paged_kv_cache(layer))
                .map(|layer| (layer, config.layer_type(layer)))
                .collect(),
        })
    }

    /// What a vector derived on this model is cached under: its name, and whatever else changes its layer outputs.
    fn derived_vector_key(&self) -> String {
        self.name()
    }

    /// The control vectors the model is steered by, empty when none are.
    fn control_vectors(&self) -> inference_nn::control_vectors::ControlVectorSet {
        Default::default()
    }

    /// The scorer the next forwards without paged metadata hand their rows to; `None` ends that.
    fn set_row_scorer(&mut self, _scorer: Option<inference_nn::logits_reference::RowScorerHandle>) {
    }

    /// Records each layer's output over the next forwards, unsteered; false for a model that takes no control vectors.
    fn begin_layer_capture(&self) -> bool {
        false
    }

    /// The outputs recorded since [`Pipeline::begin_layer_capture`], a tensor a layer.
    fn take_layer_capture(&self) -> Result<Option<Vec<Tensor>>> {
        Ok(None)
    }

    /// The task adapters an embedding request may name.
    fn embedding_tasks(&self) -> Option<Arc<inference_nn::embedding::EmbeddingTasks>> {
        None
    }
    /// How an embedding model reads images and audio; `None` for one that reads text only.
    fn embedding_media(
        &self,
    ) -> Option<Arc<dyn inference_nn::embedding::media::EmbeddingMediaProcessor>> {
        None
    }
    /// How a late-interaction model reads its texts; `None` for every other model.
    fn late_interaction(
        &self,
    ) -> Option<Arc<inference_nn::embedding::late_interaction::LateInteraction>> {
        None
    }
    /// A decision model's budgets and calibration; `None` for every other model.
    fn decision_spec(&self) -> Option<Arc<inference_nn::decision::DecisionSpec>> {
        None
    }
    /// The token an encoder-decoder model's decoder starts from, appended to every prompt.
    fn decoder_start_token(&self) -> Option<u32> {
        None
    }
    /// The model reads its prompt bidirectionally, so a prompt runs in one pass, never split at a chunk or a media
    /// boundary.
    fn whole_prompt(&self) -> bool {
        false
    }
    /// `transcript`'s words timed on `audio` by the model's alignment head; `None` without one.
    fn word_timestamps(
        &self,
        _audio: &inference_audio::AudioInput,
        _transcript: &str,
        _language: Option<&str>,
    ) -> anyhow::Result<Option<Vec<inference_nn::loaders::AlignedWord>>> {
        Ok(None)
    }
    /// A joint decision head's option scores over a prompt's normed hidden states (clef).
    fn joint_decision(
        &self,
        _hidden: &Tensor,
        _layout: &inference_nn::decision::JointLayout,
    ) -> Result<Vec<f32>, inference_tensor::Error> {
        inference_tensor::bail!("this model has no joint decision head")
    }

    fn forward_inputs(
        &mut self,
        inputs: Box<dyn Any>,
        return_raw_logits: bool,
    ) -> Result<ForwardInputsResult, inference_tensor::Error>;

    #[doc(hidden)]
    fn forward_step(
        &mut self,
        inputs: Box<dyn Any>,
        return_raw_logits: bool,
    ) -> Result<ForwardStepResult, inference_tensor::Error> {
        self.forward_inputs(inputs, return_raw_logits)
            .map(ForwardStepResult::eager)
    }

    /// The step one token past `launch`'s, replayed with the token its sampler wrote into the capture's input.
    #[cfg(device_decode)]
    #[doc(hidden)]
    fn replay_decode_one_token(
        &mut self,
        _launch: execution::DecodeLaunch,
    ) -> Result<Option<ForwardStepResult>, inference_tensor::Error> {
        Ok(None)
    }

    fn attach_speculative(
        &mut self,
        _config: crate::speculative::SpeculativeConfig,
    ) -> Result<(), inference_tensor::Error> {
        inference_tensor::bail!("This pipeline does not support speculative decoding attachment.")
    }

    #[doc(hidden)]
    fn attach_speculative_with_runtime(
        &mut self,
        config: crate::speculative::SpeculativeConfig,
        _runtime: crate::speculative::MtpRuntimeConfig,
    ) -> Result<(), inference_tensor::Error> {
        self.attach_speculative(config)
    }

    fn release_speculative_sequences(
        &mut self,
        _seq_ids: &[usize],
    ) -> inference_tensor::Result<()> {
        Ok(())
    }

    /// Frees whatever the sequences of an engine that ended without finishing them held, `sequence_ids` being all it
    /// ever numbered, so that the next engine starts as on a freshly loaded model.
    fn release_ended_engine(&mut self, sequence_ids: &[usize]) -> inference_tensor::Result<()> {
        // the graphs' pad slot goes with the slots below, and speculative state is flushed into slots no longer owned
        self.cleanup_cuda_graphs();
        self.reclaim_cuda_graph_memory(usize::MAX);
        self.cache().release_ended_engine()?;
        self.release_speculative_sequences(sequence_ids)
    }

    fn flush_recurrent_speculative_transitions(
        &self,
        _seq_ids: &[usize],
    ) -> inference_tensor::Result<()> {
        Ok(())
    }

    fn supports_speculative_prompt_bootstrap(&self) -> bool {
        false
    }

    fn speculative_prefix_replay(&self) -> crate::speculative::SpeculativePrefixReplay {
        crate::speculative::SpeculativePrefixReplay::NotRequired
    }

    fn supports_paged_auxiliary_prefix_state(&self) -> bool {
        false
    }

    fn speculative_prefix_checkpoint_policy(
        &self,
    ) -> crate::speculative::SpeculativePrefixCheckpointPolicy {
        crate::speculative::SpeculativePrefixCheckpointPolicy::new(
            self.speculative_prefix_replay(),
            self.supports_paged_auxiliary_prefix_state(),
        )
    }

    fn capture_paged_auxiliary_prefix_state(
        &mut self,
        _sequence_id: usize,
        _cached_tokens: usize,
    ) -> Result<Option<Arc<dyn PagedAuxiliaryPrefixState>>, inference_tensor::Error> {
        Ok(None)
    }

    fn restore_paged_auxiliary_prefix_state(
        &mut self,
        _sequence_id: usize,
        _cached_tokens: usize,
        _state: &dyn PagedAuxiliaryPrefixState,
    ) -> Result<(), inference_tensor::Error> {
        inference_tensor::bail!("This pipeline does not support auxiliary paged prefix state.")
    }

    /// An auxiliary prefix state copied to the host, for a persisted prefix cache.
    fn export_paged_auxiliary_prefix_state(
        &mut self,
        _state: &dyn PagedAuxiliaryPrefixState,
    ) -> Result<Option<crate::kv_cache::PagedAuxiliaryPrefixData>, inference_tensor::Error> {
        Ok(None)
    }

    /// An auxiliary prefix state rebuilt from an exported one.
    fn import_paged_auxiliary_prefix_state(
        &mut self,
        _data: &crate::kv_cache::PagedAuxiliaryPrefixData,
    ) -> Result<Option<Arc<dyn PagedAuxiliaryPrefixState>>, inference_tensor::Error> {
        Ok(None)
    }

    /// The layout an exported auxiliary prefix state has, when this pipeline keeps one.
    fn paged_auxiliary_prefix_signature(&self) -> Option<String> {
        None
    }

    /// Called after a prompt chunk forward so a speculative proposer with its own KV cache can
    /// process the chunk. Default: nothing to do.
    fn speculative_prompt_chunk(
        &mut self,
        _seqs: &[&mut Sequence],
        _chunk: &SpeculativePromptChunk,
        _metadata: &PagedAttentionMeta,
    ) -> Result<(), inference_tensor::Error> {
        Ok(())
    }

    /// Append pre-sampled token blocks (block-diffusion canvases) to the sequences via the
    /// standard per-token finalize path. Overridden by pipelines whose models emit
    /// `ForwardInputsResult::BlockGeneration`.
    fn sample_block_gen<'a>(
        &'a self,
        _input_seqs: &'a mut [&mut Sequence],
        _token_blocks: Vec<Vec<u32>>,
        _denoise_times: Vec<std::time::Duration>,
        _prefix_cacher: &'a mut PrefixCacheManagerV2,
        _disable_eos_stop: bool,
    ) -> BoxFuture<'a, Result<(), inference_tensor::Error>> {
        Box::pin(std::future::ready(Err(inference_tensor::Error::Msg(
            "This pipeline does not support block generation.".to_string(),
        )
        .bt())))
    }

    #[allow(clippy::too_many_arguments)]
    fn try_sample_speculative_causal_gen<'a>(
        &'a mut self,
        _input_seqs: &'a mut [&mut Sequence],
        _logits: &'a [Tensor],
        _batched_logits: Option<&'a Tensor>,
        _prefix_cacher: &'a mut PrefixCacheManagerV2,
        _disable_eos_stop: bool,
        _rng: Arc<std::sync::Mutex<Isaac64Rng>>,
        _metadata: Option<PagedAttentionMeta>,
        _logger: &'a IntervalLogger,
    ) -> BoxFuture<'a, Result<bool, inference_tensor::Error>> {
        Box::pin(std::future::ready(Ok(false)))
    }

    /// Caches `seq`'s first `cached_tokens` with its recurrent state there: the live state, or `captured`, a snapshot a
    /// forward wrote partway through its chunk (released when the prefix is not kept).
    fn snapshot_paged_recurrent_prefix(
        &mut self,
        seq: &Sequence,
        prefix_cacher: &mut PrefixCacheManagerV2,
        block_size: usize,
        cached_tokens: usize,
        write_through: bool,
        captured: Option<crate::kv_cache::RecurrentSnapshotSlot>,
    ) -> Result<(), inference_tensor::Error> {
        let skip = |this: &mut Self| match captured {
            Some(snapshot) => this.cache().hybrid().release_recurrent_snapshot(snapshot),
            None => Ok(()),
        };
        if cached_tokens == 0
            || !cached_tokens.is_multiple_of(block_size)
            || !self.cache().is_hybrid()
            || !prefix_cacher.accepts_paged_recurrent_prefix()
        {
            return skip(self);
        }
        let Some(slot_idx) = seq.recurrent_state_idx() else {
            return skip(self);
        };

        if captured.is_none() {
            self.flush_recurrent_speculative_transitions(&[*seq.id()])?;
        }

        // the keys lookups use: an adapter's or control vectors' states are cached apart from the plain model's
        let block_hashes = compute_block_hashes(
            seq.get_toks(),
            block_size,
            seq.mm_features(),
            &seq.block_hash_keys(),
        );
        let n_blocks = cached_tokens / block_size;
        if block_hashes.len() < n_blocks {
            return skip(self);
        }
        let snapshot = match captured {
            Some(snapshot) => Some(snapshot),
            None => self.cache().hybrid().store_recurrent_snapshot(
                *seq.id(),
                slot_idx,
                cached_tokens,
            )?,
        };
        // No idle slot, so there is nowhere to keep the state
        let Some(snapshot) = snapshot else {
            if let Some(last) = block_hashes[..n_blocks].last() {
                prefix_cacher
                    .record_entry_cause(*last, crate::prefix_cacher::NO_SNAPSHOT_SLOT_REASON);
            }
            return Ok(());
        };
        let auxiliary = if self
            .speculative_prefix_checkpoint_policy()
            .uses_auxiliary_state()
        {
            // a full checkpoint pool sheds the oldest cached checkpoint; past that the prefix is cached without one
            let mut captured = self.capture_paged_auxiliary_prefix_state(*seq.id(), cached_tokens);
            while matches!(captured, Ok(None)) && prefix_cacher.evict_oldest_auxiliary_prefix() {
                captured = self.capture_paged_auxiliary_prefix_state(*seq.id(), cached_tokens);
            }
            match captured {
                Ok(None) => {
                    tracing::debug!(
                        "No drafter checkpoint slot for a {cached_tokens}-token prefix; caching it without one"
                    );
                    None
                }
                Ok(auxiliary) => auxiliary,
                Err(err) => {
                    self.cache().hybrid().release_recurrent_snapshot(snapshot)?;
                    return Err(err);
                }
            }
        } else {
            None
        };
        // the key's own last block, so a sequence's checkpoints at several boundaries are separate owners
        let owner = block_hashes[..n_blocks]
            .last()
            .copied()
            .expect("recurrent prefix owner requires a full block");
        if write_through
            && seq.storable_states()
            && let Some(disk) = prefix_cacher.disk_tier().cloned()
            && let Err(error) = self.write_prefix_through(
                &disk,
                seq,
                &block_hashes[..n_blocks],
                block_size,
                snapshot,
                auxiliary.as_deref(),
            )
        {
            tracing::warn!("Failed writing a recurrent prefix to the disk store: {error}");
        }
        prefix_cacher.add_paged_recurrent_prefix(
            owner,
            block_hashes[..n_blocks].to_vec(),
            snapshot,
            auxiliary,
        );
        Ok(())
    }

    /// Queues a just-taken prefix for the disk store: the blocks it lacks, the recurrent state and drafter checkpoint.
    fn write_prefix_through(
        &mut self,
        disk: &crate::prefix_cacher::PrefixDiskTier,
        seq: &Sequence,
        key: &[crate::paged_attention::block_hash::BlockHash],
        block_size: usize,
        snapshot: crate::kv_cache::RecurrentSnapshotSlot,
        auxiliary: Option<&dyn PagedAuxiliaryPrefixState>,
    ) -> Result<(), inference_tensor::Error> {
        let key_values = key.iter().map(|hash| hash.value()).collect::<Vec<_>>();
        if disk.store.has_entry(&key_values) {
            disk.store.touch(&key_values, seq.prefix_cache_ttl());
            return Ok(());
        }
        let kv_mgr = crate::get_mut_arcmutex!(disk.kv_cache_manager);
        // a sliding group's blocks live in its own pool and outside the window are gone: nothing whole to store yet
        if kv_mgr.has_sliding() {
            return Ok(());
        }
        let block_ids = kv_mgr
            .get_block_ids(*seq.id())
            .map(|ids| ids[..key.len().min(ids.len())].to_vec())
            .unwrap_or_default();
        drop(kv_mgr);
        if block_ids.len() < key.len() {
            return Ok(());
        }
        let missing = (0..key.len())
            .filter(|&i| !disk.store.has_block(key_values[i]))
            .collect::<Vec<_>>();
        let tokens = seq.get_toks();
        let mut blocks = missing
            .iter()
            .map(|&i| crate::prefix_store::StoredBlock {
                hash: key_values[i],
                tokens: tokens[i * block_size..(i + 1) * block_size].to_vec(),
                layers: Vec::new(),
            })
            .collect::<Vec<_>>();
        // the new blocks' K/V and the recurrent state gathered on the device, then read to the host together; the store
        // takes them on a thread once the copies land, so the device keeps on with the prompt meanwhile
        let mut gathered = Vec::new();
        let mut layers = Vec::new();
        if !missing.is_empty() {
            let metadata = self.get_metadata();
            let cache_engine = metadata.cache_engine.as_ref().ok_or_else(|| {
                inference_tensor::Error::msg("paged prefix without a cache engine")
            })?;
            let kv = cache_engine.get_kv_cache().clone();
            let ids = missing
                .iter()
                .map(|&i| u32::try_from(block_ids[i]))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|_| inference_tensor::Error::msg("block id exceeds u32"))?;
            for (layer, (k, v)) in kv.iter().enumerate() {
                if k.dim(0)? == 0 {
                    continue;
                }
                let ids = Tensor::from_vec(ids.clone(), ids.len(), k.device())?;
                gathered.push(k.index_select(&ids, 0)?);
                gathered.push(v.index_select(&ids, 0)?);
                layers.push(layer);
            }
        }
        let Some(recurrent) = self.cache().hybrid().export_recurrent_snapshot(snapshot)? else {
            return Ok(());
        };
        let auxiliary = match auxiliary {
            Some(state) => match self.export_paged_auxiliary_prefix_state(state)? {
                Some(data) => Some(data),
                None => return Ok(()),
            },
            None => None,
        };
        gathered.extend(
            recurrent
                .into_iter()
                .flat_map(|state| [state.conv, state.recurrent]),
        );
        let reads = inference_tensor::vulkan::read_to_host_later(&gathered)?;
        let store = disk.store.clone();
        let ttl = seq.prefix_cache_ttl();
        std::thread::spawn(move || {
            let read = || -> Result<(), inference_tensor::Error> {
                let mut host = reads.finish()?.into_iter();
                for layer in layers {
                    let (Some(k), Some(v)) = (host.next(), host.next()) else {
                        inference_tensor::bail!("a prefix layer's K/V read is missing");
                    };
                    for (j, block) in blocks.iter_mut().enumerate() {
                        block
                            .layers
                            .push((layer, k.narrow(0, j, 1)?, v.narrow(0, j, 1)?));
                    }
                }
                let mut recurrent = Vec::new();
                while let (Some(conv), Some(state)) = (host.next(), host.next()) {
                    recurrent.push(inference_nn::kv_cache::RecurrentSnapshotState {
                        conv,
                        recurrent: state,
                    });
                }
                store.write(crate::prefix_store::PrefixWrite {
                    key: key_values,
                    blocks,
                    recurrent,
                    auxiliary,
                    ttl,
                });
                Ok(())
            };
            if let Err(error) = read() {
                tracing::warn!("Failed writing a recurrent prefix to the prefix store: {error}");
            }
        });
        Ok(())
    }

    fn try_sample_causal_gen_batched<'a>(
        &'a self,
        _seqs: &'a mut [&mut Sequence],
        _logits: &'a Tensor,
        _prefix_cacher: &'a mut PrefixCacheManagerV2,
        _disable_eos_stop: bool,
        _rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    ) -> BoxFuture<'a, Result<bool, inference_tensor::Error>> {
        Box::pin(std::future::ready(Ok(false)))
    }

    fn sample_causal_gen<'a>(
        &'a self,
        seqs: &'a mut [&mut Sequence],
        logits: Vec<Tensor>,
        prefix_cacher: &'a mut PrefixCacheManagerV2,
        disable_eos_stop: bool,
        rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    ) -> BoxFuture<'a, Result<(), inference_tensor::Error>>;

    fn category(&self) -> ModelCategory;

    /// Rejects speech options this model refuses, so a bad request fails validation instead of mid-generation.
    fn validate_speech_options(&self, _options: &crate::SpeechOptions) -> Result<(), String> {
        Ok(())
    }

    /// Rejects music options this model refuses, as [`Pipeline::validate_speech_options`] does for speech.
    fn validate_music_options(&self, _options: &crate::MusicOptions) -> Result<(), String> {
        Ok(())
    }

    /// What a speech model takes in a request; `None` for any other model.
    fn speech_capabilities(&self) -> Option<crate::SpeechCapabilities> {
        None
    }

    /// What an embedding model does with a text; `None` for any other model, and for one that only answers decisions.
    fn embedding_capabilities(&self) -> Option<Arc<EmbeddingCapabilities>> {
        None
    }

    /// Whether the model opens streamed transcriptions, else why it refuses them.
    fn transcribes_live(&self) -> Result<(), &'static str> {
        Err(if self.get_metadata().audio_transcriber.is_some() {
            "this model transcribes whole recordings; it does not stream"
        } else {
            NOT_A_RECOGNISER
        })
    }

    /// What a music model takes in a request; `None` for any other model.
    fn music_capabilities(&self) -> Option<crate::MusicCapabilities> {
        None
    }

    /// Rejects image parameters this model refuses, as [`Pipeline::validate_speech_options`] does for speech.
    fn validate_image_params(&self, _params: &DiffusionGenerationParams) -> Result<(), String> {
        Ok(())
    }

    /// Slow setup a speech request needs first (data that may download), run off the pipeline lock before admission.
    fn speech_preparation(&self, _options: &crate::SpeechOptions) -> Option<SpeechPreparation> {
        None
    }

    /// Return encoder cache hit/miss counters (hits, misses) if this pipeline has an encoder cache.
    fn encoder_cache_counters(&self) -> Option<(Arc<AtomicUsize>, Arc<AtomicUsize>)> {
        None
    }
}

// Not trait defaults: those compile once per pipeline type.
impl dyn Pipeline {
    /// Returns the total of model execution time.
    #[allow(clippy::too_many_arguments)]
    pub async fn step(
        &mut self,
        input_seqs: &mut [&mut Sequence],
        is_prompt: bool,
        return_raw_logits: bool,
        prefix_cacher: &mut PrefixCacheManagerV2,
        disable_eos_stop: bool,
        rng: Arc<std::sync::Mutex<Isaac64Rng>>,
        backend_metadata: CacheBackendMetadata,
        logger: &IntervalLogger,
    ) -> Result<Duration, inference_tensor::Error> {
        let completion = self
            .submit_step(
                input_seqs,
                is_prompt,
                return_raw_logits,
                prefix_cacher,
                disable_eos_stop,
                rng,
                backend_metadata,
                logger,
                StepLookahead::Disabled,
            )
            .await?
            .into_ready()
            .expect("lookahead-disabled pipeline step must complete eagerly");
        Ok(completion.duration())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use crate::model::decode_positions_tensor;

    use super::{
        DeviceRecurrentBudget, ModelForwardContext, PromptStepBytes, RECURRENT_GRAPH_PAD_SLOTS,
        RecurrentCheckpointBudget, RecurrentReservationInputs, RecurrentSlotBytes,
        automatic_recurrent_capacity_budget, automatic_recurrent_checkpoint_lane_budget,
        effective_recurrent_checkpoint_lanes, largest_fitting_capacity,
        next_pipeline_prompt_chunk_group, prompt_chunk_is_final, recurrent_batch_kind_for_input,
        recurrent_kv_floor_bytes, reserve_recurrent_serving_capacity, resolve_lora_execution,
        should_sample_step, should_try_speculative_sampling, steady_recurrent_layout_budget,
    };
    use crate::gdn::RecurrentBatchKind;
    use crate::model::{ForwardCache, LogitsSelection};
    use crate::{
        MemoryGpuConfig, MessageContent, PagedAttentionConfig, PagedCacheType,
        attention::FlashParams,
        kv_cache::{
            EitherCache, HybridCache, HybridCacheConfig, HybridLayerType, RecurrentLayerConfig,
            RecurrentStateSpec,
        },
        paged_attention::PagedAttentionInputMetadata,
        paged_attention::block_hash::MultimodalAttentionPolicy,
        pipeline::prompt_chunks::PromptChunkPlan,
    };
    use either::Either;
    use indexmap::IndexMap;
    use inference_tensor::{Device, Tensor};

    fn prompt_chunk(start: usize, end: usize) -> PromptChunkPlan {
        PromptChunkPlan {
            start,
            end,
            attention_policy: MultimodalAttentionPolicy::Causal,
        }
    }

    #[test]
    fn scheduler_visible_prefill_samples_only_the_final_chunk() {
        assert!(!should_sample_step(true, true, false));
        assert!(should_sample_step(true, true, true));
        assert!(should_sample_step(true, false, false));
        assert!(should_sample_step(false, true, false));
    }

    #[test]
    fn speculative_sampling_bootstraps_on_the_final_prompt_chunk() {
        assert!(!should_try_speculative_sampling(
            true, true, false, false, true
        ));
        assert!(should_try_speculative_sampling(
            true, true, true, false, true
        ));
        assert!(should_try_speculative_sampling(
            true, false, false, false, true
        ));
        assert!(!should_try_speculative_sampling(
            true, true, true, false, false
        ));
        assert!(should_try_speculative_sampling(
            false, true, false, false, false
        ));
        assert!(!should_try_speculative_sampling(
            true, true, true, true, true
        ));
    }

    #[test]
    fn scheduler_visible_prefill_preserves_nonfinal_proposer_state() {
        assert!(!prompt_chunk_is_final(true, false, true));
        assert!(prompt_chunk_is_final(true, true, false));
        assert!(prompt_chunk_is_final(false, false, true));
    }

    #[test]
    fn packed_hybrid_final_prompt_chunks_remain_ragged() {
        let plans = vec![
            vec![prompt_chunk(0, 128), prompt_chunk(128, 129)],
            vec![prompt_chunk(0, 128), prompt_chunk(128, 134)],
        ];

        assert_eq!(
            next_pipeline_prompt_chunk_group(&[1, 1], &plans, false, true, true),
            Some((vec![0, 1], MultimodalAttentionPolicy::Causal, true))
        );
    }

    #[test]
    fn hybrid_nonfinal_checkpoint_chunks_remain_uniform() {
        let plans = vec![
            vec![prompt_chunk(0, 64), prompt_chunk(64, 129)],
            vec![prompt_chunk(0, 128), prompt_chunk(128, 134)],
        ];

        assert_eq!(
            next_pipeline_prompt_chunk_group(&[0, 0], &plans, false, true, true),
            Some((vec![0], MultimodalAttentionPolicy::Causal, false))
        );
    }

    #[test]
    fn unsupported_packed_prefill_keeps_final_chunks_uniform() {
        let plans = vec![vec![prompt_chunk(0, 129)], vec![prompt_chunk(0, 134)]];

        assert_eq!(
            next_pipeline_prompt_chunk_group(&[0, 0], &plans, false, false, true),
            Some((vec![0], MultimodalAttentionPolicy::Causal, true))
        );
    }

    #[test]
    fn recurrent_batch_kind_tracks_staged_speculative_completions() {
        assert_eq!(
            recurrent_batch_kind_for_input(false, true),
            RecurrentBatchKind::SpeculativeDecode
        );
        assert_eq!(
            recurrent_batch_kind_for_input(false, false),
            RecurrentBatchKind::Decode
        );
        assert_eq!(
            recurrent_batch_kind_for_input(true, true),
            RecurrentBatchKind::Prefill
        );
    }

    #[test]
    fn unsupported_recurrent_checkpoint_placement_uses_one_lane() {
        assert_eq!(effective_recurrent_checkpoint_lanes(8, false), 1);
        assert_eq!(effective_recurrent_checkpoint_lanes(8, true), 8);
        assert_eq!(effective_recurrent_checkpoint_lanes(1, false), 1);
    }

    #[test]
    fn automatic_recurrent_checkpoint_depth_preserves_kv_budget() {
        const GIB: usize = 1024 * 1024 * 1024;
        const SNAPSHOT_BYTES: usize = 147 * 1024 * 1024 + 3 * 256 * 1024;

        let lanes = automatic_recurrent_checkpoint_lane_budget(RecurrentCheckpointBudget {
            requested_lanes: 8,
            capacity: 65,
            snapshot_bytes: SNAPSHOT_BYTES,
            current_capacity: 9,
            current_lanes: 1,
            memory_total: 100 * GIB,
            memory_available: 68 * GIB,
            allocation_available: 66 * GIB,
            future_reserved_bytes: 7 * GIB,
            kv_floor_bytes: 5 * GIB,
            memory_utilization: Some(0.85),
        })
        .unwrap();

        assert_eq!(lanes, 4);
    }

    // Measured on a Qwen3.8-27B IQ4_XS load on a 24 GiB card, with the BF16 F32-state GDN pool and deferred storage.
    fn measured_27b_budget(capacity: usize) -> RecurrentCheckpointBudget {
        RecurrentCheckpointBudget {
            requested_lanes: 1,
            capacity,
            snapshot_bytes: 154_927_104,
            current_capacity: 9,
            current_lanes: 1,
            memory_total: 24 * 1024 * 1024 * 1024,
            memory_available: 6_593_118_208,
            allocation_available: 6_056_247_296,
            future_reserved_bytes: 2_684_092_416,
            kv_floor_bytes: 268_435_456,
            memory_utilization: None,
        }
    }

    #[test]
    fn recurrent_capacity_shrinks_to_the_budget_with_a_spare_slot() {
        let slot = |layout_lanes| RecurrentSlotBytes {
            layout_lanes,
            deferred: 6_328_512,
        };
        let requested = 32 + RECURRENT_GRAPH_PAD_SLOTS;
        let fit = |budget, lanes| automatic_recurrent_capacity_budget(budget, slot(lanes)).unwrap();
        // 27 slots fit exactly; one stays free for allocator rounding
        assert_eq!(fit(measured_27b_budget(requested), 1), 26);
        assert_eq!(fit(measured_27b_budget(8), 1), 8);
        // a fixed two-lane checkpoint depth doubles the layout per slot
        assert_eq!(fit(measured_27b_budget(requested), 2), 13);
        let starved = RecurrentCheckpointBudget {
            allocation_available: 0,
            ..measured_27b_budget(requested)
        };
        assert_eq!(fit(starved, 1), RECURRENT_GRAPH_PAD_SLOTS + 1);
    }

    #[test]
    fn automatic_recurrent_checkpoint_depth_keeps_requested_small_capacity() {
        const GIB: usize = 1024 * 1024 * 1024;
        const SNAPSHOT_BYTES: usize = 147 * 1024 * 1024 + 3 * 256 * 1024;

        let lanes = automatic_recurrent_checkpoint_lane_budget(RecurrentCheckpointBudget {
            requested_lanes: 8,
            capacity: 33,
            snapshot_bytes: SNAPSHOT_BYTES,
            current_capacity: 9,
            current_lanes: 1,
            memory_total: 100 * GIB,
            memory_available: 68 * GIB,
            allocation_available: 66 * GIB,
            future_reserved_bytes: 7 * GIB,
            kv_floor_bytes: 5 * GIB,
            memory_utilization: Some(0.85),
        })
        .unwrap();

        assert_eq!(lanes, 8);
    }

    #[test]
    fn automatic_recurrent_checkpoint_depth_uses_replay_when_none_fit() {
        const GIB: usize = 1024 * 1024 * 1024;
        const SNAPSHOT_BYTES: usize = 147 * 1024 * 1024 + 3 * 256 * 1024;

        let lanes = automatic_recurrent_checkpoint_lane_budget(RecurrentCheckpointBudget {
            requested_lanes: 8,
            capacity: 512,
            snapshot_bytes: SNAPSHOT_BYTES,
            current_capacity: 9,
            current_lanes: 1,
            memory_total: 100 * GIB,
            memory_available: 68 * GIB,
            allocation_available: 66 * GIB,
            future_reserved_bytes: 7 * GIB,
            kv_floor_bytes: 5 * GIB,
            memory_utilization: Some(0.85),
        })
        .unwrap();

        assert_eq!(lanes, 1);
    }

    #[test]
    fn automatic_recurrent_checkpoint_depth_uses_existing_minimum_capacity() {
        const GIB: usize = 1024 * 1024 * 1024;

        let lanes = automatic_recurrent_checkpoint_lane_budget(RecurrentCheckpointBudget {
            requested_lanes: 8,
            capacity: 2,
            snapshot_bytes: GIB,
            current_capacity: 9,
            current_lanes: 1,
            memory_total: 100 * GIB,
            memory_available: 15 * GIB,
            allocation_available: 15 * GIB,
            future_reserved_bytes: 0,
            kv_floor_bytes: 0,
            memory_utilization: None,
        })
        .unwrap();

        assert_eq!(lanes, 1);
    }

    #[test]
    fn recurrent_context_floor_preserves_requested_kv_bytes() {
        const MIB: usize = 1024 * 1024;

        let bytes = recurrent_kv_floor_bytes(
            MemoryGpuConfig::ContextSize(1_000_000),
            100 * 1024 * MIB,
            1024,
        )
        .unwrap();

        assert_eq!(bytes, 977 * MIB);
    }

    #[test]
    fn snapshot_slots_come_out_of_the_fitted_pool_before_the_kv_floor() {
        let pad = RECURRENT_GRAPH_PAD_SLOTS;
        let pool_of =
            |capacity: usize| crate::kv_cache::recurrent_pool_capacity(capacity - pad, Some(1));
        let requested = 4 + pad;
        let beside = |fitted_pool: usize, pool_of: &dyn Fn(usize) -> usize| {
            largest_fitting_capacity(requested, |capacity| Ok(pool_of(capacity) <= fitted_pool))
                .unwrap()
        };
        // the pool holds the sequences, the pad and one snapshot slot; a fit one short of that drops a sequence
        assert_eq!(beside(pool_of(requested), &pool_of), requested);
        assert_eq!(beside(pool_of(requested) - 1, &pool_of), requested - 1);
        assert!(pool_of(beside(4, &pool_of)) <= 4);
        // a fit below one sequence's pool still serves one sequence
        assert_eq!(beside(0, &pool_of), pad + 1);
        // without snapshot slots the pool is the sequences
        assert_eq!(beside(3 + pad, &|capacity| capacity), 3 + pad);
    }

    // A drafter's windows were once reserved for every requested sequence before the pool was fitted, so the fit cut
    // sequences to make room for windows they would never use; each sequence now brings its own.
    #[test]
    fn drafter_windows_are_fitted_with_the_sequences_that_use_them() {
        const MIB: usize = 1024 * 1024;
        let pad = RECURRENT_GRAPH_PAD_SLOTS;
        let pool_of =
            |capacity: usize| crate::kv_cache::recurrent_pool_capacity(capacity - pad, Some(1));
        let requested = 16 + pad;
        let mut windows = inference_nn::paged_attention::DrafterWindows {
            bytes_per_window: 82 * MIB,
            prefix_cache_capacity: 2,
            reserved_bytes: 0,
        };
        windows.reserved_bytes = windows.bytes(1, pool_of(1 + pad));
        let device = DeviceRecurrentBudget {
            budget: RecurrentCheckpointBudget {
                future_reserved_bytes: 4 * 1024 * MIB,
                ..measured_27b_budget(pool_of(requested))
            },
            deferred_slot_bytes: 6_328_512,
            capped: true,
            primary: true,
        };
        let slot = RecurrentSlotBytes {
            layout_lanes: 1,
            deferred: device.deferred_slot_bytes,
        };
        let fit = |held_back_of: &dyn Fn(usize) -> usize| {
            largest_fitting_capacity(requested, |capacity| {
                let budget = device.beside(held_back_of(capacity));
                Ok(pool_of(capacity) <= automatic_recurrent_capacity_budget(budget, slot)?)
            })
            .unwrap()
        };
        let upfront = windows.extra_bytes(16, pool_of(requested));
        let per_sequence = fit(&|capacity| windows.extra_bytes(capacity - pad, pool_of(capacity)));
        assert!(per_sequence > fit(&|_| upfront));
        let pool_bytes = pool_of(per_sequence) * (154_927_104 + slot.deferred);
        let window_bytes = windows.extra_bytes(per_sequence - pad, pool_of(per_sequence));
        assert!(
            pool_bytes + window_bytes
                <= steady_recurrent_layout_budget(&device.budget, 9 * 154_927_104)
        );
    }

    // Each served sequence can bring a prompt chunk to one step, up to the scheduler's batched tokens
    #[test]
    fn a_batched_prompt_step_grows_with_the_sequences_up_to_the_batched_tokens() {
        let step = PromptStepBytes {
            per_token: 1000,
            chunk_tokens: 512,
        };
        assert_eq!(step.bytes(1), 512 * 1000);
        assert_eq!(step.bytes(4), 2048 * 1000);
        assert_eq!(
            step.bytes(16),
            crate::scheduler::DEFAULT_MAX_NUM_BATCHED_TOKENS * 1000
        );
        assert_eq!(PromptStepBytes::default().bytes(16), 0);
    }

    #[test]
    fn cpu_recurrent_reservation_does_not_allocate_checkpoint_lanes() {
        let hybrid = HybridCache::new(
            HybridCacheConfig {
                initial_capacity: None,
                layer_types: vec![HybridLayerType::Recurrent],
                max_seq_len: 32,
                recurrent: RecurrentLayerConfig {
                    conv_dim: 8,
                    conv_width: 4,
                    state: RecurrentStateSpec::Gdn {
                        heads: 2,
                        key_dim: 4,
                        value_dim: 4,
                    },
                    recurrent_dtype: Some(inference_tensor::DType::F32),
                },
                auxiliary: Vec::new(),
            },
            inference_tensor::DType::BF16,
            &[Device::Cpu],
        )
        .unwrap();
        let cache = EitherCache::Hybrid(Arc::new(Mutex::new(hybrid)));
        let config =
            PagedAttentionConfig::new(None, MemoryGpuConfig::MbAmount(1), PagedCacheType::Auto)
                .unwrap()
                .with_serving_capacity(16)
                .unwrap()
                .with_recurrent_checkpoint_lanes(8)
                .unwrap();

        reserve_recurrent_serving_capacity(
            &cache,
            config,
            RecurrentReservationInputs {
                checkpoints: false,
                transitions: false,
                deferred_spec: None,
                prompt_step: PromptStepBytes::default(),
                model_dtype: inference_tensor::DType::F32,
            },
            &Device::Cpu,
            1,
        )
        .unwrap();

        let cache = cache.hybrid();
        assert_eq!(cache.checkpoint_lanes(), 1);
        let pool = cache.get(0).unwrap().as_recurrent_pool().unwrap();
        assert_eq!(pool.capacity(), 17);
        assert_eq!(pool.physical_capacity(), 17);
    }

    #[test]
    fn recurrent_transition_reservation_keeps_one_physical_lane() {
        let hybrid = HybridCache::new(
            HybridCacheConfig {
                initial_capacity: None,
                layer_types: vec![HybridLayerType::Recurrent],
                max_seq_len: 32,
                recurrent: RecurrentLayerConfig {
                    conv_dim: 8,
                    conv_width: 4,
                    state: RecurrentStateSpec::Gdn {
                        heads: 2,
                        key_dim: 4,
                        value_dim: 4,
                    },
                    recurrent_dtype: Some(inference_tensor::DType::F32),
                },
                auxiliary: Vec::new(),
            },
            inference_tensor::DType::BF16,
            &[Device::Cpu],
        )
        .unwrap();
        let cache = EitherCache::Hybrid(Arc::new(Mutex::new(hybrid)));
        let config =
            PagedAttentionConfig::new(None, MemoryGpuConfig::MbAmount(1), PagedCacheType::Auto)
                .unwrap()
                .with_serving_capacity(64)
                .unwrap()
                .with_recurrent_checkpoint_lanes(8)
                .unwrap();

        reserve_recurrent_serving_capacity(
            &cache,
            config,
            RecurrentReservationInputs {
                checkpoints: true,
                transitions: true,
                deferred_spec: None,
                prompt_step: PromptStepBytes::default(),
                model_dtype: inference_tensor::DType::F32,
            },
            &Device::Cpu,
            1,
        )
        .unwrap();

        let cache = cache.hybrid();
        assert_eq!(cache.recurrent_capacity(), 65);
        assert_eq!(cache.checkpoint_lanes(), 8);
        assert_eq!(cache.physical_checkpoint_lanes(), 1);
        assert!(cache.uses_recurrent_transition_log());
        let pool = cache.get(0).unwrap().as_recurrent_pool().unwrap();
        assert_eq!(pool.capacity(), 65);
        assert_eq!(pool.physical_capacity(), 65);
    }

    #[test]
    fn one_lane_recurrent_reservation_omits_transition_log() {
        let hybrid = HybridCache::new(
            HybridCacheConfig {
                initial_capacity: None,
                layer_types: vec![HybridLayerType::Recurrent],
                max_seq_len: 32,
                recurrent: RecurrentLayerConfig {
                    conv_dim: 8,
                    conv_width: 4,
                    state: RecurrentStateSpec::Gdn {
                        heads: 2,
                        key_dim: 4,
                        value_dim: 4,
                    },
                    recurrent_dtype: Some(inference_tensor::DType::F32),
                },
                auxiliary: Vec::new(),
            },
            inference_tensor::DType::BF16,
            &[Device::Cpu],
        )
        .unwrap();
        let cache = EitherCache::Hybrid(Arc::new(Mutex::new(hybrid)));
        let config =
            PagedAttentionConfig::new(None, MemoryGpuConfig::MbAmount(1), PagedCacheType::Auto)
                .unwrap()
                .with_serving_capacity(64)
                .unwrap()
                .with_recurrent_checkpoint_lanes(1)
                .unwrap();

        reserve_recurrent_serving_capacity(
            &cache,
            config,
            RecurrentReservationInputs {
                checkpoints: true,
                transitions: true,
                deferred_spec: None,
                prompt_step: PromptStepBytes::default(),
                model_dtype: inference_tensor::DType::F32,
            },
            &Device::Cpu,
            1,
        )
        .unwrap();

        let cache = cache.hybrid();
        assert_eq!(cache.recurrent_capacity(), 65);
        assert_eq!(cache.checkpoint_lanes(), 1);
        assert!(!cache.uses_recurrent_transition_log());
        let pool = cache.get(0).unwrap().as_recurrent_pool().unwrap();
        assert_eq!(pool.capacity(), 65);
        assert_eq!(pool.physical_capacity(), 65);
    }
    use serde_json::Value;

    #[test]
    fn base_lora_routes_still_validate_dense_batch_cardinality() -> inference_tensor::Result<()> {
        let input_ids = Tensor::zeros((2, 3), inference_tensor::DType::U32, &Device::Cpu)?;
        let flash_meta = FlashParams::empty(true);

        assert!(
            resolve_lora_execution(None, &input_ids, None, &flash_meta, &[None, None])?.is_none()
        );
        let error =
            resolve_lora_execution(None, &input_ids, None, &flash_meta, &[None]).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("adapter lease count 1 does not match model batch size 2")
        );
        Ok(())
    }

    #[test]
    fn base_lora_routes_validate_packed_logical_shape() -> inference_tensor::Result<()> {
        let input_ids = Tensor::zeros((1, 5), inference_tensor::DType::U32, &Device::Cpu)?;
        let mut flash_meta = FlashParams::empty(true);
        flash_meta.packed = true;
        let mut paged_meta = PagedAttentionInputMetadata::dummy(&Device::Cpu)?;
        paged_meta.query_lens = Some(vec![2, 3]);

        assert!(
            resolve_lora_execution(
                None,
                &input_ids,
                Some(&paged_meta),
                &flash_meta,
                &[None, None],
            )?
            .is_none()
        );

        let error =
            resolve_lora_execution(None, &input_ids, Some(&paged_meta), &flash_meta, &[None])
                .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("adapter lease count 1 does not match packed logical sequence count 2")
        );

        paged_meta.query_lens = Some(vec![2, 2]);
        let error = resolve_lora_execution(
            None,
            &input_ids,
            Some(&paged_meta),
            &flash_meta,
            &[None, None],
        )
        .unwrap_err();
        assert!(error.to_string().contains(
            "packed logical query lengths total 4 does not match physical sequence length 5"
        ));
        Ok(())
    }

    #[test]
    fn packed_logits_select_each_logical_sequence() {
        let source = Tensor::from_vec(
            (0u8..8).map(f32::from).collect::<Vec<_>>(),
            (1, 8, 1),
            &Device::Cpu,
        )
        .unwrap();
        let selection = LogitsSelection::from_packed_context_lens(
            &source,
            &[(2, 1), (0, 1), (3, 1)],
            &[3, 1, 4],
            &[Device::Cpu],
        )
        .unwrap();
        let selected = selection.select(&source).unwrap();

        assert_eq!(selected.dims(), &[3, 1, 1]);
        assert_eq!(
            selected.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            vec![2.0, 3.0, 7.0]
        );
    }

    #[test]
    fn packed_logits_select_multi_token_spans() {
        let source = Tensor::from_vec(
            (0u8..5).map(f32::from).collect::<Vec<_>>(),
            (1, 5, 1),
            &Device::Cpu,
        )
        .unwrap();
        let selection = LogitsSelection::from_packed_context_lens(
            &source,
            &[(1, 2), (0, 2)],
            &[3, 2],
            &[Device::Cpu],
        )
        .unwrap();
        let selected = selection.select(&source).unwrap();

        assert_eq!(selected.dims(), &[2, 2, 1]);
        assert_eq!(
            selected.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
    }

    #[test]
    fn packed_positions_require_explicit_metadata() {
        let mut flash_params = FlashParams::empty(true);
        flash_params.packed = true;
        let seqlen_offsets = [0];
        let context_lens = [(0, 1)];
        let position_ids = [1];
        let mut context = ModelForwardContext::with_cache(
            ForwardCache::None,
            &seqlen_offsets,
            &context_lens,
            &position_ids,
            &flash_params,
        );

        let error = context.text_positions(&Device::Cpu, 1).unwrap_err();

        assert!(
            error
                .to_string()
                .contains("packed prefill is missing RoPE positions")
        );
    }

    #[test]
    fn decode_positions_expand_exclusive_row_ends() {
        let positions = decode_positions_tensor(&[4, 10], 3, &Device::Cpu).unwrap();

        assert_eq!(positions.to_vec1::<u32>().unwrap(), vec![1, 2, 3, 7, 8, 9]);
        assert!(decode_positions_tensor(&[2], 3, &Device::Cpu).is_err());
    }

    macro_rules! hashmap {
        (@single $($x:tt)*) => (());
        (@count $($rest:expr),*) => (<[()]>::len(&[$(hashmap!(@single $rest)),*]));

        ($($key:expr => $value:expr,)+) => { hashmap!($($key => $value),+) };
        ($($key:expr => $value:expr),*) => {
            {
                let _cap = hashmap!(@count $($key),*);
                let mut _map = ::indexmap::IndexMap::with_capacity(_cap);
                $(
                    let _ = _map.insert($key, Value::String($value));
                )*
                _map
            }
        };
    }

    #[cfg(test)]
    #[track_caller]
    fn test_with_inputs(
        templates: &[(bool, &str, &str, &str, &str)],
        expected_outputs: &[&str],
        inputs: Vec<IndexMap<String, MessageContent>>,
    ) {
        use inference_protocol::chat_template::ChatTemplateValue;

        use inference_protocol::chat_template::apply_chat_template_to;
        let mut failed = Vec::new();
        let n_templates = templates.len();
        for ((has_system, bos, eos, unk, template), expected) in
            templates.iter().zip(expected_outputs)
        {
            let output = match apply_chat_template_to(
                if !has_system {
                    inputs[1..].to_vec()
                } else {
                    inputs.clone()
                },
                true,
                None,
                None, // reasoning_effort
                &ChatTemplateValue(Either::Left(template.to_string())),
                Some(bos.to_string()),
                Some(eos.to_string()),
                Some(unk.to_string()),
                Vec::new(),
            ) {
                Ok(v) => v,
                Err(e) => {
                    failed.push(format!("Failed with {e}."));
                    continue;
                }
            };
            if output != *expected {
                failed.push(format!(
                    "Expected: `{}` \n\nGot:      `{}`",
                    expected.replace('\n', "\\n"),
                    output.replace('\n', "\\n")
                ));
            }
        }
        if !failed.is_empty() {
            for (i, line) in failed.iter().enumerate() {
                println!("------------ Template {i} ------------");
                println!("{line}");
            }
            println!("------------------------");
            panic!("{}/{n_templates} chat templates failed.", failed.len());
        }
    }

    #[test]
    /// Generating these cases:
    /// ```py
    /// >>> t=transformers.AutoTokenizer.from_pretrained(...)
    /// # If non-system prompt model
    /// >>> t.apply_chat_template([{"role":"user","content":"Hello"},{"role":"assistant","content":"Hi there"},{"role":"user","content":"Who are you"},{"role":"assistant","content":"   I am an assistant   "},{"role":"user","content":"Another question"}], add_generation_prompt=True, tokenize=False)
    /// # If system prompt model
    /// >>> t.apply_chat_template([{"role":"system","content":"You are a helpful assistant"},{"role":"user","content":"Hello"},{"role":"assistant","content":"Hi there"},{"role":"user","content":"Who are you"},{"role":"assistant","content":"   I am an assistant   "},{"role":"user","content":"Another question"}], add_generation_prompt=True, tokenize=False)
    /// ```
    fn test_chat_templates() {
        let templates = [
            // ChatML: https://huggingface.co/teknium/OpenHermes-2.5-Mistral-7B
            (
                true,
                "<s>",
                "</s>",
                "<unk>",
                "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}",
            ),
            // mistralai/Mistral-7B-Instruct-v0.1
            (
                false,
                "<s>",
                "</s>",
                "<unk>",
                "{{ bos_token }}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ message['content'] + eos_token + ' ' }}{% else %}{{ raise_exception('Only user and assistant roles are supported!') }}{% endif %}{% endfor %}",
            ),
            // meta-llama/Llama-2-13b-chat-hf
            (
                true,
                "<s>",
                "</s>",
                "<unk>",
                "{% if messages[0]['role'] == 'system' %}{% set loop_messages = messages[1:] %}{% set system_message = messages[0]['content'] %}{% else %}{% set loop_messages = messages %}{% set system_message = false %}{% endif %}{% for message in loop_messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if loop.index0 == 0 and system_message != false %}{% set content = '<<SYS>>\\n' + system_message + '\\n<</SYS>>\\n\\n' + message['content'] %}{% else %}{% set content = message['content'] %}{% endif %}{% if message['role'] == 'user' %}{{ bos_token + '[INST] ' + content.strip() + ' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ ' '  + content.strip() + ' ' + eos_token }}{% endif %}{% endfor %}",
            ),
            // mistralai/Mixtral-8x7B-Instruct-v0.1
            (
                false,
                "<s>",
                "</s>",
                "<unk>",
                "{{ bos_token }}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ message['content'] + eos_token}}{% else %}{{ raise_exception('Only user and assistant roles are supported!') }}{% endif %}{% endfor %}",
            ),
            // google/gemma-7b-it
            (
                false,
                "<bos>",
                "<eos>",
                "<unk>",
                "{{ bos_token }}{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if (message['role'] == 'assistant') %}{% set role = 'model' %}{% else %}{% set role = message['role'] %}{% endif %}{{ '<start_of_turn>' + role + '\n' + message['content'] | trim + '<end_of_turn>\n' }}{% endfor %}{% if add_generation_prompt %}{{'<start_of_turn>model\n'}}{% endif %}",
            ),
            // HuggingFaceM4/idefics2-8b-chatty
            (
                true,
                "<s>",
                "</s>",
                "<unk>",
                "{% for message in messages %}{{message['role'].capitalize()}}{% if message['content'][0]['type'] == 'image' %}{{':'}}{% else %}{{': '}}{% endif %}{% for line in message['content'] %}{% if line['type'] == 'text' %}{{line['text']}}{% elif line['type'] == 'image' %}{{ '<image>' }}{% endif %}{% endfor %}<end_of_utterance>\n{% endfor %}{% if add_generation_prompt %}{{ 'Assistant:' }}{% endif %}",
            ),
        ];
        let expected_outputs = [
            // ChatML: https://huggingface.co/teknium/OpenHermes-2.5-Mistral-7B
            "<|im_start|>system\nYou are a helpful assistant<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\nHi there<|im_end|>\n<|im_start|>user\nWho are you<|im_end|>\n<|im_start|>assistant\n   I am an assistant   <|im_end|>\n<|im_start|>user\nAnother question<|im_end|>\n<|im_start|>assistant\n",
            // mistralai/Mistral-7B-Instruct-v0.1
            "<s>[INST] Hello [/INST]Hi there</s> [INST] Who are you [/INST]   I am an assistant   </s> [INST] Another question [/INST]",
            // meta-llama/Llama-2-13b-chat-hf
            "<s>[INST] <<SYS>>\nYou are a helpful assistant\n<</SYS>>\n\nHello [/INST] Hi there </s><s>[INST] Who are you [/INST] I am an assistant </s><s>[INST] Another question [/INST]",
            // mistralai/Mixtral-8x7B-Instruct-v0.1
            "<s>[INST] Hello [/INST]Hi there</s>[INST] Who are you [/INST]   I am an assistant   </s>[INST] Another question [/INST]",
            // google/gemma-7b-it
            "<bos><start_of_turn>user\nHello<end_of_turn>\n<start_of_turn>model\nHi there<end_of_turn>\n<start_of_turn>user\nWho are you<end_of_turn>\n<start_of_turn>model\nI am an assistant<end_of_turn>\n<start_of_turn>user\nAnother question<end_of_turn>\n<start_of_turn>model\n",
        ];
        let messages = [
            ["system", "You are a helpful assistant"],
            ["user", "Hello"],
            ["assistant", "Hi there"],
            ["user", "Who are you"],
            ["assistant", "   I am an assistant   "],
            ["user", "Another question"],
        ];
        let mut inputs = Vec::new();
        for [role, content] in messages {
            let mut message: IndexMap<String, Either<String, Vec<IndexMap<String, Value>>>> =
                IndexMap::new();
            message.insert("role".to_string(), Either::Left(role.to_string()));
            message.insert("content".to_string(), Either::Left(content.to_string()));
            inputs.push(message);
        }
        test_with_inputs(&templates, &expected_outputs, inputs);
    }

    // Qwen's make_context: the system turn it defaults to without one, then each turn and the assistant prompt
    #[cfg(feature = "models-qwen")]
    #[test]
    fn qwen1_template_renders_as_make_context_builds_its_prompt() {
        let chat = |turns: &[[&str; 2]]| {
            turns
                .iter()
                .map(|[role, content]| {
                    let mut message: IndexMap<String, MessageContent> = IndexMap::new();
                    message.insert("role".to_string(), Either::Left(role.to_string()));
                    message.insert("content".to_string(), Either::Left(content.to_string()));
                    message
                })
                .collect::<Vec<_>>()
        };
        let render = |turns| {
            inference_protocol::chat_template::apply_chat_template_to(
                chat(turns),
                true,
                None,
                None,
                &inference_protocol::chat_template::ChatTemplateValue(Either::Left(
                    inference_models_qwen::qwen1::CHAT_TEMPLATE.to_string(),
                )),
                None,
                None,
                None,
                Vec::new(),
            )
            .unwrap()
        };
        assert_eq!(
            render(&[["user", "Hello"], ["assistant", "Hi"], ["user", "Again"]]),
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n\
             <|im_start|>assistant\nHi<|im_end|>\n<|im_start|>user\nAgain<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(
            render(&[["system", "Be terse."], ["user", "Hello"]]),
            "<|im_start|>system\nBe terse.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    /// Generating these cases:
    /// ```py
    /// >>> processor=transformers.AutoProcessor.from_pretrained(...)
    /// >>> processor.apply_chat_template([
    ///         {"role":"system","content":[{"type":"text", "text": "You are a helpful assistant"}]},
    ///         {"role":"user","content":[{"type":"image"}, {"type":"text", "text": "Hello, please describe the above."}]},
    ///         {"role":"assistant","content":[{"type":"text", "text": "Hi there"}]},
    ///         {"role":"user","content":[{"type":"text", "text": "Who are you"}]},
    ///         {"role":"assistant","content":[{"type":"text", "text": "   I am an assistant   "}]},
    ///         {"role":"user","content":[{"type":"text", "text": "Another question"}]}
    ///     ], add_generation_prompt=True, tokenize=False)
    /// ```
    fn test_image_chat_templates() {
        let templates = [
            // HuggingFaceM4/idefics2-8b-chatty
            (
                true,
                "<s>",
                "</s>",
                "<unk>",
                "{% for message in messages %}{{message['role'].capitalize()}}{% if message['content'][0]['type'] == 'image' %}{{':'}}{% else %}{{': '}}{% endif %}{% for line in message['content'] %}{% if line['type'] == 'text' %}{{line['text']}}{% elif line['type'] == 'image' %}{{ '<image>' }}{% endif %}{% endfor %}<end_of_utterance>\n{% endfor %}{% if add_generation_prompt %}{{ 'Assistant:' }}{% endif %}",
            ),
        ];
        let expected_outputs = [
            // HuggingFaceM4/idefics2-8b-chatty
            "System: You are a helpful assistant<end_of_utterance>\nUser:<image>Hello, please describe the above.<end_of_utterance>\nAssistant: Hi there<end_of_utterance>\nUser:<image>This is me, who are you<end_of_utterance>\nAssistant:    I am an assistant   <end_of_utterance>\nUser:<image>Another question, what is this?<end_of_utterance>\nAssistant:",
        ];

        let mut inputs = Vec::new();

        let mut message: IndexMap<String, Either<String, Vec<IndexMap<String, Value>>>> =
            IndexMap::new();
        message.insert("role".to_string(), Either::Left("system".to_string()));
        message.insert(
            "content".to_string(),
            Either::Right(vec![hashmap! {
                "type".to_string() => "text".to_string(),
                "text".to_string() => "You are a helpful assistant".to_string()
            }]),
        );
        inputs.push(message);

        let mut message: IndexMap<String, Either<String, Vec<IndexMap<String, Value>>>> =
            IndexMap::new();
        message.insert("role".to_string(), Either::Left("user".to_string()));
        message.insert(
            "content".to_string(),
            Either::Right(vec![
                hashmap! {
                    "type".to_string() => "image".to_string()
                },
                hashmap! {
                    "type".to_string() => "text".to_string(),
                    "text".to_string() => "Hello, please describe the above.".to_string()
                },
            ]),
        );
        inputs.push(message);

        let mut message: IndexMap<String, Either<String, Vec<IndexMap<String, Value>>>> =
            IndexMap::new();
        message.insert("role".to_string(), Either::Left("assistant".to_string()));
        message.insert(
            "content".to_string(),
            Either::Right(vec![hashmap! {
                "type".to_string() => "text".to_string(),
                "text".to_string() => "Hi there".to_string()
            }]),
        );
        inputs.push(message);

        let mut message: IndexMap<String, Either<String, Vec<IndexMap<String, Value>>>> =
            IndexMap::new();
        message.insert("role".to_string(), Either::Left("user".to_string()));
        message.insert(
            "content".to_string(),
            Either::Right(vec![
                hashmap! {
                    "type".to_string() => "image".to_string()
                },
                hashmap! {
                    "type".to_string() => "text".to_string(),
                    "text".to_string() => "This is me, who are you".to_string()
                },
            ]),
        );
        inputs.push(message);

        let mut message: IndexMap<String, Either<String, Vec<IndexMap<String, Value>>>> =
            IndexMap::new();
        message.insert("role".to_string(), Either::Left("assistant".to_string()));
        message.insert(
            "content".to_string(),
            Either::Right(vec![hashmap! {
                "type".to_string() => "text".to_string(),
                "text".to_string() => "   I am an assistant   ".to_string()
            }]),
        );
        inputs.push(message);

        let mut message: IndexMap<String, Either<String, Vec<IndexMap<String, Value>>>> =
            IndexMap::new();
        message.insert("role".to_string(), Either::Left("user".to_string()));
        message.insert(
            "content".to_string(),
            Either::Right(vec![
                hashmap! {
                    "type".to_string() => "image".to_string()
                },
                hashmap! {
                    "type".to_string() => "text".to_string(),
                    "text".to_string() => "Another question, what is this?".to_string()
                },
            ]),
        );
        inputs.push(message);

        test_with_inputs(&templates, &expected_outputs, inputs);
    }
}
