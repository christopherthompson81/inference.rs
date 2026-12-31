/// This is the lower-level manager of the cache. It manages swapping and copying the blocks and
/// actually allocates the KV cache for the CPU and GPU. It is used by the LLMEngine to execute
/// operations issued by the scheduler.
pub mod attention_backend;
/// Content-addressable block hashing for prefix caching (vLLM v1 approach).
pub mod block_hash;
/// Flat block pool with LRU free list for KV cache block management (vLLM v1 approach).
pub mod block_pool;
pub mod block_table_rows;
mod cache_engine;
mod cache_layers;
mod config;
/// Encoder output cache for multimodal models (vision/audio encoder outputs).
pub mod encoder_cache;
pub mod eviction_log;
pub mod input_metadata;
/// KV Cache Manager: high-level block allocation, prefix cache lookups, per-request tracking.
pub mod kv_cache_manager;
mod layers;
pub mod mm_prefix;
pub mod plan;
mod scales;
pub mod vulkan_qsa_cache;
#[cfg(any(test, all(feature = "cuda", target_family = "unix")))]
pub mod windowed_pool;
pub const _PAD_SLOT_ID: i64 = -1;

pub use attention_backend::AttentionBackendKind;
pub use cache_engine::{
    CacheConfig, CacheEngine, PagedCacheType, PagedKvLayout, SlidingPool, cache_activation_dtype,
    takes_quantized_cache,
};
pub use cache_layers::{
    CachePlan, KvFingerprint, KvProfile, PagedCacheLayers, plan as cache_plan,
    profile_name as kv_profile_name,
};
pub use config::{
    AuxiliaryPagedKvCacheConfig, AuxiliaryPagedLayers, HybridPagedKvCacheConfig, KvCacheLayout,
    KvCacheTopology, ModelConfigLike, ModelConfigMetadata, PerLayerKvConfig,
    PrefixPrefillAttentionFeatures, SlidingKvGroup, WindowedModelConfig, sliding_kv_group,
};
pub use inference_paged_attn::kv_quant::is_quant_cache;
use inference_tensor::{DType, Device};
pub use input_metadata::{PagedAttentionInputMetadata, PagedAttentionMeta};
pub use kv_cache_manager::KVCacheManager;
pub use layers::paged_attention::stage_vulkan_host_pages;
pub use layers::paged_attention::{as_cached, gather_quantized_kv};
pub use layers::{GatheredAttention, PagedAttention, SelectedAttention, TreeAttention};
pub use scales::{Fp8AttentionScales, load_fp8_attention_scales};

use crate::utils::memory_usage::MemoryUsage;
use tracing::info;

pub const DEFAULT_PAGED_ATTENTION_BLOCK_SIZE: usize = 32;
const GPU_RESERVE_FRACTION: f64 = 0.02;
const GPU_MIN_RESERVE_BYTES: usize = 512 * 1024 * 1024;
// the free memory a CUDA engine keeps between prompts: a share of the device, within these bounds
const CUDA_FREE_FLOOR_DIVISOR: usize = 128;
const CUDA_FREE_FLOOR_MIN_BYTES: usize = 512 * 1024 * 1024;
const CUDA_FREE_FLOOR_MAX_BYTES: usize = 2 * 1024 * 1024 * 1024;
// the freed memory a CUDA engine's pool keeps between prompts: a share of the device, within these bounds
const CUDA_WARM_CACHE_DIVISOR: usize = 128;
const CUDA_WARM_CACHE_MIN_BYTES: usize = 256 * 1024 * 1024;
const CUDA_WARM_CACHE_MAX_BYTES: usize = 1024 * 1024 * 1024;
// cold-start fallback reserve for a Vulkan iGPU before any activations have been measured
const VULKAN_ACTIVATION_RESERVE_BYTES: usize = 2 * 1024 * 1024 * 1024;
const VULKAN_RESERVE_ALIGN_BYTES: usize = 64 * 1024 * 1024;
const VULKAN_ARENA_BLOCK_BYTES: usize = 512 * 1024 * 1024;

fn vulkan_activation_reserve_bytes(
    is_discrete: bool,
    measured_hwm: usize,
    reserved: usize,
) -> usize {
    if measured_hwm > 0 {
        let with_headroom = measured_hwm
            .saturating_add(measured_hwm / 8)
            .next_multiple_of(VULKAN_RESERVE_ALIGN_BYTES);
        reserved.max(with_headroom)
    } else if !is_discrete {
        reserved.max(VULKAN_ACTIVATION_RESERVE_BYTES)
    } else {
        reserved
    }
}

fn planned_vulkan_arena_cap(
    available: usize,
    total: usize,
    kv_bytes: usize,
    reserved_bytes: usize,
) -> usize {
    let headroom = cuda_free_floor_bytes(total);
    let max_budget = available.saturating_sub(kv_bytes).saturating_sub(headroom);
    let target = reserved_bytes
        .max(VULKAN_ARENA_BLOCK_BYTES)
        .next_multiple_of(VULKAN_ARENA_BLOCK_BYTES);
    target.min(max_budget).max(VULKAN_ARENA_BLOCK_BYTES)
}

/// The device memory a cache leaves for later use on `device` when `reserved` is asked: uses the measured Vulkan
/// activation high-water mark when available, falling back to `VULKAN_ACTIVATION_RESERVE_BYTES` on a cold-start iGPU.
pub fn device_reservation_bytes(device: &Device, reserved: usize) -> usize {
    if device.is_vulkan() {
        let is_discrete = inference_tensor::vulkan::is_discrete(device);
        let measured = inference_tensor::vulkan::activation_high_water_bytes(device);
        vulkan_activation_reserve_bytes(is_discrete, measured, reserved)
    } else {
        reserved
    }
}

/// Free memory a CUDA engine keeps on a device of `total_bytes`: below it, prompts reclaim captured decode graphs.
pub fn cuda_free_floor_bytes(total_bytes: usize) -> usize {
    (total_bytes / CUDA_FREE_FLOOR_DIVISOR)
        .clamp(CUDA_FREE_FLOOR_MIN_BYTES, CUDA_FREE_FLOOR_MAX_BYTES)
}

/// Freed memory a CUDA engine's pool keeps cached between prompts on a device of `total_bytes`.
pub fn cuda_warm_cache_bytes(total_bytes: usize) -> usize {
    (total_bytes / CUDA_WARM_CACHE_DIVISOR)
        .clamp(CUDA_WARM_CACHE_MIN_BYTES, CUDA_WARM_CACHE_MAX_BYTES)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub fn device_memory_cap(available_bytes: usize, device: &Device) -> usize {
    if device.is_cpu() {
        available_bytes
    } else {
        let fractional_reserve = (available_bytes as f64 * GPU_RESERVE_FRACTION) as usize;
        let reserve = fractional_reserve
            .max(GPU_MIN_RESERVE_BYTES)
            .min(available_bytes);
        available_bytes.saturating_sub(reserve)
    }
}

pub fn block_aligned_sliding_window_start(
    full_len: usize,
    query_len: usize,
    window: usize,
    block_size: usize,
) -> usize {
    let retained_len = window
        .saturating_sub(1)
        .saturating_add(query_len)
        .min(full_len);
    ((full_len - retained_len) / block_size) * block_size
}

/// All memory counts in MB. Default for block size is 32.
#[derive(Clone, Copy, Debug)]
pub struct PagedAttentionConfig {
    pub block_size: Option<usize>,
    pub mem_gpu: MemoryGpuConfig,
    pub cache_type: PagedCacheType,
    /// Per-layer storage on top of `cache_type`; the default takes the model's profile or the general rule.
    pub cache_layers: PagedCacheLayers,
    pub serving_capacity: Option<usize>,
    /// Recurrent pool slots for prefix snapshots beyond the serving ones; `None` keeps the initial pool's spare slots.
    pub recurrent_snapshot_slots: Option<usize>,
    pub base_device_memory_reservation_bytes: usize,
    pub primary_activation_memory_reservation_bytes: usize,
    pub mapped_activation_memory_reservation_bytes: usize,
    pub recurrent_checkpoint_lanes: usize,
    pub recurrent_checkpoint_lanes_auto: bool,
    pub resolve_memory_utilization_after_load: bool,
    /// `mem_gpu` is the server's default rather than a size or share someone chose, so a loader may size it instead.
    pub default_memory: bool,
    /// Paged layers a drafter keeps after the model's own, so its context shares the target's blocks.
    pub auxiliary_layers: Option<AuxiliaryPagedLayers>,
    /// A default-sized cache must get its whole need, or the load fails (so a scheduler can make room and retry)
    pub need_floor: bool,
    /// The ISQ an MTP draft head is re-quantized to when speculative decoding attaches, after the cache is sized
    pub draft_head_isq: Option<inference_quant::IsqType>,
    /// The prompt chunk the scheduler was told to run (`--max-prefill-chunk-tokens`), which a load sizes for in place
    /// of planning one.
    pub prompt_chunk_tokens: Option<usize>,
    /// The longest image or clip the model's processor makes, which a sliding group's pool holds whole; `None` where
    /// its usual size does.
    pub longest_media_tokens: Option<usize>,
    /// The rows a speculative verify step runs a sequence (the anchor and its drafts), 1 without a proposer: the load
    /// reserves what each row past the first holds in its captured graphs.
    pub speculative_query_rows: usize,
    /// The proposer picks its depth per step, so the shallower depths' verify graphs are captured beside the full one's.
    pub speculative_auto_depth: bool,
    /// A drafter's KV windows, reserved for the sequences the recurrent pool fits rather than the requested ones.
    pub drafter_windows: Option<DrafterWindows>,
    /// The model's own attention K/V in host memory the GPU reads over the bus (CUDA, discrete Vulkan), sized to the
    /// host's memory and the model's context; only a component's layers beside them (QSA's indexer keys) stay in VRAM.
    pub kv_on_host: bool,
}

/// A drafter's KV window pool: one window per live sequence and per retained prefix, `reserved_bytes` of it already in
/// the base reservation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrafterWindows {
    pub bytes_per_window: usize,
    pub prefix_cache_capacity: usize,
    pub reserved_bytes: usize,
}

impl DrafterWindows {
    pub fn bytes(&self, serving_capacity: usize, recurrent_capacity: usize) -> usize {
        crate::kv_cache::windowed_kv_slots(
            serving_capacity,
            recurrent_capacity,
            self.prefix_cache_capacity,
        )
        .saturating_mul(self.bytes_per_window)
    }

    /// The pool's bytes past what the base reservation already holds.
    pub fn extra_bytes(&self, serving_capacity: usize, recurrent_capacity: usize) -> usize {
        self.bytes(serving_capacity, recurrent_capacity)
            .saturating_sub(self.reserved_bytes)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CacheMemoryReservations {
    pub primary_device_bytes: usize,
    pub secondary_device_bytes: usize,
    /// Weights made on the primary device after the cache (an MTP draft head), on top of every other reserve
    pub late_weight_bytes: usize,
    /// What a sliding group's pool holds, for a model with one
    pub sliding: SlidingDemand,
}

/// What a sliding group's pool must hold: the sequences served at once (`DEFAULT_SLIDING_SEQUENCES` unset), each its
/// window, a prompt chunk and a speculative verify's rows past them.
#[derive(Clone, Copy, Debug, Default)]
pub struct SlidingDemand {
    pub sequences: Option<usize>,
    pub prompt_chunk_tokens: Option<usize>,
    pub verify_rows: usize,
    pub longest_media_tokens: Option<usize>,
}

impl SlidingDemand {
    /// The pool's blocks: the sequences' own, or as many as one request holds while its longest image or clip goes in
    /// whole.
    pub fn pool_blocks(&self, window: usize, block_size: usize) -> usize {
        // shorter chunks leave the pool its size: an image or a clip goes in whole and borrows what they do not need
        let prompt_chunk = (self.prompt_chunk_tokens)
            .map_or(DEFAULT_PROMPT_CHUNK_TOKENS, |tokens| {
                tokens.max(DEFAULT_PROMPT_CHUNK_TOKENS)
            });
        let per_sequence =
            sliding_blocks_per_sequence(window, prompt_chunk, self.verify_rows, block_size);
        let media = (self.longest_media_tokens).map_or(0, |tokens| {
            sliding_blocks_per_sequence(window, tokens, 0, block_size)
        });
        // and the pool's null block
        (self.sequences() * per_sequence).max(media) + 1
    }

    fn sequences(&self) -> usize {
        self.sequences.unwrap_or(DEFAULT_SLIDING_SEQUENCES).max(1)
    }
}

/// The tokens a scheduler's prompt chunk holds unless set otherwise.
pub const DEFAULT_PROMPT_CHUNK_TOKENS: usize = 512;
/// The sequences a sliding group's pool serves at once unless the serving capacity says otherwise.
pub const DEFAULT_SLIDING_SEQUENCES: usize = 4;

/// The blocks a sequence holds in a sliding group's pool: its window, a prompt chunk being written and a verify's rows
/// past them, and one more where they straddle a block.
pub fn sliding_blocks_per_sequence(
    window: usize,
    prompt_chunk_tokens: usize,
    verify_rows: usize,
    block_size: usize,
) -> usize {
    (window + prompt_chunk_tokens + verify_rows).div_ceil(block_size) + 1
}

impl PagedAttentionConfig {
    pub fn new(
        block_size: Option<usize>,
        mem_gpu: MemoryGpuConfig,
        cache_type: PagedCacheType,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            block_size,
            mem_gpu,
            cache_type,
            cache_layers: PagedCacheLayers::default(),
            serving_capacity: None,
            recurrent_snapshot_slots: None,
            base_device_memory_reservation_bytes: 0,
            primary_activation_memory_reservation_bytes: 0,
            mapped_activation_memory_reservation_bytes: 0,
            recurrent_checkpoint_lanes: 1,
            recurrent_checkpoint_lanes_auto: false,
            resolve_memory_utilization_after_load: true,
            default_memory: false,
            auxiliary_layers: None,
            need_floor: false,
            draft_head_isq: None,
            prompt_chunk_tokens: None,
            longest_media_tokens: None,
            speculative_query_rows: 1,
            speculative_auto_depth: false,
            drafter_windows: None,
            kv_on_host: false,
        })
    }

    pub fn with_drafter_windows(mut self, windows: DrafterWindows) -> anyhow::Result<Self> {
        self = self.with_base_device_memory_reservation(windows.reserved_bytes)?;
        self.drafter_windows = Some(windows);
        Ok(self)
    }

    /// Drafter window bytes past the base reservation for `serving_capacity` sequences beside `recurrent_capacity`
    /// recurrent slots.
    pub fn drafter_window_extra_bytes(
        &self,
        serving_capacity: usize,
        recurrent_capacity: usize,
    ) -> usize {
        self.drafter_windows.map_or(0, |windows| {
            windows.extra_bytes(serving_capacity, recurrent_capacity)
        })
    }

    /// Drafter window bytes past the base reservation at the requested serving capacity.
    pub fn requested_drafter_window_extra_bytes(&self) -> usize {
        self.serving_capacity.map_or(0, |serving| {
            self.drafter_window_extra_bytes(
                serving,
                crate::kv_cache::recurrent_pool_capacity(serving, self.recurrent_snapshot_slots),
            )
        })
    }

    /// Whether a drafter reads this cache.
    pub fn drafts(&self) -> bool {
        self.speculative_query_rows > 1
    }

    pub fn with_speculative_query_rows(mut self, rows: usize) -> Self {
        self.speculative_query_rows = rows.max(1);
        self
    }

    pub fn with_speculative_auto_depth(mut self, auto_depth: bool) -> Self {
        self.speculative_auto_depth = auto_depth;
        self
    }

    pub fn with_prompt_chunk_tokens(mut self, tokens: Option<usize>) -> Self {
        self.prompt_chunk_tokens = tokens;
        self
    }

    pub fn with_auxiliary_layers(mut self, layers: AuxiliaryPagedLayers) -> Self {
        self.auxiliary_layers = Some(layers);
        self
    }

    /// The cache's layout as a model lays its own state out beside it.
    pub fn kv_layout(&self) -> PagedKvLayout {
        PagedKvLayout {
            cache_type: self.cache_type,
            block_size: self
                .block_size
                .unwrap_or(DEFAULT_PAGED_ATTENTION_BLOCK_SIZE),
            serving_capacity: self.serving_capacity,
        }
    }

    /// The model's cache config as the cache engine and the planner size it: with the auxiliary layers appended.
    pub fn cache_model_config(
        &self,
        model: std::sync::Arc<dyn ModelConfigLike + Send + Sync>,
    ) -> std::sync::Arc<dyn ModelConfigLike + Send + Sync> {
        match self.auxiliary_layers {
            Some(layers) => std::sync::Arc::new(AuxiliaryPagedKvCacheConfig::new(model, layers)),
            None => model,
        }
    }

    pub fn with_cache_layers(mut self, cache_layers: PagedCacheLayers) -> Self {
        self.cache_layers = cache_layers;
        self
    }

    pub fn with_kv_on_host(mut self, kv_on_host: bool) -> Self {
        self.kv_on_host = kv_on_host;
        self
    }

    pub fn with_serving_capacity(mut self, serving_capacity: usize) -> anyhow::Result<Self> {
        if serving_capacity == 0 {
            anyhow::bail!("paged attention serving capacity must be nonzero")
        }
        self.serving_capacity = Some(serving_capacity);
        Ok(self)
    }

    pub fn with_recurrent_snapshot_slots(mut self, slots: Option<usize>) -> Self {
        self.recurrent_snapshot_slots = slots;
        self
    }

    /// Reserves primary-device memory for components loaded after the paged cache is sized.
    pub fn with_base_device_memory_reservation(mut self, bytes: usize) -> anyhow::Result<Self> {
        self.base_device_memory_reservation_bytes = self
            .base_device_memory_reservation_bytes
            .checked_add(bytes)
            .ok_or_else(|| anyhow::anyhow!("paged attention device memory reservation overflow"))?;
        Ok(self)
    }

    pub fn with_recurrent_checkpoint_lanes(mut self, lanes: usize) -> anyhow::Result<Self> {
        if lanes == 0 {
            anyhow::bail!("recurrent checkpoint lane count must be nonzero")
        }
        self.recurrent_checkpoint_lanes = lanes;
        self.recurrent_checkpoint_lanes_auto = false;
        Ok(self)
    }

    pub fn reserve_activation_memory(
        &mut self,
        primary_device_bytes: usize,
        mapped_device_bytes: usize,
    ) {
        self.primary_activation_memory_reservation_bytes = self
            .primary_activation_memory_reservation_bytes
            .max(primary_device_bytes);
        self.mapped_activation_memory_reservation_bytes = self
            .mapped_activation_memory_reservation_bytes
            .max(mapped_device_bytes);
    }

    pub fn memory_reservations(&self) -> anyhow::Result<CacheMemoryReservations> {
        let primary_device_bytes = self
            .base_device_memory_reservation_bytes
            .checked_add(self.primary_activation_memory_reservation_bytes)
            .ok_or_else(|| anyhow::anyhow!("paged attention device memory reservation overflow"))?;
        Ok(CacheMemoryReservations {
            primary_device_bytes,
            secondary_device_bytes: self.mapped_activation_memory_reservation_bytes,
            late_weight_bytes: 0,
            sliding: self.sliding_demand(),
        })
    }

    pub fn sliding_demand(&self) -> SlidingDemand {
        SlidingDemand {
            sequences: self.serving_capacity,
            prompt_chunk_tokens: self.prompt_chunk_tokens,
            verify_rows: self.speculative_query_rows,
            longest_media_tokens: self.longest_media_tokens,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AttentionImplementation {
    Eager,
    PagedAttention,
}

#[derive(Clone, Copy, Debug)]
pub enum MemoryGpuConfig {
    MbAmount(usize),
    BestEffortMbAmount {
        target_mb: usize,
        min_mb: Option<usize>,
    },
    Utilization(f32),
    ContextSize(usize),
}

// Metal's paged kernel instantiates these; fattn's paged path needs a power of two
const SUPPORTED_BLOCK_SIZE: &[usize] = &[8, 16, 32];
/// Tokens of K/V a host K/V layer keeps in VRAM for its sparse attention's lately kept blocks.
pub const QSA_BLOCK_CACHE_TOKENS: usize = 4096 * 4;
// pinned host K/V takes at most this fraction (1 / n) of the host's free memory: pinned pages leave the page cache, which
// holds a GGUF's host-side tensors (an n-gram table) the CPU reads every step
const HOST_KV_SHARE_OF_FREE_MEMORY: usize = 2;

// Weight-loading transients freed into the stream-ordered pool are fragmented and cannot back the
// large contiguous KV tensors; return them to the driver before sizing and allocating the cache.
#[cfg(feature = "cuda")]
fn trim_cuda_mempool(device: &Device) -> inference_tensor::Result<()> {
    MemoryUsage.trim_cuda_memory_pool(device, 0)?;
    Ok(())
}

const SIZE_IN_MB: usize = 1024 * 1024;

// `$token_bytes` is a token's cache bytes as (numerator, denominator): quantized layers take fractions of a byte
macro_rules! mb_to_blocks {
    ($mb_size:expr, $token_bytes:expr, $block_size:expr) => {
        $mb_size * $token_bytes.1 / $token_bytes.0 / $block_size
    };
}

macro_rules! ctxt_to_blocks {
    ($context_len:expr, $token_bytes:expr) => {
        ($context_len * $token_bytes.0).div_ceil($token_bytes.1)
    };
}

// A value's bytes all share this denominator: 32 covers a quantized layer's K-and-V average, (2k + 1 + 2v + 1) / 32.
const VALUE_BYTES_DENOMINATOR: usize = 32;

/// Whether `device` reads a K/V kept in host memory over the bus (`--pa-kv-on-host`): CUDA, or a discrete Vulkan GPU.
pub fn maps_host_kv(device: &Device) -> bool {
    device.is_cuda() || inference_tensor::vulkan::is_discrete(device)
}

/// Whether layer `idx`'s K/V lives in host memory `device` maps, in any cache layout: the model's own layers under
/// `kv_on_host`, and those its config keeps there. The cache and everything that sizes it follow this one rule.
pub fn layer_kv_is_on_host(
    config: &dyn ModelConfigLike,
    device: &Device,
    kv_on_host: bool,
    idx: usize,
) -> bool {
    maps_host_kv(device)
        && (config.layer_kv_on_host(idx)
            || kv_on_host && idx < config.num_layers() - config.auxiliary_paged_layers())
}

/// A token's paged cache bytes in `device`'s memory over every layer, each at its own type, as (numerator,
/// denominator), for a cache under activations of `dtype`; layers in host memory are left out.
pub fn kv_bytes_per_token(
    plan: &CachePlan,
    dtype: DType,
    device: &Device,
    config: &dyn ModelConfigLike,
    kv_on_host: bool,
) -> (usize, usize) {
    kv_bytes_per_token_in(plan, dtype, device, config, |idx| {
        !layer_kv_is_on_host(config, device, kv_on_host, idx)
    })
}

/// The device memory beside a host K/V that holds the blocks a sparse attention lately gathered from it.
pub fn host_kv_block_cache_bytes(
    plan: &CachePlan,
    dtype: DType,
    device: &Device,
    config: &dyn ModelConfigLike,
    kv_on_host: bool,
) -> usize {
    if !(kv_on_host && maps_host_kv(device) && config.gathers_kept_cells()) {
        return 0;
    }
    let own_layers = config.num_layers() - config.auxiliary_paged_layers();
    let token_bytes = kv_bytes_per_token_in(plan, dtype, device, config, |idx| idx < own_layers);
    ctxt_to_blocks!(QSA_BLOCK_CACHE_TOKENS, token_bytes)
}

// As `kv_bytes_per_token`, over the layers `keep` takes.
fn kv_bytes_per_token_in(
    plan: &CachePlan,
    dtype: DType,
    device: &Device,
    config: &dyn ModelConfigLike,
    keep: impl Fn(usize) -> bool,
) -> (usize, usize) {
    let dtype = cache_engine::cache_activation_dtype(dtype, device);
    let numerator = (0..config.num_layers())
        .filter(|&idx| keep(idx))
        .filter_map(|idx| {
            let elements = config.layer_kv_cache_elements_per_token(idx)?;
            let dtype = cache_engine::layer_float_dtype(config, idx, dtype);
            let (num, den) = plan.layers.get(idx)?.bytes_per_value(dtype);
            Some(elements * num * (VALUE_BYTES_DENOMINATOR / den))
        })
        .sum();
    (numerator, VALUE_BYTES_DENOMINATOR)
}

/// What each token of a longer prompt chunk adds to a sliding group's pool for one sequence, as
/// [`kv_bytes_per_token`] counts; 0 bytes without such a pool.
pub fn sliding_kv_bytes_per_token(
    plan: &CachePlan,
    dtype: DType,
    device: &Device,
    config: &dyn ModelConfigLike,
) -> (usize, usize) {
    let group = sliding_kv_group(config).filter(|_| crate::perf_flags::sliding_pool_enabled());
    kv_bytes_per_token_in(plan, dtype, device, config, |idx| {
        group
            .as_ref()
            .is_some_and(|group| group.layers.get(idx).copied().unwrap_or(false))
    })
}

fn fit_post_load_cache_budget(
    config: MemoryGpuConfig,
    requested_mb: usize,
    available_mb: usize,
) -> anyhow::Result<usize> {
    match config {
        MemoryGpuConfig::Utilization(_) => Ok(requested_mb.min(available_mb)),
        MemoryGpuConfig::BestEffortMbAmount { min_mb, .. } => {
            let fitted_mb = requested_mb.min(available_mb);
            if let Some(minimum) = min_mb
                && fitted_mb < minimum
            {
                anyhow::bail!(
                    "PagedAttention KV cache has {available_mb} MB available, below the required best-effort minimum of {minimum} MB."
                );
            }
            Ok(fitted_mb)
        }
        MemoryGpuConfig::MbAmount(_) | MemoryGpuConfig::ContextSize(_) => {
            if requested_mb > available_mb {
                anyhow::bail!(
                    "PagedAttention KV cache requires {requested_mb} MB but only {available_mb} MB is safely available after model loading."
                );
            }
            Ok(requested_mb)
        }
    }
}

/// How a cache that finds no device memory left begins its error; load-retry logic matches on it.
pub const KV_CACHE_NOT_ENOUGH_MEMORY: &str = "not enough memory is left";

/// Memory values are in MBs or a percentage in \[0, 1\]. Specify block size or the default is 32.
///
/// `model_weight_size_in_bytes`: total model weight footprint. When provided, the per-device
/// share (divided by number of devices for tensor parallelism) is subtracted from the KV cache
/// memory budget. Pass `Some(total_model_size_in_bytes)` when calling **before** model loading
/// (e.g. during device mapping) so the KV cache estimate reflects memory that will actually
/// remain after the weights are loaded. Post-loading callers should pass `None` since
/// `get_memory_available()` already reflects the loaded model.
///
/// `max_num_tokens`: on Metal (unified memory), caps the KV cache to this many tokens.
/// Unlike CUDA with dedicated VRAM where unused memory is wasted, Metal's wired buffers
/// compete with the OS and CPU for the same physical RAM. On CUDA this is ignored.
/// If `None` on Metal, falls back to `config.max_seq_len()`.
///
/// A sliding pool made larger for the model's longest image or clip goes back to its usual size where the memory set
/// does not hold both it and that item's own context.
#[allow(clippy::too_many_arguments)]
pub fn calculate_cache_config(
    mem_gpu: MemoryGpuConfig,
    memory_reservations: CacheMemoryReservations,
    block_size: Option<usize>,
    dtype: DType,
    cache_type: PagedCacheType,
    cache_layers: &PagedCacheLayers,
    config: &dyn ModelConfigLike,
    device: &Device,
    layer_devices: &[Option<Device>],
    silent: bool,
    model_weight_size_in_bytes: Option<usize>,
    max_num_tokens: Option<usize>,
    kv_on_host: bool,
) -> anyhow::Result<CacheConfig> {
    let sized = |longest_media_tokens, silent| {
        let mut reservations = memory_reservations;
        reservations.sliding.longest_media_tokens = longest_media_tokens;
        sized_cache_config(
            mem_gpu,
            reservations,
            block_size,
            dtype,
            cache_type,
            cache_layers,
            config,
            device,
            layer_devices,
            silent,
            model_weight_size_in_bytes,
            max_num_tokens,
            kv_on_host,
        )
    };
    let media = memory_reservations.sliding.longest_media_tokens;
    if let Some(media) = media.filter(|_| sliding_kv_group(config).is_some()) {
        // no item is longer than the context asked for
        let media = match mem_gpu {
            MemoryGpuConfig::ContextSize(tokens) => media.min(tokens),
            _ => media,
        };
        let fits = |cache: &CacheConfig| cache.num_gpu_blocks * cache.block_size >= media;
        if sized(Some(media), true).as_ref().is_ok_and(fits) {
            return sized(Some(media), silent);
        }
        if !silent {
            info!(
                "No memory for a sliding-window pool that holds the longest image or clip, {media} tokens"
            );
        }
    }
    sized(None, silent)
}

// each layer's cache type, refused when the layers' types cannot be mixed or the device cannot store one
fn checked_cache_plan(
    cache_type: PagedCacheType,
    cache_layers: &PagedCacheLayers,
    config: &dyn ModelConfigLike,
    dtype: DType,
    device: &Device,
    layer_devices: &[Option<Device>],
) -> anyhow::Result<CachePlan> {
    let plan = cache_plan(cache_type, cache_layers, config);
    // the model's own layers share one element type (only quantized widths, all u8 rows, differ); a drafter's
    // auxiliary layers keep the model dtype beside them
    let own_layers = config.num_layers() - config.auxiliary_paged_layers();
    let mut distinct = Vec::new();
    for (idx, cache) in plan.layers.iter().enumerate().take(own_layers) {
        if config.layer_has_paged_kv_cache(idx) && !distinct.contains(cache) {
            distinct.push(*cache);
        }
    }
    let quantized = |cache: &PagedCacheType| matches!(cache, PagedCacheType::Quant { .. });
    if distinct.len() > 1 && !distinct.iter().all(quantized) {
        anyhow::bail!(
            "per-layer KV cache types can mix quantized widths (q2..q8) only; `{}` gives {}",
            cache_layers,
            distinct
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    for cache in distinct {
        cache
            .validate(dtype, config, device, layer_devices)
            .map_err(anyhow::Error::msg)?;
    }
    Ok(plan)
}

#[allow(clippy::too_many_arguments)]
fn sized_cache_config(
    mem_gpu: MemoryGpuConfig,
    memory_reservations: CacheMemoryReservations,
    block_size: Option<usize>,
    dtype: DType,
    cache_type: PagedCacheType,
    cache_layers: &PagedCacheLayers,
    config: &dyn ModelConfigLike,
    device: &Device,
    layer_devices: &[Option<Device>],
    silent: bool,
    model_weight_size_in_bytes: Option<usize>,
    max_num_tokens: Option<usize>,
    kv_on_host: bool,
) -> anyhow::Result<CacheConfig> {
    let dtype = cache_engine::cache_activation_dtype(dtype, device);
    let block_size = block_size.unwrap_or(DEFAULT_PAGED_ATTENTION_BLOCK_SIZE);
    if !SUPPORTED_BLOCK_SIZE.contains(&block_size) {
        anyhow::bail!("Block size must be in {SUPPORTED_BLOCK_SIZE:?}, got {block_size}");
    }
    let plan = checked_cache_plan(
        cache_type,
        cache_layers,
        config,
        dtype,
        device,
        layer_devices,
    )?;
    let model_dtype = dtype;
    let mem_gpu_requested = mem_gpu;
    if kv_on_host && !maps_host_kv(device) && !silent {
        tracing::warn!(
            "--pa-kv-on-host keeps the attention K/V in host memory on CUDA and discrete Vulkan GPUs only; on {:?} it \
             stays on the device",
            device.location()
        );
    }
    let kv_on_host = kv_on_host && maps_host_kv(device);
    let on_cpu = |idx: usize| {
        !device.is_cpu() && matches!(layer_devices.get(idx), Some(Some(layer)) if layer.is_cpu())
    };
    let on_host = |idx: usize| on_cpu(idx) || layer_kv_is_on_host(config, device, kv_on_host, idx);
    // a sliding group's layers keep their windows in a pool of their own, sized apart (one device, K/V on it)
    let one_device = layer_devices
        .iter()
        .flatten()
        .all(|d| d.location() == device.location());
    let sliding_group = sliding_kv_group(config).filter(|_| {
        crate::perf_flags::sliding_pool_enabled()
            && one_device
            && !kv_on_host
            && (0..config.num_layers()).all(|idx| !config.layer_kv_on_host(idx))
    });
    let in_group = |idx: usize| {
        sliding_group
            .as_ref()
            .is_some_and(|group| group.layers.get(idx).copied().unwrap_or(false))
    };
    let token_bytes = kv_bytes_per_token_in(&plan, dtype, device, config, |idx| {
        !on_host(idx) && !in_group(idx)
    });
    let sliding_pool = sliding_group.as_ref().map(|group| {
        let demand = memory_reservations.sliding;
        let blocks = demand.pool_blocks(group.window, block_size);
        let group_token_bytes = kv_bytes_per_token_in(&plan, dtype, device, config, in_group);
        let bytes = ctxt_to_blocks!(blocks * block_size, group_token_bytes);
        if !silent {
            info!(
                "Sliding-window layers keep their {}-token windows in a pool of their own: {blocks} blocks, {} MB, for \
                 {} sequences",
                group.window,
                bytes / SIZE_IN_MB,
                demand.sequences()
            );
        }
        (
            SlidingPool {
                blocks,
                layers: group.layers.clone(),
                window: group.window,
                verify_rows: demand.verify_rows,
            },
            bytes,
        )
    });
    let sliding_pool_bytes = sliding_pool.as_ref().map_or(0, |(_, bytes)| *bytes);
    let sliding = sliding_pool.map(|(pool, _)| pool);
    let host_token_bytes = Some(kv_bytes_per_token_in(&plan, dtype, device, config, on_host))
        .filter(|bytes| bytes.0 > 0);
    let block_cache_bytes = host_kv_block_cache_bytes(&plan, dtype, device, config, kv_on_host);
    let host_blocks = host_token_bytes
        .map(|host_token_bytes| -> anyhow::Result<usize> {
            let budget =
                MemoryUsage.query(&Device::Cpu)?.available() / HOST_KV_SHARE_OF_FREE_MEMORY;
            let blocks = mb_to_blocks!(budget, host_token_bytes, block_size);
            if !kv_on_host {
                return Ok(blocks);
            }
            // the model's window: more pinned memory than one sequence could fill only shrinks the page cache
            Ok(blocks.min(config.max_seq_len().div_ceil(block_size) + 1))
        })
        .transpose()?;
    let log_host = |blocks: usize| {
        if let Some(host_token_bytes) = host_token_bytes
            && !silent
        {
            info!(
                "Paged K/V in host memory: {} MB for {} tokens",
                ctxt_to_blocks!(blocks * block_size, host_token_bytes) / SIZE_IN_MB,
                blocks.saturating_sub(1) * block_size
            );
        }
    };
    // no layer in device memory: the host's share bounds the blocks
    if let Some(host_blocks) = host_blocks
        && token_bytes.0 == 0
    {
        log_host(host_blocks);
        return Ok(CacheConfig {
            block_size,
            num_gpu_blocks: host_blocks,
            cache_type,
            layer_types: plan.layers,
            kv_cache_group_ids: config.kv_cache_group_ids(),
            sliding: None,
        });
    }
    // no attention layer, so the blocks hold no KV: the context bounds them, not memory
    if token_bytes.0 == 0 {
        let num_gpu_blocks = config.max_seq_len().div_ceil(block_size) + 1;
        return Ok(CacheConfig {
            block_size,
            num_gpu_blocks,
            cache_type,
            layer_types: plan.layers,
            kv_cache_group_ids: config.kv_cache_group_ids(),
            sliding: None,
        });
    }
    let dtype = cache_type.to_dtype(dtype);

    let mut cache_devices = Vec::new();
    for layer_device in layer_devices {
        let candidate = layer_device.as_ref().unwrap_or(device);
        // the host's share bounds CPU layers beside a GPU
        if candidate.is_cpu() && !device.is_cpu() {
            continue;
        }
        if cache_devices
            .iter()
            .all(|existing: &&Device| existing.location() != candidate.location())
        {
            cache_devices.push(candidate);
        }
    }
    if cache_devices.is_empty() {
        cache_devices.push(device);
    }

    // Tensor-parallel devices hold an approximately equal share of the model weights.
    let num_devices = cache_devices.len();
    let model_weight_per_device_mb =
        model_weight_size_in_bytes.unwrap_or(0) / num_devices / SIZE_IN_MB;

    let mut min_mem_gpu = usize::MAX;
    let mut affine_reserved_mb = 0usize;
    let primary_device_memory_reservation_mb = memory_reservations
        .primary_device_bytes
        .div_ceil(SIZE_IN_MB);
    let secondary_device_memory_reservation_mb = memory_reservations
        .secondary_device_bytes
        .div_ceil(SIZE_IN_MB);
    let primary_device = device.location();
    for device in cache_devices {
        let reserved_bytes = if device.location() == primary_device {
            memory_reservations.primary_device_bytes
        } else {
            memory_reservations.secondary_device_bytes
        };
        let reserved_bytes = device_reservation_bytes(device, reserved_bytes);
        let reserved_bytes = if device.location() == primary_device {
            reserved_bytes
                .saturating_add(memory_reservations.late_weight_bytes)
                .saturating_add(sliding_pool_bytes)
        } else {
            reserved_bytes
        };
        // Weight loading enqueues stream-ordered frees without draining; sync so the memory
        // reading and the cache allocation right after this see the real free VRAM.
        if device.is_cuda() {
            #[cfg(feature = "cuda")]
            {
                MemoryUsage.synchronize_cuda_context(device)?;
                trim_cuda_mempool(device)?;
            }
            #[cfg(not(feature = "cuda"))]
            device.synchronize()?;
        }
        let post_load_memory = if model_weight_size_in_bytes.is_none()
            && crate::utils::memory_usage::has_dedicated_memory(device)
        {
            Some(MemoryUsage.query_for_load(device)?)
        } else {
            None
        };
        let affine_bytes = if post_load_memory.is_some() {
            inference_quant::gguf_affine_budget_bytes(device, model_dtype)
        } else {
            0
        };
        affine_reserved_mb = affine_reserved_mb.max(affine_bytes.div_ceil(SIZE_IN_MB));
        let future_reserved_bytes = reserved_bytes
            .checked_add(affine_bytes)
            .ok_or_else(|| anyhow::anyhow!("paged attention device memory reservation overflow"))?;
        let future_reserved_mb = future_reserved_bytes.div_ceil(SIZE_IN_MB);

        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
        let mut mem_gpu_mb = match mem_gpu {
            MemoryGpuConfig::MbAmount(v) => v,
            MemoryGpuConfig::BestEffortMbAmount { target_mb, min_mb } => {
                if let Some(min_mb) = min_mb
                    && target_mb < min_mb
                {
                    anyhow::bail!(
                        "Best-effort PagedAttention KV cache target {target_mb} MB is below the required minimum {min_mb} MB."
                    );
                }
                target_mb
            }
            MemoryGpuConfig::Utilization(f) => {
                let memory = match post_load_memory {
                    Some(memory) => memory,
                    None => MemoryUsage.query_for_load(device)?,
                };
                let total = memory.total() as f32 / SIZE_IN_MB as f32;
                if model_weight_size_in_bytes.is_some() {
                    // Pre-loading: compute budget from total memory and known model size.
                    (total * f - model_weight_per_device_mb as f32).max(0.0) as usize
                } else {
                    let used = (memory.total() - memory.available()) as f32 / SIZE_IN_MB as f32;
                    (total * f - used).max(0.0) as usize
                }
                .saturating_sub(future_reserved_mb)
            }
            MemoryGpuConfig::ContextSize(toks) => {
                // ContextSize is demand-driven (bytes needed for N tokens), not a memory budget, so model weight does not apply here.
                ctxt_to_blocks!(toks, token_bytes).div_ceil(SIZE_IN_MB)
            }
        };
        if let Some(memory) = post_load_memory {
            let available_mb = device_memory_cap(memory.available(), device)
                .saturating_sub(future_reserved_bytes)
                / SIZE_IN_MB;
            mem_gpu_mb = fit_post_load_cache_budget(mem_gpu, mem_gpu_mb, available_mb)?;
            if device.is_vulkan() && inference_tensor::vulkan::is_discrete(device) {
                let cap = planned_vulkan_arena_cap(
                    memory.available(),
                    memory.total(),
                    mem_gpu_mb.saturating_mul(SIZE_IN_MB),
                    future_reserved_bytes,
                );
                inference_tensor::vulkan::set_arena_cap(device, cap);
            }
        }
        min_mem_gpu = min_mem_gpu.min(mem_gpu_mb);
    }
    if affine_reserved_mb > 0 && !silent {
        info!("Reserving {affine_reserved_mb} MB per GPU for packed GGUF affine weights.");
    }
    if primary_device_memory_reservation_mb > 0 && !silent {
        info!(
            "Reserving {primary_device_memory_reservation_mb} MB on the primary device for runtime components and activations."
        );
    }
    if secondary_device_memory_reservation_mb > 0 && !silent && num_devices > 1 {
        info!(
            "Reserving {secondary_device_memory_reservation_mb} MB on each mapped device for runtime components and activations."
        );
    }

    // On Metal (unified memory), cap KV cache to what the model can actually use.
    // Unlike CUDA with dedicated VRAM where unused memory is wasted, Metal's wired
    // buffers compete with the OS and CPU for the same physical RAM.
    // On CUDA, all available memory is used for maximum request concurrency (vLLM approach).
    let mut mem_gpu = min_mem_gpu;
    if device.is_metal() {
        let max_tokens = max_num_tokens.unwrap_or(config.max_seq_len());
        let mem_for_tokens = ctxt_to_blocks!(max_tokens, token_bytes).div_ceil(SIZE_IN_MB);
        if mem_for_tokens < mem_gpu {
            if !silent {
                info!(
                    "Metal: capping KV cache from {} MB to {} MB ({} tokens).",
                    mem_gpu, mem_for_tokens, max_tokens
                );
            }
            mem_gpu = mem_for_tokens;
        }
    }

    // a host K/V that a sparse attention gathers keeps its lately kept blocks in VRAM, out of a budget the memory set
    // (a context-sized cache asks for its tokens alone)
    if !matches!(mem_gpu_requested, MemoryGpuConfig::ContextSize(_)) {
        mem_gpu = mem_gpu.saturating_sub(block_cache_bytes.div_ceil(SIZE_IN_MB));
    }
    let mut num_gpu_blocks = mb_to_blocks!(mem_gpu * SIZE_IN_MB, token_bytes, block_size)
        .min(host_blocks.unwrap_or(usize::MAX));
    if let MemoryGpuConfig::ContextSize(toks) = mem_gpu_requested {
        // +1 for the reserved/watermark block so `max_model_len` still holds at least `toks`
        num_gpu_blocks = num_gpu_blocks.min(toks.div_ceil(block_size) + 1);
    }
    if num_gpu_blocks == 0 {
        let offload = if device.is_cuda() {
            "let MoE experts or the attention K/V live in host memory (`--moe-expert-cache`, `--pa-kv-on-host`)"
        } else if inference_tensor::vulkan::is_discrete(device) {
            "let a GGUF's MoE experts or the attention K/V live in host memory (`--moe-expert-cache`, `--pa-kv-on-host`)"
        } else if device.is_vulkan() {
            "let a GGUF's MoE experts live in host memory (`--moe-expert-cache`; the attention K/V stays on this device)"
        } else {
            "use a CUDA or Vulkan device, where MoE experts can live in host memory (on this device every weight and \
             the K/V stay on it)"
        };
        anyhow::bail!(
            "{KV_CACHE_NOT_ENOUGH_MEMORY} for the KV cache on {:?} after the weights ({mem_gpu} MB available for it). \
             Load a smaller quantization, shorten the context (`--pa-context-len`), or {offload}.",
            device.location()
        );
    }

    log_host(num_gpu_blocks);
    if !silent {
        let available_context_tokens = num_gpu_blocks.saturating_sub(1) * block_size;
        info!("Allocating {mem_gpu} MB for PagedAttention KV cache per GPU");
        info!(
            "PagedAttention KV cache type is {} ({dtype:?})",
            plan.source
        );
        info!(
            "Using PagedAttention with block size {block_size} and {num_gpu_blocks} GPU blocks: available context length is {available_context_tokens} tokens"
        );
    }
    Ok(CacheConfig {
        block_size,
        num_gpu_blocks,
        cache_type,
        layer_types: plan.layers,
        kv_cache_group_ids: config.kv_cache_group_ids(),
        sliding,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        MemoryGpuConfig, PagedAttentionConfig, PagedCacheType, block_aligned_sliding_window_start,
        fit_post_load_cache_budget, planned_vulkan_arena_cap, vulkan_activation_reserve_bytes,
    };

    #[test]
    fn vulkan_measured_reserve_and_arena_cap_respect_headroom() {
        const MIB: usize = 1024 * 1024;
        // cold-start iGPU falls back to 2 GiB; discrete keeps requested reserve
        assert_eq!(
            vulkan_activation_reserve_bytes(false, 0, 512 * MIB),
            2048 * MIB
        );
        assert_eq!(
            vulkan_activation_reserve_bytes(true, 0, 512 * MIB),
            512 * MIB
        );
        // measured high-water mark adds 12.5% headroom aligned to 64 MiB
        assert_eq!(
            vulkan_activation_reserve_bytes(false, 1024 * MIB, 512 * MIB),
            1152 * MIB
        );
        // arena cap stays within planned activation budget and leaves CUDA-equivalent free floor
        let cap = planned_vulkan_arena_cap(8192 * MIB, 24576 * MIB, 4096 * MIB, 2000 * MIB);
        assert_eq!(cap, 2048 * MIB);
        // when remaining headroom after KV + free floor is tighter, cap clamps to it (min 1 block)
        let tight = planned_vulkan_arena_cap(4096 * MIB, 24576 * MIB, 3072 * MIB, 2000 * MIB);
        assert_eq!(tight, 512 * MIB);
    }

    #[test]
    fn sliding_window_retains_prior_window_and_whole_query() {
        assert_eq!(block_aligned_sliding_window_start(100, 1, 4, 32), 96);
        assert_eq!(block_aligned_sliding_window_start(100, 10, 4, 32), 64);
        assert_eq!(block_aligned_sliding_window_start(8, 8, 4, 32), 0);

        for full_len in 1..130 {
            for query_len in 1..=full_len {
                for window in [1, 2, 4, 31, 32, 33, 128] {
                    let start = block_aligned_sliding_window_start(full_len, query_len, window, 32);
                    let required_start =
                        full_len.saturating_sub(window.saturating_sub(1).saturating_add(query_len));
                    assert!(start <= required_start);
                    assert!(required_start - start < 32);
                }
            }
        }
    }

    // what the cache is built at, which the device map and the default cache's size must count too
    #[cfg(feature = "vulkan")]
    #[test]
    fn a_vulkan_cache_under_f32_activations_is_sized_as_f16() {
        use super::{
            KvCacheLayout, ModelConfigMetadata, PagedCacheLayers, cache_plan, kv_bytes_per_token,
        };
        use inference_tensor::{DType, Device};
        let Ok(vk) = Device::new_vulkan(0) else {
            return;
        };
        let model = ModelConfigMetadata {
            max_seq_len: 4096,
            num_layers: 2,
            hidden_size: 256,
            num_kv_heads: 2,
            num_attn_heads: 4,
            sliding_window: None,
            k_head_dim: 64,
            v_head_dim: 64,
            kv_cache_layout: KvCacheLayout::Standard,
        };
        let plan = cache_plan(PagedCacheType::Auto, &PagedCacheLayers::default(), &model);
        assert_eq!(
            kv_bytes_per_token(&plan, DType::F32, &vk, &model, false),
            kv_bytes_per_token(&plan, DType::F16, &Device::Cpu, &model, false)
        );
        let (bytes, denominator) = kv_bytes_per_token(&plan, DType::F32, &vk, &model, false);
        assert_eq!(
            bytes,
            2 * 2 * (64 + 64) * DType::F16.size_in_bytes() * denominator
        );
    }

    #[cfg(feature = "metal")]
    #[test]
    fn a_metal_cache_holds_a_context_of_a_partial_mib() -> anyhow::Result<()> {
        use super::{
            CacheMemoryReservations, KvCacheLayout, ModelConfigMetadata, PagedCacheLayers,
            calculate_cache_config,
        };
        use inference_tensor::{DType, Device};
        const BLOCK: usize = 32;
        const BUDGET_MB: usize = 64;
        let metal = Device::new_metal(0)?;
        // 128 bytes a token: 0.5 and 1.5 MiB
        for tokens in [4096, 12288] {
            let model = ModelConfigMetadata {
                max_seq_len: tokens,
                num_layers: 1,
                hidden_size: 32,
                num_kv_heads: 1,
                num_attn_heads: 2,
                sliding_window: None,
                k_head_dim: 16,
                v_head_dim: 16,
                kv_cache_layout: KvCacheLayout::Standard,
            };
            let cache = calculate_cache_config(
                MemoryGpuConfig::MbAmount(BUDGET_MB),
                CacheMemoryReservations::default(),
                Some(BLOCK),
                DType::F32,
                PagedCacheType::Auto,
                &PagedCacheLayers::default(),
                &model,
                &metal,
                &[],
                true,
                None,
                None,
                false,
            )?;
            let held = (cache.num_gpu_blocks - 1) * BLOCK;
            assert!(held >= tokens, "{held} of {tokens} tokens");
            assert!(held < 3 * tokens, "{held} tokens for {tokens}");
        }
        Ok(())
    }

    #[test]
    fn base_device_reservation_rejects_additive_overflow() -> anyhow::Result<()> {
        let config = PagedAttentionConfig::new(
            Some(32),
            MemoryGpuConfig::MbAmount(1),
            PagedCacheType::Auto,
        )?
        .with_base_device_memory_reservation(usize::MAX)?;

        let error = config
            .with_base_device_memory_reservation(1)
            .expect_err("reservation addition should overflow");
        assert!(
            error
                .to_string()
                .contains("paged attention device memory reservation overflow")
        );
        Ok(())
    }

    #[test]
    fn recurrent_checkpoint_lanes_default_to_one_fixed_lane() -> anyhow::Result<()> {
        let config = PagedAttentionConfig::new(
            Some(32),
            MemoryGpuConfig::MbAmount(1),
            PagedCacheType::Auto,
        )?;
        assert_eq!(config.recurrent_checkpoint_lanes, 1);
        assert!(!config.recurrent_checkpoint_lanes_auto);
        Ok(())
    }

    #[test]
    fn activation_reservation_is_idempotent_and_device_specific() -> anyhow::Result<()> {
        let mut config = PagedAttentionConfig::new(
            Some(32),
            MemoryGpuConfig::Utilization(0.85),
            PagedCacheType::Auto,
        )?
        .with_base_device_memory_reservation(4 * 1024 * 1024 * 1024)?;
        config.reserve_activation_memory(512 * 1024 * 1024, 256 * 1024 * 1024);
        config.reserve_activation_memory(256 * 1024 * 1024, 128 * 1024 * 1024);

        let reservations = config.memory_reservations()?;
        assert_eq!(
            reservations.primary_device_bytes,
            4 * 1024 * 1024 * 1024 + 512 * 1024 * 1024
        );
        assert_eq!(reservations.secondary_device_bytes, 256 * 1024 * 1024);
        Ok(())
    }

    #[test]
    fn post_load_cache_budget_preserves_memory_mode_semantics() -> anyhow::Result<()> {
        assert_eq!(
            fit_post_load_cache_budget(MemoryGpuConfig::Utilization(0.85), 40_000, 35_000)?,
            35_000
        );
        assert_eq!(
            fit_post_load_cache_budget(
                MemoryGpuConfig::BestEffortMbAmount {
                    target_mb: 40_000,
                    min_mb: Some(30_000),
                },
                40_000,
                35_000,
            )?,
            35_000
        );
        assert!(
            fit_post_load_cache_budget(
                MemoryGpuConfig::BestEffortMbAmount {
                    target_mb: 40_000,
                    min_mb: Some(36_000),
                },
                40_000,
                35_000,
            )
            .is_err()
        );
        assert!(
            fit_post_load_cache_budget(MemoryGpuConfig::MbAmount(40_000), 40_000, 35_000,).is_err()
        );
        assert!(
            fit_post_load_cache_budget(MemoryGpuConfig::ContextSize(131_072), 40_000, 35_000,)
                .is_err()
        );
        Ok(())
    }
}
