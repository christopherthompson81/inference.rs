use std::{
    str::FromStr,
    sync::{Mutex, MutexGuard},
};

use inference_tensor::{DType, Device, Result, Tensor};
use serde::{Deserialize, Serialize};

use super::config::{KvCacheLayout, ModelConfigLike};
#[cfg(all(feature = "cuda", target_family = "unix"))]
use crate::flashinfer::{Fa3PrefillWorkspaceRegistration, register_fa3_prefill_caches};

#[cfg(all(feature = "cuda", target_family = "unix"))]
const FP8_CACHE_MIN_COMPUTE_MAJOR: usize = 8;

#[cfg(all(feature = "cuda", target_family = "unix"))]
fn cuda_supports_fp8(device: &Device) -> bool {
    if !inference_paged_attn::USE_FP8 {
        return false;
    }
    let Device::Cuda(cuda) = device else {
        return false;
    };
    cuda.compute_major() >= FP8_CACHE_MIN_COMPUTE_MAJOR
}

/// The paged KV cache's storage: the activation dtype, fp8 e4m3, or K and V quantized to `k`/`v` bits per value
/// (`inference_paged_attn::kv_quant`). Written as `auto`, `none`, `f8e4m3`, `q4` (both 4 bits) or `q8/q4` (K/V).
/// `auto` lets the loader quantize a cache that buys GPU room for offloaded MoE experts; `none` keeps the activation
/// dtype regardless.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PagedCacheType {
    #[default]
    Auto,
    Unquantized,
    F8E4M3,
    Quant {
        k: u32,
        v: u32,
    },
    /// NVFP4 K and V (`kv_quant`'s NVFP4 rows): the format Qwen4 is trained for, at a q4 cache's size.
    Nvfp4,
}

/// A load's paged cache as a model lays its own state out beside it: the cache type and the tokens a block holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagedKvLayout {
    pub cache_type: PagedCacheType,
    pub block_size: usize,
    /// The sequences served at once, where planned: a drafter sizes its per-sequence state by it.
    pub serving_capacity: Option<usize>,
}

const QUANT_PREFIX: char = 'q';
const KV_SEPARATOR: char = '/';

/// The activation dtype an unquantized cache takes its element type from: Vulkan's f32 and bf16 activations keep the
/// cache in f16 (its attention kernels read f16 caches), half an f32 context, as do CUDA's f32 ones for a model with
/// residual activations (in their scope: its prompts run on fattn, which reads half caches; other f32 models' paths
/// read an f32 cache), and the CPU's where the plain cache is f16 too.
pub fn cache_activation_dtype(act_dtype: DType, device: &Device) -> DType {
    let cpu_half = || !inference_tensor::quantized::cpu_exact() && crate::kv_cache::cpu_kv_f16();
    let half = device.is_vulkan()
        || device.is_cpu() && act_dtype == DType::F32 && cpu_half()
        || device.is_cuda() && inference_tensor::residual::residual_activations();
    if half && act_dtype == DType::F32 || device.is_vulkan() && act_dtype == DType::BF16 {
        DType::F16
    } else {
        act_dtype
    }
}

impl PagedCacheType {
    /// The element type of the K and V cache tensors; quantized caches are rows of bytes.
    pub fn to_dtype(&self, act_dtype: DType) -> DType {
        match self {
            PagedCacheType::F8E4M3 => DType::F8E4M3,
            PagedCacheType::Quant { .. } => DType::U8,
            PagedCacheType::Nvfp4 => inference_paged_attn::kv_quant::NVFP4_CACHE_DTYPE,
            PagedCacheType::Auto | PagedCacheType::Unquantized => act_dtype,
        }
    }

    /// A cached row of `head_dim` values as an HND cache stores it: its element type and length; `None` for K and
    /// V of different widths.
    pub fn row_shape(&self, head_dim: usize, act_dtype: DType) -> Option<(DType, usize)> {
        match *self {
            PagedCacheType::Quant { k, v } if k == v => Some((
                DType::U8,
                inference_paged_attn::kv_quant::row_bytes(head_dim, k),
            )),
            PagedCacheType::Quant { .. } => None,
            PagedCacheType::Nvfp4 => Some((
                inference_paged_attn::kv_quant::NVFP4_CACHE_DTYPE,
                inference_paged_attn::kv_quant::nvfp4_row_bytes(head_dim) / 2,
            )),
            _ => Some((self.to_dtype(act_dtype), head_dim)),
        }
    }

    /// Bytes a cached value takes, as `numerator / denominator`, over K and V together: quantized K and V hold the
    /// same number of values (an HND cache), each with its share of the group scales.
    pub fn bytes_per_value(&self, act_dtype: DType) -> (usize, usize) {
        match self {
            PagedCacheType::Quant { k, v } => {
                // kv_quant::bytes_per_value(b) is (2b + 1) / 16; averaged over K and V
                ((2 * *k + 1 + 2 * *v + 1) as usize, 32)
            }
            // half a byte a value and a scale byte a group of 16, a 4-bit cache's 9/16
            PagedCacheType::Nvfp4 => (18, 32),
            other => (other.to_dtype(act_dtype).size_in_bytes(), 1),
        }
    }

    pub fn validate(
        &self,
        act_dtype: DType,
        model_config: &dyn ModelConfigLike,
        device: &Device,
        layer_devices: &[Option<Device>],
    ) -> std::result::Result<(), String> {
        match self {
            Self::Auto | Self::Unquantized => Ok(()),
            Self::F8E4M3 => validate_fp8(act_dtype, model_config, device, layer_devices),
            Self::Quant { k, v } => {
                validate_quant(*k, *v, act_dtype, model_config, device, layer_devices)
            }
            Self::Nvfp4 => validate_quant(4, 4, act_dtype, model_config, device, layer_devices),
        }
    }
}

fn validate_fp8(
    act_dtype: DType,
    model_config: &dyn ModelConfigLike,
    device: &Device,
    layer_devices: &[Option<Device>],
) -> std::result::Result<(), String> {
    if !matches!(act_dtype, DType::F16 | DType::BF16 | DType::F32) {
        return Err(format!(
            "FP8 KV cache requires f16, bf16, or f32 activations, got {act_dtype:?}"
        ));
    }

    for layer_idx in 0..model_config.num_layers() {
        if !model_config.layer_has_paged_kv_cache(layer_idx) {
            continue;
        }
        if matches!(
            model_config.kv_cache_layout_for_layer(layer_idx),
            KvCacheLayout::Mla { .. }
        ) {
            return Err(format!(
                "FP8 KV cache is not supported for MLA layer {layer_idx}"
            ));
        }
        let layer_device = layer_devices
            .get(layer_idx)
            .and_then(Option::as_ref)
            .unwrap_or(device);
        if layer_device.is_cuda() {
            #[cfg(all(feature = "cuda", target_family = "unix"))]
            if !cuda_supports_fp8(layer_device) {
                return Err(
                    "FP8 KV cache requires CUDA compute capability 8.0 or newer and a matching CUDA build"
                        .to_string(),
                );
            }
            #[cfg(not(all(feature = "cuda", target_family = "unix")))]
            return Err("FP8 KV cache requires the CUDA paged-attention backend".to_string());
        } else if layer_device.is_metal() {
            #[cfg(not(feature = "metal"))]
            return Err("FP8 KV cache requires the Metal paged-attention backend".to_string());
        } else {
            return Err(format!(
                "FP8 KV cache is only supported on CUDA or Metal, got {layer_device:?} for layer {layer_idx}"
            ));
        }
    }
    Ok(())
}

// Quantized caches are read by fattn's paged mma kernel or dequantized by a gather (CUDA, the HND layout), or by
// Vulkan's paged kernels; either way, equal K and V head dims the row format takes.
fn validate_quant(
    k_bits: u32,
    v_bits: u32,
    act_dtype: DType,
    model_config: &dyn ModelConfigLike,
    device: &Device,
    layer_devices: &[Option<Device>],
) -> std::result::Result<(), String> {
    use inference_paged_attn::kv_quant;
    let bits = kv_quant::MIN_BITS..=kv_quant::MAX_BITS;
    if !bits.contains(&k_bits) || !bits.contains(&v_bits) {
        return Err(format!(
            "a quantized KV cache takes {}..{} bits for K and V, got q{k_bits}/q{v_bits}",
            kv_quant::MIN_BITS,
            kv_quant::MAX_BITS
        ));
    }
    if !matches!(act_dtype, DType::F16 | DType::BF16 | DType::F32) {
        return Err(format!(
            "a quantized KV cache requires f16, bf16, or f32 activations, got {act_dtype:?}"
        ));
    }
    for layer_idx in quantized_layers(model_config) {
        if !model_config.layer_has_paged_kv_cache(layer_idx) {
            continue;
        }
        let layer_device = layer_devices
            .get(layer_idx)
            .and_then(Option::as_ref)
            .unwrap_or(device);
        let head_dim = model_config.k_head_dim_for_layer(layer_idx);
        if layer_device.is_vulkan() || layer_device.is_cpu() {
            if head_dim < model_config.v_head_dim_for_layer(layer_idx) {
                return Err(format!(
                    "a quantized KV cache needs V head dims no wider than K's; layer {layer_idx} differs"
                ));
            }
        } else {
            validate_cuda_quant_layer(model_config, layer_device, layer_idx)?;
        }
        if !head_dim.is_multiple_of(kv_quant::HEAD_DIM_MULTIPLE) {
            return Err(format!(
                "a quantized KV cache needs head dims that are a multiple of {}, layer {layer_idx} has {head_dim}",
                kv_quant::HEAD_DIM_MULTIPLE
            ));
        }
    }
    Ok(())
}

// The layers a quantized cache stores so: auxiliary ones keep the model dtype unless their owner reads the model's q8
fn quantized_layers(model: &dyn ModelConfigLike) -> impl Iterator<Item = usize> {
    let own_layers = model.num_layers() - model.auxiliary_paged_layers();
    (0..model.num_layers())
        .filter(move |&layer| layer < own_layers || model.auxiliary_layer_on_fattn(layer))
}

/// The float type of `layer_idx`'s cache under activations of `act_dtype`, itself from [`cache_activation_dtype`].
pub(super) fn layer_float_dtype(
    model: &dyn ModelConfigLike,
    layer_idx: usize,
    act_dtype: DType,
) -> DType {
    match act_dtype {
        DType::F32 if model.auxiliary_layer_on_fattn(layer_idx) => DType::F16,
        _ => act_dtype,
    }
}

/// Whether a model's K/V fits the quantized formats: an MLA latent cache does not, nor do head dims they do not divide.
pub fn takes_quantized_cache(model: &dyn ModelConfigLike) -> bool {
    quantized_layers(model).all(|layer| {
        !matches!(
            model.kv_cache_layout_for_layer(layer),
            KvCacheLayout::Mla { .. }
        ) && (!model.layer_has_paged_kv_cache(layer)
            || model
                .k_head_dim_for_layer(layer)
                .is_multiple_of(inference_paged_attn::kv_quant::HEAD_DIM_MULTIPLE))
    })
}

#[cfg(not(all(feature = "cuda", target_family = "unix")))]
fn validate_cuda_quant_layer(
    _model_config: &dyn ModelConfigLike,
    layer_device: &Device,
    layer_idx: usize,
) -> std::result::Result<(), String> {
    Err(format!(
        "a quantized KV cache requires the CPU, CUDA or Vulkan paged-attention backend, got {layer_device:?} for layer {layer_idx}"
    ))
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
fn validate_cuda_quant_layer(
    model_config: &dyn ModelConfigLike,
    layer_device: &Device,
    layer_idx: usize,
) -> std::result::Result<(), String> {
    if !layer_device.is_cuda() {
        return Err(format!(
            "a quantized KV cache is only supported on the CPU, CUDA or Vulkan, got {layer_device:?} for layer {layer_idx}"
        ));
    }
    if !inference_fattn::mma_available() {
        return Err(
            "a quantized KV cache needs fattn's mma kernel (Turing or newer on every visible GPU)"
                .to_string(),
        );
    }
    let layout = model_config.kv_cache_layout_for_layer(layer_idx);
    if !matches!(layout, KvCacheLayout::FlashInferHnd)
        || model_config.k_head_dim_for_layer(layer_idx)
            < model_config.v_head_dim_for_layer(layer_idx)
    {
        return Err(format!(
            "a quantized KV cache needs V head dims no wider than K's in the HND cache layout; layer {layer_idx} uses {layout:?}"
        ));
    }
    Ok(())
}

impl FromStr for PagedCacheType {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        let quant_bits = |part: &str| {
            part.strip_prefix(QUANT_PREFIX)
                .and_then(|bits| bits.parse::<u32>().ok())
                .filter(|bits| {
                    (inference_paged_attn::kv_quant::MIN_BITS
                        ..=inference_paged_attn::kv_quant::MAX_BITS)
                        .contains(bits)
                })
        };
        match s {
            "auto" => Ok(Self::Auto),
            "none" => Ok(Self::Unquantized),
            "f8e4m3" => Ok(Self::F8E4M3),
            "nvfp4" => Ok(Self::Nvfp4),
            other => {
                let (k, v) = other.split_once(KV_SEPARATOR).unwrap_or((other, other));
                match (quant_bits(k), quant_bits(v)) {
                    (Some(k), Some(v)) => Ok(Self::Quant { k, v }),
                    _ => Err(format!(
                        "unexpected KV cache type `{other}`: expected `auto`, `none`, `f8e4m3`, `nvfp4`, `q2`..`q8`, or `qK/qV` (K/V bits)"
                    )),
                }
            }
        }
    }
}

impl std::fmt::Display for PagedCacheType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Unquantized => f.write_str("none"),
            Self::F8E4M3 => f.write_str("f8e4m3"),
            Self::Nvfp4 => f.write_str("nvfp4"),
            Self::Quant { k, v } if k == v => write!(f, "{QUANT_PREFIX}{k}"),
            Self::Quant { k, v } => write!(f, "{QUANT_PREFIX}{k}{KV_SEPARATOR}{QUANT_PREFIX}{v}"),
        }
    }
}

impl Serialize for PagedCacheType {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

inference_json::via_serde!(PagedCacheType);

impl<'de> Deserialize<'de> for PagedCacheType {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        String::deserialize(deserializer)?
            .parse()
            .map_err(serde::de::Error::custom)
    }
}

#[cfg(feature = "utoipa")]
impl utoipa::PartialSchema for PagedCacheType {
    fn schema() -> utoipa::openapi::RefOr<utoipa::openapi::schema::Schema> {
        use utoipa::openapi::{ObjectBuilder, RefOr, Schema, Type, schema::SchemaType};

        RefOr::T(Schema::Object(
            ObjectBuilder::new()
                .schema_type(SchemaType::Type(Type::String))
                .description(Some(
                    "KV cache storage: `auto` (the activation dtype, or a quantized cache where that buys GPU room for offloaded MoE experts), `none` (the activation dtype), `f8e4m3`, `nvfp4` (the format Qwen4 is trained for), `q2`..`q8` (K and V bits), or `qK/qV`.",
                ))
                .build(),
        ))
    }
}

#[cfg(feature = "utoipa")]
impl utoipa::ToSchema for PagedCacheType {}

#[derive(Clone, Debug)]
pub struct CacheConfig {
    pub block_size: usize,
    /// The whole-context layers' blocks (every paged layer's, without a sliding pool).
    pub num_gpu_blocks: usize,
    /// The windowed layers' own pool, for a model with a sliding group ([`super::sliding_kv_group`]).
    pub sliding: Option<SlidingPool>,
    pub cache_type: PagedCacheType,
    /// Each layer's own storage (`cache_layers::plan`); a layer past its end stores `cache_type`.
    pub layer_types: Vec<PagedCacheType>,
    pub kv_cache_group_ids: Vec<u32>,
}

/// A sliding group's pool: its block count, per layer whether the layer stores into it, its layers' window and the
/// verify rows a sequence keeps past it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlidingPool {
    pub blocks: usize,
    pub layers: Vec<bool>,
    pub window: usize,
    pub verify_rows: usize,
}

impl SlidingPool {
    /// The blocks each sequence keeps in the pool when its prompt chunks hold `prompt_chunk_tokens`.
    pub fn keep_blocks(&self, prompt_chunk_tokens: usize, block_size: usize) -> usize {
        super::sliding_blocks_per_sequence(
            self.window,
            prompt_chunk_tokens,
            self.verify_rows,
            block_size,
        )
    }
}

impl CacheConfig {
    /// The most tokens one sequence can hold: every block but the pool's reserved one, as the scheduler admits.
    pub fn token_capacity(&self) -> usize {
        self.num_gpu_blocks.saturating_sub(1) * self.block_size
    }

    /// What layer `layer_idx` stores.
    pub fn layer_type(&self, layer_idx: usize) -> PagedCacheType {
        self.layer_types
            .get(layer_idx)
            .copied()
            .unwrap_or(self.cache_type)
    }
}

pub type KVCache = (Tensor, Tensor);

// what the registries that find a cache by its tensors hold of it
#[derive(Default)]
struct Registrations {
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    _fa3_prefill_workspaces: Option<Fa3PrefillWorkspaceRegistration>,
    // the host K/V layers' caches of QSA's kept blocks, found through their K caches
    #[cfg(feature = "cuda")]
    _qsa_block_caches: Option<crate::cuda::qsa_cache::QsaBlockCacheRegistration>,
    _vulkan_qsa_block_caches: Option<crate::paged_attention::vulkan_qsa_cache::Registration>,
    fa3_prefill_num_sm_by_layer: Vec<Option<usize>>,
}

pub struct CacheEngine {
    registrations: Mutex<Registrations>,
    gpu_cache: Mutex<Vec<KVCache>>,
    cache_config: Mutex<CacheConfig>,
    dtype: DType,
    device: Device,
    layer_devices: Vec<Option<Device>>,
    kv_on_host: bool,
}

impl CacheEngine {
    /// `kv_on_host`: the model's own layers' K/V in host memory a CUDA or discrete Vulkan `device` maps; the layers
    /// after them (a component's, such as QSA's indexer keys) stay in device memory.
    pub fn new(
        model_config: &dyn ModelConfigLike,
        cache_config: &CacheConfig,
        dtype: DType,
        device: &Device,
        layer_devices: Vec<Option<Device>>,
        kv_on_host: bool,
    ) -> Result<Self> {
        let dtype = cache_activation_dtype(dtype, device);
        cache_config
            .cache_type
            .validate(dtype, model_config, device, &layer_devices)
            .map_err(inference_tensor::Error::msg)?;
        let engine = Self {
            registrations: Mutex::default(),
            gpu_cache: Mutex::default(),
            cache_config: Mutex::new(cache_config.clone()),
            dtype,
            device: device.clone(),
            layer_devices,
            kv_on_host,
        };
        engine.allocate(model_config, cache_config)?;
        Ok(engine)
    }

    fn allocate(
        &self,
        model_config: &dyn ModelConfigLike,
        cache_config: &CacheConfig,
    ) -> Result<()> {
        // the caches this one replaces leave the device first
        *self
            .registrations
            .lock()
            .expect("KV registrations poisoned") = Registrations::default();
        self.get_kv_cache().clear();
        let gpu_cache = Self::allocate_gpu_cache(
            model_config,
            cache_config,
            self.dtype,
            &self.device,
            &self.layer_devices,
            self.kv_on_host,
        )?;
        let registrations = self.register(model_config, cache_config, &gpu_cache)?;
        *self
            .registrations
            .lock()
            .expect("KV registrations poisoned") = registrations;
        *self.get_kv_cache() = gpu_cache;
        Ok(())
    }

    fn register(
        &self,
        model_config: &dyn ModelConfigLike,
        cache_config: &CacheConfig,
        gpu_cache: &[KVCache],
    ) -> Result<Registrations> {
        let gathered = self.kv_on_host && model_config.gathers_kept_cells();
        let own_caches = || {
            let own_layers = model_config.num_layers() - model_config.auxiliary_paged_layers();
            gpu_cache
                .iter()
                .take(own_layers)
                .enumerate()
                .filter(|(idx, _)| model_config.layer_has_paged_kv_cache(*idx))
                .map(|(_, cache)| cache)
                .collect::<Vec<_>>()
        };
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        let fa3_prefill_num_sm_by_layer =
            Self::fa3_prefill_cache_coverage(model_config, cache_config, gpu_cache)?;
        #[cfg(not(all(feature = "cuda", target_family = "unix")))]
        let fa3_prefill_num_sm_by_layer = {
            let _ = cache_config;
            vec![None; model_config.num_layers()]
        };
        Ok(Registrations {
            #[cfg(all(feature = "cuda", target_family = "unix"))]
            _fa3_prefill_workspaces: Some(register_fa3_prefill_caches(gpu_cache)?),
            #[cfg(feature = "cuda")]
            _qsa_block_caches: (gathered && self.device.is_cuda())
                .then(|| crate::cuda::qsa_cache::register(&own_caches()))
                .transpose()?,
            _vulkan_qsa_block_caches: (gathered
                && inference_tensor::vulkan::is_discrete(&self.device))
            .then(|| crate::paged_attention::vulkan_qsa_cache::register(&own_caches()))
            .transpose()?,
            fa3_prefill_num_sm_by_layer,
        })
    }

    /// Stores each layer's K/V as `layers` say over the base type the cache was made with, in as many blocks as before
    /// and emptied: no sequence may hold blocks. The former cache is made again when the new one does not fit.
    pub fn set_layer_types(
        &self,
        model_config: &dyn ModelConfigLike,
        layers: &super::PagedCacheLayers,
    ) -> anyhow::Result<()> {
        let former = self.config();
        let plan = super::checked_cache_plan(
            former.cache_type,
            layers,
            model_config,
            self.dtype,
            &self.device,
            &self.layer_devices,
        )?;
        let config = CacheConfig {
            layer_types: plan.layers,
            ..former.clone()
        };
        if let Err(error) = self.allocate(model_config, &config) {
            self.allocate(model_config, &former)?;
            return Err(error.into());
        }
        *self.cache_config.lock().expect("KV config poisoned") = config;
        Ok(())
    }

    /// The configuration the caches are allocated by now.
    pub fn config(&self) -> CacheConfig {
        self.cache_config
            .lock()
            .expect("KV config poisoned")
            .clone()
    }

    pub fn fa3_prefill_num_sm_by_layer(&self) -> Vec<Option<usize>> {
        self.registrations
            .lock()
            .expect("KV registrations poisoned")
            .fa3_prefill_num_sm_by_layer
            .clone()
    }

    pub fn get_kv_cache(&self) -> MutexGuard<'_, Vec<KVCache>> {
        // Use blocking lock instead of busy-wait spin loop to avoid CPU waste
        // and potential thread starvation issues
        self.gpu_cache.lock().expect("KV cache mutex was poisoned")
    }

    fn allocate_gpu_cache(
        model_config: &dyn ModelConfigLike,
        cache_config: &CacheConfig,
        model_dtype: DType,
        device: &Device,
        layer_devices: &[Option<Device>],
        kv_on_host: bool,
    ) -> Result<Vec<KVCache>> {
        let mut gpu_cache = Vec::new();

        for (layer_idx, device) in layer_devices
            .iter()
            .take(model_config.num_layers())
            .map(|x| x.as_ref().unwrap_or(device))
            .enumerate()
        {
            // a drafter's auxiliary layers keep the model dtype beside a quantized cache
            let dtype = layer_float_dtype(model_config, layer_idx, model_dtype);
            let dtype = cache_config.layer_type(layer_idx).to_dtype(dtype);
            // Hybrid models keep no paged cache on linear/recurrent layers, but the vec stays indexed
            // by absolute layer index, so those get an empty tensor of the right rank instead.
            let num_gpu_blocks = match &cache_config.sliding {
                _ if !model_config.layer_has_paged_kv_cache(layer_idx) => 0,
                Some(pool) if pool.layers.get(layer_idx).copied().unwrap_or(false) => pool.blocks,
                _ => cache_config.num_gpu_blocks,
            };
            let requested_kv_cache_layout = model_config.kv_cache_layout_for_layer(layer_idx);
            // Vulkan's and the CPU's kernels read quantized caches as the HND rows CUDA's do, and float ones in vLLM's
            // layout, but for the CPU's vector kernels, which read rows too; Vulkan's unattended auxiliary layers (QSA's
            // indexer) keep a row a cell, as their owner reads them
            let unattended_auxiliary = layer_idx
                >= model_config.num_layers() - model_config.auxiliary_paged_layers()
                && !model_config.layer_is_attended(layer_idx);
            let quantized = matches!(
                cache_config.layer_type(layer_idx),
                PagedCacheType::Quant { .. } | PagedCacheType::Nvfp4
            );
            let cpu_rows = device.is_cpu()
                && !matches!(requested_kv_cache_layout, KvCacheLayout::Mla { .. })
                && model_config.v_head_dim_for_layer(layer_idx)
                    <= model_config.k_head_dim_for_layer(layer_idx)
                && inference_tensor::cpu::attention::has_row_kernels(dtype)
                && !inference_tensor::quantized::cpu_exact();
            let hnd = cpu_rows
                || (device.is_vulkan() || device.is_cuda()) && unattended_auxiliary
                || device.is_vulkan() && quantized
                || device.is_cpu() && quantized;
            let kv_cache_layout = if hnd {
                KvCacheLayout::FlashInferHnd
            } else if matches!(requested_kv_cache_layout, KvCacheLayout::FlashInferHnd)
                && !device.is_cuda()
            {
                KvCacheLayout::Standard
            } else {
                requested_kv_cache_layout
            };
            #[cfg_attr(
                not(any(feature = "cuda", feature = "vulkan")),
                allow(unused_variables)
            )]
            let on_host = super::layer_kv_is_on_host(model_config, device, kv_on_host, layer_idx);
            let empty = |shape: inference_tensor::Shape, dtype: DType| -> Result<Tensor> {
                #[cfg(any(feature = "cuda", feature = "vulkan"))]
                if on_host
                    && let Some(tensor) =
                        unsafe { Tensor::empty_mapped_host(shape.clone(), dtype, device)? }
                {
                    return Ok(tensor);
                }
                unsafe { Tensor::empty(shape, dtype, device) }
            };
            let (key_blocks, value_blocks) = match kv_cache_layout {
                KvCacheLayout::Standard => {
                    let key_block_shape = Self::calculate_key_block_shape(
                        model_config,
                        dtype,
                        cache_config.block_size,
                        layer_idx,
                    );
                    let value_block_shape = Self::calculate_value_block_shape(
                        model_config,
                        cache_config.block_size,
                        layer_idx,
                    );
                    #[cfg_attr(not(feature = "metal"), allow(unused_variables))]
                    let key_blocks = if let Device::Metal(dev) = &device {
                        #[cfg(feature = "metal")]
                        {
                            use inference_tensor::{MetalStorage, Shape, Storage};

                            let elem_count = num_gpu_blocks
                                * key_block_shape.0
                                * key_block_shape.1
                                * key_block_shape.2
                                * key_block_shape.3;
                            let buffer = dev.new_private_buffer(elem_count, dtype, "k_cache")?;
                            let storage = Storage::Metal(MetalStorage::new(
                                buffer,
                                dev.clone(),
                                elem_count,
                                dtype,
                            ));
                            Tensor::from((
                                storage,
                                Shape::from_dims(&[
                                    num_gpu_blocks,
                                    key_block_shape.0,
                                    key_block_shape.1,
                                    key_block_shape.2,
                                    key_block_shape.3,
                                ]),
                            ))
                        }

                        #[cfg(not(feature = "metal"))]
                        {
                            unreachable!()
                        }
                    } else {
                        empty(
                            inference_tensor::Shape::from((
                                num_gpu_blocks,
                                key_block_shape.0,
                                key_block_shape.1,
                                key_block_shape.2,
                                key_block_shape.3,
                            )),
                            dtype,
                        )?
                    };
                    #[cfg_attr(not(feature = "metal"), allow(unused_variables))]
                    let value_blocks = if let Device::Metal(dev) = &device {
                        #[cfg(feature = "metal")]
                        {
                            use inference_tensor::{MetalStorage, Shape, Storage};

                            let elem_count = num_gpu_blocks
                                * value_block_shape.0
                                * value_block_shape.1
                                * value_block_shape.2;
                            let buffer = dev.new_private_buffer(elem_count, dtype, "v_cache")?;
                            let storage = Storage::Metal(MetalStorage::new(
                                buffer,
                                dev.clone(),
                                elem_count,
                                dtype,
                            ));
                            Tensor::from((
                                storage,
                                Shape::from_dims(&[
                                    num_gpu_blocks,
                                    value_block_shape.0,
                                    value_block_shape.1,
                                    value_block_shape.2,
                                ]),
                            ))
                        }

                        #[cfg(not(feature = "metal"))]
                        {
                            unreachable!()
                        }
                    } else {
                        empty(
                            inference_tensor::Shape::from((
                                num_gpu_blocks,
                                value_block_shape.0,
                                value_block_shape.1,
                                value_block_shape.2,
                            )),
                            dtype,
                        )?
                    };
                    (key_blocks, value_blocks)
                }
                KvCacheLayout::FlashInferHnd
                    if let PagedCacheType::Quant { k, v } = cache_config.layer_type(layer_idx) =>
                {
                    // rows of bytes: each head's values at K's or V's bits, then their group scales
                    let (heads, block_size, head_dim) = Self::calculate_flashinfer_block_shape(
                        model_config,
                        cache_config.block_size,
                        layer_idx,
                    );
                    let rows = |bits| {
                        let row = inference_paged_attn::kv_quant::row_bytes(head_dim, bits);
                        // a row is read only after the write that fills it, and masked rows read written ones
                        empty(
                            inference_tensor::Shape::from((num_gpu_blocks, heads, block_size, row)),
                            DType::U8,
                        )
                    };
                    (rows(k)?, rows(v)?)
                }
                KvCacheLayout::FlashInferHnd
                    if cache_config.layer_type(layer_idx) == PagedCacheType::Nvfp4 =>
                {
                    let (heads, block_size, head_dim) = Self::calculate_flashinfer_block_shape(
                        model_config,
                        cache_config.block_size,
                        layer_idx,
                    );
                    let units = inference_paged_attn::kv_quant::nvfp4_row_bytes(head_dim) / 2;
                    let dtype = inference_paged_attn::kv_quant::NVFP4_CACHE_DTYPE;
                    // a row is read only after the write that fills it, and masked rows read written ones
                    (
                        empty(
                            inference_tensor::Shape::from((
                                num_gpu_blocks,
                                heads,
                                block_size,
                                units,
                            )),
                            dtype,
                        )?,
                        empty(
                            inference_tensor::Shape::from((
                                num_gpu_blocks,
                                heads,
                                block_size,
                                units,
                            )),
                            dtype,
                        )?,
                    )
                }
                KvCacheLayout::FlashInferHnd => {
                    let key_block_shape = Self::calculate_flashinfer_block_shape(
                        model_config,
                        cache_config.block_size,
                        layer_idx,
                    );
                    #[cfg_attr(not(feature = "metal"), allow(unused_variables))]
                    let key_blocks = if let Device::Metal(dev) = &device {
                        #[cfg(feature = "metal")]
                        {
                            use inference_tensor::{MetalStorage, Shape, Storage};

                            let elem_count = num_gpu_blocks
                                * key_block_shape.0
                                * key_block_shape.1
                                * key_block_shape.2;
                            let buffer = dev.new_private_buffer(elem_count, dtype, "k_cache")?;
                            let storage = Storage::Metal(MetalStorage::new(
                                buffer,
                                dev.clone(),
                                elem_count,
                                dtype,
                            ));
                            Tensor::from((
                                storage,
                                Shape::from_dims(&[
                                    num_gpu_blocks,
                                    key_block_shape.0,
                                    key_block_shape.1,
                                    key_block_shape.2,
                                ]),
                            ))
                        }

                        #[cfg(not(feature = "metal"))]
                        {
                            unreachable!()
                        }
                    } else {
                        empty(
                            inference_tensor::Shape::from((
                                num_gpu_blocks,
                                key_block_shape.0,
                                key_block_shape.1,
                                key_block_shape.2,
                            )),
                            dtype,
                        )?
                    };
                    let value_blocks = empty(
                        inference_tensor::Shape::from((
                            num_gpu_blocks,
                            key_block_shape.0,
                            key_block_shape.1,
                            key_block_shape.2,
                        )),
                        dtype,
                    )?;
                    (key_blocks, value_blocks)
                }
                KvCacheLayout::Mla {
                    kv_lora_rank,
                    kpe_head_dim,
                } => {
                    #[cfg_attr(not(feature = "metal"), allow(unused_variables))]
                    let key_blocks = if let Device::Metal(dev) = &device {
                        #[cfg(feature = "metal")]
                        {
                            use inference_tensor::{MetalStorage, Shape, Storage};

                            let elem_count =
                                num_gpu_blocks * cache_config.block_size * kv_lora_rank;
                            let buffer = dev.new_private_buffer(elem_count, dtype, "k_cache")?;
                            let storage = Storage::Metal(MetalStorage::new(
                                buffer,
                                dev.clone(),
                                elem_count,
                                dtype,
                            ));
                            Tensor::from((
                                storage,
                                Shape::from_dims(&[
                                    num_gpu_blocks,
                                    cache_config.block_size,
                                    kv_lora_rank,
                                ]),
                            ))
                        }

                        #[cfg(not(feature = "metal"))]
                        {
                            unreachable!()
                        }
                    } else {
                        empty(
                            (num_gpu_blocks, cache_config.block_size, kv_lora_rank).into(),
                            dtype,
                        )?
                    };
                    #[cfg_attr(not(feature = "metal"), allow(unused_variables))]
                    let value_blocks = if let Device::Metal(dev) = &device {
                        #[cfg(feature = "metal")]
                        {
                            use inference_tensor::{MetalStorage, Shape, Storage};

                            let elem_count =
                                num_gpu_blocks * cache_config.block_size * kpe_head_dim;
                            let buffer = dev.new_private_buffer(elem_count, dtype, "v_cache")?;
                            let storage = Storage::Metal(MetalStorage::new(
                                buffer,
                                dev.clone(),
                                elem_count,
                                dtype,
                            ));
                            Tensor::from((
                                storage,
                                Shape::from_dims(&[
                                    num_gpu_blocks,
                                    cache_config.block_size,
                                    kpe_head_dim,
                                ]),
                            ))
                        }

                        #[cfg(not(feature = "metal"))]
                        {
                            unreachable!()
                        }
                    } else {
                        empty(
                            (num_gpu_blocks, cache_config.block_size, kpe_head_dim).into(),
                            dtype,
                        )?
                    };
                    (key_blocks, value_blocks)
                }
            };
            gpu_cache.push((key_blocks, value_blocks));
        }
        Ok(gpu_cache)
    }

    #[cfg(all(feature = "cuda", target_family = "unix"))]
    fn fa3_prefill_cache_coverage(
        model_config: &dyn ModelConfigLike,
        cache_config: &CacheConfig,
        gpu_cache: &[KVCache],
    ) -> Result<Vec<Option<usize>>> {
        if !inference_paged_attn::USE_FA3_FP8_PAGED || cache_config.num_gpu_blocks == 0 {
            return Ok(vec![None; model_config.num_layers()]);
        }
        (0..model_config.num_layers())
            .map(|layer_idx| -> Result<Option<usize>> {
                if !model_config.layer_has_paged_kv_cache(layer_idx) {
                    return Ok(None);
                }
                let Some((key_cache, value_cache)) = gpu_cache.get(layer_idx) else {
                    return Ok(None);
                };
                let kv_heads = model_config.num_kv_heads_for_layer(layer_idx);
                let q_heads = model_config.num_attn_heads_for_layer(layer_idx);
                let k_head_dim = model_config.k_head_dim_for_layer(layer_idx);
                let v_head_dim = model_config.v_head_dim_for_layer(layer_idx);
                let expected_shape = (
                    cache_config.num_gpu_blocks,
                    kv_heads,
                    cache_config.block_size,
                    k_head_dim,
                );
                if model_config.kv_cache_layout_for_layer(layer_idx) != KvCacheLayout::FlashInferHnd
                    || kv_heads == 0
                    || q_heads == 0
                    || !q_heads.is_multiple_of(kv_heads)
                    || k_head_dim != 256
                    || v_head_dim != k_head_dim
                    || key_cache.dtype() != DType::F8E4M3
                    || value_cache.dtype() != DType::F8E4M3
                    || key_cache.dims4().ok() != Some(expected_shape)
                    || value_cache.dims4().ok() != Some(expected_shape)
                {
                    return Ok(None);
                }
                crate::flashinfer::fa3_prefill_cache_num_sm(
                    key_cache,
                    value_cache,
                    q_heads,
                    kv_heads,
                    k_head_dim,
                    cache_config.block_size,
                )
            })
            .collect()
    }

    fn calculate_key_block_shape(
        model_config: &dyn ModelConfigLike,
        dtype: DType,
        block_size: usize,
        layer_idx: usize,
    ) -> (usize, usize, usize, usize) {
        let element_size = dtype.size_in_bytes();
        let x = 16 / element_size;
        (
            model_config.num_kv_heads_for_layer(layer_idx),
            model_config.k_head_dim_for_layer(layer_idx) / x,
            block_size,
            x,
        )
    }

    fn calculate_value_block_shape(
        model_config: &dyn ModelConfigLike,
        block_size: usize,
        layer_idx: usize,
    ) -> (usize, usize, usize) {
        (
            model_config.num_kv_heads_for_layer(layer_idx),
            // narrower values sit in rows as wide as the keys', which every kernel reads
            (model_config.v_head_dim_for_layer(layer_idx))
                .max(model_config.k_head_dim_for_layer(layer_idx)),
            block_size,
        )
    }

    fn calculate_flashinfer_block_shape(
        model_config: &dyn ModelConfigLike,
        block_size: usize,
        layer_idx: usize,
    ) -> (usize, usize, usize) {
        (
            model_config.num_kv_heads_for_layer(layer_idx),
            block_size,
            model_config.k_head_dim_for_layer(layer_idx),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paged_attention::config::ModelConfigMetadata;

    fn model_config(layout: KvCacheLayout) -> ModelConfigMetadata {
        ModelConfigMetadata {
            max_seq_len: 4096,
            num_layers: 2,
            hidden_size: 1024,
            num_kv_heads: 4,
            num_attn_heads: 16,
            sliding_window: None,
            k_head_dim: 128,
            v_head_dim: 128,
            kv_cache_layout: layout,
        }
    }

    // the sizing counts what the cache allocates on the device, whatever layout the layers have
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    #[test]
    fn a_host_cache_covers_every_layout_and_leaves_auxiliary_layers_counted() -> Result<()> {
        use crate::paged_attention::{
            AuxiliaryPagedKvCacheConfig, AuxiliaryPagedLayers, PagedCacheLayers, cache_plan,
            kv_bytes_per_token,
        };
        const BLOCKS: usize = 4;
        const BLOCK_SIZE: usize = 32;
        crate::skip_without_cuda!();
        let device = Device::new_cuda(0)?;
        let latents = KvCacheLayout::Mla {
            kv_lora_rank: 512,
            kpe_head_dim: 64,
        };
        // the CUDA kernels' HND rows need V no wider than K
        for (layout, v_head_dim) in [
            (latents, 128),
            (KvCacheLayout::Standard, 128),
            (KvCacheLayout::Standard, 160),
        ] {
            let mut own = model_config(layout);
            own.v_head_dim = v_head_dim;
            let config = AuxiliaryPagedKvCacheConfig::new(
                std::sync::Arc::new(own),
                AuxiliaryPagedLayers {
                    count: 1,
                    num_attn_heads: 1,
                    num_kv_heads: 1,
                    head_dim: 128,
                    attended: false,
                    on_fattn: false,
                    gathers_kept_cells: false,
                    pooled_ratio: 0,
                },
            );
            let plan = cache_plan(
                PagedCacheType::Unquantized,
                &PagedCacheLayers::default(),
                &config,
            );
            for on_host in [false, true] {
                let engine = CacheEngine::new(
                    &config,
                    &CacheConfig {
                        block_size: BLOCK_SIZE,
                        num_gpu_blocks: BLOCKS,
                        sliding: None,
                        cache_type: PagedCacheType::Unquantized,
                        layer_types: Vec::new(),
                        kv_cache_group_ids: vec![0],
                    },
                    DType::BF16,
                    &device,
                    vec![None; 3],
                    on_host,
                )?;
                let cache = engine.get_kv_cache();
                let in_vram = cache
                    .iter()
                    .flat_map(|(k, v)| [k, v])
                    .filter(|t| !crate::cuda::qsa_cache::is_host_mapped(t))
                    .map(|t| t.elem_count() * t.dtype().size_in_bytes())
                    .sum::<usize>();
                let (num, den) = kv_bytes_per_token(&plan, DType::BF16, &device, &config, on_host);
                let counted = BLOCKS * BLOCK_SIZE * num / den;
                let label = format!("{layout:?}, V {v_head_dim}, on host: {on_host}");
                // K wider or narrower than V is counted at the wider of the two
                if on_host || v_head_dim == 128 {
                    assert_eq!(in_vram, counted, "{label}");
                } else {
                    assert!(in_vram <= counted, "{label}: {in_vram} of {counted}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn latents_and_odd_head_dims_take_no_quantized_cache() {
        assert!(takes_quantized_cache(&model_config(
            KvCacheLayout::Standard
        )));
        assert!(!takes_quantized_cache(&model_config(KvCacheLayout::Mla {
            kv_lora_rank: 512,
            kpe_head_dim: 64,
        })));
        let mut narrow = model_config(KvCacheLayout::Standard);
        narrow.k_head_dim = 48;
        assert!(!takes_quantized_cache(&narrow));
    }

    #[test]
    fn fp8_cache_rejects_cpu_before_allocation() {
        let err = PagedCacheType::F8E4M3
            .validate(
                DType::BF16,
                &model_config(KvCacheLayout::Standard),
                &Device::Cpu,
                &[],
            )
            .unwrap_err();
        assert!(err.contains("only supported on CUDA or Metal"));
    }

    #[test]
    fn fp8_cache_rejects_mla_before_allocation() {
        let err = PagedCacheType::F8E4M3
            .validate(
                DType::BF16,
                &model_config(KvCacheLayout::Mla {
                    kv_lora_rank: 512,
                    kpe_head_dim: 64,
                }),
                &Device::Cpu,
                &[],
            )
            .unwrap_err();
        assert!(err.contains("not supported for MLA layer 0"));
    }

    #[cfg(all(feature = "cuda", target_family = "unix"))]
    #[test]
    fn fa3_prefill_coverage_requires_compatible_registered_caches() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let mut model = model_config(KvCacheLayout::FlashInferHnd);
        model.k_head_dim = 256;
        model.v_head_dim = 256;
        let cache = CacheConfig {
            block_size: 32,
            num_gpu_blocks: 2,
            cache_type: PagedCacheType::F8E4M3,
            layer_types: Vec::new(),
            kv_cache_group_ids: vec![0],
            sliding: None,
        };
        let engine = CacheEngine::new(
            &model,
            &cache,
            DType::BF16,
            &device,
            vec![None; model.num_layers],
            false,
        )?;
        let expected_num_sm = if inference_paged_attn::USE_FA3_FP8_PAGED {
            crate::flashinfer::fa3_device_num_sm(&device)
        } else {
            None
        };
        assert_eq!(
            engine.fa3_prefill_num_sm_by_layer(),
            &[expected_num_sm, expected_num_sm]
        );

        model.v_head_dim = 128;
        let incompatible = CacheEngine::new(
            &model,
            &cache,
            DType::BF16,
            &device,
            vec![None; model.num_layers],
            false,
        )?;
        assert_eq!(incompatible.fa3_prefill_num_sm_by_layer(), &[None, None]);
        Ok(())
    }
}
