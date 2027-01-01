use std::borrow::Cow;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use hf_hub::{Cache, Repo, RepoType, api::sync::ApiRepo};
use inference_tensor::{DType, Device};
use serde::Serialize;

use crate::model_loader::{get_auto_device_map_params, get_model_dtype};
use crate::{ModelSelected, quant::settle_local_source};
use inference_core::{
    AutoDeviceMapParams, AutoEmbeddingLoader, AutoMultimodalLoader, AutoNormalLoader,
    EmbeddingLoaderType, MultimodalLoaderType, NormalLoaderType, TokenSource,
};
use inference_core::{DeviceLayerMapMetadata, DeviceMapMetadata};
use inference_core::{GLOBAL_HF_CACHE, IsqType, Topology, TryIntoDType, paged_attn_supported};
use inference_core::{build_api_with_cache, parse_isq_value};
use inference_nn::loaders::{
    AutoDeviceMapQuantization, DeviceMappedModelLoader, MultimodalModelLoader, companion_model_id,
};
use inference_nn::media_inputs::preprocessor_config::PreProcessorConfig;
use inference_nn::paged_attention::{self, SlidingDemand};

const CONFIG_FILE: &str = "config.json";
const SENTENCE_TRANSFORMERS_CONFIG: &str = "config_sentence_transformers.json";
const PREPROCESSOR_CONFIG: &str = "preprocessor_config.json";
const PROCESSOR_CONFIG: &str = "processor_config.json";
const TOKENIZER_FILE: &str = "tokenizer.json";

#[derive(Debug, Clone, Copy, Serialize, inference_json::FromJson)]
#[serde(rename_all = "kebab-case")]
pub enum TuneProfile {
    Quality,
    Balanced,
    Fast,
}

#[derive(Debug, Clone)]
pub struct AutoTuneRequest {
    pub model: ModelSelected,
    pub token_source: TokenSource,
    pub hf_revision: Option<String>,
    pub device: Device,
    pub profile: TuneProfile,
    pub requested_isq: Option<IsqType>,
}

/// Quality tier for a quantization level
#[derive(Debug, Clone, Copy, Serialize, inference_json::FromJson, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum QualityTier {
    /// Full precision, baseline quality
    Baseline,
    /// Near-lossless (8-bit)
    NearLossless,
    /// Good quality (6-bit, 5-bit)
    Good,
    /// Acceptable quality (4-bit)
    Acceptable,
    /// Degraded quality (3-bit, 2-bit)
    Degraded,
}

/// Fit status for a quantization candidate
#[derive(Debug, Clone, Copy, Serialize, inference_json::FromJson, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum FitStatus {
    /// Model fits entirely on GPU(s)
    Fits,
    /// Model requires CPU offloading (hybrid)
    Hybrid,
    /// Model doesn't fit even with CPU offload
    TooLarge,
}

/// A tuning candidate with all calculated metrics
#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct TuneCandidate {
    /// Quantization type (None = no quantization)
    pub isq: Option<IsqType>,
    /// Display name for the quantization
    pub isq_name: String,
    /// Estimated model size in bytes
    pub estimated_size_bytes: u64,
    /// VRAM usage as percentage (0.0 - 1.0)
    pub vram_usage_percent: f32,
    /// Maximum context length that fits (model-specific calculation)
    pub max_context_tokens: usize,
    /// Whether max_context_tokens is the model's native maximum (not VRAM limited)
    pub context_is_model_max: bool,
    /// Quality tier
    pub quality: QualityTier,
    /// Whether this candidate fits
    pub fit_status: FitStatus,
    /// Device layer mapping (if hybrid)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_layers_cli: Option<String>,
    /// Whether this is the recommended option
    pub recommended: bool,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct AutoTuneResult {
    pub model_id: String,
    pub profile: TuneProfile,
    pub backend: String,
    /// All evaluated candidates with their metrics
    pub candidates: Vec<TuneCandidate>,
    /// The recommended ISQ type
    pub recommended_isq: Option<IsqType>,
    /// Device layers for the recommended option
    pub device_layers: Option<Vec<DeviceLayerMapMetadata>>,
    pub device_layers_cli: Option<String>,
    pub paged_attn_mode: Option<String>,
    /// Copy-paste command for the recommended option
    pub recommended_command: String,
    /// Total VRAM available across all GPUs (bytes)
    pub total_vram_bytes: u64,
    pub warnings: Vec<String>,
    pub notes: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TuneBackend {
    Cpu,
    Cuda,
    Metal,
    Vulkan,
}

#[derive(Clone, Copy, Debug)]
enum TuneKind {
    Normal,
    Multimodal,
    Embedding,
}

fn backend_from_devices(devices: &[Device]) -> TuneBackend {
    if devices.iter().any(|d| matches!(d, Device::Cuda(_))) {
        TuneBackend::Cuda
    } else if devices.iter().any(|d| matches!(d, Device::Metal(_))) {
        TuneBackend::Metal
    } else if devices.iter().any(Device::is_vulkan) {
        TuneBackend::Vulkan
    } else {
        TuneBackend::Cpu
    }
}

fn backend_name(backend: TuneBackend) -> String {
    match backend {
        TuneBackend::Cpu => "cpu".to_string(),
        TuneBackend::Cuda => "cuda".to_string(),
        TuneBackend::Metal => "metal".to_string(),
        TuneBackend::Vulkan => "vulkan".to_string(),
    }
}

/// The device a model is tuned for unless one is asked for.
pub fn default_tune_device() -> Device {
    #[cfg(feature = "cuda")]
    {
        if let Ok(dev) = Device::new_cuda(0) {
            return dev;
        }
    }

    #[cfg(feature = "metal")]
    {
        if let Ok(dev) = Device::new_metal(0) {
            return dev;
        }
    }

    Device::Cpu
}

fn hf_cache_path_from_model(model: &ModelSelected) -> Option<PathBuf> {
    match model {
        ModelSelected::Plain { hf_cache_path, .. }
        | ModelSelected::Lora { hf_cache_path, .. }
        | ModelSelected::MultimodalPlain { hf_cache_path, .. }
        | ModelSelected::Embedding { hf_cache_path, .. }
        | ModelSelected::Run { hf_cache_path, .. } => hf_cache_path.clone(),
        _ => None,
    }
}

fn topology_from_model(model: &ModelSelected) -> Result<Option<Topology>> {
    let path = match model {
        ModelSelected::Run { topology, .. }
        | ModelSelected::Plain { topology, .. }
        | ModelSelected::Lora { topology, .. }
        | ModelSelected::MultimodalPlain { topology, .. }
        | ModelSelected::Embedding { topology, .. } => topology.as_deref(),
        _ => None,
    };
    Topology::from_option_path(path)
}

struct ConfigArtifacts {
    config: String,
    sentence_transformers: bool,
    preprocessor: PreProcessorConfig,
}

fn load_config_artifacts(
    model_id: &str,
    token_source: &TokenSource,
    hf_revision: Option<String>,
    hf_cache_path: Option<PathBuf>,
) -> Result<ConfigArtifacts> {
    let cache = hf_cache_path
        .map(Cache::new)
        .unwrap_or_else(Cache::from_env);
    let read = |model_id: &str, revision: Option<String>, file: &str| {
        read_model_file(model_id, revision, file, token_source, &cache)
    };
    let config = read(model_id, hf_revision.clone(), CONFIG_FILE)?;
    let settings = |file| read(model_id, hf_revision.clone(), file).ok();
    let preprocessor = match (settings(PREPROCESSOR_CONFIG), settings(PROCESSOR_CONFIG)) {
        (Some(preprocessor), Some(processor)) => {
            PreProcessorConfig::from_both_json(&preprocessor, &processor).ok()
        }
        (Some(preprocessor), None) => serde_json::from_str(&preprocessor).ok(),
        (None, Some(processor)) => PreProcessorConfig::from_processor_config_json(&processor).ok(),
        (None, None) => None,
    }
    .unwrap_or_default();
    let sentence_transformers =
        read(model_id, hf_revision.clone(), SENTENCE_TRANSFORMERS_CONFIG).is_ok();
    // sized as it loads: with the config of the text model it names merged in
    let config = match companion_model_id(&config)? {
        Some(text_model) => AutoMultimodalLoader.with_companion_config(
            &config,
            &read(&text_model, None, CONFIG_FILE)?,
            &read(model_id, hf_revision, TOKENIZER_FILE)?,
        )?,
        None => config,
    };
    Ok(ConfigArtifacts {
        config,
        sentence_transformers,
        preprocessor,
    })
}

// `file` from the directory `model_id` names, or from the Hub through `cache`
fn read_model_file(
    model_id: &str,
    revision: Option<String>,
    file: &str,
    token_source: &TokenSource,
    cache: &Cache,
) -> Result<String> {
    let path = if inference_core::local_model_paths(model_id)?.is_some() {
        Path::new(model_id).join(file)
    } else {
        GLOBAL_HF_CACHE.get_or_init(|| cache.clone());
        let api = build_api_with_cache(token_source, false, Some(cache.clone()))?;
        let api = api.repo(Repo::with_revision(
            model_id.to_string(),
            RepoType::Model,
            revision.unwrap_or_else(|| "main".to_string()),
        ));
        api_get_file(&api, model_id, file)?
    };
    std::fs::read_to_string(&path).with_context(|| format!("Failed to read {}", path.display()))
}

fn api_get_file(api: &ApiRepo, model_id: &str, file: &str) -> Result<PathBuf> {
    let model_id = Path::new(model_id);
    if model_id.exists() {
        let path = model_id.join(file);
        if path.exists() {
            Ok(path)
        } else {
            anyhow::bail!("File {file} not found at {}", model_id.display())
        }
    } else {
        Ok(api.get(file)?)
    }
}

fn infer_kind(config: &str, sentence_transformers: bool) -> Result<TuneKind> {
    if sentence_transformers {
        return Ok(TuneKind::Embedding);
    }
    #[derive(inference_json::FromJson)]
    struct AutoConfig {
        architectures: Vec<String>,
    }
    if inference_nn::loaders::loader_named_by_text_config(config).is_some() {
        return Ok(TuneKind::Multimodal);
    }
    let cfg: AutoConfig = serde_json::from_str(config)?;
    if cfg.architectures.len() != 1 {
        anyhow::bail!("Expected exactly one architecture in config");
    }
    let name = &cfg.architectures[0];
    if MultimodalLoaderType::from_causal_lm_name(name).is_ok() {
        return Ok(TuneKind::Multimodal);
    }
    if EmbeddingLoaderType::from_causal_lm_name(name).is_ok() {
        return Ok(TuneKind::Embedding);
    }
    let _ = NormalLoaderType::from_causal_lm_name(name)?;
    Ok(TuneKind::Normal)
}

/// The types worth a choice between: every other ISQ type is larger than one of these or diverges more.
fn table_candidates(backend: TuneBackend) -> Vec<Option<IsqType>> {
    match backend {
        TuneBackend::Metal => vec![
            None, // No quantization
            Some(IsqType::AFQ8),
            Some(IsqType::AFQ6),
            Some(IsqType::Q5K),
            Some(IsqType::AFQ4),
            Some(IsqType::AFQ3),
            // under half of AFQ3's divergence at its size
            Some(IsqType::Q3K),
            Some(IsqType::AFQ2),
        ],
        _ => vec![
            None, // No quantization
            Some(IsqType::Q8_0),
            Some(IsqType::Q6K),
            Some(IsqType::Q5K),
            Some(IsqType::Q4K),
            Some(IsqType::Q3K),
            Some(IsqType::Q2K),
        ],
    }
}

/// The table's types and the one asked for, which the table may leave out, where `device` runs them.
fn candidates(
    backend: TuneBackend,
    device: &Device,
    requested: Option<IsqType>,
) -> Result<Vec<Option<IsqType>>> {
    let runs = |ty: IsqType| parse_isq_value(&ty.to_string(), Some(device));
    if let Some(ty) = requested {
        runs(ty).map_err(anyhow::Error::msg)?;
    }
    let mut candidates = table_candidates(backend);
    if !candidates.contains(&requested) {
        candidates.push(requested);
    }
    candidates.retain(|ty| ty.is_none_or(|ty| runs(ty).is_ok()));
    Ok(candidates)
}

fn default_candidates(profile: TuneProfile, backend: TuneBackend) -> Vec<IsqType> {
    match backend {
        TuneBackend::Metal => match profile {
            TuneProfile::Quality => {
                vec![IsqType::AFQ8, IsqType::AFQ6, IsqType::AFQ4, IsqType::AFQ3]
            }
            TuneProfile::Balanced => vec![IsqType::AFQ6, IsqType::AFQ4, IsqType::AFQ3],
            TuneProfile::Fast => vec![IsqType::AFQ4, IsqType::AFQ3, IsqType::AFQ2],
        },
        _ => match profile {
            TuneProfile::Quality => vec![
                IsqType::Q8_0,
                IsqType::Q6K,
                IsqType::Q5K,
                IsqType::Q4K,
                IsqType::Q3K,
                IsqType::Q2K,
            ],
            TuneProfile::Balanced => vec![IsqType::Q6K, IsqType::Q5K, IsqType::Q4K, IsqType::Q3K],
            TuneProfile::Fast => vec![IsqType::Q4K, IsqType::Q3K, IsqType::Q2K],
        },
    }
}

/// Map ISQ type to quality tier, by the KL divergence measured on a small model: at most 0.002, 0.03, 0.15 and above
fn quality_tier(isq: Option<IsqType>) -> QualityTier {
    use IsqType::{
        AFQ2, AFQ3, AFQ4, AFQ6, AFQ8, F8E4M3, F8Q8, FV510, HQQ4, HQQ8, MXFP4, Q2K, Q3K, Q4_0, Q4_1,
        Q4K, Q5_0, Q5_1, Q5K, Q6K, Q8_0, Q8_1, Q8K,
    };
    match isq {
        None => QualityTier::Baseline,
        Some(Q8_0 | Q8_1 | Q8K | AFQ8 | HQQ8) => QualityTier::NearLossless,
        Some(F8E4M3 | F8Q8 | Q6K | AFQ6 | Q5K | Q5_1 | Q5_0) => QualityTier::Good,
        Some(Q4K | Q4_1 | Q4_0 | AFQ4 | HQQ4) => QualityTier::Acceptable,
        Some(Q3K | AFQ3 | MXFP4 | Q2K | AFQ2 | FV510) => QualityTier::Degraded,
    }
}

/// Get display name for ISQ type
fn isq_display_name(isq: Option<IsqType>) -> String {
    match isq {
        None => "None (FP16)".to_string(),
        Some(t) => t.to_string().to_uppercase(),
    }
}

/// Get total VRAM across all GPU devices
#[allow(clippy::cast_possible_truncation)]
fn total_vram(devices: &[Device]) -> u64 {
    use inference_core::MemoryUsage;
    devices
        .iter()
        .filter(|d| !matches!(d, Device::Cpu))
        .filter_map(|d| MemoryUsage.query(d).ok().map(|m| m.total()))
        .sum::<usize>() as u64
}

/// Get available VRAM across all GPU devices
#[allow(clippy::cast_possible_truncation)]
fn available_vram(devices: &[Device]) -> u64 {
    use inference_core::MemoryUsage;
    devices
        .iter()
        .filter(|d| !matches!(d, Device::Cpu))
        .filter_map(|d| MemoryUsage.query(d).ok().map(|m| m.available()))
        .sum::<usize>() as u64
}

/// Calculate the maximum context length that fits in remaining VRAM
/// Uses the model's actual KV cache configuration from ModelConfigLike
/// Returns (max_context, is_at_model_max) where is_at_model_max is true if
/// the context is limited by the model's native max, not VRAM
#[allow(clippy::cast_possible_truncation)]
fn calculate_max_context(
    loader: &dyn DeviceMappedModelLoader,
    config: &str,
    model_size_bytes: u64,
    available_vram_bytes: u64,
    dtype: DType,
    paged_attn: bool,
    longest_media_tokens: Option<usize>,
) -> Result<(usize, bool)> {
    let model_cfg = loader.model_config(config)?;
    let native_max_seq_len = model_cfg.max_seq_len();

    if model_size_bytes >= available_vram_bytes {
        return Ok((0, false));
    }

    let remaining_bytes = available_vram_bytes - model_size_bytes;

    let dtype_size = dtype.size_in_bytes();
    // the loader describes the paged cache per layer (an MLA model's compact latent, a sliding group's windows in a
    // pool of their own, which costs a fixed amount); without paging every head keeps K and V
    let (kv_bytes_per_token, fixed_bytes) = if paged_attn {
        let group = paged_attention::sliding_kv_group(&*model_cfg);
        let in_group = |idx: usize| {
            group
                .as_ref()
                .is_some_and(|g| g.layers.get(idx).copied().unwrap_or(false))
        };
        let elems = |grouped: bool| {
            (0..model_cfg.num_layers())
                .filter(|&idx| in_group(idx) == grouped)
                .filter_map(|idx| model_cfg.layer_kv_cache_elements_per_token(idx))
                .sum::<usize>()
        };
        let block = paged_attention::DEFAULT_PAGED_ATTENTION_BLOCK_SIZE;
        let per_token = elems(false) * dtype_size;
        let pool_bytes = |longest_media_tokens| {
            let demand = SlidingDemand {
                longest_media_tokens,
                ..Default::default()
            };
            group.as_ref().map_or(0, |group| {
                elems(true) * dtype_size * demand.pool_blocks(group.window, block) * block
            })
        };
        // the load sizes the pool for the longest image or clip only where that item's own context fits beside it
        let media = longest_media_tokens.filter(|&media| {
            pool_bytes(Some(media)) + media * per_token <= remaining_bytes as usize
        });
        (per_token, pool_bytes(media))
    } else {
        let per_layer =
            2 * model_cfg.num_kv_heads() * model_cfg.k_head_dim().max(model_cfg.v_head_dim());
        (per_layer * dtype_size * model_cfg.num_layers(), 0)
    };

    if kv_bytes_per_token == 0 {
        return Ok((native_max_seq_len, true));
    }

    let calculated_max =
        (remaining_bytes as usize).saturating_sub(fixed_bytes) / kv_bytes_per_token;

    // Return the minimum of calculated max and model's native max
    let is_at_model_max = calculated_max >= native_max_seq_len;
    Ok((calculated_max.min(native_max_seq_len), is_at_model_max))
}

fn map_for_candidate(
    loader: &dyn DeviceMappedModelLoader,
    config: &str,
    dtype: DType,
    params: &AutoDeviceMapParams,
    devices: &[Device],
    isq: Option<IsqType>,
    topology: Option<&Topology>,
) -> Result<(DeviceMapMetadata, usize)> {
    let pack_factor = isq.map_or(inference_quant::PackFactor::ONE, |i| i.pack_factor(dtype));
    let quantization = AutoDeviceMapQuantization::isq(isq, topology);
    let layer_sizes = loader.layer_sizes_in_bytes(config, dtype, pack_factor, None)?;
    let non_mapped =
        loader.non_mapped_size_in_bytes(config, dtype, pack_factor, Some(&quantization), None)?;
    let total = layer_sizes.iter().sum::<usize>() + non_mapped;
    let map = inference_core::get_device_layers_for_loader(
        loader,
        config,
        loader.num_layers(config)?,
        layer_sizes,
        non_mapped,
        total,
        devices,
        dtype,
        params,
        None,
    )?;
    Ok((map, total))
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn auto_tune(req: AutoTuneRequest) -> Result<AutoTuneResult> {
    let req = AutoTuneRequest {
        model: settle_local_source(req.model)?,
        ..req
    };
    let model_id = req.model.model_id().to_string();
    match &req.model {
        ModelSelected::GGUF { .. } | ModelSelected::GGML { .. } => {
            anyhow::bail!("Auto-tuning is not supported for pre-quantized GGUF/GGML models.");
        }
        ModelSelected::DiffusionPlain { .. }
        | ModelSelected::Speech { .. }
        | ModelSelected::Transcription { .. }
        | ModelSelected::VoiceActivity { .. }
        | ModelSelected::LanguageId { .. }
        | ModelSelected::Diarization { .. } => {
            anyhow::bail!("Auto-tuning is not supported for diffusion or speech models.");
        }
        _ => {}
    }

    let hf_cache_path = hf_cache_path_from_model(&req.model);
    let ConfigArtifacts {
        config,
        sentence_transformers,
        preprocessor,
    } = load_config_artifacts(
        &model_id,
        &req.token_source,
        req.hf_revision.clone(),
        hf_cache_path,
    )?;

    let kind = match &req.model {
        ModelSelected::MultimodalPlain { .. } => TuneKind::Multimodal,
        ModelSelected::Embedding { .. } => TuneKind::Embedding,
        _ => infer_kind(&config, sentence_transformers)?,
    };

    let mut params = get_auto_device_map_params(&req.model)?;
    if matches!(kind, TuneKind::Multimodal) {
        params = params.maybe_promote_to_multimodal();
    }

    let devices = inference_nn::device_map::get_all_similar_devices(&req.device)?;
    let backend = backend_from_devices(&devices);
    let paged_attn = paged_attn_supported();

    let topology = topology_from_model(&req.model)?;

    let loader_normal = AutoNormalLoader;
    let loader_multimodal = AutoMultimodalLoader;
    let loader_embedding = AutoEmbeddingLoader;
    let loader: &dyn DeviceMappedModelLoader = match kind {
        TuneKind::Normal => &loader_normal,
        TuneKind::Multimodal => &loader_multimodal,
        TuneKind::Embedding => &loader_embedding,
    };

    let config = match kind {
        TuneKind::Multimodal => loader_multimodal.with_processor_budgets(&config, &preprocessor)?,
        TuneKind::Normal | TuneKind::Embedding => Cow::Borrowed(config.as_str()),
    };

    let dtype = inference_nn::utils::normal::ModelAutoDType {
        dtype: &get_model_dtype(&req.model)?,
        residual: loader.residual_activations(&config),
        f32_by_default: loader.f32_by_default(&config),
        f16_overflows: loader.f16_overflows(&config),
    }
    .try_into_dtype(&devices.iter().collect::<Vec<_>>())?;

    let max_edge = match &req.model {
        ModelSelected::MultimodalPlain { max_edge, .. } | ModelSelected::Run { max_edge, .. } => {
            *max_edge
        }
        _ => None,
    };
    let longest_media_tokens = loader.longest_media_tokens(&config, &preprocessor, max_edge)?;

    // Get preferred candidates based on profile (for determining recommendation)
    let preferred_candidates: Vec<Option<IsqType>> =
        req.requested_isq.map(|t| vec![Some(t)]).unwrap_or_else(|| {
            default_candidates(req.profile, backend)
                .into_iter()
                .map(Some)
                .collect()
        });

    let mut warnings = Vec::new();
    let mut notes = Vec::new();

    if matches!(kind, TuneKind::Embedding) {
        notes.push("Detected embedding model configuration.".to_string());
    }
    if matches!(kind, TuneKind::Multimodal) {
        notes.push("Detected multimodal model configuration.".to_string());
    }

    // Get total VRAM for calculations
    let total_vram_bytes = total_vram(&devices);
    let avail_vram_bytes = available_vram(&devices);

    // Evaluate ALL candidates
    let all_isq_candidates = candidates(backend, &devices[0], req.requested_isq)?;
    let mut tune_candidates: Vec<TuneCandidate> = Vec::new();
    let mut recommended_idx: Option<usize> = None;

    for isq in all_isq_candidates {
        let result = map_for_candidate(
            loader,
            &config,
            dtype,
            &params,
            &devices,
            isq,
            topology.as_ref(),
        );

        let (fit_status, estimated_size, device_layers_cli) = match &result {
            Ok((map, total_size)) => {
                let layers = map.device_layers();
                let is_hybrid = layers
                    .map(|l| l.iter().any(|d| d.ordinal == usize::MAX))
                    .unwrap_or(false);
                let status = if is_hybrid {
                    FitStatus::Hybrid
                } else {
                    FitStatus::Fits
                };
                (status, *total_size as u64, map.to_cli_spec())
            }
            Err(_) => {
                // Calculate estimated size even for non-fitting candidates
                let pack_factor =
                    isq.map_or(inference_quant::PackFactor::ONE, |i| i.pack_factor(dtype));
                let quantization = AutoDeviceMapQuantization::isq(isq, topology.as_ref());
                let layer_sizes = loader
                    .layer_sizes_in_bytes(&config, dtype, pack_factor, None)
                    .unwrap_or_default();
                let non_mapped = loader
                    .non_mapped_size_in_bytes(
                        &config,
                        dtype,
                        pack_factor,
                        Some(&quantization),
                        None,
                    )
                    .unwrap_or(0);
                let est_size = (layer_sizes.iter().sum::<usize>() + non_mapped) as u64;
                (FitStatus::TooLarge, est_size, None)
            }
        };

        let vram_usage = if total_vram_bytes > 0 {
            (estimated_size as f32) / (total_vram_bytes as f32)
        } else {
            1.0
        };

        let (context_room, context_is_model_max) = calculate_max_context(
            loader,
            &config,
            estimated_size,
            avail_vram_bytes,
            dtype,
            paged_attn,
            longest_media_tokens,
        )
        .unwrap_or((0, false));

        let candidate = TuneCandidate {
            isq,
            isq_name: isq_display_name(isq),
            estimated_size_bytes: estimated_size,
            vram_usage_percent: vram_usage,
            max_context_tokens: context_room,
            context_is_model_max,
            quality: quality_tier(isq),
            fit_status,
            device_layers_cli,
            recommended: false, // Set later
        };

        tune_candidates.push(candidate);
    }

    tune_candidates.sort_by_key(|c| std::cmp::Reverse(c.estimated_size_bytes));

    // Mark the recommended candidate (first from preferred list that fits)
    for pref in &preferred_candidates {
        if let Some(idx) = tune_candidates.iter().position(|c| {
            c.isq == *pref && matches!(c.fit_status, FitStatus::Fits | FitStatus::Hybrid)
        }) {
            tune_candidates[idx].recommended = true;
            recommended_idx = Some(idx);
            break;
        }
    }

    // If no preferred candidate fits, recommend the first that fits
    if recommended_idx.is_none()
        && let Some(idx) = tune_candidates
            .iter()
            .position(|c| matches!(c.fit_status, FitStatus::Fits | FitStatus::Hybrid))
    {
        tune_candidates[idx].recommended = true;
        recommended_idx = Some(idx);
    }

    // Build the result
    let device_flag = match backend {
        TuneBackend::Vulkan => " --vulkan",
        _ => "",
    };
    let serve = format!("inference serve -m {model_id}{device_flag}");
    let (recommended_isq, device_layers, device_layers_cli, recommended_command) =
        if let Some(idx) = recommended_idx {
            let rec = &tune_candidates[idx];
            let isq_flag = rec.isq.map(|i| format!(" --isq {i}")).unwrap_or_default();
            let cmd = format!("{serve}{isq_flag}");
            (rec.isq, None, rec.device_layers_cli.clone(), cmd)
        } else {
            (None, None, None, serve)
        };

    let paged_attn_mode = if paged_attn {
        Some("auto".to_string())
    } else {
        Some("off".to_string())
    };

    // Add warnings for candidates that don't fit
    for c in &tune_candidates {
        if matches!(c.fit_status, FitStatus::TooLarge) && c.isq.is_some() {
            warnings.push(format!(
                "{} ({:.1} GB) exceeds available VRAM",
                c.isq_name,
                c.estimated_size_bytes as f64 / 1e9
            ));
        }
    }

    if recommended_idx.is_none() {
        anyhow::bail!(
            "No suitable quantization level fits on the available devices. Try a smaller model or enable CPU offload."
        );
    }

    Ok(AutoTuneResult {
        model_id,
        profile: req.profile,
        backend: backend_name(backend),
        candidates: tune_candidates,
        recommended_isq,
        device_layers,
        device_layers_cli,
        paged_attn_mode,
        recommended_command,
        total_vram_bytes,
        warnings,
        notes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_settings_are_read_from_a_processor_config_too() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(CONFIG_FILE), "{}").unwrap();
        let settings = r#"{"image_processor": {"max_soft_tokens": 1120}}"#;
        std::fs::write(dir.path().join(PROCESSOR_CONFIG), settings).unwrap();
        let model = dir.path().to_str().unwrap();
        for preprocessor in [None, Some(r#"{"max_soft_tokens": 560}"#)] {
            if let Some(json) = preprocessor {
                std::fs::write(dir.path().join(PREPROCESSOR_CONFIG), json).unwrap();
            }
            let artifacts = load_config_artifacts(model, &TokenSource::None, None, None).unwrap();
            assert_eq!(artifacts.preprocessor.max_soft_tokens, Some(1120));
        }
    }

    #[test]
    fn a_requested_type_joins_the_table_where_the_device_runs_it() {
        let on_cpu = |ty| candidates(TuneBackend::Cpu, &Device::Cpu, ty);
        let table = on_cpu(None).unwrap();
        assert_eq!(table, table_candidates(TuneBackend::Cpu));
        assert_eq!(on_cpu(Some(IsqType::Q4K)).unwrap(), table);
        let with = on_cpu(Some(IsqType::HQQ4)).unwrap();
        assert_eq!(with, [&table[..], &[Some(IsqType::HQQ4)]].concat());
        #[cfg(feature = "cuda")]
        if let Ok(cuda) = Device::new_cuda(0) {
            let refused = candidates(TuneBackend::Cuda, &cuda, Some(IsqType::F8Q8));
            assert!(refused.unwrap_err().to_string().contains("CPU-only"));
        }
    }

    #[test]
    fn gemma3_is_not_tuned_for_f16() {
        let dir = tempfile::tempdir().unwrap();
        let config = serde_json::json!({
            "architectures": ["Gemma3ForCausalLM"], "model_type": "gemma3_text", "head_dim": 64,
            "hidden_size": 128, "intermediate_size": 256, "num_hidden_layers": 2,
            "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": 1000,
            "max_position_embeddings": 512, "sliding_window": 64, "query_pre_attn_scalar": 64,
        });
        std::fs::write(dir.path().join(CONFIG_FILE), config.to_string()).unwrap();
        let tuned = |kind: &str, dtype: &str| {
            let id = dir.path().to_str().unwrap();
            let model = serde_json::json!({kind: {"model_id": id, "dtype": dtype}});
            auto_tune(AutoTuneRequest {
                model: serde_json::from_value(model).unwrap(),
                token_source: TokenSource::None,
                hf_revision: None,
                device: Device::Cpu,
                profile: TuneProfile::Balanced,
                requested_isq: None,
            })
        };
        for kind in ["Run", "MultimodalPlain"] {
            let error = tuned(kind, "f16").unwrap_err().to_string();
            assert!(error.contains("cannot run in F16"), "{kind}: {error}");
            assert!(tuned(kind, "auto").is_ok(), "{kind}");
        }
    }

    #[test]
    fn a_requested_type_is_recommended_by_a_name_that_parses() {
        let dir = tempfile::tempdir().unwrap();
        let config = serde_json::json!({
            "architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_act": "silu",
            "hidden_size": 512, "intermediate_size": 1024, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 4, "vocab_size": 1000,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "max_position_embeddings": 512,
            "tie_word_embeddings": false,
        });
        std::fs::write(dir.path().join(CONFIG_FILE), config.to_string()).unwrap();
        let tuned = |device: &Device, requested_isq| {
            let model = serde_json::json!({"Plain": {"model_id": dir.path().to_str().unwrap()}});
            auto_tune(AutoTuneRequest {
                model: serde_json::from_value(model).unwrap(),
                token_source: TokenSource::None,
                hf_revision: None,
                device: device.clone(),
                profile: TuneProfile::Balanced,
                requested_isq,
            })
            .unwrap()
        };
        assert_eq!(
            tuned(&Device::Cpu, None).recommended_isq,
            Some(IsqType::Q6K)
        );
        let fp8 = tuned(&Device::Cpu, Some(IsqType::F8E4M3));
        assert_eq!(fp8.recommended_isq, Some(IsqType::F8E4M3));
        let name = fp8.recommended_command.rsplit_once(' ').unwrap().1;
        assert_eq!(parse_isq_value(name, None), Ok(IsqType::F8E4M3));
        let tier = |ty| quality_tier(Some(ty));
        assert_eq!(tier(IsqType::MXFP4), QualityTier::Degraded);
        assert_eq!(tier(IsqType::F8E4M3), QualityTier::Good);
        let sizes = fp8.candidates.iter().map(|c| c.estimated_size_bytes);
        assert!(sizes.is_sorted_by(|a, b| a >= b));
        if let Ok(vulkan) = Device::new_vulkan(0) {
            let tuned = tuned(&vulkan, Some(IsqType::Q4K));
            assert_eq!(tuned.backend, "vulkan");
            assert!(tuned.total_vram_bytes > 0);
            assert!(tuned.recommended_command.ends_with(" --vulkan --isq q4k"));
        }
    }
}
