//! Load steps shared by the normal, multimodal and embedding pipeline loaders.

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::Result;
use inference_protocol::chat_template::BeginEndUnkPadTok;
use inference_quant::{QuantizedWeightSource, UqffReader};
use inference_tensor::{DType, Device};
use tracing::{info, warn};

use crate::{
    PagedAttentionConfig, Topology, TryIntoDType,
    device_map::{self, AutoDeviceMapParams, DeviceMapSetting, DeviceMapper},
    distributed::{self, TensorParallelism, WorkerTransferData},
    matformer::{MatformerConfig, MatformerSliceConfig},
    paged_attention::ModelConfigLike,
};

pub(crate) struct DeviceMapperInputs<'a> {
    pub setting: &'a DeviceMapSetting,
    pub num_layers: usize,
    pub device: &'a Device,
    pub available_devices: &'a [Device],
    pub topology: Option<&'a Topology>,
    pub write_uqff: bool,
    pub dtype: &'a dyn TryIntoDType,
}

pub(crate) struct MaterializedDeviceMapper {
    pub pipeline_mapper: Box<dyn DeviceMapper + Send + Sync>,
    pub mapper: Box<dyn DeviceMapper + Send + Sync>,
    pub layer_devices: Vec<Option<Device>>,
    pub dtype: DType,
}

/// Builds the pipeline's and the loader's mappers, and turns PagedAttention off if it does not serve a layer's device.
pub(crate) fn materialize_device_mapper(
    inputs: DeviceMapperInputs<'_>,
    paged_attn_config: &mut Option<PagedAttentionConfig>,
) -> Result<MaterializedDeviceMapper> {
    // UQFF writing loads onto the CPU with no topology
    let (mapper_device, mapper_topology) = if inputs.write_uqff {
        (&Device::Cpu, None)
    } else {
        (inputs.device, inputs.topology)
    };
    let build = || {
        inputs.setting.into_mapper(
            inputs.num_layers,
            mapper_device,
            mapper_topology,
            inputs.available_devices,
        )
    };
    let mut pipeline_mapper = build()?;
    let mut mapper = build()?;
    let layer_devices = (0..inputs.num_layers)
        .map(|layer| mapper.device_for(layer, false).cloned())
        .collect();
    let dtype = super::isq_flow::resolve_weight_load_dtype(
        inputs.dtype,
        mapper.as_ref(),
        inputs.available_devices,
        inputs.write_uqff,
    )?;
    mapper.set_model_dtype(dtype);
    pipeline_mapper.set_model_dtype(dtype);

    let devices = mapper.get_unique_devices();
    let beside_gpu = devices.iter().any(|device| !device.is_cpu());
    let serves = |config: &PagedAttentionConfig, device: &Device| {
        let split = device.is_cpu() && beside_gpu;
        !split && inference_nn::utils::paged_attn_supported_on(device)
            || device.is_cpu() && inference_nn::utils::paged_attn_splits_to_cpu(config.drafts())
    };
    if let Some(config) = paged_attn_config
        && !devices.iter().all(|device| serves(config, device))
    {
        inference_nn::utils::drop_paged_attn(
            "Device mapping places layers where this build has no PagedAttention backend, disabling PagedAttention.",
        )?;
        *paged_attn_config = None;
    }
    Ok(MaterializedDeviceMapper {
        pipeline_mapper,
        mapper,
        layer_devices,
        dtype,
    })
}

/// Turns PagedAttention off when a GPU+CPU split puts a CPU layer beside a GPU on a layout that only GPU paged
/// kernels serve in a split (MLA latents or unattended sparse-attention indexer caches). Pure-CPU models keep paging.
fn drop_paged_attention_cpu_lacks(
    layer_devices: &[Option<Device>],
    model: &dyn ModelConfigLike,
    paged_attn_config: &mut Option<PagedAttentionConfig>,
) -> Result<()> {
    let any_cpu = layer_devices
        .iter()
        .any(|d| d.as_ref().is_some_and(Device::is_cpu));
    let any_gpu = layer_devices
        .iter()
        .any(|d| d.as_ref().is_some_and(|dev| !dev.is_cpu()));
    if !(any_cpu && any_gpu) {
        return Ok(());
    }
    let unsupported = (0..model.num_layers()).any(|layer| {
        let on_cpu = layer_devices
            .get(layer)
            .and_then(Option::as_ref)
            .is_some_and(Device::is_cpu);
        let mla = matches!(
            model.kv_cache_layout_for_layer(layer),
            crate::paged_attention::KvCacheLayout::Mla { .. }
        );
        let unattended_indexer =
            model.layer_has_paged_kv_cache(layer) && !model.layer_is_attended(layer);
        (on_cpu && mla) || unattended_indexer
    });
    if unsupported {
        inference_nn::utils::drop_paged_attn(
            "CPU PagedAttention does not support MLA latent or sparse-attention indexer caches, disabling PagedAttention.",
        )?;
        *paged_attn_config = None;
    }
    Ok(())
}

/// Turns PagedAttention off for a model whose heads Vulkan's paged kernels do not take, which its plain cache serves.
pub(crate) fn drop_paged_attention_vulkan_lacks(
    device: &Device,
    model: &dyn ModelConfigLike,
    paged_attn_config: &mut Option<PagedAttentionConfig>,
) -> Result<()> {
    for layer in (0..model.num_layers()).filter(|&layer| model.layer_is_attended(layer)) {
        let (heads, kv_heads, head_size) = (
            model.num_attn_heads_for_layer(layer),
            model.num_kv_heads_for_layer(layer),
            model.k_head_dim_for_layer(layer),
        );
        if !inference_tensor::vulkan::takes_paged_heads(device, heads, kv_heads, head_size)? {
            warn!(
                "Vulkan's PagedAttention does not take {heads} heads of {head_size} over {kv_heads} KV heads (layer \
                 {layer}), disabling PagedAttention."
            );
            *paged_attn_config = None;
            break;
        }
    }
    Ok(())
}

/// The prepared or on-disk config.json, sanitized for UQFF sources, with HF overrides and the MTP flag applied.
pub(crate) fn prepare_model_config(
    prepared: Option<&PreparedSource>,
    config_filename: &Path,
    from_uqff: bool,
    overrides: Option<&super::HfConfigOverrides>,
    mtp: bool,
    mtp_checkpoint: Option<&Path>,
) -> Result<String> {
    let config = match prepared.map(|source| source.config.as_str()) {
        Some(config) => config.to_string(),
        None => super::loaders::with_checkpoint_dir(
            super::loaders::load_model_config(config_filename, !from_uqff)?,
            config_filename,
        )?,
    };
    let config = if from_uqff {
        super::isq::sanitize_quantized_weight_source_config(&config)?
    } else {
        config
    };
    let config = match overrides {
        Some(overrides) => overrides.apply(&config)?,
        None => config,
    };
    // after the overrides, so one of `rope_parameters` is what the older fields take
    let config = super::loaders::lift_rope_parameters(&config)?;
    if mtp || mtp_checkpoint.is_some() {
        super::loaders::inject_mtp_config_flag(&config, mtp_checkpoint)
    } else {
        Ok(config)
    }
}

pub(crate) struct LoadDevices {
    pub tensor_parallelism: TensorParallelism,
    pub device: Device,
    pub available_devices: Vec<Device>,
}

/// Opens the CUDA kernel libraries when any of `devices` is CUDA, so a missing one fails before weights load.
pub(crate) fn ensure_cuda_kernels(devices: &[Device]) -> Result<()> {
    #[cfg(feature = "cuda")]
    if devices.iter().any(Device::is_cuda) {
        crate::kernel_fetch::install();
        inference_nn::cuda::ensure_kernels_loaded().map_err(anyhow::Error::msg)?;
    }
    let _ = devices;
    Ok(())
}

/// A distributed worker's own GPU, GPU 0 under tensor parallelism, or every device like `device`.
pub(crate) fn resolve_load_devices(
    model_config: &dyn ModelConfigLike,
    device: &Device,
    write_uqff: bool,
) -> Result<LoadDevices> {
    let tensor_parallelism = distributed::resolve_tensor_parallelism(
        model_config,
        inference_quant::distributed::use_nccl(),
        write_uqff,
    )?;
    let available_devices = if let Ok(payload) = std::env::var(distributed::IS_DAEMON_FLAG) {
        let payload: WorkerTransferData = serde_json::from_str(&payload)?;
        let WorkerTransferData::Init { worker_rank, .. } = payload;
        vec![Device::new_cuda(worker_rank + 1)?]
    } else if tensor_parallelism.is_enabled() {
        vec![Device::new_cuda(0)?]
    } else {
        device_map::get_all_similar_devices(device)?
    };
    ensure_cuda_kernels(&available_devices)?;
    #[cfg(feature = "cuda")]
    for device in &available_devices {
        if let Device::Cuda(dev) = device {
            unsafe { dev.disable_event_tracking() };
        }
    }
    let device = if tensor_parallelism.is_enabled() {
        available_devices[0].clone()
    } else {
        device.clone()
    };
    Ok(LoadDevices {
        tensor_parallelism,
        device,
        available_devices,
    })
}

pub(crate) struct WeightSources {
    pub uqff_reader: Option<Arc<UqffReader>>,
    pub prepared: Option<Arc<dyn QuantizedWeightSource>>,
    /// The UQFF reader when loading from UQFF, else the prepared source; this is what sizing and loading read.
    pub combined: Option<Arc<dyn QuantizedWeightSource>>,
}

pub(crate) fn open_weight_sources(
    from_uqff: Option<&[PathBuf]>,
    prepared: Option<Arc<dyn QuantizedWeightSource>>,
) -> Result<WeightSources> {
    let uqff_reader = from_uqff.map(UqffReader::open).transpose()?.map(Arc::new);
    let combined = uqff_reader
        .clone()
        .map(|reader| reader as Arc<dyn QuantizedWeightSource>)
        .or(prepared.clone());
    Ok(WeightSources {
        uqff_reader,
        prepared,
        combined,
    })
}

pub(crate) fn load_matformer_slice(
    config_path: Option<&Path>,
    slice_name: Option<&str>,
) -> Result<Option<MatformerSliceConfig>> {
    let Some(config_path) = config_path else {
        if let Some(slice_name) = slice_name {
            anyhow::bail!(
                "MatFormer slice `{slice_name}` needs its config file (`matformer_config_path`, \
                 `--matformer-config-path`)"
            );
        }
        return Ok(None);
    };
    info!("Loading Matformer config from {:?}", config_path);
    let config = Arc::new(MatformerConfig::from_file(config_path)?);
    match slice_name {
        Some(slice_name) => {
            info!("Using Matformer slice: {}", slice_name);
            Ok(Some(MatformerSliceConfig::new(
                slice_name.to_string(),
                config,
            )))
        }
        None => {
            warn!(
                "Matformer config loaded but no slice name specified. Models will use their default slice."
            );
            Ok(None)
        }
    }
}

/// A checkpoint already in memory (a GGUF translated to Hugging Face names), loaded without fetching its files.
pub(crate) struct PreparedSource {
    /// A GGUF's `general.name`
    pub general_name: Option<String>,
    pub config: String,
    pub weights: inference_quant::ShardedVarBuilder,
    pub tokenizer: tokenizers::Tokenizer,
    pub generation_config: Option<super::chat_template::GenerationConfig>,
    pub chat_template: Option<String>,
    pub bos_token: Option<String>,
    pub eos_token: Option<String>,
    pub unk_token: Option<String>,
    pub processor_config: Option<String>,
    pub preprocessor_config: Option<String>,
    pub source_weight_files: Vec<PathBuf>,
    pub rope_pairing: crate::gguf::normal_registry::RopePairing,
    pub label_decision: Option<Arc<crate::decision::LabelDecision>>,
    /// adapters the checkpoint embeds and switches per token (granite-switch), their factors among `weights`
    pub switch: Option<Arc<crate::adapter::SwitchRouting>>,
    /// the checkpoints a streamed measurement reads beside this one
    pub overlays: super::isq_flow::MeasureOverlays,
}

pub(crate) struct HubPathsRequest<'a> {
    pub hf_cache_path: Option<PathBuf>,
    pub model_id: &'a str,
    pub tokenizer_json: Option<&'a str>,
    pub chat_template: Option<&'a str>,
    pub token_source: &'a super::TokenSource,
    pub revision: Option<String>,
    pub silent: bool,
    pub from_uqff: Option<&'a [PathBuf]>,
}

/// Points Hub downloads at `hf_cache_path` (or the default cache); the first load in a process decides.
pub(crate) fn install_hf_cache(hf_cache_path: Option<PathBuf>) {
    let cache = hf_cache_path.map(hf_hub::Cache::new).unwrap_or_default();
    crate::GLOBAL_HF_CACHE.get_or_init(|| cache);
}

/// A Hub model's files from `fetch`, its UQFF shards (if any) stored in `uqff_files`; installs the HF cache first.
pub(crate) fn hub_model_paths<P>(
    request: HubPathsRequest<'_>,
    uqff_files: &std::sync::RwLock<Option<Vec<PathBuf>>>,
    fetch: impl FnOnce(super::paths::PathsRequest<'_>) -> Result<P>,
) -> Result<P> {
    install_hf_cache(request.hf_cache_path);
    let paths_request = super::paths::PathsRequest {
        model_id: request.model_id,
        tokenizer_json: request.tokenizer_json,
        chat_template: request.chat_template,
        token_source: request.token_source,
        revision: request.revision.clone(),
        quantized_model_id: None,
        quantized_filenames: None,
        silent: request.silent,
        loading_uqff: request.from_uqff.is_some(),
    };
    let paths = fetch(paths_request);
    if let Some(from_uqff) = request.from_uqff {
        let files = super::paths::get_uqff_paths(
            from_uqff,
            request.model_id,
            request.token_source,
            request.revision.clone(),
            request.silent,
        )?;
        *uqff_files.write().unwrap() = Some(files);
    }
    paths
}

/// The templates a loader has built in: the one its family falls back to, and the one for a prompt format it recognizes
/// (`default_chat_template` and `encoder_chat_template` of the loader traits).
pub(crate) struct LoaderTemplates<'a> {
    pub default: Option<String>,
    pub for_encoder: &'a dyn Fn(&str) -> Option<String>,
    /// `default` stands in for the checkpoint's own template too, though not for one the user names.
    pub overrides_checkpoint: bool,
}

/// Gives a template whose files name no `(bos, eos)` tokens those of `defaults`.
pub(crate) fn fill_bos_eos(template: &mut super::ChatTemplate, defaults: Option<(String, String)>) {
    if let Some((bos, eos)) = defaults {
        let token = |token| BeginEndUnkPadTok(either::Either::Left(token));
        template.bos_token.get_or_insert_with(|| token(bos));
        template.eos_token.get_or_insert_with(|| token(eos));
    }
}

/// The chat template the files, the request or the prepared source give, else one of the loader's `built_in`, with
/// special tokens the files leave unset taken from the prepared source.
pub(crate) fn load_chat_template(
    paths: &dyn super::ModelPaths,
    jinja_explicit: Option<&String>,
    chat_template: Option<&String>,
    prepared: Option<&PreparedSource>,
    built_in: LoaderTemplates<'_>,
) -> super::ChatTemplate {
    use inference_protocol::chat_template::BeginEndUnkPadTok;
    let chat_template_explicit = paths
        .get_chat_template_explicit()
        .as_ref()
        .map(|x| x.to_string_lossy().to_string());
    let mut template = super::get_chat_template(
        paths,
        jinja_explicit,
        chat_template_explicit.as_ref(),
        chat_template,
        prepared
            .and_then(|source| source.chat_template.as_ref())
            .map(|embedded| (built_in.for_encoder)(embedded).unwrap_or_else(|| embedded.clone())),
    );
    let named =
        jinja_explicit.is_some() || chat_template_explicit.is_some() || chat_template.is_some();
    if built_in.overrides_checkpoint && !named {
        template.chat_template = None;
    }
    if template.chat_template.is_none() {
        let encoder = paths
            .get_prompt_encoder()
            .and_then(|file| std::fs::read_to_string(file).ok());
        let default = encoder
            .and_then(|encoder| (built_in.for_encoder)(&encoder))
            .or(built_in.default);
        if let Some(default) = default {
            info!("Using the loader's built-in chat template.");
            template.chat_template = Some(inference_protocol::chat_template::ChatTemplateValue(
                either::Either::Left(default),
            ));
        } else {
            warn!(
                "No chat template source found. No chat template will be used. Only prompts will be accepted, not messages."
            );
        }
    }
    if let Some(source) = prepared {
        let token = |token: &Option<String>| {
            token
                .clone()
                .map(|token| BeginEndUnkPadTok(either::Either::Left(token)))
        };
        if template.bos_token.is_none() {
            template.bos_token = token(&source.bos_token);
        }
        if template.eos_token.is_none() {
            template.eos_token = token(&source.eos_token);
        }
        if template.unk_token.is_none() {
            template.unk_token = token(&source.unk_token);
        }
    }
    template
}

/// The unquantized tensors a UQFF stores beside the quantized layers; MoQE keeps everything but the experts.
pub(crate) fn uqff_residual_tensors(
    organization: super::IsqOrganization,
    model: &dyn inference_nn::model::IsqModel,
) -> Vec<(String, inference_tensor::Tensor)> {
    match organization {
        super::IsqOrganization::Default => model.residual_tensors(),
        super::IsqOrganization::MoeExpertsOnly => model
            .residual_tensors_moe_experts_only()
            .unwrap_or_else(|| model.residual_tensors()),
    }
}

/// The `generation_config.json` a UQFF copies; none when a prepared source had none.
pub(crate) fn uqff_generation_config_file<'a>(
    paths: &'a dyn super::ModelPaths,
    prepared: Option<&PreparedSource>,
) -> Option<&'a PathBuf> {
    match prepared {
        Some(source) if source.generation_config.is_none() => None,
        _ => paths.get_gen_conf_filename(),
    }
}

/// Where a load's weights come from beyond the checkpoint: a UQFF it reads, writes, or reloads after writing.
#[derive(Clone, Copy)]
pub(crate) enum UqffLoad<'a> {
    None,
    From,
    Write(&'a super::isq::UqffWriteConfig),
    Reload(&'a [PathBuf]),
}

impl<'a> UqffLoad<'a> {
    pub(crate) fn new(
        from_uqff: bool,
        write: Option<&'a super::isq::UqffWriteConfig>,
    ) -> Result<Self> {
        Ok(match (from_uqff, write) {
            (true, Some(_)) => anyhow::bail!(
                "Writing UQFF (`write_uqff`) while loading from UQFF (`from_uqff`) is not supported."
            ),
            (true, None) => Self::From,
            (false, Some(write)) => Self::Write(write),
            (false, None) => Self::None,
        })
    }

    pub(crate) fn reads(self) -> bool {
        matches!(self, Self::From | Self::Reload(_))
    }

    pub(crate) fn is_reload(self) -> bool {
        matches!(self, Self::Reload(_))
    }

    pub(crate) fn write(self) -> Option<&'a super::isq::UqffWriteConfig> {
        match self {
            Self::Write(write) => Some(write),
            Self::None | Self::From | Self::Reload(_) => None,
        }
    }

    pub(crate) fn reload_files(self) -> Option<&'a [PathBuf]> {
        match self {
            Self::Reload(files) => Some(files),
            Self::None | Self::From | Self::Write(_) => None,
        }
    }

    /// The write loads the model unmapped onto the host; a GPU load serves it by reloading the written shards.
    pub(crate) fn serves_written(self, device: &Device) -> bool {
        matches!(self, Self::Write(write) if !write.artifact_only && !device.is_cpu())
    }
}

pub(crate) enum LoadOutcome {
    Pipeline(Arc<tokio::sync::Mutex<dyn crate::Pipeline + Send + Sync>>),
    /// The UQFF was written and is to be served from these runtime-type shards.
    Written(Vec<PathBuf>),
}

/// Runs a load and, when it wrote a UQFF to serve on its device, the reload of the written shards.
pub(crate) fn load_serving_written(
    uqff: UqffLoad<'_>,
    load: impl Fn(UqffLoad<'_>) -> Result<LoadOutcome>,
) -> Result<Arc<tokio::sync::Mutex<dyn crate::Pipeline + Send + Sync>>> {
    let files = match load(uqff)? {
        LoadOutcome::Pipeline(pipeline) => return Ok(pipeline),
        LoadOutcome::Written(files) => files,
    };
    match load(UqffLoad::Reload(&files))? {
        LoadOutcome::Pipeline(pipeline) => Ok(pipeline),
        LoadOutcome::Written(_) => unreachable!("a reload writes nothing"),
    }
}

pub(crate) fn load_with_uqff(
    from_uqff: bool,
    write_uqff: Option<&super::isq::UqffWriteConfig>,
    load: impl Fn(UqffLoad<'_>) -> Result<LoadOutcome>,
) -> Result<Arc<tokio::sync::Mutex<dyn crate::Pipeline + Send + Sync>>> {
    let uqff = UqffLoad::new(from_uqff, write_uqff)?;
    load_serving_written(uqff, load)
}

pub(crate) fn written_outcome(
    serve_written: bool,
    written: Option<Vec<PathBuf>>,
    from_prepared_source: bool,
) -> Result<Option<LoadOutcome>> {
    if !serve_written {
        return Ok(None);
    }
    let Some(files) = written.filter(|files| !files.is_empty()) else {
        return Ok(None);
    };
    if from_prepared_source {
        anyhow::bail!(
            "Wrote the UQFF to `{}`; a model read from GGUF serves from it on a GPU only through a load with `from_uqff`.",
            files[0].display()
        );
    }
    Ok(Some(LoadOutcome::Written(files)))
}

/// The adapter runtime a LoRA loader was built with; None for other kinds.
pub(crate) fn lora_runtime(
    kind: &super::ModelKind,
    runtime: Option<crate::LoraRuntimeConfig>,
) -> Option<crate::LoraRuntimeConfig> {
    match kind {
        super::ModelKind::Lora | super::ModelKind::GgufLora { .. } => {
            Some(runtime.expect("LoRA loaders have a runtime config"))
        }
        _ => None,
    }
}

/// The files a load reads its plain tensors from: the checkpoint's, or those written beside the UQFF where the
/// checkpoint is packed by a quantization config that a UQFF load leaves out.
fn plain_weight_files(
    paths: &dyn super::ModelPaths,
    uqff_files: Option<&[PathBuf]>,
) -> Result<Vec<PathBuf>> {
    let checkpoint = paths.get_weight_filenames();
    let residual = uqff_files
        .and_then(<[PathBuf]>::first)
        .map(|shard| shard.with_file_name(super::isq::UQFF_RESIDUAL_SAFETENSORS))
        .filter(|residual| residual.is_file());
    let Some(residual) = residual else {
        return Ok(checkpoint.to_vec());
    };
    let config = super::loaders::load_model_config(paths.get_config_filename(), true)?;
    Ok(match super::isq::has_source_quantization(&config)? {
        true => vec![residual],
        false => checkpoint.to_vec(),
    })
}

/// The checkpoint files a pipeline keeps for re-quantizing later; a UQFF load has none.
pub(crate) fn source_weight_files(
    prepared: Option<&PreparedSource>,
    from_uqff: bool,
    weight_files: &[PathBuf],
) -> Vec<PathBuf> {
    match prepared {
        Some(source) => source.source_weight_files.clone(),
        None if from_uqff => Vec::new(),
        None => weight_files.to_vec(),
    }
}

pub(crate) struct MapSettingInputs<'a> {
    pub setting: DeviceMapSetting,
    pub write_uqff: bool,
    pub distributed: bool,
    pub available_devices: &'a [Device],
    pub dtype: &'a dyn TryIntoDType,
    pub sizing: super::isq_flow::AutoDeviceMapSizingInputs<'a>,
}

pub(crate) struct ResolvedMapSetting {
    pub setting: DeviceMapSetting,
    /// The KV tokens an automatic map planned for; `None` for a manual, dummy or tensor-parallel map.
    pub max_kv_tokens: Option<usize>,
    /// Experts per layer an automatic map chose to cache on the GPU, keeping the rest in host memory (fewer than the
    /// requested cache when that does not fit).
    pub planned_moe_expert_cache: Option<usize>,
    /// The prompt chunk an offloaded model's map reserved activations for.
    pub prompt_chunk_tokens: Option<usize>,
}

// Context an automatic map keeps room for before it moves MoE experts to host memory (or less, for a model with a
// shorter window); a longer `max_seq_len` asks for more, and a context-sized paged cache asks for its own size instead
const PLANNED_OFFLOAD_CONTEXT: usize = 32 * 1024;
// The planner tries caching each multiple of 1/this of a layer's experts, most first, and then none (every expert
// on the CPU); fine enough that what a quantized cache frees becomes cached experts
const PLANNED_SLOT_STEPS: usize = 64;
// Longest prompt chunk an offloaded model's planner sizes: a chunk stages about every expert a layer routes to however
// long it is, so prefill speeds up with the chunk well past the default
const MAX_PLANNED_PROMPT_CHUNK: usize = 8192;
// Prompt chunk the planner keeps room for before it caches more experts: one slot step is a few percent of decode,
// while a 512-token chunk reads prompts about 3x slower (qwen4exp investigation Runs 27 and 42)
const MIN_PLANNED_PROMPT_CHUNK: usize = 1024;
// Prefix snapshots a planned offload keeps in the recurrent pool: each holds a sequence's recurrent state (~111 MB on
// Qwen3.8-Flash-Next), VRAM the expert cache would otherwise take
const OFFLOAD_PREFIX_SNAPSHOTS: usize = 2;
// the device memory prefix snapshots take by default, where a sequence's recurrent state is large
const PREFIX_SNAPSHOT_BUDGET_BYTES: usize = 256 * 1024 * 1024;
// GPU memory a context-sized cache leaves free for what prompts allocate beyond the counted staging and chunk
// activations: the staging's per-projection maxima, a step's transients and allocations outside the pool (about
// 1.15 GB at a 22K-token prompt on Flash-Next, qwen4exp investigation Run 37)
const OFFLOAD_RUNTIME_RESERVE_BYTES: usize = 1 << 30;
// Device memory a Vulkan device's mapping of host memory takes, a GiB of host experts (~0.7 MiB measured on a 3090,
// vulkan_expert_offload investigation Run 4)
const VULKAN_HOST_MAPPING_BYTES_PER_GIB: usize = 1 << 20;
// Layers whose uncached experts a long prompt holds staged on a Vulkan device at once: the computing one's, and the next
// one's copying in beside it
const VULKAN_STAGED_LAYERS: usize = 2;
// What a load takes beside its weights (kernel modules, the allocator's rounding), which a cache sized to a context does
// not give back: 70 MB measured on Qwen3-Omni (omni_video_repair investigation), about 100 on other models
const OFFLOAD_LOAD_OVERHEAD_BYTES: usize = 128 << 20;
// 8-bit K and V move a model's output no more than a change of its cached experts does; fewer bits move most models'
const OFFLOAD_CACHE_TYPE: crate::PagedCacheType = crate::PagedCacheType::Quant { k: 8, v: 8 };
// the untied output head as the weight sources name it (GGUF `output.weight`, an HF `lm_head`)
const UNTIED_HEAD_TENSOR: &str = "lm_head.weight";

struct ExpertCachePlan<'a> {
    sizing: super::isq_flow::AutoDeviceMapSizingInputs<'a>,
    devices: &'a [Device],
    dtype: DType,
    paged_attn_config: &'a Option<PagedAttentionConfig>,
}

// Prefix snapshots take the set count of recurrent pool slots, or without one the pool's spare slots; a model whose
// sequence state is large (window rings) takes at most as many as the budget holds, at least one
fn cap_prefix_snapshots(
    paged_attn_config: &mut Option<PagedAttentionConfig>,
    sizing: &super::isq_flow::AutoDeviceMapSizingInputs<'_>,
    device: &Device,
) -> Result<()> {
    let Some(cfg) = paged_attn_config.as_mut() else {
        return Ok(());
    };
    let per_sequence = sizing
        .loader
        .model_config_for(sizing.config, device, Some(cfg.kv_layout()))?
        .recurrent_state_bytes_per_sequence();
    if per_sequence == 0 {
        return Ok(());
    }
    let fits = (PREFIX_SNAPSHOT_BUDGET_BYTES / per_sequence).max(1);
    let serving = cfg.serving_capacity.unwrap_or(1);
    let slots = cfg.recurrent_snapshot_slots.unwrap_or_else(|| {
        crate::kv_cache::recurrent_pool_capacity(serving, None)
            .saturating_sub(serving + crate::kv_cache::RECURRENT_GRAPH_PAD_SLOTS)
    });
    if fits < slots {
        cfg.recurrent_snapshot_slots = Some(fits);
    }
    Ok(())
}

// A hybrid model's recurrent pool, allocated after the map beside the paged cache, at the slots its reservation takes
fn recurrent_pool_bytes(
    model: &dyn ModelConfigLike,
    paged_attn_config: &PagedAttentionConfig,
) -> usize {
    let slots = crate::kv_cache::recurrent_pool_capacity(
        paged_attn_config.serving_capacity.unwrap_or(1),
        paged_attn_config.recurrent_snapshot_slots,
    );
    slots.saturating_mul(model.recurrent_state_bytes_per_sequence())
}

impl ExpertCachePlan<'_> {
    // Whether the weights with `slots` experts per layer cached (`None`: all resident) fit the primary GPU beside the
    // context `params` asks for, `activations`, the post-load reservations, a hybrid model's recurrent pool and the
    // share a utilization limit keeps free. Computed directly: an automatic map shrinks a paged cache to fit.
    fn fits(
        &self,
        slots: Option<usize>,
        params: &AutoDeviceMapParams,
        activations: usize,
    ) -> Result<bool> {
        Ok(self.spare(slots, params, activations)?.is_some())
    }

    // The bytes left on the primary GPU after what `fits` counts; `None` when that does not fit
    fn spare(
        &self,
        slots: Option<usize>,
        params: &AutoDeviceMapParams,
        activations: usize,
    ) -> Result<Option<usize>> {
        let primary = &self.devices[0];
        let cap = crate::paged_attention::device_memory_cap(
            crate::MemoryUsage.query_for_load(primary)?.available(),
            primary,
        );
        let (taken, offloaded) = self.taken(slots, params, activations, cap)?;
        Ok(spare_beside(cap, taken, offloaded))
    }

    // What `spare` counts against `cap`, and what offloaded experts take of the device themselves
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn taken(
        &self,
        slots: Option<usize>,
        params: &AutoDeviceMapParams,
        activations: usize,
        cap: usize,
    ) -> Result<(usize, Option<usize>)> {
        let (loader, config) = (self.sizing.loader, self.sizing.config);
        let sizes = super::isq_flow::auto_device_map_sizes(
            super::isq_flow::AutoDeviceMapSizingInputs {
                moe_expert_cache: slots,
                ..self.sizing
            },
            self.dtype,
        )?;
        let primary = &self.devices[0];
        let model = loader.model_config_for(
            config,
            primary,
            self.paged_attn_config.as_ref().map(|cfg| cfg.kv_layout()),
        )?;
        let tokens = params.max_seq_len() * params.max_batch_size();
        let (cache, reserved) = match self.paged_attn_config {
            Some(cfg) => {
                let held_back = match cfg.mem_gpu {
                    crate::MemoryGpuConfig::Utilization(fraction) => {
                        (cap as f64 * (1.0 - f64::from(fraction)).max(0.0)) as usize
                    }
                    _ => 0,
                };
                let cache = self.kv_bytes(cfg, tokens)?
                    + held_back
                    + cfg.requested_drafter_window_extra_bytes()
                    + recurrent_pool_bytes(&*model, cfg)
                    + cfg.auxiliary_layers.map_or(0, |layers| {
                        tokens * layers.device_bytes_per_token(self.dtype.size_in_bytes())
                    });
                // what the cache leaves for later use, as it reserves it once the weights are in
                let reserved = crate::paged_attention::device_reservation_bytes(
                    primary,
                    cfg.base_device_memory_reservation_bytes + activations,
                );
                (cache, reserved)
            }
            None => (
                tokens * model.total_kv_cache_elements_per_token() * self.dtype.size_in_bytes(),
                activations,
            ),
        };
        let offloaded = match slots {
            Some(slots) if primary.is_vulkan() => Some(self.vulkan_offload_bytes(slots)?),
            Some(_) => Some(0),
            None => None,
        };
        let taken = sizes.total_model_size_in_bytes + reserved + cache;
        Ok((taken, offloaded))
    }

    // What offloaded experts take of a Vulkan device beside their cache: the page tables mapping the host experts, and a
    // long prompt's staged copies of the uncached ones
    fn vulkan_offload_bytes(&self, slots: usize) -> Result<usize> {
        let inventory = match self.sizing.weight_source {
            Some(source) => source.layer_expert_bytes()?,
            None if matches!(
                self.sizing.sizing,
                super::isq_flow::AutoDeviceMapSizing::Checkpoint
            ) =>
            {
                super::isq_flow::checkpoint_inventory(&self.sizing, self.dtype)?
                    .map(|inventory| (inventory.layer_expert_bytes, inventory.layer_experts))
            }
            None => None,
        };
        let Some((layers, experts)) = inventory else {
            return Ok(0);
        };
        let host: usize = layers.iter().sum();
        let mapping = ((host >> 30) + 1) * VULKAN_HOST_MAPPING_BYTES_PER_GIB;
        let staged = layers
            .iter()
            .zip(&experts)
            .filter(|&(_, &n)| n > 0)
            .map(|(&bytes, &n)| bytes / n * n.saturating_sub(slots))
            .max()
            .unwrap_or(0);
        Ok(mapping + VULKAN_STAGED_LAYERS * staged)
    }

    // The paged cache's bytes on the GPU for `tokens`: a host K/V keeps there its auxiliary layers (an indexer's keys)
    // and the blocks a sparse attention gathers
    fn kv_bytes(&self, cfg: &PagedAttentionConfig, tokens: usize) -> Result<usize> {
        let model = self.sizing.model_config()?;
        let plan = crate::paged_attention::cache_plan(cfg.cache_type, &cfg.cache_layers, &*model);
        let primary = &self.devices[0];
        let (num, den) = crate::paged_attention::kv_bytes_per_token(
            &plan,
            self.dtype,
            primary,
            &*model,
            cfg.kv_on_host,
        );
        let block_cache = inference_nn::paged_attention::host_kv_block_cache_bytes(
            &plan,
            self.dtype,
            primary,
            &*model,
            cfg.kv_on_host,
        );
        Ok((tokens * num).div_ceil(den) + block_cache)
    }

    // What a sliding group's pool grows by for each token its sequences' prompt chunks hold
    fn sliding_pool_bytes_per_token(&self, cfg: &PagedAttentionConfig) -> Result<usize> {
        if cfg.kv_on_host {
            return Ok(0);
        }
        let model = self.sizing.model_config()?;
        let plan = crate::paged_attention::cache_plan(cfg.cache_type, &cfg.cache_layers, &*model);
        let (num, den) = crate::paged_attention::sliding_kv_bytes_per_token(
            &plan,
            self.dtype,
            &self.devices[0],
            &*model,
        );
        let sequences = cfg
            .serving_capacity
            .unwrap_or(crate::paged_attention::DEFAULT_SLIDING_SEQUENCES);
        Ok((sequences * num).div_ceil(den))
    }

    // Activations as the load reserves them, for the requested map rather than the longer planned context (prompts
    // run in chunks)
    fn activations(&self, params: &AutoDeviceMapParams) -> Result<usize> {
        let (loader, config) = (self.sizing.loader, self.sizing.config);
        let non_mapped_dtype = loader.non_mapped_act_dtype(config, self.dtype, &self.devices[0])?;
        Ok(
            (loader.mapped_max_act_size_elems(config, params)? * self.dtype.size_in_bytes()).max(
                loader.non_mapped_max_act_size_elems(config, params)?
                    * non_mapped_dtype.size_in_bytes(),
            ),
        )
    }

    // The tokens a paged cache sized by its context asks for, else 0
    fn requested_context(&self) -> usize {
        match self.paged_attn_config.as_ref().map(|cfg| cfg.mem_gpu) {
            Some(crate::MemoryGpuConfig::ContextSize(tokens)) => tokens,
            _ => 0,
        }
    }

    // The context the map and a context-sized paged cache ask for, not the planner's longer default
    fn requested(&self, params: &AutoDeviceMapParams) -> AutoDeviceMapParams {
        params.with_max_seq_len(params.max_seq_len().max(self.requested_context()))
    }

    fn planned_context(&self, params: &AutoDeviceMapParams) -> Result<AutoDeviceMapParams> {
        let window = self
            .sizing
            .loader
            .model_config(self.sizing.config)?
            .max_seq_len();
        let host_kv = self.paged_attn_config.is_some_and(|cfg| {
            cfg.kv_on_host && inference_nn::paged_attention::maps_host_kv(&self.devices[0])
        });
        Ok(params.with_max_seq_len(planned_offload_context(
            params.max_seq_len(),
            self.requested_context(),
            window,
            host_kv,
        )))
    }

    // A layer's expert count when its experts can stay in host memory: one GPU (CUDA, or Vulkan for GGUF and NVFP4
    // checkpoint experts) and experts the CPU runs
    fn offloadable_experts(&self) -> Result<Option<usize>> {
        // one GPU: the fit is the primary device's, as a split across GPUs would map layers instead
        let gpu = |d: &Device| d.is_cuda() || d.is_vulkan();
        let gpus = self.devices.iter().filter(|d| gpu(d)).count();
        if !self.devices.first().is_some_and(|d| gpus == 1 && gpu(d)) {
            return Ok(None);
        }
        // an EXL3 checkpoint's experts (and on Vulkan an NVFP4 one's), as its inventory counts them
        if matches!(
            self.sizing.sizing,
            super::isq_flow::AutoDeviceMapSizing::Checkpoint
        ) {
            return Ok(
                super::isq_flow::checkpoint_inventory(&self.sizing, self.dtype)?
                    .and_then(|inventory| inventory.layer_experts.into_iter().max())
                    .filter(|&experts| experts > 0),
            );
        }
        if !matches!(
            self.sizing.sizing,
            super::isq_flow::AutoDeviceMapSizing::PreparedWeightSource
                | super::isq_flow::AutoDeviceMapSizing::Uqff
        ) {
            return Ok(None);
        }
        let Some(source) = self.sizing.weight_source else {
            return Ok(None);
        };
        // the largest layer's: no layer caches more than it holds
        Ok(source
            .layer_expert_bytes()?
            .and_then(|(_, experts)| experts.into_iter().max()))
    }

    // The activations of a MIN_PLANNED_PROMPT_CHUNK-token prompt chunk, for a loader that reports them
    fn prompt_chunk_floor(&self) -> Result<usize> {
        let Some(cfg) = self.paged_attn_config else {
            return Ok(0);
        };
        let (loader, config) = (self.sizing.loader, self.sizing.config);
        let tokens = cfg.prompt_chunk_tokens.unwrap_or(MIN_PLANNED_PROMPT_CHUNK);
        Ok(loader
            .prompt_activation_bytes_per_token(config)?
            .map_or(0, |bytes| bytes * tokens))
    }

    // What a resident model's prompt chunks draw from free memory on its primary device (`resident_prompt_reserve`)
    fn lone_prompt_chunk_bytes(&self) -> Result<usize> {
        let Some(cfg) = self.paged_attn_config else {
            return Ok(0);
        };
        let primary = &self.devices[0];
        if !primary.is_cuda() {
            return Ok(0);
        }
        let (loader, config) = (self.sizing.loader, self.sizing.config);
        let Some(per_token) = loader.prompt_activation_bytes_per_token(config)? else {
            return Ok(0);
        };
        let total = crate::MemoryUsage.query(primary)?.total();
        Ok(resident_prompt_reserve(cfg, per_token, total))
    }

    // The longest prompt chunk, in multiples of the default chunk up to MAX_PLANNED_PROMPT_CHUNK, whose activations fit
    // beside `slots` cached experts a layer and the planned context, with the bytes it reserves; `None` for the default
    fn prompt_chunk(
        &self,
        slots: usize,
        params: &AutoDeviceMapParams,
    ) -> Result<Option<(usize, usize)>> {
        let (loader, config) = (self.sizing.loader, self.sizing.config);
        let Some(per_token) = loader
            .prompt_activation_bytes_per_token(config)?
            .filter(|&bytes| bytes > 0)
        else {
            return Ok(None);
        };
        let Some(cfg) = self.paged_attn_config else {
            return Ok(None);
        };
        if self.offloadable_experts()?.is_none() {
            return Ok(None);
        }
        // a chunk the scheduler was told to run is the one to reserve for
        if let Some(chunk) = cfg.prompt_chunk_tokens {
            return Ok(Some((chunk, chunk * per_token)));
        }
        let context = self.planned_context(params)?;
        let Some(spare) = self.spare(Some(slots), &context, self.activations(params)?)? else {
            return Ok(None);
        };
        let quantum = crate::scheduler::DEFAULT_MAX_PREFILL_CHUNK_TOKENS;
        let pooled = self.sliding_pool_bytes_per_token(cfg)?;
        let chunk =
            (spare / (per_token + pooled)).min(MAX_PLANNED_PROMPT_CHUNK) / quantum * quantum;
        Ok((chunk > quantum).then_some((chunk, chunk * per_token)))
    }

    // The most experts per layer to cache when a GGUF MoE model's layers do not all fit on the GPU beside a usable
    // context, its routed experts staying in host memory; `None` when it fits resident or cannot offload. A requested
    // cache that does not fit shrinks to one that does: the map would otherwise move whole layers to the CPU.
    fn slots(&self, params: &AutoDeviceMapParams) -> Result<Option<usize>> {
        let Some(experts) = self.offloadable_experts()? else {
            return Ok(None);
        };
        let activations = self.activations(params)?;
        if let Some(asked) = self.sizing.moe_expert_cache {
            let context = self.requested(params);
            if self.fits(Some(asked), &context, activations)? {
                return Ok(None);
            }
            let fitting = shrink_expert_slots(asked, experts, |slots| {
                self.fits(Some(slots), &context, activations)
            })?;
            match fitting {
                Some(slots) => warn!(
                    requested = asked,
                    slots,
                    context = context.max_seq_len(),
                    "the requested MoE expert cache does not fit on the GPU beside the context; caching fewer experts \
                     per layer"
                ),
                None => warn!(
                    requested = asked,
                    "MoE layers do not fit on the GPU even with no experts cached; the map moves layers to the CPU"
                ),
            }
            return Ok(fitting);
        }
        let target = self.planned_context(params)?;
        let requested = self.requested(params);
        // an offload keeps room for a usable prompt chunk; fitting resident needs none
        let chunk_floor = self.prompt_chunk_floor()?;
        let plan = plan_expert_slots(experts, [&target, &requested], |slots, params| {
            let floor = if slots.is_some() { chunk_floor } else { 0 };
            self.fits(slots, params, activations + floor)
        })?;
        if let Some((slots, params)) = plan {
            info!(
                slots,
                experts,
                context = params.max_seq_len(),
                "MoE experts do not fit on the GPU beside the context; keeping them in host memory with this many per \
                 layer cached (`--moe-expert-cache` chooses)"
            );
        }
        Ok(plan.map(|(slots, _)| slots))
    }
}

// What a cap leaves beside `taken` and, when experts leave the GPU, what `offloaded` ones take of it and their load's
// overhead; `None` when that does not fit
fn spare_beside(cap: usize, taken: usize, offloaded: Option<usize>) -> Option<usize> {
    let offload = offloaded.map_or(0, |bytes| bytes + OFFLOAD_LOAD_OVERHEAD_BYTES);
    cap.checked_sub(taken + offload)
}

// The cache a requested one becomes: an `auto` cache of a model whose experts leave the GPU turns 8-bit, unless
// it cannot be quantized (an MLA latent cache, head dims the formats do not divide)
fn offload_cache_type(
    cache: crate::PagedCacheType,
    experts_leave: bool,
    loader: &dyn super::loaders::DeviceMappedModelLoader,
    config: &str,
) -> Result<crate::PagedCacheType> {
    if cache != crate::PagedCacheType::Auto || !experts_leave {
        return Ok(cache);
    }
    let quantizes = crate::paged_attention::takes_quantized_cache(&*loader.model_config(config)?);
    Ok(if quantizes { OFFLOAD_CACHE_TYPE } else { cache })
}

// Whether the paged cache holds just the planned context, so the planner's slots take the rest: when it moves experts
// off the GPU itself and no cache size or share was chosen (a share left at the default would hold back a tenth of
// the GPU, about 20 cached experts on a 24 GB card, beyond what prompts use)
fn sizes_cache_to_context(
    expert_cache_asked: bool,
    fits_resident: bool,
    default_memory: bool,
) -> bool {
    !expert_cache_asked && !fits_resident && default_memory
}

// The context an offload plan keeps room for: a context-sized paged cache's own size (0 when none), else a usable
// default within the model's window, and never less than the map's `max_seq_len`
fn planned_offload_context(
    max_seq_len: usize,
    requested: usize,
    window: usize,
    host_kv: bool,
) -> usize {
    let planned = match (requested, host_kv) {
        (0, false) => PLANNED_OFFLOAD_CONTEXT.min(window),
        // a host K/V leaves at most an indexer's keys on the GPU, so the whole window costs little more
        (0, true) => window,
        _ => requested,
    };
    max_seq_len.max(planned)
}

// The most experts per layer to cache (with the context it fits), trying each multiple of 1/PLANNED_SLOT_STEPS of a
// layer's experts and then none, for the longer context first; `None` when the weights fit resident beside either
// context (every expert on the GPU beats a longer context), or nothing fits at all
fn plan_expert_slots<C: Copy>(
    experts: usize,
    contexts: [C; 2],
    mut fits: impl FnMut(Option<usize>, C) -> Result<bool>,
) -> Result<Option<(usize, C)>> {
    for context in contexts {
        if fits(None, context)? {
            return Ok(None);
        }
    }
    let step = (experts / PLANNED_SLOT_STEPS).max(1);
    let candidates = (1..experts.div_ceil(step))
        .rev()
        .map(|k| k * step)
        .chain([0])
        .collect::<Vec<_>>();
    for context in contexts {
        for &slots in &candidates {
            if fits(Some(slots), context)? {
                return Ok(Some((slots, context)));
            }
        }
    }
    Ok(None)
}

// The most experts per layer, below `requested`, that `fits`: each multiple of 1/PLANNED_SLOT_STEPS of a layer's
// experts and then none; `None` when not even that fits
fn shrink_expert_slots(
    requested: usize,
    experts: usize,
    mut fits: impl FnMut(usize) -> Result<bool>,
) -> Result<Option<usize>> {
    let step = (experts / PLANNED_SLOT_STEPS).max(1);
    for slots in (0..requested.min(experts).div_ceil(step))
        .rev()
        .map(|k| k * step)
    {
        if fits(slots)? {
            return Ok(Some(slots));
        }
    }
    Ok(None)
}

// The default paged cache (no size, share or context chosen) holds one sequence at the model's context (its window, or
// max_model_len) instead of most of the free memory, so several models can share a device; it still takes only what
// is free when that is less, short of the engine's free floor, below which every prompt reclaims the decode graphs.
fn need_sized_default_cache(
    paged_attn_config: &mut Option<PagedAttentionConfig>,
    sizing: &super::isq_flow::AutoDeviceMapSizingInputs<'_>,
    dtype: DType,
    primary: &Device,
) -> Result<()> {
    let Some(cfg) = paged_attn_config.take() else {
        return Ok(());
    };
    if !cfg.default_memory || !matches!(cfg.mem_gpu, crate::MemoryGpuConfig::Utilization(_)) {
        *paged_attn_config = Some(cfg);
        return Ok(());
    }
    let cfg = if primary.is_cuda() {
        let total = crate::MemoryUsage.query(primary)?.total();
        cfg.with_base_device_memory_reservation(crate::paged_attention::cuda_free_floor_bytes(
            total,
        ))
        .map_err(inference_tensor::Error::msg)?
    } else {
        cfg
    };
    let cfg = paged_attn_config.insert(cfg);
    cfg.mem_gpu = one_context_cache(cfg, sizing, dtype, primary)?;
    Ok(())
}

// The type `cfg`'s cache is stored in and, with it, its size: a best-effort cache keeps at least `floor_tokens`, so the
// recurrent pool's KV floor is what the planner counted rather than a share of the device
fn settle_offload_cache(
    cfg: &mut PagedAttentionConfig,
    experts_leave: bool,
    floor_tokens: Option<usize>,
    sizing: &super::isq_flow::AutoDeviceMapSizingInputs<'_>,
    dtype: DType,
    devices: &[Device],
) -> Result<()> {
    let chosen = offload_cache_type(cfg.cache_type, experts_leave, sizing.loader, sizing.config)?;
    if chosen != cfg.cache_type {
        info!(
            cache = %chosen,
            "MoE experts leave the GPU; quantizing the KV cache so more of them stay cached \
             (`--pa-cache-type none` keeps the model's dtype)"
        );
        store_cache_as(cfg, chosen, sizing, dtype, &devices[0])?;
    }
    if let Some(tokens) = floor_tokens
        && let crate::MemoryGpuConfig::BestEffortMbAmount {
            target_mb,
            min_mb: None,
        } = cfg.mem_gpu
    {
        let probe = ExpertCachePlan {
            sizing: *sizing,
            devices,
            dtype,
            paged_attn_config: &None,
        };
        let floor_mb = probe
            .kv_bytes(cfg, tokens)?
            .div_ceil(crate::pipeline::BYTES_PER_MIB);
        cfg.mem_gpu = crate::MemoryGpuConfig::BestEffortMbAmount {
            target_mb,
            min_mb: Some(floor_mb.min(target_mb)),
        };
    }
    Ok(())
}

// `cfg` with its cache stored as `cache`: one sized to the model's context is sized again
fn store_cache_as(
    cfg: &mut PagedAttentionConfig,
    cache: crate::PagedCacheType,
    sizing: &super::isq_flow::AutoDeviceMapSizingInputs<'_>,
    dtype: DType,
    primary: &Device,
) -> Result<()> {
    cfg.cache_type = cache;
    if cfg.default_memory
        && matches!(
            cfg.mem_gpu,
            crate::MemoryGpuConfig::BestEffortMbAmount { .. }
        )
    {
        cfg.mem_gpu = one_context_cache(cfg, sizing, dtype, primary)?;
    }
    Ok(())
}

// Room for one sequence at the model's context in the cache type `cfg` has
fn one_context_cache(
    cfg: &PagedAttentionConfig,
    sizing: &super::isq_flow::AutoDeviceMapSizingInputs<'_>,
    dtype: DType,
    primary: &Device,
) -> Result<crate::MemoryGpuConfig> {
    let model = sizing.model_config()?;
    let plan = crate::paged_attention::cache_plan(cfg.cache_type, &cfg.cache_layers, &*model);
    let (num, den) =
        crate::paged_attention::kv_bytes_per_token(&plan, dtype, primary, &*model, cfg.kv_on_host);
    let bytes = (model.max_seq_len() * num).div_ceil(den);
    let target_mb = bytes.div_ceil(crate::pipeline::BYTES_PER_MIB).max(1);
    Ok(crate::MemoryGpuConfig::BestEffortMbAmount {
        target_mb,
        min_mb: cfg.need_floor.then_some(target_mb),
    })
}

// The share of the free floor `need_sized_default_cache` reserved that `device_memory_cap`'s reserve already holds back
fn default_floor_overlap(cfg: &PagedAttentionConfig, primary: &Device) -> Result<usize> {
    if !cfg.default_memory
        || !primary.is_cuda()
        || !matches!(
            cfg.mem_gpu,
            crate::MemoryGpuConfig::BestEffortMbAmount { .. }
        )
    {
        return Ok(0);
    }
    let memory = crate::MemoryUsage.query_for_load(primary)?;
    let available = memory.available();
    let held_back = available - crate::paged_attention::device_memory_cap(available, primary);
    Ok(
        crate::paged_attention::cuda_free_floor_bytes(memory.total())
            .min(held_back)
            .min(cfg.base_device_memory_reservation_bytes),
    )
}

// The lone prompt chunk a CUDA scheduler runs and the warm pool cache its preflight keeps beside it, which a cache
// filling the free memory would leave to the free floor; a cache asked for by size or context leaves the rest free, and
// the preflight shrinks a chunk that does not fit there
fn resident_prompt_reserve(cfg: &PagedAttentionConfig, per_token: usize, total: usize) -> usize {
    if !matches!(
        cfg.mem_gpu,
        crate::MemoryGpuConfig::Utilization(_) | crate::MemoryGpuConfig::BestEffortMbAmount { .. }
    ) {
        return 0;
    }
    let tokens = cfg
        .prompt_chunk_tokens
        .unwrap_or(0)
        .max(crate::scheduler::LONE_PROMPT_CHUNK_TOKENS);
    per_token * tokens + crate::paged_attention::cuda_warm_cache_bytes(total)
}

/// UQFF writing loads unmapped, tensor parallelism shards instead of mapping, and an automatic map is sized here.
pub(crate) fn resolve_map_setting(
    inputs: MapSettingInputs<'_>,
    paged_attn_config: &mut Option<PagedAttentionConfig>,
) -> Result<ResolvedMapSetting> {
    let MapSettingInputs {
        setting,
        write_uqff,
        distributed,
        available_devices,
        dtype,
        sizing,
    } = inputs;
    if write_uqff {
        return Ok(ResolvedMapSetting {
            setting: DeviceMapSetting::dummy(),
            max_kv_tokens: None,
            planned_moe_expert_cache: None,
            prompt_chunk_tokens: None,
        });
    }
    if distributed {
        return Ok(ResolvedMapSetting {
            setting: DeviceMapSetting::DummyNccl {
                nm_device: available_devices[0].clone(),
            },
            max_kv_tokens: None,
            planned_moe_expert_cache: None,
            prompt_chunk_tokens: None,
        });
    }
    let dtype = dtype.try_into_dtype(&available_devices.iter().collect::<Vec<_>>())?;
    cap_prefix_snapshots(paged_attn_config, &sizing, &available_devices[0])?;
    need_sized_default_cache(paged_attn_config, &sizing, dtype, &available_devices[0])?;
    let DeviceMapSetting::Auto(params) = &setting else {
        return Ok(ResolvedMapSetting {
            setting,
            max_kv_tokens: None,
            planned_moe_expert_cache: None,
            prompt_chunk_tokens: None,
        });
    };
    let max_kv_tokens = Some(params.max_seq_len() * params.max_batch_size());
    if paged_attn_config.is_some() {
        let probe = ExpertCachePlan {
            sizing,
            devices: available_devices,
            dtype,
            paged_attn_config,
        };
        let offloadable = probe.offloadable_experts()?.is_some();
        // a model that may keep every expert resident counts the default cache's free floor and `device_memory_cap`'s
        // reserve as the same free memory; an offload plan keeps both
        let floor_overlap = match paged_attn_config.as_mut() {
            Some(cfg) if offloadable => {
                let overlap = default_floor_overlap(cfg, &available_devices[0])?;
                cfg.base_device_memory_reservation_bytes -= overlap;
                overlap
            }
            _ => 0,
        };
        let probe = ExpertCachePlan {
            sizing,
            devices: available_devices,
            dtype,
            paged_attn_config,
        };
        let asked = sizing.moe_expert_cache.is_some();
        // the planner moves experts off the GPU itself when the weights fit resident beside neither the planned context
        // nor the requested one
        let planned = probe.planned_context(params)?;
        let activations = probe.activations(params)?;
        let requested = probe.requested(params);
        let fits_planned = !offloadable || probe.fits(None, &planned, activations)?;
        let fits_resident = fits_planned || probe.fits(None, &requested, activations)?;
        if let Some(cfg) = paged_attn_config.as_mut() {
            // resident only at the requested context
            let floor_tokens = (!fits_planned && fits_resident)
                .then(|| requested.max_seq_len() * requested.max_batch_size());
            let experts_leave = offloadable && (asked || !fits_resident);
            settle_offload_cache(
                cfg,
                experts_leave,
                floor_tokens,
                &sizing,
                dtype,
                available_devices,
            )?;
        }
        // experts leaving the GPU, by the planner or a requested cache: prompts then allocate beyond what is counted
        if (asked || !fits_resident)
            && let Some(cfg) = paged_attn_config.as_mut()
        {
            cfg.base_device_memory_reservation_bytes +=
                floor_overlap + OFFLOAD_RUNTIME_RESERVE_BYTES;
        }
        if let Some(cfg) = paged_attn_config.as_mut()
            && sizes_cache_to_context(asked, fits_resident, cfg.default_memory)
        {
            let tokens = planned.max_seq_len() * planned.max_batch_size();
            info!(
                tokens,
                "MoE experts leave the GPU; the KV cache holds the planned context and the rest caches experts \
                 (`--pa-context-len` or `--pa-memory-fraction` chooses)"
            );
            cfg.mem_gpu = crate::MemoryGpuConfig::ContextSize(tokens);
            let snapshots = cfg
                .recurrent_snapshot_slots
                .map_or(OFFLOAD_PREFIX_SNAPSHOTS, |slots| {
                    slots.min(OFFLOAD_PREFIX_SNAPSHOTS)
                });
            cfg.recurrent_snapshot_slots = Some(snapshots);
        }
    }
    let plan = ExpertCachePlan {
        sizing,
        devices: available_devices,
        dtype,
        paged_attn_config,
    };
    let planned_moe_expert_cache = plan.slots(params)?;
    let prompt_chunk = match planned_moe_expert_cache.or(sizing.moe_expert_cache) {
        Some(slots) => plan.prompt_chunk(slots, params)?,
        None => {
            // a resident model's cache would otherwise fill what its prompt chunks draw, leaving them the free floor
            let bytes = plan.lone_prompt_chunk_bytes()?;
            if bytes > 0
                && let Some(cfg) = paged_attn_config.take()
            {
                *paged_attn_config = Some(cfg.with_base_device_memory_reservation(bytes)?);
            }
            None
        }
    };
    if let Some((chunk, bytes)) = prompt_chunk
        && let Some(cfg) = paged_attn_config.take()
    {
        if cfg.prompt_chunk_tokens.is_none() {
            info!(
                chunk,
                "prompt chunks sized to the memory the expert cache leaves (`--max-prefill-chunk-tokens` chooses)"
            );
        }
        // a sliding group's pool holds the chunk the scheduler will run
        *paged_attn_config = Some(
            cfg.with_prompt_chunk_tokens(Some(chunk))
                .with_base_device_memory_reservation(bytes)?,
        );
    }
    let sizing = super::isq_flow::AutoDeviceMapSizingInputs {
        moe_expert_cache: planned_moe_expert_cache.or(sizing.moe_expert_cache),
        ..sizing
    };
    reserve_speculative_rows(
        paged_attn_config,
        sizing.loader,
        sizing.config,
        &available_devices[0],
    )?;
    let (loader, config, matformer) = (sizing.loader, sizing.config, sizing.matformer);
    let num_layers = sizing.num_layers()?;
    let super::isq_flow::AutoDeviceMapSizes {
        layer_sizes_in_bytes,
        non_mapped_size_in_bytes,
        total_model_size_in_bytes,
        ..
    } = super::isq_flow::auto_device_map_sizes(sizing, dtype)?;
    let map = super::loaders::auto_device_map::get_device_layers(
        loader,
        config,
        num_layers,
        matformer,
        layer_sizes_in_bytes,
        non_mapped_size_in_bytes,
        total_model_size_in_bytes,
        available_devices,
        dtype,
        params,
        paged_attn_config.as_mut(),
    )?;
    Ok(ResolvedMapSetting {
        setting: DeviceMapSetting::Map(map),
        max_kv_tokens,
        planned_moe_expert_cache,
        prompt_chunk_tokens: prompt_chunk.map(|(chunk, _)| chunk),
    })
}

/// The load-time metadata every model constructor receives, less its mapper and rope pairing.
pub(crate) struct LoadMetadataParts {
    pub loading_isq: bool,
    pub device: Device,
    pub multi_progress: Arc<indicatif::MultiProgress>,
    pub matformer: Option<MatformerSliceConfig>,
    pub paged_kv: Option<inference_nn::paged_attention::PagedKvLayout>,
}

impl LoadMetadataParts {
    pub fn metadata(
        &self,
        mapper: Box<dyn DeviceMapper + Send + Sync>,
        rope_pairing: Option<crate::model::RopePairing>,
    ) -> crate::pipeline::NormalLoadingMetadata {
        crate::pipeline::NormalLoadingMetadata {
            paged_kv: self.paged_kv,
            mapper,
            loading_isq: self.loading_isq,
            real_device: self.device.clone(),
            multi_progress: self.multi_progress.clone(),
            matformer_slicing_config: self.matformer.clone(),
            rope_pairing,
        }
    }
}

type DeviceForTensor = Arc<
    dyn Fn(String) -> crate::utils::varbuilder_utils::DeviceForLoadTensor + Send + Sync + 'static,
>;

/// The files a model's weights load from and where they land; every branch of a pipeline's load shares them.
pub(crate) struct WeightFiles<'a> {
    pub files: &'a [PathBuf],
    pub dtype: DType,
    pub device: &'a Device,
    pub layer_devices: Vec<Option<Device>>,
    pub silent: bool,
    pub uqff_reader: Option<Arc<UqffReader>>,
}

impl WeightFiles<'_> {
    /// The model's weights; the `placeholders` layers get dummy weights, for a UQFF load to fill.
    pub fn load(
        &self,
        placeholders: Option<Vec<regex::Regex>>,
        device_for_tensor: DeviceForTensor,
    ) -> Result<inference_quant::ShardedVarBuilder> {
        if let [file] = self.files
            && inference_gguf::audiocpp::is_audiocpp_gguf(file)
        {
            let vb = inference_gguf::audiocpp::AudioCppGguf::open(file)?.var_builder(
                None,
                self.dtype,
                self.device,
            )?;
            return Ok(with_uqff(vb, self.uqff_reader.clone()));
        }
        let vb = crate::utils::varbuilder_utils::from_mmaped_safetensors(
            self.files.to_vec(),
            Some(self.dtype),
            self.device,
            self.layer_devices.clone(),
            self.silent,
            placeholders.map(Arc::new),
            |_| true,
            device_for_tensor,
        )?;
        Ok(with_uqff(vb, self.uqff_reader.clone()))
    }
}

/// `vb` reading quantized layers from `uqff_reader`, when there is one.
pub(crate) fn with_uqff(
    vb: inference_quant::ShardedVarBuilder,
    uqff_reader: Option<Arc<UqffReader>>,
) -> inference_quant::ShardedVarBuilder {
    match uqff_reader {
        Some(reader) => vb.with_uqff_reader(reader),
        None => vb,
    }
}

/// The ISQ layers a UQFF load fills (MoQE's expert layers with `moqe`); `None` unless loading both.
pub(crate) fn uqff_placeholders(
    loader: &dyn super::isq::IsqModelLoader,
    config: &str,
    loading_isq: bool,
    from_uqff: bool,
    moqe: bool,
) -> Result<Option<Vec<regex::Regex>>> {
    if !(loading_isq && from_uqff) {
        return Ok(None);
    }
    let layers = if moqe {
        loader.isq_layer_regexes_moqe(config)?
    } else {
        loader.isq_layer_regexes(config)?
    };
    Ok(Some(layers))
}

/// A model's generation config: a prepared source's, else its `generation_config.json`, else what its config implies.
pub(crate) fn generation_config(
    prepared: Option<Option<crate::pipeline::chat_template::GenerationConfig>>,
    paths: &dyn crate::ModelPaths,
    config: &str,
) -> Option<crate::pipeline::chat_template::GenerationConfig> {
    use crate::pipeline::chat_template::GenerationConfig;
    let from_files = || {
        let path = paths.get_gen_conf_filename()?;
        // a malformed file loses only its sampling defaults, not the model
        let parsed = std::fs::read_to_string(path)
            .map_err(anyhow::Error::from)
            .and_then(|text| Ok(serde_json::from_str::<GenerationConfig>(&text)?));
        parsed
            .inspect_err(|error| warn!("Failed to read generation_config.json: {error}"))
            .ok()
    };
    match prepared {
        Some(prepared) => prepared,
        None => from_files(),
    }
    .or_else(|| GenerationConfig::from_model_config(config))
}

/// The load settings each pipeline's own config carries.
pub(crate) struct LoadSettings<'a> {
    pub topology: Option<&'a Topology>,
    pub organization: super::IsqOrganization,
    pub write_uqff: Option<&'a super::isq::UqffWriteConfig>,
    pub from_uqff: bool,
    pub has_imatrix: bool,
    pub has_calibration: bool,
    pub calibrated_write: bool,
}

pub(crate) type AdjustAutoParams<'a> =
    dyn Fn(&device_map::AutoDeviceMapParams) -> Result<device_map::AutoDeviceMapParams> + 'a;

/// What [`open_load_session`] needs from a pipeline loader; the fields name where the pipelines differ.
pub(crate) struct LoadSessionInputs<'a> {
    pub mapped: &'a dyn super::loaders::DeviceMappedModelLoader,
    pub isq: &'a dyn super::IsqModelLoader,
    pub config: &'a str,
    pub settings: LoadSettings<'a>,
    pub paths: &'a dyn super::ModelPaths,
    pub device: &'a Device,
    pub dtype: &'a dyn TryIntoDType,
    pub mapper: DeviceMapSetting,
    pub in_situ_quant: Option<inference_quant::IsqType>,
    pub uqff_files: Option<&'a [PathBuf]>,
    pub prepared: Option<&'a PreparedSource>,
    pub has_lora: bool,
    pub matformer: Option<MatformerSliceConfig>,
    // whether the auto device map sizes layers with the matformer slice applied
    pub matformer_sizing: bool,
    pub non_mapped_unpacked: bool,
    pub auto_device_map_params: Option<&'a AdjustAutoParams<'a>>,
    pub weight_target: &'static str,
    pub embeddings_on_host: bool,
    pub moe_expert_cache: Option<usize>,
    /// What the caller takes of the primary device after this load, which the plan leaves free.
    pub beside_bytes: usize,
}

/// Devices, weight sources, device mappers and the installed ISQ plan for one load.
pub(crate) struct LoadSession {
    pub tensor_parallelism: TensorParallelism,
    pub device: Device,
    pub available_devices: Vec<Device>,
    pub uqff_reader: Option<Arc<UqffReader>>,
    pub weight_source: Option<Arc<dyn QuantizedWeightSource>>,
    pub weight_files: Vec<PathBuf>,
    pub max_kv_tokens: Option<usize>,
    pub prompt_chunk_tokens: Option<usize>,
    pub pipeline_mapper: Box<dyn DeviceMapper + Send + Sync>,
    pub layer_devices: Vec<Option<Device>>,
    pub dtype: DType,
    pub plan: super::isq_flow::IsqLoadPlan,
    pub attention: inference_nn::paged_attention::AttentionImplementation,
    pub load_parts: LoadMetadataParts,
    pub embeddings_on_host: bool,
    pub moe_expert_cache: Option<usize>,
}

// Requantizes a built-in MTP head's experts for the GPU, where they stay while the model's are offloaded
fn mtp_head_expert_overrides(
    stacks: &[(String, inference_quant::IsqType, usize)],
) -> Result<Vec<inference_quant::ImmediateIsqOverride>> {
    stacks
        .iter()
        .map(|(name, ty, _)| {
            Ok(inference_quant::ImmediateIsqOverride {
                predicate: Some(regex::Regex::new(&format!("^{}$", regex::escape(name)))?),
                layer_range: None,
                ty: Some(*ty),
                device: None,
            })
        })
        .collect()
}

/// Whether the config declares its head untied from the token embedding (on the model or its text model), so the
/// embedding can leave the device without the head reading it over the bus.
// a GGUF's synthesized config rarely states the tie, but its own output head shows the embedding is not the head
fn head_is_untied(config: &str, source_contains: impl Fn(&str) -> bool) -> bool {
    config_unties_embeddings(config) || source_contains(UNTIED_HEAD_TENSOR)
}

fn config_unties_embeddings(config: &str) -> bool {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(config) else {
        return false;
    };
    let untied = |v: &serde_json::Value| {
        v.get("tie_word_embeddings") == Some(&serde_json::Value::Bool(false))
    };
    untied(&value) || value.get("text_config").is_some_and(untied)
}

/// Opens the load; the mapper it returns builds the model unless `load_model` shards it for tensor parallelism.
pub(crate) fn open_load_session(
    inputs: LoadSessionInputs<'_>,
    paged_attn_config: &mut Option<PagedAttentionConfig>,
) -> Result<(LoadSession, Box<dyn DeviceMapper + Send + Sync>)> {
    let LoadSessionInputs {
        mapped,
        isq,
        config,
        settings,
        paths,
        device,
        dtype,
        mut mapper,
        in_situ_quant,
        uqff_files,
        prepared,
        has_lora,
        matformer,
        matformer_sizing,
        non_mapped_unpacked,
        auto_device_map_params,
        weight_target,
        embeddings_on_host,
        moe_expert_cache,
        beside_bytes,
    } = inputs;
    let prepared_weight_source =
        prepared.and_then(|source| source.weights.weight_source().cloned());
    let write_uqff = settings.write_uqff.is_some();
    let LoadDevices {
        tensor_parallelism,
        device,
        available_devices,
    } = resolve_load_devices(mapped.model_config(config)?.as_ref(), device, write_uqff)?;
    let distributed = tensor_parallelism.is_enabled();
    let moe_expert_cache = moe_expert_cache
        .filter(|_| (device.is_cuda() || device.is_vulkan()) && !write_uqff && !distributed);
    let own_uqff_files = uqff_files.filter(|_| prepared_weight_source.is_none());
    let weight_files = plain_weight_files(paths, own_uqff_files)?;
    let WeightSources {
        uqff_reader,
        prepared: prepared_weight_source,
        combined: weight_source,
    } = open_weight_sources(uqff_files, prepared_weight_source)?;
    let untied = head_is_untied(config, |name| {
        weight_source
            .as_ref()
            .is_some_and(|source| source.contains(name))
    });
    let embeddings_on_host = embeddings_on_host
        && (device.is_cuda() || inference_tensor::vulkan::is_discrete(&device))
        && !write_uqff
        && !distributed
        && in_situ_quant.is_none()
        && untied;
    // a cache holding every expert of the largest layer is the resident load
    let largest_layer_experts = match weight_source.as_ref() {
        Some(source) => source
            .layer_expert_bytes()?
            .and_then(|(_, experts)| experts.into_iter().max()),
        None => None,
    };
    // a weight source whose experts the CPU path cannot run loads them resident, as the sizing counts them
    let offloadable = weight_source.is_none() || largest_layer_experts.is_some();
    if moe_expert_cache.is_some() && !offloadable {
        warn!(
            "the experts' types have no CPU expert kernel, so they load resident: the expert cache is not used"
        );
    }
    let moe_expert_cache = moe_expert_cache.filter(|&slots| {
        offloadable && largest_layer_experts.is_none_or(|experts| slots < experts)
    });

    if let (Some(adjust), false, false, DeviceMapSetting::Auto(params)) =
        (auto_device_map_params, write_uqff, distributed, &mapper)
    {
        mapper = DeviceMapSetting::Auto(adjust(params)?);
    }
    let sizing = super::isq_flow::AutoDeviceMapSizingInputs {
        loader: mapped,
        config,
        sizing: super::isq_flow::resolve_auto_device_map_sizing(
            uqff_reader.is_some(),
            prepared_weight_source.is_some(),
            in_situ_quant,
        ),
        weight_source: weight_source.as_ref(),
        prepared_weight_source: prepared_weight_source.as_ref(),
        topology: settings.topology,
        organization: settings.organization,
        weight_filenames: &weight_files,
        has_lora,
        matformer: matformer.as_ref().filter(|_| matformer_sizing),
        non_mapped_unpacked,
        embeddings_on_host,
        moe_expert_cache,
        vulkan: available_devices.first().is_some_and(Device::is_vulkan),
        cuda: available_devices.first().is_some_and(Device::is_cuda),
        beside_bytes,
    };
    let num_layers = sizing.num_layers()?;
    let ResolvedMapSetting {
        setting: mapper,
        max_kv_tokens,
        planned_moe_expert_cache,
        prompt_chunk_tokens,
    } = resolve_map_setting(
        MapSettingInputs {
            setting: mapper,
            write_uqff,
            distributed,
            available_devices: &available_devices,
            dtype,
            sizing,
        },
        paged_attn_config,
    )?;

    let MaterializedDeviceMapper {
        pipeline_mapper,
        mapper,
        layer_devices,
        dtype,
    } = materialize_device_mapper(
        DeviceMapperInputs {
            setting: &mapper,
            num_layers,
            device: &device,
            available_devices: &available_devices,
            topology: settings.topology,
            write_uqff,
            dtype,
        },
        paged_attn_config,
    )?;

    if paged_attn_config.is_some() {
        let model_cfg = mapped.model_config(config)?;
        drop_paged_attention_cpu_lacks(&layer_devices, model_cfg.as_ref(), paged_attn_config)?;
    }

    if crate::using_flash_attn() {
        inference_quant::log::once_log_info("FlashAttention is enabled.");
    }
    // a UQFF write builds the model on the host; its dtype still follows the requested device
    let device = if write_uqff { Device::Cpu } else { device };

    let plan = super::isq_flow::resolve_and_install_isq_plan(super::isq_flow::IsqPlanInputs {
        in_situ_quant,
        has_imatrix: settings.has_imatrix,
        has_calibration: settings.has_calibration,
        has_calibrated_write: settings.calibrated_write,
        write_uqff_types: settings.write_uqff.map(|c| c.types.clone()),
        has_write_uqff: write_uqff,
        loading_from_uqff: settings.from_uqff,
        organization: settings.organization,
        topology_overrides: {
            let mut overrides = settings
                .topology
                .map(|topology| topology.immediate_overrides())
                .unwrap_or_default();
            let offloaded = planned_moe_expert_cache.or(moe_expert_cache).is_some();
            if offloaded && let Some(source) = weight_source.as_ref() {
                let stacks = super::isq_flow::mtp_head_resident_experts(mapped, config, &**source)?;
                overrides.extend(mtp_head_expert_overrides(&stacks)?);
            }
            overrides
        },
        loader: isq,
        config,
        device: &device,
    })?;

    let attention = if paged_attn_config.is_some() {
        inference_nn::paged_attention::AttentionImplementation::PagedAttention
    } else {
        inference_nn::paged_attention::AttentionImplementation::Eager
    };
    let load_parts = LoadMetadataParts {
        loading_isq: plan.loading_isq,
        device: device.clone(),
        multi_progress: Arc::new(crate::utils::progress::new_multi_progress()),
        matformer,
        paged_kv: paged_attn_config.as_ref().map(|cfg| cfg.kv_layout()),
    };

    info!(
        "{}",
        super::isq::WeightLoadingMode::from(super::isq::WeightLoadingState {
            from_uqff: settings.from_uqff,
            loading_isq: plan.loading_isq,
            immediate_isq: plan.immediate_isq_installed,
            write_uqff,
        })
        .message(weight_target)
    );

    Ok((
        LoadSession {
            tensor_parallelism,
            device,
            available_devices,
            uqff_reader,
            weight_source,
            weight_files,
            max_kv_tokens,
            prompt_chunk_tokens,
            pipeline_mapper,
            layer_devices,
            dtype,
            plan,
            attention,
            load_parts,
            embeddings_on_host,
            moe_expert_cache: planned_moe_expert_cache.or(moe_expert_cache),
        },
        mapper,
    ))
}

/// The model-building half of a pipeline loader, so [`load_model`] drives all three pipelines.
pub(crate) trait BuildModel {
    type Model: ?Sized;
    fn as_isq(&self) -> &dyn super::IsqModelLoader;
    fn as_mapped(&self) -> &dyn super::loaders::DeviceMappedModelLoader;
    fn build(
        &self,
        config: &str,
        vb: inference_quant::ShardedVarBuilder,
        metadata: crate::pipeline::NormalLoadingMetadata,
        attention: inference_nn::paged_attention::AttentionImplementation,
    ) -> Result<Box<Self::Model>>;
    fn device_for_tensor(
        &self,
        config: &str,
        mapper: &dyn DeviceMapper,
        loading_isq: bool,
    ) -> Result<DeviceForTensor>;
}

macro_rules! build_model_for {
    ($loader:path => $model:path) => {
        impl BuildModel for dyn $loader {
            type Model = dyn $model + Send + Sync;
            fn as_isq(&self) -> &dyn super::IsqModelLoader {
                self
            }
            fn as_mapped(&self) -> &dyn super::loaders::DeviceMappedModelLoader {
                self
            }
            fn build(
                &self,
                config: &str,
                vb: inference_quant::ShardedVarBuilder,
                metadata: crate::pipeline::NormalLoadingMetadata,
                attention: inference_nn::paged_attention::AttentionImplementation,
            ) -> Result<Box<Self::Model>> {
                self.load(config, vb, metadata, attention)
            }
            fn device_for_tensor(
                &self,
                config: &str,
                mapper: &dyn DeviceMapper,
                loading_isq: bool,
            ) -> Result<DeviceForTensor> {
                self.get_device_for_tensor(config, mapper, loading_isq)
            }
        }
    };
}

build_model_for!(super::loaders::NormalModelLoader => crate::pipeline::NormalModel);
build_model_for!(super::loaders::MultimodalModelLoader => crate::pipeline::MultimodalModel);
build_model_for!(super::loaders::EmbeddingModelLoader => crate::pipeline::EmbeddingModel);

pub(crate) type LoadedModel<M> = (
    Box<M>,
    inference_quant::Tracker,
    Option<Arc<crate::DynamicLoraRuntime>>,
    Option<Arc<crate::adapter::SwitchAdapters>>,
);

/// What [`load_model`] reads beyond the session.
pub(crate) struct ModelLoadInputs<'a> {
    pub config: &'a str,
    pub paths: &'a dyn super::ModelPaths,
    pub silent: bool,
    pub organization: super::IsqOrganization,
    pub from_uqff: bool,
    pub write_uqff: bool,
    pub prepared: Option<&'a PreparedSource>,
    pub lora: Option<crate::LoraRuntimeConfig>,
}

/// Builds the model over a tensor-parallel shard, a prepared source or the weight files, with LoRA if asked.
pub(crate) fn load_model<L: BuildModel + ?Sized>(
    loader: &L,
    session: &LoadSession,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
    inputs: ModelLoadInputs<'_>,
) -> Result<LoadedModel<L::Model>> {
    let ModelLoadInputs {
        config,
        paths,
        silent,
        organization,
        from_uqff,
        write_uqff,
        prepared,
        lora,
    } = inputs;
    let switch = prepared.and_then(|source| source.switch.clone());
    if switch.is_some() && (lora.is_some() || session.tensor_parallelism.is_enabled()) {
        anyhow::bail!(
            "a model with embedded switched adapters takes no runtime LoRA adapters and no tensor parallelism"
        );
    }
    let prepared = prepared.map(|source| (&source.weights, source.rope_pairing));
    let loading_isq = session.plan.loading_isq;
    let distributed = session.tensor_parallelism.is_enabled();
    let weights = WeightFiles {
        files: &session.weight_files,
        dtype: session.dtype,
        device: &session.plan.load_device,
        layer_devices: session.layer_devices.clone(),
        silent,
        uqff_reader: session.uqff_reader.clone(),
    };
    let from_files = |mapper: &dyn DeviceMapper| -> Result<inference_quant::ShardedVarBuilder> {
        let placeholders = uqff_placeholders(
            loader.as_isq(),
            config,
            loading_isq,
            from_uqff,
            matches!(organization, super::IsqOrganization::MoeExpertsOnly),
        )?;
        weights.load(
            placeholders,
            loader.device_for_tensor(config, mapper, loading_isq)?,
        )
    };

    let (mapper, sharded) = if distributed {
        let (mapper, sharded) =
            distributed::prepare_distributed_mapper(distributed::DistributedMapperConfig {
                dtype: session.dtype,
                device: &session.device,
                available_devices: &session.available_devices,
                global_world_size_override: session.tensor_parallelism.world_size(),
                silent,
                config,
                loading_isq,
                from_uqff,
                write_uqff,
                organization,
                isq_loader: loader.as_isq(),
                mapped_loader: loader.as_mapped(),
                weights: match prepared {
                    Some((weights, _)) => {
                        distributed::DistributedWeightSource::Prepared(weights.clone())
                    }
                    None => distributed::DistributedWeightSource::Files(&session.weight_files),
                },
            })?;
        let sharded = match session.uqff_reader.clone() {
            Some(reader) => sharded.with_uqff_reader(reader),
            None => sharded,
        };
        (mapper, Some(sharded))
    } else {
        (mapper, None)
    };
    let vb = match (sharded, prepared) {
        // a LoRA load with no prepared source reads the files even when tensor parallel
        (Some(_), None) if lora.is_some() => from_files(&*mapper)?,
        (Some(sharded), _) => sharded,
        (None, Some((weights, _))) => weights
            .clone()
            .set_dtype(session.dtype)
            .set_device(session.plan.load_device.clone()),
        (None, None) => from_files(&*mapper)?,
    };
    let rope_pairing = prepared.map(|(_, rope_pairing)| rope_pairing);
    // A UQFF written from a GGUF keeps the stamped layout without a prepared source
    let lora_rope_pairing = match rope_pairing {
        Some(pairing) => Some(pairing),
        None => super::loaders::qk_rope_layout_from_config(config)?,
    };
    let layers = lora
        .map(|_| super::normal::new_dynamic_lora_registry(config, lora_rope_pairing))
        .transpose()?;
    // the embedded factors are stored in the checkpoint's own Q/K row layout, so the sites take them as they are
    let switch_layers = switch
        .as_ref()
        .map(|_| Arc::new(inference_quant::LoraLayerRegistry::new()));
    let vb = match (&layers, &switch_layers) {
        (Some(layers), _) | (None, Some(layers)) => vb.with_lora_registry(layers.clone()),
        (None, None) => vb,
    };
    let factors = vb.clone();
    let vb = vb
        .with_embeddings_on_host(session.embeddings_on_host)
        .with_moe_expert_cache(session.moe_expert_cache);
    let tracker = vb.tracker().clone();
    let model = loader.build(
        config,
        vb,
        session.load_parts.metadata(mapper, rope_pairing),
        session.attention,
    )?;
    let dynamic_lora = match (layers, lora) {
        (Some(layers), Some(runtime)) => Some(super::finish_dynamic_lora_runtime(
            paths,
            layers,
            runtime,
            !distributed,
        )?),
        _ => None,
    };
    let switch = match (switch, switch_layers) {
        (Some(routing), Some(layers)) => Some(Arc::new(crate::adapter::SwitchAdapters::load(
            routing,
            layers,
            &factors.without_lora_registry(),
        )?)),
        _ => None,
    };
    Ok((model, tracker, dynamic_lora, switch))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "models-qwen")]
    fn dense_attention_moe(head_dim: usize) -> String {
        serde_json::json!({
            "architectures": ["Qwen3MoeForCausalLM"], "hidden_size": 2048, "intermediate_size": 6144,
            "num_hidden_layers": 4, "num_attention_heads": 32, "num_key_value_heads": 4, "head_dim": head_dim,
            "vocab_size": 1024, "hidden_act": "silu", "max_position_embeddings": 40960, "rms_norm_eps": 1e-6,
            "rope_theta": 1e6, "max_window_layers": 4, "use_sliding_window": false, "moe_intermediate_size": 768,
            "num_experts": 128, "num_experts_per_tok": 8, "mlp_only_layers": [], "decoder_sparse_step": 1,
            "norm_topk_prob": true
        })
        .to_string()
    }

    #[cfg(feature = "models-qwen")]
    #[test]
    fn an_auto_cache_turns_8_bit_only_when_experts_leave_the_gpu() -> Result<()> {
        use crate::PagedCacheType::{Auto, F8E4M3, Quant, Unquantized};
        let loader = inference_models_qwen::loaders::Qwen3MoELoader;
        let config = dense_attention_moe(128);
        let chosen = |cache, leave| offload_cache_type(cache, leave, &loader, &config);
        assert_eq!(chosen(Auto, true)?, Quant { k: 8, v: 8 });
        assert_eq!(chosen(Auto, false)?, Auto);
        for asked in [Unquantized, F8E4M3, Quant { k: 3, v: 3 }] {
            assert_eq!(chosen(asked, true)?, asked);
        }
        // the formats store groups of a head's values, which these heads do not fill
        let narrow = dense_attention_moe(48);
        assert_eq!(offload_cache_type(Auto, true, &loader, &narrow)?, Auto);
        Ok(())
    }

    #[cfg(feature = "models-qwen")]
    fn sparse_attention_moe() -> String {
        serde_json::json!({
            "model_type": "qwen3_5_moe_text", "hidden_size": 2560, "num_hidden_layers": 4,
            "num_attention_heads": 24, "num_key_value_heads": 2, "head_dim": 256, "vocab_size": 1024,
            "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640, "full_attention_interval": 4, "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128, "linear_num_key_heads": 16, "linear_num_value_heads": 48,
            "linear_value_head_dim": 128, "max_position_embeddings": 262144, "rms_norm_eps": 1e-6,
            "hidden_act": "silu", "tie_word_embeddings": false, "indexer_n_heads": 4, "indexer_kv_heads": 1,
            "indexer_head_dim": 128, "indexer_budget": 2048, "indexer_compress_ratio": 4,
            "rope_parameters": {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25,
                "mrope_section": [11, 11, 10]}
        })
        .to_string()
    }

    // Qwen4's and Qwen3.8-Flash-Next's indexer keys are paged beside the K/V, in rows too narrow for the formats
    #[cfg(feature = "models-qwen")]
    #[test]
    fn narrow_indexer_keys_do_not_keep_an_offloaded_cache_unquantized() -> Result<()> {
        use crate::PagedCacheType::{Auto, Quant};
        let config = sparse_attention_moe();
        let loader = inference_models_qwen::loaders::Qwen3_5MoeTextLoader;
        assert_eq!(
            offload_cache_type(Auto, true, &loader, &config)?,
            Quant { k: 8, v: 8 }
        );
        Ok(())
    }

    #[cfg(feature = "models-qwen")]
    fn moe_sizing(config: &str) -> super::super::isq_flow::AutoDeviceMapSizingInputs<'_> {
        super::super::isq_flow::AutoDeviceMapSizingInputs {
            loader: &inference_models_qwen::loaders::Qwen3MoELoader,
            config,
            sizing: super::super::isq_flow::AutoDeviceMapSizing::PreparedWeightSource,
            weight_source: None,
            prepared_weight_source: None,
            topology: None,
            organization: Default::default(),
            weight_filenames: &[],
            has_lora: false,
            matformer: None,
            non_mapped_unpacked: false,
            moe_expert_cache: None,
            embeddings_on_host: false,
            vulkan: false,
            cuda: false,
            beside_bytes: 0,
        }
    }

    #[cfg(feature = "models-gemma")]
    #[test]
    fn a_matformer_slice_is_mapped_and_cached_by_its_own_layers() -> Result<()> {
        use crate::matformer::Slice;
        const LAYERS: usize = 24;
        const SKIPPED: [usize; 2] = [20, 21];
        const MIB_PER_LAYER: usize = 64;
        // K and V of one 256-wide head in BF16, 1024 bytes a token
        const TOKENS: usize = MIB_PER_LAYER * 1024;
        let layer_types = (0..LAYERS).map(|layer| match layer % 5 {
            4 => "full_attention",
            _ => "sliding_attention",
        });
        let config = serde_json::json!({
            "architectures": ["Gemma3nForConditionalGeneration"], "vision_config": {}, "audio_config": {},
            "audio_soft_tokens_per_image": 0,
            "text_config": {
                "hidden_size": 256, "head_dim": 256, "num_attention_heads": 1, "num_key_value_heads": 1,
                "intermediate_size": 64, "num_hidden_layers": LAYERS, "num_kv_shared_layers": 4,
                "layer_types": layer_types.collect::<Vec<_>>(), "vocab_size": 24, "vocab_size_per_layer_input": 24,
                "hidden_size_per_layer_input": 6, "sliding_window": 16, "max_position_embeddings": TOKENS,
                "altup_num_inputs": 2, "altup_active_idx": 0, "altup_coef_clip": null, "altup_correct_scale": true,
                "laurel_rank": 4, "activation_sparsity_pattern": vec![0.0; LAYERS], "final_logit_softcapping": null,
            }
        })
        .to_string();
        let slice = Slice {
            effective_params: 1.0,
            ffn_hidden_dimensions: vec![64; LAYERS - SKIPPED.len()],
            layers_skipped: Some(SKIPPED.to_vec()),
        };
        let slices = std::collections::HashMap::from([("small".to_string(), slice)]);
        let slice =
            MatformerSliceConfig::new("small".to_string(), Arc::new(MatformerConfig { slices }));
        for (matformer, layers) in [(None, LAYERS), (Some(&slice), LAYERS - SKIPPED.len())] {
            let sizing = super::super::isq_flow::AutoDeviceMapSizingInputs {
                loader: &crate::pipeline::AutoMultimodalLoader,
                config: &config,
                sizing: super::super::isq_flow::AutoDeviceMapSizing::Checkpoint,
                weight_source: None,
                prepared_weight_source: None,
                topology: None,
                organization: Default::default(),
                weight_filenames: &[],
                has_lora: false,
                matformer,
                non_mapped_unpacked: true,
                moe_expert_cache: None,
                embeddings_on_host: false,
                vulkan: false,
                cuda: false,
                beside_bytes: 0,
            };
            assert_eq!(sizing.num_layers()?, layers);
            let room = crate::MemoryGpuConfig::ContextSize(TOKENS);
            let cfg = PagedAttentionConfig::new(Some(32), room, crate::PagedCacheType::Auto)?;
            let cache = one_context_cache(&cfg, &sizing, DType::BF16, &Device::Cpu)?;
            assert!(
                matches!(cache, crate::MemoryGpuConfig::BestEffortMbAmount { target_mb, .. }
                    if target_mb == layers * MIB_PER_LAYER),
                "{cache:?} for {layers} layers"
            );
        }
        Ok(())
    }

    #[cfg(all(feature = "models-qwen", feature = "cuda"))]
    #[test]
    fn a_host_cache_still_counts_its_indexer_keys_and_block_cache() -> Result<()> {
        use crate::PagedCacheType::Unquantized;
        const TOKENS: usize = 65536;
        // one QSA layer in four: K and V of 2 heads of 256, and an indexer key of 128 pooled over 4 tokens
        const KV_VALUES: usize = 2 * 2 * 256;
        const POOLED_VALUES: usize = 128 / 4;
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let config = sparse_attention_moe();
        let sizing = super::super::isq_flow::AutoDeviceMapSizingInputs {
            loader: &inference_models_qwen::loaders::Qwen3_5MoeTextLoader,
            ..moe_sizing(&config)
        };
        let devices = [device];
        let probe = ExpertCachePlan {
            sizing,
            devices: &devices,
            dtype: DType::BF16,
            paged_attn_config: &None,
        };
        let memory = crate::MemoryGpuConfig::ContextSize(TOKENS);
        let mut cfg = PagedAttentionConfig::new(Some(32), memory, Unquantized)?;
        assert_eq!(
            probe.kv_bytes(&cfg, TOKENS)?,
            2 * TOKENS * (KV_VALUES + POOLED_VALUES)
        );
        cfg.kv_on_host = true;
        let block_cache = inference_nn::paged_attention::QSA_BLOCK_CACHE_TOKENS;
        assert_eq!(
            probe.kv_bytes(&cfg, TOKENS)?,
            2 * (TOKENS * POOLED_VALUES + block_cache * KV_VALUES)
        );
        Ok(())
    }

    #[cfg(feature = "models-qwen")]
    #[test]
    fn a_caches_floor_is_counted_in_the_type_it_ends_up_with() -> Result<()> {
        use crate::{MemoryGpuConfig, PagedCacheType};
        const TOKENS: usize = 8192;
        // 4 layers of K and V, 4 heads of 128
        const VALUES: usize = 4 * 2 * 4 * 128 * TOKENS;
        let config = dense_attention_moe(128);
        let sizing = moe_sizing(&config);
        let floor = |experts_leave| -> Result<_> {
            let room = MemoryGpuConfig::BestEffortMbAmount {
                target_mb: 4096,
                min_mb: None,
            };
            let mut cfg = PagedAttentionConfig::new(Some(32), room, PagedCacheType::Auto)?;
            let devices = [Device::Cpu];
            settle_offload_cache(
                &mut cfg,
                experts_leave,
                Some(TOKENS),
                &sizing,
                DType::BF16,
                &devices,
            )?;
            match cfg.mem_gpu {
                MemoryGpuConfig::BestEffortMbAmount { min_mb, .. } => Ok(min_mb),
                _ => Ok(None),
            }
        };
        let mib = |bytes: usize| Some(bytes.div_ceil(crate::pipeline::BYTES_PER_MIB));
        assert_eq!(floor(false)?, mib(VALUES * 2));
        assert_eq!(floor(true)?, mib(VALUES * 17 / 16));
        Ok(())
    }

    // 4 layers of 128 experts of 1 MiB each
    #[cfg(feature = "models-qwen")]
    struct Experts;

    #[cfg(feature = "models-qwen")]
    impl Experts {
        const LAYERS: usize = 4;
        const PER_LAYER: usize = 128;
        const BYTES: usize = 1 << 20;
    }

    #[cfg(feature = "models-qwen")]
    impl QuantizedWeightSource for Experts {
        fn contains(&self, _: &str) -> bool {
            false
        }

        fn load_linear(
            &self,
            _: &str,
            _: &Device,
            _: inference_quant::Shard,
        ) -> inference_tensor::Result<Option<Arc<dyn inference_quant::QuantMethod>>> {
            Ok(None)
        }

        fn load_optional_tensor(
            &self,
            _: &str,
            _: &Device,
        ) -> inference_tensor::Result<Option<inference_tensor::Tensor>> {
            Ok(None)
        }

        fn shard_alignment(&self, _: &str) -> inference_tensor::Result<usize> {
            Ok(1)
        }

        fn pack_factor(&self, _: DType) -> inference_tensor::Result<inference_quant::PackFactor> {
            Ok(inference_quant::PackFactor::ONE)
        }

        fn pack_factor_for(
            &self,
            _: &str,
            _: DType,
        ) -> inference_tensor::Result<Option<inference_quant::PackFactor>> {
            Ok(None)
        }

        fn layer_resident_bytes(&self, _: DType) -> inference_tensor::Result<Option<Vec<usize>>> {
            Ok(Some(vec![Self::PER_LAYER * Self::BYTES; Self::LAYERS]))
        }

        fn layer_expert_bytes(&self) -> inference_tensor::Result<Option<(Vec<usize>, Vec<usize>)>> {
            let bytes = vec![Self::PER_LAYER * Self::BYTES; Self::LAYERS];
            Ok(Some((bytes, vec![Self::PER_LAYER; Self::LAYERS])))
        }
    }

    #[cfg(feature = "models-qwen")]
    #[test]
    fn what_comes_beside_a_model_takes_the_place_of_its_cached_experts() -> Result<()> {
        const SLOTS: usize = 64;
        let config = dense_attention_moe(128);
        let source: Arc<dyn QuantizedWeightSource> = Arc::new(Experts);
        let devices = [Device::Cpu];
        let params = AutoDeviceMapParams::Text {
            max_seq_len: 4096,
            max_batch_size: 1,
        };
        let taken = |slots, beside_bytes| {
            let sizing = super::super::isq_flow::AutoDeviceMapSizingInputs {
                weight_source: Some(&source),
                beside_bytes,
                ..moe_sizing(&config)
            };
            let probe = ExpertCachePlan {
                sizing,
                devices: &devices,
                dtype: DType::BF16,
                paged_attn_config: &None,
            };
            probe.taken(slots, &params, 0, usize::MAX)
        };
        let planned = |cap, beside| {
            let fits = |slots: Option<usize>, ()| {
                let (taken, _) = taken(slots, beside)?;
                Ok(spare_beside(cap, taken, slots.map(|_| 0)).is_some())
            };
            let plan = plan_expert_slots(Experts::PER_LAYER, [(), ()], fits)?;
            anyhow::Ok(plan.map(|(slots, ())| slots))
        };
        // to the byte what 64 cached experts a layer take
        let cap = taken(Some(SLOTS), 0)?.0 + OFFLOAD_LOAD_OVERHEAD_BYTES;
        assert_eq!(planned(cap, 0)?, Some(SLOTS));
        let fewer = 20;
        let beside = fewer * Experts::LAYERS * Experts::BYTES;
        assert_eq!(planned(cap, beside)?, Some(SLOTS - fewer));
        // a resident model keeps the room too, or its experts leave
        let resident = taken(None, 0)?.0;
        assert_eq!(planned(resident, 0)?, None);
        assert_eq!(planned(resident + beside, beside)?, None);
        assert!(planned(resident + beside - 1, beside)?.is_some());
        Ok(())
    }

    #[test]
    fn an_offload_plan_keeps_room_for_what_loading_takes_beside_the_weights() {
        const MIB: usize = 1 << 20;
        const CAP: usize = 19000 * MIB;
        // a plan that left 6 MiB spare failed to load, 67 MiB short
        assert_eq!(spare_beside(CAP, CAP - 6 * MIB, Some(0)), None);
        assert!(spare_beside(CAP, CAP - 200 * MIB, Some(0)).is_some_and(|spare| spare >= 67 * MIB));
        assert_eq!(spare_beside(CAP, CAP - 200 * MIB, Some(100 * MIB)), None);
        // a resident model plans to the byte
        assert_eq!(spare_beside(CAP, CAP - 6 * MIB, None), Some(6 * MIB));
    }

    #[cfg(feature = "models-qwen")]
    #[test]
    fn a_context_sized_cache_shrinks_with_its_type() -> Result<()> {
        use crate::{MemoryGpuConfig, PagedCacheType};
        // 4 layers of K and V, 4 heads of 128, over 40960 tokens
        const VALUES: usize = 4 * 2 * 4 * 128 * 40960;
        let config = dense_attention_moe(128);
        let sizing = moe_sizing(&config);
        let q8 = PagedCacheType::Quant { k: 8, v: 8 };
        let target = |default_memory| -> Result<_> {
            let asked = MemoryGpuConfig::Utilization(0.9);
            let mut cfg = PagedAttentionConfig::new(Some(32), asked, PagedCacheType::Auto)?;
            cfg.default_memory = default_memory;
            let mut cfg = Some(cfg);
            need_sized_default_cache(&mut cfg, &sizing, DType::BF16, &Device::Cpu)?;
            let mut cfg = cfg.unwrap();
            let before = cfg.mem_gpu;
            store_cache_as(&mut cfg, q8, &sizing, DType::BF16, &Device::Cpu)?;
            assert_eq!(cfg.cache_type, q8);
            Ok((before, cfg.mem_gpu))
        };
        let mib = |bytes: usize| bytes.div_ceil(crate::pipeline::BYTES_PER_MIB);
        let (before, after) = target(true)?;
        assert!(
            matches!(before, MemoryGpuConfig::BestEffortMbAmount { target_mb, .. } if target_mb == mib(VALUES * 2))
        );
        assert!(
            matches!(after, MemoryGpuConfig::BestEffortMbAmount { target_mb, .. } if target_mb == mib(VALUES * 17 / 16))
        );
        // a share of the GPU that was asked for stays that share
        let (_, after) = target(false)?;
        assert!(matches!(after, MemoryGpuConfig::Utilization(share) if share == 0.9));
        Ok(())
    }

    // only the CUDA kernels read latents, so other builds plan per-head K/V, which can be quantized
    #[cfg(all(feature = "models-deepseek", feature = "cuda", target_family = "unix"))]
    #[test]
    fn a_latent_cache_keeps_the_models_dtype_under_offload() -> Result<()> {
        use crate::PagedCacheType::Auto;
        let loader = inference_models_deepseek::loaders::DeepSeekV2Loader;
        // DeepSeek-V2-Lite's, whose head dims the formats would divide
        let config = serde_json::json!({
            "vocab_size": 102400, "hidden_size": 2048, "intermediate_size": 10944, "moe_intermediate_size": 1408,
            "num_hidden_layers": 27, "num_attention_heads": 16, "n_shared_experts": 2, "n_routed_experts": 64,
            "num_experts_per_tok": 6, "first_k_dense_replace": 1, "moe_layer_freq": 1, "max_position_embeddings": 163840,
            "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "rope_scaling": null, "attention_bias": false,
            "q_lora_rank": null, "qk_rope_head_dim": 64, "kv_lora_rank": 512, "v_head_dim": 128,
            "qk_nope_head_dim": 128, "n_group": 1, "topk_group": 1
        })
        .to_string();
        assert_eq!(offload_cache_type(Auto, true, &loader, &config)?, Auto);
        Ok(())
    }

    #[test]
    fn a_cache_filling_free_memory_leaves_the_lone_prompt_chunk_and_the_warm_cache()
    -> anyhow::Result<()> {
        use crate::{MemoryGpuConfig, PagedCacheType};
        const PER_TOKEN: usize = 1000;
        const TOTAL: usize = 24 << 30;
        let warm = crate::paged_attention::cuda_warm_cache_bytes(TOTAL);
        let lone = crate::scheduler::LONE_PROMPT_CHUNK_TOKENS;
        let config = |mem_gpu| PagedAttentionConfig::new(Some(32), mem_gpu, PagedCacheType::Auto);
        let best_effort = MemoryGpuConfig::BestEffortMbAmount {
            target_mb: 1,
            min_mb: None,
        };
        for mem_gpu in [best_effort, MemoryGpuConfig::Utilization(0.9)] {
            let cfg = config(mem_gpu)?;
            assert_eq!(
                resident_prompt_reserve(&cfg, PER_TOKEN, TOTAL),
                PER_TOKEN * lone + warm
            );
            let longer = cfg.with_prompt_chunk_tokens(Some(2 * lone));
            assert_eq!(
                resident_prompt_reserve(&longer, PER_TOKEN, TOTAL),
                PER_TOKEN * 2 * lone + warm
            );
        }
        for mem_gpu in [
            MemoryGpuConfig::ContextSize(32768),
            MemoryGpuConfig::MbAmount(1024),
        ] {
            assert_eq!(
                resident_prompt_reserve(&config(mem_gpu)?, PER_TOKEN, TOTAL),
                0
            );
        }
        Ok(())
    }

    #[test]
    fn only_a_planned_offload_with_the_default_memory_sizes_the_cache_to_its_context() {
        assert!(sizes_cache_to_context(false, false, true));
        assert!(!sizes_cache_to_context(true, false, true));
        assert!(!sizes_cache_to_context(false, true, true));
        assert!(!sizes_cache_to_context(false, false, false));
    }

    #[test]
    fn only_an_explicitly_untied_head_lets_the_embedding_leave_the_device() {
        assert!(config_unties_embeddings(
            r#"{"tie_word_embeddings": false}"#
        ));
        assert!(config_unties_embeddings(
            r#"{"text_config": {"tie_word_embeddings": false}}"#
        ));
        assert!(!config_unties_embeddings(
            r#"{"tie_word_embeddings": true}"#
        ));
        assert!(!config_unties_embeddings(r#"{"hidden_size": 8}"#));
        assert!(!config_unties_embeddings("not json"));
    }

    #[test]
    fn a_checkpoint_with_its_own_output_head_lets_the_embedding_leave_the_device() {
        let gguf_config = r#"{"hidden_size": 8}"#;
        assert!(head_is_untied(gguf_config, |name| name == UNTIED_HEAD_TENSOR));
        assert!(!head_is_untied(gguf_config, |_| false));
        assert!(!head_is_untied(
            r#"{"tie_word_embeddings": true}"#,
            |name| { name == "model.embed_tokens.weight" }
        ));
    }

    fn paths_with_gen_conf(gen_conf: PathBuf) -> crate::pipeline::LocalModelPaths<PathBuf> {
        crate::pipeline::LocalModelPaths {
            tokenizer_filename: PathBuf::new(),
            config_filename: PathBuf::new(),
            template_filename: None,
            filenames: Vec::new(),
            adapter_paths: crate::pipeline::AdapterPaths::None,
            gen_conf: Some(gen_conf),
            preprocessor_config: None,
            video_preprocessor_config: None,
            processor_config: None,
            chat_template_json_filename: None,
            companion_config: None,
            alignment_tokenizer: None,
            audio_codec_config: None,
            prompt_encoder: None,
        }
    }

    fn temperature(conf: Option<crate::pipeline::chat_template::GenerationConfig>) -> Option<f64> {
        conf.and_then(|conf| conf.generation_defaults())
            .and_then(|defaults| defaults.temperature)
    }

    #[test]
    fn a_malformed_generation_config_falls_back_to_the_model_config() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("generation_config.json");
        let config = r#"{"temperature": 0.5}"#;

        std::fs::write(&file, r#"{"temperature": 0.2}"#).unwrap();
        let paths = paths_with_gen_conf(file.clone());
        assert_eq!(
            temperature(generation_config(None, &paths, config)),
            Some(0.2)
        );

        std::fs::write(&file, "{not json").unwrap();
        assert_eq!(
            temperature(generation_config(None, &paths, config)),
            Some(0.5)
        );
        assert_eq!(
            temperature(generation_config(Some(None), &paths, config)),
            Some(0.5)
        );
        let prepared = serde_json::from_str(r#"{"temperature": 0.7}"#).unwrap();
        assert_eq!(
            temperature(generation_config(Some(Some(prepared)), &paths, config)),
            Some(0.7)
        );
    }

    #[test]
    fn a_matformer_slice_without_its_config_is_refused() {
        let error = load_matformer_slice(None, Some("small")).unwrap_err();
        assert!(
            error.to_string().contains("matformer_config_path"),
            "{error}"
        );
        assert!(load_matformer_slice(None, None).unwrap().is_none());
    }
}

#[cfg(test)]
mod expert_slot_plan_tests {
    use super::{
        PLANNED_OFFLOAD_CONTEXT, plan_expert_slots, planned_offload_context, shrink_expert_slots,
    };

    #[test]
    fn an_asked_context_replaces_the_planned_default() {
        let window = 256 * 1024;
        assert_eq!(
            planned_offload_context(4096, 0, window, false),
            PLANNED_OFFLOAD_CONTEXT
        );
        assert_eq!(planned_offload_context(4096, 8192, window, false), 8192);
        assert_eq!(planned_offload_context(4096, 0, 2048, false), 4096);
        assert_eq!(planned_offload_context(65536, 8192, window, false), 65536);
        // a host K/V plans the whole window unless a context was asked for
        assert_eq!(planned_offload_context(4096, 0, window, true), window);
        assert_eq!(planned_offload_context(4096, 8192, window, true), 8192);
    }

    const EXPERTS: usize = 256;

    // a model whose weights fit with `cached` experts per layer at the long context, or `short` at the short one
    fn plan(cached: Option<usize>, short: Option<usize>) -> Option<(usize, u8)> {
        plan_expert_slots(EXPERTS, [0u8, 1], |slots, context| {
            let limit = if context == 0 { cached } else { short };
            Ok(match (slots, limit) {
                (None, _) => limit == Some(EXPERTS),
                (Some(slots), Some(limit)) => slots <= limit,
                (Some(_), None) => false,
            })
        })
        .unwrap()
    }

    #[test]
    fn a_model_that_fits_resident_caches_nothing() {
        assert_eq!(plan(Some(EXPERTS), None), None);
    }

    #[test]
    fn the_most_slots_that_fit_win_in_sixty_fourths_of_the_experts() {
        assert_eq!(plan(Some(202), None), Some((200, 0)));
        assert_eq!(plan(Some(3), None), Some((0, 0)));
    }

    #[test]
    fn resident_at_the_shorter_context_beats_slots_at_the_longer() {
        assert_eq!(plan(Some(200), Some(EXPERTS)), None);
    }

    #[test]
    fn the_shorter_context_is_tried_only_when_the_longer_fits_nothing() {
        assert_eq!(plan(None, Some(102)), Some((100, 1)));
        assert_eq!(plan(None, None), None);
    }

    #[test]
    fn a_requested_cache_shrinks_to_the_most_slots_below_it_that_fit() {
        let shrink = |requested, limit: Option<usize>| {
            shrink_expert_slots(requested, EXPERTS, |slots| {
                Ok(limit.is_some_and(|l| slots <= l))
            })
            .unwrap()
        };
        assert_eq!(shrink(160, Some(150)), Some(148));
        // never more than requested, even when more would fit
        assert_eq!(shrink(40, Some(200)), Some(36));
        assert_eq!(shrink(160, Some(0)), Some(0));
        assert_eq!(shrink(160, None), None);
    }
}

// a verify step's rows past the first, in every graph the decode step captures (one a batch bucket up to the serving
// capacity), and a recurrent target's per-sequence replay state beside each graph, which hold them after the paged
// cache is sized
fn reserve_speculative_rows(
    paged_attn_config: &mut Option<crate::paged_attention::PagedAttentionConfig>,
    loader: &dyn crate::pipeline::loaders::DeviceMappedModelLoader,
    config: &str,
    device: &Device,
) -> anyhow::Result<()> {
    let Some(cfg) = paged_attn_config.as_mut() else {
        return Ok(());
    };
    let rows = cfg.speculative_query_rows;
    if rows <= 1 {
        return Ok(());
    }
    let row_bytes = loader.speculative_row_bytes(config)?.unwrap_or(0);
    // a verify graph keeps each sequence's starting recurrent state, which a rejected tail replays from; with
    // checkpoint lanes it logs transitions instead (about a MiB)
    let state_bytes =
        if cfg!(feature = "cuda") && device.is_cuda() && cfg.recurrent_checkpoint_lanes <= 1 {
            loader
                .model_config_for(config, device, Some(cfg.kv_layout()))?
                .recurrent_state_bytes_per_sequence()
        } else {
            0
        };
    if row_bytes == 0 && state_bytes == 0 {
        return Ok(());
    }
    let serving = cfg.serving_capacity.unwrap_or(1);
    // the sequences summed over each batch bucket's graph up to `max_batch`
    let graph_sequences = |rows: usize, max_batch: usize| -> usize {
        #[cfg(feature = "cuda")]
        let sequences = (1..=max_batch)
            .filter_map(|batch| {
                inference_nn::cuda::graph_capture::cuda_graph_batch_bucket(
                    inference_nn::cuda::graph_capture::CudaGraphComponent::Target,
                    rows,
                    batch,
                )
            })
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .sum::<usize>();
        #[cfg(not(feature = "cuda"))]
        let sequences = {
            let _ = rows;
            max_batch
        };
        sequences
    };
    let mut depths = vec![(rows, graph_sequences(rows, serving))];
    // an auto-depth target's shallower graphs too, which otherwise evict each other and the full depth's once the
    // cache has filled the card
    if cfg.speculative_auto_depth {
        let small_batches = serving.min(crate::speculative::AUTO_EXTRA_DEPTH_GRAPH_MAX_BATCH);
        for &depth in loader.speculative_auto_depths() {
            if depth > 0 && depth + 1 < rows {
                depths.push((depth + 1, graph_sequences(depth + 1, small_batches)));
            }
        }
    }
    let row_part = depths
        .iter()
        .map(|&(rows, sequences)| row_bytes.saturating_mul(rows - 1).saturating_mul(sequences))
        .fold(0usize, usize::saturating_add);
    let state_part = speculative_state_bytes(
        state_bytes,
        depths.iter().map(|&(_, sequences)| sequences).sum(),
        serving,
        device,
    )?;
    let bytes = row_part.saturating_add(state_part);
    info!(
        mb = bytes.div_ceil(1024 * 1024),
        state_mb = state_part.div_ceil(1024 * 1024),
        "Reserving speculative verify rows in the captured graphs"
    );
    *cfg = cfg.with_base_device_memory_reservation(bytes)?;
    Ok(())
}

// the replay states of `sequences` graph slots, up to what the graph cache keeps before it evicts (its largest entry
// a `largest_batch` graph's)
fn speculative_state_bytes(
    state_bytes: usize,
    sequences: usize,
    largest_batch: usize,
    device: &Device,
) -> anyhow::Result<usize> {
    if state_bytes == 0 {
        return Ok(0);
    }
    let all = state_bytes.saturating_mul(sequences);
    #[cfg(feature = "cuda")]
    {
        let total = crate::MemoryUsage.query(device)?.total();
        let budget = crate::pipeline::cuda_graph::configured_spec_state_budget(
            total,
            state_bytes.saturating_mul(largest_batch),
        );
        Ok(all.min(budget))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (largest_batch, device);
        Ok(all)
    }
}
