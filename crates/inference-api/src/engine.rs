//! A loaded engine and the operations it serves, as OpenAI-style requests and responses.

use std::sync::Arc;

use futures::StreamExt;
use inference_core::{
    CalibrationAction, CalibrationStatus, ChatCompletionResponse, CompletionResponse,
    EmbeddingPart, ImageGenerationResponse, InferenceRs, MtpConfig, MtpDraftSamplingMethod,
    Response, SandboxPolicy, SerializedSession,
};
use inference_selection::quant;
use inference_tensor::Device;
use serde::Serialize;

use crate::transcription_session::{TranscriptionSession, pcm16_samples};
use crate::{
    agentic::AgenticDefaults,
    agentic::{ApprovalDecisionRequest, ApprovalDecisionResponse, resolve_approval},
    api_error::{ApiError, ApiErrorKind, ModelErrorMessage},
    audio_buffers::{AudioBufferDeleted, AudioBufferObject, AudioBuffers, OwnedBuffers},
    engine_chat::{ChatEngine, ChatStream, ChatStreamEvent, collect_chat, tokenize_chat},
    engine_completion::{CompletionStream, collect_completion, prepare_completion},
    engine_embeddings::{EmbeddingError, embed, parts_message},
    engine_logits::{PromptLogits, PromptLogitsRequest, prompt_logits},
    files::{
        self, ContainerFileListObject, ContainerFileMetadata, FileBody, FileDeleted,
        FileListObject, FileMetadata, FileUpload,
    },
    generation::{
        MusicAudio, SpeechAudio, detect_voice_activity, diarize, edit_image, generate_image,
        generate_music, generate_speech, identify_language, transcribe,
    },
    inference_for_server_builder::{
        InferenceRsForServerBuilder, ModelConfig, ModelLoadSettings, defaults, init_device,
        parse_device_layers,
    },
    logits_processors::{CustomLogitsProcessor, LogitsProcessors},
    lora_adapters::{
        ListLoraAdaptersQuery, LoadLoraAdapterRequest, LoraAdapterApiConfig,
        LoraAdapterListResponse, LoraAdapterObject, UnloadLoraAdapterRequest, list_adapters,
        load_adapter, unload_adapter,
    },
    lora_routing::{DEFAULT_MODEL_ID, is_resolvable_lora_adapter_model, list_lora_adapter_models},
    media_source::MediaAttachments,
    models::{
        CacheStats, DefaultModel, ModelAlias, ModelOperationRequest, ModelRemoved, ModelServed,
        ModelStatus, ModelStatusResponse, SpeculativeStats, add_model_alias, cache_stats,
        list_models, model_status, reload_model, remove_model, set_default_model,
        speculative_stats, unload_model,
    },
    openai::{
        AudioBufferRequest, ChatCompletionRequest, CompletionRequest, DecisionRequest,
        DecisionResponse, DiarizationOutput, DiarizationRequest, EmbeddingRequest,
        EmbeddingResponse, ImageEditRequest, ImageGenerationRequest, LanguageIdRequest,
        LanguageIdResponse, ModelObjects, MusicGenerationRequest, OpenAiToolSurface, RerankRequest,
        RerankResponse, SpeechGenerationRequest, TranscriptionOutput, TranscriptionRequest,
        TranscriptionSessionRequest, VoiceActivityRequest, VoiceActivityResponse,
    },
    operations::{
        self, CalibrationApplyRequest, CalibrationTarget, DetokenizeRequest, DetokenizeResponse,
        McpToolList, McpToolObject, ReIsqRequest, ReIsqResponse, SessionDeleted,
        SessionForkRequest, SessionList, SessionStored, TokenizeRequest, TokenizeResponse,
    },
    registry::HostTools,
    request_body::JsonRequest,
    skill_store::{
        AnthropicSkillVersionListObject, AnthropicSkillVersionObject, SkillFiles, SkillListObject,
        SkillStore, skill_api_error,
    },
    types::SharedInferenceRsState,
};

// The vocabulary of a spec and of the selection that builds one, so a client names it without depending on core.
pub use inference_core::{
    AgentPermission, AnyMoeSpec, AutoDeviceMapParams, CodeExecutionConfig, CodeExecutionPermission,
    DEFAULT_CODE_EXEC_TIMEOUT_SECS, DEFAULT_LORA_MAX_ADAPTERS, DEFAULT_LORA_MAX_BYTES,
    DEFAULT_LORA_MAX_RANK, DEFAULT_MAX_DECODE_STEPS_BEFORE_PREFILL, DEFAULT_MAX_NUM_BATCHED_TOKENS,
    DEFAULT_MAX_PREFILL_CHUNK_TOKENS, DEFAULT_MAX_TOOL_ROUNDS, DEFAULT_SHELL_TIMEOUT_SECS,
    DiffusionLoaderType, HfConfigOverrides, IsqOrganization, IsqType, LoraAdapterSpec,
    LoraRuntimeConfig, MAX_LORA_ALIAS_BYTES, McpClientConfig, ModelDType, NetworkMode,
    NormalLoaderType, PagedCacheLayers, PagedCacheLayersState, PagedCacheType, SandboxMode,
    SandboxProfile, SearchEmbeddingModel, ShellConfig, SpeechLoaderType, TokenSource,
    TranscriptionLoaderType, UqffWriteConfig, expand_isq_value, parse_isq_value,
};
pub use inference_core::{
    DEFAULT_CALIBRATION_CHUNK, Exl3WriteConfig, HessiansConfig, InOrderQuantizeConfig,
    KldScoreConfig, MeasureConfig,
};
pub use inference_selection::{
    MmprojSelection, ModelSelected, SpeechGenerationSpec, get_auto_device_map_params,
};
// What an in-process approver sees and answers, for `Engine::chat_with_approver`.
pub use inference_core::{
    AgentToolApproval, AgentToolApprovalCallback, AgentToolApprovalDecision,
    AgentToolApprovalHandler,
};
// The types `EngineCallbacks` carries: host tools, the search callback and the load progress sink a client registers.
pub use inference_core::{
    CalledFunction, SearchCallback, SearchFunctionParameters, SearchResult, Tool, ToolCallContext,
    ToolCallbackKind, ToolCallbackWithTool,
};

const ONE_MODEL_SOURCE: &str = "give either `model` or `models`, not both";
const DEFAULT_WITHOUT_MODELS: &str =
    "`default_model_id` picks one of `models`; with `model`, use `model_id`";
const ANYMOE_WITH_MODELS: &str = "`anymoe` wraps the single `model`; give `model`, not `models`";
const REVISION_WITH_MODELS: &str = "`runtime.hf_revision` names a revision of `model`; with `models`, give each its own `hf_revision`";
const MODEL_ID_WITH_MODELS: &str =
    "`model_id` names `model`; with `models`, give each its own `model_id`";
const ID_WITHOUT_MODEL: &str =
    "`model_id` and `default_model_id` name a model; an engine without one starts empty";
const PAGED_CACHE_ONE_SIZE: &str =
    "paged_cache takes at most one of context_len, memory_mb and memory_fraction";
const CODE_EXECUTION_UNAVAILABLE: &str =
    "code execution and the shell tool need a build with the `code-execution` feature";
// How an added model's spec is named in its errors.
const ADDED_MODEL: &str = "spec";
const QUANT_WITH_ISQ: &str = "`quant` picks the quantization itself; drop `isq`";
/// The prefix cache directory's default size cap, in GiB.
pub const DEFAULT_PREFIX_CACHE_DISK_GIB: u64 = 64;
/// Minutes a prefix cache directory entry outlives its last use when its request names no TTL of its own.
pub const DEFAULT_PREFIX_CACHE_DISK_TTL_MINS: u64 = 60;
/// Tokens between a long prompt's recurrent checkpoints in the host prefix cache, the most a divergence redoes.
pub const DEFAULT_PREFIX_CACHE_CHECKPOINT_TOKENS: usize = 16_384;
/// Host memory the prefix cache keeps evicted entries in when no size is given, in GiB, at most
/// `1 / PREFIX_CACHE_RAM_SHARE` of the machine's memory. A hybrid model's GPU checkpoint slots are few, and an agent's
/// turns would otherwise evict the snapshot a new question over the same context resumes from.
pub const DEFAULT_PREFIX_CACHE_RAM_GIB: u64 = 8;
const PREFIX_CACHE_RAM_SHARE: u64 = 8;
const BYTES_PER_GIB: u64 = 1 << 30;
const SECS_PER_MIN: u64 = 60;
/// Sequences a model serves at once unless told otherwise, shared by `inference serve` and specs. Low, since each one
/// holds memory for its whole life (a hybrid model's recurrent state is ~150 MB per sequence at 27B); a busy shared
/// server raises it.
pub const DEFAULT_MAX_SEQS: usize = 4;

/// What to load and how to run it: the JSON form of the options `inference serve` takes. With neither `model` nor
/// `models` the engine starts empty, and `add_model` loads what it serves.
#[derive(Debug, Clone, Default, inference_json::FromJson, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct EngineSpec {
    /// The one model to serve; give `models` instead to serve several.
    #[serde(default)]
    pub model: Option<ModelSelected>,
    /// The id requests use for `model`; defaults to the model's own id.
    #[serde(default)]
    pub model_id: Option<String>,
    /// Several models served by one engine, each with its own overrides of the runtime settings.
    #[serde(default)]
    pub models: Vec<ModelSpec>,
    /// Which of `models` a request without a `model` goes to; defaults to the first.
    #[serde(default)]
    pub default_model_id: Option<String>,
    #[serde(default)]
    pub runtime: RuntimeSpec,
    #[serde(default)]
    pub agentic: AgenticSpec,
    #[serde(default)]
    pub adapters: AdapterSpec,
    #[serde(default)]
    pub skills: SkillsSpec,
    /// Mixes the model's MLPs with expert models' through a trained gate.
    #[serde(default)]
    pub anymoe: Option<AnyMoeSpec>,
}

/// One of several models an engine serves; unset settings fall back to `runtime`'s.
#[derive(Debug, Clone, inference_json::FromJson, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelSpec {
    pub model: ModelSelected,
    /// The id requests use for this model; defaults to the model's own id.
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub chat_template: Option<String>,
    #[serde(default)]
    pub jinja_explicit: Option<String>,
    #[serde(default)]
    pub max_model_len: Option<usize>,
    /// Residual activation blocks for this model's quantized matmuls forced on or off, in place of
    /// `runtime.residual_activations`.
    #[serde(default)]
    pub residual_activations: Option<bool>,
    #[serde(default)]
    #[schema(value_type = Option<Object>)]
    pub hf_config_overrides: Option<HfConfigOverrides>,
    #[serde(default)]
    pub device_layers: Option<Vec<String>>,
    #[serde(default)]
    pub isq: Option<String>,
    #[serde(default)]
    pub encoder_cache_memory_bytes: Option<usize>,
    /// Hub revision (branch, tag or commit) to load; the default branch when unset.
    #[serde(default)]
    pub hf_revision: Option<String>,
    /// Tokens of context this model's paged KV cache holds, in place of `runtime.paged_cache`'s size.
    #[serde(default)]
    pub paged_context_len: Option<usize>,
    /// This model's paged KV cache storage (`auto`, `f8e4m3`, `q4`, `q8/q4`), in place of `runtime.paged_cache`'s.
    #[serde(default)]
    pub paged_cache_type: Option<PagedCacheType>,
    /// This model's per-layer cache storage (`0=q8,20-27=q6` or `uniform`), in place of `runtime.paged_cache`'s.
    #[serde(default)]
    pub paged_cache_layers: Option<PagedCacheLayers>,
    /// This model's attention K/V in host memory (or not), in place of `runtime.paged_cache`'s.
    #[serde(default)]
    pub paged_kv_on_host: Option<bool>,
    /// Speculative decoding for this model; `runtime.mtp` applies to the first model only.
    #[serde(default)]
    pub mtp: Option<MtpSpec>,
    /// Sequences this model serves at once, in place of `runtime.max_seqs`.
    #[serde(default)]
    pub max_seqs: Option<usize>,
    /// Registered without loading: the model loads on its first request (and can be evicted later). Needs
    /// `model_id`, since its own id is only known once it has loaded.
    #[serde(default)]
    pub lazy: bool,
    /// Never evicted to make room for another model; models are evictable by default.
    #[serde(default)]
    pub pinned: bool,
    /// Control vectors the model is steered by from its first request (not for a lazy model: set them once it has
    /// loaded).
    #[serde(default)]
    pub control_vectors: Option<crate::operations::ControlVectors>,
    /// In place of `runtime.recipe_vision` for this model: a checkpoint loaded through its recipe (Inkling 2's) loads
    /// its vision tower too.
    #[serde(default)]
    pub recipe_vision: Option<bool>,
}

impl ModelSpec {
    // the engine's recipe options, this model's vision choice in place of the engine's
    fn recipes(
        &self,
        recipes: &inference_selection::recipes::RecipeOptions,
    ) -> inference_selection::recipes::RecipeOptions {
        let mut recipes = recipes.clone();
        if let Some(vision) = self.recipe_vision {
            recipes.vision = vision;
        }
        recipes
    }
}

// the default RAM tier, shrunk on a machine with little memory
fn default_prefix_cache_ram_bytes() -> u64 {
    let cap = DEFAULT_PREFIX_CACHE_RAM_GIB.saturating_mul(BYTES_PER_GIB);
    match inference_core::MemoryUsage.query(&Device::Cpu) {
        Ok(memory) => cap.min(memory.total() as u64 / PREFIX_CACHE_RAM_SHARE),
        Err(_) => cap,
    }
}

impl ModelSpec {
    fn into_config(self, label: &str) -> Result<ModelConfig, EngineLoadError> {
        if let Some(device_layers) = &self.device_layers {
            parse_device_layers(device_layers)
                .map_err(|error| EngineLoadError::InvalidSpec(format!("{label}: {error:#}")))?;
        }
        let zero = |field: &str| {
            EngineLoadError::InvalidSpec(format!("{label}.{field} must be at least 1"))
        };
        if self.max_model_len == Some(0) {
            return Err(zero("max_model_len"));
        }
        if self.encoder_cache_memory_bytes == Some(0) {
            return Err(zero("encoder_cache_memory_bytes"));
        }
        if self.paged_context_len == Some(0) {
            return Err(zero("paged_context_len"));
        }
        if self.max_seqs == Some(0) {
            return Err(zero("max_seqs"));
        }
        if self.lazy && self.control_vectors.is_some() {
            return Err(EngineLoadError::InvalidSpec(format!(
                "{label}: a lazy model takes its control vectors once it has loaded"
            )));
        }
        if self.lazy && self.model_id.is_none() {
            return Err(EngineLoadError::InvalidSpec(format!(
                "{label}: a lazy model needs model_id, since its own id is only known once it has loaded"
            )));
        }
        // The builder names a model in its errors by this key; the alias is what requests use.
        let key = self.model_id.clone().unwrap_or_else(|| label.to_string());
        let mut config = ModelConfig::new(key, self.model);
        config.alias = self.model_id;
        config.chat_template = self.chat_template;
        config.jinja_explicit = self.jinja_explicit;
        config.max_model_len = self.max_model_len;
        config.residual_activations = self.residual_activations;
        config.hf_config_overrides = self.hf_config_overrides;
        config.num_device_layers = self.device_layers;
        config.in_situ_quant = self.isq;
        config.hf_revision = self.hf_revision;
        config.paged_context_len = self.paged_context_len;
        config.paged_cache_type = self.paged_cache_type;
        config.paged_cache_layers = self.paged_cache_layers;
        config.paged_kv_on_host = self.paged_kv_on_host;
        config.max_seqs = self.max_seqs;
        config.lazy = self.lazy;
        config.pinned = self.pinned;
        config.mtp = self.mtp.map(MtpSpec::into_config).transpose()?;
        if let Some(bytes) = self.encoder_cache_memory_bytes {
            config = config.with_encoder_cache_memory_bytes(bytes);
        }
        Ok(config)
    }
}

/// Where uploaded skills are kept; requests reference them from the shell tool.
#[derive(Debug, Clone, Default, inference_json::FromJson, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct SkillsSpec {
    /// Kept across loads and shareable between engines, each reading it as it was at load; without a root the engine
    /// keeps its skills in a directory of its own that goes away with it.
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    pub root: Option<std::path::PathBuf>,
}

impl SkillsSpec {
    fn open(self) -> Result<(SkillStore, Option<tempfile::TempDir>), EngineLoadError> {
        let invalid =
            |error: anyhow::Error| EngineLoadError::InvalidSpec(format!("skills: {error:#}"));
        match self.root {
            Some(root) => Ok((SkillStore::new(root).map_err(invalid)?, None)),
            None => {
                let dir =
                    tempfile::tempdir().map_err(|error| EngineLoadError::Load(error.into()))?;
                let store =
                    SkillStore::new(dir.path().to_path_buf()).map_err(EngineLoadError::Load)?;
                Ok((store, Some(dir)))
            }
        }
    }
}

/// Host functions the agent loop calls: tools by name, and the backend behind `web_search_options`.
#[derive(Default)]
pub struct EngineCallbacks {
    /// Called by their definitions' names.
    pub tools: Vec<ToolCallbackWithTool>,
    pub search: Option<Arc<SearchCallback>>,
    /// Receives the progress of every model load in the process while the engine lives (its own load, models it adds
    /// or reloads, and any other engine's); it runs on the loading thread, so a panic in it fails the load.
    pub progress: Option<Arc<ProgressSink>>,
}

pub use inference_core::load_progress::{
    ProgressEvent, ProgressSink, ProgressSinkGuard, ProgressUnit, add_progress_sink,
};

/// Runtime LoRA adapter management; listing adapters is always allowed.
#[derive(Debug, Clone, Default, inference_json::FromJson, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct AdapterSpec {
    /// Allow loading and unloading adapters while the engine runs.
    #[serde(default)]
    pub runtime_updates: bool,
    /// The directory adapters must load from; relative adapter paths resolve under it.
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    pub root: Option<std::path::PathBuf>,
}

impl AdapterSpec {
    fn into_config(self) -> Result<LoraAdapterApiConfig, EngineLoadError> {
        let mut config = LoraAdapterApiConfig::default().with_enabled(self.runtime_updates);
        if let Some(root) = self.root {
            config = config.with_allowed_root(root);
        }
        config
            .prepare()
            .map_err(|error| EngineLoadError::InvalidSpec(format!("{error:#}")))
    }
}

#[derive(Debug, Clone, Default, inference_json::FromJson, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct RuntimeSpec {
    /// `auto` (the best available), `cpu`, `cuda:N`, `metal:N` or `vulkan:N`.
    #[serde(default)]
    pub device: Option<String>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub max_seqs: Option<usize>,
    /// Prefix cache capacity in sequences; 0 disables the prefix cache.
    #[serde(default)]
    pub prefix_cache_n: Option<usize>,
    /// Directory that keeps prefix cache entries on disk, so long sessions survive eviction and restarts (hybrid
    /// models on CUDA with paged attention); unset, and without `prefix_cache_ram_gib`, the cache stays in GPU memory.
    #[serde(default)]
    pub prefix_cache_dir: Option<String>,
    /// Most the prefix cache directory may hold, in GiB; the least recently used entries go first.
    #[serde(default)]
    pub prefix_cache_disk_gib: Option<u64>,
    /// Host memory for prefix cache entries, in GiB: in front of `prefix_cache_dir`, or on its own without one;
    /// unset gives 8 (at most an eighth of the machine's memory), 0 keeps none in memory.
    #[serde(default)]
    pub prefix_cache_ram_gib: Option<u64>,
    /// Tokens between a long prompt's recurrent checkpoints in the host prefix cache, so a request that diverges early
    /// in it (an edited earlier turn) redoes at most this many; default 16384, 0 keeps only the final ones.
    #[serde(default)]
    pub prefix_cache_checkpoint_tokens: Option<usize>,
    /// Minutes a host prefix cache entry (in memory or on disk) outlives its last use, unless its request names a TTL (an Anthropic
    /// `cache_control` breakpoint, or `prefix_cache_ttl_secs`); default 60.
    #[serde(default)]
    pub prefix_cache_disk_ttl_mins: Option<u64>,
    #[serde(default)]
    pub no_kv_cache: bool,
    #[serde(default)]
    pub chat_template: Option<String>,
    #[serde(default)]
    pub jinja_explicit: Option<String>,
    #[serde(default)]
    pub max_model_len: Option<usize>,
    /// Quantized matmuls also read each int8 activation block's residual (f32-level products); unset leaves it to
    /// the model (on for models that need it, such as Gemma 4).
    #[serde(default)]
    pub residual_activations: Option<bool>,
    /// In-situ quantization, e.g. `q4k`.
    #[serde(default)]
    pub isq: Option<String>,
    /// Hub revision (branch, tag or commit) of `model`; each entry of `models` names its own.
    #[serde(default)]
    pub hf_revision: Option<String>,
    /// Paged attention: unset picks the device default.
    #[serde(default)]
    pub paged_attn: Option<bool>,
    /// `cache`, `none`, `env:VAR`, `literal:TOKEN` or `path:FILE`.
    #[serde(default)]
    pub token_source: Option<String>,
    /// Layers per device, as `--device-layers` takes them: `ORD:NUM` entries, or one count for device 0.
    #[serde(default)]
    pub device_layers: Option<Vec<String>>,
    /// An untied token embedding lives in pinned host memory the GPU reads over the bus, out of VRAM, with identical
    /// output; on unless set to false.
    #[serde(default)]
    pub embeddings_on_host: Option<bool>,
    /// A checkpoint whose fast paths read another format (Inkling 2's own, as recipe C) loads as that format, built
    /// from it once into a cache; on unless set to false.
    #[serde(default)]
    pub load_recipes: Option<bool>,
    /// Control vectors the model given in `model` is steered by from its first request.
    #[serde(default)]
    pub control_vectors: Option<crate::operations::ControlVectors>,
    /// A checkpoint loaded through its recipe (Inkling 2's) loads its vision tower too, written once beside the recipe
    /// as a projector; off unless set.
    #[serde(default)]
    pub recipe_vision: Option<bool>,
    /// Where built recipes are kept; unset, `INFERENCE_RS_RECIPE_DIR` or `~/.cache/inference-rs/recipes`.
    #[serde(default)]
    pub recipe_dir: Option<String>,
    /// MoE experts (GGUF, on CUDA) stay in host memory with this many per layer cached on the GPU, the CPU running
    /// the rest; unset keeps every expert in VRAM.
    #[serde(default)]
    pub moe_expert_cache: Option<usize>,
    #[serde(default)]
    pub paged_cache: PagedCacheSpec,
    #[serde(default)]
    pub mtp: Option<MtpSpec>,
    /// Most tokens one scheduler step batches across sequences; unset, 4096 or the prompt chunk if longer.
    #[serde(default)]
    #[schema(minimum = 1)]
    pub max_num_batched_tokens: Option<usize>,
    /// Longest prompt chunk one prefill step takes; unset, 512, or for MoE experts in host memory the longest chunk the
    /// expert cache leaves room for.
    #[serde(default)]
    #[schema(minimum = 1)]
    pub max_prefill_chunk_tokens: Option<usize>,
    /// Decode steps the scheduler runs before admitting a waiting prefill.
    #[serde(default)]
    #[schema(minimum = 1)]
    pub max_decode_steps_before_prefill: Option<usize>,
    /// The longest a running decode should wait between tokens while prompts prefill, in milliseconds: prompt steps
    /// beside decodes are sized to it from the measured prefill rate, and decodes wait at most one of them.
    #[serde(default)]
    #[schema(minimum = 1)]
    pub decode_latency_target_ms: Option<u64>,
    /// Byte budget for cached multimodal encoder outputs.
    #[serde(default)]
    pub encoder_cache_memory_bytes: Option<usize>,
    /// Merged recursively into the model's `config.json` before it loads.
    #[serde(default)]
    #[schema(value_type = Option<Object>)]
    pub hf_config_overrides: Option<HfConfigOverrides>,
    /// Appends each request and response to this file.
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    pub log: Option<std::path::PathBuf>,
    /// Periodic throughput logging; on unless set to false.
    #[serde(default)]
    pub throughput_logging: Option<bool>,
    /// Generate to `max_tokens` regardless of end-of-sequence tokens, as a benchmark needs.
    #[serde(default)]
    pub disable_eos_stop: bool,
}

impl RuntimeSpec {
    fn recipe_options(&self) -> inference_selection::recipes::RecipeOptions {
        inference_selection::recipes::RecipeOptions {
            enabled: self.load_recipes.unwrap_or(true),
            vision: self.recipe_vision.unwrap_or(false),
            dir: self.recipe_dir.as_ref().map(std::path::PathBuf::from),
        }
    }
}

fn nonzero(field: &str, value: usize) -> Result<std::num::NonZeroUsize, EngineLoadError> {
    std::num::NonZeroUsize::new(value)
        .ok_or_else(|| EngineLoadError::InvalidSpec(format!("runtime.{field} must be at least 1")))
}

/// How much the paged-attention KV cache holds; at most one of `context_len`, `memory_mb` and `memory_fraction`.
#[derive(Debug, Clone, Default, inference_json::FromJson, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct PagedCacheSpec {
    /// Tokens of context to allocate for; without a size the cache takes 90% of free device memory.
    #[serde(default)]
    pub context_len: Option<usize>,
    #[serde(default)]
    pub memory_mb: Option<usize>,
    /// Fraction of device memory, 0 to 1.
    #[serde(default)]
    pub memory_fraction: Option<f32>,
    /// Tokens per block.
    #[serde(default)]
    pub block_size: Option<usize>,
    #[serde(default)]
    pub cache_type: PagedCacheType,
    /// Per-layer storage on top of `cache_type`: `layers=type` items (`0=q8,20-27=q6`), or `uniform` for
    /// `cache_type` everywhere. Unset, a quantized type keeps the layers the model's profile (or, without one, the
    /// first cached layer) names as sensitive at higher widths.
    #[serde(default)]
    pub cache_layers: PagedCacheLayers,
    /// The model's attention K/V in host memory the GPU reads over the bus (CUDA, discrete Vulkan): the context is sized
    /// to the host's memory and the model's window, and layers a component keeps beside them (QSA's indexer keys) stay
    /// in VRAM. Attention reads cost bus bandwidth: QSA models gather their selected cells each step.
    #[serde(default)]
    pub kv_on_host: bool,
}

/// MTP speculative decoding, drafting with an assistant model or the head built into the checkpoint.
#[derive(Clone, Debug, Default, inference_json::FromJson, Serialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct MtpSpec {
    /// Assistant model id or path; unset uses the checkpoint's own MTP head.
    #[serde(default)]
    pub model: Option<String>,
    /// Draft tokens proposed per target step; with `auto_depth`, the most a step drafts.
    #[serde(default)]
    pub n_predict: Option<usize>,
    /// Each step drafts the depth that has paid best so far, from acceptance and measured step time.
    #[serde(default)]
    pub auto_depth: bool,
    #[serde(default)]
    pub draft_sampling: MtpDraftSampling,
    /// The assistant model's weight type, or a built-in head's draft-only `lm_head` copy's, e.g. `q5_0`; unset, the
    /// model's ISQ (`q8_0` for a GGUF's assistant model) and a built-in head drafts through the target's `lm_head`.
    #[serde(default)]
    pub draft_isq: Option<String>,
    /// Greedy verification also accepts a draft within this many nats of the target's top logit, so greedy output is
    /// no longer bit-exact argmax; unset or 0 accepts only the argmax.
    #[serde(default)]
    pub greedy_tolerance: Option<f32>,
    /// Draft a tree of `n_predict` nodes, verified in one target forward, instead of a chain: drafters with a
    /// candidate selector (UBTree, DFlash 2) on targets that verify trees; others draft the chain.
    #[serde(default)]
    pub draft_tree: bool,
    /// A checkpoint directory (safetensors) the built-in head's weights load from in place of the model's own, as an
    /// updated MTP module published after the model's quantization was made.
    #[serde(default)]
    pub checkpoint: Option<String>,
    /// The draft head reads only this many of the target head's clusters a draft row (FlashHead: the target verifies
    /// every draft, so this trades acceptance, never output, for a smaller read); unset, the whole head. Clustered
    /// once per head on CUDA and cached.
    #[serde(default)]
    pub draft_head_probes: Option<usize>,
}

#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    inference_json::FromJson,
    Serialize,
    utoipa::ToSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum MtpDraftSampling {
    /// Probabilistic drafting where the model supports it, else greedy.
    #[default]
    Auto,
    Greedy,
    Probabilistic,
}

impl From<MtpDraftSampling> for MtpDraftSamplingMethod {
    fn from(sampling: MtpDraftSampling) -> Self {
        match sampling {
            MtpDraftSampling::Auto => Self::Auto,
            MtpDraftSampling::Greedy => Self::Greedy,
            MtpDraftSampling::Probabilistic => Self::Probabilistic,
        }
    }
}

impl MtpSpec {
    fn into_config(self) -> Result<MtpConfig, EngineLoadError> {
        let draft_isq = self
            .draft_isq
            .map(|isq| {
                parse_isq_value(&isq, None).map_err(|error| {
                    EngineLoadError::InvalidSpec(format!("mtp.draft_isq `{isq}`: {error}"))
                })
            })
            .transpose()?;
        let greedy_tolerance = self.greedy_tolerance.unwrap_or(0.0);
        if !greedy_tolerance.is_finite() || greedy_tolerance < 0.0 {
            return Err(EngineLoadError::InvalidSpec(format!(
                "mtp.greedy_tolerance must be a non-negative number of nats, got {greedy_tolerance}"
            )));
        }
        if self.model.is_some() && self.checkpoint.is_some() {
            return Err(EngineLoadError::InvalidSpec(
                "mtp.checkpoint replaces the built-in head's weights; it does not apply to an assistant model".into(),
            ));
        }
        Ok(match self.model {
            Some(model) => MtpConfig::new(model, self.n_predict),
            None => MtpConfig::builtin(self.n_predict),
        }
        .with_draft_sampling_method(self.draft_sampling.into())
        .with_drafter_isq(draft_isq)
        .with_auto_depth(self.auto_depth && !self.draft_tree)
        .with_draft_tree(self.draft_tree)
        .with_greedy_tolerance(greedy_tolerance)
        .with_checkpoint(self.checkpoint)
        .with_draft_head_probes(self.draft_head_probes.filter(|&p| p > 0)))
    }
}

#[derive(Debug, Clone, Default, inference_json::FromJson, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct AgenticSpec {
    #[serde(default)]
    pub max_tool_rounds: Option<usize>,
    #[serde(default)]
    pub tool_dispatch_url: Option<String>,
    #[serde(default)]
    pub agent_permission: Option<AgentPermission>,
    /// Loads an embedding model that reranks web search results.
    #[serde(default)]
    pub search: Option<SearchSpec>,
    /// MCP servers whose tools the model may call.
    #[serde(default)]
    pub mcp: Option<McpClientConfig>,
    /// The Python code execution tool; needs a build with the `code-execution` feature.
    #[serde(default)]
    pub code_execution: Option<CodeExecutionConfig>,
    /// The shell tool, which also runs uploaded skills; needs a build with the `code-execution` feature.
    #[serde(default)]
    pub shell: Option<ShellConfig>,
    /// Sandboxes code execution and the shell unless their config gives its own policy: `auto` and `on` apply
    /// `sandbox_profile` with `sandbox_limits`, `off` runs them unsandboxed.
    #[serde(default)]
    pub sandbox: SandboxMode,
    /// The profile the sandbox starts from; defaults to `developer`.
    #[serde(default)]
    pub sandbox_profile: Option<SandboxProfile>,
    /// Overrides for the profile's limits.
    #[serde(default)]
    pub sandbox_limits: SandboxLimits,
}

/// Limits that replace a sandbox profile's; unset ones keep the profile's.
#[derive(Debug, Default, Clone, inference_json::FromJson, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct SandboxLimits {
    /// Per-session memory cap in MiB.
    #[serde(default)]
    pub max_memory_mb: Option<u64>,
    /// Per-session CPU time cap in seconds; raised to the tool's timeout where rlimits apply.
    #[serde(default)]
    pub max_cpu_secs: Option<u64>,
    /// Per-session process and thread cap.
    #[serde(default)]
    pub max_procs: Option<u32>,
    #[serde(default)]
    pub network: Option<NetworkMode>,
}

fn default_policy(
    mode: SandboxMode,
    profile: Option<SandboxProfile>,
    limits: &SandboxLimits,
) -> Option<SandboxPolicy> {
    if mode == SandboxMode::Off {
        return None;
    }
    // not `unwrap_or_default`: the profile type defaults to `restricted`, the spec to `developer`
    let mut policy = profile
        .unwrap_or(SandboxProfile::Developer)
        .default_policy();
    if let Some(max_memory_mb) = limits.max_memory_mb {
        policy.max_memory_mb = max_memory_mb;
    }
    if let Some(max_cpu_secs) = limits.max_cpu_secs {
        policy.max_cpu_secs = max_cpu_secs;
    }
    if let Some(max_procs) = limits.max_procs {
        policy.max_procs = max_procs;
    }
    if let Some(network) = limits.network {
        policy.network = network;
    }
    policy.strict = mode == SandboxMode::On;
    Some(policy)
}

#[derive(Debug, Clone, Default, inference_json::FromJson, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchSpec {
    #[serde(default)]
    pub embedding_model: SearchEmbeddingModel,
}

/// Why an engine did not load: the spec itself was unusable, or loading the model failed.
#[derive(Debug)]
pub enum EngineLoadError {
    InvalidSpec(String),
    /// A device or feature the spec asks for is not compiled into this build or is not present.
    Unavailable(String),
    Load(anyhow::Error),
}

impl std::fmt::Display for EngineLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidSpec(message) => write!(f, "invalid engine spec: {message}"),
            Self::Unavailable(message) => write!(f, "unavailable: {message}"),
            Self::Load(error) => write!(f, "{error:#}"),
        }
    }
}

impl std::error::Error for EngineLoadError {}

/// Resolves a spec's `quant` and GGUF projector; the model keeps the id it was given when resolution changes repository.
async fn resolve_model_source(
    model: ModelSelected,
    model_id: &mut Option<String>,
    isq: &mut Option<String>,
    token_source: &TokenSource,
    force_cpu: bool,
    inherited_isq: Option<&str>,
    recipes: &inference_selection::recipes::RecipeOptions,
) -> Result<ModelSelected, EngineLoadError> {
    // a checkpoint whose fast paths read another format loads as that format, built once into a cache
    let isq_applied = isq.as_deref().or(inherited_isq);
    let model = if inference_selection::recipes::may_take_recipe(&model, isq_applied, recipes)
        || inference_selection::recipes::may_take_gguf_recipe(&model, isq_applied, recipes)
    {
        let requested = match &model {
            ModelSelected::GGUF {
                quantized_model_id, ..
            } => Some(quantized_model_id.clone()),
            other => inference_selection::recipes::checkpoint_id(other).map(str::to_string),
        };
        let (isq, token_source, recipes) = (
            isq_applied.map(str::to_string),
            token_source.clone(),
            recipes.clone(),
        );
        let model = tokio::task::spawn_blocking(move || {
            inference_selection::recipes::with_load_recipe(
                model,
                isq.as_deref(),
                &token_source,
                None,
                &recipes,
            )
        })
        .await
        .map_err(|error| {
            EngineLoadError::Load(anyhow::anyhow!("the recipe build stopped: {error}"))
        })?
        .map_err(EngineLoadError::Load)?;
        // the model keeps the name it was asked for, not its recipe's cache directory
        if model_id.is_none() && matches!(model, ModelSelected::GGUF { .. }) {
            *model_id = requested;
        }
        model
    } else {
        model
    };
    if !model.needs_source_resolution() {
        return Ok(model);
    }
    if model.quant().is_some() && isq.is_some() {
        return Err(EngineLoadError::InvalidSpec(QUANT_WITH_ISQ.to_string()));
    }
    let resolved =
        quant::resolve_model_source(model, token_source, force_cpu, quant::QuantPolicy::Weights)
            .await
            .map_err(EngineLoadError::Load)?;
    if resolved.isq.is_some() {
        *isq = resolved.isq;
    }
    if model_id.is_none() {
        *model_id = resolved.requested_model_id;
    }
    Ok(resolved.model)
}

impl EngineSpec {
    async fn resolve_sources(&mut self) -> Result<(), EngineLoadError> {
        let settle = |model| quant::settle_local_source(model).map_err(EngineLoadError::Load);
        self.model = self.model.take().map(settle).transpose()?;
        for mut spec in std::mem::take(&mut self.models) {
            spec.model = settle(spec.model)?;
            self.models.push(spec);
        }
        let models = self
            .model
            .iter()
            .chain(self.models.iter().map(|spec| &spec.model));
        let runtime_isq = self.runtime.isq.clone();
        let recipes = self.runtime.recipe_options();
        let takes_recipe = |model: &ModelSelected| {
            inference_selection::recipes::may_take_recipe(model, runtime_isq.as_deref(), &recipes)
        };
        if !models
            .into_iter()
            .any(|model| model.needs_source_resolution() || takes_recipe(model))
        {
            return Ok(());
        }
        let token_source = match &self.runtime.token_source {
            Some(source) => source.parse().map_err(EngineLoadError::InvalidSpec)?,
            None => defaults::TOKEN_SOURCE,
        };
        // Listed models inherit `runtime.isq`, which would land on top of the resolved weights.
        let any_quant = self.models.iter().any(|spec| spec.model.quant().is_some());
        if any_quant && self.runtime.isq.is_some() {
            return Err(EngineLoadError::InvalidSpec(QUANT_WITH_ISQ.to_string()));
        }
        let force_cpu = self.runtime.device.as_deref() == Some("cpu");
        if let Some(model) = self.model.take() {
            let (model_id, isq) = (&mut self.model_id, &mut self.runtime.isq);
            self.model = Some(
                resolve_model_source(
                    model,
                    model_id,
                    isq,
                    &token_source,
                    force_cpu,
                    None,
                    &recipes,
                )
                .await?,
            );
        }
        for mut spec in std::mem::take(&mut self.models) {
            let model_recipes = spec.recipes(&recipes);
            let (model_id, isq) = (&mut spec.model_id, &mut spec.isq);
            spec.model = resolve_model_source(
                spec.model,
                model_id,
                isq,
                &token_source,
                force_cpu,
                runtime_isq.as_deref(),
                &model_recipes,
            )
            .await?;
            self.models.push(spec);
        }
        Ok(())
    }

    fn into_builder(self) -> Result<InferenceRsForServerBuilder, EngineLoadError> {
        let invalid = EngineLoadError::InvalidSpec;
        let runtime = self.runtime;
        let mut builder = InferenceRsForServerBuilder::new();
        builder = match (self.model, self.models.is_empty()) {
            (Some(model), true) => {
                if self.default_model_id.is_some() {
                    return Err(invalid(DEFAULT_WITHOUT_MODELS.to_string()));
                }
                builder
                    .with_model(model)
                    .with_model_id_override_optional(self.model_id)
            }
            (None, false) => {
                if self.model_id.is_some() {
                    return Err(invalid(MODEL_ID_WITH_MODELS.to_string()));
                }
                if runtime.hf_revision.is_some() {
                    return Err(invalid(REVISION_WITH_MODELS.to_string()));
                }
                if self.anymoe.is_some() {
                    return Err(invalid(ANYMOE_WITH_MODELS.to_string()));
                }
                for (index, model) in self.models.into_iter().enumerate() {
                    builder =
                        builder.add_model_config(model.into_config(&format!("models[{index}]"))?);
                }
                match self.default_model_id {
                    Some(id) => builder.with_default_model_id(id),
                    None => builder,
                }
            }
            (None, true) => {
                if self.anymoe.is_some() {
                    return Err(invalid(ANYMOE_WITH_MODELS.to_string()));
                }
                if self.model_id.is_some() || self.default_model_id.is_some() {
                    return Err(invalid(ID_WITHOUT_MODEL.to_string()));
                }
                builder
            }
            (Some(_), false) => return Err(invalid(ONE_MODEL_SOURCE.to_string())),
        };
        let recipes = runtime.recipe_options();
        let mut builder = builder
            .with_no_kv_cache(runtime.no_kv_cache)
            .with_chat_template_optional(runtime.chat_template)
            .with_jinja_explicit_optional(runtime.jinja_explicit)
            .with_max_model_len_optional(runtime.max_model_len)
            .with_residual_activations(runtime.residual_activations)
            .with_in_situ_quant_optional(runtime.isq)
            .with_recipes(recipes)
            .with_hf_revision_optional(runtime.hf_revision)
            .with_seed_optional(runtime.seed)
            .set_paged_attn(runtime.paged_attn)
            .with_max_seqs(runtime.max_seqs.unwrap_or(DEFAULT_MAX_SEQS));
        if let Some(prefix_cache_n) = runtime.prefix_cache_n {
            builder = builder.with_prefix_cache_n(prefix_cache_n);
        }
        let memory_bytes = match runtime.prefix_cache_ram_gib {
            Some(gib) => gib.saturating_mul(BYTES_PER_GIB),
            None => default_prefix_cache_ram_bytes(),
        };
        if runtime.prefix_cache_dir.is_some() || memory_bytes > 0 {
            builder = builder.with_prefix_store(Some(inference_core::PrefixStoreSettings {
                dir: runtime.prefix_cache_dir.map(Into::into),
                memory_bytes,
                capacity_bytes: runtime
                    .prefix_cache_disk_gib
                    .unwrap_or(DEFAULT_PREFIX_CACHE_DISK_GIB)
                    .saturating_mul(BYTES_PER_GIB),
                default_ttl: std::time::Duration::from_secs(
                    runtime
                        .prefix_cache_disk_ttl_mins
                        .unwrap_or(DEFAULT_PREFIX_CACHE_DISK_TTL_MINS)
                        .saturating_mul(SECS_PER_MIN),
                ),
                checkpoint_tokens: runtime
                    .prefix_cache_checkpoint_tokens
                    .unwrap_or(DEFAULT_PREFIX_CACHE_CHECKPOINT_TOKENS),
                model_identity: String::new(),
            }));
        }
        if let Some(token_source) = runtime.token_source {
            let token_source: TokenSource = token_source.parse().map_err(invalid)?;
            builder = builder.with_token_source(token_source);
        }
        if let Some(tokens) = runtime.max_num_batched_tokens {
            builder =
                builder.with_max_num_batched_tokens(nonzero("max_num_batched_tokens", tokens)?);
        }
        if let Some(on) = runtime.embeddings_on_host {
            builder = builder.with_embeddings_on_host(on);
        }
        builder = builder.with_moe_expert_cache(runtime.moe_expert_cache);
        if let Some(tokens) = runtime.max_prefill_chunk_tokens {
            builder =
                builder.with_max_prefill_chunk_tokens(nonzero("max_prefill_chunk_tokens", tokens)?);
        }
        if let Some(steps) = runtime.max_decode_steps_before_prefill {
            builder = builder.with_max_decode_steps_before_prefill(nonzero(
                "max_decode_steps_before_prefill",
                steps,
            )?);
        }
        if let Some(ms) = runtime.decode_latency_target_ms {
            builder = builder.with_decode_latency_target(std::time::Duration::from_millis(ms));
        }
        if let Some(bytes) = runtime.encoder_cache_memory_bytes {
            builder = builder.with_encoder_cache_memory_bytes(bytes);
        }
        builder = builder
            .with_hf_config_overrides_optional(runtime.hf_config_overrides)
            .with_log_optional(runtime.log.map(|path| path.to_string_lossy().into_owned()))
            .with_interactive_mode(!runtime.throughput_logging.unwrap_or(true))
            .with_disable_eos_stop(runtime.disable_eos_stop);
        let paged = runtime.paged_cache;
        let sizes = [
            paged.context_len.is_some(),
            paged.memory_mb.is_some(),
            paged.memory_fraction.is_some(),
        ];
        if sizes.into_iter().filter(|set| *set).count() > 1 {
            return Err(invalid(PAGED_CACHE_ONE_SIZE.to_string()));
        }
        if let Some(device_layers) = &runtime.device_layers {
            parse_device_layers(device_layers).map_err(|error| invalid(format!("{error:#}")))?;
        }
        builder = builder
            .with_num_device_layers_optional(runtime.device_layers)
            .with_paged_ctxt_len_optional(paged.context_len)
            .with_paged_attn_gpu_mem_optional(paged.memory_mb)
            .with_paged_attn_gpu_mem_usage_optional(paged.memory_fraction)
            .with_paged_attn_block_size_optional(paged.block_size)
            .with_paged_attn_cache_type(paged.cache_type)
            .with_paged_cache_layers(paged.cache_layers)
            .with_paged_kv_on_host(paged.kv_on_host)
            .with_mtp_config_optional(runtime.mtp.map(MtpSpec::into_config).transpose()?)
            .with_anymoe_optional(self.anymoe);
        let agentic = self.agentic;
        if let Some(search) = agentic.search {
            builder = builder
                .with_enable_search(true)
                .with_search_embedding_model(search.embedding_model);
        }
        if !cfg!(feature = "code-execution")
            && (agentic.code_execution.is_some() || agentic.shell.is_some())
        {
            return Err(EngineLoadError::Unavailable(
                CODE_EXECUTION_UNAVAILABLE.to_string(),
            ));
        }
        let sandbox = default_policy(
            agentic.sandbox.resolve(),
            agentic.sandbox_profile,
            &agentic.sandbox_limits,
        );
        let code_execution = agentic.code_execution.map(|mut config| {
            config.sandbox_policy = config.sandbox_policy.or_else(|| sandbox.clone());
            config
        });
        let shell = agentic.shell.map(|mut config| {
            config.sandbox_policy = config.sandbox_policy.or(sandbox);
            config
        });
        builder = builder
            .with_mcp_config_optional(agentic.mcp)
            .with_code_exec_config_optional(code_execution)
            .with_shell_config_optional(shell);
        builder = match runtime.device.as_deref() {
            None | Some("auto") => builder,
            Some("cpu") => builder.with_cpu(true),
            Some(device) => builder.with_device(explicit_device(device, runtime.seed)?),
        };
        Ok(builder)
    }
}

/// The device `auto` (or `None`), `cpu`, `cuda:N`, `metal:N` or `vulkan:N` names.
pub fn named_device(device: Option<&str>) -> anyhow::Result<Device> {
    match device {
        None | Some("auto") => init_device(false, None),
        Some("cpu") => Ok(Device::Cpu),
        Some(device) => Ok(explicit_device(device, None)?),
    }
}

pub(crate) fn explicit_device(device: &str, seed: Option<u64>) -> Result<Device, EngineLoadError> {
    let invalid = || {
        EngineLoadError::InvalidSpec(format!(
            "device `{device}` is not one of auto, cpu, cuda:N, metal:N, vulkan:N"
        ))
    };
    let (kind, ordinal) = device.split_once(':').ok_or_else(invalid)?;
    let ordinal: usize = ordinal.parse().map_err(|_| invalid())?;
    let device = match kind {
        "cuda" => Device::new_cuda(ordinal),
        "metal" => Device::new_metal(ordinal),
        "vulkan" => Device::new_vulkan(ordinal),
        _ => return Err(invalid()),
    }
    .map_err(|error| EngineLoadError::Unavailable(format!("device {device}: {error}")))?;
    // An explicit device skips the builder's own device setup, which is where the seed is applied.
    if let Some(seed) = seed {
        device
            .set_seed(seed)
            .map_err(|error| EngineLoadError::Load(error.into()))?;
    }
    Ok(device)
}

/// A loaded engine. Cloning shares it.
#[derive(Clone)]
pub struct Engine {
    chat: ChatEngine,
    adapters: LoraAdapterApiConfig,
    models: Arc<ModelLoadSettings>,
    // Removed with the last clone, when the engine owns its skill directory.
    _skill_dir: Option<Arc<tempfile::TempDir>>,
    // Unregistered with the last clone.
    _progress: Option<Arc<inference_core::load_progress::ProgressSinkGuard>>,
    /// Resolves media sources the engine does not read itself; without one, only attachments and data: URLs work.
    media_fetcher: Option<Arc<dyn crate::media_source::MediaFetcher>>,
    audio_buffers: Arc<AudioBuffers>,
}

impl Engine {
    fn new(chat: ChatEngine, adapters: LoraAdapterApiConfig, models: ModelLoadSettings) -> Self {
        Self {
            chat,
            adapters,
            models: Arc::new(models),
            _skill_dir: None,
            _progress: None,
            media_fetcher: None,
            audio_buffers: Arc::default(),
        }
    }

    fn with_skill_dir(mut self, dir: Option<tempfile::TempDir>) -> Self {
        self._skill_dir = dir.map(Arc::new);
        self
    }

    fn with_progress(
        mut self,
        progress: Option<Arc<inference_core::load_progress::ProgressSinkGuard>>,
    ) -> Self {
        self._progress = progress;
        self
    }

    pub async fn load(spec: EngineSpec) -> Result<Self, EngineLoadError> {
        Self::load_with_callbacks(spec, EngineCallbacks::default()).await
    }

    pub async fn load_with_callbacks(
        mut spec: EngineSpec,
        callbacks: EngineCallbacks,
    ) -> Result<Self, EngineLoadError> {
        // registered before the load, which is the first thing it reports
        let progress = callbacks
            .progress
            .map(|sink| Arc::new(inference_core::load_progress::add_progress_sink(sink)));
        let adapters = std::mem::take(&mut spec.adapters).into_config()?;
        let (skill_store, skill_dir) = std::mem::take(&mut spec.skills).open()?;
        let agentic = AgenticDefaults {
            max_tool_rounds: spec.agentic.max_tool_rounds,
            tool_dispatch_url: spec.agentic.tool_dispatch_url.clone(),
            agent_permission: spec.agentic.agent_permission,
            approval_broker: Default::default(),
        };
        spec.resolve_sources().await?;
        let steering = spec.runtime.control_vectors.take();
        let mut builder = spec.into_builder()?;
        if let Some(search) = callbacks.search {
            builder = builder.with_search_callback(search);
        }
        for tool in callbacks.tools {
            builder = builder.with_tool_callback(tool.tool.function.name.clone(), tool);
        }
        let models = builder
            .model_load_settings()
            .map_err(EngineLoadError::Load)?;
        let state = builder.build().await.map_err(EngineLoadError::Load)?;
        let engine = Self::new(
            ChatEngine {
                state,
                agentic,
                skill_store: Some(Arc::new(skill_store)),
                owner: None,
                logits_processors: LogitsProcessors::default(),
                host_tools: HostTools::default(),
            },
            adapters,
            models,
        )
        .with_skill_dir(skill_dir)
        .with_progress(progress);
        if let Some(vectors) = steering {
            engine.steer_after_load(None, vectors).await?;
        }
        Ok(engine)
    }

    // a load's control vectors, set once the model serves
    async fn steer_after_load(
        &self,
        model: Option<String>,
        vectors: crate::operations::ControlVectors,
    ) -> Result<(), EngineLoadError> {
        self.set_control_vectors(crate::operations::SetControlVectorsRequest { model, vectors })
            .await
            .map(|_| ())
            .map_err(|error| {
                EngineLoadError::Load(anyhow::anyhow!("control vectors: {}", error.message))
            })
    }

    pub async fn load_json(
        spec: &[u8],
        callbacks: EngineCallbacks,
    ) -> Result<Self, EngineLoadError> {
        let spec = inference_json::from_slice(spec)
            .map_err(|error| EngineLoadError::InvalidSpec(error.to_string()))?;
        Self::load_with_callbacks(spec, callbacks).await
    }

    pub(crate) fn state(&self) -> &SharedInferenceRsState {
        &self.chat.state
    }

    /// The same engine acting for `owner`: its sessions, files and stored responses are that owner's alone.
    pub fn for_owner(&self, owner: impl Into<String>) -> Self {
        let mut scoped = self.clone();
        scoped.chat.owner = Some(owner.into());
        scoped
    }

    /// The same engine with `fetcher` resolving the media sources a request names that are neither attachments nor
    /// data: URLs (http URLs, paths, a host's own schemes), under the host's policy.
    pub fn with_media_fetcher(&self, fetcher: Arc<dyn crate::media_source::MediaFetcher>) -> Self {
        let mut fetching = self.clone();
        fetching.media_fetcher = Some(fetcher);
        fetching
    }

    // a request's attachments, with this engine's fetcher and its owner's audio buffers for what they do not hold
    fn media(&self, media: MediaAttachments) -> MediaAttachments {
        media
            .with_fetcher(self.media_fetcher.clone())
            .with_buffers(self.owned_audio_buffers())
    }

    fn owned_audio_buffers(&self) -> OwnedBuffers {
        OwnedBuffers {
            buffers: self.audio_buffers.clone(),
            state: self.state().clone(),
            owner: self.chat.owner.clone(),
        }
    }

    /// Who this engine acts for; `None` when unscoped.
    pub fn owner(&self) -> Option<&str> {
        self.chat.owner.as_deref()
    }

    /// Makes `processor` selectable by `name` in a chat or completion request's `logits_processors`.
    pub fn register_logits_processor(
        &self,
        name: impl Into<String>,
        processor: Arc<dyn CustomLogitsProcessor>,
    ) -> Result<(), ApiError> {
        self.chat.logits_processors.register(name.into(), processor)
    }

    /// Requests already running keep the processor; new ones naming it are refused.
    pub fn unregister_logits_processor(&self, name: &str) -> Result<(), ApiError> {
        self.chat.logits_processors.unregister(name)
    }

    /// Makes `tool` one a chat request can offer the model by naming it in `host_tools`.
    pub fn register_tool(&self, tool: ToolCallbackWithTool) -> Result<(), ApiError> {
        self.chat
            .host_tools
            .register(tool.tool.function.name.clone(), tool)
    }

    /// Requests already running keep the tool; new ones naming it are refused.
    pub fn unregister_tool(&self, name: &str) -> Result<(), ApiError> {
        self.chat.host_tools.unregister(name)
    }

    /// Stops the engine threads and waits for them; fails while another clone of this engine is alive.
    pub async fn shutdown(self) -> Result<(), String> {
        let Self { chat, .. } = self;
        chat.state.shutdown().await
    }

    pub fn adapter_config(&self) -> &LoraAdapterApiConfig {
        &self.adapters
    }

    pub fn agent_permission(&self) -> Option<AgentPermission> {
        self.chat.agentic.agent_permission
    }

    /// The device the engine loads its models on.
    pub fn device(&self) -> &Device {
        self.models.device()
    }

    /// The model a request without `model` goes to.
    pub fn default_model_id(&self) -> Option<String> {
        self.state().get_default_model_id().ok().flatten()
    }

    /// Whether `model` names a served model, the `default` alias, or one of the LoRA adapters.
    pub fn model_served(&self, model: &str) -> bool {
        if model == DEFAULT_MODEL_ID {
            return self.default_model_id().is_some();
        }
        let base = self
            .state()
            .get_model_status(model)
            .ok()
            .flatten()
            .is_some();
        base || list_lora_adapter_models(self.state())
            .is_ok_and(|models| is_resolvable_lora_adapter_model(&models, model))
    }

    /// Runs a chat completion to its end; `media` holds the buffers its `media://N` sources name.
    pub async fn chat(
        &self,
        mut request: ChatCompletionRequest,
        media: MediaAttachments,
    ) -> Result<ChatCompletionResponse, ApiError> {
        request.stream = Some(false);
        let prepared = self.prepare(request, media).await?;
        self.collect_prepared_chat(prepared).await
    }

    /// Runs a chat completion to its end, with `approver` answering its tool approvals in this process.
    pub async fn chat_with_approver(
        &self,
        mut request: ChatCompletionRequest,
        media: MediaAttachments,
        approver: AgentToolApprovalHandler,
    ) -> Result<ChatCompletionResponse, ApiError> {
        request.stream = Some(false);
        let state = self.state().clone();
        let prepared = self
            .chat
            .prepare_with_approver(request, self.media(media), approver)
            .await
            .map_err(|error| error.into_api_error(state))?;
        self.collect_prepared_chat(prepared).await
    }

    async fn collect_prepared_chat(
        &self,
        prepared: crate::engine_chat::PreparedChat,
    ) -> Result<ChatCompletionResponse, ApiError> {
        let mut rx = prepared.rx;
        let response = collect_chat(&mut rx, prepared.model_override.as_deref()).await;
        let state = self.state().clone();
        match response {
            Response::Done(response) => {
                InferenceRs::maybe_log_response(state, &response);
                Ok(response)
            }
            Response::ModelError(msg, response) => {
                let error = ApiError::model_failure(&msg);
                InferenceRs::maybe_log_error(state.clone(), &ModelErrorMessage(msg));
                InferenceRs::maybe_log_response(state, &response);
                Err(error)
            }
            Response::ValidationError(error) => Err(ApiError::from_error(
                error.as_ref(),
                ApiErrorKind::InvalidRequest,
            )),
            Response::InternalError(error) => {
                InferenceRs::maybe_log_error(state, &*error);
                Err(ApiError::from_error(error.as_ref(), ApiErrorKind::Internal))
            }
            _ => Err(ApiError::internal()),
        }
    }

    /// Starts a streaming chat completion. Dropping the stream abandons the request.
    pub async fn chat_stream(
        &self,
        mut request: ChatCompletionRequest,
        media: MediaAttachments,
    ) -> Result<ChatStream, ApiError> {
        request.stream = Some(true);
        let prepared = self.prepare(request, media).await?;
        Ok(ChatStream::new(
            prepared.rx,
            self.state().clone(),
            prepared.model_override,
            None,
        )
        .with_cancellation(prepared.cancellation))
    }

    /// Starts a chat run offering `tool_surface`'s tools, keeping the request's own `stream`: a streaming run yields
    /// chunks, one that is not ends with [`ChatStreamEvent::Done`]. Protocols translated onto chat build on it.
    pub async fn chat_events(
        &self,
        request: ChatCompletionRequest,
        media: MediaAttachments,
        tool_surface: OpenAiToolSurface,
    ) -> Result<ChatStream, ApiError> {
        let state = self.state().clone();
        let prepared = self
            .chat
            .prepare(request, tool_surface, self.media(media))
            .await
            .map_err(|error| error.into_api_error(state.clone()))?;
        Ok(
            ChatStream::new(prepared.rx, state, prepared.model_override, None)
                .with_cancellation(prepared.cancellation),
        )
    }

    /// Tags this owner's stored file with `tag` (a container id) so the container's file listing includes it; false
    /// when no engine stores the file.
    pub fn tag_file(&self, file_id: &str, tag: &str) -> bool {
        self.state()
            .try_tag_file(file_id, tag, self.owner())
            .unwrap_or(false)
    }

    /// [`Engine::chat`] over JSON: an OpenAI chat completion request in, the response out.
    pub async fn chat_json(
        &self,
        request: &[u8],
        media: MediaAttachments,
    ) -> Result<String, ApiError> {
        let response = self.chat(parse_json(request)?, media).await?;
        to_json(&response)
    }

    /// [`Engine::chat_stream`] over JSON; each event serializes with [`ChatStreamEvent::to_json`].
    pub async fn chat_stream_json(
        &self,
        request: &[u8],
        media: MediaAttachments,
    ) -> Result<ChatStream, ApiError> {
        self.chat_stream(parse_json(request)?, media).await
    }

    async fn prepare(
        &self,
        request: ChatCompletionRequest,
        media: MediaAttachments,
    ) -> Result<crate::engine_chat::PreparedChat, ApiError> {
        let state = self.state().clone();
        self.chat
            .prepare(
                request,
                OpenAiToolSurface::ChatCompletions,
                self.media(media),
            )
            .await
            .map_err(|error| error.into_api_error(state))
    }

    /// Runs a completion to its end.
    pub async fn completion(
        &self,
        mut request: CompletionRequest,
    ) -> Result<CompletionResponse, ApiError> {
        request.stream = Some(false);
        let state = self.state().clone();
        let prepared = prepare_completion(&state, &self.chat.logits_processors, request)
            .await
            .map_err(|error| error.into_api_error(state.clone()))?;
        let mut rx = prepared.rx;
        match collect_completion(&mut rx, prepared.model_override.as_deref()).await {
            Response::CompletionDone(response) => {
                InferenceRs::maybe_log_response(state, &response);
                Ok(response)
            }
            Response::CompletionModelError(msg, response) => {
                let error = ApiError::model_failure(&msg);
                InferenceRs::maybe_log_error(state.clone(), &ModelErrorMessage(msg));
                InferenceRs::maybe_log_response(state, &response);
                Err(error)
            }
            Response::ValidationError(error) => Err(ApiError::from_error(
                error.as_ref(),
                ApiErrorKind::InvalidRequest,
            )),
            Response::InternalError(error) => {
                InferenceRs::maybe_log_error(state, &*error);
                Err(ApiError::from_error(error.as_ref(), ApiErrorKind::Internal))
            }
            _ => Err(ApiError::internal()),
        }
    }

    /// Starts a streaming completion. Dropping the stream abandons the request.
    pub async fn completion_stream(
        &self,
        mut request: CompletionRequest,
    ) -> Result<CompletionStream, ApiError> {
        request.stream = Some(true);
        let state = self.state().clone();
        let prepared = prepare_completion(&state, &self.chat.logits_processors, request)
            .await
            .map_err(|error| error.into_api_error(state.clone()))?;
        Ok(
            CompletionStream::new(prepared.rx, state, prepared.model_override, None)
                .with_cancellation(prepared.cancellation),
        )
    }

    pub async fn completion_json(&self, request: &[u8]) -> Result<String, ApiError> {
        let response = self.completion(parse_json(request)?).await?;
        to_json(&response)
    }

    pub async fn completion_stream_json(
        &self,
        request: &[u8],
    ) -> Result<CompletionStream, ApiError> {
        self.completion_stream(parse_json(request)?).await
    }

    pub fn models(&self) -> Result<ModelObjects, ApiError> {
        list_models(self.state())
    }

    pub fn model_served_json(&self, request: &[u8]) -> Result<String, ApiError> {
        let ModelOperationRequest { model_id } = parse_json(request)?;
        let served = self.model_served(&model_id);
        to_json(&ModelServed { model_id, served })
    }

    pub fn mcp_tools(&self) -> Result<McpToolList, ApiError> {
        let tools = self
            .state()
            .list_mcp_tools(None)
            .map_err(|error| ApiError::new(ApiErrorKind::Internal, error, None, None))?;
        Ok(McpToolList {
            object: "list",
            data: tools
                .into_iter()
                .map(|(name, description)| McpToolObject { name, description })
                .collect(),
        })
    }

    pub fn mcp_tools_json(&self) -> Result<String, ApiError> {
        to_json(&self.mcp_tools()?)
    }

    /// Cumulative prefix- and encoder-cache counters of each loaded model.
    pub fn cache_stats(&self) -> Result<CacheStats, ApiError> {
        cache_stats(self.state())
    }

    /// Cumulative speculative decoding counters of each loaded model.
    pub fn speculative_stats(&self) -> Result<SpeculativeStats, ApiError> {
        speculative_stats(self.state())
    }

    pub fn unload_model(
        &self,
        request: ModelOperationRequest,
    ) -> Result<ModelStatusResponse, ApiError> {
        unload_model(self.state(), request)
    }

    pub async fn reload_model(
        &self,
        request: ModelOperationRequest,
    ) -> Result<ModelStatusResponse, ApiError> {
        reload_model(self.state(), request).await
    }

    pub fn model_status(
        &self,
        request: ModelOperationRequest,
    ) -> Result<ModelStatusResponse, ApiError> {
        model_status(self.state(), request)
    }

    /// Loads and serves another model, under its `model_id` or its own id, with the engine's runtime settings.
    pub async fn add_model(&self, mut spec: ModelSpec) -> Result<ModelStatusResponse, ApiError> {
        if inference_quant::distributed::use_nccl() {
            return Err(ApiError::new(
                ApiErrorKind::Unavailable,
                "a tensor-parallel engine serves the models it started with; its workers can't load more",
                Some("model_management_unavailable"),
                None,
            ));
        }
        if let Some(model_id) = &spec.model_id {
            self.unclaimed(model_id)?;
        }
        if spec.model.quant().is_some() && self.models.has_isq() {
            return Err(ApiError::invalid_request(QUANT_WITH_ISQ));
        }
        spec.model = quant::settle_local_source(spec.model)
            .map_err(|error| add_model_error(EngineLoadError::Load(error)))?;
        let force_cpu = self.models.device().is_cpu();
        let recipes = spec.recipes(self.models.recipes());
        let (model_id, isq) = (&mut spec.model_id, &mut spec.isq);
        spec.model = resolve_model_source(
            spec.model,
            model_id,
            isq,
            self.models.token_source(),
            force_cpu,
            self.models.in_situ_quant(),
            &recipes,
        )
        .await
        .map_err(add_model_error)?;
        let steering = spec.control_vectors.clone();
        let config = spec.into_config(ADDED_MODEL).map_err(add_model_error)?;
        if config.lazy {
            let model_id = config.model_id.clone();
            self.unclaimed(&model_id)?;
            let state = self
                .models
                .declare(&config)
                .map_err(|error| add_model_error(EngineLoadError::Load(error)))?;
            self.state()
                .declare_model(model_id.clone(), state)
                .map_err(model_name_conflict)?;
            return Ok(ModelStatusResponse {
                model_id,
                status: ModelStatus::Unloaded,
                memory: None,
            });
        }
        self.state()
            .check_device_free(self.models.device())
            .map_err(crate::models::core_error)?;
        // a load short of memory evicts the least recently used idle model and tries again
        let loaded = loop {
            match self.models.load_additional(&config).await {
                Ok(loaded) => break loaded,
                Err(error)
                    if inference_core::is_memory_error(&format!("{error:#}"))
                        && self
                            .state()
                            .evict_one(&config.model_id, self.models.device())
                            .unwrap_or(false) => {}
                Err(error) => return Err(add_model_error(EngineLoadError::Load(error))),
            }
        };
        self.unclaimed(&loaded.model_id)?;
        // A concurrent add that took the id first is the only way registration fails here.
        let model_id = loaded
            .add_to(self.state(), &config.model_id)
            .await
            .map_err(|error| model_name_conflict(format!("{error:#}")))?;
        if let Some(vectors) = steering {
            self.steer_after_load(Some(model_id.clone()), vectors)
                .await
                .map_err(add_model_error)?;
        }
        Ok(ModelStatusResponse {
            model_id,
            status: ModelStatus::Loaded,
            memory: None,
        })
    }

    pub async fn remove_model(
        &self,
        request: ModelOperationRequest,
    ) -> Result<ModelRemoved, ApiError> {
        remove_model(self.state(), request).await
    }

    pub fn set_default_model(
        &self,
        request: ModelOperationRequest,
    ) -> Result<DefaultModel, ApiError> {
        set_default_model(self.state(), request)
    }

    pub fn add_model_alias(&self, alias: ModelAlias) -> Result<ModelAlias, ApiError> {
        self.unclaimed(&alias.alias)?;
        add_model_alias(self.state(), alias)
    }

    // A new model id or alias can't shadow the `default` alias, a model or a LoRA adapter.
    fn unclaimed(&self, name: &str) -> Result<(), ApiError> {
        if name == DEFAULT_MODEL_ID || self.model_served(name) {
            return Err(model_name_conflict(format!(
                "`{name}` already names a model"
            )));
        }
        Ok(())
    }

    pub async fn add_model_json(&self, request: &[u8]) -> Result<String, ApiError> {
        to_json(&self.add_model(parse_json(request)?).await?)
    }

    pub async fn remove_model_json(&self, request: &[u8]) -> Result<String, ApiError> {
        to_json(&self.remove_model(parse_json(request)?).await?)
    }

    pub fn set_default_model_json(&self, request: &[u8]) -> Result<String, ApiError> {
        to_json(&self.set_default_model(parse_json(request)?)?)
    }

    pub fn add_model_alias_json(&self, request: &[u8]) -> Result<String, ApiError> {
        to_json(&self.add_model_alias(parse_json(request)?)?)
    }

    pub async fn lora_adapters(
        &self,
        query: ListLoraAdaptersQuery,
    ) -> Result<LoraAdapterListResponse, ApiError> {
        list_adapters(self.state(), &self.adapters, query).await
    }

    /// Loads a LoRA adapter; the spec's `adapters.runtime_updates` must allow it.
    pub async fn load_lora_adapter(
        &self,
        request: LoadLoraAdapterRequest,
    ) -> Result<LoraAdapterObject, ApiError> {
        load_adapter(self.state(), &self.adapters, request).await
    }

    pub async fn unload_lora_adapter(
        &self,
        request: UnloadLoraAdapterRequest,
    ) -> Result<LoraAdapterObject, ApiError> {
        unload_adapter(self.state(), &self.adapters, request).await
    }

    /// Requantizes a model (the default one unless the request names another) to another ISQ type.
    pub async fn re_isq(&self, request: ReIsqRequest) -> Result<ReIsqResponse, ApiError> {
        InferenceRs::maybe_log_request(
            self.state().clone(),
            format!("Re ISQ: {:?}", request.ggml_type),
        );
        operations::re_isq(self.state(), request).await
    }

    /// The control vectors a model (the default one unless `model` names another) is steered by.
    pub async fn control_vectors(
        &self,
        model: Option<&str>,
    ) -> Result<crate::operations::ControlVectorsResponse, ApiError> {
        crate::operations::control_vectors(self.state(), model, None).await
    }

    /// Steers a model by control vectors from its next step, or stops with no files.
    pub async fn set_control_vectors(
        &self,
        request: crate::operations::SetControlVectorsRequest,
    ) -> Result<crate::operations::ControlVectorsResponse, ApiError> {
        InferenceRs::maybe_log_request(
            self.state().clone(),
            format!("Control vectors: {:?}", request.vectors),
        );
        crate::operations::control_vectors(
            self.state(),
            request.model.as_deref(),
            Some(&request.vectors),
        )
        .await
    }

    /// Starts, reports or applies online calibration; applying requantizes from the collected statistics.
    pub async fn calibration(
        &self,
        action: CalibrationAction,
        model: Option<&str>,
    ) -> Result<CalibrationStatus, ApiError> {
        let logged = match action {
            CalibrationAction::Start => Some("Calibration start"),
            CalibrationAction::Apply { .. } => Some("Calibration apply"),
            CalibrationAction::Status => None,
        };
        if let Some(repr) = logged {
            InferenceRs::maybe_log_request(self.state().clone(), repr.to_string());
        }
        operations::calibration(self.state(), action, model).await
    }

    pub fn sessions(&self) -> Result<SessionList, ApiError> {
        operations::list_sessions(self.state(), self.owner())
    }

    pub fn session(&self, session_id: &str) -> Result<SerializedSession, ApiError> {
        operations::export_session(self.state(), session_id, self.owner())
    }

    pub fn put_session(
        &self,
        session_id: &str,
        session: SerializedSession,
    ) -> Result<SessionStored, ApiError> {
        operations::import_session(self.state(), session_id.to_string(), session, self.owner())?;
        Ok(SessionStored {
            id: session_id.to_string(),
        })
    }

    /// Branches `src_session_id` into a new session the engine names, so a fork can't land on an existing one.
    pub fn fork_session(
        &self,
        src_session_id: &str,
        request: SessionForkRequest,
    ) -> Result<SessionStored, ApiError> {
        let id = uuid::Uuid::new_v4().to_string();
        operations::fork_session(
            self.state(),
            src_session_id,
            id.clone(),
            request.num_turns,
            self.owner(),
        )?;
        Ok(SessionStored { id })
    }

    pub fn fork_session_json(
        &self,
        src_session_id: &str,
        request: &[u8],
    ) -> Result<String, ApiError> {
        to_json(&self.fork_session(src_session_id, parse_json(request)?)?)
    }

    pub fn delete_session(&self, session_id: &str) -> Result<SessionDeleted, ApiError> {
        operations::delete_session(self.state(), session_id, self.owner())
    }

    /// Scores a prompt in one forward pass: each token's log-probability, and its logits when asked for.
    pub async fn prompt_logits(
        &self,
        request: PromptLogitsRequest,
    ) -> Result<PromptLogits, ApiError> {
        prompt_logits(self.state(), request).await
    }

    /// [`Engine::prompt_logits`] over JSON: the response without its logits, and the logits apart.
    pub async fn prompt_logits_json(
        &self,
        request: &[u8],
    ) -> Result<(String, Option<Vec<f32>>), ApiError> {
        let mut scored = self.prompt_logits(parse_json(request)?).await?;
        let logits = scored.logits.take();
        Ok((to_json(&scored)?, logits))
    }

    pub async fn tokenize(&self, request: TokenizeRequest) -> Result<TokenizeResponse, ApiError> {
        operations::tokenize(self.state(), request).await
    }

    pub async fn detokenize(
        &self,
        request: DetokenizeRequest,
    ) -> Result<DetokenizeResponse, ApiError> {
        operations::detokenize(self.state(), request).await
    }

    pub async fn re_isq_json(&self, request: &[u8]) -> Result<String, ApiError> {
        to_json(&self.re_isq(parse_json(request)?).await?)
    }

    pub async fn calibration_start_json(&self, request: &[u8]) -> Result<String, ApiError> {
        let target: CalibrationTarget = parse_json(request)?;
        let started = self.calibration(CalibrationAction::Start, target.model.as_deref());
        to_json(&started.await?)
    }

    pub async fn calibration_status_json(&self, request: &[u8]) -> Result<String, ApiError> {
        let target: CalibrationTarget = parse_json(request)?;
        let status = self.calibration(CalibrationAction::Status, target.model.as_deref());
        to_json(&status.await?)
    }

    pub async fn calibration_apply_json(&self, request: &[u8]) -> Result<String, ApiError> {
        let request: CalibrationApplyRequest = parse_json(request)?;
        let action = CalibrationAction::Apply {
            save_cimatrix: request.save_cimatrix.map(Into::into),
        };
        to_json(&self.calibration(action, request.model.as_deref()).await?)
    }

    pub fn sessions_json(&self) -> Result<String, ApiError> {
        to_json(&self.sessions()?)
    }

    pub fn session_json(&self, session_id: &str) -> Result<String, ApiError> {
        to_json(&self.session(session_id)?)
    }

    pub fn put_session_json(&self, session_id: &str, session: &[u8]) -> Result<String, ApiError> {
        to_json(&self.put_session(session_id, parse_json(session)?)?)
    }

    pub fn delete_session_json(&self, session_id: &str) -> Result<String, ApiError> {
        to_json(&self.delete_session(session_id)?)
    }

    pub async fn tokenize_json(&self, request: &[u8]) -> Result<String, ApiError> {
        to_json(&self.tokenize(parse_json(request)?).await?)
    }

    /// The prompt tokens a chat request renders to, with its tools, reasoning controls and the chat template.
    pub async fn tokenize_chat(
        &self,
        request: ChatCompletionRequest,
    ) -> Result<TokenizeResponse, ApiError> {
        let tokens = tokenize_chat(self.state(), request, self.owner()).await?;
        Ok(TokenizeResponse { tokens })
    }

    pub async fn tokenize_chat_json(&self, request: &[u8]) -> Result<String, ApiError> {
        to_json(&self.tokenize_chat(parse_json(request)?).await?)
    }

    pub async fn detokenize_json(&self, request: &[u8]) -> Result<String, ApiError> {
        to_json(&self.detokenize(parse_json(request)?).await?)
    }

    pub fn models_json(&self) -> Result<String, ApiError> {
        to_json(&self.models()?)
    }

    pub fn cache_stats_json(&self) -> Result<String, ApiError> {
        to_json(&self.cache_stats()?)
    }

    pub fn speculative_stats_json(&self) -> Result<String, ApiError> {
        to_json(&self.speculative_stats()?)
    }

    pub fn unload_model_json(&self, request: &[u8]) -> Result<String, ApiError> {
        to_json(&self.unload_model(parse_json(request)?)?)
    }

    pub async fn reload_model_json(&self, request: &[u8]) -> Result<String, ApiError> {
        to_json(&self.reload_model(parse_json(request)?).await?)
    }

    pub fn model_status_json(&self, request: &[u8]) -> Result<String, ApiError> {
        to_json(&self.model_status(parse_json(request)?)?)
    }

    pub async fn lora_adapters_json(&self, request: &[u8]) -> Result<String, ApiError> {
        to_json(&self.lora_adapters(parse_json(request)?).await?)
    }

    pub async fn load_lora_adapter_json(&self, request: &[u8]) -> Result<String, ApiError> {
        to_json(&self.load_lora_adapter(parse_json(request)?).await?)
    }

    pub async fn unload_lora_adapter_json(&self, request: &[u8]) -> Result<String, ApiError> {
        to_json(&self.unload_lora_adapter(parse_json(request)?).await?)
    }

    /// [`Engine::control_vectors`] for `{"model": ...}` (or an empty request, the default model).
    pub async fn control_vectors_json(&self, request: &[u8]) -> Result<String, ApiError> {
        let query: crate::operations::ControlVectorsQuery = if request.is_empty() {
            crate::operations::ControlVectorsQuery { model: None }
        } else {
            parse_json(request)?
        };
        to_json(&self.control_vectors(query.model.as_deref()).await?)
    }

    pub async fn set_control_vectors_json(&self, request: &[u8]) -> Result<String, ApiError> {
        to_json(&self.set_control_vectors(parse_json(request)?).await?)
    }

    /// Generates images with a diffusion model.
    pub async fn image_generation(
        &self,
        request: ImageGenerationRequest,
    ) -> Result<ImageGenerationResponse, ApiError> {
        generate_image(self.state(), request, self.owner()).await
    }

    /// Speaks text with a speech model, as WAV or 16-bit PCM.
    pub async fn speech_generation(
        &self,
        request: SpeechGenerationRequest,
    ) -> Result<SpeechAudio, ApiError> {
        generate_speech(self.state(), request).await
    }

    /// Writes a song with a music model, as WAV or 16-bit PCM. Dropping the future stops the song.
    pub async fn music_generation(
        &self,
        request: MusicGenerationRequest,
    ) -> Result<MusicAudio, ApiError> {
        generate_music(self.state(), request, None, None).await
    }

    pub async fn music_generation_json(&self, request: &[u8]) -> Result<MusicAudio, ApiError> {
        self.music_generation(parse_json(request)?).await
    }

    /// Writes a song as a stream: `progress` as it is written (data: `{"stage": "writing", "seconds_written"}`, about
    /// every second of song) and rendered (`{"stage": "rendering", "done", "total"}`), and last `done` (data:
    /// `MusicWithDetails`), `canceled` or `error`. A cancel stops it before its next token or step.
    pub async fn music_generation_stream_json(
        &self,
        request: &[u8],
    ) -> Result<crate::speech_streams::SpeechStream, ApiError> {
        crate::speech_streams::music_events(self.state().clone(), parse_json(request)?)
    }

    pub async fn image_generation_json(&self, request: &[u8]) -> Result<String, ApiError> {
        to_json(&self.image_generation(parse_json(request)?).await?)
    }

    /// Edits an image, or places subject references in a new scene; `media` holds its `media://N` buffers.
    pub async fn image_edit(
        &self,
        request: ImageEditRequest,
        media: MediaAttachments,
    ) -> Result<ImageGenerationResponse, ApiError> {
        edit_image(self.state(), request, self.media(media), self.owner()).await
    }

    pub async fn image_edit_json(
        &self,
        request: &[u8],
        media: MediaAttachments,
    ) -> Result<String, ApiError> {
        to_json(&self.image_edit(parse_json(request)?, media).await?)
    }

    pub async fn speech_generation_json(&self, request: &[u8]) -> Result<SpeechAudio, ApiError> {
        self.speech_generation(parse_json(request)?).await
    }

    /// Transcribes encoded audio (WAV, MP3, FLAC, ...) with a speech recognition model.
    pub async fn transcription(
        &self,
        request: TranscriptionRequest,
        audio: &[u8],
    ) -> Result<TranscriptionOutput, ApiError> {
        transcribe(self.state(), request, audio).await
    }

    /// Speech segments of encoded audio from a voice activity model.
    pub async fn voice_activity(
        &self,
        request: VoiceActivityRequest,
        audio: &[u8],
    ) -> Result<VoiceActivityResponse, ApiError> {
        detect_voice_activity(self.state(), request, audio).await
    }

    pub async fn voice_activity_json(
        &self,
        request: &[u8],
        audio: &[u8],
    ) -> Result<String, ApiError> {
        to_json(&self.voice_activity(parse_json(request)?, audio).await?)
    }

    /// The spoken language of encoded audio, from a language identification model.
    pub async fn language_id(
        &self,
        request: LanguageIdRequest,
        audio: &[u8],
    ) -> Result<LanguageIdResponse, ApiError> {
        identify_language(self.state(), request, audio).await
    }

    pub async fn language_id_json(&self, request: &[u8], audio: &[u8]) -> Result<String, ApiError> {
        to_json(&self.language_id(parse_json(request)?, audio).await?)
    }

    /// Who speaks when in encoded audio, from a diarization model.
    pub async fn diarization(
        &self,
        request: DiarizationRequest,
        audio: &[u8],
    ) -> Result<DiarizationOutput, ApiError> {
        diarize(self.state(), request, audio).await
    }

    pub async fn diarization_json(
        &self,
        request: &[u8],
        audio: &[u8],
    ) -> Result<DiarizationOutput, ApiError> {
        self.diarization(parse_json(request)?, audio).await
    }

    pub async fn transcription_json(
        &self,
        request: &[u8],
        audio: &[u8],
    ) -> Result<TranscriptionOutput, ApiError> {
        self.transcription(parse_json(request)?, audio).await
    }

    /// Transcribes a whole recording as a stream of events, its windows as each finishes: `audio` bytes, or the
    /// request's `path` (a local file, decoded as it reads). See [`crate::speech_streams`] for the events.
    pub async fn transcription_stream_json(
        &self,
        request: &[u8],
        audio: Option<Vec<u8>>,
    ) -> Result<crate::speech_streams::SpeechStream, ApiError> {
        crate::speech_streams::transcription_events(self.state().clone(), request, audio)
    }

    /// Diarizes a whole recording as a stream of events, its progress after each chunk: `audio` bytes, or the
    /// request's `path` (a local file, decoded as it reads). See [`crate::speech_streams`] for the events.
    pub async fn diarization_stream_json(
        &self,
        request: &[u8],
        audio: Option<Vec<u8>>,
    ) -> Result<crate::speech_streams::SpeechStream, ApiError> {
        crate::speech_streams::diarization_events(self.state().clone(), request, audio)
    }

    /// Opens a streamed transcription on a cache-aware streaming model, fed audio as it arrives.
    pub async fn transcription_session(
        &self,
        request: TranscriptionSessionRequest,
    ) -> Result<TranscriptionSession, ApiError> {
        crate::transcription_session::open(self.state(), request).await
    }

    pub async fn transcription_session_json(
        &self,
        request: &[u8],
    ) -> Result<TranscriptionSession, ApiError> {
        self.transcription_session(parse_json(request)?).await
    }

    /// Opens a buffer that takes a clip while it is recorded and has the model encode it as it comes; a chat request
    /// then names it by its `url` in an `audio_url` part. A model whose audio encoder needs the whole clip refuses.
    pub async fn open_audio_buffer(
        &self,
        request: AudioBufferRequest,
    ) -> Result<AudioBufferObject, ApiError> {
        self.owned_audio_buffers().open(request).await
    }

    pub async fn open_audio_buffer_json(&self, request: &[u8]) -> Result<String, ApiError> {
        to_json(&self.open_audio_buffer(parse_json(request)?).await?)
    }

    /// Adds mono samples at the buffer's rate, returning once the model has encoded the blocks they complete. A push
    /// dropped before it returns may or may not have added its audio.
    pub async fn push_audio_buffer(
        &self,
        id: &str,
        pcm: &[f32],
    ) -> Result<AudioBufferObject, ApiError> {
        self.owned_audio_buffers().push(id, pcm).await
    }

    /// As [`Engine::push_audio_buffer`], for little-endian 16-bit PCM bytes.
    pub async fn push_audio_buffer_pcm16(
        &self,
        id: &str,
        audio: &[u8],
    ) -> Result<AudioBufferObject, ApiError> {
        self.push_audio_buffer(id, &pcm16_samples(audio)?).await
    }

    pub async fn push_audio_buffer_pcm16_json(
        &self,
        id: &str,
        audio: &[u8],
    ) -> Result<String, ApiError> {
        to_json(&self.push_audio_buffer_pcm16(id, audio).await?)
    }

    pub async fn audio_buffer(&self, id: &str) -> Result<AudioBufferObject, ApiError> {
        self.owned_audio_buffers().describe(id).await
    }

    pub async fn audio_buffer_json(&self, id: &str) -> Result<String, ApiError> {
        to_json(&self.audio_buffer(id).await?)
    }

    pub async fn delete_audio_buffer(&self, id: &str) -> Result<AudioBufferDeleted, ApiError> {
        self.owned_audio_buffers().delete(id).await
    }

    pub async fn delete_audio_buffer_json(&self, id: &str) -> Result<String, ApiError> {
        to_json(&self.delete_audio_buffer(id).await?)
    }

    /// Answers the approval an `agentic_tool_approval_required` stream event named.
    pub fn resolve_approval(
        &self,
        approval_id: &str,
        request: ApprovalDecisionRequest,
    ) -> Result<ApprovalDecisionResponse, ApiError> {
        resolve_approval(
            &self.chat.agentic.approval_broker,
            approval_id,
            request,
            self.owner(),
        )
    }

    pub fn resolve_approval_json(
        &self,
        approval_id: &str,
        request: &[u8],
    ) -> Result<String, ApiError> {
        to_json(&self.resolve_approval(approval_id, parse_json(request)?)?)
    }

    pub fn upload_file(&self, upload: FileUpload) -> Result<FileMetadata, ApiError> {
        files::upload_file(self.state(), upload, self.owner())
    }

    pub fn upload_file_json(&self, upload: FileUpload) -> Result<String, ApiError> {
        to_json(&self.upload_file(upload)?)
    }

    pub fn files(&self) -> Result<FileListObject, ApiError> {
        files::list_files(self.state(), self.owner())
    }

    pub fn file(&self, file_id: &str) -> Result<FileMetadata, ApiError> {
        files::get_file(self.state(), file_id, self.owner())
    }

    pub fn delete_file(&self, file_id: &str) -> Result<FileDeleted, ApiError> {
        files::delete_file(self.state(), file_id, self.owner())
    }

    /// What each of `devices` (every visible CUDA device when `None`) holds now: its free and total memory, the work
    /// leasing it, and its resident models.
    pub fn device_snapshots(
        &self,
        devices: Option<&[usize]>,
    ) -> Result<Vec<crate::devices::DeviceSnapshot>, ApiError> {
        crate::devices::candidate_devices(devices)?
            .into_iter()
            .map(|ordinal| {
                let device = crate::devices::cuda_device(ordinal)?;
                self.state()
                    .device_snapshot(&device, ordinal)
                    .map_err(|error| ApiError::from_error(&error, ApiErrorKind::Internal))
            })
            .collect()
    }

    /// Where work needing `need` would go now among `devices`, and which models it would unload; or why it must
    /// wait, or why it never could.
    pub fn place_need(
        &self,
        devices: Option<&[usize]>,
        need: crate::devices::JobNeed,
        displace: crate::devices::Displace,
    ) -> Result<crate::devices::Placed, ApiError> {
        let snapshots = self.device_snapshots(devices)?;
        Ok(inference_core::placement::place(&snapshots, need, displace))
    }

    /// Holds CUDA device `ordinal` for `holder` until the lease drops: nothing loads there meanwhile, and each model
    /// there (or each of `unload`) unloads once it goes quiet. Fails if the device is already held, a pinned model
    /// would have to go, or a model stays busy past `drain_timeout`.
    pub async fn lease_device(
        &self,
        ordinal: usize,
        holder: &str,
        unload: Option<&[String]>,
        drain_timeout: std::time::Duration,
    ) -> Result<crate::devices::DeviceLease, ApiError> {
        let device = crate::devices::cuda_device(ordinal)?;
        self.state()
            .lease_device(&device, holder, unload, drain_timeout)
            .await
            .map_err(|error| ApiError::from_error(&error, ApiErrorKind::Internal))
    }

    pub fn device_snapshots_json(&self, request: &[u8]) -> Result<String, ApiError> {
        let request: crate::devices::DevicesRequest = parse_json(request)?;
        let data = self.device_snapshots(request.devices.as_deref())?;
        to_json(&crate::devices::DeviceSnapshotList {
            data: data.into_iter().map(Into::into).collect(),
        })
    }

    pub fn place_need_json(&self, request: &[u8]) -> Result<String, ApiError> {
        let request: crate::devices::PlaceRequest = parse_json(request)?;
        let devices = request.devices.as_deref();
        let placed = self.place_need(devices, request.need.into(), request.displace.into())?;
        to_json(&crate::devices::PlacedJson::from(placed))
    }

    pub async fn lease_device_json(
        &self,
        request: &[u8],
    ) -> Result<crate::devices::DeviceLease, ApiError> {
        let request: crate::devices::LeaseRequest = parse_json(request)?;
        let drain = crate::devices::drain_timeout(request.drain_timeout_secs);
        self.lease_device(
            request.device,
            &request.holder,
            request.unload.as_deref(),
            drain,
        )
        .await
    }

    pub fn files_json(&self) -> Result<String, ApiError> {
        to_json(&self.files()?)
    }

    pub fn file_json(&self, file_id: &str) -> Result<String, ApiError> {
        to_json(&self.file(file_id)?)
    }

    pub fn delete_file_json(&self, file_id: &str) -> Result<String, ApiError> {
        to_json(&self.delete_file(file_id)?)
    }

    /// The files a container (a code-running session) produced.
    pub fn container_files(&self, container_id: &str) -> Result<ContainerFileListObject, ApiError> {
        files::list_container_files(self.state(), container_id, self.owner())
    }

    pub fn container_file(
        &self,
        container_id: &str,
        file_id: &str,
    ) -> Result<ContainerFileMetadata, ApiError> {
        files::get_container_file(self.state(), container_id, file_id, self.owner())
    }

    pub fn container_file_content(
        &self,
        container_id: &str,
        file_id: &str,
    ) -> Result<FileBody, ApiError> {
        files::container_file_content(self.state(), container_id, file_id, self.owner())
    }

    pub fn container_files_json(&self, container_id: &str) -> Result<String, ApiError> {
        to_json(&self.container_files(container_id)?)
    }

    pub fn container_file_json(
        &self,
        container_id: &str,
        file_id: &str,
    ) -> Result<String, ApiError> {
        to_json(&self.container_file(container_id, file_id)?)
    }

    pub fn file_content(&self, file_id: &str) -> Result<FileBody, ApiError> {
        files::file_content(self.state(), file_id, self.owner())
    }

    pub fn skill_store(&self) -> Result<&Arc<SkillStore>, ApiError> {
        self.chat.skill_store.as_ref().ok_or_else(|| {
            ApiError::new(
                ApiErrorKind::Unavailable,
                "this engine has no skill store",
                Some("skills_unavailable"),
                None,
            )
        })
    }

    pub fn skills_json(&self) -> Result<String, ApiError> {
        let data = self
            .skill_store()?
            .list(self.owner())
            .map_err(skill_api_error)?;
        to_json(&SkillListObject {
            object: "list",
            data,
        })
    }

    pub fn skill_versions_json(&self, skill_id: &str) -> Result<String, ApiError> {
        let data = self
            .skill_store()?
            .list_versions(skill_id, self.owner())
            .map_err(skill_api_error)?;
        to_json(&AnthropicSkillVersionListObject {
            data: data.iter().map(AnthropicSkillVersionObject::from).collect(),
            has_more: false,
            next_page: None,
        })
    }

    /// Stores a new skill from its files (a `SKILL.md` and whatever it references).
    pub fn upload_skill_json(&self, files: SkillFiles) -> Result<String, ApiError> {
        to_json(
            &self
                .skill_store()?
                .create_skill(files, self.owner())
                .map_err(skill_api_error)?,
        )
    }

    pub fn upload_skill_version_json(
        &self,
        skill_id: &str,
        files: SkillFiles,
    ) -> Result<String, ApiError> {
        to_json(
            &self
                .skill_store()?
                .create_version(skill_id, files, self.owner())
                .map_err(skill_api_error)?,
        )
    }

    /// Embeds every input of an embeddings request.
    pub async fn embeddings(
        &self,
        request: EmbeddingRequest,
    ) -> Result<EmbeddingResponse, ApiError> {
        let state = self.state().clone();
        embed(state, request, self.media(MediaAttachments::default()))
            .await
            .map_err(|error| match error {
                EmbeddingError::Validation(error) => {
                    ApiError::from_error(error.as_ref(), ApiErrorKind::InvalidRequest)
                }
                EmbeddingError::Internal(error) => {
                    ApiError::from_error(error.as_ref(), ApiErrorKind::Internal)
                }
            })
    }

    /// The default model's embedding of one item whose images and audio the caller decoded.
    pub async fn embed_parts(&self, parts: Vec<EmbeddingPart>) -> Result<Vec<f32>, ApiError> {
        let message = parts_message(parts, None);
        let embedded = crate::engine_embeddings::fetch(self.state().clone(), message, None, false);
        embedded
            .await
            .map(|item| item.embedding)
            .map_err(|error| ApiError::from_error(error.as_ref(), ApiErrorKind::Internal))
    }

    pub async fn embeddings_json(&self, request: &[u8]) -> Result<String, ApiError> {
        let response = self.embeddings(parse_json(request)?).await?;
        to_json(&response)
    }

    /// Scores each document against the query with a cross-encoder or a ColBERT model, most relevant first.
    pub async fn rerank(&self, request: RerankRequest) -> Result<RerankResponse, ApiError> {
        crate::engine_rerank::rerank(self.state().clone(), request)
            .await
            .map_err(|error| match error {
                EmbeddingError::Validation(error) => {
                    ApiError::from_error(error.as_ref(), ApiErrorKind::InvalidRequest)
                }
                EmbeddingError::Internal(error) => {
                    ApiError::from_error(error.as_ref(), ApiErrorKind::Internal)
                }
            })
    }

    pub async fn rerank_json(&self, request: &[u8]) -> Result<String, ApiError> {
        let response = self.rerank(parse_json(request)?).await?;
        to_json(&response)
    }

    /// Answers typed questions (choice, score, noul) about a state with a decision model .
    pub async fn decide(&self, request: DecisionRequest) -> Result<DecisionResponse, ApiError> {
        crate::engine_decision::decide(
            self.state().clone(),
            request,
            self.media(MediaAttachments::default()),
        )
        .await
        .map_err(|error| match error {
            EmbeddingError::Validation(error) => {
                ApiError::from_error(error.as_ref(), ApiErrorKind::InvalidRequest)
            }
            EmbeddingError::Internal(error) => {
                ApiError::from_error(error.as_ref(), ApiErrorKind::Internal)
            }
        })
    }

    pub async fn decide_json(&self, request: &[u8]) -> Result<String, ApiError> {
        let response = self.decide(parse_json(request)?).await?;
        to_json(&response)
    }
}

fn add_model_error(error: EngineLoadError) -> ApiError {
    ApiError::invalid_request(error.to_string())
}

fn model_name_conflict(message: String) -> ApiError {
    ApiError::new(
        ApiErrorKind::Conflict,
        message,
        Some("model_conflict"),
        Some("model_id"),
    )
}

fn parse_json<T: JsonRequest>(request: &[u8]) -> Result<T, ApiError> {
    T::from_json(request)
}

fn to_json(response: &impl serde::Serialize) -> Result<String, ApiError> {
    serde_json::to_string(response).map_err(|_| ApiError::internal())
}

impl ChatStreamEvent {
    /// The event's name in the JSON envelope.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Chunk(_) => "chunk",
            Self::AgenticToolCallProgress(_) => "agentic_tool_call_progress",
            Self::AgenticToolApprovalRequired(_) => "agentic_tool_approval_required",
            Self::FileProduced(_) => "file_produced",
            Self::BlockDenoisingProgress(_) => "block_denoising_progress",
            Self::Error(_) => "error",
            Self::Done(_) => "done",
        }
    }

    /// `{"event": <name>, "data": <payload>}`; an error's payload is the OpenAI error envelope.
    pub fn to_json(&self) -> String {
        let data = match self {
            Self::Chunk(chunk) => serde_json::to_value(chunk),
            Self::AgenticToolCallProgress(progress) => Ok(progress.to_json()),
            Self::AgenticToolApprovalRequired(approval) => Ok(approval.to_json()),
            Self::FileProduced(file) => serde_json::to_value(file),
            Self::BlockDenoisingProgress(progress) => Ok(serde_json::json!({
                "index": progress.index,
                "step": progress.step,
                "total_steps": progress.total_steps,
                "text": progress.text,
                "finished": progress.finished,
                "final_block": progress.final_block,
            })),
            Self::Error(error) => Ok(error.to_openai_body()),
            Self::Done(response) => serde_json::to_value(response),
        }
        .unwrap_or_else(|_| ApiError::internal().to_openai_body());
        serde_json::json!({ "event": self.name(), "data": data }).to_string()
    }
}

impl ChatStream {
    /// The next event, or `None` once the stream has finished.
    pub async fn next_event(&mut self) -> Option<ChatStreamEvent> {
        self.next().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_serve_option_the_spec_carries_parses() {
        let spec: EngineSpec = serde_json::from_value(serde_json::json!({
            "model": {"Plain": {"model_id": "org/model"}},
            "runtime": {
                "device": "cpu",
                "device_layers": ["0:8", "1:8"],
                "paged_cache": {"context_len": 4096, "block_size": 32, "cache_type": "f8e4m3"},
                "mtp": {"n_predict": 2, "draft_sampling": "greedy"},
            },
            "agentic": {
                "search": {},
                "mcp": {"servers": [{"name": "fs", "source": {"type": "Process", "command": "mcp-fs", "args": []}}]},
                "code_execution": {"timeout_secs": 5, "sandbox_policy": {"network": "none"}},
                "shell": {"permission": "ask"},
            },
            "anymoe": {
                "config": {"hidden_size": 8, "expert_type": {"lora_adapter": {"rank": 4, "alpha": 8.0, "target_modules": ["up_proj"]}}},
                "path": "train.json",
                "prefix": "model.layers",
                "mlp": "mlp",
                "model_ids": ["org/expert"],
            },
        }))
        .unwrap();
        let mtp = spec.runtime.mtp.as_ref().unwrap();
        assert!(mtp.model.is_none());
        assert!(matches!(mtp.draft_sampling, MtpDraftSampling::Greedy));
        assert_eq!(spec.runtime.paged_cache.cache_type, PagedCacheType::F8E4M3);
        let policy = spec
            .agentic
            .code_execution
            .as_ref()
            .unwrap()
            .sandbox_policy
            .as_ref()
            .unwrap();
        assert_eq!(
            policy.max_procs,
            inference_core::SandboxPolicy::default().max_procs
        );
        assert!(spec.anymoe.as_ref().unwrap().layers.is_empty());
        let built = spec.into_builder();
        assert_eq!(built.is_ok(), cfg!(feature = "code-execution"));
    }

    #[test]
    fn tools_without_a_policy_are_sandboxed_unless_the_mode_is_off() {
        let none = SandboxLimits::default();
        let developer = SandboxProfile::Developer.default_policy();
        let auto = default_policy(SandboxMode::Auto, None, &none).unwrap();
        assert_eq!(auto.max_procs, developer.max_procs);
        assert!(!auto.strict);
        assert!(default_policy(SandboxMode::On, None, &none).unwrap().strict);
        assert!(default_policy(SandboxMode::Off, None, &none).is_none());
    }

    #[test]
    fn a_sandbox_profile_and_limits_shape_the_default_policy() {
        let spec: AgenticSpec = serde_json::from_value(serde_json::json!({
            "sandbox": "on",
            "sandbox_profile": "restricted",
            "sandbox_limits": {"max_memory_mb": 512, "max_procs": 7},
        }))
        .unwrap();
        let restricted = SandboxProfile::Restricted.default_policy();
        let policy =
            default_policy(spec.sandbox, spec.sandbox_profile, &spec.sandbox_limits).unwrap();
        assert_eq!((policy.max_memory_mb, policy.max_procs), (512, 7));
        assert_eq!(policy.max_cpu_secs, restricted.max_cpu_secs);
        assert_eq!(policy.network, NetworkMode::Loopback);
        let limits = SandboxLimits {
            network: Some(NetworkMode::Full),
            ..SandboxLimits::default()
        };
        let policy = default_policy(SandboxMode::Auto, Some(SandboxProfile::Restricted), &limits);
        assert_eq!(policy.unwrap().network, NetworkMode::Full);
    }

    #[test]
    fn an_engine_serves_one_model_or_a_list_of_them() {
        let plain = serde_json::json!({"Plain": {"model_id": "org/model"}});
        let spec = |value: serde_json::Value| serde_json::from_value::<EngineSpec>(value).unwrap();
        let refused = |value: serde_json::Value| {
            spec(value)
                .into_builder()
                .err()
                .map(|error| error.to_string())
                .unwrap_or_default()
        };
        assert_eq!(refused(serde_json::json!({})), "");
        assert!(refused(serde_json::json!({"model_id": "a"})).contains("starts empty"));
        assert!(refused(serde_json::json!({"default_model_id": "a"})).contains("starts empty"));
        assert!(
            refused(serde_json::json!({"model": plain, "models": [{"model": plain}]}))
                .contains("either `model`")
        );
        assert!(
            refused(serde_json::json!({"models": [{"model": plain}], "model_id": "a"}))
                .contains("give each its own")
        );
        assert!(
            refused(serde_json::json!({"models": [{"model": plain, "device_layers": ["x"]}]}))
                .contains("models[0]")
        );
        assert!(
            refused(serde_json::json!({"model": plain, "default_model_id": "a"}))
                .contains("picks one of")
        );
        assert!(
            refused(serde_json::json!({"models": [{"model": plain, "max_model_len": 0}]}))
                .contains("models[0].max_model_len")
        );
        assert!(
            refused(serde_json::json!({"models": [{"model": plain, "paged_context_len": 0}]}))
                .contains("models[0].paged_context_len")
        );
        let anymoe = serde_json::json!({"config": {"hidden_size": 8, "expert_type": "fine_tuned"},
            "path": "p", "prefix": "model.layers", "mlp": "mlp", "model_ids": ["e"]});
        assert!(
            refused(serde_json::json!({"models": [{"model": plain}], "anymoe": anymoe}))
                .contains("single `model`")
        );
        let two = spec(serde_json::json!({
            "models": [{"model": plain, "model_id": "a", "isq": "q4k"}, {"model": plain, "model_id": "b"}],
            "default_model_id": "b",
            "runtime": {"device": "cpu"},
        }));
        assert_eq!(two.models.len(), 2);
        assert!(two.into_builder().is_ok());
        assert!(
            refused(
                serde_json::json!({"models": [{"model": plain}], "runtime": {"hf_revision": "v1"}})
            )
            .contains("give each its own `hf_revision`")
        );
        let pinned = spec(serde_json::json!({"models": [{"model": plain, "hf_revision": "v1"}]}));
        let config = pinned
            .models
            .into_iter()
            .next()
            .unwrap()
            .into_config("models[0]")
            .unwrap();
        assert_eq!(config.hf_revision.as_deref(), Some("v1"));
        let single = spec(
            serde_json::json!({"model": plain, "runtime": {"hf_revision": "v1", "device": "cpu"}}),
        );
        assert!(single.into_builder().is_ok());
    }

    #[tokio::test]
    async fn a_quant_is_resolved_before_the_builder_sees_it() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("model-Q4_K_M.gguf"), []).unwrap();
        let run =
            serde_json::json!({"Run": {"model_id": dir.path().to_string_lossy(), "quant": "4"}});
        let spec = |value: serde_json::Value| serde_json::from_value::<EngineSpec>(value).unwrap();

        let mut single = spec(serde_json::json!({"model": run, "runtime": {"device": "cpu"}}));
        single.resolve_sources().await.unwrap();
        assert!(matches!(single.model, Some(ModelSelected::GGUF { .. })));
        let mut listed = spec(serde_json::json!({"models": [{"model": run, "model_id": "a"}]}));
        listed.resolve_sources().await.unwrap();
        assert!(matches!(listed.models[0].model, ModelSelected::GGUF { .. }));
        assert_eq!(listed.models[0].model_id.as_deref(), Some("a"));

        let gguf = serde_json::json!({"GGUF": {"quantized_model_id": dir.path().to_string_lossy(), "quant": "4"}});
        let mut explicit = spec(serde_json::json!({"model": gguf, "runtime": {"isq": "q8_0"}}));
        let error = explicit.resolve_sources().await.unwrap_err().to_string();
        assert!(error.contains("drop `isq`"), "{error}");
        let mut explicit = spec(serde_json::json!({"model": gguf}));
        explicit.resolve_sources().await.unwrap();
        assert!(matches!(
            explicit.model,
            Some(ModelSelected::GGUF { ref quantized_filename, quant: None, .. }) if quantized_filename == "model-Q4_K_M.gguf"
        ));

        for mut refused in [
            spec(serde_json::json!({"model": run, "runtime": {"isq": "q8_0"}})),
            spec(serde_json::json!({"models": [{"model": run, "isq": "q8_0"}]})),
            spec(serde_json::json!({"models": [{"model": run}], "runtime": {"isq": "q8_0"}})),
        ] {
            let error = refused.resolve_sources().await.unwrap_err().to_string();
            assert!(error.contains("drop `isq`"), "{error}");
        }
    }

    #[test]
    fn an_unknown_option_is_refused() {
        let spec = serde_json::json!({
            "model": {"Plain": {"model_id": "org/model"}},
            "runtime": {"paged_cache": {"no_such_option": 32}},
        });
        assert!(serde_json::from_value::<EngineSpec>(spec).is_err());
    }
}
