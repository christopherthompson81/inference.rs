#![deny(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
// Shared helpers go unused when a family is off; the all-families lint still catches real dead code.
#![cfg_attr(
    not(all(
        feature = "models-deepseek",
        feature = "models-gemma",
        feature = "models-llama",
        feature = "models-other",
        feature = "models-phi",
        feature = "models-qwen",
        feature = "models-ssm"
    )),
    allow(dead_code, unused_imports, unused_macros)
)]
pub use embedding_models::dimensions::{EmbeddingDimensions, EmbeddingLengths};
pub use engine::{
    AgentRunner, DEFAULT_MAX_TOOL_ROUNDS, ENGINE_INSTRUCTIONS, Engine, EngineInstruction,
    IntervalLogger, SearchEmbeddingModel, SpeculativeStats, TERMINATE_ALL_NEXT_STEP, agent,
    agentic_session,
    agentic_session::{AgenticSessionStore, SerializedSession, SerializedVideo},
};
use hf_hub::Cache;
use inference_nn::matformer;
use inference_tensor::Device;
pub use kv_cache::HOST_BACKED_GPU_PREFIXES;
pub use pipeline::CalibrationStatus;
pub use pipeline::ModelCategory;
pub use pipeline::Pipeline;
pub use pipeline::{
    EmbeddingCapabilities, checkpoint_answers_decisions, checkpoint_reranks,
    gguf_answers_decisions, gguf_reranks,
};
pub use prefix_store::{PrefixStoreSettings, local_weight_stamps};
use speculative::SpeculativeConfig;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;
use std::time::{Duration, Instant};
use std::{
    cell::RefCell,
    error::Error,
    fs::OpenOptions,
    io::Write,
    path::PathBuf,
    sync::{Arc, Mutex, RwLock},
    thread::{self, JoinHandle},
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::sync::mpsc::{Sender, channel};
use tracing::{debug, info, warn};

fn build_engine_runtime() -> Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .worker_threads(inference_tensor::utils::get_num_threads())
        .on_thread_start(inference_tensor::utils::set_thread_affinity)
        .build()
        .unwrap()
}

pub const INFERENCE_RS_GIT_REVISION: &str = match option_env!("INFERENCE_RS_GIT_REVISION") {
    Some(value) => value,
    None => "unknown",
};
pub const INFERENCE_RS_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const DEFAULT_ENGINE_REQUEST_QUEUE_CAPACITY: usize = 10_000;
// Bounded so a wedged engine cannot hang drop forever; normal termination takes milliseconds.
const ENGINE_DROP_JOIN_TIMEOUT: Duration = Duration::from_secs(10);
const ENGINE_DROP_POLL_INTERVAL: Duration = Duration::from_millis(5);
pub const REQUEST_QUEUE_DURATION_METRIC: &str = "inference_request_queue_duration_seconds";

// GPU tests share one device and process-global CUDA state (memory pools, graph scopes), so they run one at a time.
#[cfg(all(test, feature = "cuda"))]
static CUDA_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

// GPU tests run by default under `--features cuda`, skip without a device, and hold the lock for the test's lifetime.
#[cfg(all(test, feature = "cuda"))]
macro_rules! skip_without_cuda {
    () => {
        let _cuda_test_guard = crate::CUDA_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if inference_tensor::Device::new_cuda(0).is_err() {
            eprintln!("SKIP {}: no CUDA device", module_path!());
            return Ok(());
        }
    };
}

pub use inference_nn::decision;
pub use inference_nn::embedding::late_interaction::max_sim;
use inference_nn::get_mut_arcmutex;
pub use inference_nn::loaders::{
    AlignedWord, AudioTranscriber, SpeakerPrompt, TimedSegment, TranscriptText,
};
pub use inference_nn::logits_reference;
pub use inference_nn::media_inputs::audio_reply::{AudioReplyOptions, AudioReplyOrder};
pub use inference_nn::metal::warmup_metal_kernels;
/// Model-load progress for hosts that show it: register a sink, get each stage's counts.
pub mod load_progress {
    pub use inference_nn::utils::progress::{
        ProgressEvent, ProgressSink, ProgressSinkGuard, ProgressUnit, add_progress_sink,
    };
}
use inference_nn::{
    amoe, attention, cuda, device_map, flashinfer, gdn, kv_cache, lora, model, moe,
    paged_attention, sampler, topology, utils,
};

mod adapter;
mod agent_approval;
mod audio_reply;
mod chat_collector;
mod engine;
mod gguf_imatrix;
mod gguf_write;
mod inkling2_recipe;
mod model_source;
mod qwen4_recipe;
pub use gguf_imatrix::{
    HessianDir, ImatrixMapping, cimatrix_for_gguf, hessians_for_checkpoint, hessians_for_gguf,
};
pub use inference_gguf::hf_convert::{ConvertOptions, FloatType, HfGgufSource};
pub use inference_gguf::official_checkpoint_experts;
pub use inference_nn::control_vectors;
pub use inkling2_recipe::{
    INKLING2_RECIPE_C, Inkling2Recipe, ensure_inkling2_recipe, inkling2_checkpoint_dir,
    inkling2_recipe_bytes, inkling2_recipe_path, is_inkling2_checkpoint,
};
#[cfg(feature = "models-ssm")]
pub use inkling2_recipe::{Inkling2CheckpointSource, write_inkling2_recipe};
pub use qwen4_recipe::{
    QWEN4_LIGHT_RECIPE, Qwen4FloatGguf, ensure_qwen4_recipe, is_qwen4_float_gguf, qwen4_float_gguf,
    qwen4_recipe_bytes, qwen4_recipe_path, qwen4_recipe_plan,
};

/// While it lives, a CUDA device's memory pool keeps what it frees instead of handing it back to the driver at the
/// next sync, as a running engine's does: a long tool reallocating large buffers (a GGUF quantize, a streamed
/// collection) otherwise maps them afresh after every sync (~65 ms a GB). Holds nothing off CUDA.
pub struct MemoryPoolRetention {
    #[cfg(feature = "cuda")]
    _retention: Option<pipeline::cuda_graph::CudaMemoryPoolRetention>,
}

/// [`MemoryPoolRetention`] for `device`; a failure to retain is logged and leaves the pool as it is.
pub fn retain_memory_pool(device: &inference_tensor::Device) -> MemoryPoolRetention {
    #[cfg(feature = "cuda")]
    {
        let retention = match device {
            inference_tensor::Device::Cuda(cuda) => {
                pipeline::cuda_graph::retain_cuda_memory_pool(&cuda.cuda_stream())
                    .inspect_err(|err| {
                        tracing::warn!("Failed to retain the CUDA memory pool: {err}")
                    })
                    .ok()
            }
            _ => None,
        };
        MemoryPoolRetention {
            _retention: retention,
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = device;
        MemoryPoolRetention {}
    }
}
pub use gguf_write::GgufWriteSummary;
use inference_nn::media_inputs::video as video_input;
pub use video_input::{VideoFrameSampling, VideoInput, sample_frame_indices};
mod embedding_models;
pub mod search;

mod block_diffusion;
pub mod distributed;
use inference_gguf as gguf;
pub use inference_nn::loaders::{MessagePart, place_media};
pub use inference_protocol::chat_template::{ChatTemplate, is_chat_template_request_error};
pub use inference_protocol::files;
pub use inference_protocol::images;
pub use inference_protocol::text_origin::set_engine_text;
mod models;
mod panics;
mod pipeline;
mod prefix_cacher;
mod prefix_store;
pub use inference_protocol::reasoning_parsers;
#[cfg(feature = "cuda")]
pub mod kernel_fetch;
pub mod remote_fetch;
mod request;
mod response;
mod scheduler;
mod sequence;
pub(crate) mod sequence_macros;
pub(crate) mod speculative;
mod verified_download;
use inference_protocol::tools;
mod vision_models;

pub(crate) use adapter::AdapterLease;
#[doc(hidden)]
pub use adapter::DynamicLoraRuntime;
pub use adapter::{
    AdapterGenerationId, AdapterGenerationParseError, AdapterSelection, DEFAULT_LORA_MAX_ADAPTERS,
    DEFAULT_LORA_MAX_BYTES, DEFAULT_LORA_MAX_RANK, LoraAdapterError, LoraAdapterFiles,
    LoraAdapterInfo, LoraAdapterLoadPolicy, LoraAdapterRoute, LoraAdapterSpec,
    LoraAdapterSpecParseError, LoraResidentGenerationInfo, LoraRuntimeConfig, LoraRuntimeStatus,
    MAX_LORA_ALIAS_BYTES,
};
pub use agent_approval::{
    AgentToolApproval, AgentToolApprovalAsyncCallback, AgentToolApprovalCallback,
    AgentToolApprovalDecision, AgentToolApprovalHandler,
};
pub use amoe::{AnyMoeConfig, AnyMoeExpertType};
pub use audio_reply::AudioReplyRequest;
pub use chat_collector::{ChatResponseCollector, encode_agentic_tool_images};
pub use device_map::{DeviceLayerMapMetadata, DeviceMapMetadata, DeviceMapSetting};
pub use files::{
    FILE_PURPOSE_GENERATED_IMAGE, FILE_PURPOSE_USER_DATA, File, FileContent, FileSource, FileStore,
    RequestedFile,
};
pub use gguf::mmproj_writer::{MmprojSummary, mmproj_architectures, write_mmproj};
pub use gguf::nemotron_transcribe_bindings::write_nemotron_transcribe_audio_gguf;
pub use gguf::{GGUF_MULTI_FILE_DELIMITER, GGUFArchitecture};
pub use inference_audio::{AudioInput, MAX_SPEECH_RATE, MAX_SPEECH_SECONDS, SPEECH_SAMPLE_RATE};
pub use inference_code_exec::{
    CodeExecutionConfig, DEFAULT_CODE_EXEC_TIMEOUT_SECS, DEFAULT_SHELL_TIMEOUT_SECS, ShellConfig,
};
pub use inference_mcp::{
    AgentPermission, AgentToolApprovalNotifier, AgentToolApprovalRequest, AgentToolKind,
    AgentToolMetadata, AgentToolSource, CalledFunction, CodeExecutionApprovalNotifier,
    CodeExecutionPermission, Function, MultimodalToolCallback, ShellOptions, ShellSkillMount, Tool,
    ToolCallContext, ToolCallback, ToolCallbackKind, ToolCallbackWithTool, ToolOutput, ToolType,
    sandbox_key,
};
pub use inference_mcp::{McpClient, McpClientConfig, McpServerConfig, McpServerSource};
pub use inference_models_speech::{
    GeneratedMusic, Lfm2AudioSampling, MUSIC_STOPPED, MusicCapabilities, MusicOptions,
    MusicProgress, OptionUse, ProgressFn, ScoreMode, SpeechCapabilities, SpeechGenerationConfig,
    SpeechOptions, SpeechReference, TimedText, Transcription, TranscriptionOptions,
    TranscriptionProgress,
    diarization::{Diarization, DiarizationOptions, SpeakerSegment},
    parakeet::{PRESETS as ASR_QUANT_PRESETS, QuantPolicy as AsrQuantPolicy},
    qwen3_tts::Sampling as Qwen3TtsSampling,
    silero::{SegmentOptions, VoiceActivity},
    utils as speech_utils,
    voxlingua::{
        Language, LanguageIdentification, LanguageProbability,
        MAX_SECONDS as LANGUAGE_ID_MAX_SECONDS,
    },
};
pub use inference_nn::media_inputs::media::audio_hash;
pub use inference_quant::parse_isq_value;
pub use inference_quant::{IsqBits, IsqType};
pub use inference_sandbox::{NetworkMode, SandboxMode, SandboxPolicy, SandboxProfile};
pub use model_source::{ensure_hub_request, local_model_paths};
pub use paged_attention::{
    KvProfile, MemoryGpuConfig, PagedAttentionConfig, PagedCacheLayers, PagedCacheType,
};
#[cfg(feature = "models-gemma")]
pub use pipeline::GemmaLoader;
#[cfg(feature = "models-qwen")]
pub use pipeline::Qwen2Loader;
#[cfg(feature = "models-other")]
pub use pipeline::Starcoder2Loader;
pub use pipeline::get_device_layers_for_loader;
pub use pipeline::hf::build_api_with_cache;
pub use pipeline::hf::{
    FileDownloadProgress, HF_HUB_OFFLINE_ENV, default_hf_cache_dir, download_repo_files,
    hf_home_dir, hf_hub_cache_dir, hf_token_path, is_hf_hub_offline, list_model_files,
    probe_hf_repo_files, read_model_file_range, try_get_model_file,
};
// Named only by the ModelSelected schema attributes.
#[cfg(feature = "utoipa")]
pub use pipeline::UqffWriteSpec;
pub use pipeline::{
    AdapterPaths, AnyMoeLoader, AnyMoePipeline, AutoDeviceMapParams, AutoEmbeddingLoader,
    AutoLoader, AutoLoaderBuilder, AutoMultimodalLoader, AutoNormalLoader, DetectedModel,
    DetectedModelKind, DiarizationLoader, DiarizationLoaderType, DiffusionGenerationParams,
    DiffusionLoader, DiffusionLoaderBuilder, DiffusionLoaderType, EmbeddingLoader,
    EmbeddingLoaderBuilder, EmbeddingLoaderType, EmbeddingModelPaths, EmbeddingSpecificConfig,
    GGMLLoader, GGMLLoaderBuilder, GGMLSpecificConfig, GGUFLoader, GGUFLoaderBuilder,
    GGUFSpecificConfig, HfConfigOverrides, IsqOrganization, LanguageIdLoader, LoadOptions, Loader,
    LocalModelPaths, MAX_REFERENCE_IMAGES, Modalities, ModelKind, ModelPaths, MultimodalLoader,
    MultimodalLoaderBuilder, MultimodalLoaderType, MultimodalPromptPrefixer,
    MultimodalSpecificConfig, NormalLoader, NormalLoaderBuilder, NormalLoaderType,
    NormalSpecificConfig, ReferenceImages, ResolvedLoraAdapter, SpeechLoader, SpeechLoaderType,
    SpeechPipeline, SupportedModality, TokenSource, TranscriptionLoader, TranscriptionLoaderType,
    TranscriptionPipeline, UQFF_MULTI_FILE_DELIMITER, UqffWriteConfig, VoiceActivityLoader,
    detect_local_model, expand_isq_value, expand_uqff_shards, local_package_ggufs,
    parse_uqff_shard, resolve_uqff_report_output, resolve_uqff_shorthand, write_asr_gguf,
    write_hidream_gguf,
};
pub use pipeline::{
    DEFAULT_CALIBRATION_CHUNK, Exl3WriteConfig, HessiansConfig, InOrderQuantizeConfig,
    KldScoreConfig, LayersNotStreamed, MODEL_RUN, MeasureConfig, report_kld_runs,
};
#[cfg(feature = "models-llama")]
pub use pipeline::{
    Idefics2Loader, LLaVALoader, LLaVANextLoader, LlamaLoader, MistralLoader, MixtralLoader,
};
#[cfg(feature = "models-phi")]
pub use pipeline::{Phi2Loader, Phi3Loader, Phi3VLoader};
pub use request::{
    ApproximateUserLocation, AudioReplyFormat, CalibrationAction, CalibrationRequest, Constraint,
    ControlVectorRequest, DetokenizationRequest, DiarizationProgressHook, EmbeddingPart,
    FINISH_REASON_CANCELED, FINISH_REASON_LENGTH, HearAudioOp, HearAudioRequest, HeardAudio,
    ImageGenerationResponseFormat, JointDecisionRequest, LlguidanceGrammar, MessageContent,
    MusicProgressHook, NormalRequest, PagedCacheLayersRequest, PagedCacheLayersState,
    ReasoningEffort, RequantizeRequest, Request, RequestCancellation, RequestMessage,
    SearchContextSize, TeacherForcing, TokenizationRequest, TokenizedText,
    TranscriptionProgressHook, TranscriptionStreamOp, TranscriptionStreamRequest,
    TranscriptionStreamUpdate, WebSearchContentType, WebSearchFilters, WebSearchImageSettings,
    WebSearchOptions, WebSearchReturnTokenBudget, WebSearchUserLocation, WordTimestampsRequest,
    resolve_reasoning_controls,
};
pub use response::*;
pub use sampler::{
    CustomLogitsProcessor, DrySamplingParams, ModelGenerationDefaults, SamplingParams, StopTokens,
};
pub use scheduler::{
    DEFAULT_MAX_DECODE_STEPS_BEFORE_PREFILL, DEFAULT_MAX_NUM_BATCHED_TOKENS,
    DEFAULT_MAX_PREFILL_CHUNK_TOKENS, SchedulerConfig, SchedulerLimits,
};
pub use search::{SearchCallback, SearchEmbedder, SearchFunctionParameters, SearchResult};
use serde::Serialize;
pub use speculative::{
    MtpConfig, MtpDraftSamplingMethod, MtpRuntimeConfig, reserve_external_mtp_memory,
    reserve_external_mtp_memory_with_runtime,
};
use tokio::runtime::Runtime;
pub use tools::{
    AllowedToolChoice, AllowedToolsMode, AllowedToolsToolChoice, AllowedToolsToolChoiceType,
    NamedFunctionToolChoice, ToolCallResponse, ToolCallType, ToolChoice,
};
pub use topology::Topology;
pub use utils::debug::{LogVerbosity, initialize_inference_logging, initialize_logging};
pub use utils::memory_usage::{MemoryUsage, has_dedicated_memory};
pub use utils::normal::{ModelDType, TryIntoDType};
pub use utils::{drop_paged_attn, paged_attn_supported, paged_attn_supported_on, using_flash_attn};

// re-export llguidance for easier LlguidanceGrammar construction
pub use llguidance;

pub static GLOBAL_HF_CACHE: OnceLock<Cache> = OnceLock::new();

/// Set the process-wide Hugging Face cache path before model discovery.
pub fn set_hf_cache_path(path: impl Into<PathBuf>) {
    GLOBAL_HF_CACHE.get_or_init(|| Cache::new(path.into()));
}

mod inference_rs;
pub use inference_rs::*;
