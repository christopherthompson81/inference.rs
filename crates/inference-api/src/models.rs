//! The models an engine serves: listing them, and unloading, reloading and inspecting one.

use futures::future::BoxFuture;
use inference_core::{
    EmbeddingCapabilities as CoreEmbeddingCapabilities,
    EmbeddingDimensions as CoreEmbeddingDimensions, EmbeddingLengths, InferenceRsError,
    ModelCategory as CoreModelCategory, ModelGenerationDefaults, ModelStatus as CoreModelStatus,
    MusicCapabilities as CoreMusicCapabilities, OptionUse, ScoreMode,
    SpeechCapabilities as CoreSpeechCapabilities, SupportedModality,
};
use inference_models_decision::{head_capabilities, label_capabilities};
use serde::Serialize;
use utoipa::ToSchema;

use crate::{
    api_error::{ApiError, ApiErrorKind},
    lora_routing::{DEFAULT_MODEL_ID, list_lora_adapter_models},
    openai::{
        EmbeddingCapabilities, EmbeddingDimensions, GenerationDefaults, Modality, ModelCategory,
        ModelModalities, ModelObject, ModelObjects, MusicCapabilities, MusicScoreMode,
        SpeechCapabilities, SpeechOptionUse, TranscriptionCapabilities,
    },
    types::SharedInferenceRsState,
};

const MODEL_OBJECT: &str = "model";
const MODEL_CONFLICT: &str = "model_conflict";
const MODEL_LIST_OBJECT: &str = "list";
const MODEL_OWNER: &str = "local";

/// Cache counters for each loaded model, counted since it loaded (the prefix ones since its engine last started);
/// a caller diffs two readings to see what the requests between them used.
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct CacheStats {
    #[schema(example = "list")]
    pub object: String,
    pub data: Vec<ModelCacheStats>,
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct ModelCacheStats {
    pub model_id: String,
    /// Prompt sequences that reused a cached prefix.
    pub prefix_cache_hits: usize,
    /// Prompt sequences started, whether or not prefix caching was on for them.
    pub prefix_cache_sequences: usize,
    /// Media encodings the model reused and computed; media already covered by a reused prefix is neither. Absent
    /// for a model without an encoder cache.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoder_cache: Option<EncoderCacheStats>,
}

#[derive(Debug, Clone, Copy, inference_json::FromJson, Serialize, ToSchema)]
pub struct EncoderCacheStats {
    pub hits: usize,
    pub misses: usize,
}

/// The cache counters of every loaded model.
pub(crate) fn cache_stats(state: &SharedInferenceRsState) -> Result<CacheStats, ApiError> {
    let mut data = Vec::new();
    let mut models = state.list_models_with_status().map_err(core_error)?;
    models.sort_by(|(a, _), (b, _)| a.cmp(b));
    for (model_id, status) in models {
        if status != CoreModelStatus::Loaded {
            continue;
        }
        // A model unloading between the listing and this lookup is left out rather than failing the call.
        let Ok(logger) = state.get_logger(Some(&model_id)) else {
            continue;
        };
        let (prefix_cache_hits, prefix_cache_sequences) = logger.prefix_cache_stats();
        data.push(ModelCacheStats {
            model_id,
            prefix_cache_hits,
            prefix_cache_sequences,
            encoder_cache: logger
                .encoder_cache_stats()
                .map(|(hits, misses)| EncoderCacheStats { hits, misses }),
        });
    }
    Ok(CacheStats {
        object: MODEL_LIST_OBJECT.to_string(),
        data,
    })
}

/// Speculative decoding counters for each loaded model, counted since it loaded; all zero without a proposer.
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct SpeculativeStats {
    #[schema(example = "list")]
    pub object: String,
    pub data: Vec<ModelSpeculativeStats>,
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct ModelSpeculativeStats {
    pub model_id: String,
    /// Sequences verified: one per sequence per step that ran speculative verification.
    pub drafts: usize,
    pub draft_tokens_proposed: usize,
    pub draft_tokens_accepted: usize,
    /// Accepted draft tokens at each 0-based proposal position; the drop-off shows where proposals start failing.
    pub accepted_per_position: Vec<usize>,
    /// Verified sequences by the draft tokens each proposed, at index count - 1: the depths an autotuner chose.
    pub drafts_per_width: Vec<usize>,
}

pub(crate) fn speculative_stats(
    state: &SharedInferenceRsState,
) -> Result<SpeculativeStats, ApiError> {
    let mut data = Vec::new();
    let mut models = state.list_models_with_status().map_err(core_error)?;
    models.sort_by(|(a, _), (b, _)| a.cmp(b));
    for (model_id, status) in models {
        if status != CoreModelStatus::Loaded {
            continue;
        }
        // A model unloading between the listing and this lookup is left out rather than failing the call.
        let Ok(logger) = state.get_logger(Some(&model_id)) else {
            continue;
        };
        let stats = logger.speculative_stats();
        data.push(ModelSpeculativeStats {
            model_id,
            drafts: stats.drafts,
            draft_tokens_proposed: stats.draft_tokens_proposed,
            draft_tokens_accepted: stats.draft_tokens_accepted,
            accepted_per_position: stats.accepted_per_position,
            drafts_per_width: stats.drafts_per_width,
        });
    }
    Ok(SpeculativeStats {
        object: MODEL_LIST_OBJECT.to_string(),
        data,
    })
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct ModelRemoved {
    pub model_id: String,
}

/// The model a request without `model`, or naming `default`, goes to.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct DefaultModel {
    pub model_id: String,
}

/// Another id requests can name a served model by.
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelAlias {
    pub alias: String,
    pub model_id: String,
}

fn known_model(state: &SharedInferenceRsState, model_id: &str) -> Result<(), ApiError> {
    match state.model_exists(model_id) {
        Ok(true) => Ok(()),
        Ok(false) => Err(core_error(InferenceRsError::ModelNotFound(
            model_id.to_string(),
        ))),
        Err(error) => Err(core_error(error)),
    }
}

// Making a model the default needs it running; an unloaded one is reloaded first.
pub(crate) fn loaded_model(state: &SharedInferenceRsState, model_id: &str) -> Result<(), ApiError> {
    known_model(state, model_id)?;
    match state.is_model_loaded(model_id) {
        Ok(true) => Ok(()),
        Ok(false) => Err(model_conflict(format!(
            "model `{model_id}` is not loaded; reload it first"
        ))),
        Err(error) => Err(core_error(error)),
    }
}

fn model_conflict(message: String) -> ApiError {
    ApiError::new(ApiErrorKind::Conflict, message, Some(MODEL_CONFLICT), None)
}

/// Stops serving a model and frees it; when it was the default, another served model becomes the default.
pub(crate) async fn remove_model(
    state: &SharedInferenceRsState,
    request: ModelOperationRequest,
) -> Result<ModelRemoved, ApiError> {
    known_model(state, &request.model_id)?;
    // an unloaded model is just forgotten; a reload in progress would bring it back
    if matches!(
        state.get_model_status(&request.model_id),
        Ok(Some(CoreModelStatus::Reloading))
    ) {
        return Err(model_conflict(format!(
            "model `{}` is reloading; remove it once it is loaded",
            request.model_id
        )));
    }
    let (state, model_id) = (state.clone(), request.model_id.clone());
    // Removal hands the model's engine a blocking terminate.
    tokio::task::spawn_blocking(move || state.remove_model(&model_id))
        .await
        .map_err(|_| ApiError::internal())?
        .map_err(model_conflict)?;
    Ok(ModelRemoved {
        model_id: request.model_id,
    })
}

pub(crate) fn set_default_model(
    state: &SharedInferenceRsState,
    request: ModelOperationRequest,
) -> Result<DefaultModel, ApiError> {
    loaded_model(state, &request.model_id)?;
    state
        .set_default_model_id(&request.model_id)
        .map_err(model_conflict)?;
    Ok(DefaultModel {
        model_id: request.model_id,
    })
}

pub(crate) fn add_model_alias(
    state: &SharedInferenceRsState,
    alias: ModelAlias,
) -> Result<ModelAlias, ApiError> {
    known_model(state, &alias.model_id)?;
    state
        .register_model_alias(alias.alias.clone(), &alias.model_id)
        .map_err(model_conflict)?;
    Ok(alias)
}

/// Whether a request naming `model_id` would be routed: a served model, the `default` alias, or a LoRA adapter.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct ModelServed {
    pub model_id: String,
    pub served: bool,
}

/// The body of an unload, reload or status request.
#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct ModelOperationRequest {
    #[schema(example = "my-model")]
    pub model_id: String,
}

#[derive(Debug, Clone, Copy, inference_json::FromJson, Serialize, ToSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ModelStatus {
    Loaded,
    Unloaded,
    Reloading,
}

impl From<CoreModelStatus> for ModelStatus {
    fn from(status: CoreModelStatus) -> Self {
        match status {
            CoreModelStatus::Loaded => Self::Loaded,
            CoreModelStatus::Unloaded => Self::Unloaded,
            CoreModelStatus::Reloading => Self::Reloading,
        }
    }
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize, ToSchema)]
pub struct ModelStatusResponse {
    #[schema(example = "my-model")]
    pub model_id: String,
    pub status: ModelStatus,
    /// Device memory the model holds while resident, or held when last resident; absent before its first load and on
    /// devices that are not measured (CPU, Metal)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory: Option<ModelMemory>,
}

/// What one model's load took on its device: the device's used memory before and after it, with cached pool blocks
/// returned first.
#[derive(Debug, Clone, Copy, inference_json::FromJson, Serialize, ToSchema)]
pub struct ModelMemory {
    /// CUDA device ordinal
    pub device: usize,
    pub bytes: u64,
}

impl From<inference_core::Footprint> for ModelMemory {
    fn from(f: inference_core::Footprint) -> Self {
        Self {
            device: f.device,
            bytes: f.bytes,
        }
    }
}

pub(crate) fn core_error(error: InferenceRsError) -> ApiError {
    ApiError::from_error(&error, ApiErrorKind::Internal)
}

fn model_object(state: &SharedInferenceRsState, id: String) -> ModelObject {
    ModelObject {
        root: Some(id.clone()),
        id,
        object: MODEL_OBJECT,
        created: state.get_creation_time(),
        owned_by: MODEL_OWNER,
        parent: None,
        adapter_generation: None,
        status: None,
        memory_bytes: None,
        memory_device: None,
        tools_available: None,
        mcp_tools_count: None,
        mcp_servers_connected: None,
        max_model_len: None,
        category: None,
        modalities: None,
        speech: None,
        embedding: None,
        transcription: None,
        decision: None,
        music: None,
        generation_defaults: None,
        default: None,
    }
}

// A loaded model's limits and capabilities; `None` is the default model.
fn describe_loaded(
    state: &SharedInferenceRsState,
    model_id: Option<&str>,
    object: &mut ModelObject,
) {
    let Ok(config) = state.config(model_id) else {
        return;
    };
    object.max_model_len = config.max_seq_len;
    object.category = Some(category(&config.category));
    object.modalities = Some(ModelModalities {
        input: config.modalities.input.iter().map(modality).collect(),
        output: config.modalities.output.iter().map(modality).collect(),
    });
    object.speech = config
        .speech_capabilities
        .as_deref()
        .map(speech_capabilities);
    object.embedding = config
        .embedding_capabilities
        .as_deref()
        .map(embedding_capabilities);
    object.transcription = config
        .transcription_streams
        .map(|streams| TranscriptionCapabilities { streams });
    object.decision = match &config.label_decision {
        Some(profile) => Some(label_capabilities(profile)),
        None => config.decision_head.then(head_capabilities),
    };
    object.music = config.music_capabilities.as_deref().map(music_capabilities);
    object.generation_defaults = config.generation_defaults.map(generation_defaults);
}

fn embedding_capabilities(does: &CoreEmbeddingCapabilities) -> EmbeddingCapabilities {
    EmbeddingCapabilities {
        reranks: does.reranks,
        prompts: does.prompts.clone(),
        tasks: does.tasks.clone(),
        dimensions: (does.dimensions.as_ref())
            .and_then(CoreEmbeddingDimensions::lengths)
            .map(embedding_dimensions),
    }
}

fn embedding_dimensions(lengths: &EmbeddingLengths) -> EmbeddingDimensions {
    match lengths {
        EmbeddingLengths::List(sizes) => EmbeddingDimensions::List {
            sizes: sizes.clone(),
        },
        EmbeddingLengths::Range(sizes) => EmbeddingDimensions::Range {
            min: *sizes.start(),
            max: *sizes.end(),
        },
    }
}

fn option_use(option: OptionUse) -> SpeechOptionUse {
    match option {
        OptionUse::Unused => SpeechOptionUse::Unused,
        OptionUse::Optional => SpeechOptionUse::Optional,
        OptionUse::Required => SpeechOptionUse::Required,
    }
}

fn speech_capabilities(takes: &CoreSpeechCapabilities) -> SpeechCapabilities {
    SpeechCapabilities {
        voice: option_use(takes.voice),
        voices: takes.voices.clone(),
        default_voice: takes.default_voice.clone(),
        blends_voices: takes.blends_voices,
        invents_voice: takes.invents_voice,
        languages: takes.languages.clone(),
        reference_audio: option_use(takes.reference_audio),
        reference_text: option_use(takes.reference_text),
        instructions: option_use(takes.instructions),
        instruction_tags: takes.instruction_tags.clone(),
        speed: takes.speed,
        seed: takes.seed,
    }
}

fn music_capabilities(takes: &CoreMusicCapabilities) -> MusicCapabilities {
    let modes = takes.score_modes.iter().map(|mode| match mode {
        ScoreMode::Full => MusicScoreMode::Full,
        ScoreMode::Melody => MusicScoreMode::Melody,
        ScoreMode::Off => MusicScoreMode::Off,
    });
    MusicCapabilities {
        name: takes.name.to_string(),
        empty_lyrics: takes.empty_lyrics,
        max_duration: takes.max_duration,
        guidance_scale: takes.guidance_scale,
        steps: takes.steps,
        score_modes: modes.collect(),
    }
}

fn category(category: &CoreModelCategory) -> ModelCategory {
    match category {
        CoreModelCategory::Text => ModelCategory::Text,
        CoreModelCategory::Multimodal { .. } => ModelCategory::Multimodal,
        CoreModelCategory::Diffusion => ModelCategory::Diffusion,
        CoreModelCategory::Transcription => ModelCategory::Transcription,
        CoreModelCategory::VoiceActivity => ModelCategory::VoiceActivity,
        CoreModelCategory::Diarization => ModelCategory::Diarization,
        CoreModelCategory::LanguageId => ModelCategory::LanguageId,
        CoreModelCategory::Speech => ModelCategory::Speech,
        CoreModelCategory::Music => ModelCategory::Music,
        CoreModelCategory::Embedding => ModelCategory::Embedding,
    }
}

fn modality(modality: &SupportedModality) -> Modality {
    match modality {
        SupportedModality::Text => Modality::Text,
        SupportedModality::Audio => Modality::Audio,
        SupportedModality::Vision => Modality::Vision,
        SupportedModality::Video => Modality::Video,
        SupportedModality::Embedding => Modality::Embedding,
    }
}

fn generation_defaults(defaults: ModelGenerationDefaults) -> GenerationDefaults {
    GenerationDefaults {
        do_sample: defaults.do_sample,
        temperature: defaults.temperature,
        top_k: defaults.top_k,
        top_p: defaults.top_p,
        min_p: defaults.min_p,
        repetition_penalty: defaults.repetition_penalty,
        max_new_tokens: defaults.max_new_tokens,
        max_length: defaults.max_length,
        suppress_tokens: defaults.suppress_tokens,
        no_repeat_ngram_size: defaults.no_repeat_ngram_size,
    }
}

/// Every served model, preceded by the `default` alias and followed by each loaded LoRA adapter as its own model.
pub(crate) fn list_models(state: &SharedInferenceRsState) -> Result<ModelObjects, ApiError> {
    let models_with_status = state.list_models_with_status().map_err(core_error)?;
    let mut default_id = state.get_default_model_id().ok().flatten();
    let mut data = Vec::new();
    if !models_with_status.is_empty() {
        let mut object = model_object(state, DEFAULT_MODEL_ID.to_string());
        describe_loaded(state, None, &mut object);
        data.push(object);
    }
    for (model_id, status) in models_with_status {
        let mut object = model_object(state, model_id.clone());
        if status == CoreModelStatus::Loaded {
            // Each lookup takes the engine lock again, so a model unloading meanwhile leaves these unset rather than
            // failing the list.
            let tools_count = state.get_tools_count(Some(&model_id)).unwrap_or_default();
            let has_mcp = state.has_mcp_client(Some(&model_id)).unwrap_or_default();
            if has_mcp || tools_count > 0 {
                object.tools_available = Some(tools_count > 0);
                object.mcp_tools_count = Some(tools_count);
                object.mcp_servers_connected = Some(1);
            }
            describe_loaded(state, Some(&model_id), &mut object);
        }
        object.status = Some(status.to_string());
        if let Ok(Some(footprint)) = state.model_footprint(&model_id) {
            object.memory_bytes = Some(footprint.bytes);
            object.memory_device = Some(footprint.device);
        }
        // A reloading model can be listed twice; only its first card is marked.
        if default_id.as_deref() == Some(model_id.as_str()) {
            object.default = default_id.take().map(|_| true);
        }
        data.push(object);
    }
    for adapter_model in list_lora_adapter_models(state).map_err(core_error)? {
        let mut object = model_object(state, adapter_model.id);
        object.root = Some(adapter_model.adapter.alias.clone());
        object.parent = Some(adapter_model.parent);
        object.adapter_generation = Some(adapter_model.adapter.generation.to_string());
        object.status = Some(CoreModelStatus::Loaded.to_string());
        data.push(object);
    }
    Ok(ModelObjects {
        object: MODEL_LIST_OBJECT,
        data,
    })
}

/// Unloads a model; one that is already unloaded is not an error.
pub(crate) fn unload_model(
    state: &SharedInferenceRsState,
    request: ModelOperationRequest,
) -> Result<ModelStatusResponse, ApiError> {
    let result = state.unload_model(&request.model_id);
    unload_result(request.model_id, result)
}

/// Reloads an unloaded model; one that is already loaded is not an error.
pub(crate) fn reload_model<'a>(
    state: &'a SharedInferenceRsState,
    request: ModelOperationRequest,
) -> BoxFuture<'a, Result<ModelStatusResponse, ApiError>> {
    Box::pin(reload_model_inner(state, request))
}

async fn reload_model_inner(
    state: &SharedInferenceRsState,
    request: ModelOperationRequest,
) -> Result<ModelStatusResponse, ApiError> {
    let result = state.reload_model(&request.model_id).await;
    reload_result(request.model_id, result)
}

pub(crate) fn model_status(
    state: &SharedInferenceRsState,
    request: ModelOperationRequest,
) -> Result<ModelStatusResponse, ApiError> {
    let result = state.get_model_status(&request.model_id);
    let memory = state
        .model_footprint(&request.model_id)
        .ok()
        .flatten()
        .map(ModelMemory::from);
    status_result(request.model_id, result).map(|status| ModelStatusResponse { memory, ..status })
}

fn unload_result(
    model_id: String,
    result: Result<(), InferenceRsError>,
) -> Result<ModelStatusResponse, ApiError> {
    match result {
        Ok(()) | Err(InferenceRsError::ModelAlreadyUnloaded(_)) => Ok(ModelStatusResponse {
            model_id,
            status: ModelStatus::Unloaded,
            memory: None,
        }),
        Err(error) => Err(core_error(error)),
    }
}

fn reload_result(
    model_id: String,
    result: Result<(), InferenceRsError>,
) -> Result<ModelStatusResponse, ApiError> {
    match result {
        Ok(()) | Err(InferenceRsError::ModelAlreadyLoaded(_)) => Ok(ModelStatusResponse {
            model_id,
            status: ModelStatus::Loaded,
            memory: None,
        }),
        Err(error) => Err(core_error(error)),
    }
}

fn status_result(
    model_id: String,
    result: Result<Option<CoreModelStatus>, InferenceRsError>,
) -> Result<ModelStatusResponse, ApiError> {
    match result.map_err(core_error)? {
        Some(status) => Ok(ModelStatusResponse {
            model_id,
            status: status.into(),
            memory: None,
        }),
        None => Err(core_error(InferenceRsError::ModelNotFound(model_id))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kind(result: Result<ModelStatusResponse, ApiError>) -> Result<ModelStatus, ApiErrorKind> {
        result
            .map(|response| response.status)
            .map_err(|error| error.kind)
    }

    #[test]
    fn unload_results_use_operation_kinds() {
        let model = || "model".to_string();
        assert_eq!(
            kind(unload_result(model(), Ok(()))),
            Ok(ModelStatus::Unloaded)
        );
        assert_eq!(
            kind(unload_result(
                model(),
                Err(InferenceRsError::ModelAlreadyUnloaded(model()))
            )),
            Ok(ModelStatus::Unloaded)
        );
        assert_eq!(
            kind(unload_result(
                model(),
                Err(InferenceRsError::ModelNotFound(model()))
            )),
            Err(ApiErrorKind::NotFound)
        );
        assert_eq!(
            kind(unload_result(
                model(),
                Err(InferenceRsError::NoLoaderConfig(model()))
            )),
            Err(ApiErrorKind::InvalidRequest)
        );
        assert_eq!(
            kind(unload_result(
                model(),
                Err(InferenceRsError::ModelReloading(model()))
            )),
            Err(ApiErrorKind::Conflict)
        );
        assert_eq!(
            kind(unload_result(
                model(),
                Err(InferenceRsError::EnginePoisoned)
            )),
            Err(ApiErrorKind::Internal)
        );
    }

    #[test]
    fn reload_and_status_results_preserve_idempotency() {
        let model = || "model".to_string();
        assert_eq!(
            kind(reload_result(
                model(),
                Err(InferenceRsError::ModelAlreadyLoaded(model()))
            )),
            Ok(ModelStatus::Loaded)
        );
        assert_eq!(
            kind(reload_result(
                model(),
                Err(InferenceRsError::ModelReloading(model()))
            )),
            Err(ApiErrorKind::Conflict)
        );
        assert_eq!(
            kind(status_result(model(), Ok(None))),
            Err(ApiErrorKind::NotFound)
        );
        assert_eq!(
            kind(status_result(model(), Ok(Some(CoreModelStatus::Reloading)))),
            Ok(ModelStatus::Reloading)
        );
    }

    #[test]
    fn internal_model_errors_do_not_expose_details() {
        let error = reload_result(
            "model".to_string(),
            Err(InferenceRsError::ReloadFailed(
                "private failure".to_string(),
            )),
        )
        .unwrap_err();
        assert_eq!(error.kind, ApiErrorKind::Internal);
        assert!(!error.message.contains("private failure"), "{error:?}");
    }
}
