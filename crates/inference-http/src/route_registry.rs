#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RouteInfo {
    pub path: &'static str,
    pub methods: &'static str,
    pub kind: RouteKind,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RouteKind {
    OpenAi,
    Anthropic,
    InferenceRs,
    Docs,
    Ui,
}

impl RouteInfo {
    pub const fn new(path: &'static str, methods: &'static str, kind: RouteKind) -> Self {
        Self {
            path,
            methods,
            kind,
        }
    }
}

/// Where the web UI is nested; request metrics treat it as housekeeping.
pub const UI_ROUTE: &str = "/ui";

pub const CHAT_COMPLETIONS_ROUTE: RouteInfo =
    RouteInfo::new("/v1/chat/completions", "POST", RouteKind::OpenAi);
pub const ANTHROPIC_MESSAGES_ROUTE: RouteInfo =
    RouteInfo::new("/v1/messages", "POST", RouteKind::Anthropic);
pub const ANTHROPIC_COUNT_TOKENS_ROUTE: RouteInfo =
    RouteInfo::new("/v1/messages/count_tokens", "POST", RouteKind::Anthropic);
pub const COMPLETIONS_ROUTE: RouteInfo =
    RouteInfo::new("/v1/completions", "POST", RouteKind::OpenAi);
pub const EMBEDDINGS_ROUTE: RouteInfo = RouteInfo::new("/v1/embeddings", "POST", RouteKind::OpenAi);
pub const RERANK_ROUTE: RouteInfo = RouteInfo::new("/v1/rerank", "POST", RouteKind::InferenceRs);
pub const DECISIONS_ROUTE: RouteInfo =
    RouteInfo::new("/v1/decisions", "POST", RouteKind::InferenceRs);
// TypeSafe's name for the same request, which llama.cpp and laya's own server answer too
pub const SYSTEMONE_ROUTE: RouteInfo =
    RouteInfo::new("/v1/systemone", "POST", RouteKind::InferenceRs);
pub const MODELS_ROUTE: RouteInfo = RouteInfo::new("/v1/models", "GET", RouteKind::OpenAi);
pub const LOAD_LORA_ADAPTER_ROUTE: RouteInfo =
    RouteInfo::new("/v1/load_lora_adapter", "POST", RouteKind::InferenceRs);
pub const UNLOAD_LORA_ADAPTER_ROUTE: RouteInfo =
    RouteInfo::new("/v1/unload_lora_adapter", "POST", RouteKind::InferenceRs);
pub const LIST_LORA_ADAPTERS_ROUTE: RouteInfo =
    RouteInfo::new("/v1/lora_adapters", "GET", RouteKind::InferenceRs);
pub const UNLOAD_MODEL_ROUTE: RouteInfo =
    RouteInfo::new("/v1/models/unload", "POST", RouteKind::InferenceRs);
pub const RELOAD_MODEL_ROUTE: RouteInfo =
    RouteInfo::new("/v1/models/reload", "POST", RouteKind::InferenceRs);
pub const MODEL_STATUS_ROUTE: RouteInfo =
    RouteInfo::new("/v1/models/status", "POST", RouteKind::InferenceRs);
pub const ADD_MODEL_ROUTE: RouteInfo =
    RouteInfo::new("/v1/models/add", "POST", RouteKind::InferenceRs);
pub const REMOVE_MODEL_ROUTE: RouteInfo =
    RouteInfo::new("/v1/models/remove", "POST", RouteKind::InferenceRs);
pub const DEFAULT_MODEL_ROUTE: RouteInfo =
    RouteInfo::new("/v1/models/default", "POST", RouteKind::InferenceRs);
pub const MODEL_ALIAS_ROUTE: RouteInfo =
    RouteInfo::new("/v1/models/alias", "POST", RouteKind::InferenceRs);
pub const MODEL_CACHE_STATS_ROUTE: RouteInfo =
    RouteInfo::new("/v1/models/cache_stats", "GET", RouteKind::InferenceRs);
pub const MODEL_SPECULATIVE_STATS_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/models/speculative_stats",
    "GET",
    RouteKind::InferenceRs,
);
pub const TUNE_MODEL_ROUTE: RouteInfo =
    RouteInfo::new("/v1/models/tune", "POST", RouteKind::InferenceRs);
pub const SYSTEM_INFO_ROUTE: RouteInfo =
    RouteInfo::new("/v1/system/info", "GET", RouteKind::InferenceRs);
pub const SYSTEM_DOCTOR_ROUTE: RouteInfo =
    RouteInfo::new("/v1/system/doctor", "POST", RouteKind::InferenceRs);
pub const HEALTH_ROUTE: RouteInfo = RouteInfo::new("/health", "GET", RouteKind::InferenceRs);
pub const ROOT_ROUTE: RouteInfo = RouteInfo::new("/", "GET", RouteKind::InferenceRs);
/// Signs a browser in with an API key (POST) or out (DELETE).
pub const AUTH_SESSION_ROUTE: RouteInfo =
    RouteInfo::new("/auth/session", "POST, DELETE", RouteKind::InferenceRs);
pub const RE_ISQ_ROUTE: RouteInfo = RouteInfo::new("/re_isq", "POST", RouteKind::InferenceRs);
pub const CONTROL_VECTORS_ROUTE: RouteInfo =
    RouteInfo::new("/control_vectors", "GET", RouteKind::InferenceRs);
pub const SET_CONTROL_VECTORS_ROUTE: RouteInfo =
    RouteInfo::new("/control_vectors/set", "POST", RouteKind::InferenceRs);
pub const CALIBRATION_START_ROUTE: RouteInfo =
    RouteInfo::new("/calibration/start", "POST", RouteKind::InferenceRs);
pub const CALIBRATION_STATUS_ROUTE: RouteInfo =
    RouteInfo::new("/calibration/status", "GET", RouteKind::InferenceRs);
pub const CALIBRATION_APPLY_ROUTE: RouteInfo =
    RouteInfo::new("/calibration/apply", "POST", RouteKind::InferenceRs);
pub const IMAGE_GENERATION_ROUTE: RouteInfo =
    RouteInfo::new("/v1/images/generations", "POST", RouteKind::OpenAi);
pub const IMAGE_EDIT_ROUTE: RouteInfo =
    RouteInfo::new("/v1/images/edits", "POST", RouteKind::OpenAi);
pub const FILES_ROUTE: RouteInfo = RouteInfo::new("/v1/files", "GET, POST", RouteKind::OpenAi);
pub const FILE_ROUTE: RouteInfo =
    RouteInfo::new("/v1/files/{id}", "GET, DELETE", RouteKind::OpenAi);
pub const FILE_CONTENT_ROUTE: RouteInfo = RouteInfo::new(
    inference_api::files::FILE_CONTENT_PATH,
    "GET",
    RouteKind::OpenAi,
);
pub const CONTAINER_FILES_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/containers/{container_id}/files",
    "GET",
    RouteKind::OpenAi,
);
pub const CONTAINER_FILE_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/containers/{container_id}/files/{file_id}",
    "GET",
    RouteKind::OpenAi,
);
pub const CONTAINER_FILE_CONTENT_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/containers/{container_id}/files/{file_id}/content",
    "GET",
    RouteKind::OpenAi,
);
pub const SPEECH_GENERATION_ROUTE: RouteInfo =
    RouteInfo::new("/v1/audio/speech", "POST", RouteKind::OpenAi);
pub const MUSIC_GENERATION_ROUTE: RouteInfo =
    RouteInfo::new("/v1/audio/music", "POST", RouteKind::InferenceRs);
pub const MUSIC_STREAM_ROUTE: RouteInfo =
    RouteInfo::new("/v1/audio/music/stream", "POST", RouteKind::InferenceRs);
pub const TRANSCRIPTION_ROUTE: RouteInfo =
    RouteInfo::new("/v1/audio/transcriptions", "POST", RouteKind::OpenAi);
pub const TRANSCRIPTION_STREAM_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/audio/transcriptions/stream",
    "POST",
    RouteKind::InferenceRs,
);
pub const TRANSLATION_ROUTE: RouteInfo =
    RouteInfo::new("/v1/audio/translations", "POST", RouteKind::OpenAi);
pub const REALTIME_ROUTE: RouteInfo = RouteInfo::new("/v1/realtime", "GET", RouteKind::OpenAi);
pub const AUDIO_BUFFERS_ROUTE: RouteInfo =
    RouteInfo::new("/v1/audio/buffers", "POST", RouteKind::InferenceRs);
pub const AUDIO_BUFFER_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/audio/buffers/{id}",
    "GET, DELETE",
    RouteKind::InferenceRs,
);
pub const AUDIO_BUFFER_APPEND_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/audio/buffers/{id}/append",
    "POST",
    RouteKind::InferenceRs,
);
pub const VOICE_ACTIVITY_ROUTE: RouteInfo =
    RouteInfo::new("/v1/audio/vad", "POST", RouteKind::InferenceRs);
pub const DIARIZATION_ROUTE: RouteInfo =
    RouteInfo::new("/v1/audio/diarization", "POST", RouteKind::InferenceRs);
pub const LANGUAGE_ID_ROUTE: RouteInfo =
    RouteInfo::new("/v1/audio/language", "POST", RouteKind::InferenceRs);
pub const AGENT_APPROVAL_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/agent/approvals/{approval_id}",
    "POST",
    RouteKind::InferenceRs,
);
pub const RESPONSES_ROUTE: RouteInfo = RouteInfo::new("/v1/responses", "POST", RouteKind::OpenAi);
pub const SKILLS_ROUTE: RouteInfo = RouteInfo::new("/v1/skills", "GET, POST", RouteKind::OpenAi);
pub const SKILL_VERSIONS_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/skills/{skill_id}/versions",
    "GET, POST",
    RouteKind::OpenAi,
);
pub const RESPONSE_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/responses/{response_id}",
    "GET, DELETE",
    RouteKind::OpenAi,
);
pub const CANCEL_RESPONSE_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/responses/{response_id}/cancel",
    "POST",
    RouteKind::OpenAi,
);
pub const SESSION_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/sessions/{session_id}",
    "GET, PUT, DELETE",
    RouteKind::InferenceRs,
);

pub const MANAGER_INVENTORY_ROUTE: RouteInfo =
    RouteInfo::new("/v1/manager/inventory", "GET", RouteKind::InferenceRs);
pub const MANAGER_MODELS_ROUTE: RouteInfo =
    RouteInfo::new("/v1/manager/models", "GET", RouteKind::InferenceRs);
pub const MANAGER_LOAD_ROUTE: RouteInfo =
    RouteInfo::new("/v1/manager/load", "POST", RouteKind::InferenceRs);
pub const MANAGER_UNLOAD_ROUTE: RouteInfo =
    RouteInfo::new("/v1/manager/unload", "POST", RouteKind::InferenceRs);
pub const MANAGER_DOWNLOAD_ROUTE: RouteInfo =
    RouteInfo::new("/v1/manager/download", "POST", RouteKind::InferenceRs);
pub const MANAGER_DELETE_ROUTE: RouteInfo =
    RouteInfo::new("/v1/manager/delete", "POST", RouteKind::InferenceRs);
pub const MANAGER_SAVED_ROUTE: RouteInfo =
    RouteInfo::new("/v1/manager/saved", "GET", RouteKind::InferenceRs);
pub const MANAGER_SAVED_MODEL_ROUTE: RouteInfo = RouteInfo::new(
    "/v1/manager/saved/{model_id}",
    "PUT, DELETE",
    RouteKind::InferenceRs,
);
pub const LAYOUT_DETECT_ROUTE: RouteInfo =
    RouteInfo::new("/v1/layout/detect", "POST", RouteKind::InferenceRs);
pub const JOBS_ROUTE: RouteInfo = RouteInfo::new("/v1/jobs", "GET, POST", RouteKind::InferenceRs);
pub const JOB_ROUTE: RouteInfo =
    RouteInfo::new("/v1/jobs/{id}", "GET, DELETE", RouteKind::InferenceRs);
pub const CANCEL_JOB_ROUTE: RouteInfo =
    RouteInfo::new("/v1/jobs/{id}/cancel", "POST", RouteKind::InferenceRs);
pub const JOB_EVENTS_ROUTE: RouteInfo =
    RouteInfo::new("/v1/jobs/{id}/events", "GET", RouteKind::InferenceRs);
pub const JOB_FILE_ROUTE: RouteInfo =
    RouteInfo::new("/v1/jobs/{id}/files/{*file}", "GET", RouteKind::InferenceRs);

pub const INFERENCE_RS_API_ROUTES: &[RouteInfo] = &[
    ROOT_ROUTE,
    HEALTH_ROUTE,
    AUTH_SESSION_ROUTE,
    MODELS_ROUTE,
    LIST_LORA_ADAPTERS_ROUTE,
    UNLOAD_MODEL_ROUTE,
    RELOAD_MODEL_ROUTE,
    MODEL_STATUS_ROUTE,
    MODEL_CACHE_STATS_ROUTE,
    MODEL_SPECULATIVE_STATS_ROUTE,
    TUNE_MODEL_ROUTE,
    SYSTEM_INFO_ROUTE,
    SYSTEM_DOCTOR_ROUTE,
    CHAT_COMPLETIONS_ROUTE,
    RESPONSES_ROUTE,
    SKILLS_ROUTE,
    SKILL_VERSIONS_ROUTE,
    RESPONSE_ROUTE,
    CANCEL_RESPONSE_ROUTE,
    ANTHROPIC_MESSAGES_ROUTE,
    ANTHROPIC_COUNT_TOKENS_ROUTE,
    COMPLETIONS_ROUTE,
    EMBEDDINGS_ROUTE,
    RERANK_ROUTE,
    DECISIONS_ROUTE,
    SYSTEMONE_ROUTE,
    IMAGE_GENERATION_ROUTE,
    IMAGE_EDIT_ROUTE,
    SPEECH_GENERATION_ROUTE,
    MUSIC_GENERATION_ROUTE,
    MUSIC_STREAM_ROUTE,
    TRANSCRIPTION_ROUTE,
    TRANSCRIPTION_STREAM_ROUTE,
    TRANSLATION_ROUTE,
    REALTIME_ROUTE,
    AUDIO_BUFFERS_ROUTE,
    AUDIO_BUFFER_ROUTE,
    AUDIO_BUFFER_APPEND_ROUTE,
    VOICE_ACTIVITY_ROUTE,
    DIARIZATION_ROUTE,
    LANGUAGE_ID_ROUTE,
    FILES_ROUTE,
    FILE_ROUTE,
    FILE_CONTENT_ROUTE,
    SESSION_ROUTE,
    AGENT_APPROVAL_ROUTE,
    RE_ISQ_ROUTE,
    CONTROL_VECTORS_ROUTE,
    SET_CONTROL_VECTORS_ROUTE,
    CALIBRATION_START_ROUTE,
    CALIBRATION_STATUS_ROUTE,
    CALIBRATION_APPLY_ROUTE,
    JOBS_ROUTE,
    JOB_ROUTE,
    CANCEL_JOB_ROUTE,
    JOB_EVENTS_ROUTE,
    JOB_FILE_ROUTE,
];

/// Served with a model manager (`with_model_manager`).
pub const MODEL_MANAGER_ROUTES: &[RouteInfo] = &[
    MANAGER_INVENTORY_ROUTE,
    MANAGER_MODELS_ROUTE,
    MANAGER_LOAD_ROUTE,
    MANAGER_UNLOAD_ROUTE,
    MANAGER_DOWNLOAD_ROUTE,
    MANAGER_DELETE_ROUTE,
    MANAGER_SAVED_ROUTE,
    MANAGER_SAVED_MODEL_ROUTE,
    LAYOUT_DETECT_ROUTE,
];

pub const RUNTIME_LORA_API_ROUTES: &[RouteInfo] =
    &[LOAD_LORA_ADAPTER_ROUTE, UNLOAD_LORA_ADAPTER_ROUTE];

pub const INFERENCE_RS_SWAGGER_ROUTES: &[RouteInfo] = &[
    RouteInfo::new("/api-doc/openapi.json", "GET", RouteKind::Docs),
    RouteInfo::new("/docs", "GET", RouteKind::Docs),
    RouteInfo::new("/docs/", "GET", RouteKind::Docs),
    RouteInfo::new("/docs/{*rest}", "GET", RouteKind::Docs),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_registry_matches_lora_route_visibility() {
        assert!(INFERENCE_RS_API_ROUTES.contains(&LIST_LORA_ADAPTERS_ROUTE));
        assert!(!INFERENCE_RS_API_ROUTES.contains(&LOAD_LORA_ADAPTER_ROUTE));
        assert!(!INFERENCE_RS_API_ROUTES.contains(&UNLOAD_LORA_ADAPTER_ROUTE));
        assert_eq!(
            RUNTIME_LORA_API_ROUTES,
            &[LOAD_LORA_ADAPTER_ROUTE, UNLOAD_LORA_ADAPTER_ROUTE]
        );
    }
}
