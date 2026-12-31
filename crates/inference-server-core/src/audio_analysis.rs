//! The audio analysis routes: multipart uploads over the engine's speech recognition and voice activity detection.

use std::convert::Infallible;

use axum::{
    extract::{Multipart, multipart::MultipartRejection},
    http::{HeaderValue, StatusCode, header},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
};
use futures::StreamExt;
use inference_api::{api_error::ApiError, speech_streams::SpeechStream};

use crate::{
    form::{Field, invalid, multipart_payload, read_form},
    handler_core::openai_error_response,
    openai::{
        DiarizationRequest, LanguageIdRequest, TranscriptionRequest, TranscriptionResponseFormat,
        TranscriptionTask, VoiceActivityRequest,
    },
    types::OwnedEngine,
};

const FILE_FIELD: &str = "file";
const INVALID_CODE: &str = "invalid_audio_request";
// the code the engine gives audio it can't decode
const DECODE_CODE: &str = "invalid_audio";

/// The multipart form `/v1/audio/transcriptions` takes.
#[cfg(test)]
#[derive(utoipa::ToSchema)]
#[allow(dead_code)]
pub struct TranscriptionForm {
    /// The audio to transcribe: WAV, MP3, FLAC, Ogg, Matroska/WebM, MP4/M4A (AAC), Opus, and AC-3 or E-AC-3 in Matroska.
    #[schema(value_type = String, format = Binary)]
    file: Vec<u8>,
    #[schema(inline)]
    request: TranscriptionRequest,
}

const TRANSCRIPTION_FIELDS: &[(&str, Field)] = &[
    ("temperature", Field::Number),
    ("timestamp_granularities", Field::List),
    ("beam_size", Field::Integer),
    ("patience", Field::Number),
    ("condition_on_previous_text", Field::Flag),
    ("overlap_pass", Field::Flag),
];
const VOICE_ACTIVITY_FIELDS: &[(&str, Field)] = &[
    ("threshold", Field::Number),
    ("neg_threshold", Field::Number),
    ("min_speech_duration_ms", Field::Number),
    ("max_speech_duration_s", Field::Number),
    ("min_silence_duration_ms", Field::Number),
    ("speech_pad_ms", Field::Number),
    ("return_probabilities", Field::Flag),
];
const LANGUAGE_ID_FIELDS: &[(&str, Field)] =
    &[("top_k", Field::Integer), ("return_embedding", Field::Flag)];
const DIARIZATION_FIELDS: &[(&str, Field)] = &[
    ("threshold", Field::Number),
    ("return_probabilities", Field::Flag),
];

// OpenAI's audio forms carry one upload
async fn read_audio_form<T: serde::de::DeserializeOwned>(
    multipart: Multipart,
    kinds: &[(&str, Field)],
) -> Result<(T, Vec<u8>), ApiError> {
    let (request, mut uploads) = read_form(multipart, kinds, &[FILE_FIELD], INVALID_CODE).await?;
    match uploads.len() {
        0 => Err(invalid("The form has no `file`.", FILE_FIELD, INVALID_CODE)),
        1 => {
            let bytes = uploads.remove(0).bytes;
            let decoded = tokio::task::spawn_blocking(move || crate::audio_codecs::as_wav(bytes))
                .await
                .map_err(|e| invalid(e.to_string(), FILE_FIELD, INVALID_CODE))?;
            let bytes = decoded.map_err(|e| {
                invalid(
                    format!("The audio could not be decoded: {e}"),
                    FILE_FIELD,
                    DECODE_CODE,
                )
            })?;
            Ok((request, bytes))
        }
        _ => Err(invalid(
            "The form has more than one `file`.",
            FILE_FIELD,
            INVALID_CODE,
        )),
    }
}

/// The multipart form `/v1/audio/translations` takes: a transcription's, whose `task` it sets to `translate`.
#[cfg(test)]
#[derive(utoipa::ToSchema)]
#[allow(dead_code)]
pub struct TranslationForm {
    /// The audio to translate into English, in any format `/v1/audio/transcriptions` takes.
    #[schema(value_type = String, format = Binary)]
    file: Vec<u8>,
    #[schema(inline)]
    request: TranscriptionRequest,
}

/// Transcription endpoint handler.
#[cfg_attr(test, utoipa::path(
    post,
    tag = "inference.rs",
    path = "/v1/audio/transcriptions",
    request_body(content = inline(TranscriptionForm), content_type = "multipart/form-data"),
    responses((
        status = 200,
        description = "The transcript, in the requested format",
        body = crate::openai::TranscriptionResponse
    ))
))]
pub async fn transcription(
    OwnedEngine(engine): OwnedEngine,
    payload: Result<Multipart, MultipartRejection>,
) -> Response {
    let multipart = match multipart_payload(payload, INVALID_CODE) {
        Ok(multipart) => multipart,
        Err(error) => return openai_error_response(error),
    };
    let (request, audio) =
        match read_audio_form::<TranscriptionRequest>(multipart, TRANSCRIPTION_FIELDS).await {
            Ok(form) => form,
            Err(error) => return openai_error_response(error),
        };
    audio_response(engine.transcription(request, &audio).await)
}

/// Transcription as server-sent events, for long recordings: `started` (the recording's `duration` and the `windows`
/// planned), then a `window` (its `text` and `words`) and a `progress` (`done`, `total`, `seconds_done`) as each window
/// finishes, and last `done` (the `verbose_json` transcript, with the diarizer's `speaker_turns` when one is named),
/// `canceled` or `error`. Closing the connection stops it before its next window.
#[cfg_attr(test, utoipa::path(
    post,
    tag = "inference.rs",
    path = "/v1/audio/transcriptions/stream",
    request_body(content = inline(TranscriptionForm), content_type = "multipart/form-data"),
    responses((
        status = 200,
        description = "`started`, `window`, `progress` and last `done`, `canceled` or `error` events",
        content_type = "text/event-stream"
    ))
))]
pub async fn transcription_stream(
    OwnedEngine(engine): OwnedEngine,
    payload: Result<Multipart, MultipartRejection>,
) -> Response {
    let multipart = match multipart_payload(payload, INVALID_CODE) {
        Ok(multipart) => multipart,
        Err(error) => return openai_error_response(error),
    };
    let (mut request, audio) =
        match read_audio_form::<TranscriptionRequest>(multipart, TRANSCRIPTION_FIELDS).await {
            Ok(form) => form,
            Err(error) => return openai_error_response(error),
        };
    // `done` carries the transcript as JSON; the form's fields never name a server-side `path`
    request.response_format = TranscriptionResponseFormat::VerboseJson;
    let Ok(body) = serde_json::to_vec(&request) else {
        return openai_error_response(ApiError::internal());
    };
    match engine.transcription_stream_json(&body, Some(audio)).await {
        Ok(stream) => event_stream(stream),
        Err(error) => openai_error_response(error),
    }
}

/// An engine stream as server-sent events, with keep-alives while it is silent.
pub(crate) fn event_stream(stream: SpeechStream) -> Response {
    let events = stream.events;
    Sse::new(events.map(|raw| Ok::<_, Infallible>(stream_event(&raw))))
        .keep_alive(KeepAlive::default())
        .into_response()
}

// an engine stream's `{"event": name, "data": ...}` as the SSE event `name` carrying `data`
fn stream_event(raw: &str) -> Event {
    let value: serde_json::Value = serde_json::from_str(raw).unwrap_or_default();
    Event::default()
        .event(value["event"].as_str().unwrap_or("message"))
        .data(value["data"].to_string())
}

/// Translation endpoint handler: the speech in English, from a model that translates (Whisper, Hibiki), and spoken in an audio
/// format by one that speaks (Hibiki).
#[cfg_attr(test, utoipa::path(
    post,
    tag = "inference.rs",
    path = "/v1/audio/translations",
    request_body(content = inline(TranslationForm), content_type = "multipart/form-data"),
    responses((
        status = 200,
        description = "The English translation, in the requested format",
        body = crate::openai::TranscriptionResponse
    ))
))]
pub async fn translation(
    OwnedEngine(engine): OwnedEngine,
    payload: Result<Multipart, MultipartRejection>,
) -> Response {
    let multipart = match multipart_payload(payload, INVALID_CODE) {
        Ok(multipart) => multipart,
        Err(error) => return openai_error_response(error),
    };
    let (mut request, audio) =
        match read_audio_form::<TranscriptionRequest>(multipart, TRANSCRIPTION_FIELDS).await {
            Ok(form) => form,
            Err(error) => return openai_error_response(error),
        };
    request.task = TranscriptionTask::Translate;
    audio_response(engine.transcription(request, &audio).await)
}

fn audio_response(
    output: Result<inference_api::openai::TranscriptionOutput, ApiError>,
) -> Response {
    match output {
        Ok(output) => {
            let content_type = output.content_type.clone();
            (
                StatusCode::OK,
                [(header::CONTENT_TYPE, content_type)],
                output.into_bytes(),
            )
                .into_response()
        }
        Err(error) => openai_error_response(error),
    }
}

/// The multipart form `/v1/audio/vad` takes.
#[cfg(test)]
#[derive(utoipa::ToSchema)]
#[allow(dead_code)]
pub struct VoiceActivityForm {
    /// The audio to analyse: WAV, MP3, FLAC, OGG and the other formats symphonia decodes.
    #[schema(value_type = String, format = Binary)]
    file: Vec<u8>,
    #[schema(inline)]
    request: VoiceActivityRequest,
}

/// Voice activity endpoint handler: the speech segments (and optionally the per-chunk probabilities) of an upload.
#[cfg_attr(test, utoipa::path(
    post,
    tag = "inference.rs",
    path = "/v1/audio/vad",
    request_body(content = inline(VoiceActivityForm), content_type = "multipart/form-data"),
    responses((status = 200, description = "Speech segments", body = crate::openai::VoiceActivityResponse))
))]
pub async fn voice_activity(
    OwnedEngine(engine): OwnedEngine,
    payload: Result<Multipart, MultipartRejection>,
) -> Response {
    let multipart = match multipart_payload(payload, INVALID_CODE) {
        Ok(multipart) => multipart,
        Err(error) => return openai_error_response(error),
    };
    let (request, audio) =
        match read_audio_form::<VoiceActivityRequest>(multipart, VOICE_ACTIVITY_FIELDS).await {
            Ok(form) => form,
            Err(error) => return openai_error_response(error),
        };
    match engine.voice_activity(request, &audio).await {
        Ok(activity) => (StatusCode::OK, axum::Json(activity)).into_response(),
        Err(error) => openai_error_response(error),
    }
}

/// The multipart form `/v1/audio/language` takes.
#[cfg(test)]
#[derive(utoipa::ToSchema)]
#[allow(dead_code)]
pub struct LanguageIdForm {
    /// The audio to identify: WAV, MP3, FLAC, OGG and the other formats symphonia decodes.
    #[schema(value_type = String, format = Binary)]
    file: Vec<u8>,
    #[schema(inline)]
    request: LanguageIdRequest,
}

/// Language identification endpoint handler: the likeliest spoken languages of an upload.
#[cfg_attr(test, utoipa::path(
    post,
    tag = "inference.rs",
    path = "/v1/audio/language",
    request_body(content = inline(LanguageIdForm), content_type = "multipart/form-data"),
    responses((status = 200, description = "Likeliest languages", body = crate::openai::LanguageIdResponse))
))]
pub async fn language_id(
    OwnedEngine(engine): OwnedEngine,
    payload: Result<Multipart, MultipartRejection>,
) -> Response {
    let multipart = match multipart_payload(payload, INVALID_CODE) {
        Ok(multipart) => multipart,
        Err(error) => return openai_error_response(error),
    };
    let (request, audio) =
        match read_audio_form::<LanguageIdRequest>(multipart, LANGUAGE_ID_FIELDS).await {
            Ok(form) => form,
            Err(error) => return openai_error_response(error),
        };
    match engine.language_id(request, &audio).await {
        Ok(identified) => (StatusCode::OK, axum::Json(identified)).into_response(),
        Err(error) => openai_error_response(error),
    }
}

/// The multipart form `/v1/audio/diarization` takes.
#[cfg(test)]
#[derive(utoipa::ToSchema)]
#[allow(dead_code)]
pub struct DiarizationForm {
    /// The audio to diarize: WAV, MP3, FLAC, OGG and the other formats symphonia decodes.
    #[schema(value_type = String, format = Binary)]
    file: Vec<u8>,
    #[schema(inline)]
    request: DiarizationRequest,
}

/// Diarization endpoint handler: who speaks when, as JSON segments or RTTM.
#[cfg_attr(test, utoipa::path(
    post,
    tag = "inference.rs",
    path = "/v1/audio/diarization",
    request_body(content = inline(DiarizationForm), content_type = "multipart/form-data"),
    responses((status = 200, description = "Speaker segments", body = crate::openai::DiarizationResponse))
))]
pub async fn diarization(
    OwnedEngine(engine): OwnedEngine,
    payload: Result<Multipart, MultipartRejection>,
) -> Response {
    let multipart = match multipart_payload(payload, INVALID_CODE) {
        Ok(multipart) => multipart,
        Err(error) => return openai_error_response(error),
    };
    let (request, audio) =
        match read_audio_form::<DiarizationRequest>(multipart, DIARIZATION_FIELDS).await {
            Ok(form) => form,
            Err(error) => return openai_error_response(error),
        };
    match engine.diarization(request, &audio).await {
        Ok(output) => (
            StatusCode::OK,
            [(
                header::CONTENT_TYPE,
                HeaderValue::from_static(output.content_type),
            )],
            output.body,
        )
            .into_response(),
        Err(error) => openai_error_response(error),
    }
}
