//! Audio buffers over HTTP: a clip pushed while it is recorded, which a chat request then names in an `audio_url` part.

use axum::{
    body::Bytes,
    extract::{Path, rejection::BytesRejection},
    response::Response,
};
#[cfg(test)]
use inference_api::audio_buffers::{AudioBufferDeleted, AudioBufferObject};
use inference_api::openai::AudioBufferRequest;

use crate::{
    handler_core::{
        ApiError, ApiErrorHttp, ApiJson, ApiJsonRejection, json_response, openai_error_response,
    },
    types::OwnedEngine,
};

#[cfg_attr(test, utoipa::path(
    post,
    tag = "inference.rs",
    path = "/v1/audio/buffers",
    request_body = AudioBufferRequest,
    responses(
        (status = 200, description = "The opened buffer, with the `url` a chat request names it by", body = AudioBufferObject),
        (status = 400, description = "Invalid request, or a model that needs the whole clip"),
        (status = 429, description = "Too many buffers open"),
    )
))]
pub async fn open_audio_buffer(
    OwnedEngine(engine): OwnedEngine,
    payload: Result<ApiJson<AudioBufferRequest>, ApiJsonRejection>,
) -> Response {
    match payload {
        Ok(ApiJson(request)) => json_response(engine.open_audio_buffer(request).await),
        Err(rejection) => openai_error_response(rejection.0),
    }
}

/// The body is little-endian 16-bit mono PCM at the buffer's `sample_rate`; the response comes once it is encoded.
#[cfg_attr(test, utoipa::path(
    post,
    tag = "inference.rs",
    path = "/v1/audio/buffers/{id}/append",
    params(("id" = String, Path, description = "Audio buffer ID")),
    request_body(content = String, content_type = "application/octet-stream"),
    responses(
        (status = 200, description = "The buffer", body = AudioBufferObject),
        (status = 404, description = "Buffer not found or expired"),
        (status = 409, description = "A request has used the buffer, which ended it"),
        (status = 413, description = "The buffer is full, or the body too large"),
    )
))]
pub async fn append_audio_buffer(
    OwnedEngine(engine): OwnedEngine,
    Path(id): Path<String>,
    audio: Result<Bytes, BytesRejection>,
) -> Response {
    match audio {
        Ok(audio) => json_response(engine.push_audio_buffer_pcm16(&id, &audio).await),
        Err(error) => {
            openai_error_response(ApiError::from_status(error.status(), error.body_text()))
        }
    }
}

#[cfg_attr(test, utoipa::path(
    get,
    tag = "inference.rs",
    path = "/v1/audio/buffers/{id}",
    params(("id" = String, Path, description = "Audio buffer ID")),
    responses(
        (status = 200, description = "The buffer", body = AudioBufferObject),
        (status = 404, description = "Buffer not found or expired"),
    )
))]
pub async fn get_audio_buffer(
    OwnedEngine(engine): OwnedEngine,
    Path(id): Path<String>,
) -> Response {
    json_response(engine.audio_buffer(&id).await)
}

#[cfg_attr(test, utoipa::path(
    delete,
    tag = "inference.rs",
    path = "/v1/audio/buffers/{id}",
    params(("id" = String, Path, description = "Audio buffer ID")),
    responses(
        (status = 200, description = "Buffer deleted", body = AudioBufferDeleted),
        (status = 404, description = "Buffer not found or expired"),
    )
))]
pub async fn delete_audio_buffer(
    OwnedEngine(engine): OwnedEngine,
    Path(id): Path<String>,
) -> Response {
    json_response(engine.delete_audio_buffer(&id).await)
}
