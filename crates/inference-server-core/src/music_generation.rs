//! The music generation routes: HTTP framing over the engine's music generation.

use axum::{
    http::{HeaderName, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use inference_api::api_error::ApiError;

use crate::handler_core::{ApiJson, ApiJsonRejection};
use crate::{
    audio_analysis::event_stream, handler_core::openai_error_response,
    openai::MusicGenerationRequest, types::OwnedEngine,
};

const FINISH_REASON_HEADER: HeaderName = HeaderName::from_static("x-finish-reason");

/// Music generation endpoint handler. A client that disconnects stops its song.
#[cfg_attr(test, utoipa::path(
    post,
    tag = "inference.rs",
    path = "/v1/audio/music",
    request_body = MusicGenerationRequest,
    responses((status = 200, description = "The song in `response_format`, with `stop` or `length` in `X-Finish-Reason`; with `details`, the JSON carrying it, its length and its score", body = crate::openai::MusicWithDetails))
))]
pub async fn music_generation(
    OwnedEngine(engine): OwnedEngine,
    payload: Result<ApiJson<MusicGenerationRequest>, ApiJsonRejection>,
) -> Response {
    let request = match payload {
        Ok(ApiJson(request)) => request,
        Err(ApiJsonRejection(error)) => return openai_error_response(error),
    };
    match engine.music_generation(request).await {
        Ok(song) => {
            let content_type =
                HeaderValue::from_str(&song.content_type).expect("audio content types are ASCII");
            let finish_reason = HeaderValue::from_static(song.finish_reason.as_str());
            let headers = [
                (header::CONTENT_TYPE, content_type),
                (FINISH_REASON_HEADER, finish_reason),
            ];
            (StatusCode::OK, headers, song.bytes).into_response()
        }
        Err(error) => openai_error_response(error),
    }
}

/// Music generation as server-sent events: `progress` as the song is written (`stage` `writing` and `seconds_written`; a
/// song ends itself, so there is no total) and rendered (`stage` `rendering`, `done` and `total` steps, not equally long),
/// and last `done` (the song as JSON, whatever the request's `details`) or `error`. A field the model refuses is an
/// `error` event. Closing the connection stops the song before its next token or step.
#[cfg_attr(test, utoipa::path(
    post,
    tag = "inference.rs",
    path = "/v1/audio/music/stream",
    request_body = MusicGenerationRequest,
    responses((
        status = 200,
        description = "`progress` and last `done` (a `MusicWithDetails`) or `error` events",
        content_type = "text/event-stream"
    ))
))]
pub async fn music_generation_stream(
    OwnedEngine(engine): OwnedEngine,
    payload: Result<ApiJson<MusicGenerationRequest>, ApiJsonRejection>,
) -> Response {
    let request = match payload {
        Ok(ApiJson(request)) => request,
        Err(ApiJsonRejection(error)) => return openai_error_response(error),
    };
    let Ok(body) = serde_json::to_vec(&request) else {
        return openai_error_response(ApiError::internal());
    };
    match engine.music_generation_stream_json(&body).await {
        Ok(stream) => event_stream(stream),
        Err(error) => openai_error_response(error),
    }
}
