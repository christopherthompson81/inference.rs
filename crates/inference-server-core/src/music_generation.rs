//! The music generation route: HTTP framing over the engine's music generation.

use axum::{
    http::{HeaderName, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};

use crate::handler_core::{ApiJson, ApiJsonRejection};
use crate::{
    handler_core::openai_error_response, openai::MusicGenerationRequest, types::OwnedEngine,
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
