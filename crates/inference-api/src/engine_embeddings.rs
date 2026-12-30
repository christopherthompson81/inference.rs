//! OpenAI embeddings as an engine operation.

use std::collections::HashMap;

use anyhow::{Context, Error as AnyhowError, Result, anyhow};
use base64::{Engine, prelude::BASE64_STANDARD};
use futures::future::{BoxFuture, join_all};
use inference_core::{
    EmbeddingDimensions, EmbeddingPart, InferenceRs, NormalRequest, Request, RequestMessage,
    Response, SamplingParams,
};
use tokio::sync::mpsc::Receiver;

use crate::{
    api_error::{ApiError, ApiErrorKind, ModelErrorMessage},
    content_parts::ContentPart,
    dispatch::{
        base_process_non_streaming_response, create_response_channel, response_model_id,
        send_request_with_model,
    },
    media_source::MediaAttachments,
    openai::{
        EmbeddingData, EmbeddingEncodingFormat, EmbeddingInput, EmbeddingItem, EmbeddingRequest,
        EmbeddingResponse, EmbeddingUsage, EmbeddingVector, MessageInnerContent,
    },
    types::SharedInferenceRsState,
    util::{parse_audio_url, parse_image_url, validate_model_name},
};

pub(crate) struct EmbeddingWithUsage {
    pub(crate) embedding: Vec<f32>,
    pub(crate) prompt_tokens: usize,
    pub(crate) total_tokens: usize,
}

/// Why an embeddings request failed: the caller's request, or the engine. Kept as `anyhow` so the cause survives.
pub enum EmbeddingError {
    Validation(AnyhowError),
    Internal(AnyhowError),
}

/// Embeds every input of an OpenAI embeddings request.
pub(crate) fn embed(
    state: SharedInferenceRsState,
    oairequest: EmbeddingRequest,
    media: MediaAttachments,
) -> BoxFuture<'static, Result<EmbeddingResponse, EmbeddingError>> {
    Box::pin(embed_inner(state, oairequest, media))
}

async fn embed_inner(
    state: SharedInferenceRsState,
    oairequest: EmbeddingRequest,
    media: MediaAttachments,
) -> Result<EmbeddingResponse, EmbeddingError> {
    let repr =
        serde_json::to_string(&oairequest).expect("Serialization of embedding request failed.");
    InferenceRs::maybe_log_request(state.clone(), repr);

    if let Err(e) = validate_model_name(&oairequest.model, state.clone()) {
        return validation_error(e);
    }

    let model_override = if oairequest.model == "default" {
        None
    } else {
        Some(oairequest.model.clone())
    };

    let cut = match oairequest.dimensions {
        Some(length) => Some((
            length,
            taken_dimensions(&state, model_override.as_deref(), length).await?,
        )),
        None => None,
    };

    let truncate = oairequest.truncate_sequence.unwrap_or(false);
    let messages = match messages(oairequest.input, oairequest.task, &media).await {
        Ok(messages) => messages,
        Err(e) => return validation_error(invalid_input(format!("{e:#}"))),
    };

    if messages.is_empty() {
        return validation_error(invalid_input("input must contain at least one entry."));
    }

    let encoding = oairequest.encoding_format.unwrap_or_default();
    let return_base64 = matches!(encoding, EmbeddingEncodingFormat::Base64);

    let mut data = Vec::with_capacity(messages.len());
    let mut total_prompt_tokens: usize = 0;
    let mut total_tokens: usize = 0;

    let model = model_override.as_deref();
    let futures = messages
        .into_iter()
        .map(|message| fetch(state.clone(), message, model, truncate));
    for (index, result) in join_all(futures).await.into_iter().enumerate() {
        let shortened = result.and_then(|mut item| {
            if let Some((length, dimensions)) = &cut {
                item.embedding = dimensions.shorten(item.embedding, *length)?;
            }
            Ok(item)
        });
        let item = match shortened {
            Ok(item) => item,
            Err(e) => {
                InferenceRs::maybe_log_error(state.clone(), e.as_ref());
                return internal_error(e);
            }
        };
        data.push(EmbeddingData {
            object: "embedding",
            embedding: if return_base64 {
                EmbeddingVector::Base64(encode_embedding_base64(&item.embedding))
            } else {
                EmbeddingVector::Float(item.embedding)
            },
            index,
        });
        total_prompt_tokens = total_prompt_tokens.saturating_add(item.prompt_tokens);
        total_tokens = total_tokens.saturating_add(item.total_tokens);
    }

    let usage = EmbeddingUsage {
        prompt_tokens: saturating_to_u32(total_prompt_tokens),
        total_tokens: saturating_to_u32(total_tokens),
    };

    let response = EmbeddingResponse {
        object: "list",
        data,
        model: response_model_id(&state, oairequest.model.clone(), &oairequest.model)
            .unwrap_or(oairequest.model),
        usage,
    };

    InferenceRs::maybe_log_response(state.clone(), &response);

    Ok(response)
}

/// The lengths the model's vectors come in, once `length` is one of them.
async fn taken_dimensions(
    state: &SharedInferenceRsState,
    model: Option<&str>,
    length: usize,
) -> Result<EmbeddingDimensions, EmbeddingError> {
    let resident = state.make_resident(model).await;
    resident.map_err(|e| EmbeddingError::Internal(e.into()))?;
    let config = state.config(model);
    let config = config.map_err(|e| EmbeddingError::Internal(anyhow!(e)))?;
    let capabilities = config.embedding_capabilities.as_deref();
    let message = match capabilities.and_then(|does| does.dimensions.as_ref()) {
        Some(dimensions) if dimensions.takes(length) => return Ok(dimensions.clone()),
        Some(dimensions) if dimensions.lengths().is_some() => {
            format!("This model's vectors come in {dimensions} dimensions, not {length}.")
        }
        Some(dimensions) => format!(
            "This model is not known to be trained for shorter vectors, so it takes no `dimensions`: \
             its vectors have {dimensions}."
        ),
        None => "This model gives no embeddings to shorten.".to_string(),
    };
    Err(EmbeddingError::Validation(AnyhowError::new(ApiError::new(
        ApiErrorKind::InvalidRequest,
        message,
        Some("invalid_dimensions"),
        Some("dimensions"),
    ))))
}

fn invalid_input(message: impl Into<String>) -> ApiError {
    ApiError::new(
        ApiErrorKind::InvalidRequest,
        message,
        Some("invalid_input"),
        Some("input"),
    )
}

/// Each item's request, its media loaded one at a time as a chat request's are.
async fn messages(
    input: EmbeddingInput,
    task: Option<String>,
    media: &MediaAttachments,
) -> Result<Vec<RequestMessage>> {
    let text = |prompt| RequestMessage::Embedding {
        prompt,
        task: task.clone(),
    };
    let tokens = |prompt| RequestMessage::EmbeddingTokens {
        prompt,
        task: task.clone(),
    };
    let items = match input {
        EmbeddingInput::Single(prompt) => return Ok(vec![text(prompt)]),
        EmbeddingInput::Multiple(prompts) => return Ok(prompts.into_iter().map(text).collect()),
        EmbeddingInput::Tokens(prompt) => return Ok(vec![tokens(prompt)]),
        EmbeddingInput::TokensBatch(batch) => return Ok(batch.into_iter().map(tokens).collect()),
        EmbeddingInput::Items(items) => items,
    };
    let mut messages = Vec::with_capacity(items.len());
    for (index, item) in items.into_iter().enumerate() {
        messages.push(match item {
            EmbeddingItem::Text(prompt) => text(prompt),
            EmbeddingItem::Parts(parts) => {
                let parts = load_parts(&parts, media).await;
                let parts = parts.with_context(|| format!("input item {index}"))?;
                parts_message(parts, task.clone())
            }
        });
    }
    Ok(messages)
}

async fn load_parts(
    parts: &[HashMap<String, MessageInnerContent>],
    media: &MediaAttachments,
) -> Result<Vec<EmbeddingPart>> {
    anyhow::ensure!(!parts.is_empty(), "the item has no parts");
    let mut loaded = Vec::with_capacity(parts.len());
    for part in parts {
        loaded.push(match ContentPart::parse(part)? {
            ContentPart::Text(text) => EmbeddingPart::Text(text),
            ContentPart::Image(url) => {
                let image = parse_image_url(&url, media).await;
                EmbeddingPart::Image(image.context("Failed to parse image resource")?)
            }
            ContentPart::Audio(url) => {
                let audio = parse_audio_url(&url, media).await;
                EmbeddingPart::Audio(audio.context("Failed to parse audio resource")?)
            }
            ContentPart::Video(_) | ContentPart::File(_) => {
                anyhow::bail!("embeddings take text, image and audio parts only")
            }
        });
    }
    Ok(loaded)
}

/// An item's request: texts alone are one prompt, which every embedding model reads.
pub(crate) fn parts_message(parts: Vec<EmbeddingPart>, task: Option<String>) -> RequestMessage {
    let texts = parts.iter().map(|part| match part {
        EmbeddingPart::Text(text) => Some(text.as_str()),
        _ => None,
    });
    match texts.collect::<Option<String>>() {
        Some(prompt) => RequestMessage::Embedding { prompt, task },
        None => RequestMessage::EmbeddingParts { parts, task },
    }
}

/// One input's embedding (or a classifier's logits) and its token counts.
pub(crate) async fn fetch(
    state: SharedInferenceRsState,
    message: RequestMessage,
    model_id: Option<&str>,
    truncate_sequence: bool,
) -> Result<EmbeddingWithUsage> {
    let (tx, mut rx) = create_response_channel(Some(1));

    let request = Request::Normal(Box::new(NormalRequest {
        model_id: model_id.map(|m| m.to_string()),
        truncate_sequence,
        ..NormalRequest::new_simple(
            message,
            SamplingParams::deterministic(),
            tx,
            state.next_request_id(),
            None,
            None,
        )
    }));

    send_request_with_model(&state, request, model_id)
        .await
        .context("Failed to dispatch embedding request")?;

    process_embedding_response(&mut rx, state.clone()).await
}

async fn process_embedding_response(
    rx: &mut Receiver<Response>,
    state: SharedInferenceRsState,
) -> Result<EmbeddingWithUsage> {
    base_process_non_streaming_response(
        rx,
        state.clone(),
        |_, response| match response {
            Response::Embeddings {
                embeddings,
                prompt_tokens,
                total_tokens,
            } => Ok(EmbeddingWithUsage {
                embedding: embeddings,
                prompt_tokens,
                total_tokens,
            }),
            Response::ValidationError(e) => Err(AnyhowError::new(ApiError::from_error(
                e.as_ref(),
                ApiErrorKind::InvalidRequest,
            ))),
            Response::InternalError(e) => {
                InferenceRs::maybe_log_error(state.clone(), e.as_ref());
                Err(anyhow!(e))
            }
            Response::ModelError(msg, _) => {
                let error = ApiError::model_failure(&msg);
                InferenceRs::maybe_log_error(state.clone(), &ModelErrorMessage(msg));
                Err(AnyhowError::new(error))
            }
            Response::Done(_)
            | Response::Chunk(_)
            | Response::CompletionDone(_)
            | Response::CompletionChunk(_)
            | Response::CompletionModelError(_, _)
            | Response::ImageGeneration(_)
            | Response::Speech { .. }
            | Response::Music(_)
            | Response::Transcription(_)
            | Response::VoiceActivity(_)
            | Response::LanguageId(_)
            | Response::Diarization(_)
            | Response::TranscriptionStream(_)
            | Response::Raw { .. }
            | Response::AgenticToolCallProgress { .. }
            | Response::BlockDenoisingProgress(_)
            | Response::AgenticToolApprovalRequired { .. }
            | Response::File(_) => Err(anyhow!(
                "Received unexpected response type from embedding request."
            )),
        },
        |_, err| Err(anyhow!(err)),
    )
    .await
}

fn validation_error<E>(err: E) -> Result<EmbeddingResponse, EmbeddingError>
where
    E: Into<AnyhowError>,
{
    Err(EmbeddingError::Validation(err.into()))
}

fn internal_error<E>(err: E) -> Result<EmbeddingResponse, EmbeddingError>
where
    E: Into<AnyhowError>,
{
    Err(EmbeddingError::Internal(err.into()))
}

fn encode_embedding_base64(embedding: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(std::mem::size_of_val(embedding));
    for value in embedding {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    BASE64_STANDARD.encode(bytes)
}

pub(crate) fn saturating_to_u32(value: usize) -> u32 {
    if value > u32::MAX as usize {
        u32::MAX
    } else {
        value as u32
    }
}
