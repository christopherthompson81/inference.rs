//! Embedding requests built in Rust.

use inference_api::openai::{EmbeddingInput, EmbeddingItem, EmbeddingRequest, MessageContent};
use serde_json::json;

use crate::error::{Error, Result};

/// An embedding request with no input and every option at the engine's default.
pub(crate) fn empty_embedding_request() -> EmbeddingRequest {
    serde_json::from_value(json!({"input": ""})).expect("an embedding request needs only its input")
}

/// A part of an item that mixes texts with media, which the engine loads from its URL.
pub enum EmbeddingUrlPart {
    Text(String),
    Image(String),
    Audio(String),
}

/// The items to embed, each on its own: texts and items of parts, or token lists.
#[derive(Default)]
pub struct EmbeddingRequestBuilder {
    items: Vec<EmbeddingItem>,
    tokens: Vec<Vec<u32>>,
    model: Option<String>,
    dimensions: Option<usize>,
    truncate_sequence: Option<bool>,
    task: Option<String>,
}

impl EmbeddingRequestBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.items.push(EmbeddingItem::Text(prompt.into()));
        self
    }

    pub fn add_prompts<I, S>(mut self, prompts: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let prompts = prompts.into_iter().map(Into::into);
        self.items.extend(prompts.map(EmbeddingItem::Text));
        self
    }

    /// One item of `parts`, for a model that reads their media; [`inference_api::Engine::embed_parts`] takes decoded media.
    pub fn add_parts(mut self, parts: impl IntoIterator<Item = EmbeddingUrlPart>) -> Self {
        let parts = parts.into_iter().map(|part| match part {
            EmbeddingUrlPart::Text(text) => MessageContent::text_part(text),
            EmbeddingUrlPart::Image(url) => MessageContent::image_url_part(url),
            EmbeddingUrlPart::Audio(url) => MessageContent::audio_url_part(url),
        });
        self.items.push(EmbeddingItem::Parts(parts.collect()));
        self
    }

    pub fn add_tokens(mut self, tokens: impl Into<Vec<u32>>) -> Self {
        self.tokens.push(tokens.into());
        self
    }

    pub fn add_tokens_batch<I>(mut self, batches: I) -> Self
    where
        I: IntoIterator<Item = Vec<u32>>,
    {
        self.tokens.extend(batches);
        self
    }

    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Keeps the first `dimensions` values of each embedding, scaled to length 1; refused by a model not trained for it.
    pub fn with_dimensions(mut self, dimensions: usize) -> Self {
        self.dimensions = Some(dimensions);
        self
    }

    pub fn with_truncate_sequence(mut self, truncate: bool) -> Self {
        self.truncate_sequence = Some(truncate);
        self
    }

    /// Embeds with one of the model's task adapters (Jina v3's `retrieval.query`, ...), its instruction prepended.
    pub fn with_task(mut self, task: impl Into<String>) -> Self {
        self.task = Some(task.into());
        self
    }

    pub fn build(self) -> Result<EmbeddingRequest> {
        let input = match (self.items.is_empty(), self.tokens.is_empty()) {
            (false, true) => EmbeddingInput::Items(self.items),
            (true, false) => EmbeddingInput::TokensBatch(self.tokens),
            (true, true) => return Err(Error::Request(NOTHING_TO_EMBED.to_string())),
            (false, false) => return Err(Error::Request(MIXED_INPUTS.to_string())),
        };
        let mut request = empty_embedding_request();
        request.input = input;
        if let Some(model) = self.model {
            request.model = model;
        }
        request.dimensions = self.dimensions;
        request.truncate_sequence = self.truncate_sequence;
        request.task = self.task;
        Ok(request)
    }
}

const NOTHING_TO_EMBED: &str = "an embedding request needs a prompt or tokens";
const MIXED_INPUTS: &str = "an embedding request takes prompts and parts, or token lists, not both";
