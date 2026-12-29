//! The inference.rs engine surface, free of HTTP: the HTTP server is built on it and the C ABI exposes it.

pub mod agentic;
pub mod api_error;
pub mod asr_gguf;
pub mod audio_buffers;
pub mod audio_files;
pub mod blocking;
mod content_parts;
pub mod control_vector_derive;
pub mod devices;
pub mod dispatch;
pub mod engine;
pub mod engine_chat;
pub mod engine_completion;
mod engine_decision;
mod engine_decision_labels;
pub mod engine_embeddings;
pub mod engine_logits;
mod engine_rerank;
#[cfg(test)]
mod engine_tests;
pub mod files;
pub mod generation;
pub mod gguf_requantize;
pub mod hidream_gguf;
pub(crate) mod inference_for_server_builder;
#[doc(hidden)]
pub mod input_files;
pub mod logits_processors;
pub mod lora_adapters;
#[doc(hidden)]
pub mod lora_routing;
#[doc(hidden)]
pub mod measure;
pub mod media_source;
pub mod model_inventory;
pub mod model_manager;
pub mod models;
mod overlap_pass;
pub use inference_protocol::openai;
pub mod operations;
pub mod quant_recipe;
pub mod registry;
pub mod request_body;
pub use inference_protocol::responses_types;
#[doc(hidden)]
pub mod sampling;
pub mod sdk;
// for the crates above the engine that fetch checkpoints from the Hub or sample video frames as it does
pub use inference_core::{TokenSource, VideoFrameSampling, build_api_with_cache, remote_fetch};
pub mod skill_store;
pub mod speech_streams;
pub mod system;
pub mod transcription_session;
pub mod types;
pub mod uqff;
pub mod util;
pub mod video;

pub use engine::{Engine, EngineLoadError, EngineSpec};
/// What a GGUF writer (`asr_gguf`, `hidream_gguf`) reports.
pub use inference_core::GgufWriteSummary;
pub use inference_core::{
    INFERENCE_RS_GIT_REVISION, INFERENCE_RS_VERSION, LogVerbosity, initialize_inference_logging,
    initialize_logging,
};
pub use inference_core::{REQUEST_QUEUE_DURATION_METRIC, sandbox_key};
pub use inference_protocol::response;
