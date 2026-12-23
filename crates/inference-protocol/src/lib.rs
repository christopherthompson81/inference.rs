//! The wire protocol shared by the engine, the HTTP server and the C ABI: request options, response bodies, tool
//! calls and their parsers, reasoning parsers, chat templates, image encoding and files. It builds without candle,
//! so it compiles early.

pub mod chat_template;
pub mod files;
pub mod images;
#[cfg(feature = "openai")]
pub mod openai;
mod python_format;
pub mod reasoning_parsers;
pub mod request;
pub mod response;
#[cfg(feature = "openai")]
pub mod responses_types;
mod template_source;
pub mod text_origin;
pub mod tools;

pub use inference_mcp::{AgentPermission, CodeExecutionPermission, Function, Tool, ToolType};
