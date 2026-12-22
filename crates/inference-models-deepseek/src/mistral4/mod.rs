//! Mistral 4 (`Mistral4ForCausalLM`): DeepSeek-V2 MLA MoE text model with YaRN and Llama 4 query scaling.

pub mod config;
pub mod vl;

pub use config::Mistral4Config;
pub use vl::{MistralSmall4Config, MistralSmall4Model};

pub type Mistral4 = crate::deepseek_family::FamilyModel<crate::deepseek_family::MlaAttention>;
