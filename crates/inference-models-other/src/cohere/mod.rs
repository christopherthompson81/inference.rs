//! Cohere's Command models: R and R+ (`CohereForCausalLM`), R7B and A (`Cohere2ForCausalLM`), North Mini Code
//! (`Cohere2MoeForCausalLM`), and Command A Vision and Command A Plus behind an image tower.

mod config;
pub mod inputs_processor;
pub mod vision;

pub use config::{CohereConfig, ExpertSelection, Generation, SharedExperts};

pub type Model = crate::decoder::CausalLm;
