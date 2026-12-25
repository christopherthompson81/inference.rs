//! dots3-note (`Dots3NoteForCausalLM`): DeepSeek's decoder with two geometries of MLA. The whole-context layers select
//! their keys with a sparse-attention indexer, the others slide.

mod audio;
mod config;
pub mod multimodal;

pub use config::Dots3NoteConfig;

use crate::deepseek_family::{FamilyModel, MlaAttention};

pub type Dots3Note = FamilyModel<MlaAttention>;
