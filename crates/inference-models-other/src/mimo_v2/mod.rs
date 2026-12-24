//! Xiaomi MiMo V2 (`MiMoV2FlashForCausalLM`, `MiMoV2ForCausalLM`): a pre-norm decoder that alternates full attention
//! with a short sliding window of more K/V heads, its values narrower than its keys and scaled, a learned sink on each
//! sliding head, RoPE over a third of a head, sigmoid-routed experts, and MTP layers of dense sliding blocks.

pub mod audio;
pub mod config;
pub mod multimodal;
pub mod vision;

pub use config::MimoV2Config;

pub type MimoV2Model = crate::decoder::CausalLm;
