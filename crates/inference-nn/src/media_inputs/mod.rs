//! What multimodal input processors work with, kept out of the engine so they can live beside their models.

pub mod audio_prompt;
pub mod audio_reply;
pub mod image_processor;
pub mod image_prompt;
pub mod media;
pub mod patch_cells;
pub mod preprocessor_config;
pub mod processor;
pub mod processor_config;
pub mod video;
pub mod vision_common;
