pub mod audiocpp;
pub mod base_model;
mod chat_template;
pub mod cogvlm_bindings;
pub mod deepseek_ocr_bindings;
pub mod deepseek_v4_vision_bindings;
mod dots3_note_bindings;
mod dots_ocr_bindings;
pub mod embedding_gguf;
mod fish_realtime_bindings;
#[cfg(any(test, feature = "models-gemma"))]
pub mod gemma3_bindings;
#[cfg(any(test, feature = "models-gemma"))]
pub mod gemma3_config;
#[cfg(any(test, feature = "models-gemma"))]
pub mod gemma3n_bindings;
mod gguf_tokenizer;
pub mod glm4v_vision_bindings;
pub mod glm_asr_bindings;
pub mod granite_multimodal_bindings;
pub mod hf_convert;
mod higgs_audio_bindings;
mod hunyuan_vl_bindings;
mod hy4_flash_vl_bindings;
pub mod idefics3_bindings;
mod inkling2_bindings;
pub mod inkling2_vision_bindings;
pub mod kimi_vl_bindings;
mod step3_vl_bindings;
pub mod tekken;
pub use hf_convert::inkling2_checkpoint_metadata;
pub use inkling2_bindings::{
    Inkling2GgufTensor, inkling2_gguf_tensor, official_checkpoint_experts,
};
mod cohere2_vision_bindings;
mod internvl_bindings;
mod janus_pro_bindings;
pub mod lfm2_audio_bindings;
pub mod lfm2_vl_bindings;
pub mod lfm3_audio_bindings;
pub mod lfm3_vl_bindings;
mod lighton_ocr_bindings;
pub mod ling3_vl_bindings;
mod llama4_bindings;
mod mage_vl_bindings;
#[cfg(any(test, feature = "models-gemma"))]
pub mod meralion2_bindings;
pub mod metadata;
pub mod mimo_v2_mm_bindings;
pub mod minicpm_v_bindings;
pub mod minimax_m3_vision_bindings;
mod mistral3_bindings;
mod mistral4_bindings;
pub mod mmproj_writer;
mod multimodal_binding_utils;
pub mod multimodal_bindings;
pub mod multimodal_vision_registry;
pub mod muse_glimmer_bindings;
pub mod muse_spark_bindings;
mod nemochonk_bindings;
mod nemotron_h_bindings;
pub mod nemotron_omni_bindings;
pub mod nemotron_transcribe_bindings;
pub mod normal_bindings;
pub mod normal_config;
pub mod normal_registry;
pub mod paddleocr_vl_bindings;
pub mod parakeet_audio_bindings;
pub mod phi4_vision_bindings;
pub mod plamo_tokenizer;
mod qwen2_audio_bindings;
pub mod qwen_multimodal_bindings;
mod qwen_omni_config;
pub mod rwkv_tokenizer;
mod sarashina2_vision_bindings;
mod sensenova_u1_bindings;
pub mod sentencepiece_tokenizer;
pub mod ultravox_bindings;
pub mod voxtral_bindings;
mod whisper_audio_bindings;
mod youtu_vl_bindings;

pub use chat_template::{get_gguf_chat_template, get_gguf_chat_template_from_metadata};
pub use gguf_tokenizer::{
    GgufTokenizerConversion, KIMI_K2_REGEX, QWEN35_REGEX, convert_gguf_metadata_to_hf_tokenizer,
    validate_external_gguf_tokenizer,
};
pub use inference_nn::gguf::Content;
pub use inference_nn::gguf::GGUFArchitecture;

pub const GGUF_MULTI_FILE_DELIMITER: &str = ";";

/// Whether a GGUF of `architecture` loads here: a text model, or the text side of a multimodal one.
pub fn loads_architecture(architecture: &str) -> bool {
    architecture
        .parse::<normal_registry::CanonicalGgufArchitecture>()
        .is_ok()
        || multimodal_vision_registry::is_multimodal_text_architecture(architecture)
        || qwen_multimodal_bindings::is_qwen_multimodal_architecture(architecture)
}
