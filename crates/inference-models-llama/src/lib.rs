//! Llama-family models: the Llama, Mistral, Mixtral and SmolLM3 text models, bidirectional Llama encoders, and LLaVA, Idefics 2/3, Mistral 3, Mllama, Llama 4, Voxtral, Voxtral Realtime, GLM-ASR and Ultravox.
#![deny(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use inference_nn::serde_default_fn;
use inference_nn::{
    amoe, attention, audio, decoder, device_map, embedding, gdn, gguf, kv_cache, layers,
    masked_diffusion, media_inputs, model, moe, ops, paged_attention, speculative, utils, vision,
};

pub mod apertus;
pub mod arcee;
pub mod chameleon;
pub mod cogvlm;
#[cfg(test)]
mod dense_decoder_tests;
pub mod glm_asr;
pub mod idefics2;
pub mod idefics3;
mod idefics_common;
#[cfg(test)]
mod idefics_vision_tests;
pub mod internlm;
pub mod internvl;
pub mod janus_pro;
pub mod llada;
pub mod llama;
pub mod llama4;
pub mod llama_embedding;
pub mod llava;
#[cfg(test)]
mod llava_tests;
pub mod loaders;
pub mod minicpm;
pub mod mistral;
pub mod mistral3;
pub mod mixtral;
#[cfg(test)]
mod mixtral_tests;
pub mod mllama;
pub mod nanbeige;
pub mod quantized_llama;
pub mod sarashina2_vision;
pub mod smollm3;
pub mod ultravox;
pub mod voxtral;
pub mod voxtral_chat;

inference_nn::json_config!(
    apertus::ApertusConfig,
    arcee::ArceeConfig,
    chameleon::ChameleonConfig,
    cogvlm::CogVlmConfig,
    glm_asr::GlmAsrConfig,
    idefics2::Config,
    idefics3::config::Idefics3Config,
    internlm::InternLmConfig,
    internvl::InternVlConfig,
    janus_pro::JanusProConfig,
    llama4::config::Llama4Config,
    llama::Config,
    llada::LladaConfig,
    llava::config::Config,
    minicpm::MiniCpmConfig,
    mistral3::config::Mistral3Config,
    mistral::Config,
    mixtral::Config,
    mllama::config::MLlamaConfig,
    nanbeige::NanbeigeConfig,
    sarashina2_vision::Sarashina2VisionConfig,
    smollm3::Config,
    ultravox::UltravoxConfig,
    voxtral::config::VoxtralConfig,
    voxtral_chat::VoxtralChatConfig,
);
