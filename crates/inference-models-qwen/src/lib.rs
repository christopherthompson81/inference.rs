//! Qwen models, and EXAONE 4.5 on Qwen2.5-VL's tower: the Qwen 1, Qwen2, Qwen2-MoE, Qwen3, Qwen3-MoE and Qwen3-Next text models, Qwen2-VL, Qwen2.5-VL, Qwen3-VL (dense and MoE),
//! Qwen3.5 (dense and MoE), MiniCPM-o and Muse-Glimmer. Qwen3.5's DFlash and DSpark drafters are `inference-drafters`'.
#![deny(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use inference_nn::{
    amoe, attention, audio, cuda, decoder, device_map, embedding, gdn, kv_cache, layers,
    masked_diffusion, media_inputs, model, moe, ops, paged_attention, speculative, utils, vision,
};
use inference_nn::{get_mut_arcmutex, serde_default_fn};

pub mod dots;
pub mod dream;
pub mod exaone4_5;
pub mod fish_realtime;
pub mod grove_moe;
pub mod higgs_audio;
pub mod internvl;
pub mod lighton_ocr;
pub mod llada_moe;
pub mod loaders;
pub mod mage_vl;
pub mod minicpm_v;
pub mod minicpmo;
pub mod muse_glimmer;
pub mod muse_spark;
pub mod omni;
pub mod qwen1;
#[cfg(test)]
mod qwen1_tests;
pub mod qwen2;
pub mod qwen2_5_omni;
pub mod qwen2_5_vl;
pub mod qwen2_audio;
pub mod qwen2_moe;
#[cfg(test)]
mod qwen2_moe_tests;
#[cfg(test)]
mod qwen2_tests;
pub mod qwen2vl;
pub mod qwen3;
pub mod qwen3_5;
pub mod qwen3_5_moe;
#[cfg(test)]
mod qwen3_5_tests;
pub mod qwen3_asr;
pub mod qwen3_embedding;
pub mod qwen3_moe;
#[cfg(test)]
mod qwen3_moe_tests;
pub mod qwen3_next;
pub mod qwen3_omni;
#[cfg(test)]
mod qwen3_tests;
pub mod qwen3_vl;
pub mod qwen3_vl_moe;
mod qwen_vl_inputs;
#[cfg(test)]
mod qwen_vl_tests;
pub mod rnd1;
pub mod sensenova_u1;
pub mod vibevoice_asr;

inference_nn::json_config!(
    dots::Dots1Config,
    dots::ocr::DotsOcrConfig,
    dream::DreamConfig,
    grove_moe::GroveMoeConfig,
    higgs_audio::Config,
    internvl::InternVlConfig,
    lighton_ocr::LightOnOcrConfig,
    llada_moe::LladaMoeConfig,
    mage_vl::MageVlConfig,
    minicpmo::config::MiniCpmOConfig,
    minicpm_v::config::MiniCpmVConfig,
    muse_glimmer::config::Config,
    qwen1::Config,
    qwen2::Config,
    qwen2_5_omni::config::Config,
    qwen2_5_vl::config::Config,
    exaone4_5::Config,
    qwen2_audio::Qwen2AudioConfig,
    qwen2_audio::AudioFlamingo3Config,
    vibevoice_asr::VibeVoiceAsrConfig,
    qwen2_moe::Config,
    qwen2vl::config::Config,
    qwen3::Config,
    qwen3_5::config::Config,
    qwen3_5::config::TextConfig,
    qwen3_moe::Config,
    qwen3_next::Config,
    qwen3_omni::config::Config,
    qwen3_vl::config::Config,
    rnd1::Rnd1Config,
    sensenova_u1::SenseNovaU1Config,
);
