//! DeepSeek, GLM, and Kimi model families (MLA/DSA/KDA text backbones and paired vision towers).
#![deny(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use inference_nn::serde_default_fn;
use inference_nn::{
    amoe, attention, decoder, device_map, dsa, gdn, kv_cache, layers, media_inputs, mla, model,
    moe, ops, paged_attention, speculative, utils, vision,
};

pub mod bailing_moe_v3;
pub mod bailing_moe_v3_vl;
pub mod deepseek;
pub mod deepseek_family;
#[cfg(test)]
mod deepseek_family_tests;
pub mod deepseek_ocr;
pub mod deepseek_v4;
pub mod deepseek_v41;
pub mod deepseek_v41_engram;
pub mod deepseek_v4_dspark;
mod deepseek_v4_dspark_gguf;
pub mod deepseek_v4_mtp;
pub mod deepseek_v4_vl;
pub mod dots3_note;
pub mod glm4;
pub mod glm4_moe;
pub mod glm4_moe_lite;
#[cfg(test)]
mod glm4_tests;
pub mod glm4v;
pub mod glm5_next;
pub mod glm5_next_vl;
pub mod glm5v;
pub mod glm_loop;
pub mod glm_moe_dsa;
#[cfg(test)]
mod glm_video_tests;
mod glm_vision_common;
pub mod hy4;
pub mod hy4_flash;
pub mod hy4_flash_engram;
pub mod hy4_flash_vl;
pub mod kda_mla;
mod kda_mla_common;
pub mod kimi_k3;
pub mod kimi_k3_vl;
pub mod kimi_linear;
pub mod kimi_vl;
pub mod loaders;
pub mod minicpm3;
pub mod mistral4;
pub mod mistral_large4;
mod moonvit_inputs;
pub mod nemochonk;
pub mod plm;
pub mod prompts;
pub mod raon1_mini;
mod recurrent_pass;
#[cfg(test)]
mod resize_tests;
pub mod sarvam_mla;
pub mod xing4_0;
pub mod youtu_vl;

inference_nn::json_config!(
    bailing_moe_v3::BailingMoeV3Config,
    bailing_moe_v3_vl::BailingMoeV3VlConfig,
    deepseek::DeepSeekConfig,
    deepseek_ocr::config::Config,
    dots3_note::Dots3NoteConfig,
    dots3_note::multimodal::Dots3NoteMediaConfig,
    glm4::Config,
    glm4_moe::Glm4MoeConfig,
    glm4_moe_lite::Glm4MoeLiteConfig,
    sarvam_mla::SarvamMlaConfig,
    glm5v::config::Config,
    glm_moe_dsa::GlmMoeDsaConfig,
    hy4::Config,
    kimi_linear::Config,
    kimi_vl::config::Config,
    minicpm3::MiniCpm3Config,
    mistral4::Mistral4Config,
    mistral4::MistralSmall4Config,
    plm::PlmConfig,
    xing4_0::Xing4_0Config,
    youtu_vl::YoutuVlConfig,
);
