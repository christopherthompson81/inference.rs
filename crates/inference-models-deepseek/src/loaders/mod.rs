//! Loaders for the DeepSeek, GLM, and Kimi families: config parsing, weight sizing, ISQ patterns and prompt prefixes.

use std::fmt::Debug;
use std::sync::Arc;

use anyhow::Result;
use inference_nn::attention::ATTENTION_CHUNK_SIZE;
use inference_nn::bias_if;
use inference_nn::device_map::{AutoDeviceMapParams, DeviceMapper};
use inference_nn::loaders::*;
use inference_nn::matformer::MatformerSliceConfig;
use inference_nn::media_inputs::{
    preprocessor_config::PreProcessorConfig, video::VideoFrameSampling,
};
use inference_nn::model::{MultimodalModel, NormalLoadingMetadata, NormalModel};
use inference_nn::paged_attention::{
    AttentionImplementation, ModelConfigLike, ModelConfigMetadata,
};
use inference_nn::utils::varbuilder_utils::DeviceForLoadTensor;
use inference_quant::{PackFactor, ShardedVarBuilder};
use inference_tensor::DType;
use regex::Regex;

mod bailing_moe_v3;
mod deepseek;
mod deepseek_family;
mod deepseek_ocr;
mod deepseek_v4;
mod deepseek_v4_vl;
mod dots3_note;
mod dots3_note_mm;
mod glm4;
mod glm4_moe;
mod glm4_moe_lite;
mod glm4v;
mod glm5_next;
mod glm5_next_vl;
mod glm5v;
mod glm_loop;
mod glm_moe_dsa;
mod hy4;
mod hy4_flash;
mod hy4_flash_vl;
mod kda_mla;
mod kimi_k3;
mod kimi_k3_vl;
mod kimi_vl;
mod minicpm3;
mod mistral4;
mod mistral4_vl;
mod mistral_large4;
mod nemochonk;
mod plm;
mod sarvam_mla;
mod xing4_0;
mod youtu_vl;

#[cfg(test)]
mod sizing_tests;

pub use bailing_moe_v3::*;
pub use deepseek::*;
pub use deepseek_ocr::*;
pub use deepseek_v4::*;
pub use deepseek_v4_vl::*;
pub use dots3_note::*;
pub use dots3_note_mm::*;
pub use glm_loop::*;
pub use glm_moe_dsa::*;
pub use glm4::*;
pub use glm4_moe::*;
pub use glm4_moe_lite::*;
pub use glm4v::*;
pub use glm5_next::*;
pub use glm5_next_vl::*;
pub use glm5v::*;
pub use hy4::*;
pub use hy4_flash::*;
pub use hy4_flash_vl::*;
pub use kda_mla::*;
pub use kimi_k3::*;
pub use kimi_k3_vl::*;
pub use kimi_vl::*;
pub use minicpm3::*;
pub use mistral_large4::*;
pub use mistral4::*;
pub use mistral4_vl::*;
pub use nemochonk::*;
pub use plm::*;
pub use sarvam_mla::*;
pub use xing4_0::*;
pub use youtu_vl::*;

inference_nn::boxed_loaders!(
    NormalModelLoader:
    BailingMoeV3Loader,
    Raon1MiniLoader,
    DeepSeekV2Loader,
    DeepSeekV3Loader,
    DeepSeekV32Loader,
    DeepSeekV4Loader,
    Dots3NoteLoader,
    GLM4Loader,
    GLM4MoeLiteLoader,
    SarvamMlaLoader,
    GLM4MoeLoader,
    Glm5NextLoader,
    GlmLoopLoader,
    GlmMoeDsaLoader,
    Hy4Loader,
    Hy4FlashLoader,
    KimiK3Loader,
    KimiLinearLoader,
    MiniCpm3Loader,
    Mistral4Loader,
    MistralLarge4Loader,
    NemoChonkLoader,
    PlmLoader,
    Xing4_0Loader,
);
inference_nn::boxed_loaders!(
    MultimodalModelLoader:
    BailingMoeV3VlLoader,
    DeepSeekV4VlLoader,
    DeepseekOcrLoader,
    Dots3NoteMmLoader,
    Glm4vLoader,
    Glm4vMoeLoader,
    Glm5NextVlLoader,
    Glm5vLoader,
    Hy4FlashVlLoader,
    KimiK25Loader,
    KimiK3VlLoader,
    KimiVlLoader,
    MistralSmall4Loader,
    NemoChonkVlLoader,
    YoutuVlLoader,
);
