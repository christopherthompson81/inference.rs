//! The other family's loaders: config parsing, weight sizing, ISQ patterns and prompt prefixes.

use std::fmt::Debug;
use std::sync::Arc;

use anyhow::Result;
use inference_nn::attention::ATTENTION_CHUNK_SIZE;
use inference_nn::bias_if;
use inference_nn::device_map::{AutoDeviceMapParams, DeviceMapper};
use inference_nn::loaders::*;
use inference_nn::matformer::MatformerSliceConfig;
use inference_nn::model::{MultimodalModel, NormalLoadingMetadata, NormalModel};
use inference_nn::paged_attention::{
    AttentionImplementation, ModelConfigLike, ModelConfigMetadata,
};
use inference_nn::utils::varbuilder_utils::DeviceForLoadTensor;
use inference_quant::ShardedVarBuilder;
use inference_tensor::DType;
use regex::Regex;

use crate::lfm2_vl::{Lfm2VlModel, config::Config as Lfm2VlConfig};
use crate::paddleocr_vl::{PaddleOcrVlModel, config::Config as PaddleOcrVlConfig};

mod bert;
mod deepseek;
mod deepseek_family;
mod deepseek_ocr;
mod deepseek_v4;
mod deepseek_v4_vl;
mod ernie4_5;
mod exaone;
mod exaone4;
mod exaone_moe;
mod falcon_h1;
mod glm4;
mod glm4_moe;
mod glm4_moe_lite;
mod glm4v;
mod glm5_next;
mod glm5_next_vl;
mod glm5v;
mod glm_moe_dsa;
mod gpt_oss;
mod granite;
mod granite4_vision;
mod granite_speech;
mod hunyuan_v1_dense;
mod hunyuan_v1_moe;
mod inkling2;
mod inkling2_vl;
mod jamba;
mod kimi_k3;
mod kimi_k3_vl;
mod kimi_linear;
mod kimi_vl;
mod lfm2;
mod lfm2_decision;
mod lfm2vl;
mod mamba;
mod mamba2;
mod minimax_01;
mod minimax_m2;
mod minimax_m3;
mod minimax_m3_vl;
mod modern_bert;
mod modern_bert_decision;
mod nemotron_h;
mod nemotron_omni;
mod nemotron_transcribe;
mod neo_bert;
mod nomic_bert;
mod olmo;
mod paddleocr_vl;
mod rwkv6;
mod rwkv7;
mod rwkv_hybrid;
mod seed_oss;
mod starcoder2;

#[cfg(test)]
mod sizing_tests;

pub use bert::*;
pub use deepseek::*;
pub use deepseek_ocr::*;
pub use deepseek_v4::*;
pub use deepseek_v4_vl::*;
pub use ernie4_5::*;
pub use exaone::*;
pub use exaone_moe::*;
pub use exaone4::*;
pub use falcon_h1::*;
pub use glm_moe_dsa::*;
pub use glm4::*;
pub use glm4_moe::*;
pub use glm4_moe_lite::*;
pub use glm4v::*;
pub use glm5_next::*;
pub use glm5_next_vl::*;
pub use glm5v::*;
pub use gpt_oss::*;
pub use granite::*;
pub use granite_speech::*;
pub use granite4_vision::*;
pub use hunyuan_v1_dense::*;
pub use hunyuan_v1_moe::*;
pub use inkling2::*;
pub use inkling2_vl::*;
pub use jamba::*;
pub use kimi_k3::*;
pub use kimi_k3_vl::*;
pub use kimi_linear::*;
pub use kimi_vl::*;
pub use lfm2::*;
pub use lfm2_decision::*;
pub use lfm2vl::*;
pub use mamba::*;
pub use mamba2::*;
pub use minimax_01::*;
pub use minimax_m2::*;
pub use minimax_m3::*;
pub use minimax_m3_vl::*;
pub use modern_bert::*;
pub use modern_bert_decision::*;
pub use nemotron_h::*;
pub use nemotron_omni::*;
pub use nemotron_transcribe::*;
pub use neo_bert::*;
pub use nomic_bert::*;
pub use olmo::*;
pub use paddleocr_vl::*;
pub use rwkv_hybrid::*;
pub use rwkv6::*;
pub use rwkv7::*;
pub use seed_oss::*;
pub use starcoder2::*;

inference_nn::boxed_loaders!(
    NormalModelLoader:
    DeepSeekV2Loader,
    DeepSeekV3Loader,
    DeepSeekV32Loader,
    DeepSeekV4Loader,
    Ernie4_5Loader,
    Ernie4_5MoeLoader,
    ExaoneLoader,
    Exaone4Loader,
    ExaoneMoeLoader,
    FalconH1Loader,
    JambaLoader,
    KimiK3Loader,
    KimiLinearLoader,
    MambaLoader,
    Rwkv6Loader,
    Rwkv7Loader,
    ArwkvLoader,
    Qrwkv6Loader,
    Mamba2Loader,
    Minimax01Loader,
    MinimaxM2Loader,
    MinimaxM3Loader,
    GLM4Loader,
    GLM4MoeLiteLoader,
    GLM4MoeLoader,
    Glm5NextLoader,
    GlmMoeDsaLoader,
    GptOssLoader,
    GraniteMoeHybridLoader,
    HunYuanDenseV1Loader,
    HunYuanMoEV1Loader,
    Inkling2Loader,
    Lfm2Loader,
    NemotronHLoader,
    Olmo2Loader,
    OlmoLoader,
    OlmoeLoader,
    SeedOssLoader,
    Starcoder2Loader,
);
inference_nn::boxed_loaders!(
    MultimodalModelLoader: DeepSeekV4VlLoader,
    DeepseekOcrLoader,
    Glm4vLoader,
    Glm4vMoeLoader,
    Glm5NextVlLoader,
    Glm5vLoader,
    Granite4VisionLoader,
    GraniteSpeechLoader,
    Inkling2VlLoader,
    KimiK25Loader,
    KimiK3VlLoader,
    KimiVlLoader,
    Lfm2VlLoader,
    MinimaxM3VlLoader,
    NemotronOmniLoader,
    NemotronTranscribeLoader,
    PaddleOcrVlLoader
);
inference_nn::boxed_loaders!(
    EmbeddingModelLoader: BertLoader,
    Lfm2DecisionLoader,
    ModernBertLoader,
    ModernBertDecisionLoader,
    NeoBertLoader,
    NomicBertLoader,
);
