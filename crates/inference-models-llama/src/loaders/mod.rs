//! The llama family's loaders: config parsing, weight sizing, ISQ patterns and prompt prefixes.

use std::fmt::Debug;
use std::sync::Arc;

use anyhow::Result;
use inference_nn::attention::ATTENTION_CHUNK_SIZE;
use inference_nn::device_map::AutoDeviceMapParams;
use inference_nn::loaders::*;
use inference_nn::matformer::MatformerSliceConfig;
use inference_nn::media_inputs::image_processor::ImagePreProcessor;
use inference_nn::media_inputs::preprocessor_config::PreProcessorConfig;
use inference_nn::model::{MultimodalModel, NormalLoadingMetadata, NormalModel};
use inference_nn::paged_attention::{
    AttentionImplementation, ModelConfigLike, ModelConfigMetadata,
};
use inference_nn::vision::clip::get_clip_vit_num_elems;
use inference_quant::ShardedVarBuilder;
use inference_tensor::DType;
use inference_tensor::nn::Conv2dConfig;
use regex::Regex;

use crate::idefics2::{Config as Idefics2Config, Idefics2};
use crate::idefics3::{Idefics3Config, Idefics3Model};
use crate::llama4::inputs_processor::Llama4ImageProcessor;
use crate::llama4::{self, Llama4Config, Llama4Model};
use crate::llava::config::Config as LLaVAConfig;
use crate::llava::inputs_processor::LLaVAInputProcessor;
use crate::llava::model::Model as LLaVA;
use crate::mistral3::{Mistral3Config, Mistral3Model};
use crate::mllama::{MLlamaConfig, MLlamaModel};
use crate::voxtral::VoxtralModel;
use crate::voxtral::config::VoxtralConfig;

mod apertus;
mod arcee;
mod chameleon;
mod cogvlm;
mod glm_asr;
mod idefics2;
mod idefics3;
mod internlm;
mod internvl;
mod janus_pro;
mod llada;
mod llama;
mod llama_embedding;
mod llava;
mod minicpm;
mod mistral;
mod mistral3;
mod mixtral;
mod nanbeige;
mod sarashina2_vision;
#[cfg(test)]
mod sizing_tests;
mod smollm3;
mod ultravox;
mod vllama;
mod vllama4;
mod voxtral;
mod voxtral_chat;

pub use apertus::*;
pub use arcee::*;
pub use chameleon::*;
pub use cogvlm::*;
pub use glm_asr::*;
pub use idefics2::*;
pub use idefics3::*;
pub use internlm::*;
pub use internvl::*;
pub use janus_pro::*;
pub use llada::*;
pub use llama::*;
pub use llama_embedding::*;
pub use llava::*;
pub use minicpm::*;
pub use mistral::*;
pub use mistral3::*;
pub use mixtral::*;
pub use nanbeige::*;
pub use sarashina2_vision::*;
pub use smollm3::*;
pub use ultravox::*;
pub use vllama::*;
pub use vllama4::*;
pub use voxtral::*;
pub use voxtral_chat::*;

inference_nn::boxed_loaders!(
    NormalModelLoader:
    ApertusLoader,
    ArceeLoader,
    ChameleonLoader,
    InternLm2Loader,
    InternLm3Loader,
    LlamaLoader,
    LladaLoader,
    MiniCpm3Loader,
    MiniCpmLoader,
    MistralLoader,
    MixtralLoader,
    NanbeigeLoader,
    SmolLm3Loader,
);
inference_nn::boxed_loaders!(EmbeddingModelLoader: LlamaEmbeddingLoader);
inference_nn::boxed_loaders!(
    MultimodalModelLoader:
    CogVlmLoader,
    Idefics2Loader,
    Idefics3Loader,
    InternVlLoader,
    JanusProLoader,
    LLaVALoader,
    LLaVANextLoader,
    Mistral3Loader,
    Sarashina2VisionLoader,
    VLlama4Loader,
    VLlamaLoader,
    VoxtralLoader,
    VoxtralChatLoader,
    GlmAsrLoader,
    UltravoxLoader,
);
