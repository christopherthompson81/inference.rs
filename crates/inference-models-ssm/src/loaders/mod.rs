//! Loaders for the SSM, linear-RNN, and hybrid families: config parsing, weight sizing, ISQ patterns and prompt prefixes.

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
use inference_tensor::{DType, Device};
use regex::Regex;

use crate::lfm2_vl::{Lfm2VlModel, config::Config as Lfm2VlConfig};

mod falcon_h1;
mod granite;
mod granite4_vision;
mod granite_speech;
mod inkling2;
mod inkling2_vl;
mod jamba;
mod lfm2;
mod lfm2_audio;
mod lfm2_bidirectional;
mod lfm2_decision;
mod lfm2vl;
mod lfm3vl;
mod mamba;
mod mamba2;
mod metis;
mod nemotron_h;
mod nemotron_omni;
mod nemotron_transcribe;
mod plamo2;
mod quark;
mod rwkv6;
mod rwkv7;
mod rwkv_hybrid;
mod zaya1;

pub use falcon_h1::*;
pub use granite::*;
pub use granite_speech::*;
pub use granite4_vision::*;
pub use inkling2::*;
pub use inkling2_vl::*;
pub use jamba::*;
pub use lfm2::*;
pub use lfm2_audio::*;
pub use lfm2_bidirectional::*;
pub use lfm2_decision::*;
pub use lfm2vl::*;
pub use lfm3vl::*;
pub use mamba::*;
pub use mamba2::*;
pub use metis::*;
pub use nemotron_h::*;
pub use nemotron_omni::*;
pub use nemotron_transcribe::*;
pub use plamo2::*;
pub use quark::*;
pub use rwkv_hybrid::*;
pub use rwkv6::*;
pub use rwkv7::*;
pub use zaya1::*;

inference_nn::boxed_loaders!(
    NormalModelLoader:
    ArwkvLoader,
    FalconH1Loader,
    GraniteMoeHybridLoader,
    Inkling2Loader,
    JambaLoader,
    Plamo2Loader,
    Lfm2Loader,
    MambaLoader,
    Mamba2Loader,
    NemotronHLoader,
    Qrwkv6Loader,
    Rwkv6Loader,
    Rwkv7Loader,
    MetisLoader,
    QuarkLoader,
    Zaya1Loader,
);
inference_nn::boxed_loaders!(
    MultimodalModelLoader:
    Granite4VisionLoader,
    GraniteSpeechLoader,
    Inkling2VlLoader,
    Lfm2AudioLoader,
    Lfm2VlLoader,
    Lfm3VlLoader,
    NemotronOmniLoader,
    NemotronTranscribeLoader,
);
inference_nn::boxed_loaders!(
    EmbeddingModelLoader:
    Lfm2BidirectionalLoader,
    Lfm2DecisionLoader,
);
