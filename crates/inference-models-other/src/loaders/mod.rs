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

use crate::paddleocr_vl::{PaddleOcrVlModel, config::Config as PaddleOcrVlConfig};

mod afmoe;
mod aion;
mod arctic;
mod baichuan;
mod bailing_moe;
mod beam;
mod bert;
mod bigcode;
mod bitnet;
mod bloom;
mod chatglm;
mod cohere;
mod cohere_vision;
mod dbrx;
mod deci;
mod domyn_edge;
mod ergo;
mod ernie4_5;
mod exaone;
mod exaone4;
mod exaone_moe;
mod falcon;
mod flint;
mod gpt2;
mod gpt_neox;
mod gpt_oss;
mod grok;
mod hrm_text;
mod hunyuan_v1_dense;
mod hunyuan_v1_moe;
mod hunyuan_vl;
mod hy3;
mod jais;
mod jais2;
mod k2_horizon;
mod limite;
mod maincoder;
mod maion_coder;
mod maple;
mod mellum;
mod mimo_v2;
mod mimo_v2_mm;
mod minicpm5_moe;
mod minimax_01;
mod minimax_m2;
mod minimax_m3;
mod minimax_m3_vl;
mod modern_bert;
mod modern_bert_decision;
mod mpt;
mod nemotron;
mod neo_bert;
mod nomic_bert;
mod olmo;
mod openelm;
mod orion;
mod paddleocr_vl;
mod plamo;
mod plamo3;
mod refact;
mod ricursive;
mod seed_oss;
mod smallthinker;
mod spark2_5;
mod stablelm;
mod starcoder2;
mod step3p5;
mod step3p7;
mod t5;
mod talkie;
mod xverse;

#[cfg(test)]
mod sizing_tests;

pub use afmoe::*;
pub use aion::*;
pub use arctic::*;
pub use baichuan::*;
pub use bailing_moe::*;
pub use beam::*;
pub use bert::*;
pub use bigcode::*;
pub use bitnet::*;
pub use bloom::*;
pub use chatglm::*;
pub use cohere::*;
pub use cohere_vision::*;
pub use dbrx::*;
pub use deci::*;
pub use domyn_edge::*;
pub use ergo::*;
pub use ernie4_5::*;
pub use exaone::*;
pub use exaone_moe::*;
pub use exaone4::*;
pub use falcon::*;
pub use flint::*;
pub use gpt_neox::*;
pub use gpt_oss::*;
pub use gpt2::*;
pub use grok::*;
pub use hrm_text::*;
pub use hunyuan_v1_dense::*;
pub use hunyuan_v1_moe::*;
pub use hunyuan_vl::*;
pub use hy3::*;
pub use jais::*;
pub use jais2::*;
pub use k2_horizon::*;
pub use limite::*;
pub use maincoder::*;
pub use maion_coder::*;
pub use maple::*;
pub use mellum::*;
pub use mimo_v2::*;
pub use mimo_v2_mm::*;
pub use minicpm5_moe::*;
pub use minimax_01::*;
pub use minimax_m2::*;
pub use minimax_m3::*;
pub use minimax_m3_vl::*;
pub use modern_bert::*;
pub use modern_bert_decision::*;
pub use mpt::*;
pub use nemotron::*;
pub use neo_bert::*;
pub use nomic_bert::*;
pub use olmo::*;
pub use openelm::*;
pub use orion::*;
pub use paddleocr_vl::*;
pub use plamo::*;
pub use plamo3::*;
pub use refact::*;
pub use ricursive::*;
pub use seed_oss::*;
pub use smallthinker::*;
pub use spark2_5::*;
pub use stablelm::*;
pub use starcoder2::*;
pub use step3p5::*;
pub use step3p7::*;
pub use t5::*;
pub use talkie::*;
pub use xverse::*;

inference_nn::boxed_loaders!(
    NormalModelLoader:
    AfmoeLoader,
    AionLoader,
    BailingMoeLoader,
    BailingMoeV2Loader,
    BeamLoader,
    BitNetLoader,
    Cohere2Loader,
    CohereLoader,
    ErgoLoader,
    Ernie4_5Loader,
    Ernie4_5MoeLoader,
    ExaoneLoader,
    Exaone4Loader,
    ExaoneMoeLoader,
    FlintLoader,
    Gpt2Loader,
    BaichuanLoader,
    BloomLoader,
    GptNeoXLoader,
    MptLoader,
    RefactLoader,
    ChatGlmLoader,
    MaincoderLoader,
    MaionCoderLoader,
    DomynEdgeLoader,
    LimiteLoader,
    MiniCpm5MoeLoader,
    GrokLoader,
    NemotronLoader,
    DbrxLoader,
    ArcticLoader,
    TalkieLoader,
    OpenElmLoader,
    DeciLoader,
    HrmTextLoader,
    OrionLoader,
    XverseLoader,
    StableLmLoader,
    BigCodeLoader,
    FalconLoader,
    GptOssLoader,
    HunYuanDenseV1Loader,
    HunYuanMoEV1Loader,
    Hy3Loader,
    Jais2Loader,
    JaisLoader,
    K2HorizonLoader,
    MapleLoader,
    MellumLoader,
    MimoV2Loader,
    Minimax01Loader,
    MinimaxM2Loader,
    MinimaxM3Loader,
    Olmo2Loader,
    OlmoLoader,
    OlmoeLoader,
    Plamo3Loader,
    PlamoLoader,
    RicursiveLoader,
    SarvamMoeLoader,
    SeedOssLoader,
    SmallThinkerLoader,
    Spark2_5Loader,
    Starcoder2Loader,
    Step3p5Loader,
    T5Loader,
);
inference_nn::boxed_loaders!(
    MultimodalModelLoader:
    Cohere2VisionLoader,
    HunYuanVLLoader,
    MimoV2MmLoader,
    MinimaxM3VlLoader,
    PaddleOcrVlLoader,
    Step3VlLoader,
    Step3p7Loader,
);
inference_nn::boxed_loaders!(
    EmbeddingModelLoader:
    BertLoader,
    ModernBertLoader,
    ModernBertDecisionLoader,
    NeoBertLoader,
    NomicBertLoader,
    T5EncoderLoader,
);
