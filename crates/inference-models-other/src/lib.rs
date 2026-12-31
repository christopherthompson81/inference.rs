//! Models from other families: BERT-family, Jina v3, ModernBERT, NeoBERT and Nomic BERT encoders; Aion and Relic-Y2K, Baichuan, ChatGLM, Bloom, CodeShell, Falcon 1, MPT, Orion, Refact, StableLM, StarCoder 1, XVERSE; MiniMax-Text-01/M1/M2/M3/M3-VL; ERNIE 4.5, EXAONE 3.x/4.0/K-EXAONE, Flint, GPT-2, GPT-NeoX, GPT-OSS, Hunyuan, Mellum 2, OLMo/OLMoE, PaddleOCR-VL, Seed-OSS, and StarCoder2.
#![deny(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use inference_nn::serde_default_fn;
use inference_nn::{
    amoe, attention, decision, decoder, device_map, dsa, embedding, gdn, kv_cache, layers,
    media_inputs, model, moe, ops, paged_attention, speculative, utils, vision,
};

pub mod afmoe;
pub mod aion;
pub mod arctic;
pub mod baichuan;
pub mod bailing_moe;
pub mod beam;
pub mod bert;
pub mod bigcode;
pub mod bitnet;
pub mod bloom;
pub mod chatglm;
pub mod classifier;
pub mod cohere;
pub mod dbrx;
pub mod deci;
pub mod domyn_edge;
pub mod ergo;
pub mod ernie4_5;
#[cfg(test)]
mod ernie4_5_tests;
pub mod exaone;
pub mod exaone4;
pub mod exaone_moe;
pub mod falcon;
pub mod flint;
pub mod gpt2;
pub mod gpt_neox;
pub mod gpt_oss;
pub mod grok;
pub mod hrm_text;
#[cfg(test)]
mod hunyuan_dense_tests;
mod hunyuan_rope;
pub mod hunyuan_v1_dense;
pub mod hunyuan_v1_moe;
pub mod hunyuan_vl;
pub mod hy3;
pub mod jais;
pub mod jais2;
pub mod jina_v3;
pub mod k2_horizon;
pub mod limite;
pub mod loaders;
pub mod maincoder;
pub mod maion_coder;
pub mod maple;
pub mod mellum;
pub mod mimo_v2;
pub mod minicpm5_moe;
pub mod minimax_01;
mod minimax_common;
pub mod minimax_m2;
pub mod minimax_m3;
pub mod minimax_m3_vl;
pub mod modern_bert;
pub mod modern_bert_decision;
pub mod mpt;
pub mod nemotron;
pub mod neo_bert;
pub mod nomic_bert;
pub mod olmo;
pub mod openelm;
pub mod paddleocr_vl;
#[cfg(test)]
mod paddleocr_vl_tests;
pub mod plamo;
pub mod plamo3;
pub mod refact;
pub mod ricursive;
mod rope_encoder;
pub mod seed_oss;
pub mod smallthinker;
pub mod spark2_5;
pub mod stablelm;
pub mod starcoder2;
#[cfg(test)]
mod starcoder2_tests;
pub mod step3p5;
pub mod t5;
pub mod talkie;
pub mod xverse;

inference_nn::json_config!(
    afmoe::AfmoeConfig,
    afmoe::KolibriConfig,
    afmoe::LagunaConfig,
    aion::AionConfig,
    bailing_moe::BailingMoeConfig,
    beam::BeamConfig,
    bert::Config,
    bitnet::BitNetConfig,
    cohere::CohereConfig,
    cohere::vision::Cohere2VisionConfig,
    ergo::ErgoConfig,
    ernie4_5::Config,
    ernie4_5::MoeConfig,
    exaone::Config,
    exaone_moe::Config,
    flint::FlintConfig,
    gpt2::Gpt2Config,
    gpt_neox::GptNeoXConfig,
    baichuan::BaichuanConfig,
    bloom::BloomConfig,
    mpt::MptConfig,
    refact::RefactConfig,
    chatglm::ChatGlmConfig,
    limite::LimiteConfig,
    maincoder::MaincoderConfig,
    maion_coder::MaionCoderConfig,
    domyn_edge::DomynEdgeConfig,
    minicpm5_moe::MiniCpm5MoeConfig,
    grok::GrokConfig,
    nemotron::NemotronConfig,
    dbrx::DbrxConfig,
    arctic::ArcticConfig,
    talkie::TalkieConfig,
    openelm::OpenElmConfig,
    deci::DeciConfig,
    hrm_text::HrmTextConfig,
    stablelm::OrionConfig,
    xverse::XverseConfig,
    stablelm::StableLmConfig,
    bigcode::BigCodeConfig,
    falcon::FalconConfig,
    gpt_oss::Config,
    hunyuan_v1_dense::Config,
    hunyuan_v1_moe::Config,
    hy3::Config,
    jais::JaisConfig,
    jais2::Jais2Config,
    jina_v3::Config,
    k2_horizon::K2HorizonConfig,
    maple::MapleConfig,
    mellum::MellumConfig,
    mimo_v2::MimoV2Config,
    mimo_v2::multimodal::MimoMediaConfig,
    minimax_01::Config,
    minimax_m2::Config,
    minimax_m3::Config,
    minimax_m3_vl::Config,
    modern_bert::Config,
    neo_bert::Config,
    nomic_bert::Config,
    olmo::OlmoConfig,
    olmo::Olmo2Config,
    olmo::OlmoeConfig,
    paddleocr_vl::config::Config,
    plamo::PlamoConfig,
    plamo3::Plamo3Config,
    ricursive::RicursiveConfig,
    seed_oss::Config,
    smallthinker::SmallThinkerConfig,
    spark2_5::Spark2_5Config,
    starcoder2::Config,
    step3p5::Step3p5Config,
    step3p5::vision::Step3VlConfig,
    step3p5::vision::Step3p7Config,
);
