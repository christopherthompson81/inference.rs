//! State-space, linear-RNN, and hybrid model families plus their paired vision and speech towers.
#![deny(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use inference_nn::serde_default_fn;
use inference_nn::{
    amoe, attention, cuda, decision, decoder, device_map, embedding, gdn, kv_cache, layers,
    media_inputs, metal, model, moe, ops, paged_attention, speculative, utils, vision,
};

pub mod blip2_qformer;
pub mod falcon_h1;
pub mod granite;
pub mod granite4_vision;
pub mod granite_speech;
pub mod inkling2;
mod inkling2_official;
pub mod inkling2_vision;
pub mod inkling2_vl;
pub use inkling2_official::OfficialTensors as Inkling2OfficialTensors;
pub mod jamba;
pub mod lfm2;
pub mod lfm2_audio;
pub mod lfm2_bidirectional;
pub mod lfm2_decision;
pub mod lfm2_vl;
pub mod lfm3_audio;
pub mod lfm3_vl;
pub mod loaders;
pub mod mamba;
pub mod mamba2;
pub mod metis;
pub mod nemotron_h;
pub mod nemotron_omni;
pub mod nemotron_transcribe;
pub mod plamo2;
pub mod quark;
pub mod rwkv;
pub mod rwkv6;
pub mod rwkv7;
pub mod rwkv_hybrid;
pub mod zaya1;

inference_nn::json_config!(
    falcon_h1::Config,
    granite::Config,
    granite4_vision::config::Config,
    granite_speech::config::Config,
    inkling2::Config,
    jamba::Config,
    lfm2::Config,
    lfm2_audio::Lfm2AudioConfig,
    lfm2_vl::config::Config,
    lfm3_vl::Config,
    mamba::Config,
    mamba2::Config,
    nemotron_h::Config,
    nemotron_omni::Config,
    nemotron_transcribe::Config,
    plamo2::Config,
    rwkv6::Config,
    rwkv7::Config,
    rwkv_hybrid::ArwkvConfig,
    rwkv_hybrid::Qrwkv6Config,
    metis::MetisConfig,
    quark::QuarkConfig,
    zaya1::Zaya1Config,
);
