//! Image generation models: FLUX, with its T5 and CLIP text encoders, and HiDream-O1.

use inference_nn::{attention, layers, utils};

mod clip;
mod finite;
pub mod flux;
pub mod gguf;
pub mod hidream;
pub mod ideogram46;
pub mod ltx2;
pub mod magi2;
pub mod noise;
mod qlinear;
pub mod wan;

pub use inference_nn::model::DiffusionGenerationParams;

inference_nn::json_config!(
    flux::autoencoder::Config,
    flux::model::Config,
    hidream::model::Config,
    ideogram46::TransformerConfig,
    ideogram46::Flux2VaeConfig,
    ideogram46::TextEncoderConfig
);
