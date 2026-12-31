use inference_nn::decoder_loader;

use crate::minicpm5_moe::MiniCpm5MoeConfig;

pub struct MiniCpm5MoeLoader;

decoder_loader!(
    MiniCpm5MoeLoader,
    MiniCpm5MoeConfig,
    |config: &MiniCpm5MoeConfig, spec, vb| (spec, config.weights(vb)),
    |model, serving| model
        .with_external_drafters(inference_drafters::host::attach_to_decoder, serving)
);
