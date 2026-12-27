use inference_nn::decoder_loader;

use crate::jais::JaisConfig;

pub struct JaisLoader;

decoder_loader!(JaisLoader, JaisConfig, |config: &JaisConfig, spec, vb| (
    spec,
    config.weights(vb)
));
