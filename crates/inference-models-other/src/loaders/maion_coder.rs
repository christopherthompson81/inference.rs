use crate::maion_coder::MaionCoderConfig;

pub struct MaionCoderLoader;

inference_nn::decoder_loader!(
    MaionCoderLoader,
    MaionCoderConfig,
    |_: &MaionCoderConfig, spec, vb| (spec, vb),
    |model, serving| model
        .with_external_drafters(inference_drafters::host::attach_to_decoder, serving)
);
