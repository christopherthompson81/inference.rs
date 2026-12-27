use crate::spark2_5::Spark2_5Config;

pub struct Spark2_5Loader;

inference_nn::decoder_loader!(
    Spark2_5Loader,
    Spark2_5Config,
    |_: &Spark2_5Config, spec, vb| (spec, vb),
    |model, serving| model
        .with_external_drafters(inference_drafters::host::attach_to_decoder, serving)
);
