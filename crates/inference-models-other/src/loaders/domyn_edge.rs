use crate::domyn_edge::DomynEdgeConfig;

pub struct DomynEdgeLoader;

inference_nn::decoder_loader!(
    DomynEdgeLoader,
    DomynEdgeConfig,
    |_: &DomynEdgeConfig, spec, vb| (spec, vb),
    |model, serving| model
        .with_external_drafters(inference_drafters::host::attach_to_decoder, serving)
);
