use crate::dbrx::DbrxConfig;

pub struct DbrxLoader;

inference_nn::decoder_loader!(DbrxLoader, DbrxConfig);
