use crate::deci::DeciConfig;

pub struct DeciLoader;

inference_nn::decoder_loader!(DeciLoader, DeciConfig);
