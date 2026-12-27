use crate::falcon::FalconConfig;

pub struct FalconLoader;

inference_nn::decoder_loader!(FalconLoader, FalconConfig, FalconConfig::place);
