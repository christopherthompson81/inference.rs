use crate::stablelm::OrionConfig;

pub struct OrionLoader;

inference_nn::decoder_loader!(OrionLoader, OrionConfig);
