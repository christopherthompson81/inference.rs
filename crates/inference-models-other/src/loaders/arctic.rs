use crate::arctic::ArcticConfig;

pub struct ArcticLoader;

inference_nn::decoder_loader!(ArcticLoader, ArcticConfig);
