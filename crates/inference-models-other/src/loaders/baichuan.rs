use crate::baichuan::BaichuanConfig;

pub struct BaichuanLoader;

inference_nn::decoder_loader!(BaichuanLoader, BaichuanConfig);
