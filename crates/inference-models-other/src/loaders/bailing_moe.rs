use crate::bailing_moe::BailingMoeConfig;

pub struct BailingMoeLoader;
pub struct BailingMoeV2Loader;
pub struct SarvamMoeLoader;

inference_nn::decoder_loader!(BailingMoeLoader, BailingMoeConfig);
inference_nn::decoder_loader!(BailingMoeV2Loader, BailingMoeConfig);
inference_nn::decoder_loader!(SarvamMoeLoader, BailingMoeConfig);
