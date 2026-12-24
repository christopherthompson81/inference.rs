use crate::grove_moe::GroveMoeConfig;

pub struct GroveMoeLoader;

inference_nn::decoder_loader!(GroveMoeLoader, GroveMoeConfig);
