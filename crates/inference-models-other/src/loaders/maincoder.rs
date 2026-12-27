use crate::maincoder::MaincoderConfig;

pub struct MaincoderLoader;

inference_nn::decoder_loader!(MaincoderLoader, MaincoderConfig);
