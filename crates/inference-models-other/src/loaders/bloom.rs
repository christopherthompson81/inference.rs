use crate::bloom::BloomConfig;

pub struct BloomLoader;

inference_nn::decoder_loader!(BloomLoader, BloomConfig, BloomConfig::place);
