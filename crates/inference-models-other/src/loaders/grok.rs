use crate::grok::GrokConfig;

pub struct GrokLoader;

inference_nn::decoder_loader!(GrokLoader, GrokConfig, GrokConfig::place);
