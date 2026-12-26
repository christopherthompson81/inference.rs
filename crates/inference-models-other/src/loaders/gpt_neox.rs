use crate::gpt_neox::GptNeoXConfig;

pub struct GptNeoXLoader;

inference_nn::decoder_loader!(GptNeoXLoader, GptNeoXConfig, GptNeoXConfig::place);
