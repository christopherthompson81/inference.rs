use crate::chatglm::ChatGlmConfig;

pub struct ChatGlmLoader;

inference_nn::decoder_loader!(ChatGlmLoader, ChatGlmConfig, ChatGlmConfig::place);
