use crate::refact::RefactConfig;

pub struct RefactLoader;

inference_nn::decoder_loader!(RefactLoader, RefactConfig, RefactConfig::place);
