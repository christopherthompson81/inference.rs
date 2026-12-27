use crate::openelm::OpenElmConfig;

pub struct OpenElmLoader;

inference_nn::decoder_loader!(OpenElmLoader, OpenElmConfig, OpenElmConfig::place);
