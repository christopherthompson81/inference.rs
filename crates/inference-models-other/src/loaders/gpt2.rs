use crate::gpt2::Gpt2Config;

pub struct Gpt2Loader;

inference_nn::decoder_loader!(Gpt2Loader, Gpt2Config, Gpt2Config::place);
