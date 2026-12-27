use crate::stablelm::StableLmConfig;

pub struct StableLmLoader;

inference_nn::decoder_loader!(StableLmLoader, StableLmConfig);
