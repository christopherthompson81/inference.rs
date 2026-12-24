use crate::afmoe::AfmoeFamilyConfig;

pub struct AfmoeLoader;

inference_nn::decoder_loader!(AfmoeLoader, AfmoeFamilyConfig);
