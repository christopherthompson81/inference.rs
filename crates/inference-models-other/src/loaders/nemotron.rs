use crate::nemotron::NemotronConfig;

pub struct NemotronLoader;

inference_nn::decoder_loader!(NemotronLoader, NemotronConfig, NemotronConfig::place);
