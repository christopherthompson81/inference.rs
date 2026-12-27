use crate::mpt::MptConfig;

pub struct MptLoader;

inference_nn::decoder_loader!(MptLoader, MptConfig);
