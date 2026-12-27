use crate::talkie::TalkieConfig;

pub struct TalkieLoader;

inference_nn::decoder_loader!(TalkieLoader, TalkieConfig, TalkieConfig::place);
