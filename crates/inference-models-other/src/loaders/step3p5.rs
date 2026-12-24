use crate::step3p5::Step3p5Config;

/// `NormalLoader` for StepFun Step-3.5-Flash (`Step3p5ForCausalLM`).
pub struct Step3p5Loader;

inference_nn::decoder_loader!(Step3p5Loader, Step3p5Config);
