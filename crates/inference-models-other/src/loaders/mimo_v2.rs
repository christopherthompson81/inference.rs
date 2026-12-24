use crate::mimo_v2::MimoV2Config;

/// `NormalLoader` for Xiaomi MiMo V2 (`MiMoV2FlashForCausalLM`, `MiMoV2ForCausalLM`).
pub struct MimoV2Loader;

inference_nn::decoder_loader!(MimoV2Loader, MimoV2Config);
