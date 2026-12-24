use crate::hy3::Config;

/// `NormalLoader` for Tencent Hy3 (`HYV3ForCausalLM`).
pub struct Hy3Loader;

inference_nn::decoder_loader!(Hy3Loader, Config);
