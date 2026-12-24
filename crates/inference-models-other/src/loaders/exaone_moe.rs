use crate::exaone_moe::Config;

/// `NormalLoader` for a K-EXAONE model.
pub struct ExaoneMoeLoader;

inference_nn::decoder_loader!(ExaoneMoeLoader, Config);
