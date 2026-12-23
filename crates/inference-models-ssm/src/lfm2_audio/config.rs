use inference_models_speech::nemo::{NemoEncoderConfig, NemoPreprocessorConfig};

/// The published `Lfm2AudioForConditionalGeneration` config: NeMo's sections for the encoder, transformers' for LFM2.
#[derive(Clone, Debug, inference_json::FromJson)]
pub struct Lfm2AudioConfig {
    pub preprocessor: NemoPreprocessorConfig,
    pub encoder: NemoEncoderConfig,
    pub lfm: crate::lfm2::Config,
}
