//! Dream (7B) masked-diffusion text model (`DreamModel`).
//!
//! Uses a Qwen2.5-7B backbone run bidirectionally with AR-shifted logits
//! (`shift_logits = true`, position `i - 1` predicts token `i`).

use inference_quant::ShardedVarBuilder;
use inference_tensor::Result;

use crate::{
    decoder::CausalLm,
    masked_diffusion::{MaskedDiffusionLm, MaskedDiffusionSpec},
    model::NormalLoadingMetadata,
    paged_attention::AttentionImplementation,
    qwen2, serde_default_fn,
};

pub const DREAM_MASK_TOKEN_ID: u32 = 151_666;

serde_default_fn!(u32, default_mask_token_id, DREAM_MASK_TOKEN_ID);

#[derive(Debug, Clone, inference_json::FromJson, serde::Serialize)]
pub struct DreamConfig {
    #[serde(flatten)]
    pub qwen2: qwen2::Config,
    #[serde(default = "default_mask_token_id")]
    pub mask_token_id: u32,
    #[serde(default)]
    pub shift_logits: Option<bool>,
}

impl DreamConfig {
    pub fn decoder_spec(&self) -> Result<crate::decoder::DecoderSpec> {
        self.qwen2.decoder_spec()
    }
}

pub struct DreamModel(pub MaskedDiffusionLm);

impl DreamModel {
    pub fn new(
        cfg: &DreamConfig,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let spec = cfg.decoder_spec()?;
        let lm = CausalLm::new(
            &spec,
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?;
        Ok(Self(MaskedDiffusionLm::new(
            lm,
            MaskedDiffusionSpec {
                mask_token_id: cfg.mask_token_id,
                shift_logits: cfg.shift_logits.unwrap_or(true),
            },
        )))
    }
}

impl std::ops::Deref for DreamModel {
    type Target = MaskedDiffusionLm;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for DreamModel {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}
