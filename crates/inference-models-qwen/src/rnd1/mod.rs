//! RND1 (30B-A3B) masked-diffusion text model (`RND1`).
//!
//! Qwen3-MoE backbone run bidirectionally.

use inference_quant::ShardedVarBuilder;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{CausalLm, DecoderSpec},
    masked_diffusion::{DenoisingSchedule, MaskedDiffusionLm, MaskedDiffusionSpec},
    model::NormalLoadingMetadata,
    paged_attention::AttentionImplementation,
    qwen3_moe, serde_default_fn,
};

pub const RND1_MASK_TOKEN_ID: u32 = 151_669;

const RND1_EOS_TOKEN_ID: u32 = 151_645;

serde_default_fn!(u32, default_mask_token_id, RND1_MASK_TOKEN_ID);
serde_default_fn!(u32, default_eos_token_id, RND1_EOS_TOKEN_ID);

#[derive(Debug, Clone, Default, Serialize, inference_json::FromJson)]
pub struct Rnd1Config {
    #[serde(flatten)]
    pub qwen3_moe: qwen3_moe::Config,
    #[serde(default = "default_mask_token_id")]
    pub mask_token_id: u32,
    #[serde(default)]
    pub shift_logits: Option<bool>,
    #[serde(default)]
    pub num_diffusion_steps: Option<usize>,
    #[serde(default = "default_eos_token_id")]
    pub eos_token_id: u32,
}

impl Rnd1Config {
    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        let mut spec = self.qwen3_moe.decoder_spec()?;
        spec.layer_windows = vec![None; self.qwen3_moe.num_hidden_layers];
        if let Some(moe) = spec.moe.as_mut() {
            moe.cuda_decode_graphs = false;
        }
        Ok(spec)
    }
}

/// The published decoder as the engine runs it.
pub fn load(
    cfg: &Rnd1Config,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<MaskedDiffusionLm> {
    let lm = CausalLm::new(
        &cfg.decoder_spec()?,
        vb,
        is_gptx,
        normal_loading_metadata,
        attention_mechanism,
    )?;
    Ok(MaskedDiffusionLm::new(
        lm,
        MaskedDiffusionSpec {
            mask_token_id: cfg.mask_token_id,
            shift_logits: cfg.shift_logits.unwrap_or(true),
            schedule: DenoisingSchedule::rnd1(cfg.num_diffusion_steps),
            closing_token: Some(cfg.eos_token_id),
        },
    ))
}
