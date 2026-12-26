//! InternVL 2.5, 3 and 3.5: InternViT over an image's tiles in front of Qwen2, Qwen3 or InternLM, from the published
//! repositories (`InternVLChatModel`) or Transformers' layout of them (`InternVLForConditionalGeneration`).

use inference_quant::ShardedVarBuilder;
use inference_tensor::Result;

use crate::{
    decoder::{CausalLm, internlm::Layout},
    model::NormalLoadingMetadata,
    paged_attention::AttentionImplementation,
    vision::image_text::{ImageTextModel, ImageTextNames},
};

mod config;
pub mod inputs_processor;
mod vision;

pub use config::{InternVlConfig, InternVlText};
pub use vision::InternVlTower;

pub const MODEL: &str = "InternVL";
const LANGUAGE_MODEL: &str = "language_model";
pub(crate) const TEXT: &str = "language_model.model";

impl InternVlText {
    pub(crate) fn lm_head(&self) -> &'static str {
        match self {
            Self::InternLm(_, Layout::InternLm2) => "language_model.output",
            _ => "language_model.lm_head",
        }
    }

    pub(crate) fn hidden_size(&self) -> usize {
        match self {
            Self::Qwen2(text) => text.hidden_size,
            Self::Qwen3(text) => text.hidden_size,
            Self::Qwen3Moe(text) => text.hidden_size,
            Self::InternLm(text, _) => text.hidden_size,
        }
    }

    fn load(
        &self,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<CausalLm> {
        let vb = vb.pp(LANGUAGE_MODEL);
        let spec = match self {
            Self::Qwen2(text) => text.decoder_spec()?,
            Self::Qwen3(text) => text.decoder_spec()?,
            Self::Qwen3Moe(text) => text.decoder_spec()?,
            Self::InternLm(text, layout) => {
                return text.load(
                    *layout,
                    vb,
                    is_gptx,
                    normal_loading_metadata,
                    attention_mechanism,
                );
            }
        };
        CausalLm::new(
            &spec,
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )
    }
}

pub fn load(
    cfg: &InternVlConfig,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<ImageTextModel> {
    let text = cfg.text()?;
    let tower_vb = vb
        .clone()
        .without_lora_registry()
        .set_device(normal_loading_metadata.real_device.clone());
    let tower = InternVlTower::new(cfg, text.hidden_size(), &tower_vb)?;
    let text = text.load(vb, is_gptx, normal_loading_metadata, attention_mechanism)?;
    let names = ImageTextNames {
        model: MODEL,
        text: TEXT,
    };
    Ok(ImageTextModel::new(names, Box::new(tower), text))
}
