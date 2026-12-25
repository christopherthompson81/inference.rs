//! dots.ocr (`DotsOCRForCausalLM`): the dots tower in front of Qwen2.

use inference_quant::ShardedVarBuilder;
use inference_tensor::{Result, Tensor};

use crate::{
    decoder::CausalLm,
    media_inputs::image_prompt::PromptImage,
    model::NormalLoadingMetadata,
    paged_attention::AttentionImplementation,
    qwen2,
    utils::unvarbuilder::UnVarBuilder,
    vision::{
        dots::{DotsTower, DotsTowerNames, DotsVisionConfig},
        image_text::{ImageTextModel, ImageTextNames, ImageTower},
    },
};

pub mod inputs_processor;

pub const MODEL: &str = "dots.ocr";
pub(crate) const TEXT: &str = "model";
pub(crate) const LM_HEAD: &str = "lm_head";
const TOWER: &str = "vision_tower";

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct DotsOcrConfig {
    pub image_token_id: u32,
    pub vision_config: DotsVisionConfig,
    /// From a GGUF pair, which has no processor config.
    pub min_pixels: Option<usize>,
    pub max_pixels: Option<usize>,
    #[serde(flatten)]
    pub text_config: qwen2::Config,
}

struct Tower(DotsTower);

impl ImageTower for Tower {
    fn encode(&self, image: &PromptImage) -> Result<Tensor> {
        self.0.forward(&image.pixels, image.grid.whole)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp(TOWER).extend(self.0.residual_tensors());
        uvb.to_safetensors()
    }
}

pub fn load(
    cfg: &DotsOcrConfig,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<ImageTextModel> {
    let tower_vb = vb
        .clone()
        .without_lora_registry()
        .set_device(normal_loading_metadata.real_device.clone());
    let tower = Tower(DotsTower::new(
        DotsTowerNames::OCR,
        &cfg.vision_config,
        tower_vb.pp(TOWER),
    )?);
    let text = CausalLm::new(
        &cfg.text_config.decoder_spec()?,
        vb,
        is_gptx,
        normal_loading_metadata,
        attention_mechanism,
    )?;
    let names = ImageTextNames {
        model: MODEL,
        text: TEXT,
    };
    Ok(ImageTextModel::new(names, Box::new(tower), text))
}
