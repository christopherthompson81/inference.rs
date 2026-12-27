//! Mage-VL, Mage-VL-Cowork and LLaVA-OneVision-2: a ViT that turns its patches in time, height and width, Qwen2-VL's
//! merger and Qwen3 on plain positions. A video is its frames, each an image that knows its index.

use inference_quant::ShardedVarBuilder;
use inference_tensor::Result;

use crate::{
    decoder::{CausalLm, DecoderSpec},
    media_inputs::image_prompt::PromptImage,
    model::NormalLoadingMetadata,
    paged_attention::AttentionImplementation,
    qwen3,
    utils::unvarbuilder::UnVarBuilder,
    vision::image_text::{ImageTextModel, ImageTextNames, ImageTower},
};

pub mod inputs_processor;
mod vision;

pub use vision::{MageVlTower, MageVlVisionConfig};

pub const MODEL: &str = "Mage-VL";
pub(crate) const TEXT: &str = "model.language_model";
pub(crate) const LM_HEAD: &str = "lm_head";
const TOWER: &str = "model.visual";
/// Mage-VL-Cowork's names, those of Transformers' first Qwen2-VL checkpoints.
pub(crate) const FLAT_TEXT: &str = "model";
const FLAT_TOWER: &str = "visual";

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct MageVlConfig {
    pub text_config: qwen3::Config,
    pub vision_config: MageVlVisionConfig,
    pub image_token_id: u32,
    pub video_token_id: u32,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// From a GGUF pair, which has no processor config.
    pub min_pixels: Option<usize>,
    pub max_pixels: Option<usize>,
}

impl MageVlConfig {
    pub fn is_tied(&self) -> bool {
        self.tie_word_embeddings || self.text_config.tie_word_embeddings
    }

    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        Ok(DecoderSpec {
            tie_word_embeddings: self.is_tied(),
            ..self.text_config.decoder_spec()?
        })
    }
}

struct Tower {
    name: &'static str,
    tower: MageVlTower,
}

impl ImageTower for Tower {
    fn encode(&self, image: &PromptImage) -> Result<inference_tensor::Tensor> {
        self.tower
            .forward(&image.pixels, image.grid.whole, image.frame)
    }

    fn residual_tensors(&self) -> Vec<(String, inference_tensor::Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp(self.name).extend(self.tower.residual_tensors());
        uvb.to_safetensors()
    }
}

pub fn load(
    cfg: &MageVlConfig,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<ImageTextModel> {
    let is_flat = vb.contains_tensor(&format!("{FLAT_TOWER}.{}", vision::PATCH_EMBEDDING));
    let (name, text_name) = match is_flat {
        true => (FLAT_TOWER, FLAT_TEXT),
        false => (TOWER, TEXT),
    };
    let tower_vb = vb
        .clone()
        .without_lora_registry()
        .set_device(normal_loading_metadata.real_device.clone());
    let tower = MageVlTower::new(&cfg.vision_config, tower_vb.pp(name))?;
    let text = CausalLm::new_inner(
        &cfg.decoder_spec()?,
        vb.pp(text_name),
        vb.pp(LM_HEAD),
        is_gptx,
        normal_loading_metadata,
        attention_mechanism,
    )?;
    let names = ImageTextNames {
        model: MODEL,
        text: text_name,
    };
    Ok(ImageTextModel::new(
        names,
        Box::new(Tower { name, tower }),
        text,
    ))
}
