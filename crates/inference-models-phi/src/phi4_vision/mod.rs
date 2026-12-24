//! Phi-4-reasoning-vision (`Phi4ForCausalLMV`): SigLIP 2 NaFlex before its last layer, two linears, and Phi-3's decoder.
//! <https://huggingface.co/microsoft/Phi-4-reasoning-vision-15B/blob/main/modeling_phi4_visionr.py>

use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{Linear, Module};
use inference_tensor::{Result, Tensor};

use crate::{
    decoder::CausalLm,
    layers::linear,
    media_inputs::image_prompt::PromptImage,
    model::NormalLoadingMetadata,
    paged_attention::AttentionImplementation,
    utils::unvarbuilder::UnVarBuilder,
    vision::{
        image_text::{ImageTextModel, ImageTextNames, ImageTower},
        siglip2::Siglip2NaflexModel,
    },
};

mod config;
pub mod inputs_processor;

pub use config::{Phi4VisionConfig, SKIPPED_LAYERS};

pub const MODEL: &str = "Phi-4-reasoning-vision";
pub(crate) const TEXT: &str = "model";
const TOWER: &str = "vision_tower.vision_tower.vision_model";
const PROJECTOR: &str = "mm_projector";

struct Phi4VisionTower {
    tower: Siglip2NaflexModel,
    projector: [Linear; 2],
}

impl Phi4VisionTower {
    fn new(cfg: &Phi4VisionConfig, vb: &ShardedVarBuilder) -> Result<Self> {
        let (tower, hidden) = (cfg.tower(), cfg.text.hidden_size);
        let projector = vb.pp(PROJECTOR);
        Ok(Self {
            tower: Siglip2NaflexModel::without_last(&tower, SKIPPED_LAYERS, vb.pp(TOWER))?,
            projector: [
                linear(tower.hidden_size, hidden, projector.pp("0"))?,
                linear(hidden, hidden, projector.pp("2"))?,
            ],
        })
    }
}

impl ImageTower for Phi4VisionTower {
    fn encode(&self, image: &PromptImage) -> Result<Tensor> {
        let [first, second] = &self.projector;
        let patches = image
            .pixels
            .to_device(first.weight().device())?
            .unsqueeze(0)?;
        let xs = self.tower.forward(&patches, None, &[image.grid.whole])?;
        second.forward(&first.forward(&xs)?.gelu_erf()?)?.squeeze(0)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let model = uvb.pp(TEXT);
        model.pp(TOWER).extend(self.tower.residual_tensors());
        for (name, linear) in ["0", "2"].iter().zip(&self.projector) {
            model.pp(PROJECTOR).pp(name).add(linear);
        }
        uvb.to_safetensors()
    }
}

pub fn load(
    cfg: &Phi4VisionConfig,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<ImageTextModel> {
    let tower_vb = vb
        .pp(TEXT)
        .without_lora_registry()
        .set_device(normal_loading_metadata.real_device.clone());
    let tower = Phi4VisionTower::new(cfg, &tower_vb)?;
    let text = CausalLm::new(
        &cfg.text.decoder_spec(),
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
