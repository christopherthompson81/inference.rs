//! Command A Vision and Command A Plus (`Cohere2VisionForConditionalGeneration`): SigLIP over an image's tiles, a pixel
//! shuffle and a SwiGLU projector in front of Cohere 2, dense or MoE.

use inference_nn::vision::{
    image_text::{ImageTextModel, ImageTextNames, ImageTower},
    siglip::{SiglipVisionConfig, SiglipVisionTransformer},
};
use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{Linear, Module};
use inference_tensor::{D, DType, Device, Result, Tensor};

use crate::{
    attention::AttentionMask, decoder::CausalLm, layers::linear,
    media_inputs::image_prompt::PromptImage, model::NormalLoadingMetadata,
    paged_attention::AttentionImplementation, serde_default_fn, utils::unvarbuilder::UnVarBuilder,
};

use super::{CohereConfig, Generation};

pub(crate) const MODEL: &str = "Command A Vision";
pub(crate) const TEXT: &str = "model.language_model";
pub(crate) const LM_HEAD: &str = "lm_head";
const TOWER: &str = "model.vision_tower.vision_model";
const PROJECTOR: [&str; 2] = [
    "model.multi_modal_projector.linear_1",
    "model.multi_modal_projector.linear_2",
];
const SWIGLU_HALVES: usize = 2;

serde_default_fn!(usize, default_downsample_factor, 2);
serde_default_fn!(usize, default_alignment, 36_864);
serde_default_fn!(usize, default_max_tiles, 12);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Cohere2VisionConfig {
    pub text_config: CohereConfig,
    pub vision_config: SiglipVisionConfig,
    #[serde(default = "default_downsample_factor")]
    pub downsample_factor: usize,
    #[serde(default = "default_alignment")]
    pub alignment_intermediate_size: usize,
    #[serde(default = "default_max_tiles")]
    pub max_splits_per_img: usize,
    pub image_token_id: u32,
}

impl Cohere2VisionConfig {
    fn merged_size(&self) -> usize {
        self.vision_config.hidden_size * self.downsample_factor.pow(2)
    }

    pub fn tokens_per_tile(&self) -> usize {
        let side = self.vision_config.image_size / self.vision_config.patch_size;
        (side / self.downsample_factor).pow(2)
    }

    /// The weights of the tower and its projector.
    pub fn tower_elems(&self) -> usize {
        let align = self.alignment_intermediate_size;
        let text = self.text_config.hidden_size;
        self.vision_config.weight_elems()
            + (self.merged_size() + 1) * align
            + (align / SWIGLU_HALVES + 1) * text
    }

    /// The scores and features of an image's tiles, which run as one batch with a thumbnail.
    pub fn tower_act_elems(&self) -> usize {
        let vision = &self.vision_config;
        let patches = (vision.image_size / vision.patch_size).pow(2);
        let scores = vision.num_attention_heads * patches * patches;
        (self.max_splits_per_img + 1) * scores.max(patches * vision.intermediate_size)
    }
}

pub struct Cohere2Tower {
    siglip: SiglipVisionTransformer,
    projector: [Linear; 2],
    merge: usize,
    device: Device,
}

impl Cohere2Tower {
    fn new(cfg: &Cohere2VisionConfig, vb: &ShardedVarBuilder) -> Result<Self> {
        let align = cfg.alignment_intermediate_size;
        let [first, second] = PROJECTOR.map(|name| vb.pp(name));
        let text = cfg.text_config.hidden_size;
        Ok(Self {
            siglip: SiglipVisionTransformer::new(&cfg.vision_config, vb.pp(TOWER))?,
            projector: [
                linear(cfg.merged_size(), align, first)?,
                linear(align / SWIGLU_HALVES, text, second)?,
            ],
            merge: cfg.downsample_factor,
            device: vb.device().clone(),
        })
    }
}

impl ImageTower for Cohere2Tower {
    fn encode(&self, image: &PromptImage) -> Result<Tensor> {
        let dtype: DType = self.siglip.dtype();
        let pixels = image.pixels.to_device(&self.device)?.to_dtype(dtype)?;
        let xs = self.siglip.forward(&pixels, &AttentionMask::None, None)?;
        let (tiles, patches, hidden) = xs.dims3()?;
        let (side, merge) = (patches.isqrt(), self.merge);
        let merged = xs
            .reshape((tiles, side / merge, merge, side / merge, merge, hidden))?
            .permute((0, 1, 3, 2, 4, 5))?
            .reshape(((), merge * merge * hidden))?;
        let [first, second] = &self.projector;
        let halves = first.forward(&merged)?.chunk(SWIGLU_HALVES, D::Minus1)?;
        second.forward(&(&halves[0] * halves[1].silu()?)?)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp(TOWER).extend(self.siglip.residual_tensors());
        for (name, linear) in PROJECTOR.into_iter().zip(&self.projector) {
            uvb.pp(name).add(linear);
        }
        uvb.to_safetensors()
    }
}

pub fn load(
    cfg: &Cohere2VisionConfig,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<ImageTextModel> {
    let tower_vb = vb
        .clone()
        .without_lora_registry()
        .set_device(normal_loading_metadata.real_device.clone());
    let tower = Cohere2Tower::new(cfg, &tower_vb)?;
    let text = CausalLm::new_inner(
        &cfg.text_config.decoder_spec(Generation::Two)?,
        vb.pp(TEXT),
        vb.pp(LM_HEAD),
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
