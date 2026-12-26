//! LightOnOCR (`LightOnOCRForConditionalGeneration`): Pixtral's tower and Mistral 3's projector in front of Qwen3.

use inference_quant::ShardedVarBuilder;
use inference_tensor::Result;

use crate::{
    decoder::{CausalLm, DecoderSpec},
    layers::Activation,
    model::NormalLoadingMetadata,
    paged_attention::AttentionImplementation,
    qwen3, serde_default_fn,
    vision::{
        image_text::{ImageTextModel, ImageTextNames},
        mistral3::{Mistral3ProjectorConfig, Mistral3VisionConfig},
        pixtral::{PixtralImagePrompt, PixtralNames, PixtralResize, PixtralTower},
    },
};

const MODEL: &str = "LightOnOCR";
pub(crate) const TEXT: &str = "model.language_model";
pub(crate) const LM_HEAD: &str = "lm_head";
const NAMES: PixtralNames = PixtralNames {
    tower: "model.vision_encoder",
    projector: Some("model.vision_projection"),
};

serde_default_fn!(usize, default_spatial_merge_size, 2);
serde_default_fn!(Activation, default_projector_act, Activation::Gelu);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct LightOnOcrConfig {
    pub text_config: qwen3::Config,
    pub vision_config: Mistral3VisionConfig,
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: usize,
    #[serde(default = "default_projector_act")]
    pub projector_hidden_act: Activation,
    #[serde(default)]
    pub multimodal_projector_bias: bool,
    pub image_token_id: u32,
}

impl LightOnOcrConfig {
    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        self.text_config.decoder_spec()
    }

    pub(crate) fn projector(&self) -> Mistral3ProjectorConfig {
        Mistral3ProjectorConfig {
            vision_hidden_size: self.vision_config.hidden_size,
            text_hidden_size: self.text_config.hidden_size,
            rms_norm_eps: self.text_config.rms_norm_eps,
            projector_bias: self.multimodal_projector_bias,
            projector_hidden_act: self.projector_hidden_act,
            spatial_merge_size: self.spatial_merge_size,
            patch_size: self.vision_config.patch_size,
        }
    }

    pub fn image_prompt(&self) -> PixtralImagePrompt {
        PixtralImagePrompt {
            model: MODEL,
            image_token: self.image_token_id,
            patch_size: self.vision_config.patch_size,
            merge_size: self.spatial_merge_size,
            image_size: self.vision_config.image_size,
            whole_merges: false,
            rows: None,
            resize: PixtralResize::Pillow,
        }
    }
}

pub fn load(
    cfg: &LightOnOcrConfig,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<ImageTextModel> {
    let tower = PixtralTower::load(
        NAMES,
        &cfg.vision_config,
        &cfg.projector(),
        &vb,
        &normal_loading_metadata,
    )?;
    let text = CausalLm::new_inner(
        &cfg.decoder_spec()?,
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
