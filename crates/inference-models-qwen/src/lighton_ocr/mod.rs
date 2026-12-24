//! LightOnOCR (`LightOnOCRForConditionalGeneration`): Pixtral's tower and Mistral 3's projector in front of Qwen3.

use inference_quant::ShardedVarBuilder;
use inference_tensor::{DType, Result, Tensor};

use crate::{
    decoder::{CausalLm, DecoderSpec},
    layers::Activation,
    media_inputs::image_prompt::PromptImage,
    model::NormalLoadingMetadata,
    paged_attention::AttentionImplementation,
    qwen3, serde_default_fn,
    utils::unvarbuilder::UnVarBuilder,
    vision::{
        image_text::{ImageTextModel, ImageTextNames, ImageTower},
        mistral3::{
            Mistral3Projector, Mistral3ProjectorConfig, Mistral3VisionConfig, Mistral3VisionModel,
        },
    },
};

pub mod inputs_processor;

pub const MODEL: &str = "LightOnOCR";
pub(crate) const TEXT: &str = "model.language_model";
pub(crate) const LM_HEAD: &str = "lm_head";
const TOWER: &str = "model.vision_encoder";
const PROJECTOR: &str = "model.vision_projection";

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
    pub fn decoder_spec(&self) -> DecoderSpec {
        self.text_config.decoder_spec()
    }
}

struct PixtralTower {
    encoder: Mistral3VisionModel,
    projector: Mistral3Projector,
    dtype: DType,
}

impl ImageTower for PixtralTower {
    fn encode(&self, image: &PromptImage) -> Result<Tensor> {
        let (_, height, width) = image.pixels.dims3()?;
        let pixels = image
            .pixels
            .unsqueeze(0)?
            .to_device(self.encoder.device())?
            .to_dtype(self.dtype)?;
        let features = self.encoder.forward_image(&pixels)?.squeeze(0)?;
        let size = |side| u32::try_from(side).map_err(inference_tensor::Error::wrap);
        self.projector
            .forward(&features, vec![(size(height)?, size(width)?)])
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp(TOWER).extend(self.encoder.residual_tensors());
        uvb.pp(PROJECTOR).extend(self.projector.residual_tensors());
        uvb.to_safetensors()
    }
}

pub fn load(
    cfg: &LightOnOcrConfig,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<ImageTextModel> {
    let tower_vb = vb
        .clone()
        .without_lora_registry()
        .set_device(normal_loading_metadata.real_device.clone());
    let projector = Mistral3ProjectorConfig {
        vision_hidden_size: cfg.vision_config.hidden_size,
        text_hidden_size: cfg.text_config.hidden_size,
        rms_norm_eps: cfg.text_config.rms_norm_eps,
        projector_bias: cfg.multimodal_projector_bias,
        projector_hidden_act: cfg.projector_hidden_act,
        spatial_merge_size: cfg.spatial_merge_size,
        patch_size: cfg.vision_config.patch_size,
    };
    let tower = PixtralTower {
        encoder: Mistral3VisionModel::new(
            &cfg.vision_config,
            tower_vb.pp(TOWER),
            &normal_loading_metadata,
        )?,
        projector: Mistral3Projector::new(&projector, tower_vb.pp(PROJECTOR))?,
        dtype: tower_vb.dtype(),
    };
    let text = CausalLm::new_inner(
        &cfg.decoder_spec(),
        vb.pp(TEXT),
        vb.pp(LM_HEAD),
        is_gptx,
        normal_loading_metadata,
        attention_mechanism,
    )?;
    let names = ImageTextNames {
        model: MODEL,
        text: TEXT,
        image_token: cfg.image_token_id,
    };
    Ok(ImageTextModel::new(names, Box::new(tower), text))
}
