//! Tencent Hy4-flash multimodal (`HYV4FlashForConditionalGeneration`): SigLIP-shaped ViT +
//! `rmsnorm_mlp_adapter` Conv2d projector with per-row `image_newline` feeding the Hy4-flash
//! hybrid sparse/SWA MLA + iHC + Engram decoder with interleaved 3D M-RoPE.

pub mod inputs_processor;
mod vision;

use inference_nn::vision::image_text::{ImageTextModel, ImageTextNames};
use inference_quant::ShardedVarBuilder;
use inference_tensor::Result;

use crate::{
    deepseek_family::{MlaAttention, MoeOrMlp},
    hy4_flash,
    model::NormalLoadingMetadata,
    paged_attention::AttentionImplementation,
};

pub use vision::Hy4FlashVisionConfig;

pub const MODEL: &str = "Hy4-flash";
pub(crate) const TEXT: &str = "model";

#[derive(Debug, Clone, inference_json::FromJson)]
struct Published {
    image_token_id: u32,
    #[serde(default)]
    image_start_token_id: Option<u32>,
    #[serde(default)]
    image_end_token_id: Option<u32>,
    vision_config: Hy4FlashVisionConfig,
}

#[derive(Debug, Clone)]
pub struct Hy4FlashVlConfig {
    pub image_token: u32,
    pub image_start_token: Option<u32>,
    pub image_end_token: Option<u32>,
    pub vision: Hy4FlashVisionConfig,
    pub text: hy4_flash::Config,
}

impl Hy4FlashVlConfig {
    pub fn read(config: &str) -> Result<Self> {
        let Published {
            image_token_id,
            image_start_token_id,
            image_end_token_id,
            vision_config,
        } = serde_json::from_str(config).map_err(inference_tensor::Error::wrap)?;
        let mut text =
            hy4_flash::Config::from_json(config).map_err(inference_tensor::Error::wrap)?;
        text.image_token_id = Some(image_token_id);
        Ok(Self {
            image_token: image_token_id,
            image_start_token: image_start_token_id,
            image_end_token: image_end_token_id,
            vision: vision_config,
            text,
        })
    }
}

pub fn load(
    cfg: &Hy4FlashVlConfig,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<ImageTextModel<MlaAttention, MoeOrMlp>> {
    let tower_vb = vb
        .clone()
        .without_lora_registry()
        .set_device(normal_loading_metadata.real_device.clone());
    let tower = vision::Hy4FlashTower::new(&cfg.vision, cfg.text.hidden_size, &tower_vb)?;
    let text = hy4_flash::load_text_model(
        &cfg.text,
        vb,
        is_gptx,
        normal_loading_metadata,
        attention_mechanism,
    )?;
    let names = ImageTextNames {
        model: MODEL,
        text: TEXT,
    };
    let planes = if cfg.text.mrope_sections()?.is_some() {
        3
    } else {
        0
    };
    Ok(ImageTextModel::new(names, Box::new(tower), text).with_counted_position_planes(planes))
}
