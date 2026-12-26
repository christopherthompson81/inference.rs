//! Mistral Small 4 (`Mistral3ForConditionalGeneration` over a `mistral4` text config): Pixtral's tower and Mistral 3's
//! projector in front of [`Mistral4`](super::Mistral4).

use inference_quant::{QuantizedConfig, ShardedVarBuilder};
use inference_tensor::Result;

use crate::{
    deepseek_family::{MlaAttention, MoeOrMlp, new_family_model},
    layers::Activation,
    model::NormalLoadingMetadata,
    paged_attention::AttentionImplementation,
    vision::{
        image_text::{ImageTextModel, ImageTextNames},
        mistral3::{Mistral3ProjectorConfig, Mistral3VisionConfig},
        pixtral::{PixtralImagePrompt, PixtralNames, PixtralResize, PixtralTower, RowTokens},
    },
};

use super::{Mistral4, config::Mistral4Config};

const MODEL: &str = "Mistral Small 4";
const LANGUAGE_MODEL: &str = "language_model";
pub(crate) const TEXT: &str = "language_model.model";
pub(crate) const LM_HEAD: &str = "language_model.lm_head";
const NAMES: PixtralNames = PixtralNames {
    tower: "vision_tower",
    projector: Some("multi_modal_projector"),
};
const LAST_LAYER: isize = -1;
const ROWS: RowTokens = RowTokens {
    row: "[IMG_BREAK]",
    image: "[IMG_END]",
};

#[derive(inference_json::FromJson, Debug, Clone)]
pub struct MistralSmall4Config {
    pub image_token_index: u32,
    pub multimodal_projector_bias: bool,
    pub projector_hidden_act: Activation,
    pub spatial_merge_size: usize,
    /// The published file takes the tower's last layer, the one the tower computes.
    pub vision_feature_layer: isize,
    pub text_config: Mistral4Config,
    pub vision_config: Mistral3VisionConfig,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl MistralSmall4Config {
    /// The text config with the quantization the whole model shares.
    fn text(&self) -> Mistral4Config {
        let mut text = self.text_config.clone();
        text.quantization_config = text
            .quantization_config
            .or_else(|| self.quantization_config.clone());
        text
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
            image_token: self.image_token_index,
            patch_size: self.vision_config.patch_size,
            merge_size: self.spatial_merge_size,
            image_size: self.vision_config.image_size,
            whole_merges: true,
            rows: Some(ROWS),
            resize: PixtralResize::Pillow,
        }
    }
}

pub fn load(
    cfg: &MistralSmall4Config,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<ImageTextModel<MlaAttention, MoeOrMlp>> {
    if cfg.vision_feature_layer != LAST_LAYER {
        inference_tensor::bail!(
            "{MODEL} reads its tower's last layer, not layer {}",
            cfg.vision_feature_layer
        );
    }
    let tower = PixtralTower::load(
        NAMES,
        &cfg.vision_config,
        &cfg.projector(),
        &vb,
        &normal_loading_metadata,
    )?;
    let text: Mistral4 = new_family_model(
        &cfg.text().family(),
        vb.pp(LANGUAGE_MODEL),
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
