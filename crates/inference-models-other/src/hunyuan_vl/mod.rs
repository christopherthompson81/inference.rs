//! HunyuanVL and HunyuanOCR (`HunYuanVLForConditionalGeneration`): a plain ViT in front of the dense HunYuan decoder,
//! whose heads turn by a token's position and by its column, row and image.

use inference_drafters::host::attach_to_decoder;
use inference_nn::vision::image_text::{ImageTextModel, ImageTextNames};
use inference_quant::ShardedVarBuilder;
use inference_tensor::Result;

use crate::{
    decoder::{CausalLm, DecoderSpec, RopeKind},
    hunyuan_v1_dense,
    model::NormalLoadingMetadata,
    paged_attention::AttentionImplementation,
};

pub mod inputs_processor;
mod vision;

pub use vision::HunyuanVisionConfig;

pub const MODEL: &str = "HunyuanVL";
pub(crate) const TEXT: &str = "model";
pub(crate) const LM_HEAD: &str = "lm_head";
/// The last position planes: an image token's column, its row and its image.
const IMAGE_PLANES: usize = 3;

#[derive(Debug, Clone, inference_json::FromJson)]
struct Published {
    image_token_id: u32,
    vision_config: HunyuanVisionConfig,
    /// Version 1.0 has these fields beside `vision_config`.
    text_config: Option<hunyuan_v1_dense::Config>,
}

#[derive(Debug, Clone)]
pub struct HunyuanVlConfig {
    pub image_token: u32,
    pub vision: HunyuanVisionConfig,
    pub text: DecoderSpec,
    /// Half the features of a head that each position plane turns.
    pub sections: Vec<usize>,
}

impl HunyuanVlConfig {
    pub fn read(config: &str) -> Result<Self> {
        let Published {
            image_token_id,
            vision_config,
            text_config,
        } = serde_json::from_str(config).map_err(inference_tensor::Error::wrap)?;
        let text = match text_config {
            Some(text) => text,
            None => serde_json::from_str(config).map_err(inference_tensor::Error::wrap)?,
        };
        let sections = text
            .rope_scaling
            .as_ref()
            .and_then(|scaling| scaling.xdrope_section.clone())
            .filter(|sections| sections.len() >= IMAGE_PLANES);
        let Some(sections) = sections else {
            inference_tensor::bail!("{MODEL} needs an `xdrope_section` for every position plane")
        };
        #[allow(clippy::cast_possible_truncation)]
        let rope = RopeKind::MRope {
            theta: text.effective_rope_theta()? as f32,
            sections: sections.clone(),
            interleaved: false,
            rotary_dim: None,
            is_gpt_neox: Some(true),
        };
        Ok(Self {
            image_token: image_token_id,
            vision: vision_config,
            text: DecoderSpec {
                rope,
                ..text.decoder_spec()?
            },
            sections,
        })
    }
}

pub fn load(
    cfg: &HunyuanVlConfig,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<ImageTextModel> {
    let tower_vb = vb
        .clone()
        .without_lora_registry()
        .set_device(normal_loading_metadata.real_device.clone());
    let tower = vision::HunyuanTower::new(&cfg.vision, cfg.text.hidden_size, &tower_vb)?;
    let serving_capacity = normal_loading_metadata
        .paged_kv
        .and_then(|layout| layout.serving_capacity);
    let text = CausalLm::new(
        &cfg.text,
        vb,
        is_gptx,
        normal_loading_metadata,
        attention_mechanism,
    )?
    .with_external_drafters(attach_to_decoder, serving_capacity);
    let names = ImageTextNames {
        model: MODEL,
        text: TEXT,
    };
    Ok(ImageTextModel::new(names, Box::new(tower), text)
        .with_counted_position_planes(cfg.sections.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn version_1_0_has_the_text_fields_at_the_root() {
        let vision = json!({
            "hidden_act": "gelu", "hidden_size": 1152, "intermediate_size": 4304, "max_image_size": 2048,
            "num_attention_heads": 16, "num_hidden_layers": 27, "patch_size": 16, "spatial_merge_size": 2,
        });
        let text = json!({
            "head_dim": 128, "hidden_act": "silu", "hidden_size": 1024, "intermediate_size": 3584,
            "max_position_embeddings": 32768, "num_attention_heads": 16, "num_hidden_layers": 24,
            "num_key_value_heads": 8, "rms_norm_eps": 1e-05, "rope_theta": 10000.0, "tie_word_embeddings": true,
            "rope_scaling": {"alpha": 1000.0, "factor": 1.0, "type": "xdrope", "xdrope_section": [16, 16, 16, 16]},
            "use_qk_norm": true, "vocab_size": 120818,
        });
        let nested =
            json!({"image_token_id": 120120, "vision_config": vision, "text_config": text});
        let mut flat = text;
        flat["image_token_id"] = json!(120120);
        flat["vision_config"] = vision;
        let [nested, flat] =
            [nested, flat].map(|config| HunyuanVlConfig::read(&config.to_string()).unwrap());
        assert_eq!(format!("{nested:?}"), format!("{flat:?}"));
        assert_eq!(flat.sections, [16; 4]);
    }
}
