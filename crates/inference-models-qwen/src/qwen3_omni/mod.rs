//! Qwen3-Omni's thinker (`Qwen3OmniMoeForConditionalGeneration`): Qwen3-VL-MoE's text stack, Qwen3-VL's vision tower with
//! deepstack mergers, and Qwen3-ASR's audio encoder.

pub mod config;
pub mod inputs_processor;

use inference_quant::ShardedVarBuilder;
use inference_tensor::{Device, Result, Tensor};

use crate::{
    decoder::CausalLm,
    model::NormalLoadingMetadata,
    omni::{LM_HEAD, TEXT, VISION_TOWER},
    paged_attention::AttentionImplementation,
    qwen3_asr::{audio::AudioEncoder, config::Layout as AudioLayout},
    utils::unvarbuilder::UnVarBuilder,
    vision::omni::{OmniClip, OmniModel, OmniNames, OmniTowers, inputs::OmniTokens},
    vision::qwen3_vl::Qwen3VLVisionModel,
};
use config::ThinkerConfig;

pub use config::Config;

pub const MODEL: &str = "Qwen3-Omni";

struct Towers {
    vision: Qwen3VLVisionModel,
    audio: AudioEncoder,
}

impl OmniTowers for Towers {
    fn see(&self, patches: &Tensor, grid: &Tensor) -> Result<Vec<Tensor>> {
        let (features, deepstack) = self.vision.forward(patches, grid)?;
        Ok(std::iter::once(features).chain(deepstack).collect())
    }

    fn hear(&self, clip: &OmniClip, device: &Device) -> Result<Tensor> {
        self.audio
            .forward(&clip.mel.to_device(device)?, clip.valid_frames)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        self.vision.fill_residual_tensors(&uvb.pp(VISION_TOWER));
        let mut tensors = uvb.to_safetensors();
        tensors.extend(self.audio.residual_tensors(AudioLayout::Original.tower()));
        tensors
    }
}

impl ThinkerConfig {
    pub(crate) fn tokens(&self) -> OmniTokens {
        OmniTokens {
            image: self.image_token_id,
            video: self.video_token_id,
            audio: self.audio_token_id,
            sound_ends: Some([self.audio_start_token_id, self.audio_end_token_id]),
        }
    }
}

pub fn thinker(
    cfg: &Config,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<OmniModel> {
    let thinker = &cfg.thinker_config;
    let device = normal_loading_metadata.real_device.clone();
    let tower_vb = vb
        .clone()
        .without_lora_registry()
        .set_device(device.clone());
    let towers = Towers {
        vision: Qwen3VLVisionModel::new(&thinker.vision_config, tower_vb.pp(VISION_TOWER))?,
        audio: AudioEncoder::new(
            &thinker.audio_config,
            tower_vb,
            AudioLayout::Original.tower(),
            &device,
        )?,
    };
    let mut text_config = thinker.text_config.clone();
    let quantization = cfg.quantization_config.as_ref();
    if let Some(quantization) = quantization.or(thinker.quantization_config.as_ref()) {
        text_config.quantization_config = Some(quantization.clone());
    }
    let spec = text_config.decoder_spec(thinker.tie_word_embeddings);
    let mut text = CausalLm::new_inner(
        &spec,
        vb.pp(TEXT),
        vb.pp(LM_HEAD),
        is_gptx,
        normal_loading_metadata,
        attention_mechanism,
    )?;
    text.load_decision_head(&spec, &vb)?;
    Ok(OmniModel::new(
        OmniNames {
            model: MODEL,
            text: TEXT,
        },
        thinker.tokens(),
        text,
        Box::new(towers),
    ))
}
