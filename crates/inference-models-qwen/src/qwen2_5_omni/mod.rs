//! Qwen2.5-Omni's thinker (`Qwen2_5OmniModel`): Qwen2.5-VL's text and vision stacks under `thinker.`, and a Whisper-style
//! audio encoder.

pub mod audio;
pub mod config;
pub mod inputs_processor;

use inference_quant::ShardedVarBuilder;
use inference_tensor::{Device, Result, Tensor};

use crate::{
    decoder::CausalLm,
    model::NormalLoadingMetadata,
    omni::{AUDIO_TOWER, LM_HEAD, TEXT, VISION_TOWER},
    paged_attention::AttentionImplementation,
    utils::unvarbuilder::UnVarBuilder,
    vision::omni::{OmniClip, OmniModel, OmniNames, OmniTowers, inputs::OmniTokens},
    vision::qwen2_5_vl::Qwen2_5VLVisionModel,
};
use audio::AudioEncoder;
use config::ThinkerConfig;

pub use config::Config;

pub const MODEL: &str = "Qwen2.5-Omni";

struct Towers {
    vision: Qwen2_5VLVisionModel,
    audio: AudioEncoder,
}

impl OmniTowers for Towers {
    fn see(&self, patches: &Tensor, grid: &Tensor) -> Result<Vec<Tensor>> {
        Ok(vec![self.vision.forward(patches, grid)?])
    }

    fn hear(&self, clip: &OmniClip, device: &Device) -> Result<Tensor> {
        self.audio.forward(&clip.mel.to_device(device)?)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp(VISION_TOWER).extend(self.vision.residual_tensors());
        self.audio.residual_tensors(&uvb.pp(AUDIO_TOWER));
        uvb.to_safetensors()
    }
}

impl ThinkerConfig {
    pub(crate) fn tokens(&self) -> OmniTokens {
        OmniTokens {
            image: self.image_token_id,
            video: self.video_token_id,
            audio: self.audio_token_id,
            audio_start: self.audio_start_token_id,
            audio_end: self.audio_end_token_id,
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
    let tower_vb = vb.clone().without_lora_registry().set_device(device);
    let towers = Towers {
        vision: Qwen2_5VLVisionModel::new(
            &thinker.vision_config,
            tower_vb.pp(VISION_TOWER),
            &normal_loading_metadata.mapper.get_comm_for(0)?,
        )?,
        audio: AudioEncoder::new(&thinker.audio_config, tower_vb.pp(AUDIO_TOWER))?,
    };
    let quantization = &thinker.quantization_config;
    let vl_cfg = thinker.text_config.qwen_vl_config(
        thinker.vision_config.clone(),
        thinker.image_token_id,
        thinker.video_token_id,
        thinker.tie_word_embeddings,
        cfg.quantization_config
            .clone()
            .or_else(|| quantization.clone()),
    );
    let text = CausalLm::new_inner(
        &vl_cfg.decoder_spec()?,
        vb.pp(TEXT),
        vb.pp(LM_HEAD),
        is_gptx,
        normal_loading_metadata,
        attention_mechanism,
    )?;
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
