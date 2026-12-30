//! dots3-note with its eyes and ears: the text decoder behind the dots tower and an audio encoder, every token of a prompt
//! counted.

use inference_quant::ShardedVarBuilder;
use inference_tensor::{Device, Result, Tensor};
use inference_vision::PilFilter;

use crate::{
    deepseek_family::{MlaAttention, MoeOrMlp, new_family_model},
    media_inputs::{
        image_prompt::PixelDefaults,
        preprocessor_config::PreProcessorConfig,
        vision_common::{OPENAI_CLIP_MEAN, OPENAI_CLIP_STD},
    },
    model::NormalLoadingMetadata,
    paged_attention::AttentionImplementation,
    serde_default_fn,
    utils::unvarbuilder::UnVarBuilder,
    vision::{
        dots::{DotsTower, DotsTowerNames, DotsVisionConfig},
        omni::{
            OmniClip, OmniModel, OmniNames, OmniTowers,
            inputs::{
                MediaPositions, OmniInputsProcessor, OmniPixels, OmniSpec, OmniTokens, PatchShape,
                PixelLimits, VideoPixels, VideoPrompt,
            },
        },
    },
};

pub use super::audio::{Dots3NoteAudio, Dots3NoteAudioConfig};
use super::{Dots3NoteConfig, audio::SAMPLE_RATE};

pub(crate) const MODEL: &str = "dots3-note";
pub(crate) const TEXT: &str = "model";
pub(crate) const LM_HEAD: &str = "lm_head";
pub const SPECIAL_TOKENS: &[&str] = &["<|imgpad|>", "<|audio_comp_pad|>"];
pub const IMAGE_PLACEHOLDER: &str = "<|img|><|imgpad|><|endofimg|>";
const VISION_TOWER: &str = "vision_encoder";
const AUDIO_TOWER: &str = "audio_encoder";
const MIN_PIXELS: usize = 3136;
const MAX_PIXELS: usize = 1_016_064;

// the published config names no token
serde_default_fn!(u32, image_token_id, 151_660);
serde_default_fn!(u32, video_token_id, 151_680);
serde_default_fn!(u32, audio_token_id, 151_720);

/// What `config.json` says beside the text decoder.
#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Dots3NoteMediaConfig {
    pub vision_config: DotsVisionConfig,
    pub audio_config: Dots3NoteAudioConfig,
    #[serde(default = "image_token_id")]
    pub image_token_id: u32,
    #[serde(default = "video_token_id")]
    pub video_token_id: u32,
    #[serde(default = "audio_token_id")]
    pub audio_token_id: u32,
    /// From a GGUF pair, which has no processor config.
    pub min_pixels: Option<usize>,
    pub max_pixels: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct Dots3NoteMmConfig {
    pub text: Dots3NoteConfig,
    pub media: Dots3NoteMediaConfig,
}

impl Dots3NoteMmConfig {
    pub fn from_json(config: &str) -> serde_json::Result<Self> {
        Ok(Self {
            text: Dots3NoteConfig::from_json(config)?,
            media: Dots3NoteMediaConfig::from_json(config)?,
        })
    }

    pub(crate) fn tower_elems(&self) -> usize {
        self.media.vision_config.weight_elems() + self.media.audio_config.weight_elems()
    }

    pub(crate) fn tower_act_elems(&self) -> usize {
        let vision = &self.media.vision_config;
        let pixels = self.media.max_pixels.unwrap_or(MAX_PIXELS);
        let seen = pixels / vision.patch_size.pow(2) * vision.intermediate_size;
        seen.max(self.media.audio_config.act_elems())
    }

    fn tokens(&self) -> OmniTokens {
        OmniTokens {
            image: self.media.image_token_id,
            video: self.media.video_token_id,
            audio: self.media.audio_token_id,
            sound_ends: None,
        }
    }
}

struct Towers {
    vision: DotsTower,
    audio: Dots3NoteAudio,
}

impl OmniTowers for Towers {
    fn see(&self, patches: &Tensor, grid: &Tensor) -> Result<Vec<Tensor>> {
        let grid = grid.flatten_all()?.to_vec1::<u32>()?;
        let [1, rows, columns] = grid[..] else {
            inference_tensor::bail!("{MODEL} sees one image at a time");
        };
        let grid = (rows as usize, columns as usize);
        Ok(vec![self.vision.forward(patches, grid)?])
    }

    fn hear(&self, clip: &OmniClip, _device: &Device) -> Result<Tensor> {
        self.audio.forward(clip)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp(VISION_TOWER).extend(self.vision.residual_tensors());
        uvb.pp(AUDIO_TOWER).extend(self.audio.residual_tensors());
        uvb.to_safetensors()
    }
}

pub(crate) fn model(
    cfg: &Dots3NoteMmConfig,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    metadata: NormalLoadingMetadata,
    attention: AttentionImplementation,
) -> Result<OmniModel<MlaAttention, MoeOrMlp>> {
    let device = metadata.real_device.clone();
    let tower_vb = vb.clone().without_lora_registry().set_device(device);
    let towers = Towers {
        vision: DotsTower::new(
            DotsTowerNames::NOTE,
            &cfg.media.vision_config,
            tower_vb.pp(VISION_TOWER),
        )?,
        audio: Dots3NoteAudio::new(&cfg.media.audio_config, tower_vb.pp(AUDIO_TOWER))?,
    };
    let text =
        new_family_model::<MlaAttention>(&cfg.text.family(), vb, is_gptx, metadata, attention)?;
    let names = OmniNames {
        model: MODEL,
        text: TEXT,
    };
    Ok(OmniModel::counted(
        names,
        cfg.tokens(),
        text,
        Box::new(towers),
    ))
}

#[allow(clippy::cast_precision_loss)]
pub fn inputs_processor(
    cfg: &Dots3NoteMmConfig,
    preprocessor: &PreProcessorConfig,
    max_edge: Option<u32>,
) -> OmniInputsProcessor {
    let audio = cfg.media.audio_config.clone();
    let vision = &cfg.media.vision_config;
    let given = preprocessor.vision_config.clone().unwrap_or_default();
    let limits = (
        (given.min_pixels.or(cfg.media.min_pixels)).unwrap_or(MIN_PIXELS),
        (given.max_pixels.or(cfg.media.max_pixels)).unwrap_or(MAX_PIXELS),
    );
    OmniInputsProcessor {
        spec: OmniSpec {
            model: MODEL,
            tokens: cfg.tokens(),
            shape: PatchShape {
                patch: vision.patch_size,
                merge: vision.spatial_merge_size,
                temporal: 1,
            },
            pixels: OmniPixels::Preprocessor {
                defaults: PixelDefaults {
                    mean: given.image_mean.unwrap_or(OPENAI_CLIP_MEAN),
                    std: given.image_std.unwrap_or(OPENAI_CLIP_STD),
                    filter: PilFilter::Bicubic,
                },
                limits: PixelLimits::Default(limits),
                // no request brings a video this far
                video: VideoPixels {
                    min: limits.0,
                    max: limits.1,
                    total: limits.1 as f64,
                    slack: 1.0,
                },
            },
            positions: MediaPositions::Counted,
            video: VideoPrompt::Unsupported,
            brackets: None,
            sample_rate: SAMPLE_RATE,
            clip: Box::new(move |samples| audio.clip(samples)),
        },
        max_edge,
    }
}
