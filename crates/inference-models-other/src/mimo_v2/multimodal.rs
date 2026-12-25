//! MiMo V2.5 and V2.6 with their eyes and ears: the text decoder behind a vision tower and an audio codec's encoder,
//! every token of a prompt counted, and a video's grids each between the time they show and what is heard meanwhile.

use inference_audio::mel::{MagnitudeLogMel, htk_filterbank};
use inference_quant::ShardedVarBuilder;
use inference_tensor::{Device, Result, Tensor};

use crate::{
    decoder::CausalLm,
    model::NormalLoadingMetadata,
    paged_attention::AttentionImplementation,
    utils::unvarbuilder::UnVarBuilder,
    vision::omni::{
        OmniClip, OmniModel, OmniNames, OmniTowers,
        inputs::{
            ClipFeatures, MediaPositions, OmniInputsProcessor, OmniPixels, OmniSpec, OmniTokens,
            PatchShape, StampedVideo, VideoPixels, VideoPrompt,
        },
    },
};

use super::{
    MimoV2Config,
    audio::{MimoAudioConfig, MimoAudioTower, MimoCodecConfig, clip_features},
    vision::{MimoVisionConfig, MimoVisionTower},
};

pub(crate) const MODEL: &str = "MiMo V2";
pub(crate) const TEXT: &str = "model";
pub(crate) const LM_HEAD: &str = "lm_head";
pub const SPECIAL_TOKENS: &[&str] = &["<|image_pad|>", "<|video_pad|>", "<|audio_pad|>"];
pub const IMAGE_PLACEHOLDER: &str = "<|vision_start|><|image_pad|><|vision_end|>";
const VISION_TOWER: &str = "visual";
const IMAGE_MEAN: [f64; 3] = [0.485, 0.456, 0.406];
const IMAGE_STD: [f64; 3] = [0.229, 0.224, 0.225];
// what a clip is resampled to before it is refused
const DEAF_SAMPLE_RATE: u32 = 24_000;
const MEL_FLOOR: f32 = 1e-7;

/// The tokens and limits of the model's `processor_config`.
#[derive(Debug, Clone, inference_json::FromJson)]
pub struct MimoProcessorConfig {
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub audio_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
    pub video_start_token_id: u32,
    pub video_end_token_id: u32,
    pub audio_start_token_id: u32,
    pub audio_end_token_id: u32,
    pub image_min_pixels: usize,
    pub image_max_pixels: usize,
    pub video_min_pixels: usize,
    pub video_max_pixels: usize,
    pub video_total_max_pixels: usize,
    pub audio_input_id_per_second: f64,
    pub audio_group_size: usize,
    pub fps: f64,
    pub max_frames: usize,
}

/// What `config.json` says beside the text decoder.
#[derive(Debug, Clone, inference_json::FromJson)]
pub struct MimoMediaConfig {
    pub vision_config: MimoVisionConfig,
    pub audio_config: Option<MimoAudioConfig>,
    pub processor_config: MimoProcessorConfig,
    /// The codec's own config, which loading adds from its folder.
    pub audio_tokenizer: Option<MimoCodecConfig>,
}

#[derive(Debug, Clone)]
pub struct MimoV2MmConfig {
    pub text: MimoV2Config,
    pub media: MimoMediaConfig,
}

impl MimoV2MmConfig {
    pub fn from_json(config: &str) -> serde_json::Result<Self> {
        Ok(Self {
            text: MimoV2Config::from_json(config)?,
            media: MimoMediaConfig::from_json(config)?,
        })
    }

    /// The audio encoder and its codec, where the checkpoint has both.
    pub(crate) fn hearing(&self) -> Option<(&MimoAudioConfig, &MimoCodecConfig)> {
        self.media
            .audio_config
            .as_ref()
            .zip(self.media.audio_tokenizer.as_ref())
    }

    pub(crate) fn tower_elems(&self) -> usize {
        self.media.vision_config.tower_elems()
            + self
                .hearing()
                .map_or(0, |(audio, codec)| audio.elems() + codec.elems())
    }

    fn tokens(&self) -> OmniTokens {
        let tokens = &self.media.processor_config;
        OmniTokens {
            image: tokens.image_token_id,
            video: tokens.video_token_id,
            audio: tokens.audio_token_id,
            sound_ends: Some([tokens.audio_start_token_id, tokens.audio_end_token_id]),
        }
    }
}

struct Towers {
    vision: MimoVisionTower,
    audio: Option<MimoAudioTower>,
}

impl OmniTowers for Towers {
    fn see(&self, patches: &Tensor, grid: &Tensor) -> Result<Vec<Tensor>> {
        let grid = grid.flatten_all()?.to_vec1::<u32>()?;
        let [time, rows, columns] = grid[..] else {
            inference_tensor::bail!("{MODEL} sees one image at a time");
        };
        Ok(vec![self.vision.forward(patches, [time, rows, columns])?])
    }

    fn hear(&self, clip: &OmniClip, device: &Device) -> Result<Tensor> {
        let Some(audio) = &self.audio else {
            inference_tensor::bail!("this {MODEL} checkpoint came without its audio tokenizer");
        };
        let features = audio.forward(&clip.mel.to_device(device)?)?;
        // the sound of a video is cut where its last frame ends
        features.narrow(0, 0, clip.tokens)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        self.vision.add_residual(&uvb.pp(VISION_TOWER));
        if let Some(audio) = &self.audio {
            audio.add_residual(&uvb);
        }
        uvb.to_safetensors()
    }
}

pub(crate) fn model(
    cfg: &MimoV2MmConfig,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    metadata: NormalLoadingMetadata,
    attention: AttentionImplementation,
) -> Result<OmniModel> {
    let device = metadata.real_device.clone();
    let tower_vb = vb.clone().without_lora_registry().set_device(device);
    let comm = metadata.mapper.get_comm_for(0)?;
    let towers = Towers {
        vision: MimoVisionTower::new(&cfg.media.vision_config, tower_vb.pp(VISION_TOWER), &comm)?,
        audio: cfg
            .hearing()
            .map(|(audio, codec)| MimoAudioTower::new(audio, codec, &tower_vb))
            .transpose()?,
    };
    let text = CausalLm::new(&cfg.text.decoder_spec()?, vb, is_gptx, metadata, attention)?;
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

/// The log-mel of a clip and the tokens it becomes.
#[allow(clippy::cast_possible_truncation)]
fn clip_reader(
    audio: MimoAudioConfig,
    codec: MimoCodecConfig,
) -> impl Fn(&[f32]) -> anyhow::Result<OmniClip> + Send + Sync {
    let mel = MagnitudeLogMel {
        n_fft: codec.nfft,
        hop: codec.hop_length,
        pad: codec.nfft / 2,
        magnitude_eps: 0.0,
        floor: MEL_FLOOR,
        filters: htk_filterbank(codec.sampling_rate as u32, codec.nfft, codec.n_mels),
    };
    move |samples| {
        let frames = mel.frames(samples);
        let count = frames.len();
        let mel = Tensor::from_vec(frames.concat(), (count, codec.n_mels), &Device::Cpu)?;
        Ok(OmniClip {
            mel: mel.t()?.contiguous()?,
            valid_frames: count,
            tokens: clip_features(&codec, &audio, count),
            hash: 0,
        })
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub fn inputs_processor(cfg: &MimoV2MmConfig, max_edge: Option<u32>) -> OmniInputsProcessor {
    let processor = &cfg.media.processor_config;
    let vision = &cfg.media.vision_config;
    let (sample_rate, clip): (u32, ClipFeatures) = match cfg.hearing() {
        Some((audio, codec)) => (
            codec.sampling_rate as u32,
            Box::new(clip_reader(audio.clone(), codec.clone())),
        ),
        None => (
            DEAF_SAMPLE_RATE,
            Box::new(|_| anyhow::bail!("this {MODEL} checkpoint has no audio tokenizer")),
        ),
    };
    OmniInputsProcessor {
        spec: OmniSpec {
            model: MODEL,
            tokens: cfg.tokens(),
            shape: PatchShape {
                patch: vision.patch_size,
                merge: vision.spatial_merge_size,
                temporal: vision.temporal_patch_size,
            },
            pixels: OmniPixels::Interpolated {
                mean: IMAGE_MEAN,
                std: IMAGE_STD,
                limits: (processor.image_min_pixels, processor.image_max_pixels),
                video: VideoPixels {
                    min: processor.video_min_pixels,
                    max: processor.video_max_pixels,
                    total: processor.video_total_max_pixels as f64,
                    slack: 1.0,
                },
            },
            positions: MediaPositions::Counted,
            video: VideoPrompt::Stamped(StampedVideo {
                video_start: processor.video_start_token_id,
                video_end: processor.video_end_token_id,
                vision_start: processor.vision_start_token_id,
                vision_end: processor.vision_end_token_id,
                audio_tokens_per_second: processor.audio_input_id_per_second
                    / processor.audio_group_size as f64,
            }),
            brackets: None,
            sample_rate,
            clip,
        },
        max_edge,
    }
}
