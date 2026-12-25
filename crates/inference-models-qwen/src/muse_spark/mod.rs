//! Muse Spark: a decoder whose layers blend gated branches of unit RMS and route over experts in a narrower space, behind
//! Muse Glimmer's vision tower and an audio tower that hears the waveform itself.

use inference_quant::ShardedVarBuilder;
use inference_tensor::{Device, Result, Tensor};

use crate::{
    decoder::CausalLm,
    media_inputs::preprocessor_config::PreProcessorConfig,
    model::NormalLoadingMetadata,
    muse_glimmer::{
        inputs_processor::{
            IMAGE_END, IMAGE_START, IMAGE_TOKEN, MuseGlimmerImageProcessor, VIDEO_END,
            VIDEO_SEPARATOR, VIDEO_START, VIDEO_TOKEN,
        },
        vision::VisionModel,
    },
    ops::rms_norm,
    paged_attention::AttentionImplementation,
    utils::unvarbuilder::UnVarBuilder,
    vision::omni::{
        OmniClip, OmniModel, OmniNames, OmniTowers,
        inputs::{
            ClipFeatures, MediaBrackets, MediaPositions, OmniInputsProcessor, OmniPixels, OmniSpec,
            PatchShape, SeparatedVideo, VideoPrompt,
        },
    },
};

mod audio;
mod config;

pub use config::MuseSparkConfig;

use audio::MuseSparkAudioTower;

pub(crate) const MODEL: &str = "Muse Spark";
pub(crate) const TEXT: &str = "model.language_model";
pub(crate) const LM_HEAD: &str = "lm_head";
const AUDIO_TOKEN: &str = "<|audio|>";
const AUDIO_START: &str = "<|soft_audio_start|>";
const AUDIO_END: &str = "<|soft_audio_end|>";
pub const SPECIAL_TOKENS: &[&str] = &[
    IMAGE_TOKEN,
    IMAGE_START,
    IMAGE_END,
    VIDEO_TOKEN,
    VIDEO_START,
    VIDEO_END,
    VIDEO_SEPARATOR,
    AUDIO_TOKEN,
    AUDIO_START,
    AUDIO_END,
];
const SAMPLE_RATE: u32 = 24_000;
pub(crate) const VIDEO_FPS: f64 = 2.0;
pub(crate) const MAX_VIDEO_FRAMES: usize = 600;
const MAX_VIDEO_FRAME_TOKENS: usize = 256;
pub(crate) const MAX_IMAGE_TOKENS: usize = 4096;

struct Towers {
    vision: VisionModel,
    audio: Option<MuseSparkAudioTower>,
    // the scale of the features' weightless norm
    ones: Tensor,
    eps: f32,
}

impl OmniTowers for Towers {
    fn see(&self, patches: &Tensor, grid: &Tensor) -> Result<Vec<Tensor>> {
        Ok(vec![self.vision.forward(patches, grid, false)?])
    }

    fn hear(&self, clip: &OmniClip, device: &Device) -> Result<Tensor> {
        let Some(audio) = &self.audio else {
            inference_tensor::bail!("this {MODEL} checkpoint has no audio tower");
        };
        let heard = audio.forward(&clip.mel.to_device(device)?)?;
        rms_norm(&heard, &self.ones, self.eps)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.extend(self.vision.residual_tensors());
        if let Some(audio) = &self.audio {
            audio.add_residual(&uvb.pp("model").pp("audio_tower"));
        }
        uvb.to_safetensors()
    }
}

#[allow(clippy::cast_possible_truncation)]
pub(crate) fn model(
    cfg: &MuseSparkConfig,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    metadata: NormalLoadingMetadata,
    attention: AttentionImplementation,
) -> Result<OmniModel> {
    let device = metadata.real_device.clone();
    let tower_vb = vb.clone().without_lora_registry().set_device(device);
    let comm = metadata.mapper.get_comm_for(0)?;
    let audio_vb = tower_vb.pp("model").pp("audio_tower");
    let towers = Towers {
        ones: Tensor::ones(cfg.text.hidden_size, tower_vb.dtype(), tower_vb.device())?,
        eps: cfg.text.rms_norm_eps as f32,
        audio: (cfg.audio.as_ref())
            .map(|audio| MuseSparkAudioTower::new(audio, audio_vb))
            .transpose()?,
        vision: VisionModel::new(&cfg.vision, tower_vb, &comm, is_gptx)?,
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

/// A clip filled up with silence to whole tokens.
fn clip_reader(samples_per_token: usize) -> ClipFeatures {
    Box::new(move |samples| {
        let tokens = samples.len().div_ceil(samples_per_token);
        let mut whole = samples.to_vec();
        whole.resize(tokens * samples_per_token, 0.);
        let valid_frames = samples.len();
        Ok(OmniClip {
            mel: Tensor::from_vec(whole, (1, tokens * samples_per_token), &Device::Cpu)?,
            valid_frames,
            tokens,
            hash: 0,
        })
    })
}

pub fn inputs_processor(
    cfg: &MuseSparkConfig,
    preprocessor: &PreProcessorConfig,
    max_edge: Option<u32>,
) -> anyhow::Result<OmniInputsProcessor> {
    let mut preprocessor = preprocessor.clone();
    (preprocessor.num_frames).get_or_insert(MAX_VIDEO_FRAMES);
    (preprocessor.max_video_frame_tokens).get_or_insert(MAX_VIDEO_FRAME_TOKENS);
    let vision = &cfg.vision.vision_config;
    let frames = MuseGlimmerImageProcessor::new(
        &preprocessor,
        max_edge,
        vision.video_compression_ratio,
        cfg.vision.gguf_collapsed_temporal,
    )?;
    Ok(OmniInputsProcessor {
        spec: OmniSpec {
            model: MODEL,
            tokens: cfg.tokens(),
            shape: PatchShape {
                patch: vision.patch_size,
                merge: vision.merge_size,
                temporal: vision.patch_temporal,
            },
            pixels: OmniPixels::Own(Box::new(frames)),
            positions: MediaPositions::Counted,
            video: VideoPrompt::Separated(SeparatedVideo {
                start: VIDEO_START,
                separator: VIDEO_SEPARATOR,
                end: VIDEO_END,
            }),
            brackets: Some(MediaBrackets {
                image: [IMAGE_START, IMAGE_END],
                audio: [AUDIO_START, AUDIO_END],
            }),
            sample_rate: SAMPLE_RATE,
            clip: match &cfg.audio {
                Some(audio) => clip_reader(audio.samples_per_token()),
                None => Box::new(|_| anyhow::bail!("this {MODEL} checkpoint has no audio tower")),
            },
        },
        max_edge: None,
    })
}
