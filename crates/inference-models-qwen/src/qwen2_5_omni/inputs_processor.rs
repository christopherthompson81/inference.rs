//! Qwen2.5-Omni's prompts: Qwen2.5-VL's patches, 16 kHz log-mel clips, and a video's sound by two-second stretches.

use inference_audio::whisper::{LogMelMax, WhisperLogMel};
use inference_tensor::{Device, Tensor};
use inference_vision::PilFilter;

use crate::media_inputs::image_prompt::PixelDefaults;
use crate::omni::{IMAGE_PIXELS, SAMPLE_RATE, video_pixels};
use crate::vision::omni::{
    OmniClip,
    inputs::{
        Interleave, MediaPositions, OmniInputsProcessor, OmniPixels, OmniSpec, PatchShape,
        PixelLimits, VideoPrompt,
    },
};

use super::audio::audio_token_count;
use super::config::AudioConfig;
use super::{Config, MODEL};

pub const AUDIO_TOKEN: &str = "<|AUDIO|>";
pub const IMAGE_TOKEN: &str = "<|IMAGE|>";
pub const VIDEO_TOKEN: &str = "<|VIDEO|>";
pub const VISION_BOS: &str = "<|vision_bos|>";
pub const VISION_EOS: &str = "<|vision_eos|>";
const HOP_LENGTH: usize = 160;
const N_FFT: usize = 400;
// the published processor's rate for a video whose caller names none
const VIDEO_FPS: f64 = 2.0;

// the reference pads a clip with silence, which its last frames reach into
fn clip(audio: &AudioConfig, samples: &[f32]) -> anyhow::Result<OmniClip> {
    let valid_frames = samples.len().div_ceil(HOP_LENGTH);
    let mut padded = samples.to_vec();
    padded.resize(valid_frames * HOP_LENGTH + N_FFT, 0.0);
    let mut frames = WhisperLogMel {
        sample_rate: SAMPLE_RATE,
        n_fft: N_FFT,
        hop_length: HOP_LENGTH,
        n_mels: audio.num_mel_bins,
    }
    .frames(&padded, LogMelMax::Clip);
    frames.truncate(valid_frames);
    let mel = Tensor::from_vec(
        frames.concat(),
        (valid_frames, audio.num_mel_bins),
        &Device::Cpu,
    )?;
    Ok(OmniClip {
        mel: mel.t()?.contiguous()?,
        valid_frames,
        tokens: audio_token_count(valid_frames),
        hash: 0,
    })
}

pub fn inputs_processor(config: &Config, max_edge: Option<u32>) -> OmniInputsProcessor {
    let thinker = &config.thinker_config;
    let vision = &thinker.vision_config;
    let audio = thinker.audio_config.clone();
    let stretch = thinker.position_id_per_seconds * thinker.seconds_per_chunk;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let interleave = Interleave::Stretches(stretch as u32);
    #[allow(clippy::cast_precision_loss)]
    let grid_seconds = vision.temporal_patch_size as f64 / VIDEO_FPS;
    OmniInputsProcessor {
        spec: OmniSpec {
            model: MODEL,
            tokens: thinker.tokens(),
            shape: PatchShape {
                patch: vision.patch_size,
                merge: vision.spatial_merge_size,
                temporal: vision.temporal_patch_size,
            },
            pixels: OmniPixels::Preprocessor {
                defaults: PixelDefaults {
                    mean: [0.48145466, 0.4578275, 0.40821073],
                    std: [0.26862954, 0.26130258, 0.27577711],
                    filter: PilFilter::Bicubic,
                },
                limits: PixelLimits::Default(IMAGE_PIXELS),
                video: video_pixels(vision.patch_size * vision.spatial_merge_size),
            },
            positions: MediaPositions::Planes {
                grid_step: grid_seconds * thinker.position_id_per_seconds,
            },
            video: VideoPrompt::Run(interleave),
            brackets: None,
            sample_rate: SAMPLE_RATE,
            clip: Box::new(move |samples| clip(&audio, samples)),
        },
        max_edge,
    }
}
