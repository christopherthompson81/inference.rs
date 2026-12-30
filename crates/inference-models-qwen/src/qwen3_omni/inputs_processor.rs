//! Qwen3-Omni's prompts: patches without timestamps, Qwen3-ASR's log-mel clips, and a video's sound token by token.

use inference_tensor::Device;
use inference_vision::PilFilter;

use crate::media_inputs::image_prompt::PixelDefaults;
use crate::omni::{IMAGE_PIXELS, SAMPLE_RATE, video_pixels};
use crate::qwen3_asr::{
    audio::audio_token_count, config::AudioConfig, inputs_processor::log_mel_chunks,
};
use crate::vision::omni::{
    OmniClip,
    inputs::{
        Interleave, MediaPositions, OmniInputsProcessor, OmniPixels, OmniSpec, PatchShape,
        PixelLimits, VideoPrompt,
    },
};

use super::{Config, MODEL};

// the published processor's rate for a video whose caller names none, though its authors sample two frames a second
const VIDEO_FPS: f64 = 1.0;
// the pixels of an image in Clef Omni's modeling code, which its processor config does not tell
const CLEF_IMAGE_PIXELS: (usize, usize) = (65_536, 1_048_576);

fn clip(audio: &AudioConfig, samples: &[f32]) -> anyhow::Result<OmniClip> {
    let clip = log_mel_chunks(audio, samples, &Device::Cpu)?;
    // unlike Qwen3-ASR's, a clip shorter than a chunk is not padded to one
    let mel = match clip.valid_frames < 2 * audio.n_window {
        true => clip.mel.narrow(1, 0, clip.valid_frames)?,
        false => clip.mel,
    };
    Ok(OmniClip {
        tokens: audio_token_count(clip.valid_frames, audio.n_window),
        mel,
        valid_frames: clip.valid_frames,
        hash: 0,
    })
}

pub fn inputs_processor(config: &Config, max_edge: Option<u32>) -> OmniInputsProcessor {
    let thinker = &config.thinker_config;
    let vision = &thinker.vision_config;
    let audio = thinker.audio_config.clone();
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
                    mean: [0.5; 3],
                    std: [0.5; 3],
                    filter: PilFilter::Bicubic,
                },
                limits: match thinker.text_config.joint_head {
                    Some(_) => PixelLimits::Fixed(CLEF_IMAGE_PIXELS),
                    None => PixelLimits::Default(IMAGE_PIXELS),
                },
                video: video_pixels(vision.patch_size * vision.spatial_merge_size),
            },
            positions: MediaPositions::Planes {
                grid_step: grid_seconds * thinker.position_id_per_seconds,
            },
            video: VideoPrompt::Run(Interleave::Tokens),
            brackets: None,
            sample_rate: SAMPLE_RATE,
            clip: Box::new(move |samples| clip(&audio, samples)),
        },
        max_edge,
    }
}
