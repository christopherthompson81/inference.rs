use std::{any::Any, borrow::Cow};

use image::DynamicImage;
use inference_audio::whisper::WhisperLogMel;
use inference_tensor::{Device, Tensor};
use inference_vision::PilFilter;
use tokenizers::Tokenizer;

use crate::lfm2_audio::reply::ReplyStep;
use crate::lfm3_audio::{
    config::ENCODER_STRIDE,
    reply::{FRAME_TOKEN, MEDIA_TOKENS, SPEECH_MARKERS},
};
use crate::media_inputs::{
    image_prompt::{
        ClipPrompt, ImagePrompt, PixelDefaults, PreparedClip, PreparedFrame, PreparedImage,
        PromptToken, resized_rgb, unusable_image,
    },
    patch_cells::PatchCells,
    preprocessor_config::PreProcessorConfig,
    processor::{InputsProcessorValidationError, MediaSequence},
    video::{VideoFrameSampling, VideoInput},
};
use crate::vision::qwen2_vl::{MAX_ASPECT_RATIO, VideoSizing, smart_resize, smart_resize_video};

use super::{Config, MediaConfig, ReplyArgs};

const PIXELS: PixelDefaults = PixelDefaults {
    mean: [0.5; 3],
    std: [0.5; 3],
    filter: PilFilter::Bicubic,
};
const IMAGE_PIXELS: (usize, usize) = (65_536, 16_777_216);
// of a whole video
const VIDEO_PIXELS: (usize, usize) = (4096, 25_165_824);
pub(crate) const VIDEO_SAMPLING: VideoFrameSampling = VideoFrameSampling::FpsEnds {
    fps: 2.0,
    min_frames: 4,
    max_frames: 768,
};
/// LFM3-Omni's.
pub(crate) const OMNI_VIDEO_SAMPLING: VideoFrameSampling = VideoFrameSampling::FpsEnds {
    fps: 2.0,
    min_frames: 4,
    max_frames: 384,
};

/// The fewest and the most pixels `config` allows.
fn pixel_limits(config: &PreProcessorConfig, defaults: (usize, usize)) -> (usize, usize) {
    let limit = |pixels: Option<usize>, edge: &str, default| {
        let size = config.size.as_ref().and_then(|size| size.get(edge));
        pixels
            .or_else(|| size.map(|&pixels| pixels as usize))
            .unwrap_or(default)
    };
    (
        limit(config.min_pixels, "shortest_edge", defaults.0),
        limit(config.max_pixels, "longest_edge", defaults.1),
    )
}

/// LFM3's mels of a clip, and how many tokens they make.
struct Clips(WhisperLogMel);

const CLIPS: Clips = Clips(WhisperLogMel {
    sample_rate: 16_000,
    n_fft: 400,
    hop_length: 160,
    n_mels: 128,
});
const LOG_MEL_FLOOR: f32 = -12.0;
const CLIP_TOKEN: &str = MEDIA_TOKENS[0];
const IMAGE_TOKEN: &str = MEDIA_TOKENS[1];

impl ClipPrompt for Clips {
    fn placeholder(&self) -> PromptToken {
        PromptToken::Text(CLIP_TOKEN)
    }

    fn sample_rate(&self) -> u32 {
        self.0.sample_rate
    }

    fn prepare(&self, samples: &[f32]) -> anyhow::Result<PreparedClip> {
        let WhisperLogMel {
            n_fft,
            hop_length,
            n_mels,
            ..
        } = self.0;
        // silence up to a whole window, then to whole hops
        let hops = samples.len().saturating_sub(n_fft).div_ceil(hop_length);
        let mut padded = samples.to_vec();
        padded.resize(n_fft + hops * hop_length, 0.0);
        let frames = hops + 1;
        let mels = (self.0).uncentered_frames_above(&padded, frames, LOG_MEL_FLOOR);
        Ok(PreparedClip {
            features: Tensor::from_vec(mels.concat(), (1, frames, n_mels), &Device::Cpu)?,
            tokens: frames.div_ceil(ENCODER_STRIDE),
        })
    }
}

/// The prompt of a model that hears and may speak, and may see.
pub struct Lfm3Prompt {
    model: &'static str,
    images: Option<Lfm3ImagePrompt>,
    hears: bool,
}

impl Lfm3Prompt {
    pub fn new(cfg: &MediaConfig) -> Self {
        Self {
            model: cfg.model(),
            images: (cfg.vision.as_ref()).map(|vision| Lfm3ImagePrompt::new(vision, cfg.model())),
            hears: cfg.audio.is_some(),
        }
    }

    fn images(&self) -> anyhow::Result<&Lfm3ImagePrompt> {
        self.images.as_ref().ok_or_else(|| {
            InputsProcessorValidationError(format!("{} does not take images", self.model)).into()
        })
    }
}

impl ImagePrompt for Lfm3Prompt {
    fn model(&self) -> &'static str {
        self.model
    }

    fn placeholder(&self) -> PromptToken {
        let images = self.images.as_ref();
        images.map_or(PromptToken::Text(IMAGE_TOKEN), |images| images.cells.token)
    }

    fn video_placeholder(&self) -> Option<PromptToken> {
        let images = self.images.as_ref()?;
        Some(PromptToken::Id(images.video_token))
    }

    fn clips(&self) -> Option<&dyn ClipPrompt> {
        self.hears.then_some(&CLIPS as &dyn ClipPrompt)
    }

    fn replies(
        &self,
        seqs: &[&mut dyn MediaSequence],
        tokenizer: Option<&Tokenizer>,
        is_prompt: bool,
    ) -> anyhow::Result<Option<Box<dyn Any>>> {
        let Some(tokenizer) = tokenizer.filter(|_| self.hears) else {
            return Ok(None);
        };
        let unspeakable = MEDIA_TOKENS.iter().chain(&SPEECH_MARKERS);
        let unspeakable = unspeakable.chain([&FRAME_TOKEN]);
        Ok(Some(Box::new(ReplyArgs {
            spoken: ReplyStep::of(seqs, FRAME_TOKEN, tokenizer, is_prompt)?,
            unspeakable: unspeakable
                .filter_map(|token| tokenizer.token_to_id(token))
                .collect(),
        })))
    }

    fn prepare(
        &self,
        image: &DynamicImage,
        config: &PreProcessorConfig,
    ) -> anyhow::Result<PreparedImage> {
        self.images()?.prepare(image, config)
    }

    fn prepare_video(
        &self,
        video: &VideoInput,
        config: &PreProcessorConfig,
    ) -> anyhow::Result<Vec<PreparedFrame>> {
        self.images()?.prepare_video(video, config)
    }
}

pub struct Lfm3ImagePrompt {
    model: &'static str,
    video_token: u32,
    image_pixels: (usize, usize),
    input_max_pixels: Option<usize>,
    cells: PatchCells,
}

impl Lfm3ImagePrompt {
    pub fn new(cfg: &Config, model: &'static str) -> Self {
        Self {
            model,
            video_token: cfg.video_token_id,
            image_pixels: (
                cfg.min_pixels.unwrap_or(IMAGE_PIXELS.0),
                cfg.max_pixels.unwrap_or(IMAGE_PIXELS.1),
            ),
            input_max_pixels: cfg.input_max_pixels,
            cells: PatchCells {
                token: PromptToken::Id(cfg.image_token_id),
                patch_size: cfg.vision_config.patch_size,
                merge: cfg.vision_config.spatial_merge_size,
                frames: cfg.vision_config.temporal_patch_size,
            },
        }
    }

    /// The most pixels an image keeps.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub(crate) fn most_pixels(&self, config: &PreProcessorConfig) -> usize {
        let most = pixel_limits(config, self.image_pixels).1;
        let Some(input) = self.input_max_pixels else {
            return most;
        };
        // each side then rounds to its nearest cell, which adds the most to the narrowest image taken
        let (area, ratio) = (input as f64, MAX_ASPECT_RATIO.sqrt());
        let edges = area.sqrt() * (ratio + ratio.recip());
        let cell = self.cells.cell() as f64;
        most.min((area + edges * cell / 2.0 + cell * cell / 4.0) as usize)
    }

    /// The most tokens an image takes.
    pub fn longest_image_tokens(&self, config: &PreProcessorConfig) -> usize {
        self.most_pixels(config) / self.cells.cell().pow(2)
    }
}

impl Lfm3ImagePrompt {
    /// `image` scaled down to the pixels taken in, where it has more.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn bounded<'a>(&self, image: &'a DynamicImage) -> anyhow::Result<Cow<'a, DynamicImage>> {
        let (height, width) = (f64::from(image.height()), f64::from(image.width()));
        let scale = match self.input_max_pixels {
            Some(most) if height * width > most as f64 => (most as f64 / (height * width)).sqrt(),
            _ => return Ok(Cow::Borrowed(image)),
        };
        let side = |side: f64| ((side * scale) as usize).max(1);
        let size = (side(height), side(width));
        // bicubic, whatever the processor config fits the size with
        let rgb = resized_rgb(image, size, &PreProcessorConfig::default(), &PIXELS)?;
        Ok(Cow::Owned(DynamicImage::ImageRgb8(rgb)))
    }

    fn prepare(
        &self,
        image: &DynamicImage,
        config: &PreProcessorConfig,
    ) -> anyhow::Result<PreparedImage> {
        let image = &*self.bounded(image)?;
        let sides = (image.height() as usize, image.width() as usize);
        let (min_pixels, max_pixels) = pixel_limits(config, self.image_pixels);
        let size = smart_resize(sides, self.cells.cell(), min_pixels..=max_pixels)
            .map_err(|_| unusable_image(self.model, image))?;
        let rgb = resized_rgb(image, size, config, &PIXELS)?;
        self.cells.still(&rgb, config, &PIXELS)
    }

    fn prepare_video(
        &self,
        video: &VideoInput,
        config: &PreProcessorConfig,
    ) -> anyhow::Result<Vec<PreparedFrame>> {
        let Some(first) = video.frames.first() else {
            return Ok(Vec::new());
        };
        // a processor config without a section for videos says nothing of their size
        let (config, limits) = match config.video.as_deref() {
            Some(config) => (config, pixel_limits(config, VIDEO_PIXELS)),
            None => (config, VIDEO_PIXELS),
        };
        let sides = (first.height() as usize, first.width() as usize);
        let sizing = VideoSizing {
            num_frames: video.frames.len(),
            temporal_patch: self.cells.frames,
            pixels: limits.0..=limits.1,
        };
        let size = smart_resize_video(sides, self.cells.cell(), &sizing)
            .map_err(|_| unusable_image(self.model, first))?;
        let seconds = video.timestamps_secs();
        self.cells.film(
            &video.frames,
            &|frame| seconds[frame],
            &|frame| resized_rgb(frame, size, config, &PIXELS),
            config,
            &PIXELS,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_past_the_input_bound_is_scaled_down_first() -> anyhow::Result<()> {
        const BOUND: usize = 200_000;
        let prompt = Lfm3ImagePrompt {
            model: "a test",
            video_token: 0,
            image_pixels: IMAGE_PIXELS,
            input_max_pixels: Some(BOUND),
            cells: PatchCells {
                token: PromptToken::Id(0),
                patch_size: 16,
                merge: 2,
                frames: 2,
            },
        };
        let config = PreProcessorConfig::default();
        let bounded = |width, height| -> anyhow::Result<(u32, u32)> {
            let image = DynamicImage::new_rgb8(width, height);
            let image = prompt.bounded(&image)?;
            Ok((image.width(), image.height()))
        };
        assert_eq!(bounded(400, 500)?, (400, 500));
        // the sides are cut, not rounded: 547.7 by 365.1
        assert_eq!(bounded(1200, 800)?, (547, 365));
        for (width, height) in [
            (450, 450),
            (6000, 40),
            (120, 9000),
            (1700, 118),
            (3000, 200),
        ] {
            let (width, height) = bounded(width, height)?;
            let sides = (height as usize, width as usize);
            let (height, width) =
                smart_resize(sides, prompt.cells.cell(), IMAGE_PIXELS.0..=IMAGE_PIXELS.1)?;
            assert!(
                height * width <= prompt.most_pixels(&config),
                "{width} by {height}"
            );
        }
        assert!(prompt.most_pixels(&config) < 2 * BOUND);
        Ok(())
    }
}
