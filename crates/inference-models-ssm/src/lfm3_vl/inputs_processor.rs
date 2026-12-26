use image::DynamicImage;
use inference_vision::PilFilter;

use crate::media_inputs::{
    image_prompt::{
        ImagePrompt, PixelDefaults, PreparedFrame, PreparedImage, PromptToken, resized_rgb,
        unusable_image,
    },
    patch_cells::PatchCells,
    preprocessor_config::PreProcessorConfig,
    video::{VideoFrameSampling, VideoInput},
};
use crate::vision::qwen2_vl::{VideoSizing, smart_resize, smart_resize_video};

use super::{Config, MODEL};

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

pub struct Lfm3ImagePrompt {
    video_token: u32,
    image_pixels: (usize, usize),
    cells: PatchCells,
}

impl Lfm3ImagePrompt {
    pub fn new(cfg: &Config) -> Self {
        Self {
            video_token: cfg.video_token_id,
            image_pixels: (
                cfg.min_pixels.unwrap_or(IMAGE_PIXELS.0),
                cfg.max_pixels.unwrap_or(IMAGE_PIXELS.1),
            ),
            cells: PatchCells {
                token: PromptToken::Id(cfg.image_token_id),
                patch_size: cfg.vision_config.patch_size,
                merge: cfg.vision_config.spatial_merge_size,
                frames: cfg.vision_config.temporal_patch_size,
            },
        }
    }

    /// The most pixels an image keeps.
    pub(crate) fn most_pixels(&self, config: &PreProcessorConfig) -> usize {
        pixel_limits(config, self.image_pixels).1
    }

    /// The most tokens an image takes.
    pub fn longest_image_tokens(&self, config: &PreProcessorConfig) -> usize {
        self.most_pixels(config) / self.cells.cell().pow(2)
    }
}

impl ImagePrompt for Lfm3ImagePrompt {
    fn model(&self) -> &'static str {
        MODEL
    }

    fn placeholder(&self) -> PromptToken {
        self.cells.token
    }

    fn video_placeholder(&self) -> Option<PromptToken> {
        Some(PromptToken::Id(self.video_token))
    }

    fn prepare(
        &self,
        image: &DynamicImage,
        config: &PreProcessorConfig,
    ) -> anyhow::Result<PreparedImage> {
        let sides = (image.height() as usize, image.width() as usize);
        let (min_pixels, max_pixels) = pixel_limits(config, self.image_pixels);
        let size = smart_resize(sides, self.cells.cell(), min_pixels..=max_pixels)
            .map_err(|_| unusable_image(MODEL, image))?;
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
            .map_err(|_| unusable_image(MODEL, first))?;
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
