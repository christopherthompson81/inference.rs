use image::DynamicImage;
use inference_tensor::Device;
use inference_vision::PilFilter;

use crate::media_inputs::{
    image_prompt::{
        ImagePrompt, PixelDefaults, PreparedFrame, PreparedImage, PromptToken, resized_rgb,
        unusable_image,
    },
    preprocessor_config::PreProcessorConfig,
    video::{VideoFrameSampling, VideoInput},
    vision_common::{
        OPENAI_CLIP_MEAN, OPENAI_CLIP_STD, normalize_rgb_chw, patchify_spatial_merge_tensor,
    },
};
use crate::qwen2vl::inputs_processor::{VISION_END, VISION_START};
use crate::vision::qwen2_vl::smart_resize;

use super::{MODEL, MageVlConfig};

const MIN_PIXELS: usize = 3136;
pub(crate) const MAX_PIXELS: usize = 4_000_000;
const PIXELS: PixelDefaults = PixelDefaults {
    mean: OPENAI_CLIP_MEAN,
    std: OPENAI_CLIP_STD,
    filter: PilFilter::Bicubic,
};
/// The published processor's choice, with the cap its documentation and demo give.
pub const FRAMES: VideoFrameSampling = VideoFrameSampling::Counted {
    counts: &[(10., 8), (30., 16)],
    max_frames: 32,
};

pub struct MageVlImagePrompt {
    image_token: u32,
    video_token: u32,
    patch_size: usize,
    merge_size: usize,
    min_pixels: usize,
    max_pixels: usize,
}

impl MageVlImagePrompt {
    pub fn new(cfg: &MageVlConfig) -> Self {
        Self {
            image_token: cfg.image_token_id,
            video_token: cfg.video_token_id,
            patch_size: cfg.vision_config.patch_size,
            merge_size: cfg.vision_config.spatial_merge_size,
            min_pixels: cfg.min_pixels.unwrap_or(MIN_PIXELS),
            max_pixels: cfg.max_pixels.unwrap_or(MAX_PIXELS),
        }
    }

    fn limits(&self, config: &PreProcessorConfig) -> std::ops::RangeInclusive<usize> {
        config.min_pixels.unwrap_or(self.min_pixels)..=config.max_pixels.unwrap_or(self.max_pixels)
    }

    pub fn longest_image_tokens(&self, config: &PreProcessorConfig) -> usize {
        self.limits(config).end() / (self.patch_size * self.merge_size).pow(2)
    }
}

impl ImagePrompt for MageVlImagePrompt {
    fn model(&self) -> &'static str {
        MODEL
    }

    fn placeholder(&self) -> PromptToken {
        PromptToken::Id(self.image_token)
    }

    fn video_placeholder(&self) -> Option<PromptToken> {
        Some(PromptToken::Id(self.video_token))
    }

    fn video_markers(&self) -> Option<[&'static str; 2]> {
        Some([VISION_START, VISION_END])
    }

    fn places_frames(&self) -> bool {
        true
    }

    fn prepare(
        &self,
        image: &DynamicImage,
        config: &PreProcessorConfig,
    ) -> anyhow::Result<PreparedImage> {
        let (patch, merge) = (self.patch_size, self.merge_size);
        let size = (image.height() as usize, image.width() as usize);
        if size.0 == 0 || size.1 == 0 {
            return Err(unusable_image(MODEL, image));
        }
        let (height, width) = smart_resize(size, patch * merge, self.limits(config))
            .map_err(|_| unusable_image(MODEL, image))?;
        let pixels = normalize_rgb_chw(
            &resized_rgb(image, (height, width), config, &PIXELS)?,
            config.image_mean.unwrap_or(PIXELS.mean),
            config.image_std.unwrap_or(PIXELS.std),
        );
        let (pixels, rows, columns) =
            patchify_spatial_merge_tensor(&[&pixels], height, width, patch, merge, &Device::Cpu)?;
        Ok(PreparedImage {
            pixels,
            grid: (rows, columns).into(),
            tokens: vec![self.placeholder(); rows * columns / merge.pow(2)],
        })
    }

    fn prepare_video(
        &self,
        video: &VideoInput,
        config: &PreProcessorConfig,
    ) -> anyhow::Result<Vec<PreparedFrame>> {
        let frames = video.frames.iter().zip(video.timestamps_secs());
        let run = |(frame, seconds): (&DynamicImage, f64)| {
            let mut image = self.prepare(frame, config)?;
            image.tokens = self
                .placeholder()
                .run_between(image.tokens.len(), [VISION_START, VISION_END]);
            Ok(PreparedFrame {
                caption: format!("<{seconds:.1} seconds>"),
                image,
            })
        };
        frames.map(run).collect()
    }
}
