use image::DynamicImage;
use inference_tensor::Device;
use inference_vision::PilFilter;

use crate::media_inputs::{
    image_prompt::{ImagePrompt, PixelDefaults, PreparedImage, PromptToken, resized_rgb},
    preprocessor_config::PreProcessorConfig,
    processor::InputsProcessorValidationError,
    vision_common::{
        OPENAI_CLIP_MEAN, OPENAI_CLIP_STD, normalize_rgb_chw, patchify_spatial_merge_tensor,
    },
};
use crate::vision::qwen2_vl::smart_resize;

use super::{DotsOcrConfig, MODEL};

pub(crate) const MIN_PIXELS: usize = 3136;
pub(crate) const MAX_PIXELS: usize = 11_289_600;
const PIXELS: PixelDefaults = PixelDefaults {
    mean: OPENAI_CLIP_MEAN,
    std: OPENAI_CLIP_STD,
    filter: PilFilter::Bicubic,
};

pub struct DotsOcrImagePrompt {
    image_token: u32,
    patch_size: usize,
    merge_size: usize,
    min_pixels: usize,
    max_pixels: usize,
}

impl DotsOcrImagePrompt {
    pub fn new(cfg: &DotsOcrConfig) -> Self {
        Self {
            image_token: cfg.image_token_id,
            patch_size: cfg.vision_config.patch_size,
            merge_size: cfg.vision_config.spatial_merge_size,
            min_pixels: cfg.min_pixels.unwrap_or(MIN_PIXELS),
            max_pixels: cfg.max_pixels.unwrap_or(MAX_PIXELS),
        }
    }
}

impl ImagePrompt for DotsOcrImagePrompt {
    fn model(&self) -> &'static str {
        MODEL
    }

    fn placeholder(&self) -> PromptToken {
        PromptToken::Id(self.image_token)
    }

    fn prepare(
        &self,
        image: &DynamicImage,
        config: &PreProcessorConfig,
    ) -> anyhow::Result<PreparedImage> {
        let (patch, merge) = (self.patch_size, self.merge_size);
        let pixels = config.min_pixels.unwrap_or(self.min_pixels)
            ..=config.max_pixels.unwrap_or(self.max_pixels);
        let (height, width) = smart_resize(
            (image.height() as usize, image.width() as usize),
            patch * merge,
            pixels,
            f64::round_ties_even,
        )
        .map_err(|error| InputsProcessorValidationError(error.to_string()))?;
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
}
