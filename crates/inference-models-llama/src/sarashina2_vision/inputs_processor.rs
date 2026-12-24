use image::DynamicImage;
use inference_tensor::Device;
use inference_vision::bicubic_resize_planar;

use crate::media_inputs::{
    image_prompt::{ImagePrompt, PreparedImage, PromptToken},
    preprocessor_config::PreProcessorConfig,
    processor::InputsProcessorValidationError,
    vision_common::{
        OPENAI_CLIP_MEAN, OPENAI_CLIP_STD, normalize_rgb_chw, patchify_spatial_merge_tensor,
    },
};
use crate::vision::qwen2_vl::{VisionConfig, smart_resize};

use super::{MODEL, Sarashina2VisionConfig};

const RGB: usize = 3;
const MIN_PIXELS: usize = 3136;
const MAX_PIXELS: usize = 1_016_064;

pub struct SarashinaImagePrompt {
    image_token: u32,
    vision: VisionConfig,
    mean: [f64; 3],
    std: [f64; 3],
}

impl SarashinaImagePrompt {
    pub fn new(cfg: &Sarashina2VisionConfig) -> Self {
        Self {
            image_token: cfg.image_token_index,
            vision: cfg.vision_config.clone(),
            mean: cfg.image_mean.unwrap_or(OPENAI_CLIP_MEAN),
            std: cfg.image_std.unwrap_or(OPENAI_CLIP_STD),
        }
    }
}

impl ImagePrompt for SarashinaImagePrompt {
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
        let (patch, merge) = (self.vision.patch_size, self.vision.spatial_merge_size);
        let size = (image.height() as usize, image.width() as usize);
        let (height, width) = smart_resize(
            size,
            patch * merge,
            config.min_pixels.unwrap_or(MIN_PIXELS)..=config.max_pixels.unwrap_or(MAX_PIXELS),
            f64::round_ties_even,
        )
        .map_err(|error| InputsProcessorValidationError(error.to_string()))?;
        // the published processor normalizes first, then resizes the floats without antialiasing
        let pixels = normalize_rgb_chw(
            &image.to_rgb8(),
            config.image_mean.unwrap_or(self.mean),
            config.image_std.unwrap_or(self.std),
        );
        let pixels = bicubic_resize_planar(&pixels, RGB, size, (height, width));
        let frames = vec![pixels.as_slice(); self.vision.temporal_patch_size];
        let (pixels, rows, columns) =
            patchify_spatial_merge_tensor(&frames, height, width, patch, merge, &Device::Cpu)?;
        Ok(PreparedImage {
            pixels,
            grid: (rows, columns).into(),
            tokens: vec![self.placeholder(); rows * columns / merge.pow(2)],
        })
    }
}
