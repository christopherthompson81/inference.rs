use image::{DynamicImage, Rgb, RgbImage};
use inference_vision::PilFilter;

use crate::media_inputs::{
    image_prompt::{
        ImagePrompt, PixelDefaults, PreparedImage, PromptToken, resized_rgb, rgb_tensor,
        unusable_image,
    },
    preprocessor_config::PreProcessorConfig,
};

use super::{JanusProConfig, MODEL};

/// What the published processor puts ahead of every understanding prompt.
pub const DEFAULT_SYSTEM_PROMPT: &str = "You are a helpful language and vision assistant. You are able to understand \
the visual content that the user provides, and assist the user with a variety of tasks using natural language.\n\n";

const IMAGE_START: &str = "<begin_of_image>";
const IMAGE_END: &str = "<end_of_image>";
const HEIGHT: &str = "height";
const MIN_SIDE: usize = 14;
const HALF: [f64; 3] = [0.5; 3];
const PIXELS: PixelDefaults = PixelDefaults {
    mean: HALF,
    std: HALF,
    filter: PilFilter::Bicubic,
};

pub struct JanusProImagePrompt {
    image_token: u32,
    image_size: usize,
    patches_per_side: usize,
}

impl JanusProImagePrompt {
    pub fn new(cfg: &JanusProConfig) -> Self {
        let vision = &cfg.vision_config;
        Self {
            image_token: cfg.image_token_id,
            image_size: vision.image_size,
            patches_per_side: vision.image_size / vision.patch_size,
        }
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#[allow(clippy::cast_precision_loss)]
fn fitted((height, width): (usize, usize), longest: usize) -> (usize, usize) {
    let scale = longest as f64 / height.max(width) as f64;
    let side = |side: usize| ((side as f64 * scale).round_ties_even() as usize).max(MIN_SIDE);
    (side(height), side(width))
}

impl ImagePrompt for JanusProImagePrompt {
    fn model(&self) -> &'static str {
        MODEL
    }

    fn placeholder(&self) -> PromptToken {
        PromptToken::Id(self.image_token)
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn prepare(
        &self,
        image: &DynamicImage,
        config: &PreProcessorConfig,
    ) -> anyhow::Result<PreparedImage> {
        if image.height() == 0 || image.width() == 0 {
            return Err(unusable_image(MODEL, image));
        }
        let longest = config
            .size
            .as_ref()
            .and_then(|size| size.get(HEIGHT))
            .map_or(self.image_size, |&side| side as usize);
        let size = fitted((image.height() as usize, image.width() as usize), longest);
        let resized = resized_rgb(image, size, config, &PIXELS)?;
        let (width, height) = resized.dimensions();
        let side = width.max(height);
        let background = config
            .image_mean
            .unwrap_or(HALF)
            .map(|mean| (mean * 255.0) as u8);
        let mut square = RgbImage::from_pixel(side, side, Rgb(background));
        let (left, top) = ((side - width) / 2, (side - height) / 2);
        image::imageops::replace(&mut square, &resized, left.into(), top.into());
        Ok(PreparedImage {
            pixels: rgb_tensor(&square, config, &PIXELS)?,
            grid: (self.patches_per_side, self.patches_per_side).into(),
            tokens: self
                .placeholder()
                .run_between(self.patches_per_side.pow(2), [IMAGE_START, IMAGE_END]),
        })
    }
}
