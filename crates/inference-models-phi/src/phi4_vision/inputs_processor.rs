use image::DynamicImage;
use inference_vision::PilFilter;

use crate::media_inputs::{
    image_prompt::{
        ImagePrompt, PixelDefaults, PreparedImage, PromptToken, rgb_pixels, unusable_image,
    },
    preprocessor_config::PreProcessorConfig,
};

use super::{MODEL, Phi4VisionConfig};

/// A token no text uses: the published code splits a prompt where its images go and has no token for one.
pub const IMAGE_TOKEN: &str = "<|dummy_83|>";
const RGB: usize = 3;
const HALF: [f64; 3] = [0.5; 3];
const PIXELS: PixelDefaults = PixelDefaults {
    mean: HALF,
    std: HALF,
    filter: PilFilter::Bilinear,
};
const LARGEST_SCALE: f64 = 100.;
const SCALE_STEP: f64 = 1e-5;

pub struct Phi4VisionImagePrompt {
    patch_size: usize,
    min_num_patches: usize,
    max_num_patches: usize,
}

impl Phi4VisionImagePrompt {
    pub fn new(cfg: &Phi4VisionConfig) -> Self {
        Self {
            patch_size: cfg.tower().patch_size,
            min_num_patches: cfg.min_num_patches,
            max_num_patches: cfg.max_num_patches,
        }
    }
}

/// The largest grid of at most `most` patches with an image's proportions, as `get_image_size_for_max_num_patches`
/// searches for it.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#[allow(clippy::cast_precision_loss)]
fn grid_within((height, width): (usize, usize), patch_size: usize, most: usize) -> (usize, usize) {
    let grid = |scale: f64| {
        let patches = |side| ((side as f64 * scale / patch_size as f64).ceil() as usize).max(1);
        (patches(height), patches(width))
    };
    let (mut low, mut high) = (SCALE_STEP / 10., LARGEST_SCALE);
    while high - low >= SCALE_STEP {
        let scale = f64::midpoint(low, high);
        let (rows, columns) = grid(scale);
        if rows * columns <= most {
            low = scale;
        } else {
            high = scale;
        }
    }
    grid(low)
}

impl ImagePrompt for Phi4VisionImagePrompt {
    fn model(&self) -> &'static str {
        MODEL
    }

    fn placeholder(&self) -> PromptToken {
        PromptToken::Text(IMAGE_TOKEN)
    }

    fn prepare(
        &self,
        image: &DynamicImage,
        config: &PreProcessorConfig,
    ) -> anyhow::Result<PreparedImage> {
        let patch = self.patch_size;
        let size = (image.height() as usize, image.width() as usize);
        if size.0 == 0 || size.1 == 0 {
            return Err(unusable_image(MODEL, image));
        }
        // whole patches of the image as it is, so it is not scaled up past the least the tower takes
        let patches = (size.0 / patch) * (size.1 / patch);
        let patches = patches.clamp(self.min_num_patches, self.max_num_patches);
        let grid = grid_within(size, patch, patches);
        let pixels = rgb_pixels(image, (grid.0 * patch, grid.1 * patch), config, &PIXELS)?
            .reshape((RGB, grid.0, patch, grid.1, patch))?
            .permute((1, 3, 2, 4, 0))?
            .reshape((grid.0 * grid.1, RGB * patch * patch))?;
        Ok(PreparedImage {
            pixels,
            grid: grid.into(),
            tokens: vec![self.placeholder(); grid.0 * grid.1],
        })
    }
}
