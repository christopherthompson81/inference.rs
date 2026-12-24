use image::DynamicImage;
use inference_vision::PilFilter;

use crate::media_inputs::{
    image_prompt::{
        ImagePrompt, PixelDefaults, PreparedImage, PromptToken, rgb_pixels, unusable_image,
    },
    preprocessor_config::PreProcessorConfig,
};

use super::{MERGE, MODEL, YoutuVlConfig};

// the published processor passes this over its config's own limit
pub(crate) const MAX_PATCHES: usize = 36864;
const SCALE_STEP: f64 = 0.02;
const HALF: [f64; 3] = [0.5; 3];
const PIXELS: PixelDefaults = PixelDefaults {
    mean: HALF,
    std: HALF,
    filter: PilFilter::Bilinear,
};

pub struct YoutuImagePrompt {
    image_token: u32,
    patch_size: usize,
}

impl YoutuImagePrompt {
    pub fn new(cfg: &YoutuVlConfig) -> Self {
        Self {
            image_token: cfg.image_token_id,
            patch_size: cfg.vision_config.patch_size,
        }
    }
}

/// `(height, width)` in whole merged cells, scaled down in steps until the patches fit.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#[allow(clippy::cast_precision_loss)]
fn fitted((height, width): (usize, usize), patch: usize) -> (usize, usize) {
    let cell = patch * MERGE;
    let mut scale = 1.0;
    loop {
        let side = |side: usize| {
            let cells = (side as f64 * scale / cell as f64).ceil() as usize;
            cells.max(1) * cell
        };
        let (height, width) = (side(height), side(width));
        if (height / patch) * (width / patch) <= MAX_PATCHES || scale <= SCALE_STEP {
            return (height, width);
        }
        scale -= SCALE_STEP;
    }
}

impl ImagePrompt for YoutuImagePrompt {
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
        let patch = self.patch_size;
        let (height, width) = fitted((image.height() as usize, image.width() as usize), patch);
        let grid = (height / patch, width / patch);
        if image.height() == 0 || image.width() == 0 || grid.0 * grid.1 > MAX_PATCHES {
            return Err(unusable_image(MODEL, image));
        }
        // (cell row, cell column, row in cell, column in cell, y, x, channel)
        let pixels = rgb_pixels(image, (height, width), config, &PIXELS)?
            .reshape(&[
                3,
                grid.0 / MERGE,
                MERGE,
                patch,
                grid.1 / MERGE,
                MERGE,
                patch,
            ])?
            .permute(vec![1, 4, 2, 5, 3, 6, 0])?
            .reshape((grid.0 * grid.1, 3 * patch * patch))?;
        Ok(PreparedImage {
            pixels,
            grid: grid.into(),
            tokens: vec![self.placeholder(); grid.0 * grid.1 / MERGE.pow(2)],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::fitted;

    #[test]
    fn a_large_image_shrinks_in_steps_until_its_patches_fit() {
        assert_eq!(fitted((90, 150), 16), (96, 160));
        assert_eq!(fitted((3000, 4000), 16), (2656, 3520));
    }
}
