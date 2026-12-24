use image::{DynamicImage, Rgb, RgbImage};
use inference_vision::PilFilter;

use crate::media_inputs::{
    image_prompt::{
        ImageGrid, ImagePrompt, PixelDefaults, PreparedImage, PromptPositions, PromptToken,
        rgb_pixels, unusable_image,
    },
    preprocessor_config::PreProcessorConfig,
};
use crate::paged_attention::block_hash::MultimodalAttentionPolicy;
use crate::vision::image_text::token_runs;

use super::{MERGE, MODEL, SenseNovaU1Config};

pub const IMAGE_TOKEN: &str = "<IMG_CONTEXT>";
const IMAGE_START: &str = "<img>";
const IMAGE_END: &str = "</img>";
const MIN_PIXELS: usize = 65536;
// the published code's limit for questions; its config names the larger one that generation uses
pub(crate) const MAX_PIXELS: usize = 4_194_304;
const MAX_ASPECT_RATIO: usize = 200;
const PIXELS: PixelDefaults = PixelDefaults {
    mean: [0.485, 0.456, 0.406],
    std: [0.229, 0.224, 0.225],
    filter: PilFilter::Bicubic,
};

pub struct SenseNovaImagePrompt {
    image_token: u32,
    patch_size: usize,
}

impl SenseNovaImagePrompt {
    pub fn new(cfg: &SenseNovaU1Config) -> Self {
        Self {
            image_token: cfg.image_token_id,
            patch_size: cfg.vision_config.patch_size,
        }
    }
}

/// `(height, width)` in whole cells of `cell` pixels, scaled where they hold too few or too many pixels.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#[allow(clippy::cast_precision_loss)]
fn fitted((height, width): (usize, usize), cell: usize) -> (usize, usize) {
    let sides = |scale: f64, round: fn(f64) -> f64| {
        let side = |side: usize| (round(side as f64 * scale / cell as f64) as usize).max(1) * cell;
        (side(height), side(width))
    };
    let (rows, cols) = sides(1., f64::round_ties_even);
    let scale = |pixels: usize| (pixels as f64 / (height * width) as f64).sqrt();
    if rows * cols > MAX_PIXELS {
        sides(scale(MAX_PIXELS), f64::floor)
    } else if rows * cols < MIN_PIXELS {
        sides(scale(MIN_PIXELS), f64::ceil)
    } else {
        (rows, cols)
    }
}

/// `image` over white, as the published loader flattens it.
fn opaque(image: &DynamicImage) -> DynamicImage {
    if !image.color().has_alpha() {
        return image.clone();
    }
    let rgba = image.to_rgba8();
    let flat = RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        let [r, g, b, alpha] = rgba.get_pixel(x, y).0;
        let alpha = u16::from(alpha);
        let over = |value: u8| {
            let sum = u16::from(value) * alpha + 255 * (255 - alpha);
            u8::try_from((sum + 127) / 255).unwrap_or(u8::MAX)
        };
        Rgb([r, g, b].map(over))
    });
    DynamicImage::ImageRgb8(flat)
}

impl ImagePrompt for SenseNovaImagePrompt {
    fn model(&self) -> &'static str {
        MODEL
    }

    fn placeholder(&self) -> PromptToken {
        PromptToken::Id(self.image_token)
    }

    fn attention(&self) -> MultimodalAttentionPolicy {
        MultimodalAttentionPolicy::NonCausal
    }

    // an image takes one step of the count, and its cells their row and column
    #[allow(clippy::cast_possible_truncation)]
    fn positions(&self, ids: &[u32], grids: &[ImageGrid]) -> Option<PromptPositions> {
        let mut planes = vec![vec![0u32; ids.len()]; 3];
        let runs = token_runs(ids, self.image_token);
        // images the prefix cache served may be gone, and their positions with them
        let gone = runs.len().saturating_sub(grids.len());
        let (mut at, mut next) = (0, 0);
        for (i, run) in runs.into_iter().enumerate() {
            for position in &mut planes[0][at..run.start] {
                *position = next;
                next += 1;
            }
            planes[0][run.clone()].fill(next);
            next += 1;
            if let Some(grid) = i.checked_sub(gone).and_then(|i| grids.get(i)) {
                let cols = grid.whole.1 / MERGE;
                for cell in 0..run.len() {
                    planes[1][run.start + cell] = (cell / cols) as u32;
                    planes[2][run.start + cell] = (cell % cols) as u32;
                }
            }
            at = run.end;
        }
        for position in &mut planes[0][at..] {
            *position = next;
            next += 1;
        }
        Some(PromptPositions {
            planes,
            next: next as usize,
        })
    }

    fn prepare(
        &self,
        image: &DynamicImage,
        config: &PreProcessorConfig,
    ) -> anyhow::Result<PreparedImage> {
        let size = (image.height() as usize, image.width() as usize);
        let (short, long) = (size.0.min(size.1), size.0.max(size.1));
        if short == 0 || long > MAX_ASPECT_RATIO * short {
            return Err(unusable_image(MODEL, image));
        }
        let (height, width) = fitted(size, self.patch_size * MERGE);
        let grid = (height / self.patch_size, width / self.patch_size);
        Ok(PreparedImage {
            pixels: rgb_pixels(&opaque(image), (height, width), config, &PIXELS)?,
            grid: grid.into(),
            tokens: self
                .placeholder()
                .run_between(grid.0 * grid.1 / MERGE.pow(2), [IMAGE_START, IMAGE_END]),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_image_takes_one_position() {
        const IMAGE: u32 = 9;
        let prompt = SenseNovaImagePrompt {
            image_token: IMAGE,
            patch_size: 16,
        };
        let ids = [1, 9, 9, 9, 9, 2, 3, 9, 9, 4];
        let positions = prompt
            .positions(&ids, &[(4, 4).into(), (2, 4).into()])
            .unwrap();
        assert_eq!(positions.next, 6);
        assert_eq!(positions.planes[0], [0, 1, 1, 1, 1, 2, 3, 4, 4, 5]);
        assert_eq!(positions.planes[1], [0, 0, 0, 1, 1, 0, 0, 0, 0, 0]);
        assert_eq!(positions.planes[2], [0, 0, 1, 0, 1, 0, 0, 0, 1, 0]);
        let last_only = prompt.positions(&ids, &[(2, 4).into()]).unwrap();
        assert_eq!(last_only.planes[0], positions.planes[0]);
        assert_eq!(last_only.planes[2][7..], positions.planes[2][7..]);
    }

    #[test]
    fn sides_are_whole_cells_within_the_pixel_limits() {
        assert_eq!(fitted((427, 640), 32), (416, 640));
        assert_eq!(fitted((90, 150), 32), (224, 352));
        assert_eq!(fitted((4000, 3000), 32), (2336, 1760));
        assert_eq!(fitted((336, 336), 32), (320, 320));
    }
}
