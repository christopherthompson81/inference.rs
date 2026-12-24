use image::DynamicImage;
use inference_tensor::Tensor;
use inference_vision::PilFilter;

use crate::media_inputs::{
    image_prompt::{
        ImageGrid, ImagePrompt, PixelDefaults, PreparedImage, PromptPositions, PromptToken,
        rgb_pixels, unusable_image,
    },
    preprocessor_config::PreProcessorConfig,
};
use crate::vision::image_text::token_runs;

use super::{BailingMoeV3VlConfig, MODEL};

/// What the prompt's planes add to every position, as an image near the prompt's start has rows and columns below 0.
pub const POSITION_ORIGIN: u32 = 1 << 16;
pub(crate) const MAX_PIXELS: usize = 2048 * 2048;
const MIN_PIXELS: usize = 64 * 64;
const MAX_ASPECT_RATIO: usize = 200;
const RGB: usize = 3;
// "\n" as byte-level BPE writes it
const NEWLINE: &str = "\u{10a}";
const PIXELS: PixelDefaults = PixelDefaults {
    mean: [0.48145466, 0.4578275, 0.40821073],
    std: [0.26862954, 0.26130258, 0.27577711],
    filter: PilFilter::Bicubic,
};

pub struct LingImagePrompt {
    image_token: u32,
    patch_size: usize,
    merge: usize,
    frames: usize,
}

impl LingImagePrompt {
    pub fn new(cfg: &BailingMoeV3VlConfig) -> Self {
        Self {
            image_token: cfg.image_token_id,
            patch_size: cfg.vision_config.patch_size,
            merge: cfg.vision_config.spatial_merge_size,
            frames: cfg.vision_config.temporal_patch_size,
        }
    }
}

/// `(height, width)` to the nearest multiples of `factor`, scaled to have between `min` and `max` pixels.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#[allow(clippy::cast_precision_loss)]
fn smart_resize(
    (height, width): (usize, usize),
    factor: usize,
    min: usize,
    max: usize,
) -> (usize, usize) {
    let nearest = |side: usize| (side as f64 / factor as f64).round_ties_even() as usize * factor;
    let (h, w) = (nearest(height), nearest(width));
    let area = (height * width) as f64;
    if h * w > max {
        let shrink = (area / max as f64).sqrt();
        let side = |side: usize| (side as f64 / shrink / factor as f64).floor() as usize * factor;
        (side(height).max(factor), side(width).max(factor))
    } else if h * w < min {
        let grow = (min as f64 / area).sqrt();
        let side = |side: usize| (side as f64 * grow / factor as f64).ceil() as usize * factor;
        (side(height), side(width))
    } else {
        (h, w)
    }
}

impl ImagePrompt for LingImagePrompt {
    fn model(&self) -> &'static str {
        MODEL
    }

    fn placeholder(&self) -> PromptToken {
        PromptToken::Id(self.image_token)
    }

    // the text counts up through all three planes; an image keeps the position of its first token as its frame and centers
    // its rows and columns on it
    #[allow(clippy::cast_possible_truncation)]
    fn positions(&self, ids: &[u32], grids: &[ImageGrid]) -> Option<PromptPositions> {
        let mut planes = vec![Vec::new(); 3];
        let mut next = POSITION_ORIGIN;
        let mut read = 0;
        let runs = token_runs(ids, self.image_token);
        // images the prefix cache served may be gone, and their positions with them
        let gone = runs.len().saturating_sub(grids.len());
        for (i, run) in runs.into_iter().enumerate() {
            let text = (run.start - read) as u32;
            planes
                .iter_mut()
                .for_each(|plane| plane.extend(next..next + text));
            next += text;
            let grid = i.checked_sub(gone).and_then(|i| grids.get(i));
            let Some(grid) = grid else {
                planes
                    .iter_mut()
                    .for_each(|plane| plane.resize(run.end, next));
                next += 1;
                read = run.end;
                continue;
            };
            let (rows, columns) = grid.whole;
            let (rows, columns) = ((rows / self.merge) as u32, (columns / self.merge) as u32);
            for row in 0..rows {
                for column in 0..columns {
                    planes[0].push(next);
                    planes[1].push(next + row - (rows - 1) / 2);
                    planes[2].push(next + column - (columns - 1) / 2);
                }
            }
            next += 1;
            read = run.end;
        }
        let text = (ids.len() - read) as u32;
        planes
            .iter_mut()
            .for_each(|plane| plane.extend(next..next + text));
        Some(PromptPositions {
            planes,
            next: (next + text - POSITION_ORIGIN) as usize,
        })
    }

    fn after_marker(&self) -> Vec<PromptToken> {
        vec![PromptToken::Text(NEWLINE)]
    }

    fn prepare(
        &self,
        image: &DynamicImage,
        config: &PreProcessorConfig,
    ) -> anyhow::Result<PreparedImage> {
        let (patch, merge) = (self.patch_size, self.merge);
        let (height, width) = (image.height() as usize, image.width() as usize);
        if height.min(width) == 0 || height.max(width) > MAX_ASPECT_RATIO * height.min(width) {
            return Err(unusable_image(MODEL, image));
        }
        let (height, width) = smart_resize(
            (height, width),
            patch * merge,
            config.min_pixels.unwrap_or(MIN_PIXELS),
            config.max_pixels.unwrap_or(MAX_PIXELS),
        );
        let grid = (height / patch, width / patch);
        // (cell row, cell column, row in cell, column in cell, channel, y, x)
        let pixels = rgb_pixels(image, (height, width), config, &PIXELS)?
            .reshape(&[
                RGB,
                grid.0 / merge,
                merge,
                patch,
                grid.1 / merge,
                merge,
                patch,
            ])?
            .permute(vec![1, 4, 2, 5, 0, 3, 6])?
            .reshape((grid.0 * grid.1, RGB, patch * patch))?;
        // a still image is every frame of its temporal patch
        let pixels = Tensor::stack(&vec![pixels; self.frames], 2)?.flatten_from(1)?;
        let count = grid.0 * grid.1 / (merge * merge);
        Ok(PreparedImage {
            pixels,
            grid: grid.into(),
            tokens: vec![self.placeholder(); count],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const IMAGE: u32 = 9;

    #[test]
    fn resizes_as_the_published_processor() {
        let resized = |size| smart_resize(size, 32, MIN_PIXELS, MAX_PIXELS);
        assert_eq!(resized((480, 640)), (480, 640));
        assert_eq!(resized((3000, 4000)), (1760, 2336));
        assert_eq!(resized((20, 30)), (64, 96));
        assert_eq!(resized((80, 112)), (64, 128));
    }

    #[test]
    fn an_images_rows_and_columns_center_on_its_frame() {
        let prompt = LingImagePrompt {
            image_token: IMAGE,
            patch_size: 16,
            merge: 2,
            frames: 2,
        };
        let ids = [1, IMAGE, IMAGE, IMAGE, IMAGE, IMAGE, IMAGE, 2, 3];
        let PromptPositions { planes, next } = prompt.positions(&ids, &[(4, 6).into()]).unwrap();
        let planes: Vec<Vec<i64>> = planes
            .iter()
            .map(|plane| {
                plane
                    .iter()
                    .map(|&p| i64::from(p) - i64::from(POSITION_ORIGIN))
                    .collect()
            })
            .collect();
        assert_eq!(planes[0], [0, 1, 1, 1, 1, 1, 1, 2, 3]);
        assert_eq!(planes[1], [0, 1, 1, 1, 2, 2, 2, 2, 3]);
        assert_eq!(planes[2], [0, 0, 1, 2, 0, 1, 2, 2, 3]);
        assert_eq!(next, 4);
    }
}
