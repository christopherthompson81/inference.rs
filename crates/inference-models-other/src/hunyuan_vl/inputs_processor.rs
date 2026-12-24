use image::DynamicImage;
use inference_nn::media_inputs::{
    image_prompt::{
        ImageGrid, ImagePrompt, PixelDefaults, PreparedImage, PromptPositions, PromptToken,
        fitted_cells, rgb_pixels, unusable_image,
    },
    preprocessor_config::PreProcessorConfig,
};
use inference_nn::vision::image_text::token_runs;
use inference_vision::PilFilter;

use super::{HunyuanVlConfig, IMAGE_PLANES, MODEL};

const MIN_PIXELS: usize = 512 * 512;
const MAX_PIXELS: usize = 2048 * 2048;
const MAX_ASPECT_RATIO: usize = 200;
const PIXELS: PixelDefaults = PixelDefaults {
    mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
    std: [0.268_629_54, 0.261_302_58, 0.275_777_11],
    filter: PilFilter::Bicubic,
};
/// What stands before and after an image's rows.
const MARKS: usize = 2;

pub struct HunyuanImagePrompt {
    image_token: u32,
    patch_size: usize,
    merge_size: usize,
    planes: usize,
    pixels: (usize, usize),
}

impl HunyuanImagePrompt {
    pub fn new(cfg: &HunyuanVlConfig) -> Self {
        Self {
            image_token: cfg.image_token,
            patch_size: cfg.vision.patch_size,
            merge_size: cfg.vision.spatial_merge_size,
            planes: cfg.sections.len(),
            pixels: (
                cfg.vision.min_pixels.unwrap_or(MIN_PIXELS),
                cfg.vision.max_pixels.unwrap_or(MAX_PIXELS),
            ),
        }
    }

    /// The tokens of one row, its newline included.
    fn row_len(&self, grid: &ImageGrid) -> usize {
        grid.whole.1 / self.merge_size + 1
    }
}

impl ImagePrompt for HunyuanImagePrompt {
    fn model(&self) -> &'static str {
        MODEL
    }

    fn placeholder(&self) -> PromptToken {
        PromptToken::Id(self.image_token)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn positions(&self, ids: &[u32], grids: &[ImageGrid]) -> Option<PromptPositions> {
        let count = (0..ids.len() as u32).collect::<Vec<_>>();
        let mut planes = vec![count; self.planes];
        let runs = token_runs(ids, self.image_token);
        // images the prefix cache served may be gone, and their positions with them
        let gone = runs.len().saturating_sub(grids.len());
        for (index, run) in runs.into_iter().enumerate().skip(gone) {
            let row_len = self.row_len(&grids[index - gone]);
            let [columns, rows, images] = &mut planes[self.planes - IMAGE_PLANES..] else {
                unreachable!("three planes were taken")
            };
            for (cell, at) in (run.start + 1..run.end - 1).enumerate() {
                columns[at] = (cell % row_len) as u32;
                rows[at] = (cell / row_len) as u32;
                images[at] = index as u32;
            }
        }
        Some(PromptPositions {
            planes,
            next: ids.len(),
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
        let limit = |pixels: Option<usize>, edge: &str, default: usize| {
            let size = || config.size.as_ref()?.get(edge).map(|&size| size as usize);
            pixels.or_else(size).unwrap_or(default)
        };
        let min = limit(config.min_pixels, "shortest_edge", self.pixels.0);
        let max = limit(config.max_pixels, "longest_edge", self.pixels.1);
        let (height, width) = fitted_cells(size, self.patch_size * self.merge_size, (min, max));
        // the published code resizes with Pillow's default, whatever filter its config names
        let config = PreProcessorConfig {
            resampling: None,
            ..config.clone()
        };
        let grid = ImageGrid::from((height / self.patch_size, width / self.patch_size));
        let tokens = grid.whole.0 / self.merge_size * self.row_len(&grid) + MARKS;
        Ok(PreparedImage {
            pixels: rgb_pixels(image, (height, width), &config, &PIXELS)?,
            grid,
            tokens: vec![self.placeholder(); tokens],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_images_cells_keep_their_count_beside_column_row_and_image() {
        const IMAGE: u32 = 9;
        let prompt = HunyuanImagePrompt {
            image_token: IMAGE,
            patch_size: 16,
            merge_size: 2,
            planes: 4,
            pixels: (MIN_PIXELS, MAX_PIXELS),
        };
        // a 2x4 grid is one row of two cells and a newline, between two marks
        let ids = [1, 9, 9, 9, 9, 9, 2, 9, 9, 9, 9, 9, 9, 3];
        let grids = [(2, 4).into(), (4, 2).into()];
        let positions = prompt.positions(&ids, &grids).unwrap();
        assert_eq!(positions.next, ids.len());
        let count = (0..14).collect::<Vec<_>>();
        assert_eq!(positions.planes[0], count);
        assert_eq!(
            positions.planes[1],
            [0, 1, 0, 1, 2, 5, 6, 7, 0, 1, 0, 1, 12, 13]
        );
        assert_eq!(
            positions.planes[2],
            [0, 1, 0, 0, 0, 5, 6, 7, 0, 0, 1, 1, 12, 13]
        );
        assert_eq!(
            positions.planes[3],
            [0, 1, 0, 0, 0, 5, 6, 7, 1, 1, 1, 1, 12, 13]
        );
        let last_only = prompt.positions(&ids, &grids[1..]).unwrap();
        assert_eq!(last_only.planes[3][7..], positions.planes[3][7..]);
    }
}
