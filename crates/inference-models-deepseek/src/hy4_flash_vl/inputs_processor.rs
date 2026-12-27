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

use super::{Hy4FlashVlConfig, MODEL};

const MIN_PIXELS: usize = 4096;
const MAX_PIXELS: usize = 4_194_304;
const MAX_ASPECT_RATIO: usize = 200;
const PIXELS: PixelDefaults = PixelDefaults {
    mean: [0.5, 0.5, 0.5],
    std: [0.5, 0.5, 0.5],
    filter: PilFilter::Bicubic,
};

pub struct Hy4FlashImagePrompt {
    image_token: u32,
    patch_size: usize,
    merge_size: usize,
    pixels: (usize, usize),
}

impl Hy4FlashImagePrompt {
    pub fn new(cfg: &Hy4FlashVlConfig) -> Self {
        Self {
            image_token: cfg.image_token,
            patch_size: cfg.vision.patch_size,
            merge_size: cfg.vision.spatial_merge_size,
            pixels: (
                cfg.vision.min_pixels.unwrap_or(MIN_PIXELS),
                cfg.vision.max_pixels.unwrap_or(MAX_PIXELS),
            ),
        }
    }
}

impl ImagePrompt for Hy4FlashImagePrompt {
    fn model(&self) -> &'static str {
        MODEL
    }

    fn placeholder(&self) -> PromptToken {
        PromptToken::Id(self.image_token)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn positions(&self, ids: &[u32], grids: &[ImageGrid]) -> Option<PromptPositions> {
        let mut t_plane = vec![0u32; ids.len()];
        let mut y_plane = vec![0u32; ids.len()];
        let mut x_plane = vec![0u32; ids.len()];
        let runs = token_runs(ids, self.image_token);
        let gone = runs.len().saturating_sub(grids.len());
        let mut run_idx = 0usize;
        let mut cursor = 0usize;
        let mut pos = 0u32;

        while cursor < ids.len() {
            if let Some(run) = runs.get(run_idx)
                && run.start == cursor
            {
                if run_idx >= gone {
                    let grid = &grids[run_idx - gone];
                    let oh = grid.whole.0 / self.merge_size;
                    let ow_nl = grid.whole.1 / self.merge_size + 1;
                    for (cell, at) in (run.start..run.end).enumerate() {
                        t_plane[at] = pos;
                        y_plane[at] = pos + (cell / ow_nl) as u32;
                        x_plane[at] = pos + (cell % ow_nl) as u32;
                    }
                    pos += oh.max(ow_nl) as u32;
                } else {
                    for at in run.start..run.end {
                        t_plane[at] = pos;
                        y_plane[at] = pos;
                        x_plane[at] = pos;
                        pos += 1;
                    }
                }
                cursor = run.end;
                run_idx += 1;
            } else {
                t_plane[cursor] = pos;
                y_plane[cursor] = pos;
                x_plane[cursor] = pos;
                pos += 1;
                cursor += 1;
            }
        }

        Some(PromptPositions {
            planes: vec![t_plane, y_plane, x_plane],
            next: pos as usize,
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
        let grid = ImageGrid::from((height / self.patch_size, width / self.patch_size));
        let oh = grid.whole.0 / self.merge_size;
        let ow_nl = grid.whole.1 / self.merge_size + 1;
        let count = oh * ow_nl;
        let config = PreProcessorConfig {
            resampling: None,
            ..config.clone()
        };
        Ok(PreparedImage {
            pixels: rgb_pixels(image, (height, width), &config, &PIXELS)?,
            grid,
            tokens: vec![self.placeholder(); count],
        })
    }
}
