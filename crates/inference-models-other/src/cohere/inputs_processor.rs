use image::{DynamicImage, imageops::crop_imm};
use inference_nn::media_inputs::{
    image_prompt::{
        ImagePrompt, PixelDefaults, PreparedImage, PromptToken, resized_rgb, rgb_pixels,
        rgb_tensor, unusable_image,
    },
    preprocessor_config::PreProcessorConfig,
};
use inference_tensor::Tensor;
use inference_vision::PilFilter;

use super::vision::{Cohere2VisionConfig, MODEL};

const IMAGE_START: &str = "<|START_OF_IMG|>";
const TILE_END: &str = "<|IMG_LINE_BREAK|>";
const IMAGE_END: &str = "<|END_OF_IMG|>";
const PIXELS: PixelDefaults = PixelDefaults {
    mean: [0.5; 3],
    std: [0.5; 3],
    filter: PilFilter::Bicubic,
};

/// The tiles the tower reads of an image cut into `tiles`: one more shows all of it.
fn with_thumbnail(tiles: usize) -> usize {
    tiles + usize::from(tiles > 1)
}

pub struct Cohere2ImagePrompt {
    image_token: PromptToken,
    tile: usize,
    max_tiles: usize,
    tokens_per_tile: usize,
}

impl Cohere2ImagePrompt {
    pub fn new(cfg: &Cohere2VisionConfig) -> Self {
        Self {
            image_token: PromptToken::Id(cfg.image_token_id),
            tile: cfg.vision_config.image_size,
            max_tiles: cfg.max_splits_per_img,
            tokens_per_tile: cfg.tokens_per_tile(),
        }
    }

    fn max_tiles(&self, config: &PreProcessorConfig) -> usize {
        config.max_patches.unwrap_or(self.max_tiles)
    }

    /// The tokens from the first of its placeholders to the last where an image is read as `tiles`.
    fn span(&self, tiles: usize) -> usize {
        (tiles * (self.tokens_per_tile + 1)).saturating_sub(1)
    }

    /// The tokens of the longest image it makes.
    pub fn longest_image_tokens(&self, config: &PreProcessorConfig) -> usize {
        self.span(with_thumbnail(self.max_tiles(config)))
    }

    /// The columns and rows of tiles the image fits with the least enlarging, or the least shrinking where none holds it.
    #[allow(clippy::cast_precision_loss)]
    fn tile_grid(&self, width: usize, height: usize, max_tiles: usize) -> (usize, usize) {
        let mut grids = (1..=max_tiles)
            .flat_map(|cols| (1..=max_tiles / cols).map(move |rows| (cols, rows)))
            .collect::<Vec<_>>();
        grids.sort_by_key(|(cols, rows)| cols * rows);
        let scale = |&(cols, rows): &(usize, usize)| {
            let wide = (cols * self.tile) as f64 / width as f64;
            wide.min((rows * self.tile) as f64 / height as f64)
        };
        let mut best = grids[0];
        for grid in &grids[1..] {
            let (new, old) = (scale(grid), scale(&best));
            let better = match (new >= 1., old >= 1.) {
                (true, true) => new < old,
                (false, false) => new > old,
                (holds, _) => holds,
            };
            if better {
                best = *grid;
            }
        }
        best
    }
}

impl ImagePrompt for Cohere2ImagePrompt {
    fn model(&self) -> &'static str {
        MODEL
    }

    fn placeholder(&self) -> PromptToken {
        self.image_token
    }

    #[allow(clippy::cast_possible_truncation)]
    fn prepare(
        &self,
        image: &DynamicImage,
        config: &PreProcessorConfig,
    ) -> anyhow::Result<PreparedImage> {
        let (width, height) = (image.width() as usize, image.height() as usize);
        let max_tiles = self.max_tiles(config);
        if width == 0 || height == 0 || max_tiles == 0 {
            return Err(unusable_image(MODEL, image));
        }
        let (cols, rows) = self.tile_grid(width, height, max_tiles);
        let whole = resized_rgb(image, (rows * self.tile, cols * self.tile), config, &PIXELS)?;
        let side = self.tile as u32;
        let mut tiles = (0..rows as u32)
            .flat_map(|row| (0..cols as u32).map(move |col| (row, col)))
            .map(|(row, col)| {
                let tile = crop_imm(&whole, col * side, row * side, side, side).to_image();
                rgb_tensor(&tile, config, &PIXELS)
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        if with_thumbnail(tiles.len()) > tiles.len() {
            tiles.push(rgb_pixels(image, (self.tile, self.tile), config, &PIXELS)?);
        }
        let mut tokens = vec![PromptToken::Text(IMAGE_START)];
        for _ in &tiles {
            tokens.extend(vec![self.image_token; self.tokens_per_tile]);
            tokens.push(PromptToken::Text(TILE_END));
        }
        tokens.push(PromptToken::Text(IMAGE_END));
        Ok(PreparedImage {
            pixels: Tensor::stack(&tiles, 0)?,
            grid: (rows, cols).into(),
            tokens,
        })
    }
}
