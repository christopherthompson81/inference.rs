use image::{DynamicImage, imageops::crop_imm};
use inference_tensor::Tensor;
use inference_vision::PilFilter;

use crate::media_inputs::{
    image_prompt::{
        ImagePrompt, PixelDefaults, PreparedImage, PromptToken, resized_rgb, rgb_pixels,
        rgb_tensor, unusable_image,
    },
    preprocessor_config::PreProcessorConfig,
};

use super::{InternVlConfig, MODEL};

pub const IMAGE_TOKEN: &str = "<IMG_CONTEXT>";
const IMAGE_START: &str = "<img>";
const IMAGE_END: &str = "</img>";
const PIXELS: PixelDefaults = PixelDefaults {
    mean: [0.485, 0.456, 0.406],
    std: [0.229, 0.224, 0.225],
    filter: PilFilter::Bicubic,
};

pub struct InternVlImagePrompt {
    image_token: PromptToken,
    tile: usize,
    tiles: std::ops::RangeInclusive<usize>,
    thumbnail: bool,
    tokens_per_tile: usize,
}

impl InternVlImagePrompt {
    pub fn new(cfg: &InternVlConfig) -> Self {
        Self {
            image_token: cfg
                .image_token_id
                .map_or(PromptToken::Text(IMAGE_TOKEN), PromptToken::Id),
            tile: cfg.vision_config.image_size.get(),
            tiles: cfg.min_dynamic_patch..=cfg.max_dynamic_patch,
            thumbnail: cfg.use_thumbnail,
            tokens_per_tile: cfg.tokens_per_tile(),
        }
    }

    /// The columns and rows of tiles nearest the image's shape; of two as near, the larger one the image half fills.
    #[allow(clippy::cast_precision_loss)]
    fn tile_grid(&self, width: usize, height: usize) -> (usize, usize) {
        let max = *self.tiles.end();
        let mut grids = (1..=max)
            .flat_map(|cols| (1..=max).map(move |rows| (cols, rows)))
            .filter(|(cols, rows)| self.tiles.contains(&(cols * rows)))
            .collect::<Vec<_>>();
        grids.sort_by_key(|(cols, rows)| cols * rows);
        let ratio = width as f64 / height as f64;
        let (mut best, mut nearest) = ((1, 1), f64::INFINITY);
        for (cols, rows) in grids {
            let apart = (ratio - cols as f64 / rows as f64).abs();
            let half_filled = 2 * width * height > self.tile.pow(2) * cols * rows;
            if apart < nearest || (apart == nearest && half_filled) {
                best = (cols, rows);
                nearest = apart;
            }
        }
        best
    }
}

impl ImagePrompt for InternVlImagePrompt {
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
        if width == 0 || height == 0 {
            return Err(unusable_image(MODEL, image));
        }
        let (cols, rows) = self.tile_grid(width, height);
        let whole = resized_rgb(image, (rows * self.tile, cols * self.tile), config, &PIXELS)?;
        let side = self.tile as u32;
        let mut tiles = (0..rows as u32)
            .flat_map(|row| (0..cols as u32).map(move |col| (row, col)))
            .map(|(row, col)| {
                let tile = crop_imm(&whole, col * side, row * side, side, side).to_image();
                rgb_tensor(&tile, config, &PIXELS)
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        if self.thumbnail && tiles.len() > 1 {
            tiles.push(rgb_pixels(image, (self.tile, self.tile), config, &PIXELS)?);
        }
        let tokens = tiles.len() * self.tokens_per_tile;
        Ok(PreparedImage {
            pixels: Tensor::stack(&tiles, 0)?,
            grid: (rows, cols).into(),
            tokens: self
                .image_token
                .run_between(tokens, [IMAGE_START, IMAGE_END]),
        })
    }
}
