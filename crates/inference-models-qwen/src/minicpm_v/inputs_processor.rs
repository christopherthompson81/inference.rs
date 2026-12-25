#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use image::{DynamicImage, RgbImage, imageops::crop_imm};
use inference_nn::vision::image_text::token_runs;
use inference_tensor::Tensor;
use inference_vision::PilFilter;

use crate::media_inputs::{
    image_prompt::{
        ImageGrid, ImagePrompt, PixelDefaults, PreparedImage, PromptPositions, PromptToken,
        SliceGrid, resized_rgb, rgb_tensor, unusable_image,
    },
    preprocessor_config::PreProcessorConfig,
};

use super::{MODEL, MiniCpmVConfig, config::MropeMode};

const RGB: usize = 3;
const PIXELS: PixelDefaults = PixelDefaults {
    mean: [0.5; 3],
    std: [0.5; 3],
    filter: PilFilter::Bicubic,
};
const IMAGE: [&str; 2] = ["<image>", "</image>"];
const SLICE: [&str; 2] = ["<slice>", "</slice>"];
const IMAGE_ID: [&str; 2] = ["<image_id>", "</image_id>"];
// as byte-level vocabularies spell it
const NEWLINE: &str = "\u{10a}";
const DIGITS: [&str; 10] = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"];

pub struct MiniCpmVImagePrompt {
    image_token: u32,
    video_token: Option<u32>,
    newline_id: Option<u32>,
    patch_size: usize,
    // patches along one side of a token
    token_side: usize,
    scale_resolution: usize,
    max_slice_nums: usize,
    canvas: bool,
}

/// The multiple of `unit` nearest `length`, and one at least.
fn nearest_multiple(length: f64, unit: usize) -> usize {
    let units = (length / unit as f64).round_ties_even() as usize;
    units.max(1) * unit
}

/// The rows and columns of slices an image is cut into; `None` where the overview shows all of it.
fn slice_layout(
    (height, width): (usize, usize),
    max_slices: usize,
    scale: usize,
) -> Option<(usize, usize)> {
    let log_ratio = (width as f64 / height as f64).ln();
    let slices = (width * height).div_ceil(scale * scale).min(max_slices);
    if slices <= 1 {
        return None;
    }
    let (mut best, mut least) = ((1, 1), f64::INFINITY);
    for count in (slices - 1..=slices + 1).filter(|&count| count != 1 && count <= max_slices) {
        for rows in (1..=count).filter(|&rows| count.is_multiple_of(rows)) {
            let columns = count / rows;
            let apart = (log_ratio - (columns as f64 / rows as f64).ln()).abs();
            if apart < least || (apart == least && rows > best.0) {
                best = (rows, columns);
                least = apart;
            }
        }
    }
    Some(best)
}

/// `torch.linspace(0, last, count).round()`
fn spread(last: usize, count: usize) -> Vec<u32> {
    let last = last as f32;
    let step = match count {
        1 => 0.0,
        _ => last / (count - 1) as f32,
    };
    (0..count)
        .map(|i| match i < count / 2 || count == 1 {
            true => step * i as f32,
            false => last - step * (count - 1 - i) as f32,
        })
        .map(|at| at.round_ties_even() as u32)
        .collect()
}

/// A prompt's positions as they are laid out, one plane each for time, height and width.
struct Canvas {
    planes: [Vec<u32>; 3],
    next: u32,
}

impl Canvas {
    fn text(&mut self, tokens: std::ops::Range<usize>) {
        for token in tokens {
            self.set(token, [self.next; 3]);
            self.next += 1;
        }
    }

    fn set(&mut self, token: usize, position: [u32; 3]) {
        for (plane, position) in self.planes.iter_mut().zip(position) {
            plane[token] = position;
        }
    }

    fn cells(&mut self, first: usize, origin: u32, rows: &[u32], columns: &[u32]) {
        let cells = rows
            .iter()
            .flat_map(|row| columns.iter().map(move |column| (row, column)));
        for (cell, (row, column)) in cells.enumerate() {
            self.set(first + cell, [origin, origin + row, origin + column]);
        }
    }
}

impl MiniCpmVImagePrompt {
    pub fn new(cfg: &MiniCpmVConfig) -> Self {
        Self {
            image_token: cfg.image_token_id,
            video_token: cfg.video_token(),
            newline_id: cfg.newline_id,
            patch_size: cfg.vision_config.patch_size,
            token_side: cfg.downsample_mode.side(),
            scale_resolution: cfg.scale_resolution,
            max_slice_nums: cfg.max_slice_nums,
            canvas: cfg.mrope_mode == Some(MropeMode::Canvas),
        }
    }

    fn tokens(&self, (rows, columns): (usize, usize)) -> (usize, usize) {
        (rows / self.token_side, columns / self.token_side)
    }

    /// Whole tokens near an image's size, `enlarge`d or shrunk to about `scale` by `scale` pixels.
    fn token_size(
        &self,
        (height, width): (usize, usize),
        scale: usize,
        enlarge: bool,
    ) -> (usize, usize) {
        let (mut height, mut width) = (height as f64, width as f64);
        if height * width > (scale * scale) as f64 || enlarge {
            let ratio = width / height;
            height = (scale as f64 / ratio.sqrt()).trunc();
            width = (height * ratio).trunc();
        }
        let unit = self.patch_size * self.token_side;
        (
            nearest_multiple(height, unit),
            nearest_multiple(width, unit),
        )
    }

    /// `(patches, 3, patch, patch)`, row by row.
    fn patches(&self, image: &RgbImage, config: &PreProcessorConfig) -> anyhow::Result<Tensor> {
        let patch = self.patch_size;
        let rows = image.height() as usize / patch;
        let columns = image.width() as usize / patch;
        Ok(rgb_tensor(image, config, &PIXELS)?
            .reshape((RGB, rows, patch, columns, patch))?
            .permute((1, 3, 0, 2, 4))?
            .reshape((rows * columns, RGB, patch, patch))?)
    }

    fn grid(&self, (height, width): (usize, usize)) -> (usize, usize) {
        (height / self.patch_size, width / self.patch_size)
    }

    // the tokens of one image from its opening marker on; returns the token after it
    fn lay_out(
        &self,
        canvas: &mut Canvas,
        ids: &[u32],
        first: usize,
        grid: &ImageGrid,
        slices: &[std::ops::Range<usize>],
    ) -> usize {
        let origin = canvas.next;
        let (rows, columns) = self.tokens(grid.whole);
        let end_of_overview = first + 1 + rows * columns;
        let (slice_columns, slice_size) = match grid.slices {
            Some(slices) => (slices.layout.1, self.tokens(slices.patches)),
            None => (1, (rows, columns)),
        };
        let slice_rows = slices.len().max(1) / slice_columns;
        let (height, width) = (slice_rows * slice_size.0, slice_columns * slice_size.1);
        // a line break behind the image counts as its own
        let mut end = slices.last().map_or(end_of_overview, |slice| slice.end) + 1;
        while end < ids.len() && Some(ids[end]) == self.newline_id {
            end += 1;
        }
        for token in first..end {
            canvas.set(token, [origin; 3]);
        }
        let outside = origin.saturating_sub(1);
        canvas.set(first, [origin, outside, outside]);
        let corner = [origin, origin + height as u32, origin + width as u32];
        canvas.set(end_of_overview, corner);
        let (down, across) = (spread(height - 1, rows), spread(width - 1, columns));
        canvas.cells(first + 1, origin, &down, &across);
        for (i, slice) in slices.iter().enumerate() {
            let top = (i / slice_columns * slice_size.0) as u32;
            let left = (i % slice_columns * slice_size.1) as u32;
            let rows = (top..top + slice_size.0 as u32).collect::<Vec<_>>();
            let columns = (left..left + slice_size.1 as u32).collect::<Vec<_>>();
            let (bottom, right) = (rows[rows.len() - 1], columns[columns.len() - 1]);
            canvas.set(slice.start - 1, [origin, origin + top, origin + left]);
            canvas.set(slice.end, [origin, origin + bottom, origin + right]);
            canvas.cells(slice.start, origin, &rows, &columns);
            let ends_row = (i + 1) % slice_columns == 0 && i + 1 < slices.len();
            if ends_row {
                let past_edge = [origin, origin + bottom, origin + width as u32];
                canvas.set(slice.end + 1, past_edge);
            }
        }
        canvas.next = origin + height.max(width) as u32 + 1;
        end
    }
}

impl ImagePrompt for MiniCpmVImagePrompt {
    fn model(&self) -> &'static str {
        MODEL
    }

    fn placeholder(&self) -> PromptToken {
        PromptToken::Id(self.image_token)
    }

    fn video_placeholder(&self) -> Option<PromptToken> {
        self.video_token.map(PromptToken::Id)
    }

    fn positions(&self, ids: &[u32], grids: &[ImageGrid]) -> Option<PromptPositions> {
        if !self.canvas {
            return None;
        }
        let mut canvas = Canvas {
            planes: std::array::from_fn(|_| vec![0; ids.len()]),
            next: 0,
        };
        // a frame is laid out as an image is
        let as_image = |&id: &u32| match Some(id) == self.video_token {
            true => self.image_token,
            false => id,
        };
        let runs = ids.iter().map(as_image).collect::<Vec<_>>();
        let runs = token_runs(&runs, self.image_token);
        let (mut runs, mut at) = (runs.as_slice(), 0);
        for grid in grids {
            let count = grid.slices.map_or(0, |s| s.layout.0 * s.layout.1);
            let overview;
            (overview, runs) = runs.split_first()?;
            let slices;
            (slices, runs) = runs.split_at_checked(count)?;
            let first = overview.start - 1;
            canvas.text(at..first);
            at = self.lay_out(&mut canvas, ids, first, grid, slices);
        }
        canvas.text(at..ids.len());
        Some(PromptPositions {
            planes: canvas.planes.into(),
            next: canvas.next as usize,
        })
    }

    fn positions_need_every_image(&self) -> bool {
        self.canvas
    }

    fn label(&self, index: usize, config: &PreProcessorConfig) -> Vec<PromptToken> {
        if !config.use_image_id.unwrap_or(true) {
            return Vec::new();
        }
        let digits = index.to_string();
        let digits = digits
            .bytes()
            .map(|digit| DIGITS[usize::from(digit - b'0')]);
        std::iter::once(IMAGE_ID[0])
            .chain(digits)
            .chain([IMAGE_ID[1]])
            .map(PromptToken::Text)
            .collect()
    }

    fn prepare(
        &self,
        image: &DynamicImage,
        config: &PreProcessorConfig,
    ) -> anyhow::Result<PreparedImage> {
        let size = (image.height() as usize, image.width() as usize);
        if size.0 == 0 || size.1 == 0 {
            return Err(unusable_image(MODEL, image));
        }
        let scale = config.scale_resolution.unwrap_or(self.scale_resolution);
        let max_slices = config.max_slice_nums.unwrap_or(self.max_slice_nums);
        let layout = match config.slice_mode {
            Some(false) => None,
            _ => slice_layout(size, max_slices, scale),
        };
        let whole = self.token_size(size, scale, layout.is_none());
        let run = |grid, markers| {
            let (rows, columns) = self.tokens(grid);
            self.placeholder().run_between(rows * columns, markers)
        };
        let mut grid = ImageGrid::from(self.grid(whole));
        let overview = resized_rgb(image, whole, config, &PIXELS)?;
        let mut pixels = vec![self.patches(&overview, config)?];
        let mut tokens = run(grid.whole, IMAGE);
        if let Some(layout @ (rows, columns)) = layout {
            let near = (
                nearest_multiple(size.0 as f64, rows) / rows,
                nearest_multiple(size.1 as f64, columns) / columns,
            );
            let slice = self.token_size(near, scale, true);
            let refined = (slice.0 * rows, slice.1 * columns);
            let refined = resized_rgb(image, refined, config, &PIXELS)?;
            let slices = SliceGrid {
                layout,
                patches: self.grid(slice),
            };
            let (height, width) = (slice.0 as u32, slice.1 as u32);
            for row in 0..rows as u32 {
                if row > 0 {
                    tokens.push(PromptToken::Text(NEWLINE));
                }
                for column in 0..columns as u32 {
                    let cut = crop_imm(&refined, column * width, row * height, width, height);
                    pixels.push(self.patches(&cut.to_image(), config)?);
                    tokens.extend(run(slices.patches, SLICE));
                }
            }
            grid.slices = Some(slices);
        }
        Ok(PreparedImage {
            pixels: Tensor::cat(&pixels, 0)?,
            grid,
            tokens,
        })
    }
}
