use image::{DynamicImage, Rgb, RgbImage, imageops::overlay};
use inference_nn::media_inputs::{
    image_prompt::{ImagePrompt, PreparedImage, PromptToken, unusable_image},
    preprocessor_config::PreProcessorConfig,
    vision_common::normalize_rgb_chw,
};
use inference_tensor::{Device, Tensor};
use inference_vision::{PilFilter, aa_bilinear_resize_planar, pil_resize};

use super::vision::{CROP_SIDE, StepVisionConfig, StepVl};

const RGB: usize = 3;
// the published processor's numbers, which no config carries
const MEAN: [f64; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const STD: [f64; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_11];
const MAX_SIDE: usize = 3024;
const THIN_SIDE: usize = 32;
const THIN_RATIO: f64 = 4.0;
const WHOLE_SIDE: usize = 728;
const SQUARE_RATIO: f64 = 1.5;
const EXTRA_CROP: f64 = 0.2;
// the tokens around an image's or a crop's
const RUN_ENDS: usize = 2;

pub struct StepImagePrompt {
    model: &'static str,
    image_token: PromptToken,
    vision: StepVisionConfig,
}

/// The side of the square crops an image of `long` by `short` is also read in, if it is.
#[allow(clippy::cast_precision_loss)]
fn crop_window(long: usize, short: usize) -> Option<usize> {
    let ratio = long as f64 / short as f64;
    if long <= WHOLE_SIDE {
        return (ratio > SQUARE_RATIO).then_some(short);
    }
    Some(match ratio > THIN_RATIO {
        true => short.min(CROP_SIDE),
        false => CROP_SIDE,
    })
}

/// `side` as a whole number of windows, one more past a fifth of one; a side short of one window stays.
#[allow(clippy::cast_precision_loss)]
fn crop_side(side: usize, window: usize) -> usize {
    if side < window {
        return side;
    }
    let past = side as f64 / window as f64 - (side / window) as f64;
    window * (side / window + usize::from(past > EXTRA_CROP))
}

/// The sides an image is resized to for its crops, the window they are cut by, and their rows and columns.
struct Crops {
    size: (usize, usize),
    window: usize,
    layout: (usize, usize),
}

impl Crops {
    fn of(width: usize, height: usize) -> Option<Self> {
        let window = crop_window(width.max(height), width.min(height))?;
        let (width, height) = (crop_side(width, window), crop_side(height, window));
        Some(Self {
            size: (width, height),
            window,
            layout: (height.div_ceil(window), width.div_ceil(window)),
        })
    }
}

fn resized(image: RgbImage, (width, height): (usize, usize)) -> anyhow::Result<RgbImage> {
    let size = (image.width() as usize, image.height() as usize);
    if size == (width, height) {
        return Ok(image);
    }
    let pixels = pil_resize(
        image.as_raw(),
        RGB,
        size,
        (width, height),
        PilFilter::Bilinear,
    );
    Ok(
        RgbImage::from_raw(u32::try_from(width)?, u32::try_from(height)?, pixels)
            .expect("the buffer holds width * height pixels"),
    )
}

/// `image` normalized, then resized to `side` a side.
fn tower_pixels(image: &RgbImage, side: usize) -> Vec<f32> {
    let size = (image.height() as usize, image.width() as usize);
    let pixels = normalize_rgb_chw(image, MEAN, STD);
    if size == (side, side) {
        return pixels;
    }
    aa_bilinear_resize_planar(&pixels, RGB, size, (side, side))
}

impl StepImagePrompt {
    pub fn new(cfg: &StepVl) -> Self {
        Self {
            model: cfg.model,
            image_token: PromptToken::Id(cfg.image_token),
            vision: cfg.vision.clone(),
        }
    }

    /// The tokens of the longest image it makes of one it does not have to shrink: a strip, cut into the most crops.
    pub fn longest_image_tokens(&self) -> usize {
        let run = |side| self.vision.features_across(side).pow(2) + RUN_ENDS;
        let strips = (THIN_SIDE..=MAX_SIDE).filter_map(|width| Crops::of(width, MAX_SIDE));
        let crops = strips.map(|crops| {
            let (rows, columns) = crops.layout;
            rows * columns * run(CROP_SIDE) + rows - 1
        });
        // the first and the last token are no placeholders
        crops.max().unwrap_or(0) + run(self.vision.image_size) - RUN_ENDS
    }

    fn run(&self, side: usize, around: [&'static str; 2]) -> Vec<PromptToken> {
        let features = self.vision.features_across(side).pow(2);
        self.image_token.run_between(features, around)
    }
}

impl ImagePrompt for StepImagePrompt {
    fn model(&self) -> &'static str {
        self.model
    }

    fn placeholder(&self) -> PromptToken {
        self.image_token
    }

    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    #[allow(clippy::cast_sign_loss)]
    fn prepare(
        &self,
        image: &DynamicImage,
        _config: &PreProcessorConfig,
    ) -> anyhow::Result<PreparedImage> {
        let mut rgb = image.to_rgb8();
        let sides = |rgb: &RgbImage| (rgb.width() as usize, rgb.height() as usize);
        let (width, height) = sides(&rgb);
        let (long, short) = (width.max(height), width.min(height));
        if short == 0 {
            return Err(unusable_image(self.model, image));
        }
        if short < THIN_SIDE && long as f64 / short as f64 > THIN_RATIO {
            let side = u32::try_from(long)?;
            let mut square = RgbImage::from_pixel(side, side, Rgb([0; RGB]));
            overlay(&mut square, &rgb, 0, 0);
            rgb = square;
        }
        let (width, height) = sides(&rgb);
        let long = width.max(height);
        if long > MAX_SIDE {
            let scale = MAX_SIDE as f64 / long as f64;
            let scaled = |side: usize| (side as f64 * scale) as usize;
            let (width, height) = (scaled(width), scaled(height));
            if width.min(height) == 0 {
                return Err(unusable_image(self.model, image));
            }
            rgb = resized(rgb, (width, height))?;
        }

        let mut pixels = Vec::new();
        let mut tokens = Vec::new();
        let mut layout = None;
        let (width, height) = sides(&rgb);
        if let Some(crops) = Crops::of(width, height) {
            let (window, (rows, columns)) = (crops.window, crops.layout);
            let whole = resized(rgb.clone(), crops.size)?;
            for index in 0..rows * columns {
                let (row, column) = (index / columns, index % columns);
                // a side short of the window leaves the rest of the crop black
                let side = u32::try_from(window)?;
                let mut crop = RgbImage::from_pixel(side, side, Rgb([0; RGB]));
                let at = |index: usize| i64::try_from(index * window).map(|at| -at);
                overlay(&mut crop, &whole, at(column)?, at(row)?);
                pixels.extend(tower_pixels(&crop, CROP_SIDE));
                if index > 0 && column == 0 {
                    tokens.push(PromptToken::Text("<patch_newline>"));
                }
                tokens.extend(self.run(CROP_SIDE, ["<patch_start>", "<patch_end>"]));
            }
            layout = Some((rows, columns));
        }
        pixels.extend(tower_pixels(&rgb, self.vision.image_size));
        tokens.extend(self.run(self.vision.image_size, ["<im_start>", "<im_end>"]));
        let len = pixels.len();
        Ok(PreparedImage {
            pixels: Tensor::from_vec(pixels, len, &Device::Cpu)?,
            grid: self.vision.grid(layout),
            tokens,
        })
    }
}
