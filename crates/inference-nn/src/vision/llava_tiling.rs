//! LLaVA-Next image tiling: the any-resolution grid, padding and unpadding, shared by the models built on it.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::too_many_arguments
)]
use crate::media_inputs::preprocessor_config::PreProcessorConfig;
use image::{DynamicImage, GenericImageView, Rgb, RgbImage, imageops::overlay};
use inference_tensor::{DType, Device, Result, Tensor};
use inference_vision::{PilFilter, resize_exact};
use std::cmp::min;

// transformers' unpad rounds to 7 decimals before truncating
const UNPAD_ROUNDING: f64 = 1e7;

/// Python's `int(round(x, 7))`.
fn round7_trunc(x: f64) -> usize {
    ((x * UNPAD_ROUNDING).round() / UNPAD_ROUNDING).trunc() as usize
}

/// The feature grid's `(rows, cols)` once LLaVA-Next unpads the tiles' `(rows, cols)` to an `(height, width)` image.
pub fn unpadded_grid(grid: (usize, usize), image: (usize, usize)) -> (usize, usize) {
    let (rows, cols) = grid;
    let (height, width) = (image.0 as f64, image.1 as f64);
    if width / height > cols as f64 / rows as f64 {
        let new_rows = round7_trunc(height * (cols as f64 / width));
        let padding = (rows - new_rows) / 2;
        (rows - 2 * padding, cols)
    } else {
        let new_cols = round7_trunc(width * (rows as f64 / height));
        let padding = (cols - new_cols) / 2;
        (rows, cols - 2 * padding)
    }
}

pub fn resize_and_pad_image(
    image: &DynamicImage,
    target_resolution: (u32, u32),
    filter: PilFilter,
) -> DynamicImage {
    let (original_width, original_height) = image.dimensions();
    let original_width_f = f64::from(original_width);
    let original_height_f = f64::from(original_height);
    let (target_width, target_height) = target_resolution;
    let target_width_f = f64::from(target_width);
    let target_height_f = f64::from(target_height);
    let scale_w = target_width_f / original_width_f;
    let scale_h = target_height_f / original_height_f;
    let (new_width, new_height) = if scale_w < scale_h {
        (
            target_width,
            min((original_height_f * scale_w).ceil() as u32, target_height),
        )
    } else {
        (
            min((original_width_f * scale_h).ceil() as u32, target_width),
            target_height,
        )
    };
    let resized_image = resize_exact(image, new_width, new_height, filter);
    let mut new_image = DynamicImage::new_rgb8(target_width, target_height);
    let (paste_x, paste_y) =
        calculate_middle((target_width, target_height), (new_width, new_height));
    overlay(
        &mut new_image,
        &resized_image,
        paste_x.into(),
        paste_y.into(),
    );
    new_image
}

pub fn divide_to_samples(image: &DynamicImage, crop_size: (u32, u32)) -> Vec<DynamicImage> {
    let (width, height) = image.dimensions();
    let mut samples = Vec::new();
    for y in (0..height).step_by(crop_size.1 as usize) {
        for x in (0..width).step_by(crop_size.0 as usize) {
            let patch = image.crop_imm(x, y, crop_size.0, crop_size.1);
            samples.push(patch);
        }
    }
    samples
}

pub fn calculate_middle(image_size: (u32, u32), center_size: (u32, u32)) -> (u32, u32) {
    let (width, height) = image_size;
    let (center_width, center_height) = center_size;
    (
        width.saturating_sub(center_width) / 2,
        height.saturating_sub(center_height) / 2,
    )
}

pub fn expand2square(image: &DynamicImage, background_color: Rgb<u8>) -> DynamicImage {
    let (width, height) = image.dimensions();
    match width.cmp(&height) {
        std::cmp::Ordering::Less => {
            let mut new_image =
                DynamicImage::from(RgbImage::from_pixel(height, height, background_color));
            overlay(&mut new_image, image, ((height - width) / 2) as i64, 0);
            new_image
        }
        std::cmp::Ordering::Equal => image.clone(),
        std::cmp::Ordering::Greater => {
            let mut new_image =
                DynamicImage::from(RgbImage::from_pixel(width, width, background_color));
            overlay(&mut new_image, image, 0, ((width - height) / 2) as i64);
            new_image
        }
    }
}

pub struct LLaVAImageProcessor;

impl LLaVAImageProcessor {
    fn resize(image: &DynamicImage, size: u32, filter: PilFilter) -> DynamicImage {
        let (width, height) = image.dimensions();
        let (new_width, new_height) = if width < height {
            (size, size * height / width)
        } else {
            (size * width / height, size)
        };
        resize_exact(image, new_width, new_height, filter)
    }

    fn center_crop(image: &DynamicImage, crop_size: (u32, u32)) -> DynamicImage {
        let (width, height) = image.dimensions();
        let (left, top) = calculate_middle((width, height), crop_size);
        image.crop_imm(left, top, crop_size.0, crop_size.1)
    }

    fn rescale(tensor: &Tensor, rescale_factor: f64) -> Result<Tensor> {
        tensor.affine(rescale_factor, 0.0)
    }

    fn to_tensor(image: &DynamicImage, device: &Device) -> Result<Tensor> {
        let img = image.to_rgb8().into_raw();
        let (width, height) = image.dimensions();
        Tensor::from_vec(img, (height as usize, width as usize, 3), device)?.to_dtype(DType::F32)
    }

    fn normalize(tensor: &Tensor, image_mean: &[f32], image_std: &[f32]) -> Result<Tensor> {
        let mean = Tensor::from_slice(image_mean, (3,), &Device::Cpu)?;
        let std = Tensor::from_slice(image_std, (3,), &Device::Cpu)?;
        tensor.broadcast_sub(&mean)?.broadcast_div(&std)
    }

    fn to_channel_dimension_format(tensor: &Tensor) -> Result<Tensor> {
        tensor.permute((2, 0, 1))
    }
    pub fn process_one_image(
        image: &DynamicImage,
        preprocessor_config: &PreProcessorConfig,
        resize_size: u32,
        filter: PilFilter,
        dtype: DType,
        device: &Device,
        image_mean: &[f32],
        image_std: &[f32],
    ) -> Result<Tensor> {
        let mut image = if preprocessor_config.do_resize.unwrap_or(true) {
            Self::resize(image, resize_size, filter)
        } else {
            image.clone()
        };
        image = if preprocessor_config.do_center_crop.unwrap_or(true) {
            let crop_width = *preprocessor_config
                .crop_size
                .as_ref()
                .unwrap()
                .get("width")
                .unwrap();
            let crop_height = *preprocessor_config
                .crop_size
                .as_ref()
                .unwrap()
                .get("height")
                .unwrap();
            Self::center_crop(&image, (crop_width, crop_height))
        } else {
            image
        };
        let mut pixel_value = Self::to_tensor(&image, &Device::Cpu)?;
        if preprocessor_config.do_rescale.unwrap_or(true) {
            let rescale_factor = preprocessor_config.rescale_factor.unwrap();
            pixel_value = Self::rescale(&pixel_value, rescale_factor)?;
        }
        if preprocessor_config.do_normalize.unwrap_or(true) {
            pixel_value = Self::normalize(&pixel_value, image_mean, image_std)?;
        }
        Self::to_channel_dimension_format(&pixel_value)?
            .to_dtype(dtype)?
            .to_device(device)
    }
}

/// Tiles across and down the best of `grid_pinpoints`, which are `(height, width)`, for an image `(width, height)`.
pub fn get_anyres_image_grid_shape(
    image_size: (u32, u32),
    grid_pinpoints: &[(u32, u32)],
    patch_size: u32,
) -> (u32, u32) {
    let (height, width) = select_best_resolution((image_size.1, image_size.0), grid_pinpoints);
    (width / patch_size, height / patch_size)
}

pub fn get_num_samples(
    image_size: (u32, u32),
    grid_pinpoints: &[(u32, u32)],
    crop_size: (u32, u32),
) -> u32 {
    let (height, width) = select_best_resolution((image_size.1, image_size.0), grid_pinpoints);
    width / crop_size.0 * height / crop_size.1 + 1
}

/// The one of `possible_resolutions` that keeps most of an image, then wastes least; all sizes are `(height, width)`.
pub fn select_best_resolution(
    (original_height, original_width): (u32, u32),
    possible_resolutions: &[(u32, u32)],
) -> (u32, u32) {
    let mut best_fit = (0, 0);
    let original_width_f = f64::from(original_width);
    let original_height_f = f64::from(original_height);
    let mut max_effective_resolution = 0_u32;
    let mut min_wasted_resolution = u32::MAX;
    for &(height, width) in possible_resolutions {
        let scale =
            (f64::from(width) / original_width_f).min(f64::from(height) / original_height_f);
        let (downscaled_width, downscaled_height) = (
            (original_width_f * scale) as u32,
            (original_height_f * scale) as u32,
        );
        // transformers caps it at the original's area: upscaling past the image earns nothing
        let effective_resolution = std::cmp::min(
            original_width * original_height,
            downscaled_width * downscaled_height,
        );
        let wasted_resolution = width * height - effective_resolution;
        if effective_resolution > max_effective_resolution
            || (effective_resolution == max_effective_resolution
                && wasted_resolution < min_wasted_resolution)
        {
            best_fit = (height, width);
            max_effective_resolution = effective_resolution;
            min_wasted_resolution = wasted_resolution;
        }
    }
    best_fit
}

#[cfg(test)]
mod tests {
    use super::{select_best_resolution, unpadded_grid};

    // transformers' `_get_unpadded_features` on sizes whose scaled edge is a whole number, or a rounding away from one
    #[test]
    fn unpadding_matches_transformers() {
        for (grid, image, expected) in [
            ((48, 48), (205, 656), (16, 48)),
            ((48, 48), (333, 592), (28, 48)),
            ((48, 24), (205, 328), (16, 24)),
            ((24, 48), (296, 333), (24, 28)),
            ((24, 72), (296, 703), (24, 58)),
            ((48, 48), (480, 640), (36, 48)),
        ] {
            assert_eq!(unpadded_grid(grid, image), expected, "{grid:?} {image:?}");
        }
    }

    // transformers' `select_best_resolution` on these sizes; both sides read `(height, width)`
    #[test]
    fn best_resolution_matches_transformers() {
        let llava = [(336, 672), (672, 336), (672, 672), (1008, 336), (336, 1008)];
        let granite = [
            (384, 384),
            (384, 768),
            (768, 384),
            (768, 768),
            (1152, 384),
            (1920, 768),
        ];
        for (size, pinpoints, expected) in [
            ((420, 700), &llava[..], (672, 672)),
            ((1000, 300), &llava[..], (1008, 336)),
            ((200, 200), &llava[..], (336, 672)),
            ((420, 700), &granite[..], (768, 768)),
            ((1000, 300), &granite[..], (1152, 384)),
            ((384, 384), &granite[..], (384, 384)),
            ((2000, 500), &granite[..], (1920, 768)),
        ] {
            assert_eq!(
                select_best_resolution(size, pinpoints),
                expected,
                "{size:?}"
            );
        }
    }
}
