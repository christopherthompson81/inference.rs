//! Native-resolution image and video preprocessing for MoonViT (Kimi-VL) and MoonViT3d (Kimi-K2.5).

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use image::{DynamicImage, Rgb, RgbImage};
use inference_tensor::{Device, Result, Tensor};
use inference_vision::pil_resize_bicubic;

use super::config::KimiVlVariant;
use crate::media_inputs::video::VideoFrameSampling;

pub const DEFAULT_MEAN: [f64; 3] = [0.5, 0.5, 0.5];
pub const DEFAULT_STD: [f64; 3] = [0.5, 0.5, 0.5];
pub const KIMI_VL_IN_TOKEN_LIMIT: usize = 4096;
pub const KIMI_K25_IN_PATCH_LIMIT: usize = 16384;
// a token stands for 4 frames of 2x2 patches of 14x14 RGB pixels
const VIDEO_TOKEN_BYTES: u64 = 4 * 2 * 2 * 14 * 14 * 3;
// neither publisher sets one; half an hour at the published rate
const MAX_VIDEO_FRAMES: usize = 4096;

/// The published sampling of Kimi-K2.5 and GLM-5V. Neither limits a whole video, so its frames may take what fills the
/// context: a video that is scaled down to fit would not have fitted the prompt either.
pub const fn video_sampling(context: u64) -> VideoFrameSampling {
    VideoFrameSampling::Ends {
        fps: 2.0,
        max_frames: MAX_VIDEO_FRAMES,
        bytes: context * VIDEO_TOKEN_BYTES,
    }
}

pub const KIMI_K25_VIDEO_FRAME_PATCH_LIMIT: usize = 4096;
pub const KIMI_K25_SIDE_LIMIT: usize = 512;
const PIXEL_SCALE: f64 = 255.0;

fn align_up(value: usize, factor: usize) -> usize {
    value.div_ceil(factor) * factor
}

/// Computes `(resized_h, resized_w)` and `(padded_h, padded_w)` matching `image_processing_kimi_vl.py`
/// (Kimi-VL) or `navit_resize` in `image_processing_kimi_k25.py` (Kimi-K2.5).
pub fn target_dimensions(
    width: usize,
    height: usize,
    patch_size: usize,
    merge_kernel_size: (usize, usize),
    max_patches: usize,
    variant: KimiVlVariant,
) -> ((usize, usize), (usize, usize)) {
    let (kh, kw) = merge_kernel_size;
    let factor_h = kh * patch_size;
    let factor_w = kw * patch_size;
    match variant {
        KimiVlVariant::KimiVl => {
            let patches = (width / patch_size) * (height / patch_size);
            let (new_w, new_h) = if patches > max_patches {
                let scale = (max_patches as f64 / patches as f64).sqrt();
                (
                    ((width as f64 * scale) as usize).max(1),
                    ((height as f64 * scale) as usize).max(1),
                )
            } else {
                (width.max(1), height.max(1))
            };
            let pad_w = align_up(new_w, factor_w);
            let pad_h = align_up(new_h, factor_h);
            ((new_h, new_w), (pad_h, pad_w))
        }
        KimiVlVariant::KimiK25 => {
            let num_patches_h = ((height / patch_size) as f64).max(1.0);
            let num_patches_w = ((width / patch_size) as f64).max(1.0);
            let s1 = (max_patches as f64 / (num_patches_h * num_patches_w)).sqrt();
            let side_px = (KIMI_K25_SIDE_LIMIT * patch_size) as f64;
            let s2 = side_px / (height.max(1) as f64);
            let s3 = side_px / (width.max(1) as f64);
            let scale = 1.0_f64.min(s1).min(s2).min(s3);
            let max_px = KIMI_K25_SIDE_LIMIT * patch_size;
            let new_h = ((height as f64 * scale) as usize).clamp(1, max_px);
            let new_w = ((width as f64 * scale) as usize).clamp(1, max_px);
            let pad_h = align_up(new_h, factor_h);
            let pad_w = align_up(new_w, factor_w);
            ((new_h, new_w), (pad_h, pad_w))
        }
    }
}

fn resize_and_pad(
    image: &DynamicImage,
    (new_h, new_w): (usize, usize),
    (pad_h, pad_w): (usize, usize),
) -> RgbImage {
    let rgb = image.to_rgb8();
    let resized = if rgb.width() as usize == new_w && rgb.height() as usize == new_h {
        rgb
    } else {
        let size = (rgb.width() as usize, rgb.height() as usize);
        let raw = pil_resize_bicubic(rgb.as_raw(), size, (new_w, new_h));
        RgbImage::from_raw(new_w as u32, new_h as u32, raw)
            .expect("the buffer holds width * height pixels")
    };
    if pad_w == new_w && pad_h == new_h {
        return resized;
    }
    let mut canvas = RgbImage::from_pixel(pad_w as u32, pad_h as u32, Rgb([0, 0, 0]));
    image::imageops::overlay(&mut canvas, &resized, 0, 0);
    canvas
}

/// Converts a padded `(pad_h, pad_w)` RGB image into `(grid_h * grid_w, 3, ps, ps)` normalized patches.
fn patchify_rgb(
    img: &RgbImage,
    patch_size: usize,
    mean: [f64; 3],
    std: [f64; 3],
    device: &Device,
) -> Result<(Tensor, usize, usize)> {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let grid_h = h / patch_size;
    let grid_w = w / patch_size;
    let ps = patch_size;
    let patch_area = ps * ps;
    let patch_elems = 3 * patch_area;
    let mut out = vec![0f32; grid_h * grid_w * patch_elems];
    for gy in 0..grid_h {
        for gx in 0..grid_w {
            let patch_base = (gy * grid_w + gx) * patch_elems;
            for py in 0..ps {
                let y = (gy * ps + py) as u32;
                for px in 0..ps {
                    let x = (gx * ps + px) as u32;
                    let rgb = img.get_pixel(x, y).0;
                    let cell = py * ps + px;
                    for c in 0..3 {
                        out[patch_base + c * patch_area + cell] =
                            ((f64::from(rgb[c]) / PIXEL_SCALE - mean[c]) / std[c]) as f32;
                    }
                }
            }
        }
    }
    let tensor = Tensor::from_vec(out, (grid_h * grid_w, 3, ps, ps), device)?;
    Ok((tensor, grid_h, grid_w))
}

/// Shared preprocessing parameters for MoonViT / MoonViT3d images and video chunks.
#[derive(Debug, Clone, Copy)]
pub struct MoonVitPreprocessParams {
    pub patch_size: usize,
    pub merge_kernel_size: (usize, usize),
    pub max_patches: usize,
    pub variant: KimiVlVariant,
    pub mean: [f64; 3],
    pub std: [f64; 3],
}

/// Preprocesses a single image into `(grid_h * grid_w, 3, ps, ps)` and `(1, grid_h, grid_w)`.
pub fn preprocess_image(
    image: &DynamicImage,
    params: &MoonVitPreprocessParams,
    device: &Device,
) -> Result<(Tensor, (usize, usize, usize))> {
    let (new_hw, pad_hw) = target_dimensions(
        image.width() as usize,
        image.height() as usize,
        params.patch_size,
        params.merge_kernel_size,
        params.max_patches,
        params.variant,
    );
    let canvas = resize_and_pad(image, new_hw, pad_hw);
    let (patches, grid_h, grid_w) =
        patchify_rgb(&canvas, params.patch_size, params.mean, params.std, device)?;
    Ok((patches, (1, grid_h, grid_w)))
}

/// Preprocesses a temporal chunk of video frames (`1..=temporal_patch_size`) into
/// `(t * grid_h * grid_w, 3, ps, ps)` and `(t, grid_h, grid_w)`.
pub fn preprocess_video_chunk(
    frames: &[DynamicImage],
    params: &MoonVitPreprocessParams,
    device: &Device,
) -> Result<(Tensor, (usize, usize, usize))> {
    if frames.is_empty() {
        inference_tensor::bail!("Kimi-K2.5 video chunk must contain at least one frame");
    }
    let first = &frames[0];
    let (new_hw, pad_hw) = target_dimensions(
        first.width() as usize,
        first.height() as usize,
        params.patch_size,
        params.merge_kernel_size,
        params.max_patches,
        KimiVlVariant::KimiK25,
    );
    let mut per_frame = Vec::with_capacity(frames.len());
    let mut grid_h = 0;
    let mut grid_w = 0;
    for frame in frames {
        let canvas = resize_and_pad(frame, new_hw, pad_hw);
        let (patches, gh, gw) =
            patchify_rgb(&canvas, params.patch_size, params.mean, params.std, device)?;
        grid_h = gh;
        grid_w = gw;
        per_frame.push(patches);
    }
    let cat = Tensor::cat(&per_frame, 0)?;
    Ok((cat, (frames.len(), grid_h, grid_w)))
}
