//! Image preprocessing and N-layout sentinel block indexing for DeepSeek-V4-Flash-Vision.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use image::{DynamicImage, Rgb, RgbImage};
use inference_nn::media_inputs::image_prompt::unusable_image;
use inference_tensor::{Device, Tensor};
use inference_vision::pil_resize_rgb_bicubic;

use super::config::DeepseekV4VisionConfig;

/// CSA compression ratio alignment for image block starts.
pub const COMPRESS_PAD_TO: usize = 4;
pub const PAD_COLOR: [u8; 3] = [127, 127, 127];
const MODEL: &str = "DeepSeek V4 VL";
const PIXEL_SCALE: f32 = 255.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dsv4BlockLayout {
    pub n_out: usize,
    pub rows: usize,
    pub row_len: usize,
    pub pad_last: usize,
}

pub fn lead_pad_for_pos(start_pos: usize) -> usize {
    (COMPRESS_PAD_TO - 1) - (start_pos % COMPRESS_PAD_TO)
}

pub fn dsv4_block_layout(n_llm_w: usize, n_llm_h: usize, lead_pad: usize) -> Dsv4BlockLayout {
    let rows = n_llm_h + (n_llm_h % 2);
    let row_len = n_llm_w + 1;
    let pad_last = ((rows / 2) * row_len % 2) * 2;
    let n_out = lead_pad + 1 + rows * row_len + pad_last + 1;
    Dsv4BlockLayout {
        n_out,
        rows,
        row_len,
        pad_last,
    }
}

/// Build gather indices into `[aligner_out (0..n_grid), start, end, newline, pad]`.
pub fn dsv4_layout_indices(n_llm_w: usize, n_llm_h: usize, lead_pad: usize) -> Vec<u32> {
    let n_grid = n_llm_w * n_llm_h;
    let idx_start = n_grid as u32;
    let idx_end = (n_grid + 1) as u32;
    let idx_newline = (n_grid + 2) as u32;
    let idx_pad = (n_grid + 3) as u32;
    let layout = dsv4_block_layout(n_llm_w, n_llm_h, lead_pad);

    let mut idx = Vec::with_capacity(layout.n_out);
    idx.resize(lead_pad, idx_pad);
    idx.push(idx_start);
    for t in 0..(layout.rows * layout.row_len) {
        let g = t / (2 * layout.row_len);
        let rem = t % (2 * layout.row_len);
        let c = rem / 2;
        let r = 2 * g + (rem % 2);
        if r >= n_llm_h {
            idx.push(idx_pad);
        } else if c == n_llm_w {
            idx.push(idx_newline);
        } else {
            idx.push((r * n_llm_w + c) as u32);
        }
    }
    idx.resize(idx.len() + layout.pad_last, idx_pad);
    idx.push(idx_end);
    idx
}

pub fn align_up(val: usize, align: usize) -> usize {
    if align == 0 {
        val
    } else {
        val.div_ceil(align) * align
    }
}

// V4.1's: a start, the rows with a newline each, and an end
fn raster_len(n_llm_w: usize, n_llm_h: usize) -> usize {
    n_llm_h * (n_llm_w + 1) + 2
}

fn raster_indices(n_llm_w: usize, n_llm_h: usize) -> Vec<u32> {
    let grid = n_llm_w * n_llm_h;
    let [start, end, newline] = [grid, grid + 1, grid + 2];
    let rows = (0..n_llm_h).flat_map(|row| (row * n_llm_w..(row + 1) * n_llm_w).chain([newline]));
    let order = std::iter::once(start).chain(rows).chain([end]);
    order.map(|index| index as u32).collect()
}

impl DeepseekV4VisionConfig {
    /// The tokens before an image's own at `start`.
    pub fn lead_pad(&self, start: usize) -> usize {
        match self.raster {
            true => 0,
            false => lead_pad_for_pos(start),
        }
    }

    /// The tokens an image of `n_llm_w` by `n_llm_h` takes.
    pub fn block_len(&self, n_llm_w: usize, n_llm_h: usize, lead_pad: usize) -> usize {
        match self.raster {
            true => raster_len(n_llm_w, n_llm_h),
            false => dsv4_block_layout(n_llm_w, n_llm_h, lead_pad).n_out,
        }
    }
}

/// What each token of an image is, in `[aligner_out (0..n_grid), start, end, newline, pad]`.
pub fn block_indices(raster: bool, n_llm_w: usize, n_llm_h: usize, lead_pad: usize) -> Vec<u32> {
    match raster {
        true => raster_indices(n_llm_w, n_llm_h),
        false => dsv4_layout_indices(n_llm_w, n_llm_h, lead_pad),
    }
}

// the largest size of the same shape whose tokens fit
fn raster_resize(
    height: usize,
    width: usize,
    p: usize,
    r: usize,
    max_tokens: usize,
) -> (usize, usize) {
    let cell = p * r;
    let ratio = height as f64 / width as f64;
    let columns = ((max_tokens - 2) as f64 / ratio + 0.25).sqrt() - 0.5;
    let rows = columns * ratio;
    if columns < 1.0 {
        return ((max_tokens - 2) / 2 * cell, cell);
    }
    if rows < 1.0 {
        return (cell, (max_tokens - 3) * cell);
    }
    let fits = |count: f64, size: usize| count.floor() * cell as f64 / size as f64;
    let scale = fits(columns, width).min(fits(rows, height));
    let sized = |size: usize| (size as f64 * scale / p as f64).floor() as usize * p;
    (sized(height), sized(width))
}

fn grid_tokens(best_height: usize, best_width: usize, p: usize, r: usize) -> usize {
    let n_llm_h = (best_height / p).div_ceil(r);
    let n_llm_w = (best_width / p).div_ceil(r);
    dsv4_block_layout(n_llm_w, n_llm_h, 0).n_out
}

fn solve_resize_ratio(
    height: usize,
    width: usize,
    p: usize,
    r: usize,
    max_n_token: usize,
) -> (usize, usize) {
    let budget = max_n_token.saturating_sub(2) as f64;
    let ratio = height as f64 / width.max(1) as f64;
    let max_w_f = (budget / ratio + 0.25).sqrt() - 0.5;
    let max_h_f = max_w_f * ratio;
    if max_w_f < 1.0 {
        let max_w = 1usize;
        let mut max_h = (max_n_token.saturating_sub(2)) / (max_w + 1);
        if max_h % 2 == 1 {
            max_h = max_h.saturating_sub(1);
        }
        let max_h = max_h.max(2);
        (max_h * p * r, max_w * p * r)
    } else if max_h_f < 2.0 {
        let max_h = 2usize;
        let max_w = ((max_n_token.saturating_sub(2) / max_h).saturating_sub(1)).max(1);
        (max_h * p * r, max_w * p * r)
    } else {
        let max_w_i = max_w_f.floor().max(1.0) as usize;
        let mut max_h_i = max_h_f.floor().max(2.0) as usize;
        if max_h_i % 2 == 1 {
            max_h_i = max_h_i.saturating_sub(1).max(2);
        }
        let beta = ((max_w_i * p * r) as f64 / width.max(1) as f64)
            .min((max_h_i * p * r) as f64 / height.max(1) as f64);
        let best_w = (((width as f64 * beta / p as f64).floor() as usize).max(1)) * p;
        let best_h = (((height as f64 * beta / p as f64).floor() as usize).max(1)) * p;
        (best_h, best_w)
    }
}

fn safe_resize(
    height: usize,
    width: usize,
    mut best_height: usize,
    mut best_width: usize,
    p: usize,
    r: usize,
    max_n_token: usize,
) -> (usize, usize) {
    let limit = max_n_token.saturating_sub(COMPRESS_PAD_TO - 1);
    if limit <= 6 {
        return (best_height, best_width);
    }
    let mut n_tok = grid_tokens(best_height, best_width, p, r);
    let mut budget = limit;
    while n_tok > limit && budget > 6 {
        let (nh, nw) = solve_resize_ratio(height, width, p, r, budget);
        best_height = nh;
        best_width = nw;
        n_tok = grid_tokens(best_height, best_width, p, r);
        budget -= 1;
    }
    (best_height, best_width)
}

// Pillow's `ImageOps.pad`, which raises where this is `None`: a width that rounds to no pixels
fn resize_with_padding(img: &RgbImage, target_w: usize, target_h: usize) -> Option<RgbImage> {
    let (orig_w, orig_h) = (f64::from(img.width()), f64::from(img.height()));
    let (target_wf, target_hf) = (target_w as f64, target_h as f64);
    let (new_w, new_h) = if orig_w / orig_h > target_wf / target_hf {
        (target_wf, (orig_h / orig_w * target_wf).round_ties_even())
    } else {
        ((orig_w / orig_h * target_hf).round_ties_even(), target_hf)
    };
    if new_w == 0.0 {
        return None;
    }
    let resized = pil_resize_rgb_bicubic(img, new_w as usize, new_h as usize);
    let mut canvas = RgbImage::from_pixel(target_w as u32, target_h as u32, Rgb(PAD_COLOR));
    let offset = |room: f64| (room * 0.5).round_ties_even() as i64;
    let (x, y) = (offset(target_wf - new_w), offset(target_hf - new_h));
    image::imageops::overlay(&mut canvas, &resized, x, y);
    Some(canvas)
}

/// Preprocess an image into `[n_vit_h * n_vit_w, 3 * p * p]` channel-major patches.
pub fn preprocess_image(
    image: &DynamicImage,
    cfg: &DeepseekV4VisionConfig,
    device: &Device,
) -> anyhow::Result<(Tensor, usize, usize)> {
    let rgb = image.to_rgb8();
    let p = cfg.vision_patch_size;
    let r = cfg.vision_downsample_ratio;
    let max_n_token = cfg.vision_max_n_token;
    let max_wh = cfg.vision_max_wh_ratio;

    let (orig_w, orig_h) = (rgb.width() as usize, rgb.height() as usize);
    let mut width = orig_w;
    let mut height = orig_h;
    if max_wh > 0 && width > height * max_wh {
        width = height * max_wh;
    }
    if cfg.vision_min_pixels > 0 && width * height > 0 && width * height < cfg.vision_min_pixels {
        let up = (cfg.vision_min_pixels as f64 / (width * height) as f64).sqrt();
        width = ((width as f64 * up) as usize).max(1);
        height = ((height as f64 * up) as usize).max(1);
    }
    let init_w = align_up(width.max(1), p);
    let init_h = align_up(height.max(1), p);
    let raster_tokens = raster_len((init_w / p).div_ceil(r), (init_h / p).div_ceil(r));
    let (best_h, best_w) = match cfg.raster {
        true if raster_tokens > max_n_token => raster_resize(height, width, p, r, max_n_token),
        true => (init_h, init_w),
        false => safe_resize(height, width, init_h, init_w, p, r, max_n_token),
    };

    let resized = if max_wh > 0 && orig_w >= max_wh * orig_h {
        pil_resize_rgb_bicubic(&rgb, best_w, best_h)
    } else {
        resize_with_padding(&rgb, best_w, best_h).ok_or_else(|| unusable_image(MODEL, image))?
    };

    let n_vit_h = best_h / p;
    let n_vit_w = best_w / p;
    let patch_feats = 3 * p * p;
    let mut data = vec![0f32; n_vit_h * n_vit_w * patch_feats];
    let raw = resized.as_raw();
    for py in 0..n_vit_h {
        for px in 0..n_vit_w {
            let patch_base = (py * n_vit_w + px) * patch_feats;
            for c in 0..3 {
                let c_base = patch_base + c * p * p;
                for dy in 0..p {
                    let img_y = py * p + dy;
                    let row_base = c_base + dy * p;
                    for dx in 0..p {
                        let img_x = px * p + dx;
                        let pix = raw[(img_y * best_w + img_x) * 3 + c];
                        data[row_base + dx] = (f32::from(pix) / PIXEL_SCALE - 0.5) / 0.5;
                    }
                }
            }
        }
    }
    let tensor = Tensor::from_vec(data, (n_vit_h * n_vit_w, patch_feats), device)?;
    Ok((tensor, n_vit_h, n_vit_w))
}
