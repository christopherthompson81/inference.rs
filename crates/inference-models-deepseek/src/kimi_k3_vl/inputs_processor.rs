//! Inputs processor for Kimi-K3 multimodal (`KimiK3ForConditionalGeneration`).

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::{any::Any, sync::Arc};

use image::{DynamicImage, GenericImageView, Rgb, RgbImage, RgbaImage};
use inference_tensor::{Device, Result, Tensor};
use inference_vision::{PilFilter, pil_resize_rgb_bicubic, pil_resize_rgba};
use tokenizers::Tokenizer;

use crate::device_map::DeviceMapper;
use crate::media_inputs::{
    preprocessor_config::{PreProcessorConfig, TransparentBgConfig},
    processor::{InputProcessorOutput, InputsHost, MediaSequence, MultimodalInputsProcessor},
    vision_common::{cached_or_preprocess, prepare_media_sequences},
};
use crate::moonvit_inputs::{
    MoonVitClip, MoonVitMediaKind, MoonVitPreprocessed, MoonVitPromptSpec, expand_moonvit_prompt,
    process_moonvit_inputs,
};
use crate::paged_attention::PagedAttentionMeta;

use super::KimiK3VlSpecificArgs;
use super::config::Config;

pub const MEDIA_PAD_TOKEN: &str = "<|media_pad|>";
pub const DEFAULT_IMAGE_PLACEHOLDER: &str = "<|kimi_image_placeholder|>";
pub const KIMI_K3_IN_PATCH_LIMIT: usize = 65_536;
pub const KIMI_K3_SIDE_LIMIT: usize = 512;
const DEFAULT_MEAN: [f64; 3] = [0.5, 0.5, 0.5];
const DEFAULT_STD: [f64; 3] = [0.5, 0.5, 0.5];
const PIXEL_SCALE: f64 = 255.0;
const LABEL: &str = "Kimi-K3";

pub struct KimiK3VlInputsProcessor {
    config: Config,
}

fn align_up(value: usize, factor: usize) -> usize {
    value.div_ceil(factor) * factor
}

fn target_dimensions(
    width: usize,
    height: usize,
    patch_size: usize,
    merge_kernel_size: (usize, usize),
    max_patches: usize,
    side_limit: usize,
) -> ((usize, usize), (usize, usize)) {
    let (kh, kw) = merge_kernel_size;
    let factor_h = kh * patch_size;
    let factor_w = kw * patch_size;
    let num_patches_h = ((height / patch_size) as f64).max(1.0);
    let num_patches_w = ((width / patch_size) as f64).max(1.0);
    let s1 = (max_patches as f64 / (num_patches_h * num_patches_w)).sqrt();
    let side_px = (side_limit * patch_size) as f64;
    let s2 = side_px / (height.max(1) as f64);
    let s3 = side_px / (width.max(1) as f64);
    let scale = 1.0_f64.min(s1).min(s2).min(s3);
    let max_px = side_limit * patch_size;
    let new_h = ((height as f64 * scale) as usize).clamp(1, max_px);
    let new_w = ((width as f64 * scale) as usize).clamp(1, max_px);
    (
        (new_h, new_w),
        (align_up(new_h, factor_h), align_up(new_w, factor_w)),
    )
}

/// What the published processor puts behind transparent pixels, for a GGUF pair, which carries no processor config.
fn published_background() -> TransparentBgConfig {
    TransparentBgConfig {
        pattern: Some("chessboard".to_string()),
        chessboard_square_size: Some(8),
        chessboard_square_on_top_left: Some(true),
        chessboard_white_value: Some(255),
        chessboard_gray_value: Some(180),
    }
}

fn bg_pixel(x: u32, y: u32, cfg: &TransparentBgConfig) -> [f32; 3] {
    match cfg.pattern.as_deref().unwrap_or("black") {
        "white" => [255.0; 3],
        "gray" => [128.0; 3],
        "chessboard" => {
            let sq = cfg.chessboard_square_size.unwrap_or(16).max(1) as u32;
            let white = f32::from(cfg.chessboard_white_value.unwrap_or(255));
            let gray = f32::from(cfg.chessboard_gray_value.unwrap_or(200));
            let top_left_white = cfg.chessboard_square_on_top_left.unwrap_or(true);
            let parity = ((y / sq) + (x / sq)).is_multiple_of(2);
            let v = if parity == top_left_white {
                white
            } else {
                gray
            };
            [v; 3]
        }
        _ => [0.0; 3],
    }
}

fn composite_to_rgb(image: &DynamicImage, cfg: Option<&TransparentBgConfig>) -> RgbImage {
    let Some(cfg) = cfg else {
        return image.to_rgb8();
    };
    if !image.color().has_alpha() {
        return image.to_rgb8();
    }
    let rgba = image.to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut out = RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let px = rgba.get_pixel(x, y).0;
            let a = f32::from(px[3]) / 255.0;
            let bg = bg_pixel(x, y, cfg);
            out.put_pixel(
                x,
                y,
                Rgb([
                    (a * f32::from(px[0]) + (1.0 - a) * bg[0]) as u8,
                    (a * f32::from(px[1]) + (1.0 - a) * bg[1]) as u8,
                    (a * f32::from(px[2]) + (1.0 - a) * bg[2]) as u8,
                ]),
            );
        }
    }
    out
}

// as Pillow, which weighs the colors of an image with transparency by it
fn resized(image: &DynamicImage, width: usize, height: usize) -> DynamicImage {
    if !image.color().has_alpha() {
        return pil_resize_rgb_bicubic(&image.to_rgb8(), width, height).into();
    }
    let rgba = image.to_rgba8();
    let size = (rgba.width() as usize, rgba.height() as usize);
    let pixels = pil_resize_rgba(rgba.as_raw(), size, (width, height), PilFilter::Bicubic);
    RgbaImage::from_raw(width as u32, height as u32, pixels)
        .expect("the buffer holds width * height pixels")
        .into()
}

fn resize_and_pad(
    image: &DynamicImage,
    (new_h, new_w): (usize, usize),
    (pad_h, pad_w): (usize, usize),
    bg_cfg: Option<&TransparentBgConfig>,
    fill_after_resize: bool,
) -> RgbImage {
    let resized = if fill_after_resize {
        composite_to_rgb(&resized(image, new_w, new_h), bg_cfg)
    } else {
        pil_resize_rgb_bicubic(&composite_to_rgb(image, bg_cfg), new_w, new_h)
    };
    if pad_w == new_w && pad_h == new_h {
        return resized;
    }
    let mut canvas = RgbImage::from_pixel(pad_w as u32, pad_h as u32, Rgb([0, 0, 0]));
    image::imageops::overlay(&mut canvas, &resized, 0, 0);
    canvas
}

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
    let patch_area = patch_size * patch_size;
    let patch_elems = 3 * patch_area;
    let mut out = vec![0f32; grid_h * grid_w * patch_elems];
    for gy in 0..grid_h {
        for gx in 0..grid_w {
            let patch_base = (gy * grid_w + gx) * patch_elems;
            for py in 0..patch_size {
                let y = (gy * patch_size + py) as u32;
                for px in 0..patch_size {
                    let x = (gx * patch_size + px) as u32;
                    let rgb = img.get_pixel(x, y).0;
                    let cell = py * patch_size + px;
                    for c in 0..3 {
                        out[patch_base + c * patch_area + cell] =
                            ((f64::from(rgb[c]) / PIXEL_SCALE - mean[c]) / std[c]) as f32;
                    }
                }
            }
        }
    }
    let tensor = Tensor::from_vec(out, (grid_h * grid_w, 3, patch_size, patch_size), device)?;
    Ok((tensor, grid_h, grid_w))
}

impl KimiK3VlInputsProcessor {
    pub fn new(config: Config) -> Self {
        Self { config }
    }

    fn preprocess_sequence(
        &self,
        seq: &mut dyn MediaSequence,
        pre_cfg: &PreProcessorConfig,
        device: &Device,
    ) -> Result<MoonVitPreprocessed> {
        let media_cfg = pre_cfg.media_proc_cfg.as_ref();
        let mean = media_cfg
            .and_then(|c| c.image_mean)
            .or(pre_cfg.image_mean)
            .unwrap_or(DEFAULT_MEAN);
        let std = media_cfg
            .and_then(|c| c.image_std)
            .or(pre_cfg.image_std)
            .unwrap_or(DEFAULT_STD);
        let max_patches = media_cfg
            .and_then(|c| c.in_patch_limit)
            .unwrap_or(KIMI_K3_IN_PATCH_LIMIT);
        let side_limit = media_cfg
            .and_then(|c| c.patch_limit_on_one_side)
            .unwrap_or(KIMI_K3_SIDE_LIMIT);
        let bg_cfg = match media_cfg {
            Some(c) => c.transparent_bg_config.clone(),
            None => Some(published_background()),
        };
        let fill_after_resize = media_cfg
            .is_none_or(|c| c.transparent_bg_fill_stage.as_deref() == Some("after_resize"));
        let ps = self.config.vision_config.patch_size;
        let merge = self.config.merge_kernel_size();

        let mut clips = Vec::new();
        let image_hashes = seq.image_hashes().map(<[u64]>::to_vec).unwrap_or_default();
        if let Some(images) = seq.take_images() {
            for (idx, image) in images.iter().enumerate() {
                let (orig_w, orig_h) = image.dimensions();
                let (new_hw, pad_hw) = target_dimensions(
                    orig_w as usize,
                    orig_h as usize,
                    ps,
                    merge,
                    max_patches,
                    side_limit,
                );
                let canvas =
                    resize_and_pad(image, new_hw, pad_hw, bg_cfg.as_ref(), fill_after_resize);
                let (patches, grid_h, grid_w) = patchify_rgb(&canvas, ps, mean, std, device)?;
                let merged_tokens = self.config.merged_token_count(grid_h, grid_w);
                clips.push(MoonVitClip {
                    patches,
                    grid_thw: (1, grid_h, grid_w),
                    merged_tokens,
                    kind: MoonVitMediaKind::Image,
                    timestamp_secs: None,
                    orig_size: (orig_w, orig_h),
                    hash: image_hashes.get(idx).copied(),
                });
            }
        }
        Ok(MoonVitPreprocessed { clips })
    }

    fn prompt_spec(&self) -> MoonVitPromptSpec<'_> {
        let placeholder = if self.config.image_placeholder.is_empty() {
            DEFAULT_IMAGE_PLACEHOLDER
        } else {
            self.config.image_placeholder.as_str()
        };
        MoonVitPromptSpec {
            label: LABEL,
            image_token: MEDIA_PAD_TOKEN,
            image_placeholder_token_id: self.config.media_placeholder_token_id,
            video_placeholder: "",
            fallback_video_placeholder: None,
            video_wrap_open: "",
            video_wrap_close: "",
            enforce_images_before_videos: false,
            labeled_image_placeholder: Some(placeholder),
        }
    }
}

impl MultimodalInputsProcessor for KimiK3VlInputsProcessor {
    fn prepare_for_paged_prompt_planning(
        &self,
        tokenizer: Option<Arc<Tokenizer>>,
        input_seqs: &mut [&mut dyn MediaSequence],
        device: &Device,
        other_config: Option<Arc<dyn Any>>,
        paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> anyhow::Result<()> {
        prepare_media_sequences(
            input_seqs,
            tokenizer,
            other_config,
            LABEL,
            false,
            |tok, seq, config, paged| {
                let processed =
                    cached_or_preprocess(
                        seq,
                        |s| Ok(self.preprocess_sequence(s, config, device)?),
                    )?;
                let spec = self.prompt_spec();
                expand_moonvit_prompt(tok, seq, &processed, &spec, paged)
            },
            paged_attn_metadata,
        )
    }

    fn process_inputs(
        &self,
        host: &dyn InputsHost,
        tokenizer: Option<Arc<Tokenizer>>,
        input_seqs: &mut [&mut dyn MediaSequence],
        is_prompt: bool,
        device: &Device,
        no_kv_cache: bool,
        last_n_context_len: Option<(usize, usize)>,
        return_raw_logits: bool,
        sliding_window: Option<usize>,
        other_config: Option<Arc<dyn Any>>,
        paged_attn_metadata: Option<PagedAttentionMeta>,
        mapper: Option<&dyn DeviceMapper>,
    ) -> anyhow::Result<InputProcessorOutput> {
        let spec = self.prompt_spec();
        process_moonvit_inputs(
            host,
            tokenizer,
            input_seqs,
            is_prompt,
            device,
            no_kv_cache,
            last_n_context_len,
            return_raw_logits,
            sliding_window,
            other_config,
            paged_attn_metadata,
            mapper,
            LABEL,
            false,
            |s, cfg, dev| self.preprocess_sequence(s, cfg, dev),
            &spec,
            |grids, clip_hashes| KimiK3VlSpecificArgs { grids, clip_hashes },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transparent_pixels_show_the_published_chessboard() {
        let clear = DynamicImage::ImageRgba8(image::RgbaImage::new(17, 9));
        let filled = composite_to_rgb(&clear, Some(&published_background()));
        let squares = [(0, 0), (7, 7), (8, 0), (16, 0), (0, 8), (8, 8)];
        let shades = squares.map(|(x, y)| filled.get_pixel(x, y).0[0]);
        assert_eq!(shades, [255, 255, 180, 255, 180, 255]);
    }
}
