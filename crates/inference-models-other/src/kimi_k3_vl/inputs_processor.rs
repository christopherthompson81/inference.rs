//! Inputs processor for Kimi-K3 multimodal (`KimiK3ForConditionalGeneration`).

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::{any::Any, ops::Range, sync::Arc};

use image::{DynamicImage, GenericImageView, Rgb, RgbImage, imageops::FilterType};
use inference_tensor::{Device, Result, Tensor};
use tokenizers::Tokenizer;

use crate::device_map::DeviceMapper;
use crate::media_inputs::{
    media::{build_mm_features_from_ranges, find_image_placeholder_ranges},
    preprocessor_config::{PreProcessorConfig, TransparentBgConfig},
    processor::{
        InnerInputProcessorOutput, InputMetadata, InputProcessorOutput, InputsHost,
        InputsProcessorValidationError, MediaSequence, ModelInputs, MultimodalInputsProcessor,
        TextInputs,
    },
};
use crate::paged_attention::{PagedAttentionMeta, block_hash::MultimodalKind};

use super::KimiK3VlSpecificArgs;
use super::config::Config;

pub const MEDIA_PAD_TOKEN: &str = "<|media_pad|>";
pub const DEFAULT_IMAGE_PLACEHOLDER: &str = "<|kimi_image_placeholder|>";
pub const KIMI_K3_IN_PATCH_LIMIT: usize = 65_536;
pub const KIMI_K3_SIDE_LIMIT: usize = 512;
const DEFAULT_MEAN: [f64; 3] = [0.5, 0.5, 0.5];
const DEFAULT_STD: [f64; 3] = [0.5, 0.5, 0.5];
const PIXEL_SCALE: f64 = 255.0;

struct PreprocessedClip {
    patches: Tensor,
    grid_thw: (usize, usize, usize),
    merged_tokens: usize,
    orig_size: (u32, u32),
    hash: Option<u64>,
}

struct Preprocessed {
    clips: Vec<PreprocessedClip>,
}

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

fn resize_and_pad(
    image: &DynamicImage,
    (new_h, new_w): (usize, usize),
    (pad_h, pad_w): (usize, usize),
    bg_cfg: Option<&TransparentBgConfig>,
    fill_after_resize: bool,
) -> RgbImage {
    let resized = if fill_after_resize {
        let img = if image.width() as usize == new_w && image.height() as usize == new_h {
            image.clone()
        } else {
            image.resize_exact(new_w as u32, new_h as u32, FilterType::CatmullRom)
        };
        composite_to_rgb(&img, bg_cfg)
    } else {
        let rgb = composite_to_rgb(image, bg_cfg);
        if rgb.width() as usize == new_w && rgb.height() as usize == new_h {
            rgb
        } else {
            image::imageops::resize(&rgb, new_w as u32, new_h as u32, FilterType::CatmullRom)
        }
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
    ) -> Result<Preprocessed> {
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
        let bg_cfg = media_cfg.and_then(|c| c.transparent_bg_config.as_ref());
        let fill_after_resize = media_cfg
            .and_then(|c| c.transparent_bg_fill_stage.as_deref())
            .is_some_and(|s| s == "after_resize");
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
                let canvas = resize_and_pad(image, new_hw, pad_hw, bg_cfg, fill_after_resize);
                let (patches, grid_h, grid_w) = patchify_rgb(&canvas, ps, mean, std, device)?;
                let merged_tokens = self.config.merged_token_count(grid_h, grid_w);
                clips.push(PreprocessedClip {
                    patches,
                    grid_thw: (1, grid_h, grid_w),
                    merged_tokens,
                    orig_size: (orig_w, orig_h),
                    hash: image_hashes.get(idx).copied(),
                });
            }
        }
        Ok(Preprocessed { clips })
    }

    fn cached_or_preprocess(
        &self,
        seq: &mut dyn MediaSequence,
        pre_cfg: &PreProcessorConfig,
        device: &Device,
    ) -> Result<Arc<Preprocessed>> {
        if let Some(cached) = seq
            .multimodal()
            .cached_media
            .clone()
            .and_then(|cached| cached.downcast::<Preprocessed>().ok())
        {
            return Ok(cached);
        }
        let processed = Arc::new(self.preprocess_sequence(seq, pre_cfg, device)?);
        seq.multimodal_mut().cached_media = Some(processed.clone());
        Ok(processed)
    }

    fn maybe_expand_prompt(
        &self,
        tokenizer: &Tokenizer,
        seq: &mut dyn MediaSequence,
        processed: &Preprocessed,
        paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> anyhow::Result<()> {
        if seq.multimodal().has_changed_prompt {
            return Ok(());
        }
        let prompt = seq.get_initial_prompt();
        let placeholder = if self.config.image_placeholder.is_empty() {
            DEFAULT_IMAGE_PLACEHOLDER
        } else {
            self.config.image_placeholder.as_str()
        };
        let expanded = if prompt.contains(placeholder) {
            let count = prompt.matches(placeholder).count();
            if count != processed.clips.len() {
                return Err(InputsProcessorValidationError(format!(
                    "The number of `{placeholder}` tokens ({count}) must match the number of images ({})",
                    processed.clips.len()
                ))
                .into());
            }
            let mut parts = prompt.split(placeholder);
            let mut out = parts.next().unwrap_or_default().to_string();
            for (clip, part) in processed.clips.iter().zip(parts) {
                let (w, h) = clip.orig_size;
                out.push_str(&format!(
                    "<|media_begin|>image {w}x{h}<|media_content|>{}<|media_end|>",
                    MEDIA_PAD_TOKEN.repeat(clip.merged_tokens)
                ));
                out.push_str(part);
            }
            out
        } else {
            let count = prompt.matches(MEDIA_PAD_TOKEN).count();
            if count != processed.clips.len() {
                return Err(InputsProcessorValidationError(format!(
                    "The number of `{MEDIA_PAD_TOKEN}` tokens ({count}) must match the number of images ({})",
                    processed.clips.len()
                ))
                .into());
            }
            let mut parts = prompt.split(MEDIA_PAD_TOKEN);
            let mut out = parts.next().unwrap_or_default().to_string();
            for (clip, part) in processed.clips.iter().zip(parts) {
                out.push_str(&MEDIA_PAD_TOKEN.repeat(clip.merged_tokens));
                out.push_str(part);
            }
            out
        };

        seq.set_initial_prompt(expanded.clone());
        let ids = tokenizer
            .encode_fast(expanded, false)
            .map_err(|err| anyhow::anyhow!(err.to_string()))?
            .get_ids()
            .to_vec();

        if seq.mm_features().is_empty() && !processed.clips.is_empty() {
            let counts: Vec<usize> = processed.clips.iter().map(|c| c.merged_tokens).collect();
            let hashes: Vec<u64> = processed
                .clips
                .iter()
                .enumerate()
                .map(|(i, c)| c.hash.unwrap_or(i as u64))
                .collect();
            let mut ranges = Vec::with_capacity(counts.len());
            let mut runs =
                find_image_placeholder_ranges(&ids, self.config.media_placeholder_token_id)
                    .into_iter();
            let mut run = runs.next();
            for &count in &counts {
                let Some((start, len)) = run else {
                    anyhow::bail!("Kimi-K3 prompt has fewer media tokens than preprocessed clips");
                };
                if len < count {
                    anyhow::bail!("Kimi-K3 prompt cuts a clip's {count} media tokens short");
                }
                ranges.push((start, count));
                run = if len == count {
                    runs.next()
                } else {
                    Some((start + count, len - count))
                };
            }
            seq.set_mm_features(build_mm_features_from_ranges(
                &ranges,
                &hashes,
                MultimodalKind::Image,
            ));
        }

        seq.set_toks_and_reallocate(ids, paged_attn_metadata);
        seq.multimodal_mut().has_changed_prompt = true;
        Ok(())
    }

    fn select(
        processed: &Preprocessed,
        range: Range<usize>,
    ) -> Result<Option<(Tensor, KimiK3VlSpecificArgs)>> {
        if range.start > range.end || range.end > processed.clips.len() {
            inference_tensor::bail!(
                "Kimi-K3 media range {range:?} exceeds {} preprocessed clips",
                processed.clips.len()
            );
        }
        if range.is_empty() {
            return Ok(None);
        }
        let slice = &processed.clips[range];
        let patch_tensors: Vec<&Tensor> = slice.iter().map(|c| &c.patches).collect();
        let pixel_values = Tensor::cat(&patch_tensors, 0)?;
        let grids = slice.iter().map(|c| c.grid_thw).collect();
        let clip_hashes: Vec<u64> = slice.iter().filter_map(|c| c.hash).collect();
        Ok(Some((
            pixel_values,
            KimiK3VlSpecificArgs {
                grids,
                clip_hashes: if clip_hashes.len() == slice.len() {
                    clip_hashes
                } else {
                    Vec::new()
                },
            },
        )))
    }
}

impl MultimodalInputsProcessor for KimiK3VlInputsProcessor {
    fn prepare_for_paged_prompt_planning(
        &self,
        tokenizer: Option<Arc<Tokenizer>>,
        input_seqs: &mut [&mut dyn MediaSequence],
        device: &Device,
        other_config: Option<Arc<dyn Any>>,
        mut paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> anyhow::Result<()> {
        let Some(tokenizer) = tokenizer else {
            anyhow::bail!("Kimi-K3 image processor requires a tokenizer");
        };
        if !input_seqs.iter().any(|seq| seq.has_images()) {
            return Ok(());
        }
        let config = other_config.expect("Need a PreProcessorConfig config.");
        let config: &PreProcessorConfig = config.downcast_ref().expect("Downcast failed.");
        for seq in input_seqs {
            if !seq.has_images() || seq.multimodal().has_changed_prompt {
                continue;
            }
            let processed = self.cached_or_preprocess(&mut **seq, config, device)?;
            self.maybe_expand_prompt(
                &tokenizer,
                &mut **seq,
                &processed,
                paged_attn_metadata.as_deref_mut(),
            )?;
        }
        Ok(())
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
        mut paged_attn_metadata: Option<PagedAttentionMeta>,
        mapper: Option<&dyn DeviceMapper>,
    ) -> anyhow::Result<InputProcessorOutput> {
        if no_kv_cache {
            anyhow::bail!("Vision model must have kv cache.");
        }
        let Some(tokenizer) = tokenizer else {
            anyhow::bail!("Kimi-K3 image processor requires a tokenizer");
        };
        let config = other_config.expect("Need a PreProcessorConfig config.");
        let config: &PreProcessorConfig = config.downcast_ref().expect("Downcast failed.");

        let mut pixel_chunks = Vec::new();
        let mut args = KimiK3VlSpecificArgs::default();
        if is_prompt {
            for seq in input_seqs.iter_mut().filter(|seq| seq.has_images()) {
                let processed = self.cached_or_preprocess(&mut **seq, config, device)?;
                self.maybe_expand_prompt(
                    &tokenizer,
                    &mut **seq,
                    &processed,
                    paged_attn_metadata.as_mut(),
                )?;
                let clip_count = processed.clips.len();
                let range = if seq.is_chunked_prefill_view() {
                    seq.active_local_multimodal_item_range(MultimodalKind::Image, clip_count)
                        .ok_or_else(|| {
                            inference_tensor::Error::msg(
                                "Kimi-K3 media chunk is missing its active clip range",
                            )
                        })?
                } else {
                    seq.count_prefix_cached_mm_items_by_kind(MultimodalKind::Image)..clip_count
                };
                if let Some((pv, selected)) = Self::select(&processed, range)? {
                    pixel_chunks.push(pv);
                    args.grids.extend(selected.grids);
                    args.clip_hashes.extend(selected.clip_hashes);
                }
            }
        }

        let toks = input_seqs
            .iter()
            .map(|seq| seq.get_toks())
            .collect::<Vec<_>>()
            .into();
        let text = TextInputs {
            device,
            last_n_context_len,
            return_raw_logits,
            paged_attn_metadata: paged_attn_metadata.as_mut(),
            mapper,
            sliding_window,
        };
        let InnerInputProcessorOutput {
            inputs:
                InputMetadata {
                    input,
                    positions,
                    context_lens,
                    position_ids,
                    paged_attn_meta,
                    flash_meta,
                },
            seq_indices,
        } = host.step_inputs(toks, input_seqs, text, is_prompt, no_kv_cache)?;

        if args.clip_hashes.len() != args.grids.len() {
            args.clip_hashes.clear();
        }

        Ok(InputProcessorOutput {
            inputs: Box::new(ModelInputs {
                input_ids: input,
                seqlen_offsets: positions,
                context_lens,
                position_ids,
                pixel_values: if pixel_chunks.is_empty() {
                    None
                } else {
                    Some(Tensor::cat(&pixel_chunks, 0)?)
                },
                model_specific_args: Box::new(args),
                paged_attn_meta,
                flash_meta,
                recurrent_batch_kind: if is_prompt {
                    crate::gdn::RecurrentBatchKind::Prefill
                } else {
                    crate::gdn::RecurrentBatchKind::Decode
                },
            }),
            seq_indices,
        })
    }
}
