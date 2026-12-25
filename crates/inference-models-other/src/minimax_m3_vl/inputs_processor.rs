//! Inputs processor for MiniMax-M3 multimodal (bicubic smart_resize, OpenAI CLIP
//! normalization, block-major spatial-merge patchification, and image/video prompt expansion).

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use inference_nn::prompt_text::encode_prompt;
use std::{any::Any, sync::Arc};

use image::{DynamicImage, RgbImage};
pub use inference_nn::media_inputs::vision_common::{OPENAI_CLIP_MEAN, OPENAI_CLIP_STD};
use inference_nn::{
    device_map::DeviceMapper,
    media_inputs::{
        media::{MultimodalPromptLayout, find_image_placeholder_ranges},
        preprocessor_config::PreProcessorConfig,
        processor::{
            InputProcessorOutput, InputsHost, InputsProcessorValidationError, MediaSequence,
            MultimodalInputsProcessor,
        },
        vision_common::{
            active_mm_item_range, cached_or_preprocess, finalize_vision_inputs, normalize_rgb_chw,
            patchify_spatial_merge_group, prepare_media_sequences, validate_media_dimensions,
            video_clip_hash,
        },
    },
    model::recurrent_batch_kind_for_input,
    paged_attention::{
        PagedAttentionMeta,
        block_hash::{MultimodalAttentionPolicy, MultimodalKind},
    },
};
use inference_tensor::{Device, Result, Tensor};
use inference_vision::pil_resize_rgb_bicubic;
use tokenizers::Tokenizer;

use super::config::Config;
use super::{MinimaxM3ClipSpec, MinimaxM3VlSpecificArgs};

pub const IMAGE_TOKEN: &str = "]<]image[>[";
pub const VIDEO_TOKEN: &str = "]<]video[>[";
pub const VISION_START_TOKEN: &str = "]<]start of image[>[";
pub const VISION_END_TOKEN: &str = "]<]end of image[>[";
pub const DEFAULT_MIN_PIXELS: usize = 4 * 28 * 28;
pub const DEFAULT_IMAGE_MAX_PIXELS: usize = 451_584;
pub const DEFAULT_VIDEO_MAX_PIXELS: usize = 768 * 28 * 28;
const MAX_ASPECT_RATIO: f64 = 200.0;
const VIDEO_CLIP_HASH_TAG: u64 = 0x4d33_5649_4445_4f5f;
const LABEL: &str = "MiniMax-M3";

struct PreprocessedClip {
    patches: Tensor,
    grid_thw: (usize, usize, usize),
    frame_seqlen: usize,
    timestamps: Option<Vec<f64>>,
    hash: Option<u64>,
    kind: MultimodalKind,
    kind_index: usize,
}

struct Preprocessed {
    clips: Vec<PreprocessedClip>,
    image_clip_count: usize,
    video_clip_count: usize,
}

pub struct MinimaxM3VlInputsProcessor {
    config: Config,
}

/// Rescales `(height, width)` to multiples of `factor` within `[min_pixels, max_pixels]`.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    let (h, w) = (height.max(1) as f64, width.max(1) as f64);
    let f = factor.max(1) as f64;
    if h.max(w) / h.min(w) > MAX_ASPECT_RATIO {
        inference_tensor::bail!(
            "MiniMax-M3 image aspect ratio {} exceeds limit {MAX_ASPECT_RATIO}",
            h.max(w) / h.min(w)
        );
    }
    // Python's round, which takes a tie to the even number
    let mut h_bar = ((h / f).round_ties_even() as usize).max(1) * factor;
    let mut w_bar = ((w / f).round_ties_even() as usize).max(1) * factor;
    if h_bar * w_bar > max_pixels {
        let beta = ((h * w) / max_pixels as f64).sqrt();
        h_bar = ((h / beta / f).floor() as usize).max(1) * factor;
        w_bar = ((w / beta / f).floor() as usize).max(1) * factor;
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        h_bar = ((h * beta / f).ceil() as usize).max(1) * factor;
        w_bar = ((w * beta / f).ceil() as usize).max(1) * factor;
    }
    Ok((h_bar, w_bar))
}

fn pixel_bounds(
    pre_cfg: &PreProcessorConfig,
    factor: usize,
    default_min: usize,
    default_max: usize,
) -> (usize, usize) {
    let area = factor * factor;
    let min_px = pre_cfg
        .min_pixels
        .or_else(|| pre_cfg.min_image_tokens.map(|n| n * area))
        .unwrap_or(default_min);
    let max_px = pre_cfg
        .max_pixels
        .or_else(|| pre_cfg.max_image_tokens.map(|n| n * area))
        .unwrap_or(default_max);
    (min_px, max_px.max(min_px))
}

// transformers saves the bounds as `size` edges; the published `[672, 672]` is no bound, and the defaults apply
fn image_pixel_bounds(pre_cfg: &PreProcessorConfig, factor: usize) -> (usize, usize) {
    let edge = |name: &str| pre_cfg.size.as_ref()?.get(name).map(|&px| px as usize);
    pixel_bounds(
        pre_cfg,
        factor,
        edge("shortest_edge").unwrap_or(DEFAULT_MIN_PIXELS),
        edge("longest_edge").unwrap_or(DEFAULT_IMAGE_MAX_PIXELS),
    )
}

fn resized(image: &DynamicImage, height: usize, width: usize) -> RgbImage {
    pil_resize_rgb_bicubic(&image.to_rgb8(), width, height)
}

impl MinimaxM3VlInputsProcessor {
    pub fn new(config: Config) -> Self {
        Self { config }
    }

    fn preprocess_sequence(
        &self,
        seq: &mut dyn MediaSequence,
        pre_cfg: &PreProcessorConfig,
        device: &Device,
    ) -> anyhow::Result<Preprocessed> {
        let v = &self.config.vision_config;
        let patch_size = pre_cfg.patch_size.unwrap_or(v.patch_size);
        let merge = pre_cfg
            .merge_size
            .unwrap_or_else(|| self.config.effective_spatial_merge_size());
        let temporal = pre_cfg
            .temporal_patch_size
            .unwrap_or_else(|| self.config.effective_temporal_patch_size());
        let factor = patch_size * merge;
        let mean = pre_cfg.image_mean.unwrap_or(OPENAI_CLIP_MEAN);
        let std = pre_cfg.image_std.unwrap_or(OPENAI_CLIP_STD);
        let (min_img_px, max_img_px) = image_pixel_bounds(pre_cfg, factor);

        let mut img_clips = Vec::new();
        let image_hashes = seq.image_hashes().map(<[u64]>::to_vec).unwrap_or_default();
        if let Some(raw_images) = seq.take_images() {
            validate_media_dimensions(&raw_images, true)?;
            for (idx, img) in raw_images.iter().enumerate() {
                let (w, h) = (img.width() as usize, img.height() as usize);
                let (th, tw) = smart_resize(h, w, factor, min_img_px, max_img_px)?;
                let resized = resized(img, th, tw);
                let chw = normalize_rgb_chw(&resized, mean, std);
                let group: Vec<&[f32]> = vec![chw.as_slice(); temporal];
                let gh = th / patch_size;
                let gw = tw / patch_size;
                let patch_dim = 3 * temporal * patch_size * patch_size;
                let data = patchify_spatial_merge_group(&group, th, tw, patch_size, merge);
                let patches = Tensor::from_vec(data, (gh * gw, patch_dim), device)?;
                let frame_seqlen = (gh / merge) * (gw / merge);
                img_clips.push(PreprocessedClip {
                    patches,
                    grid_thw: (1, gh, gw),
                    frame_seqlen,
                    timestamps: None,
                    hash: image_hashes.get(idx).copied(),
                    kind: MultimodalKind::Image,
                    kind_index: 0,
                });
            }
        }

        let vid_cfg = pre_cfg.video.as_deref().unwrap_or(pre_cfg);
        let v_mean = vid_cfg.image_mean.unwrap_or(mean);
        let v_std = vid_cfg.image_std.unwrap_or(std);
        let (min_vid_px, max_vid_px) = pixel_bounds(
            vid_cfg,
            factor,
            DEFAULT_MIN_PIXELS,
            DEFAULT_VIDEO_MAX_PIXELS,
        );
        let mut vid_clips = Vec::new();
        let video_hashes = seq.video_hashes().map(<[u64]>::to_vec).unwrap_or_default();
        let mut video_hash_cursor = 0usize;
        if let Some(raw_videos) = seq.take_videos() {
            for video in &raw_videos {
                if video.frames.is_empty() {
                    continue;
                }
                validate_media_dimensions(&video.frames[..1], true)?;
                let num_frames = video.frames.len();
                let vid_frame_hashes = video_hashes
                    .get(video_hash_cursor..video_hash_cursor + num_frames)
                    .map(<[u64]>::to_vec);
                video_hash_cursor = video_hash_cursor.saturating_add(num_frames);
                let (w, h) = (
                    video.frames[0].width() as usize,
                    video.frames[0].height() as usize,
                );
                let (th, tw) = smart_resize(h, w, factor, min_vid_px, max_vid_px)?;
                let mut frames_chw: Vec<Vec<f32>> = video
                    .frames
                    .iter()
                    .map(|f| {
                        let resized = resized(f, th, tw);
                        normalize_rgb_chw(&resized, v_mean, v_std)
                    })
                    .collect();
                let pad = (temporal - (frames_chw.len() % temporal)) % temporal;
                if let Some(last) = frames_chw.last().cloned() {
                    for _ in 0..pad {
                        frames_chw.push(last.clone());
                    }
                }
                let grid_t = frames_chw.len() / temporal;
                let gh = th / patch_size;
                let gw = tw / patch_size;
                let patch_dim = 3 * temporal * patch_size * patch_size;
                let mut all_data = Vec::with_capacity(grid_t * gh * gw * patch_dim);
                for chunk in frames_chw.chunks(temporal) {
                    let refs: Vec<&[f32]> = chunk.iter().map(Vec::as_slice).collect();
                    all_data.extend(patchify_spatial_merge_group(
                        &refs, th, tw, patch_size, merge,
                    ));
                }
                let patches = Tensor::from_vec(all_data, (grid_t * gh * gw, patch_dim), device)?;
                let frame_seqlen = (gh / merge) * (gw / merge);
                let raw_ts = video.timestamps_secs();
                let timestamps = (!raw_ts.is_empty()).then(|| {
                    (0..grid_t)
                        .map(|f| {
                            let idx = (f * temporal).min(raw_ts.len() - 1);
                            raw_ts[idx]
                        })
                        .collect()
                });
                let hash = vid_frame_hashes
                    .as_deref()
                    .map(|hashes| video_clip_hash(VIDEO_CLIP_HASH_TAG, hashes));
                vid_clips.push(PreprocessedClip {
                    patches,
                    grid_thw: (grid_t, gh, gw),
                    frame_seqlen,
                    timestamps,
                    hash,
                    kind: MultimodalKind::Video,
                    kind_index: 0,
                });
            }
        }

        let prompt = seq.get_initial_prompt();
        let img_placeholders = prompt.matches(IMAGE_TOKEN).count();
        let vid_placeholders = prompt.matches(VIDEO_TOKEN).count();
        if img_placeholders != img_clips.len() {
            return Err(InputsProcessorValidationError(format!(
                "The number of `{IMAGE_TOKEN}` tokens ({img_placeholders}) must match the number of images ({})",
                img_clips.len()
            ))
            .into());
        }
        if vid_placeholders != vid_clips.len() {
            return Err(InputsProcessorValidationError(format!(
                "The number of `{VIDEO_TOKEN}` tokens ({vid_placeholders}) must match the number of videos ({})",
                vid_clips.len()
            ))
            .into());
        }

        let mut img_iter = img_clips.into_iter();
        let mut vid_iter = vid_clips.into_iter();
        let mut clips = Vec::with_capacity(img_placeholders + vid_placeholders);
        let mut image_clip_count = 0usize;
        let mut video_clip_count = 0usize;
        let mut cursor = 0usize;
        while cursor < prompt.len() {
            let next_img = prompt[cursor..].find(IMAGE_TOKEN).map(|o| cursor + o);
            let next_vid = prompt[cursor..].find(VIDEO_TOKEN).map(|o| cursor + o);
            match (next_img, next_vid) {
                (Some(ip), Some(vp)) if ip <= vp => {
                    let mut clip = img_iter.next().expect("validated image count");
                    clip.kind_index = image_clip_count;
                    image_clip_count += 1;
                    clips.push(clip);
                    cursor = ip + IMAGE_TOKEN.len();
                }
                (Some(ip), None) => {
                    let mut clip = img_iter.next().expect("validated image count");
                    clip.kind_index = image_clip_count;
                    image_clip_count += 1;
                    clips.push(clip);
                    cursor = ip + IMAGE_TOKEN.len();
                }
                (_, Some(vp)) => {
                    let mut clip = vid_iter.next().expect("validated video count");
                    clip.kind_index = video_clip_count;
                    video_clip_count += 1;
                    clips.push(clip);
                    cursor = vp + VIDEO_TOKEN.len();
                }
                (None, None) => break,
            }
        }

        Ok(Preprocessed {
            clips,
            image_clip_count,
            video_clip_count,
        })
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
        let mut expanded = String::with_capacity(prompt.len());
        let mut cursor = 0usize;
        for clip in &processed.clips {
            match clip.kind {
                MultimodalKind::Image => {
                    let pos = prompt[cursor..]
                        .find(IMAGE_TOKEN)
                        .map(|o| cursor + o)
                        .ok_or_else(|| {
                            anyhow::anyhow!("MiniMax-M3 prompt is missing `{IMAGE_TOKEN}`")
                        })?;
                    expanded.push_str(&prompt[cursor..pos]);
                    expanded.push_str(VISION_START_TOKEN);
                    expanded.push_str(&IMAGE_TOKEN.repeat(clip.frame_seqlen));
                    expanded.push_str(VISION_END_TOKEN);
                    cursor = pos + IMAGE_TOKEN.len();
                }
                MultimodalKind::Video => {
                    let pos = prompt[cursor..]
                        .find(VIDEO_TOKEN)
                        .map(|o| cursor + o)
                        .ok_or_else(|| {
                            anyhow::anyhow!("MiniMax-M3 prompt is missing `{VIDEO_TOKEN}`")
                        })?;
                    expanded.push_str(&prompt[cursor..pos]);
                    for frame in 0..clip.grid_thw.0 {
                        if let Some(ts) = clip.timestamps.as_ref().and_then(|t| t.get(frame)) {
                            expanded.push_str(&format!("]<]{ts:.1} seconds[>["));
                        }
                        expanded.push_str(VISION_START_TOKEN);
                        expanded.push_str(&VIDEO_TOKEN.repeat(clip.frame_seqlen));
                        expanded.push_str(VISION_END_TOKEN);
                    }
                    cursor = pos + VIDEO_TOKEN.len();
                }
                _ => {}
            }
        }
        expanded.push_str(&prompt[cursor..]);

        let ids = encode_prompt(tokenizer, &expanded, false)?;

        if seq.mm_features().is_empty() && !processed.clips.is_empty() {
            let mut layout = MultimodalPromptLayout::default();
            let mut img_runs =
                find_image_placeholder_ranges(&ids, self.config.image_token_index).into_iter();
            let mut vid_runs =
                find_image_placeholder_ranges(&ids, self.config.video_token_index).into_iter();
            for clip in &processed.clips {
                let hash = clip.hash.unwrap_or(clip.kind_index as u64);
                match clip.kind {
                    MultimodalKind::Image => {
                        let Some((start, len)) = img_runs.next() else {
                            anyhow::bail!(
                                "MiniMax-M3 prompt has fewer image token runs than images"
                            );
                        };
                        if len != clip.frame_seqlen {
                            anyhow::bail!(
                                "MiniMax-M3 image token run len {len} != expected {}",
                                clip.frame_seqlen
                            );
                        }
                        layout.extend_ranges(
                            &[(start, len)],
                            &[hash],
                            MultimodalKind::Image,
                            MultimodalAttentionPolicy::Causal,
                        );
                    }
                    MultimodalKind::Video => {
                        let mut first_start = None;
                        let mut last_end = 0usize;
                        for _ in 0..clip.grid_thw.0 {
                            let Some((start, len)) = vid_runs.next() else {
                                anyhow::bail!(
                                    "MiniMax-M3 prompt has fewer video token runs than frames"
                                );
                            };
                            if len != clip.frame_seqlen {
                                anyhow::bail!(
                                    "MiniMax-M3 video frame token run len {len} != expected {}",
                                    clip.frame_seqlen
                                );
                            }
                            if first_start.is_none() {
                                first_start = Some(start);
                            }
                            last_end = start + len;
                        }
                        let start = first_start.expect("non-empty video clip");
                        layout.extend_ranges(
                            &[(start, last_end - start)],
                            &[hash],
                            MultimodalKind::Video,
                            MultimodalAttentionPolicy::Causal,
                        );
                    }
                    _ => {}
                }
            }
            seq.set_mm_features(layout.into_features());
        }

        seq.set_initial_prompt(expanded);
        seq.set_toks_and_reallocate(ids, paged_attn_metadata);
        seq.multimodal_mut().has_changed_prompt = true;
        Ok(())
    }

    fn select_clips(
        clips: &[&PreprocessedClip],
    ) -> Result<Option<(Tensor, Vec<MinimaxM3ClipSpec>)>> {
        if clips.is_empty() {
            return Ok(None);
        }
        let patch_tensors: Vec<&Tensor> = clips.iter().map(|c| &c.patches).collect();
        let pixel_values = Tensor::cat(&patch_tensors, 0)?;
        let specs = clips
            .iter()
            .map(|c| MinimaxM3ClipSpec {
                grid: c.grid_thw,
                hash: c.hash,
                is_video: matches!(c.kind, MultimodalKind::Video),
            })
            .collect();
        Ok(Some((pixel_values, specs)))
    }
}

impl MultimodalInputsProcessor for MinimaxM3VlInputsProcessor {
    // the clips are read off the prompt before its placeholders are expanded, so they cannot be read again after a hit
    fn retain_prefix_cached_images(&self) -> bool {
        true
    }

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
            true,
            |tok, seq, config, paged| {
                let processed =
                    cached_or_preprocess(seq, |s| self.preprocess_sequence(s, config, device))?;
                self.maybe_expand_prompt(tok, seq, &processed, paged)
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
        mut paged_attn_metadata: Option<PagedAttentionMeta>,
        mapper: Option<&dyn DeviceMapper>,
    ) -> anyhow::Result<InputProcessorOutput> {
        if no_kv_cache {
            anyhow::bail!("Vision model must have kv cache.");
        }
        let Some(tokenizer) = tokenizer else {
            anyhow::bail!("{LABEL} image processor requires a tokenizer");
        };
        let config = other_config.expect("Need a PreProcessorConfig config.");
        let config: &PreProcessorConfig = config.downcast_ref().expect("Downcast failed.");

        let mut pixel_chunks = Vec::new();
        let mut args = MinimaxM3VlSpecificArgs::default();
        if is_prompt {
            for seq in input_seqs
                .iter_mut()
                .filter(|seq| seq.has_images() || seq.has_videos())
            {
                let processed = cached_or_preprocess(&mut **seq, |s| {
                    self.preprocess_sequence(s, config, device)
                })?;
                self.maybe_expand_prompt(
                    &tokenizer,
                    &mut **seq,
                    &processed,
                    paged_attn_metadata.as_mut(),
                )?;
                let image_range =
                    active_mm_item_range(&**seq, MultimodalKind::Image, processed.image_clip_count);
                let video_range =
                    active_mm_item_range(&**seq, MultimodalKind::Video, processed.video_clip_count);
                let active_clips: Vec<&PreprocessedClip> = processed
                    .clips
                    .iter()
                    .filter(|clip| match clip.kind {
                        MultimodalKind::Image => image_range.contains(&clip.kind_index),
                        MultimodalKind::Video => video_range.contains(&clip.kind_index),
                        _ => false,
                    })
                    .collect();
                if let Some((pv, selected)) = Self::select_clips(&active_clips)? {
                    pixel_chunks.push(pv);
                    args.clips.extend(selected);
                }
            }
        }

        let recurrent_batch_kind = recurrent_batch_kind_for_input(
            is_prompt,
            host.staged_batch_width(input_seqs).is_some(),
        );
        finalize_vision_inputs(
            host,
            input_seqs,
            is_prompt,
            device,
            no_kv_cache,
            last_n_context_len,
            return_raw_logits,
            sliding_window,
            paged_attn_metadata.as_mut(),
            mapper,
            &pixel_chunks,
            args,
            recurrent_batch_kind,
            None,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    const FACTOR: usize = 28;

    fn bounds(json: &str) -> (usize, usize) {
        image_pixel_bounds(&serde_json::from_str(json).unwrap(), FACTOR)
    }

    #[test]
    fn image_bounds_come_from_edges_not_the_published_square() {
        let defaults = (DEFAULT_MIN_PIXELS, DEFAULT_IMAGE_MAX_PIXELS);
        assert_eq!(bounds(r#"{"size": [672, 672]}"#), defaults);
        assert_eq!(bounds("{}"), defaults);
        let edges = r#"{"size": {"shortest_edge": 6272, "longest_edge": 100352}}"#;
        assert_eq!(bounds(edges), (6272, 100_352));
        let pixels = r#"{"size": {"longest_edge": 100352}, "max_pixels": 200704}"#;
        assert_eq!(bounds(pixels), (DEFAULT_MIN_PIXELS, 200_704));
    }

    // (height, width) and the size the published image_processor.py's smart_resize gives it
    #[test]
    fn smart_resize_matches_the_published_processor() -> Result<()> {
        for ((h, w), expected) in [
            ((70, 70), (56, 56)),
            ((98, 126), (112, 112)),
            ((154, 210), (168, 224)),
            ((672, 672), (672, 672)),
            ((1080, 1920), (504, 896)),
            ((1920, 1080), (896, 504)),
            ((20, 30), (56, 84)),
            ((700, 672), (672, 644)),
            ((3000, 17), (2996, 28)),
        ] {
            let resized = smart_resize(h, w, FACTOR, DEFAULT_MIN_PIXELS, DEFAULT_IMAGE_MAX_PIXELS)?;
            assert_eq!(resized, expected, "{h}x{w}");
        }
        Ok(())
    }

    // `picture` and `show` of scripts/resize_pixels_reference.py, which printed the colors below
    fn picture(width: u32, height: u32) -> DynamicImage {
        let rgb = RgbImage::from_fn(width, height, |x, y| {
            let blocks = if (x / 5 + y / 7) % 2 == 0 {
                230
            } else {
                x * y % 200
            };
            Rgb([7 * x + 3 * y, blocks, x * x + 5 * y].map(|c| (c % 256) as u8))
        });
        DynamicImage::ImageRgb8(rgb)
    }

    fn diagonal(image: &RgbImage) -> [[u8; 3]; 8] {
        let (width, height) = image.dimensions();
        std::array::from_fn(|i| {
            let i = i as u32;
            image.get_pixel(i * (width - 1) / 7, i * (height - 1) / 7).0
        })
    }

    #[test]
    fn an_image_resizes_as_in_its_processor() {
        let expected = [
            [4, 230, 2],
            [175, 66, 214],
            [107, 65, 65],
            [40, 133, 123],
            [228, 116, 120],
            [161, 215, 71],
            [94, 98, 124],
            [26, 95, 94],
        ];
        assert_eq!(diagonal(&resized(&picture(150, 90), 56, 84)), expected);
    }
}
