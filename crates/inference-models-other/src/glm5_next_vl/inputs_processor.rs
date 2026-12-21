//! Inputs processor for GLM-5.3-Flash multimodal (ceil-aligned zero-padded resize, OpenAI CLIP
//! normalization, spatial-merge block patchification, and interleaved image/video expansion).

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::{
    any::Any,
    hash::{DefaultHasher, Hash, Hasher},
    ops::Range,
    sync::Arc,
};

use image::imageops::FilterType;
use image::{DynamicImage, Rgb, RgbImage};
use inference_tensor::{Device, Result, Tensor};
use tokenizers::Tokenizer;

use crate::device_map::DeviceMapper;
use crate::media_inputs::{
    media::{MultimodalPromptLayout, find_image_placeholder_ranges},
    preprocessor_config::PreProcessorConfig,
    processor::{
        InnerInputProcessorOutput, InputMetadata, InputProcessorOutput, InputsHost,
        InputsProcessorValidationError, MediaSequence, ModelInputs, MultimodalInputsProcessor,
        TextInputs,
    },
};
use crate::model::recurrent_batch_kind_for_input;
use crate::paged_attention::{
    PagedAttentionMeta,
    block_hash::{MultimodalAttentionPolicy, MultimodalKind},
};

use super::Glm5NextVlSpecificArgs;
use super::config::Config;

pub const IMAGE_TOKEN: &str = "<|image|>";
pub const VIDEO_TOKEN: &str = "<|video|>";
pub const OPENAI_CLIP_MEAN: [f64; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
pub const OPENAI_CLIP_STD: [f64; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_11];
pub const DEFAULT_MIN_IMAGE_TOKENS: usize = 16;
pub const DEFAULT_MAX_IMAGE_TOKENS: usize = 14_745;
pub const DEFAULT_MAX_VIDEO_TOKENS: usize = 240_000;
const VIDEO_CLIP_HASH_TAG: u64 = 0x5649_4445_4f5f_434c;

fn video_clip_hash(frame_hashes: &[u64]) -> u64 {
    let mut hasher = DefaultHasher::new();
    VIDEO_CLIP_HASH_TAG.hash(&mut hasher);
    frame_hashes.hash(&mut hasher);
    hasher.finish()
}

struct PreprocessedClip {
    patches: Tensor,
    grid_thw: (usize, usize, usize),
    merged_tokens: usize,
    timestamp_secs: Option<f64>,
    hash: Option<u64>,
    kind: MultimodalKind,
    kind_index: usize,
}

enum PromptMediaEntry {
    Image(usize),
    Video(Range<usize>),
}

struct Preprocessed {
    clips: Vec<PreprocessedClip>,
    entries: Vec<PromptMediaEntry>,
    image_clip_count: usize,
    video_clip_count: usize,
}

pub struct Glm5NextVlInputsProcessor {
    config: Config,
}

fn align_up(value: usize, factor: usize) -> usize {
    value.div_ceil(factor) * factor
}

/// Computes `(aligned_height, aligned_width)` matching `Glm5Next` `smart_resize`.
fn smart_resize(
    num_frames: usize,
    height: usize,
    width: usize,
    temporal_factor: usize,
    factor: usize,
    min_tokens: usize,
    max_tokens: usize,
) -> Result<(usize, usize)> {
    let pixels_per_token = temporal_factor * factor * factor;
    let min_pixels = min_tokens * pixels_per_token;
    let max_pixels = max_tokens * pixels_per_token;
    let aligned_frames = temporal_factor.max(
        ((num_frames as f64 / temporal_factor as f64).round_ties_even() as usize) * temporal_factor,
    );
    let mut aligned_h = align_up(height, factor);
    let mut aligned_w = align_up(width, factor);
    let mut budget = aligned_frames * aligned_h * aligned_w;

    if budget < min_pixels {
        let scale = (min_pixels as f64 / (num_frames * height * width) as f64).sqrt();
        aligned_h = align_up((height as f64 * scale).ceil().max(1.0) as usize, factor);
        aligned_w = align_up((width as f64 * scale).ceil().max(1.0) as usize, factor);
        budget = aligned_frames * aligned_h * aligned_w;
    }

    if budget > max_pixels {
        let min_required = aligned_frames * factor * factor;
        if max_pixels < min_required {
            inference_tensor::bail!(
                "GLM-5.3-Flash max_pixels={max_pixels} is smaller than one aligned patch ({min_required})"
            );
        }
        let (mut low, mut high) = (1usize, height);
        let (mut best_h, mut best_w) = (factor, factor);
        while low <= high {
            let content_h = (low + high) / 2;
            let content_w =
                ((width as f64 * content_h as f64 / height as f64).floor() as usize).max(1);
            let cand_h = align_up(content_h, factor);
            let cand_w = align_up(content_w, factor);
            if aligned_frames * cand_h * cand_w <= max_pixels {
                best_h = cand_h;
                best_w = cand_w;
                low = content_h + 1;
            } else {
                if content_h == 0 {
                    break;
                }
                high = content_h - 1;
            }
        }
        aligned_h = best_h;
        aligned_w = best_w;
    }

    Ok((aligned_h, aligned_w))
}

fn resize_and_pad_frame(
    img: &DynamicImage,
    num_frames: usize,
    target_h: usize,
    target_w: usize,
    temporal_factor: usize,
    factor: usize,
    min_tokens: usize,
) -> RgbImage {
    let rgb = img.to_rgb8();
    let (width, height) = (rgb.width() as usize, rgb.height() as usize);
    let pixels_per_token = temporal_factor * factor * factor;
    let mut scale = (target_h as f64 / height as f64).min(target_w as f64 / width as f64);
    if num_frames * height * width >= pixels_per_token * min_tokens {
        scale = scale.min(1.0);
    }
    let content_h = ((height as f64 * scale).floor() as usize)
        .min(target_h)
        .max(1);
    let content_w = ((width as f64 * scale).floor() as usize)
        .min(target_w)
        .max(1);
    let resized = if (content_h, content_w) != (height, width) {
        image::imageops::resize(
            &rgb,
            content_w as u32,
            content_h as u32,
            FilterType::CatmullRom,
        )
    } else {
        rgb
    };
    if content_h == target_h && content_w == target_w {
        return resized;
    }
    let mut canvas = RgbImage::from_pixel(target_w as u32, target_h as u32, Rgb([0, 0, 0]));
    image::imageops::overlay(&mut canvas, &resized, 0, 0);
    canvas
}

fn normalize_frame_chw(frame: &RgbImage, mean: [f64; 3], std: [f64; 3]) -> Vec<f32> {
    let (w, h) = (frame.width() as usize, frame.height() as usize);
    let hw = h * w;
    let mut out = vec![0f32; 3 * hw];
    for y in 0..h {
        for x in 0..w {
            let px = frame.get_pixel(x as u32, y as u32).0;
            let idx = y * w + x;
            for c in 0..3 {
                let v = f64::from(px[c]) / 255.0;
                out[c * hw + idx] = ((v - mean[c]) / std[c]) as f32;
            }
        }
    }
    out
}

/// Packs `t_size` normalized CHW frames of size `(h, w)` into `(gh * gw, 3 * t_size * p * p)`
/// in `(gh/m, gw/m, m, m, c, t, p, p)` spatial-merge block order.
fn patchify_temporal_group(
    frames_chw: &[&[f32]],
    h: usize,
    w: usize,
    patch_size: usize,
    merge: usize,
    device: &Device,
) -> Result<(Tensor, usize, usize)> {
    let gh = h / patch_size;
    let gw = w / patch_size;
    let t_size = frames_chw.len();
    let hw = h * w;
    let patch_dim = 3 * t_size * patch_size * patch_size;
    let mut out = Vec::with_capacity(gh * gw * patch_dim);
    for hb in 0..(gh / merge) {
        for wb in 0..(gw / merge) {
            for mh in 0..merge {
                for mw in 0..merge {
                    let pr = hb * merge + mh;
                    let pc = wb * merge + mw;
                    for c in 0..3 {
                        for frame in frames_chw {
                            for py in 0..patch_size {
                                let y = pr * patch_size + py;
                                let row = c * hw + y * w + pc * patch_size;
                                out.extend_from_slice(&frame[row..row + patch_size]);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((Tensor::from_vec(out, (gh * gw, patch_dim), device)?, gh, gw))
}

impl Glm5NextVlInputsProcessor {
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
        let merge = pre_cfg.merge_size.unwrap_or(v.spatial_merge_size);
        let temporal = pre_cfg.temporal_patch_size.unwrap_or(v.temporal_patch_size);
        let factor = patch_size * merge;
        let mean = pre_cfg.image_mean.unwrap_or(OPENAI_CLIP_MEAN);
        let std = pre_cfg.image_std.unwrap_or(OPENAI_CLIP_STD);
        let min_img_toks = pre_cfg.min_image_tokens.unwrap_or(DEFAULT_MIN_IMAGE_TOKENS);
        let max_img_toks = pre_cfg.max_image_tokens.unwrap_or(DEFAULT_MAX_IMAGE_TOKENS);

        let mut img_clips = Vec::new();
        let image_hashes = seq.image_hashes().map(<[u64]>::to_vec).unwrap_or_default();
        if let Some(raw_images) = seq.take_images() {
            for (idx, img) in raw_images.iter().enumerate() {
                let (w, h) = (img.width() as usize, img.height() as usize);
                let (target_h, target_w) =
                    smart_resize(temporal, h, w, temporal, factor, min_img_toks, max_img_toks)?;
                let canvas = resize_and_pad_frame(
                    img,
                    temporal,
                    target_h,
                    target_w,
                    temporal,
                    factor,
                    min_img_toks,
                );
                let chw = normalize_frame_chw(&canvas, mean, std);
                let group: Vec<&[f32]> = vec![chw.as_slice(); temporal];
                let (patches, gh, gw) =
                    patchify_temporal_group(&group, target_h, target_w, patch_size, merge, device)?;
                let merged_tokens = (gh / merge) * (gw / merge);
                img_clips.push(PreprocessedClip {
                    patches,
                    grid_thw: (1, gh, gw),
                    merged_tokens,
                    timestamp_secs: None,
                    hash: image_hashes.get(idx).copied(),
                    kind: MultimodalKind::Image,
                    kind_index: 0,
                });
            }
        }

        let vid_cfg = pre_cfg.video.as_deref().unwrap_or(pre_cfg);
        let v_mean = vid_cfg.image_mean.unwrap_or(mean);
        let v_std = vid_cfg.image_std.unwrap_or(std);
        let min_vid_toks = vid_cfg.min_image_tokens.unwrap_or(min_img_toks);
        let max_vid_toks = vid_cfg.max_image_tokens.unwrap_or(DEFAULT_MAX_VIDEO_TOKENS);
        let mut vid_clips = Vec::new();
        let video_hashes = seq.video_hashes().map(<[u64]>::to_vec).unwrap_or_default();
        let mut video_hash_cursor = 0usize;
        if let Some(raw_videos) = seq.take_videos() {
            for video in &raw_videos {
                if video.frames.is_empty() {
                    continue;
                }
                let num_frames = video.frames.len();
                let mut vid_frame_hashes = video_hashes
                    .get(video_hash_cursor..video_hash_cursor + num_frames)
                    .map(<[u64]>::to_vec);
                video_hash_cursor = video_hash_cursor.saturating_add(num_frames);
                let (w, h) = (
                    video.frames[0].width() as usize,
                    video.frames[0].height() as usize,
                );
                let (target_h, target_w) = smart_resize(
                    num_frames,
                    h,
                    w,
                    temporal,
                    factor,
                    min_vid_toks,
                    max_vid_toks,
                )?;
                let mut frames_chw: Vec<Vec<f32>> = video
                    .frames
                    .iter()
                    .map(|f| {
                        let canvas = resize_and_pad_frame(
                            f,
                            num_frames,
                            target_h,
                            target_w,
                            temporal,
                            factor,
                            min_vid_toks,
                        );
                        normalize_frame_chw(&canvas, v_mean, v_std)
                    })
                    .collect();
                let pad = (temporal - (frames_chw.len() % temporal)) % temporal;
                if let Some(last) = frames_chw.last().cloned() {
                    for _ in 0..pad {
                        frames_chw.push(last.clone());
                    }
                }
                if let Some(hashes) = vid_frame_hashes.as_mut()
                    && let Some(&last_hash) = hashes.last()
                {
                    for _ in 0..pad {
                        hashes.push(last_hash);
                    }
                }
                let timestamps = video.timestamps_secs();
                let mut clips = Vec::with_capacity(frames_chw.len() / temporal);
                for (c_idx, chunk) in frames_chw.chunks(temporal).enumerate() {
                    let refs: Vec<&[f32]> = chunk.iter().map(Vec::as_slice).collect();
                    let (patches, gh, gw) = patchify_temporal_group(
                        &refs, target_h, target_w, patch_size, merge, device,
                    )?;
                    let merged_tokens = (gh / merge) * (gw / merge);
                    let ts = timestamps
                        .get(c_idx * temporal)
                        .copied()
                        .unwrap_or(c_idx as f64);
                    let hash = vid_frame_hashes
                        .as_deref()
                        .and_then(|hashes| hashes.get(c_idx * temporal..(c_idx + 1) * temporal))
                        .map(video_clip_hash);
                    clips.push(PreprocessedClip {
                        patches,
                        grid_thw: (1, gh, gw),
                        merged_tokens,
                        timestamp_secs: Some(ts),
                        hash,
                        kind: MultimodalKind::Video,
                        kind_index: 0,
                    });
                }
                vid_clips.push(clips);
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
        let mut clips = Vec::new();
        let mut entries = Vec::with_capacity(img_placeholders + vid_placeholders);
        let mut image_clip_count = 0usize;
        let mut video_clip_count = 0usize;
        let mut cursor = 0usize;
        while cursor < prompt.len() {
            let next_img = prompt[cursor..].find(IMAGE_TOKEN).map(|o| cursor + o);
            let next_vid = prompt[cursor..].find(VIDEO_TOKEN).map(|o| cursor + o);
            match (next_img, next_vid) {
                (Some(ip), Some(vp)) if ip <= vp => {
                    let idx = clips.len();
                    let mut clip = img_iter.next().expect("validated image count");
                    clip.kind_index = image_clip_count;
                    image_clip_count += 1;
                    clips.push(clip);
                    entries.push(PromptMediaEntry::Image(idx));
                    cursor = ip + IMAGE_TOKEN.len();
                }
                (Some(ip), None) => {
                    let idx = clips.len();
                    let mut clip = img_iter.next().expect("validated image count");
                    clip.kind_index = image_clip_count;
                    image_clip_count += 1;
                    clips.push(clip);
                    entries.push(PromptMediaEntry::Image(idx));
                    cursor = ip + IMAGE_TOKEN.len();
                }
                (_, Some(vp)) => {
                    let start = clips.len();
                    for mut clip in vid_iter.next().expect("validated video count") {
                        clip.kind_index = video_clip_count;
                        video_clip_count += 1;
                        clips.push(clip);
                    }
                    let end = clips.len();
                    entries.push(PromptMediaEntry::Video(start..end));
                    cursor = vp + VIDEO_TOKEN.len();
                }
                (None, None) => break,
            }
        }

        Ok(Preprocessed {
            clips,
            entries,
            image_clip_count,
            video_clip_count,
        })
    }

    fn cached_or_preprocess(
        &self,
        seq: &mut dyn MediaSequence,
        pre_cfg: &PreProcessorConfig,
        device: &Device,
    ) -> anyhow::Result<Arc<Preprocessed>> {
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
        let mut expanded = String::with_capacity(prompt.len());
        let mut cursor = 0usize;
        for entry in &processed.entries {
            match entry {
                PromptMediaEntry::Image(idx) => {
                    let pos = prompt[cursor..]
                        .find(IMAGE_TOKEN)
                        .map(|o| cursor + o)
                        .ok_or_else(|| {
                            anyhow::anyhow!("GLM-5.3-Flash prompt is missing `{IMAGE_TOKEN}`")
                        })?;
                    expanded.push_str(&prompt[cursor..pos]);
                    expanded.push_str(&IMAGE_TOKEN.repeat(processed.clips[*idx].merged_tokens));
                    cursor = pos + IMAGE_TOKEN.len();
                }
                PromptMediaEntry::Video(range) => {
                    let pos = prompt[cursor..]
                        .find(VIDEO_TOKEN)
                        .map(|o| cursor + o)
                        .ok_or_else(|| {
                            anyhow::anyhow!("GLM-5.3-Flash prompt is missing `{VIDEO_TOKEN}`")
                        })?;
                    expanded.push_str(&prompt[cursor..pos]);
                    for clip in &processed.clips[range.clone()] {
                        let ts = clip.timestamp_secs.unwrap_or(0.0);
                        expanded.push_str(&format!(
                            "<|begin_of_image|>{}<|end_of_image|>{ts:.1} seconds",
                            IMAGE_TOKEN.repeat(clip.merged_tokens)
                        ));
                    }
                    cursor = pos + VIDEO_TOKEN.len();
                }
            }
        }
        expanded.push_str(&prompt[cursor..]);

        let ids = tokenizer
            .encode_fast(expanded.clone(), false)
            .map_err(|err| anyhow::anyhow!(err.to_string()))?
            .get_ids()
            .to_vec();

        if seq.mm_features().is_empty() && !processed.clips.is_empty() {
            let mut layout = MultimodalPromptLayout::default();
            let mut runs =
                find_image_placeholder_ranges(&ids, self.config.image_token_id).into_iter();
            let mut run = runs.next();
            for clip in &processed.clips {
                let count = clip.merged_tokens;
                let Some((start, len)) = run else {
                    anyhow::bail!(
                        "GLM-5.3-Flash prompt has fewer media tokens than preprocessed clips"
                    );
                };
                if len < count {
                    anyhow::bail!("GLM-5.3-Flash prompt cuts a clip's {count} media tokens short");
                }
                let hash = clip.hash.unwrap_or(clip.kind_index as u64);
                layout.extend_ranges(
                    &[(start, count)],
                    &[hash],
                    clip.kind,
                    MultimodalAttentionPolicy::Causal,
                );
                run = if len == count {
                    runs.next()
                } else {
                    Some((start + count, len - count))
                };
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
    ) -> Result<Option<(Tensor, Glm5NextVlSpecificArgs)>> {
        if clips.is_empty() {
            return Ok(None);
        }
        let patch_tensors: Vec<&Tensor> = clips.iter().map(|c| &c.patches).collect();
        let pixel_values = Tensor::cat(&patch_tensors, 0)?;
        let grids = clips.iter().map(|c| c.grid_thw).collect();
        let clip_hashes: Vec<u64> = clips.iter().filter_map(|c| c.hash).collect();
        Ok(Some((
            pixel_values,
            Glm5NextVlSpecificArgs {
                grids,
                clip_hashes: if clip_hashes.len() == clips.len() {
                    clip_hashes
                } else {
                    Vec::new()
                },
            },
        )))
    }
}

impl MultimodalInputsProcessor for Glm5NextVlInputsProcessor {
    fn prepare_for_paged_prompt_planning(
        &self,
        tokenizer: Option<Arc<Tokenizer>>,
        input_seqs: &mut [&mut dyn MediaSequence],
        device: &Device,
        other_config: Option<Arc<dyn Any>>,
        mut paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> anyhow::Result<()> {
        let Some(tokenizer) = tokenizer else {
            anyhow::bail!("GLM-5.3-Flash image processor requires a tokenizer");
        };
        if !input_seqs
            .iter()
            .any(|seq| seq.has_images() || seq.has_videos())
        {
            return Ok(());
        }
        let config = other_config.expect("Need a PreProcessorConfig config.");
        let config: &PreProcessorConfig = config.downcast_ref().expect("Downcast failed.");
        for seq in input_seqs {
            if (!seq.has_images() && !seq.has_videos()) || seq.multimodal().has_changed_prompt {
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
            anyhow::bail!("GLM-5.3-Flash image processor requires a tokenizer");
        };
        let config = other_config.expect("Need a PreProcessorConfig config.");
        let config: &PreProcessorConfig = config.downcast_ref().expect("Downcast failed.");

        let mut pixel_chunks = Vec::new();
        let mut args = Glm5NextVlSpecificArgs::default();
        if is_prompt {
            for seq in input_seqs
                .iter_mut()
                .filter(|seq| seq.has_images() || seq.has_videos())
            {
                let processed = self.cached_or_preprocess(&mut **seq, config, device)?;
                self.maybe_expand_prompt(
                    &tokenizer,
                    &mut **seq,
                    &processed,
                    paged_attn_metadata.as_mut(),
                )?;
                let active_range = |kind: MultimodalKind, count: usize| -> Range<usize> {
                    if count == 0 {
                        0..0
                    } else if seq.is_chunked_prefill_view() {
                        seq.active_local_multimodal_item_range(kind, count)
                            .unwrap_or(0..0)
                    } else {
                        seq.count_prefix_cached_mm_items_by_kind(kind)..count
                    }
                };
                let image_range = active_range(MultimodalKind::Image, processed.image_clip_count);
                let video_range = active_range(MultimodalKind::Video, processed.video_clip_count);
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
                    args.grids.extend(selected.grids);
                    args.clip_hashes.extend(selected.clip_hashes);
                }
            }
        }

        let recurrent_batch_kind = recurrent_batch_kind_for_input(
            is_prompt,
            host.staged_batch_width(input_seqs).is_some(),
        );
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
                recurrent_batch_kind,
            }),
            seq_indices,
        })
    }
}
