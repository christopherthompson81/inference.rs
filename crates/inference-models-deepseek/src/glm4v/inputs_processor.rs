//! Inputs processor shared by GLM-4.1V, GLM-4.6V-Flash, GLM-4.5V, GLM-4.6V, and GLM-OCR:
//! `smart_resize` (factor-rounded bicubic resize), OpenAI CLIP normalization, spatial-merge
//! patchification, image/video expansion, and 3D M-RoPE decode delta folding.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::{
    any::Any,
    hash::{DefaultHasher, Hash, Hasher},
    ops::Range,
    sync::Arc,
};

use image::imageops::FilterType;
use image::{DynamicImage, RgbImage};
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

use super::Glm4vSpecificArgs;
use super::rope_index::position_delta;

pub const IMAGE_TOKEN: &str = "<|image|>";
pub const VIDEO_TOKEN: &str = "<|video|>";
pub const OPENAI_CLIP_MEAN: [f64; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
pub const OPENAI_CLIP_STD: [f64; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_11];
pub const DEFAULT_MIN_PIXELS: usize = 112 * 112;
pub const DEFAULT_MAX_IMAGE_PIXELS: usize = 9_633_792;
pub const DEFAULT_MAX_VIDEO_PIXELS: usize = 47_040_000;
const VIDEO_CLIP_HASH_TAG: u64 = 0x474c_4d34_565f_434c;
const MAX_ASPECT_RATIO: f64 = 200.0;

#[derive(Debug, Clone)]
pub struct Glm4vProcessorMeta {
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    pub image_token_id: u32,
    pub default_seconds_timestamps: bool,
}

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

pub struct Glm4vInputsProcessor {
    meta: Glm4vProcessorMeta,
}

/// Exact port of transformers `glm4v` `smart_resize` for both images and videos.
pub fn smart_resize(
    num_frames: usize,
    mut height: usize,
    mut width: usize,
    temporal_factor: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    if num_frames < temporal_factor {
        inference_tensor::bail!(
            "GLM-4V num_frames ({num_frames}) must be >= temporal_factor ({temporal_factor})"
        );
    }
    if height < factor || width < factor {
        let scale = (factor as f64 / height.max(1) as f64).max(factor as f64 / width.max(1) as f64);
        height = ((height as f64 * scale) as usize).max(1);
        width = ((width as f64 * scale) as usize).max(1);
    }
    let ratio = height.max(width) as f64 / height.min(width).max(1) as f64;
    if ratio > MAX_ASPECT_RATIO {
        inference_tensor::bail!("GLM-4V aspect ratio {ratio:.1} exceeds {MAX_ASPECT_RATIO}");
    }

    let mut h_bar = ((height as f64 / factor as f64).round_ties_even() as usize) * factor;
    let mut w_bar = ((width as f64 / factor as f64).round_ties_even() as usize) * factor;
    let t_bar =
        ((num_frames as f64 / temporal_factor as f64).round_ties_even() as usize) * temporal_factor;

    let volume = t_bar.saturating_mul(h_bar).saturating_mul(w_bar);
    if volume > max_pixels {
        let beta = ((num_frames * height * width) as f64 / max_pixels as f64).sqrt();
        h_bar = factor.max(((height as f64 / beta / factor as f64).floor() as usize) * factor);
        w_bar = factor.max(((width as f64 / beta / factor as f64).floor() as usize) * factor);
    } else if volume < min_pixels {
        let beta = (min_pixels as f64 / (num_frames * height * width).max(1) as f64).sqrt();
        h_bar = ((height as f64 * beta / factor as f64).ceil() as usize) * factor;
        w_bar = ((width as f64 * beta / factor as f64).ceil() as usize) * factor;
    }

    Ok((h_bar.max(factor), w_bar.max(factor)))
}

fn pixel_bound(
    cfg: &PreProcessorConfig,
    size_key: &str,
    flat: Option<usize>,
    default: usize,
) -> usize {
    cfg.size
        .as_ref()
        .and_then(|s| s.get(size_key))
        .copied()
        .map(|v| v as usize)
        .or(flat)
        .unwrap_or(default)
}

fn resize_frame(img: &DynamicImage, target_h: usize, target_w: usize) -> RgbImage {
    let rgb = img.to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    if (h, w) == (target_h, target_w) {
        rgb
    } else {
        image::imageops::resize(
            &rgb,
            target_w as u32,
            target_h as u32,
            FilterType::CatmullRom,
        )
    }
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

impl Glm4vInputsProcessor {
    pub fn new(meta: Glm4vProcessorMeta) -> Self {
        Self { meta }
    }

    fn uses_seconds_timestamps(&self, pre_cfg: &PreProcessorConfig) -> bool {
        let vid_class = pre_cfg
            .video
            .as_deref()
            .and_then(|v| v.processor_class.as_deref());
        let cls = vid_class.or(pre_cfg.processor_class.as_deref());
        match cls {
            Some("Glm46VProcessor") => true,
            Some("Glm4vProcessor") => false,
            _ => self.meta.default_seconds_timestamps,
        }
    }

    fn preprocess_sequence(
        &self,
        seq: &mut dyn MediaSequence,
        pre_cfg: &PreProcessorConfig,
        device: &Device,
    ) -> anyhow::Result<Preprocessed> {
        let patch_size = pre_cfg.patch_size.unwrap_or(self.meta.patch_size);
        let merge = pre_cfg.merge_size.unwrap_or(self.meta.spatial_merge_size);
        let temporal = pre_cfg
            .temporal_patch_size
            .unwrap_or(self.meta.temporal_patch_size);
        let factor = patch_size * merge;
        let mean = pre_cfg.image_mean.unwrap_or(OPENAI_CLIP_MEAN);
        let std = pre_cfg.image_std.unwrap_or(OPENAI_CLIP_STD);
        let min_img_px = pixel_bound(
            pre_cfg,
            "shortest_edge",
            pre_cfg.min_pixels,
            DEFAULT_MIN_PIXELS,
        );
        let max_img_px = pixel_bound(
            pre_cfg,
            "longest_edge",
            pre_cfg.max_pixels,
            DEFAULT_MAX_IMAGE_PIXELS,
        );

        let mut img_clips = Vec::new();
        let image_hashes = seq.image_hashes().map(<[u64]>::to_vec).unwrap_or_default();
        if let Some(raw_images) = seq.take_images() {
            for (idx, img) in raw_images.iter().enumerate() {
                let (w, h) = (img.width() as usize, img.height() as usize);
                let (target_h, target_w) =
                    smart_resize(temporal, h, w, temporal, factor, min_img_px, max_img_px)?;
                let frame = resize_frame(img, target_h, target_w);
                let chw = normalize_frame_chw(&frame, mean, std);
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
        let min_vid_px = pixel_bound(vid_cfg, "shortest_edge", vid_cfg.min_pixels, min_img_px);
        let max_vid_px = pixel_bound(
            vid_cfg,
            "longest_edge",
            vid_cfg.max_pixels,
            DEFAULT_MAX_VIDEO_PIXELS,
        );
        let mut vid_clips = Vec::new();
        let video_hashes = seq.video_hashes().map(<[u64]>::to_vec).unwrap_or_default();
        let mut video_hash_cursor = 0usize;
        if let Some(raw_videos) = seq.take_videos() {
            for video in &raw_videos {
                if video.frames.is_empty() {
                    continue;
                }
                let raw_len = video.frames.len();
                let mut vid_frame_hashes = video_hashes
                    .get(video_hash_cursor..video_hash_cursor + raw_len)
                    .map(<[u64]>::to_vec);
                video_hash_cursor = video_hash_cursor.saturating_add(raw_len);
                let (w, h) = (
                    video.frames[0].width() as usize,
                    video.frames[0].height() as usize,
                );
                let effective_frames = raw_len.div_ceil(temporal) * temporal;
                let (target_h, target_w) = smart_resize(
                    effective_frames,
                    h,
                    w,
                    temporal,
                    factor,
                    min_vid_px,
                    max_vid_px,
                )?;
                let mut frames_chw: Vec<Vec<f32>> = video
                    .frames
                    .iter()
                    .map(|f| {
                        normalize_frame_chw(&resize_frame(f, target_h, target_w), v_mean, v_std)
                    })
                    .collect();
                let pad = effective_frames - frames_chw.len();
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
        seconds_timestamps: bool,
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
                            anyhow::anyhow!("GLM-4V prompt is missing `{IMAGE_TOKEN}`")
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
                            anyhow::anyhow!("GLM-4V prompt is missing `{VIDEO_TOKEN}`")
                        })?;
                    expanded.push_str(&prompt[cursor..pos]);
                    for clip in &processed.clips[range.clone()] {
                        let ts = clip.timestamp_secs.unwrap_or(0.0);
                        let ts_str = if seconds_timestamps {
                            format!("{ts:.1} seconds")
                        } else {
                            format!("{}", ts as i64)
                        };
                        expanded.push_str(&format!(
                            "<|begin_of_image|>{}<|end_of_image|>{ts_str}",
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
                find_image_placeholder_ranges(&ids, self.meta.image_token_id).into_iter();
            let mut run = runs.next();
            for clip in &processed.clips {
                let count = clip.merged_tokens;
                let Some((start, len)) = run else {
                    anyhow::bail!("GLM-4V prompt has fewer media tokens than preprocessed clips");
                };
                if len < count {
                    anyhow::bail!("GLM-4V prompt cuts a clip's {count} media tokens short");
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
}

impl MultimodalInputsProcessor for Glm4vInputsProcessor {
    fn prepare_for_paged_prompt_planning(
        &self,
        tokenizer: Option<Arc<Tokenizer>>,
        input_seqs: &mut [&mut dyn MediaSequence],
        device: &Device,
        other_config: Option<Arc<dyn Any>>,
        mut paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> anyhow::Result<()> {
        let Some(tokenizer) = tokenizer else {
            anyhow::bail!("GLM-4V image processor requires a tokenizer");
        };
        if !input_seqs
            .iter()
            .any(|seq| seq.has_images() || seq.has_videos())
        {
            return Ok(());
        }
        let config = other_config.expect("Need a PreProcessorConfig config.");
        let config: &PreProcessorConfig = config.downcast_ref().expect("Downcast failed.");
        let seconds_timestamps = self.uses_seconds_timestamps(config);
        for seq in input_seqs {
            if (!seq.has_images() && !seq.has_videos()) || seq.multimodal().has_changed_prompt {
                continue;
            }
            let processed = self.cached_or_preprocess(&mut **seq, config, device)?;
            self.maybe_expand_prompt(
                &tokenizer,
                &mut **seq,
                &processed,
                seconds_timestamps,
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
            anyhow::bail!("GLM-4V image processor requires a tokenizer");
        };
        let config = other_config.expect("Need a PreProcessorConfig config.");
        let config: &PreProcessorConfig = config.downcast_ref().expect("Downcast failed.");
        let seconds_timestamps = self.uses_seconds_timestamps(config);
        let merge = config.merge_size.unwrap_or(self.meta.spatial_merge_size);

        let mut pixel_chunks = Vec::new();
        let mut clip_grids: Vec<Vec<(usize, usize, usize)>> = Vec::with_capacity(input_seqs.len());
        let mut active_clip_hashes: Vec<Option<u64>> = Vec::new();
        let mut vision_rows: Vec<usize> = Vec::new();

        for (row, seq) in input_seqs.iter_mut().enumerate() {
            // Read cached_media first so prefix-cache hits and post-media chunks keep full clip_grids for M-RoPE.
            let cached = seq
                .multimodal()
                .cached_media
                .clone()
                .and_then(|cached| cached.downcast::<Preprocessed>().ok());
            let Some(processed) = (match cached {
                Some(processed) => Some(processed),
                None if seq.has_images() || seq.has_videos() => {
                    Some(self.cached_or_preprocess(&mut **seq, config, device)?)
                }
                None => None,
            }) else {
                clip_grids.push(Vec::new());
                continue;
            };
            self.maybe_expand_prompt(
                &tokenizer,
                &mut **seq,
                &processed,
                seconds_timestamps,
                paged_attn_metadata.as_mut(),
            )?;
            // Include only clips whose placeholders are present in the prompt prefix so far (chunked prefill can stop before or between clips).
            let image_tokens_seen = seq
                .prompt_position_source_toks()
                .iter()
                .filter(|&&id| id == self.meta.image_token_id)
                .count();
            let mut seen_tokens = 0usize;
            let mut row_grids = Vec::with_capacity(processed.clips.len());
            for clip in &processed.clips {
                if seen_tokens + clip.merged_tokens > image_tokens_seen {
                    break;
                }
                seen_tokens += clip.merged_tokens;
                row_grids.push(clip.grid_thw);
            }
            if is_prompt {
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
                if !active_clips.is_empty() {
                    for clip in &active_clips {
                        pixel_chunks.push(clip.patches.clone());
                        active_clip_hashes.push(clip.hash);
                    }
                    vision_rows.push(row);
                }
            }
            clip_grids.push(row_grids);
        }

        // Fold each row's M-RoPE position delta into decode position_ids so CUDA decode graphs stay device-only.
        let deltas = if is_prompt {
            Vec::new()
        } else {
            input_seqs
                .iter_mut()
                .zip(&clip_grids)
                .map(
                    |(seq, row_grids)| match seq.multimodal().mrope_position_delta {
                        Some(delta) => delta,
                        None => {
                            let delta = position_delta(
                                seq.prompt_position_source_toks(),
                                row_grids,
                                self.meta.image_token_id,
                                merge,
                            );
                            seq.multimodal_mut().mrope_position_delta = Some(delta);
                            delta
                        }
                    },
                )
                .collect()
        };

        let prompt_ids: Vec<Vec<u32>> = input_seqs
            .iter()
            .map(|seq| seq.prompt_position_source_toks().to_vec())
            .collect();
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

        let position_ids = if is_prompt {
            position_ids
        } else {
            position_ids
                .into_iter()
                .zip(&deltas)
                .map(|(pos, &delta)| {
                    usize::try_from(pos as i64 + delta).map_err(anyhow::Error::from)
                })
                .collect::<anyhow::Result<Vec<_>>>()?
        };

        let clip_hashes = if active_clip_hashes.iter().all(Option::is_some) {
            active_clip_hashes.into_iter().flatten().collect()
        } else {
            Vec::new()
        };
        let args = Glm4vSpecificArgs {
            prompt_ids,
            clip_grids,
            clip_hashes,
            vision_rows,
        };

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
