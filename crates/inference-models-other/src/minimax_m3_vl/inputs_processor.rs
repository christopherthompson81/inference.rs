//! Inputs processor for MiniMax-M3 multimodal (bicubic/Catmull-Rom smart_resize, OpenAI CLIP
//! normalization, block-major spatial-merge patchification, and image/video prompt expansion).

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::{
    any::Any,
    hash::{DefaultHasher, Hash, Hasher},
    ops::Range,
    sync::Arc,
};

use image::DynamicImage;
use image::imageops::FilterType;
use inference_nn::{
    device_map::DeviceMapper,
    media_inputs::{
        media::{MultimodalPromptLayout, find_image_placeholder_ranges},
        preprocessor_config::PreProcessorConfig,
        processor::{
            InnerInputProcessorOutput, InputMetadata, InputProcessorOutput, InputsHost,
            InputsProcessorValidationError, MediaSequence, ModelInputs, MultimodalInputsProcessor,
            TextInputs,
        },
    },
    model::recurrent_batch_kind_for_input,
    paged_attention::{
        PagedAttentionMeta,
        block_hash::{MultimodalAttentionPolicy, MultimodalKind},
    },
};
use inference_tensor::{Device, Result, Tensor};
use tokenizers::Tokenizer;

use super::config::Config;
use super::{MinimaxM3ClipSpec, MinimaxM3VlSpecificArgs};

pub const IMAGE_TOKEN: &str = "]<]image[>[";
pub const VIDEO_TOKEN: &str = "]<]video[>[";
pub const VISION_START_TOKEN: &str = "]<]start of image[>[";
pub const VISION_END_TOKEN: &str = "]<]end of image[>[";
pub const OPENAI_CLIP_MEAN: [f64; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
pub const OPENAI_CLIP_STD: [f64; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_11];
pub const DEFAULT_MIN_PIXELS: usize = 4 * 28 * 28;
pub const DEFAULT_IMAGE_MAX_PIXELS: usize = 451_584;
pub const DEFAULT_VIDEO_MAX_PIXELS: usize = 768 * 28 * 28;
const MAX_ASPECT_RATIO: f64 = 200.0;
const VIDEO_CLIP_HASH_TAG: u64 = 0x4d33_5649_4445_4f5f;

fn video_clip_hash(frame_hashes: &[u64]) -> u64 {
    let mut hasher = DefaultHasher::new();
    VIDEO_CLIP_HASH_TAG.hash(&mut hasher);
    frame_hashes.hash(&mut hasher);
    hasher.finish()
}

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
    let mut h_bar = ((h / f).round() as usize).max(1) * factor;
    let mut w_bar = ((w / f).round() as usize).max(1) * factor;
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

fn normalize_frame_chw(img: &DynamicImage, mean: [f64; 3], std: [f64; 3]) -> Vec<f32> {
    let rgb = img.to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let hw = h * w;
    let mut out = vec![0f32; 3 * hw];
    for y in 0..h {
        for x in 0..w {
            let px = rgb.get_pixel(x as u32, y as u32).0;
            let idx = y * w + x;
            for c in 0..3 {
                let v = f64::from(px[c]) / 255.0;
                out[c * hw + idx] = ((v - mean[c]) / std[c]) as f32;
            }
        }
    }
    out
}

/// Packs `t_size` normalized CHW frames into `[gh * gw, 3 * t_size * p * p]` in
/// `(gh/m, gw/m, m, m, c, t, p, p)` spatial-merge block order.
fn patchify_group(
    frames_chw: &[&[f32]],
    h: usize,
    w: usize,
    patch_size: usize,
    merge: usize,
) -> Vec<f32> {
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
    out
}

fn pixel_bounds(pre_cfg: &PreProcessorConfig, factor: usize, default_max: usize) -> (usize, usize) {
    let area = factor * factor;
    let min_px = pre_cfg
        .min_pixels
        .or_else(|| pre_cfg.min_image_tokens.map(|n| n * area))
        .unwrap_or(DEFAULT_MIN_PIXELS);
    let max_px = pre_cfg
        .max_pixels
        .or_else(|| pre_cfg.max_image_tokens.map(|n| n * area))
        .unwrap_or(default_max);
    (min_px, max_px.max(min_px))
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
        let (min_img_px, max_img_px) = pixel_bounds(pre_cfg, factor, DEFAULT_IMAGE_MAX_PIXELS);

        let mut img_clips = Vec::new();
        let image_hashes = seq.image_hashes().map(<[u64]>::to_vec).unwrap_or_default();
        if let Some(raw_images) = seq.take_images() {
            for (idx, img) in raw_images.iter().enumerate() {
                let (w, h) = (img.width() as usize, img.height() as usize);
                let (th, tw) = smart_resize(h, w, factor, min_img_px, max_img_px)?;
                let resized = if (th, tw) != (h, w) {
                    img.resize_exact(tw as u32, th as u32, FilterType::CatmullRom)
                } else {
                    img.clone()
                };
                let chw = normalize_frame_chw(&resized, mean, std);
                let group: Vec<&[f32]> = vec![chw.as_slice(); temporal];
                let gh = th / patch_size;
                let gw = tw / patch_size;
                let patch_dim = 3 * temporal * patch_size * patch_size;
                let data = patchify_group(&group, th, tw, patch_size, merge);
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
        let (min_vid_px, max_vid_px) = pixel_bounds(vid_cfg, factor, DEFAULT_VIDEO_MAX_PIXELS);
        let mut vid_clips = Vec::new();
        let video_hashes = seq.video_hashes().map(<[u64]>::to_vec).unwrap_or_default();
        let mut video_hash_cursor = 0usize;
        if let Some(raw_videos) = seq.take_videos() {
            for video in &raw_videos {
                if video.frames.is_empty() {
                    continue;
                }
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
                        let resized = if (th, tw) != (f.height() as usize, f.width() as usize) {
                            f.resize_exact(tw as u32, th as u32, FilterType::CatmullRom)
                        } else {
                            f.clone()
                        };
                        normalize_frame_chw(&resized, v_mean, v_std)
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
                    all_data.extend(patchify_group(&refs, th, tw, patch_size, merge));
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
                let hash = vid_frame_hashes.as_deref().map(video_clip_hash);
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

        let ids = tokenizer
            .encode_fast(expanded.clone(), false)
            .map_err(|err| anyhow::anyhow!(err.to_string()))?
            .get_ids()
            .to_vec();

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
    fn prepare_for_paged_prompt_planning(
        &self,
        tokenizer: Option<Arc<Tokenizer>>,
        input_seqs: &mut [&mut dyn MediaSequence],
        device: &Device,
        other_config: Option<Arc<dyn Any>>,
        mut paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> anyhow::Result<()> {
        let Some(tokenizer) = tokenizer else {
            anyhow::bail!("MiniMax-M3 image processor requires a tokenizer");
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
            anyhow::bail!("MiniMax-M3 image processor requires a tokenizer");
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
                    args.clips.extend(selected);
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
