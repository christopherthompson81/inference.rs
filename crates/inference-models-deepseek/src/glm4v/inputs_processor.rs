//! Inputs processor shared by GLM-4.1V, GLM-4.6V-Flash, GLM-4.5V, GLM-4.6V, and GLM-OCR:
//! `smart_resize` (factor-rounded bicubic resize), OpenAI CLIP normalization, spatial-merge
//! patchification, image/video expansion, and 3D M-RoPE decode delta folding.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::{any::Any, sync::Arc};

use image::{DynamicImage, RgbImage};
use inference_tensor::{Device, Result};
use inference_vision::pil_resize_rgb_bicubic;
use tokenizers::Tokenizer;

use crate::device_map::DeviceMapper;
use crate::glm_vision_common::{
    GlmPreprocessed, GlmPreprocessedClip, active_glm_clips, expand_glm_vision_prompt,
    interleave_prompt_clips, pack_temporal_video_clips,
};
pub use crate::glm_vision_common::{IMAGE_TOKEN, VIDEO_TOKEN};
pub use crate::media_inputs::vision_common::{OPENAI_CLIP_MEAN, OPENAI_CLIP_STD};
use crate::media_inputs::{
    preprocessor_config::PreProcessorConfig,
    processor::{InputProcessorOutput, InputsHost, MediaSequence, MultimodalInputsProcessor},
    video::VideoFrameSampling,
    vision_common::{
        cached_or_preprocess, finalize_vision_inputs, normalize_rgb_chw,
        patchify_spatial_merge_tensor, prepare_media_sequences, validate_media_dimensions,
    },
};
use crate::model::recurrent_batch_kind_for_input;
use crate::paged_attention::{PagedAttentionMeta, block_hash::MultimodalKind};

use super::Glm4vSpecificArgs;
use super::rope_index::position_delta;

pub const DEFAULT_MIN_PIXELS: usize = 112 * 112;
pub const DEFAULT_MAX_IMAGE_PIXELS: usize = 9_633_792;
pub const DEFAULT_MAX_VIDEO_PIXELS: usize = 47_040_000;
/// GLM-4.6V-Flash's.
pub const FLASH_MAX_VIDEO_PIXELS: usize = 100_352_000;
/// GLM-4.1V's and GLM-4.5V's.
pub const SAMPLING: VideoFrameSampling = VideoFrameSampling::Periods {
    fps: 2.0,
    max_seconds: 300.0,
};
/// GLM-4.6V's, both sizes.
pub const SAMPLING_46: VideoFrameSampling = VideoFrameSampling::ByLength {
    rates: &[(30.0, 6.0), (300.0, 2.0), (2400.0, 1.0)],
    max_frames: 640,
};
const VIDEO_CLIP_HASH_TAG: u64 = 0x474c_4d34_565f_434c;
const MAX_ASPECT_RATIO: f64 = 200.0;
const LABEL: &str = "GLM-4V";

#[derive(Debug, Clone)]
pub struct Glm4vProcessorMeta {
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    pub image_token_id: u32,
    pub default_seconds_timestamps: bool,
    pub max_video_pixels: usize,
}

/// Whether a video's frames are followed by `12.0 seconds`, as GLM-4.6V writes them, or by `12`.
pub fn uses_seconds_timestamps(pre_cfg: &PreProcessorConfig, default: bool) -> bool {
    let video = pre_cfg.video.as_deref();
    let class = video.and_then(|video| video.processor_class.as_deref());
    match class.or(pre_cfg.processor_class.as_deref()) {
        Some("Glm46VProcessor") => true,
        Some("Glm4vProcessor") => false,
        _ => default,
    }
}

/// How a video's frames are sampled, by the same rule.
pub fn video_sampling(pre_cfg: &PreProcessorConfig, default_seconds: bool) -> VideoFrameSampling {
    match uses_seconds_timestamps(pre_cfg, default_seconds) {
        true => SAMPLING_46,
        false => SAMPLING,
    }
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

pub(crate) fn resize_frame(img: &DynamicImage, target_h: usize, target_w: usize) -> RgbImage {
    let rgb = img.to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    if (h, w) == (target_h, target_w) {
        rgb
    } else {
        pil_resize_rgb_bicubic(&rgb, target_w, target_h)
    }
}

impl Glm4vInputsProcessor {
    pub fn new(meta: Glm4vProcessorMeta) -> Self {
        Self { meta }
    }

    fn uses_seconds_timestamps(&self, pre_cfg: &PreProcessorConfig) -> bool {
        uses_seconds_timestamps(pre_cfg, self.meta.default_seconds_timestamps)
    }

    /// The `(height, width)` a video's frames are resized to.
    pub(crate) fn video_size(
        &self,
        pre_cfg: &PreProcessorConfig,
        frames: usize,
        (height, width): (usize, usize),
    ) -> Result<(usize, usize)> {
        let temporal = pre_cfg
            .temporal_patch_size
            .unwrap_or(self.meta.temporal_patch_size);
        let factor = pre_cfg.patch_size.unwrap_or(self.meta.patch_size)
            * pre_cfg.merge_size.unwrap_or(self.meta.spatial_merge_size);
        let video = pre_cfg.video.as_deref().unwrap_or(pre_cfg);
        let limit = |edge, flat, default| pixel_bound(video, edge, flat, default);
        smart_resize(
            frames.next_multiple_of(temporal),
            height,
            width,
            temporal,
            factor,
            limit("shortest_edge", video.min_pixels, DEFAULT_MIN_PIXELS),
            limit("longest_edge", video.max_pixels, self.meta.max_video_pixels),
        )
    }

    fn preprocess_sequence(
        &self,
        seq: &mut dyn MediaSequence,
        pre_cfg: &PreProcessorConfig,
        device: &Device,
    ) -> anyhow::Result<GlmPreprocessed> {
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
            validate_media_dimensions(&raw_images, true)?;
            for (idx, img) in raw_images.iter().enumerate() {
                let (w, h) = (img.width() as usize, img.height() as usize);
                let (target_h, target_w) =
                    smart_resize(temporal, h, w, temporal, factor, min_img_px, max_img_px)?;
                let frame = resize_frame(img, target_h, target_w);
                let chw = normalize_rgb_chw(&frame, mean, std);
                let group: Vec<&[f32]> = vec![chw.as_slice(); temporal];
                let (patches, gh, gw) = patchify_spatial_merge_tensor(
                    &group, target_h, target_w, patch_size, merge, device,
                )?;
                let merged_tokens = (gh / merge) * (gw / merge);
                img_clips.push(GlmPreprocessedClip {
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
        let mut vid_clips = Vec::new();
        let video_hashes = seq.video_hashes().map(<[u64]>::to_vec).unwrap_or_default();
        let mut video_hash_cursor = 0usize;
        if let Some(raw_videos) = seq.take_videos() {
            for video in &raw_videos {
                if video.frames.is_empty() {
                    continue;
                }
                validate_media_dimensions(&video.frames[..1], true)?;
                let raw_len = video.frames.len();
                let vid_frame_hashes = video_hashes
                    .get(video_hash_cursor..video_hash_cursor + raw_len)
                    .map(<[u64]>::to_vec);
                video_hash_cursor = video_hash_cursor.saturating_add(raw_len);
                let (w, h) = (
                    video.frames[0].width() as usize,
                    video.frames[0].height() as usize,
                );
                let (target_h, target_w) = self.video_size(pre_cfg, raw_len, (h, w))?;
                let frames_chw: Vec<Vec<f32>> = video
                    .frames
                    .iter()
                    .map(|f| normalize_rgb_chw(&resize_frame(f, target_h, target_w), v_mean, v_std))
                    .collect();
                let timestamps = video.timestamps_secs();
                vid_clips.push(pack_temporal_video_clips(
                    frames_chw,
                    vid_frame_hashes,
                    &timestamps,
                    target_h,
                    target_w,
                    patch_size,
                    merge,
                    temporal,
                    VIDEO_CLIP_HASH_TAG,
                    device,
                )?);
            }
        }

        interleave_prompt_clips(seq.get_initial_prompt(), img_clips, vid_clips)
    }

    fn expand_prompt(
        &self,
        tokenizer: &Tokenizer,
        seq: &mut dyn MediaSequence,
        processed: &GlmPreprocessed,
        seconds_timestamps: bool,
        paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> anyhow::Result<()> {
        expand_glm_vision_prompt(
            tokenizer,
            seq,
            processed,
            self.meta.image_token_id,
            LABEL,
            |ts| {
                if seconds_timestamps {
                    format!("{ts:.1} seconds")
                } else {
                    format!("{}", ts as i64)
                }
            },
            paged_attn_metadata,
        )
    }
}

impl MultimodalInputsProcessor for Glm4vInputsProcessor {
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
                let seconds_timestamps = self.uses_seconds_timestamps(config);
                let processed =
                    cached_or_preprocess(seq, |s| self.preprocess_sequence(s, config, device))?;
                self.expand_prompt(tok, seq, &processed, seconds_timestamps, paged)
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
                .and_then(|cached| cached.downcast::<GlmPreprocessed>().ok());
            let Some(processed) = (match cached {
                Some(processed) => Some(processed),
                None if seq.has_images() || seq.has_videos() => {
                    Some(cached_or_preprocess(&mut **seq, |s| {
                        self.preprocess_sequence(s, config, device)
                    })?)
                }
                None => None,
            }) else {
                clip_grids.push(Vec::new());
                continue;
            };
            self.expand_prompt(
                &tokenizer,
                &mut **seq,
                &processed,
                seconds_timestamps,
                paged_attn_metadata.as_mut(),
            )?;
            // Include only clips whose placeholders are present in the prompt prefix so far.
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
                let active_clips = active_glm_clips(&**seq, &processed);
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
        let decode_deltas = (!is_prompt).then_some(deltas.as_slice());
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
            decode_deltas,
        )
    }
}
