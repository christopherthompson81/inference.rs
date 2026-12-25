//! Inputs processor for GLM-5.3-Flash multimodal (ceil-aligned zero-padded resize, OpenAI CLIP
//! normalization, spatial-merge block patchification, and interleaved image/video expansion).

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::{any::Any, sync::Arc};

use image::{DynamicImage, Rgb, RgbImage};
use inference_tensor::{Device, Result, Tensor};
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
        patchify_spatial_merge_tensor, prepare_media_sequences,
    },
};
use crate::model::recurrent_batch_kind_for_input;
use crate::paged_attention::{PagedAttentionMeta, block_hash::MultimodalKind};

use super::Glm5NextVlSpecificArgs;
use super::config::Config;

pub const DEFAULT_MIN_IMAGE_TOKENS: usize = 16;
pub const DEFAULT_MAX_IMAGE_TOKENS: usize = 14_745;
pub const DEFAULT_MAX_VIDEO_TOKENS: usize = 240_000;
pub const SAMPLING: VideoFrameSampling = VideoFrameSampling::ByLength {
    rates: &[(f64::INFINITY, 2.0)],
    max_frames: 2048,
};
const VIDEO_CLIP_HASH_TAG: u64 = 0x5649_4445_4f5f_434c;
const LABEL: &str = "GLM-5.3-Flash";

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

/// The canvas a video's frames are resized into, by the video's own limits.
pub(crate) fn video_size(
    video: &PreProcessorConfig,
    frames: usize,
    (height, width): (usize, usize),
    (temporal, factor): (usize, usize),
) -> Result<(usize, usize)> {
    smart_resize(
        frames,
        height,
        width,
        temporal,
        factor,
        video.min_image_tokens.unwrap_or(DEFAULT_MIN_IMAGE_TOKENS),
        video.max_image_tokens.unwrap_or(DEFAULT_MAX_VIDEO_TOKENS),
    )
}

pub(crate) fn resize_and_pad_frame(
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
        pil_resize_rgb_bicubic(&rgb, content_w, content_h)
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

impl Glm5NextVlInputsProcessor {
    pub fn new(config: Config) -> Self {
        Self { config }
    }

    fn preprocess_sequence(
        &self,
        seq: &mut dyn MediaSequence,
        pre_cfg: &PreProcessorConfig,
        device: &Device,
    ) -> anyhow::Result<GlmPreprocessed> {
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
                let chw = normalize_rgb_chw(&canvas, mean, std);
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
        let min_vid_toks = vid_cfg.min_image_tokens.unwrap_or(DEFAULT_MIN_IMAGE_TOKENS);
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
                let paired_frames = num_frames.next_multiple_of(temporal);
                let (target_h, target_w) =
                    video_size(vid_cfg, paired_frames, (h, w), (temporal, factor))?;
                let frames_chw: Vec<Vec<f32>> = video
                    .frames
                    .iter()
                    .map(|f| {
                        let canvas = resize_and_pad_frame(
                            f,
                            paired_frames,
                            target_h,
                            target_w,
                            temporal,
                            factor,
                            min_vid_toks,
                        );
                        normalize_rgb_chw(&canvas, v_mean, v_std)
                    })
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

    fn select_clips(
        clips: &[&GlmPreprocessedClip],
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
                expand_glm_vision_prompt(
                    tok,
                    seq,
                    &processed,
                    self.config.image_token_id,
                    LABEL,
                    |ts| format!("{ts:.1} seconds"),
                    paged,
                )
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
        let mut args = Glm5NextVlSpecificArgs::default();
        if is_prompt {
            for seq in input_seqs
                .iter_mut()
                .filter(|seq| seq.has_images() || seq.has_videos())
            {
                let processed = cached_or_preprocess(&mut **seq, |s| {
                    self.preprocess_sequence(s, config, device)
                })?;
                expand_glm_vision_prompt(
                    &tokenizer,
                    &mut **seq,
                    &processed,
                    self.config.image_token_id,
                    LABEL,
                    |ts| format!("{ts:.1} seconds"),
                    paged_attn_metadata.as_mut(),
                )?;
                let active_clips = active_glm_clips(&**seq, &processed);
                if let Some((pv, selected)) = Self::select_clips(&active_clips)? {
                    pixel_chunks.push(pv);
                    args.grids.extend(selected.grids);
                    args.clip_hashes.extend(selected.clip_hashes);
                }
            }
        }

        if args.clip_hashes.len() != args.grids.len() {
            args.clip_hashes.clear();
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
