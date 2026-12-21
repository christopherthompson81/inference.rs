//! Shared prompt-expansion, clipping, and batch-finalization helpers for MoonViT input processors
//! (`glm5v`, `kimi_vl`, and `kimi_k3_vl`).

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::{any::Any, ops::Range, sync::Arc};

use inference_tensor::{Device, Result, Tensor};
use tokenizers::Tokenizer;

use crate::device_map::DeviceMapper;
use crate::gdn::RecurrentBatchKind;
use crate::media_inputs::{
    media::build_mm_features_from_ranges,
    preprocessor_config::PreProcessorConfig,
    processor::{InputProcessorOutput, InputsHost, InputsProcessorValidationError, MediaSequence},
    vision_common::{
        active_mm_item_range_checked, cached_or_preprocess, finalize_vision_inputs,
        format_hms_timestamp, split_placeholder_runs,
    },
};
use crate::paged_attention::{PagedAttentionMeta, block_hash::MultimodalKind};

#[derive(Clone, Copy)]
pub(crate) enum MoonVitMediaKind {
    Image,
    VideoChunk,
}

pub(crate) struct MoonVitClip {
    pub patches: Tensor,
    pub grid_thw: (usize, usize, usize),
    pub merged_tokens: usize,
    pub kind: MoonVitMediaKind,
    pub timestamp_secs: Option<f64>,
    pub orig_size: (u32, u32),
    pub hash: Option<u64>,
}

pub(crate) struct MoonVitPreprocessed {
    pub clips: Vec<MoonVitClip>,
}

pub(crate) struct MoonVitPromptSpec<'a> {
    pub label: &'a str,
    pub image_token: &'a str,
    pub image_placeholder_token_id: u32,
    pub video_placeholder: &'a str,
    pub fallback_video_placeholder: Option<&'a str>,
    pub video_wrap_open: &'a str,
    pub video_wrap_close: &'a str,
    pub enforce_images_before_videos: bool,
    pub labeled_image_placeholder: Option<&'a str>,
}

pub(crate) fn expand_moonvit_prompt(
    tokenizer: &Tokenizer,
    seq: &mut dyn MediaSequence,
    processed: &MoonVitPreprocessed,
    spec: &MoonVitPromptSpec<'_>,
    paged_attn_metadata: Option<&mut PagedAttentionMeta>,
) -> anyhow::Result<()> {
    if seq.multimodal().has_changed_prompt {
        return Ok(());
    }
    let prompt = seq.get_initial_prompt();
    let image_clips: Vec<&MoonVitClip> = processed
        .clips
        .iter()
        .filter(|c| matches!(c.kind, MoonVitMediaKind::Image))
        .collect();
    let video_clips: Vec<&MoonVitClip> = processed
        .clips
        .iter()
        .filter(|c| matches!(c.kind, MoonVitMediaKind::VideoChunk))
        .collect();

    let video_placeholder = match spec.fallback_video_placeholder {
        Some(fallback) if !prompt.contains(spec.video_placeholder) && prompt.contains(fallback) => {
            fallback
        }
        _ => spec.video_placeholder,
    };

    if spec.enforce_images_before_videos
        && !image_clips.is_empty()
        && !video_clips.is_empty()
        && let (Some(img_pos), Some(vid_pos)) = (
            prompt.find(spec.image_token),
            prompt.find(video_placeholder),
        )
        && vid_pos < img_pos
    {
        return Err(InputsProcessorValidationError(format!(
            "{} prompts with both images and videos must place images before videos",
            spec.label
        ))
        .into());
    }

    let mut expanded = if let Some(labeled) = spec
        .labeled_image_placeholder
        .filter(|p| prompt.contains(p))
    {
        let count = prompt.matches(labeled).count();
        if count != image_clips.len() {
            return Err(InputsProcessorValidationError(format!(
                "The number of `{labeled}` tokens ({count}) must match the number of images ({})",
                image_clips.len()
            ))
            .into());
        }
        let mut parts = prompt.split(labeled);
        let mut out = parts.next().unwrap_or_default().to_string();
        for (clip, part) in image_clips.iter().zip(parts) {
            let (w, h) = clip.orig_size;
            out.push_str(&format!(
                "<|media_begin|>image {w}x{h}<|media_content|>{}<|media_end|>",
                spec.image_token.repeat(clip.merged_tokens)
            ));
            out.push_str(part);
        }
        out
    } else {
        let image_placeholders = prompt.matches(spec.image_token).count();
        if image_placeholders != image_clips.len() {
            return Err(InputsProcessorValidationError(format!(
                "The number of `{}` tokens ({image_placeholders}) must match the number of images ({})",
                spec.image_token,
                image_clips.len()
            ))
            .into());
        }
        if image_clips.is_empty() {
            prompt.to_string()
        } else {
            let mut parts = prompt.split(spec.image_token);
            let mut out = parts.next().unwrap_or_default().to_string();
            for (clip, part) in image_clips.iter().zip(parts) {
                out.push_str(&spec.image_token.repeat(clip.merged_tokens));
                out.push_str(part);
            }
            out
        }
    };

    if !video_clips.is_empty() {
        let video_placeholders = expanded.matches(video_placeholder).count();
        if video_placeholders == 0 {
            return Err(InputsProcessorValidationError(format!(
                "Video inputs require `{video_placeholder}` placeholder in the prompt"
            ))
            .into());
        }
        let chunks_per_video = video_clips.len().div_ceil(video_placeholders);
        let mut parts = expanded.split(video_placeholder);
        let mut out = parts.next().unwrap_or_default().to_string();
        let mut clip_iter = video_clips.iter();
        for part in parts {
            for _ in 0..chunks_per_video {
                if let Some(clip) = clip_iter.next() {
                    let ts = format_hms_timestamp(clip.timestamp_secs.unwrap_or(0.0));
                    out.push_str(&format!(
                        "{ts}{}{}{}",
                        spec.video_wrap_open,
                        spec.image_token.repeat(clip.merged_tokens),
                        spec.video_wrap_close
                    ));
                }
            }
            out.push_str(part);
        }
        expanded = out;
    }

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
        let ranges =
            split_placeholder_runs(&ids, spec.image_placeholder_token_id, &counts, spec.label)?;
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

type SelectedMoonVitClips = (Tensor, Vec<(usize, usize, usize)>, Vec<u64>);

pub(crate) fn select_moonvit_clips(
    processed: &MoonVitPreprocessed,
    range: Range<usize>,
    label: &str,
) -> Result<Option<SelectedMoonVitClips>> {
    if range.start > range.end || range.end > processed.clips.len() {
        inference_tensor::bail!(
            "{label} media range {range:?} exceeds {} preprocessed clips",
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
        grids,
        if clip_hashes.len() == slice.len() {
            clip_hashes
        } else {
            Vec::new()
        },
    )))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn process_moonvit_inputs<A: 'static>(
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
    label: &str,
    include_videos: bool,
    preprocess: impl Fn(
        &mut dyn MediaSequence,
        &PreProcessorConfig,
        &Device,
    ) -> Result<MoonVitPreprocessed>,
    spec: &MoonVitPromptSpec<'_>,
    build_args: impl FnOnce(Vec<(usize, usize, usize)>, Vec<u64>) -> A,
) -> anyhow::Result<InputProcessorOutput> {
    if no_kv_cache {
        anyhow::bail!("Vision model must have kv cache.");
    }
    let Some(tokenizer) = tokenizer else {
        anyhow::bail!("{label} image processor requires a tokenizer");
    };
    let config = other_config.expect("Need a PreProcessorConfig config.");
    let config: &PreProcessorConfig = config.downcast_ref().expect("Downcast failed.");

    let mut pixel_chunks = Vec::new();
    let mut grids = Vec::new();
    let mut clip_hashes = Vec::new();
    if is_prompt {
        for seq in input_seqs
            .iter_mut()
            .filter(|seq| seq.has_images() || (include_videos && seq.has_videos()))
        {
            let processed =
                cached_or_preprocess(&mut **seq, |s| Ok(preprocess(s, config, device)?))?;
            expand_moonvit_prompt(
                &tokenizer,
                &mut **seq,
                &processed,
                spec,
                paged_attn_metadata.as_mut(),
            )?;
            let range = active_mm_item_range_checked(
                &**seq,
                MultimodalKind::Image,
                processed.clips.len(),
                label,
            )?;
            if let Some((pv, sel_grids, sel_hashes)) =
                select_moonvit_clips(&processed, range, label)?
            {
                pixel_chunks.push(pv);
                grids.extend(sel_grids);
                clip_hashes.extend(sel_hashes);
            }
        }
    }
    if clip_hashes.len() != grids.len() {
        clip_hashes.clear();
    }
    let args = build_args(grids, clip_hashes);
    let kind = if is_prompt {
        RecurrentBatchKind::Prefill
    } else {
        RecurrentBatchKind::Decode
    };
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
        kind,
        None,
    )
}
