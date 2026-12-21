//! Preprocessing and prompt-expansion helpers shared by GLM-4V and GLM-5.3-Flash multimodal.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::ops::Range;

use inference_tensor::{Device, Result, Tensor};
use tokenizers::Tokenizer;

use crate::media_inputs::{
    media::MultimodalPromptLayout,
    processor::{InputsProcessorValidationError, MediaSequence},
    vision_common::{
        active_mm_item_range, patchify_spatial_merge_tensor, split_placeholder_runs,
        video_clip_hash,
    },
};
use crate::paged_attention::{
    PagedAttentionMeta,
    block_hash::{MultimodalAttentionPolicy, MultimodalKind},
};

pub const IMAGE_TOKEN: &str = "<|image|>";
pub const VIDEO_TOKEN: &str = "<|video|>";

pub(crate) struct GlmPreprocessedClip {
    pub patches: Tensor,
    pub grid_thw: (usize, usize, usize),
    pub merged_tokens: usize,
    pub timestamp_secs: Option<f64>,
    pub hash: Option<u64>,
    pub kind: MultimodalKind,
    pub kind_index: usize,
}

pub(crate) enum PromptMediaEntry {
    Image(usize),
    Video(Range<usize>),
}

pub(crate) struct GlmPreprocessed {
    pub clips: Vec<GlmPreprocessedClip>,
    pub entries: Vec<PromptMediaEntry>,
    pub image_clip_count: usize,
    pub video_clip_count: usize,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_temporal_video_clips(
    mut frames_chw: Vec<Vec<f32>>,
    mut vid_frame_hashes: Option<Vec<u64>>,
    timestamps: &[f64],
    target_h: usize,
    target_w: usize,
    patch_size: usize,
    merge: usize,
    temporal: usize,
    hash_tag: u64,
    device: &Device,
) -> Result<Vec<GlmPreprocessedClip>> {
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
    let mut clips = Vec::with_capacity(frames_chw.len() / temporal);
    for (c_idx, chunk) in frames_chw.chunks(temporal).enumerate() {
        let refs: Vec<&[f32]> = chunk.iter().map(Vec::as_slice).collect();
        let (patches, gh, gw) =
            patchify_spatial_merge_tensor(&refs, target_h, target_w, patch_size, merge, device)?;
        let merged_tokens = (gh / merge) * (gw / merge);
        let ts = timestamps
            .get(c_idx * temporal)
            .copied()
            .unwrap_or(c_idx as f64);
        let hash = vid_frame_hashes
            .as_deref()
            .and_then(|hashes| hashes.get(c_idx * temporal..(c_idx + 1) * temporal))
            .map(|hashes| video_clip_hash(hash_tag, hashes));
        clips.push(GlmPreprocessedClip {
            patches,
            grid_thw: (1, gh, gw),
            merged_tokens,
            timestamp_secs: Some(ts),
            hash,
            kind: MultimodalKind::Video,
            kind_index: 0,
        });
    }
    Ok(clips)
}

pub(crate) fn interleave_prompt_clips(
    prompt: &str,
    img_clips: Vec<GlmPreprocessedClip>,
    vid_clips: Vec<Vec<GlmPreprocessedClip>>,
) -> anyhow::Result<GlmPreprocessed> {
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

    Ok(GlmPreprocessed {
        clips,
        entries,
        image_clip_count,
        video_clip_count,
    })
}

pub(crate) fn expand_glm_vision_prompt(
    tokenizer: &Tokenizer,
    seq: &mut dyn MediaSequence,
    processed: &GlmPreprocessed,
    image_token_id: u32,
    label: &str,
    format_video_ts: impl Fn(f64) -> String,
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
                    .ok_or_else(|| anyhow::anyhow!("{label} prompt is missing `{IMAGE_TOKEN}`"))?;
                expanded.push_str(&prompt[cursor..pos]);
                expanded.push_str(&IMAGE_TOKEN.repeat(processed.clips[*idx].merged_tokens));
                cursor = pos + IMAGE_TOKEN.len();
            }
            PromptMediaEntry::Video(range) => {
                let pos = prompt[cursor..]
                    .find(VIDEO_TOKEN)
                    .map(|o| cursor + o)
                    .ok_or_else(|| anyhow::anyhow!("{label} prompt is missing `{VIDEO_TOKEN}`"))?;
                expanded.push_str(&prompt[cursor..pos]);
                for clip in &processed.clips[range.clone()] {
                    let ts_str = format_video_ts(clip.timestamp_secs.unwrap_or(0.0));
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
        let counts: Vec<usize> = processed.clips.iter().map(|c| c.merged_tokens).collect();
        let ranges = split_placeholder_runs(&ids, image_token_id, &counts, label)?;
        let mut layout = MultimodalPromptLayout::default();
        for (clip, range) in processed.clips.iter().zip(ranges) {
            let hash = clip.hash.unwrap_or(clip.kind_index as u64);
            layout.extend_ranges(
                &[range],
                &[hash],
                clip.kind,
                MultimodalAttentionPolicy::Causal,
            );
        }
        seq.set_mm_features(layout.into_features());
    }

    seq.set_initial_prompt(expanded);
    seq.set_toks_and_reallocate(ids, paged_attn_metadata);
    seq.multimodal_mut().has_changed_prompt = true;
    Ok(())
}

pub(crate) fn active_glm_clips<'a>(
    seq: &dyn MediaSequence,
    processed: &'a GlmPreprocessed,
) -> Vec<&'a GlmPreprocessedClip> {
    let image_range = active_mm_item_range(seq, MultimodalKind::Image, processed.image_clip_count);
    let video_range = active_mm_item_range(seq, MultimodalKind::Video, processed.video_clip_count);
    processed
        .clips
        .iter()
        .filter(|clip| match clip.kind {
            MultimodalKind::Image => image_range.contains(&clip.kind_index),
            MultimodalKind::Video => video_range.contains(&clip.kind_index),
            _ => false,
        })
        .collect()
}
