//! Preprocessing and input-assembly helpers shared across vision input processors.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::{
    any::Any,
    hash::{DefaultHasher, Hash, Hasher},
    ops::Range,
    sync::Arc,
};

use image::{DynamicImage, GenericImageView, RgbImage};
use inference_tensor::{Device, Result, Tensor};
use tokenizers::Tokenizer;

use crate::device_map::DeviceMapper;
use crate::gdn::RecurrentBatchKind;
use crate::media_inputs::processor::InputsProcessorValidationError;
use crate::media_inputs::{
    media::find_image_placeholder_ranges,
    preprocessor_config::PreProcessorConfig,
    processor::{
        InnerInputProcessorOutput, InputMetadata, InputProcessorOutput, InputsHost, MediaSequence,
        ModelInputs, TextInputs,
    },
};
use crate::paged_attention::{PagedAttentionMeta, block_hash::MultimodalKind};

pub const OPENAI_CLIP_MEAN: [f64; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
pub const OPENAI_CLIP_STD: [f64; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_11];

pub fn video_clip_hash(tag: u64, frame_hashes: &[u64]) -> u64 {
    let mut hasher = DefaultHasher::new();
    tag.hash(&mut hasher);
    frame_hashes.hash(&mut hasher);
    hasher.finish()
}

pub fn format_hms_timestamp(secs: f64) -> String {
    let total_ms = (secs.max(0.0) * 1000.0) as u64;
    let ms = total_ms % 1000;
    let total_s = total_ms / 1000;
    let s = total_s % 60;
    let m = (total_s / 60) % 60;
    let h = total_s / 3600;
    format!("{h:02}:{m:02}:{s:02}.{ms:03}")
}

const MAX_MEDIA_ASPECT_RATIO: f64 = 200.0;

/// Refuses images without pixels and, where they are `resized`, those longer than the resize allows.
pub fn validate_media_dimensions(images: &[DynamicImage], resized: bool) -> anyhow::Result<()> {
    for image in images {
        let (width, height) = image.dimensions();
        if width == 0 || height == 0 {
            return Err(InputsProcessorValidationError(
                "media dimensions must be nonzero".to_string(),
            )
            .into());
        }
        let aspect_ratio = f64::from(height.max(width)) / f64::from(height.min(width));
        if resized && aspect_ratio > MAX_MEDIA_ASPECT_RATIO {
            return Err(InputsProcessorValidationError(format!(
                "media absolute aspect ratio must be smaller than {MAX_MEDIA_ASPECT_RATIO}, got {aspect_ratio:.2} \
                 ({width}x{height} pixels)"
            ))
            .into());
        }
    }
    Ok(())
}

pub fn normalize_rgb_chw(frame: &RgbImage, mean: [f64; 3], std: [f64; 3]) -> Vec<f32> {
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

/// Packs `t_size` normalized CHW frames of size `(h, w)` into
/// `(gh/m, gw/m, m, m, c, t, p, p)` spatial-merge block order.
pub fn patchify_spatial_merge_group(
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

/// Same layout as [`patchify_spatial_merge_group`], materialized as `[gh * gw, 3 * t_size * p * p]`.
pub fn patchify_spatial_merge_tensor(
    frames_chw: &[&[f32]],
    h: usize,
    w: usize,
    patch_size: usize,
    merge: usize,
    device: &Device,
) -> Result<(Tensor, usize, usize)> {
    let gh = h / patch_size;
    let gw = w / patch_size;
    let patch_dim = 3 * frames_chw.len() * patch_size * patch_size;
    let data = patchify_spatial_merge_group(frames_chw, h, w, patch_size, merge);
    Ok((
        Tensor::from_vec(data, (gh * gw, patch_dim), device)?,
        gh,
        gw,
    ))
}

pub fn cached_or_preprocess<T: Send + Sync + 'static>(
    seq: &mut dyn MediaSequence,
    build: impl FnOnce(&mut dyn MediaSequence) -> anyhow::Result<T>,
) -> anyhow::Result<Arc<T>> {
    if let Some(cached) = seq
        .multimodal()
        .cached_media
        .clone()
        .and_then(|cached| cached.downcast::<T>().ok())
    {
        return Ok(cached);
    }
    let processed = Arc::new(build(seq)?);
    seq.multimodal_mut().cached_media = Some(processed.clone());
    Ok(processed)
}

pub fn active_mm_item_range(
    seq: &dyn MediaSequence,
    kind: MultimodalKind,
    count: usize,
) -> Range<usize> {
    if count == 0 {
        0..0
    } else if seq.is_chunked_prefill_view() {
        seq.active_local_multimodal_item_range(kind, count)
            .unwrap_or(0..0)
    } else {
        seq.count_prefix_cached_mm_items_by_kind(kind)..count
    }
}

pub fn active_mm_item_range_checked(
    seq: &dyn MediaSequence,
    kind: MultimodalKind,
    count: usize,
    label: &str,
) -> Result<Range<usize>> {
    if seq.is_chunked_prefill_view() {
        seq.active_local_multimodal_item_range(kind, count)
            .ok_or_else(|| {
                inference_tensor::Error::msg(format!(
                    "{label} media chunk is missing its active clip range"
                ))
            })
    } else {
        Ok(seq.count_prefix_cached_mm_items_by_kind(kind)..count)
    }
}

pub fn split_placeholder_runs(
    ids: &[u32],
    token_id: u32,
    counts: &[usize],
    label: &str,
) -> anyhow::Result<Vec<(usize, usize)>> {
    let mut ranges = Vec::with_capacity(counts.len());
    let mut runs = find_image_placeholder_ranges(ids, token_id).into_iter();
    let mut run = runs.next();
    for &count in counts {
        let Some((start, len)) = run else {
            anyhow::bail!("{label} prompt has fewer media tokens than preprocessed clips");
        };
        if len < count {
            anyhow::bail!("{label} prompt cuts a clip's {count} media tokens short");
        }
        ranges.push((start, count));
        run = if len == count {
            runs.next()
        } else {
            Some((start + count, len - count))
        };
    }
    Ok(ranges)
}

pub fn prepare_media_sequences(
    input_seqs: &mut [&mut dyn MediaSequence],
    tokenizer: Option<Arc<Tokenizer>>,
    other_config: Option<Arc<dyn Any>>,
    label: &str,
    include_videos: bool,
    mut prepare_seq: impl FnMut(
        &Tokenizer,
        &mut dyn MediaSequence,
        &PreProcessorConfig,
        Option<&mut PagedAttentionMeta>,
    ) -> anyhow::Result<()>,
    mut paged_attn_metadata: Option<&mut PagedAttentionMeta>,
) -> anyhow::Result<()> {
    let Some(tokenizer) = tokenizer else {
        anyhow::bail!("{label} image processor requires a tokenizer");
    };
    let has_media =
        |seq: &&mut dyn MediaSequence| seq.has_images() || (include_videos && seq.has_videos());
    if !input_seqs.iter().any(has_media) {
        return Ok(());
    }
    let config = other_config.expect("Need a PreProcessorConfig config.");
    let config: &PreProcessorConfig = config.downcast_ref().expect("Downcast failed.");
    for seq in input_seqs {
        let present = seq.has_images() || (include_videos && seq.has_videos());
        if !present || seq.multimodal().has_changed_prompt {
            continue;
        }
        prepare_seq(
            &tokenizer,
            &mut **seq,
            config,
            paged_attn_metadata.as_deref_mut(),
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn finalize_vision_inputs<A: 'static>(
    host: &dyn InputsHost,
    input_seqs: &mut [&mut dyn MediaSequence],
    is_prompt: bool,
    device: &Device,
    no_kv_cache: bool,
    last_n_context_len: Option<(usize, usize)>,
    return_raw_logits: bool,
    sliding_window: Option<usize>,
    paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    mapper: Option<&dyn DeviceMapper>,
    pixel_chunks: &[Tensor],
    args: A,
    recurrent_batch_kind: RecurrentBatchKind,
    decode_position_deltas: Option<&[i64]>,
) -> anyhow::Result<InputProcessorOutput> {
    let toks = input_seqs
        .iter()
        .map(|seq| seq.get_toks())
        .collect::<Vec<_>>()
        .into();
    let text = TextInputs {
        device,
        last_n_context_len,
        return_raw_logits,
        paged_attn_metadata,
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

    let position_ids = match decode_position_deltas {
        Some(deltas) if !is_prompt => position_ids
            .into_iter()
            .zip(deltas)
            .map(|(pos, &delta)| usize::try_from(pos as i64 + delta).map_err(anyhow::Error::from))
            .collect::<anyhow::Result<Vec<_>>>()?,
        _ => position_ids,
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
                Some(Tensor::cat(pixel_chunks, 0)?)
            },
            model_specific_args: Box::new(args),
            paged_attn_meta,
            flash_meta,
            recurrent_batch_kind,
        }),
        seq_indices,
    })
}

/// The most tokens of an image held to `max_tokens` and, where `max_edge` is set, to that many pixels a side, each token
/// `cell` pixels a side.
pub fn image_tokens_within(max_tokens: usize, cell: usize, max_edge: Option<u32>) -> usize {
    max_edge.map_or(max_tokens, |edge| {
        max_tokens.min((edge as usize).div_ceil(cell).saturating_pow(2))
    })
}
