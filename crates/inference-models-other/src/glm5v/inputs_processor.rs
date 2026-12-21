//! Inputs processor for GLM-5V (images and temporal-chunked videos via MoonViT3d preprocessing).

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::{any::Any, ops::Range, sync::Arc};

use inference_tensor::{Device, Result, Tensor};
use tokenizers::Tokenizer;

use crate::device_map::DeviceMapper;
use crate::kimi_vl::config::KimiVlVariant;
use crate::kimi_vl::preprocess::{
    DEFAULT_MEAN, DEFAULT_STD, KIMI_K25_IN_PATCH_LIMIT, KIMI_K25_VIDEO_FRAME_PATCH_LIMIT,
    MoonVitPreprocessParams, preprocess_image, preprocess_video_chunk,
};
use crate::media_inputs::{
    media::{build_mm_features_from_ranges, find_image_placeholder_ranges},
    preprocessor_config::PreProcessorConfig,
    processor::{
        InnerInputProcessorOutput, InputMetadata, InputProcessorOutput, InputsHost,
        InputsProcessorValidationError, MediaSequence, ModelInputs, MultimodalInputsProcessor,
        TextInputs,
    },
};
use crate::paged_attention::{PagedAttentionMeta, block_hash::MultimodalKind};

use super::Glm5vSpecificArgs;
use super::config::Config;

pub const IMAGE_TOKEN: &str = "<|image|>";
pub const DEFAULT_VIDEO_PLACEHOLDER: &str = "<|glm5v_video_placeholder|>";
const FALLBACK_VIDEO_PLACEHOLDER: &str = "<|kimi_k25_video_placeholder|>";

#[derive(Clone, Copy)]
enum MediaItemKind {
    Image,
    VideoChunk,
}

struct PreprocessedClip {
    patches: Tensor,
    grid_thw: (usize, usize, usize),
    merged_tokens: usize,
    kind: MediaItemKind,
    timestamp_secs: Option<f64>,
    hash: Option<u64>,
}

struct Preprocessed {
    clips: Vec<PreprocessedClip>,
}

pub struct Glm5vInputsProcessor {
    config: Config,
}

fn format_timestamp(secs: f64) -> String {
    let total_ms = (secs.max(0.0) * 1000.0) as u64;
    let ms = total_ms % 1000;
    let total_s = total_ms / 1000;
    let s = total_s % 60;
    let m = (total_s / 60) % 60;
    let h = total_s / 3600;
    format!("{h:02}:{m:02}:{s:02}.{ms:03}")
}

impl Glm5vInputsProcessor {
    pub fn new(config: Config) -> Self {
        Self { config }
    }

    fn preprocess_sequence(
        &self,
        seq: &mut dyn MediaSequence,
        pre_cfg: &PreProcessorConfig,
        device: &Device,
    ) -> Result<Preprocessed> {
        let mean = pre_cfg.image_mean.unwrap_or(DEFAULT_MEAN);
        let std = pre_cfg.image_std.unwrap_or(DEFAULT_STD);
        let image_params = MoonVitPreprocessParams {
            patch_size: self.config.vision_config.patch_size,
            merge_kernel_size: self.config.merge_kernel_size(),
            max_patches: KIMI_K25_IN_PATCH_LIMIT,
            variant: KimiVlVariant::KimiK25,
            mean,
            std,
        };
        let mut clips = Vec::new();
        let image_hashes = seq.image_hashes().map(<[u64]>::to_vec).unwrap_or_default();
        if let Some(images) = seq.take_images() {
            for (idx, image) in images.iter().enumerate() {
                let (patches, grid) = preprocess_image(image, &image_params, device)?;
                let merged_tokens = self.config.merged_token_count(grid.1, grid.2);
                clips.push(PreprocessedClip {
                    patches,
                    grid_thw: grid,
                    merged_tokens,
                    kind: MediaItemKind::Image,
                    timestamp_secs: None,
                    hash: image_hashes.get(idx).copied(),
                });
            }
        }

        let video_hashes = seq.video_hashes().map(<[u64]>::to_vec).unwrap_or_default();
        if let Some(videos) = seq.take_videos()
            && !videos.is_empty()
        {
            let temporal_chunk = self.config.vision_config.init_pos_emb_time.max(1);
            let video_params = MoonVitPreprocessParams {
                max_patches: KIMI_K25_VIDEO_FRAME_PATCH_LIMIT,
                ..image_params
            };
            for (v_idx, video) in videos.iter().enumerate() {
                let timestamps = video.timestamps_secs();
                let base_hash = video_hashes.get(v_idx).copied();
                for (c_idx, chunk_frames) in video.frames.chunks(temporal_chunk).enumerate() {
                    let (patches, grid) =
                        preprocess_video_chunk(chunk_frames, &video_params, device)?;
                    let merged_tokens = self.config.merged_token_count(grid.1, grid.2);
                    let ts = timestamps
                        .get(c_idx * temporal_chunk)
                        .copied()
                        .unwrap_or(0.0);
                    let hash = base_hash.map(|h| h.wrapping_mul(31).wrapping_add(c_idx as u64 + 1));
                    clips.push(PreprocessedClip {
                        patches,
                        grid_thw: grid,
                        merged_tokens,
                        kind: MediaItemKind::VideoChunk,
                        timestamp_secs: Some(ts),
                        hash,
                    });
                }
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

    fn video_placeholder<'a>(&'a self, prompt: &str) -> &'a str {
        let configured = if self.config.video_placeholder.is_empty() {
            DEFAULT_VIDEO_PLACEHOLDER
        } else {
            self.config.video_placeholder.as_str()
        };
        if prompt.contains(configured) || !prompt.contains(FALLBACK_VIDEO_PLACEHOLDER) {
            configured
        } else {
            FALLBACK_VIDEO_PLACEHOLDER
        }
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
        let image_clips: Vec<&PreprocessedClip> = processed
            .clips
            .iter()
            .filter(|c| matches!(c.kind, MediaItemKind::Image))
            .collect();
        let video_clips: Vec<&PreprocessedClip> = processed
            .clips
            .iter()
            .filter(|c| matches!(c.kind, MediaItemKind::VideoChunk))
            .collect();

        let video_placeholder = self.video_placeholder(prompt);
        if !image_clips.is_empty()
            && !video_clips.is_empty()
            && let (Some(img_pos), Some(vid_pos)) =
                (prompt.find(IMAGE_TOKEN), prompt.find(video_placeholder))
            && vid_pos < img_pos
        {
            return Err(InputsProcessorValidationError(
                "GLM-5V prompts with both images and videos must place images before videos"
                    .to_string(),
            )
            .into());
        }

        let image_placeholders = prompt.matches(IMAGE_TOKEN).count();
        if image_placeholders != image_clips.len() {
            return Err(InputsProcessorValidationError(format!(
                "The number of `{IMAGE_TOKEN}` tokens ({image_placeholders}) must match the number of images ({})",
                image_clips.len()
            ))
            .into());
        }
        let mut expanded = if image_clips.is_empty() {
            prompt.to_string()
        } else {
            let mut parts = prompt.split(IMAGE_TOKEN);
            let mut out = parts.next().unwrap_or_default().to_string();
            for (clip, part) in image_clips.iter().zip(parts) {
                out.push_str(&IMAGE_TOKEN.repeat(clip.merged_tokens));
                out.push_str(part);
            }
            out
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
                        let ts = format_timestamp(clip.timestamp_secs.unwrap_or(0.0));
                        out.push_str(&format!(
                            "{ts}<|begin_of_image|>{}<|end_of_image|>",
                            IMAGE_TOKEN.repeat(clip.merged_tokens)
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
            let mut ranges = Vec::with_capacity(counts.len());
            let mut runs =
                find_image_placeholder_ranges(&ids, self.config.media_placeholder_token_id)
                    .into_iter();
            let mut run = runs.next();
            for &count in &counts {
                let Some((start, len)) = run else {
                    anyhow::bail!("GLM-5V prompt has fewer media tokens than preprocessed clips");
                };
                if len < count {
                    anyhow::bail!("GLM-5V prompt cuts a clip's {count} media tokens short");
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
    ) -> Result<Option<(Tensor, Glm5vSpecificArgs)>> {
        if range.start > range.end || range.end > processed.clips.len() {
            inference_tensor::bail!(
                "GLM-5V media range {range:?} exceeds {} preprocessed clips",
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
            Glm5vSpecificArgs {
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

impl MultimodalInputsProcessor for Glm5vInputsProcessor {
    fn prepare_for_paged_prompt_planning(
        &self,
        tokenizer: Option<Arc<Tokenizer>>,
        input_seqs: &mut [&mut dyn MediaSequence],
        device: &Device,
        other_config: Option<Arc<dyn Any>>,
        mut paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> anyhow::Result<()> {
        let Some(tokenizer) = tokenizer else {
            anyhow::bail!("GLM-5V image processor requires a tokenizer");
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
            anyhow::bail!("GLM-5V image processor requires a tokenizer");
        };
        let config = other_config.expect("Need a PreProcessorConfig config.");
        let config: &PreProcessorConfig = config.downcast_ref().expect("Downcast failed.");

        let mut pixel_chunks = Vec::new();
        let mut args = Glm5vSpecificArgs::default();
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
                let clip_count = processed.clips.len();
                let range = if seq.is_chunked_prefill_view() {
                    seq.active_local_multimodal_item_range(MultimodalKind::Image, clip_count)
                        .ok_or_else(|| {
                            inference_tensor::Error::msg(
                                "GLM-5V media chunk is missing its active clip range",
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
