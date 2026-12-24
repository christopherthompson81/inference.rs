//! Inputs processor for GLM-5V (images and temporal-chunked videos via MoonViT3d preprocessing).

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::{any::Any, sync::Arc};

use inference_tensor::{Device, Result};
use tokenizers::Tokenizer;

use crate::device_map::DeviceMapper;
use crate::kimi_vl::config::KimiVlVariant;
use crate::kimi_vl::preprocess::{
    DEFAULT_MEAN, DEFAULT_STD, KIMI_K25_IN_PATCH_LIMIT, MoonVitPreprocessParams, preprocess_image,
    preprocess_video_chunk,
};
use crate::media_inputs::{
    preprocessor_config::PreProcessorConfig,
    processor::{InputProcessorOutput, InputsHost, MediaSequence, MultimodalInputsProcessor},
    video::VideoFrameSampling,
    vision_common::{cached_or_preprocess, prepare_media_sequences},
};
use crate::moonvit_inputs::{
    MoonVitClip, MoonVitMediaKind, MoonVitPreprocessed, MoonVitPromptSpec, expand_moonvit_prompt,
    process_moonvit_inputs,
};
use crate::paged_attention::PagedAttentionMeta;

use super::Glm5vSpecificArgs;
use super::config::Config;

pub const IMAGE_TOKEN: &str = "<|image|>";
pub const DEFAULT_VIDEO_PLACEHOLDER: &str = "<|glm5v_video_placeholder|>";
const FALLBACK_VIDEO_PLACEHOLDER: &str = "<|kimi_k25_video_placeholder|>";
const LABEL: &str = "GLM-5V";
/// As many as an image's, where Kimi-K2.5 gives a frame a quarter of them.
pub(crate) const VIDEO_FRAME_PATCH_LIMIT: usize = KIMI_K25_IN_PATCH_LIMIT;
/// The published rate; a video past half an hour or so is spread over as many frames.
pub const SAMPLING: VideoFrameSampling = VideoFrameSampling::Ends {
    fps: 2.0,
    max_frames: 4096,
};

pub struct Glm5vInputsProcessor {
    config: Config,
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
    ) -> Result<MoonVitPreprocessed> {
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
                clips.push(MoonVitClip {
                    patches,
                    grid_thw: grid,
                    merged_tokens,
                    kind: MoonVitMediaKind::Image,
                    timestamp_secs: None,
                    orig_size: (0, 0),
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
                max_patches: VIDEO_FRAME_PATCH_LIMIT,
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
                    clips.push(MoonVitClip {
                        patches,
                        grid_thw: grid,
                        merged_tokens,
                        kind: MoonVitMediaKind::VideoChunk,
                        timestamp_secs: Some(ts),
                        orig_size: (0, 0),
                        hash,
                    });
                }
            }
        }

        Ok(MoonVitPreprocessed { clips })
    }

    fn prompt_spec(&self) -> MoonVitPromptSpec<'_> {
        let video_placeholder = if self.config.video_placeholder.is_empty() {
            DEFAULT_VIDEO_PLACEHOLDER
        } else {
            self.config.video_placeholder.as_str()
        };
        MoonVitPromptSpec {
            label: LABEL,
            image_token: IMAGE_TOKEN,
            image_placeholder_token_id: self.config.media_placeholder_token_id,
            video_placeholder,
            fallback_video_placeholder: Some(FALLBACK_VIDEO_PLACEHOLDER),
            video_wrap_open: "<|begin_of_image|>",
            video_wrap_close: "<|end_of_image|>",
            enforce_images_before_videos: true,
            labeled_image_placeholder: None,
        }
    }
}

impl MultimodalInputsProcessor for Glm5vInputsProcessor {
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
                    cached_or_preprocess(
                        seq,
                        |s| Ok(self.preprocess_sequence(s, config, device)?),
                    )?;
                let spec = self.prompt_spec();
                expand_moonvit_prompt(tok, seq, &processed, &spec, paged)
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
        paged_attn_metadata: Option<PagedAttentionMeta>,
        mapper: Option<&dyn DeviceMapper>,
    ) -> anyhow::Result<InputProcessorOutput> {
        let spec = self.prompt_spec();
        process_moonvit_inputs(
            host,
            tokenizer,
            input_seqs,
            is_prompt,
            device,
            no_kv_cache,
            last_n_context_len,
            return_raw_logits,
            sliding_window,
            other_config,
            paged_attn_metadata,
            mapper,
            LABEL,
            true,
            |s, cfg, dev| self.preprocess_sequence(s, cfg, dev),
            &spec,
            |grids, clip_hashes| Glm5vSpecificArgs { grids, clip_hashes },
        )
    }
}
