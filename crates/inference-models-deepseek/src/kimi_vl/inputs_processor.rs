//! Inputs processor for Kimi-VL (images) and Kimi-K2.5 (images + temporal-chunked videos).

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::{any::Any, sync::Arc};

use inference_tensor::{Device, Result};
use tokenizers::Tokenizer;

use crate::device_map::DeviceMapper;
use crate::media_inputs::video::VideoFrameSampling;
use crate::media_inputs::{
    preprocessor_config::PreProcessorConfig,
    processor::{InputProcessorOutput, InputsHost, MediaSequence, MultimodalInputsProcessor},
    vision_common::{cached_or_preprocess, prepare_media_sequences},
};
use crate::moonvit_inputs::{
    MoonVitClip, MoonVitMediaKind, MoonVitPreprocessed, MoonVitPromptSpec, expand_moonvit_prompt,
    process_moonvit_inputs,
};
use crate::paged_attention::PagedAttentionMeta;

use super::KimiVlSpecificArgs;
use super::config::{Config, KimiVlVariant};
use super::preprocess::{
    DEFAULT_MEAN, DEFAULT_STD, KIMI_K25_IN_PATCH_LIMIT, KIMI_K25_VIDEO_FRAME_PATCH_LIMIT,
    KIMI_VL_IN_TOKEN_LIMIT, MoonVitPreprocessParams, preprocess_image, preprocess_video_chunk,
    video_sampling,
};

pub const MEDIA_PAD_TOKEN: &str = "<|media_pad|>";
pub const DEFAULT_VIDEO_PLACEHOLDER: &str = "<|kimi_k25_video_placeholder|>";
const LABEL: &str = "Kimi-VL";
const CONTEXT: u64 = 1 << 18;
pub const SAMPLING: VideoFrameSampling = video_sampling(CONTEXT);

pub struct KimiVlInputsProcessor {
    config: Config,
    variant: KimiVlVariant,
}

impl KimiVlInputsProcessor {
    pub fn new(config: Config, variant: KimiVlVariant) -> Self {
        let variant = config.variant(variant);
        Self { config, variant }
    }

    fn preprocess_sequence(
        &self,
        seq: &mut dyn MediaSequence,
        pre_cfg: &PreProcessorConfig,
        device: &Device,
    ) -> Result<MoonVitPreprocessed> {
        let mean = pre_cfg.image_mean.unwrap_or(DEFAULT_MEAN);
        let std = pre_cfg.image_std.unwrap_or(DEFAULT_STD);
        let ps = self.config.vision_config.patch_size;
        let merge = self.config.merge_kernel_size();
        let max_image_patches = match self.variant {
            KimiVlVariant::KimiVl => KIMI_VL_IN_TOKEN_LIMIT,
            KimiVlVariant::KimiK25 => KIMI_K25_IN_PATCH_LIMIT,
        };

        let image_params = MoonVitPreprocessParams {
            patch_size: ps,
            merge_kernel_size: merge,
            max_patches: max_image_patches,
            variant: self.variant,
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
            if self.variant != KimiVlVariant::KimiK25 {
                inference_tensor::bail!("Kimi-VL does not support video inputs; use Kimi-K2.5");
            }
            let temporal_chunk = self
                .config
                .vision_config
                .init_pos_emb_time
                .unwrap_or(4)
                .max(1);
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
            image_token: MEDIA_PAD_TOKEN,
            image_placeholder_token_id: self.config.media_placeholder_token_id,
            video_placeholder,
            fallback_video_placeholder: None,
            video_wrap_open: "<|media_begin|>video<|media_content|>",
            video_wrap_close: "<|media_end|>",
            enforce_images_before_videos: false,
            labeled_image_placeholder: None,
        }
    }
}

impl MultimodalInputsProcessor for KimiVlInputsProcessor {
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
            |grids, clip_hashes| KimiVlSpecificArgs { grids, clip_hashes },
        )
    }
}
