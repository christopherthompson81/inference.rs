//! Inputs processor for Kimi-VL (images) and Kimi-K2.5 (images + temporal-chunked videos).

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use inference_tensor::{Device, Result};

use crate::media_inputs::video::VideoFrameSampling;
use crate::media_inputs::{preprocessor_config::PreProcessorConfig, processor::MediaSequence};
use crate::moonvit_inputs::{
    MoonVitPreprocessed, MoonVitProcessor, MoonVitPromptSpec, MoonVitVideoSpec,
    impl_moonvit_inputs_processor, preprocess_moonvit_media,
};

use super::KimiVlSpecificArgs;
use super::config::{Config, KimiVlVariant};
use super::preprocess::{
    DEFAULT_MEAN, DEFAULT_STD, KIMI_K25_IN_PATCH_LIMIT, KIMI_K25_VIDEO_FRAME_PATCH_LIMIT,
    KIMI_VL_IN_TOKEN_LIMIT, MoonVitPreprocessParams, video_sampling,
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
}

impl MoonVitProcessor for KimiVlInputsProcessor {
    type Args = KimiVlSpecificArgs;

    fn label(&self) -> &'static str {
        LABEL
    }

    fn include_videos(&self) -> bool {
        true
    }

    fn preprocess_sequence(
        &self,
        seq: &mut dyn MediaSequence,
        pre_cfg: &PreProcessorConfig,
        device: &Device,
    ) -> Result<MoonVitPreprocessed> {
        let max_patches = match self.variant {
            KimiVlVariant::KimiVl => KIMI_VL_IN_TOKEN_LIMIT,
            KimiVlVariant::KimiK25 => KIMI_K25_IN_PATCH_LIMIT,
        };
        let image_params = MoonVitPreprocessParams {
            patch_size: self.config.vision_config.patch_size,
            merge_kernel_size: self.config.merge_kernel_size(),
            max_patches,
            variant: self.variant,
            mean: pre_cfg.image_mean.unwrap_or(DEFAULT_MEAN),
            std: pre_cfg.image_std.unwrap_or(DEFAULT_STD),
        };
        let unsupported_msg = (self.variant != KimiVlVariant::KimiK25)
            .then_some("Kimi-VL does not support video inputs; use Kimi-K2.5");
        preprocess_moonvit_media(
            seq,
            &image_params,
            MoonVitVideoSpec {
                max_patches: KIMI_K25_VIDEO_FRAME_PATCH_LIMIT,
                temporal_chunk: self.config.vision_config.init_pos_emb_time.unwrap_or(4),
                unsupported_msg,
            },
            &|h, w| self.config.merged_token_count(h, w),
            device,
        )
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

    fn build_args(&self, grids: Vec<(usize, usize, usize)>, clip_hashes: Vec<u64>) -> Self::Args {
        KimiVlSpecificArgs { grids, clip_hashes }
    }
}

impl_moonvit_inputs_processor!(KimiVlInputsProcessor);
