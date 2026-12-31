//! Inputs processor for GLM-5V (images and temporal-chunked videos via MoonViT3d preprocessing).

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use inference_tensor::{Device, Result};

use crate::kimi_vl::config::KimiVlVariant;
use crate::kimi_vl::preprocess::{
    DEFAULT_MEAN, DEFAULT_STD, KIMI_K25_IN_PATCH_LIMIT, MoonVitPreprocessParams, video_sampling,
};
use crate::media_inputs::{
    preprocessor_config::PreProcessorConfig, processor::MediaSequence, video::VideoFrameSampling,
};
use crate::moonvit_inputs::{
    MoonVitPreprocessed, MoonVitProcessor, MoonVitPromptSpec, MoonVitVideoSpec,
    impl_moonvit_inputs_processor, preprocess_moonvit_media,
};

use super::Glm5vSpecificArgs;
use super::config::Config;

pub const IMAGE_TOKEN: &str = "<|image|>";
pub const DEFAULT_VIDEO_PLACEHOLDER: &str = "<|glm5v_video_placeholder|>";
const FALLBACK_VIDEO_PLACEHOLDER: &str = "<|kimi_k25_video_placeholder|>";
const LABEL: &str = "GLM-5V";
/// As many as an image's, where Kimi-K2.5 gives a frame a quarter of them.
pub(crate) const VIDEO_FRAME_PATCH_LIMIT: usize = KIMI_K25_IN_PATCH_LIMIT;
const CONTEXT: u64 = 1 << 20;
pub const SAMPLING: VideoFrameSampling = video_sampling(CONTEXT);

pub struct Glm5vInputsProcessor {
    config: Config,
}

impl Glm5vInputsProcessor {
    pub fn new(config: Config) -> Self {
        Self { config }
    }
}

impl MoonVitProcessor for Glm5vInputsProcessor {
    type Args = Glm5vSpecificArgs;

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
        let image_params = MoonVitPreprocessParams {
            patch_size: self.config.vision_config.patch_size,
            merge_kernel_size: self.config.merge_kernel_size(),
            max_patches: KIMI_K25_IN_PATCH_LIMIT,
            variant: KimiVlVariant::KimiK25,
            mean: pre_cfg.image_mean.unwrap_or(DEFAULT_MEAN),
            std: pre_cfg.image_std.unwrap_or(DEFAULT_STD),
        };
        preprocess_moonvit_media(
            seq,
            &image_params,
            MoonVitVideoSpec {
                max_patches: VIDEO_FRAME_PATCH_LIMIT,
                temporal_chunk: self.config.vision_config.init_pos_emb_time,
                unsupported_msg: None,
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

    fn build_args(&self, grids: Vec<(usize, usize, usize)>, clip_hashes: Vec<u64>) -> Self::Args {
        Glm5vSpecificArgs { grids, clip_hashes }
    }
}

impl_moonvit_inputs_processor!(Glm5vInputsProcessor);
