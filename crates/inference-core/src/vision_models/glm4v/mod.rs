use std::sync::Arc;

use inference_models_deepseek::glm4v::inputs_processor::{
    DEFAULT_MAX_VIDEO_PIXELS, FLASH_MAX_VIDEO_PIXELS, Glm4vInputsProcessor, Glm4vProcessorMeta,
};
use inference_models_deepseek::glm4v::{Glm4vConfig, Glm4vMoeConfig};
use inference_models_deepseek::loaders::{Glm4vLoader, Glm4vMoeLoader};
use inference_nn::media_inputs::processor::MultimodalInputsProcessor;

use crate::pipeline::{InputsProcessor, MessagesAction, Processor};
use crate::vision_models::media_host::MediaInputsProcessor;

const GLM4V_SPECIAL_TOKENS: &[&str] = &[
    "<|begin_of_image|>",
    "<|image|>",
    "<|end_of_image|>",
    "<|begin_of_video|>",
    "<|video|>",
    "<|end_of_video|>",
];
const GLM4V_IMAGE_PLACEHOLDER: &str = "<|begin_of_image|><|image|><|end_of_image|>";

struct Glm4vProcessor {
    inputs: Arc<dyn MultimodalInputsProcessor>,
}

impl Processor for Glm4vProcessor {
    fn image_placeholder(&self) -> Option<String> {
        Some(GLM4V_IMAGE_PLACEHOLDER.to_string())
    }

    // Keep cached_media and full clip_grids intact across partial prefix hits so M-RoPE stays aligned.
    fn retain_prefix_cached_images(&self) -> bool {
        true
    }

    fn inputs_processor(&self) -> Arc<dyn InputsProcessor> {
        Arc::new(MediaInputsProcessor(self.inputs.clone()))
    }

    fn get_special_tokens(&self) -> &[&'static str] {
        GLM4V_SPECIAL_TOKENS
    }

    fn template_action(&self) -> MessagesAction {
        MessagesAction::Keep
    }
}

processor_factory!(Glm4vLoader => |model_config, _, _, _| {
    let cfg = Glm4vConfig::from_json(model_config).expect("Failed to parse GLM-4V config");
    let v = &cfg.vision_config;
    Arc::new(Glm4vProcessor {
        inputs: Arc::new(Glm4vInputsProcessor::new(Glm4vProcessorMeta {
            patch_size: v.patch_size,
            spatial_merge_size: v.spatial_merge_size,
            temporal_patch_size: v.temporal_patch_size,
            image_token_id: cfg.image_token_id,
            default_seconds_timestamps: cfg.uses_seconds_timestamps(),
            max_video_pixels: match cfg.uses_seconds_timestamps() && !cfg.is_glm_ocr() {
                true => FLASH_MAX_VIDEO_PIXELS,
                false => DEFAULT_MAX_VIDEO_PIXELS,
            },
        })),
    })
});

processor_factory!(Glm4vMoeLoader => |model_config, _, _, _| {
    let cfg = Glm4vMoeConfig::from_json(model_config).expect("Failed to parse GLM-4V-MoE config");
    let v = &cfg.vision_config;
    Arc::new(Glm4vProcessor {
        inputs: Arc::new(Glm4vInputsProcessor::new(Glm4vProcessorMeta {
            patch_size: v.patch_size,
            spatial_merge_size: v.spatial_merge_size,
            temporal_patch_size: v.temporal_patch_size,
            image_token_id: cfg.image_token_id,
            default_seconds_timestamps: cfg.uses_seconds_timestamps(),
            max_video_pixels: DEFAULT_MAX_VIDEO_PIXELS,
        })),
    })
});
