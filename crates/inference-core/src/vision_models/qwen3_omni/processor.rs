use std::sync::Arc;

use inference_models_qwen::loaders::Qwen3OmniMoeLoader;
use inference_models_qwen::qwen2vl::inputs_processor::{
    IMAGE_PAD, VIDEO_PAD, VISION_END, VISION_START,
};
use inference_models_qwen::qwen3_asr::inputs_processor::{AUDIO_END, AUDIO_START, AUDIO_TOKEN};
use inference_models_qwen::qwen3_omni::inputs_processor::inputs_processor;

use super::config::Config;
use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::MediaProcessor;

const SPECIAL_TOKENS: &[&str] = &[IMAGE_PAD, VIDEO_PAD, AUDIO_TOKEN];

processor_factory!(Qwen3OmniMoeLoader => |model_config, _, _, max_edge| {
    let cfg = Config::from_json(model_config)?;
    Arc::new(MediaProcessor {
        inputs: Arc::new(inputs_processor(&cfg, max_edge)),
        special_tokens: SPECIAL_TOKENS,
        template_action: MessagesAction::Keep,
        image_placeholder: Some(format!("{VISION_START}{IMAGE_PAD}{VISION_END}")),
        audio_placeholder: Some(format!("{AUDIO_START}{AUDIO_TOKEN}{AUDIO_END}")),
        user_control_tokens: &[],
        prompt_prefix: "",
    })
});
