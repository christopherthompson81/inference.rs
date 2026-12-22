use inference_models_qwen::loaders::Qwen2_5OmniLoader;
use inference_models_qwen::qwen2_5_omni::inputs_processor::{
    AUDIO_TOKEN, Qwen2_5OmniInputsProcessor,
};
use inference_models_qwen::qwen2vl::inputs_processor::{
    IMAGE_PAD, PLACEHOLDER, VIDEO_PAD, VISION_END, VISION_START,
};

use super::config::Config;
use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor_with_placeholder;

const SPECIAL_TOKENS: &[&str] = &[IMAGE_PAD, VIDEO_PAD, PLACEHOLDER, AUDIO_TOKEN];

processor_factory!(Qwen2_5OmniLoader => |model_config, _, _, max_edge| {
    let cfg = Config::from_json(model_config).expect("Failed to parse Qwen2.5-Omni config");
    let inputs = Qwen2_5OmniInputsProcessor::new(cfg, max_edge);
    let placeholder = format!("{VISION_START}{IMAGE_PAD}{VISION_END}");
    media_processor_with_placeholder(inputs, SPECIAL_TOKENS, MessagesAction::Keep, Some(placeholder))
});
