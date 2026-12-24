use inference_models_qwen::loaders::Qwen3OmniMoeLoader;
use inference_models_qwen::qwen2vl::inputs_processor::{
    IMAGE_PAD, VIDEO_PAD, VISION_END, VISION_START,
};
use inference_models_qwen::qwen3_asr::inputs_processor::AUDIO_TOKEN;
use inference_models_qwen::qwen3_omni::inputs_processor::inputs_processor;

use super::config::Config;
use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor_with_placeholder;

const SPECIAL_TOKENS: &[&str] = &[IMAGE_PAD, VIDEO_PAD, AUDIO_TOKEN];

processor_factory!(Qwen3OmniMoeLoader => |model_config, _, _, max_edge| {
    let cfg = Config::from_json(model_config).expect("Failed to parse Qwen3-Omni config");
    let placeholder = format!("{VISION_START}{IMAGE_PAD}{VISION_END}");
    let inputs = inputs_processor(&cfg, max_edge);
    media_processor_with_placeholder(inputs, SPECIAL_TOKENS, MessagesAction::Keep, Some(placeholder))
});
