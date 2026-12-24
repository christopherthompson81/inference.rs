use inference_models_qwen::loaders::Qwen2_5OmniLoader;
use inference_models_qwen::qwen2_5_omni::inputs_processor::{
    AUDIO_TOKEN, IMAGE_TOKEN, VIDEO_TOKEN, VISION_BOS, VISION_EOS, inputs_processor,
};

use super::config::Config;
use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor_with_placeholder;

const SPECIAL_TOKENS: &[&str] = &[IMAGE_TOKEN, VIDEO_TOKEN, AUDIO_TOKEN];

processor_factory!(Qwen2_5OmniLoader => |model_config, _, _, max_edge| {
    let cfg = Config::from_json(model_config).expect("Failed to parse Qwen2.5-Omni config");
    let placeholder = format!("{VISION_BOS}{IMAGE_TOKEN}{VISION_EOS}");
    let inputs = inputs_processor(&cfg, max_edge);
    media_processor_with_placeholder(inputs, SPECIAL_TOKENS, MessagesAction::Keep, Some(placeholder))
});
