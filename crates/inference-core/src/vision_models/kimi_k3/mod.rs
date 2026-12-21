use inference_models_deepseek::kimi_k3_vl::{Config, inputs_processor::KimiK3VlInputsProcessor};
use inference_models_deepseek::loaders::KimiK3VlLoader;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor_with_placeholder;

const KIMI_K3_SPECIAL_TOKENS: &[&str] = &[
    "<|media_begin|>",
    "<|media_content|>",
    "<|media_end|>",
    "<|media_pad|>",
    "<|kimi_image_placeholder|>",
];
const KIMI_K3_IMAGE_PLACEHOLDER: &str = "<|kimi_image_placeholder|>";

processor_factory!(KimiK3VlLoader => |model_config, _, _, _| {
    let cfg = Config::from_json(model_config).expect("Failed to parse Kimi-K3 config");
    media_processor_with_placeholder(
        KimiK3VlInputsProcessor::new(cfg),
        KIMI_K3_SPECIAL_TOKENS,
        MessagesAction::Keep,
        Some(KIMI_K3_IMAGE_PLACEHOLDER.to_string()),
    )
});
