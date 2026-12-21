use inference_models_deepseek::kimi_vl::{
    Config, KimiVlVariant, inputs_processor::KimiVlInputsProcessor,
};
use inference_models_deepseek::loaders::{KimiK25Loader, KimiVlLoader};

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor_with_placeholder;

const KIMI_VL_SPECIAL_TOKENS: &[&str] = &[
    "<|media_start|>",
    "<|media_content|>",
    "<|media_end|>",
    "<|media_pad|>",
];
const KIMI_K25_SPECIAL_TOKENS: &[&str] = &[
    "<|media_begin|>",
    "<|media_content|>",
    "<|media_end|>",
    "<|media_pad|>",
    "<|kimi_k25_video_placeholder|>",
];
const KIMI_VL_IMAGE_PLACEHOLDER: &str =
    "<|media_start|>image<|media_content|><|media_pad|><|media_end|>";
const KIMI_K25_IMAGE_PLACEHOLDER: &str =
    "<|media_begin|>image<|media_content|><|media_pad|><|media_end|>";

processor_factory!(KimiVlLoader => |model_config, _, _, _| {
    let cfg = Config::from_json(model_config).expect("Failed to parse Kimi-VL config");
    media_processor_with_placeholder(
        KimiVlInputsProcessor::new(cfg, KimiVlVariant::KimiVl),
        KIMI_VL_SPECIAL_TOKENS,
        MessagesAction::Keep,
        Some(KIMI_VL_IMAGE_PLACEHOLDER.to_string()),
    )
});

processor_factory!(KimiK25Loader => |model_config, _, _, _| {
    let cfg = Config::from_json(model_config).expect("Failed to parse Kimi-K2.5 config");
    media_processor_with_placeholder(
        KimiVlInputsProcessor::new(cfg, KimiVlVariant::KimiK25),
        KIMI_K25_SPECIAL_TOKENS,
        MessagesAction::Keep,
        Some(KIMI_K25_IMAGE_PLACEHOLDER.to_string()),
    )
});
