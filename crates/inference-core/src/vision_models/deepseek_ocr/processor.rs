use std::sync::Arc;

use inference_models_deepseek::deepseek_ocr::inputs_processor::{
    DeepseekOcrInputsProcessor, IMAGE_TOKEN,
};
use inference_models_deepseek::loaders::DeepseekOcrLoader;

use super::config::Config;
use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::MediaProcessor;

/// Users write these in the model's documented prompts: `<|grounding|>` asks for boxes, `<|ref|>` names what to find.
const TASK_TOKENS: &[&str] = &["<|grounding|>", "<|ref|>", "<|/ref|>"];

processor_factory!(DeepseekOcrLoader => |model_config, _, _, _| {
    let cfg = Config::from_json(model_config).expect("Failed to parse DeepSeek-OCR config");
    // the chat template writes one `<image>` per image, which the inputs processor expands to its tokens
    Arc::new(MediaProcessor {
        inputs: Arc::new(DeepseekOcrInputsProcessor::new(cfg)),
        special_tokens: &[IMAGE_TOKEN],
        template_action: MessagesAction::Keep,
        image_placeholder: Some(IMAGE_TOKEN.to_string()),
        user_control_tokens: TASK_TOKENS,
        prompt_prefix: "",
    })
});
