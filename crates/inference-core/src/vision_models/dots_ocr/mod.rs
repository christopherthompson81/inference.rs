use inference_models_qwen::{
    dots::ocr::{DotsOcrConfig, inputs_processor::DotsOcrImagePrompt},
    loaders::DotsOcrLoader,
};
use inference_nn::media_inputs::image_prompt::ImagePromptProcessor;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

processor_factory!(DotsOcrLoader => |model_config, _, _, _| {
    let cfg = DotsOcrConfig::from_json(model_config).expect("Failed to parse dots.ocr config");
    let prompt = DotsOcrImagePrompt::new(&cfg);
    media_processor(ImagePromptProcessor(Box::new(prompt)), &[], MessagesAction::Keep)
});
