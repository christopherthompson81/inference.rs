use inference_models_qwen::{
    lighton_ocr::{LightOnOcrConfig, inputs_processor::LightOnOcrImagePrompt},
    loaders::LightOnOcrLoader,
};
use inference_nn::media_inputs::image_prompt::ImagePromptProcessor;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

processor_factory!(LightOnOcrLoader => |model_config, _, _, _| {
    let cfg = LightOnOcrConfig::from_json(model_config).expect("Failed to parse LightOnOCR config");
    let prompt = LightOnOcrImagePrompt::new(&cfg);
    media_processor(ImagePromptProcessor(Box::new(prompt)), &[], MessagesAction::Keep)
});
