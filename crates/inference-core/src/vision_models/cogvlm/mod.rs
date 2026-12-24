use inference_models_llama::{
    cogvlm::{CogVlmConfig, inputs_processor::CogVlmImagePrompt},
    loaders::CogVlmLoader,
};
use inference_nn::media_inputs::image_prompt::ImagePromptProcessor;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

processor_factory!(CogVlmLoader => |model_config, _, _, _| {
    let cfg = CogVlmConfig::from_json(model_config).expect("Failed to parse CogVLM config");
    media_processor(
        ImagePromptProcessor(Box::new(CogVlmImagePrompt::new(&cfg))),
        &[],
        MessagesAction::Keep,
    )
});
