use inference_models_qwen::{
    internvl::{InternVlConfig, inputs_processor::InternVlImagePrompt},
    loaders::InternVlLoader,
};
use inference_nn::media_inputs::image_prompt::ImagePromptProcessor;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

processor_factory!(InternVlLoader => |model_config, _, _, _| {
    let cfg = InternVlConfig::from_json(model_config).expect("Failed to parse InternVL config");
    let prompt = InternVlImagePrompt::new(&cfg);
    media_processor(ImagePromptProcessor(Box::new(prompt)), &[], MessagesAction::FlattenOnlyText)
});
