use inference_models_other::{
    cohere::{inputs_processor::Cohere2ImagePrompt, vision::Cohere2VisionConfig},
    loaders::Cohere2VisionLoader,
};
use inference_nn::media_inputs::image_prompt::ImagePromptProcessor;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

processor_factory!(Cohere2VisionLoader => |model_config, _, _, _| {
    let cfg = Cohere2VisionConfig::from_json(model_config).expect("Failed to parse Cohere 2 Vision config");
    let prompt = Cohere2ImagePrompt::new(&cfg);
    media_processor(ImagePromptProcessor(Box::new(prompt)), &[], MessagesAction::Keep)
});
