use inference_models_phi::{
    loaders::Phi4VisionLoader,
    phi4_vision::{
        Phi4VisionConfig,
        inputs_processor::{IMAGE_TOKEN, Phi4VisionImagePrompt},
    },
};
use inference_nn::media_inputs::image_prompt::ImagePromptProcessor;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

processor_factory!(Phi4VisionLoader => |model_config, _, _, _| {
    let cfg = Phi4VisionConfig::from_json(model_config).expect("Failed to parse Phi-4 vision config");
    let prompt = Phi4VisionImagePrompt::new(&cfg);
    // named again, the token no longer takes the whitespace around it
    media_processor(ImagePromptProcessor(Box::new(prompt)), &[IMAGE_TOKEN], MessagesAction::FlattenOnlyText)
});
