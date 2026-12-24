use inference_models_qwen::{
    loaders::SenseNovaU1Loader,
    sensenova_u1::{SenseNovaU1Config, inputs_processor::SenseNovaImagePrompt},
};
use inference_nn::media_inputs::image_prompt::ImagePromptProcessor;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

processor_factory!(SenseNovaU1Loader => |model_config, _, _, _| {
    let cfg = SenseNovaU1Config::from_json(model_config).expect("Failed to parse SenseNova U1 config");
    let prompt = SenseNovaImagePrompt::new(&cfg);
    media_processor(ImagePromptProcessor(Box::new(prompt)), &[], MessagesAction::FlattenOnlyText)
});
