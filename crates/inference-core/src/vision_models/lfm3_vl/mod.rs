use inference_models_ssm::{
    lfm3_vl::{Config, inputs_processor::Lfm3ImagePrompt},
    loaders::Lfm3VlLoader,
};
use inference_nn::media_inputs::image_prompt::ImagePromptProcessor;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor_with_placeholder;

/// One image as the chat template writes it.
const IMAGE: &str = "<|vision_start|><|image|><|vision_end|>";

processor_factory!(Lfm3VlLoader => |model_config, _, _, _| {
    let cfg = Config::from_json(model_config)?;
    let inputs = ImagePromptProcessor(Box::new(Lfm3ImagePrompt::new(&cfg)));
    media_processor_with_placeholder(inputs, &[], MessagesAction::Keep, Some(IMAGE.to_string()))
});
