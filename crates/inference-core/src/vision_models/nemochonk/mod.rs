use inference_models_deepseek::{loaders::NemoChonkVlLoader, nemochonk::config::Config};
use inference_nn::media_inputs::image_prompt::ImagePromptProcessor;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

processor_factory!(NemoChonkVlLoader => |model_config, _, _, _| {
    let prompt = Config::from_json(model_config)?.vision()?.image_prompt();
    media_processor(ImagePromptProcessor(Box::new(prompt)), &[], MessagesAction::Keep)
});
