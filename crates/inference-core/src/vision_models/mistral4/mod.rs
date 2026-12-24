use inference_models_deepseek::{loaders::MistralSmall4Loader, mistral4::MistralSmall4Config};
use inference_nn::media_inputs::image_prompt::ImagePromptProcessor;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

processor_factory!(MistralSmall4Loader => |model_config, _, _, _| {
    let cfg = MistralSmall4Config::from_json(model_config).expect("Failed to parse Mistral Small 4 config");
    let prompt = cfg.image_prompt();
    media_processor(ImagePromptProcessor(Box::new(prompt)), &[], MessagesAction::Keep)
});
