use inference_models_qwen::{
    loaders::MiniCpmVLoader,
    minicpm_v::{MiniCpmVConfig, inputs_processor::MiniCpmVImagePrompt},
};
use inference_nn::media_inputs::image_prompt::ImagePromptProcessor;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

processor_factory!(MiniCpmVLoader => |model_config, _, _, _| {
    let cfg = MiniCpmVConfig::from_json(model_config).expect("Failed to parse MiniCPM-V config");
    let prompt = MiniCpmVImagePrompt::new(&cfg);
    media_processor(ImagePromptProcessor(Box::new(prompt)), &[], MessagesAction::Keep)
});
