use inference_models_qwen::{
    loaders::MageVlLoader,
    mage_vl::{MageVlConfig, inputs_processor::MageVlImagePrompt},
};
use inference_nn::media_inputs::image_prompt::ImagePromptProcessor;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

processor_factory!(MageVlLoader => |model_config, _, _, _| {
    let cfg = MageVlConfig::from_json(model_config)?;
    let prompt = MageVlImagePrompt::new(&cfg);
    media_processor(ImagePromptProcessor(Box::new(prompt)), &[], MessagesAction::Keep)
});
