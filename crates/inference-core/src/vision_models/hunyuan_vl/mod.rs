use inference_models_other::{
    hunyuan_vl::{HunyuanVlConfig, inputs_processor::HunyuanImagePrompt},
    loaders::HunYuanVLLoader,
};
use inference_nn::media_inputs::image_prompt::ImagePromptProcessor;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

processor_factory!(HunYuanVLLoader => |model_config, _, _, _| {
    let cfg = HunyuanVlConfig::read(model_config).expect("The loader checked the HunyuanVL config");
    let prompt = HunyuanImagePrompt::new(&cfg);
    media_processor(ImagePromptProcessor(Box::new(prompt)), &[], MessagesAction::Keep)
});
