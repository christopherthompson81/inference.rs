use inference_models_deepseek::{
    bailing_moe_v3_vl::{BailingMoeV3VlConfig, inputs_processor::LingImagePrompt},
    loaders::BailingMoeV3VlLoader,
};
use inference_nn::media_inputs::image_prompt::ImagePromptProcessor;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

processor_factory!(BailingMoeV3VlLoader => |model_config, _, _, _| {
    let cfg = BailingMoeV3VlConfig::from_json(model_config).expect("Failed to parse Ling 3.0 VL config");
    media_processor(ImagePromptProcessor(Box::new(LingImagePrompt::new(&cfg))), &[], MessagesAction::Keep)
});
