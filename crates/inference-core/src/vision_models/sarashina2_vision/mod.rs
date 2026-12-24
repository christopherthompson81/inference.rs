use inference_models_llama::{
    loaders::Sarashina2VisionLoader,
    sarashina2_vision::{Sarashina2VisionConfig, inputs_processor::SarashinaImagePrompt},
};
use inference_nn::media_inputs::image_prompt::ImagePromptProcessor;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

// the 8B's template takes plain text and writes its one image token itself; the 2.2's reads image parts
const TEMPLATE_IMAGE_PART: &str = "'image'";

processor_factory!(Sarashina2VisionLoader => |model_config, _, _, _| {
    let cfg = Sarashina2VisionConfig::from_json(model_config)
        .expect("Failed to parse Sarashina2-Vision config");
    media_processor(
        ImagePromptProcessor(Box::new(SarashinaImagePrompt::new(&cfg))),
        &[],
        MessagesAction::KeepIfTemplateWrites(TEMPLATE_IMAGE_PART),
    )
});
