use inference_models_deepseek::glm5_next_vl::{
    Config, inputs_processor::Glm5NextVlInputsProcessor,
};
use inference_models_deepseek::loaders::Glm5NextVlLoader;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor_with_placeholder;

const GLM5_NEXT_SPECIAL_TOKENS: &[&str] = &[
    "<|begin_of_image|>",
    "<|image|>",
    "<|end_of_image|>",
    "<|begin_of_video|>",
    "<|video|>",
    "<|end_of_video|>",
];
const GLM5_NEXT_IMAGE_PLACEHOLDER: &str = "<|begin_of_image|><|image|><|end_of_image|>";

processor_factory!(Glm5NextVlLoader => |model_config, _, _, _| {
    let cfg = Config::from_json(model_config).expect("Failed to parse GLM-5.3-Flash config");
    media_processor_with_placeholder(
        Glm5NextVlInputsProcessor::new(cfg),
        GLM5_NEXT_SPECIAL_TOKENS,
        MessagesAction::Keep,
        Some(GLM5_NEXT_IMAGE_PLACEHOLDER.to_string()),
    )
});
