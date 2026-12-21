use inference_models_deepseek::glm5v::{Config, inputs_processor::Glm5vInputsProcessor};
use inference_models_deepseek::loaders::Glm5vLoader;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor_with_placeholder;

const GLM5V_SPECIAL_TOKENS: &[&str] = &[
    "<|begin_of_image|>",
    "<|image|>",
    "<|end_of_image|>",
    "<|glm5v_video_placeholder|>",
];
const GLM5V_IMAGE_PLACEHOLDER: &str = "<|begin_of_image|><|image|><|end_of_image|>";

processor_factory!(Glm5vLoader => |model_config, _, _, _| {
    let cfg = Config::from_json(model_config).expect("Failed to parse GLM-5V config");
    media_processor_with_placeholder(
        Glm5vInputsProcessor::new(cfg),
        GLM5V_SPECIAL_TOKENS,
        MessagesAction::Keep,
        Some(GLM5V_IMAGE_PLACEHOLDER.to_string()),
    )
});
