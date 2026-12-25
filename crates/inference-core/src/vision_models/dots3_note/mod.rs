use inference_models_deepseek::dots3_note::multimodal::{
    Dots3NoteMmConfig, IMAGE_PLACEHOLDER, SPECIAL_TOKENS, inputs_processor,
};
use inference_models_deepseek::loaders::Dots3NoteMmLoader;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor_with_placeholder;

processor_factory!(Dots3NoteMmLoader => |model_config, _, preprocessor, max_edge| {
    let cfg = Dots3NoteMmConfig::from_json(model_config).expect("Failed to parse dots3-note config");
    let placeholder = IMAGE_PLACEHOLDER.to_string();
    let inputs = inputs_processor(&cfg, &preprocessor, max_edge);
    media_processor_with_placeholder(inputs, SPECIAL_TOKENS, MessagesAction::Keep, Some(placeholder))
});
