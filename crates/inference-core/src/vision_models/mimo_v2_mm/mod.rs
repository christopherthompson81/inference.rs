use inference_models_other::loaders::MimoV2MmLoader;
use inference_models_other::mimo_v2::multimodal::{
    IMAGE_PLACEHOLDER, MimoV2MmConfig, SPECIAL_TOKENS, inputs_processor,
};

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor_with_placeholder;

processor_factory!(MimoV2MmLoader => |model_config, _, _, max_edge| {
    let cfg = MimoV2MmConfig::from_json(model_config).expect("Failed to parse MiMo V2 config");
    let placeholder = IMAGE_PLACEHOLDER.to_string();
    let inputs = inputs_processor(&cfg, max_edge);
    media_processor_with_placeholder(inputs, SPECIAL_TOKENS, MessagesAction::Keep, Some(placeholder))
});
