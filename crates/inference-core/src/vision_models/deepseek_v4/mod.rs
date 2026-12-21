use inference_models_deepseek::deepseek_v4_vl::{
    Config,
    inputs_processor::{DeepSeekV4VlInputsProcessor, IMAGE_PLACEHOLDER},
};
use inference_models_deepseek::loaders::DeepSeekV4VlLoader;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor_with_placeholder;

const SPECIAL_TOKENS: &[&str] = &[];

processor_factory!(DeepSeekV4VlLoader => |model_config, _, _, _| {
    let cfg = Config::parse(model_config).expect("invalid DeepSeek-V4 vision config");
    let inputs = DeepSeekV4VlInputsProcessor::new(cfg);
    let placeholder = Some(IMAGE_PLACEHOLDER.to_string());
    media_processor_with_placeholder(inputs, SPECIAL_TOKENS, MessagesAction::Keep, placeholder)
});
