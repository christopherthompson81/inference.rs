use inference_models_deepseek::deepseek_v4_vl::{
    Config, inputs_processor::DeepSeekV4VlInputsProcessor,
};
use inference_models_deepseek::loaders::DeepSeekV4VlLoader;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor_with_placeholder;

const SPECIAL_TOKENS: &[&str] = &[];

processor_factory!(DeepSeekV4VlLoader => |model_config, _, _, _| {
    let cfg = Config::parse(model_config)?;
    let placeholder = Some(cfg.image_placeholder().to_string());
    let inputs = DeepSeekV4VlInputsProcessor::new(cfg);
    media_processor_with_placeholder(
        inputs,
        SPECIAL_TOKENS,
        MessagesAction::FlattenOnlyText,
        placeholder,
    )
});
