use inference_models_llama::llava::config::Config as LLaVAConfig;
use inference_models_llama::llava::inputs_processor::LLaVAInputProcessor;
use inference_models_llama::loaders::{LLaVALoader, LLaVANextLoader};

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

processor_factory!(LLaVALoader => |model_config, _, _, _| {
    let inputs = LLaVAInputProcessor::new(LLaVAConfig::from_json(model_config)?, false);
    media_processor(inputs, &[], MessagesAction::FlattenOnlyText)
});

processor_factory!(LLaVANextLoader => |model_config, _, _, _| {
    let inputs = LLaVAInputProcessor::new(LLaVAConfig::from_json(model_config)?, true);
    media_processor(inputs, &[], MessagesAction::FlattenOnlyText)
});
