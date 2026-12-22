#[cfg(feature = "models-deepseek")]
use inference_models_deepseek::loaders::MistralSmall4Loader;
use inference_models_llama::loaders::Mistral3Loader;
use inference_models_llama::mistral3::inputs_processor::Mistral3ImageProcessor;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

fn mistral3_processor(
    processor_config: Option<crate::vision_models::processor_config::ProcessorConfig>,
) -> std::sync::Arc<dyn crate::pipeline::Processor + Send + Sync> {
    let config = processor_config.unwrap_or_default();
    let inputs = Mistral3ImageProcessor::new(
        config.image_break_token.unwrap(),
        config.image_end_token.unwrap(),
        config.image_token.unwrap(),
        config.patch_size.unwrap(),
        config.spatial_merge_size.unwrap(),
    );
    media_processor(inputs, &[], MessagesAction::Keep)
}

processor_factory!(Mistral3Loader => |_, processor_config, _, _| {
    mistral3_processor(processor_config)
});

#[cfg(feature = "models-deepseek")]
processor_factory!(MistralSmall4Loader => |_, processor_config, _, _| {
    mistral3_processor(processor_config)
});
