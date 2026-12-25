use anyhow::Context;
use inference_models_llama::loaders::Mistral3Loader;
use inference_models_llama::mistral3::inputs_processor::Mistral3ImageProcessor;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

processor_factory!(Mistral3Loader => |_, processor_config, _, _| {
    let config = processor_config.unwrap_or_default();
    let missing = |key| format!("the processor config has no `{key}`");
    let inputs = Mistral3ImageProcessor::new(
        config.image_break_token.with_context(|| missing("image_break_token"))?,
        config.image_end_token.with_context(|| missing("image_end_token"))?,
        config.image_token.with_context(|| missing("image_token"))?,
        config.patch_size.with_context(|| missing("patch_size"))?,
        config.spatial_merge_size.with_context(|| missing("spatial_merge_size"))?,
    );
    media_processor(inputs, &[], MessagesAction::Keep)
});
