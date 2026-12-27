use inference_models_deepseek::{
    hy4_flash_vl::{Hy4FlashVlConfig, inputs_processor::Hy4FlashImagePrompt},
    loaders::Hy4FlashVlLoader,
};
use inference_nn::media_inputs::image_prompt::ImagePromptProcessor;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

processor_factory!(Hy4FlashVlLoader => |model_config, _, _, _| {
    let cfg = Hy4FlashVlConfig::read(model_config)?;
    let prompt = Hy4FlashImagePrompt::new(&cfg);
    media_processor(ImagePromptProcessor(Box::new(prompt)), &[], MessagesAction::Keep)
});
