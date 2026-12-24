use std::sync::Arc;

use inference_models_llama::{
    janus_pro::{
        JanusProConfig,
        inputs_processor::{DEFAULT_SYSTEM_PROMPT, JanusProImagePrompt},
    },
    loaders::JanusProLoader,
};
use inference_nn::media_inputs::image_prompt::ImagePromptProcessor;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::MediaProcessor;

processor_factory!(JanusProLoader => |model_config, processor_config, _, _| {
    let cfg = JanusProConfig::from_json(model_config).expect("Failed to parse Janus Pro config");
    // a GGUF pair has no processor config to say so
    let system_prompt = processor_config
        .and_then(|config| config.use_default_system_prompt)
        .unwrap_or(true);
    Arc::new(MediaProcessor {
        inputs: Arc::new(ImagePromptProcessor(Box::new(JanusProImagePrompt::new(&cfg)))),
        special_tokens: &[],
        template_action: MessagesAction::Keep,
        image_placeholder: None,
        user_control_tokens: &[],
        prompt_prefix: if system_prompt { DEFAULT_SYSTEM_PROMPT } else { "" },
    })
});
