use std::sync::Arc;

use inference_models_ssm::{
    lfm3_vl::{MediaConfig, inputs_processor::Lfm3Prompt},
    loaders::Lfm3VlLoader,
};
use inference_nn::media_inputs::image_prompt::ImagePromptProcessor;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::MediaProcessor;

/// One image as the chat template writes it.
const IMAGE: &str = "<|vision_start|><|image|><|vision_end|>";
/// One clip, as the template writes it.
const AUDIO: &str = "<|vision_start|><|audio|><|vision_end|>";

processor_factory!(Lfm3VlLoader => |model_config, _, _, _| {
    let cfg = MediaConfig::from_json(model_config)?;
    let inputs = ImagePromptProcessor(Box::new(Lfm3Prompt::new(&cfg)));
    Arc::new(MediaProcessor {
        inputs: Arc::new(inputs),
        special_tokens: &[],
        template_action: MessagesAction::Keep,
        image_placeholder: cfg.vision.is_some().then(|| IMAGE.to_string()),
        audio_placeholder: cfg.audio.is_some().then(|| AUDIO.to_string()),
        user_control_tokens: &[],
        prompt_prefix: "",
    })
});
