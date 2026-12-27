use std::sync::Arc;

use inference_models_llama::idefics3::inputs_processor::Idefics3ImageProcessor;
use inference_models_llama::loaders::Idefics3Loader;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::MediaProcessor;

const DEFAULT_IMAGE_SEQ_LEN: usize = 169;
const SPECIAL_TOKENS: &[&str] = &["<fake_token_around_image>", "<image>", "<end_of_utterance>"];

/// The docling models' instructions are written with these: what to convert, and where on the page to look.
const TASK_TOKENS: &[&str] = &["<formula>", "<code>", "<otsl>", "<chart>", "<loc_"];

processor_factory!(Idefics3Loader => |_, processor_config, _, max_edge| {
    let image_seq_len = processor_config.unwrap_or_default().image_seq_len;
    let inputs =
        Idefics3ImageProcessor::new(max_edge, image_seq_len.unwrap_or(DEFAULT_IMAGE_SEQ_LEN));
    Arc::new(MediaProcessor {
        inputs: Arc::new(inputs),
        special_tokens: SPECIAL_TOKENS,
        template_action: MessagesAction::Keep,
        image_placeholder: None,
        audio_placeholder: None,
        user_control_tokens: TASK_TOKENS,
        prompt_prefix: "",
    })
});
