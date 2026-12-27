use std::sync::Arc;

use inference_models_qwen::loaders::{Exaone4_5Loader, Qwen2_5VLLoader, Qwen2VLLoader};
use inference_models_qwen::qwen2vl::inputs_processor::{
    IMAGE_PAD, PLACEHOLDER, Qwen2VLImageProcessor, VIDEO_PAD,
};

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::{MediaProcessor, media_processor};

const SPECIAL_TOKENS: &[&str] = &[IMAGE_PAD, VIDEO_PAD, PLACEHOLDER];

/// Qwen-VL's tokens for a place in an image, which a user may write to point at one; they open and close no turn.
pub(crate) const GROUNDING_TOKENS: &[&str] = &[
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
];

processor_factory!(Qwen2VLLoader, Qwen2_5VLLoader => |_, _, _, max_edge| {
    Arc::new(MediaProcessor {
        inputs: Arc::new(Qwen2VLImageProcessor::new(max_edge)),
        special_tokens: SPECIAL_TOKENS,
        template_action: MessagesAction::FlattenOnlyText,
        image_placeholder: None,
        audio_placeholder: None,
        user_control_tokens: GROUNDING_TOKENS,
        prompt_prefix: "",
    })
});

processor_factory!(Exaone4_5Loader => |_, _, _, max_edge| {
    let inputs = Qwen2VLImageProcessor::exaone4_5(max_edge);
    media_processor(inputs, SPECIAL_TOKENS, MessagesAction::FlattenOnlyText)
});
