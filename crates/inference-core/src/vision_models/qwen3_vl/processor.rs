use std::sync::Arc;

use inference_models_qwen::loaders::{
    Qwen3_5Loader, Qwen3_5MoeLoader, Qwen3VLLoader, Qwen3VLMoELoader,
};
use inference_models_qwen::qwen2vl::inputs_processor::{
    IMAGE_PAD, PLACEHOLDER, VIDEO_PAD, VISION_END, VISION_START,
};
use inference_models_qwen::qwen3_vl::inputs_processor::Qwen3VLImageProcessor;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::{MediaProcessor, media_processor_with_placeholder};
use crate::vision_models::qwen2vl::processor::GROUNDING_TOKENS;

const SPECIAL_TOKENS: &[&str] = &[IMAGE_PAD, VIDEO_PAD, PLACEHOLDER];

/// One image as the chat template writes it, which the inputs processor expands to the image's pads.
fn image_placeholder() -> Option<String> {
    Some(format!("{VISION_START}{IMAGE_PAD}{VISION_END}"))
}

processor_factory!(Qwen3VLLoader, Qwen3VLMoELoader => |_, _, _, max_edge| {
    Arc::new(MediaProcessor {
        inputs: Arc::new(Qwen3VLImageProcessor::new(max_edge)),
        special_tokens: SPECIAL_TOKENS,
        template_action: MessagesAction::Keep,
        image_placeholder: image_placeholder(),
        audio_placeholder: None,
        user_control_tokens: GROUNDING_TOKENS,
        prompt_prefix: "",
    })
});

processor_factory!(Qwen3_5Loader, Qwen3_5MoeLoader => |_, _, _, max_edge| {
    let inputs = Qwen3VLImageProcessor::new(max_edge);
    media_processor_with_placeholder(inputs, SPECIAL_TOKENS, MessagesAction::Keep, image_placeholder())
});

#[cfg(test)]
mod tests {
    use inference_models_qwen::loaders::{Qwen2_5VLLoader, Qwen2VLLoader};

    use super::*;
    use crate::pipeline::MultimodalProcessorFactory;

    #[test]
    fn only_qwen_vl_takes_grounding_tokens_from_messages() {
        let allowed = |loader: &dyn MultimodalProcessorFactory| {
            let processor = loader
                .get_processor("{}", None, Default::default(), None)
                .unwrap();
            processor.user_control_tokens().to_vec()
        };
        let vl: [&dyn MultimodalProcessorFactory; 4] = [
            &Qwen2VLLoader,
            &Qwen2_5VLLoader,
            &Qwen3VLLoader,
            &Qwen3VLMoELoader,
        ];
        for loader in vl {
            assert_eq!(allowed(loader), GROUNDING_TOKENS);
        }
        assert!(allowed(&Qwen3_5Loader).is_empty());
        assert!(
            !GROUNDING_TOKENS
                .iter()
                .any(|token| token.contains("im_") || SPECIAL_TOKENS.contains(token))
        );
    }
}
