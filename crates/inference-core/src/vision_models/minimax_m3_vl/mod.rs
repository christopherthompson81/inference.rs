use inference_models_other::loaders::MinimaxM3VlLoader;
use inference_models_other::minimax_m3_vl::{Config, inputs_processor::MinimaxM3VlInputsProcessor};

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor_with_placeholder;

const MINIMAX_M3_SPECIAL_TOKENS: &[&str] = &[
    "]<]start of image[>[",
    "]<]image[>[",
    "]<]end of image[>[",
    "]<]video[>[",
];
const MINIMAX_M3_IMAGE_PLACEHOLDER: &str = "]<]image[>[";

processor_factory!(MinimaxM3VlLoader => |model_config, _, _, _| {
    let cfg = Config::from_json(model_config).expect("Failed to parse MiniMax-M3 VL config");
    media_processor_with_placeholder(
        MinimaxM3VlInputsProcessor::new(cfg),
        MINIMAX_M3_SPECIAL_TOKENS,
        MessagesAction::Keep,
        Some(MINIMAX_M3_IMAGE_PLACEHOLDER.to_string()),
    )
});
