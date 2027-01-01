use inference_models_qwen::loaders::MiniCpmOLoader;
use inference_models_qwen::minicpmo::config::{MiniCpmO5Config, is_minicpmo_v5};
use inference_models_qwen::minicpmo::inputs_processor::{
    DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_SLICE_END_TOKEN,
    DEFAULT_SLICE_START_TOKEN, DEFAULT_UNK_TOKEN, MiniCpmOImageProcessor,
};
use inference_models_qwen::minicpmo::v5_processor::{MiniCpmO5InputsProcessor, V5_SPECIAL_TOKENS};

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

const SPECIAL_TOKENS: &[&str] = &[
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IM_END_TOKEN,
    DEFAULT_SLICE_START_TOKEN,
    DEFAULT_SLICE_END_TOKEN,
    DEFAULT_UNK_TOKEN,
];

processor_factory!(MiniCpmOLoader => |model_config, _, preprocessor_config, _| {
    if is_minicpmo_v5(model_config) {
        let cfg: MiniCpmO5Config = serde_json::from_str(model_config)?;
        let inputs = MiniCpmO5InputsProcessor::new(cfg, preprocessor_config);
        media_processor(inputs, V5_SPECIAL_TOKENS, MessagesAction::Keep)
    } else {
        let inputs = MiniCpmOImageProcessor::new(preprocessor_config);
        media_processor(inputs, SPECIAL_TOKENS, MessagesAction::FlattenOnlyText)
    }
});
