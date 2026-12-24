use inference_models_qwen::loaders::MuseSparkLoader;
use inference_models_qwen::muse_spark::{MuseSparkConfig, SPECIAL_TOKENS, inputs_processor};

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

processor_factory!(MuseSparkLoader => |model_config, _, preprocessor_config, max_edge| {
    let cfg = MuseSparkConfig::from_json(model_config).expect("Failed to parse Muse Spark config");
    let inputs = inputs_processor(&cfg, &preprocessor_config, max_edge)
        .expect("Failed to create Muse Spark processor");
    media_processor(inputs, SPECIAL_TOKENS, MessagesAction::Keep)
});
