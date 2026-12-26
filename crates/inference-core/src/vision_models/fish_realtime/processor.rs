use inference_models_qwen::fish_realtime::inputs_processor::{
    AUDIO_TOKEN, FishRealtimeInputsProcessor,
};
use inference_models_qwen::loaders::FishRealtimeLoader;

use super::FishRealtimeConfig;
use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

processor_factory!(FishRealtimeLoader => |model_config, _, _, _| {
    let cfg = FishRealtimeConfig::parse(model_config)?;
    media_processor(
        FishRealtimeInputsProcessor::new(&cfg),
        &[AUDIO_TOKEN],
        MessagesAction::FlattenOnlyText,
    )
});
