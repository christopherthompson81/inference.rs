use inference_models_qwen::higgs_audio::inputs_processor::{
    AUDIO_TOKEN, HiggsAudioInputsProcessor,
};
use inference_models_qwen::loaders::HiggsAudioLoader;

use super::Config;
use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

processor_factory!(HiggsAudioLoader => |model_config, _, _, _| {
    let cfg = Config::parse(model_config)?;
    media_processor(
        HiggsAudioInputsProcessor::new(&cfg),
        &[AUDIO_TOKEN],
        MessagesAction::FlattenOnlyText,
    )
});
