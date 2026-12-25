use inference_models_ssm::lfm2_audio::{
    Lfm2AudioConfig,
    inputs_processor::{AUDIO_TOKEN, Lfm2AudioInputsProcessor},
};
use inference_models_ssm::loaders::Lfm2AudioLoader;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

processor_factory!(Lfm2AudioLoader => |model_config, _, _, _| {
    let cfg = Lfm2AudioConfig::from_json(model_config)?;
    let inputs = Lfm2AudioInputsProcessor::new(&cfg)?;
    media_processor(inputs, &[AUDIO_TOKEN], MessagesAction::FlattenOnlyText)
});
