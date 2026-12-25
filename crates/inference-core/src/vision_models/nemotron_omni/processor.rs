use inference_models_ssm::loaders::NemotronOmniLoader;
use inference_models_ssm::nemotron_omni::inputs_processor::{
    IMAGE_END, IMAGE_START, IMAGE_TOKEN, NemotronOmniInputsProcessor,
};

use super::Config;
use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

processor_factory!(NemotronOmniLoader => |model_config, _, preprocessor_config, _| {
    let cfg = Config::parse(model_config)?;
    let inputs = NemotronOmniInputsProcessor::new(&cfg, preprocessor_config.max_num_tiles)?;
    media_processor(
        inputs,
        &[IMAGE_TOKEN, IMAGE_START, IMAGE_END],
        MessagesAction::KeepIfTemplateWrites(IMAGE_TOKEN),
    )
});
