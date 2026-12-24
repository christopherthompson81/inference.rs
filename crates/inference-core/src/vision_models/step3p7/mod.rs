use inference_models_other::{
    loaders::{Step3VlLoader, Step3p7Loader},
    step3p5::{
        inputs_processor::StepImagePrompt,
        vision::{Step3VlConfig, Step3p7Config},
    },
};
use inference_nn::media_inputs::image_prompt::ImagePromptProcessor;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

macro_rules! step_vl_processor {
    ($loader:ty, $config:ty) => {
        processor_factory!($loader => |model_config, _, _, _| {
            let cfg = <$config>::from_json(model_config)
                .expect("Failed to parse the Step vision config")
                .step_vl()
                .expect("The loader checked the Step vision config");
            let prompt = StepImagePrompt::new(&cfg);
            media_processor(ImagePromptProcessor(Box::new(prompt)), &[], MessagesAction::Keep)
        });
    };
}

step_vl_processor!(Step3p7Loader, Step3p7Config);
step_vl_processor!(Step3VlLoader, Step3VlConfig);
