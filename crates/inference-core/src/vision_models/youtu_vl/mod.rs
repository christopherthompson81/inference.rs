use inference_models_deepseek::{
    loaders::YoutuVlLoader,
    youtu_vl::{YoutuVlConfig, inputs_processor::YoutuImagePrompt},
};
use inference_nn::media_inputs::image_prompt::ImagePromptProcessor;

use crate::pipeline::MessagesAction;
use crate::vision_models::media_host::media_processor;

processor_factory!(YoutuVlLoader => |model_config, _, _, _| {
    let cfg = YoutuVlConfig::from_json(model_config).expect("Failed to parse Youtu-VL config");
    let prompt = YoutuImagePrompt::new(&cfg);
    media_processor(ImagePromptProcessor(Box::new(prompt)), &[], MessagesAction::Keep)
});
