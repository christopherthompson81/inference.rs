use std::sync::Arc;

use inference_models_deepseek::loaders::YoutuVlLoader;

use crate::pipeline::{BasicProcessor, MessagesAction, Processor};

processor_factory!(YoutuVlLoader => |_, _, _, _| {
    let processor: Arc<dyn Processor + Send + Sync> = Arc::new(BasicProcessor);
    let _ = MessagesAction::Keep;
    processor
});
