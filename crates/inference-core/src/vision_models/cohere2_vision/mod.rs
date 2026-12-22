use std::sync::Arc;

use inference_models_other::loaders::Cohere2VisionLoader;

use crate::pipeline::{BasicProcessor, MessagesAction, Processor};

processor_factory!(Cohere2VisionLoader => |_, _, _, _| {
    let processor: Arc<dyn Processor + Send + Sync> = Arc::new(BasicProcessor);
    let _ = MessagesAction::Keep;
    processor
});
