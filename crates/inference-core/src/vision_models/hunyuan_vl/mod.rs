use std::sync::Arc;

use inference_models_other::loaders::HunYuanVLLoader;

use crate::pipeline::{BasicProcessor, MessagesAction, Processor};

processor_factory!(HunYuanVLLoader => |_, _, _, _| {
    let processor: Arc<dyn Processor + Send + Sync> = Arc::new(BasicProcessor);
    let _ = MessagesAction::Keep;
    processor
});
