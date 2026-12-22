use std::sync::Arc;

use inference_models_qwen::loaders::DotsOcrLoader;

use crate::pipeline::{BasicProcessor, MessagesAction, Processor};

processor_factory!(DotsOcrLoader => |_, _, _, _| {
    let processor: Arc<dyn Processor + Send + Sync> = Arc::new(BasicProcessor);
    let _ = MessagesAction::Keep;
    processor
});
