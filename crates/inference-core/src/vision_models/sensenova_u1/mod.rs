use std::sync::Arc;

use inference_models_qwen::loaders::SenseNovaU1Loader;

use crate::pipeline::{BasicProcessor, MessagesAction, Processor};

processor_factory!(SenseNovaU1Loader => |_, _, _, _| {
    let processor: Arc<dyn Processor + Send + Sync> = Arc::new(BasicProcessor);
    let _ = MessagesAction::Keep;
    processor
});
