use std::sync::Arc;

use inference_models_other::loaders::Step3p7Loader;

use crate::pipeline::{BasicProcessor, MessagesAction, Processor};

processor_factory!(Step3p7Loader => |_, _, _, _| {
    let processor: Arc<dyn Processor + Send + Sync> = Arc::new(BasicProcessor);
    let _ = MessagesAction::Keep;
    processor
});
