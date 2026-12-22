use std::sync::Arc;

use inference_models_deepseek::loaders::BailingMoeV3VlLoader;

use crate::pipeline::{BasicProcessor, MessagesAction, Processor};

processor_factory!(BailingMoeV3VlLoader => |_, _, _, _| {
    let processor: Arc<dyn Processor + Send + Sync> = Arc::new(BasicProcessor);
    let _ = MessagesAction::Keep;
    processor
});
