use super::*;

use crate::step3p5::vision::{self, LM_HEAD, Step3VlConfig, Step3p7Config, StepVl, TEXT};

/// `MultimodalModelLoader` for StepFun Step-3.7-Flash (`Step3p7ForConditionalGeneration`).
pub struct Step3p7Loader;

/// `MultimodalModelLoader` for StepFun Step3-VL-10B (`StepVLForConditionalGeneration`).
pub struct Step3VlLoader;

fn layout(cfg: StepVl) -> ImageTextLayout {
    ImageTextLayout {
        text: TEXT,
        lm_head: LM_HEAD,
        num_layers: cfg.text.num_layers(),
        vocab_size: cfg.text.vocab_size,
        max_position_embeddings: cfg.text.max_position_embeddings,
        tie_word_embeddings: cfg.text.tie_word_embeddings,
        tower_elems: cfg.vision.tower_elems(cfg.text.hidden_size),
        tower_act_elems: cfg.vision.tower_act_elems(),
        layer: Box::new(cfg.text),
    }
}

macro_rules! step_vl_loader {
    ($loader:ty, $config:ty) => {
        impl ImageTextLoader for $loader {
            fn layout(&self, config: &str) -> Result<ImageTextLayout> {
                Ok(layout(<$config>::from_json(config)?.step_vl()?))
            }

            fn config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
                Ok(Box::new(<$config>::from_json(config)?))
            }

            fn load_model(
                &self,
                config: &str,
                vb: ShardedVarBuilder,
                is_gptx: bool,
                normal_loading_metadata: NormalLoadingMetadata,
                attention_mechanism: AttentionImplementation,
            ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
                Ok(Box::new(vision::load(
                    &<$config>::from_json(config)?.step_vl()?,
                    vb,
                    is_gptx,
                    normal_loading_metadata,
                    attention_mechanism,
                )?))
            }
        }
    };
}

step_vl_loader!(Step3p7Loader, Step3p7Config);
step_vl_loader!(Step3VlLoader, Step3VlConfig);
