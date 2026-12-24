use super::*;

use crate::hunyuan_vl::{self, HunyuanVlConfig, LM_HEAD, TEXT};

/// `MultimodalModelLoader` for HunyuanVL and HunyuanOCR (`HunYuanVLForConditionalGeneration`).
pub struct HunYuanVLLoader;

impl ImageTextLoader for HunYuanVLLoader {
    fn layout(&self, config: &str) -> Result<ImageTextLayout> {
        let cfg = HunyuanVlConfig::read(config)?;
        Ok(ImageTextLayout {
            text: TEXT,
            lm_head: LM_HEAD,
            num_layers: cfg.text.num_layers(),
            vocab_size: cfg.text.vocab_size,
            max_position_embeddings: cfg.text.max_position_embeddings,
            tie_word_embeddings: cfg.text.tie_word_embeddings,
            tower_elems: cfg.vision.tower_elems(cfg.text.hidden_size),
            tower_act_elems: cfg.vision.tower_act_elems(),
            layer: Box::new(cfg.text),
        })
    }

    fn config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(HunyuanVlConfig::read(config)?))
    }

    fn load_model(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        Ok(Box::new(hunyuan_vl::load(
            &HunyuanVlConfig::read(config)?,
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
}
