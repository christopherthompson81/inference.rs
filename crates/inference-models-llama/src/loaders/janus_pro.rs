use super::*;

use crate::janus_pro::{self, JanusProConfig, LM_HEAD, TEXT};

/// `MultimodalLoader` for Janus Pro (`JanusForConditionalGeneration`).
pub struct JanusProLoader;

impl ImageTextLoader for JanusProLoader {
    fn layout(&self, config: &str) -> Result<ImageTextLayout> {
        let cfg = JanusProConfig::from_json(config)?;
        let (text, vision) = (&cfg.text_config, &cfg.vision_config);
        Ok(ImageTextLayout {
            text: TEXT,
            lm_head: LM_HEAD,
            layer: Box::new(super::idefics3::decoder_shape(text)),
            num_layers: text.num_hidden_layers,
            vocab_size: text.vocab_size,
            max_position_embeddings: text.max_position_embeddings,
            tie_word_embeddings: text.tie_word_embeddings,
            tower_elems: vision.weight_elems(),
            tower_act_elems: vision.num_patches() * vision.intermediate_size(),
        })
    }

    fn config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(JanusProConfig::from_json(config)?))
    }

    fn load_model(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        Ok(Box::new(janus_pro::load(
            &JanusProConfig::from_json(config)?,
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
}
