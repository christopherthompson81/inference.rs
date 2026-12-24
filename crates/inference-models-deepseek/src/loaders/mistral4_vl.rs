use super::*;

use crate::mistral4::{
    MistralSmall4Config,
    vl::{self, LM_HEAD, TEXT},
};

/// `MultimodalLoader` for Mistral Small 4 (`Mistral3ForConditionalGeneration` with `text_config.model_type == "mistral4"`).
pub struct MistralSmall4Loader;

impl ImageTextLoader for MistralSmall4Loader {
    fn layout(&self, config: &str) -> Result<ImageTextLayout> {
        let cfg = MistralSmall4Config::from_json(config)?;
        let (text, vision) = (&cfg.text_config, &cfg.vision_config);
        Ok(ImageTextLayout {
            text: TEXT,
            lm_head: LM_HEAD,
            num_layers: text.num_hidden_layers,
            vocab_size: text.vocab_size,
            max_position_embeddings: text.max_position_embeddings,
            tie_word_embeddings: text.tie_word_embeddings,
            tower_elems: vision.weight_elems() + cfg.projector().weight_elems(),
            tower_act_elems: vision.max_act_elems(),
            layer: Box::new(mistral4::spec(text)),
        })
    }

    fn config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(MistralSmall4Config::from_json(config)?))
    }

    fn load_model(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        Ok(Box::new(vl::load(
            &MistralSmall4Config::from_json(config)?,
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
}
