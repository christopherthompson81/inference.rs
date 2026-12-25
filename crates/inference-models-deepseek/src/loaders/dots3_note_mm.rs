use super::*;

use crate::dots3_note::multimodal::{Dots3NoteMmConfig, LM_HEAD, TEXT, inputs_processor, model};

/// `MultimodalLoader` for dots3-note (`Dots3NoteForCausalLM` with its towers).
pub struct Dots3NoteMmLoader;

impl ImageTextLoader for Dots3NoteMmLoader {
    fn layout(&self, config: &str) -> Result<ImageTextLayout> {
        let cfg = Dots3NoteMmConfig::from_json(config)?;
        let text = &cfg.text;
        Ok(ImageTextLayout {
            text: TEXT,
            lm_head: LM_HEAD,
            num_layers: text.num_hidden_layers,
            vocab_size: text.vocab_size,
            max_position_embeddings: text.max_position_embeddings,
            tie_word_embeddings: text.tie_word_embeddings,
            tower_elems: cfg.tower_elems(),
            tower_act_elems: cfg.tower_act_elems(),
            layer: Box::new(dots3_note::dots3_note_spec(text)),
        })
    }

    fn media(&self, _config: &str) -> Result<Vec<SupportedModality>> {
        Ok(vec![SupportedModality::Vision, SupportedModality::Audio])
    }

    fn longest_image(
        &self,
        config: &str,
        preprocessor: &PreProcessorConfig,
        max_edge: Option<u32>,
    ) -> Result<Option<usize>> {
        let cfg = Dots3NoteMmConfig::from_json(config)?;
        let processor = inputs_processor(&cfg, preprocessor, max_edge);
        Ok(Some(processor.longest_image_tokens(preprocessor)))
    }

    fn config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Dots3NoteMmConfig::from_json(config)?))
    }

    fn load_model(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        Ok(Box::new(model(
            &Dots3NoteMmConfig::from_json(config)?,
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
}
