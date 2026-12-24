use super::*;

use crate::sarashina2_vision::{self, LM_HEAD, Sarashina2VisionConfig, TEXT};

// the published processor's largest image
const MAX_PATCHES: usize = 5184;

/// `MultimodalLoader` for Sarashina2-Vision (`Sarashina2VisionForCausalLM`).
pub struct Sarashina2VisionLoader;

impl ImageTextLoader for Sarashina2VisionLoader {
    fn layout(&self, config: &str) -> Result<ImageTextLayout> {
        let cfg = Sarashina2VisionConfig::from_json(config)?;
        let (text, vision) = (cfg.text_config.llama(), &cfg.vision_config);
        Ok(ImageTextLayout {
            text: TEXT,
            lm_head: LM_HEAD,
            layer: Box::new(super::idefics3::decoder_shape(&text)),
            num_layers: text.num_hidden_layers,
            vocab_size: text.vocab_size,
            max_position_embeddings: text.max_position_embeddings,
            tie_word_embeddings: text.tie_word_embeddings,
            tower_elems: vision.weight_elems() + 2 * vision.hidden_size,
            tower_act_elems: MAX_PATCHES * vision.intermediate_size(),
        })
    }

    fn config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Sarashina2VisionConfig::from_json(config)?))
    }

    fn load_model(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        Ok(Box::new(sarashina2_vision::load(
            &Sarashina2VisionConfig::from_json(config)?,
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
}
