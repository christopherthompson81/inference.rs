use super::{cohere::CohereLayers, *};

use inference_nn::media_inputs::preprocessor_config::PreProcessorConfig;

use crate::cohere::{
    Generation,
    inputs_processor::Cohere2ImagePrompt,
    vision::{self, Cohere2VisionConfig, LM_HEAD, TEXT},
};

/// `MultimodalModelLoader` for Command A Vision and Command A Plus (`Cohere2VisionForConditionalGeneration`).
pub struct Cohere2VisionLoader;

impl ImageTextLoader for Cohere2VisionLoader {
    fn layout(&self, config: &str) -> Result<ImageTextLayout> {
        let cfg = Cohere2VisionConfig::from_json(config)?;
        let text = &cfg.text_config;
        Ok(ImageTextLayout {
            text: TEXT,
            lm_head: LM_HEAD,
            num_layers: text.num_hidden_layers,
            vocab_size: text.vocab_size,
            max_position_embeddings: text.max_seq_len(),
            tie_word_embeddings: text.tie_word_embeddings,
            tower_elems: cfg.tower_elems(),
            tower_act_elems: cfg.tower_act_elems(),
            layer: Box::new(CohereLayers {
                cfg: cfg.text_config,
                generation: Generation::Two,
            }),
        })
    }

    fn half_split_rope(&self) -> bool {
        false
    }

    fn longest_image(
        &self,
        config: &str,
        preprocessor: &PreProcessorConfig,
        _max_edge: Option<u32>,
    ) -> Result<Option<usize>> {
        let cfg = Cohere2VisionConfig::from_json(config)?;
        Ok(Some(
            Cohere2ImagePrompt::new(&cfg).longest_image_tokens(preprocessor),
        ))
    }

    fn config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Cohere2VisionConfig::from_json(config)?))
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
            &Cohere2VisionConfig::from_json(config)?,
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
}
