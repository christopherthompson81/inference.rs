use super::*;

use crate::sensenova_u1::{self, LM_HEAD, SenseNovaU1Config, TEXT, inputs_processor::IMAGE_TOKEN};

/// `MultimodalLoader` for SenseNova U1 (`NEOChatModel`).
pub struct SenseNovaU1Loader;

impl ImageTextLoader for SenseNovaU1Loader {
    fn layout(&self, config: &str) -> Result<ImageTextLayout> {
        let cfg = SenseNovaU1Config::from_json(config)?;
        let (text, vision) = (&cfg.llm_config, &cfg.vision_config);
        let patches = vision.num_channels * vision.patch_size.pow(2) + 1;
        let cells = (vision.hidden_size * sensenova_u1::MERGE.pow(2) + 1) * text.hidden_size;
        Ok(ImageTextLayout {
            text: TEXT,
            lm_head: LM_HEAD,
            layer: Box::new(DecoderLayerShape {
                hidden_size: text.hidden_size,
                num_attention_heads: text.num_attention_heads,
                num_key_value_heads: text.num_key_value_heads,
                head_dim: text.head_dim,
                qkv_bias: false,
                o_bias: false,
                qk_norm: true,
                norms: 2,
                mlp: MlpShape::Gated {
                    intermediate_size: text.intermediate_size,
                },
            }),
            num_layers: text.num_hidden_layers,
            vocab_size: text.vocab_size,
            max_position_embeddings: text.max_position_embeddings,
            tie_word_embeddings: cfg.tie_word_embeddings,
            tower_elems: patches * vision.hidden_size + cells,
            // the rotation's copies of every patch
            tower_act_elems: 4 * vision.hidden_size * sensenova_u1::inputs_processor::MAX_PIXELS
                / vision.patch_size.pow(2),
        })
    }

    fn image_text(&self) -> Option<&'static str> {
        Some(IMAGE_TOKEN)
    }

    fn config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(SenseNovaU1Config::from_json(config)?))
    }

    fn load_model(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        Ok(Box::new(sensenova_u1::load(
            &SenseNovaU1Config::from_json(config)?,
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
}
