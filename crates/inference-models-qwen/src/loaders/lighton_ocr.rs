use super::*;

use crate::lighton_ocr::{self, LM_HEAD, LightOnOcrConfig, TEXT};

/// `MultimodalLoader` for LightOnOCR (`LightOnOCRForConditionalGeneration`).
pub struct LightOnOcrLoader;

impl ImageTextLoader for LightOnOcrLoader {
    fn layout(&self, config: &str) -> Result<ImageTextLayout> {
        let cfg = LightOnOcrConfig::from_json(config)?;
        let (text, vision) = (&cfg.text_config, &cfg.vision_config);
        let merger = (vision.hidden_size * cfg.spatial_merge_size).pow(2);
        let projector = merger + (vision.hidden_size + text.hidden_size) * text.hidden_size;
        Ok(ImageTextLayout {
            text: TEXT,
            lm_head: LM_HEAD,
            layer: Box::new(DecoderLayerShape {
                hidden_size: text.hidden_size,
                num_attention_heads: text.num_attention_heads,
                num_key_value_heads: text.num_key_value_heads,
                head_dim: text.head_dim(),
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
            tie_word_embeddings: text.tie_word_embeddings,
            tower_elems: vision.weight_elems() + projector,
            // the feed-forward's gate and up projections outgrow the rest
            tower_act_elems: 2 * vision.max_patches() * vision.intermediate_size,
        })
    }

    fn config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(LightOnOcrConfig::from_json(config)?))
    }

    fn load_model(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        Ok(Box::new(lighton_ocr::load(
            &LightOnOcrConfig::from_json(config)?,
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
}
