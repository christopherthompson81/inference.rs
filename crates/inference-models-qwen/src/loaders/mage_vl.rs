use super::*;

use crate::mage_vl::{
    self, FLAT_TEXT, LM_HEAD, MageVlConfig, TEXT,
    inputs_processor::{FRAMES, MAX_PIXELS, MageVlImagePrompt},
};

/// `MultimodalLoader` for Mage-VL and LLaVA-OneVision-2 (`MageVLForConditionalGeneration`).
pub struct MageVlLoader;

impl ImageTextLoader for MageVlLoader {
    fn layout(&self, config: &str) -> Result<ImageTextLayout> {
        let cfg = MageVlConfig::from_json(config)?;
        let (text, vision) = (&cfg.text_config, &cfg.vision_config);
        let max_pixels = cfg.max_pixels.unwrap_or(MAX_PIXELS);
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
            tie_word_embeddings: cfg.is_tied(),
            tower_elems: vision.weight_elems(),
            tower_act_elems: max_pixels / vision.patch_size.pow(2) * vision.intermediate_size,
        })
    }

    fn other_text(&self) -> Option<&'static str> {
        Some(FLAT_TEXT)
    }

    fn media(&self, _config: &str) -> Result<Vec<SupportedModality>> {
        Ok(vec![SupportedModality::Vision, SupportedModality::Video])
    }

    fn frame_sampling(&self, _config: &str) -> VideoFrameSampling {
        FRAMES
    }

    fn longest_image(
        &self,
        config: &str,
        preprocessor: &PreProcessorConfig,
        _max_edge: Option<u32>,
    ) -> Result<Option<usize>> {
        let prompt = MageVlImagePrompt::new(&MageVlConfig::from_json(config)?);
        Ok(Some(prompt.longest_image_tokens(preprocessor)))
    }

    fn config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(MageVlConfig::from_json(config)?))
    }

    fn load_model(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        Ok(Box::new(mage_vl::load(
            &MageVlConfig::from_json(config)?,
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
}
