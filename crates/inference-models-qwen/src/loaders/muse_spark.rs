use super::*;

use crate::muse_spark::{
    LM_HEAD, MAX_IMAGE_TOKENS, MAX_VIDEO_FRAMES, MuseSparkConfig, TEXT, VIDEO_FPS,
    inputs_processor, model,
};

/// `MultimodalLoader` for Muse Spark (`MuseSparkForConditionalGeneration`).
pub struct MuseSparkLoader;

impl ImageTextLoader for MuseSparkLoader {
    fn layout(&self, config: &str) -> Result<ImageTextLayout> {
        let cfg = MuseSparkConfig::from_json(config)?;
        let spec = cfg.text.decoder_spec()?;
        let vision = &cfg.vision.vision_config;
        let audio_elems = cfg.audio.as_ref().map_or(0, |audio| audio.elems());
        let patches = MAX_IMAGE_TOKENS * vision.merge_size.pow(2);
        Ok(ImageTextLayout {
            text: TEXT,
            lm_head: LM_HEAD,
            num_layers: spec.num_layers(),
            vocab_size: spec.vocab_size,
            max_position_embeddings: spec.max_position_embeddings,
            tie_word_embeddings: spec.tie_word_embeddings,
            tower_elems: cfg.vision.vision_elems() + audio_elems,
            // a layer's stream and its widest feed-forward
            tower_act_elems: patches * (vision.hidden_size + vision.intermediate_size),
            layer: Box::new(spec),
        })
    }

    fn longest_image(
        &self,
        config: &str,
        preprocessor: &PreProcessorConfig,
        max_edge: Option<u32>,
    ) -> Result<Option<usize>> {
        let cfg = MuseSparkConfig::from_json(config)?;
        let processor = inputs_processor(&cfg, preprocessor, max_edge)?;
        Ok(processor.longest_image_tokens(preprocessor))
    }

    fn config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(MuseSparkConfig::from_json(config)?))
    }

    fn media(&self, config: &str) -> Result<Vec<SupportedModality>> {
        let mut media = vec![SupportedModality::Vision, SupportedModality::Video];
        if MuseSparkConfig::from_json(config)?.audio.is_some() {
            media.push(SupportedModality::Audio);
        }
        Ok(media)
    }

    fn frame_sampling(&self, config: &str) -> VideoFrameSampling {
        MuseSparkConfig::from_json(config).map_or_else(
            |_| VideoFrameSampling::default(),
            |cfg| VideoFrameSampling::Stepped {
                fps: VIDEO_FPS,
                step: cfg.vision.vision_config.patch_temporal,
                max_frames: MAX_VIDEO_FRAMES,
            },
        )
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
            &MuseSparkConfig::from_json(config)?,
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
}
