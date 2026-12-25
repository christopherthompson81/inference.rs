use super::*;

use inference_nn::media_inputs::{
    preprocessor_config::PreProcessorConfig, video::VideoFrameSampling,
};

use crate::mimo_v2::multimodal::{LM_HEAD, MimoV2MmConfig, TEXT, inputs_processor, model};

/// `MultimodalLoader` for MiMo V2.5 and V2.6 (`MiMoV2ForCausalLM` with a vision tower).
pub struct MimoV2MmLoader;

impl ImageTextLoader for MimoV2MmLoader {
    fn layout(&self, config: &str) -> Result<ImageTextLayout> {
        let cfg = MimoV2MmConfig::from_json(config)?;
        let spec = cfg.text.decoder_spec()?;
        let vision = &cfg.media.vision_config;
        Ok(ImageTextLayout {
            text: TEXT,
            lm_head: LM_HEAD,
            num_layers: spec.num_layers(),
            vocab_size: spec.vocab_size,
            max_position_embeddings: spec.max_position_embeddings,
            tie_word_embeddings: spec.tie_word_embeddings,
            tower_elems: cfg.tower_elems(),
            tower_act_elems: vision.tower_act_elems(cfg.media.processor_config.image_max_pixels),
            layer: Box::new(spec),
        })
    }

    fn longest_image(
        &self,
        config: &str,
        preprocessor: &PreProcessorConfig,
        max_edge: Option<u32>,
    ) -> Result<Option<usize>> {
        let cfg = MimoV2MmConfig::from_json(config)?;
        let processor = inputs_processor(&cfg, max_edge);
        Ok(Some(processor.longest_image_tokens(preprocessor)))
    }

    fn config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(MimoV2MmConfig::from_json(config)?))
    }

    fn media(&self, config: &str) -> Result<Vec<SupportedModality>> {
        let mut media = vec![SupportedModality::Vision, SupportedModality::Video];
        if MimoV2MmConfig::from_json(config)?.hearing().is_some() {
            media.push(SupportedModality::Audio);
        }
        Ok(media)
    }

    fn frame_sampling(&self, config: &str) -> VideoFrameSampling {
        MimoV2MmConfig::from_json(config).map_or_else(
            |_| VideoFrameSampling::default(),
            |cfg| VideoFrameSampling::Fps {
                fps: cfg.media.processor_config.fps,
                min_frames: 1,
                max_frames: cfg.media.processor_config.max_frames,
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
            &MimoV2MmConfig::from_json(config)?,
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
}
