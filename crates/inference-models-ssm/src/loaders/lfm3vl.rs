use inference_nn::decoder::ModuleNames;
use inference_nn::loaders::{ImageTextLayout, ImageTextLoader, TextLayerShape};
use inference_nn::media_inputs::{
    preprocessor_config::PreProcessorConfig, video::VideoFrameSampling,
};

use super::*;
use crate::lfm2;
use crate::lfm3_audio::AudioConfig;
use crate::lfm3_vl::{
    Config, Lfm3VlModel, MediaConfig,
    inputs_processor::{Lfm3ImagePrompt, OMNI_VIDEO_SAMPLING, VIDEO_SAMPLING},
};

impl TextLayerShape for lfm2::Config {
    fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    fn elems(&self, weight_pack_factor: inference_quant::PackFactor) -> usize {
        self.layer_elems(0, weight_pack_factor)
    }

    fn layer_elems(&self, layer: usize, weight_pack_factor: inference_quant::PackFactor) -> usize {
        self.layer_bytes(layer, DType::U8, weight_pack_factor)
    }

    fn layer_bytes(
        &self,
        layer: usize,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
    ) -> usize {
        self.layer_sizes_in_bytes(dtype, weight_pack_factor)[layer]
    }

    fn module_names(&self) -> ModuleNames {
        ModuleNames::HF
    }

    fn projections(&self) -> Vec<String> {
        vec![
            r"self_attn\.(q_proj|k_proj|v_proj|o_proj|gate_proj)".to_string(),
            r"conv\.(in_proj|out_proj)".to_string(),
            r"feed_forward\.(w1|w2|w3)".to_string(),
        ]
    }

    fn model_config(&self, _num_layers: usize, _max_seq_len: usize) -> ModelConfigMetadata {
        self.base_config()
    }

    fn paged_config(&self, _num_layers: usize, _max_seq_len: usize) -> Box<dyn ModelConfigLike> {
        Box::new(lfm2::Config::paged_config(self, self.base_config()))
    }
}

// the longest clip the encoder's activations are budgeted for, in its frames of 10 ms
const MAX_CLIP_FRAMES: usize = 30 * 100;

/// `MultimodalLoader` for LFM3-VL, LFM3-Audio and LFM3-Omni (`Lfm3VlForConditionalGeneration` and so on).
pub struct Lfm3VlLoader;

impl ImageTextLoader for Lfm3VlLoader {
    fn layout(&self, config: &str) -> Result<ImageTextLayout> {
        let cfg = MediaConfig::from_json(config)?;
        // the feed-forward's gate and values, of an image encoded alone
        let sees = |vision: &Config| {
            let pixels = Lfm3ImagePrompt::new(vision, cfg.model())
                .most_pixels(&PreProcessorConfig::default());
            let vision = &vision.vision_config;
            2 * pixels / vision.patch_size.pow(2) * vision.intermediate_size
        };
        // the first convolution's output, at half the mel's rate and bins
        let hears =
            |audio: &AudioConfig| audio.encoder.channels * audio.encoder.mels * MAX_CLIP_FRAMES / 4;
        let (vision, audio) = (cfg.vision.as_ref(), cfg.audio.as_ref());
        let text = cfg.text().clone();
        Ok(ImageTextLayout {
            text: cfg.text_name(),
            lm_head: "lm_head",
            num_layers: text.num_hidden_layers,
            vocab_size: text.vocab_size,
            max_position_embeddings: text.max_position_embeddings,
            tie_word_embeddings: text.tie_word_embeddings(),
            tower_elems: vision.map_or(0, Config::tower_elems) + cfg.audio_elems()?,
            tower_act_elems: vision.map_or(0, sees).max(audio.map_or(0, hears)),
            layer: Box::new(text),
        })
    }

    fn media(&self, config: &str) -> Result<Vec<SupportedModality>> {
        let cfg = MediaConfig::from_json(config)?;
        let mut media = Vec::new();
        if cfg.vision.is_some() {
            media.extend([SupportedModality::Vision, SupportedModality::Video]);
        }
        if cfg.audio.is_some() {
            media.push(SupportedModality::Audio);
        }
        Ok(media)
    }

    fn frame_sampling(&self, config: &str) -> VideoFrameSampling {
        match MediaConfig::from_json(config) {
            Ok(cfg) if cfg.audio.is_some() => OMNI_VIDEO_SAMPLING,
            _ => VIDEO_SAMPLING,
        }
    }

    fn longest_image(
        &self,
        config: &str,
        preprocessor: &PreProcessorConfig,
        _max_edge: Option<u32>,
    ) -> Result<Option<usize>> {
        let cfg = MediaConfig::from_json(config)?;
        let prompt = (cfg.vision.as_ref()).map(|vision| Lfm3ImagePrompt::new(vision, cfg.model()));
        Ok(prompt.map(|prompt| prompt.longest_image_tokens(preprocessor)))
    }

    fn config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(MediaConfig::from_json(config)?))
    }

    fn load_model(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        Ok(Box::new(Lfm3VlModel::new(
            &MediaConfig::from_json(config)?,
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
}
