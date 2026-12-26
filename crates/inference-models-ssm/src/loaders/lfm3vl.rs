use inference_nn::decoder::ModuleNames;
use inference_nn::loaders::{ImageTextLayout, ImageTextLoader, TextLayerShape};
use inference_nn::media_inputs::{
    preprocessor_config::PreProcessorConfig, video::VideoFrameSampling,
};

use super::*;
use crate::lfm2;
use crate::lfm3_vl::{
    Config, Lfm3VlModel, TEXT,
    inputs_processor::{Lfm3ImagePrompt, VIDEO_SAMPLING},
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

/// `MultimodalLoader` for LFM3-VL (`Lfm3VlForConditionalGeneration`).
pub struct Lfm3VlLoader;

impl ImageTextLoader for Lfm3VlLoader {
    fn layout(&self, config: &str) -> Result<ImageTextLayout> {
        let cfg = Config::from_json(config)?;
        let vision = &cfg.vision_config;
        let patches = Lfm3ImagePrompt::new(&cfg).most_pixels(&PreProcessorConfig::default())
            / vision.patch_size.pow(2);
        Ok(ImageTextLayout {
            text: TEXT,
            lm_head: "lm_head",
            num_layers: cfg.text_config.num_hidden_layers,
            vocab_size: cfg.text_config.vocab_size,
            max_position_embeddings: cfg.text_config.max_position_embeddings,
            tie_word_embeddings: cfg.text_config.tie_word_embeddings(),
            tower_elems: cfg.tower_elems(),
            // the feed-forward's gate and values, of an image encoded alone
            tower_act_elems: 2 * patches * vision.intermediate_size,
            layer: Box::new(cfg.text_config),
        })
    }

    fn media(&self, _config: &str) -> Result<Vec<SupportedModality>> {
        Ok(vec![SupportedModality::Vision, SupportedModality::Video])
    }

    fn frame_sampling(&self, _config: &str) -> VideoFrameSampling {
        VIDEO_SAMPLING
    }

    fn longest_image(
        &self,
        config: &str,
        preprocessor: &PreProcessorConfig,
        _max_edge: Option<u32>,
    ) -> Result<Option<usize>> {
        let prompt = Lfm3ImagePrompt::new(&Config::from_json(config)?);
        Ok(Some(prompt.longest_image_tokens(preprocessor)))
    }

    fn config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Config::from_json(config)?))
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
            &Config::from_json(config)?,
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
}
