use super::*;

use crate::glm5v::{Config, Glm5vModel};
use crate::kimi_vl::preprocess::KIMI_K25_IN_PATCH_LIMIT;

const TEXT_LAYER_INDEX_PATTERN: &str = r"^(?:language_model\.)?model\.layers\.(\d+)\.";
const CHAT_TEMPLATE: &str = include_str!("../glm5v/chat_template.jinja");

/// `MultimodalLoader` for GLM-5V (`Glm5vForConditionalGeneration`).
pub struct Glm5vLoader;

pub struct Glm5vPrefixer;

impl MultimodalPromptPrefixer for Glm5vPrefixer {}

fn max_image_patches(cfg: &Config, max_image_shape: (usize, usize)) -> usize {
    let ps = cfg.vision_config.patch_size.max(1);
    let (img_w, img_h) = max_image_shape;
    ((img_w / ps).max(1) * (img_h / ps).max(1)).min(KIMI_K25_IN_PATCH_LIMIT)
}

fn max_image_tokens(cfg: &Config, max_image_shape: (usize, usize)) -> usize {
    let (kh, kw) = cfg.merge_kernel_size();
    max_image_patches(cfg, max_image_shape) / (kh * kw)
}

impl MultimodalModelLoader for Glm5vLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        let cfg = Config::from_json(config)?;
        Ok(Box::new(Glm5vModel::new(
            &cfg,
            vb,
            self.is_gptx_for(config, &normal_loading_metadata)?,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Config::from_json(config)?))
    }

    fn supports_paged_attention(&self, _config: &str) -> bool {
        true
    }

    fn supports_prefix_cacher(&self, _config: &str) -> bool {
        true
    }

    fn supports_encoder_cache(&self, _config: &str) -> bool {
        true
    }

    fn modalities(&self, _config: &str) -> Result<Modalities> {
        Ok(Modalities {
            input: vec![
                SupportedModality::Text,
                SupportedModality::Vision,
                SupportedModality::Video,
            ],
            output: vec![SupportedModality::Text],
        })
    }

    fn video_frame_sampling(
        &self,
        _config: &str,
        _processor: &PreProcessorConfig,
    ) -> VideoFrameSampling {
        crate::glm5v::inputs_processor::SAMPLING
    }

    fn prefixer(&self, _config: &str) -> Arc<dyn MultimodalPromptPrefixer> {
        Arc::new(Glm5vPrefixer)
    }

    fn default_chat_template(&self, _config: &str) -> Option<String> {
        Some(CHAT_TEMPLATE.to_string())
    }

    fn get_device_for_tensor(
        &self,
        config: &str,
        _mapper: &dyn DeviceMapper,
        loading_isq: bool,
    ) -> Result<Arc<dyn Fn(String) -> DeviceForLoadTensor + Send + Sync + 'static>> {
        let cfg = Config::from_json(config)?;
        layer_indexed_device(
            TEXT_LAYER_INDEX_PATTERN,
            cfg.text_config.num_hidden_layers,
            loading_isq,
        )
    }
}

impl IsqModelLoader for Glm5vLoader {
    fn promoted_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        GlmMoeDsaLoader.promoted_isq_predicates(config)
    }

    fn isq_layer_regexes(&self, config: &str) -> Result<Vec<Regex>> {
        let cfg = Config::from_json(config)?;
        GlmMoeDsaLoader::spec_from_cfg(&cfg.effective_text_config()).isq_layer_regexes()
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }

    fn isq_layer_regexes_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        GlmMoeDsaLoader.isq_layer_regexes_moqe(config)
    }

    fn immediate_isq_predicates_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes_moqe(config)
    }
}

impl DeviceMappedModelLoader for Glm5vLoader {
    fn mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        let AutoDeviceMapParams::Multimodal {
            max_seq_len,
            max_batch_size,
            max_image_shape,
            max_num_images,
            ..
        } = params
        else {
            anyhow::bail!("Expected multimodal AutoDeviceMapParams for this model!")
        };
        let cfg = Config::from_json(config)?;
        let image_tokens = max_image_tokens(&cfg, *max_image_shape);
        let seq_len = max_seq_len.min(&ATTENTION_CHUNK_SIZE) + image_tokens * max_num_images;
        Ok(max_batch_size * cfg.text_config.num_attention_heads * seq_len * seq_len)
    }

    fn non_mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        let AutoDeviceMapParams::Multimodal {
            max_batch_size,
            max_image_shape,
            ..
        } = params
        else {
            anyhow::bail!("Expected multimodal AutoDeviceMapParams for this model!")
        };
        let cfg = Config::from_json(config)?;
        let v = cfg.moonvit_config();
        let patches = max_image_patches(&cfg, *max_image_shape);
        Ok(max_batch_size * patches * (v.intermediate_size + 4 * v.hidden_size))
    }

    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = Config::from_json(config)?;
        let text = GlmMoeDsaLoader::spec_from_cfg(&cfg.effective_text_config())
            .non_mapped_size_in_bytes(dtype, weight_pack_factor, quantization)?;
        let v = cfg.moonvit_config();
        let vision_elems =
            v.encoder_weight_elems() + v.projector_weight_elems(cfg.text_config.hidden_size);
        Ok(text + vision_elems * dtype.size_in_bytes())
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        let cfg = Config::from_json(config)?;
        Ok(GlmMoeDsaLoader::spec_from_cfg(&cfg.effective_text_config())
            .layer_sizes_in_bytes(dtype, weight_pack_factor))
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        let cfg = Config::from_json(config)?;
        Ok(cfg.text_config.num_hidden_layers)
    }

    fn non_mapped_sub_models(&self) -> Option<Vec<NonMappedSubModel>> {
        Some(vec![NonMappedSubModel::Vision])
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = Config::from_json(config)?;
        Ok(GlmMoeDsaLoader::spec_from_cfg(&cfg.effective_text_config()).model_config())
    }
}
