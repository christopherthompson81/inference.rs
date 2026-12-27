use super::*;
use crate::hy4_flash_vl::{self, Hy4FlashVlConfig};
use crate::loaders::Hy4FlashLoader;

const TEXT_LAYER_INDEX_PATTERN: &str = r"^model\.layers\.(\d+)\.";

/// `MultimodalModelLoader` for Tencent Hy4-flash (`HYV4FlashForConditionalGeneration`).
pub struct Hy4FlashVlLoader;

pub struct Hy4FlashVlPrefixer;

impl MultimodalPromptPrefixer for Hy4FlashVlPrefixer {}

impl MultimodalModelLoader for Hy4FlashVlLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        let cfg = Hy4FlashVlConfig::read(config)?;
        Ok(Box::new(hy4_flash_vl::load(
            &cfg,
            vb,
            self.is_gptx_for(config, &normal_loading_metadata)?,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Hy4FlashVlConfig::read(config)?))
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
            input: vec![SupportedModality::Text, SupportedModality::Vision],
            output: vec![SupportedModality::Text],
        })
    }

    fn prefixer(&self, _config: &str) -> Arc<dyn MultimodalPromptPrefixer> {
        Arc::new(Hy4FlashVlPrefixer)
    }

    fn get_device_for_tensor(
        &self,
        config: &str,
        _mapper: &dyn DeviceMapper,
        _loading_isq: bool,
    ) -> Result<Arc<dyn Fn(String) -> DeviceForLoadTensor + Send + Sync + 'static>> {
        let cfg = Hy4FlashVlConfig::read(config)?;
        layer_indexed_device(TEXT_LAYER_INDEX_PATTERN, cfg.text.num_hidden_layers, false)
    }
}

impl IsqModelLoader for Hy4FlashVlLoader {
    fn promoted_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        Hy4FlashLoader.promoted_isq_predicates(config)
    }

    fn isq_layer_regexes(&self, config: &str) -> Result<Vec<Regex>> {
        Hy4FlashLoader.isq_layer_regexes(config)
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        Hy4FlashLoader.immediate_isq_predicates(config)
    }

    fn isq_layer_regexes_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        Hy4FlashLoader.isq_layer_regexes_moqe(config)
    }

    fn immediate_isq_predicates_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        Hy4FlashLoader.immediate_isq_predicates_moqe(config)
    }
}

impl DeviceMappedModelLoader for Hy4FlashVlLoader {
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
        let cfg = Hy4FlashVlConfig::read(config)?;
        let ps = cfg.vision.patch_size.max(1);
        let ms = cfg.vision.spatial_merge_size.max(1);
        let (w, h) = *max_image_shape;
        let oh = (h / (ps * ms)).max(1);
        let ow = (w / (ps * ms)).max(1);
        let image_tokens = oh * (ow + 1);
        let seq_len = max_seq_len.min(&ATTENTION_CHUNK_SIZE) + image_tokens * max_num_images;
        Ok(max_batch_size
            * cfg
                .text
                .num_attention_heads
                .max(cfg.text.swa_num_attention_heads)
            * seq_len
            * seq_len)
    }

    fn non_mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        let AutoDeviceMapParams::Multimodal { max_batch_size, .. } = params else {
            anyhow::bail!("Expected multimodal AutoDeviceMapParams for this model!")
        };
        let cfg = Hy4FlashVlConfig::read(config)?;
        Ok(max_batch_size * cfg.vision.tower_act_elems())
    }

    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = Hy4FlashVlConfig::read(config)?;
        let text = Hy4FlashLoader.non_mapped_size_in_bytes(
            config,
            dtype,
            weight_pack_factor,
            quantization,
            matformer_config,
        )?;
        Ok(text + cfg.vision.tower_elems(cfg.text.hidden_size) * dtype.size_in_bytes())
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: PackFactor,
        matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        Hy4FlashLoader.layer_sizes_in_bytes(config, dtype, weight_pack_factor, matformer_config)
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        Hy4FlashLoader.num_layers(config)
    }

    fn non_mapped_sub_models(&self) -> Option<Vec<NonMappedSubModel>> {
        Some(vec![NonMappedSubModel::Vision])
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        Hy4FlashLoader.model_config(config)
    }
}
