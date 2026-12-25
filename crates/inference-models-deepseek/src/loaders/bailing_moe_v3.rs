use super::kda_mla::{
    LING_ISQ, LING_MOQE, LING_PROMOTED, isq_patterns, layer_sizes, non_mapped_size, paged_config,
};
use super::*;

use crate::bailing_moe_v3_vl::{
    BailingMoeV3VlConfig, BailingMoeV3VlModel,
    inputs_processor::{MAX_PIXELS, VIDEO_SAMPLING},
};
use crate::kda_mla::KdaMlaSpec;

const TEXT_LAYER_INDEX_PATTERN: &str = r"^model\.layers\.(\d+)\.";

/// `MultimodalLoader` for Ling 3.0 VL (`BailingMoeV3VLForConditionalGeneration`).
pub struct BailingMoeV3VlLoader;

pub struct BailingMoeV3VlPrefixer;

impl MultimodalPromptPrefixer for BailingMoeV3VlPrefixer {}

fn text_spec(config: &str) -> Result<KdaMlaSpec> {
    Ok(BailingMoeV3VlConfig::from_json(config)?.text().spec()?)
}

impl MultimodalModelLoader for BailingMoeV3VlLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        Ok(Box::new(BailingMoeV3VlModel::new(
            &BailingMoeV3VlConfig::from_json(config)?,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(BailingMoeV3VlConfig::from_json(config)?))
    }

    fn supports_paged_attention(&self, _config: &str) -> bool {
        true
    }

    fn supports_encoder_cache(&self, _config: &str) -> bool {
        true
    }

    fn supports_prefix_cacher(&self, _config: &str) -> bool {
        true
    }

    fn prefixer(&self, _config: &str) -> Arc<dyn MultimodalPromptPrefixer> {
        Arc::new(BailingMoeV3VlPrefixer)
    }

    fn video_frame_sampling(
        &self,
        _config: &str,
        _processor: &PreProcessorConfig,
    ) -> VideoFrameSampling {
        VIDEO_SAMPLING
    }

    fn modalities(&self, config: &str) -> Result<Modalities> {
        let mut input = vec![SupportedModality::Text, SupportedModality::Vision];
        if BailingMoeV3VlConfig::from_json(config)?
            .video_token_id
            .is_some()
        {
            input.push(SupportedModality::Video);
        }
        Ok(Modalities {
            input,
            output: vec![SupportedModality::Text],
        })
    }

    fn get_device_for_tensor(
        &self,
        config: &str,
        _mapper: &dyn DeviceMapper,
        loading_isq: bool,
    ) -> Result<Arc<dyn Fn(String) -> DeviceForLoadTensor + Send + Sync + 'static>> {
        layer_indexed_device(
            TEXT_LAYER_INDEX_PATTERN,
            self.num_layers(config)?,
            loading_isq,
        )
    }
}

impl IsqModelLoader for BailingMoeV3VlLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&LING_PROMOTED)
    }
    fn isq_layer_regexes(&self, config: &str) -> Result<Vec<Regex>> {
        isq_patterns(&LING_ISQ, &text_spec(config)?)
    }
    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
    fn isq_layer_regexes_moqe(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&LING_MOQE)
    }
    fn immediate_isq_predicates_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes_moqe(config)
    }
}

impl DeviceMappedModelLoader for BailingMoeV3VlLoader {
    fn non_mapped_max_act_size_elems(
        &self,
        config: &str,
        _params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        // images are encoded one at a time
        let vision = BailingMoeV3VlConfig::from_json(config)?.vision_config;
        let patches = MAX_PIXELS / vision.patch_size.pow(2);
        Ok(2 * patches * vision.intermediate_size)
    }

    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let tower = BailingMoeV3VlConfig::from_json(config)?.vision();
        let text = non_mapped_size(&text_spec(config)?, dtype, weight_pack_factor, quantization)?;
        Ok(text + tower.weight_elems() * dtype.size_in_bytes())
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        Ok(layer_sizes(&text_spec(config)?, dtype, weight_pack_factor))
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(BailingMoeV3VlConfig::from_json(config)?
            .text_config
            .num_hidden_layers)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        Ok(paged_config(&text_spec(config)?))
    }

    fn non_mapped_sub_models(&self) -> Option<Vec<NonMappedSubModel>> {
        Some(vec![NonMappedSubModel::Vision])
    }
}
