use super::*;

use crate::kimi_k3_vl::{Config, KimiK3VlModel, inputs_processor::KIMI_K3_IN_PATCH_LIMIT};
use crate::prompts;

const TEXT_LAYER_INDEX_PATTERN: &str = r"^(?:language_model\.)?model\.layers\.(\d+)\.";

/// `MultimodalLoader` for Kimi-K3 (`KimiK3ForConditionalGeneration`).
pub struct KimiK3VlLoader;

pub struct KimiK3VlPrefixer;

impl MultimodalPromptPrefixer for KimiK3VlPrefixer {}

fn max_image_patches(cfg: &Config, max_image_shape: (usize, usize)) -> usize {
    let ps = cfg.vision_config.patch_size.max(1);
    let (img_w, img_h) = max_image_shape;
    ((img_w / ps).max(1) * (img_h / ps).max(1)).min(KIMI_K3_IN_PATCH_LIMIT)
}

fn max_image_tokens(cfg: &Config, max_image_shape: (usize, usize)) -> usize {
    let (kh, kw) = cfg.merge_kernel_size();
    max_image_patches(cfg, max_image_shape) / (kh * kw)
}

impl MultimodalModelLoader for KimiK3VlLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        let cfg = Config::from_json(config)?;
        Ok(Box::new(KimiK3VlModel::new(
            &cfg,
            vb,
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
            input: vec![SupportedModality::Text, SupportedModality::Vision],
            output: vec![SupportedModality::Text],
        })
    }

    fn prefixer(&self, _config: &str) -> Arc<dyn MultimodalPromptPrefixer> {
        Arc::new(KimiK3VlPrefixer)
    }

    fn default_chat_template(&self, _config: &str) -> Option<String> {
        Some(prompts::KIMI_K3.to_string())
    }
    fn encoder_chat_template(&self, _config: &str, source: &str) -> Option<String> {
        prompts::kimi_k3_for(source)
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

impl IsqModelLoader for KimiK3VlLoader {
    fn promoted_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        KimiK3Loader.promoted_isq_predicates(config)
    }

    fn isq_layer_regexes(&self, config: &str) -> Result<Vec<Regex>> {
        KimiK3Loader.isq_layer_regexes(config)
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        KimiK3Loader.immediate_isq_predicates(config)
    }

    fn isq_layer_regexes_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        KimiK3Loader.isq_layer_regexes_moqe(config)
    }

    fn immediate_isq_predicates_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        KimiK3Loader.immediate_isq_predicates_moqe(config)
    }
}

impl DeviceMappedModelLoader for KimiK3VlLoader {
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
        matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = Config::from_json(config)?;
        let text = KimiK3Loader.non_mapped_size_in_bytes(
            config,
            dtype,
            weight_pack_factor,
            quantization,
            matformer_config,
        )?;
        let v = cfg.moonvit_config();
        let proj_elems = if cfg.vision_config.mm_projector_type == "patchmerger" {
            v.projector_weight_elems(cfg.text_config.hidden_size)
        } else {
            v.projector_v2_weight_elems(cfg.text_config.hidden_size)
        };
        Ok(text + (v.encoder_weight_elems() + proj_elems) * dtype.size_in_bytes())
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        KimiK3Loader.layer_sizes_in_bytes(config, dtype, weight_pack_factor, matformer_config)
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        KimiK3Loader.num_layers(config)
    }

    fn non_mapped_sub_models(&self) -> Option<Vec<NonMappedSubModel>> {
        Some(vec![NonMappedSubModel::Vision])
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        KimiK3Loader.model_config(config)
    }
}
