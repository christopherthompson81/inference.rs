use super::deepseek_family::*;
use super::*;
use crate::glm_loop::{GlmLoopConfig, GlmLoopModel};
use crate::loaders::GlmMoeDsaLoader;

/// `NormalLoader` for GLM-5.4 (`GlmLoopForConditionalGeneration` / `glm-loop`).
pub struct GlmLoopLoader;

impl NormalModelLoader for GlmLoopLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let cfg = GlmLoopConfig::from_json(config)?;
        Ok(Box::new(GlmLoopModel::new(
            &cfg,
            vb,
            self.is_gptx_for(config, &normal_loading_metadata)?,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(GlmLoopConfig::from_json(config)?))
    }
}

impl GlmLoopLoader {
    fn spec(config: &str) -> Result<FamilyLoaderSpec> {
        let cfg = GlmLoopConfig::from_json(config)?;
        Ok(GlmMoeDsaLoader::spec_from_cfg(&cfg.text))
    }
}

impl IsqModelLoader for GlmLoopLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        FamilyLoaderSpec::promoted_isq_predicates()
    }

    fn isq_layer_regexes(&self, config: &str) -> Result<Vec<Regex>> {
        Self::spec(config)?.isq_layer_regexes()
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }

    fn isq_layer_regexes_moqe(&self, _config: &str) -> Result<Vec<Regex>> {
        FamilyLoaderSpec::isq_layer_regexes_moqe()
    }

    fn immediate_isq_predicates_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes_moqe(config)
    }
}

impl DeviceMappedModelLoader for GlmLoopLoader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        Self::spec(config)?.non_mapped_size_in_bytes(dtype, weight_pack_factor, quantization)
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        Ok(Self::spec(config)?.layer_sizes_in_bytes(dtype, weight_pack_factor))
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(GlmLoopConfig::from_json(config)?.text.num_hidden_layers)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = GlmLoopConfig::from_json(config)?;
        let spec = GlmMoeDsaLoader::spec_from_cfg(&cfg.text);
        let mut metadata = spec.metadata();
        metadata.num_layers = cfg.total_kv_layers();
        let base: Arc<dyn ModelConfigLike + Send + Sync> = Arc::new(metadata);
        if let AttentionSizing::Mla {
            dsa: Some(dsa),
            dsa_full_layers,
            ..
        } = &spec.attention
        {
            let full_count = (0..cfg.text.num_hidden_layers)
                .filter(|&i| dsa_full_layers.get(i).copied().unwrap_or(true))
                .count();
            if full_count > 0 {
                return Ok(Box::new(
                    inference_nn::paged_attention::AuxiliaryPagedKvCacheConfig::new(
                        base,
                        dsa.auxiliary_paged_layers(full_count),
                    ),
                ));
            }
        }
        Ok(Box::new(spec.metadata()))
    }
}
