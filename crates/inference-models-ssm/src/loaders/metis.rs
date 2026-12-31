use super::*;
use crate::metis::{MetisConfig, MetisModel};

pub struct MetisLoader;

impl NormalModelLoader for MetisLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        Ok(Box::new(MetisModel::new(
            &MetisConfig::from_json(config)?,
            vb,
            self.is_gptx_for(config, &normal_loading_metadata)?,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(MetisConfig::from_json(config)?))
    }

    fn supports_paged_attention(&self, _config: &str) -> Result<bool> {
        Ok(true)
    }
}

impl IsqModelLoader for MetisLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[r"^embedding\.weight$"])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^lm_head\.weight$",
            r"layers\.(\d+)\.mixer\.(qkv|out)\.weight$",
            r"layers\.(\d+)\.mixer\.impl\.mixer\.(in_proj|out_proj)\.weight$",
            r"layers\.(\d+)\.moe\.(latent_down|latent_up)\.weight$",
            r"layers\.(\d+)\.moe\.shared_expert\.(gate_proj|up_proj|down)\.weight$",
            r"layers\.(\d+)\.moe\.local_experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$",
        ])
    }

    fn isq_layer_regexes_moqe(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"layers\.(\d+)\.moe\.local_experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$",
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for MetisLoader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = MetisConfig::from_json(config)?;
        standard_non_mapped_size_in_bytes(
            LanguageModelEnds {
                hidden_size: cfg.hidden_size,
                vocab_size: cfg.vocab_size,
                tie_word_embeddings: cfg.tie_word_embeddings,
            },
            quantization,
            dtype,
            weight_pack_factor,
        )
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        Ok(MetisConfig::from_json(config)?.layer_sizes_in_bytes(dtype, weight_pack_factor))
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(MetisConfig::from_json(config)?.slots())
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        Ok(Box::new(MetisConfig::from_json(config)?.cache_config()))
    }
}
