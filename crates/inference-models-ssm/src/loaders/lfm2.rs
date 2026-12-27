use super::*;

/// `NormalLoader` for an LFM2 or LFM3 hybrid attention/short-conv model.
pub struct Lfm2Loader;

impl NormalModelLoader for Lfm2Loader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let cfg = crate::lfm2::Config::from_json(config)?;

        Ok(Box::new(crate::lfm2::Model::new(
            &cfg,
            vb,
            self.is_gptx_for(config, &normal_loading_metadata)?,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        let cfg = crate::lfm2::Config::from_json(config)?;
        Ok(Box::new(cfg))
    }
    fn supports_paged_attention(&self, _config: &str) -> Result<bool> {
        Ok(true)
    }
}

impl IsqModelLoader for Lfm2Loader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^model\.embed_tokens\.weight$",
            r"^lm_head\.(weight|bias)$",
        ])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"lm_head\.(weight|bias)$",
            r"layers\.(\d+)\.self_attn\.q_proj\.(weight|bias)$",
            r"layers\.(\d+)\.self_attn\.k_proj\.(weight|bias)$",
            r"layers\.(\d+)\.self_attn\.v_proj\.(weight|bias)$",
            r"layers\.(\d+)\.self_attn\.(out_proj|o_proj)\.(weight|bias)$",
            r"layers\.(\d+)\.self_attn\.gate_proj\.weight$",
            r"layers\.(\d+)\.conv\.in_proj\.(weight|bias)$",
            r"layers\.(\d+)\.conv\.out_proj\.(weight|bias)$",
            r"layers\.(\d+)\.feed_forward\.w1\.(weight|bias)$",
            r"layers\.(\d+)\.feed_forward\.w2\.(weight|bias)$",
            r"layers\.(\d+)\.feed_forward\.w3\.(weight|bias)$",
            r"layers\.(\d+)\.feed_forward\.experts\.(\d+)\.w1\.(weight|bias)$",
            r"layers\.(\d+)\.feed_forward\.experts\.(\d+)\.w2\.(weight|bias)$",
            r"layers\.(\d+)\.feed_forward\.experts\.(\d+)\.w3\.(weight|bias)$",
            r"layers\.(\d+)\.feed_forward\.experts\.(gate_proj|up_proj|down_proj)\.weight$",
        ])
    }
    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
    fn isq_layer_regexes_moqe(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"layers\.(\d+)\.feed_forward\.experts\.(\d+)\.w1\.(weight|bias)$",
            r"layers\.(\d+)\.feed_forward\.experts\.(\d+)\.w2\.(weight|bias)$",
            r"layers\.(\d+)\.feed_forward\.experts\.(\d+)\.w3\.(weight|bias)$",
            r"layers\.(\d+)\.feed_forward\.experts\.(gate_proj|up_proj|down_proj)\.weight$",
        ])
    }
    fn immediate_isq_predicates_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes_moqe(config)
    }
}

impl DeviceMappedModelLoader for Lfm2Loader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = crate::lfm2::Config::from_json(config)?;
        standard_non_mapped_size_in_bytes(
            LanguageModelEnds {
                hidden_size: cfg.hidden_size,
                vocab_size: cfg.vocab_size,
                tie_word_embeddings: cfg.tie_word_embeddings(),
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
        let cfg = crate::lfm2::Config::from_json(config)?;
        Ok(cfg.layer_sizes_in_bytes(dtype, weight_pack_factor))
    }
    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = crate::lfm2::Config::from_json(config)?;
        Ok(Box::new(cfg.paged_config(cfg.base_config())))
    }
}
