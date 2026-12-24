use super::*;

use crate::llada::LladaConfig;

/// `NormalModelLoader` for LLaDA masked-diffusion text model (`LLaDAModelLM`).
pub struct LladaLoader;

impl NormalModelLoader for LladaLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let cfg = LladaConfig::from_json(config)?;
        let is_gptx = self.is_gptx_for(config, &normal_loading_metadata)?;
        Ok(Box::new(crate::llada::load(
            &cfg,
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(LladaConfig::from_json(config)?))
    }
}

impl IsqModelLoader for LladaLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^model\.transformer\.wte\.weight$",
            r"^model\.transformer\.ff_out\.(weight|bias)$",
        ])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"transformer\.ff_out\.(weight|bias)$",
            r"blocks\.(\d+)\.(q_proj|k_proj|v_proj|attn_out|ff_proj|up_proj|ff_out)\.(weight|bias)$",
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for LladaLoader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = LladaConfig::from_json(config)?;
        standard_non_mapped_size_in_bytes(
            LanguageModelEnds {
                hidden_size: cfg.d_model,
                vocab_size: cfg.vocab_size(),
                tie_word_embeddings: cfg.weight_tying,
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
        let cfg = LladaConfig::from_json(config)?;
        let q = cfg.n_heads * cfg.head_dim();
        let kv = cfg.n_kv_heads() * cfg.head_dim();
        let attn = cfg.d_model * (q + 2 * kv) + q * cfg.d_model;
        let mlp = 3 * cfg.d_model * cfg.mlp_hidden_size();
        let per_layer = (attn + mlp) / weight_pack_factor * dtype.size_in_bytes();
        Ok(vec![per_layer; cfg.n_layers])
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = LladaConfig::from_json(config)?;
        Ok(Box::new(ModelConfigMetadata {
            max_seq_len: cfg.max_sequence_length,
            num_layers: cfg.n_layers,
            hidden_size: cfg.d_model,
            num_kv_heads: cfg.n_kv_heads(),
            num_attn_heads: cfg.n_heads,
            sliding_window: None,
            k_head_dim: cfg.head_dim(),
            v_head_dim: cfg.head_dim(),
            kv_cache_layout: inference_nn::paged_attention::KvCacheLayout::Standard,
        }))
    }
}
