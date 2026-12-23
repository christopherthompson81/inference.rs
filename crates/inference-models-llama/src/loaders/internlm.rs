use super::*;

use crate::internlm::{InternLm2Model, InternLm3Model, InternLmConfig};

fn internlm_layer_sizes(
    cfg: &InternLmConfig,
    dtype: DType,
    weight_pack_factor: inference_quant::PackFactor,
) -> Vec<usize> {
    let q = cfg.num_attention_heads * cfg.head_dim();
    let kv = cfg.kv_heads() * cfg.head_dim();
    let attn = cfg.hidden_size * (q + 2 * kv) + q * cfg.hidden_size;
    let mlp = 3 * cfg.hidden_size * cfg.intermediate_size;
    let per_layer = (attn + mlp) / weight_pack_factor * dtype.size_in_bytes();
    vec![per_layer; cfg.num_hidden_layers]
}

fn internlm_model_config(cfg: &InternLmConfig) -> Box<dyn ModelConfigLike> {
    Box::new(ModelConfigMetadata {
        max_seq_len: cfg.max_position_embeddings,
        num_layers: cfg.num_hidden_layers,
        hidden_size: cfg.hidden_size,
        num_kv_heads: cfg.kv_heads(),
        num_attn_heads: cfg.num_attention_heads,
        sliding_window: None,
        k_head_dim: cfg.head_dim(),
        v_head_dim: cfg.head_dim(),
        kv_cache_layout: inference_nn::paged_attention::KvCacheLayout::Standard,
    })
}

/// `NormalModelLoader` for Shanghai AI Lab InternLM 2 / 2.5 (`InternLM2ForCausalLM`).
pub struct InternLm2Loader;

impl NormalModelLoader for InternLm2Loader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let cfg = InternLmConfig::from_json(config)?;
        Ok(Box::new(InternLm2Model::new(
            &cfg,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn supports_paged_attention(&self, _config: &str) -> Result<bool> {
        Ok(false)
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(InternLmConfig::from_json(config)?))
    }
}

impl IsqModelLoader for InternLm2Loader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^model\.tok_embeddings\.weight$",
            r"^output\.(weight|bias)$",
        ])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"output\.(weight|bias)$",
            r"layers\.(\d+)\.attention\.(wqkv|wo)\.weight$",
            r"layers\.(\d+)\.feed_forward\.(w1|w2|w3)\.weight$",
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for InternLm2Loader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = InternLmConfig::from_json(config)?;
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
        let cfg = InternLmConfig::from_json(config)?;
        Ok(internlm_layer_sizes(&cfg, dtype, weight_pack_factor))
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        Ok(internlm_model_config(&InternLmConfig::from_json(config)?))
    }
}

/// `NormalModelLoader` for Shanghai AI Lab InternLM 3 (`InternLM3ForCausalLM`).
pub struct InternLm3Loader;

impl NormalModelLoader for InternLm3Loader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let cfg = InternLmConfig::from_json(config)?;
        Ok(Box::new(InternLm3Model::new(
            &cfg,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn supports_paged_attention(&self, _config: &str) -> Result<bool> {
        Ok(false)
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(InternLmConfig::from_json(config)?))
    }
}

impl IsqModelLoader for InternLm3Loader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^model\.embed_tokens\.weight$",
            r"^lm_head\.(weight|bias)$",
        ])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"lm_head\.(weight|bias)$",
            r"layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$",
            r"layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$",
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for InternLm3Loader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = InternLmConfig::from_json(config)?;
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
        let cfg = InternLmConfig::from_json(config)?;
        Ok(internlm_layer_sizes(&cfg, dtype, weight_pack_factor))
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        Ok(internlm_model_config(&InternLmConfig::from_json(config)?))
    }
}
