use super::*;

use crate::minicpm::{MiniCpm3Model, MiniCpmConfig, MiniCpmModel};

/// `NormalModelLoader` for OpenBMB MiniCPM 1 / 4 (`MiniCPMForCausalLM`).
pub struct MiniCpmLoader;

impl NormalModelLoader for MiniCpmLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let cfg = MiniCpmConfig::from_json(config)?;
        Ok(Box::new(MiniCpmModel::new(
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
        Ok(Box::new(MiniCpmConfig::from_json(config)?))
    }
}

impl IsqModelLoader for MiniCpmLoader {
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

impl DeviceMappedModelLoader for MiniCpmLoader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = MiniCpmConfig::from_json(config)?;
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
        let cfg = MiniCpmConfig::from_json(config)?;
        let q = cfg.num_attention_heads * cfg.head_dim();
        let kv = cfg.kv_heads() * cfg.head_dim();
        let attn = cfg.hidden_size * (q + 2 * kv) + q * cfg.hidden_size;
        let mlp = 3 * cfg.hidden_size * cfg.intermediate_size;
        let per_layer = (attn + mlp) / weight_pack_factor * dtype.size_in_bytes();
        Ok(vec![per_layer; cfg.num_hidden_layers])
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = MiniCpmConfig::from_json(config)?;
        Ok(Box::new(ModelConfigMetadata {
            max_seq_len: cfg.max_position_embeddings,
            num_layers: cfg.num_hidden_layers,
            hidden_size: cfg.hidden_size,
            num_kv_heads: cfg.kv_heads(),
            num_attn_heads: cfg.num_attention_heads,
            sliding_window: None,
            k_head_dim: cfg.head_dim(),
            v_head_dim: cfg.head_dim(),
            kv_cache_layout: inference_nn::paged_attention::KvCacheLayout::Standard,
        }))
    }
}

/// `NormalModelLoader` for OpenBMB MiniCPM3 (`MiniCPM3ForCausalLM`, MLA + muP + LongRoPE).
pub struct MiniCpm3Loader;

impl NormalModelLoader for MiniCpm3Loader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let cfg = MiniCpmConfig::from_json(config)?;
        Ok(Box::new(MiniCpm3Model::new(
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
        Ok(Box::new(MiniCpmConfig::from_json(config)?))
    }
}

impl IsqModelLoader for MiniCpm3Loader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^model\.embed_tokens\.weight$",
            r"^lm_head\.(weight|bias)$",
        ])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"lm_head\.(weight|bias)$",
            r"layers\.(\d+)\.self_attn\.(q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj|o_proj)\.weight$",
            r"layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$",
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for MiniCpm3Loader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = MiniCpmConfig::from_json(config)?;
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
        let cfg = MiniCpmConfig::from_json(config)?;
        let q_lora = cfg.q_lora_rank.unwrap_or(cfg.hidden_size / 2);
        let kv_lora = cfg.kv_lora_rank.unwrap_or(cfg.hidden_size / 4);
        let nope = cfg.qk_nope_head_dim.unwrap_or(cfg.head_dim() / 2);
        let rope = cfg.qk_rope_head_dim.unwrap_or(cfg.head_dim() / 2);
        let vd = cfg.v_head_dim.unwrap_or(cfg.head_dim());
        let nh = cfg.num_attention_heads;
        let attn = cfg.hidden_size * q_lora
            + q_lora * nh * (nope + rope)
            + cfg.hidden_size * (kv_lora + rope)
            + kv_lora * nh * (nope + vd)
            + nh * vd * cfg.hidden_size;
        let mlp = 3 * cfg.hidden_size * cfg.intermediate_size;
        let per_layer = (attn + mlp) / weight_pack_factor * dtype.size_in_bytes();
        Ok(vec![per_layer; cfg.num_hidden_layers])
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = MiniCpmConfig::from_json(config)?;
        let nope = cfg.qk_nope_head_dim.unwrap_or(cfg.head_dim() / 2);
        let rope = cfg.qk_rope_head_dim.unwrap_or(cfg.head_dim() / 2);
        Ok(Box::new(ModelConfigMetadata {
            max_seq_len: cfg.max_position_embeddings,
            num_layers: cfg.num_hidden_layers,
            hidden_size: cfg.hidden_size,
            num_kv_heads: cfg.num_attention_heads,
            num_attn_heads: cfg.num_attention_heads,
            sliding_window: None,
            k_head_dim: nope + rope,
            v_head_dim: cfg.v_head_dim.unwrap_or(cfg.head_dim()),
            kv_cache_layout: inference_nn::paged_attention::KvCacheLayout::Standard,
        }))
    }
}
