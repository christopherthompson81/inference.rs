use super::*;

use crate::t5::{T5Config, T5EncoderModel, T5ForConditionalGeneration};
use inference_nn::model::EmbeddingModel;

fn t5_model_config(cfg: &T5Config) -> Box<dyn ModelConfigLike> {
    Box::new(ModelConfigMetadata {
        max_seq_len: cfg.max_position_embeddings,
        num_layers: cfg.decoder_layers(),
        hidden_size: cfg.d_model,
        num_kv_heads: cfg.num_heads,
        num_attn_heads: cfg.num_heads,
        sliding_window: None,
        k_head_dim: cfg.d_kv(),
        v_head_dim: cfg.d_kv(),
        kv_cache_layout: inference_nn::paged_attention::KvCacheLayout::Standard,
    })
}

/// `NormalModelLoader` for T5 / FLAN-T5 / mT5 / UMT5 encoder-decoder generation.
pub struct T5Loader;

impl NormalModelLoader for T5Loader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let cfg = T5Config::from_json(config)?;
        Ok(Box::new(T5ForConditionalGeneration::new(
            &cfg,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(T5Config::from_json(config)?))
    }
}

impl IsqModelLoader for T5Loader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[r"^shared\.weight$", r"^lm_head\.weight$"])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^lm_head\.weight$",
            r"(encoder|decoder)\.block\.(\d+)\.layer\.(\d+)\.(SelfAttention|EncDecAttention)\.(q|k|v|o)\.weight$",
            r"(encoder|decoder)\.block\.(\d+)\.layer\.(\d+)\.DenseReluDense\.(wi|wi_0|wi_1|wo)\.weight$",
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for T5Loader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = T5Config::from_json(config)?;
        let ends = standard_non_mapped_size_in_bytes(
            LanguageModelEnds {
                hidden_size: cfg.d_model,
                vocab_size: cfg.vocab_size,
                tie_word_embeddings: cfg.tie_word_embeddings,
            },
            quantization,
            dtype,
            weight_pack_factor,
        )?;
        let inner = cfg.num_heads * cfg.d_kv();
        let ffn_mul = if cfg.is_gated_ffn() { 3 } else { 2 };
        let enc_per = 4 * cfg.d_model * inner + ffn_mul * cfg.d_model * cfg.d_ff;
        Ok(ends + (cfg.num_layers * enc_per) / weight_pack_factor * dtype.size_in_bytes())
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        let cfg = T5Config::from_json(config)?;
        let inner = cfg.num_heads * cfg.d_kv();
        let ffn_mul = if cfg.is_gated_ffn() { 3 } else { 2 };
        // Decoder layers have self-attention + cross-attention + FFN.
        let dec_per = 8 * cfg.d_model * inner + ffn_mul * cfg.d_model * cfg.d_ff;
        let bytes = dec_per / weight_pack_factor * dtype.size_in_bytes();
        Ok(vec![bytes; cfg.decoder_layers()])
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        Ok(t5_model_config(&T5Config::from_json(config)?))
    }
}

/// `EmbeddingModelLoader` for standalone `T5EncoderModel`.
pub struct T5EncoderLoader;

impl EmbeddingModelLoader for T5EncoderLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn EmbeddingModel + Send + Sync>> {
        let cfg = T5Config::from_json(config)?;
        Ok(Box::new(T5EncoderModel::new(
            &cfg,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn has_causal_attention(&self, _config: &str) -> Result<bool> {
        Ok(false)
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(T5Config::from_json(config)?))
    }
}

impl IsqModelLoader for T5EncoderLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[r"^shared\.weight$", r"^encoder\.embed_tokens\.weight$"])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"encoder\.block\.(\d+)\.layer\.0\.SelfAttention\.(q|k|v|o)\.weight$",
            r"encoder\.block\.(\d+)\.layer\.1\.DenseReluDense\.(wi|wi_0|wi_1|wo)\.weight$",
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for T5EncoderLoader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = T5Config::from_json(config)?;
        standard_non_mapped_size_in_bytes(
            LanguageModelEnds {
                hidden_size: cfg.d_model,
                vocab_size: cfg.vocab_size,
                tie_word_embeddings: true,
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
        let cfg = T5Config::from_json(config)?;
        let inner = cfg.num_heads * cfg.d_kv();
        let ffn_mul = if cfg.is_gated_ffn() { 3 } else { 2 };
        let enc_per = 4 * cfg.d_model * inner + ffn_mul * cfg.d_model * cfg.d_ff;
        let bytes = enc_per / weight_pack_factor * dtype.size_in_bytes();
        Ok(vec![bytes; cfg.num_layers])
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        Ok(t5_model_config(&T5Config::from_json(config)?))
    }
}
