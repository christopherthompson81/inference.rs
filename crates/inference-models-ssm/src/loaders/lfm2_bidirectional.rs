use super::*;

use crate::lfm2_bidirectional::{Lfm2BidirectionalConfig, Lfm2BidirectionalModel};
use inference_nn::model::EmbeddingModel;

/// `EmbeddingModelLoader` for bidirectional LFM2 encoders & embedders
/// (`Lfm2BidirectionalModel`, `Lfm2BidirectionalForMaskedLM`).
pub struct Lfm2BidirectionalLoader;

impl EmbeddingModelLoader for Lfm2BidirectionalLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn EmbeddingModel + Send + Sync>> {
        let cfg = Lfm2BidirectionalConfig::from_json(config)?;
        Ok(Box::new(Lfm2BidirectionalModel::new(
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
        Ok(Box::new(Lfm2BidirectionalConfig::from_json(config)?))
    }
}

impl IsqModelLoader for Lfm2BidirectionalLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[r"(model|lfm2)\.embed_tokens\.weight$"])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|out_proj)\.weight$",
            r"layers\.(\d+)\.conv\.(in_proj|out_proj)\.weight$",
            r"layers\.(\d+)\.feed_forward\.(w1|w2|w3)\.weight$",
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for Lfm2BidirectionalLoader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = Lfm2BidirectionalConfig::from_json(config)?;
        standard_non_mapped_size_in_bytes(
            LanguageModelEnds {
                hidden_size: cfg.hidden_size,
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
        let cfg = Lfm2BidirectionalConfig::from_json(config)?;
        let mut sizes = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let mixer = if cfg.is_conv_layer(i) {
                4 * cfg.hidden_size * cfg.hidden_size
            } else {
                let q = cfg.num_attention_heads * cfg.head_dim();
                let kv = cfg.kv_heads() * cfg.head_dim();
                cfg.hidden_size * (q + 2 * kv) + q * cfg.hidden_size
            };
            let mlp = 3 * cfg.hidden_size * cfg.intermediate_size;
            sizes.push((mixer + mlp) / weight_pack_factor * dtype.size_in_bytes());
        }
        Ok(sizes)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = Lfm2BidirectionalConfig::from_json(config)?;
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
