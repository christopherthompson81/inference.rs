use super::*;

use crate::embedding_gemma2::{EmbeddingGemma2Config, EmbeddingGemma2Model};

/// `EmbeddingModelLoader` for Google EmbeddingGemma 2 (`EmbeddingGemma2Model`).
pub struct EmbeddingGemma2Loader;

impl EmbeddingModelLoader for EmbeddingGemma2Loader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn EmbeddingModel + Send + Sync>> {
        let cfg = EmbeddingGemma2Config::from_json(config)?;
        Ok(Box::new(EmbeddingGemma2Model::new(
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
        Ok(Box::new(EmbeddingGemma2Config::from_json(config)?))
    }
}

impl IsqModelLoader for EmbeddingGemma2Loader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[r"^embed_tokens\.weight$", r"^embedding_proj\.weight$"])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$",
            r"layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$",
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for EmbeddingGemma2Loader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = EmbeddingGemma2Config::from_json(config)?;
        let tc = &cfg.text_config;
        let ends = standard_non_mapped_size_in_bytes(
            LanguageModelEnds {
                hidden_size: tc.hidden_size,
                vocab_size: tc.vocab_size,
                tie_word_embeddings: true,
            },
            quantization,
            dtype,
            weight_pack_factor,
        )?;
        let proj = tc.hidden_size * tc.output_dim();
        Ok(ends + proj / weight_pack_factor * dtype.size_in_bytes())
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        let tc = &EmbeddingGemma2Config::from_json(config)?.text_config;
        let mut sizes = Vec::with_capacity(tc.num_hidden_layers);
        for i in 0..tc.num_hidden_layers {
            let nq = tc.num_attention_heads;
            let nkv = tc.kv_heads_for_layer(i);
            let hd = tc.head_dim_for_layer(i);
            let attn = tc.hidden_size * ((nq + 2 * nkv) * hd) + nq * hd * tc.hidden_size;
            let mlp = 3 * tc.hidden_size * tc.intermediate_size;
            sizes.push((attn + mlp) / weight_pack_factor * dtype.size_in_bytes());
        }
        Ok(sizes)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let tc = &EmbeddingGemma2Config::from_json(config)?.text_config;
        Ok(Box::new(ModelConfigMetadata {
            max_seq_len: tc.max_position_embeddings,
            num_layers: tc.num_hidden_layers,
            hidden_size: tc.hidden_size,
            num_kv_heads: tc.num_key_value_heads,
            num_attn_heads: tc.num_attention_heads,
            sliding_window: Some(tc.sliding_window),
            k_head_dim: tc.head_dim,
            v_head_dim: tc.head_dim,
            kv_cache_layout: inference_nn::paged_attention::KvCacheLayout::Standard,
        }))
    }
}
