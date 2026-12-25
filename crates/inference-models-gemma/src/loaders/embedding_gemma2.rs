use super::*;

use super::gemma4::towers_size_in_bytes;
use crate::embedding_gemma2::{
    EmbeddingGemma2Config, EmbeddingGemma2Model, EmbeddingGemma2Processor, MAX_TOKENS,
};
use inference_nn::embedding::media::EmbeddingMediaProcessor;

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
            self.is_gptx(config)?,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn has_causal_attention(&self, _config: &str) -> Result<bool> {
        Ok(false)
    }

    fn state_width(&self, config: &str) -> Result<usize> {
        Ok(EmbeddingGemma2Config::from_json(config)?
            .text_config
            .embedding_dim)
    }

    fn media_processor(
        &self,
        config: &str,
        preprocessor: &dyn Fn() -> Result<PreProcessorConfig>,
    ) -> Result<Option<Arc<dyn EmbeddingMediaProcessor>>> {
        let cfg = EmbeddingGemma2Config::from_json(config)?;
        if cfg.vision_config.is_none() && cfg.audio_config.is_none() {
            return Ok(None);
        }
        let processor = EmbeddingGemma2Processor::new(cfg, &preprocessor()?)?;
        Ok(Some(Arc::new(processor)))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(EmbeddingGemma2Config::from_json(config)?))
    }
}

impl IsqModelLoader for EmbeddingGemma2Loader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^language_model\.embed_tokens\.weight$",
            r"^language_model\.embedding_projection\.weight$",
        ])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^language_model\.layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$",
            r"^language_model\.layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$",
            r"^language_model\.layers\.(\d+)\.ple_block\.(per_layer_input_gate|per_layer_projection)\.weight$",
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
        let per_layer = tc.num_hidden_layers * tc.hidden_size_per_layer_input;
        let proj = tc.hidden_size * (tc.embedding_dim + per_layer);
        let towers = towers_size_in_bytes(
            cfg.vision_config.as_ref(),
            cfg.audio_config.as_ref(),
            false,
            tc.hidden_size,
            dtype,
        );
        Ok(ends + proj / weight_pack_factor * dtype.size_in_bytes() + towers)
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
            let shape = tc.layer_shape(i);
            let (nkv, hd) = (shape.num_key_value_heads, shape.head_dim);
            let attn = tc.hidden_size * ((nq + 2 * nkv) * hd) + nq * hd * tc.hidden_size;
            let mlp = 3 * tc.hidden_size * tc.intermediate_size;
            let per_layer = 2 * tc.hidden_size * tc.hidden_size_per_layer_input;
            sizes.push((attn + mlp + per_layer) / weight_pack_factor * dtype.size_in_bytes());
        }
        Ok(sizes)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let tc = &EmbeddingGemma2Config::from_json(config)?.text_config;
        Ok(Box::new(ModelConfigMetadata {
            max_seq_len: tc.max_position_embeddings.min(MAX_TOKENS),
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
