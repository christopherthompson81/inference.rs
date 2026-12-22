use super::*;

use crate::lighton_ocr::{LightOnOcrConfig, LightOnOcrModel};

pub struct LightOnOcrLoader;
pub struct LightOnOcrPrefixer;

impl MultimodalPromptPrefixer for LightOnOcrPrefixer {}

impl MultimodalModelLoader for LightOnOcrLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        let cfg = LightOnOcrConfig::from_json(config)?;
        Ok(Box::new(LightOnOcrModel::new(
            &cfg,
            vb,
            false,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(LightOnOcrConfig::from_json(config)?))
    }

    fn supports_paged_attention(&self, _config: &str) -> bool {
        true
    }

    fn modalities(&self, _config: &str) -> Result<Modalities> {
        Ok(Modalities {
            input: vec![SupportedModality::Text, SupportedModality::Vision],
            output: vec![SupportedModality::Text],
        })
    }

    fn prefixer(&self, _config: &str) -> Arc<dyn MultimodalPromptPrefixer> {
        Arc::new(LightOnOcrPrefixer)
    }
}

impl IsqModelLoader for LightOnOcrLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^language_model\.model\.embed_tokens\.weight$",
            r"^language_model\.lm_head\.(weight|bias)$",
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

impl DeviceMappedModelLoader for LightOnOcrLoader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = LightOnOcrConfig::from_json(config)?;
        let tc = &cfg.text_config;
        standard_non_mapped_size_in_bytes(
            LanguageModelEnds {
                hidden_size: tc.hidden_size,
                vocab_size: tc.vocab_size,
                tie_word_embeddings: tc.tie_word_embeddings,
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
        let cfg = LightOnOcrConfig::from_json(config)?;
        let tc = &cfg.text_config;
        let q = tc.num_attention_heads * tc.head_dim();
        let kv = tc.num_key_value_heads * tc.head_dim();
        let attn = tc.hidden_size * (q + 2 * kv) + q * tc.hidden_size;
        let mlp = 3 * tc.hidden_size * tc.intermediate_size;
        let per_layer = (attn + mlp) / weight_pack_factor * dtype.size_in_bytes();
        Ok(vec![per_layer; tc.num_hidden_layers])
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let tc = LightOnOcrConfig::from_json(config)?.text_config;
        Ok(Box::new(ModelConfigMetadata {
            max_seq_len: tc.max_position_embeddings,
            num_layers: tc.num_hidden_layers,
            hidden_size: tc.hidden_size,
            num_kv_heads: tc.num_key_value_heads,
            num_attn_heads: tc.num_attention_heads,
            sliding_window: None,
            k_head_dim: tc.head_dim(),
            v_head_dim: tc.head_dim(),
            kv_cache_layout: inference_nn::paged_attention::KvCacheLayout::Standard,
        }))
    }
}
