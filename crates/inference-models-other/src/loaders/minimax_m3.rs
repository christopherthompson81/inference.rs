use super::*;

use crate::minimax_m3::Config;

/// `NormalLoader` for the MiniMax-M3 text model.
pub struct MinimaxM3Loader;

const EXPERT_REGEXES: [&str; 2] = [
    r"layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.(w1|w2|w3|gate_proj|up_proj|down_proj)\.(weight|bias)$",
    r"layers\.(\d+)\.block_sparse_moe\.experts\.(gate_up_proj|gate_proj|up_proj|down_proj)(\.weight)?$",
];
const LAYER_REGEXES: [&str; 4] = [
    r"lm_head\.(weight|bias)$",
    r"layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj|index_q_proj|index_k_proj)\.(weight|bias)$",
    r"layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.(weight|bias)$",
    r"layers\.(\d+)\.block_sparse_moe\.shared_experts\.(gate_proj|up_proj|down_proj)\.(weight|bias)$",
];
const PROMOTED_REGEXES: [&str; 2] = [
    r"^(language_model\.)?model\.embed_tokens\.weight$",
    r"^(language_model\.)?lm_head\.(weight|bias)$",
];

fn metadata(cfg: &Config) -> ModelConfigMetadata {
    let text = cfg.text();
    ModelConfigMetadata {
        max_seq_len: text.max_position_embeddings,
        num_layers: text.num_hidden_layers,
        hidden_size: text.hidden_size,
        num_kv_heads: text.num_key_value_heads,
        num_attn_heads: text.num_attention_heads,
        sliding_window: None,
        k_head_dim: text.head_dim(),
        v_head_dim: text.head_dim(),
        kv_cache_layout: inference_nn::paged_attention::KvCacheLayout::Standard,
    }
}

impl NormalModelLoader for MinimaxM3Loader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let cfg = Config::from_json(config)?;
        Ok(Box::new(crate::minimax_m3::Model::new(
            &cfg,
            vb,
            self.is_gptx_for(config, &normal_loading_metadata)?,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Config::from_json(config)?))
    }
}

impl IsqModelLoader for MinimaxM3Loader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&PROMOTED_REGEXES)
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        let mut regexes = LAYER_REGEXES.to_vec();
        regexes.extend(EXPERT_REGEXES);
        isq_regexes(&regexes)
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }

    fn immediate_isq_predicates_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes_moqe(config)
    }

    fn isq_layer_regexes_moqe(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&EXPERT_REGEXES)
    }
}

impl DeviceMappedModelLoader for MinimaxM3Loader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = Config::from_json(config)?;
        let text = cfg.text();
        standard_non_mapped_size_in_bytes(
            LanguageModelEnds {
                hidden_size: text.hidden_size,
                vocab_size: text.vocab_size,
                tie_word_embeddings: text.tie_word_embeddings,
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
        let cfg = Config::from_json(config)?;
        let text = cfg.text();
        let h = text.hidden_size;
        let head_dim = text.head_dim();
        let qk_dim = text.num_attention_heads * head_dim;
        let kv_dim = text.num_key_value_heads * head_dim;
        let base_attn =
            (2 * h * qk_dim + 2 * h * kv_dim) / weight_pack_factor + 2 * h + 2 * head_dim;
        let idx = text.indexer_params();
        let idx_elems =
            (h * (idx.num_heads + 1) * idx.head_dim) / weight_pack_factor + 2 * idx.head_dim;
        let dense_ffn = 3 * h * text.dense_intermediate_size() / weight_pack_factor;
        let moe_ffn = text.num_local_experts * 3 * h * text.intermediate_size / weight_pack_factor
            + 3 * h * text.shared_intermediate_size() / weight_pack_factor;
        let router_bytes = text.num_local_experts * (h + 1) * DType::F32.size_in_bytes();
        let elem_bytes = dtype.size_in_bytes();
        Ok((0..text.num_hidden_layers)
            .map(|layer| {
                let attn = base_attn
                    + if text.is_sparse_layer(layer) {
                        idx_elems
                    } else {
                        0
                    };
                if text.is_moe_layer(layer) {
                    (attn + moe_ffn) * elem_bytes + router_bytes
                } else {
                    (attn + dense_ffn) * elem_bytes
                }
            })
            .collect())
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(Config::from_json(config)?.text().num_hidden_layers)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = Config::from_json(config)?;
        let base: Arc<dyn ModelConfigLike + Send + Sync> = Arc::new(metadata(&cfg));
        match cfg.text().auxiliary_paged_layers() {
            Some(auxiliary) => Ok(Box::new(
                inference_nn::paged_attention::AuxiliaryPagedKvCacheConfig::new(base, auxiliary),
            )),
            None => Ok(Box::new(metadata(&cfg))),
        }
    }
}
