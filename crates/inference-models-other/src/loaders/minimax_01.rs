use super::*;

use crate::minimax_01::Config;

/// `NormalLoader` for MiniMax-Text-01 and MiniMax-M1 models.
pub struct Minimax01Loader;

const EXPERT_REGEXES: [&str; 2] = [
    r"layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.(w1|w2|w3|gate_proj|up_proj|down_proj)\.(weight|bias)$",
    r"layers\.(\d+)\.block_sparse_moe\.experts\.(gate_up_proj|gate_proj|up_proj|down_proj)(\.weight)?$",
];
const LAYER_REGEXES: [&str; 2] = [
    r"lm_head\.(weight|bias)$",
    r"layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj|qkv_proj|output_gate|out_proj)\.(weight|bias)$",
];
const PROMOTED_REGEXES: [&str; 2] = [
    r"^model\.embed_tokens\.weight$",
    r"^lm_head\.(weight|bias)$",
];

fn metadata(cfg: &Config) -> ModelConfigMetadata {
    ModelConfigMetadata {
        max_seq_len: cfg.max_position_embeddings,
        num_layers: cfg.num_hidden_layers,
        hidden_size: cfg.hidden_size,
        num_kv_heads: cfg.num_kv_heads(),
        num_attn_heads: cfg.num_attention_heads,
        sliding_window: None,
        k_head_dim: cfg.head_dim(),
        v_head_dim: cfg.head_dim(),
        kv_cache_layout: inference_nn::paged_attention::KvCacheLayout::Standard,
    }
}

impl NormalModelLoader for Minimax01Loader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let cfg = Config::from_json(config)?;
        Ok(Box::new(crate::minimax_01::Model::new(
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

impl IsqModelLoader for Minimax01Loader {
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

impl DeviceMappedModelLoader for Minimax01Loader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = Config::from_json(config)?;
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
        let cfg = Config::from_json(config)?;
        let h = cfg.hidden_size;
        let head_dim = cfg.head_dim();
        let width = cfg.num_attention_heads * head_dim;
        let kv_width = cfg.num_kv_heads() * head_dim;
        let full_attn_elems = (2 * h * width + 2 * h * kv_width) / weight_pack_factor + 2 * h;
        let lightning_attn_elems = (5 * h * width) / weight_pack_factor + 2 * h + width;
        let experts = cfg.num_local_experts * 3 * h * cfg.intermediate_size / weight_pack_factor;
        let router = cfg.num_local_experts * h;
        let elem_bytes = dtype.size_in_bytes();
        Ok((0..cfg.num_hidden_layers)
            .map(|layer| {
                let attn = if cfg.is_full_attention(layer) {
                    full_attn_elems
                } else {
                    lightning_attn_elems
                };
                (attn + experts + router) * elem_bytes
            })
            .collect())
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(Config::from_json(config)?.num_hidden_layers)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = Config::from_json(config)?;
        let paged = (0..cfg.num_hidden_layers)
            .map(|layer| cfg.is_full_attention(layer))
            .collect();
        Ok(Box::new(
            inference_nn::paged_attention::HybridPagedKvCacheConfig::new(metadata(&cfg), paged)
                .with_recurrent_state_bytes(cfg.recurrent_state_bytes(DType::F32)),
        ))
    }
}
