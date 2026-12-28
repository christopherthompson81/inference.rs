use super::*;
use crate::mistral_large4::{MistralLarge4Config, MistralLarge4Model};
use inference_nn::paged_attention::{
    AuxiliaryPagedKvCacheConfig, AuxiliaryPagedLayers, KvCacheLayout,
};

/// `NormalLoader` for Mistral Large 4 (`MistralLarge4ForConditionalGeneration` / `mistral-large4`).
pub struct MistralLarge4Loader;

impl NormalModelLoader for MistralLarge4Loader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let cfg = MistralLarge4Config::from_json(config)?;
        Ok(Box::new(MistralLarge4Model::new(
            &cfg,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(MistralLarge4Config::from_json(config)?))
    }
}

impl IsqModelLoader for MistralLarge4Loader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        Ok(Vec::new())
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        Ok(vec![
            Regex::new(r"lm_head\.")?,
            Regex::new(
                r"layers\.\d+\.(self_attn|attention)\.(q_proj|wq|kv_a_proj_with_mqa|wkv_a_with_mqa|o_proj|wo)\.",
            )?,
            Regex::new(r"layers\.\d+\.(self_attn|attention)\.indexer\.(wq_b|wk|weights_proj)\.")?,
            Regex::new(
                r"layers\.\d+\.(mlp|feed_forward)\.(gate_proj|up_proj|down_proj|w1|w2|w3)\.",
            )?,
            Regex::new(r"layers\.\d+\.(mlp|feed_forward)\.experts\.")?,
            Regex::new(r"layers\.\d+\.(mlp|feed_forward)\.shared_experts?\.")?,
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }

    fn isq_layer_regexes_moqe(&self, _config: &str) -> Result<Vec<Regex>> {
        Ok(vec![
            Regex::new(r"layers\.\d+\.(mlp|feed_forward)\.experts\.")?,
            Regex::new(r"layers\.\d+\.(mlp|feed_forward)\.shared_experts?\.")?,
        ])
    }

    fn immediate_isq_predicates_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes_moqe(config)
    }
}

impl DeviceMappedModelLoader for MistralLarge4Loader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: PackFactor,
        _quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = MistralLarge4Config::from_json(config)?;
        let elem = dtype.size_in_bytes();
        let embed = cfg.vocab_size * cfg.hidden_size * elem;
        let head = if cfg.tie_word_embeddings {
            0
        } else {
            cfg.vocab_size * cfg.hidden_size * elem / weight_pack_factor
        };
        Ok(embed + head + cfg.hidden_size * elem)
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        let cfg = MistralLarge4Config::from_json(config)?;
        let elem = dtype.size_in_bytes();
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.q_head_dim();
        let v_dim = cfg.num_attention_heads * cfg.v_head_dim;
        let attn = (h * q_dim + cfg.kv_lora_rank * (q_dim + v_dim) + v_dim * h) * elem
            / weight_pack_factor;
        let dense_ffn = 3 * h * cfg.intermediate_size * elem / weight_pack_factor;
        let n_exp = cfg.n_routed_experts.unwrap_or(0);
        let moe_ffn = 3 * h * cfg.moe_intermediate_size * (n_exp + cfg.n_shared_experts) * elem
            / weight_pack_factor;
        Ok((0..cfg.num_hidden_layers)
            .map(|i| {
                let ffn = if i < cfg.first_k_dense_replace || n_exp == 0 {
                    dense_ffn
                } else {
                    moe_ffn
                };
                attn + ffn + 2 * h * elem
            })
            .collect())
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(MistralLarge4Config::from_json(config)?.num_hidden_layers)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = MistralLarge4Config::from_json(config)?;
        let kv_width = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
        let use_mla = cfg!(feature = "cuda");
        let meta = ModelConfigMetadata {
            max_seq_len: cfg.max_position_embeddings,
            num_layers: cfg.num_hidden_layers,
            hidden_size: cfg.hidden_size,
            num_kv_heads: 1,
            num_attn_heads: cfg.num_attention_heads,
            sliding_window: None,
            k_head_dim: kv_width,
            v_head_dim: if use_mla { cfg.kv_lora_rank } else { kv_width },
            kv_cache_layout: if use_mla {
                KvCacheLayout::Mla {
                    kv_lora_rank: cfg.kv_lora_rank,
                    kpe_head_dim: cfg.qk_rope_head_dim,
                }
            } else {
                KvCacheLayout::Standard
            },
        };
        let full_count = cfg.full_indexer_count();
        if full_count > 0 {
            Ok(Box::new(AuxiliaryPagedKvCacheConfig::new(
                Arc::new(meta),
                AuxiliaryPagedLayers {
                    count: full_count,
                    num_attn_heads: 1,
                    num_kv_heads: 1,
                    head_dim: cfg.dsa.head_dim,
                    attended: false,
                    on_fattn: false,
                    gathers_kept_cells: true,
                    pooled_ratio: 1,
                },
            )))
        } else {
            Ok(Box::new(meta))
        }
    }
}
