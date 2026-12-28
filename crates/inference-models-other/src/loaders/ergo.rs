use super::*;

use crate::ergo::{ErgoConfig, ErgoModel};

pub struct ErgoLoader;

impl NormalModelLoader for ErgoLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let cfg = ErgoConfig::from_json(config)?;
        Ok(Box::new(ErgoModel::new(
            &cfg,
            vb,
            self.is_gptx(config)?,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn is_gptx(&self, _config: &str) -> Result<bool> {
        Ok(true)
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(ErgoConfig::from_json(config)?))
    }
}

impl IsqModelLoader for ErgoLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        Ok(Vec::new())
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        Ok(vec![
            Regex::new(r"lm_head\.weight$")?,
            Regex::new(
                r"layers\.(\d+)\.(self_attn|attention)\.(q_proj|k_proj|v_proj|o_proj|qkv_proj|wqkv|wo)\.weight$",
            )?,
            Regex::new(
                r"layers\.(\d+)\.(mlp|feed_forward)\.(up_proj|down_proj|up|down|shared_up_proj|shared_down_proj)\.weight$",
            )?,
            Regex::new(r"layers\.(\d+)\.mlp\.shared_expert\.(up_proj|down_proj)\.weight$")?,
            Regex::new(r"layers\.(\d+)\.mlp\.experts\.(up_proj|down_proj)\.weight$")?,
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }

    fn isq_layer_regexes_moqe(&self, _config: &str) -> Result<Vec<Regex>> {
        Ok(vec![Regex::new(
            r"layers\.(\d+)\.mlp\.experts\.(up_proj|down_proj)\.weight$",
        )?])
    }

    fn immediate_isq_predicates_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes_moqe(config)
    }
}

impl DeviceMappedModelLoader for ErgoLoader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _quantization: Option<&AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = ErgoConfig::from_json(config)?;
        let embed = cfg.vocab_size * cfg.hidden_size;
        let head = if cfg.tie_word_embeddings {
            0
        } else {
            embed / weight_pack_factor
        };
        Ok((embed + head + cfg.hidden_size) * dtype.size_in_bytes())
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        let cfg = ErgoConfig::from_json(config)?;
        let h = cfg.hidden_size;
        let q = cfg.num_attention_heads * cfg.head_dim();
        let kv = cfg.num_kv_heads() * cfg.head_dim();
        let attn = (h * (q + 2 * kv) + q * h) / weight_pack_factor + 2 * cfg.head_dim() + 6 * h;
        let dense = (2 * h * cfg.dense_intermediate_size()) / weight_pack_factor;
        let moe = (2 * cfg.num_local_experts * h * cfg.moe_intermediate_size
            + 2 * h * cfg.shared_intermediate_size)
            / weight_pack_factor
            + h * cfg.num_local_experts
            + cfg.num_local_experts
            + cfg.num_local_experts * h
            + h;
        Ok((0..cfg.num_hidden_layers)
            .map(|i| {
                let ffn = if i < cfg.num_dense_blocks { dense } else { moe };
                (attn + ffn) * dtype.size_in_bytes()
            })
            .collect())
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(ErgoConfig::from_json(config)?.num_hidden_layers)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = ErgoConfig::from_json(config)?;
        let head_dim = cfg.head_dim();
        let base = ModelConfigMetadata {
            max_seq_len: cfg.max_position_embeddings,
            num_layers: cfg.num_hidden_layers,
            hidden_size: cfg.hidden_size,
            num_kv_heads: cfg.num_kv_heads(),
            num_attn_heads: cfg.num_attention_heads,
            sliding_window: cfg.sliding_window,
            k_head_dim: head_dim,
            v_head_dim: head_dim,
            kv_cache_layout: inference_nn::paged_attention::KvCacheLayout::Standard,
        };
        let layer_windows = cfg.layer_windows();
        if layer_windows.iter().any(Option::is_some) {
            Ok(Box::new(
                inference_nn::paged_attention::WindowedModelConfig {
                    base,
                    windowed: None,
                    windowed_tail: false,
                    layer_windows,
                    prefix_features: None,
                },
            ))
        } else {
            Ok(Box::new(base))
        }
    }
}
