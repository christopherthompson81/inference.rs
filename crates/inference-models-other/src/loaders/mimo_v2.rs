use super::*;

use crate::mimo_v2::{MimoV2Config, MimoV2Model};

/// `NormalModelLoader` for Xiaomi MiMo V2 (`MiMoV2FlashForCausalLM` / `MiMoV2ForCausalLM`).
pub struct MimoV2Loader;

impl NormalModelLoader for MimoV2Loader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let cfg = MimoV2Config::from_json(config)?;
        Ok(Box::new(MimoV2Model::new(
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
        Ok(Box::new(MimoV2Config::from_json(config)?))
    }
}

impl IsqModelLoader for MimoV2Loader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^model\.embed_tokens\.weight$",
            r"^lm_head\.(weight|bias)$",
        ])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"lm_head\.(weight|bias)$",
            r"layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|qkv_proj|o_proj)\.weight$",
            r"layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$",
            r"layers\.(\d+)\.mlp\.shared_experts\.(gate_proj|up_proj|down_proj)\.weight$",
            r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$",
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for MimoV2Loader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = MimoV2Config::from_json(config)?;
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
        let cfg = MimoV2Config::from_json(config)?;
        let mut sizes = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let nq = cfg.num_q_heads(i);
            let nkv = cfg.num_kv_heads(i);
            let qk_d = cfg.qk_head_dim(i);
            let v_d = cfg.v_head_dim_for_layer(i);
            let attn = cfg.hidden_size * (nq * qk_d + nkv * qk_d + nkv * v_d)
                + (nq * v_d) * cfg.hidden_size;
            let mlp = if cfg.is_moe_layer(i) {
                let ei = cfg.expert_intermediate_size();
                cfg.n_routed_experts * 3 * cfg.hidden_size * ei
                    + cfg.n_shared_experts * 3 * cfg.hidden_size * ei
            } else {
                3 * cfg.hidden_size * cfg.intermediate_size
            };
            sizes.push((attn + mlp) / weight_pack_factor * dtype.size_in_bytes());
        }
        Ok(sizes)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = MimoV2Config::from_json(config)?;
        Ok(Box::new(ModelConfigMetadata {
            max_seq_len: cfg.max_position_embeddings,
            num_layers: cfg.num_hidden_layers,
            hidden_size: cfg.hidden_size,
            num_kv_heads: cfg.num_key_value_heads,
            num_attn_heads: cfg.num_attention_heads,
            sliding_window: cfg.sliding_window_size,
            k_head_dim: cfg.head_dim,
            v_head_dim: cfg.v_head_dim.unwrap_or(cfg.head_dim),
            kv_cache_layout: inference_nn::paged_attention::KvCacheLayout::Standard,
        }))
    }
}
