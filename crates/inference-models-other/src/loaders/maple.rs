use super::*;

use crate::maple::{MapleConfig, MapleModel};

pub struct MapleLoader;

impl MapleConfig {
    fn shape(&self) -> DecoderLayerShape {
        DecoderLayerShape {
            hidden_size: self.hidden_size,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            qkv_bias: false,
            o_bias: false,
            qk_norm: true,
            norms: 2,
            mlp: MlpShape::Gated {
                intermediate_size: 0,
            },
        }
    }
}

impl NormalModelLoader for MapleLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let cfg = MapleConfig::from_json(config)?;
        Ok(Box::new(MapleModel::new(
            &cfg.decoder_spec()?,
            vb,
            self.is_gptx_for(config, &normal_loading_metadata)?,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(MapleConfig::from_json(config)?))
    }
}

const MAPLE_EXPERTS: &[&str] = &[
    r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$",
    r"layers\.(\d+)\.mlp\.experts\.(gate_proj|up_proj|down_proj)\.weight$",
];

impl IsqModelLoader for MapleLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^model\.word_embeddings\.weight$",
            r"^lm_head\.(weight|bias)$",
        ])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        let mut regexes = vec![
            r"lm_head\.(weight|bias)$",
            r"layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$",
        ];
        regexes.extend(MAPLE_EXPERTS);
        isq_regexes(&regexes)
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }

    fn isq_layer_regexes_moqe(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(MAPLE_EXPERTS)
    }

    fn immediate_isq_predicates_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes_moqe(config)
    }
}

impl DeviceMappedModelLoader for MapleLoader {
    // 3-bit K and V take the TQ1_0 GGUF's decode KLD against llama.cpp from 0.10 to 0.25, and 8-bit was not measured
    fn offload_cache_type(&self, _config: &str) -> PagedCacheType {
        PagedCacheType::Auto
    }
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = MapleConfig::from_json(config)?;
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
        let cfg = MapleConfig::from_json(config)?;
        let experts = cfg.num_experts * cfg.hidden_size
            + cfg.num_experts * 3 * cfg.hidden_size * cfg.moe_intermediate_size
                / weight_pack_factor;
        let per_layer = cfg.shape().elems(weight_pack_factor) + experts;
        Ok(vec![
            per_layer * dtype.size_in_bytes();
            cfg.num_hidden_layers
        ])
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = MapleConfig::from_json(config)?;
        Ok(Box::new(cfg.shape().windowed_model_config(
            cfg.num_hidden_layers,
            cfg.max_position_embeddings,
            cfg.decoder_spec()?.layer_windows,
        )))
    }
}
