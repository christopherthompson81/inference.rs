use super::*;

use crate::minimax_m2::Config;

/// `NormalLoader` for a MiniMax-M2 model.
pub struct MinimaxM2Loader;

const EXPERT_REGEXES: [&str; 2] = [
    r"layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.(w1|w2|w3|gate_proj|up_proj|down_proj)\.(weight|bias)$",
    r"layers\.(\d+)\.block_sparse_moe\.experts\.(gate_up_proj|gate_proj|up_proj|down_proj)(\.weight)?$",
];
const LAYER_REGEXES: [&str; 2] = [
    r"lm_head\.(weight|bias)$",
    r"layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.(weight|bias)$",
];
const PROMOTED_REGEXES: [&str; 2] = [
    r"^model\.embed_tokens\.weight$",
    r"^lm_head\.(weight|bias)$",
];

fn shape(cfg: &Config) -> DecoderLayerShape {
    DecoderLayerShape {
        hidden_size: cfg.hidden_size,
        num_attention_heads: cfg.num_attention_heads,
        num_key_value_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim(),
        qkv_bias: false,
        o_bias: false,
        qk_norm: false,
        norms: 2,
        mlp: MlpShape::Gated {
            intermediate_size: 0,
        },
    }
}

impl NormalModelLoader for MinimaxM2Loader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let cfg = Config::from_json(config)?;
        Ok(Box::new(crate::minimax_m2::Model::new(
            &cfg.decoder_spec()?,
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

impl IsqModelLoader for MinimaxM2Loader {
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

impl DeviceMappedModelLoader for MinimaxM2Loader {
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
        let qk_norm = if cfg.use_qk_norm.unwrap_or(true) {
            match cfg.qk_norm_type.as_deref() {
                Some("per_head") => 2 * head_dim,
                _ => (cfg.num_attention_heads + cfg.num_key_value_heads) * head_dim,
            }
        } else {
            0
        };
        let attention = (shape(&cfg).elems(weight_pack_factor) + qk_norm) * dtype.size_in_bytes();
        let experts = cfg.num_local_experts * 3 * h * cfg.intermediate_size / weight_pack_factor;
        let router = cfg.num_local_experts * (h + 1) * DType::F32.size_in_bytes();
        let layer = attention + experts * dtype.size_in_bytes() + router;
        Ok(vec![layer; cfg.num_hidden_layers])
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = Config::from_json(config)?;
        Ok(Box::new(shape(&cfg).model_config(
            cfg.num_hidden_layers,
            cfg.max_position_embeddings,
            None,
        )))
    }
}
