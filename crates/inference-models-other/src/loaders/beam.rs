use super::*;

use crate::beam::{BeamConfig, BeamModel};

pub struct BeamLoader;

const EXPERT_REGEXES: [&str; 2] = [
    r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$",
    r"layers\.(\d+)\.mlp\.experts\.(gate_up_proj|gate_proj|up_proj|down_proj)(\.weight)?$",
];
const LAYER_REGEXES: [&str; 3] = [
    r"lm_head\.(weight|bias)$",
    r"layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj|gate_proj)\.weight$",
    r"layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$",
];
const PROMOTED_REGEXES: [&str; 2] = [
    r"^model\.embed_tokens\.weight$",
    r"^lm_head\.(weight|bias)$",
];

fn shape(cfg: &BeamConfig) -> DecoderLayerShape {
    DecoderLayerShape {
        hidden_size: cfg.hidden_size,
        num_attention_heads: cfg.num_attention_heads,
        num_key_value_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim(),
        qkv_bias: false,
        o_bias: false,
        qk_norm: true,
        norms: 4,
        mlp: MlpShape::Gated {
            intermediate_size: 0,
        },
    }
}

impl NormalModelLoader for BeamLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let cfg = BeamConfig::from_json(config)?;
        Ok(Box::new(BeamModel::new(
            &cfg.decoder_spec()?,
            vb,
            self.is_gptx_for(config, &normal_loading_metadata)?,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(BeamConfig::from_json(config)?))
    }
}

impl IsqModelLoader for BeamLoader {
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

impl DeviceMappedModelLoader for BeamLoader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = BeamConfig::from_json(config)?;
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
        let cfg = BeamConfig::from_json(config)?;
        let h = cfg.hidden_size;
        let gated = |intermediate_size: usize| 3 * h * intermediate_size / weight_pack_factor;
        let head_gate = cfg.num_attention_heads * cfg.head_dim() * h / weight_pack_factor
            + cfg.num_attention_heads;
        let attention = shape(&cfg).elems(weight_pack_factor) + head_gate;
        // the router and its selection bias stay in f32
        let router = cfg.num_experts * (h + 1) * DType::F32.size_in_bytes();
        Ok((0..cfg.num_hidden_layers)
            .map(|layer| {
                let (mlp, router) = if cfg.is_dense(layer) {
                    (gated(cfg.intermediate_size), 0)
                } else {
                    (cfg.num_experts * gated(cfg.moe_intermediate_size), router)
                };
                (attention + mlp) * dtype.size_in_bytes() + router
            })
            .collect())
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = BeamConfig::from_json(config)?;
        Ok(Box::new(shape(&cfg).windowed_model_config(
            cfg.num_hidden_layers,
            cfg.max_position_embeddings,
            cfg.decoder_spec()?.layer_windows,
        )))
    }
}
