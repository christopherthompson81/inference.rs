use super::*;

use crate::cohere::{CohereConfig, Generation, Model};

/// `NormalModelLoader` for Cohere Command R / R+ (`CohereForCausalLM`).
pub struct CohereLoader;

/// `NormalModelLoader` for Cohere Command R7B / A (`Cohere2ForCausalLM`) and North Mini Code (`Cohere2MoeForCausalLM`).
pub struct Cohere2Loader;

const PROMOTED_REGEXES: [&str; 2] = [
    r"^model\.embed_tokens\.weight$",
    r"^lm_head\.(weight|bias)$",
];
const LAYER_REGEXES: [&str; 3] = [
    r"lm_head\.(weight|bias)$",
    r"layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.(weight|bias)$",
    r"layers\.(\d+)\.mlp\.(shared_experts\.)?(gate_proj|up_proj|down_proj)\.weight$",
];
const EXPERT_REGEXES: [&str; 1] =
    [r"layers\.(\d+)\.mlp\.experts\.(\d+\.)?(gate_proj|up_proj|down_proj)(\.weight)?$"];

/// The sizes of a Cohere decoder's layers.
pub(super) struct CohereLayers {
    pub cfg: CohereConfig,
    pub generation: Generation,
}

impl CohereLayers {
    fn shape(&self, intermediate_size: usize) -> DecoderLayerShape {
        let cfg = &self.cfg;
        DecoderLayerShape {
            hidden_size: cfg.hidden_size,
            num_attention_heads: cfg.num_attention_heads,
            num_key_value_heads: cfg.num_kv_heads(),
            head_dim: cfg.head_dim(),
            qkv_bias: cfg.attention_bias,
            o_bias: cfg.attention_bias,
            qk_norm: cfg.use_qk_norm,
            norms: 1,
            mlp: MlpShape::Gated { intermediate_size },
        }
    }
}

impl TextLayerShape for CohereLayers {
    fn hidden_size(&self) -> usize {
        self.cfg.hidden_size
    }

    fn elems(&self, weight_pack_factor: inference_quant::PackFactor) -> usize {
        self.layer_elems(0, weight_pack_factor)
    }

    fn layer_elems(&self, layer: usize, weight_pack_factor: inference_quant::PackFactor) -> usize {
        let cfg = &self.cfg;
        if cfg.is_dense(layer) {
            return self
                .shape(cfg.dense_intermediate_size())
                .elems(weight_pack_factor);
        }
        let hidden = cfg.hidden_size;
        let expert = 3 * (hidden * cfg.intermediate_size / weight_pack_factor);
        self.shape(cfg.shared_intermediate_size())
            .elems(weight_pack_factor)
            + cfg.num_experts * (expert + hidden)
    }

    fn mlp_projections(&self) -> &'static str {
        r"(?:(?:shared_experts|experts|experts\.\d+)\.)?(?:gate_proj|up_proj|down_proj)"
    }

    fn model_config(&self, num_layers: usize, max_seq_len: usize) -> ModelConfigMetadata {
        let windows = self.cfg.layer_windows(self.generation);
        let window = windows.into_iter().flatten().next();
        self.shape(0).model_config(num_layers, max_seq_len, window)
    }
}

macro_rules! impl_cohere_loader {
    ($loader:ty, $generation:expr) => {
        impl NormalModelLoader for $loader {
            fn load(
                &self,
                config: &str,
                vb: ShardedVarBuilder,
                normal_loading_metadata: NormalLoadingMetadata,
                attention_mechanism: AttentionImplementation,
            ) -> Result<Box<dyn NormalModel + Send + Sync>> {
                let serving = normal_loading_metadata
                    .paged_kv
                    .and_then(|layout| layout.serving_capacity);
                let model = Model::new(
                    &CohereConfig::from_json(config)?.decoder_spec($generation)?,
                    vb,
                    self.is_gptx_for(config, &normal_loading_metadata)?,
                    normal_loading_metadata,
                    attention_mechanism,
                )?;
                Ok(Box::new(model.with_external_drafters(
                    inference_drafters::host::attach_to_decoder,
                    serving,
                )))
            }

            fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
                Ok(Box::new(CohereConfig::from_json(config)?))
            }

            fn is_gptx(&self, _config: &str) -> Result<bool> {
                Ok(false)
            }
        }

        impl IsqModelLoader for $loader {
            fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
                isq_regexes(&PROMOTED_REGEXES)
            }

            fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
                isq_regexes(&[&LAYER_REGEXES[..], &EXPERT_REGEXES].concat())
            }

            fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
                self.isq_layer_regexes(config)
            }

            fn isq_layer_regexes_moqe(&self, _config: &str) -> Result<Vec<Regex>> {
                isq_regexes(&EXPERT_REGEXES)
            }

            fn immediate_isq_predicates_moqe(&self, config: &str) -> Result<Vec<Regex>> {
                self.isq_layer_regexes_moqe(config)
            }
        }

        impl DeviceMappedModelLoader for $loader {
            fn non_mapped_size_in_bytes(
                &self,
                config: &str,
                dtype: DType,
                weight_pack_factor: inference_quant::PackFactor,
                quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
                _matformer_config: Option<&MatformerSliceConfig>,
            ) -> Result<usize> {
                let cfg = CohereConfig::from_json(config)?;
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
                let cfg = CohereConfig::from_json(config)?;
                let num_layers = cfg.num_hidden_layers;
                let layers = CohereLayers {
                    cfg,
                    generation: $generation,
                };
                Ok((0..num_layers)
                    .map(|i| layers.layer_elems(i, weight_pack_factor) * dtype.size_in_bytes())
                    .collect())
            }

            fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
                let cfg = CohereConfig::from_json(config)?;
                let (layers, length) = (cfg.num_hidden_layers, cfg.max_seq_len());
                let windows = cfg.layer_windows($generation);
                let shapes = CohereLayers {
                    cfg,
                    generation: $generation,
                };
                Ok(Box::new(
                    shapes
                        .shape(0)
                        .windowed_model_config(layers, length, windows),
                ))
            }
        }
    };
}

impl_cohere_loader!(CohereLoader, Generation::One);
impl_cohere_loader!(Cohere2Loader, Generation::Two);
