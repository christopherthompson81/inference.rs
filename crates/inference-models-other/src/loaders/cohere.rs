use super::*;

use crate::cohere::{CohereConfig, CohereModel};

/// `NormalModelLoader` for Cohere Command R / R+ (`CohereForCausalLM`).
pub struct CohereLoader;

/// `NormalModelLoader` for Cohere Command R7B / Command A (`Cohere2ForCausalLM`).
pub struct Cohere2Loader;

fn load_cohere(
    config: &str,
    vb: ShardedVarBuilder,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
    is_cohere2: bool,
) -> Result<Box<dyn NormalModel + Send + Sync>> {
    let cfg = CohereConfig::from_json(config)?;
    Ok(Box::new(CohereModel::new(
        &cfg,
        vb,
        is_cohere2,
        normal_loading_metadata,
        attention_mechanism,
    )?))
}

fn cohere_isq_regexes() -> Result<Vec<Regex>> {
    isq_regexes(&[
        r"lm_head\.(weight|bias)$",
        r"layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$",
        r"layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$",
    ])
}

fn cohere_decoder_shape(cfg: &CohereConfig) -> DecoderLayerShape {
    DecoderLayerShape {
        hidden_size: cfg.hidden_size,
        num_attention_heads: cfg.num_attention_heads,
        num_key_value_heads: cfg.num_kv_heads(),
        head_dim: cfg.head_dim(),
        qkv_bias: false,
        o_bias: false,
        qk_norm: cfg.use_qk_norm,
        norms: 1,
        mlp: MlpShape::Gated {
            intermediate_size: cfg.intermediate_size,
        },
    }
}

macro_rules! impl_cohere_loader {
    ($loader:ty, $is_cohere2:expr) => {
        impl NormalModelLoader for $loader {
            fn load(
                &self,
                config: &str,
                vb: ShardedVarBuilder,
                normal_loading_metadata: NormalLoadingMetadata,
                attention_mechanism: AttentionImplementation,
            ) -> Result<Box<dyn NormalModel + Send + Sync>> {
                load_cohere(
                    config,
                    vb,
                    normal_loading_metadata,
                    attention_mechanism,
                    $is_cohere2,
                )
            }

            fn supports_paged_attention(&self, _config: &str) -> Result<bool> {
                Ok(false)
            }

            fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
                Ok(Box::new(CohereConfig::from_json(config)?))
            }
        }

        impl IsqModelLoader for $loader {
            fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
                isq_regexes(&[
                    r"^model\.embed_tokens\.weight$",
                    r"^lm_head\.(weight|bias)$",
                ])
            }

            fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
                cohere_isq_regexes()
            }

            fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
                self.isq_layer_regexes(config)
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
                Ok(cohere_decoder_shape(&cfg).layer_sizes_in_bytes(
                    cfg.num_hidden_layers,
                    dtype,
                    weight_pack_factor,
                ))
            }

            fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
                let cfg = CohereConfig::from_json(config)?;
                Ok(Box::new(cohere_decoder_shape(&cfg).model_config(
                    cfg.num_hidden_layers,
                    cfg.max_seq_len(),
                    cfg.sliding_window,
                )))
            }
        }
    };
}

impl_cohere_loader!(CohereLoader, false);
impl_cohere_loader!(Cohere2Loader, true);
