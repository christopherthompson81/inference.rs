use super::*;

use crate::bailing_moe::{BailingMoeConfig, BailingMoeModel, BailingVariant};

pub struct BailingMoeLoader;
pub struct BailingMoeV2Loader;
pub struct SarvamMoeLoader;

macro_rules! impl_bailing_loader {
    ($loader:ty, $variant:expr) => {
        impl NormalModelLoader for $loader {
            fn load(
                &self,
                config: &str,
                vb: ShardedVarBuilder,
                normal_loading_metadata: NormalLoadingMetadata,
                attention_mechanism: AttentionImplementation,
            ) -> Result<Box<dyn NormalModel + Send + Sync>> {
                let cfg = BailingMoeConfig::from_json(config)?;
                Ok(Box::new(BailingMoeModel::new(
                    &cfg,
                    vb,
                    $variant,
                    normal_loading_metadata,
                    attention_mechanism,
                )?))
            }

            fn supports_paged_attention(&self, _config: &str) -> Result<bool> {
                Ok(false)
            }

            fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
                Ok(Box::new(BailingMoeConfig::from_json(config)?))
            }
        }

        impl IsqModelLoader for $loader {
            fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
                isq_regexes(&[
                    r"^model\.word_embeddings\.weight$",
                    r"^lm_head\.(weight|bias)$",
                ])
            }

            fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
                isq_regexes(&[
                    r"lm_head\.(weight|bias)$",
                    r"layers\.(\d+)\.attention\.(query_key_value|dense)\.weight$",
                    r"layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$",
                    r"layers\.(\d+)\.mlp\.shared_experts\.(gate_proj|up_proj|down_proj)\.weight$",
                    r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$",
                ])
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
                let cfg = BailingMoeConfig::from_json(config)?;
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
                let cfg = BailingMoeConfig::from_json(config)?;
                let head_dim = cfg.head_dim();
                let q = cfg.num_attention_heads * head_dim;
                let kv = cfg.num_kv_heads() * head_dim;
                let attn = cfg.hidden_size * (q + 2 * kv) + q * cfg.hidden_size;
                let mut sizes = Vec::with_capacity(cfg.num_hidden_layers);
                for i in 0..cfg.num_hidden_layers {
                    let mlp = if cfg.is_moe_layer(i) {
                        (cfg.num_experts + cfg.num_shared_experts)
                            * 3
                            * cfg.hidden_size
                            * cfg.expert_intermediate_size()
                    } else {
                        3 * cfg.hidden_size * cfg.intermediate_size
                    };
                    sizes.push((attn + mlp) / weight_pack_factor * dtype.size_in_bytes());
                }
                Ok(sizes)
            }

            fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
                let cfg = BailingMoeConfig::from_json(config)?;
                Ok(Box::new(ModelConfigMetadata {
                    max_seq_len: cfg.max_position_embeddings,
                    num_layers: cfg.num_hidden_layers,
                    hidden_size: cfg.hidden_size,
                    num_kv_heads: cfg.num_kv_heads(),
                    num_attn_heads: cfg.num_attention_heads,
                    sliding_window: None,
                    k_head_dim: cfg.head_dim(),
                    v_head_dim: cfg.head_dim(),
                    kv_cache_layout: inference_nn::paged_attention::KvCacheLayout::Standard,
                }))
            }
        }
    };
}

impl_bailing_loader!(BailingMoeLoader, BailingVariant::V1);
impl_bailing_loader!(BailingMoeV2Loader, BailingVariant::V2);
impl_bailing_loader!(SarvamMoeLoader, BailingVariant::Sarvam);
