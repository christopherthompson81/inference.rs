use super::*;

use crate::deepseek::DeepSeekVersion;
use crate::kimi_vl::{
    Config, KimiVlModel, KimiVlVariant,
    preprocess::{KIMI_K25_IN_PATCH_LIMIT, KIMI_VL_IN_TOKEN_LIMIT},
};

const TEXT_LAYER_INDEX_PATTERN: &str = r"^(?:language_model\.)?model\.layers\.(\d+)\.";
const CHAT_TEMPLATE_VL: &str = include_str!("../kimi_vl/chat_template_vl.jinja");
const CHAT_TEMPLATE_K25: &str = include_str!("../kimi_vl/chat_template_k25.jinja");

const EXPERT_REGEXES: [&str; 1] = [
    r"^(?:language_model\.)?model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|bias)$",
];
const LAYER_REGEXES: [&str; 4] = [
    r"^(?:language_model\.)?lm_head\.(weight|bias)$",
    r"^(?:language_model\.)?model\.layers\.(\d+)\.self_attn\.(q_proj|q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj|o_proj)\.(weight|bias)$",
    r"^(?:language_model\.)?model\.layers\.(\d+)\.mlp\.(shared_experts\.)?(gate_proj|up_proj|down_proj)\.(weight|bias)$",
    r"^(?:language_model\.)?model\.layers\.(\d+)\.mlp\.experts\.(gate_proj|up_proj|down_proj)$",
];

/// `MultimodalLoader` for Kimi-VL (`KimiVLForConditionalGeneration`).
pub struct KimiVlLoader;

/// `MultimodalLoader` for Kimi-K2.5 (`KimiK25ForConditionalGeneration`).
pub struct KimiK25Loader;

pub struct KimiVlPrefixer;

impl MultimodalPromptPrefixer for KimiVlPrefixer {}

fn max_image_tokens(cfg: &Config, variant: KimiVlVariant) -> usize {
    let max_patches = match variant {
        KimiVlVariant::KimiVl => KIMI_VL_IN_TOKEN_LIMIT,
        KimiVlVariant::KimiK25 => KIMI_K25_IN_PATCH_LIMIT,
    };
    let (kh, kw) = cfg.merge_kernel_size();
    max_patches / (kh * kw)
}

fn text_layer_sizes(
    cfg: &Config,
    dtype: DType,
    weight_pack_factor: inference_quant::PackFactor,
) -> Vec<usize> {
    let text = cfg.effective_text_config();
    let h = text.hidden_size;
    let q_head_dim = text.q_head_dim();
    let nh = text.num_attention_heads;
    let kv_lora = text.kv_lora_rank;
    let q_elems = match text.q_lora_rank {
        Some(rank) => (h * rank + rank * nh * q_head_dim) / weight_pack_factor + rank,
        None => (h * nh * q_head_dim) / weight_pack_factor,
    };
    let kv_a = (h * (kv_lora + text.qk_rope_head_dim)) / weight_pack_factor + kv_lora;
    let kv_b = (kv_lora * nh * (text.qk_nope_head_dim + text.v_head_dim)) / weight_pack_factor;
    let o_proj = (nh * text.v_head_dim * h) / weight_pack_factor;
    let attn_elems = q_elems + kv_a + kv_b + o_proj + 2 * h;

    let gated = |inter: usize| 3 * h * inter / weight_pack_factor;
    let correction = usize::from(text.uses_correction_bias(DeepSeekVersion::V3));

    (0..text.num_hidden_layers)
        .map(|layer| {
            let is_moe = text.n_routed_experts.is_some()
                && layer >= text.first_k_dense_replace
                && layer % text.moe_layer_freq == 0;
            let mlp_elems = if is_moe {
                let n_routed = text.n_routed_experts.unwrap_or(0);
                let shared = text
                    .n_shared_experts
                    .filter(|&n| n > 0)
                    .map_or(0, |n| gated(text.moe_intermediate_size * n));
                n_routed * gated(text.moe_intermediate_size)
                    + shared
                    + n_routed * h
                    + n_routed * correction
            } else {
                gated(text.intermediate_size)
            };
            (attn_elems + mlp_elems) * dtype.size_in_bytes()
        })
        .collect()
}

macro_rules! impl_kimi_vl_loader {
    ($loader:ident, $variant:expr, $template:expr, $modalities:expr) => {
        impl MultimodalModelLoader for $loader {
            fn load(
                &self,
                config: &str,
                vb: ShardedVarBuilder,
                normal_loading_metadata: NormalLoadingMetadata,
                attention_mechanism: AttentionImplementation,
            ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
                let cfg = Config::from_json(config)?;
                Ok(Box::new(KimiVlModel::new(
                    &cfg,
                    $variant,
                    vb,
                    self.is_gptx_for(config, &normal_loading_metadata)?,
                    normal_loading_metadata,
                    attention_mechanism,
                )?))
            }
            fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
                Ok(Box::new(Config::from_json(config)?))
            }
            fn supports_paged_attention(&self, _config: &str) -> bool {
                true
            }
            fn supports_prefix_cacher(&self, _config: &str) -> bool {
                true
            }
            fn supports_encoder_cache(&self, _config: &str) -> bool {
                true
            }
            fn modalities(&self, _config: &str) -> Result<Modalities> {
                Ok(Modalities {
                    input: $modalities,
                    output: vec![SupportedModality::Text],
                })
            }
            fn video_frame_sampling(
                &self,
                _config: &str,
                _processor: &PreProcessorConfig,
            ) -> VideoFrameSampling {
                crate::kimi_vl::inputs_processor::SAMPLING
            }

            fn prefixer(&self, _config: &str) -> Arc<dyn MultimodalPromptPrefixer> {
                Arc::new(KimiVlPrefixer)
            }
            fn default_chat_template(&self, _config: &str) -> Option<String> {
                Some($template.to_string())
            }
            fn get_device_for_tensor(
                &self,
                config: &str,
                _mapper: &dyn DeviceMapper,
                loading_isq: bool,
            ) -> Result<Arc<dyn Fn(String) -> DeviceForLoadTensor + Send + Sync + 'static>> {
                let cfg = Config::from_json(config)?;
                layer_indexed_device(
                    TEXT_LAYER_INDEX_PATTERN,
                    cfg.text_config.num_hidden_layers,
                    loading_isq,
                )
            }
        }

        impl IsqModelLoader for $loader {
            fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
                isq_regexes(&[
                    r"^(?:language_model\.)?model\.embed_tokens\.weight$",
                    r"^(?:language_model\.)?lm_head\.(weight|bias)$",
                ])
            }
            fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
                let mut regexes = LAYER_REGEXES.to_vec();
                regexes.extend(EXPERT_REGEXES);
                isq_regexes(&regexes)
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
            fn mapped_max_act_size_elems(
                &self,
                config: &str,
                params: &AutoDeviceMapParams,
            ) -> Result<usize> {
                let AutoDeviceMapParams::Multimodal {
                    max_seq_len,
                    max_batch_size,
                    max_num_images,
                    ..
                } = params
                else {
                    anyhow::bail!("Expected multimodal AutoDeviceMapParams for this model!")
                };
                let cfg = Config::from_json(config)?;
                let image_tokens = max_image_tokens(&cfg, $variant);
                let seq_len =
                    max_seq_len.min(&ATTENTION_CHUNK_SIZE) + image_tokens * max_num_images;
                Ok(max_batch_size * cfg.text_config.num_attention_heads * seq_len * seq_len)
            }
            fn non_mapped_max_act_size_elems(
                &self,
                config: &str,
                params: &AutoDeviceMapParams,
            ) -> Result<usize> {
                let AutoDeviceMapParams::Multimodal { max_batch_size, .. } = params else {
                    anyhow::bail!("Expected multimodal AutoDeviceMapParams for this model!")
                };
                let cfg = Config::from_json(config)?;
                let v = cfg.moonvit_config($variant);
                let patches = match $variant {
                    KimiVlVariant::KimiVl => KIMI_VL_IN_TOKEN_LIMIT,
                    KimiVlVariant::KimiK25 => KIMI_K25_IN_PATCH_LIMIT,
                };
                Ok(max_batch_size * v.num_attention_heads * patches * patches)
            }
            fn non_mapped_size_in_bytes(
                &self,
                config: &str,
                dtype: DType,
                weight_pack_factor: inference_quant::PackFactor,
                quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
                _matformer_config: Option<&MatformerSliceConfig>,
            ) -> Result<usize> {
                let cfg = Config::from_json(config)?;
                let text = &cfg.text_config;
                let ends = standard_non_mapped_size_in_bytes(
                    LanguageModelEnds {
                        hidden_size: text.hidden_size,
                        vocab_size: text.vocab_size,
                        tie_word_embeddings: text.tie_word_embeddings,
                    },
                    quantization,
                    dtype,
                    weight_pack_factor,
                )?;
                let v = cfg.moonvit_config($variant);
                let vision_elems =
                    v.encoder_weight_elems() + v.projector_weight_elems(text.hidden_size);
                Ok(ends + vision_elems * dtype.size_in_bytes())
            }
            fn layer_sizes_in_bytes(
                &self,
                config: &str,
                dtype: DType,
                weight_pack_factor: inference_quant::PackFactor,
                _matformer_config: Option<&MatformerSliceConfig>,
            ) -> Result<Vec<usize>> {
                let cfg = Config::from_json(config)?;
                Ok(text_layer_sizes(&cfg, dtype, weight_pack_factor))
            }
            fn num_layers(&self, config: &str) -> Result<usize> {
                Ok(Config::from_json(config)?.text_config.num_hidden_layers)
            }
            fn non_mapped_sub_models(&self) -> Option<Vec<NonMappedSubModel>> {
                Some(vec![NonMappedSubModel::Vision])
            }
            fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
                let cfg = Config::from_json(config)?;
                let text = &cfg.text_config;
                Ok(Box::new(ModelConfigMetadata {
                    max_seq_len: text.max_position_embeddings,
                    num_layers: text.num_hidden_layers,
                    hidden_size: text.hidden_size,
                    num_kv_heads: 1,
                    num_attn_heads: text.num_attention_heads,
                    sliding_window: None,
                    k_head_dim: text.kv_lora_rank + text.qk_rope_head_dim,
                    v_head_dim: text.kv_lora_rank,
                    kv_cache_layout: inference_nn::paged_attention::KvCacheLayout::Mla {
                        kv_lora_rank: text.kv_lora_rank,
                        kpe_head_dim: text.qk_rope_head_dim,
                    },
                }))
            }
        }
    };
}

impl_kimi_vl_loader!(
    KimiVlLoader,
    KimiVlVariant::KimiVl,
    CHAT_TEMPLATE_VL,
    vec![SupportedModality::Text, SupportedModality::Vision]
);
impl_kimi_vl_loader!(
    KimiK25Loader,
    KimiVlVariant::KimiK25,
    CHAT_TEMPLATE_K25,
    vec![
        SupportedModality::Text,
        SupportedModality::Vision,
        SupportedModality::Video,
    ]
);
