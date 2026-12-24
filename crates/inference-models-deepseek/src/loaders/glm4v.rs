use super::deepseek_family::*;
use super::*;

use crate::glm4v::inputs_processor::{DEFAULT_MAX_IMAGE_PIXELS, video_sampling};
use crate::glm4v::{Glm4vConfig, Glm4vModel, Glm4vMoeConfig, Glm4vMoeModel};
use crate::moe::RouterMethod;

const TEXT_LAYER_INDEX_PATTERN: &str = r"^model\.(?:language_model\.)?layers\.(\d+)\.";
const CHAT_TEMPLATE: &str = include_str!("../glm4v/chat_template.jinja");
const K_PROJ: &str = r"layers\.(\d+)\.self_attn\.k_proj\.(weight|bias)$";
const V_PROJ: &str = r"layers\.(\d+)\.self_attn\.v_proj\.(weight|bias)$";

/// `MultimodalLoader` for GLM-4.1V, GLM-4.6V-Flash, and GLM-OCR.
pub struct Glm4vLoader;

/// `MultimodalLoader` for GLM-4.5V and GLM-4.6V (`Glm4vMoeForConditionalGeneration`).
pub struct Glm4vMoeLoader;

pub struct Glm4vPrefixer;

impl MultimodalPromptPrefixer for Glm4vPrefixer {}

fn max_image_patches(
    patch_size: usize,
    merge_size: usize,
    max_image_shape: (usize, usize),
) -> usize {
    let ps = patch_size.max(1);
    let m = merge_size.max(1);
    let (img_w, img_h) = max_image_shape;
    let patches = (img_w / ps).max(1) * (img_h / ps).max(1);
    let cap = DEFAULT_MAX_IMAGE_PIXELS / (ps * ps);
    patches.min(cap.max(m * m))
}

fn dense_decoder_shape(cfg: &Glm4vConfig) -> DecoderLayerShape {
    let t = &cfg.text_config;
    DecoderLayerShape {
        hidden_size: t.hidden_size,
        num_attention_heads: t.num_attention_heads,
        num_key_value_heads: t.num_key_value_heads,
        head_dim: t.head_dim(),
        qkv_bias: t.attention_bias.unwrap_or(false),
        o_bias: false,
        qk_norm: false,
        norms: 4,
        mlp: MlpShape::Gated {
            intermediate_size: t.intermediate_size,
        },
    }
}

fn moe_family_spec(cfg: &Glm4vMoeConfig) -> FamilyLoaderSpec {
    let t = cfg.effective_text_config();
    let head_dim = t.head_dim();
    FamilyLoaderSpec {
        hidden_size: t.hidden_size,
        vocab_size: t.vocab_size,
        intermediate_size: t.intermediate_size,
        num_hidden_layers: t.num_hidden_layers,
        mtp_layers: 0,
        num_attention_heads: t.num_attention_heads,
        max_position_embeddings: t.max_position_embeddings,
        tie_word_embeddings: t.tie_word_embeddings,
        num_kv_heads: t.num_key_value_heads,
        k_head_dim: head_dim,
        v_head_dim: head_dim,
        attention: AttentionSizing::Gqa {
            num_kv_heads: t.num_key_value_heads,
            head_dim,
            attention_bias: t.attention_bias,
            qk_norm: t.use_qk_norm,
        },
        windowed: None,
        layer_extras: 0,
        moe: Some(MoeSizing {
            n_routed_experts: t.n_routed_experts,
            moe_intermediate_size: t.moe_intermediate_size,
            first_k_dense_replace: t.first_k_dense_replace,
            moe_layer_freq: None,
            shared_intermediate: (t.n_shared_experts > 0)
                .then_some(t.moe_intermediate_size * t.n_shared_experts),
            correction_bias: t.router_config().method == RouterMethod::NoAuxTc,
        }),
        isq_head: vec![LM_HEAD, Q_PROJ, K_PROJ, V_PROJ, O_PROJ, STACKED_EXPERTS],
    }
}

impl MultimodalModelLoader for Glm4vLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        let cfg = Glm4vConfig::from_json(config)?;
        Ok(Box::new(Glm4vModel::new(
            &cfg,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Glm4vConfig::from_json(config)?))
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

    fn modalities(&self, config: &str) -> Result<Modalities> {
        let cfg = Glm4vConfig::from_json(config)?;
        let mut input = vec![SupportedModality::Text, SupportedModality::Vision];
        if !cfg.is_glm_ocr() {
            input.push(SupportedModality::Video);
        }
        Ok(Modalities {
            input,
            output: vec![SupportedModality::Text],
        })
    }

    fn video_frame_sampling(
        &self,
        config: &str,
        processor: &PreProcessorConfig,
    ) -> VideoFrameSampling {
        let seconds = Glm4vConfig::from_json(config).is_ok_and(|cfg| cfg.uses_seconds_timestamps());
        video_sampling(processor, seconds)
    }

    fn prefixer(&self, _config: &str) -> Arc<dyn MultimodalPromptPrefixer> {
        Arc::new(Glm4vPrefixer)
    }

    fn default_chat_template(&self, _config: &str) -> Option<String> {
        Some(CHAT_TEMPLATE.to_string())
    }

    fn get_device_for_tensor(
        &self,
        config: &str,
        _mapper: &dyn DeviceMapper,
        loading_isq: bool,
    ) -> Result<Arc<dyn Fn(String) -> DeviceForLoadTensor + Send + Sync + 'static>> {
        let cfg = Glm4vConfig::from_json(config)?;
        layer_indexed_device(
            TEXT_LAYER_INDEX_PATTERN,
            cfg.text_config.num_hidden_layers,
            loading_isq,
        )
    }
}

impl IsqModelLoader for Glm4vLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^model\.(?:language_model\.)?embed_tokens\.weight$",
            r"^lm_head\.(weight|bias)$",
        ])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"lm_head\.(weight|bias)$",
            r"layers\.(\d+)\.self_attn\.q_proj\.(weight|bias)$",
            r"layers\.(\d+)\.self_attn\.k_proj\.(weight|bias)$",
            r"layers\.(\d+)\.self_attn\.v_proj\.(weight|bias)$",
            r"layers\.(\d+)\.self_attn\.o_proj\.(weight|bias)$",
            r"layers\.(\d+)\.mlp\.gate_up_proj\.(weight|bias)$",
            r"layers\.(\d+)\.mlp\.down_proj\.(weight|bias)$",
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for Glm4vLoader {
    fn mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        let AutoDeviceMapParams::Multimodal {
            max_seq_len,
            max_batch_size,
            max_image_shape,
            max_num_images,
            ..
        } = params
        else {
            anyhow::bail!("Expected multimodal AutoDeviceMapParams for this model!")
        };
        let cfg = Glm4vConfig::from_json(config)?;
        let v = &cfg.vision_config;
        let m = v.spatial_merge_size.max(1);
        let image_tokens = max_image_patches(v.patch_size, m, *max_image_shape) / (m * m);
        let seq_len = max_seq_len.min(&ATTENTION_CHUNK_SIZE) + image_tokens * max_num_images;
        Ok(max_batch_size * cfg.text_config.num_attention_heads * seq_len * seq_len)
    }

    fn non_mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        let AutoDeviceMapParams::Multimodal {
            max_batch_size,
            max_image_shape,
            ..
        } = params
        else {
            anyhow::bail!("Expected multimodal AutoDeviceMapParams for this model!")
        };
        let cfg = Glm4vConfig::from_json(config)?;
        let v = cfg.glm4v_vision_config();
        let patches = max_image_patches(v.patch_size, v.spatial_merge_size, *max_image_shape);
        Ok(max_batch_size * patches * (v.intermediate_size + 4 * v.hidden_size))
    }

    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = Glm4vConfig::from_json(config)?;
        let text = standard_non_mapped_size_in_bytes(
            LanguageModelEnds {
                hidden_size: cfg.text_config.hidden_size,
                vocab_size: cfg.text_config.vocab_size,
                tie_word_embeddings: cfg
                    .tie_word_embeddings
                    .unwrap_or(cfg.text_config.tie_word_embeddings),
            },
            quantization,
            dtype,
            weight_pack_factor,
        )?;
        let vision_elems = cfg.glm4v_vision_config().weight_elems();
        Ok(text + vision_elems * dtype.size_in_bytes())
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        let cfg = Glm4vConfig::from_json(config)?;
        Ok(dense_decoder_shape(&cfg).layer_sizes_in_bytes(
            cfg.text_config.num_hidden_layers,
            dtype,
            weight_pack_factor,
        ))
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(Glm4vConfig::from_json(config)?
            .text_config
            .num_hidden_layers)
    }

    fn non_mapped_sub_models(&self) -> Option<Vec<NonMappedSubModel>> {
        Some(vec![NonMappedSubModel::Vision])
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = Glm4vConfig::from_json(config)?;
        Ok(Box::new(dense_decoder_shape(&cfg).model_config(
            cfg.text_config.num_hidden_layers,
            cfg.text_config.max_position_embeddings,
            cfg.text_config.sliding_window,
        )))
    }
}

impl MultimodalModelLoader for Glm4vMoeLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        let cfg = Glm4vMoeConfig::from_json(config)?;
        Ok(Box::new(Glm4vMoeModel::new(
            &cfg,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Glm4vMoeConfig::from_json(config)?))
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
            input: vec![
                SupportedModality::Text,
                SupportedModality::Vision,
                SupportedModality::Video,
            ],
            output: vec![SupportedModality::Text],
        })
    }

    fn video_frame_sampling(
        &self,
        config: &str,
        processor: &PreProcessorConfig,
    ) -> VideoFrameSampling {
        let seconds =
            Glm4vMoeConfig::from_json(config).is_ok_and(|cfg| cfg.uses_seconds_timestamps());
        video_sampling(processor, seconds)
    }

    fn prefixer(&self, _config: &str) -> Arc<dyn MultimodalPromptPrefixer> {
        Arc::new(Glm4vPrefixer)
    }

    fn default_chat_template(&self, _config: &str) -> Option<String> {
        Some(CHAT_TEMPLATE.to_string())
    }

    fn get_device_for_tensor(
        &self,
        config: &str,
        _mapper: &dyn DeviceMapper,
        loading_isq: bool,
    ) -> Result<Arc<dyn Fn(String) -> DeviceForLoadTensor + Send + Sync + 'static>> {
        let cfg = Glm4vMoeConfig::from_json(config)?;
        layer_indexed_device(
            TEXT_LAYER_INDEX_PATTERN,
            cfg.text_config.num_hidden_layers,
            loading_isq,
        )
    }
}

impl IsqModelLoader for Glm4vMoeLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^model\.(?:language_model\.)?embed_tokens\.weight$",
            r"^lm_head\.(weight|bias)$",
        ])
    }

    fn isq_layer_regexes(&self, config: &str) -> Result<Vec<Regex>> {
        let cfg = Glm4vMoeConfig::from_json(config)?;
        moe_family_spec(&cfg).isq_layer_regexes()
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }

    fn isq_layer_regexes_moqe(&self, _config: &str) -> Result<Vec<Regex>> {
        FamilyLoaderSpec::isq_layer_regexes_moqe()
    }

    fn immediate_isq_predicates_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes_moqe(config)
    }
}

impl DeviceMappedModelLoader for Glm4vMoeLoader {
    fn mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        let AutoDeviceMapParams::Multimodal {
            max_seq_len,
            max_batch_size,
            max_image_shape,
            max_num_images,
            ..
        } = params
        else {
            anyhow::bail!("Expected multimodal AutoDeviceMapParams for this model!")
        };
        let cfg = Glm4vMoeConfig::from_json(config)?;
        let v = &cfg.vision_config;
        let m = v.spatial_merge_size.max(1);
        let image_tokens = max_image_patches(v.patch_size, m, *max_image_shape) / (m * m);
        let seq_len = max_seq_len.min(&ATTENTION_CHUNK_SIZE) + image_tokens * max_num_images;
        Ok(max_batch_size * cfg.text_config.num_attention_heads * seq_len * seq_len)
    }

    fn non_mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        let AutoDeviceMapParams::Multimodal {
            max_batch_size,
            max_image_shape,
            ..
        } = params
        else {
            anyhow::bail!("Expected multimodal AutoDeviceMapParams for this model!")
        };
        let cfg = Glm4vMoeConfig::from_json(config)?;
        let v = cfg.glm4v_vision_config();
        let patches = max_image_patches(v.patch_size, v.spatial_merge_size, *max_image_shape);
        Ok(max_batch_size * patches * (v.intermediate_size + 4 * v.hidden_size))
    }

    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = Glm4vMoeConfig::from_json(config)?;
        let text = moe_family_spec(&cfg).non_mapped_size_in_bytes(
            dtype,
            weight_pack_factor,
            quantization,
        )?;
        let vision_elems = cfg.glm4v_vision_config().weight_elems();
        Ok(text + vision_elems * dtype.size_in_bytes())
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        let cfg = Glm4vMoeConfig::from_json(config)?;
        Ok(moe_family_spec(&cfg).layer_sizes_in_bytes(dtype, weight_pack_factor))
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(Glm4vMoeConfig::from_json(config)?
            .text_config
            .num_hidden_layers)
    }

    fn non_mapped_sub_models(&self) -> Option<Vec<NonMappedSubModel>> {
        Some(vec![NonMappedSubModel::Vision])
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = Glm4vMoeConfig::from_json(config)?;
        Ok(moe_family_spec(&cfg).model_config())
    }
}
