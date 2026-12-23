use super::*;

use crate::mimo_v2::multimodal::{MimoV2MmConfig, MimoV2MmModel};

/// `MultimodalModelLoader` for Xiaomi MiMo V2.5 vision + audio
/// (`MiMoV2VLForConditionalGeneration` / `MiMoV2OmniForConditionalGeneration`).
pub struct MimoV2MmLoader;

pub struct MimoV2MmPrefixer;

impl MultimodalPromptPrefixer for MimoV2MmPrefixer {}

impl MultimodalModelLoader for MimoV2MmLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        let cfg = MimoV2MmConfig::from_json(config)?;
        Ok(Box::new(MimoV2MmModel::new(
            &cfg,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(MimoV2MmConfig::from_json(config)?))
    }

    fn supports_paged_attention(&self, _config: &str) -> bool {
        false
    }

    fn supports_encoder_cache(&self, _config: &str) -> bool {
        true
    }

    fn supports_prefix_cacher(&self, _config: &str) -> bool {
        true
    }

    fn prefixer(&self, _config: &str) -> Arc<dyn MultimodalPromptPrefixer> {
        Arc::new(MimoV2MmPrefixer)
    }

    fn modalities(&self, config: &str) -> Result<Modalities> {
        let cfg = MimoV2MmConfig::from_json(config)?;
        let mut input = vec![SupportedModality::Text, SupportedModality::Vision];
        if cfg.audio_config.is_some() {
            input.push(SupportedModality::Audio);
        }
        Ok(Modalities {
            input,
            output: vec![SupportedModality::Text],
        })
    }
}

impl IsqModelLoader for MimoV2MmLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^language_model\.model\.embed_tokens\.weight$",
            r"^language_model\.lm_head\.(weight|bias)$",
        ])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^language_model\.lm_head\.(weight|bias)$",
            r"^language_model\.model\.layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|qkv_proj|o_proj)\.weight$",
            r"^language_model\.model\.layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$",
            r"^language_model\.model\.layers\.(\d+)\.mlp\.shared_experts\.(gate_proj|up_proj|down_proj)\.weight$",
            r"^language_model\.model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$",
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for MimoV2MmLoader {
    fn mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        let AutoDeviceMapParams::Multimodal {
            max_seq_len,
            max_batch_size,
            ..
        } = params
        else {
            anyhow::bail!("Expected multimodal AutoDeviceMapParams for this model!")
        };
        let cfg = MimoV2MmConfig::from_json(config)?;
        let seq = *max_seq_len.min(&ATTENTION_CHUNK_SIZE);
        Ok(max_batch_size * cfg.text_config.num_attention_heads * seq * seq)
    }

    fn non_mapped_max_act_size_elems(
        &self,
        _config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        let AutoDeviceMapParams::Multimodal {
            max_batch_size,
            max_image_shape,
            max_num_images,
            ..
        } = params
        else {
            anyhow::bail!("Expected multimodal AutoDeviceMapParams for this model!")
        };
        Ok(max_batch_size * max_num_images * max_image_shape.0 * max_image_shape.1)
    }

    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = MimoV2MmConfig::from_json(config)?;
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
        let vis_elems = cfg.vision_config.num_hidden_layers
            * (4 * cfg.vision_config.hidden_size * cfg.vision_config.hidden_size
                + 2 * cfg.vision_config.hidden_size * cfg.vision_config.intermediate_size);
        let audio_elems = cfg.audio_config.as_ref().map_or(0, |a| {
            a.num_hidden_layers * (4 * a.d_model * a.d_model + 2 * a.d_model * a.intermediate_size)
                + a.rvq_num_quantizers * a.rvq_codebook_size * a.effective_rvq_dim()
        });
        Ok(ends + (vis_elems + audio_elems) / weight_pack_factor * dtype.size_in_bytes())
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        let cfg = MimoV2MmConfig::from_json(config)?;
        let text_json = serde_json::to_string(&cfg.text_config)?;
        MimoV2Loader.layer_sizes_in_bytes(&text_json, dtype, weight_pack_factor, None)
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(MimoV2MmConfig::from_json(config)?
            .text_config
            .num_hidden_layers)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let text = &MimoV2MmConfig::from_json(config)?.text_config;
        Ok(Box::new(ModelConfigMetadata {
            max_seq_len: text.max_position_embeddings,
            num_layers: text.num_hidden_layers,
            hidden_size: text.hidden_size,
            num_kv_heads: text.num_key_value_heads,
            num_attn_heads: text.num_attention_heads,
            sliding_window: text.sliding_window_size,
            k_head_dim: text.head_dim,
            v_head_dim: text.v_head_dim.unwrap_or(text.head_dim),
            kv_cache_layout: inference_nn::paged_attention::KvCacheLayout::Standard,
        }))
    }
}
