use inference_tensor::Device;

use super::*;

/// Automatically selects a MultimodalModelLoader implementation based on the JSON `architectures` field.
pub struct AutoMultimodalLoader;

impl AutoMultimodalLoader {
    pub(crate) fn loader_type(config: &str) -> Result<MultimodalLoaderType> {
        let auto_cfg: AutoMultimodalLoaderConfig = serde_json::from_str(config)?;
        inference_nn::loaders::refuse_original_janus(config)?;

        if inference_nn::loaders::is_nemochonk_params(config) {
            return Ok(MultimodalLoaderType::NemoChonkVl);
        }

        // Voxtral: params.json has `multimodal` but no `architectures`
        if auto_cfg.multimodal.is_some() && auto_cfg.architectures.is_empty() {
            once_log_debug("Automatic loader type determined to be `voxtral`");
            return Ok(MultimodalLoaderType::Voxtral);
        }

        if let Some(tp) = inference_nn::loaders::loader_named_by_text_config(config) {
            once_log_debug(format!("Automatic loader type determined to be `{tp}`"));
            return Ok(tp);
        }

        if auto_cfg.architectures.len() != 1 {
            anyhow::bail!("Expected exactly one architecture in config");
        }

        let name = &auto_cfg.architectures[0];
        let mut tp = MultimodalLoaderType::from_causal_lm_name(name)?;
        if tp == MultimodalLoaderType::Mistral3
            && auto_cfg
                .text_config
                .as_ref()
                .and_then(|tc| tc.model_type.as_deref())
                == Some("mistral4")
        {
            tp = MultimodalLoaderType::MistralSmall4;
        }

        once_log_debug(format!("Automatic loader type determined to be `{tp}`"));
        Ok(tp)
    }

    fn get_loader(config: &str) -> Result<Box<dyn MultimodalModelLoader>> {
        Self::loader_type(config)?.loader()
    }
}

impl MultimodalModelLoader for AutoMultimodalLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        Self::get_loader(config)?.load(config, vb, normal_loading_metadata, attention_mechanism)
    }
    fn runtime_config<'a>(
        &self,
        config: &'a str,
        max_model_len: Option<usize>,
    ) -> Result<Cow<'a, str>> {
        Self::get_loader(config)?.runtime_config(config, max_model_len)
    }
    fn with_processor_budgets<'a>(
        &self,
        config: &'a str,
        preprocessor: &PreProcessorConfig,
    ) -> Result<Cow<'a, str>> {
        Self::get_loader(config)?.with_processor_budgets(config, preprocessor)
    }

    fn is_gptx(&self, config: &str) -> bool {
        Self::get_loader(config)
            .expect("AutoMultimodalLoader get_loader")
            .is_gptx(config)
    }
    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Self::get_loader(config)?.get_config_repr(config)
    }
    fn supports_paged_attention(&self, config: &str) -> bool {
        Self::get_loader(config)
            .expect("AutoMultimodalLoader")
            .supports_paged_attention(config)
    }
    fn supports_paged_attention_on(&self, config: &str, device: &Device) -> bool {
        Self::get_loader(config)
            .expect("AutoMultimodalLoader")
            .supports_paged_attention_on(config, device)
    }
    fn supports_encoder_cache(&self, config: &str) -> bool {
        Self::get_loader(config)
            .expect("AutoMultimodalLoader")
            .supports_encoder_cache(config)
    }
    fn modalities(&self, config: &str) -> Result<Modalities> {
        Self::get_loader(config)?.modalities(config)
    }
    fn supports_prefix_cacher(&self, config: &str) -> bool {
        Self::get_loader(config)
            .expect("AutoMultimodalLoader")
            .supports_prefix_cacher(config)
    }
    fn auto_device_map_params(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<AutoDeviceMapParams> {
        Self::get_loader(config)?.auto_device_map_params(config, params)
    }

    fn prefixer(&self, config: &str) -> Arc<dyn MultimodalPromptPrefixer> {
        Self::get_loader(config)
            .expect("AutoMultimodalLoader")
            .prefixer(config)
    }

    fn audio_transcriber(&self, config: &str) -> Option<inference_nn::loaders::AudioTranscriber> {
        Self::get_loader(config)
            .expect("AutoMultimodalLoader")
            .audio_transcriber(config)
    }

    fn output_special_tokens(&self, config: &str) -> bool {
        Self::get_loader(config).is_ok_and(|loader| loader.output_special_tokens(config))
    }

    fn aligns_with_own_tokenizer(&self, config: &str) -> bool {
        Self::get_loader(config).is_ok_and(|loader| loader.aligns_with_own_tokenizer(config))
    }

    fn video_frame_sampling(
        &self,
        config: &str,
        processor: &crate::vision_models::preprocessor_config::PreProcessorConfig,
    ) -> crate::VideoFrameSampling {
        Self::get_loader(config)
            .expect("AutoMultimodalLoader")
            .video_frame_sampling(config, processor)
    }

    fn default_chat_template(&self, config: &str) -> Option<String> {
        Self::get_loader(config).ok()?.default_chat_template(config)
    }

    fn encoder_chat_template(&self, config: &str, source: &str) -> Option<String> {
        Self::get_loader(config)
            .ok()?
            .encoder_chat_template(config, source)
    }

    fn template_overrides_checkpoint(&self, config: &str) -> bool {
        Self::get_loader(config).is_ok_and(|loader| loader.template_overrides_checkpoint(config))
    }

    fn default_bos_eos(&self, config: &str) -> Option<(String, String)> {
        Self::get_loader(config).ok()?.default_bos_eos(config)
    }

    fn with_companion_config(
        &self,
        config: &str,
        companion: &str,
        tokenizer: &str,
    ) -> Result<String> {
        Self::get_loader(config)?.with_companion_config(config, companion, tokenizer)
    }
    fn get_device_for_tensor(
        &self,
        config: &str,
        mapper: &dyn DeviceMapper,
        loading_isq: bool,
    ) -> Result<Arc<dyn Fn(String) -> DeviceForLoadTensor + Send + Sync + 'static>> {
        Self::get_loader(config)?.get_device_for_tensor(config, mapper, loading_isq)
    }
}

impl IsqModelLoader for AutoMultimodalLoader {
    fn promoted_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        Self::get_loader(config)?.promoted_isq_predicates(config)
    }

    fn isq_layer_regexes(&self, config: &str) -> Result<Vec<Regex>> {
        Self::get_loader(config)?.isq_layer_regexes(config)
    }
    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        Self::get_loader(config)?.immediate_isq_predicates(config)
    }
    fn isq_layer_regexes_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        Self::get_loader(config)?.isq_layer_regexes_moqe(config)
    }
    fn immediate_isq_predicates_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        Self::get_loader(config)?.immediate_isq_predicates_moqe(config)
    }
}

impl DeviceMappedModelLoader for AutoMultimodalLoader {
    fn mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        Self::get_loader(config)?.mapped_max_act_size_elems(config, params)
    }
    fn non_mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        Self::get_loader(config)?.non_mapped_max_act_size_elems(config, params)
    }
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        Self::get_loader(config)?.non_mapped_size_in_bytes(
            config,
            dtype,
            weight_pack_factor,
            quantization,
            _matformer_config,
        )
    }
    fn untied_embedding_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
    ) -> Result<Option<usize>> {
        Self::get_loader(config)?.untied_embedding_size_in_bytes(
            config,
            dtype,
            weight_pack_factor,
            quantization,
        )
    }
    fn non_mapped_layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
    ) -> Result<Vec<usize>> {
        Self::get_loader(config)?.non_mapped_layer_sizes_in_bytes(config, dtype, weight_pack_factor)
    }
    fn prompt_activation_bytes_per_token(&self, config: &str) -> Result<Option<usize>> {
        Self::get_loader(config)?.prompt_activation_bytes_per_token(config)
    }
    fn longest_media_tokens(
        &self,
        config: &str,
        preprocessor: &PreProcessorConfig,
        max_edge: Option<u32>,
    ) -> Result<Option<usize>> {
        Self::get_loader(config)?.longest_media_tokens(config, preprocessor, max_edge)
    }
    fn residual_activations(&self, config: &str) -> bool {
        Self::get_loader(config).is_ok_and(|loader| loader.residual_activations(config))
    }
    fn f32_by_default(&self, config: &str) -> bool {
        Self::get_loader(config).is_ok_and(|loader| loader.f32_by_default(config))
    }
    fn f16_overflows(&self, config: &str) -> bool {
        Self::get_loader(config).is_ok_and(|loader| loader.f16_overflows(config))
    }
    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        Self::get_loader(config)?.layer_sizes_in_bytes(
            config,
            dtype,
            weight_pack_factor,
            _matformer_config,
        )
    }
    fn non_mapped_sub_models_for_config(
        &self,
        config: &str,
    ) -> Result<Option<Vec<NonMappedSubModel>>> {
        Self::get_loader(config)?.non_mapped_sub_models_for_config(config)
    }
    fn num_layers(&self, config: &str) -> Result<usize> {
        Self::get_loader(config)?.num_layers(config)
    }
    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        Self::get_loader(config)?.model_config(config)
    }
    fn sliced_model_config(
        &self,
        config: &str,
        slice: &MatformerSliceConfig,
    ) -> Result<Box<dyn ModelConfigLike>> {
        Self::get_loader(config)?.sliced_model_config(config, slice)
    }
}

#[derive(inference_json::FromJson)]
struct AutoMultimodalLoaderConfig {
    #[serde(default)]
    architectures: Vec<String>,
    /// Voxtral params.json uses a `multimodal` key instead of `architectures`.
    #[serde(default)]
    multimodal: Option<serde_json::Value>,
    #[serde(default)]
    text_config: Option<AutoTextConfig>,
}

#[derive(inference_json::FromJson)]
struct AutoTextConfig {
    #[serde(default)]
    model_type: Option<String>,
}
