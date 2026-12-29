use inference_tensor::Device;

use super::*;

/// Load a model based on the Hugging Face Transformers -CausalLM model class
pub struct AutoNormalLoader;

#[derive(inference_json::FromJson)]
struct AutoNormalLoaderConfig {
    #[serde(default)]
    architectures: Vec<String>,
    model_type: Option<String>,
}

impl AutoNormalLoader {
    fn get_loader(config: &str) -> Result<Box<dyn NormalModelLoader>> {
        let auto_cfg: AutoNormalLoaderConfig = serde_json::from_str(config)?;
        if auto_cfg.architectures.is_empty()
            && let Some(tp) = auto_cfg
                .model_type
                .as_deref()
                .and_then(NormalLoaderType::from_model_type)
        {
            once_log_debug(format!("Automatic loader type determined to be `{tp}`"));
            return tp.loader();
        }
        if auto_cfg.architectures.len() != 1 {
            anyhow::bail!("Expected to have one name for `architectures` config field.")
        }

        let name = &auto_cfg.architectures[0];

        let tp = match NormalLoaderType::from_causal_lm_name(name) {
            Ok(tp) => tp,
            // a multimodal class with no multimodal loader runs its text model
            Err(err) => {
                let value: serde_json::Value = serde_json::from_str(config)?;
                value["text_config"]["model_type"]
                    .as_str()
                    .and_then(NormalLoaderType::from_model_type)
                    .ok_or(err)?
            }
        };

        once_log_debug(format!("Automatic loader type determined to be `{tp}`"));

        tp.loader()
    }
}

impl NormalModelLoader for AutoNormalLoader {
    fn runtime_config<'a>(
        &self,
        config: &'a str,
        max_model_len: Option<usize>,
    ) -> Result<Cow<'a, str>> {
        Self::get_loader(config)?.runtime_config(config, max_model_len)
    }

    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        Self::get_loader(config)?.load(config, vb, normal_loading_metadata, attention_mechanism)
    }
    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Self::get_loader(config)?.get_config_repr(config)
    }
    fn supports_paged_attention(&self, config: &str) -> Result<bool> {
        Self::get_loader(config)?.supports_paged_attention(config)
    }
    fn supports_paged_attention_on(&self, config: &str, device: &Device) -> Result<bool> {
        Self::get_loader(config)?.supports_paged_attention_on(config, device)
    }
    fn is_gptx(&self, config: &str) -> Result<bool> {
        Self::get_loader(config)?.is_gptx(config)
    }
    fn default_bos_eos(&self, config: &str) -> Option<(String, String)> {
        Self::get_loader(config).ok()?.default_bos_eos(config)
    }
    fn default_chat_template(&self, config: &str) -> Option<String> {
        Self::get_loader(config).ok()?.default_chat_template(config)
    }

    fn encoder_chat_template(&self, config: &str, source: &str) -> Option<String> {
        Self::get_loader(config)
            .ok()?
            .encoder_chat_template(config, source)
    }
}

impl IsqModelLoader for AutoNormalLoader {
    fn promoted_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        Self::get_loader(config)?.promoted_isq_predicates(config)
    }
    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        Self::get_loader(config)?.immediate_isq_predicates(config)
    }
    fn immediate_isq_predicates_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        Self::get_loader(config)?.immediate_isq_predicates_moqe(config)
    }
    fn isq_layer_regexes(&self, config: &str) -> Result<Vec<Regex>> {
        Self::get_loader(config)?.isq_layer_regexes(config)
    }
    fn isq_layer_regexes_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        Self::get_loader(config)?.isq_layer_regexes_moqe(config)
    }
}

impl DeviceMappedModelLoader for AutoNormalLoader {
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
    fn num_layers(&self, config: &str) -> Result<usize> {
        Self::get_loader(config)?.num_layers(config)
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
    fn mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &super::AutoDeviceMapParams,
    ) -> Result<usize> {
        Self::get_loader(config)?.mapped_max_act_size_elems(config, params)
    }
    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        Self::get_loader(config)?.model_config(config)
    }

    fn model_config_for(
        &self,
        config: &str,
        device: &inference_tensor::Device,
        paged: Option<crate::paged_attention::PagedKvLayout>,
    ) -> Result<Box<dyn ModelConfigLike>> {
        Self::get_loader(config)?.model_config_for(config, device, paged)
    }
}
