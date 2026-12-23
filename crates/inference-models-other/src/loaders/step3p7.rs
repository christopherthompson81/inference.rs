use super::*;

use crate::step3p5::vision::{Step3p7Config, Step3p7Model};

/// `MultimodalModelLoader` for StepFun Step-3.7-Flash (`Step3p7ForConditionalGeneration`).
pub struct Step3p7Loader;

pub struct Step3p7Prefixer;

impl MultimodalPromptPrefixer for Step3p7Prefixer {}

impl MultimodalModelLoader for Step3p7Loader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        let cfg = Step3p7Config::from_json(config)?;
        Ok(Box::new(Step3p7Model::new(
            &cfg,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Step3p7Config::from_json(config)?))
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
        Arc::new(Step3p7Prefixer)
    }

    fn modalities(&self, _config: &str) -> Result<Modalities> {
        Ok(Modalities {
            input: vec![SupportedModality::Text, SupportedModality::Vision],
            output: vec![SupportedModality::Text],
        })
    }
}

impl IsqModelLoader for Step3p7Loader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^language_model\.model\.embed_tokens\.weight$",
            r"^language_model\.lm_head\.(weight|bias)$",
        ])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^language_model\.lm_head\.(weight|bias)$",
            r"^language_model\.model\.layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj|g_proj)\.weight$",
            r"^language_model\.model\.layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$",
            r"^language_model\.model\.layers\.(\d+)\.moe\.share_expert\.(gate_proj|up_proj|down_proj)\.weight$",
            r"^language_model\.model\.layers\.(\d+)\.moe\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$",
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for Step3p7Loader {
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
        let cfg = Step3p7Config::from_json(config)?;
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
        let cfg = Step3p7Config::from_json(config)?;
        let text = &cfg.text_config;
        let text_bytes = standard_non_mapped_size_in_bytes(
            LanguageModelEnds {
                hidden_size: text.hidden_size,
                vocab_size: text.vocab_size,
                tie_word_embeddings: text.tie_word_embeddings,
            },
            quantization,
            dtype,
            weight_pack_factor,
        )?;
        let v = &cfg.vision_config;
        let vision_elems = v.num_hidden_layers
            * (4 * v.hidden_size * v.hidden_size + 2 * v.hidden_size * v.intermediate_size);
        Ok(text_bytes + vision_elems * dtype.size_in_bytes())
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        let cfg = Step3p7Config::from_json(config)?;
        let text = &cfg.text_config;
        let head_dim = text.head_dim();
        let mut sizes = Vec::with_capacity(text.num_hidden_layers);
        for i in 0..text.num_hidden_layers {
            let q = text.num_heads_for_layer(i) * head_dim;
            let kv = text.num_attention_groups * head_dim;
            let attn = text.hidden_size * (q + 2 * kv) + q * text.hidden_size;
            let mlp = if text.is_moe_layer(i) {
                text.moe_num_experts * 3 * text.hidden_size * text.expert_intermediate_size()
                    + 3 * text.hidden_size * text.shared_intermediate_size()
            } else {
                3 * text.hidden_size * text.intermediate_size
            };
            sizes.push((attn + mlp) / weight_pack_factor * dtype.size_in_bytes());
        }
        Ok(sizes)
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(Step3p7Config::from_json(config)?
            .text_config
            .num_hidden_layers)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let text = &Step3p7Config::from_json(config)?.text_config;
        Ok(Box::new(ModelConfigMetadata {
            max_seq_len: text.max_position_embeddings,
            num_layers: text.num_hidden_layers,
            hidden_size: text.hidden_size,
            num_kv_heads: text.num_attention_groups,
            num_attn_heads: text.num_attention_heads,
            sliding_window: text.sliding_window,
            k_head_dim: text.head_dim(),
            v_head_dim: text.head_dim(),
            kv_cache_layout: inference_nn::paged_attention::KvCacheLayout::Standard,
        }))
    }

    fn non_mapped_sub_models(&self) -> Option<Vec<NonMappedSubModel>> {
        Some(vec![NonMappedSubModel::Vision])
    }
}
