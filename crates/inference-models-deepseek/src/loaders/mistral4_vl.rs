use super::*;

use crate::mistral4::{MistralSmall4Config, MistralSmall4Model};

/// `MultimodalLoader` for Mistral Small 4 (`Mistral3ForConditionalGeneration` with `text_config.model_type == "mistral4"`).
pub struct MistralSmall4Loader;

pub struct MistralSmall4Prefixer;

impl MultimodalPromptPrefixer for MistralSmall4Prefixer {}

fn isq_regexes_mistral4_vl() -> Result<Vec<Regex>> {
    isq_regexes(&[
        r"^language_model\.lm_head\.(weight|bias)$",
        r"^language_model\.model\.layers\.(\d+)\.self_attn\.(q_proj|q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj|o_proj)\.(weight|bias)$",
        r"^language_model\.model\.layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.(weight|bias)$",
        r"^language_model\.model\.layers\.(\d+)\.mlp\.shared_experts\.(gate_proj|up_proj|down_proj)\.(weight|bias)$",
        r"^language_model\.model\.layers\.(\d+)\.mlp\.experts\.(\d+\.)?(gate_proj|up_proj|down_proj|gate_up_proj)\.weight$",
    ])
}

impl MultimodalModelLoader for MistralSmall4Loader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        let cfg = MistralSmall4Config::from_json(config)?;
        Ok(Box::new(MistralSmall4Model::new(
            &cfg,
            vb,
            self.is_gptx_for(config, &normal_loading_metadata)?,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(MistralSmall4Config::from_json(config)?))
    }

    fn supports_paged_attention(&self, _config: &str) -> bool {
        true
    }

    fn supports_encoder_cache(&self, _config: &str) -> bool {
        true
    }

    fn supports_prefix_cacher(&self, _config: &str) -> bool {
        true
    }

    fn prefixer(&self, _config: &str) -> Arc<dyn MultimodalPromptPrefixer> {
        Arc::new(MistralSmall4Prefixer)
    }

    fn modalities(&self, _config: &str) -> Result<Modalities> {
        Ok(Modalities {
            input: vec![SupportedModality::Text, SupportedModality::Vision],
            output: vec![SupportedModality::Text],
        })
    }
}

impl IsqModelLoader for MistralSmall4Loader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^language_model\.model\.embed_tokens\.weight$",
            r"^language_model\.lm_head\.(weight|bias)$",
        ])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes_mistral4_vl()
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for MistralSmall4Loader {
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
        let cfg = MistralSmall4Config::from_json(config)?;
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
        let cfg = MistralSmall4Config::from_json(config)?;
        let text = &cfg.text_config;
        let (embed_pack, head_pack) = super::language_model_pack_factors_with_aliases(
            quantization,
            &["language_model.model.embed_tokens.weight"],
            &["language_model.lm_head.weight"],
            text.tie_word_embeddings,
            dtype,
            weight_pack_factor,
        )?;
        let embed = text.hidden_size * text.vocab_size / embed_pack;
        let head = if text.tie_word_embeddings {
            0
        } else {
            text.hidden_size * text.vocab_size / head_pack
        };
        let v = &cfg.vision_config;
        let vision_elems = v.num_hidden_layers
            * (4 * v.hidden_size * v.hidden_size + 3 * v.hidden_size * v.intermediate_size);
        Ok((embed + head + text.hidden_size + vision_elems) * dtype.size_in_bytes())
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        let cfg = MistralSmall4Config::from_json(config)?;
        let text = &cfg.text_config;
        let experts = text.n_routed_experts.unwrap_or(0)
            * 3
            * (text.hidden_size * text.moe_intermediate_size / weight_pack_factor);
        let shared = text.n_shared_experts.unwrap_or(0)
            * 3
            * (text.hidden_size * text.moe_intermediate_size / weight_pack_factor);
        let attn = (text.kv_lora_rank + text.qk_rope_head_dim) * text.hidden_size
            + text.num_attention_heads
                * (text.qk_nope_head_dim + text.v_head_dim)
                * text.kv_lora_rank
            + text.num_attention_heads * text.v_head_dim * text.hidden_size;
        let bytes = (attn + experts + shared) * dtype.size_in_bytes();
        Ok(vec![bytes; text.num_hidden_layers])
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(MistralSmall4Config::from_json(config)?
            .text_config
            .num_hidden_layers)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = &MistralSmall4Config::from_json(config)?.text_config;
        Ok(Box::new(ModelConfigMetadata {
            max_seq_len: cfg.max_position_embeddings,
            num_layers: cfg.num_hidden_layers,
            hidden_size: cfg.hidden_size,
            num_kv_heads: cfg.num_attention_heads,
            num_attn_heads: cfg.num_attention_heads,
            sliding_window: None,
            k_head_dim: cfg.qk_rope_head_dim + cfg.qk_nope_head_dim,
            v_head_dim: cfg.v_head_dim,
            kv_cache_layout: inference_nn::paged_attention::KvCacheLayout::Standard,
        }))
    }

    fn non_mapped_sub_models(&self) -> Option<Vec<NonMappedSubModel>> {
        Some(vec![NonMappedSubModel::Vision])
    }
}
