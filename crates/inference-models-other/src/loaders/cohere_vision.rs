use super::*;

use crate::cohere::vision::{Cohere2VisionConfig, Cohere2VisionModel};

/// `MultimodalModelLoader` for Command A Vision (`Cohere2VisionForConditionalGeneration`).
pub struct Cohere2VisionLoader;

pub struct Cohere2VisionPrefixer;

impl MultimodalPromptPrefixer for Cohere2VisionPrefixer {}

impl MultimodalModelLoader for Cohere2VisionLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        let cfg = Cohere2VisionConfig::from_json(config)?;
        Ok(Box::new(Cohere2VisionModel::new(
            &cfg,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Cohere2VisionConfig::from_json(config)?))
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
        Arc::new(Cohere2VisionPrefixer)
    }

    fn modalities(&self, _config: &str) -> Result<Modalities> {
        Ok(Modalities {
            input: vec![SupportedModality::Text, SupportedModality::Vision],
            output: vec![SupportedModality::Text],
        })
    }
}

impl IsqModelLoader for Cohere2VisionLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^language_model\.model\.embed_tokens\.weight$",
            r"^language_model\.lm_head\.(weight|bias)$",
        ])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^language_model\.lm_head\.(weight|bias)$",
            r"^language_model\.model\.layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$",
            r"^language_model\.model\.layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$",
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for Cohere2VisionLoader {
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
        let cfg = Cohere2VisionConfig::from_json(config)?;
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
        let cfg = Cohere2VisionConfig::from_json(config)?;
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
        let vision_bytes = cfg.vision_config.weight_elems() * dtype.size_in_bytes();
        Ok(text_bytes + vision_bytes)
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        let cfg = Cohere2VisionConfig::from_json(config)?;
        let text = &cfg.text_config;
        Ok(DecoderLayerShape {
            hidden_size: text.hidden_size,
            num_attention_heads: text.num_attention_heads,
            num_key_value_heads: text.num_kv_heads(),
            head_dim: text.head_dim(),
            qkv_bias: false,
            o_bias: false,
            qk_norm: text.use_qk_norm,
            norms: 1,
            mlp: MlpShape::Gated {
                intermediate_size: text.intermediate_size,
            },
        }
        .layer_sizes_in_bytes(text.num_hidden_layers, dtype, weight_pack_factor))
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(Cohere2VisionConfig::from_json(config)?
            .text_config
            .num_hidden_layers)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let text = &Cohere2VisionConfig::from_json(config)?.text_config;
        Ok(Box::new(
            DecoderLayerShape {
                hidden_size: text.hidden_size,
                num_attention_heads: text.num_attention_heads,
                num_key_value_heads: text.num_kv_heads(),
                head_dim: text.head_dim(),
                qkv_bias: false,
                o_bias: false,
                qk_norm: text.use_qk_norm,
                norms: 1,
                mlp: MlpShape::Gated {
                    intermediate_size: text.intermediate_size,
                },
            }
            .model_config(
                text.num_hidden_layers,
                text.max_seq_len(),
                text.sliding_window,
            ),
        ))
    }

    fn non_mapped_sub_models(&self) -> Option<Vec<NonMappedSubModel>> {
        Some(vec![NonMappedSubModel::Vision])
    }
}
