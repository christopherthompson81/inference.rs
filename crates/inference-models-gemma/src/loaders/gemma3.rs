use super::*;

/// `MultimodalLoader` for an Gemma 3 model.
pub struct Gemma3Loader;

impl MultimodalModelLoader for Gemma3Loader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        let cfg = Gemma3Config::from_json(config)?;
        Ok(Box::new(Gemma3Model::new(
            &cfg,
            vb,
            self.is_gptx_for(config, &normal_loading_metadata)?,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        let config = Gemma3Config::from_json(config)?;
        Ok(Box::new(config))
    }
    fn supports_paged_attention(&self, _config: &str) -> bool {
        true
    }
    fn supports_encoder_cache(&self, config: &str) -> bool {
        serde_json::from_str::<serde_json::Value>(config).is_ok_and(|config| {
            config
                .get("vision_config")
                .is_some_and(|vision_config| !vision_config.is_null())
        })
    }
    fn supports_prefix_cacher(&self, _config: &str) -> bool {
        true
    }
    fn prefixer(&self, _config: &str) -> Arc<dyn MultimodalPromptPrefixer> {
        Arc::new(Gemma3Prefixer)
    }
    fn auto_device_map_params(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<AutoDeviceMapParams> {
        Ok(match Gemma3Config::from_json(config)? {
            Gemma3Config::Text(_) => AutoDeviceMapParams::Text {
                max_seq_len: params.max_seq_len(),
                max_batch_size: params.max_batch_size(),
            },
            Gemma3Config::WithVision { .. } => params.maybe_promote_to_multimodal(),
        })
    }
    fn modalities(&self, config: &str) -> Result<Modalities> {
        let config = Gemma3Config::from_json(config)?;
        Ok(Modalities {
            input: match config {
                Gemma3Config::Text(_) => vec![SupportedModality::Text],
                Gemma3Config::WithVision { .. } => {
                    vec![SupportedModality::Text, SupportedModality::Vision]
                }
            },
            output: vec![SupportedModality::Text],
        })
    }
}

impl IsqModelLoader for Gemma3Loader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^(model|language_model\.model)\.embed_tokens\.weight$",
            r"^(lm_head|language_model\.lm_head)\.(weight|bias)$",
        ])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"lm_head\.(weight|bias)$",
            // Attention
            r"layers\.(\d+)\.self_attn\.q_proj\.(weight|bias)$",
            r"layers\.(\d+)\.self_attn\.k_proj\.(weight|bias)$",
            r"layers\.(\d+)\.self_attn\.v_proj\.(weight|bias)$",
            r"layers\.(\d+)\.self_attn\.o_proj\.(weight|bias)$",
            // MLP
            r"layers\.(\d+)\.mlp\.gate_proj\.(weight|bias)$",
            r"layers\.(\d+)\.mlp\.up_proj\.(weight|bias)$",
            r"layers\.(\d+)\.mlp\.down_proj\.(weight|bias)$",
        ])
    }
    fn immediate_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^(?:language_model\.)?lm_head\.(weight|bias)$",
            // Attention
            r"^(?:language_model\.)?model\.layers\.(\d+)\.self_attn\.q_proj\.(weight|bias)$",
            r"^(?:language_model\.)?model\.layers\.(\d+)\.self_attn\.k_proj\.(weight|bias)$",
            r"^(?:language_model\.)?model\.layers\.(\d+)\.self_attn\.v_proj\.(weight|bias)$",
            r"^(?:language_model\.)?model\.layers\.(\d+)\.self_attn\.o_proj\.(weight|bias)$",
            // MLP
            r"^(?:language_model\.)?model\.layers\.(\d+)\.mlp\.gate_proj\.(weight|bias)$",
            r"^(?:language_model\.)?model\.layers\.(\d+)\.mlp\.up_proj\.(weight|bias)$",
            r"^(?:language_model\.)?model\.layers\.(\d+)\.mlp\.down_proj\.(weight|bias)$",
        ])
    }
}

impl DeviceMappedModelLoader for Gemma3Loader {
    // the 270M reaches 104,000 in its 15th layer; Unsloth's Gemma 3 guide shows the 1B to 27B past 65504 too
    fn f16_overflows(&self, _config: &str) -> bool {
        true
    }
    fn mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        let cfg = Gemma3Config::from_json(config)?;

        match cfg {
            Gemma3Config::Text(text_config) => {
                let (max_seq_len, max_batch_size) = match params {
                    AutoDeviceMapParams::Text {
                        max_seq_len,
                        max_batch_size,
                    }
                    | AutoDeviceMapParams::Multimodal {
                        max_seq_len,
                        max_batch_size,
                        ..
                    } => (*max_seq_len, *max_batch_size),
                };
                Ok(max_batch_size
                    * text_config.num_attention_heads
                    * max_seq_len.min(ATTENTION_CHUNK_SIZE).pow(2))
            }
            Gemma3Config::WithVision {
                text_config,
                vision_config,
                ..
            } => {
                let AutoDeviceMapParams::Multimodal {
                    max_seq_len,
                    max_batch_size,
                    max_num_images,
                    ..
                } = params
                else {
                    anyhow::bail!("Expected multimodal AutoDeviceMapParams for this model!")
                };
                let num_patches = (vision_config.image_size / vision_config.patch_size).pow(2);
                let img_seq_len = (num_patches + 1) * max_num_images;

                let max_text_attn = {
                    // This model injects the vision information directly into the input embeddings
                    let max_seq_len = img_seq_len + max_seq_len.min(&ATTENTION_CHUNK_SIZE);
                    max_batch_size * text_config.num_attention_heads * max_seq_len * max_seq_len
                };
                Ok(max_text_attn)
            }
        }
    }
    fn non_mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        let cfg = Gemma3Config::from_json(config)?;
        let Gemma3Config::WithVision { vision_config, .. } = cfg else {
            return Ok(0);
        };
        let AutoDeviceMapParams::Multimodal {
            max_seq_len: _,
            max_batch_size,
            max_image_shape: _,
            max_num_images,
        } = params
        else {
            anyhow::bail!("Expected multimodal AutoDeviceMapParams for this model!")
        };
        let num_patches = (vision_config.image_size / vision_config.patch_size).pow(2);
        let img_seq_len = num_patches + 1;
        Ok((max_batch_size * max_num_images)
            * vision_config.num_attention_heads
            * img_seq_len
            * img_seq_len)
    }
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = Gemma3Config::from_json(config)?;

        let text_elems = {
            let cfg = match &cfg {
                Gemma3Config::Text(cfg) => cfg,
                Gemma3Config::WithVision { text_config, .. } => text_config,
            };
            let (embed_tokens_pack_factor, lm_head_pack_factor) =
                super::language_model_pack_factors_with_aliases(
                    _quantization,
                    &[
                        "model.embed_tokens.weight",
                        "language_model.model.embed_tokens.weight",
                    ],
                    &["lm_head.weight", "language_model.lm_head.weight"],
                    cfg.tie_word_embeddings,
                    dtype,
                    weight_pack_factor,
                )?;
            let embed_tokens = cfg.hidden_size * cfg.vocab_size / embed_tokens_pack_factor;
            let lm_head = if !cfg.tie_word_embeddings {
                cfg.hidden_size * cfg.vocab_size / lm_head_pack_factor
            } else {
                0
            };
            let norm = cfg.hidden_size;
            embed_tokens + lm_head + norm
        };

        let vision_transformer = if let Gemma3Config::WithVision {
            vision_config: cfg, ..
        } = &cfg
        {
            cfg.weight_elems()
        } else {
            0
        };

        let elems = text_elems + vision_transformer;

        Ok(elems * dtype.size_in_bytes())
    }
    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        let cfg = Gemma3Config::from_json(config)?;
        let txt_cfg = match &cfg {
            Gemma3Config::Text(cfg) => cfg,
            Gemma3Config::WithVision { text_config, .. } => text_config,
        };
        Ok(decoder_shape(txt_cfg).layer_sizes_in_bytes(
            txt_cfg.num_hidden_layers,
            dtype,
            weight_pack_factor,
        ))
    }
    fn num_layers(&self, config: &str) -> Result<usize> {
        let cfg = Gemma3Config::from_json(config)?;

        let txt_cfg = match &cfg {
            Gemma3Config::Text(cfg) => cfg,
            Gemma3Config::WithVision { text_config, .. } => text_config,
        };

        Ok(txt_cfg.num_hidden_layers)
    }
    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = Gemma3Config::from_json(config)?;
        let txt_cfg = match &cfg {
            Gemma3Config::Text(cfg) => cfg,
            Gemma3Config::WithVision { text_config, .. } => text_config,
        };
        Ok(Box::new(decoder_shape(txt_cfg).windowed_model_config(
            txt_cfg.num_hidden_layers,
            txt_cfg.max_position_embeddings,
            txt_cfg.decoder_spec().layer_windows,
        )))
    }

    fn non_mapped_sub_models(&self) -> Option<Vec<NonMappedSubModel>> {
        Some(vec![NonMappedSubModel::Vision])
    }
    fn non_mapped_sub_models_for_config(
        &self,
        config: &str,
    ) -> Result<Option<Vec<NonMappedSubModel>>> {
        let config = Gemma3Config::from_json(config)?;
        Ok(match config {
            Gemma3Config::Text(_) => None,
            Gemma3Config::WithVision { .. } => self.non_mapped_sub_models(),
        })
    }
}

pub struct Gemma3Prefixer;

impl MultimodalPromptPrefixer for Gemma3Prefixer {}

fn decoder_shape(cfg: &crate::gemma3::config::Gemma3TextConfig) -> DecoderLayerShape {
    DecoderLayerShape {
        hidden_size: cfg.hidden_size,
        num_attention_heads: cfg.num_attention_heads,
        num_key_value_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim,
        qkv_bias: cfg.attention_bias,
        o_bias: cfg.attention_bias,
        qk_norm: true,
        norms: 4,
        mlp: MlpShape::Gated {
            intermediate_size: cfg.intermediate_size,
        },
    }
}
