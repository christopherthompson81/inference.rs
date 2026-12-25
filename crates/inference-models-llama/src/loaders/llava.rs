use super::*;

/// `MultimodalLoader` for an LLaVA 1.5 Vision model.
pub struct LLaVALoader;

/// `MultimodalLoader` for an LLaVANext Vision model.
pub struct LLaVANextLoader;

pub struct LLaVAPrefixer;

impl MultimodalPromptPrefixer for LLaVAPrefixer {
    fn prefix_image(&self, image_indexes: Vec<usize>, prompt: &str) -> String {
        format!("{}{prompt}", "<image>".repeat(image_indexes.len()))
    }
}

// LLaVA-Next's placeholder grows with the image (its anyres tiles), so it is sized for the largest image
#[allow(clippy::cast_possible_truncation)]
fn max_image_tokens(config: &LLaVAConfig, anyres: bool, max_image_shape: (usize, usize)) -> usize {
    LLaVAInputProcessor::get_num_image_tokens(
        config,
        anyres,
        (max_image_shape.0 as u32, max_image_shape.1 as u32),
    )
}

macro_rules! llava_loader {
    ($loader:ident, $anyres:expr) => {
        impl MultimodalModelLoader for $loader {
            fn load(
                &self,
                config: &str,
                vb: ShardedVarBuilder,
                normal_loading_metadata: NormalLoadingMetadata,
                attention_mechanism: AttentionImplementation,
            ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
                let cfg = LLaVAConfig::from_json(config)?;
                Ok(Box::new(LLaVA::new(
                    &cfg,
                    vb,
                    self.is_gptx_for(config, &normal_loading_metadata)?,
                    $anyres,
                    normal_loading_metadata,
                    attention_mechanism,
                )?))
            }
            // HF Llama and Mistral text weights use half-split RoPE, as the Llama and Mistral loaders do
            fn is_gptx(&self, _config: &str) -> bool {
                true
            }
            fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
                let cfg = LLaVAConfig::from_json(config)?;
                Ok(Box::new(cfg))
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
                Arc::new(LLaVAPrefixer)
            }
            fn modalities(&self, config: &str) -> Result<Modalities> {
                // the first call of a load that can fail; the processor made next panics on a config it cannot read
                LLaVAConfig::from_json(config)?;
                Ok(Modalities {
                    input: vec![SupportedModality::Text, SupportedModality::Vision],
                    output: vec![SupportedModality::Text],
                })
            }
        }

        impl IsqModelLoader for $loader {
            fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
                isq_regexes(&[
                    r"^language_model\.model\.embed_tokens\.weight$",
                    r"^language_model\.lm_head\.(weight|bias)$",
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
                    r"lm_head\.(weight|bias)$",
                    // Attention
                    r"language_model\.model\.layers\.(\d+)\.self_attn\.q_proj\.(weight|bias)$",
                    r"language_model\.model\.layers\.(\d+)\.self_attn\.k_proj\.(weight|bias)$",
                    r"language_model\.model\.layers\.(\d+)\.self_attn\.v_proj\.(weight|bias)$",
                    r"language_model\.model\.layers\.(\d+)\.self_attn\.o_proj\.(weight|bias)$",
                    // MLP
                    r"language_model\.model\.layers\.(\d+)\.mlp\.gate_proj\.(weight|bias)$",
                    r"language_model\.model\.layers\.(\d+)\.mlp\.up_proj\.(weight|bias)$",
                    r"language_model\.model\.layers\.(\d+)\.mlp\.down_proj\.(weight|bias)$",
                ])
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
                    max_image_shape,
                    max_num_images,
                } = params
                else {
                    anyhow::bail!("Expected multimodal AutoDeviceMapParams for this model!")
                };

                let config = LLaVAConfig::from_json(config)?;
                let img_seq_len =
                    max_image_tokens(&config, $anyres, *max_image_shape) * max_num_images;

                let max_text_attn = {
                    let cfg = &config.text_config;
                    // This model injects the vision information directly into the input embeddings
                    let max_seq_len = img_seq_len + max_seq_len.min(&ATTENTION_CHUNK_SIZE);
                    max_batch_size * cfg.num_attention_heads * max_seq_len * max_seq_len
                };

                Ok(max_text_attn)
            }
            fn non_mapped_max_act_size_elems(
                &self,
                config: &str,
                params: &AutoDeviceMapParams,
            ) -> Result<usize> {
                let AutoDeviceMapParams::Multimodal {
                    max_seq_len: _,
                    max_batch_size,
                    max_image_shape,
                    max_num_images,
                } = params
                else {
                    anyhow::bail!("Expected multimodal AutoDeviceMapParams for this model!")
                };

                let config = LLaVAConfig::from_json(config)?;
                let img_seq_len = max_image_tokens(&config, $anyres, *max_image_shape);

                let max_vision_attn = {
                    (max_batch_size * max_num_images)
                        * config.vision_config.num_attention_heads
                        * img_seq_len
                        * img_seq_len
                };

                Ok(max_vision_attn)
            }
            fn non_mapped_size_in_bytes(
                &self,
                config: &str,
                dtype: DType,
                weight_pack_factor: inference_quant::PackFactor,
                _quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
                _matformer_config: Option<&MatformerSliceConfig>,
            ) -> Result<usize> {
                let cfg = LLaVAConfig::from_json(config)?;
                let text_elems = {
                    let cfg = &cfg.text_config;
                    let embed_tokens_pack_factor = super::promoted_tensor_pack_factor(
                        _quantization,
                        "language_model.model.embed_tokens.weight",
                        dtype,
                        weight_pack_factor,
                    )?;
                    let lm_head_pack_factor = super::promoted_tensor_pack_factor(
                        _quantization,
                        "language_model.lm_head.weight",
                        dtype,
                        inference_quant::PackFactor::ONE,
                    )?;
                    let embed_tokens = cfg.hidden_size * cfg.vocab_size / embed_tokens_pack_factor;
                    let lm_head = cfg.hidden_size * cfg.vocab_size / lm_head_pack_factor;
                    let norm = cfg.hidden_size;
                    embed_tokens + lm_head + norm
                };

                let image_newline = cfg.text_config.hidden_size;
                let mmproj = {
                    let linear_1 = cfg.vision_config.hidden_size * cfg.text_config.hidden_size
                        + cfg.text_config.hidden_size;
                    let linear_2 = cfg.text_config.hidden_size * cfg.text_config.hidden_size
                        + cfg.text_config.hidden_size;

                    linear_1 + linear_2
                };
                let vision_tower = get_clip_vit_num_elems(&cfg.to_clip_config());

                let elems = text_elems + image_newline + mmproj + vision_tower;
                Ok(elems * dtype.size_in_bytes())
            }
            fn layer_sizes_in_bytes(
                &self,
                config: &str,
                dtype: DType,
                weight_pack_factor: inference_quant::PackFactor,
                _matformer_config: Option<&MatformerSliceConfig>,
            ) -> Result<Vec<usize>> {
                let cfg = LLaVAConfig::from_json(config)?.text_config;
                Ok(text_decoder_shape(&cfg).layer_sizes_in_bytes(
                    cfg.num_hidden_layers,
                    dtype,
                    weight_pack_factor,
                ))
            }
            fn num_layers(&self, config: &str) -> Result<usize> {
                let cfg = LLaVAConfig::from_json(config)?;
                Ok(cfg.text_config.num_hidden_layers)
            }
            fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
                let config = LLaVAConfig::from_json(config)?;
                let cfg = &config.text_config;
                Ok(Box::new(text_decoder_shape(cfg).model_config(
                    cfg.num_hidden_layers,
                    cfg.max_position_embeddings,
                    config.decoder_spec()?.sliding_window(),
                )))
            }

            fn non_mapped_sub_models(&self) -> Option<Vec<NonMappedSubModel>> {
                Some(vec![NonMappedSubModel::Vision])
            }
        }
    };
}

llava_loader!(LLaVALoader, false);
llava_loader!(LLaVANextLoader, true);

fn text_decoder_shape(cfg: &crate::llava::config::LLaVATextConfig) -> DecoderLayerShape {
    DecoderLayerShape {
        hidden_size: cfg.hidden_size,
        num_attention_heads: cfg.num_attention_heads,
        num_key_value_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim(),
        qkv_bias: false,
        o_bias: false,
        qk_norm: false,
        norms: 2,
        mlp: MlpShape::Gated {
            intermediate_size: cfg.intermediate_size,
        },
    }
}
