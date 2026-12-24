use super::*;

/// `NormalLoader` for the text backbone of a dense Qwen3.5 model.
pub struct Qwen3_5TextLoader;

/// `NormalLoader` for the text backbone of a Qwen3.5 MoE model.
pub struct Qwen3_5MoeTextLoader;

// The loader injects the MTP flag at the top level, which for this loader is the text config itself.
#[derive(inference_json::FromJson)]
struct MtpFlag {
    #[serde(default, rename = "_inference_mtp")]
    mtp: bool,
    #[serde(default, rename = "_inference_mtp_checkpoint")]
    checkpoint: Option<String>,
}

const TEXT_EMBEDDING_NAMES: [&str; 3] = [
    "model.language_model.embed_tokens.weight",
    "language_model.model.embed_tokens.weight",
    "model.embed_tokens.weight",
];

fn mtp_requested(config: &str) -> Result<bool> {
    Ok(serde_json::from_str::<MtpFlag>(config)?.mtp)
}

fn mtp_checkpoint(config: &str) -> Result<Option<String>> {
    Ok(serde_json::from_str::<MtpFlag>(config)?.checkpoint)
}

fn parse_qwen35_text_config(config: &str, moe: bool) -> Result<crate::qwen3_5::TextConfig> {
    // a multimodal checkpoint's text model, loaded alone (an EXL3 write streams only text stacks)
    let nested = serde_json::from_str::<serde_json::Value>(config)?
        .get("text_config")
        .map(|text| text.to_string());
    let cfg = crate::qwen3_5::TextConfig::from_json(nested.as_deref().unwrap_or(config))?;
    cfg.check_experts(moe)?;
    cfg.validate()?;
    Ok(cfg)
}

macro_rules! qwen3_5_text_loader {
    ($loader:ident, $moe:expr) => {
        impl NormalModelLoader for $loader {
            fn runtime_config<'a>(
                &self,
                config: &'a str,
                max_model_len: Option<usize>,
            ) -> Result<Cow<'a, str>> {
                match max_model_len {
                    Some(max_model_len) => Ok(Cow::Owned(
                        crate::qwen3_5::config::apply_max_model_len(config, max_model_len)?,
                    )),
                    None => Ok(Cow::Borrowed(config)),
                }
            }

            fn load(
                &self,
                config: &str,
                vb: ShardedVarBuilder,
                normal_loading_metadata: NormalLoadingMetadata,
                attention_mechanism: AttentionImplementation,
            ) -> Result<Box<dyn NormalModel + Send + Sync>> {
                let cfg = parse_qwen35_text_config(config, $moe)?;
                let checkpoint = mtp_checkpoint(config)?;
                Ok(Box::new(crate::qwen3_5::Qwen3_5TextModel::new(
                    &cfg,
                    vb,
                    cfg.tie_word_embeddings,
                    mtp_requested(config)?,
                    checkpoint.as_deref().map(std::path::Path::new),
                    normal_loading_metadata,
                    attention_mechanism,
                )?))
            }
            fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
                let cfg = parse_qwen35_text_config(config, $moe)?;
                Ok(Box::new(cfg))
            }
            fn supports_paged_attention(&self, _config: &str) -> Result<bool> {
                Ok(true)
            }
        }

        impl IsqModelLoader for $loader {
            fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
                let mut regexes = isq_regexes(&[
                    r"^(model\.language_model|language_model\.model|model)\.embed_tokens\.weight$",
                    r"^lm_head\.(weight|bias)$",
                ])?;
                regexes.extend(super::qwen3_5::flash_next_promoted_regexes()?);
                Ok(regexes)
            }

            fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
                super::qwen3_5::isq_layer_regexes($moe)
            }
            fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
                self.isq_layer_regexes(config)
            }
            fn isq_layer_regexes_moqe(&self, _config: &str) -> Result<Vec<Regex>> {
                super::qwen3_5::isq_layer_regexes_moqe($moe)
            }
            fn immediate_isq_predicates_moqe(&self, config: &str) -> Result<Vec<Regex>> {
                self.isq_layer_regexes_moqe(config)
            }
        }

        impl DeviceMappedModelLoader for $loader {
            fn offload_cache_type(&self, config: &str) -> PagedCacheType {
                let default = inference_nn::loaders::OFFLOAD_CACHE_TYPE;
                parse_qwen35_text_config(config, $moe).map_or(default, |cfg| {
                    super::qwen3_5::offload_cache_type(&cfg, default)
                })
            }
            // an external MTP checkpoint replaces the head this one holds
            fn checkpoint_tensor_bytes(
                &self,
                config: &str,
            ) -> inference_nn::loaders::CheckpointTensorBytes {
                let mtp = mtp_requested(config).unwrap_or(false)
                    && mtp_checkpoint(config).is_ok_and(|checkpoint| checkpoint.is_none());
                Box::new(move |tensor_name, _, _| {
                    super::qwen3_5::skipped_tensor_bytes(tensor_name, mtp, false)
                })
            }
            fn mapped_max_act_size_elems(
                &self,
                config: &str,
                params: &AutoDeviceMapParams,
            ) -> Result<usize> {
                let AutoDeviceMapParams::Text {
                    max_seq_len,
                    max_batch_size,
                } = params
                else {
                    anyhow::bail!("Expected text AutoDeviceMapParams for this model!")
                };
                let cfg = parse_qwen35_text_config(config, $moe)?;
                Ok(max_batch_size
                    * cfg.num_attention_heads
                    * max_seq_len.min(&ATTENTION_CHUNK_SIZE).pow(2))
            }

            fn non_mapped_size_in_bytes(
                &self,
                config: &str,
                dtype: DType,
                weight_pack_factor: inference_quant::PackFactor,
                quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
                _matformer_config: Option<&MatformerSliceConfig>,
            ) -> Result<usize> {
                let cfg = parse_qwen35_text_config(config, $moe)?;
                let (embed_tokens, lm_head) = super::qwen3_5::embedding_and_head_elems(
                    &cfg,
                    cfg.tie_word_embeddings,
                    &TEXT_EMBEDDING_NAMES,
                    quantization,
                    dtype,
                    weight_pack_factor,
                )?;
                let mtp_head = if mtp_requested(config)? {
                    super::qwen3_5::mtp_head_elems(&cfg, weight_pack_factor)?
                } else {
                    0
                };
                Ok((embed_tokens + lm_head + cfg.hidden_size + mtp_head) * dtype.size_in_bytes())
            }
            fn untied_embedding_size_in_bytes(
                &self,
                config: &str,
                dtype: DType,
                weight_pack_factor: inference_quant::PackFactor,
                quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
            ) -> Result<Option<usize>> {
                let cfg = parse_qwen35_text_config(config, $moe)?;
                if cfg.tie_word_embeddings {
                    return Ok(None);
                }
                let (embed_tokens, _) = super::qwen3_5::embedding_and_head_elems(
                    &cfg,
                    false,
                    &TEXT_EMBEDDING_NAMES,
                    quantization,
                    dtype,
                    weight_pack_factor,
                )?;
                Ok(Some(embed_tokens * dtype.size_in_bytes()))
            }
            fn prompt_activation_bytes_per_token(&self, config: &str) -> Result<Option<usize>> {
                let cfg = parse_qwen35_text_config(config, $moe)?;
                Ok(Some(super::qwen3_5::prompt_activation_bytes_per_token(
                    &cfg,
                )))
            }
            fn mtp_head_expert_weights(&self, config: &str) -> Result<Vec<String>> {
                let moe_head = mtp_requested(config)?
                    && parse_qwen35_text_config(config, $moe)?.num_experts > 0;
                Ok(super::qwen3_5::mtp_head_expert_weights(moe_head))
            }
            fn non_mapped_layer_sizes_in_bytes(
                &self,
                config: &str,
                dtype: DType,
                weight_pack_factor: inference_quant::PackFactor,
            ) -> Result<Vec<usize>> {
                if !mtp_requested(config)? {
                    return Ok(Vec::new());
                }
                let cfg = parse_qwen35_text_config(config, $moe)?;
                let head = super::qwen3_5::mtp_head_elems(&cfg, weight_pack_factor)?;
                Ok(vec![head * dtype.size_in_bytes()])
            }
            fn layer_sizes_in_bytes(
                &self,
                config: &str,
                dtype: DType,
                weight_pack_factor: inference_quant::PackFactor,
                _matformer_config: Option<&MatformerSliceConfig>,
            ) -> Result<Vec<usize>> {
                let cfg = parse_qwen35_text_config(config, $moe)?;
                cfg.layer_types()
                    .into_iter()
                    .enumerate()
                    .map(|(layer_idx, layer_type)| {
                        Ok((super::qwen3_5::decoder_layer_elems(
                            &cfg,
                            layer_type,
                            weight_pack_factor,
                        )? + super::qwen3_5::layer_extra_elems(&cfg, layer_idx)?)
                            * dtype.size_in_bytes())
                    })
                    .collect()
            }
            fn num_layers(&self, config: &str) -> Result<usize> {
                let cfg = parse_qwen35_text_config(config, $moe)?;
                Ok(cfg.num_hidden_layers)
            }
            fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
                let cfg = parse_qwen35_text_config(config, $moe)?;
                let mtp = mtp_requested(config)?;
                let base = ModelConfigMetadata {
                    max_seq_len: cfg.supported_context_len(true),
                    num_layers: cfg.num_hidden_layers + cfg.mtp_layers(mtp),
                    hidden_size: cfg.hidden_size,
                    num_kv_heads: cfg.num_key_value_heads,
                    num_attn_heads: cfg.num_attention_heads,
                    sliding_window: None,
                    k_head_dim: cfg.head_dim,
                    v_head_dim: cfg.head_dim,
                    kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
                };
                Ok(super::qwen3_5::with_qsa_layers(
                    &cfg,
                    mtp,
                    HybridPagedKvCacheConfig::new(base, cfg.paged_kv_layers(mtp))
                        .with_uniform_prefix_prefill_attention_features(Default::default())
                        .with_recurrent_state_bytes(cfg.recurrent_state_bytes()),
                ))
            }
        }
    };
}

qwen3_5_text_loader!(Qwen3_5TextLoader, false);
qwen3_5_text_loader!(Qwen3_5MoeTextLoader, true);
