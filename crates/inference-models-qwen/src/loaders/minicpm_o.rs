use super::{
    qwen3_5::{
        decoder_layer_elems, embedding_and_head_elems, layer_extra_elems,
        prompt_activation_bytes_per_token, text_mapped_act_elems, with_qsa_layers,
    },
    *,
};
use crate::minicpmo::{MiniCpmO5Config, MiniCpmO5Model, is_minicpmo_v5};

/// `MultimodalLoader` for MiniCPM-o models (v2.6 Qwen2 and v5.5 Qwen3.5 MoE + vision + Whisper audio).
pub struct MiniCpmOLoader;

pub struct MiniCpmOPrefixer;

impl MultimodalPromptPrefixer for MiniCpmOPrefixer {
    fn image(&self, _index: usize) -> String {
        "(<image>./</image>)".to_string()
    }
}

// MiniCPM-o 5.5's chat template places image and audio placeholders from structured message items
struct MiniCpmO5Prefixer;

impl MultimodalPromptPrefixer for MiniCpmO5Prefixer {}

fn parse_v5_config(config: &str) -> Result<MiniCpmO5Config> {
    let cfg: MiniCpmO5Config = serde_json::from_str(config)?;
    cfg.text_config.check_experts(cfg.text_config.is_moe())?;
    Ok(cfg)
}

impl MultimodalModelLoader for MiniCpmOLoader {
    fn runtime_config<'a>(
        &self,
        config: &'a str,
        max_model_len: Option<usize>,
    ) -> Result<Cow<'a, str>> {
        if is_minicpmo_v5(config) {
            return super::qwen3_5::runtime_config(config, max_model_len);
        }
        Ok(Cow::Borrowed(config))
    }

    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        if is_minicpmo_v5(config) {
            let cfg = parse_v5_config(config)?;
            return Ok(Box::new(MiniCpmO5Model::new(
                &cfg,
                vb,
                normal_loading_metadata,
                attention_mechanism,
            )?));
        }
        let cfg = crate::minicpmo::MiniCpmOConfig::from_json(config)?;
        Ok(Box::new(MiniCpmOModel::new(
            &cfg,
            vb,
            self.is_gptx_for(config, &normal_loading_metadata)?,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        if is_minicpmo_v5(config) {
            return Ok(Box::new(parse_v5_config(config)?));
        }
        let cfg = crate::minicpmo::MiniCpmOConfig::from_json(config)?;
        Ok(Box::new(cfg))
    }

    fn supports_paged_attention(&self, _config: &str) -> bool {
        true
    }

    fn supports_encoder_cache(&self, _config: &str) -> bool {
        true
    }

    fn prefixer(&self, config: &str) -> Arc<dyn MultimodalPromptPrefixer> {
        if is_minicpmo_v5(config) {
            return Arc::new(MiniCpmO5Prefixer);
        }
        Arc::new(MiniCpmOPrefixer)
    }

    fn modalities(&self, config: &str) -> Result<Modalities> {
        if is_minicpmo_v5(config) {
            let cfg = parse_v5_config(config)?;
            let mut input = vec![SupportedModality::Text];
            if cfg.init_vision {
                input.push(SupportedModality::Vision);
            }
            if cfg.init_audio && cfg.audio_config.is_some() {
                input.push(SupportedModality::Audio);
            }
            return Ok(Modalities {
                input,
                output: vec![SupportedModality::Text],
            });
        }
        Ok(Modalities {
            input: vec![SupportedModality::Text, SupportedModality::Vision],
            output: vec![SupportedModality::Text],
        })
    }
}

impl IsqModelLoader for MiniCpmOLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^llm\.model\.embed_tokens\.weight$",
            r"^llm\.lm_head\.(weight|bias)$",
        ])
    }

    fn isq_layer_regexes(&self, config: &str) -> Result<Vec<Regex>> {
        if is_minicpmo_v5(config) {
            return isq_regexes(&[
                r"llm\.lm_head\.(weight|bias)$",
                r"llm\.model\.layers\.(\d+)\.self_attn\.(q|k|v|o)_proj\.(weight|bias)$",
                r"llm\.model\.layers\.(\d+)\.linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)\.(weight|bias)$",
                r"llm\.model\.layers\.(\d+)\.mlp\.shared_expert\.(gate|up|down)_proj\.(weight|bias)$",
                r"llm\.model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$",
                r"llm\.model\.layers\.(\d+)\.mlp\.(gate|up|down)_proj\.(weight|bias)$",
            ]);
        }
        isq_regexes(&[
            r"llm.lm_head\.(weight|bias)$",
            r"llm.layers\.(\d+)\.self_attn\.q_proj\.(weight|bias)$",
            r"llm.layers\.(\d+)\.self_attn\.k_proj\.(weight|bias)$",
            r"llm.layers\.(\d+)\.self_attn\.v_proj\.(weight|bias)$",
            r"llm.layers\.(\d+)\.self_attn\.o_proj\.(weight|bias)$",
            r"llm.layers\.(\d+)\.mlp\.gate_proj\.(weight|bias)$",
            r"llm.layers\.(\d+)\.mlp\.up_proj\.(weight|bias)$",
            r"llm.layers\.(\d+)\.mlp\.down_proj\.(weight|bias)$",
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for MiniCpmOLoader {
    fn mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        if is_minicpmo_v5(config) {
            let cfg = parse_v5_config(config)?;
            return text_mapped_act_elems(&cfg.text_config, params);
        }
        let AutoDeviceMapParams::Multimodal {
            max_seq_len,
            max_batch_size,
            max_image_shape: _,
            max_num_images,
        } = params
        else {
            anyhow::bail!("Expected multimodal AutoDeviceMapParams for this model!")
        };

        let cfg = MiniCpmOConfig::from_json(config)?;

        let num_patches = (cfg.vision_config.image_size / cfg.vision_config.patch_size).pow(2);
        let img_seq_len = (num_patches + 1) * max_num_images;

        let max_text_attn = {
            let max_seq_len = img_seq_len + max_seq_len.min(&ATTENTION_CHUNK_SIZE);
            max_batch_size * cfg.text_config.num_attention_heads * max_seq_len * max_seq_len
        };

        Ok(max_text_attn)
    }

    fn non_mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        if is_minicpmo_v5(config) {
            return Ok(parse_v5_config(config)?.tower_act_elems());
        }
        let AutoDeviceMapParams::Multimodal {
            max_seq_len: _,
            max_batch_size,
            max_image_shape: _,
            max_num_images,
        } = params
        else {
            anyhow::bail!("Expected multimodal AutoDeviceMapParams for this model!")
        };

        let cfg = MiniCpmOConfig::from_json(config)?;

        let num_patches = (cfg.vision_config.image_size / cfg.vision_config.patch_size).pow(2);
        let img_seq_len = num_patches + 1;

        let max_vision_attn = {
            let images_factor = 5;
            (max_batch_size * images_factor * max_num_images)
                * cfg.vision_config.num_attention_heads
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
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        if is_minicpmo_v5(config) {
            let cfg = parse_v5_config(config)?;
            let (embed_elems, head_elems) = embedding_and_head_elems(
                &cfg.text_config,
                cfg.tie_word_embeddings,
                &["llm.model.embed_tokens.weight"],
                quantization,
                dtype,
                weight_pack_factor,
            )?;
            let elems = embed_elems + head_elems + cfg.tower_elems();
            return Ok(elems * dtype.size_in_bytes());
        }
        let cfg = MiniCpmOConfig::from_json(config)?;
        let text_elems = {
            let cfg = &cfg.text_config;
            let (embed_tokens_pack_factor, lm_head_pack_factor) =
                super::language_model_pack_factors(
                    quantization,
                    "llm.model.embed_tokens.weight",
                    "llm.lm_head.weight",
                    cfg.tie_word_embeddings,
                    dtype,
                    weight_pack_factor,
                )?;
            let embed_tokens = cfg.hidden_size * cfg.vocab_size / embed_tokens_pack_factor;
            let lm_head = if cfg.tie_word_embeddings {
                0
            } else {
                cfg.hidden_size * cfg.vocab_size / lm_head_pack_factor
            };
            let norm = cfg.hidden_size;
            embed_tokens + lm_head + norm
        };

        let vision_transformer = cfg.vision_config.weight_elems();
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
        if is_minicpmo_v5(config) {
            let cfg = parse_v5_config(config)?;
            let text = &cfg.text_config;
            let layer_types = text.layer_types();
            return (0..text.num_hidden_layers)
                .map(|i| {
                    let elems = decoder_layer_elems(text, layer_types[i], weight_pack_factor)?
                        + layer_extra_elems(text, i)?;
                    Ok(elems * dtype.size_in_bytes())
                })
                .collect();
        }
        let cfg = MiniCpmOConfig::from_json(config)?.text_config;
        Ok(super::qwen2::decoder_shape(&cfg).layer_sizes_in_bytes(
            cfg.num_hidden_layers,
            dtype,
            weight_pack_factor,
        ))
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        if is_minicpmo_v5(config) {
            return Ok(parse_v5_config(config)?.text_config.num_hidden_layers);
        }
        let cfg = MiniCpmOConfig::from_json(config)?;
        Ok(cfg.text_config.num_hidden_layers)
    }

    fn prompt_activation_bytes_per_token(&self, config: &str) -> Result<Option<usize>> {
        if is_minicpmo_v5(config) {
            let cfg = parse_v5_config(config)?;
            return Ok(Some(prompt_activation_bytes_per_token(&cfg.text_config)));
        }
        Ok(None)
    }

    fn checkpoint_tensor_bytes(
        &self,
        config: &str,
    ) -> inference_nn::loaders::CheckpointTensorBytes {
        let is_v5 = is_minicpmo_v5(config);
        Box::new(move |tensor_name, _dtype, _stored_bytes| {
            (is_v5 && tensor_name.starts_with("tts.")).then_some(0)
        })
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        if is_minicpmo_v5(config) {
            let cfg = parse_v5_config(config)?;
            let text = &cfg.text_config;
            let meta = ModelConfigMetadata {
                max_seq_len: text.max_position_embeddings,
                num_layers: text.num_hidden_layers,
                hidden_size: text.hidden_size,
                num_kv_heads: text.num_key_value_heads,
                num_attn_heads: text.num_attention_heads,
                sliding_window: None,
                k_head_dim: text.head_dim,
                v_head_dim: text.head_dim,
                kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
            };
            return Ok(with_qsa_layers(text, cfg.mtp, meta));
        }
        let cfg = MiniCpmOConfig::from_json(config)?.text_config;
        Ok(Box::new(
            super::qwen2::decoder_shape(&cfg).windowed_model_config(
                cfg.num_hidden_layers,
                cfg.max_position_embeddings,
                cfg.decoder_spec()?.layer_windows,
            ),
        ))
    }
}
