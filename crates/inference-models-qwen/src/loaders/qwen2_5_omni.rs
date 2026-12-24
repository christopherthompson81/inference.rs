use super::*;

use crate::qwen2_5_omni::{Config as Qwen2_5OmniConfig, thinker};

/// `MultimodalLoader` for Qwen2.5-Omni (`Qwen2_5OmniModel` / `Qwen2_5OmniForConditionalGeneration`).
pub struct Qwen2_5OmniLoader;

pub struct Qwen2_5OmniPrefixer;

impl MultimodalPromptPrefixer for Qwen2_5OmniPrefixer {
    // with `MessagesAction::Keep`, the chat template writes image, video, and audio tokens
    fn hears_video(&self) -> bool {
        true
    }
}

fn layer_regexes() -> Result<Vec<Regex>> {
    isq_regexes(&[
        r"^thinker\.lm_head\.(weight|bias)$",
        r"^thinker\.model\.layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.(weight|bias)$",
        r"^thinker\.model\.layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.(weight|bias)$",
    ])
}

fn decoder_shape(cfg: &crate::qwen2_5_omni::config::TextConfig) -> DecoderLayerShape {
    DecoderLayerShape {
        hidden_size: cfg.hidden_size,
        num_attention_heads: cfg.num_attention_heads,
        num_key_value_heads: cfg.num_key_value_heads,
        head_dim: cfg.hidden_size / cfg.num_attention_heads,
        qkv_bias: true,
        o_bias: false,
        qk_norm: false,
        norms: 2,
        mlp: MlpShape::Gated {
            intermediate_size: cfg.intermediate_size,
        },
    }
}

fn non_mapped_size_in_bytes(
    cfg: &Qwen2_5OmniConfig,
    dtype: DType,
    weight_pack_factor: inference_quant::PackFactor,
    quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
) -> Result<usize> {
    let thinker = &cfg.thinker_config;
    let text = &thinker.text_config;
    let tie = thinker.tie_word_embeddings || text.tie_word_embeddings;
    let (embed_pack, head_pack) = super::language_model_pack_factors_with_aliases(
        quantization,
        &["thinker.model.embed_tokens.weight"],
        &["thinker.lm_head.weight"],
        tie,
        dtype,
        weight_pack_factor,
    )?;
    let embed = text.hidden_size * text.vocab_size / embed_pack;
    let head = if tie {
        0
    } else {
        text.hidden_size * text.vocab_size / head_pack
    };
    let audio = &thinker.audio_config;
    let audio_elems = audio.encoder_layers
        * (4 * audio.d_model * audio.d_model
            + 2 * audio.d_model * audio.encoder_ffn_dim
            + 4 * audio.d_model)
        + audio.d_model * audio.output_dim;
    let v = &thinker.vision_config;
    let vision_elems =
        v.depth * (4 * v.hidden_size * v.hidden_size + 3 * v.hidden_size * v.intermediate_size);
    let elems = embed + head + text.hidden_size + vision_elems + audio_elems;
    Ok(elems * dtype.size_in_bytes())
}

impl MultimodalModelLoader for Qwen2_5OmniLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        let cfg = Qwen2_5OmniConfig::from_json(config)?;
        Ok(Box::new(thinker(
            &cfg,
            vb,
            self.is_gptx_for(config, &normal_loading_metadata)?,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Qwen2_5OmniConfig::from_json(config)?))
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
        Arc::new(Qwen2_5OmniPrefixer)
    }
    fn video_frame_sampling(
        &self,
        _config: &str,
        _processor: &PreProcessorConfig,
    ) -> VideoFrameSampling {
        QWEN3_VIDEO_SAMPLING
    }
    fn modalities(&self, _config: &str) -> Result<Modalities> {
        Ok(Modalities {
            input: vec![
                SupportedModality::Text,
                SupportedModality::Vision,
                SupportedModality::Video,
                SupportedModality::Audio,
            ],
            output: vec![SupportedModality::Text],
        })
    }
}

impl IsqModelLoader for Qwen2_5OmniLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^thinker\.model\.embed_tokens\.weight$",
            r"^thinker\.lm_head\.(weight|bias)$",
        ])
    }
    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        layer_regexes()
    }
    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for Qwen2_5OmniLoader {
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
        let cfg = Qwen2_5OmniConfig::from_json(config)?;
        let seq = *max_seq_len.min(&ATTENTION_CHUNK_SIZE);
        Ok(max_batch_size * cfg.thinker_config.text_config.num_attention_heads * seq * seq)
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
        non_mapped_size_in_bytes(
            &Qwen2_5OmniConfig::from_json(config)?,
            dtype,
            weight_pack_factor,
            quantization,
        )
    }
    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        let cfg = Qwen2_5OmniConfig::from_json(config)?;
        let bytes = decoder_shape(&cfg.thinker_config.text_config).elems(weight_pack_factor)
            * dtype.size_in_bytes();
        Ok(vec![
            bytes;
            cfg.thinker_config.text_config.num_hidden_layers
        ])
    }
    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(Qwen2_5OmniConfig::from_json(config)?
            .thinker_config
            .text_config
            .num_hidden_layers)
    }
    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = &Qwen2_5OmniConfig::from_json(config)?
            .thinker_config
            .text_config;
        let window = cfg
            .use_sliding_window
            .then_some(cfg.sliding_window)
            .flatten();
        Ok(Box::new(decoder_shape(cfg).model_config(
            cfg.num_hidden_layers,
            cfg.max_position_embeddings,
            window,
        )))
    }
    fn non_mapped_sub_models(&self) -> Option<Vec<NonMappedSubModel>> {
        Some(vec![NonMappedSubModel::Vision, NonMappedSubModel::Audio])
    }
}
