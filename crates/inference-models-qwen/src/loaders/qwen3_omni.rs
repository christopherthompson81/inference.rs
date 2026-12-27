use super::*;

use crate::qwen3_omni::{Config as Qwen3OmniConfig, thinker};

const ATTENTION_ISQ: &str = r"\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.(weight|bias)$";
const DENSE_MLP_ISQ: &str = r"\.mlp\.(gate_proj|up_proj|down_proj)\.(weight|bias)$";
const EXPERT_ISQ: &str = r"\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|bias)$";
const STACKED_EXPERTS_ISQ: &str = r"\.mlp\.experts\.(gate_proj|up_proj|down_proj)\.weight$";
const ROUTER_ISQ: &str = r"\.mlp\.gate\.(weight|bias)$";

/// `MultimodalLoader` for Qwen3-Omni (`Qwen3OmniMoeForConditionalGeneration`).
pub struct Qwen3OmniMoeLoader;

pub struct Qwen3OmniPrefixer;

impl MultimodalPromptPrefixer for Qwen3OmniPrefixer {
    // with `MessagesAction::Keep`, the chat template writes image, video, and audio tokens
    fn hears_video(&self) -> bool {
        true
    }
}

fn layer_regexes(patterns: &[&str]) -> Result<Vec<Regex>> {
    let names = patterns
        .iter()
        .map(|pattern| format!(r"^thinker\.model\.layers\.(\d+){pattern}"))
        .collect::<Vec<_>>();
    isq_regexes(&names)
}

fn isq_layer_regexes() -> Result<Vec<Regex>> {
    let mut regexes = isq_regexes(&[r"^thinker\.lm_head\.(weight|bias)$"])?;
    regexes.extend(layer_regexes(&[
        ATTENTION_ISQ,
        DENSE_MLP_ISQ,
        ROUTER_ISQ,
        EXPERT_ISQ,
        STACKED_EXPERTS_ISQ,
    ])?);
    Ok(regexes)
}

fn decoder_shape(
    cfg: &crate::qwen3_vl::config::TextConfig,
    intermediate_size: usize,
) -> DecoderLayerShape {
    DecoderLayerShape {
        hidden_size: cfg.hidden_size,
        num_attention_heads: cfg.num_attention_heads,
        num_key_value_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim,
        qkv_bias: false,
        o_bias: false,
        qk_norm: true,
        norms: 2,
        mlp: MlpShape::Gated { intermediate_size },
    }
}

fn layer_sizes_in_bytes(
    cfg: &Qwen3OmniConfig,
    dtype: DType,
    weight_pack_factor: inference_quant::PackFactor,
) -> Vec<usize> {
    let text = &cfg.thinker_config.text_config;
    let dense = decoder_shape(text, text.intermediate_size);
    let attention = decoder_shape(text, 0).elems(weight_pack_factor);
    let experts = text.hidden_size * text.num_experts
        + text.num_experts
            * 3
            * (text.hidden_size * text.moe_intermediate_size / weight_pack_factor);
    (0..text.num_hidden_layers)
        .map(|layer| {
            let is_moe = !text.mlp_only_layers.contains(&layer)
                && text.num_experts > 0
                && (layer + 1).is_multiple_of(text.decoder_sparse_step);
            let elems = if is_moe {
                attention + experts
            } else {
                dense.elems(weight_pack_factor)
            };
            elems * dtype.size_in_bytes()
        })
        .collect()
}

fn non_mapped_size_in_bytes(
    cfg: &Qwen3OmniConfig,
    dtype: DType,
    weight_pack_factor: inference_quant::PackFactor,
    quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
) -> Result<usize> {
    let thinker = &cfg.thinker_config;
    let text = &thinker.text_config;
    let tie = thinker.tie_word_embeddings;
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
        + 2 * audio.d_model * audio.d_model
        + audio.d_model * audio.output_dim;
    let elems =
        embed + head + text.hidden_size + thinker.vision_config.weight_elems() + audio_elems;
    Ok(elems * dtype.size_in_bytes())
}

fn parse_config(config: &str) -> Result<Qwen3OmniConfig> {
    let cfg = Qwen3OmniConfig::from_json(config)?;
    cfg.thinker_config.text_config.check_experts(true)?;
    Ok(cfg)
}

impl MultimodalModelLoader for Qwen3OmniMoeLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        let cfg = parse_config(config)?;
        Ok(Box::new(thinker(
            &cfg,
            vb,
            self.is_gptx_for(config, &normal_loading_metadata)?,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(parse_config(config)?))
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
        Arc::new(Qwen3OmniPrefixer)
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

impl IsqModelLoader for Qwen3OmniMoeLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^thinker\.model\.embed_tokens\.weight$",
            r"^thinker\.lm_head\.(weight|bias)$",
        ])
    }
    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_layer_regexes()
    }
    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
    fn isq_layer_regexes_moqe(&self, _config: &str) -> Result<Vec<Regex>> {
        layer_regexes(&[EXPERT_ISQ, STACKED_EXPERTS_ISQ])
    }
    fn immediate_isq_predicates_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes_moqe(config)
    }
}

impl DeviceMappedModelLoader for Qwen3OmniMoeLoader {
    fn mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        let cfg = parse_config(config)?;
        qwen3vl::qwen3_vision_mapped_act_elems(
            &cfg.thinker_config.vision_config,
            cfg.thinker_config.text_config.num_attention_heads,
            params,
        )
    }
    fn non_mapped_act_dtype(
        &self,
        config: &str,
        dtype: DType,
        device: &inference_tensor::Device,
    ) -> Result<DType> {
        let vision = parse_config(config)?.thinker_config.vision_config;
        Ok(vision.compute_dtype(device, dtype))
    }
    fn non_mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        qwen3vl::qwen3_vision_non_mapped_act_elems(
            &parse_config(config)?.thinker_config.vision_config,
            params,
        )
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
            &parse_config(config)?,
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
        Ok(layer_sizes_in_bytes(
            &parse_config(config)?,
            dtype,
            weight_pack_factor,
        ))
    }
    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(parse_config(config)?
            .thinker_config
            .text_config
            .num_hidden_layers)
    }
    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = &parse_config(config)?.thinker_config.text_config;
        Ok(Box::new(
            decoder_shape(cfg, cfg.intermediate_size).model_config(
                cfg.num_hidden_layers,
                cfg.max_position_embeddings,
                cfg.decoder_spec(false).sliding_window(),
            ),
        ))
    }
    fn non_mapped_sub_models(&self) -> Option<Vec<NonMappedSubModel>> {
        Some(vec![NonMappedSubModel::Vision, NonMappedSubModel::Audio])
    }
}
