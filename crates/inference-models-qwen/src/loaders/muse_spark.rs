use super::*;

use crate::muse_spark::{MuseSparkConfig, MuseSparkModel};

/// `MultimodalModelLoader` for Meta Muse Spark (`MuseSparkForConditionalGeneration`).
pub struct MuseSparkLoader;

pub struct MuseSparkPrefixer;

impl MultimodalPromptPrefixer for MuseSparkPrefixer {}

impl MultimodalModelLoader for MuseSparkLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        let cfg = MuseSparkConfig::from_json(config)?;
        Ok(Box::new(MuseSparkModel::new(
            &cfg,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(MuseSparkConfig::from_json(config)?))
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
        Arc::new(MuseSparkPrefixer)
    }

    fn modalities(&self, config: &str) -> Result<Modalities> {
        let cfg = MuseSparkConfig::from_json(config)?;
        let mut input = vec![SupportedModality::Text];
        if cfg.vision_config.is_some() {
            input.push(SupportedModality::Vision);
        }
        if cfg.audio_config.is_some() {
            input.push(SupportedModality::Audio);
        }
        Ok(Modalities {
            input,
            output: vec![SupportedModality::Text],
        })
    }
}

impl IsqModelLoader for MuseSparkLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^language_model\.model\.embed_tokens\.weight$",
            r"^language_model\.lm_head\.(weight|bias)$",
        ])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^language_model\.lm_head\.(weight|bias)$",
            r"^language_model\.model\.layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_gate_proj|o_proj)\.weight$",
            r"^language_model\.model\.layers\.(\d+)\.mlp\.(ffn_latent_down|ffn_latent_up)\.weight$",
            r"^language_model\.model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_up_proj|down_proj)\.weight$",
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for MuseSparkLoader {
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
        let cfg = MuseSparkConfig::from_json(config)?;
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
        let cfg = MuseSparkConfig::from_json(config)?;
        let text = &cfg.text_config;
        let ends = standard_non_mapped_size_in_bytes(
            LanguageModelEnds {
                hidden_size: text.hidden_size,
                vocab_size: text.vocab_size,
                tie_word_embeddings: text.tie_word_embeddings,
            },
            quantization,
            dtype,
            weight_pack_factor,
        )?;
        let audio_elems = cfg.audio_config.as_ref().map_or(0, |a| {
            a.channels
                .iter()
                .zip(a.depths.iter())
                .map(|(&c, &d)| d * (c * a.kernel_size + 2 * c * c * a.mlp_ratio))
                .sum::<usize>()
        });
        Ok(ends + audio_elems / weight_pack_factor * dtype.size_in_bytes())
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        let t = &MuseSparkConfig::from_json(config)?.text_config;
        let q = t.num_attention_heads * t.head_dim;
        let kv = t.num_key_value_heads * t.head_dim;
        let attn = t.hidden_size * (q + 2 * kv) + q * t.hidden_size;
        let latent = 2 * t.hidden_size * t.moe_hidden_size;
        let experts = t.moe_num_experts * 3 * t.moe_hidden_size * t.moe_intermediate_size;
        let per_layer = (attn + latent + experts) / weight_pack_factor * dtype.size_in_bytes();
        Ok(vec![per_layer; t.num_hidden_layers])
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(MuseSparkConfig::from_json(config)?
            .text_config
            .num_hidden_layers)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let t = &MuseSparkConfig::from_json(config)?.text_config;
        Ok(Box::new(ModelConfigMetadata {
            max_seq_len: t.max_position_embeddings,
            num_layers: t.num_hidden_layers,
            hidden_size: t.hidden_size,
            num_kv_heads: t.num_key_value_heads,
            num_attn_heads: t.num_attention_heads,
            sliding_window: t.sliding_window,
            k_head_dim: t.head_dim,
            v_head_dim: t.head_dim,
            kv_cache_layout: inference_nn::paged_attention::KvCacheLayout::Standard,
        }))
    }
}
