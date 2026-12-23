use super::*;

use crate::lfm2_audio::{Lfm2AudioConfig, Lfm2AudioModel};

/// `MultimodalModelLoader` for LiquidAI LFM2-Audio (`Lfm2AudioForConditionalGeneration`).
pub struct Lfm2AudioLoader;

pub struct Lfm2AudioPrefixer;

impl MultimodalPromptPrefixer for Lfm2AudioPrefixer {}

impl MultimodalModelLoader for Lfm2AudioLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        let cfg = Lfm2AudioConfig::from_json(config)?;
        Ok(Box::new(Lfm2AudioModel::new(
            &cfg,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Lfm2AudioConfig::from_json(config)?))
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
        Arc::new(Lfm2AudioPrefixer)
    }

    fn modalities(&self, _config: &str) -> Result<Modalities> {
        Ok(Modalities {
            input: vec![SupportedModality::Text, SupportedModality::Audio],
            output: vec![SupportedModality::Text],
        })
    }
}

impl IsqModelLoader for Lfm2AudioLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[r"^lfm\.embed_tokens\.weight$", r"^lm_head\.(weight|bias)$"])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^lm_head\.(weight|bias)$",
            r"^lfm\.layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|out_proj)\.weight$",
            r"^lfm\.layers\.(\d+)\.conv\.(in_proj|out_proj)\.weight$",
            r"^lfm\.layers\.(\d+)\.feed_forward\.(w1|w2|w3)\.weight$",
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for Lfm2AudioLoader {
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
        let cfg = Lfm2AudioConfig::from_json(config)?;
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
        let cfg = Lfm2AudioConfig::from_json(config)?;
        let t = &cfg.text_config;
        let ends = standard_non_mapped_size_in_bytes(
            LanguageModelEnds {
                hidden_size: t.hidden_size,
                vocab_size: t.vocab_size,
                tie_word_embeddings: t.tie_word_embeddings,
            },
            quantization,
            dtype,
            weight_pack_factor,
        )?;
        let a = &cfg.audio_config;
        let enc_elems =
            a.num_hidden_layers * (4 * a.d_model * a.d_model + 2 * a.d_model * a.intermediate_size);
        Ok(ends + enc_elems / weight_pack_factor * dtype.size_in_bytes())
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        let t = &Lfm2AudioConfig::from_json(config)?.text_config;
        let mut sizes = Vec::with_capacity(t.num_hidden_layers);
        for i in 0..t.num_hidden_layers {
            let mixer = if t.is_conv_layer(i) {
                4 * t.hidden_size * t.hidden_size
            } else {
                let q = t.num_attention_heads * t.head_dim();
                let kv = t.kv_heads() * t.head_dim();
                t.hidden_size * (q + 2 * kv) + q * t.hidden_size
            };
            let mlp = 3 * t.hidden_size * t.intermediate_size;
            sizes.push((mixer + mlp) / weight_pack_factor * dtype.size_in_bytes());
        }
        Ok(sizes)
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(Lfm2AudioConfig::from_json(config)?
            .text_config
            .num_hidden_layers)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let t = &Lfm2AudioConfig::from_json(config)?.text_config;
        Ok(Box::new(ModelConfigMetadata {
            max_seq_len: t.max_position_embeddings,
            num_layers: t.num_hidden_layers,
            hidden_size: t.hidden_size,
            num_kv_heads: t.kv_heads(),
            num_attn_heads: t.num_attention_heads,
            sliding_window: None,
            k_head_dim: t.head_dim(),
            v_head_dim: t.head_dim(),
            kv_cache_layout: inference_nn::paged_attention::KvCacheLayout::Standard,
        }))
    }
}
