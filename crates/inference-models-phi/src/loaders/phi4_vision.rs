use super::*;

use crate::phi4_vision::{Phi4VisionConfig, Phi4VisionModel};

/// `MultimodalModelLoader` for Microsoft Phi-4-reasoning-vision (`Phi4ForCausalLMV`).
pub struct Phi4VisionLoader;

pub struct Phi4VisionPrefixer;

impl MultimodalPromptPrefixer for Phi4VisionPrefixer {}

impl MultimodalModelLoader for Phi4VisionLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        let cfg = Phi4VisionConfig::from_json(config)?;
        Ok(Box::new(Phi4VisionModel::new(
            &cfg,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Phi4VisionConfig::from_json(config)?))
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
        Arc::new(Phi4VisionPrefixer)
    }

    fn modalities(&self, _config: &str) -> Result<Modalities> {
        Ok(Modalities {
            input: vec![SupportedModality::Text, SupportedModality::Vision],
            output: vec![SupportedModality::Text],
        })
    }
}

impl IsqModelLoader for Phi4VisionLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^model\.embed_tokens\.weight$",
            r"^lm_head\.(weight|bias)$",
        ])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^lm_head\.(weight|bias)$",
            r"^model\.layers\.(\d+)\.self_attn\.(qkv_proj|o_proj)\.weight$",
            r"^model\.layers\.(\d+)\.mlp\.(gate_up_proj|down_proj)\.weight$",
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for Phi4VisionLoader {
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
        let cfg = Phi4VisionConfig::from_json(config)?;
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
        let cfg = Phi4VisionConfig::from_json(config)?;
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
        let v = &cfg.vision_config;
        let vis_elems = v.active_layers()
            * (4 * v.hidden_size * v.hidden_size + 2 * v.hidden_size * v.intermediate_size)
            + v.hidden_size * t.hidden_size
            + t.hidden_size * t.hidden_size;
        Ok(ends + vis_elems / weight_pack_factor * dtype.size_in_bytes())
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        let t = &Phi4VisionConfig::from_json(config)?.text_config;
        let q = t.num_attention_heads * t.head_dim();
        let kv = t.kv_heads() * t.head_dim();
        let attn = t.hidden_size * (q + 2 * kv) + q * t.hidden_size;
        let mlp = 3 * t.hidden_size * t.intermediate_size;
        let per_layer = (attn + mlp) / weight_pack_factor * dtype.size_in_bytes();
        Ok(vec![per_layer; t.num_hidden_layers])
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(Phi4VisionConfig::from_json(config)?
            .text_config
            .num_hidden_layers)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let t = &Phi4VisionConfig::from_json(config)?.text_config;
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
