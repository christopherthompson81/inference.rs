use super::*;

use crate::dots::ocr::{self, DotsOcrConfig, LM_HEAD, TEXT, inputs_processor::MAX_PIXELS};
use crate::dots::{Dots1Config, Dots1Model};

pub struct Dots1Loader;
/// `MultimodalLoader` for dots.ocr (`DotsOCRForCausalLM`).
pub struct DotsOcrLoader;

impl NormalModelLoader for Dots1Loader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let cfg = Dots1Config::from_json(config)?;
        Ok(Box::new(Dots1Model::new(
            &cfg,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn supports_paged_attention(&self, _config: &str) -> Result<bool> {
        Ok(false)
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Dots1Config::from_json(config)?))
    }
}

impl IsqModelLoader for Dots1Loader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^model\.embed_tokens\.weight$",
            r"^lm_head\.(weight|bias)$",
        ])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"lm_head\.(weight|bias)$",
            r"layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$",
            r"layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$",
            r"layers\.(\d+)\.mlp\.shared_experts\.(gate_proj|up_proj|down_proj)\.weight$",
            r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$",
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for Dots1Loader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = Dots1Config::from_json(config)?;
        standard_non_mapped_size_in_bytes(
            LanguageModelEnds {
                hidden_size: cfg.hidden_size,
                vocab_size: cfg.vocab_size,
                tie_word_embeddings: cfg.tie_word_embeddings,
            },
            quantization,
            dtype,
            weight_pack_factor,
        )
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        let cfg = Dots1Config::from_json(config)?;
        let head_dim = cfg.head_dim();
        let q = cfg.num_attention_heads * head_dim;
        let kv = cfg.num_kv_heads() * head_dim;
        let attn = cfg.hidden_size * (q + 2 * kv) + q * cfg.hidden_size;
        let mut sizes = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let mlp = if cfg.is_moe_layer(i) {
                (cfg.n_routed_experts + cfg.n_shared_experts)
                    * 3
                    * cfg.hidden_size
                    * cfg.expert_intermediate_size()
            } else {
                3 * cfg.hidden_size * cfg.intermediate_size
            };
            sizes.push((attn + mlp) / weight_pack_factor * dtype.size_in_bytes());
        }
        Ok(sizes)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = Dots1Config::from_json(config)?;
        Ok(Box::new(ModelConfigMetadata {
            max_seq_len: cfg.max_position_embeddings,
            num_layers: cfg.num_hidden_layers,
            hidden_size: cfg.hidden_size,
            num_kv_heads: cfg.num_kv_heads(),
            num_attn_heads: cfg.num_attention_heads,
            sliding_window: None,
            k_head_dim: cfg.head_dim(),
            v_head_dim: cfg.head_dim(),
            kv_cache_layout: inference_nn::paged_attention::KvCacheLayout::Standard,
        }))
    }
}

impl ImageTextLoader for DotsOcrLoader {
    fn layout(&self, config: &str) -> Result<ImageTextLayout> {
        let cfg = DotsOcrConfig::from_json(config)?;
        let (text, vision) = (&cfg.text_config, &cfg.vision_config);
        Ok(ImageTextLayout {
            text: TEXT,
            lm_head: LM_HEAD,
            layer: Box::new(DecoderLayerShape {
                hidden_size: text.hidden_size,
                num_attention_heads: text.num_attention_heads,
                num_key_value_heads: text.num_key_value_heads,
                head_dim: text.hidden_size / text.num_attention_heads,
                qkv_bias: true,
                o_bias: false,
                qk_norm: false,
                norms: 2,
                mlp: MlpShape::Gated {
                    intermediate_size: text.intermediate_size,
                },
            }),
            num_layers: text.num_hidden_layers,
            vocab_size: text.vocab_size,
            max_position_embeddings: text.max_position_embeddings,
            tie_word_embeddings: text.tie_word_embeddings,
            tower_elems: vision.weight_elems(),
            // the feed-forward's gate and up projections outgrow the rest
            tower_act_elems: 2 * MAX_PIXELS / vision.patch_size.pow(2) * vision.intermediate_size,
        })
    }

    fn config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(DotsOcrConfig::from_json(config)?))
    }

    fn load_model(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        Ok(Box::new(ocr::load(
            &DotsOcrConfig::from_json(config)?,
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
}
