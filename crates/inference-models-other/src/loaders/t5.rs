use super::*;

use crate::t5::{T5Config, T5EncoderModel, T5ForConditionalGeneration, model_config};
use inference_nn::model::EmbeddingModel;

// where llama.cpp and transformers find a decoder layer's tensors
const DECODER_LAYER_PATTERN: &str = r"^decoder\.block\.(\d+)\.";
const ENCODER_LAYER_PATTERN: &str = r"^encoder\.block\.(\d+)\.";
// the checkpoints ship no template: the encoder reads a message's text as it is, ended by `</s>`
const CHAT_TEMPLATE: &str = "{% for message in messages %}{{ message['content'] }}{% if not loop.last %}\n{% endif %}{% endfor %}";

fn encoder_layer_size(cfg: &T5Config) -> usize {
    let feed_forwards = if cfg.is_gated() { 3 } else { 2 };
    4 * cfg.d_model * cfg.inner_dim() + feed_forwards * cfg.d_model * cfg.d_ff
}

fn checkpoint_layer(pattern: &str, tensor_name: &str) -> Option<usize> {
    Regex::new(pattern)
        .ok()?
        .captures(tensor_name)?
        .get(1)?
        .as_str()
        .parse()
        .ok()
}

/// `NormalModelLoader` for T5 / FLAN-T5 / mT5 / UMT5 encoder-decoder generation.
pub struct T5Loader;

impl NormalModelLoader for T5Loader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let cfg = T5Config::from_json(config)?;
        Ok(Box::new(T5ForConditionalGeneration::new(
            &cfg,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn supports_paged_attention(&self, _config: &str) -> Result<bool> {
        Ok(false)
    }

    fn default_chat_template(&self, _config: &str) -> Option<String> {
        Some(CHAT_TEMPLATE.to_string())
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(T5Config::from_json(config)?))
    }

    fn get_device_for_tensor(
        &self,
        config: &str,
        _mapper: &dyn DeviceMapper,
        loading_isq: bool,
    ) -> Result<Arc<dyn Fn(String) -> DeviceForLoadTensor + Send + Sync + 'static>> {
        layer_indexed_device(
            DECODER_LAYER_PATTERN,
            T5Config::from_json(config)?.decoder_layers(),
            loading_isq,
        )
    }
}

impl IsqModelLoader for T5Loader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[r"^shared\.weight$", r"^lm_head\.weight$"])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^lm_head\.weight$",
            r"(encoder|decoder)\.block\.(\d+)\.layer\.(\d+)\.(SelfAttention|EncDecAttention)\.(q|k|v|o)\.weight$",
            r"(encoder|decoder)\.block\.(\d+)\.layer\.(\d+)\.DenseReluDense\.(wi|wi_0|wi_1|wo)\.weight$",
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for T5Loader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = T5Config::from_json(config)?;
        let ends = standard_non_mapped_size_in_bytes(
            LanguageModelEnds {
                hidden_size: cfg.d_model,
                vocab_size: cfg.vocab_size,
                tie_word_embeddings: cfg.tie_word_embeddings,
            },
            quantization,
            dtype,
            weight_pack_factor,
        )?;
        Ok(ends
            + cfg.num_layers * encoder_layer_size(&cfg) / weight_pack_factor
                * dtype.size_in_bytes())
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        let cfg = T5Config::from_json(config)?;
        // a decoder layer attends twice
        let elems = encoder_layer_size(&cfg) + 4 * cfg.d_model * cfg.inner_dim();
        let bytes = elems / weight_pack_factor * dtype.size_in_bytes();
        Ok(vec![bytes; cfg.decoder_layers()])
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = T5Config::from_json(config)?;
        Ok(Box::new(model_config(&cfg, cfg.decoder_layers())))
    }

    fn checkpoint_layer_index(&self, _config: &str, tensor_name: &str) -> Option<usize> {
        checkpoint_layer(DECODER_LAYER_PATTERN, tensor_name)
    }

    // T5's outlier activations lose whole tokens to one 8-bit block's rounding
    fn residual_activations(&self, _config: &str) -> bool {
        true
    }
}

/// `EmbeddingModelLoader` for standalone `T5EncoderModel`.
pub struct T5EncoderLoader;

impl EmbeddingModelLoader for T5EncoderLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        _attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn EmbeddingModel + Send + Sync>> {
        let cfg = T5Config::from_json(config)?;
        Ok(Box::new(T5EncoderModel::new(
            &cfg,
            vb,
            normal_loading_metadata,
        )?))
    }

    fn has_causal_attention(&self, _config: &str) -> Result<bool> {
        Ok(false)
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(T5Config::from_json(config)?))
    }
}

impl IsqModelLoader for T5EncoderLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[r"^shared\.weight$", r"^encoder\.embed_tokens\.weight$"])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"encoder\.block\.(\d+)\.layer\.0\.SelfAttention\.(q|k|v|o)\.weight$",
            r"encoder\.block\.(\d+)\.layer\.1\.DenseReluDense\.(wi|wi_0|wi_1|wo)\.weight$",
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for T5EncoderLoader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = T5Config::from_json(config)?;
        standard_non_mapped_size_in_bytes(
            LanguageModelEnds {
                hidden_size: cfg.d_model,
                vocab_size: cfg.vocab_size,
                tie_word_embeddings: true,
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
        let cfg = T5Config::from_json(config)?;
        let bytes = encoder_layer_size(&cfg) / weight_pack_factor * dtype.size_in_bytes();
        Ok(vec![bytes; cfg.num_layers])
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = T5Config::from_json(config)?;
        Ok(Box::new(model_config(&cfg, cfg.num_layers)))
    }

    fn checkpoint_layer_index(&self, _config: &str, tensor_name: &str) -> Option<usize> {
        checkpoint_layer(ENCODER_LAYER_PATTERN, tensor_name)
    }
}
