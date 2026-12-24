use super::*;

use crate::lfm2::Config as Lfm2Config;
use crate::lfm2_bidirectional::Lfm2BidirectionalModel;
use inference_nn::model::EmbeddingModel;

/// `EmbeddingModelLoader` for bidirectional LFM2 encoders and embedders
/// (`Lfm2BidirectionalModel`, `Lfm2BidirectionalForMaskedLM`), sized as the causal LFM2 is.
pub struct Lfm2BidirectionalLoader;

impl EmbeddingModelLoader for Lfm2BidirectionalLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        _attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn EmbeddingModel + Send + Sync>> {
        Ok(Box::new(Lfm2BidirectionalModel::new(
            &Lfm2Config::from_json(config)?,
            vb,
            normal_loading_metadata,
        )?))
    }

    fn has_causal_attention(&self, _config: &str) -> Result<bool> {
        Ok(false)
    }

    fn hides_tokens(&self, _config: &str) -> Result<bool> {
        Ok(true)
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Lfm2Config::from_json(config)?))
    }

    fn get_device_for_tensor(
        &self,
        config: &str,
        _mapper: &dyn DeviceMapper,
        loading_isq: bool,
    ) -> Result<Arc<dyn Fn(String) -> DeviceForLoadTensor + Send + Sync + 'static>> {
        layer_indexed_device(
            ROOT_OR_NESTED_LAYER_INDEX_PATTERN,
            Lfm2Config::from_json(config)?.num_hidden_layers,
            loading_isq,
        )
    }
}

impl IsqModelLoader for Lfm2BidirectionalLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[r"^(lfm2\.)?embed_tokens\.weight$"])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|out_proj)\.weight$",
            r"layers\.(\d+)\.conv\.(in_proj|out_proj)\.weight$",
            r"layers\.(\d+)\.feed_forward\.(w1|w2|w3)\.weight$",
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for Lfm2BidirectionalLoader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&AutoDeviceMapQuantization<'_>>,
        matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        Lfm2Loader.non_mapped_size_in_bytes(
            config,
            dtype,
            weight_pack_factor,
            quantization,
            matformer_config,
        )
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        Lfm2Loader.layer_sizes_in_bytes(config, dtype, weight_pack_factor, matformer_config)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        Lfm2Loader.model_config(config)
    }
}
