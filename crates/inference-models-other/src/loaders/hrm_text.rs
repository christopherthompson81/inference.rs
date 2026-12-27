use std::fmt::Debug;

use anyhow::Result;
use inference_nn::{
    loaders::{
        AutoDeviceMapQuantization, DeviceMappedModelLoader, IsqModelLoader, NormalModelLoader,
        isq_regexes, language_model_pack_factors,
    },
    matformer::MatformerSliceConfig,
    model::{NormalLoadingMetadata, NormalModel},
    paged_attention::{
        AttentionImplementation, KvCacheLayout, ModelConfigLike, ModelConfigMetadata,
    },
};
use inference_quant::{PackFactor, ShardedVarBuilder};
use inference_tensor::DType;
use regex::Regex;

use crate::hrm_text::{HrmTextConfig, HrmTextModel};

pub struct HrmTextLoader;

impl NormalModelLoader for HrmTextLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        metadata: NormalLoadingMetadata,
        attention: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let is_gptx = self.is_gptx_for(config, &metadata)?;
        let cfg = HrmTextConfig::from_json(config)?;
        Ok(Box::new(HrmTextModel::new(
            &cfg, vb, is_gptx, metadata, attention,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(HrmTextConfig::from_json(config)?))
    }
}

impl IsqModelLoader for HrmTextLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^model\.embed_tokens\.weight$",
            r"^lm_head\.(weight|bias)$",
        ])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"lm_head\.(weight|bias)$",
            r"[LH]_module\.layers\.(\d+)\.attn\.(gqkv_proj|gate_proj|q_proj|k_proj|v_proj|o_proj)\.weight$",
            r"[LH]_module\.layers\.(\d+)\.mlp\.(gate_up_proj|gate_proj|up_proj|down_proj)\.weight$",
        ])
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl DeviceMappedModelLoader for HrmTextLoader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        pack: PackFactor,
        quantization: Option<&AutoDeviceMapQuantization<'_>>,
        _matformer: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = HrmTextConfig::from_json(config)?;
        let (embed_pack, head_pack) = language_model_pack_factors(
            quantization,
            "model.embed_tokens.weight",
            "lm_head.weight",
            cfg.tie_word_embeddings,
            dtype,
            pack,
        )?;
        let rows = cfg.hidden_size * cfg.vocab_size;
        let head = if cfg.tie_word_embeddings {
            0
        } else {
            rows / head_pack
        };
        Ok((rows / embed_pack + head) * dtype.size_in_bytes()
            + cfg.hidden_size * DType::F32.size_in_bytes())
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        pack: PackFactor,
        _matformer: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        let cfg = HrmTextConfig::from_json(config)?;
        let hidden = cfg.hidden_size;
        let q = cfg.num_attention_heads * cfg.head_dim();
        let kv = cfg.num_kv_heads() * cfg.head_dim();
        // gate + q + k + v + o + gate_mlp + up_mlp + down_mlp
        let elems = (3 * hidden * q + 2 * hidden * kv + 3 * hidden * cfg.intermediate_size) / pack;
        Ok(vec![
            elems * dtype.size_in_bytes();
            2 * cfg.layers_per_stack()
        ])
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = HrmTextConfig::from_json(config)?;
        Ok(Box::new(ModelConfigMetadata {
            max_seq_len: cfg.max_position_embeddings,
            num_layers: cfg.total_cache_slots(),
            hidden_size: cfg.hidden_size,
            num_kv_heads: cfg.num_kv_heads(),
            num_attn_heads: cfg.num_attention_heads,
            sliding_window: None,
            k_head_dim: cfg.head_dim(),
            v_head_dim: cfg.head_dim(),
            kv_cache_layout: KvCacheLayout::Standard,
        }))
    }
}
