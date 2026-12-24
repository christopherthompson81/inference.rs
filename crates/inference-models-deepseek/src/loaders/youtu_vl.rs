use super::*;

use crate::youtu_vl::{self, LM_HEAD, MERGE, TEXT, YoutuVlConfig, inputs_processor::MAX_PATCHES};
use inference_nn::paged_attention::KvCacheLayout;

/// `MultimodalLoader` for Youtu-VL (`YoutuVLForConditionalGeneration`).
pub struct YoutuVlLoader;

impl TextLayerShape for YoutuVlConfig {
    fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    fn elems(&self, weight_pack_factor: inference_quant::PackFactor) -> usize {
        let (hidden, heads, latent) = (
            self.hidden_size,
            self.num_attention_heads,
            self.kv_lora_rank,
        );
        let packed = |rows: usize, columns: usize| rows * columns / weight_pack_factor;
        let bias = |size| bias_if!(self.attention_bias, size);
        let query = heads * (self.qk_nope_head_dim + self.qk_rope_head_dim);
        let query = match self.q_lora_rank {
            Some(rank) => packed(hidden, rank) + bias(rank) + rank + packed(rank, query),
            None => packed(hidden, query),
        };
        let compressed = latent + self.qk_rope_head_dim;
        let key_value = packed(hidden, compressed)
            + bias(compressed)
            + latent
            + packed(latent, heads * (self.qk_nope_head_dim + self.v_head_dim));
        let output = packed(heads * self.v_head_dim, hidden) + bias(hidden);
        query + key_value + output + 3 * packed(hidden, self.intermediate_size) + 2 * hidden
    }

    fn attention_projections(&self) -> &'static str {
        "q_proj|q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj|o_proj"
    }

    fn model_config(&self, num_layers: usize, max_seq_len: usize) -> ModelConfigMetadata {
        ModelConfigMetadata {
            max_seq_len,
            num_layers,
            hidden_size: self.hidden_size,
            num_kv_heads: 1,
            num_attn_heads: self.num_attention_heads,
            sliding_window: None,
            k_head_dim: self.kv_lora_rank + self.qk_rope_head_dim,
            v_head_dim: self.kv_lora_rank,
            kv_cache_layout: KvCacheLayout::Mla {
                kv_lora_rank: self.kv_lora_rank,
                kpe_head_dim: self.qk_rope_head_dim,
            },
        }
    }
}

impl ImageTextLoader for YoutuVlLoader {
    fn layout(&self, config: &str) -> Result<ImageTextLayout> {
        let cfg = YoutuVlConfig::from_json(config)?;
        let vision = &cfg.vision_config;
        let merged = vision.hidden_size * MERGE.pow(2);
        let merger = vision.hidden_size + (merged + 1) * merged + (merged + 1) * cfg.hidden_size;
        Ok(ImageTextLayout {
            text: TEXT,
            lm_head: LM_HEAD,
            num_layers: cfg.num_hidden_layers,
            vocab_size: cfg.vocab_size,
            max_position_embeddings: cfg.max_position_embeddings,
            tie_word_embeddings: cfg.tie_word_embeddings,
            tower_elems: vision.weight_elems() + merger,
            tower_act_elems: 2 * MAX_PATCHES * vision.intermediate_size,
            layer: Box::new(cfg),
        })
    }

    fn config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(YoutuVlConfig::from_json(config)?))
    }

    fn load_model(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        Ok(Box::new(youtu_vl::load(
            &YoutuVlConfig::from_json(config)?,
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
}
