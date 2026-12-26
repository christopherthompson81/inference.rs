use super::deepseek_family::*;
use super::*;

use crate::deepseek_v4::{DeepseekV4, DeepseekV4Config};
use crate::prompts::{self, DeepSeekV4Efforts};
use inference_nn::kv_cache::Dsv4LayerKind;

// `wo_a` is applied a row group at a time, so it keeps its values
const ISQ: [&str; 14] = [
    LM_HEAD,
    r"^head\.weight$",
    r"layers\.(\d+)\.(self_attn|attn)\.(q_a_proj|q_b_proj|kv_proj|o_b_proj|wq_a|wq_b|wkv|wo_b)\.weight$",
    r"layers\.(\d+)\.(self_attn|attn)\.compressor\.(kv_proj|gate_proj|wkv|wgate)\.weight$",
    r"layers\.(\d+)\.(self_attn|attn)\.compressor\.indexer\.(kv_proj|gate_proj|q_b_proj|scorer\.weights_proj)\.weight$",
    r"layers\.(\d+)\.(self_attn|attn)\.indexer\.(wq_b|weights_proj|compressor\.wkv|compressor\.wgate)\.weight$",
    r"layers\.(\d+)\.(mlp|ffn)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj|w1|w2|w3)\.weight$",
    r"layers\.(\d+)\.(mlp|ffn)\.experts\.(gate_proj|up_proj|down_proj|gate_up_proj|w1|w2|w3)\.weight$",
    r"layers\.(\d+)\.(mlp|ffn)\.shared_experts\.(gate_proj|up_proj|down_proj|w1|w2|w3)\.weight$",
    r"layers\.(\d+)\.engram\.wkv\.weight$",
    r"^mtp\.(\d+)\.(eh_proj|e_proj|h_proj|main_proj)\.weight$",
    r"^mtp\.(\d+)\.(self_attn|attn)\.(q_a_proj|q_b_proj|kv_proj|o_b_proj|wq_a|wq_b|wkv|wo_b)\.weight$",
    r"^mtp\.(\d+)\.(mlp|ffn)\.experts\.(\d+\.)?(gate_proj|up_proj|down_proj|gate_up_proj|w1|w2|w3)\.weight$",
    r"^mtp\.(\d+)\.(mlp|ffn)\.shared_experts\.(gate_proj|up_proj|down_proj|w1|w2|w3)\.weight$",
];

const MOQE: [&str; 3] = [
    r"layers\.(\d+)\.(mlp|ffn)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj|w1|w2|w3)\.weight$",
    r"layers\.(\d+)\.(mlp|ffn)\.experts\.(gate_proj|up_proj|down_proj|gate_up_proj|w1|w2|w3)\.weight$",
    r"^mtp\.(\d+)\.(mlp|ffn)\.experts\.(\d+\.)?(gate_proj|up_proj|down_proj|gate_up_proj|w1|w2|w3)\.weight$",
];

/// `NormalLoader` for DeepSeek-V4 (`DeepseekV4ForCausalLM`).
pub struct DeepSeekV4Loader;

impl NormalModelLoader for DeepSeekV4Loader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        Ok(Box::new(DeepseekV4::new(
            &DeepseekV4Config::from_json(config)?,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(DeepseekV4Config::from_json(config)?))
    }

    fn default_chat_template(&self, _config: &str) -> Option<String> {
        Some(prompts::deepseek_v4(DeepSeekV4Efforts::Unknown))
    }
    fn encoder_chat_template(&self, _config: &str, source: &str) -> Option<String> {
        prompts::deepseek_v4_for(source)
    }
}

impl IsqModelLoader for DeepSeekV4Loader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        FamilyLoaderSpec::promoted_isq_predicates()
    }
    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&ISQ)
    }
    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
    fn isq_layer_regexes_moqe(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&MOQE)
    }
    fn immediate_isq_predicates_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes_moqe(config)
    }
}

impl DeviceMappedModelLoader for DeepSeekV4Loader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = DeepseekV4Config::from_json(config)?;
        let base = standard_non_mapped_size_in_bytes(
            LanguageModelEnds {
                hidden_size: cfg.hidden_size,
                vocab_size: cfg.vocab_size,
                tie_word_embeddings: cfg.tie_word_embeddings,
            },
            quantization,
            dtype,
            weight_pack_factor,
        )?;
        let hc_head = (cfg.hc_mult * cfg.hc_mult * cfg.hidden_size + cfg.hc_mult + 1) * 4;
        let mtp_bytes = if cfg.mtp {
            let h = cfg.hidden_size;
            let d = cfg.head_dim;
            let nh = cfg.num_attention_heads;
            let in_per_group = nh * d / cfg.o_groups;
            let attn = (h * cfg.q_lora_rank
                + cfg.q_lora_rank * nh * d
                + h * d
                + cfg.o_groups * cfg.o_lora_rank * in_per_group
                + cfg.o_groups * cfg.o_lora_rank * h)
                / weight_pack_factor;
            let hc = 2 * ((2 + cfg.hc_mult) * cfg.hc_mult * cfg.hc_mult * h);
            let own = cfg.v41.as_ref().and_then(|v41| v41.dspark_n_routed_experts);
            let experts = own.unwrap_or(cfg.n_routed_experts);
            let moe = (3 * experts * h * cfg.moe_intermediate_size
                + 3 * cfg.n_shared_experts * h * cfg.moe_intermediate_size)
                / weight_pack_factor
                + h * experts;
            let fuse = 2 * h * h / weight_pack_factor + 2 * h;
            let elems = match cfg.dspark_block_size {
                Some(_) => crate::deepseek_v4_dspark::elems(&cfg, 2 * h + attn + hc + moe),
                None => 2 * h + attn + hc + moe + fuse,
            };
            elems * dtype.size_in_bytes()
        } else {
            0
        };
        Ok(base + hc_head + mtp_bytes)
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        let cfg = DeepseekV4Config::from_json(config)?;
        let kinds = cfg.resolved_layer_kinds()?;
        let h = cfg.hidden_size;
        let d = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let in_per_group = nh * d / cfg.o_groups;
        let base_attn = (h * cfg.q_lora_rank
            + cfg.q_lora_rank * nh * d
            + h * d
            + cfg.o_groups * cfg.o_lora_rank * in_per_group
            + cfg.o_groups * cfg.o_lora_rank * h)
            / weight_pack_factor;
        let hc_elems = 2 * ((2 + cfg.hc_mult) * cfg.hc_mult * cfg.hc_mult * h);
        let moe_elems = (3 * cfg.n_routed_experts * h * cfg.moe_intermediate_size
            + 3 * cfg.n_shared_experts * h * cfg.moe_intermediate_size)
            / weight_pack_factor
            + h * cfg.n_routed_experts;

        Ok(kinds
            .iter()
            .enumerate()
            .map(|(i, kind)| {
                let comp = match *kind {
                    Dsv4LayerKind::Sliding => 0,
                    Dsv4LayerKind::Hca { .. } => (2 * h * d) / weight_pack_factor,
                    // V4.1's few sources, counted at every layer that reads them
                    Dsv4LayerKind::Csa { .. } if cfg.v41.is_some() => {
                        (2 * h * d
                            + cfg.q_lora_rank * cfg.index_n_heads * cfg.index_head_dim
                            + h * cfg.index_n_heads)
                            / weight_pack_factor
                    }
                    Dsv4LayerKind::Csa { .. } => {
                        (4 * h * d
                            + 4 * h * cfg.index_head_dim
                            + cfg.q_lora_rank * cfg.index_n_heads * cfg.index_head_dim
                            + h * cfg.index_n_heads)
                            / weight_pack_factor
                    }
                };
                let hash_tbl = if cfg.is_hash_layer(i) {
                    cfg.vocab_size * cfg.num_experts_per_tok * 4
                } else {
                    0
                };
                let engram = match &cfg.v41 {
                    // the table itself stays in host memory
                    Some(v41) if v41.engram.layer_ids.contains(&i) => {
                        let e = &v41.engram;
                        let width = (e.max_ngram_size - 1) * e.n_heads * e.head_dim;
                        width * h * (cfg.hc_mult + 1) / weight_pack_factor
                    }
                    _ => 0,
                };
                (2 * h + base_attn + comp + engram + hc_elems + moe_elems) * dtype.size_in_bytes()
                    + hash_tbl
            })
            .collect())
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(DeepseekV4Config::from_json(config)?.num_hidden_layers)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = DeepseekV4Config::from_json(config)?;
        Ok(Box::new(ModelConfigMetadata {
            max_seq_len: cfg.max_position_embeddings,
            num_layers: cfg.num_hidden_layers + cfg.mtp_kv_layers(),
            hidden_size: cfg.hidden_size,
            num_kv_heads: cfg.num_key_value_heads,
            num_attn_heads: cfg.num_attention_heads,
            sliding_window: Some(cfg.sliding_window),
            k_head_dim: cfg.head_dim,
            v_head_dim: cfg.head_dim,
            kv_cache_layout: inference_nn::paged_attention::KvCacheLayout::Standard,
        }))
    }
}
