use super::deepseek_family::*;
use super::*;

use crate::kimi_k3::Config;
use crate::prompts;

const ISQ: [&str; 9] = [
    LM_HEAD,
    r"layers\.(\d+)\.self_attn\.(q_proj|q_a_proj|q_b_proj|k_proj|v_proj|o_proj|g_proj|kv_a_proj_with_mqa|kv_b_proj|k_b_proj|v_b_proj)\.weight$",
    r"layers\.(\d+)\.self_attn\.(f_a_proj|f_b_proj|b_proj)\.weight$",
    r"layers\.(\d+)\.block_sparse_moe\.(routed_expert_down_proj|routed_expert_up_proj)\.weight$",
    r"layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.(w1|w2|w3|gate_proj|up_proj|down_proj)\.weight$",
    r"layers\.(\d+)\.block_sparse_moe\.experts\.(w1|w2|w3|gate_proj|up_proj|down_proj)\.weight$",
    r"layers\.(\d+)\.block_sparse_moe\.shared_experts\.(gate_proj|up_proj|down_proj)\.weight$",
    r"layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$",
    r"layers\.(\d+)\.mlp\.experts\.(gate_proj|up_proj|down_proj)\.weight$",
];

const MOQE: [&str; 2] = [
    r"layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.(w1|w2|w3|gate_proj|up_proj|down_proj)\.weight$",
    r"layers\.(\d+)\.block_sparse_moe\.experts\.(w1|w2|w3|gate_proj|up_proj|down_proj)\.weight$",
];

fn spec(cfg: &Config) -> FamilyLoaderSpec {
    FamilyLoaderSpec {
        hidden_size: cfg.hidden_size,
        vocab_size: cfg.vocab_size,
        intermediate_size: cfg.intermediate_size,
        num_hidden_layers: cfg.num_hidden_layers,
        mtp_layers: 0,
        num_attention_heads: cfg.num_attention_heads,
        max_position_embeddings: cfg.model_max_length,
        tie_word_embeddings: cfg.tie_word_embeddings,
        num_kv_heads: cfg.num_attention_heads,
        k_head_dim: cfg.qk_rope_head_dim + cfg.qk_nope_head_dim,
        v_head_dim: cfg.v_head_dim,
        attention: AttentionSizing::Mla {
            q_lora_rank: cfg.q_lora_rank,
            q_head_dim: cfg.qk_rope_head_dim + cfg.qk_nope_head_dim,
            kv_lora_rank: cfg.kv_lora_rank,
            qk_rope_head_dim: cfg.qk_rope_head_dim,
            v_head_dim: cfg.v_head_dim,
            attention_bias: false,
            dsa: cfg.dsa_config(),
            dsa_full_layers: cfg.dsa_full_layers(),
        },
        windowed: None,
        layer_extras: 0,
        moe: Some(MoeSizing {
            n_routed_experts: cfg.num_experts,
            moe_intermediate_size: cfg.moe_intermediate_size,
            first_k_dense_replace: cfg.first_k_dense_replace,
            moe_layer_freq: Some(cfg.moe_layer_freq),
            shared_intermediate: (cfg.num_shared_experts > 0)
                .then_some(cfg.moe_intermediate_size * cfg.num_shared_experts),
            correction_bias: true,
        }),
        isq_head: Vec::new(),
    }
}

// KDA layer with full-rank gate (`g_proj` = h * w instead of low-rank g_a/g_b).
fn kda_elems(cfg: &Config, weight_pack_factor: inference_quant::PackFactor) -> usize {
    let kda = cfg.kda();
    let (h, w, n) = (cfg.hidden_size, kda.width(), kda.head_dim);
    let projections = (5 * h * w + (h * n + n * w) + h * kda.heads) / weight_pack_factor;
    projections + kda.conv_dim() * kda.conv_kernel + w + kda.heads + n
}

fn ffn_elems(cfg: &Config, layer: usize, weight_pack_factor: inference_quant::PackFactor) -> usize {
    let h = cfg.hidden_size;
    if !cfg.is_moe_layer(layer) {
        return (3 * h * cfg.intermediate_size) / weight_pack_factor;
    }
    let routed_h = cfg.latent_hidden_size().unwrap_or(h);
    let routed_experts =
        (3 * cfg.num_experts * routed_h * cfg.moe_intermediate_size) / weight_pack_factor;
    let latent_projs = if cfg.latent_hidden_size().is_some() {
        (2 * h * routed_h) / weight_pack_factor + routed_h
    } else {
        0
    };
    let shared = (3 * h * cfg.moe_intermediate_size * cfg.num_shared_experts) / weight_pack_factor;
    let router = h * cfg.num_experts + cfg.num_experts;
    routed_experts + latent_projs + shared + router
}

/// `NormalLoader` for Kimi-K3 (`KimiK3ForConditionalGeneration` text model).
pub struct KimiK3Loader;

impl NormalModelLoader for KimiK3Loader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        Ok(Box::new(crate::kimi_k3::Model::new(
            &Config::from_json(config)?,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Config::from_json(config)?))
    }

    fn default_chat_template(&self, _config: &str) -> Option<String> {
        Some(prompts::KIMI_K3.to_string())
    }
    fn encoder_chat_template(&self, _config: &str, source: &str) -> Option<String> {
        prompts::kimi_k3_for(source)
    }
}

impl IsqModelLoader for KimiK3Loader {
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

impl DeviceMappedModelLoader for KimiK3Loader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = Config::from_json(config)?;
        let base = spec(&cfg).non_mapped_size_in_bytes(dtype, weight_pack_factor, quantization)?;
        let res = if cfg.attn_res_block_size > 0 {
            cfg.hidden_size * 4
        } else {
            0
        };
        Ok(base + res)
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        let cfg = Config::from_json(config)?;
        let spec = spec(&cfg);
        let mla_gate =
            (cfg.hidden_size * cfg.num_attention_heads * cfg.v_head_dim) / weight_pack_factor;
        let kda = kda_elems(&cfg, weight_pack_factor);
        let res_elems = if cfg.attn_res_block_size > 0 {
            2 * cfg.hidden_size
        } else {
            0
        };
        Ok((0..cfg.num_hidden_layers)
            .map(|layer| {
                let attention = if cfg.is_full_attention(layer) {
                    spec.attention_elems(layer, weight_pack_factor) + mla_gate
                } else {
                    kda
                };
                (2 * cfg.hidden_size
                    + res_elems
                    + attention
                    + ffn_elems(&cfg, layer, weight_pack_factor))
                    * dtype.size_in_bytes()
            })
            .collect())
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(Config::from_json(config)?.num_hidden_layers)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = Config::from_json(config)?;
        let paged = (0..cfg.num_hidden_layers)
            .map(|layer| cfg.is_full_attention(layer))
            .collect();
        let hybrid = inference_nn::paged_attention::HybridPagedKvCacheConfig::new(
            spec(&cfg).metadata(),
            paged,
        )
        .with_recurrent_state_bytes(cfg.recurrent_state_bytes(DType::F32));
        let full_count = cfg.dsa_full_layer_count();
        if let Some(dsa) = cfg.dsa_config().filter(|_| full_count > 0) {
            Ok(Box::new(
                inference_nn::paged_attention::AuxiliaryPagedKvCacheConfig::new(
                    Arc::new(hybrid),
                    dsa.auxiliary_paged_layers(full_count),
                ),
            ))
        } else {
            Ok(Box::new(hybrid))
        }
    }
}
