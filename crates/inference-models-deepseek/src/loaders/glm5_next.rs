use super::deepseek_family::*;
use super::*;
use crate::glm5_next::Config;

const ISQ: [&str; 6] = [
    LM_HEAD,
    r"layers\.(\d+)\.self_attn\.(q_proj|q_a_proj|q_b_proj|k_proj|v_proj|o_proj|kv_a_proj_with_mqa|kv_b_proj|k_b_proj|v_b_proj)\.weight$",
    r"layers\.(\d+)\.self_attn\.(f_a_proj|f_b_proj|g_a_proj|g_b_proj|b_proj)\.weight$",
    r"layers\.(\d+)\.self_attn\.indexer\.(wq_b|wk|weights_proj|index_kpool_compress_gate)\.(weight|bias)$",
    r"layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$",
    r"layers\.(\d+)\.mlp\.(experts|shared_experts)\.(gate_proj|up_proj|down_proj)\.weight$",
];

const MOQE: [&str; 2] = [
    r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$",
    r"layers\.(\d+)\.mlp\.experts\.(gate_proj|up_proj|down_proj)\.weight$",
];

fn spec(cfg: &Config) -> FamilyLoaderSpec {
    FamilyLoaderSpec {
        hidden_size: cfg.hidden_size,
        vocab_size: cfg.vocab_size,
        intermediate_size: cfg.intermediate_size,
        num_hidden_layers: cfg.num_hidden_layers,
        mtp_layers: cfg.mtp_layers(),
        num_attention_heads: cfg.num_attention_heads,
        max_position_embeddings: cfg.max_position_embeddings,
        tie_word_embeddings: cfg.tie_word_embeddings,
        num_kv_heads: cfg.num_attention_heads,
        k_head_dim: cfg.q_head_dim(),
        v_head_dim: cfg.v_head_dim,
        attention: AttentionSizing::Mla {
            q_lora_rank: Some(cfg.q_lora_rank),
            q_head_dim: cfg.q_head_dim(),
            kv_lora_rank: cfg.kv_lora_rank,
            qk_rope_head_dim: cfg.qk_rope_head_dim,
            v_head_dim: cfg.v_head_dim,
            attention_bias: cfg.attention_bias,
            dsa: Some(cfg.dsa_config()),
            dsa_full_layers: cfg.dsa_full_layers(),
        },
        windowed: None,
        layer_extras: 0,
        moe: (cfg.n_routed_experts > 0).then_some(MoeSizing {
            n_routed_experts: cfg.n_routed_experts,
            moe_intermediate_size: cfg.moe_intermediate_size,
            first_k_dense_replace: cfg.first_k_dense_replace,
            moe_layer_freq: Some(cfg.moe_layer_freq),
            shared_intermediate: (cfg.n_shared_experts > 0)
                .then_some(cfg.moe_intermediate_size * cfg.n_shared_experts),
            correction_bias: true,
        }),
        isq_head: Vec::new(),
    }
}

fn kda_elems(cfg: &Config, weight_pack_factor: inference_quant::PackFactor) -> usize {
    let kda = cfg.kda();
    let (h, w, n) = (cfg.hidden_size, kda.width(), kda.head_dim);
    let projections = (4 * h * w + 2 * (h * n + n * w) + h * kda.heads) / weight_pack_factor;
    projections + kda.conv_dim() * kda.conv_kernel + w + kda.heads + n
}

fn hc_elems(cfg: &Config) -> usize {
    let hc = cfg.hc_mult;
    let mix_dim = (2 + hc) * hc;
    2 * (mix_dim * hc * cfg.hidden_size + mix_dim + 3)
}

/// `NormalLoader` for GLM-5.3-Flash (`Glm5Next` text model).
pub struct Glm5NextLoader;

impl NormalModelLoader for Glm5NextLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let cfg = Config::from_json(config)?;
        Ok(Box::new(crate::glm5_next::Model::new(
            &cfg,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Config::from_json(config)?))
    }
}

const PROMOTED: [&str; 3] = [
    r"^model\.embed_tokens\.weight$",
    r"^model\.language_model\.embed_tokens\.weight$",
    r"^lm_head\.(weight|bias)$",
];

impl IsqModelLoader for Glm5NextLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&PROMOTED)
    }
    fn isq_layer_regexes(&self, config: &str) -> Result<Vec<Regex>> {
        let cfg = Config::from_json(config)?;
        let mut patterns: Vec<&str> = ISQ.to_vec();
        if cfg.mtp_layers() > 0 {
            patterns.push(r"layers\.(\d+)\.eh_proj\.(weight|bias)$");
        }
        isq_regexes(&patterns)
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

impl DeviceMappedModelLoader for Glm5NextLoader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = Config::from_json(config)?;
        spec(&cfg).non_mapped_size_in_bytes(dtype, weight_pack_factor, quantization)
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
        let kda = kda_elems(&cfg, weight_pack_factor);
        let hc = hc_elems(&cfg);
        Ok((0..cfg.num_hidden_layers)
            .map(|layer| {
                let attention = if cfg.is_full_attention(layer) {
                    spec.attention_elems(layer, weight_pack_factor)
                } else {
                    kda
                };
                (2 * cfg.hidden_size + hc + attention + spec.mlp_elems(layer, weight_pack_factor))
                    * dtype.size_in_bytes()
            })
            .collect())
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(Config::from_json(config)?.num_hidden_layers)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = Config::from_json(config)?;
        let spec = spec(&cfg);
        let mut paged: Vec<bool> = (0..cfg.num_hidden_layers)
            .map(|layer| cfg.is_full_attention(layer))
            .collect();
        paged.extend(std::iter::repeat_n(true, cfg.mtp_layers()));
        let hybrid =
            inference_nn::paged_attention::HybridPagedKvCacheConfig::new(spec.metadata(), paged)
                .with_recurrent_state_bytes(cfg.recurrent_state_bytes(DType::F32));
        let full_count = cfg.dsa_full_layer_count();
        if full_count > 0 {
            Ok(Box::new(
                inference_nn::paged_attention::AuxiliaryPagedKvCacheConfig::new(
                    Arc::new(hybrid),
                    cfg.dsa_config().auxiliary_paged_layers(full_count),
                ),
            ))
        } else {
            Ok(Box::new(hybrid))
        }
    }
}
