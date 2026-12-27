use super::deepseek_family::*;
use super::*;
use crate::hy4_flash::{Config, load_text_model};

const GATE: &str = r"layers\.(\d+)\.self_attn\.linear_gate\.(weight|bias)$";
const LATENT_MOE: &str = r"layers\.(\d+)\.mlp\.routed_expert_(down|up)_proj\.(weight|bias)$";
const COMPRESSED_IDX: &str = r"layers\.(\d+)\.self_attn\.compressed_indexer\.(query|token_key|key_value|key_gate|head_weight)_projection\.(weight|bias)$";
const DRAFT: &str =
    r"mtp_layers\.(\d+)\.(eh_proj|mlp\.shared_experts\.(gate|up|down)_proj)\.(weight|bias)$";

/// `NormalLoader` for Tencent Hy4-flash (`HYV4FlashForCausalLM`).
pub struct Hy4FlashLoader;

impl NormalModelLoader for Hy4FlashLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let cfg = Config::from_json(config)?;
        Ok(Box::new(load_text_model(
            &cfg,
            vb,
            self.is_gptx_for(config, &normal_loading_metadata)?,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Config::from_json(config)?))
    }
}

impl Hy4FlashLoader {
    fn spec(config: &str) -> Result<FamilyLoaderSpec> {
        let cfg = Config::from_json(config)?;
        let mut isq_head = vec![
            LM_HEAD,
            GATE,
            LATENT_MOE,
            COMPRESSED_IDX,
            DRAFT,
            STACKED_EXPERTS,
        ];
        isq_head.extend(MLA_ATTENTION);
        isq_head.extend(Q_LORA);
        let swa = cfg.is_swa_layers();
        let swa_spec = WindowedSizing {
            layers: swa,
            num_attention_heads: cfg.swa_num_attention_heads,
            window: cfg.sliding_window,
            attention: AttentionSizing::Mla {
                q_lora_rank: Some(cfg.q_lora_rank),
                q_head_dim: cfg.q_head_dim(),
                kv_lora_rank: cfg.kv_lora_rank,
                qk_rope_head_dim: cfg.qk_rope_head_dim,
                v_head_dim: cfg.v_head_dim,
                attention_bias: cfg.attention_bias,
                dsa: None,
                dsa_full_layers: Vec::new(),
            },
            standalone_draft: false,
        };
        Ok(FamilyLoaderSpec {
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
                dsa: (cfg.use_dsa && cfg.use_compressed_indexer).then(|| cfg.dsa()),
                dsa_full_layers: cfg.full_indexers(),
            },
            windowed: Some(swa_spec),
            layer_extras: cfg.hidden_size * cfg.num_attention_heads * cfg.v_head_dim,
            moe: Some(MoeSizing {
                n_routed_experts: cfg.n_routed_experts,
                moe_intermediate_size: cfg.moe_intermediate_size,
                first_k_dense_replace: cfg.dense_layers(),
                moe_layer_freq: None,
                shared_intermediate: (cfg.n_shared_experts > 0)
                    .then_some(cfg.moe_intermediate_size * cfg.n_shared_experts),
                correction_bias: true,
            }),
            isq_head,
        })
    }
}

family_loader!(Hy4FlashLoader);
