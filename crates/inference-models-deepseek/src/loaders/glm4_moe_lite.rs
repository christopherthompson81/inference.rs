use super::deepseek_family::*;
use super::*;
use crate::moe::RouterMethod;

/// `NormalLoader` for a GLM 4 MoE Lite model (GLM-4.7-Flash).
pub struct GLM4MoeLiteLoader;

impl NormalModelLoader for GLM4MoeLiteLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let cfg = crate::glm4_moe_lite::Glm4MoeLiteConfig::from_json(config)?;
        Ok(Box::new(crate::deepseek_family::new_family_model::<
            crate::deepseek_family::MlaAttention,
        >(
            &cfg.family(),
            vb,
            self.is_gptx_for(config, &normal_loading_metadata)?,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        let cfg = crate::glm4_moe_lite::Glm4MoeLiteConfig::from_json(config)?;
        Ok(Box::new(cfg))
    }
}

impl GLM4MoeLiteLoader {
    fn spec(config: &str) -> Result<FamilyLoaderSpec> {
        let cfg = crate::glm4_moe_lite::Glm4MoeLiteConfig::from_json(config)?;
        let mut isq_head = vec![LM_HEAD];
        isq_head.extend(MLA_ATTENTION);
        isq_head.extend(Q_LORA);
        isq_head.push(STACKED_EXPERTS);
        Ok(FamilyLoaderSpec {
            hidden_size: cfg.hidden_size,
            vocab_size: cfg.vocab_size,
            intermediate_size: cfg.intermediate_size,
            num_hidden_layers: cfg.num_hidden_layers,
            mtp_layers: 0,
            num_attention_heads: cfg.num_attention_heads,
            max_position_embeddings: cfg.max_position_embeddings,
            tie_word_embeddings: cfg.tie_word_embeddings,
            num_kv_heads: cfg.num_attention_heads,
            k_head_dim: cfg.qk_rope_head_dim + cfg.qk_nope_head_dim,
            v_head_dim: cfg.v_head_dim,
            attention: AttentionSizing::Mla {
                q_lora_rank: Some(cfg.q_lora_rank),
                q_head_dim: cfg.q_head_dim(),
                kv_lora_rank: cfg.kv_lora_rank,
                qk_rope_head_dim: cfg.qk_rope_head_dim,
                v_head_dim: cfg.v_head_dim,
                attention_bias: false,
                dsa: None,
                dsa_full_layers: Vec::new(),
            },
            windowed: None,
            layer_extras: 0,
            moe: Some(MoeSizing {
                n_routed_experts: cfg.n_routed_experts,
                moe_intermediate_size: cfg.moe_intermediate_size,
                first_k_dense_replace: cfg.first_k_dense_replace,
                moe_layer_freq: Some(cfg.moe_layer_freq),
                shared_intermediate: (cfg.n_shared_experts > 0)
                    .then_some(cfg.moe_intermediate_size * cfg.n_shared_experts),
                correction_bias: cfg.router_config().method == RouterMethod::NoAuxTc,
            }),
            isq_head,
        })
    }
}

family_loader!(GLM4MoeLiteLoader);
