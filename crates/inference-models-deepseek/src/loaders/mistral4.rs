use super::deepseek_family::*;
use super::*;
use crate::mistral4::Mistral4Config;

/// `NormalLoader` for a Mistral 4 (`Mistral4ForCausalLM`) text model.
pub struct Mistral4Loader;

pub(super) fn spec(cfg: &Mistral4Config) -> FamilyLoaderSpec {
    let mut isq_head = vec![LM_HEAD];
    isq_head.extend(MLA_ATTENTION);
    isq_head.push(STACKED_EXPERTS);
    if cfg.q_lora_rank.is_some() {
        isq_head.extend(Q_LORA);
    } else {
        isq_head.push(Q_PROJ);
    }
    FamilyLoaderSpec {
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
            q_lora_rank: cfg.q_lora_rank,
            q_head_dim: cfg.q_head_dim(),
            kv_lora_rank: cfg.kv_lora_rank,
            qk_rope_head_dim: cfg.qk_rope_head_dim,
            v_head_dim: cfg.v_head_dim,
            attention_bias: cfg.attention_bias,
            dsa: None,
            dsa_full_layers: Vec::new(),
        },
        windowed: None,
        layer_extras: 0,
        moe: cfg.n_routed_experts.map(|n_routed_experts| MoeSizing {
            n_routed_experts,
            moe_intermediate_size: cfg.moe_intermediate_size,
            first_k_dense_replace: cfg.first_k_dense_replace,
            moe_layer_freq: Some(cfg.moe_layer_freq),
            shared_intermediate: cfg
                .n_shared_experts
                .filter(|&n| n > 0)
                .map(|n| cfg.moe_intermediate_size * n),
            correction_bias: false,
        }),
        isq_head,
    }
}

impl NormalModelLoader for Mistral4Loader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let cfg = Mistral4Config::from_json(config)?;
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
        Ok(Box::new(Mistral4Config::from_json(config)?))
    }
}

impl Mistral4Loader {
    fn spec(config: &str) -> Result<FamilyLoaderSpec> {
        Ok(spec(&Mistral4Config::from_json(config)?))
    }
}

family_loader!(Mistral4Loader);
