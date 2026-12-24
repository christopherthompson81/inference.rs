use super::deepseek_family::*;
use super::*;
use crate::deepseek::{DeepSeekConfig, DeepSeekVersion};
use crate::prompts;

fn spec(config: &str, version: DeepSeekVersion) -> Result<FamilyLoaderSpec> {
    let cfg = DeepSeekConfig::from_json(config)?;
    let dsa = cfg.effective_dsa(version);
    let mut isq_head = vec![LM_HEAD];
    isq_head.extend(MLA_ATTENTION);
    if dsa.is_some() {
        isq_head.extend(DSA_INDEXER);
    }
    isq_head.push(STACKED_EXPERTS);
    if cfg.q_lora_rank.is_some() {
        isq_head.extend(Q_LORA);
    } else {
        isq_head.push(Q_PROJ);
    }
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
            q_lora_rank: cfg.q_lora_rank,
            q_head_dim: cfg.q_head_dim(),
            kv_lora_rank: cfg.kv_lora_rank,
            qk_rope_head_dim: cfg.qk_rope_head_dim,
            v_head_dim: cfg.v_head_dim,
            attention_bias: cfg.attention_bias,
            dsa,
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
            correction_bias: cfg.uses_correction_bias(version),
        }),
        isq_head,
    })
}

macro_rules! deepseek_loader {
    ($loader:ident, $version:expr, $doc:literal) => {
        #[doc = $doc]
        pub struct $loader;

        impl NormalModelLoader for $loader {
            fn load(
                &self,
                config: &str,
                vb: ShardedVarBuilder,
                normal_loading_metadata: NormalLoadingMetadata,
                attention_mechanism: AttentionImplementation,
            ) -> Result<Box<dyn NormalModel + Send + Sync>> {
                let cfg = DeepSeekConfig::from_json(config)?;
                Ok(Box::new(crate::deepseek_family::new_family_model::<
                    crate::deepseek_family::MlaAttention,
                >(
                    &cfg.family($version),
                    vb,
                    self.is_gptx_for(config, &normal_loading_metadata)?,
                    normal_loading_metadata,
                    attention_mechanism,
                )?))
            }
            fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
                Ok(Box::new(DeepSeekConfig::from_json(config)?))
            }

            fn default_chat_template(&self, _config: &str) -> Option<String> {
                matches!($version, DeepSeekVersion::V32).then(|| prompts::DEEPSEEK_V32.to_string())
            }
            fn encoder_chat_template(&self, _config: &str, source: &str) -> Option<String> {
                matches!($version, DeepSeekVersion::V32)
                    .then(|| prompts::deepseek_v32_for(source))
                    .flatten()
            }
        }

        impl $loader {
            fn spec(config: &str) -> Result<FamilyLoaderSpec> {
                spec(config, $version)
            }
        }

        family_loader!($loader);
    };
}

deepseek_loader!(
    DeepSeekV2Loader,
    DeepSeekVersion::V2,
    "`NormalLoader` for a DeepSeekV2 model."
);
deepseek_loader!(
    DeepSeekV3Loader,
    DeepSeekVersion::V3,
    "`NormalLoader` for a DeepSeekV3 model."
);
deepseek_loader!(
    DeepSeekV32Loader,
    DeepSeekVersion::V32,
    "`NormalLoader` for a DeepSeekV3.2 model with DeepSeek Sparse Attention."
);
