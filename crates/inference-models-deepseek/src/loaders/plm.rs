use super::deepseek_family::*;
use super::*;
use crate::plm::{self, PlmConfig};

/// `NormalModelLoader` for PLM (`PLMForCausalLM`).
pub struct PlmLoader;

impl NormalModelLoader for PlmLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let is_gptx = self.is_gptx_for(config, &normal_loading_metadata)?;
        Ok(Box::new(plm::load(
            &PlmConfig::from_json(config)?,
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn is_gptx(&self, _config: &str) -> Result<bool> {
        Ok(false)
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(PlmConfig::from_json(config)?))
    }
}

impl PlmLoader {
    fn spec(config: &str) -> Result<FamilyLoaderSpec> {
        let cfg = PlmConfig::from_json(config)?;
        let mut isq_head = vec![LM_HEAD];
        isq_head.extend(MLA_ATTENTION);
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
            k_head_dim: cfg.q_head_dim(),
            v_head_dim: cfg.v_head_dim,
            attention: AttentionSizing::Mla {
                q_lora_rank: cfg.q_lora_rank,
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
            moe: None,
            isq_head,
        })
    }
}

family_loader!(PlmLoader);
