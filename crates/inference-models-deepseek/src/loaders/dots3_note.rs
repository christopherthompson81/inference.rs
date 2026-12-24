use super::deepseek_family::*;
use super::*;
use crate::{
    deepseek_family::{MlaAttention, new_family_model},
    dots3_note::Dots3NoteConfig,
};

const GATE: &str = r"layers\.(\d+)\.self_attn\.g_proj\.(weight|bias)$";

pub struct Dots3NoteLoader;

impl NormalModelLoader for Dots3NoteLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let cfg = Dots3NoteConfig::from_json(config)?;
        Ok(Box::new(new_family_model::<MlaAttention>(
            &cfg.family(),
            vb,
            self.is_gptx_for(config, &normal_loading_metadata)?,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Dots3NoteConfig::from_json(config)?))
    }
}

impl Dots3NoteLoader {
    fn spec(config: &str) -> Result<FamilyLoaderSpec> {
        let cfg = Dots3NoteConfig::from_json(config)?;
        let mut isq_head = vec![LM_HEAD, GATE];
        isq_head.extend(MLA_ATTENTION);
        isq_head.extend(DSA_INDEXER);
        isq_head.push(STACKED_EXPERTS);
        isq_head.extend(Q_LORA);
        let sliding = cfg.sliding_layers();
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
            k_head_dim: cfg.qk_nope_head_dim + cfg.qk_rope_head_dim,
            v_head_dim: cfg.v_head_dim,
            attention: AttentionSizing::Mla {
                q_lora_rank: Some(cfg.q_lora_rank),
                q_head_dim: cfg.qk_nope_head_dim + cfg.qk_rope_head_dim,
                kv_lora_rank: cfg.kv_lora_rank,
                qk_rope_head_dim: cfg.qk_rope_head_dim,
                v_head_dim: cfg.v_head_dim,
                attention_bias: false,
                dsa: Some(cfg.dsa_config()),
                dsa_full_layers: sliding.iter().map(|sliding| !sliding).collect(),
            },
            windowed: Some(WindowedSizing {
                layers: sliding,
                window: cfg.sliding_window_size,
                num_attention_heads: cfg.swa_num_attention_heads,
                attention: AttentionSizing::Mla {
                    q_lora_rank: Some(cfg.swa_q_lora_rank),
                    q_head_dim: cfg.swa_qk_nope_head_dim + cfg.swa_qk_rope_head_dim,
                    kv_lora_rank: cfg.swa_kv_lora_rank,
                    qk_rope_head_dim: cfg.swa_qk_rope_head_dim,
                    v_head_dim: cfg.swa_v_head_dim,
                    attention_bias: false,
                    dsa: None,
                    dsa_full_layers: Vec::new(),
                },
            }),
            layer_extras: 0,
            moe: Some(MoeSizing {
                n_routed_experts: cfg.n_routed_experts,
                moe_intermediate_size: cfg.moe_intermediate_size,
                first_k_dense_replace: cfg.first_k_dense_replace,
                moe_layer_freq: None,
                shared_intermediate: Some(cfg.shared_intermediate_size()),
                correction_bias: true,
            }),
            isq_head,
        })
    }
}

family_loader!(Dots3NoteLoader);
