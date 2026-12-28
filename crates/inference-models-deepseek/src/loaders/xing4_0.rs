use super::deepseek_family::*;
use super::*;
use crate::deepseek_family::MlaAttention;
use crate::xing4_0::Xing4_0Config;

const DRAFT: &str =
    r"layers\.(\d+)\.(eh_proj|mlp\.shared_experts\.(gate|up|down)_proj)\.(weight|bias)$";

/// `NormalLoader` for Xing 4.0 (`Xing4_0ForCausalLM`).
pub struct Xing4_0Loader;

impl NormalModelLoader for Xing4_0Loader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let cfg = Xing4_0Config::from_json(config)?;
        Ok(Box::new(crate::deepseek_family::new_family_model::<
            MlaAttention,
        >(
            &cfg.family()?,
            vb,
            self.is_gptx_for(config, &normal_loading_metadata)?,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Xing4_0Config::from_json(config)?))
    }
}

impl Xing4_0Loader {
    fn spec(config: &str) -> Result<FamilyLoaderSpec> {
        let cfg = Xing4_0Config::from_json(config)?;
        let mut isq_head = vec![LM_HEAD, DRAFT, STACKED_EXPERTS];
        isq_head.extend(MLA_ATTENTION);
        isq_head.extend(Q_LORA);
        let hc_dim = cfg.hc_mult * cfg.hidden_size;
        let hc_mix_dim = (2 + cfg.hc_mult) * cfg.hc_mult;
        // attn_hc + ffn_hc: fn [hc_mix_dim, hc_dim], base [hc_mix_dim], scale [3]
        let layer_extras = 2 * (hc_dim * hc_mix_dim + hc_mix_dim + 3);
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
                dsa: None,
                dsa_full_layers: Vec::new(),
            },
            windowed: None,
            layer_extras,
            moe: cfg.n_routed_experts.map(|n_routed_experts| MoeSizing {
                n_routed_experts,
                moe_intermediate_size: cfg.moe_intermediate_size,
                first_k_dense_replace: cfg.first_k_dense_replace,
                moe_layer_freq: Some(cfg.moe_layer_freq),
                shared_intermediate: cfg
                    .n_shared_experts
                    .filter(|&n| n > 0)
                    .map(|n| cfg.moe_intermediate_size * n),
                correction_bias: cfg.uses_correction_bias(),
            }),
            isq_head,
        })
    }
}

family_loader!(Xing4_0Loader);
