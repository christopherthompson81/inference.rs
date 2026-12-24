//! Sarvam-105B (`SarvamMLAForCausalLM`): DeepSeek-V3's decoder without a query LoRA.

use inference_quant::QuantizedConfig;

use crate::deepseek_family::{
    FamilyConfig, MlaConfig, MoeSpec, O_PROJ, SharedExpert, mla_softmax_scale,
};
use crate::layers::{Activation, DeepSeekV2RopeScaling};
use crate::moe::{
    CORRECTION_BIAS, ExpertProjNames, GroupedRouterConfig, RouterMethod, RouterRenorm,
    RouterScoring,
};

#[derive(inference_json::FromJson, Clone, Debug)]
pub struct SarvamMlaConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub num_experts: usize,
    pub num_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub first_k_dense_replace: usize,
    pub routed_scaling_factor: f64,
    pub rms_norm_eps: f64,
    pub rope_theta: f32,
    pub rope_scaling: Option<DeepSeekV2RopeScaling>,
    pub max_position_embeddings: usize,
    pub hidden_act: Activation,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl SarvamMlaConfig {
    pub fn q_head_dim(&self) -> usize {
        self.qk_rope_head_dim + self.qk_nope_head_dim
    }

    pub fn shared_intermediate(&self) -> Option<usize> {
        (self.num_shared_experts > 0)
            .then_some(self.moe_intermediate_size * self.num_shared_experts)
    }

    pub fn family(&self) -> FamilyConfig<MlaConfig> {
        FamilyConfig {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            mtp_layers: 0,
            num_attention_heads: self.num_attention_heads,
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            tie_word_embeddings: self.tie_word_embeddings,
            embed_scale: None,
            logit_scale: None,
            streams: None,
            mtp_names: None,
            hidden_act: self.hidden_act,
            quantization_config: self.quantization_config.clone(),
            moe: Some(MoeSpec {
                n_routed_experts: self.num_experts,
                num_experts_per_tok: Some(self.num_experts_per_tok),
                moe_intermediate_size: self.moe_intermediate_size,
                first_k_dense_replace: self.first_k_dense_replace,
                moe_layer_freq: None,
                shared_expert: self.shared_intermediate().map(SharedExpert::Sharded),
                router: GroupedRouterConfig {
                    scoring: RouterScoring::Sigmoid,
                    method: RouterMethod::NoAuxTc,
                    n_group: 1,
                    topk_group: 1,
                    routed_scaling_factor: self.routed_scaling_factor,
                    renorm: RouterRenorm::TopkProb {
                        norm_topk_prob: self.num_experts_per_tok > 1,
                    },
                },
                expert_proj_names: ExpertProjNames::DEFAULT,
                latent_hidden_size: None,
                selection_bias: CORRECTION_BIAS,
                layer_acts: Vec::new(),
            }),
            window: None,
            windowed: None,
            attn: MlaConfig {
                q_lora_rank: None,
                kv_lora_rank: self.kv_lora_rank,
                qk_nope_head_dim: self.qk_nope_head_dim,
                qk_rope_head_dim: self.qk_rope_head_dim,
                v_head_dim: self.v_head_dim,
                attention_bias: false,
                softmax_scale: mla_softmax_scale(self.q_head_dim(), self.rope_scaling.as_ref()),
                rope_theta: self.rope_theta,
                rope_scaling: self.rope_scaling.clone(),
                half_split_rope: false,
                qk_norm_eps: None,
                dsa: None,
                dsa_full_layers: Vec::new(),
                output_gate: None,
                sinks: None,
                rescaled_latents: false,
                rope_key_norm: false,
                attention_temperature: None,
                o_proj_name: O_PROJ,
                label: "Sarvam MLA",
            },
        }
    }
}
