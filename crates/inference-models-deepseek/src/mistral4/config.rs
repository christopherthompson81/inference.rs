//! Mistral 4 (`Mistral4ForCausalLM` / Mistral Small 4 text backbone): DeepSeek-V2 MLA MoE with YaRN and Llama 4
//! position-dependent query temperature scaling (`llama_4_scaling_beta`).

use inference_quant::QuantizedConfig;

use crate::decoder::AttentionTemperature;
use crate::deepseek_family::{FamilyConfig, MlaConfig, MoeSpec, SharedExpert, mla_softmax_scale};
use crate::layers::{Activation, DeepSeekV2RopeScaling, ScaledRopeType};
use crate::moe::{GroupedRouterConfig, RouterMethod, RouterRenorm, RouterScoring};
use crate::serde_default_fn;

serde_default_fn!(usize, default_first_k_dense_replace, 0);
serde_default_fn!(usize, default_moe_layer_freq, 1);
serde_default_fn!(Activation, default_hidden_act, Activation::Silu);
serde_default_fn!(bool, default_false, false);
serde_default_fn!(bool, default_true, true);
serde_default_fn!(usize, default_one, 1);
serde_default_fn!(f64, default_routed_scaling, 1.0);
serde_default_fn!(f32, default_rope_theta, 1_000_000.0);

#[derive(inference_json::FromJson, Clone, Debug)]
pub struct RopeParameters {
    pub rope_theta: Option<f32>,
    #[serde(alias = "type")]
    pub rope_type: Option<String>,
    pub factor: Option<f32>,
    pub beta_fast: Option<f32>,
    pub beta_slow: Option<f32>,
    pub mscale: Option<f32>,
    pub mscale_all_dim: Option<f32>,
    pub original_max_position_embeddings: Option<usize>,
    pub llama_4_scaling_beta: Option<f32>,
}

#[derive(inference_json::FromJson, Clone, Debug)]
pub struct Mistral4Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub n_shared_experts: Option<usize>,
    #[serde(default)]
    pub n_routed_experts: Option<usize>,
    #[serde(default = "default_routed_scaling")]
    pub routed_scaling_factor: f64,
    #[serde(default)]
    pub num_experts_per_tok: Option<usize>,
    #[serde(
        default = "default_moe_layer_freq",
        deserialize_with = "crate::deepseek_family::nonzero_moe_layer_freq"
    )]
    pub moe_layer_freq: usize,
    #[serde(default = "default_first_k_dense_replace")]
    pub first_k_dense_replace: usize,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    #[serde(default = "default_false")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub rope_theta: Option<f32>,
    #[serde(default)]
    pub rope_parameters: Option<RopeParameters>,
    /// Whether the values a rotation turns sit side by side.
    #[serde(default = "default_true")]
    pub rope_interleave: bool,
    #[serde(default = "default_false")]
    pub attention_bias: bool,
    pub q_lora_rank: Option<usize>,
    pub qk_rope_head_dim: usize,
    pub kv_lora_rank: usize,
    pub v_head_dim: usize,
    pub qk_nope_head_dim: usize,
    #[serde(default = "default_one")]
    pub n_group: usize,
    #[serde(default = "default_one")]
    pub topk_group: usize,
    #[serde(alias = "quantization")]
    pub quantization_config: Option<QuantizedConfig>,
}

impl Mistral4Config {
    pub fn effective_rope_theta(&self) -> f32 {
        self.rope_theta
            .or_else(|| self.rope_parameters.as_ref().and_then(|p| p.rope_theta))
            .unwrap_or_else(default_rope_theta)
    }

    pub fn effective_rope_scaling(&self) -> Option<DeepSeekV2RopeScaling> {
        let rp = self.rope_parameters.as_ref()?;
        match rp.rope_type.as_deref() {
            Some("yarn") => Some(DeepSeekV2RopeScaling::Yarn {
                original_max_position_embeddings: rp
                    .original_max_position_embeddings
                    .unwrap_or(self.max_position_embeddings),
                beta_fast: rp.beta_fast.unwrap_or(32.0),
                beta_slow: rp.beta_slow.unwrap_or(1.0),
                mscale: rp.mscale.unwrap_or(1.0),
                mscale_all_dim: rp.mscale_all_dim.unwrap_or(1.0),
                factor: rp.factor.unwrap_or(1.0),
                scaling_type: ScaledRopeType::Yarn,
            }),
            Some("linear") => Some(DeepSeekV2RopeScaling::LinearOrDynamic {
                scaling_type: ScaledRopeType::Linear,
                factor: f64::from(rp.factor.unwrap_or(1.0)),
            }),
            Some("dynamic") => Some(DeepSeekV2RopeScaling::LinearOrDynamic {
                scaling_type: ScaledRopeType::Dynamic,
                factor: f64::from(rp.factor.unwrap_or(1.0)),
            }),
            _ => None,
        }
    }

    pub fn attention_temperature(&self) -> Option<AttentionTemperature> {
        let rope = self.rope_parameters.as_ref()?;
        let scale = rope.llama_4_scaling_beta?;
        let floor_scale = rope
            .original_max_position_embeddings
            .unwrap_or(self.max_position_embeddings)
            .max(1);
        Some(AttentionTemperature { scale, floor_scale })
    }

    pub fn q_head_dim(&self) -> usize {
        self.qk_rope_head_dim + self.qk_nope_head_dim
    }

    pub fn family(&self) -> FamilyConfig<MlaConfig> {
        let rope_scaling = self.effective_rope_scaling();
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
            moe: self.n_routed_experts.map(|n_routed_experts| MoeSpec {
                n_routed_experts,
                num_experts_per_tok: self.num_experts_per_tok,
                moe_intermediate_size: self.moe_intermediate_size,
                first_k_dense_replace: self.first_k_dense_replace,
                moe_layer_freq: Some(self.moe_layer_freq),
                shared_expert: self
                    .n_shared_experts
                    .filter(|&n| n > 0)
                    .map(|n| SharedExpert::Sharded(self.moe_intermediate_size * n)),
                router: GroupedRouterConfig {
                    scoring: RouterScoring::Softmax,
                    method: RouterMethod::Greedy,
                    n_group: self.n_group,
                    topk_group: self.topk_group,
                    routed_scaling_factor: self.routed_scaling_factor,
                    renorm: RouterRenorm::TopkProb {
                        norm_topk_prob: self.norm_topk_prob,
                    },
                },
                expert_proj_names: crate::moe::ExpertProjNames::DEFAULT,
                latent_hidden_size: None,
                selection_bias: crate::moe::CORRECTION_BIAS,
                layer_acts: Vec::new(),
            }),
            window: None,
            windowed: None,
            attn: MlaConfig {
                q_lora_rank: self.q_lora_rank,
                kv_lora_rank: self.kv_lora_rank,
                qk_nope_head_dim: self.qk_nope_head_dim,
                qk_rope_head_dim: self.qk_rope_head_dim,
                v_head_dim: self.v_head_dim,
                attention_bias: self.attention_bias,
                softmax_scale: mla_softmax_scale(self.q_head_dim(), rope_scaling.as_ref()),
                rope_theta: self.effective_rope_theta(),
                rope_scaling,
                half_split_rope: !self.rope_interleave,
                qk_norm_eps: None,
                dsa: None,
                dsa_full_layers: Vec::new(),
                output_gate: None,
                sinks: None,
                rescaled_latents: false,
                rope_key_norm: false,
                attention_temperature: self.attention_temperature(),
                o_proj_name: crate::deepseek_family::O_PROJ,
                label: "Mistral 4",
            },
        }
    }
}
