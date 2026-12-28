//! Xing 4.0 (`Xing4_0ForCausalLM`): DeepSeek-V2/V3 MLA + MoE backbone with 4-stream manifold-constrained
//! hyper-connections (clamped `comb` logits, no `pre_eps`, un-transposed `comb @ residual`, mean head collapse)
//! and an optional DeepSeek-style NextN MTP layer.

use inference_nn::{
    decoder::MtpSpec,
    mhc::{StreamHead, StreamMixing, StreamSpec},
};
use inference_quant::QuantizedConfig;
use inference_tensor::Result;

use crate::deepseek::DeepSeekRopeParameters;
use crate::deepseek_family::{FamilyConfig, MlaConfig, MoeSpec, SharedExpert, mla_softmax_scale};
use crate::{
    layers::{Activation, DeepSeekV2RopeScaling, ScaledRopeType},
    moe::{GroupedRouterConfig, RouterMethod, RouterRenorm, RouterScoring},
    serde_default_fn,
};

serde_default_fn!(usize, default_moe_layer_freq, 1);
serde_default_fn!(usize, default_first_k_dense_replace, 0);
serde_default_fn!(Activation, default_hidden_act, Activation::Silu);
serde_default_fn!(bool, default_tie_word_embeddings, false);
serde_default_fn!(bool, default_attention_bias, false);
serde_default_fn!(usize, default_n_group, 1);
serde_default_fn!(usize, default_topk_group, 1);
serde_default_fn!(bool, default_norm_topk_prob, true);
serde_default_fn!(f64, default_routed_scaling_factor, 1.0);
serde_default_fn!(usize, default_hc_mult, 4);
serde_default_fn!(usize, default_hc_sinkhorn_iters, 20);
serde_default_fn!(f64, default_hc_eps, 1e-6);

const DEFAULT_ROPE_THETA: f32 = 10_000.0;
const COMB_LOGIT_CLAMP: f64 = 30.0;

#[derive(inference_json::FromJson, Clone, Copy, Debug, PartialEq, Eq)]
enum TopkMethod {
    #[serde(rename = "noaux_tc")]
    NoAuxTc,
    #[serde(rename = "greedy")]
    Greedy,
    #[serde(rename = "group_limited_greedy")]
    GroupLimitedGreedy,
}

#[derive(inference_json::FromJson, Clone, Copy, Debug, PartialEq, Eq)]
enum ScoringFunc {
    #[serde(rename = "softmax")]
    Softmax,
    #[serde(rename = "sigmoid")]
    Sigmoid,
}

#[derive(inference_json::FromJson, Clone, Debug)]
pub struct Xing4_0Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub n_shared_experts: Option<usize>,
    pub n_routed_experts: Option<usize>,
    #[serde(default = "default_routed_scaling_factor")]
    pub routed_scaling_factor: f64,
    topk_method: Option<TopkMethod>,
    pub num_experts_per_tok: Option<usize>,
    #[serde(
        default = "default_moe_layer_freq",
        deserialize_with = "crate::deepseek_family::nonzero_moe_layer_freq"
    )]
    pub moe_layer_freq: usize,
    #[serde(default = "default_first_k_dense_replace")]
    pub first_k_dense_replace: usize,
    #[serde(default = "default_norm_topk_prob")]
    pub norm_topk_prob: bool,
    scoring_func: Option<ScoringFunc>,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    pub original_max_position_embeddings: Option<usize>,
    pub rms_norm_eps: f64,
    #[serde(default = "default_tie_word_embeddings")]
    pub tie_word_embeddings: bool,
    pub rope_theta: Option<f32>,
    pub rope_scaling: Option<DeepSeekRopeParameters>,
    pub rope_parameters: Option<DeepSeekRopeParameters>,
    #[serde(default = "default_attention_bias")]
    pub attention_bias: bool,
    pub q_lora_rank: usize,
    pub qk_rope_head_dim: usize,
    pub kv_lora_rank: usize,
    pub v_head_dim: usize,
    pub qk_nope_head_dim: usize,
    #[serde(alias = "quantization")]
    pub quantization_config: Option<QuantizedConfig>,
    #[serde(default = "default_n_group")]
    pub n_group: usize,
    #[serde(default = "default_topk_group")]
    pub topk_group: usize,
    #[serde(default = "default_hc_mult")]
    pub hc_mult: usize,
    #[serde(default = "default_hc_sinkhorn_iters")]
    pub hc_sinkhorn_iters: usize,
    #[serde(default = "default_hc_eps")]
    pub hc_eps: f64,
    #[serde(default)]
    pub num_nextn_predict_layers: usize,
    #[serde(default, rename = "_inference_mtp")]
    pub mtp: bool,
}

impl Xing4_0Config {
    pub fn q_head_dim(&self) -> usize {
        self.qk_rope_head_dim + self.qk_nope_head_dim
    }

    pub fn mtp_layers(&self) -> usize {
        usize::from(self.mtp && self.num_nextn_predict_layers > 0)
    }

    pub fn effective_rope_theta(&self) -> f32 {
        self.rope_theta
            .or_else(|| self.rope_parameters.as_ref().and_then(|p| p.rope_theta))
            .or_else(|| self.rope_scaling.as_ref().and_then(|p| p.rope_theta))
            .unwrap_or(DEFAULT_ROPE_THETA)
    }

    pub fn effective_rope_scaling(&self) -> Option<DeepSeekV2RopeScaling> {
        let rp = self
            .rope_scaling
            .as_ref()
            .or(self.rope_parameters.as_ref())?;
        match rp.rope_type.as_deref() {
            // Xing 4.0 HF configs tag YaRN as `rope_type: "rope"`.
            Some("yarn" | "rope") => Some(DeepSeekV2RopeScaling::Yarn {
                original_max_position_embeddings: rp
                    .original_max_position_embeddings
                    .or(self.original_max_position_embeddings)
                    .unwrap_or(4096),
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

    fn effective_topk_method(&self) -> TopkMethod {
        self.topk_method.unwrap_or(TopkMethod::Greedy)
    }

    fn effective_scoring_func(&self) -> ScoringFunc {
        self.scoring_func.unwrap_or(ScoringFunc::Softmax)
    }

    pub fn uses_correction_bias(&self) -> bool {
        matches!(self.effective_topk_method(), TopkMethod::NoAuxTc)
    }

    fn router_config(&self) -> GroupedRouterConfig {
        GroupedRouterConfig {
            scoring: match self.effective_scoring_func() {
                ScoringFunc::Softmax => RouterScoring::Softmax,
                ScoringFunc::Sigmoid => RouterScoring::Sigmoid,
            },
            method: match self.effective_topk_method() {
                TopkMethod::Greedy => RouterMethod::Greedy,
                TopkMethod::GroupLimitedGreedy => RouterMethod::GroupLimitedGreedy,
                TopkMethod::NoAuxTc => RouterMethod::NoAuxTc,
            },
            n_group: self.n_group,
            topk_group: self.topk_group,
            routed_scaling_factor: self.routed_scaling_factor,
            renorm: RouterRenorm::TopkProb {
                norm_topk_prob: self.norm_topk_prob,
            },
        }
    }

    pub fn family(&self) -> Result<FamilyConfig<MlaConfig>> {
        if self.hc_mult == 0 {
            inference_tensor::bail!("Xing 4.0 requires hc_mult >= 1");
        }
        if self.mtp && self.num_nextn_predict_layers == 0 {
            inference_tensor::bail!(
                "`--mtp` asked for Xing 4.0's MTP layer, which this config has none of"
            );
        }
        let rope_scaling = self.effective_rope_scaling();
        Ok(FamilyConfig {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            mtp_layers: self.mtp_layers(),
            num_attention_heads: self.num_attention_heads,
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            tie_word_embeddings: self.tie_word_embeddings,
            embed_scale: None,
            logit_scale: None,
            streams: Some(StreamSpec {
                count: self.hc_mult,
                mixing: StreamMixing::Manifold {
                    sinkhorn_iters: self.hc_sinkhorn_iters,
                    pre_eps: false,
                    comb_clamp: Some(COMB_LOGIT_CLAMP),
                    comb_transposed: false,
                },
                eps: self.hc_eps,
                attn: ["attn_hc", ""],
                ffn: ["ffn_hc", ""],
                param: "hc",
                head: StreamHead::Mean,
            }),
            mtp_names: Some(MtpSpec::DEEPSEEK),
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
                router: self.router_config(),
                expert_proj_names: crate::moe::ExpertProjNames::DEFAULT,
                latent_hidden_size: None,
                selection_bias: crate::moe::CORRECTION_BIAS,
                layer_acts: Vec::new(),
            }),
            window: None,
            windowed: None,
            attn: MlaConfig {
                q_lora_rank: Some(self.q_lora_rank),
                kv_lora_rank: self.kv_lora_rank,
                qk_nope_head_dim: self.qk_nope_head_dim,
                qk_rope_head_dim: self.qk_rope_head_dim,
                v_head_dim: self.v_head_dim,
                attention_bias: self.attention_bias,
                softmax_scale: mla_softmax_scale(self.q_head_dim(), rope_scaling.as_ref()),
                rope_theta: self.effective_rope_theta(),
                rope_scaling,
                half_split_rope: false,
                qk_norm_eps: None,
                dsa: None,
                dsa_full_layers: Vec::new(),
                output_gate: None,
                sinks: None,
                rescaled_latents: false,
                rope_key_norm: false,
                attention_temperature: None,
                o_proj_name: crate::deepseek_family::O_PROJ,
                label: "Xing4.0",
            },
        })
    }
}
