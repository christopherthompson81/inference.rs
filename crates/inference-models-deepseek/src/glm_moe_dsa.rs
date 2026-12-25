//! GLM-5 / 5.1 / 5.2 / 5.3 (`GlmMoeDsaForCausalLM`): MLA + DeepSeek Sparse Attention with
//! interleaved indexer RoPE and per-layer `"full"` / `"shared"` indexer reuse.

use inference_quant::QuantizedConfig;

use crate::deepseek::DeepSeekRopeParameters;
use crate::deepseek_family::{
    FamilyConfig, FamilyModel, MlaAttention, MlaConfig, MoeSpec, SharedExpert, mla_softmax_scale,
};
use crate::{
    dsa::DsaConfig,
    layers::{Activation, DeepSeekV2RopeScaling, ScaledRopeType},
    moe::{GroupedRouterConfig, RouterMethod, RouterRenorm, RouterScoring},
    serde_default_fn,
};

serde_default_fn!(usize, moe_layer_freq, 1);
serde_default_fn!(usize, first_k_dense_replace, 3);
serde_default_fn!(Activation, hidden_act, Activation::Silu);
serde_default_fn!(bool, tie_word_embeddings, false);
serde_default_fn!(bool, attention_bias, false);
serde_default_fn!(usize, n_group, 1);
serde_default_fn!(usize, topk_group, 1);
serde_default_fn!(f64, routed_scaling_factor, 2.5);
serde_default_fn!(bool, norm_topk_prob, true);
serde_default_fn!(f64, rms_norm_eps, 1e-5);
serde_default_fn!(usize, index_n_heads, 32);
serde_default_fn!(usize, index_head_dim, 128);
serde_default_fn!(usize, index_topk, 2048);

const DEFAULT_ROPE_THETA: f32 = 1_000_000.0;
const MLA_QK_NORM_EPS: f64 = 1e-6;
// the FP8 releases exclude the unquantized `indexer.weights_proj` under a name that no tensor has
const INDEXER_WEIGHTS_EXCLUDED_AS: &str = ".self_attn.indexers_proj";
const INDEXER_WEIGHTS: &str = ".self_attn.indexer.weights_proj";

#[derive(inference_json::FromJson, Clone, Debug)]
pub struct GlmMoeDsaConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub n_shared_experts: Option<usize>,
    pub n_routed_experts: Option<usize>,
    #[serde(default = "routed_scaling_factor")]
    pub routed_scaling_factor: f64,
    pub num_experts_per_tok: Option<usize>,
    #[serde(
        default = "moe_layer_freq",
        deserialize_with = "crate::deepseek_family::nonzero_moe_layer_freq"
    )]
    pub moe_layer_freq: usize,
    #[serde(default = "first_k_dense_replace")]
    pub first_k_dense_replace: usize,
    #[serde(default = "norm_topk_prob")]
    pub norm_topk_prob: bool,
    #[serde(default = "hidden_act")]
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    #[serde(default = "rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "tie_word_embeddings")]
    pub tie_word_embeddings: bool,
    pub rope_theta: Option<f32>,
    pub rope_scaling: Option<DeepSeekV2RopeScaling>,
    pub rope_parameters: Option<DeepSeekRopeParameters>,
    #[serde(default = "attention_bias")]
    pub attention_bias: bool,
    pub q_lora_rank: usize,
    pub qk_rope_head_dim: usize,
    pub kv_lora_rank: usize,
    pub v_head_dim: usize,
    pub qk_nope_head_dim: usize,
    #[serde(alias = "quantization")]
    pub quantization_config: Option<QuantizedConfig>,
    #[serde(default = "n_group")]
    pub n_group: usize,
    #[serde(default = "topk_group")]
    pub topk_group: usize,
    #[serde(default = "index_n_heads")]
    pub index_n_heads: usize,
    #[serde(default = "index_head_dim")]
    pub index_head_dim: usize,
    #[serde(default = "index_topk")]
    pub index_topk: usize,
    pub indexer_types: Option<Vec<String>>,
    pub index_topk_pattern: Option<String>,
    pub index_topk_freq: Option<usize>,
    pub index_skip_topk_offset: Option<usize>,
    #[serde(default)]
    pub num_nextn_predict_layers: usize,
    #[serde(default, rename = "_inference_mtp")]
    pub mtp: bool,
}

impl GlmMoeDsaConfig {
    pub fn mtp_layers(&self) -> usize {
        usize::from(self.mtp && self.num_nextn_predict_layers > 0)
    }

    pub fn q_head_dim(&self) -> usize {
        self.qk_rope_head_dim + self.qk_nope_head_dim
    }

    pub fn effective_rope_theta(&self) -> f32 {
        self.rope_theta
            .or_else(|| self.rope_parameters.as_ref().and_then(|p| p.rope_theta))
            .unwrap_or(DEFAULT_ROPE_THETA)
    }

    pub fn effective_rope_scaling(&self) -> Option<DeepSeekV2RopeScaling> {
        if let Some(scaling) = &self.rope_scaling {
            return Some(scaling.clone());
        }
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

    pub fn dsa_config(&self) -> DsaConfig {
        DsaConfig {
            index_n_heads: self.index_n_heads,
            index_head_dim: self.index_head_dim,
            index_topk: self.index_topk,
            qk_rope_head_dim: self.qk_rope_head_dim,
            interleaved_rope: true,
            index_kpool: 0,
            index_kpool_always_select_tail: false,
            ..DsaConfig::DEEPSEEK
        }
    }

    /// The layers that select keys through an indexer of their own; the MTP layer, which no schedule lists, does.
    pub fn dsa_full_layers(&self) -> Vec<bool> {
        let mut full = self.stack_full_layers();
        full.resize(self.num_hidden_layers, true);
        full.extend(std::iter::repeat_n(true, self.mtp_layers()));
        full
    }

    /// Resolves per-layer `"full"` (`true`) vs `"shared"` (`false`) indexer schedule.
    fn stack_full_layers(&self) -> Vec<bool> {
        if let Some(types) = &self.indexer_types {
            return types
                .iter()
                .take(self.num_hidden_layers)
                .map(|t| t == "full")
                .collect();
        }
        if let Some(pattern) = &self.index_topk_pattern {
            return pattern
                .chars()
                .take(self.num_hidden_layers)
                .map(|c| c == 'F')
                .collect();
        }
        let freq = self.index_topk_freq.unwrap_or(1).max(1);
        let offset = self.index_skip_topk_offset.unwrap_or(2);
        (0..self.num_hidden_layers)
            .map(|i| (i + 1).saturating_sub(offset).is_multiple_of(freq))
            .collect()
    }

    pub fn router_config(&self) -> GroupedRouterConfig {
        GroupedRouterConfig {
            scoring: RouterScoring::Sigmoid,
            method: RouterMethod::NoAuxTc,
            n_group: self.n_group,
            topk_group: self.topk_group,
            routed_scaling_factor: self.routed_scaling_factor,
            renorm: RouterRenorm::TopkProb {
                norm_topk_prob: self.norm_topk_prob,
            },
        }
    }

    /// The checkpoint's quantization with its exclusions under the modules' own names.
    fn effective_quantization_config(&self) -> Option<QuantizedConfig> {
        let mut config = self.quantization_config.clone();
        if let Some(QuantizedConfig::Fp8 {
            modules_to_not_convert,
            ..
        }) = &mut config
        {
            for module in modules_to_not_convert {
                if let Some(layer) = module.strip_suffix(INDEXER_WEIGHTS_EXCLUDED_AS) {
                    *module = format!("{layer}{INDEXER_WEIGHTS}");
                }
            }
        }
        config
    }

    pub fn family(&self) -> FamilyConfig<MlaConfig> {
        let rope_scaling = self.effective_rope_scaling();
        FamilyConfig {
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
            streams: None,
            mtp_names: None,
            hidden_act: self.hidden_act,
            quantization_config: self.effective_quantization_config(),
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
                qk_norm_eps: Some(MLA_QK_NORM_EPS),
                dsa: Some(self.dsa_config()),
                dsa_full_layers: self.dsa_full_layers(),
                output_gate: None,
                sinks: None,
                rescaled_latents: false,
                rope_key_norm: false,
                attention_temperature: None,
                o_proj_name: crate::deepseek_family::O_PROJ,
                label: "GLM-MoE-DSA",
            },
        }
    }
}

pub type GlmMoeDsa = FamilyModel<MlaAttention>;
