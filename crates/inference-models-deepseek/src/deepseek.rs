use inference_quant::QuantizedConfig;

use crate::deepseek_family::{FamilyConfig, MlaConfig, MoeSpec, SharedExpert, mla_softmax_scale};
use crate::{
    dsa::DsaConfig,
    layers::{Activation, DeepSeekV2RopeScaling, ScaledRopeType},
    moe::{GroupedRouterConfig, RouterMethod, RouterRenorm, RouterScoring},
    serde_default_fn,
};

serde_default_fn!(usize, moe_layer_freq, 1);
serde_default_fn!(usize, first_k_dense_replace, 0);
serde_default_fn!(Activation, hidden_act, Activation::Silu);
serde_default_fn!(bool, tie_word_embeddings, false);
serde_default_fn!(bool, attention_bias, false);
serde_default_fn!(usize, n_group, 1);
serde_default_fn!(usize, topk_group, 1);

const DEFAULT_ROPE_THETA: f32 = 10_000.0;
const DEFAULT_V32_INDEX_N_HEADS: usize = 64;
const DEFAULT_V32_INDEX_HEAD_DIM: usize = 128;
const DEFAULT_V32_INDEX_TOPK: usize = 2048;

#[derive(inference_json::FromJson, Clone, Debug)]
pub struct DeepSeekRopeParameters {
    pub rope_theta: Option<f32>,
    #[serde(alias = "type")]
    pub rope_type: Option<String>,
    pub factor: Option<f32>,
    pub beta_fast: Option<f32>,
    pub beta_slow: Option<f32>,
    pub mscale: Option<f32>,
    pub mscale_all_dim: Option<f32>,
    pub original_max_position_embeddings: Option<usize>,
}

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

// V2, V3 and V3.2 share a config; they differ in router defaults and V3.2's DSA indexer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeepSeekVersion {
    V2,
    V3,
    V32,
}

#[derive(inference_json::FromJson, Clone, Debug)]
pub struct DeepSeekConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub n_shared_experts: Option<usize>,
    pub n_routed_experts: Option<usize>,
    pub routed_scaling_factor: Option<f64>,
    topk_method: Option<TopkMethod>,
    pub num_experts_per_tok: Option<usize>,
    #[serde(
        default = "moe_layer_freq",
        deserialize_with = "crate::deepseek_family::nonzero_moe_layer_freq"
    )]
    pub moe_layer_freq: usize,
    #[serde(default = "first_k_dense_replace")]
    pub first_k_dense_replace: usize,
    norm_topk_prob: Option<bool>,
    scoring_func: Option<ScoringFunc>,
    #[serde(default = "hidden_act")]
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    #[serde(default = "tie_word_embeddings")]
    pub tie_word_embeddings: bool,
    pub rope_theta: Option<f32>,
    pub rope_scaling: Option<DeepSeekV2RopeScaling>,
    pub rope_parameters: Option<DeepSeekRopeParameters>,
    #[serde(default = "attention_bias")]
    pub attention_bias: bool,
    pub q_lora_rank: Option<usize>,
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
    pub index_n_heads: Option<usize>,
    pub index_head_dim: Option<usize>,
    pub index_topk: Option<usize>,
}

impl DeepSeekConfig {
    fn effective_topk_method(&self, version: DeepSeekVersion) -> TopkMethod {
        self.topk_method.unwrap_or(match version {
            DeepSeekVersion::V32 => TopkMethod::NoAuxTc,
            DeepSeekVersion::V2 | DeepSeekVersion::V3 => TopkMethod::Greedy,
        })
    }

    fn effective_scoring_func(&self, version: DeepSeekVersion) -> ScoringFunc {
        self.scoring_func.unwrap_or(match version {
            DeepSeekVersion::V32 => ScoringFunc::Sigmoid,
            DeepSeekVersion::V2 | DeepSeekVersion::V3 => ScoringFunc::Softmax,
        })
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

    pub fn effective_dsa(&self, version: DeepSeekVersion) -> Option<DsaConfig> {
        if version != DeepSeekVersion::V32 && self.index_n_heads.is_none() {
            return None;
        }
        Some(DsaConfig {
            index_n_heads: self.index_n_heads.unwrap_or(DEFAULT_V32_INDEX_N_HEADS),
            index_head_dim: self.index_head_dim.unwrap_or(DEFAULT_V32_INDEX_HEAD_DIM),
            index_topk: self.index_topk.unwrap_or(DEFAULT_V32_INDEX_TOPK),
            qk_rope_head_dim: self.qk_rope_head_dim,
            interleaved_rope: false,
            index_kpool: 0,
            index_kpool_always_select_tail: false,
            ..DsaConfig::DEEPSEEK
        })
    }

    pub(crate) fn router_config(&self, version: DeepSeekVersion) -> GroupedRouterConfig {
        let norm_topk_prob = self.norm_topk_prob.unwrap_or(matches!(
            version,
            DeepSeekVersion::V3 | DeepSeekVersion::V32
        ));
        let routed_scaling_factor = self.routed_scaling_factor.unwrap_or(match version {
            DeepSeekVersion::V32 => 2.5,
            DeepSeekVersion::V2 | DeepSeekVersion::V3 => 1.0,
        });
        GroupedRouterConfig {
            scoring: match self.effective_scoring_func(version) {
                ScoringFunc::Softmax => RouterScoring::Softmax,
                ScoringFunc::Sigmoid => RouterScoring::Sigmoid,
            },
            method: match self.effective_topk_method(version) {
                TopkMethod::Greedy => RouterMethod::Greedy,
                TopkMethod::GroupLimitedGreedy => RouterMethod::GroupLimitedGreedy,
                TopkMethod::NoAuxTc => RouterMethod::NoAuxTc,
            },
            n_group: self.n_group,
            topk_group: self.topk_group,
            routed_scaling_factor,
            renorm: match version {
                DeepSeekVersion::V2 => RouterRenorm::TopkProbSkipsScale { norm_topk_prob },
                DeepSeekVersion::V3 | DeepSeekVersion::V32 => {
                    RouterRenorm::TopkProb { norm_topk_prob }
                }
            },
        }
    }

    pub fn q_head_dim(&self) -> usize {
        self.qk_rope_head_dim + self.qk_nope_head_dim
    }

    pub fn uses_correction_bias(&self, version: DeepSeekVersion) -> bool {
        matches!(self.effective_topk_method(version), TopkMethod::NoAuxTc)
    }

    pub fn family(&self, version: DeepSeekVersion) -> FamilyConfig<MlaConfig> {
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
                router: self.router_config(version),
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
                half_split_rope: false,
                qk_norm_eps: None,
                dsa: self.effective_dsa(version),
                dsa_full_layers: Vec::new(),
                output_gate: None,
                sinks: None,
                rescaled_latents: false,
                rope_key_norm: false,
                attention_temperature: None,
                o_proj_name: crate::deepseek_family::O_PROJ,
                label: "DeepSeek",
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use inference_tensor::{DType, Device, Result, Tensor};

    use crate::deepseek_family::add_moe_gate_residual_tensors;
    use crate::utils::unvarbuilder::UnVarBuilder;

    fn residual_names(correction_bias: Option<Tensor>) -> Result<Vec<String>> {
        let weight = Tensor::zeros((2, 4), DType::F32, &Device::Cpu)?;
        let uvb = UnVarBuilder::new().pp("model.layers.0.mlp.gate");
        add_moe_gate_residual_tensors(
            &uvb,
            &weight,
            correction_bias
                .as_ref()
                .map(|bias| (crate::moe::CORRECTION_BIAS, bias)),
        );
        let mut names = uvb
            .to_safetensors()
            .into_iter()
            .map(|(name, _)| name)
            .collect::<Vec<_>>();
        names.sort();
        Ok(names)
    }

    #[test]
    fn moe_gate_residual_includes_optional_correction_bias() -> Result<()> {
        assert_eq!(
            residual_names(Some(Tensor::zeros(2, DType::F32, &Device::Cpu)?))?,
            [
                "model.layers.0.mlp.gate.e_score_correction_bias",
                "model.layers.0.mlp.gate.weight",
            ]
        );
        assert_eq!(residual_names(None)?, ["model.layers.0.mlp.gate.weight"]);
        Ok(())
    }
}

#[cfg(test)]
#[path = "deepseek_family_tests/deepseek2.rs"]
mod v2_tests;

#[cfg(test)]
#[path = "deepseek_family_tests/deepseek3.rs"]
mod v3_tests;
