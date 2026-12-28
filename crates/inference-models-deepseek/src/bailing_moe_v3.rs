//! Ling 3.0 (`BailingMoeV3ForCausalLM`): Kimi Delta Attention with a gated, rotated MLA layer closing each group of
//! layers, over a grouped sigmoid MoE whose experts may clamp their gate and up features.

use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::decoder::{LayerActs, MtpSpec, OutputGate};
use crate::deepseek_family::{
    FamilyConfig, MlaConfig, MoeSpec, SharedExpert, VALUE_GATE, mla_softmax_scale,
};
use crate::gdn::KdaConfig;
use crate::kda_mla::{KdaMlaNames, KdaMlaSpec};
use crate::layers::{Activation, DeepSeekV2RopeScaling};
use crate::moe::{ExpertProjNames, GroupedRouterConfig, RouterMethod, RouterRenorm, RouterScoring};
use crate::serde_default_fn;

const SIGMOID: &str = "sigmoid";
const HEAD_WISE: &str = "head_wise";
const MTP: MtpSpec = MtpSpec {
    final_norm: Some("final_layernorm"),
    ..MtpSpec::DEEPSEEK
};
// the published code gives the latents' norms no epsilon of the config's
const LATENT_NORM_EPS: f64 = 1e-6;

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(usize, default_one, 1);
serde_default_fn!(usize, default_conv_kernel, 4);
serde_default_fn!(bool, default_true, true);
serde_default_fn!(String, default_score_function, SIGMOID.to_string());
serde_default_fn!(String, default_gate, HEAD_WISE.to_string());
serde_default_fn!(Activation, default_hidden_act, Activation::Silu);

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct BailingMoeV3Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    pub rope_theta: f32,
    pub rope_scaling: Option<DeepSeekV2RopeScaling>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// The layers in a group, the last of which attends in full, as do the layers after the last whole group.
    pub layer_group_size: usize,
    /// A KDA head's width.
    pub head_dim: usize,
    #[serde(default = "default_conv_kernel")]
    pub short_conv_kernel_size: usize,
    #[serde(default = "default_true")]
    pub kda_safe_gate: bool,
    pub kda_lower_bound: f32,
    pub q_lora_rank: Option<usize>,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    #[serde(default = "default_gate")]
    pub gated_attention_proj_granularity_type: String,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub moe_shared_expert_intermediate_size: Option<usize>,
    #[serde(default)]
    pub num_shared_experts: usize,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_score_function")]
    pub score_function: String,
    pub routed_scaling_factor: f64,
    #[serde(default = "default_one")]
    pub n_group: usize,
    #[serde(default = "default_one")]
    pub topk_group: usize,
    pub expert_swiglu_limit_list: Option<Vec<Option<f64>>>,
    pub share_expert_swiglu_limit_list: Option<Vec<Option<f64>>>,
    /// The frequencies Ling 3.0 VL rotates by a token's frame, row and column.
    pub mrope_section: Option<Vec<usize>>,
    /// Ling 3.2's configs leave it out though the checkpoint has the layer.
    pub num_nextn_predict_layers: Option<usize>,
    #[serde(default, rename = "_inference_mtp")]
    pub mtp: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl BailingMoeV3Config {
    fn is_full_attention(&self, layer: usize) -> bool {
        let group = self.layer_group_size;
        (layer + 1).is_multiple_of(group) || layer >= self.num_hidden_layers / group * group
    }

    fn mtp_layers(&self) -> usize {
        usize::from(self.mtp && self.num_nextn_predict_layers != Some(0))
    }

    fn layer_acts(&self) -> Vec<LayerActs> {
        let act = |limits: &Option<Vec<Option<f64>>>, layer: usize| {
            let limit = limits.as_ref().and_then(|limits| *limits.get(layer)?);
            // 0 stands for no limit
            let limit = limit.filter(|limit| *limit > 0.0);
            limit.map_or(self.hidden_act, Activation::clamp_of_silu)
        };
        (0..self.num_hidden_layers + self.mtp_layers())
            .map(|layer| LayerActs {
                experts: act(&self.expert_swiglu_limit_list, layer),
                mlp: act(&self.share_expert_swiglu_limit_list, layer),
            })
            .collect()
    }

    fn moe(&self) -> MoeSpec {
        let shared = self
            .moe_shared_expert_intermediate_size
            .unwrap_or(self.moe_intermediate_size);
        MoeSpec {
            n_routed_experts: self.num_experts,
            num_experts_per_tok: Some(self.num_experts_per_tok),
            moe_intermediate_size: self.moe_intermediate_size,
            first_k_dense_replace: self.first_k_dense_replace,
            moe_layer_freq: None,
            shared_expert: (self.num_shared_experts > 0)
                .then_some(SharedExpert::Sharded(shared * self.num_shared_experts)),
            router: GroupedRouterConfig {
                scoring: RouterScoring::Sigmoid,
                method: RouterMethod::NoAuxTc,
                n_group: self.n_group,
                topk_group: self.topk_group,
                routed_scaling_factor: self.routed_scaling_factor,
                renorm: RouterRenorm::TopkProb {
                    norm_topk_prob: self.norm_topk_prob && self.num_experts_per_tok > 1,
                },
            },
            expert_proj_names: ExpertProjNames::DEFAULT,
            latent_hidden_size: None,
            selection_bias: "expert_bias",
            layer_acts: self.layer_acts(),
        }
    }

    fn mla(&self) -> MlaConfig {
        MlaConfig {
            q_lora_rank: self.q_lora_rank,
            kv_lora_rank: self.kv_lora_rank,
            qk_nope_head_dim: self.qk_nope_head_dim,
            qk_rope_head_dim: self.qk_rope_head_dim,
            v_head_dim: self.v_head_dim,
            attention_bias: false,
            softmax_scale: mla_softmax_scale(
                self.qk_nope_head_dim + self.qk_rope_head_dim,
                self.rope_scaling.as_ref(),
            ),
            rope_theta: self.rope_theta,
            rope_scaling: self.rope_scaling.clone(),
            half_split_rope: false,
            qk_norm_eps: Some(LATENT_NORM_EPS),
            dsa: None,
            dsa_full_layers: Vec::new(),
            output_gate: Some(OutputGate {
                per_head: true,
                ..VALUE_GATE
            }),
            sinks: None,
            rescaled_latents: false,
            rope_key_norm: false,
            attention_temperature: None,
            o_proj_name: "dense",
            label: "Ling 3.0",
        }
    }

    pub fn spec(&self) -> Result<KdaMlaSpec> {
        if self.score_function != SIGMOID {
            inference_tensor::bail!("unsupported Ling score_function `{}`", self.score_function);
        }
        if self.gated_attention_proj_granularity_type != HEAD_WISE {
            inference_tensor::bail!(
                "unsupported Ling attention gate `{}`",
                self.gated_attention_proj_granularity_type
            );
        }
        if !self.kda_safe_gate || self.layer_group_size == 0 {
            inference_tensor::bail!("Ling 3.0 needs `kda_safe_gate` and a `layer_group_size`");
        }
        Ok(KdaMlaSpec {
            family: FamilyConfig {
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
                mtp_names: Some(MTP),
                hidden_act: self.hidden_act,
                quantization_config: self.quantization_config.clone(),
                moe: Some(self.moe()),
                window: None,
                windowed: None,
                attn: self.mla(),
            },
            kda: KdaConfig {
                hidden_size: self.hidden_size,
                heads: self.num_attention_heads,
                head_dim: self.head_dim,
                conv_kernel: self.short_conv_kernel_size,
                norm_eps: self.rms_norm_eps,
                full_rank_forget: true,
                full_rank_gate: true,
                decay_rank: None,
                gate_lower_bound: Some(self.kda_lower_bound),
                rda_write_gate: false,
                quantization_config: self.quantization_config.clone(),
            },
            full_layers: (0..self.num_hidden_layers)
                .map(|layer| self.is_full_attention(layer))
                .collect(),
            rotary: true,
            raon_mhc: None,
            names: KdaMlaNames {
                embed_tokens: "word_embeddings",
                attention: "attention",
                moe: "mlp",
            },
        })
    }
}
