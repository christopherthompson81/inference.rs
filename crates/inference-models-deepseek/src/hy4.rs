//! Tencent Hy4 (`HYV4ForCausalLM`): DeepSeek's MLA with an output gate, attention sinks and a DSA indexer some layers share,
//! over residual streams with independent hyper-connections, and one MTP layer.

use inference_nn::{
    dsa::DsaConfig,
    mhc::{StreamHead, StreamMixing, StreamSpec},
};
use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{LayerActs, MtpPlace, MtpSpec, OutputGate},
    deepseek_family::{
        FamilyConfig, MlaConfig, MoeSpec, O_PROJ, SharedExpert, VALUE_GATE, mla_softmax_scale,
    },
    layers::Activation,
    moe::{GroupedRouterConfig, RouterMethod, RouterRenorm, RouterScoring},
    serde_default_fn,
};

const LABEL: &str = "Hy4";
const FULL_INDEXER: &str = "full";
const DENSE_MLP: &str = "dense";
const ELEMENTWISE_GATE: &str = "elementwise";
const DEFAULT_ROPE: &str = "default";

const MTP: MtpSpec = MtpSpec {
    place: MtpPlace::Numbered("mtp_layers"),
    final_norm: Some("final_layernorm"),
    mask_first_position: true,
    ..MtpSpec::DEEPSEEK
};

serde_default_fn!(usize, one, 1);
serde_default_fn!(usize, default_hc_mult, 4);
serde_default_fn!(f64, default_hc_eps, 1e-6);
serde_default_fn!(f64, default_hc_magnitude, 2.0);
serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(String, default_gating, ELEMENTWISE_GATE.to_string());
serde_default_fn!(Activation, default_act, Activation::Silu);
serde_default_fn!(bool, yes, true);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
struct RopeParameters {
    rope_theta: f32,
    rope_type: Option<String>,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_act")]
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    rope_parameters: RopeParameters,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub attention_bias: bool,

    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    #[serde(default = "yes")]
    pub gated_mla: bool,
    #[serde(default = "default_gating")]
    pub gating_type: String,
    #[serde(default = "yes")]
    pub learnable_sink: bool,

    #[serde(default = "yes")]
    pub use_dsa: bool,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    /// `full` for a layer that selects its keys, `shared` for one that reads the selection before it.
    pub indexer_types: Option<Vec<String>>,

    #[serde(default = "yes")]
    pub enable_ihc: bool,
    #[serde(default = "default_hc_mult")]
    pub hc_mult: usize,
    #[serde(default = "default_hc_eps")]
    pub hc_eps: f64,
    #[serde(default = "default_hc_magnitude")]
    pub hc_magnitude: f64,

    #[serde(alias = "num_local_experts")]
    pub n_routed_experts: usize,
    #[serde(default = "one")]
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub routed_scaling_factor: f64,
    #[serde(default = "yes")]
    pub norm_topk_prob: bool,
    #[serde(default = "one")]
    pub n_group: usize,
    #[serde(default = "one")]
    pub topk_group: usize,
    pub mlp_layer_types: Option<Vec<String>>,
    /// The routed experts' bound on both halves of their GLU; 0 for none.
    #[serde(default)]
    pub swiglu_limit: f64,

    #[serde(default)]
    pub num_nextn_predict_layers: usize,
    #[serde(default, rename = "_inference_mtp")]
    pub mtp: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl Config {
    pub fn mtp_layers(&self) -> usize {
        usize::from(self.mtp && self.num_nextn_predict_layers > 0)
    }

    pub fn q_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    /// The layers before the first routed one.
    pub fn dense_layers(&self) -> usize {
        match &self.mlp_layer_types {
            Some(types) => types.iter().take_while(|kind| *kind == DENSE_MLP).count(),
            None => 1,
        }
    }

    pub fn dsa(&self) -> DsaConfig {
        DsaConfig {
            index_n_heads: self.index_n_heads,
            index_head_dim: self.index_head_dim,
            index_topk: self.index_topk,
            qk_rope_head_dim: self.qk_rope_head_dim,
            interleaved_rope: true,
            norm_eps: self.rms_norm_eps,
            rope_last: true,
            ..DsaConfig::DEEPSEEK
        }
    }

    /// Whether each layer selects its own keys, the draft layer's `true` after the stack's.
    pub fn full_indexers(&self) -> Vec<bool> {
        let kind = |layer: usize| self.indexer_types.as_ref()?.get(layer);
        (0..self.num_hidden_layers)
            .map(|layer| kind(layer).is_none_or(|kind| kind == FULL_INDEXER))
            .chain(std::iter::repeat_n(true, self.mtp_layers()))
            .collect()
    }

    fn check(&self) -> Result<()> {
        let sparse_after_dense = self.mlp_layer_types.as_ref().is_none_or(|types| {
            let routed = &types[self.dense_layers()..];
            routed.iter().all(|kind| kind != DENSE_MLP)
        });
        if !sparse_after_dense {
            inference_tensor::bail!("{LABEL}'s dense layers come before its routed ones");
        }
        if !self.use_dsa || !self.enable_ihc || self.gating_type != ELEMENTWISE_GATE {
            inference_tensor::bail!(
                "{LABEL} runs with its DSA indexer, hyper-connections and an elementwise output gate only"
            );
        }
        match self.rope_parameters.rope_type.as_deref() {
            None | Some(DEFAULT_ROPE) => Ok(()),
            Some(kind) => inference_tensor::bail!("{LABEL} has no `{kind}` RoPE"),
        }
    }

    fn layer_acts(&self) -> Vec<LayerActs> {
        if self.swiglu_limit <= 0.0 {
            return Vec::new();
        }
        let acts = LayerActs {
            experts: Activation::silu_of_clamped(self.swiglu_limit),
            mlp: self.hidden_act,
        };
        vec![acts; self.num_hidden_layers + self.mtp_layers()]
    }

    pub fn family(&self) -> Result<FamilyConfig<MlaConfig>> {
        self.check()?;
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
                mixing: StreamMixing::Independent {
                    magnitude: self.hc_magnitude,
                },
                eps: self.hc_eps,
                attn: ["hc_attn_layer", "hc_pre"],
                ffn: ["hc_mlp_layer", "hc_pre"],
                param: "hc",
                head: StreamHead::Learned {
                    module: "hc_head",
                    param: "hc_head",
                },
            }),
            mtp_names: Some(MTP),
            hidden_act: self.hidden_act,
            quantization_config: self.quantization_config.clone(),
            moe: Some(MoeSpec {
                n_routed_experts: self.n_routed_experts,
                num_experts_per_tok: Some(self.num_experts_per_tok),
                moe_intermediate_size: self.moe_intermediate_size,
                first_k_dense_replace: self.dense_layers(),
                moe_layer_freq: None,
                shared_expert: (self.n_shared_experts > 0).then_some(SharedExpert::Sharded(
                    self.moe_intermediate_size * self.n_shared_experts,
                )),
                router: GroupedRouterConfig {
                    scoring: RouterScoring::Sigmoid,
                    method: RouterMethod::NoAuxTc,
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
                layer_acts: self.layer_acts(),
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
                softmax_scale: mla_softmax_scale(self.q_head_dim(), None),
                rope_theta: self.rope_parameters.rope_theta,
                rope_scaling: None,
                half_split_rope: false,
                qk_norm_eps: None,
                dsa: Some(self.dsa()),
                dsa_full_layers: self.full_indexers(),
                output_gate: self.gated_mla.then_some(OutputGate {
                    proj: "linear_gate",
                    ..VALUE_GATE
                }),
                sinks: self.learnable_sink.then_some("learnable_sink_param"),
                rescaled_latents: false,
                rope_key_norm: false,
                attention_temperature: None,
                o_proj_name: O_PROJ,
                label: LABEL,
            },
        })
    }
}
