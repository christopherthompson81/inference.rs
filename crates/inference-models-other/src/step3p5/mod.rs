//! StepFun Step-3.5-Flash (`Step3p5ForCausalLM`), and the text half of Step-3.7-Flash: a pre-norm decoder whose
//! full-attention layers rotate half of each head and whose sliding ones have more heads and a RoPE base of their own, a
//! sigmoid gate on each head, a MoE kept beside its shared expert in the layer, and MTP layers after the stack.

use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::{Deserialize, Deserializer, Serialize, de::Error};

use crate::{
    decoder::{
        DecoderSpec, FULL_ATTENTION, GateAct, LayerActs, MoeRouting, MoeSpec, MtpSpec, NormKind,
        OutputGate, QkNorm, RopeKind, RopeParameters, RopeShape, RouterSpec, SLIDING_ATTENTION,
        SelectionBias, SharedExpertSpec, windows_by_type,
    },
    layers::Activation,
    moe::ExpertProjNames,
    serde_default_fn,
};

pub mod inputs_processor;
pub mod vision;

// the published code's defaults
serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(f32, default_router_scaling_factor, 1.0);
serde_default_fn!(bool, default_true, true);

/// The attention of the layers that are not `num_attention_heads` wide.
#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct OtherAttention {
    pub attention_type: String,
    pub num_attention_heads: usize,
    pub num_attention_groups: usize,
    pub head_dim: usize,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct Step3p5Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_attention_groups: usize,
    pub head_dim: usize,
    pub attention_other_setting: Option<OtherAttention>,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    /// Every norm scales by one more than its weight; llama.cpp's files hold the sum.
    #[serde(default = "default_true")]
    pub zero_centered: bool,
    /// One entry a layer here and in the lists below, the MTP layers' after the stack's.
    pub layer_types: Vec<String>,
    pub sliding_window: Option<usize>,
    pub rope_theta: Vec<f32>,
    pub partial_rotary_factors: Option<Vec<f32>>,
    pub rope_scaling: Option<RopeParameters>,
    /// The layer types `rope_scaling` applies to; every one without the list.
    pub yarn_only_types: Option<Vec<String>>,
    #[serde(default = "default_true")]
    pub use_head_wise_attn_gate: bool,
    /// `"3,4,5"` in the published configs.
    #[serde(deserialize_with = "layer_list")]
    pub moe_layers_enum: Vec<usize>,
    pub moe_num_experts: usize,
    pub moe_top_k: usize,
    pub moe_intermediate_size: usize,
    pub share_expert_dim: usize,
    #[serde(default = "default_router_scaling_factor")]
    pub moe_router_scaling_factor: f32,
    #[serde(default = "default_true")]
    pub norm_expert_weight: bool,
    /// What caps `silu(gate)` and `up` in each layer's experts, 0 for no cap.
    pub swiglu_limits: Option<Vec<f64>>,
    /// The same for the shared expert, and for the dense layers' MLP.
    pub swiglu_limits_shared: Option<Vec<f64>>,
    #[serde(default)]
    pub num_nextn_predict_layers: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
    /// Injected by the loader when `--mtp` asks for the checkpoint's MTP layers.
    #[serde(default, rename = "_inference_mtp")]
    pub mtp: bool,
}

fn layer_list<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Vec<usize>, D::Error> {
    let value = serde_json::Value::deserialize(deserializer)?;
    let Some(text) = value.as_str() else {
        return serde_json::from_value(value).map_err(D::Error::custom);
    };
    text.split(',')
        .map(str::trim)
        .filter(|layer| !layer.is_empty())
        .map(|layer| layer.parse().map_err(D::Error::custom))
        .collect()
}

impl Step3p5Config {
    // the value every layer of `kind` has
    fn of_type(&self, kind: &str, values: &[f32], name: &str) -> Result<Option<f32>> {
        if values.len() < self.num_hidden_layers {
            inference_tensor::bail!("Step-3.5's `{name}` needs an entry for every layer");
        }
        let mut found = (self.layer_types.iter().zip(values))
            .filter(|(layer, _)| *layer == kind)
            .map(|(_, value)| *value);
        let first = found.next();
        if first.is_some_and(|first| found.any(|value| value != first)) {
            inference_tensor::bail!("Step-3.5's `{name}` differs among its `{kind}` layers");
        }
        Ok(first)
    }

    fn rope(&self, kind: &str) -> Result<Option<RopeKind>> {
        let Some(theta) = self.of_type(kind, &self.rope_theta, "rope_theta")? else {
            return Ok(None);
        };
        let rotary = match &self.partial_rotary_factors {
            Some(factors) => self.of_type(kind, factors, "partial_rotary_factors")?,
            None => None,
        };
        let scales = (self.yarn_only_types.as_ref())
            .is_none_or(|types| types.is_empty() || types.iter().any(|t| t == kind));
        let scaling = self.rope_scaling.clone().filter(|_| scales);
        let params = RopeParameters {
            partial_rotary_factor: rotary,
            ..scaling.unwrap_or_default()
        };
        let shape = RopeShape {
            theta,
            head_dim: self.head_dim,
            max_position_embeddings: self.max_position_embeddings,
        };
        Ok(Some(match RopeParameters::kind(Some(&params), shape)? {
            // a GGUF file has the scaling as a tensor of factors
            RopeKind::Partial {
                theta, rotary_dim, ..
            } => RopeKind::PartialLlama3 {
                theta,
                rotary_dim,
                scaling: None,
            },
            kind => kind,
        }))
    }

    fn layer_acts(&self) -> Vec<LayerActs> {
        let act = |limits: &Option<Vec<f64>>, layer: usize| {
            let limit = limits
                .as_ref()
                .and_then(|limits| limits.get(layer))
                .filter(|limit| **limit > 0.0);
            limit.map_or(Activation::Silu, |limit| Activation::clamp_of_silu(*limit))
        };
        (0..self.layer_types.len())
            .map(|layer| LayerActs {
                experts: act(&self.swiglu_limits, layer),
                mlp: act(&self.swiglu_limits_shared, layer),
            })
            .collect()
    }

    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        let layers = self.num_hidden_layers;
        let types = &self.layer_types;
        let mut layer_windows = windows_by_type(types, types.len(), self.sliding_window)?;
        if layer_windows.len() < layers {
            inference_tensor::bail!("Step-3.5's `layer_types` needs an entry for every layer");
        }
        if self.mtp {
            if self.num_nextn_predict_layers == 0 {
                inference_tensor::bail!(
                    "`--mtp` asked for Step-3.5's MTP layers, which this config has none of"
                );
            }
            let heads = layer_windows.get(layers..layers + self.num_nextn_predict_layers);
            if heads.is_none_or(|heads| heads.iter().any(Option::is_none)) {
                inference_tensor::bail!("Step-3.5's MTP layers need sliding `layer_types`");
            }
        }
        layer_windows.truncate(layers);
        let sliding = (self.attention_other_setting.as_ref())
            .filter(|other| other.attention_type == SLIDING_ATTENTION);
        if sliding.is_some_and(|other| {
            (other.num_attention_groups, other.head_dim)
                != (self.num_attention_groups, self.head_dim)
        }) {
            inference_tensor::bail!("Step-3.5's layers need the same K/V heads and head size");
        }
        let rope = self.rope(FULL_ATTENTION)?;
        let local_rope = self.rope(SLIDING_ATTENTION)?;
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_attention_groups,
            local_heads: sliding.map(|other| other.num_attention_heads),
            head_dim: self.head_dim,
            hidden_act: Activation::Silu,
            layer_acts: self.layer_acts(),
            rms_norm_eps: self.rms_norm_eps,
            rope: rope.or_else(|| local_rope.clone()).unwrap_or_default(),
            local_rope,
            max_position_embeddings: self.max_position_embeddings,
            norm: if self.zero_centered {
                NormKind::Gemma
            } else {
                NormKind::Rms
            },
            qk_norm: Some(QkNorm::BEFORE_ROPE),
            output_gate: self.use_head_wise_attn_gate.then_some(OutputGate {
                proj: "g_proj",
                act: GateAct::Sigmoid,
                per_head: true,
                bias: None,
            }),
            layer_windows,
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            router: RouterSpec {
                name: "moe.gate",
                ..Default::default()
            },
            experts_name: Some("moe"),
            moe: Some(MoeSpec {
                num_experts: self.moe_num_experts,
                intermediate_size: self.moe_intermediate_size,
                routing: MoeRouting::SigmoidBiasedTopK {
                    k: self.moe_top_k,
                    renormalize: self.norm_expert_weight,
                    scale: self.moe_router_scaling_factor,
                    groups: None,
                    bias: SelectionBias::At("moe.router_bias"),
                },
                quantized_router: false,
                expert_names: ExpertProjNames::DEFAULT,
                name: "",
                dense_layers: (0..layers)
                    .filter(|layer| !self.moe_layers_enum.contains(layer))
                    .collect(),
                cuda_decode_graphs: true,
                shared_expert: Some(SharedExpertSpec {
                    intermediate_size: self.share_expert_dim,
                    name: "share_expert",
                    gated: false,
                    averaged: false,
                }),
            }),
            mtp: self.mtp.then_some(MtpSpec {
                final_norm: Some("transformer.shared_head.norm"),
                lm_head: Some("transformer.shared_head.output"),
                heads: self.num_nextn_predict_layers,
                dense_block: true,
                chain_normed: false,
                reads_pre_norm: true,
                sliding: true,
                ..MtpSpec::DEEPSEEK
            }),
            ..Default::default()
        })
    }
}

pub type Step3p5Model = crate::decoder::CausalLm;
