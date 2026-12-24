use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use super::shared_expert;
use crate::{
    decoder::{
        DecoderSpec, GateAct, LayerRopeParameters, MLP, MoeRouting, MoeSpec, OutputGate, QkNorm,
        RopeKind, RopeParameters, RopeShape, RouterScore, ScoredRouting, SelectionBias,
        windows_by_type,
    },
    layers::Activation,
    moe::ExpertProjNames,
    serde_default_fn,
};

const DENSE: &str = "dense";
const SHARED_EXPERT: &str = "shared_expert";
const PER_HEAD: &str = "per_head";
const PER_ELEMENT: &str = "per_element";
const FULL_ROPE_THETA: f32 = 500_000.;
const FULL_ROTARY_FACTOR: f32 = 0.5;
const SLIDING_ROPE_THETA: f32 = 10_000.;

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f32, default_scale, 1.);
serde_default_fn!(usize, default_head_dim, 128);
serde_default_fn!(Activation, default_act, Activation::Silu);

/// `true`, or the gate's width by name.
#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
#[serde(untagged)]
pub enum Gating {
    On(bool),
    Kind(String),
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct LagunaConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: Option<usize>,
    pub num_attention_heads_per_layer: Option<Vec<usize>>,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_act")]
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    pub rope_parameters: Option<LayerRopeParameters>,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub gating: Option<Gating>,
    pub gating_types: Option<Vec<String>>,
    pub layer_types: Option<Vec<String>>,
    pub sliding_window: Option<usize>,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub shared_expert_intermediate_size: usize,
    pub mlp_layer_types: Option<Vec<String>>,
    pub mlp_only_layers: Option<Vec<usize>>,
    #[serde(default = "default_scale")]
    pub moe_routed_scaling_factor: f32,
    #[serde(default)]
    pub moe_router_logit_softcapping: f32,
    #[serde(default)]
    pub moe_apply_router_weight_on_input: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl LagunaConfig {
    fn output_gate(&self) -> Result<Option<OutputGate>> {
        let kind = match (&self.gating_types, &self.gating) {
            (Some(types), _) if !types.is_empty() => {
                if types.iter().any(|kind| *kind != types[0]) {
                    inference_tensor::bail!(
                        "Laguna with several kinds of attention gate is not supported"
                    );
                }
                types[0].replace('-', "_")
            }
            (_, Some(Gating::On(false))) => return Ok(None),
            (_, Some(Gating::Kind(kind))) => kind.replace('-', "_"),
            _ => PER_HEAD.to_string(),
        };
        let per_head = match kind.as_str() {
            PER_HEAD => true,
            PER_ELEMENT => false,
            other => inference_tensor::bail!("Laguna's attention gate `{other}` is not supported"),
        };
        Ok(Some(OutputGate {
            proj: "g_proj",
            act: GateAct::Softplus { beta: 1. },
            per_head,
            bias: None,
        }))
    }

    /// The full-attention layers' heads and the sliding layers' own, where they differ.
    fn heads(&self, windows: &[Option<usize>]) -> Result<(usize, Option<usize>)> {
        let Some(per_layer) = &self.num_attention_heads_per_layer else {
            return Ok((self.num_attention_heads, None));
        };
        if per_layer.len() != self.num_hidden_layers {
            inference_tensor::bail!(
                "Laguna's `num_attention_heads_per_layer` needs an entry a layer"
            );
        }
        let of = |sliding: bool| -> Result<Option<usize>> {
            let mut heads = std::iter::zip(per_layer, windows)
                .filter(|(_, window)| window.is_some() == sliding)
                .map(|(&heads, _)| heads);
            let first = heads.next();
            if heads.any(|heads| Some(heads) != first) {
                inference_tensor::bail!(
                    "Laguna's layers of one attention type need one head count"
                );
            }
            Ok(first)
        };
        let (full, sliding) = (of(false)?, of(true)?);
        let full = full.or(sliding).unwrap_or(self.num_attention_heads);
        Ok((full, sliding.filter(|&heads| heads != full)))
    }

    fn dense_layers(&self) -> Vec<usize> {
        match (&self.mlp_layer_types, &self.mlp_only_layers) {
            (Some(types), _) => (0..self.num_hidden_layers)
                .filter(|&layer| types.get(layer).is_some_and(|kind| kind == DENSE))
                .collect(),
            (None, Some(layers)) => layers.clone(),
            (None, None) => vec![0],
        }
    }

    fn ropes(&self) -> Result<(RopeKind, RopeKind)> {
        let kind = |params: Option<&RopeParameters>, theta| {
            RopeParameters::kind(
                params,
                RopeShape {
                    theta,
                    head_dim: self.head_dim,
                    max_position_embeddings: self.max_position_embeddings,
                },
            )
        };
        let default_full = RopeParameters {
            partial_rotary_factor: Some(FULL_ROTARY_FACTOR),
            ..Default::default()
        };
        let ropes = self.rope_parameters.clone().unwrap_or_default();
        Ok((
            kind(
                Some(ropes.full_attention.as_ref().unwrap_or(&default_full)),
                FULL_ROPE_THETA,
            )?,
            kind(ropes.sliding_attention.as_ref(), SLIDING_ROPE_THETA)?,
        ))
    }

    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        if self.moe_apply_router_weight_on_input {
            inference_tensor::bail!("Laguna's `moe_apply_router_weight_on_input` is not supported");
        }
        let layer_windows = match &self.layer_types {
            Some(types) => windows_by_type(types, self.num_hidden_layers, self.sliding_window)?,
            None => vec![None; self.num_hidden_layers],
        };
        let (num_heads, local_heads) = self.heads(&layer_windows)?;
        let (rope, local_rope) = self.ropes()?;
        let cap = self.moe_router_logit_softcapping;
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads,
            num_kv_heads: self.num_key_value_heads.unwrap_or(num_heads),
            head_dim: self.head_dim,
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope,
            local_rope: Some(local_rope),
            local_heads,
            max_position_embeddings: self.max_position_embeddings,
            qkv_bias: self.attention_bias,
            o_bias: self.attention_bias,
            qk_norm: Some(QkNorm::BEFORE_ROPE),
            layer_windows,
            output_gate: self.output_gate()?,
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            moe: Some(MoeSpec {
                num_experts: self.num_experts,
                intermediate_size: self.moe_intermediate_size,
                routing: MoeRouting::Scored(ScoredRouting {
                    k: self.num_experts_per_tok,
                    score: RouterScore::Sigmoid,
                    renormalize: true,
                    scale: self.moe_routed_scaling_factor,
                    softcap: (cap > 0.).then_some(cap),
                    bias: Some(SelectionBias::At("experts.e_score_correction_bias")),
                }),
                quantized_router: false,
                expert_names: ExpertProjNames::DEFAULT,
                name: MLP,
                dense_layers: self.dense_layers(),
                cuda_decode_graphs: true,
                shared_expert: shared_expert(SHARED_EXPERT, self.shared_expert_intermediate_size),
            }),
            ..Default::default()
        })
    }
}
