//! Beam (`BeamForCausalLM`): a sandwich-norm MoE decoder with sliding RoPE layers beside full NoPE ones, a sigmoid gate on
//! each head's output, and DeepSeek V3's grouped expert routing. The reference divides the `n`th residual sum by `sqrt(n)`,
//! which the RMS norm before every reader takes out again, so the sums are plain here.

use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{
        DecoderSpec, ExpertGroups, MoeRouting, MoeSpec, NoRopeScale, NormNames, QkNorm, RopeKind,
        SelectionBias,
    },
    layers::Activation,
    moe::ExpertProjNames,
    serde_default_fn,
};

const FULL_ATTENTION: &str = "full_attention";
const SLIDING_ATTENTION: &str = "sliding_attention";
const DENSE: &str = "dense";
const DEFAULT_ROPE: &str = "default";
// the config has neither of these two
const NO_ROPE_SCALE: NoRopeScale = NoRopeScale {
    power: 0.1,
    length: 2048,
};

serde_default_fn!(f32, default_rope_theta, 10_000.0);
serde_default_fn!(f32, default_routed_scaling_factor, 1.0);
serde_default_fn!(bool, default_norm_topk_prob, true);

/// One attention type's RoPE.
#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct LayerRope {
    pub rope_type: Option<String>,
    pub rope_theta: Option<f32>,
}

/// RoPE by attention type; the full-attention layers have none.
#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct RopeByType {
    pub sliding_attention: Option<LayerRope>,
    pub full_attention: Option<LayerRope>,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct BeamConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: Option<usize>,
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub rope_parameters: Option<RopeByType>,
    /// The sliding layers' RoPE base when `rope_parameters` has none.
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    pub sliding_window: usize,
    pub layer_types: Vec<String>,
    /// `dense` or `sparse` for each layer.
    pub mlp_layer_types: Vec<String>,
    pub moe_intermediate_size: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default = "default_norm_topk_prob")]
    pub norm_topk_prob: bool,
    pub n_group: Option<usize>,
    pub topk_group: Option<usize>,
    #[serde(default = "default_routed_scaling_factor")]
    pub routed_scaling_factor: f32,
    pub final_logit_softcapping: Option<f32>,
    pub quantization_config: Option<QuantizedConfig>,
}

impl BeamConfig {
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn is_dense(&self, layer: usize) -> bool {
        self.mlp_layer_types
            .get(layer)
            .is_some_and(|kind| kind == DENSE)
    }

    fn rope(&self) -> Result<RopeKind> {
        let mut theta = self.rope_theta;
        if let Some(ropes) = &self.rope_parameters {
            if ropes.full_attention.is_some() {
                inference_tensor::bail!("Beam's full-attention layers have no RoPE to configure");
            }
            if let Some(rope) = &ropes.sliding_attention {
                if let Some(kind) = rope.rope_type.as_deref().filter(|&k| k != DEFAULT_ROPE) {
                    inference_tensor::bail!("Beam with `{kind}` RoPE is not supported");
                }
                theta = rope.rope_theta.unwrap_or(theta);
            }
        }
        Ok(RopeKind::Default { theta })
    }

    fn windows(&self) -> Result<Vec<Option<usize>>> {
        self.layer_types
            .iter()
            .map(|kind| match kind.as_str() {
                SLIDING_ATTENTION => Ok(Some(self.sliding_window)),
                FULL_ATTENTION => Ok(None),
                other => inference_tensor::bail!("unknown Beam layer type `{other}`"),
            })
            .collect()
    }

    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        let layers = self.num_hidden_layers;
        if self.layer_types.len() != layers || self.mlp_layer_types.len() != layers {
            inference_tensor::bail!(
                "Beam's `layer_types` and `mlp_layer_types` need one entry for each of {layers} layers"
            );
        }
        let layer_windows = self.windows()?;
        let groups = match (self.n_group, self.topk_group) {
            (Some(count), Some(kept)) => Some(ExpertGroups { count, kept }),
            _ => None,
        };
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads,
            head_dim: self.head_dim(),
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope: self.rope()?,
            max_position_embeddings: self.max_position_embeddings,
            qk_norm: Some(QkNorm::BEFORE_ROPE),
            no_rope_layers: (0..layers)
                .filter(|&i| layer_windows[i].is_none())
                .collect(),
            no_rope_scale: Some(NO_ROPE_SCALE),
            head_gate: true,
            layer_windows,
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            norm_names: NormNames::SANDWICH,
            final_logit_softcap: self.final_logit_softcapping,
            moe: Some(MoeSpec {
                num_experts: self.num_experts,
                intermediate_size: self.moe_intermediate_size,
                routing: MoeRouting::SigmoidBiasedTopK {
                    k: self.num_experts_per_tok,
                    renormalize: self.norm_topk_prob,
                    scale: self.routed_scaling_factor,
                    groups,
                    bias: SelectionBias::InRouter,
                },
                quantized_router: false,
                expert_names: ExpertProjNames::DEFAULT,
                name: "mlp",
                dense_layers: (0..layers).filter(|&layer| self.is_dense(layer)).collect(),
                cuda_decode_graphs: true,
                shared_expert: None,
            }),
            ..Default::default()
        })
    }
}

pub type BeamModel = crate::decoder::CausalLm;
