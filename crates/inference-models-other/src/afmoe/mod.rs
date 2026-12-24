//! Arcee's AFMoE (Trinity), and the models whose GGUFs and configs follow its layout: poolside's Laguna and Aleph Alpha's
//! Kolibri-1, published as Bienenelfe-1 too.

mod kolibri;
mod laguna;

use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{
        DecoderSpec, GateAct, MLP, MoeRouting, MoeSpec, NormNames, OutputGate, QkNorm,
        RopeParameters, RopeShape, RouterScore, RouterSpec, ScoredRouting, SelectionBias,
        SharedExpertSpec, windows_by_type,
    },
    layers::Activation,
    moe::ExpertProjNames,
    serde_default_fn,
};

pub use kolibri::KolibriConfig;
pub use laguna::LagunaConfig;

const SHARED_EXPERTS: &str = "shared_experts";
const SIGMOID: &str = "sigmoid";
const SOFTMAX: &str = "softmax";
const NORMS: NormNames = NormNames {
    input: Some("input_layernorm"),
    pre_ffn: Some("pre_mlp_layernorm"),
    post_attn: Some("post_attention_layernorm"),
    post_ffn: Some("post_mlp_layernorm"),
    last: "norm",
};
const OUTPUT_GATE: OutputGate = OutputGate {
    proj: "gate_proj",
    act: GateAct::Sigmoid,
    per_head: false,
    bias: None,
};

// the published modeling code's defaults
serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(f32, default_rope_theta, 10000.);
serde_default_fn!(f32, default_scale, 1.);
serde_default_fn!(usize, default_every, 4);
serde_default_fn!(usize, default_window, 1024);
serde_default_fn!(bool, default_true, true);
serde_default_fn!(Activation, default_act, Activation::Silu);
serde_default_fn!(String, default_score, SIGMOID.to_string());

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct AfmoeConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: Option<usize>,
    pub head_dim: Option<usize>,
    #[serde(default = "default_act")]
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(alias = "rope_parameters")]
    pub rope_scaling: Option<RopeParameters>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub layer_types: Option<Vec<String>>,
    #[serde(default = "default_every")]
    pub global_attn_every_n_layers: usize,
    #[serde(default = "default_window")]
    pub sliding_window: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub num_shared_experts: usize,
    #[serde(default)]
    pub num_dense_layers: usize,
    #[serde(default = "default_score")]
    pub score_func: String,
    #[serde(default = "default_true")]
    pub route_norm: bool,
    #[serde(default = "default_scale")]
    pub route_scale: f32,
    /// Embeddings scaled by `sqrt(hidden_size)`.
    #[serde(default)]
    pub mup_enabled: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl AfmoeConfig {
    fn windows(&self) -> Result<Vec<Option<usize>>> {
        match &self.layer_types {
            Some(types) => {
                windows_by_type(types, self.num_hidden_layers, Some(self.sliding_window))
            }
            None => Ok((1..=self.num_hidden_layers)
                .map(|nth| {
                    let slides = !nth.is_multiple_of(self.global_attn_every_n_layers);
                    slides.then_some(self.sliding_window)
                })
                .collect()),
        }
    }

    fn routing(&self) -> Result<MoeRouting> {
        let score = match self.score_func.as_str() {
            SIGMOID => RouterScore::Sigmoid,
            SOFTMAX => RouterScore::Softmax,
            other => inference_tensor::bail!("AFMoE's router score `{other}` is not supported"),
        };
        Ok(MoeRouting::Scored(ScoredRouting {
            k: self.num_experts_per_tok,
            score,
            renormalize: self.route_norm && score == RouterScore::Sigmoid,
            scale: self.route_scale,
            softcap: None,
            bias: Some(SelectionBias::At("expert_bias")),
        }))
    }

    #[allow(clippy::cast_precision_loss)]
    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        let head_dim = self
            .head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads);
        let layer_windows = self.windows()?;
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads.unwrap_or(self.num_attention_heads),
            head_dim,
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope: RopeParameters::kind(
                self.rope_scaling.as_ref(),
                RopeShape {
                    theta: self.rope_theta,
                    head_dim,
                    max_position_embeddings: self.max_position_embeddings,
                },
            )?,
            max_position_embeddings: self.max_position_embeddings,
            qk_norm: Some(QkNorm::BEFORE_ROPE),
            no_rope_layers: full_layers(&layer_windows),
            layer_windows,
            norm_names: NORMS,
            output_gate: Some(OUTPUT_GATE),
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            embed_scale: self.mup_enabled.then(|| (self.hidden_size as f64).sqrt()),
            moe: (self.num_experts > 0)
                .then(|| {
                    Ok::<_, inference_tensor::Error>(MoeSpec {
                        num_experts: self.num_experts,
                        intermediate_size: self.moe_intermediate_size,
                        routing: self.routing()?,
                        quantized_router: false,
                        expert_names: ExpertProjNames::DEFAULT,
                        name: MLP,
                        dense_layers: (0..self.num_dense_layers).collect(),
                        cuda_decode_graphs: true,
                        shared_expert: shared_expert(
                            SHARED_EXPERTS,
                            self.num_shared_experts * self.moe_intermediate_size,
                        ),
                    })
                })
                .transpose()?,
            router: RouterSpec {
                name: "router.gate",
                ..Default::default()
            },
            ..Default::default()
        })
    }
}

/// The full-attention layers, which have no positions in AFMoE and Kolibri-1.
fn full_layers(windows: &[Option<usize>]) -> Vec<usize> {
    let layers = windows.iter().enumerate();
    layers
        .filter(|(_, window)| window.is_none())
        .map(|(layer, _)| layer)
        .collect()
}

fn shared_expert(name: &'static str, intermediate_size: usize) -> Option<SharedExpertSpec> {
    (intermediate_size > 0).then_some(SharedExpertSpec {
        intermediate_size,
        name,
        gated: false,
        averaged: false,
    })
}

#[derive(inference_json::FromJson)]
struct ModelType {
    model_type: Option<String>,
}

/// The config of whichever of the three a checkpoint is, by its `model_type`.
#[derive(Debug, Clone)]
pub enum AfmoeFamilyConfig {
    Afmoe(AfmoeConfig),
    Laguna(Box<LagunaConfig>),
    Kolibri(KolibriConfig),
}

impl AfmoeFamilyConfig {
    pub fn from_json(json: &str) -> Result<Self> {
        let read = |error| inference_tensor::Error::msg(format!("model config: {error}"));
        let kind = ModelType::from_json(json).map_err(read)?.model_type;
        match kind.as_deref() {
            Some("laguna") => LagunaConfig::from_json(json).map(|cfg| Self::Laguna(Box::new(cfg))),
            Some("kolibri1" | "bienenelfe1") => KolibriConfig::from_json(json).map(Self::Kolibri),
            _ => AfmoeConfig::from_json(json).map(Self::Afmoe),
        }
        .map_err(read)
    }

    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        match self {
            Self::Afmoe(cfg) => cfg.decoder_spec(),
            Self::Laguna(cfg) => cfg.decoder_spec(),
            Self::Kolibri(cfg) => cfg.decoder_spec(),
        }
    }
}

inference_nn::json_config!(ModelType);
