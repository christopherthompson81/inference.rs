//! Ricursive AI's Ripple (`RicursiveForCausalLM`): sliding-window layers with RoPE and full-attention
//! layers with NoPE, sandwich RMSNorms, optional per-layer gated value residual from scaled token
//! embeddings, optional sigmoid output gate (`g_proj`), and optional clamped SwiGLU.

use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{
        DecoderSpec, GateAct, NormNames, OutputGate, QkNorm, RopeParameters, RopeShape,
        windows_by_type,
    },
    layers::Activation,
    serde_default_fn,
};

const DEFAULT_ROPE_THETA: f32 = 10_000.0;
const DEFAULT_RMS_NORM_EPS: f64 = 1e-6;

serde_default_fn!(Activation, default_act, Activation::Silu);
serde_default_fn!(f64, default_rms_norm_eps, DEFAULT_RMS_NORM_EPS);
serde_default_fn!(bool, default_true, true);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct RicursiveConfig {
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
    pub rope_theta: Option<f32>,
    pub rope_parameters: Option<RopeParameters>,
    pub sliding_window: usize,
    pub layer_types: Option<Vec<String>>,
    pub embed_scale: Option<f64>,
    pub ffn_clamp_threshold: Option<f64>,
    /// Per-layer SwiGLU clamp values (GGUF may provide an array; HF uses scalar `ffn_clamp_threshold`).
    pub swiglu_clamp: Option<Vec<f64>>,
    #[serde(default)]
    pub use_valres: bool,
    #[serde(default = "default_true")]
    pub use_gated_attention: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl RicursiveConfig {
    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        let layers = self.num_hidden_layers;
        if self.sliding_window == 0 {
            inference_tensor::bail!("ricursive: sliding_window must be > 0");
        }
        let head_dim = self
            .head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads);
        let layer_types: Vec<String> = match &self.layer_types {
            Some(types) => types.clone(),
            None => (0..layers)
                .map(|i| {
                    if i % 5 == 4 {
                        "full_attention".to_string()
                    } else {
                        "sliding_attention".to_string()
                    }
                })
                .collect(),
        };
        let layer_windows = windows_by_type(&layer_types, layers, Some(self.sliding_window))?;
        let no_rope_layers: Vec<usize> = layer_windows
            .iter()
            .enumerate()
            .filter_map(|(i, w)| w.is_none().then_some(i))
            .collect();
        if no_rope_layers.len() == layers {
            inference_tensor::bail!(
                "ricursive: no sliding_attention layer, the model would have no positional encoding"
            );
        }
        let rope = RopeParameters::kind(
            self.rope_parameters.as_ref(),
            RopeShape {
                theta: self.rope_theta.unwrap_or(DEFAULT_ROPE_THETA),
                head_dim,
                max_position_embeddings: self.max_position_embeddings,
            },
        )?;
        let swiglu_clamp = match &self.swiglu_clamp {
            Some(arr) => arr.clone(),
            None => match self.ffn_clamp_threshold {
                Some(limit) if limit > 0.0 => vec![limit; layers],
                _ => Vec::new(),
            },
        };
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads.unwrap_or(self.num_attention_heads),
            head_dim,
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope,
            max_position_embeddings: self.max_position_embeddings,
            qk_norm: Some(QkNorm::BEFORE_ROPE),
            no_rope_layers,
            layer_windows,
            norm_names: NormNames::SANDWICH,
            embed_scale: self.embed_scale.filter(|&s| s != 0.0),
            output_gate: self.use_gated_attention.then_some(OutputGate {
                proj: "g_proj",
                act: GateAct::Sigmoid,
                per_head: false,
                bias: None,
            }),
            value_res_lambda: self.use_valres.then_some("value_res_lambda"),
            swiglu_clamp,
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        })
    }
}
