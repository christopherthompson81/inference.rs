use inference_tensor::Result;
use serde::Serialize;

use super::RopeKind;
use crate::layers::{Llama3RopeConfig, Llama3RopeType, YarnRopeConfig};

// transformers' defaults
const YARN_BETA_FAST: f32 = 32.0;
const YARN_BETA_SLOW: f32 = 1.0;

/// A checkpoint's `rope_scaling`, or transformers 5's `rope_parameters` with the base inside.
#[derive(Debug, Clone, Default, Serialize, inference_json::FromJson)]
#[serde(default)]
pub struct RopeParameters {
    #[serde(alias = "type")]
    pub rope_type: Option<String>,
    pub rope_theta: Option<f32>,
    pub factor: Option<f32>,
    pub original_max_position_embeddings: Option<usize>,
    pub low_freq_factor: Option<f32>,
    pub high_freq_factor: Option<f32>,
    pub beta_fast: Option<f32>,
    pub beta_slow: Option<f32>,
    pub attention_factor: Option<f32>,
    pub mscale: Option<f32>,
    pub mscale_all_dim: Option<f32>,
    pub truncate: Option<bool>,
    /// The part of each head that rotates.
    pub partial_rotary_factor: Option<f32>,
    /// The position planes' shares of each head, in a multimodal model's text config.
    pub mrope_section: Option<Vec<usize>>,
}

/// The `rope_parameters` of a model whose two kinds of layer rotate differently.
#[derive(Debug, Clone, Default, Serialize, inference_json::FromJson)]
pub struct LayerRopeParameters {
    pub full_attention: Option<RopeParameters>,
    pub sliding_attention: Option<RopeParameters>,
}

/// The config fields around a model's `RopeParameters`.
#[derive(Debug, Clone, Copy)]
pub struct RopeShape {
    /// The base unless the parameters carry one.
    pub theta: f32,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
}

impl RopeParameters {
    fn required<T>(&self, value: Option<T>, name: &str) -> Result<T> {
        value.ok_or_else(|| {
            let kind = self.rope_type.as_deref().unwrap_or_default();
            inference_tensor::Error::msg(format!("RoPE type `{kind}` needs `{name}`"))
        })
    }

    pub fn kind(params: Option<&Self>, shape: RopeShape) -> Result<RopeKind> {
        let Some(params) = params else {
            return Ok(RopeKind::Default { theta: shape.theta });
        };
        let theta = params.rope_theta.unwrap_or(shape.theta);
        let rotary_dim = match params.partial_rotary_factor {
            Some(factor) => (shape.head_dim as f32 * factor) as usize,
            None => shape.head_dim,
        };
        match params.rope_type.as_deref() {
            // dynamic NTK acts only past `max_position_embeddings`, the longest context served
            None | Some("default" | "dynamic") if rotary_dim == shape.head_dim => {
                Ok(RopeKind::Default { theta })
            }
            None | Some("default" | "dynamic") => Ok(RopeKind::Partial {
                theta,
                rotary_dim,
                is_gpt_neox: None,
            }),
            Some(kind @ ("llama3" | "linear")) => {
                let llama3 = kind == "llama3";
                if llama3 {
                    params.required(params.low_freq_factor, "low_freq_factor")?;
                    params.required(params.high_freq_factor, "high_freq_factor")?;
                    params.required(
                        params.original_max_position_embeddings,
                        "original_max_position_embeddings",
                    )?;
                }
                let scaling = Some(Llama3RopeConfig {
                    factor: params.required(params.factor, "factor")?,
                    low_freq_factor: params.low_freq_factor,
                    high_freq_factor: params.high_freq_factor,
                    original_max_position_embeddings: params.original_max_position_embeddings,
                    rope_type: if llama3 {
                        Llama3RopeType::Llama3
                    } else {
                        Llama3RopeType::Linear
                    },
                });
                Ok(match rotary_dim == shape.head_dim {
                    true => RopeKind::Llama3 { theta, scaling },
                    false => RopeKind::PartialLlama3 {
                        theta,
                        rotary_dim,
                        scaling,
                    },
                })
            }
            Some("yarn") => {
                // transformers scales by the two only when both are given
                let (mscale, mscale_all_dim) = match (params.mscale, params.mscale_all_dim) {
                    (Some(mscale), Some(all_dim)) if mscale != 0.0 && all_dim != 0.0 => {
                        (mscale, all_dim)
                    }
                    _ => (1.0, 0.0),
                };
                Ok(RopeKind::Yarn(YarnRopeConfig {
                    base: theta,
                    head_dim: rotary_dim,
                    max_position_embeddings: shape.max_position_embeddings,
                    original_max_position_embeddings: params.required(
                        params.original_max_position_embeddings,
                        "original_max_position_embeddings",
                    )?,
                    factor: params.required(params.factor, "factor")?,
                    beta_fast: params.beta_fast.unwrap_or(YARN_BETA_FAST),
                    beta_slow: params.beta_slow.unwrap_or(YARN_BETA_SLOW),
                    mscale,
                    mscale_all_dim,
                    attention_factor: params.attention_factor,
                    truncate: params.truncate.unwrap_or(true),
                }))
            }
            Some(other) => inference_tensor::bail!("RoPE type `{other}` is not supported"),
        }
    }
}
