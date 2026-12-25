use std::collections::BTreeMap;

use inference_quant::QuantizedConfig;

use crate::gemma4::config::{Gemma4AudioConfig, Gemma4VisionConfig};
use crate::layers::Activation;
use crate::serde_default_fn;

const SLIDING_ATTENTION: &str = "sliding_attention";

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(Activation, default_activation, Activation::GeluPytorchTanh);
serde_default_fn!(u32, image_token_id, 258880);
serde_default_fn!(u32, audio_token_id, 258881);
serde_default_fn!(u32, boi_token_id, 255999);
serde_default_fn!(u32, eoi_token_id, 258882);
serde_default_fn!(u32, boa_token_id, 256000);
serde_default_fn!(u32, eoa_token_index, 258883);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct RopeTheta {
    pub rope_theta: f32,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct RopeParameters {
    pub full_attention: RopeTheta,
    pub sliding_attention: RopeTheta,
}

/// The attention shape of a layer that has its own.
#[derive(Debug, Clone, inference_json::FromJson)]
pub struct LayerShape {
    pub head_dim: usize,
    pub num_key_value_heads: usize,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct EmbeddingGemma2TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    /// The layers with their own shape, by index ("05").
    #[serde(default)]
    pub per_layer_config: BTreeMap<String, LayerShape>,
    pub hidden_size_per_layer_input: usize,
    /// How far a sliding layer sees each way, inclusive.
    pub sliding_window: usize,
    pub layer_types: Vec<String>,
    pub rope_parameters: RopeParameters,
    #[serde(default = "default_activation")]
    pub hidden_activation: Activation,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub attention_bias: bool,
    pub embedding_dim: usize,
    pub max_position_embeddings: usize,
}

impl EmbeddingGemma2TextConfig {
    pub fn is_sliding(&self, layer: usize) -> bool {
        self.layer_types
            .get(layer)
            .is_some_and(|ty| ty == SLIDING_ATTENTION)
    }

    pub fn layer_shape(&self, layer: usize) -> LayerShape {
        self.per_layer_config
            .iter()
            .find(|(index, _)| index.parse() == Ok(layer))
            .map(|(_, shape)| shape.clone())
            .unwrap_or(LayerShape {
                head_dim: self.head_dim,
                num_key_value_heads: self.num_key_value_heads,
            })
    }

    pub fn rope_theta(&self, layer: usize) -> f32 {
        if self.is_sliding(layer) {
            self.rope_parameters.sliding_attention.rope_theta
        } else {
            self.rope_parameters.full_attention.rope_theta
        }
    }
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct EmbeddingGemma2Config {
    pub text_config: EmbeddingGemma2TextConfig,
    pub vision_config: Option<Gemma4VisionConfig>,
    pub audio_config: Option<Gemma4AudioConfig>,
    #[serde(default = "image_token_id")]
    pub image_token_id: u32,
    #[serde(default = "audio_token_id")]
    pub audio_token_id: u32,
    #[serde(default = "boi_token_id")]
    pub boi_token_id: u32,
    #[serde(default = "eoi_token_id")]
    pub eoi_token_id: u32,
    #[serde(default = "boa_token_id")]
    pub boa_token_id: u32,
    #[serde(default = "eoa_token_index")]
    pub eoa_token_index: u32,
    pub quantization_config: Option<QuantizedConfig>,
}
