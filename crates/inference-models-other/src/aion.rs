//! Microsoft's Aion 1.0 (`AionInstructForCausalLM`) and General Reasoning's Relic-Y2K (`Y2kSwaForCausalLM`): Qwen3's layers,
//! some over a sliding window, with a RoPE for each kind of layer.

use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{
        DecoderSpec, LayerRopeParameters, QkNorm, RopeKind, RopeParameters, RopeShape,
        windows_by_type,
    },
    layers::Activation,
    serde_default_fn,
};

// the defaults of Aion's own config class
const DEFAULT_THETA: f32 = 32_000.;
const DEFAULT_YARN_FACTOR: f32 = 16.;
const DEFAULT_YARN_CONTEXT: usize = 2048;

serde_default_fn!(Activation, default_act, Activation::Silu);
serde_default_fn!(bool, default_true, true);

#[derive(Debug, Clone, Default, Serialize, inference_json::FromJson)]
pub struct AionRope {
    #[serde(flatten)]
    pub by_type: LayerRopeParameters,
    /// for every layer, where the config does not go by their type
    #[serde(flatten)]
    pub shared: RopeParameters,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct AionConfig {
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
    pub rms_norm_eps: f64,
    pub rope_parameters: Option<AionRope>,
    /// Relic's RoPE base in the layers that attend in full.
    pub rope_theta: Option<f32>,
    /// Relic's RoPE base in the sliding layers.
    pub rope_local_base_freq: Option<f32>,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    pub layer_types: Option<Vec<String>>,
    pub sliding_window: Option<usize>,
    pub quantization_config: Option<QuantizedConfig>,
}

impl AionConfig {
    /// The RoPE of the layers that attend in full, and of the sliding ones.
    fn ropes(&self, head_dim: usize) -> Result<(RopeKind, RopeKind)> {
        let theta = self.rope_theta.unwrap_or(DEFAULT_THETA);
        let kind = |params: Option<&RopeParameters>, theta| {
            let max_position_embeddings = self.max_position_embeddings;
            RopeParameters::kind(
                params,
                RopeShape {
                    theta,
                    head_dim,
                    max_position_embeddings,
                },
            )
        };
        let yarn = RopeParameters {
            rope_type: Some("yarn".to_string()),
            factor: Some(DEFAULT_YARN_FACTOR),
            original_max_position_embeddings: Some(DEFAULT_YARN_CONTEXT),
            ..Default::default()
        };
        let (full, sliding) = match &self.rope_parameters {
            Some(AionRope { by_type, shared }) => {
                let (full, sliding) = (&by_type.full_attention, &by_type.sliding_attention);
                match full.is_some() || sliding.is_some() {
                    true => (full.as_ref(), sliding.as_ref()),
                    false => (Some(shared), Some(shared)),
                }
            }
            None if self.rope_local_base_freq.is_some() => (None, None),
            None => (Some(&yarn), None),
        };
        let sliding = match self.rope_local_base_freq {
            Some(theta) => RopeKind::Default { theta },
            None => kind(sliding, theta)?,
        };
        Ok((kind(full, theta)?, sliding))
    }

    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        let layers = self.num_hidden_layers;
        let head_dim = self
            .head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads);
        let (full, sliding) = self.ropes(head_dim)?;
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads.unwrap_or(self.num_attention_heads),
            head_dim,
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope: full,
            local_rope: Some(sliding),
            max_position_embeddings: self.max_position_embeddings,
            qkv_bias: self.attention_bias,
            o_bias: self.attention_bias,
            qk_norm: Some(QkNorm::BEFORE_ROPE),
            layer_windows: match &self.layer_types {
                Some(types) => windows_by_type(types, layers, self.sliding_window)?,
                None => vec![None; layers],
            },
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    fn ropes(rope: Value) -> (RopeKind, RopeKind) {
        let mut config = json!({
            "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 2, "max_position_embeddings": 32768, "rms_norm_eps": 1e-6,
        });
        let fields = config.as_object_mut().unwrap();
        fields.extend(rope.as_object().unwrap().clone());
        let config = AionConfig::from_json(&config.to_string()).unwrap();
        config.ropes(16).unwrap()
    }

    fn base(rope: &RopeKind) -> f32 {
        match rope {
            RopeKind::Default { theta } => *theta,
            other => panic!("a scaled RoPE: {other:?}"),
        }
    }

    #[test]
    fn a_config_may_state_its_ropes_by_type_once_or_not_at_all() {
        let (full, sliding) = ropes(json!({}));
        let RopeKind::Yarn(yarn) = full else {
            panic!("Aion's full layers take YaRN by default");
        };
        assert_eq!((yarn.base, yarn.factor), (32_000., 16.));
        assert_eq!(base(&sliding), 32_000.);

        let shared = json!({"rope_parameters": {"rope_type": "default", "rope_theta": 500.}});
        let (full, sliding) = ropes(shared);
        assert_eq!((base(&full), base(&sliding)), (500., 500.));

        let one = json!({"rope_parameters": {"full_attention": {"rope_theta": 500.}}});
        let (full, sliding) = ropes(one);
        assert_eq!((base(&full), base(&sliding)), (500., 32_000.));
    }

    // Relic's config as published, and as transformers 5 saves it
    #[test]
    fn relics_local_base_is_the_sliding_layers() {
        for full in [
            json!({"rope_theta": 1e6, "rope_scaling": null}),
            json!({"rope_parameters": {"rope_type": "default", "rope_theta": 1e6}}),
        ] {
            let mut config = full;
            config["rope_local_base_freq"] = json!(10_000.);
            let (full, sliding) = ropes(config);
            assert_eq!((base(&full), base(&sliding)), (1e6, 10_000.));
        }
    }
}
