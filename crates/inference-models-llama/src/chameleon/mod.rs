//! Chameleon (`ChameleonForConditionalGeneration`), text alone: a Llama decoder whose every head norms its own q and k.
//! Images would need the checkpoint's VQ-GAN; their tokens are never written.

use std::collections::HashMap;

use inference_quant::QuantizedConfig;

use crate::{
    decoder::{DecoderSpec, NormKind, NormNames, QkNorm, RopeKind},
    layers::Activation,
};

/// The start of every image token's name in the vocabulary.
const IMAGE_TOKEN: &str = "IMGIMG";

/// `swin_norm` layers (30B) norm what each half gives, under the names the 7B's norms before them have.
const SWIN_NORMS: NormNames = NormNames {
    input: None,
    pre_ffn: None,
    post_attn: Some("input_layernorm"),
    post_ffn: Some("post_attention_layernorm"),
    last: "norm",
};

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct ChameleonConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f32,
    pub hidden_act: Activation,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub mlp_bias: bool,
    #[serde(default)]
    pub swin_norm: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub vocabulary_map: HashMap<String, u32>,
    pub quantization_config: Option<QuantizedConfig>,
}

impl ChameleonConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn decoder_spec(&self) -> DecoderSpec {
        DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads,
            head_dim: self.head_dim(),
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope: RopeKind::Default {
                theta: self.rope_theta,
            },
            max_position_embeddings: self.max_position_embeddings,
            qkv_bias: self.attention_bias,
            o_bias: self.attention_bias,
            mlp_bias: self.mlp_bias,
            qk_norm: Some(QkNorm::BEFORE_ROPE),
            qk_norm_kind: Some(NormKind::LayerPerHead),
            norm_names: if self.swin_norm {
                SWIN_NORMS
            } else {
                NormNames::PRE
            },
            layer_windows: vec![None; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            muted_tokens: self
                .vocabulary_map
                .iter()
                .filter(|(name, _)| name.starts_with(IMAGE_TOKEN))
                .map(|(_, &token)| token)
                .collect(),
            ..Default::default()
        }
    }
}

pub type ChameleonModel = crate::decoder::CausalLm;
