//! ChatGLM 2 and 3 and the first GLM-4 (`ChatGLMModel`): RMS-normed blocks that rotate half of each head, with q, k and v in
//! one projection and the MLP's gate with its up projection.

use inference_quant::{QuantizedConfig, ShardedVarBuilder, StoredPart};
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{DecoderSpec, MlpKind, ModuleNames, NormNames, RopeKind},
    layers::Activation,
    serde_default_fn,
};

const ROPE_BASE: f64 = 10_000.;
const ROTATED_FRACTION: usize = 2;

serde_default_fn!(bool, default_true, true);
serde_default_fn!(f64, default_rope_ratio, 1.);
serde_default_fn!(f64, default_layernorm_epsilon, 1e-5);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct ChatGlmConfig {
    pub padded_vocab_size: usize,
    pub hidden_size: usize,
    pub ffn_hidden_size: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub kv_channels: Option<usize>,
    pub multi_query_group_num: usize,
    #[serde(default = "default_layernorm_epsilon")]
    pub layernorm_epsilon: f64,
    pub seq_length: usize,
    /// Multiplies RoPE's base.
    #[serde(default = "default_rope_ratio")]
    pub rope_ratio: f64,
    #[serde(default)]
    pub add_qkv_bias: bool,
    // switches no published model turns the other way
    #[serde(default)]
    pub add_bias_linear: bool,
    #[serde(default)]
    pub apply_residual_connection_post_layernorm: bool,
    #[serde(default = "default_true")]
    pub multi_query_attention: bool,
    #[serde(default = "default_true")]
    pub post_layer_norm: bool,
    #[serde(default = "default_true")]
    pub rmsnorm: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl ChatGlmConfig {
    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        let published = self.multi_query_attention && self.post_layer_norm && self.rmsnorm;
        if !published || self.add_bias_linear || self.apply_residual_connection_post_layernorm {
            inference_tensor::bail!(
                "ChatGLM runs with multi-query attention, RMS norms and biases on q, k and v alone"
            );
        }
        let head_dim = self
            .kv_channels
            .unwrap_or(self.hidden_size / self.num_attention_heads);
        #[allow(clippy::cast_possible_truncation)]
        let theta = (ROPE_BASE * self.rope_ratio) as f32;
        Ok(DecoderSpec {
            vocab_size: self.padded_vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.ffn_hidden_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.multi_query_group_num,
            head_dim,
            hidden_act: Activation::Silu,
            rms_norm_eps: self.layernorm_epsilon,
            rope: RopeKind::Partial {
                theta,
                rotary_dim: head_dim / ROTATED_FRACTION,
                is_gpt_neox: None,
            },
            adjacent_rope: true,
            max_position_embeddings: self.seq_length,
            qkv_bias: self.add_qkv_bias,
            fused_qkv: true,
            o_proj_name: Some("dense"),
            mlp: MlpKind::MergedGateUp,
            norm_names: NormNames {
                last: "encoder.final_layernorm",
                ..NormNames::PRE
            },
            module_names: ModuleNames {
                model: "transformer",
                embed_tokens: "embedding.word_embeddings",
                layers: "encoder.layers",
                self_attn: "self_attention",
                qkv_proj: "query_key_value",
                ..ModuleNames::HF
            },
            lm_head_name: Some("transformer.output_layer"),
            layer_windows: vec![None; self.num_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        })
    }

    pub fn place(
        &self,
        spec: DecoderSpec,
        vb: ShardedVarBuilder,
    ) -> (DecoderSpec, ShardedVarBuilder) {
        let parts = [
            StoredPart::whole("gate_up_proj", "dense_h_to_4h"),
            StoredPart::whole("down_proj", "dense_4h_to_h"),
        ];
        (spec, vb.with_stored_parts(&parts))
    }
}
