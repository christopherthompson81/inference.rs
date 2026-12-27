//! Bloom (`BloomForCausalLM`): pre-norm LayerNorm blocks over normed embeddings, with ALiBi and an ungated MLP.

use inference_quant::{QuantizedConfig, ShardedVarBuilder, StoredLayout};
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    amoe::AnyMoeLoraTarget,
    decoder::{
        Alibi, AlibiScaling, DecoderSpec, EmbedNorm, MlpKind, ModuleNames, NormKind, NormNames,
    },
    layers::{Activation, contains_tensor_or_weight_source},
    serde_default_fn,
};

const QUERY_KEY_VALUE: &str = "query_key_value";
// the 560M loses a tenth of its perplexity to bf16
const F32_HIDDEN_SIZE: usize = 1024;
const FFN_FACTOR: usize = 4;
const MAX_ALIBI_BIAS: f64 = 8.0;
const PROJECTIONS: &[AnyMoeLoraTarget; 2] = &[
    AnyMoeLoraTarget::up("dense_h_to_4h"),
    AnyMoeLoraTarget::down("dense_4h_to_h"),
];

serde_default_fn!(bool, default_true, true);
serde_default_fn!(f64, default_layer_norm_eps, 1e-5);
// what every Bloom was trained on; the published configs do not say
serde_default_fn!(usize, default_seq_length, 2048);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct BloomConfig {
    pub vocab_size: usize,
    #[serde(alias = "n_embed")]
    pub hidden_size: usize,
    #[serde(alias = "n_layer")]
    pub num_hidden_layers: usize,
    #[serde(alias = "n_head")]
    pub num_attention_heads: usize,
    #[serde(default = "default_layer_norm_eps", alias = "layer_norm_epsilon")]
    pub layer_norm_eps: f64,
    #[serde(default = "default_seq_length", alias = "seq_length")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub apply_residual_connection_post_layernorm: bool,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl BloomConfig {
    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        if self.apply_residual_connection_post_layernorm {
            inference_tensor::bail!(
                "Bloom with `apply_residual_connection_post_layernorm` is not supported"
            );
        }
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: FFN_FACTOR * self.hidden_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_attention_heads,
            head_dim: self.hidden_size / self.num_attention_heads,
            hidden_act: Activation::GeluPytorchTanh,
            rms_norm_eps: self.layer_norm_eps,
            max_position_embeddings: self.max_position_embeddings,
            alibi: Some(Alibi {
                max_bias: MAX_ALIBI_BIAS,
                scaling: AlibiScaling::None,
            }),
            qkv_bias: true,
            o_bias: true,
            fused_qkv: true,
            o_proj_name: Some("dense"),
            embed_norm: Some(EmbedNorm {
                kind: NormKind::Layer,
                name: "word_embeddings_layernorm",
            }),
            norm: NormKind::Layer,
            norm_names: NormNames {
                last: "ln_f",
                ..NormNames::PRE
            },
            module_names: ModuleNames {
                model: "transformer",
                embed_tokens: "word_embeddings",
                layers: "h",
                self_attn: "self_attention",
                qkv_proj: QUERY_KEY_VALUE,
                ..ModuleNames::HF
            },
            mlp: MlpKind::Plain {
                projections: PROJECTIONS,
                bias: true,
            },
            layer_windows: vec![None; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            f32_by_default: self.hidden_size <= F32_HIDDEN_SIZE,
            ..Default::default()
        })
    }

    /// The published names have no `transformer.`, and the projection holds each head's query, key and value together.
    pub fn place(
        &self,
        mut spec: DecoderSpec,
        vb: ShardedVarBuilder,
    ) -> (DecoderSpec, ShardedVarBuilder) {
        let names = &mut spec.module_names;
        let embeddings = vb.pp(names.model).pp(names.embed_tokens);
        if !contains_tensor_or_weight_source(&embeddings, "weight") {
            names.model = "";
        }
        let by_head = StoredLayout::QkvByKvHead {
            kv_heads: self.num_attention_heads,
            queries: 1,
        };
        (spec, vb.with_stored_layouts(&[(QUERY_KEY_VALUE, by_head)]))
    }
}
