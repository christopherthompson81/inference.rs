//! GPT-NeoX (`GPTNeoXForCausalLM`: Pythia, GPT-NeoX-20B): LayerNorm blocks whose attention and ungated MLP each read the
//! layer's input through a norm of their own, with RoPE over part of each head.

use inference_quant::{QuantizedConfig, ShardedVarBuilder, StoredLayout};
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    amoe::AnyMoeLoraTarget,
    decoder::{
        DecoderSpec, MlpKind, ModuleNames, NormKind, NormNames, RopeKind, RopeParameters, RopeShape,
    },
    layers::Activation,
    serde_default_fn,
};

const QUERY_KEY_VALUE: &str = "query_key_value";
// Pythia's keys lose too much to bf16 up to the 410M; from the 1B on (2,048 wide) the loss is small
const F32_HIDDEN_SIZE: usize = 1024;
const PROJECTIONS: &[AnyMoeLoraTarget; 2] = &[
    AnyMoeLoraTarget::up("dense_h_to_4h"),
    AnyMoeLoraTarget::down("dense_4h_to_h"),
];

serde_default_fn!(bool, default_true, true);
serde_default_fn!(f64, default_layer_norm_eps, 1e-5);
serde_default_fn!(f64, default_rotary_pct, 0.25);
serde_default_fn!(f32, default_rope_theta, 10_000.);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct GptNeoXConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    #[serde(default = "default_layer_norm_eps")]
    pub layer_norm_eps: f64,
    /// The part of each head that rotates.
    #[serde(default = "default_rotary_pct")]
    pub rotary_pct: f64,
    /// The same in features, as a GGUF has it.
    pub rotary_ndims: Option<usize>,
    #[serde(default = "default_rope_theta", alias = "rotary_emb_base")]
    pub rope_theta: f32,
    pub rope_scaling: Option<RopeParameters>,
    pub rope_parameters: Option<RopeParameters>,
    #[serde(default = "default_true")]
    pub use_parallel_residual: bool,
    #[serde(default = "default_true")]
    pub attention_bias: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl GptNeoXConfig {
    fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn rope(&self) -> Result<RopeKind> {
        let head_dim = self.head_dim();
        let params = self.rope_parameters.as_ref().or(self.rope_scaling.as_ref());
        let mut params = params.cloned().unwrap_or_default();
        let pct = match self.rotary_ndims {
            Some(rotated) => rotated as f64 / head_dim as f64,
            None => self.rotary_pct,
        };
        params.partial_rotary_factor.get_or_insert(pct as f32);
        RopeParameters::kind(
            Some(&params),
            RopeShape {
                theta: self.rope_theta,
                head_dim,
                max_position_embeddings: self.max_position_embeddings,
            },
        )
    }

    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_attention_heads,
            head_dim: self.head_dim(),
            hidden_act: self.hidden_act,
            rms_norm_eps: self.layer_norm_eps,
            rope: self.rope()?,
            max_position_embeddings: self.max_position_embeddings,
            qkv_bias: self.attention_bias,
            o_bias: self.attention_bias,
            fused_qkv: true,
            o_proj_name: Some("dense"),
            parallel_residual: self.use_parallel_residual,
            norm: NormKind::Layer,
            norm_names: NormNames {
                last: "final_layer_norm",
                ..NormNames::PRE
            },
            module_names: ModuleNames {
                model: "gpt_neox",
                embed_tokens: "embed_in",
                self_attn: "attention",
                qkv_proj: QUERY_KEY_VALUE,
                ..ModuleNames::HF
            },
            lm_head_name: Some("embed_out"),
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

    /// The published projection holds each head's query, key and value together.
    pub fn place(
        &self,
        spec: DecoderSpec,
        vb: ShardedVarBuilder,
    ) -> (DecoderSpec, ShardedVarBuilder) {
        let by_head = StoredLayout::QkvByKvHead {
            kv_heads: self.num_attention_heads,
            queries: 1,
        };
        (spec, vb.with_stored_layouts(&[(QUERY_KEY_VALUE, by_head)]))
    }
}
