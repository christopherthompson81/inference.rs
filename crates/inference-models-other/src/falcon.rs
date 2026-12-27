//! Falcon 1 and 2 (`FalconForCausalLM`): LayerNorm blocks with grouped or single K/V heads and an ungated MLP beside the
//! attention, with RoPE; the first ones (Falcon-RW) are sequential, with ALiBi and biases.

use inference_quant::{QuantizedConfig, ShardedVarBuilder, StoredLayout};
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    amoe::AnyMoeLoraTarget,
    decoder::{
        Alibi, AlibiScaling, DecoderSpec, MlpKind, ModuleNames, NormKind, NormNames, RopeKind,
        RopeParameters, RopeShape,
    },
    layers::Activation,
    serde_default_fn,
};

const QUERY_KEY_VALUE: &str = "query_key_value";
const FFN_FACTOR: usize = 4;
const MAX_ALIBI_BIAS: f64 = 8.0;
const PROJECTIONS: &[AnyMoeLoraTarget; 2] = &[
    AnyMoeLoraTarget::up("dense_h_to_4h"),
    AnyMoeLoraTarget::down("dense_4h_to_h"),
];

serde_default_fn!(bool, default_true, true);
serde_default_fn!(f64, default_layer_norm_eps, 1e-5);
serde_default_fn!(f32, default_rope_theta, 10_000.);
serde_default_fn!(usize, default_positions, 2048);
serde_default_fn!(Activation, default_activation, Activation::Gelu);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct FalconConfig {
    pub vocab_size: usize,
    #[serde(alias = "n_embed")]
    pub hidden_size: usize,
    #[serde(alias = "n_layer")]
    pub num_hidden_layers: usize,
    #[serde(alias = "n_head")]
    pub num_attention_heads: usize,
    #[serde(alias = "n_head_kv")]
    pub num_kv_heads: Option<usize>,
    pub ffn_hidden_size: Option<usize>,
    #[serde(default = "default_activation")]
    pub activation: Activation,
    #[serde(default = "default_layer_norm_eps", alias = "layer_norm_epsilon")]
    pub layer_norm_eps: f64,
    #[serde(default = "default_positions")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub alibi: bool,
    /// The 40B's blocks: K/V heads by group, and a norm each for the attention and the MLP.
    #[serde(default)]
    pub new_decoder_architecture: bool,
    /// One for both in the new blocks (Falcon 2).
    pub num_ln_in_parallel_attn: Option<usize>,
    #[serde(default = "default_true")]
    pub multi_query: bool,
    #[serde(default = "default_true")]
    pub parallel_attn: bool,
    #[serde(default)]
    pub bias: bool,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    pub rope_scaling: Option<RopeParameters>,
    pub rope_parameters: Option<RopeParameters>,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl FalconConfig {
    fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    fn kv_heads(&self) -> usize {
        match (self.new_decoder_architecture, self.multi_query) {
            (true, _) => self.num_kv_heads.unwrap_or(self.num_attention_heads),
            (false, true) => 1,
            (false, false) => self.num_attention_heads,
        }
    }

    fn norm_names(&self) -> NormNames {
        let (input, pre_ffn) = if self.new_decoder_architecture {
            match self.num_ln_in_parallel_attn {
                None | Some(2) => ("ln_attn", Some("ln_mlp")),
                _ => ("input_layernorm", None),
            }
        } else {
            let sequential = (!self.parallel_attn).then_some("post_attention_layernorm");
            ("input_layernorm", sequential)
        };
        NormNames {
            input: Some(input),
            pre_ffn,
            last: "ln_f",
            ..NormNames::PRE
        }
    }

    fn rope(&self) -> Result<RopeKind> {
        RopeParameters::kind(
            self.rope_parameters.as_ref().or(self.rope_scaling.as_ref()),
            RopeShape {
                theta: self.rope_theta,
                head_dim: self.head_dim(),
                max_position_embeddings: self.max_position_embeddings,
            },
        )
    }

    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        #[allow(clippy::cast_precision_loss)]
        let bias_shrink = (self.head_dim() as f64).sqrt();
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self
                .ffn_hidden_size
                .unwrap_or(FFN_FACTOR * self.hidden_size),
            num_heads: self.num_attention_heads,
            num_kv_heads: self.kv_heads(),
            head_dim: self.head_dim(),
            hidden_act: self.activation,
            rms_norm_eps: self.layer_norm_eps,
            rope: self.rope()?,
            max_position_embeddings: self.max_position_embeddings,
            // the bias is scaled with the scores
            alibi: self.alibi.then_some(Alibi {
                max_bias: MAX_ALIBI_BIAS,
                scaling: AlibiScaling::Factor(bias_shrink),
            }),
            qkv_bias: self.bias,
            o_bias: self.bias,
            fused_qkv: true,
            o_proj_name: Some("dense"),
            parallel_residual: self.new_decoder_architecture,
            norm: NormKind::Layer,
            norm_names: self.norm_names(),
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
                bias: self.bias,
            },
            layer_windows: vec![None; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        })
    }

    /// The published projection holds each K/V head after its queries.
    pub fn place(
        &self,
        spec: DecoderSpec,
        vb: ShardedVarBuilder,
    ) -> (DecoderSpec, ShardedVarBuilder) {
        let by_head = StoredLayout::QkvByKvHead {
            kv_heads: self.kv_heads(),
            queries: self.num_attention_heads / self.kv_heads(),
        };
        (spec, vb.with_stored_layouts(&[(QUERY_KEY_VALUE, by_head)]))
    }
}
