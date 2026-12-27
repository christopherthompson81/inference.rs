//! StarCoder 1 (`GPTBigCodeForCausalLM`) and CodeShell (`CodeShellForCausalLM`): GPT-2's blocks with fewer K/V heads, over
//! learned positions or with RoPE.

use inference_quant::QuantizedConfig;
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

const FFN_FACTOR: usize = 4;
const ROPE: &str = "rope";
const ROPE_THETA: f32 = 10_000.0;
const PROJECTIONS: &[AnyMoeLoraTarget; 2] = &[
    AnyMoeLoraTarget::up("c_fc"),
    AnyMoeLoraTarget::down("c_proj"),
];

serde_default_fn!(bool, default_true, true);
serde_default_fn!(f64, default_layer_norm_eps, 1e-5);
serde_default_fn!(usize, default_positions, 8192);
serde_default_fn!(Activation, default_activation, Activation::GeluPytorchTanh);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct BigCodeConfig {
    pub vocab_size: usize,
    #[serde(alias = "n_embd")]
    pub hidden_size: usize,
    #[serde(alias = "n_inner")]
    pub intermediate_size: Option<usize>,
    #[serde(alias = "n_layer")]
    pub num_hidden_layers: usize,
    #[serde(alias = "n_head")]
    pub num_attention_heads: usize,
    #[serde(default = "default_positions", alias = "n_positions")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_layer_norm_eps", alias = "layer_norm_epsilon")]
    pub layer_norm_eps: f64,
    #[serde(default = "default_activation", alias = "activation_function")]
    pub hidden_act: Activation,
    #[serde(default = "default_true")]
    pub scale_attn_weights: bool,
    #[serde(default = "default_true")]
    pub multi_query: bool,
    /// CodeShell's K/V heads.
    pub num_query_groups: Option<usize>,
    /// CodeShell's, `rope` in every published one.
    pub position_embedding_type: Option<String>,
    pub rope_scaling: Option<RopeParameters>,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl BigCodeConfig {
    fn is_codeshell(&self) -> bool {
        self.num_query_groups.is_some()
    }

    fn rope(&self) -> Result<RopeKind> {
        RopeParameters::kind(
            self.rope_scaling.as_ref(),
            RopeShape {
                theta: ROPE_THETA,
                head_dim: self.hidden_size / self.num_attention_heads,
                max_position_embeddings: self.max_position_embeddings,
            },
        )
    }

    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        if !self.is_codeshell() && !self.multi_query {
            inference_tensor::bail!("StarCoder without `multi_query` is not supported");
        }
        if self
            .position_embedding_type
            .as_deref()
            .is_some_and(|kind| kind != ROPE)
        {
            inference_tensor::bail!("CodeShell without RoPE is not supported");
        }
        let learned = !self.is_codeshell();
        let layers = self.num_hidden_layers;
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self
                .intermediate_size
                .unwrap_or(FFN_FACTOR * self.hidden_size),
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_query_groups.unwrap_or(1),
            head_dim: self.hidden_size / self.num_attention_heads,
            hidden_act: self.hidden_act,
            rms_norm_eps: self.layer_norm_eps,
            rope: self.rope()?,
            max_position_embeddings: self.max_position_embeddings,
            learned_positions: learned.then_some("wpe"),
            no_rope_layers: if learned {
                (0..layers).collect()
            } else {
                Vec::new()
            },
            qkv_bias: true,
            o_bias: true,
            fused_qkv: true,
            o_proj_name: Some("c_proj"),
            // CodeShell's code does not read the switch
            softmax_scale: (learned && !self.scale_attn_weights).then_some(1.0),
            norm: NormKind::Layer,
            norm_names: NormNames {
                input: Some("ln_1"),
                pre_ffn: Some("ln_2"),
                last: "ln_f",
                ..NormNames::PRE
            },
            module_names: ModuleNames {
                model: "transformer",
                embed_tokens: "wte",
                layers: "h",
                self_attn: "attn",
                qkv_proj: "c_attn",
                ..ModuleNames::HF
            },
            mlp: MlpKind::Plain {
                projections: PROJECTIONS,
                bias: true,
            },
            layer_windows: vec![None; layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        })
    }
}
