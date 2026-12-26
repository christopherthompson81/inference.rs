//! GPT-2 (`GPT2LMHeadModel`) and ruGPT-3 XL (`RuGPT3XLForCausalLM`), the same decoder under Llama's names: pre-norm
//! LayerNorm blocks over learned absolute positions, with an ungated MLP and a bias on every projection.

use inference_quant::{QuantizedConfig, ShardedVarBuilder, StoredLayout};
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    amoe::AnyMoeLoraTarget,
    decoder::{DecoderSpec, MlpKind, ModuleNames, NormKind, NormNames},
    layers::{Activation, contains_tensor_or_weight_source},
    serde_default_fn,
};

const RUGPT3XL: &str = "rugpt3xl";
const DENSE_ATTENTION: &str = "none";
const FFN_FACTOR: usize = 4;
const CONV1D_MODULES: [&str; 3] = ["c_attn", "c_proj", "c_fc"];
const GPT2_MLP: &[AnyMoeLoraTarget; 2] = &[
    AnyMoeLoraTarget::up("c_fc"),
    AnyMoeLoraTarget::down("c_proj"),
];
const RUGPT3XL_MLP: &[AnyMoeLoraTarget; 2] = &[
    AnyMoeLoraTarget::up("up_proj"),
    AnyMoeLoraTarget::down("down_proj"),
];
const GPT2_NAMES: ModuleNames = ModuleNames {
    model: "transformer",
    embed_tokens: "wte",
    layers: "h",
    self_attn: "attn",
    qkv_proj: "c_attn",
    ..ModuleNames::HF
};
const GPT2_NORMS: NormNames = NormNames {
    input: Some("ln_1"),
    pre_ffn: Some("ln_2"),
    last: "ln_f",
    ..NormNames::PRE
};

serde_default_fn!(bool, default_true, true);
serde_default_fn!(f64, default_layer_norm_eps, 1e-5);
serde_default_fn!(usize, default_positions, 1024);
serde_default_fn!(Activation, default_activation, Activation::NewGelu);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct Gpt2Config {
    pub model_type: Option<String>,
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
    #[serde(default)]
    pub scale_attn_by_inverse_layer_idx: bool,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    /// The layers ruGPT-3 XL was trained to attend over a pattern of blocks in.
    pub sparse_mode: Option<String>,
    pub quantization_config: Option<QuantizedConfig>,
}

impl Gpt2Config {
    fn is_rugpt3xl(&self) -> bool {
        self.model_type.as_deref() == Some(RUGPT3XL)
    }

    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        if self.scale_attn_by_inverse_layer_idx {
            inference_tensor::bail!(
                "GPT-2 with `scale_attn_by_inverse_layer_idx` is not supported"
            );
        }
        let llama_names = self.is_rugpt3xl();
        let layers = self.num_hidden_layers;
        let spec = DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self
                .intermediate_size
                .unwrap_or(FFN_FACTOR * self.hidden_size),
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_attention_heads,
            head_dim: self.hidden_size / self.num_attention_heads,
            hidden_act: self.hidden_act,
            rms_norm_eps: self.layer_norm_eps,
            max_position_embeddings: self.max_position_embeddings,
            learned_positions: Some(if llama_names {
                "embed_positions"
            } else {
                "wpe"
            }),
            no_rope_layers: (0..layers).collect(),
            qkv_bias: true,
            o_bias: true,
            softmax_scale: (!self.scale_attn_weights).then_some(1.0),
            norm: NormKind::Layer,
            mlp: MlpKind::Plain {
                projections: if llama_names { RUGPT3XL_MLP } else { GPT2_MLP },
                bias: true,
            },
            layer_windows: vec![None; layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        };
        if llama_names {
            return Ok(spec);
        }
        Ok(DecoderSpec {
            fused_qkv: true,
            o_proj_name: Some("c_proj"),
            norm_names: GPT2_NORMS,
            module_names: GPT2_NAMES,
            ..spec
        })
    }

    /// The spec and weights as this checkpoint has them: OpenAI's names have no `transformer.`, and its safetensors keep
    /// `[in, out]` projections, which GGUFs hold turned.
    pub fn place(
        &self,
        mut spec: DecoderSpec,
        vb: ShardedVarBuilder,
    ) -> (DecoderSpec, ShardedVarBuilder) {
        if self.is_rugpt3xl() {
            if self
                .sparse_mode
                .as_deref()
                .is_some_and(|mode| mode != DENSE_ATTENTION)
            {
                tracing::warn!(
                    "This model's sparse attention layers attend in full, which past their first blocks differs from the published code."
                );
            }
            return (spec, vb);
        }
        let names = &mut spec.module_names;
        let embeddings = vb.pp(names.model).pp(names.embed_tokens);
        if !contains_tensor_or_weight_source(&embeddings, "weight") {
            names.model = "";
        }
        let stored = vb.pp(names.model).pp("h.0.attn.c_attn");
        let conv1d = stored
            .tensor_shape("weight")
            .is_some_and(|shape| shape == [self.hidden_size, 3 * self.hidden_size]);
        let vb = match conv1d {
            true => {
                vb.with_stored_layouts(&CONV1D_MODULES.map(|name| (name, StoredLayout::Transposed)))
            }
            false => vb,
        };
        (spec, vb)
    }
}
