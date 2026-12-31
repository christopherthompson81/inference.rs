//! Refact (`GPTRefactForCausalLM`): LayerNorm blocks without biases, ALiBi over one K/V head, and a gated MLP.

use inference_quant::{QuantizedConfig, ShardedVarBuilder, StoredPart};
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{Alibi, AlibiScaling, DecoderSpec, ModuleNames, NormKind, NormNames},
    layers::Activation,
    moe::ExpertProjNames,
    serde_default_fn,
};

const MAX_ALIBI_BIAS: f64 = 8.0;
const FFN_FACTOR: usize = 4;
const FFN_MULTIPLE: usize = 256;
const KEY_VALUE: &str = "kv";
const GATE_UP: &str = "gate_up_proj";

serde_default_fn!(f64, default_layer_norm_eps, 1e-5);
serde_default_fn!(usize, default_positions, 4096);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct RefactConfig {
    pub vocab_size: usize,
    #[serde(alias = "n_embd")]
    pub hidden_size: usize,
    #[serde(alias = "n_layer")]
    pub num_hidden_layers: usize,
    #[serde(alias = "n_head")]
    pub num_attention_heads: usize,
    /// The MLP's width before the gate takes a third of it.
    pub n_inner: Option<usize>,
    /// Its width as it is, which a GGUF has.
    pub intermediate_size: Option<usize>,
    #[serde(default = "default_positions", alias = "n_positions")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_layer_norm_eps", alias = "layer_norm_epsilon")]
    pub layer_norm_eps: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl RefactConfig {
    fn inter(&self) -> usize {
        self.intermediate_size.unwrap_or_else(|| {
            let ungated = self.n_inner.unwrap_or(FFN_FACTOR * self.hidden_size);
            (2 * ungated / 3).next_multiple_of(FFN_MULTIPLE)
        })
    }

    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.inter(),
            num_heads: self.num_attention_heads,
            num_kv_heads: 1,
            head_dim: self.hidden_size / self.num_attention_heads,
            hidden_act: Activation::Silu,
            rms_norm_eps: self.layer_norm_eps,
            max_position_embeddings: self.max_position_embeddings,
            alibi: Some(Alibi {
                max_bias: MAX_ALIBI_BIAS,
                scaling: AlibiScaling::None,
            }),
            o_proj_name: Some("c_proj"),
            norm: NormKind::LayerNoBias,
            norm_names: NormNames {
                input: Some("ln_1"),
                pre_ffn: Some("ln_2"),
                last: "ln_f",
                ..NormNames::PRE
            },
            // the final norm is outside `transformer.`
            module_names: ModuleNames {
                model: "",
                embed_tokens: "transformer.wte",
                layers: "transformer.h",
                self_attn: "attn",
                mlp: ExpertProjNames {
                    down: "c_proj",
                    ..ExpertProjNames::DEFAULT
                },
                ..ModuleNames::HF
            },
            layer_windows: vec![None; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        })
    }

    /// The published checkpoint keeps the key with the value and the MLP's gate with its up projection.
    pub fn place(
        &self,
        spec: DecoderSpec,
        vb: ShardedVarBuilder,
    ) -> (DecoderSpec, ShardedVarBuilder) {
        let part = |module, within, index, of| StoredPart {
            module,
            within,
            index,
            of,
            runs: 1,
        };
        let vb = vb.with_stored_parts(&[
            StoredPart::whole("q_proj", "q"),
            part("k_proj", KEY_VALUE, 0, 2),
            part("v_proj", KEY_VALUE, 1, 2),
            part("gate_proj", GATE_UP, 0, 2),
            part("up_proj", GATE_UP, 1, 2),
        ]);
        (spec, vb)
    }
}
