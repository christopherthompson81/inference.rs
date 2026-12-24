//! InternLM 2, 2.5 and 3: Llama's decoder, which version 2 stores under its own names with q, k and v fused by K/V head.
//! Their dynamic NTK `rope_scaling` acts only past `max_position_embeddings`, so it is not read.
#![allow(clippy::cast_possible_truncation)]

use inference_quant::{QuantizedConfig, ShardedVarBuilder, StoredLayout};
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{CausalLm, DecoderSpec, ModuleNames, NormNames, RopeKind},
    layers::Activation,
    loaders::{DecoderLayerShape, MlpShape, TextLayerShape},
    model::NormalLoadingMetadata,
    moe::ExpertProjNames,
    paged_attention::{AttentionImplementation, ModelConfigMetadata},
    serde_default_fn,
};

const WQKV: &str = "wqkv";
const WO: &str = "wo";

serde_default_fn!(f64, default_rope_theta, 10_000.0);
serde_default_fn!(Activation, default_hidden_act, Activation::Silu);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub bias: bool,
    /// InternLM 3's q, k and v have a flag of their own.
    #[serde(default)]
    pub qkv_bias: Option<bool>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

/// How a checkpoint names and stores the layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    InternLm2,
    /// InternLM 3's, which is Llama's; llama.cpp splits version 2's projections into it too.
    Llama,
}

impl Layout {
    pub fn module_names(self) -> ModuleNames {
        match self {
            Self::InternLm2 => ModuleNames {
                embed_tokens: "tok_embeddings",
                self_attn: "attention",
                qkv_proj: WQKV,
                ffn: "feed_forward",
                mlp: ExpertProjNames::MIXTRAL,
                ..ModuleNames::HF
            },
            Self::Llama => ModuleNames::HF,
        }
    }

    pub fn lm_head(self) -> &'static str {
        match self {
            Self::InternLm2 => "output",
            Self::Llama => "lm_head",
        }
    }
}

impl Config {
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    fn qkv_bias(&self) -> bool {
        self.qkv_bias.unwrap_or(self.bias)
    }

    pub fn decoder_spec(&self, layout: Layout) -> DecoderSpec {
        let internlm2 = layout == Layout::InternLm2;
        DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.kv_heads(),
            head_dim: self.head_dim(),
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope: RopeKind::Default {
                theta: self.rope_theta as f32,
            },
            max_position_embeddings: self.max_position_embeddings,
            qkv_bias: self.qkv_bias(),
            o_bias: self.bias,
            mlp_bias: self.bias,
            fused_qkv: internlm2,
            o_proj_name: internlm2.then_some(WO),
            norm_names: match layout {
                Layout::InternLm2 => NormNames {
                    input: Some("attention_norm"),
                    pre_ffn: Some("ffn_norm"),
                    ..NormNames::PRE
                },
                Layout::Llama => NormNames::PRE,
            },
            module_names: layout.module_names(),
            layer_windows: vec![None; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        }
    }

    pub fn layer_shape(&self, layout: Layout) -> LayerShape {
        LayerShape {
            layout,
            shape: DecoderLayerShape {
                hidden_size: self.hidden_size,
                num_attention_heads: self.num_attention_heads,
                num_key_value_heads: self.kv_heads(),
                head_dim: self.head_dim(),
                qkv_bias: self.qkv_bias(),
                o_bias: self.bias,
                qk_norm: false,
                norms: 2,
                mlp: MlpShape::Gated {
                    intermediate_size: self.intermediate_size,
                },
            },
        }
    }

    /// The decoder whose stack and head lie under `vb`.
    pub fn load(
        &self,
        layout: Layout,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<CausalLm> {
        let vb = match layout {
            Layout::InternLm2 => vb.with_stored_layouts(&[(
                WQKV,
                StoredLayout::QkvByKvHead {
                    kv_heads: self.kv_heads(),
                    queries: self.num_attention_heads / self.kv_heads(),
                },
            )]),
            Layout::Llama => vb,
        };
        let spec = self.decoder_spec(layout);
        CausalLm::new_inner(
            &spec,
            vb.pp(spec.module_names.model),
            vb.pp(layout.lm_head()),
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )
    }
}

/// A layer as its [`Layout`] names it.
pub struct LayerShape {
    layout: Layout,
    shape: DecoderLayerShape,
}

impl TextLayerShape for LayerShape {
    fn hidden_size(&self) -> usize {
        self.shape.hidden_size
    }

    fn elems(&self, weight_pack_factor: inference_quant::PackFactor) -> usize {
        self.shape.elems(weight_pack_factor)
    }

    fn module_names(&self) -> ModuleNames {
        self.layout.module_names()
    }

    fn attention_projections(&self) -> &'static str {
        match self.layout {
            Layout::InternLm2 => "wqkv|wo",
            Layout::Llama => self.shape.attention_projections(),
        }
    }

    fn mlp_projections(&self) -> &'static str {
        match self.layout {
            Layout::InternLm2 => "w1|w2|w3",
            Layout::Llama => self.shape.mlp_projections(),
        }
    }

    fn model_config(&self, num_layers: usize, max_seq_len: usize) -> ModelConfigMetadata {
        self.shape.model_config(num_layers, max_seq_len, None)
    }
}

crate::json_config!(Config);
