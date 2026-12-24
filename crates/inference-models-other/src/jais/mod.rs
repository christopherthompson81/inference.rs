//! Jais 1 (`JAISLMHeadModel`): GPT-2's names and transposed projections, biased SwiGLU, ALiBi and muP scales.

use inference_quant::{QuantizedConfig, ShardedVarBuilder, StoredLayout};
use serde::Serialize;

use crate::{
    decoder::{
        Alibi, AlibiScaling, DecoderSpec, MLP, MlpKind, ModuleNames, NormKind, NormNames, RopeKind,
    },
    layers::Activation,
    moe::ExpertProjNames,
    serde_default_fn,
};

const ACTIVATION: &str = "swiglu";
const POSITIONS: &str = "alibi";
const CONV1D_MODULES: [&str; 4] = ["c_attn", "c_proj", "c_fc", "c_fc2"];

serde_default_fn!(f64, default_layer_norm_eps, 1e-5);
serde_default_fn!(f64, default_scale, 1.0);
serde_default_fn!(f64, default_max_alibi_bias, 8.0);
serde_default_fn!(usize, default_max_pos, 2048);
serde_default_fn!(String, default_activation, ACTIVATION.to_string());
serde_default_fn!(String, default_positions, POSITIONS.to_string());

/// `{"type": "linear"}` with one of the two.
#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct AlibiScalingConfig {
    pub factor: Option<f64>,
    pub train_seq_len: Option<usize>,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct JaisConfig {
    pub vocab_size: usize,
    #[serde(alias = "n_embd")]
    pub hidden_size: usize,
    #[serde(alias = "n_inner")]
    pub intermediate_size: Option<usize>,
    #[serde(alias = "n_layer")]
    pub num_hidden_layers: usize,
    #[serde(alias = "n_head")]
    pub num_attention_heads: usize,
    #[serde(default = "default_max_pos", alias = "n_positions")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_layer_norm_eps", alias = "layer_norm_epsilon")]
    pub layer_norm_eps: f64,
    #[serde(default = "default_activation")]
    pub activation_function: String,
    #[serde(default = "default_positions")]
    pub position_embedding_type: String,
    #[serde(default)]
    pub alibi_scaling: Option<AlibiScalingConfig>,
    #[serde(default = "default_max_alibi_bias")]
    pub max_alibi_bias: f64,
    #[serde(default = "default_scale", alias = "embeddings_scale")]
    pub mup_embeddings_scale: f64,
    #[serde(default = "default_scale")]
    pub mup_output_alpha: f64,
    #[serde(default = "default_scale", alias = "width_scale")]
    pub mup_width_scale: f64,
    /// Attention scores over `head_dim` instead of its square root.
    #[serde(default)]
    pub mup_scale_qk_dot_by_d: bool,
    #[serde(default)]
    pub scale_attn_by_inverse_layer_idx: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl JaisConfig {
    pub fn inter(&self) -> usize {
        self.intermediate_size.unwrap_or(self.hidden_size * 4)
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    #[allow(clippy::cast_precision_loss)]
    pub fn decoder_spec(&self) -> inference_tensor::Result<DecoderSpec> {
        if self.activation_function != ACTIVATION
            || self.position_embedding_type != POSITIONS
            || self.scale_attn_by_inverse_layer_idx
        {
            inference_tensor::bail!(
                "Jais runs with SwiGLU, ALiBi and one attention scale, not `{}`, `{}` and scale_attn_by_inverse_layer_idx={}",
                self.activation_function,
                self.position_embedding_type,
                self.scale_attn_by_inverse_layer_idx
            );
        }
        let scaling = match &self.alibi_scaling {
            None => AlibiScaling::None,
            Some(AlibiScalingConfig {
                factor: Some(factor),
                ..
            }) => AlibiScaling::Factor(*factor),
            Some(AlibiScalingConfig {
                train_seq_len: Some(trained),
                ..
            }) => AlibiScaling::TrainSeqLen(*trained),
            Some(_) => {
                inference_tensor::bail!("`alibi_scaling` needs a `factor` or a `train_seq_len`")
            }
        };
        let head_dim = self.head_dim() as f32;
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.inter(),
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_attention_heads,
            head_dim: self.head_dim(),
            hidden_act: Activation::Silu,
            rms_norm_eps: self.layer_norm_eps,
            rope: RopeKind::default(),
            max_position_embeddings: self.max_position_embeddings,
            qkv_bias: true,
            o_bias: true,
            fused_qkv: true,
            o_proj_name: Some("c_proj"),
            alibi: Some(Alibi {
                max_bias: self.max_alibi_bias,
                scaling,
            }),
            softmax_scale: self.mup_scale_qk_dot_by_d.then_some(1.0 / head_dim),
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
                ffn: MLP,
                mlp: ExpertProjNames {
                    gate: "c_fc2",
                    up: "c_fc",
                    down: "c_proj",
                },
            },
            mlp: MlpKind::Gated,
            mlp_bias: true,
            embed_scale: Some(self.mup_embeddings_scale),
            logit_scale: Some(self.mup_output_alpha * self.mup_width_scale),
            layer_windows: vec![None; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        })
    }

    /// The published safetensors keep GPT-2's `[in, out]` projections; GGUFs hold them turned.
    pub fn weights(&self, vb: ShardedVarBuilder) -> ShardedVarBuilder {
        let stored = vb
            .tensor_shape("transformer.h.0.attn.c_attn.weight")
            .map(<[usize]>::to_vec);
        if stored == Some(vec![self.hidden_size, 3 * self.hidden_size]) {
            vb.with_stored_layouts(&CONV1D_MODULES.map(|name| (name, StoredLayout::Transposed)))
        } else {
            vb
        }
    }
}

pub type JaisModel = crate::decoder::CausalLm;
