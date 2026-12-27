//! MPT (`MPTForCausalLM`): pre-norm LayerNorm blocks, mostly without biases, with ALiBi or learned positions.

use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    amoe::AnyMoeLoraTarget,
    decoder::{
        Alibi, AlibiScaling, DecoderSpec, MlpKind, ModuleNames, NormKind, NormNames, QkNorm,
    },
    layers::Activation,
    serde_default_fn,
};

const LAYER_NORM_EPS: f64 = 1e-5;
const RMS_NORM: &str = "rmsnorm";
const MULTI_QUERY: &str = "multiquery_attention";
const PROJECTIONS: &[AnyMoeLoraTarget; 2] = &[
    AnyMoeLoraTarget::up("up_proj"),
    AnyMoeLoraTarget::down("down_proj"),
];

serde_default_fn!(bool, default_true, true);
serde_default_fn!(f64, default_max_bias, 8.0);
serde_default_fn!(usize, default_expansion_ratio, 4);
serde_default_fn!(
    String,
    default_norm_type,
    "low_precision_layernorm".to_string()
);

#[derive(Debug, Clone, Default, Serialize, inference_json::FromJson)]
pub struct MptAttentionConfig {
    pub attn_type: Option<String>,
    #[serde(default)]
    pub alibi: bool,
    #[serde(default = "default_max_bias")]
    pub alibi_bias_max: f64,
    pub clip_qkv: Option<f64>,
    #[serde(default)]
    pub qk_ln: bool,
    pub softmax_scale: Option<f32>,
    pub kv_n_heads: Option<usize>,
    #[serde(default)]
    pub prefix_lm: bool,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct MptConfig {
    pub vocab_size: usize,
    #[serde(alias = "hidden_size")]
    pub d_model: usize,
    #[serde(alias = "num_attention_heads")]
    pub n_heads: usize,
    #[serde(alias = "num_hidden_layers")]
    pub n_layers: usize,
    #[serde(alias = "max_position_embeddings")]
    pub max_seq_len: usize,
    #[serde(default = "default_expansion_ratio")]
    pub expansion_ratio: usize,
    #[serde(default)]
    pub attn_config: MptAttentionConfig,
    /// Read only without ALiBi.
    #[serde(default = "default_true")]
    pub learned_pos_emb: bool,
    #[serde(default)]
    pub no_bias: bool,
    #[serde(default = "default_norm_type")]
    pub norm_type: String,
    pub logit_scale: Option<f64>,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl MptConfig {
    fn kv_heads(&self) -> usize {
        let attention = &self.attn_config;
        match attention.kv_n_heads {
            Some(heads) => heads,
            None if attention.attn_type.as_deref() == Some(MULTI_QUERY) => 1,
            None => self.n_heads,
        }
    }

    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        let attention = &self.attn_config;
        if attention.prefix_lm {
            inference_tensor::bail!("MPT with `prefix_lm` attention is not supported");
        }
        if attention.qk_ln && attention.clip_qkv.is_some() {
            inference_tensor::bail!("MPT with both `clip_qkv` and `qk_ln` is not supported");
        }
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.d_model,
            intermediate_size: self.expansion_ratio * self.d_model,
            num_heads: self.n_heads,
            num_kv_heads: self.kv_heads(),
            head_dim: self.d_model / self.n_heads,
            hidden_act: Activation::Gelu,
            rms_norm_eps: LAYER_NORM_EPS,
            max_position_embeddings: self.max_seq_len,
            alibi: attention.alibi.then_some(Alibi {
                max_bias: attention.alibi_bias_max,
                scaling: AlibiScaling::None,
            }),
            learned_positions: (!attention.alibi && self.learned_pos_emb).then_some("wpe"),
            no_rope_layers: (0..self.n_layers).collect(),
            qkv_bias: !self.no_bias,
            o_bias: !self.no_bias,
            fused_qkv: true,
            clip_qkv: attention.clip_qkv,
            qk_norm: attention.qk_ln.then_some(QkNorm::FullWidth {
                q: "q_ln",
                k: "k_ln",
            }),
            softmax_scale: attention.softmax_scale,
            o_proj_name: Some("out_proj"),
            norm: if self.norm_type.ends_with(RMS_NORM) {
                NormKind::Rms
            } else if self.no_bias {
                NormKind::LayerNoBias
            } else {
                NormKind::Layer
            },
            norm_names: NormNames {
                input: Some("norm_1"),
                pre_ffn: Some("norm_2"),
                last: "norm_f",
                ..NormNames::PRE
            },
            module_names: ModuleNames {
                model: "transformer",
                embed_tokens: "wte",
                layers: "blocks",
                self_attn: "attn",
                qkv_proj: "Wqkv",
                ffn: "ffn",
                ..ModuleNames::HF
            },
            mlp: MlpKind::Plain {
                projections: PROJECTIONS,
                bias: !self.no_bias,
            },
            logit_scale: self.logit_scale,
            layer_windows: vec![None; self.n_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        })
    }
}
