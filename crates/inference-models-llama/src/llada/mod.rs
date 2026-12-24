//! LLaDA (`LLaDAModelLM`), a masked-diffusion text model: a Llama decoder under OLMo's names that reads both ways.

use inference_quant::{QuantizedConfig, ShardedVarBuilder};
use inference_tensor::Result;

use crate::{
    decoder::{CausalLm, DecoderSpec, ModuleNames, NormNames, RopeKind},
    layers::Activation,
    masked_diffusion::{DenoisingSchedule, MaskedDiffusionLm, MaskedDiffusionSpec},
    model::NormalLoadingMetadata,
    moe::ExpertProjNames,
    paged_attention::AttentionImplementation,
    serde_default_fn,
};

const NORM_NAMES: NormNames = NormNames {
    input: Some("attn_norm"),
    pre_ffn: Some("ff_norm"),
    post_attn: None,
    post_ffn: None,
    last: "ln_f",
};
const MODULE_NAMES: ModuleNames = ModuleNames {
    model: "model.transformer",
    embed_tokens: "wte",
    layers: "blocks",
    self_attn: "",
    qkv_proj: "",
    ffn: "",
    mlp: ExpertProjNames {
        gate: "ff_proj",
        up: "up_proj",
        down: "ff_out",
    },
};
const O_PROJ: &str = "attn_out";
const HEAD: &str = "ff_out";
const BLOCK_TYPE: &str = "llama";

pub const LLADA_MASK_TOKEN_ID: u32 = 126_336;

serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(f32, default_rope_theta, 500_000.0);
serde_default_fn!(u32, default_mask_token_id, LLADA_MASK_TOKEN_ID);
serde_default_fn!(usize, default_max_seq_len, 4096);
serde_default_fn!(bool, default_false, false);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct LladaConfig {
    pub d_model: usize,
    pub n_heads: usize,
    #[serde(default)]
    pub n_kv_heads: Option<usize>,
    pub n_layers: usize,
    #[serde(default)]
    pub mlp_hidden_size: Option<usize>,
    #[serde(default)]
    pub mlp_ratio: Option<usize>,
    pub vocab_size: usize,
    #[serde(default)]
    pub embedding_size: Option<usize>,
    #[serde(default = "default_max_seq_len")]
    pub max_sequence_length: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_mask_token_id")]
    pub mask_token_id: u32,
    #[serde(default)]
    pub shift_logits: Option<bool>,
    #[serde(default = "default_false")]
    pub weight_tying: bool,
    #[serde(default = "default_false")]
    pub include_qkv_bias: bool,
    pub activation_type: Activation,
    #[serde(default)]
    pub block_type: Option<String>,
    #[serde(default)]
    pub attention_layer_norm: Option<bool>,
    #[serde(default)]
    pub alibi: Option<bool>,
    #[serde(default)]
    pub input_emb_norm: Option<bool>,
    #[serde(default)]
    pub scale_logits: Option<bool>,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl LladaConfig {
    pub fn n_kv_heads(&self) -> usize {
        self.n_kv_heads.unwrap_or(self.n_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    pub fn vocab_size(&self) -> usize {
        self.embedding_size.unwrap_or(self.vocab_size)
    }

    pub fn mlp_hidden_size(&self) -> usize {
        if let Some(h) = self.mlp_hidden_size {
            h
        } else {
            let ratio = self.mlp_ratio.unwrap_or(4);
            let raw = (ratio * self.d_model) * 2 / 3;
            raw.div_ceil(256) * 256
        }
    }

    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        let options = [
            ("attention_layer_norm", self.attention_layer_norm),
            ("alibi", self.alibi),
            ("input_emb_norm", self.input_emb_norm),
            ("scale_logits", self.scale_logits),
        ];
        if let Some((name, _)) = options.iter().find(|(_, set)| *set == Some(true)) {
            inference_tensor::bail!("LLaDA with `{name}` is not supported");
        }
        if let Some(block) = self.block_type.as_deref().filter(|&t| t != BLOCK_TYPE) {
            inference_tensor::bail!("LLaDA with `block_type` {block:?} is not supported");
        }
        Ok(DecoderSpec {
            vocab_size: self.vocab_size(),
            hidden_size: self.d_model,
            intermediate_size: self.mlp_hidden_size(),
            num_heads: self.n_heads,
            num_kv_heads: self.n_kv_heads(),
            head_dim: self.head_dim(),
            hidden_act: self.activation_type,
            rms_norm_eps: self.rms_norm_eps,
            rope: RopeKind::Default {
                theta: self.rope_theta,
            },
            max_position_embeddings: self.max_sequence_length,
            qkv_bias: self.include_qkv_bias,
            o_proj_name: Some(O_PROJ),
            norm_names: NORM_NAMES,
            module_names: MODULE_NAMES,
            layer_windows: vec![None; self.n_layers],
            tie_word_embeddings: self.weight_tying,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        })
    }
}

/// The published decoder as the engine runs it.
pub fn load(
    cfg: &LladaConfig,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<MaskedDiffusionLm> {
    let vb_m = vb.pp(MODULE_NAMES.model);
    let lm = CausalLm::new_inner(
        &cfg.decoder_spec()?,
        vb_m.clone(),
        vb_m.pp(HEAD),
        is_gptx,
        normal_loading_metadata,
        attention_mechanism,
    )?;
    Ok(MaskedDiffusionLm::new(
        lm,
        MaskedDiffusionSpec {
            mask_token_id: cfg.mask_token_id,
            shift_logits: cfg.shift_logits.unwrap_or(false),
            schedule: DenoisingSchedule::llada(),
            closing_token: None,
        },
    ))
}
