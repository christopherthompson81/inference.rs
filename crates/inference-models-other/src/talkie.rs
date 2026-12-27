//! Talkie (`TalkieForCausalLM`): weightless RMS norms, post-RoPE QK-norm with per-head Q gain, and learned output/skip gains.

use inference_quant::{QuantizedConfig, ShardedVarBuilder, StoredPart};
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{DecoderSpec, EmbedNorm, LayerGainsSpec, ModuleNames, NormKind, QkNorm, RopeKind},
    layers::Activation,
    moe::ExpertProjNames,
    serde_default_fn,
};

const TALKIE_MLP: ExpertProjNames = ExpertProjNames {
    gate: "mlp_gate",
    up: "mlp_linear",
    down: "mlp_resid",
};

serde_default_fn!(f32, default_rope_theta, 1_000_000.);
serde_default_fn!(usize, default_positions, 2048);
serde_default_fn!(bool, default_true, true);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct TalkieConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: Option<usize>,
    pub head_dim: Option<usize>,
    #[serde(default = "default_positions")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Present in GGUF (scalar `logit_scale`); safetensors reads `lm_head_gain.w_g`.
    pub logit_scale: Option<f64>,
    /// Safetensors uses inverted RoPE (`+sin`/`-sin`); llama.cpp absorbs the sign flip into Q/K weights in GGUF.
    #[serde(default = "default_true")]
    pub inverse_rope: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl TalkieConfig {
    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        let head_dim = self
            .head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads);
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads.unwrap_or(self.num_attention_heads),
            head_dim,
            hidden_act: Activation::Silu,
            rms_norm_eps: f64::from(f32::EPSILON),
            rope: RopeKind::Default {
                theta: self.rope_theta,
            },
            inverse_rope: self.inverse_rope,
            max_position_embeddings: self.max_position_embeddings,
            norm: NormKind::RmsNoWeight,
            embed_norm: Some(EmbedNorm {
                kind: NormKind::RmsNoWeight,
                name: "",
            }),
            qk_norm: Some(QkNorm::AfterRope {
                q: "q_norm",
                k: "k_norm",
            }),
            qk_norm_kind: Some(NormKind::RmsNoWeight),
            q_head_gain: Some(("head_gain", "head_g")),
            layer_gains: Some(LayerGainsSpec {
                attn: ("attn_gain", "a_g"),
                mlp: ("mlp_gain", "a_g"),
                embed_skip: ("embed_skip", "a_g"),
            }),
            o_proj_name: Some("attn_resid"),
            module_names: ModuleNames {
                model: "model",
                embed_tokens: "embed",
                layers: "blocks",
                self_attn: "attn",
                qkv_proj: "qkv_proj",
                ffn: "mlp",
                mlp: TALKIE_MLP,
            },
            logit_scale: self.logit_scale,
            lm_head_gain: self
                .logit_scale
                .is_none()
                .then_some(("lm_head_gain", "w_g")),
            layer_windows: vec![None; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        })
    }

    pub fn place(
        &self,
        mut spec: DecoderSpec,
        vb: ShardedVarBuilder,
    ) -> (DecoderSpec, ShardedVarBuilder) {
        if vb.weight_source().is_some() {
            spec.inverse_rope = false;
        }
        let parts = [
            StoredPart::whole("q_proj", "attn_query"),
            StoredPart::whole("k_proj", "attn_key"),
            StoredPart::whole("v_proj", "attn_value"),
        ];
        (spec, vb.with_stored_parts(&parts))
    }
}
