use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use super::{SHARED_EXPERTS, full_layers, shared_expert};
use crate::{
    decoder::{
        DecoderSpec, MLP, MoeRouting, MoeSpec, NormNames, QkNorm, RopeParameters, RopeShape,
        RouterScore, ScoredRouting, SelectionBias, windows_by_type,
    },
    layers::Activation,
    moe::ExpertProjNames,
    serde_default_fn,
};

const DEFAULT_FULL_EVERY: usize = 5;
const NORMS: NormNames = NormNames {
    input: Some("input_layernorm"),
    // the published names: `post_attention_layernorm` comes before the feed-forward
    pre_ffn: Some("post_attention_layernorm"),
    post_attn: Some("post_attn_norm"),
    post_ffn: Some("post_ffn_norm"),
    last: "norm",
};

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f32, default_rope_theta, 10000.);
serde_default_fn!(usize, default_window, 513);
serde_default_fn!(Activation, default_act, Activation::Silu);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct KolibriConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: Option<usize>,
    pub head_dim: Option<usize>,
    #[serde(default = "default_act")]
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(alias = "rope_scaling")]
    pub rope_parameters: Option<RopeParameters>,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub layer_types: Option<Vec<String>>,
    #[serde(default = "default_window")]
    pub sliding_window: usize,
    #[serde(alias = "num_local_experts")]
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub shared_expert_intermediate_size: usize,
    #[serde(default)]
    pub norm_topk_prob: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl KolibriConfig {
    fn windows(&self) -> Result<Vec<Option<usize>>> {
        match &self.layer_types {
            Some(types) => {
                windows_by_type(types, self.num_hidden_layers, Some(self.sliding_window))
            }
            None => Ok((1..=self.num_hidden_layers)
                .map(|nth| (!nth.is_multiple_of(DEFAULT_FULL_EVERY)).then_some(self.sliding_window))
                .collect()),
        }
    }

    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        let head_dim = self
            .head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads);
        let layer_windows = self.windows()?;
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.moe_intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads.unwrap_or(self.num_attention_heads),
            head_dim,
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope: RopeParameters::kind(
                self.rope_parameters.as_ref(),
                RopeShape {
                    theta: self.rope_theta,
                    head_dim,
                    max_position_embeddings: self.max_position_embeddings,
                },
            )?,
            max_position_embeddings: self.max_position_embeddings,
            qkv_bias: self.attention_bias,
            o_bias: self.attention_bias,
            qk_norm: Some(QkNorm::BEFORE_ROPE),
            no_rope_layers: full_layers(&layer_windows),
            layer_windows,
            norm_names: NORMS,
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            moe: Some(MoeSpec {
                num_experts: self.num_experts,
                intermediate_size: self.moe_intermediate_size,
                routing: MoeRouting::Scored(ScoredRouting {
                    k: self.num_experts_per_tok,
                    score: RouterScore::Logit,
                    renormalize: self.norm_topk_prob,
                    scale: 1.,
                    softcap: None,
                    bias: Some(SelectionBias::InLayer("moe.router.expert_bias")),
                }),
                quantized_router: false,
                expert_names: ExpertProjNames::DEFAULT,
                name: MLP,
                dense_layers: Vec::new(),
                cuda_decode_graphs: true,
                shared_expert: shared_expert(SHARED_EXPERTS, self.shared_expert_intermediate_size),
            }),
            ..Default::default()
        })
    }
}
