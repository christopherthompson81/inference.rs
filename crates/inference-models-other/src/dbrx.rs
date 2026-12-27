//! DBRX (`DbrxForCausalLM`): LayerNorm without bias, fused clamped QKV and a softmax-routed SwiGLU MoE.

use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{
        DecoderSpec, ModuleNames, MoeRouting, MoeSpec, NormKind, NormNames, RopeKind, RouterScore,
        RouterSpec, ScoredRouting,
    },
    layers::Activation,
    moe::ExpertProjNames,
    serde_default_fn,
};

const LAYER_NORM_EPS: f64 = 1e-5;
const DBRX_EXPERTS: ExpertProjNames = ExpertProjNames {
    gate: "w1",
    up: "v1",
    down: "w2",
};

serde_default_fn!(f32, default_rope_theta, 500_000.);
serde_default_fn!(usize, default_positions, 32_768);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct DbrxAttentionConfig {
    pub kv_n_heads: Option<usize>,
    pub clip_qkv: Option<f64>,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct DbrxFfnConfig {
    pub ffn_hidden_size: usize,
    pub moe_num_experts: usize,
    pub moe_top_k: usize,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct DbrxConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    #[serde(default = "default_positions")]
    pub max_seq_len: usize,
    pub attn_config: DbrxAttentionConfig,
    pub ffn_config: DbrxFfnConfig,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl DbrxConfig {
    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        let num_kv_heads = self.attn_config.kv_n_heads.unwrap_or(self.n_heads);
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.d_model,
            intermediate_size: self.ffn_config.ffn_hidden_size,
            num_heads: self.n_heads,
            num_kv_heads,
            head_dim: self.d_model / self.n_heads,
            hidden_act: Activation::Silu,
            rms_norm_eps: LAYER_NORM_EPS,
            rope: RopeKind::Default {
                theta: self.attn_config.rope_theta,
            },
            max_position_embeddings: self.max_seq_len,
            clip_qkv: self.attn_config.clip_qkv,
            fused_qkv: true,
            o_proj_name: Some("out_proj"),
            norm: NormKind::LayerNoBias,
            norm_names: NormNames {
                input: Some("norm_attn_norm.norm_1"),
                pre_ffn: Some("norm_attn_norm.norm_2"),
                post_attn: None,
                post_ffn: None,
                last: "norm_f",
            },
            module_names: ModuleNames {
                model: "transformer",
                embed_tokens: "wte",
                layers: "blocks",
                self_attn: "norm_attn_norm.attn",
                qkv_proj: "Wqkv",
                ffn: "ffn",
                mlp: ExpertProjNames::DEFAULT,
            },
            router: RouterSpec {
                name: "router.layer",
                ..Default::default()
            },
            experts_name: Some("experts.mlp"),
            moe: Some(MoeSpec {
                num_experts: self.ffn_config.moe_num_experts,
                intermediate_size: self.ffn_config.ffn_hidden_size,
                routing: MoeRouting::Scored(ScoredRouting {
                    k: self.ffn_config.moe_top_k,
                    score: RouterScore::Softmax,
                    renormalize: true,
                    scale: 1.,
                    softcap: None,
                    bias: None,
                }),
                quantized_router: false,
                expert_names: DBRX_EXPERTS,
                name: "ffn",
                dense_layers: Vec::new(),
                cuda_decode_graphs: true,
                shared_expert: None,
            }),
            layer_windows: vec![None; self.n_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        })
    }
}
