use inference_nn::dsa::DsaConfig;
use inference_quant::QuantizedConfig;
use serde::Serialize;

use crate::serde_default_fn;

serde_default_fn!(usize, default_hc_mult, 4);
serde_default_fn!(f64, default_swiglu_limit, 10.0);
serde_default_fn!(f64, default_routed_scaling, 1.0);
serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f64, default_rope_theta, 10_000.0);
serde_default_fn!(usize, default_index_n_heads, 32);
serde_default_fn!(usize, default_index_head_dim, 128);
serde_default_fn!(usize, default_index_topk, 2048);
serde_default_fn!(usize, default_shared_experts, 1);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct Hy4Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    #[serde(alias = "num_experts")]
    pub n_routed_experts: usize,
    #[serde(default = "default_shared_experts", alias = "num_shared_expert")]
    pub n_shared_experts: usize,
    #[serde(alias = "moe_topk")]
    pub num_experts_per_tok: usize,
    #[serde(default = "default_routed_scaling", alias = "router_scaling_factor")]
    pub routed_scaling_factor: f64,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(default)]
    pub norm_topk_prob: bool,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,

    // MLA parameters
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    #[serde(default)]
    pub gated_mla: bool,
    #[serde(default)]
    pub use_attention_sinks: bool,

    // DSA lightning indexer parameters
    #[serde(default)]
    pub use_dsa: bool,
    #[serde(default = "default_index_n_heads")]
    pub index_n_heads: usize,
    #[serde(default = "default_index_head_dim")]
    pub index_head_dim: usize,
    #[serde(default = "default_index_topk")]
    pub index_topk: usize,
    /// Optional per-layer indexer mode (`"full"` or `"shared"`). Defaults to `"full"` on layer 0
    /// and `"shared"` on subsequent layers when `use_dsa` is true.
    #[serde(default)]
    pub dsa_layer_types: Option<Vec<String>>,

    // Independent hyper-connections (without Sinkhorn)
    #[serde(default)]
    pub enable_ihc: bool,
    #[serde(default = "default_hc_mult")]
    pub hc_mult: usize,

    // Clamped SwiGLU on routed experts
    #[serde(default = "default_swiglu_limit")]
    pub swiglu_limit: f64,

    // Optional MTP head count
    #[serde(default, alias = "num_mtp_layers")]
    pub num_nextn_predict_layers: usize,

    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl Hy4Config {
    pub fn effective_hc_mult(&self) -> usize {
        if self.enable_ihc {
            self.hc_mult.max(1)
        } else {
            1
        }
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        self.n_routed_experts > 1 && layer_idx >= self.first_k_dense_replace
    }

    pub fn is_dsa_full_layer(&self, layer_idx: usize) -> bool {
        if !self.use_dsa {
            return false;
        }
        if let Some(types) = &self.dsa_layer_types {
            return types.get(layer_idx).is_some_and(|t| t == "full");
        }
        layer_idx == 0
    }

    pub fn dsa_config(&self) -> Option<DsaConfig> {
        self.use_dsa.then_some(DsaConfig {
            index_n_heads: self.index_n_heads,
            index_head_dim: self.index_head_dim,
            index_topk: self.index_topk,
            qk_rope_head_dim: self.qk_rope_head_dim,
            interleaved_rope: false,
            index_kpool: 0,
            index_kpool_always_select_tail: false,
        })
    }

    pub fn dense_intermediate_size(&self) -> usize {
        if self.intermediate_size > 0 {
            self.intermediate_size
        } else {
            self.moe_intermediate_size
        }
    }
}
