use inference_quant::QuantizedConfig;
use serde::Serialize;

use crate::serde_default_fn;

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f64, default_rope_theta, 10_000.0);
serde_default_fn!(f64, default_partial_rotary_factor, 1.0);
serde_default_fn!(f64, default_routed_scaling, 1.0);
serde_default_fn!(bool, default_norm_topk_prob, true);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct MimoV2Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub swa_num_attention_heads: Option<usize>,
    #[serde(default)]
    pub swa_num_key_value_heads: Option<usize>,
    pub head_dim: usize,
    #[serde(default)]
    pub v_head_dim: Option<usize>,
    #[serde(default)]
    pub swa_head_dim: Option<usize>,
    #[serde(default)]
    pub swa_v_head_dim: Option<usize>,
    #[serde(default, alias = "sliding_window")]
    pub sliding_window_size: Option<usize>,
    /// Per-layer attention type: 1 = sliding window, 0 = full attention.
    #[serde(default)]
    pub hybrid_layer_pattern: Option<Vec<usize>>,
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub swa_rope_theta: Option<f64>,
    #[serde(default)]
    pub attention_value_scale: Option<f64>,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default = "default_rms_norm_eps", alias = "layernorm_epsilon")]
    pub rms_norm_eps: f64,
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,

    // MoE fields (sigmoid noaux_tc, optional grouped routing)
    #[serde(default, alias = "num_experts")]
    pub n_routed_experts: usize,
    #[serde(default, alias = "top_k")]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    /// Per-layer MLP type: 1 = MoE, 0 = dense.
    #[serde(default)]
    pub moe_layer_freq: Option<Vec<usize>>,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(default, alias = "num_shared_experts")]
    pub n_shared_experts: usize,
    #[serde(default = "default_routed_scaling")]
    pub routed_scaling_factor: f64,
    #[serde(default = "default_norm_topk_prob")]
    pub norm_topk_prob: bool,
    #[serde(default)]
    pub n_group: Option<usize>,
    #[serde(default)]
    pub topk_group: Option<usize>,

    // Optional MTP layers (weights under model.mtp.layers.*)
    #[serde(default, alias = "num_mtp_layers")]
    pub num_nextn_predict_layers: usize,

    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl MimoV2Config {
    pub fn is_swa_layer(&self, layer_idx: usize) -> bool {
        self.hybrid_layer_pattern
            .as_ref()
            .and_then(|pat| pat.get(layer_idx))
            .is_some_and(|&v| v == 1)
    }

    pub fn num_q_heads(&self, layer_idx: usize) -> usize {
        if self.is_swa_layer(layer_idx) {
            self.swa_num_attention_heads
                .unwrap_or(self.num_attention_heads)
        } else {
            self.num_attention_heads
        }
    }

    pub fn num_kv_heads(&self, layer_idx: usize) -> usize {
        if self.is_swa_layer(layer_idx) {
            self.swa_num_key_value_heads
                .unwrap_or(self.num_key_value_heads)
        } else {
            self.num_key_value_heads
        }
    }

    pub fn qk_head_dim(&self, layer_idx: usize) -> usize {
        if self.is_swa_layer(layer_idx) {
            self.swa_head_dim.unwrap_or(self.head_dim)
        } else {
            self.head_dim
        }
    }

    pub fn v_head_dim_for_layer(&self, layer_idx: usize) -> usize {
        let base_v = self.v_head_dim.unwrap_or(self.head_dim);
        if self.is_swa_layer(layer_idx) {
            self.swa_v_head_dim.unwrap_or(base_v)
        } else {
            base_v
        }
    }

    pub fn rotary_dim_for_layer(&self, layer_idx: usize) -> usize {
        let d = self.qk_head_dim(layer_idx);
        let d_f64 = f64::from(u32::try_from(d).unwrap_or(u32::MAX));
        let scaled = (d_f64 * self.partial_rotary_factor).clamp(0.0, d_f64);
        #[allow(clippy::cast_possible_truncation)]
        let raw = scaled as usize;
        (raw & !1).min(d)
    }

    pub fn rope_theta_for_layer(&self, layer_idx: usize) -> f64 {
        if self.is_swa_layer(layer_idx) {
            self.swa_rope_theta.unwrap_or(self.rope_theta)
        } else {
            self.rope_theta
        }
    }

    pub fn window_for_layer(&self, layer_idx: usize) -> Option<usize> {
        self.is_swa_layer(layer_idx)
            .then_some(self.sliding_window_size)
            .flatten()
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        if self.n_routed_experts <= 1 {
            return false;
        }
        if let Some(freq) = &self.moe_layer_freq {
            return freq.get(layer_idx).is_some_and(|&v| v == 1);
        }
        layer_idx >= self.first_k_dense_replace
    }

    pub fn expert_intermediate_size(&self) -> usize {
        self.moe_intermediate_size.unwrap_or(self.intermediate_size)
    }
}
