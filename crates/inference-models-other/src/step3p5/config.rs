use inference_quant::QuantizedConfig;
use serde::Serialize;

use crate::serde_default_fn;

serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(f64, default_rope_theta, 10_000.0);
serde_default_fn!(f64, default_router_scaling, 3.0);
serde_default_fn!(usize, default_shared_experts, 1);
serde_default_fn!(usize, default_first_k_dense, 3);
serde_default_fn!(bool, default_norm_topk_prob, true);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
#[serde(untagged)]
pub enum PerLayerF64 {
    Scalar(f64),
    Array(Vec<f64>),
}

impl PerLayerF64 {
    pub fn get(&self, layer_idx: usize) -> Option<f64> {
        match self {
            Self::Scalar(v) => Some(*v),
            Self::Array(arr) => arr.get(layer_idx).copied(),
        }
    }
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct Step3p5Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_attention_groups: usize,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default)]
    pub sliding_num_attention_heads: Option<usize>,
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    #[serde(default)]
    pub partial_rotary_factors: Option<Vec<f64>>,
    #[serde(default)]
    pub rope_theta: Option<PerLayerF64>,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub zero_centered: bool,
    #[serde(default)]
    pub use_head_wise_attn_gate: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,

    // MoE fields
    #[serde(default, alias = "n_routed_experts")]
    pub moe_num_experts: usize,
    #[serde(default, alias = "num_experts_per_tok")]
    pub moe_top_k: usize,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    #[serde(default = "default_shared_experts")]
    pub moe_num_shared_experts: usize,
    #[serde(default)]
    pub share_expert_dim: Option<usize>,
    #[serde(default = "default_router_scaling")]
    pub moe_router_scaling_factor: f64,
    #[serde(default = "default_norm_topk_prob")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_first_k_dense")]
    pub first_k_dense_replace: usize,
    #[serde(default)]
    pub moe_layers_enum: Option<Vec<usize>>,
    #[serde(default)]
    pub swiglu_limits: Option<PerLayerF64>,
    #[serde(default)]
    pub swiglu_limits_shared: Option<PerLayerF64>,

    // Optional MTP layers
    #[serde(default, alias = "num_mtp_layers")]
    pub num_nextn_predict_layers: usize,

    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl Step3p5Config {
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .filter(|&d| d > 0)
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn is_sliding_layer(&self, layer_idx: usize) -> bool {
        if let Some(types) = &self.layer_types {
            return types
                .get(layer_idx)
                .is_some_and(|t| t == "sliding_attention");
        }
        // Default Step 3.5 pattern: 1 full layer then 3 sliding layers.
        !layer_idx.is_multiple_of(4)
    }

    pub fn num_heads_for_layer(&self, layer_idx: usize) -> usize {
        if self.is_sliding_layer(layer_idx) {
            self.sliding_num_attention_heads
                .unwrap_or(self.num_attention_heads)
        } else {
            self.num_attention_heads
        }
    }

    pub fn sliding_window_for_layer(&self, layer_idx: usize) -> Option<usize> {
        self.is_sliding_layer(layer_idx)
            .then_some(self.sliding_window)
            .flatten()
    }

    pub fn rope_theta_for_layer(&self, layer_idx: usize) -> f64 {
        self.rope_theta
            .as_ref()
            .and_then(|t| t.get(layer_idx))
            .unwrap_or_else(default_rope_theta)
    }

    pub fn partial_rotary_factor_for_layer(&self, layer_idx: usize) -> f64 {
        self.partial_rotary_factors
            .as_ref()
            .and_then(|v| v.get(layer_idx).copied())
            .unwrap_or(1.0)
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        if self.moe_num_experts <= 1 {
            return false;
        }
        if let Some(layers) = &self.moe_layers_enum {
            return layers.contains(&layer_idx);
        }
        layer_idx >= self.first_k_dense_replace
    }

    pub fn expert_intermediate_size(&self) -> usize {
        self.moe_intermediate_size.unwrap_or(self.intermediate_size)
    }

    pub fn shared_intermediate_size(&self) -> usize {
        self.share_expert_dim
            .unwrap_or_else(|| self.expert_intermediate_size() * self.moe_num_shared_experts)
    }

    pub fn swiglu_limit_for_layer(&self, layer_idx: usize) -> Option<f64> {
        self.swiglu_limits
            .as_ref()
            .and_then(|l| l.get(layer_idx))
            .filter(|&v| v > 0.0)
    }

    pub fn swiglu_limit_shared_for_layer(&self, layer_idx: usize) -> Option<f64> {
        self.swiglu_limits_shared
            .as_ref()
            .and_then(|l| l.get(layer_idx))
            .filter(|&v| v > 0.0)
    }
}
