use inference_nn::vision::qwen3_vl::VisionConfig as Qwen3VlVisionConfig;
use inference_quant::QuantizedConfig;
use serde::Serialize;

use crate::serde_default_fn;

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f64, default_rope_theta, 10_000.0);
serde_default_fn!(f64, default_routed_scaling, 1.0);
serde_default_fn!(usize, default_n_group, 8);
serde_default_fn!(usize, default_topk_group, 4);
serde_default_fn!(usize, default_layer_group_size, 4);
serde_default_fn!(usize, default_conv_kernel, 4);
serde_default_fn!(bool, default_norm_topk_prob, true);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct BailingMoeV3Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,

    // Hybrid MLA / KDA schedule
    #[serde(default = "default_layer_group_size")]
    pub layer_group_size: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    #[serde(default = "default_conv_kernel")]
    pub conv_kernel_size: usize,

    // MoE fields
    #[serde(default, alias = "n_routed_experts")]
    pub num_experts: usize,
    #[serde(default, alias = "num_experts_per_tok")]
    pub top_k: usize,
    #[serde(default, alias = "n_shared_experts")]
    pub num_shared_experts: usize,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(default = "default_routed_scaling")]
    pub routed_scaling_factor: f64,
    #[serde(default = "default_norm_topk_prob")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_n_group")]
    pub n_group: usize,
    #[serde(default = "default_topk_group")]
    pub topk_group: usize,
    #[serde(default)]
    pub num_nextn_predict_layers: usize,

    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl BailingMoeV3Config {
    /// Every `layer_group_size`-th layer and the final layer use gated MLA full attention;
    /// the remaining layers use Kimi Delta Attention (KDA).
    pub fn is_full_attention_layer(&self, layer_idx: usize) -> bool {
        let g = self.layer_group_size.max(1);
        (layer_idx + 1).is_multiple_of(g) || layer_idx + 1 == self.num_hidden_layers
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        self.num_experts > 1 && layer_idx >= self.first_k_dense_replace
    }

    pub fn expert_intermediate_size(&self) -> usize {
        self.moe_intermediate_size.unwrap_or(self.intermediate_size)
    }
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct BailingMoeV3VlConfig {
    pub image_token_id: u32,
    pub vision_config: Qwen3VlVisionConfig,
    pub text_config: BailingMoeV3Config,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl BailingMoeV3VlConfig {
    pub fn propagate_quantization_config(&mut self) {
        if self.text_config.quantization_config.is_none() && self.quantization_config.is_some() {
            self.text_config.quantization_config = self.quantization_config.clone();
        }
    }
}
