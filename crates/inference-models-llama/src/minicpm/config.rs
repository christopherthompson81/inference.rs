use inference_quant::QuantizedConfig;
use serde::Serialize;

use crate::serde_default_fn;

serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(f64, default_rope_theta, 10_000.0);
serde_default_fn!(f64, default_scale_emb, 1.0);
serde_default_fn!(f64, default_scale_depth, 1.0);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct MiniCpmRopeScaling {
    #[serde(default, alias = "rope_type", alias = "type")]
    pub rope_type: Option<String>,
    #[serde(default)]
    pub short_factor: Option<Vec<f64>>,
    #[serde(default)]
    pub long_factor: Option<Vec<f64>>,
    #[serde(default)]
    pub original_max_position_embeddings: Option<usize>,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct MiniCpmConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub head_dim: Option<usize>,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,

    // muP scalars
    #[serde(default = "default_scale_emb")]
    pub scale_emb: f64,
    #[serde(default = "default_scale_depth")]
    pub scale_depth: f64,
    #[serde(default)]
    pub dim_model_base: Option<f64>,

    // Optional LongRoPE factors
    #[serde(default)]
    pub rope_scaling: Option<MiniCpmRopeScaling>,

    // MiniCPM3 MLA fields
    #[serde(default)]
    pub q_lora_rank: Option<usize>,
    #[serde(default)]
    pub kv_lora_rank: Option<usize>,
    #[serde(default)]
    pub qk_nope_head_dim: Option<usize>,
    #[serde(default)]
    pub qk_rope_head_dim: Option<usize>,
    #[serde(default)]
    pub v_head_dim: Option<usize>,

    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl MiniCpmConfig {
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// Residual branch scale: `scale_depth / sqrt(num_hidden_layers)`.
    pub fn residual_scale(&self) -> f64 {
        let n = f64::from(u32::try_from(self.num_hidden_layers.max(1)).unwrap_or(1));
        self.scale_depth / n.sqrt()
    }

    /// Logit scale: `dim_model_base / hidden_size` when `dim_model_base` is set, else `1.0`.
    pub fn logit_scale(&self) -> f64 {
        match self.dim_model_base {
            Some(base) => {
                let h = f64::from(u32::try_from(self.hidden_size.max(1)).unwrap_or(1));
                base / h
            }
            None => 1.0,
        }
    }

    pub fn rope_factors(&self, seq_len: usize) -> Option<&[f64]> {
        let rs = self.rope_scaling.as_ref()?;
        let orig = rs
            .original_max_position_embeddings
            .unwrap_or(self.max_position_embeddings);
        if seq_len > orig {
            rs.long_factor.as_deref()
        } else {
            rs.short_factor.as_deref()
        }
    }
}
