use inference_quant::QuantizedConfig;

use crate::serde_default_fn;

serde_default_fn!(usize, default_n_mels, 128);
serde_default_fn!(f64, default_ln_eps, 1e-5);
serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(f64, default_rope_theta, 1_000_000.0);
serde_default_fn!(usize, default_conv_l_cache, 3);
serde_default_fn!(usize, default_audio_token_id, 128_000);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Lfm2AudioEncoderConfig {
    #[serde(default = "default_n_mels")]
    pub n_mels: usize,
    pub d_model: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_ln_eps")]
    pub layer_norm_eps: f64,
}

impl Lfm2AudioEncoderConfig {
    pub fn head_dim(&self) -> usize {
        self.d_model / self.num_attention_heads
    }
}

#[derive(Debug, Clone, serde::Serialize, inference_json::FromJson)]
pub struct Lfm2AudioTextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default, rename = "conv_L_cache", alias = "conv_l_cache")]
    pub conv_l_cache: usize,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl Lfm2AudioTextConfig {
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn effective_conv_k(&self) -> usize {
        if self.conv_l_cache == 0 {
            default_conv_l_cache()
        } else {
            self.conv_l_cache
        }
    }

    pub fn is_conv_layer(&self, layer_idx: usize) -> bool {
        self.layer_types
            .as_ref()
            .and_then(|t| t.get(layer_idx))
            .is_some_and(|s| s == "conv")
    }
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Lfm2DepthformerConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_codebooks: usize,
    pub codebook_size: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Lfm2AudioConfig {
    #[serde(default = "default_audio_token_id")]
    pub audio_token_id: usize,
    pub audio_config: Lfm2AudioEncoderConfig,
    #[serde(alias = "lfm_config")]
    pub text_config: Lfm2AudioTextConfig,
    #[serde(default)]
    pub depthformer_config: Option<Lfm2DepthformerConfig>,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl Lfm2AudioConfig {
    pub fn propagate_quantization_config(&mut self) {
        if self.text_config.quantization_config.is_none() && self.quantization_config.is_some() {
            self.text_config.quantization_config = self.quantization_config.clone();
        }
    }
}
