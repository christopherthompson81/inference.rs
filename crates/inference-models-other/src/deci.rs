use inference_nn::{
    decoder::{DecoderSpec, MlpKind, ModuleNames, NormKind, NormNames, RopeKind},
    layers::{Activation, Llama3RopeConfig, Llama3RopeType},
};
use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Deserialize;

fn default_rms_norm_eps() -> f64 {
    1e-5
}
fn default_rope_theta() -> f32 {
    10_000.0
}
fn default_hidden_act() -> Activation {
    Activation::Silu
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct DeciAttentionConfig {
    #[serde(default)]
    pub no_op: bool,
    #[serde(default)]
    pub replace_with_linear: bool,
    pub n_heads_in_group: Option<usize>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct DeciFfnConfig {
    #[serde(default)]
    pub no_op: bool,
    #[serde(default)]
    pub replace_with_linear: bool,
    pub ffn_mult: Option<f64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct DeciBlockConfig {
    #[serde(default)]
    pub attention: DeciAttentionConfig,
    #[serde(default)]
    pub ffn: DeciFfnConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DeciRopeScaling {
    #[serde(alias = "type", default)]
    pub rope_type: Option<String>,
    #[serde(default = "default_rope_factor")]
    pub factor: f32,
    pub low_freq_factor: Option<f32>,
    pub high_freq_factor: Option<f32>,
    pub original_max_position_embeddings: Option<usize>,
}

fn default_rope_factor() -> f32 {
    1.0
}

impl DeciRopeScaling {
    fn to_llama3(&self) -> Option<Llama3RopeConfig> {
        let rope_type = match self.rope_type.as_deref() {
            Some("llama3") => Llama3RopeType::Llama3,
            Some("linear") => Llama3RopeType::Linear,
            _ => return None,
        };
        Some(Llama3RopeConfig {
            factor: self.factor,
            low_freq_factor: self.low_freq_factor,
            high_freq_factor: self.high_freq_factor,
            original_max_position_embeddings: self.original_max_position_embeddings,
            rope_type,
        })
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct DeciConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: Option<usize>,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: Option<usize>,
    pub num_key_value_heads_per_layer: Option<Vec<usize>>,
    pub block_configs: Option<Vec<DeciBlockConfig>>,
    pub layer_heads: Option<Vec<usize>>,
    pub layer_kv_heads: Option<Vec<usize>>,
    pub layer_intermediate_sizes: Option<Vec<usize>>,
    pub head_dim: Option<usize>,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    pub rope_scaling: Option<DeciRopeScaling>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub mlp_bias: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn ffn_dim_from_mult(mult: f64, hidden_size: usize) -> usize {
    let n = (2.0 * mult * hidden_size as f64 / 3.0) as usize;
    if n.is_multiple_of(256) {
        n
    } else {
        n + 256 - (n % 256)
    }
}

impl DeciConfig {
    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        let head_dim = self
            .head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads);
        let (layer_heads, layer_kv_heads, layer_intermediate_sizes) = if let (
            Some(heads),
            Some(kv),
            Some(ffn),
        ) = (
            &self.layer_heads,
            &self.layer_kv_heads,
            &self.layer_intermediate_sizes,
        ) {
            (heads.clone(), kv.clone(), ffn.clone())
        } else if let Some(blocks) = &self.block_configs {
            if blocks.len() != self.num_hidden_layers {
                inference_tensor::bail!(
                    "DeciLM block_configs length ({}) != num_hidden_layers ({})",
                    blocks.len(),
                    self.num_hidden_layers
                );
            }
            let mut heads = Vec::with_capacity(self.num_hidden_layers);
            let mut kv = Vec::with_capacity(self.num_hidden_layers);
            let mut ffn = Vec::with_capacity(self.num_hidden_layers);
            for b in blocks {
                let h = if b.attention.no_op {
                    0
                } else {
                    self.num_attention_heads
                };
                let k = if b.attention.no_op || b.attention.replace_with_linear {
                    0
                } else {
                    let group = b.attention.n_heads_in_group.unwrap_or(1);
                    self.num_attention_heads / group
                };
                let inter = if b.ffn.no_op {
                    0
                } else if let Some(mult) = b.ffn.ffn_mult {
                    ffn_dim_from_mult(mult, self.hidden_size)
                } else {
                    self.intermediate_size.unwrap_or(0)
                };
                heads.push(h);
                kv.push(k);
                ffn.push(inter);
            }
            (heads, kv, ffn)
        } else if let Some(kv_per_layer) = &self.num_key_value_heads_per_layer {
            if kv_per_layer.len() != self.num_hidden_layers {
                inference_tensor::bail!(
                    "DeciLM num_key_value_heads_per_layer length ({}) != num_hidden_layers ({})",
                    kv_per_layer.len(),
                    self.num_hidden_layers
                );
            }
            (
                vec![self.num_attention_heads; self.num_hidden_layers],
                kv_per_layer.clone(),
                vec![self.intermediate_size.unwrap_or(0); self.num_hidden_layers],
            )
        } else {
            let kv = self.num_key_value_heads.unwrap_or(self.num_attention_heads);
            (
                vec![self.num_attention_heads; self.num_hidden_layers],
                vec![kv; self.num_hidden_layers],
                vec![self.intermediate_size.unwrap_or(0); self.num_hidden_layers],
            )
        };
        let max_heads = layer_heads
            .iter()
            .copied()
            .max()
            .unwrap_or(self.num_attention_heads);
        let max_kv_heads = layer_kv_heads.iter().copied().max().unwrap_or(1).max(1);
        let max_inter = layer_intermediate_sizes.iter().copied().max().unwrap_or(0);
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: max_inter,
            layer_intermediate_sizes,
            num_heads: max_heads,
            num_kv_heads: max_kv_heads,
            layer_heads,
            layer_kv_heads,
            head_dim,
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope: RopeKind::Llama3 {
                theta: self.rope_theta,
                scaling: self
                    .rope_scaling
                    .as_ref()
                    .and_then(DeciRopeScaling::to_llama3),
            },
            max_position_embeddings: self.max_position_embeddings,
            qkv_bias: self.attention_bias,
            o_bias: self.attention_bias,
            mlp_bias: self.mlp_bias,
            linear_attn_name: Some("linear_attn"),
            layer_windows: vec![None; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            norm: NormKind::Rms,
            norm_names: NormNames::PRE,
            module_names: ModuleNames::HF,
            mlp: MlpKind::Gated,
            ..DecoderSpec::default()
        })
    }
}
