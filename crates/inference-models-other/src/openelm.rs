use inference_nn::{
    decoder::{DecoderSpec, MlpKind, ModuleNames, NormKind, NormNames, QkNorm, RopeKind},
    layers::Activation,
    moe::ExpertProjNames,
};
use inference_quant::{QuantizedConfig, ShardedVarBuilder};
use inference_tensor::Result;
use serde::Deserialize;

fn default_ffn_dim_divisor() -> usize {
    256
}
fn default_true() -> bool {
    true
}
fn default_max_context_length() -> usize {
    2048
}
fn default_rope_freq_constant() -> f32 {
    10_000.0
}
fn default_rms_norm_eps() -> f64 {
    1e-6
}
fn default_activation_fn_name() -> String {
    "swish".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpenElmConfig {
    pub vocab_size: usize,
    pub model_dim: usize,
    pub head_dim: usize,
    pub num_transformer_layers: usize,
    pub num_query_heads: Vec<usize>,
    pub num_kv_heads: Vec<usize>,
    #[serde(default)]
    pub ffn_multipliers: Vec<f64>,
    #[serde(default)]
    pub ffn_intermediate_sizes: Option<Vec<usize>>,
    #[serde(default = "default_ffn_dim_divisor")]
    pub ffn_dim_divisor: usize,
    #[serde(default = "default_true")]
    pub ffn_with_glu: bool,
    #[serde(default = "default_true")]
    pub normalize_qk_projections: bool,
    #[serde(default = "default_true")]
    pub share_input_output_layers: bool,
    #[serde(default = "default_max_context_length")]
    pub max_context_length: usize,
    #[serde(default = "default_rope_freq_constant")]
    pub rope_freq_constant: f32,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_activation_fn_name")]
    pub activation_fn_name: String,
    pub quantization_config: Option<QuantizedConfig>,
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn make_divisible(mult: f64, model_dim: usize, divisor: usize) -> usize {
    let v = mult * model_dim as f64;
    let d = divisor as f64;
    let new_v = ((((v + d / 2.0) / d).floor() as usize) * divisor).max(divisor);
    if (new_v as f64) < 0.9 * v {
        new_v + divisor
    } else {
        new_v
    }
}

impl OpenElmConfig {
    pub fn place(
        &self,
        mut spec: DecoderSpec,
        vb: ShardedVarBuilder,
    ) -> (DecoderSpec, ShardedVarBuilder) {
        if vb.weight_source().is_some() {
            // llama.cpp splits `ffn.proj_1` into `ffn_gate` and `ffn_up`
            spec.mlp = MlpKind::Gated;
            spec.module_names.mlp = ExpertProjNames::DEFAULT;
        }
        (spec, vb)
    }

    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        let inters = match &self.ffn_intermediate_sizes {
            Some(sizes) => sizes.clone(),
            None => self
                .ffn_multipliers
                .iter()
                .map(|&m| make_divisible(m, self.model_dim, self.ffn_dim_divisor))
                .collect(),
        };
        if self.num_query_heads.len() != self.num_transformer_layers
            || self.num_kv_heads.len() != self.num_transformer_layers
            || inters.len() != self.num_transformer_layers
        {
            inference_tensor::bail!(
                "OpenELM per-layer arrays must match num_transformer_layers ({})",
                self.num_transformer_layers
            );
        }
        let hidden_act = match self.activation_fn_name.as_str() {
            "swish" | "silu" => Activation::Silu,
            "gelu" => Activation::Gelu,
            "gelu_pytorch_tanh" => Activation::GeluPytorchTanh,
            "relu" => Activation::Relu,
            other => inference_tensor::bail!("unsupported OpenELM activation `{other}`"),
        };
        let max_heads = self.num_query_heads.iter().copied().max().unwrap_or(1);
        let max_kv_heads = self.num_kv_heads.iter().copied().max().unwrap_or(1);
        let max_inter = inters.iter().copied().max().unwrap_or(1);
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.model_dim,
            intermediate_size: max_inter,
            layer_intermediate_sizes: inters,
            num_heads: max_heads,
            num_kv_heads: max_kv_heads,
            layer_heads: self.num_query_heads.clone(),
            layer_kv_heads: self.num_kv_heads.clone(),
            head_dim: self.head_dim,
            hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope: RopeKind::Default {
                theta: self.rope_freq_constant,
            },
            max_position_embeddings: self.max_context_length,
            qk_norm: self.normalize_qk_projections.then_some(QkNorm::BEFORE_ROPE),
            layer_windows: vec![None; self.num_transformer_layers],
            tie_word_embeddings: self.share_input_output_layers,
            quantization_config: self.quantization_config.clone(),
            norm: NormKind::Rms,
            norm_names: NormNames {
                input: Some("attn_norm"),
                pre_ffn: Some("ffn_norm"),
                post_attn: None,
                post_ffn: None,
                last: "norm",
            },
            module_names: ModuleNames {
                model: "transformer",
                embed_tokens: "token_embeddings",
                layers: "layers",
                self_attn: "attn",
                qkv_proj: "qkv_proj",
                ffn: "ffn",
                mlp: ExpertProjNames {
                    gate: "proj_1",
                    up: "proj_1",
                    down: "proj_2",
                },
            },
            o_proj_name: Some("out_proj"),
            fused_qkv: true,
            mlp: MlpKind::MergedGateUp,
            ..DecoderSpec::default()
        })
    }
}
