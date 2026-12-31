//! Domyn Edge (`DomynEdgeForCausalLM`): sliding layers with RoPE and small heads beside full ones with neither, a q norm
//! without a weight, and every norm of a sandwich.

use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{
        DecoderSpec, ModuleNames, NormKind, NormNames, QkNorm, RopeKind, RopeParameters, RopeShape,
    },
    layers::Activation,
};

const ROTATED: &str = "rope";
const DEFAULT_THETA: f32 = 10_000.;

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct DomynEdgeConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    /// Each layer's.
    pub head_sizes: Vec<usize>,
    /// `rope` or `nope`: the rotated layers are the sliding ones.
    pub position_layers: Vec<String>,
    /// Counts the current token.
    pub sliding_window: Option<usize>,
    /// `[left, right]` for each layer without the current token, -1 for no window; read without a `sliding_window`.
    pub window_sizes: Option<Vec<Vec<i64>>>,
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: Option<f32>,
    pub rope_parameters: Option<RopeParameters>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl DomynEdgeConfig {
    fn rotated(&self, layer: usize) -> bool {
        self.position_layers[layer] == ROTATED
    }

    /// The head size the rotated layers share, or the others.
    fn head_size(&self, rotated: bool) -> Result<usize> {
        let mut sizes = (0..self.num_hidden_layers)
            .filter(|&layer| self.rotated(layer) == rotated)
            .map(|layer| self.head_sizes[layer]);
        match sizes.next() {
            Some(size) if sizes.all(|other| other == size) => Ok(size),
            Some(_) => inference_tensor::bail!(
                "Domyn Edge has one head size for its sliding layers and one for the others"
            ),
            None => inference_tensor::bail!("Domyn Edge has both sliding and full layers"),
        }
    }

    fn window(&self) -> Result<usize> {
        if let Some(window) = self.sliding_window {
            return Ok(window);
        }
        let left = self.window_sizes.iter().flatten().enumerate();
        left.filter(|&(layer, _)| layer < self.num_hidden_layers && self.rotated(layer))
            .find_map(|(_, window)| usize::try_from(*window.first()?).ok())
            .map(|left| left + 1)
            .ok_or_else(|| inference_tensor::Error::msg("Domyn Edge needs a `sliding_window`"))
    }

    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        let layers = self.num_hidden_layers;
        for (name, len) in [
            ("position_layers", self.position_layers.len()),
            ("head_sizes", self.head_sizes.len()),
        ] {
            if len != layers {
                inference_tensor::bail!("`{name}` has {len} entries for {layers} layers");
            }
        }
        let (head_dim, local_head_dim) = (self.head_size(false)?, self.head_size(true)?);
        let window = self.window()?;
        let theta = self.rope_theta.unwrap_or(DEFAULT_THETA);
        let local_rope = RopeParameters::kind(
            self.rope_parameters.as_ref(),
            RopeShape {
                theta,
                head_dim: local_head_dim,
                max_position_embeddings: self.max_position_embeddings,
            },
        )?;
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads,
            head_dim,
            local_head_dim: Some(local_head_dim),
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            // no full layer rotates
            rope: RopeKind::Default { theta },
            local_rope: Some(local_rope),
            no_rope_layers: (0..layers).filter(|&layer| !self.rotated(layer)).collect(),
            max_position_embeddings: self.max_position_embeddings,
            qk_norm: Some(QkNorm::BEFORE_ROPE),
            q_norm_kind: Some(NormKind::RmsNoWeight),
            layer_windows: (0..layers)
                .map(|layer| self.rotated(layer).then_some(window))
                .collect(),
            norm_names: NormNames {
                input: Some("pre_attention_norm"),
                post_attn: Some("post_attention_norm"),
                pre_ffn: Some("pre_feedforward_norm"),
                post_ffn: Some("post_feedforward_norm"),
                last: "norm",
            },
            module_names: ModuleNames {
                self_attn: "attention",
                ffn: "feedforward",
                ..ModuleNames::HF
            },
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        })
    }
}
