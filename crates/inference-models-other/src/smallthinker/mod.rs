//! SmallThinker: ReLU-gated experts routed by the layer's own input, before attention.

use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{
        BLOCK_SPARSE_MOE, DecoderSpec, MoeRouting, MoeSpec, RopeParameters, RopeShape, RouterSpec,
    },
    layers::Activation,
    moe::ExpertProjNames,
    serde_default_fn,
};

// the published config class's defaults
serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f32, default_rope_theta, 1e6);
serde_default_fn!(usize, default_window, 4096);
serde_default_fn!(bool, default_true, true);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct SmallThinkerConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: Option<usize>,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    pub rope_scaling: Option<RopeParameters>,
    /// 1 for a layer with positions, 0 for one without.
    pub rope_layout: Option<Vec<usize>>,
    /// 1 for a sliding layer, 0 for a full one.
    pub sliding_window_layout: Option<Vec<usize>>,
    #[serde(default = "default_window")]
    pub sliding_window_size: usize,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    pub moe_ffn_hidden_size: usize,
    pub moe_num_primary_experts: usize,
    pub moe_num_active_primary_experts: usize,
    #[serde(default)]
    pub moe_primary_router_apply_softmax: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl SmallThinkerConfig {
    /// A flag for each layer, `default` for all of them without a layout.
    fn layout(&self, layout: Option<&Vec<usize>>, default: bool) -> Result<Vec<bool>> {
        match layout {
            None => Ok(vec![default; self.num_hidden_layers]),
            Some(flags) if flags.len() == self.num_hidden_layers => {
                Ok(flags.iter().map(|&flag| flag != 0).collect())
            }
            Some(flags) => inference_tensor::bail!(
                "SmallThinker's layouts need an entry for each of {} layers, not {}",
                self.num_hidden_layers,
                flags.len()
            ),
        }
    }

    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        let head_dim = self
            .head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads);
        let rotates = self.layout(self.rope_layout.as_ref(), true)?;
        let slides = self.layout(self.sliding_window_layout.as_ref(), false)?;
        let k = self.moe_num_active_primary_experts;
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.moe_ffn_hidden_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads,
            head_dim,
            hidden_act: Activation::Relu,
            rms_norm_eps: self.rms_norm_eps,
            rope: RopeParameters::kind(
                self.rope_scaling.as_ref(),
                RopeShape {
                    theta: self.rope_theta,
                    head_dim,
                    max_position_embeddings: self.max_position_embeddings,
                },
            )?,
            max_position_embeddings: self.max_position_embeddings,
            no_rope_layers: (0..self.num_hidden_layers)
                .filter(|&layer| !rotates[layer])
                .collect(),
            layer_windows: slides
                .into_iter()
                .map(|slides| slides.then_some(self.sliding_window_size))
                .collect(),
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            moe: Some(MoeSpec {
                num_experts: self.moe_num_primary_experts,
                intermediate_size: self.moe_ffn_hidden_size,
                routing: match self.moe_primary_router_apply_softmax {
                    true => MoeRouting::TopK {
                        k,
                        renormalize: true,
                    },
                    false => MoeRouting::SigmoidTopK {
                        k,
                        renormalize: true,
                    },
                },
                quantized_router: false,
                expert_names: ExpertProjNames::BARE,
                name: BLOCK_SPARSE_MOE,
                dense_layers: Vec::new(),
                cuda_decode_graphs: true,
                shared_expert: None,
            }),
            router: RouterSpec {
                name: "primary_router",
                reads_layer_input: true,
                ..Default::default()
            },
            ..Default::default()
        })
    }
}
