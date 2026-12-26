//! JetBrains' Mellum 2 (`MellumForCausalLM`): Qwen3-MoE's layers with a RoPE of its own for each kind of layer, and an MTP
//! layer at the checkpoint's root.

use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{
        DecoderSpec, LayerRopeParameters, MLP, MoeRouting, MoeSpec, MtpPlace, MtpSpec, QkNorm,
        RopeKind, RopeParameters, RopeShape, windows_by_type,
    },
    layers::Activation,
    moe::ExpertProjNames,
    serde_default_fn,
};

const DENSE: &str = "dense";
const FULL_ATTENTION: &str = "full_attention";
// transformers' defaults
const DEFAULT_FULL_THETA: f32 = 500_000.;
const DEFAULT_SLIDING_THETA: f32 = 10_000.;
const MTP: MtpSpec = MtpSpec {
    embedding_norm: "mtp.pre_fc_norm_embedding",
    hidden_norm: "mtp.pre_fc_norm_hidden",
    projection: "mtp.fc",
    block: "mtp.layers.0",
    final_norm: Some("mtp.norm"),
    place: MtpPlace::Root,
    ..MtpSpec::DEEPSEEK
};

serde_default_fn!(bool, default_true, true);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct MellumConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: Option<usize>,
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_parameters: Option<LayerRopeParameters>,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub layer_types: Option<Vec<String>>,
    pub sliding_window: Option<usize>,
    #[serde(default = "default_true")]
    pub use_sliding_window: bool,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub norm_topk_prob: bool,
    pub mlp_layer_types: Option<Vec<String>>,
    #[serde(default)]
    pub num_nextn_predict_layers: usize,
    pub mtp_layer_types: Option<Vec<String>>,
    pub mtp_mlp_layer_types: Option<Vec<String>>,
    pub quantization_config: Option<QuantizedConfig>,
    /// Injected by the loader when `--mtp` asks for the checkpoint's MTP layer.
    #[serde(default, rename = "_inference_mtp")]
    pub mtp: bool,
}

fn first_is(types: Option<&Vec<String>>, kind: &str) -> bool {
    types
        .and_then(|types| types.first())
        .is_some_and(|first| first == kind)
}

impl MellumConfig {
    fn mtp_spec(&self) -> Result<Option<MtpSpec>> {
        if !self.mtp {
            return Ok(None);
        }
        if self.num_nextn_predict_layers != 1 {
            inference_tensor::bail!(
                "`--mtp` runs one Mellum 2 MTP layer, and this config has {}",
                self.num_nextn_predict_layers
            );
        }
        Ok(Some(MtpSpec {
            sliding: !first_is(self.mtp_layer_types.as_ref(), FULL_ATTENTION),
            dense_block: first_is(self.mtp_mlp_layer_types.as_ref(), DENSE),
            ..MTP
        }))
    }

    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        let head_dim = self
            .head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads);
        let rope = |params: Option<&RopeParameters>, theta| -> Result<RopeKind> {
            RopeParameters::kind(
                params,
                RopeShape {
                    theta,
                    head_dim,
                    max_position_embeddings: self.max_position_embeddings,
                },
            )
        };
        let ropes = self.rope_parameters.clone().unwrap_or_default();
        let layers = self.num_hidden_layers;
        let mlp_types = self.mlp_layer_types.as_deref().unwrap_or_default();
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads,
            head_dim,
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope: rope(ropes.full_attention.as_ref(), DEFAULT_FULL_THETA)?,
            local_rope: Some(rope(
                ropes.sliding_attention.as_ref(),
                DEFAULT_SLIDING_THETA,
            )?),
            max_position_embeddings: self.max_position_embeddings,
            qkv_bias: self.attention_bias,
            o_bias: self.attention_bias,
            qk_norm: Some(QkNorm::BEFORE_ROPE),
            layer_windows: match &self.layer_types {
                Some(types) if self.use_sliding_window => {
                    windows_by_type(types, layers, self.sliding_window)?
                }
                _ => vec![None; layers],
            },
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            moe: Some(MoeSpec {
                num_experts: self.num_experts,
                intermediate_size: self.moe_intermediate_size,
                routing: MoeRouting::TopK {
                    k: self.num_experts_per_tok,
                    renormalize: self.norm_topk_prob,
                },
                quantized_router: false,
                expert_names: ExpertProjNames::DEFAULT,
                name: MLP,
                dense_layers: (0..layers)
                    .filter(|&layer| mlp_types.get(layer).is_some_and(|kind| kind == DENSE))
                    .collect(),
                cuda_decode_graphs: true,
                shared_expert: None,
            }),
            mtp: self.mtp_spec()?,
            ..Default::default()
        })
    }
}
