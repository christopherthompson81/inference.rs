use inference_quant::QuantizedConfig;
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{
        DecoderSpec, MoeRouting, MoeSpec, MtpPlace, MtpSpec, RopeKind, RopeParameters, RopeShape,
        SelectionBias, SinkSpec,
    },
    layers::Activation,
    moe::ExpertProjNames,
    serde_default_fn,
};

// the MTP layers of every published checkpoint; only V2.6's config counts them
const PUBLISHED_MTP_LAYERS: usize = 3;
const FUSED_QKV: &str = "fused_qkv";

serde_default_fn!(f32, default_partial_rotary_factor, 1.0);
serde_default_fn!(bool, default_true, true);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct MimoV2Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub v_head_dim: Option<usize>,
    pub swa_num_attention_heads: Option<usize>,
    pub swa_num_key_value_heads: Option<usize>,
    pub swa_head_dim: Option<usize>,
    pub swa_v_head_dim: Option<usize>,
    /// One entry a layer: 1 attends over the sliding window.
    pub hybrid_layer_pattern: Vec<usize>,
    pub sliding_window: Option<usize>,
    pub sliding_window_size: Option<usize>,
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f32,
    pub rope_theta: f32,
    pub swa_rope_theta: Option<f32>,
    #[serde(alias = "rope_parameters")]
    pub rope_scaling: Option<RopeParameters>,
    pub attention_value_scale: Option<f64>,
    #[serde(default)]
    pub attention_bias: bool,
    /// `fused_qkv` from V2.5 on, which has one `qkv_proj`.
    pub attention_projection_layout: Option<String>,
    #[serde(default)]
    pub add_full_attention_sink_bias: bool,
    #[serde(default = "default_true")]
    pub add_swa_attention_sink_bias: bool,
    pub layernorm_epsilon: f64,
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub n_routed_experts: Option<usize>,
    pub num_experts_per_tok: Option<usize>,
    pub moe_intermediate_size: Option<usize>,
    /// One entry a layer: 1 routes over experts.
    pub moe_layer_freq: Option<Vec<usize>>,
    pub n_shared_experts: Option<usize>,
    pub routed_scaling_factor: Option<f32>,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    pub n_group: Option<usize>,
    pub num_nextn_predict_layers: Option<usize>,
    pub quantization_config: Option<QuantizedConfig>,
    /// Injected by the loader when `--mtp` asks for the checkpoint's MTP layers.
    #[serde(default, rename = "_inference_mtp")]
    pub mtp: bool,
}

impl MimoV2Config {
    fn rope(&self, theta: f32) -> Result<RopeKind> {
        // the sliding layers' base is theirs, whatever the parameters say
        let params = RopeParameters {
            partial_rotary_factor: Some(self.partial_rotary_factor),
            rope_theta: None,
            ..self.rope_scaling.clone().unwrap_or_default()
        };
        let shape = RopeShape {
            theta,
            head_dim: self.head_dim,
            max_position_embeddings: self.max_position_embeddings,
        };
        RopeParameters::kind(Some(&params), shape)
    }

    fn moe(&self) -> Result<Option<MoeSpec>> {
        let layers = self.num_hidden_layers;
        let (Some(num_experts), Some(pattern)) = (self.n_routed_experts, &self.moe_layer_freq)
        else {
            return Ok(None);
        };
        if pattern.len() != layers {
            inference_tensor::bail!(
                "MiMo V2's `moe_layer_freq` has {} entries for {layers} layers",
                pattern.len()
            );
        }
        if self.n_shared_experts.is_some_and(|shared| shared > 0)
            || self.n_group.is_some_and(|groups| groups > 1)
        {
            inference_tensor::bail!("MiMo V2 routes in one group, without shared experts");
        }
        let (Some(k), Some(intermediate_size)) =
            (self.num_experts_per_tok, self.moe_intermediate_size)
        else {
            inference_tensor::bail!(
                "MiMo V2's experts need `num_experts_per_tok` and `moe_intermediate_size`"
            );
        };
        Ok(Some(MoeSpec {
            num_experts,
            intermediate_size,
            routing: MoeRouting::SigmoidBiasedTopK {
                k,
                renormalize: self.norm_topk_prob,
                scale: self.routed_scaling_factor.unwrap_or(1.0),
                groups: None,
                bias: SelectionBias::InRouter,
            },
            quantized_router: false,
            expert_names: ExpertProjNames::DEFAULT,
            name: "mlp",
            dense_layers: (0..layers).filter(|&layer| pattern[layer] == 0).collect(),
            cuda_decode_graphs: true,
            shared_expert: None,
        }))
    }

    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        let layers = self.num_hidden_layers;
        if self.hybrid_layer_pattern.len() != layers {
            inference_tensor::bail!(
                "MiMo V2's `hybrid_layer_pattern` has {} entries for {layers} layers",
                self.hybrid_layer_pattern.len()
            );
        }
        let value_dim = self.v_head_dim.unwrap_or(self.head_dim);
        if self.swa_head_dim.is_some_and(|dim| dim != self.head_dim)
            || self.swa_v_head_dim.is_some_and(|dim| dim != value_dim)
        {
            inference_tensor::bail!("MiMo V2's layers need the same head sizes");
        }
        let window = self.sliding_window_size.or(self.sliding_window);
        let layer_windows = (self.hybrid_layer_pattern.iter())
            .map(|&sliding| match (sliding, window) {
                (0, _) => Ok(None),
                (_, Some(window)) => Ok(Some(window)),
                (_, None) => inference_tensor::bail!("MiMo V2's sliding layers need a window"),
            })
            .collect::<Result<Vec<_>>>()?;
        let fused_qkv = self.attention_projection_layout.as_deref() == Some(FUSED_QKV);
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads,
            local_heads: self.swa_num_attention_heads,
            local_kv_heads: self.swa_num_key_value_heads,
            head_dim: self.head_dim,
            value_dim: (value_dim != self.head_dim).then_some(value_dim),
            value_scale: self.attention_value_scale,
            sinks: Some(SinkSpec {
                name: "attention_sink_bias",
                full: self.add_full_attention_sink_bias,
                sliding: self.add_swa_attention_sink_bias,
            }),
            hidden_act: Activation::Silu,
            rms_norm_eps: self.layernorm_epsilon,
            rope: self.rope(self.rope_theta)?,
            local_rope: self
                .swa_rope_theta
                .map(|theta| self.rope(theta))
                .transpose()?,
            max_position_embeddings: self.max_position_embeddings,
            qkv_bias: self.attention_bias,
            fused_qkv,
            // the published files were saved over as many ranks as a full layer has K/V heads
            qkv_ranks: fused_qkv.then_some(self.num_key_value_heads),
            layer_windows,
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            moe: self.moe()?,
            mtp: self.mtp.then_some(MtpSpec {
                final_norm: Some("final_layernorm"),
                pre_ffn_norm: Some("pre_mlp_layernorm"),
                place: MtpPlace::Numbered("mtp.layers"),
                heads: self
                    .num_nextn_predict_layers
                    .unwrap_or(PUBLISHED_MTP_LAYERS),
                dense_block: true,
                chain_normed: false,
                reads_pre_norm: true,
                sliding: true,
                ..MtpSpec::DEEPSEEK
            }),
            ..Default::default()
        })
    }
}
