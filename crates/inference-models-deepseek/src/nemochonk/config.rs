//! NemoChonk's `params.json`, Mistral's own config format.

use inference_quant::{Mxfp4TensorNames, QuantizedConfig};
use inference_tensor::{DType, Result};
use serde::Serialize;

use crate::dsa::DsaConfig;
use crate::gdn::GdpConfig;
use crate::layers::Activation;
use crate::ops::{MoeRouterScoreFunction, MoeRouterSelectedWeight, MoeRouterTopKConfig};
use crate::serde_default_fn;

/// The MTP layer's tensors sit under this, its norms and projection beside it.
pub const MTP_LAYER: &str = "mtp_layers.0";
/// The decay of a state is held as f32 whatever the model's dtype.
pub const STATE_DTYPE: DType = DType::F32;

const RECURRENT: char = 'M';
const ATTENTION: char = '*';
const DENSE: char = '-';
const EXPERTS: char = 'E';
const SQUARED_RELU: &str = "squared_relu";
const MAMBA2_GATE: &str = "mamba2";
const SOFTPLUS: &str = "softplus";
const NORMALIZED_SIGMOID: &str = "NORMALIZED_SIGMOID";
const SIGMOID: &str = "SIGMOID";
const LOGIT_SPACE: &str = "logit";
const SCORE_SPACE: &str = "score";
const MEGATRON_NORMS: &str = "megatron";
const PATCH_MERGE: &str = "patch_merge";
const ROUTER_NORM_MIN: f32 = 1e-9;

serde_default_fn!(f64, default_norm_eps, 1e-5);
serde_default_fn!(f64, default_dsa_norm_eps, 1e-6);
serde_default_fn!(usize, default_max_positions, 1_048_576);
serde_default_fn!(usize, default_one, 1);
serde_default_fn!(usize, default_channels, 3);
serde_default_fn!(f64, default_rope_theta, 10_000.0);
serde_default_fn!(String, default_ffn_type, SQUARED_RELU.to_string());
serde_default_fn!(String, default_gate, MAMBA2_GATE.to_string());
serde_default_fn!(String, default_decay, SOFTPLUS.to_string());
serde_default_fn!(String, default_renorm, NORMALIZED_SIGMOID.to_string());
serde_default_fn!(String, default_bias_space, SCORE_SPACE.to_string());

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct IndexerParams {
    pub topk: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    #[serde(default)]
    pub rope_head_dim: usize,
    #[serde(default = "default_dsa_norm_eps")]
    pub norm_eps: f64,
}

impl IndexerParams {
    pub fn dsa(&self) -> DsaConfig {
        DsaConfig {
            index_n_heads: self.n_heads,
            index_head_dim: self.head_dim,
            index_topk: self.topk,
            norm_eps: self.norm_eps,
            ..DsaConfig::DEEPSEEK
        }
    }
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct MoeParams {
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub expert_hidden_dim: usize,
    #[serde(default = "default_one")]
    pub num_shared_experts: usize,
    pub expert_latent_dim: usize,
    pub routed_scale: f32,
    #[serde(default = "default_renorm")]
    pub renorm_strategy: String,
    #[serde(default = "default_bias_space")]
    pub router_bias_space: String,
}

impl MoeParams {
    /// Experts are picked by a biased score or logit and weighed by their unbiased scores.
    pub fn router(&self) -> MoeRouterTopKConfig {
        let (score_function, selected_weight) = if self.router_bias_space == LOGIT_SPACE {
            (
                MoeRouterScoreFunction::Raw,
                MoeRouterSelectedWeight::Sigmoid,
            )
        } else {
            (
                MoeRouterScoreFunction::Sigmoid,
                MoeRouterSelectedWeight::Score,
            )
        };
        MoeRouterTopKConfig {
            top_k: self.num_experts_per_tok,
            score_function,
            selected_weight,
            renormalize: self.renorm_strategy == NORMALIZED_SIGMOID,
            norm_min: ROUTER_NORM_MIN,
            output_scale: self.routed_scale,
            logit_clip: None,
        }
    }

    pub fn shared_hidden_dim(&self) -> usize {
        self.expert_hidden_dim * self.num_shared_experts
    }
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct DecayParams {
    #[serde(default = "default_decay")]
    pub activation: String,
    #[serde(default)]
    pub lower_bound: Option<f64>,
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct GdpParams {
    pub n_qk_heads: usize,
    pub n_v_heads: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    pub conv_kernel_size: usize,
    #[serde(default = "default_gate")]
    pub output_gate: String,
    pub decay: DecayParams,
    pub num_householder: usize,
    /// Set for a GGUF, whose k, v and beta hold the heads of one update together.
    #[serde(default)]
    pub updates_outermost: bool,
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct Retention {
    pub max_forget: f64,
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct WideResidual {
    pub num_residuals: usize,
    pub retention: Retention,
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct ResidualParams {
    pub wide_residual: WideResidual,
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct MtpParams {
    pub n_layers: usize,
    /// How many tokens the layer was trained to draft in a chain.
    #[serde(default = "default_one")]
    pub depth: usize,
    #[serde(default)]
    pub norm_strategy: Option<String>,
    #[serde(default)]
    pub is_moe: bool,
    pub dsa: IndexerParams,
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct VisionParams {
    pub image_token_id: u32,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_channels")]
    pub num_channels: usize,
    pub max_image_size: usize,
    pub patch_size: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    pub spatial_merge_size: usize,
    #[serde(default)]
    pub adapter_bias: bool,
    /// Only the published tower's own shape is supported: patches merged behind a norm.
    pub mm_projector_id: String,
    #[serde(default)]
    pub add_pre_mm_projector_layer_norm: bool,
}

/// How Mistral's converter packed the checkpoint.
#[derive(Debug, Clone, Default, inference_json::FromJson, Serialize)]
pub struct Converted {
    #[serde(default, rename = "PackMxfp4RoutedExperts")]
    pub mxfp4_experts: bool,
}

#[derive(Debug, Clone, inference_json::FromJson, Serialize)]
pub struct Config {
    pub dim: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f64,
    pub vocab_size: usize,
    #[serde(default)]
    pub tied_embeddings: bool,
    #[serde(default = "default_max_positions")]
    pub max_position_embeddings: usize,
    pub dsa: IndexerParams,
    pub moe: MoeParams,
    #[serde(default)]
    pub mtp: Option<MtpParams>,
    /// One character a sublayer: `M` recurrent, `*` attention, each with `-` (dense), `E` (experts) or nothing after it.
    pub hybrid_layer_pattern: String,
    #[serde(default = "default_ffn_type")]
    pub ffn_type: String,
    #[serde(default)]
    pub squared_relu_tanh_clamp_scale: Option<f64>,
    pub gdp: GdpParams,
    pub residual: ResidualParams,
    #[serde(default)]
    pub vision_encoder: Option<VisionParams>,
    #[serde(default)]
    pub converted: Converted,
    #[serde(default, rename = "_inference_mtp")]
    pub drafting: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfnKind {
    Dense,
    Moe,
}

/// A mixer and the feed-forward after it, with the checkpoint's index of each: experts are kept under their mixer's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub mixer: usize,
    pub recurrent: bool,
    pub ffn: Option<(usize, FfnKind)>,
}

impl Config {
    pub fn from_json(json: &str) -> Result<Self> {
        let mut cfg: Self =
            inference_json::from_str(json).map_err(inference_tensor::Error::wrap)?;
        cfg.check()?;
        if cfg.converted.mxfp4_experts && cfg.quantization_config.is_none() {
            // the other layers are published in BF16, which an FP8 config reads as it is
            cfg.quantization_config = Some(QuantizedConfig::Fp8 {
                weight_block_size: None,
                activation_scheme: None,
                fmt: None,
                modules_to_not_convert: Vec::new(),
                mxfp4_experts: Some(Mxfp4TensorNames::SCALED_WEIGHT),
            });
        }
        Ok(cfg)
    }

    fn check(&self) -> Result<()> {
        let (gdp, moe) = (&self.gdp, &self.moe);
        if gdp.n_qk_heads != gdp.n_v_heads {
            inference_tensor::bail!(
                "NemoChonk with {} q/k heads and {} v heads",
                gdp.n_qk_heads,
                gdp.n_v_heads
            );
        }
        if gdp.output_gate != MAMBA2_GATE || gdp.decay.activation != SOFTPLUS {
            inference_tensor::bail!(
                "unsupported NemoChonk recurrent gate `{}` or decay `{}`",
                gdp.output_gate,
                gdp.decay.activation
            );
        }
        if gdp.num_householder == 0 || self.residual.wide_residual.num_residuals == 0 {
            inference_tensor::bail!("NemoChonk needs an update per token and a residual stream");
        }
        if self.ffn_type != SQUARED_RELU {
            inference_tensor::bail!("unsupported NemoChonk ffn_type `{}`", self.ffn_type);
        }
        if ![NORMALIZED_SIGMOID, SIGMOID].contains(&moe.renorm_strategy.as_str())
            || ![SCORE_SPACE, LOGIT_SPACE].contains(&moe.router_bias_space.as_str())
        {
            inference_tensor::bail!(
                "unsupported NemoChonk routing: `{}`, bias in `{}` space",
                moe.renorm_strategy,
                moe.router_bias_space
            );
        }
        if self.dsa.rope_head_dim != 0 {
            inference_tensor::bail!("NemoChonk's indexer with rotary positions is unsupported");
        }
        if let Some(mtp) = &self.mtp
            && self.drafting
            && (mtp.n_layers != 1
                || !mtp.is_moe
                || mtp
                    .norm_strategy
                    .as_ref()
                    .is_some_and(|norms| norms != MEGATRON_NORMS))
        {
            inference_tensor::bail!("NemoChonk's MTP head is one expert layer with Megatron norms");
        }
        if let Some(vision) = &self.vision_encoder
            && (vision.mm_projector_id != PATCH_MERGE || !vision.add_pre_mm_projector_layer_norm)
        {
            inference_tensor::bail!(
                "unsupported NemoChonk image projector `{}`",
                vision.mm_projector_id
            );
        }
        self.blocks().map(|_| ())
    }

    /// The decoder's blocks as the layer pattern spells them.
    pub fn blocks(&self) -> Result<Vec<Block>> {
        let mut blocks: Vec<Block> = Vec::new();
        for (idx, kind) in self.hybrid_layer_pattern.chars().enumerate() {
            match (kind, blocks.last_mut()) {
                (RECURRENT | ATTENTION, _) => blocks.push(Block {
                    mixer: idx,
                    recurrent: kind == RECURRENT,
                    ffn: None,
                }),
                (DENSE, Some(block @ Block { ffn: None, .. })) => {
                    block.ffn = Some((idx, FfnKind::Dense));
                }
                (EXPERTS, Some(block @ Block { ffn: None, .. })) => {
                    block.ffn = Some((block.mixer, FfnKind::Moe));
                }
                _ => inference_tensor::bail!(
                    "invalid NemoChonk layer pattern `{}`",
                    self.hybrid_layer_pattern
                ),
            }
        }
        if blocks.is_empty() {
            inference_tensor::bail!("NemoChonk without layers");
        }
        Ok(blocks)
    }

    pub fn mtp_layers(&self) -> usize {
        usize::from(self.drafting && self.mtp.is_some())
    }

    pub fn streams(&self) -> usize {
        self.residual.wide_residual.num_residuals
    }

    pub fn activation(&self) -> Activation {
        match self.squared_relu_tanh_clamp_scale {
            Some(cap) => Activation::SoftcapRelu2(cap),
            None => Activation::Relu2,
        }
    }

    pub fn gdp(&self) -> GdpConfig {
        let gdp = &self.gdp;
        GdpConfig {
            hidden_size: self.dim,
            heads: gdp.n_qk_heads,
            k_head_dim: gdp.qk_head_dim,
            v_head_dim: gdp.v_head_dim,
            conv_kernel: gdp.conv_kernel_size,
            householder: gdp.num_householder,
            updates_outermost: gdp.updates_outermost,
            decay_lower_bound: gdp.decay.lower_bound,
            norm_eps: self.norm_eps,
            quantization_config: self.quantization_config.clone(),
        }
    }

    /// Which layers of the paged pool hold K/V: the attention blocks and the MTP layer.
    pub fn paged_layers(&self) -> Result<Vec<bool>> {
        let blocks = self.blocks()?;
        let mtp = std::iter::repeat_n(true, self.mtp_layers());
        Ok(blocks.iter().map(|b| !b.recurrent).chain(mtp).collect())
    }

    /// The bytes of one sequence's recurrent states, the conv windows in `dtype`.
    pub fn recurrent_state_bytes(&self, dtype: DType) -> Result<usize> {
        let gdp = self.gdp();
        let layer = gdp.conv_dim() * gdp.conv_kernel * dtype.size_in_bytes()
            + gdp.state_elems() * STATE_DTYPE.size_in_bytes();
        Ok(self.blocks()?.iter().filter(|b| b.recurrent).count() * layer)
    }
}
