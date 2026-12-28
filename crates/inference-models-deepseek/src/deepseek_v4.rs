//! DeepSeek-V4 (`DeepseekV4ForCausalLM`): shared-KV MQA with sliding window + HCA/CSA
//! compressors and Lightning Indexer, manifold-constrained hyper-connections (mHC), and
//! Hash-MoE + sqrtsoftplus routed MoE with clamped SwiGLU.

use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use inference_nn::{
    amoe::AnyMoeBaseModelMixin,
    device_map::DeviceMapper,
    gdn::RecurrentBatchKind,
    kv_cache::{
        AuxiliaryRecurrent, Dsv4CsaStream, Dsv4LayerKind, Dsv4LayerState, EitherCache, HybridCache,
        HybridCacheConfig, HybridLayerCache, HybridLayerType, KvCache, RecurrentLayerConfig,
        RecurrentStateSpec,
    },
    layers::{Activation, RmsNorm, contains_tensor_or_uqff, embedding_with_legacy_tied_uqff},
    mhc::{HyperConnection, HyperHead, collapse, unweighted_rms_norm},
    model::{
        BuildOn, IsqModel, LayerSite, ModelForwardContext, NormalLoadingMetadata, NormalModel,
        OuterWeights, RunLayer, StackStream, one_by_one, unchanged,
    },
    moe::{ExpertProjNames, MoEExperts, MoEExpertsConfig},
    ops::{TopKLastDimOp, clamped_silu_mul},
    paged_attention::{
        AttentionImplementation, ModelConfigMetadata, PagedAttention, PagedAttentionInputMetadata,
        as_cached,
    },
    serde_default_fn,
    utils::{progress::NiceProgressBar, unvarbuilder::UnVarBuilder},
};
use inference_quant::{Mxfp4TensorNames, QuantMethod, QuantizedConfig, Shard, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, Module, Result, Tensor};

use crate::deepseek_v41::{Handed, Rows, SharedCompressor, V41Config};
use crate::deepseek_v41_engram::{Engram, EngramHash};

const DEFAULT_VOCAB_SIZE: usize = 129_280;
const DEFAULT_HIDDEN_SIZE: usize = 4096;
const DEFAULT_MOE_INTERMEDIATE_SIZE: usize = 2048;
const DEFAULT_NUM_HIDDEN_LAYERS: usize = 43;
const DEFAULT_NUM_ATTENTION_HEADS: usize = 64;
const DEFAULT_NUM_KEY_VALUE_HEADS: usize = 1;
const DEFAULT_HEAD_DIM: usize = 512;
const DEFAULT_Q_LORA_RANK: usize = 1024;
const DEFAULT_NUM_EXPERTS_PER_TOK: usize = 6;
const DEFAULT_N_ROUTED_EXPERTS: usize = 256;
const DEFAULT_N_SHARED_EXPERTS: usize = 1;
const DEFAULT_ROUTED_SCALING_FACTOR: f64 = 1.5;
const DEFAULT_MAX_POSITION_EMBEDDINGS: usize = 1_048_576;
const DEFAULT_ROPE_THETA: f64 = 10_000.0;
const DEFAULT_COMPRESS_ROPE_THETA: f64 = 160_000.0;
const DEFAULT_HC_MULT: usize = 4;
const DEFAULT_HC_SINKHORN_ITERS: usize = 20;
const DEFAULT_HC_EPS: f64 = 1e-6;
const DEFAULT_NUM_HASH_LAYERS: usize = 3;
const DEFAULT_SWIGLU_LIMIT: f64 = 10.0;
const DEFAULT_SLIDING_WINDOW: usize = 128;
const DEFAULT_O_GROUPS: usize = 8;
const DEFAULT_O_LORA_RANK: usize = 1024;
const DEFAULT_INDEX_N_HEADS: usize = 64;
const DEFAULT_INDEX_HEAD_DIM: usize = 128;
const DEFAULT_INDEX_TOPK: usize = 512;
const DEFAULT_RMS_NORM_EPS: f64 = 1e-6;
const DEFAULT_CSA_RATE: usize = 4;
const DEFAULT_HCA_RATE: usize = 128;
const RENORM_EPS: f64 = 1e-20;
const SOFTPLUS_THRESHOLD: f32 = 20.0;
const DEFAULT_YARN_BETA_FAST: f64 = 32.0;
const DEFAULT_YARN_BETA_SLOW: f64 = 1.0;

serde_default_fn!(usize, default_vocab_size, DEFAULT_VOCAB_SIZE);
serde_default_fn!(usize, default_hidden_size, DEFAULT_HIDDEN_SIZE);
serde_default_fn!(
    usize,
    default_moe_intermediate,
    DEFAULT_MOE_INTERMEDIATE_SIZE
);
serde_default_fn!(usize, default_num_layers, DEFAULT_NUM_HIDDEN_LAYERS);
serde_default_fn!(usize, default_num_heads, DEFAULT_NUM_ATTENTION_HEADS);
serde_default_fn!(usize, default_num_kv_heads, DEFAULT_NUM_KEY_VALUE_HEADS);
serde_default_fn!(usize, default_head_dim, DEFAULT_HEAD_DIM);
serde_default_fn!(usize, default_q_lora_rank, DEFAULT_Q_LORA_RANK);
serde_default_fn!(
    usize,
    default_num_experts_per_tok,
    DEFAULT_NUM_EXPERTS_PER_TOK
);
serde_default_fn!(usize, default_n_routed_experts, DEFAULT_N_ROUTED_EXPERTS);
serde_default_fn!(usize, default_n_shared_experts, DEFAULT_N_SHARED_EXPERTS);
serde_default_fn!(String, default_scoring_func, "sqrtsoftplus".to_string());
serde_default_fn!(bool, default_norm_topk_prob, true);
serde_default_fn!(f64, default_routed_scaling, DEFAULT_ROUTED_SCALING_FACTOR);
serde_default_fn!(usize, default_max_pos, DEFAULT_MAX_POSITION_EMBEDDINGS);
serde_default_fn!(f64, default_rope_theta, DEFAULT_ROPE_THETA);
serde_default_fn!(
    f64,
    default_compress_rope_theta,
    DEFAULT_COMPRESS_ROPE_THETA
);
serde_default_fn!(usize, default_hc_mult, DEFAULT_HC_MULT);
serde_default_fn!(usize, default_hc_sinkhorn_iters, DEFAULT_HC_SINKHORN_ITERS);
serde_default_fn!(f64, default_hc_eps, DEFAULT_HC_EPS);
serde_default_fn!(f64, default_swiglu_limit, DEFAULT_SWIGLU_LIMIT);
serde_default_fn!(usize, default_sliding_window, DEFAULT_SLIDING_WINDOW);
serde_default_fn!(usize, default_o_groups, DEFAULT_O_GROUPS);
serde_default_fn!(usize, default_o_lora_rank, DEFAULT_O_LORA_RANK);
serde_default_fn!(usize, default_index_n_heads, DEFAULT_INDEX_N_HEADS);
serde_default_fn!(usize, default_index_head_dim, DEFAULT_INDEX_HEAD_DIM);
serde_default_fn!(usize, default_index_topk, DEFAULT_INDEX_TOPK);
serde_default_fn!(f64, default_rms_norm_eps, DEFAULT_RMS_NORM_EPS);
serde_default_fn!(Activation, default_hidden_act, Activation::Silu);
serde_default_fn!(bool, default_tie_word_embeddings, false);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct DeepseekV4Config {
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_moe_intermediate", alias = "intermediate_size")]
    pub moe_intermediate_size: usize,
    #[serde(default = "default_num_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_num_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_num_kv_heads")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_q_lora_rank")]
    pub q_lora_rank: usize,
    pub qk_rope_head_dim: Option<usize>,
    pub partial_rotary_factor: Option<f64>,
    #[serde(default = "default_num_experts_per_tok")]
    pub num_experts_per_tok: usize,
    #[serde(default = "default_n_routed_experts", alias = "num_local_experts")]
    pub n_routed_experts: usize,
    #[serde(default = "default_n_shared_experts")]
    pub n_shared_experts: usize,
    #[serde(default = "default_scoring_func")]
    pub scoring_func: String,
    #[serde(default = "default_norm_topk_prob")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_routed_scaling")]
    pub routed_scaling_factor: f64,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_compress_rope_theta")]
    pub compress_rope_theta: f64,
    pub rope_parameters: Option<serde_json::Value>,
    pub rope_scaling: Option<serde_json::Value>,
    pub layer_types: Option<Vec<String>>,
    pub compress_ratios: Option<Vec<usize>>,
    pub compress_rates: Option<HashMap<String, usize>>,
    pub compress_rate_csa: Option<usize>,
    pub compress_rate_hca: Option<usize>,
    #[serde(default = "default_hc_mult")]
    pub hc_mult: usize,
    #[serde(default = "default_hc_sinkhorn_iters")]
    pub hc_sinkhorn_iters: usize,
    #[serde(default = "default_hc_eps")]
    pub hc_eps: f64,
    pub mlp_layer_types: Option<Vec<String>>,
    pub num_hash_layers: Option<usize>,
    #[serde(default = "default_swiglu_limit")]
    pub swiglu_limit: f64,
    #[serde(default = "default_sliding_window")]
    pub sliding_window: usize,
    #[serde(default = "default_o_groups")]
    pub o_groups: usize,
    #[serde(default = "default_o_lora_rank")]
    pub o_lora_rank: usize,
    #[serde(default = "default_index_n_heads")]
    pub index_n_heads: usize,
    #[serde(default = "default_index_head_dim")]
    pub index_head_dim: usize,
    #[serde(default = "default_index_topk")]
    pub index_topk: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: Activation,
    #[serde(default = "default_tie_word_embeddings")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub num_nextn_predict_layers: usize,
    #[serde(default, rename = "_inference_mtp")]
    pub mtp: bool,
    #[serde(default, rename = "_inference_mtp_checkpoint")]
    pub mtp_checkpoint: Option<String>,
    /// Where the config was read from, for what a model reads beside its weights.
    #[serde(default, rename = "_inference_checkpoint_dir")]
    pub checkpoint_dir: Option<String>,
    /// What only a V4.1 config has.
    #[serde(rename = "_v41")]
    pub v41: Option<V41Config>,
    /// The tokens a DSpark drafter in the checkpoint (`mtp.*`) drafts at once.
    pub dspark_block_size: Option<usize>,
    pub dspark_noise_token_id: Option<u32>,
    pub dspark_target_layer_ids: Option<Vec<usize>>,
    pub dspark_markov_rank: Option<usize>,
    #[serde(default)]
    pub vision_n_layers: usize,
    /// What the routed experts of an FP8 checkpoint hold: "fp4" (MXFP4) or "fp8".
    pub expert_dtype: Option<String>,
    pub quantization_config: Option<QuantizedConfig>,
}

/// Inclusive absolute token range `[start, end]` covering one `[IMAGE_START, IMAGE_END]` span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dsv4ImageSpan {
    pub start: usize,
    pub end: usize,
}

impl DeepseekV4Config {
    /// The config with `expert_dtype`, which sits beside the quantization config, made part of it.
    fn with_expert_dtype(&self) -> Result<Self> {
        let mut cfg = self.clone();
        if let Some(QuantizedConfig::Fp8 { mxfp4_experts, .. }) = &mut cfg.quantization_config {
            *mxfp4_experts = match self.expert_dtype.as_deref() {
                Some("fp4") => Some(Mxfp4TensorNames::NATIVE),
                Some("fp8") | None => None,
                Some(other) => {
                    inference_tensor::bail!("unsupported DeepSeek-V4 expert_dtype `{other}`")
                }
            };
        }
        Ok(cfg)
    }

    /// The paged K/V layers after the model's own: an MTP layer has one, a DSpark drafter keeps its window itself.
    pub fn mtp_kv_layers(&self) -> usize {
        usize::from(self.mtp && self.dspark_block_size.is_none())
    }

    pub fn has_vision(&self) -> bool {
        self.vision_n_layers > 0
    }
    pub fn qk_rope_head_dim(&self) -> usize {
        if let Some(dim) = self.qk_rope_head_dim {
            return dim;
        }
        if let Some(factor) = self.partial_rotary_factor {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                clippy::cast_precision_loss
            )]
            return (self.head_dim as f64 * factor).round() as usize;
        }
        if let Some(factor) = self.rope_sub_f64("main", "partial_rotary_factor") {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                clippy::cast_precision_loss
            )]
            return (self.head_dim as f64 * factor).round() as usize;
        }
        self.head_dim / 8
    }

    pub fn csa_rate(&self) -> usize {
        self.compress_rate_csa
            .or_else(|| {
                self.compress_rates
                    .as_ref()
                    .and_then(|m| m.get("compressed_sparse_attention").copied())
            })
            .unwrap_or(DEFAULT_CSA_RATE)
    }

    pub fn hca_rate(&self) -> usize {
        self.compress_rate_hca
            .or_else(|| {
                self.compress_rates
                    .as_ref()
                    .and_then(|m| m.get("heavily_compressed_attention").copied())
            })
            .unwrap_or(DEFAULT_HCA_RATE)
    }

    pub fn resolved_layer_kinds(&self) -> Result<Vec<Dsv4LayerKind>> {
        if self.v41.is_some() {
            return self.v41_layer_kinds();
        }
        let n = self.num_hidden_layers;
        let csa_rate = self.csa_rate();
        let hca_rate = self.hca_rate();
        if let Some(types) = &self.layer_types {
            let mut kinds = Vec::with_capacity(n);
            for t in types.iter().take(n) {
                match t.as_str() {
                    "sliding_attention" => kinds.push(Dsv4LayerKind::Sliding),
                    "compressed_sparse_attention" => {
                        kinds.push(Dsv4LayerKind::Csa {
                            compress_rate: csa_rate,
                        });
                    }
                    "heavily_compressed_attention" => {
                        kinds.push(Dsv4LayerKind::Hca {
                            compress_rate: hca_rate,
                        });
                    }
                    other => {
                        inference_tensor::bail!("unsupported DeepSeek-V4 layer_type `{other}`")
                    }
                }
            }
            if kinds.len() != n {
                inference_tensor::bail!(
                    "DeepSeek-V4 layer_types length {} != num_hidden_layers {n}",
                    kinds.len()
                );
            }
            return Ok(kinds);
        }
        if let Some(ratios) = &self.compress_ratios {
            let mut kinds = Vec::with_capacity(n);
            for &r in ratios.iter().take(n) {
                match r {
                    0 => kinds.push(Dsv4LayerKind::Sliding),
                    4 => kinds.push(Dsv4LayerKind::Csa { compress_rate: 4 }),
                    128 => kinds.push(Dsv4LayerKind::Hca { compress_rate: 128 }),
                    other => {
                        inference_tensor::bail!("unsupported DeepSeek-V4 compress_ratio {other}")
                    }
                }
            }
            if kinds.len() != n {
                inference_tensor::bail!(
                    "DeepSeek-V4 compress_ratios length {} != num_hidden_layers {n}",
                    kinds.len()
                );
            }
            return Ok(kinds);
        }
        // V4-Pro default: 2x HCA bootstrap followed by alternating HCA / CSA.
        let mut kinds = Vec::with_capacity(n);
        for i in 0..n {
            if i < 2 || (i - 2) % 2 == 0 {
                kinds.push(Dsv4LayerKind::Hca {
                    compress_rate: hca_rate,
                });
            } else {
                kinds.push(Dsv4LayerKind::Csa {
                    compress_rate: csa_rate,
                });
            }
        }
        Ok(kinds)
    }

    pub fn is_hash_layer(&self, layer_idx: usize) -> bool {
        if let Some(types) = &self.mlp_layer_types {
            return types
                .get(layer_idx)
                .is_some_and(|t| t.as_str() == "hash_moe");
        }
        layer_idx < self.num_hash_layers.unwrap_or(DEFAULT_NUM_HASH_LAYERS)
    }

    pub fn hash_layer_count(&self) -> usize {
        (0..self.num_hidden_layers)
            .filter(|&i| self.is_hash_layer(i))
            .count()
    }

    fn rope_sub(&self, key: &str) -> Option<&serde_json::Map<String, serde_json::Value>> {
        self.rope_parameters
            .as_ref()
            .and_then(|v| v.as_object())
            .and_then(|m| m.get(key))
            .and_then(|v| v.as_object())
    }

    fn rope_sub_f64(&self, sub: &str, field: &str) -> Option<f64> {
        self.rope_sub(sub)
            .and_then(|m| m.get(field))
            .and_then(serde_json::Value::as_f64)
    }

    pub(crate) fn main_rope_theta(&self) -> f64 {
        self.rope_sub_f64("main", "rope_theta")
            .unwrap_or(self.rope_theta)
    }

    pub(crate) fn compress_rope_params(&self) -> Dsv4RopeSpec {
        let map = self
            .rope_sub("compress")
            .or_else(|| self.rope_scaling.as_ref().and_then(|v| v.as_object()))
            .or_else(|| {
                let top = self.rope_parameters.as_ref()?.as_object()?;
                if top.contains_key("main") || top.contains_key("compress") {
                    None
                } else {
                    Some(top)
                }
            });
        let theta = map
            .and_then(|m| m.get("rope_theta").and_then(serde_json::Value::as_f64))
            .unwrap_or(self.compress_rope_theta);
        let rope_type = map
            .and_then(|m| {
                m.get("rope_type")
                    .or_else(|| m.get("type"))
                    .and_then(serde_json::Value::as_str)
            })
            .unwrap_or("default");
        if rope_type == "yarn" {
            let factor = map
                .and_then(|m| m.get("factor").and_then(serde_json::Value::as_f64))
                .unwrap_or(1.0);
            let orig_max = map
                .and_then(|m| {
                    m.get("original_max_position_embeddings")
                        .and_then(serde_json::Value::as_u64)
                })
                .map_or(self.max_position_embeddings, |v| {
                    usize::try_from(v).unwrap_or(usize::MAX)
                });
            let beta_fast = map
                .and_then(|m| m.get("beta_fast").and_then(serde_json::Value::as_f64))
                .unwrap_or(DEFAULT_YARN_BETA_FAST);
            let beta_slow = map
                .and_then(|m| m.get("beta_slow").and_then(serde_json::Value::as_f64))
                .unwrap_or(DEFAULT_YARN_BETA_SLOW);
            let truncate = map
                .and_then(|m| m.get("truncate").and_then(serde_json::Value::as_bool))
                .unwrap_or(true);
            // DeepSeek-V4 forces YaRN attention_factor = 1.0 unless overridden explicitly.
            let attention_factor = map
                .and_then(|m| {
                    m.get("attention_factor")
                        .and_then(serde_json::Value::as_f64)
                })
                .unwrap_or(1.0);
            Dsv4RopeSpec::Yarn {
                theta,
                factor,
                orig_max,
                beta_fast,
                beta_slow,
                truncate,
                attention_factor,
            }
        } else {
            Dsv4RopeSpec::Default { theta }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Dsv4RopeSpec {
    Default {
        theta: f64,
    },
    Yarn {
        theta: f64,
        factor: f64,
        orig_max: usize,
        beta_fast: f64,
        beta_slow: f64,
        truncate: bool,
        attention_factor: f64,
    },
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn build_inv_freq(rope_dim: usize, spec: Dsv4RopeSpec) -> (Vec<f32>, f64) {
    let half = rope_dim / 2;
    let mut inv_freq = Vec::with_capacity(half);
    match spec {
        Dsv4RopeSpec::Default { theta } => {
            for i in 0..half {
                let exp = (2 * i) as f64 / rope_dim as f64;
                inv_freq.push((1.0 / theta.powf(exp)) as f32);
            }
            (inv_freq, 1.0)
        }
        Dsv4RopeSpec::Yarn {
            theta,
            factor,
            orig_max,
            beta_fast,
            beta_slow,
            truncate,
            attention_factor,
        } => {
            let find_dim = |num_rot: f64| -> f64 {
                (rope_dim as f64 * (orig_max as f64 / (num_rot * 2.0 * std::f64::consts::PI)).ln())
                    / (2.0 * theta.ln())
            };
            let mut low = find_dim(beta_fast);
            let mut high = find_dim(beta_slow);
            if truncate {
                low = low.floor();
                high = high.ceil();
            }
            low = low.max(0.0);
            high = high.min((rope_dim - 1) as f64);
            let span = (high - low).max(0.001);
            for i in 0..half {
                let exp = (2 * i) as f64 / rope_dim as f64;
                let base_freq = theta.powf(exp);
                let extrap = 1.0 / base_freq;
                let interp = 1.0 / (factor * base_freq);
                let ramp = ((i as f64 - low) / span).clamp(0.0, 1.0);
                let mask = 1.0 - ramp;
                inv_freq.push((interp * (1.0 - mask) + extrap * mask) as f32);
            }
            (inv_freq, attention_factor)
        }
    }
}

pub(crate) struct Dsv4Rotary {
    rope_dim: usize,
    inv_freq: Tensor,
    attn_factor: f64,
}

impl Dsv4Rotary {
    pub(crate) fn new(rope_dim: usize, spec: Dsv4RopeSpec, device: &Device) -> Result<Self> {
        let (vals, attn_factor) = build_inv_freq(rope_dim, spec);
        let half = vals.len();
        let inv_freq = Tensor::from_vec(vals, (half,), device)?;
        Ok(Self {
            rope_dim,
            inv_freq,
            attn_factor,
        })
    }

    // `positions` is F32 of shape `[..., seq_len]`; returns `(cos, sin)` F32 `[..., seq_len, rope_dim/2]`.
    fn cos_sin(&self, positions: &Tensor) -> Result<(Tensor, Tensor)> {
        let freqs = positions
            .unsqueeze(D::Minus1)?
            .broadcast_mul(&self.inv_freq)?;
        let cos = if (self.attn_factor - 1.0).abs() > 1e-12 {
            (freqs.cos()? * self.attn_factor)?
        } else {
            freqs.cos()?
        };
        let sin = if (self.attn_factor - 1.0).abs() > 1e-12 {
            (freqs.sin()? * self.attn_factor)?
        } else {
            freqs.sin()?
        };
        Ok((cos, sin))
    }

    // Interleaved RoPE on trailing `rope_dim` channels of `[B, H, S, D]`.
    pub(crate) fn apply_4d(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        conjugate: bool,
    ) -> Result<Tensor> {
        let (b, h, s, d) = x.dims4()?;
        let rd = self.rope_dim;
        let half = rd / 2;
        let dtype = x.dtype();
        let nope = x.narrow(3, 0, d - rd)?;
        let rope = x
            .narrow(3, d - rd, rd)?
            .to_dtype(DType::F32)?
            .reshape((b, h, s, half, 2))?;
        let r0 = rope.narrow(4, 0, 1)?.squeeze(4)?;
        let r1 = rope.narrow(4, 1, 1)?.squeeze(4)?;
        let cos = cos.unsqueeze(1)?;
        let sin = sin.unsqueeze(1)?;
        let (o0, o1) = if conjugate {
            (
                (r0.broadcast_mul(&cos)? + r1.broadcast_mul(&sin)?)?,
                (r1.broadcast_mul(&cos)? - r0.broadcast_mul(&sin)?)?,
            )
        } else {
            (
                (r0.broadcast_mul(&cos)? - r1.broadcast_mul(&sin)?)?,
                (r0.broadcast_mul(&sin)? + r1.broadcast_mul(&cos)?)?,
            )
        };
        let rotated = Tensor::stack(&[&o0, &o1], 4)?
            .reshape((b, h, s, rd))?
            .to_dtype(dtype)?;
        Tensor::cat(&[&nope, &rotated], 3)
    }

    // Interleaved RoPE on trailing `rope_dim` channels of `[S, D]` with `positions` `[S]`.
    pub(crate) fn apply_2d(&self, x: &Tensor, positions: &Tensor) -> Result<Tensor> {
        let (s, d) = x.dims2()?;
        let (cos, sin) = self.cos_sin(&positions.unsqueeze(0)?)?;
        self.apply_4d(&x.reshape((1, 1, s, d))?, &cos, &sin, false)?
            .reshape((s, d))
    }
}

/// Checkpoint naming adapter covering `transformers` / GGUF-bound names and upstream `deepseek-ai` names.
#[derive(Clone, Copy)]
pub(crate) struct Naming {
    pub(crate) upstream: bool,
}

impl Naming {
    pub(crate) fn detect(vb: &ShardedVarBuilder) -> Self {
        let upstream = contains_tensor_or_uqff(vb, "embed.weight")
            && !contains_tensor_or_uqff(vb, "model.embed_tokens.weight");
        Self { upstream }
    }

    pub(crate) fn root(&self, vb: &ShardedVarBuilder) -> ShardedVarBuilder {
        if self.upstream {
            vb.clone()
        } else {
            vb.pp("model")
        }
    }

    pub(crate) fn embed_name(&self) -> &'static str {
        if self.upstream {
            "embed"
        } else {
            "embed_tokens"
        }
    }

    pub(crate) fn lm_head_name(&self) -> &'static str {
        if self.upstream { "head" } else { "lm_head" }
    }

    pub(crate) fn attn_name(&self) -> &'static str {
        if self.upstream { "attn" } else { "self_attn" }
    }

    pub(crate) fn mlp_name(&self) -> &'static str {
        if self.upstream { "ffn" } else { "mlp" }
    }

    pub(crate) fn attn_norm_name(&self) -> &'static str {
        if self.upstream {
            "attn_norm"
        } else {
            "input_layernorm"
        }
    }

    pub(crate) fn ffn_norm_name(&self) -> &'static str {
        if self.upstream {
            "ffn_norm"
        } else {
            "post_attention_layernorm"
        }
    }
}

struct CompressorNames {
    kv: &'static str,
    gate: &'static str,
    position_bias: &'static str,
    norm: &'static str,
}

struct AttentionNames {
    q_a: &'static str,
    q_a_norm: &'static str,
    q_b: &'static str,
    kv: &'static str,
    kv_norm: &'static str,
    o_a: &'static str,
    o_b: &'static str,
    sinks: &'static str,
}

impl Naming {
    fn attention(&self) -> AttentionNames {
        if self.upstream {
            AttentionNames {
                q_a: "wq_a",
                q_a_norm: "q_norm",
                q_b: "wq_b",
                kv: "wkv",
                kv_norm: "kv_norm",
                o_a: "wo_a",
                o_b: "wo_b",
                sinks: "attn_sink",
            }
        } else {
            AttentionNames {
                q_a: "q_a_proj",
                q_a_norm: "q_a_norm",
                q_b: "q_b_proj",
                kv: "kv_proj",
                kv_norm: "kv_norm",
                o_a: "o_a_proj",
                o_b: "o_b_proj",
                sinks: "sinks",
            }
        }
    }

    fn gate_bias(&self) -> &'static str {
        if self.upstream {
            "bias"
        } else {
            "e_score_correction_bias"
        }
    }

    // a dense block's (gate, up, down)
    fn mlp_projections(&self) -> [&'static str; 3] {
        if self.upstream {
            ["w1", "w3", "w2"]
        } else {
            ["gate_proj", "up_proj", "down_proj"]
        }
    }

    fn compressor(&self) -> CompressorNames {
        let [kv, gate, position_bias, norm] = if self.upstream {
            ["wkv", "wgate", "ape", "norm"]
        } else {
            ["kv_proj", "gate_proj", "position_bias", "kv_norm"]
        };
        CompressorNames {
            kv,
            gate,
            position_bias,
            norm,
        }
    }
}

// a packed layer goes in by its values, since a UQFF's config no longer says how the checkpoint packed it
pub(crate) fn add_layer(uvb: &UnVarBuilder, layer: &Arc<dyn QuantMethod>) {
    let weight = layer.dequantize_w().expect("a loaded layer has a weight");
    uvb.add_tensor("weight", weight);
}

enum GroupedLinear {
    Dense {
        // [o_groups, in_per_group, o_lora_rank]
        w_t: Tensor,
        o_groups: usize,
        in_per_group: usize,
    },
    QuantPerGroup {
        groups: Vec<Arc<dyn QuantMethod>>,
        in_per_group: usize,
    },
}

impl GroupedLinear {
    fn load(
        in_per_group: usize,
        o_lora_rank: usize,
        o_groups: usize,
        cfg: &DeepseekV4Config,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        if let Some(source) = vb.weight_source() {
            let mut groups = Vec::with_capacity(o_groups);
            let mut all_loaded = true;
            for g in 0..o_groups {
                let shard = Shard::Simple {
                    dim: 0,
                    rank: g,
                    world_size: o_groups,
                };
                if let Some(layer) = source.load_linear(&vb.prefix(), vb.device(), shard)? {
                    groups.push(layer);
                } else {
                    all_loaded = false;
                    break;
                }
            }
            if all_loaded {
                return Ok(Self::QuantPerGroup {
                    groups,
                    in_per_group,
                });
            }
        }
        if let Some(config) = &cfg.quantization_config
            && inference_quant::has_fp8_codes(&vb)
        {
            let rows = o_groups * o_lora_rank;
            let groups = (0..o_groups).map(|g| {
                inference_quant::checkpoint_row_group(in_per_group, rows, g, o_groups, config, &vb)
            });
            return Ok(Self::QuantPerGroup {
                groups: groups.collect::<Result<Vec<_>>>()?,
                in_per_group,
            });
        }
        let w = if let Some(shape) = vb.tensor_shape("weight")
            && shape.len() == 3
        {
            vb.get((o_groups, o_lora_rank, in_per_group), "weight")?
        } else {
            vb.get((o_groups * o_lora_rank, in_per_group), "weight")?
                .reshape((o_groups, o_lora_rank, in_per_group))?
        };
        let w_t = w.transpose(1, 2)?.contiguous()?;
        Ok(Self::Dense {
            w_t,
            o_groups,
            in_per_group,
        })
    }

    fn add_residual(&self, uvb: &UnVarBuilder) -> Result<()> {
        let weight = match self {
            Self::Dense { w_t, .. } => w_t.transpose(1, 2)?.contiguous()?.flatten(0, 1)?,
            Self::QuantPerGroup { groups, .. } => {
                let groups = groups.iter().map(|group| group.dequantize_w());
                Tensor::cat(&groups.collect::<Result<Vec<_>>>()?, 0)?
            }
        };
        uvb.add_tensor("weight", weight);
        Ok(())
    }

    // Input `[B, S, o_groups, in_per_group]` -> output `[B, S, o_groups * o_lora_rank]`.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, s, g, d) = x.dims4()?;
        match self {
            Self::Dense {
                w_t,
                o_groups,
                in_per_group,
            } => {
                debug_assert_eq!(g, *o_groups);
                debug_assert_eq!(d, *in_per_group);
                let x_g = x.reshape((b * s, g, d))?.transpose(0, 1)?.contiguous()?;
                let y = x_g.matmul(w_t)?;
                y.transpose(0, 1)?.contiguous()?.reshape((b, s, ()))
            }
            Self::QuantPerGroup {
                groups,
                in_per_group,
            } => {
                debug_assert_eq!(d, *in_per_group);
                let mut outs = Vec::with_capacity(groups.len());
                for (gi, proj) in groups.iter().enumerate() {
                    let xg = x.narrow(2, gi, 1)?.squeeze(2)?.contiguous()?;
                    outs.push(proj.forward(&xg)?);
                }
                let refs: Vec<&Tensor> = outs.iter().collect();
                Tensor::cat(&refs, D::Minus1)
            }
        }
    }
}

pub(crate) struct HcaCompressor {
    compress_rate: usize,
    head_dim: usize,
    kv_proj: Arc<dyn QuantMethod>,
    gate_proj: Arc<dyn QuantMethod>,
    position_bias: Tensor,
    kv_norm: RmsNorm,
}

impl HcaCompressor {
    fn load(
        cfg: &DeepseekV4Config,
        compress_rate: usize,
        vb: ShardedVarBuilder,
        naming: Naming,
    ) -> Result<Self> {
        let CompressorNames {
            kv: kv_name,
            gate: gate_name,
            position_bias: ape_name,
            norm: norm_name,
        } = naming.compressor();
        let kv_proj = inference_quant::linear_no_bias(
            cfg.hidden_size,
            cfg.head_dim,
            &cfg.quantization_config,
            vb.pp(kv_name),
        )?;
        let gate_proj = inference_quant::linear_no_bias(
            cfg.hidden_size,
            cfg.head_dim,
            &cfg.quantization_config,
            vb.pp(gate_name),
        )?;
        let position_bias = load_ape(&vb, compress_rate, cfg.head_dim, ape_name)?;
        let kv_norm = RmsNorm::new(cfg.head_dim, cfg.rms_norm_eps, vb.pp(norm_name))?;
        Ok(Self {
            compress_rate,
            head_dim: cfg.head_dim,
            kv_proj,
            gate_proj,
            position_bias,
            kv_norm,
        })
    }

    fn add_residual(&self, uvb: &UnVarBuilder, naming: Naming, with_projections: bool) {
        let names = naming.compressor();
        uvb.add_tensor(names.position_bias, self.position_bias.clone());
        uvb.pp(names.norm).add(&self.kv_norm);
        if with_projections {
            add_layer(&uvb.pp(names.kv), &self.kv_proj);
            add_layer(&uvb.pp(names.gate), &self.gate_proj);
        }
    }

    pub(crate) fn forward_seq(
        &self,
        x_seq: &Tensor,
        stream: &mut inference_nn::kv_cache::Dsv4HcaStream,
        rotary: &Dsv4Rotary,
    ) -> Result<Option<Tensor>> {
        let dtype = x_seq.dtype();
        let kv = self.kv_proj.forward(x_seq)?;
        let gate = self.gate_proj.forward(x_seq)?;
        let (chunk, first_pos) =
            stream.store_compression_weights(&kv, &gate, self.compress_rate)?;
        let emitted = if let Some((chunk_kv, chunk_gate)) = chunk {
            let n_win = chunk_kv.dim(0)? / self.compress_rate;
            let chunk_kv = chunk_kv.reshape((n_win, self.compress_rate, self.head_dim))?;
            let bias = self.position_bias.to_dtype(dtype)?;
            let chunk_gate = chunk_gate
                .reshape((n_win, self.compress_rate, self.head_dim))?
                .broadcast_add(&bias)?;
            let weights = softmax_dim1_f32(&chunk_gate)?.to_dtype(dtype)?;
            let pooled = (chunk_kv * weights)?.sum(1)?;
            let normed = self.kv_norm.forward(&pooled)?;
            let pos = positions_tensor(first_pos, self.compress_rate, n_win, normed.device())?;
            Some(rotary.apply_2d(&normed, &pos)?)
        } else {
            None
        };
        stream.append_compressed(emitted)
    }
}

pub(crate) struct OverlapStreamModule {
    compress_rate: usize,
    head_dim: usize,
    kv_proj: Arc<dyn QuantMethod>,
    gate_proj: Arc<dyn QuantMethod>,
    position_bias: Tensor,
    kv_norm: RmsNorm,
}

impl OverlapStreamModule {
    fn load(
        hidden_size: usize,
        head_dim: usize,
        compress_rate: usize,
        rms_norm_eps: f64,
        quant_cfg: &Option<QuantizedConfig>,
        vb: ShardedVarBuilder,
        naming: Naming,
    ) -> Result<Self> {
        let CompressorNames {
            kv: kv_name,
            gate: gate_name,
            position_bias: ape_name,
            norm: norm_name,
        } = naming.compressor();
        let kv_proj =
            inference_quant::linear_no_bias(hidden_size, 2 * head_dim, quant_cfg, vb.pp(kv_name))?;
        let gate_proj = inference_quant::linear_no_bias(
            hidden_size,
            2 * head_dim,
            quant_cfg,
            vb.pp(gate_name),
        )?;
        let position_bias = load_ape(&vb, compress_rate, 2 * head_dim, ape_name)?;
        let kv_norm = RmsNorm::new(head_dim, rms_norm_eps, vb.pp(norm_name))?;
        Ok(Self {
            compress_rate,
            head_dim,
            kv_proj,
            gate_proj,
            position_bias,
            kv_norm,
        })
    }

    fn add_residual(&self, uvb: &UnVarBuilder, naming: Naming, with_projections: bool) {
        let names = naming.compressor();
        uvb.add_tensor(names.position_bias, self.position_bias.clone());
        uvb.pp(names.norm).add(&self.kv_norm);
        if with_projections {
            add_layer(&uvb.pp(names.kv), &self.kv_proj);
            add_layer(&uvb.pp(names.gate), &self.gate_proj);
        }
    }

    pub(crate) fn forward_seq(
        &self,
        x_seq: &Tensor,
        stream: &mut Dsv4CsaStream,
        rotary: &Dsv4Rotary,
    ) -> Result<Option<Tensor>> {
        let dtype = x_seq.dtype();
        let ratio = self.compress_rate;
        let d = self.head_dim;
        let kv = self.kv_proj.forward(x_seq)?;
        let gate = self.gate_proj.forward(x_seq)?;
        let (chunk, first_pos) = stream.store_compression_weights(&kv, &gate, ratio)?;
        let emitted = if let Some((chunk_kv, chunk_gate)) = chunk {
            let n_win = chunk_kv.dim(0)? / ratio;
            let chunk_kv = chunk_kv.reshape((n_win, ratio, 2 * d))?;
            let bias = self.position_bias.to_dtype(dtype)?;
            let chunk_gate = chunk_gate
                .reshape((n_win, ratio, 2 * d))?
                .broadcast_add(&bias)?;

            let ca_kv = chunk_kv.narrow(2, 0, d)?;
            let cb_kv = chunk_kv.narrow(2, d, d)?;
            let ca_gate = chunk_gate.narrow(2, 0, d)?;
            let cb_gate = chunk_gate.narrow(2, d, d)?;

            let last_ca_kv = ca_kv.narrow(0, n_win - 1, 1)?.squeeze(0)?.contiguous()?;
            let last_ca_gate = ca_gate.narrow(0, n_win - 1, 1)?.squeeze(0)?.contiguous()?;
            let (prior_kv, prior_gate) = stream.exchange_overlap(last_ca_kv, last_ca_gate);

            let first_prev_kv = match prior_kv {
                Some(pk) => pk.to_dtype(dtype)?.unsqueeze(0)?,
                None => Tensor::zeros((1, ratio, d), dtype, x_seq.device())?,
            };
            let first_prev_gate = match prior_gate {
                Some(pg) => pg.to_dtype(dtype)?.unsqueeze(0)?,
                None => Tensor::new(f32::NEG_INFINITY, x_seq.device())?
                    .to_dtype(dtype)?
                    .broadcast_as((1, ratio, d))?
                    .contiguous()?,
            };
            let (prev_kv, prev_gate) = if n_win > 1 {
                (
                    Tensor::cat(&[&first_prev_kv, &ca_kv.narrow(0, 0, n_win - 1)?], 0)?,
                    Tensor::cat(&[&first_prev_gate, &ca_gate.narrow(0, 0, n_win - 1)?], 0)?,
                )
            } else {
                (first_prev_kv, first_prev_gate)
            };

            let new_kv = Tensor::cat(&[&prev_kv, &cb_kv], 1)?;
            let new_gate = Tensor::cat(&[&prev_gate, &cb_gate], 1)?;
            let weights = softmax_dim1_f32(&new_gate)?.to_dtype(dtype)?;
            let pooled = (new_kv * weights)?.sum(1)?;
            let normed = self.kv_norm.forward(&pooled)?;
            let pos = positions_tensor(first_pos, ratio, n_win, normed.device())?;
            Some(rotary.apply_2d(&normed, &pos)?)
        } else {
            None
        };
        stream.append_compressed(emitted)
    }
}

pub(crate) struct CsaCompressor {
    compress_rate: usize,
    index_n_heads: usize,
    index_head_dim: usize,
    index_topk: usize,
    pub(crate) main_stream: OverlapStreamModule,
    pub(crate) indexer_stream: OverlapStreamModule,
    indexer_q_b: Arc<dyn QuantMethod>,
    indexer_weights_proj: Arc<dyn QuantMethod>,
}

impl CsaCompressor {
    fn load(
        cfg: &DeepseekV4Config,
        compress_rate: usize,
        vb_attn: &ShardedVarBuilder,
        naming: Naming,
    ) -> Result<Self> {
        let vb_comp = vb_attn.pp("compressor");
        let main_stream = OverlapStreamModule::load(
            cfg.hidden_size,
            cfg.head_dim,
            compress_rate,
            cfg.rms_norm_eps,
            &cfg.quantization_config,
            vb_comp.clone(),
            naming,
        )?;
        let (vb_idx, vb_idx_comp, q_b_name, vb_weights) = if naming.upstream {
            let idx = vb_attn.pp("indexer");
            (
                idx.clone(),
                idx.pp("compressor"),
                "wq_b",
                idx.pp("weights_proj"),
            )
        } else {
            let idx = vb_comp.pp("indexer");
            (
                idx.clone(),
                idx.clone(),
                "q_b_proj",
                idx.pp("scorer").pp("weights_proj"),
            )
        };
        let indexer_stream = OverlapStreamModule::load(
            cfg.hidden_size,
            cfg.index_head_dim,
            compress_rate,
            cfg.rms_norm_eps,
            &cfg.quantization_config,
            vb_idx_comp,
            naming,
        )?;
        let indexer_q_b = inference_quant::linear_no_bias(
            cfg.q_lora_rank,
            cfg.index_n_heads * cfg.index_head_dim,
            &cfg.quantization_config,
            vb_idx.pp(q_b_name),
        )?;
        let indexer_weights_proj = inference_quant::linear_no_bias(
            cfg.hidden_size,
            cfg.index_n_heads,
            &cfg.quantization_config,
            vb_weights,
        )?;
        Ok(Self {
            compress_rate,
            index_n_heads: cfg.index_n_heads,
            index_head_dim: cfg.index_head_dim,
            index_topk: cfg.index_topk,
            main_stream,
            indexer_stream,
            indexer_q_b,
            indexer_weights_proj,
        })
    }

    fn add_residual(&self, uvb_attn: &UnVarBuilder, naming: Naming, with_projections: bool) {
        let compressor = uvb_attn.pp("compressor");
        let (indexer, indexer_stream, q_b, weights_proj) = if naming.upstream {
            let indexer = uvb_attn.pp("indexer");
            let stream = indexer.pp("compressor");
            let weights_proj = indexer.pp("weights_proj");
            (indexer, stream, "wq_b", weights_proj)
        } else {
            let indexer = compressor.pp("indexer");
            let weights_proj = indexer.pp("scorer").pp("weights_proj");
            (compressor.pp("indexer"), indexer, "q_b_proj", weights_proj)
        };
        self.main_stream
            .add_residual(&compressor, naming, with_projections);
        self.indexer_stream
            .add_residual(&indexer_stream, naming, with_projections);
        if with_projections {
            add_layer(&indexer.pp(q_b), &self.indexer_q_b);
            add_layer(&weights_proj, &self.indexer_weights_proj);
        }
    }

    // Returns `(compressed_kv, per_query_bias)` where for `S == 1` with `T_comp > topk`,
    // `compressed_kv` is already gathered down to the `topk` selected entries.
    #[allow(clippy::too_many_arguments)]
    fn forward_seq(
        &self,
        x_seq: &Tensor,
        q_res_seq: &Tensor,
        past_len: usize,
        cos_q: &Tensor,
        sin_q: &Tensor,
        main_state: &mut Dsv4CsaStream,
        idx_state: &mut Dsv4CsaStream,
        rotary: &Dsv4Rotary,
    ) -> Result<Option<(Tensor, Option<Tensor>)>> {
        let s = x_seq.dim(0)?;
        let main_comp = self.main_stream.forward_seq(x_seq, main_state, rotary)?;
        let idx_comp = self.indexer_stream.forward_seq(x_seq, idx_state, rotary)?;
        let (Some(comp_kv), Some(idx_kv)) = (main_comp, idx_comp) else {
            return Ok(None);
        };
        let comp_len = comp_kv.dim(0)?;
        if comp_len == 0 {
            return Ok(None);
        }

        // Indexer queries: [1, index_n_heads, S, index_head_dim] -> apply compress RoPE -> [S, H_i, D_i]
        let q_idx = self
            .indexer_q_b
            .forward(q_res_seq)?
            .reshape((1, s, self.index_n_heads, self.index_head_dim))?
            .transpose(1, 2)?;
        let q_idx = rotary
            .apply_4d(&q_idx, cos_q, sin_q, false)?
            .transpose(1, 2)?
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .contiguous()?;

        let k_idx_t = idx_kv
            .to_dtype(DType::F32)?
            .t()?
            .contiguous()?
            .unsqueeze(0)?;
        #[allow(clippy::cast_precision_loss)]
        let softmax_scale = (self.index_head_dim as f64).powf(-0.5);
        #[allow(clippy::cast_precision_loss)]
        let weights_scale = (self.index_n_heads as f64).powf(-0.5);
        let weights = (self
            .indexer_weights_proj
            .forward(x_seq)?
            .to_dtype(DType::F32)?
            * weights_scale)?;

        // [S, H_i, D_i] @ [1, D_i, T] -> [S, H_i, T]
        let scores = (q_idx.broadcast_matmul(&k_idx_t)?.relu()? * softmax_scale)?.contiguous()?;
        // [S, 1, H_i] @ [S, H_i, T] -> [S, T]
        let index_scores = weights
            .unsqueeze(1)?
            .contiguous()?
            .matmul(&scores)?
            .squeeze(1)?;

        let device = x_seq.device();
        let comp_len_u32 = u32::try_from(comp_len)
            .map_err(|_| inference_tensor::Error::msg("DeepSeek-V4 CSA comp_len exceeds u32"))?;
        let entry_idx = Tensor::arange(0u32, comp_len_u32, device)?;
        let thresholds: Vec<u32> = (0..s)
            .map(|qi| {
                u32::try_from((past_len + qi + 1) / self.compress_rate).map_err(|_| {
                    inference_tensor::Error::msg("DeepSeek-V4 CSA threshold exceeds u32")
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let thresh_t = Tensor::from_vec(thresholds.clone(), (s, 1), device)?;
        let future_mask = entry_idx.unsqueeze(0)?.broadcast_ge(&thresh_t)?;
        let neg_inf = Tensor::new(f32::NEG_INFINITY, device)?.broadcast_as((s, comp_len))?;
        let masked_scores = future_mask.where_cond(&neg_inf, &index_scores)?;

        let topk = self.index_topk.min(comp_len);

        // Single-token decode fast path: gather only the selected top-k rows from `comp_kv`.
        if s == 1 {
            let valid_count = (thresholds[0] as usize).min(comp_len);
            if valid_count == 0 {
                return Ok(None);
            }
            if comp_len <= topk {
                if valid_count == comp_len {
                    return Ok(Some((comp_kv, None)));
                }
                return Ok(Some((comp_kv.narrow(0, 0, valid_count)?, None)));
            }
            let top_indices = masked_scores.topk(topk)?.indices.squeeze(0)?;
            let gathered = comp_kv.index_select(&top_indices, 0)?;
            if valid_count >= topk {
                return Ok(Some((gathered, None)));
            }
            let invalid = top_indices.broadcast_ge(&Tensor::new(thresholds[0], device)?)?;
            let zeros = Tensor::zeros((1, 1, 1, topk), DType::F32, device)?;
            let ninf = Tensor::new(f32::NEG_INFINITY, device)?.broadcast_as((1, 1, 1, topk))?;
            let bias = invalid
                .reshape((1, 1, 1, topk))?
                .where_cond(&ninf, &zeros)?;
            return Ok(Some((gathered, Some(bias))));
        }

        // Prefill path: build per-query `[1, 1, S, comp_len]` additive bias.
        if comp_len <= topk {
            let zeros = Tensor::zeros((s, comp_len), DType::F32, device)?;
            let bias = future_mask
                .where_cond(&neg_inf, &zeros)?
                .reshape((1, 1, s, comp_len))?;
            return Ok(Some((comp_kv, Some(bias))));
        }

        let top_indices = masked_scores.topk(topk)?.indices; // [S, topk] U32
        let invalid = top_indices.broadcast_ge(&thresh_t)?;
        let sentinels = Tensor::new(comp_len_u32, device)?.broadcast_as((s, topk))?;
        let safe_indices = invalid.where_cond(&sentinels, &top_indices)?;

        // Scatter `0.0` at selected positions into a `-inf` bias of width `comp_len + 1`, then slice `..comp_len`.
        let mut bias_rows = vec![f32::NEG_INFINITY; s * (comp_len + 1)];
        let idx_host = safe_indices.to_device(&Device::Cpu)?.to_vec2::<u32>()?;
        for (row, picked) in idx_host.iter().enumerate() {
            let base = row * (comp_len + 1);
            for &col in picked {
                let c = col as usize;
                if c < comp_len {
                    bias_rows[base + c] = 0.0;
                }
            }
        }
        let bias = Tensor::from_vec(bias_rows, (s, comp_len + 1), device)?
            .narrow(1, 0, comp_len)?
            .reshape((1, 1, s, comp_len))?;
        Ok(Some((comp_kv, Some(bias))))
    }
}

pub(crate) enum LayerCompressor {
    Sliding,
    Hca(HcaCompressor),
    Csa(CsaCompressor),
    Shared(SharedCompressor),
}

pub(crate) struct Dsv4LayerRollbackEntry {
    pub(crate) batch_idx: usize,
    pub(crate) layer_idx: usize,
    pub(crate) slot: usize,
    pub(crate) pre_state: Dsv4LayerState,
    pub(crate) x_seq: Tensor,
}

pub(crate) struct DeepseekV4Attention {
    layer_idx: usize,
    num_heads: usize,
    head_dim: usize,
    sliding_window: usize,
    o_groups: usize,
    scaling: f64,
    use_compress_rope: bool,
    unit_queries: bool,
    q_a_proj: Arc<dyn QuantMethod>,
    q_a_norm: RmsNorm,
    q_b_proj: Arc<dyn QuantMethod>,
    kv_proj: Arc<dyn QuantMethod>,
    kv_norm: RmsNorm,
    o_a_proj: GroupedLinear,
    o_b_proj: Arc<dyn QuantMethod>,
    sinks: Tensor,
    rms_norm_eps: f64,
    pub(crate) compressor: LayerCompressor,
    paged_attn: Option<PagedAttention>,
}

impl DeepseekV4Attention {
    pub(crate) fn load(
        cfg: &DeepseekV4Config,
        layer_idx: usize,
        kind: Dsv4LayerKind,
        vb_attn: ShardedVarBuilder,
        naming: Naming,
        paged_attn: Option<PagedAttention>,
    ) -> Result<Self> {
        let names = naming.attention();
        let q_a_proj = inference_quant::linear_no_bias(
            cfg.hidden_size,
            cfg.q_lora_rank,
            &cfg.quantization_config,
            vb_attn.pp(names.q_a),
        )?;
        let q_a_norm = RmsNorm::new(
            cfg.q_lora_rank,
            cfg.rms_norm_eps,
            vb_attn.pp(names.q_a_norm),
        )?;
        let q_b_proj = inference_quant::linear_no_bias(
            cfg.q_lora_rank,
            cfg.num_attention_heads * cfg.head_dim,
            &cfg.quantization_config,
            vb_attn.pp(names.q_b),
        )?;
        let kv_proj = inference_quant::linear_no_bias(
            cfg.hidden_size,
            cfg.head_dim,
            &cfg.quantization_config,
            vb_attn.pp(names.kv),
        )?;
        let kv_norm = RmsNorm::new(cfg.head_dim, cfg.rms_norm_eps, vb_attn.pp(names.kv_norm))?;
        let in_per_group = cfg.num_attention_heads * cfg.head_dim / cfg.o_groups;
        let o_a_proj = GroupedLinear::load(
            in_per_group,
            cfg.o_lora_rank,
            cfg.o_groups,
            cfg,
            vb_attn.pp(names.o_a),
        )?;
        let o_b_proj = inference_quant::linear_no_bias(
            cfg.o_groups * cfg.o_lora_rank,
            cfg.hidden_size,
            &cfg.quantization_config,
            vb_attn.pp(names.o_b),
        )?;
        let sinks = if vb_attn.pp(names.sinks).contains_tensor("weight") {
            vb_attn.pp(names.sinks).get_with_hints_dtype(
                cfg.num_attention_heads,
                "weight",
                Default::default(),
                DType::F32,
            )?
        } else {
            vb_attn.get_with_hints_dtype(
                cfg.num_attention_heads,
                names.sinks,
                Default::default(),
                DType::F32,
            )?
        };
        let compressor = match kind {
            Dsv4LayerKind::Sliding => LayerCompressor::Sliding,
            Dsv4LayerKind::Hca { compress_rate } => LayerCompressor::Hca(HcaCompressor::load(
                cfg,
                compress_rate,
                vb_attn.pp("compressor"),
                naming,
            )?),
            Dsv4LayerKind::Csa { compress_rate } => match &cfg.v41 {
                Some(v41) => LayerCompressor::Shared(SharedCompressor::load(
                    cfg,
                    v41,
                    layer_idx,
                    compress_rate,
                    &vb_attn,
                )?),
                None => {
                    LayerCompressor::Csa(CsaCompressor::load(cfg, compress_rate, &vb_attn, naming)?)
                }
            },
        };
        #[allow(clippy::cast_precision_loss)]
        let scaling = (cfg.head_dim as f64).powf(-0.5);
        Ok(Self {
            layer_idx,
            num_heads: cfg.num_attention_heads,
            head_dim: cfg.head_dim,
            sliding_window: cfg.sliding_window,
            o_groups: cfg.o_groups,
            scaling,
            use_compress_rope: !matches!(kind, Dsv4LayerKind::Sliding),
            unit_queries: cfg.v41.is_none(),
            q_a_proj,
            q_a_norm,
            q_b_proj,
            kv_proj,
            kv_norm,
            o_a_proj,
            o_b_proj,
            sinks,
            rms_norm_eps: cfg.rms_norm_eps,
            compressor,
            paged_attn,
        })
    }

    fn add_residual(&self, uvb: &UnVarBuilder, naming: Naming, with_projections: bool) {
        let names = naming.attention();
        uvb.pp(names.q_a_norm).add(&self.q_a_norm);
        uvb.pp(names.kv_norm).add(&self.kv_norm);
        uvb.add_tensor(names.sinks, self.sinks.clone());
        // ISQ leaves the grouped projection alone
        self.o_a_proj
            .add_residual(&uvb.pp(names.o_a))
            .expect("a loaded projection has its weights");
        match &self.compressor {
            LayerCompressor::Sliding => {}
            LayerCompressor::Hca(hca) => {
                hca.add_residual(&uvb.pp("compressor"), naming, with_projections)
            }
            LayerCompressor::Csa(csa) => csa.add_residual(uvb, naming, with_projections),
            LayerCompressor::Shared(shared) => shared.add_residual(uvb, with_projections),
        }
        if with_projections {
            add_layer(&uvb.pp(names.q_a), &self.q_a_proj);
            add_layer(&uvb.pp(names.q_b), &self.q_b_proj);
            add_layer(&uvb.pp(names.kv), &self.kv_proj);
            add_layer(&uvb.pp(names.o_b), &self.o_b_proj);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward(
        &self,
        x: &Tensor,
        seqlen_offsets: &[usize],
        slots: &[usize],
        main_rotary: &Dsv4Rotary,
        compress_rotary: &Dsv4Rotary,
        kv_cache: Option<&mut KvCache>,
        dsv4_pool: Option<&mut inference_nn::kv_cache::Dsv4CompressorPool>,
        paged_kv: Option<&(Tensor, Tensor)>,
        paged_meta: Option<&PagedAttentionInputMetadata>,
        image_spans: Option<&[Vec<Dsv4ImageSpan>]>,
        mut rollback: Option<&mut Vec<Dsv4LayerRollbackEntry>>,
        handed: &mut [Handed],
    ) -> Result<Tensor> {
        let (b, s, _) = x.dims3()?;
        let device = x.device();
        let rotary = if self.use_compress_rope {
            compress_rotary
        } else {
            main_rotary
        };

        let pos_2d = row_positions(&seqlen_offsets[..b], s, device)?;
        let (cos, sin) = rotary.cos_sin(&pos_2d)?;

        let (q, q_residual) = self.queries(x, rotary, &cos, &sin)?;
        let kv = self.keys(x, rotary, &cos, &sin)?;

        // Update raw sliding-window KV storage (paged or non-paged) and gather per-sequence raw KV.
        let raw_seqs: Vec<(Tensor, usize)> = if let (Some(paged_attn), Some((kc, vc)), Some(meta)) =
            (&self.paged_attn, paged_kv, paged_meta)
        {
            let slots_map = meta
                .sliding_slot_mappings
                .as_ref()
                .unwrap_or(&meta.slot_mappings);
            let slot_mapping = slots_map.get(&device.location()).ok_or_else(|| {
                inference_tensor::Error::msg("missing slot_mapping for DeepSeek-V4 device")
            })?;
            paged_attn.write_rows(&kv, &kv, kc, vc, slot_mapping)?;

            let mut out = Vec::with_capacity(b);
            for (bi, &past) in seqlen_offsets.iter().enumerate().take(b) {
                let total = past + s;
                if past == 0 {
                    let seq_kv = kv.narrow(0, bi, 1)?.squeeze(0)?.squeeze(0)?;
                    out.push((as_cached(&seq_kv, kc)?.to_dtype(q.dtype())?, 0));
                } else {
                    let mut win_start = past.saturating_sub(self.sliding_window.saturating_sub(1));
                    if let Some(spans) = image_spans.and_then(|all| all.get(bi)) {
                        for span in spans {
                            if span.end >= past && span.start < total {
                                win_start = win_start.min(span.start);
                            }
                        }
                    }
                    let gathered = gather_paged_window(
                        kc,
                        vc,
                        meta,
                        b,
                        bi,
                        s,
                        win_start,
                        total,
                        self.sliding_window,
                        self.head_dim,
                        q.dtype(),
                    )?;
                    out.push((gathered, win_start));
                }
            }
            out
        } else if let Some(cache) = kv_cache {
            let (full_k, _) = cache.append(&kv, &kv)?;
            let full_len = full_k.dim(2)?;
            let mut out = Vec::with_capacity(b);
            for (bi, &past) in seqlen_offsets.iter().enumerate().take(b) {
                let total = past + s;
                let base_pos = total.saturating_sub(full_len);
                let mut win_start = past.saturating_sub(self.sliding_window.saturating_sub(1));
                if let Some(spans) = image_spans.and_then(|all| all.get(bi)) {
                    for span in spans {
                        if span.end >= past && span.start < total {
                            win_start = win_start.min(span.start);
                        }
                    }
                }
                let rel_start = win_start.saturating_sub(base_pos);
                let take_len = full_len.saturating_sub(rel_start);
                let mut seq_kv = full_k
                    .narrow(0, bi, 1)?
                    .narrow(2, rel_start, take_len)?
                    .squeeze(0)?
                    .squeeze(0)?;
                if seq_kv.dtype() != q.dtype() {
                    seq_kv = seq_kv.to_dtype(q.dtype())?;
                }
                out.push((seq_kv, base_pos + rel_start));
            }
            out
        } else {
            let mut out = Vec::with_capacity(b);
            for (bi, &past) in seqlen_offsets.iter().enumerate().take(b) {
                let seq_kv = kv.narrow(0, bi, 1)?.squeeze(0)?.squeeze(0)?;
                out.push((seq_kv, past));
            }
            out
        };

        // Run compressor per sequence and attend over `[raw_kv, compressed_kv]` with sinks.
        let mut seq_outputs = Vec::with_capacity(b);
        let pool_opt = dsv4_pool;
        let mut pool_holder = pool_opt;
        for bi in 0..b {
            let past = seqlen_offsets[bi];
            let (raw_kv, raw_start) = &raw_seqs[bi];
            let q_seq = q.narrow(0, bi, 1)?; // [1, H, S, D]
            let x_seq = x.narrow(0, bi, 1)?.squeeze(0)?; // [S, hidden]
            let q_res_seq = q_residual.narrow(0, bi, 1)?.squeeze(0)?;
            let cos_seq = cos.narrow(0, bi, 1)?;
            let sin_seq = sin.narrow(0, bi, 1)?;

            let comp_res: Option<(Tensor, Option<Tensor>)> = match &self.compressor {
                LayerCompressor::Sliding => None,
                LayerCompressor::Hca(hca) => {
                    let pool = pool_holder.as_deref_mut().ok_or_else(|| {
                        inference_tensor::Error::msg(
                            "DeepSeek-V4 HCA layer missing compressor pool",
                        )
                    })?;
                    let slot = slots[bi];
                    let state = pool.layer_state_mut(slot, self.layer_idx)?;
                    if let Some(entries) = rollback.as_deref_mut() {
                        entries.push(Dsv4LayerRollbackEntry {
                            batch_idx: bi,
                            layer_idx: self.layer_idx,
                            slot,
                            pre_state: state.clone(),
                            x_seq: x_seq.clone(),
                        });
                    }
                    let Dsv4LayerState::Hca(stream) = state else {
                        inference_tensor::bail!("expected HCA state at layer {}", self.layer_idx);
                    };
                    let comp = hca.forward_seq(&x_seq, stream, compress_rotary)?;
                    if let Some(comp_kv) = comp {
                        let comp_len = comp_kv.dim(0)?;
                        let bias = if s == 1 || comp_len == 0 {
                            None
                        } else {
                            Some(build_hca_block_bias(
                                s,
                                past,
                                comp_len,
                                hca.compress_rate,
                                device,
                            )?)
                        };
                        Some((comp_kv, bias))
                    } else {
                        None
                    }
                }
                LayerCompressor::Csa(csa) => {
                    let pool = pool_holder.as_deref_mut().ok_or_else(|| {
                        inference_tensor::Error::msg(
                            "DeepSeek-V4 CSA layer missing compressor pool",
                        )
                    })?;
                    let slot = slots[bi];
                    let state = pool.layer_state_mut(slot, self.layer_idx)?;
                    if let Some(entries) = rollback.as_deref_mut() {
                        entries.push(Dsv4LayerRollbackEntry {
                            batch_idx: bi,
                            layer_idx: self.layer_idx,
                            slot,
                            pre_state: state.clone(),
                            x_seq: x_seq.clone(),
                        });
                    }
                    let Dsv4LayerState::Csa { main, indexer } = state else {
                        inference_tensor::bail!("expected CSA state at layer {}", self.layer_idx);
                    };
                    csa.forward_seq(
                        &x_seq,
                        &q_res_seq,
                        past,
                        &cos_seq,
                        &sin_seq,
                        main,
                        indexer,
                        compress_rotary,
                    )?
                }
                LayerCompressor::Shared(shared) => {
                    let pool = pool_holder.as_deref_mut().ok_or_else(|| {
                        inference_tensor::Error::msg("a compressing layer has no compressor pool")
                    })?;
                    let slot = slots[bi];
                    let state = pool.layer_state_mut(slot, self.layer_idx)?;
                    if let Some(entries) = rollback.as_deref_mut().filter(|_| shared.is_source()) {
                        entries.push(Dsv4LayerRollbackEntry {
                            batch_idx: bi,
                            layer_idx: self.layer_idx,
                            slot,
                            pre_state: state.clone(),
                            x_seq: x_seq.clone(),
                        });
                    }
                    let Dsv4LayerState::Csa { main, indexer } = state else {
                        inference_tensor::bail!("expected CSA state at layer {}", self.layer_idx);
                    };
                    let rows = Rows {
                        xs: &x_seq,
                        low_rank: &q_res_seq,
                        past,
                        rotary: compress_rotary,
                        cos: &cos_seq,
                        sin: &sin_seq,
                    };
                    shared.attend(&rows, main, indexer, &mut handed[bi])?
                }
            };

            let spans_for_bi = image_spans
                .and_then(|all| all.get(bi))
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let raw_len = raw_kv.dim(0)?;
            let (all_kv, total_mask) = match comp_res {
                Some((comp_kv, comp_bias)) => {
                    let comp_len = comp_kv.dim(0)?;
                    let raw_mask = build_sliding_mask(
                        s,
                        past,
                        *raw_start,
                        raw_len,
                        self.sliding_window,
                        spans_for_bi,
                        device,
                    )?;
                    let comp_mask = match comp_bias {
                        Some(bias) => bias,
                        None => Tensor::zeros((1, 1, s, comp_len), DType::F32, device)?,
                    };
                    let all_kv = Tensor::cat(&[raw_kv, &comp_kv.to_dtype(raw_kv.dtype())?], 0)?;
                    let all_mask = Tensor::cat(&[&raw_mask, &comp_mask], 3)?;
                    (all_kv, Some(all_mask))
                }
                None => {
                    let mask = if s > 1 || raw_len > self.sliding_window || !spans_for_bi.is_empty()
                    {
                        Some(build_sliding_mask(
                            s,
                            past,
                            *raw_start,
                            raw_len,
                            self.sliding_window,
                            spans_for_bi,
                            device,
                        )?)
                    } else {
                        None
                    };
                    (raw_kv.clone(), mask)
                }
            };

            let out_seq = mqa_sinks_attention(
                &q_seq,
                &all_kv,
                &self.sinks,
                total_mask.as_ref(),
                self.scaling,
            )?;
            seq_outputs.push(out_seq);
        }

        let refs: Vec<&Tensor> = seq_outputs.iter().collect();
        let attn_out = if b == 1 {
            seq_outputs.pop().unwrap()
        } else {
            Tensor::cat(&refs, 0)?
        };

        self.output(&attn_out, rotary, &cos, &sin)
    }

    // `[B, H, S, D]` rotated queries, and the low-rank ones the indexer reads
    fn queries(
        &self,
        x: &Tensor,
        rotary: &Dsv4Rotary,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let (b, s, _) = x.dims3()?;
        let q_residual = self.q_a_norm.forward(&self.q_a_proj.forward(x)?)?;
        let q = self
            .q_b_proj
            .forward(&q_residual)?
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let q = match self.unit_queries {
            true => unweighted_rms_norm(&q, self.rms_norm_eps)?,
            false => q,
        };
        Ok((rotary.apply_4d(&q, cos, sin, false)?, q_residual))
    }

    // `[B, 1, S, D]` rotated keys, which are the values too
    fn keys(&self, x: &Tensor, rotary: &Dsv4Rotary, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let (b, s, _) = x.dims3()?;
        let kv = self
            .kv_norm
            .forward(&self.kv_proj.forward(x)?)?
            .reshape((b, s, 1, self.head_dim))?
            .transpose(1, 2)?;
        rotary.apply_4d(&kv, cos, sin, false)
    }

    // Conjugate de-RoPE (`-sin`) on trailing rope channels, then grouped output projection.
    fn output(
        &self,
        attn_out: &Tensor,
        rotary: &Dsv4Rotary,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let (b, _, s, _) = attn_out.dims4()?;
        let attn_out = rotary.apply_4d(attn_out, cos, sin, true)?;
        let grouped = attn_out
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.o_groups, ()))?;
        let oa = self.o_a_proj.forward(&grouped)?;
        self.o_b_proj.forward(&oa)
    }

    /// `[rows, D]` keys of `x: [1, rows, hidden]` at the positions from `start`, for a drafter to keep.
    pub(crate) fn context_keys(
        &self,
        x: &Tensor,
        start: usize,
        rotary: &Dsv4Rotary,
    ) -> Result<Tensor> {
        let (cos, sin) = rotary.cos_sin(&row_positions(&[start], x.dim(1)?, x.device())?)?;
        self.keys(x, rotary, &cos, &sin)?.squeeze(0)?.squeeze(0)
    }

    /// A block of `x: [B, S, hidden]` at the positions from each of `starts`, whose rows all attend to one another and
    /// to their sequence's `contexts`.
    pub(crate) fn forward_block(
        &self,
        x: &Tensor,
        starts: &[usize],
        contexts: &[&Tensor],
        rotary: &Dsv4Rotary,
    ) -> Result<Tensor> {
        let (cos, sin) = rotary.cos_sin(&row_positions(starts, x.dim(1)?, x.device())?)?;
        let (q, _) = self.queries(x, rotary, &cos, &sin)?;
        let kv = self.keys(x, rotary, &cos, &sin)?;
        let rows = contexts
            .iter()
            .enumerate()
            .map(|(row, context)| {
                let own = kv.get(row)?.squeeze(0)?;
                let kv = Tensor::cat(&[*context, &own], 0)?;
                mqa_sinks_attention(&q.narrow(0, row, 1)?, &kv, &self.sinks, None, self.scaling)
            })
            .collect::<Result<Vec<_>>>()?;
        self.output(&Tensor::cat(&rows, 0)?, rotary, &cos, &sin)
    }
}

// `[starts, rows]` F32 positions, each start's rows after it
fn row_positions(starts: &[usize], rows: usize, device: &Device) -> Result<Tensor> {
    #[allow(clippy::cast_precision_loss)]
    let positions = starts
        .iter()
        .flat_map(|&start| (start..start + rows).map(|position| position as f32))
        .collect::<Vec<_>>();
    Tensor::from_vec(positions, (starts.len(), rows), device)
}

// Single-KV-head attention with per-head sinks, avoiding 64x `repeat_kv` copies.
fn mqa_sinks_attention(
    q: &Tensor,
    kv: &Tensor,
    sinks: &Tensor,
    mask: Option<&Tensor>,
    scale: f64,
) -> Result<Tensor> {
    let (b, h, s, d) = q.dims4()?;
    debug_assert_eq!(b, 1);
    let total_kv = kv.dim(0)?;
    let dtype = q.dtype();

    let q_2d = q.contiguous()?.reshape((h * s, d))?;
    let kv_2d = kv.to_dtype(dtype)?.contiguous()?;
    let scores = (q_2d.matmul(&kv_2d.t()?.contiguous()?)? * scale)?.reshape((1, h, s, total_kv))?;
    let scores_f32 = scores.to_dtype(DType::F32)?;
    let probs = inference_quant::softmax_with_sinks(&scores_f32, sinks, mask)?;
    let out = probs
        .to_dtype(dtype)?
        .contiguous()?
        .reshape((h * s, total_kv))?
        .matmul(&kv_2d)?
        .reshape((1, h, s, d))?;
    Ok(out)
}

fn build_sliding_mask(
    q_len: usize,
    past_len: usize,
    raw_start: usize,
    raw_len: usize,
    sliding_window: usize,
    image_spans: &[Dsv4ImageSpan],
    device: &Device,
) -> Result<Tensor> {
    let mut vals = vec![f32::NEG_INFINITY; q_len * raw_len];
    for qi in 0..q_len {
        let q_pos = past_len + qi;
        let base_min = q_pos.saturating_sub(sliding_window.saturating_sub(1));
        let (min_k, max_k) = if let Some(sp) = image_spans
            .iter()
            .find(|sp| sp.start <= q_pos && q_pos <= sp.end)
        {
            (base_min.min(sp.start), sp.end)
        } else {
            (base_min, q_pos)
        };
        for ki in 0..raw_len {
            let k_pos = raw_start + ki;
            if k_pos >= min_k && k_pos <= max_k {
                vals[qi * raw_len + ki] = 0.0;
            }
        }
    }
    Tensor::from_vec(vals, (1, 1, q_len, raw_len), device)
}

fn build_hca_block_bias(
    q_len: usize,
    past_len: usize,
    comp_len: usize,
    compress_rate: usize,
    device: &Device,
) -> Result<Tensor> {
    let mut vals = vec![f32::NEG_INFINITY; q_len * comp_len];
    for qi in 0..q_len {
        let thresh = (past_len + qi + 1) / compress_rate;
        let limit = thresh.min(comp_len);
        let row = qi * comp_len;
        for c in 0..limit {
            vals[row + c] = 0.0;
        }
    }
    Tensor::from_vec(vals, (1, 1, q_len, comp_len), device)
}

#[allow(clippy::too_many_arguments)]
fn gather_paged_window(
    key_cache: &Tensor,
    value_cache: &Tensor,
    meta: &PagedAttentionInputMetadata,
    batch_size: usize,
    batch_idx: usize,
    query_len: usize,
    win_start: usize,
    total_len: usize,
    sliding_window: usize,
    head_dim: usize,
    target_dtype: DType,
) -> Result<Tensor> {
    let device = key_cache.device();
    let use_full = meta.sliding_slot_mappings.is_none()
        && meta
            .full_block_tables
            .as_ref()
            .and_then(|m| m.get(&device.location()))
            .is_some();
    let block_tables = if use_full {
        meta.full_block_tables
            .as_ref()
            .and_then(|m| m.get(&device.location()))
    } else {
        meta.block_tables
            .as_ref()
            .and_then(|m| m.get(&device.location()))
    }
    .ok_or_else(|| {
        inference_tensor::Error::msg("missing block_tables for DeepSeek-V4 paged gather")
    })?;
    let blk_size = match meta.block_size {
        Some(size) => size,
        None if key_cache.dims().len() == 4 => key_cache.dim(2)?,
        None => value_cache.dim(3)?,
    };
    let num_rows = block_tables.dim(0)?;
    let row_idx = if query_len > 1 && num_rows == batch_size * query_len {
        batch_idx * query_len + (query_len - 1)
    } else {
        batch_idx
    };
    let table_blocks = block_tables.dim(1)?;
    let start_blk = win_start / blk_size;
    let end_blk = total_len.div_ceil(blk_size);
    let table_start_blk = if use_full {
        0
    } else if let Some(ctx_len) = meta
        .paged_context_lens_cpu
        .as_deref()
        .and_then(|v| v.get(row_idx).copied())
    {
        let full_len = meta
            .full_paged_context_lens_cpu
            .as_deref()
            .and_then(|v| v.get(row_idx).copied())
            .unwrap_or(total_len);
        full_len.saturating_sub(ctx_len) / blk_size
    } else if end_blk <= table_blocks {
        0
    } else {
        inference_nn::paged_attention::block_aligned_sliding_window_start(
            total_len,
            query_len,
            sliding_window,
            blk_size,
        ) / blk_size
    };
    let rel_start = start_blk.saturating_sub(table_start_blk);
    let n_blk = end_blk.saturating_sub(start_blk);
    let row = block_tables
        .narrow(0, row_idx, 1)?
        .narrow(1, rel_start, n_blk)?
        .squeeze(0)?;
    let offset_in_blk = win_start - start_blk * blk_size;
    let take_len = total_len - win_start;
    if inference_nn::paged_attention::is_quant_cache(key_cache.dtype()) {
        let gathered = total_len - start_blk * blk_size;
        let ends = [
            0,
            u32::try_from(gathered).map_err(inference_tensor::Error::wrap)?,
        ];
        let (rows, _) = inference_nn::paged_attention::gather_quantized_kv(
            key_cache,
            value_cache,
            &row.unsqueeze(0)?,
            &Tensor::new(&ends, device)?,
            gathered,
            head_dim,
        )?;
        return rows
            .squeeze(1)?
            .narrow(0, offset_in_blk, take_len)?
            .to_dtype(target_dtype);
    }
    let flat = if key_cache.dims().len() == 4 {
        // HND layout: [num_blocks, 1, block_size, head_dim]
        key_cache
            .index_select(&row, 0)?
            .squeeze(1)?
            .contiguous()?
            .reshape((n_blk * blk_size, head_dim))?
    } else {
        // Standard layout (CUDA/CPU/Metal): value_cache is [num_blocks, 1, head_dim, block_size]
        value_cache
            .index_select(&row, 0)?
            .squeeze(1)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((n_blk * blk_size, head_dim))?
    };
    let window = flat.narrow(0, offset_in_blk, take_len)?;
    if window.dtype() == target_dtype {
        Ok(window)
    } else {
        window.to_dtype(target_dtype)
    }
}

fn load_ape(
    vb: &ShardedVarBuilder,
    compress_rate: usize,
    width: usize,
    name: &str,
) -> Result<Tensor> {
    let sub = vb.pp(name);
    if sub.contains_tensor("weight") {
        sub.get_with_hints_dtype(
            (compress_rate, width),
            "weight",
            Default::default(),
            DType::F32,
        )
    } else {
        vb.get_with_hints_dtype((compress_rate, width), name, Default::default(), DType::F32)
    }
}

pub(crate) fn softmax_dim1_f32(x: &Tensor) -> Result<Tensor> {
    let x_f32 = if x.dtype() == DType::F32 {
        x.clone()
    } else {
        x.to_dtype(DType::F32)?
    };
    inference_tensor::nn::ops::softmax(&x_f32, 1)
}

pub(crate) fn positions_tensor(
    first_pos: usize,
    stride: usize,
    count: usize,
    device: &Device,
) -> Result<Tensor> {
    let vals: Vec<f32> = (0..count)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let p = (first_pos + i * stride) as f32;
            p
        })
        .collect();
    Tensor::from_vec(vals, (count,), device)
}

#[derive(Clone, Copy)]
enum ScoringFunc {
    SqrtSoftplus,
    Sigmoid,
    Softmax,
}

impl ScoringFunc {
    fn parse(s: &str) -> Result<Self> {
        match s {
            "sqrtsoftplus" => Ok(Self::SqrtSoftplus),
            "sigmoid" => Ok(Self::Sigmoid),
            "softmax" => Ok(Self::Softmax),
            other => inference_tensor::bail!("unsupported DeepSeek-V4 scoring_func `{other}`"),
        }
    }

    fn apply(self, logits: &Tensor) -> Result<Tensor> {
        match self {
            Self::SqrtSoftplus => {
                // Numerically stable softplus: x for x > 20, else ln(1 + exp(x)).
                let thresh = Tensor::new(SOFTPLUS_THRESHOLD, logits.device())?
                    .broadcast_as(logits.shape())?;
                let large = logits.gt(&thresh)?;
                let safe_x = large.where_cond(&logits.zeros_like()?, logits)?;
                let sp = (safe_x.exp()? + 1.0)?.log()?;
                large.where_cond(logits, &sp)?.sqrt()
            }
            Self::Sigmoid => inference_tensor::nn::ops::sigmoid(logits),
            Self::Softmax => inference_tensor::nn::ops::softmax_last_dim(logits),
        }
    }
}

enum V4RouterKind {
    Hash { tid2eid: Tensor },
    TopK { e_score_correction_bias: Tensor },
}

struct V4Router {
    weight: Arc<dyn QuantMethod>,
    top_k: usize,
    scoring: ScoringFunc,
    norm_topk_prob: bool,
    routed_scaling_factor: f64,
    kind: V4RouterKind,
    bias_vl: Option<Tensor>,
}

impl V4Router {
    fn load(
        cfg: &DeepseekV4Config,
        is_hash: bool,
        vb_gate: ShardedVarBuilder,
        naming: Naming,
    ) -> Result<Self> {
        let weight = inference_quant::linear_no_bias(
            cfg.hidden_size,
            cfg.n_routed_experts,
            &None,
            vb_gate.clone(),
        )?;
        let scoring = ScoringFunc::parse(&cfg.scoring_func)?;
        let kind = if is_hash {
            // Load on CPU first so I64/I32 -> U32 conversion succeeds across all backends.
            let dev = vb_gate.device().clone();
            let cpu_vb = vb_gate.clone().set_device(Device::Cpu);
            let tid_sub = cpu_vb.pp("tid2eid");
            let tid2eid = if tid_sub.contains_tensor("weight") {
                tid_sub.get_with_hints_dtype(
                    (cfg.vocab_size, cfg.num_experts_per_tok),
                    "weight",
                    Default::default(),
                    DType::I32,
                )?
            } else {
                cpu_vb.get_with_hints_dtype(
                    (cfg.vocab_size, cfg.num_experts_per_tok),
                    "tid2eid",
                    Default::default(),
                    DType::I64,
                )?
            };
            let tid2eid = tid2eid.to_dtype(DType::U32)?.to_device(&dev)?;
            V4RouterKind::Hash { tid2eid }
        } else {
            let bias = vb_gate.get_with_hints_dtype(
                cfg.n_routed_experts,
                naming.gate_bias(),
                Default::default(),
                DType::F32,
            )?;
            V4RouterKind::TopK {
                e_score_correction_bias: bias,
            }
        };
        let bias_vl = if vb_gate.contains_tensor("bias_vl") {
            Some(vb_gate.get_with_hints_dtype(
                cfg.n_routed_experts,
                "bias_vl",
                Default::default(),
                DType::F32,
            )?)
        } else {
            None
        };
        Ok(Self {
            weight,
            top_k: cfg.num_experts_per_tok,
            scoring,
            norm_topk_prob: cfg.norm_topk_prob,
            routed_scaling_factor: cfg.routed_scaling_factor,
            kind,
            bias_vl,
        })
    }

    fn add_residual(&self, uvb: &UnVarBuilder, naming: Naming) {
        add_layer(uvb, &self.weight);
        match &self.kind {
            V4RouterKind::Hash { tid2eid } => uvb.add_tensor("tid2eid", tid2eid.clone()),
            V4RouterKind::TopK {
                e_score_correction_bias,
            } => uvb.add_tensor(naming.gate_bias(), e_score_correction_bias.clone()),
        }
        if let Some(bias) = &self.bias_vl {
            uvb.add_tensor("bias_vl", bias.clone());
        }
    }

    fn route(
        &self,
        x_flat: &Tensor,
        input_ids_flat: &Tensor,
        image_mask_flat: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let logits = self.weight.forward(x_flat)?.to_dtype(DType::F32)?;
        let scores = self.scoring.apply(&logits)?;
        let indices = match (&self.kind, image_mask_flat.zip(self.bias_vl.as_ref())) {
            (V4RouterKind::Hash { tid2eid }, None) => {
                let ids = input_ids_flat
                    .to_device(tid2eid.device())?
                    .to_dtype(DType::U32)?;
                tid2eid.index_select(&ids, 0)?
            }
            (V4RouterKind::Hash { tid2eid }, Some((mask, bias_vl))) => {
                let ids = input_ids_flat
                    .to_device(tid2eid.device())?
                    .to_dtype(DType::U32)?;
                let mask_tid = mask.to_device(tid2eid.device())?.to_dtype(DType::U8)?;
                let zeros = ids.zeros_like()?;
                let safe_ids = mask_tid.where_cond(&zeros, &ids)?;
                let hash_indices = tid2eid.index_select(&safe_ids, 0)?;
                let vl_indices = scores
                    .broadcast_add(&bias_vl.unsqueeze(0)?)?
                    .topk(self.top_k)?
                    .indices;
                let mask_scores = mask
                    .to_device(scores.device())?
                    .to_dtype(DType::U8)?
                    .unsqueeze(1)?
                    .broadcast_as(hash_indices.shape())?;
                mask_scores.where_cond(&vl_indices, &hash_indices)?
            }
            (
                V4RouterKind::TopK {
                    e_score_correction_bias,
                },
                None,
            ) => {
                let choice = scores.broadcast_add(&e_score_correction_bias.unsqueeze(0)?)?;
                choice.topk(self.top_k)?.indices
            }
            (
                V4RouterKind::TopK {
                    e_score_correction_bias,
                },
                Some((mask, bias_vl)),
            ) => {
                let mask_scores = mask
                    .to_device(scores.device())?
                    .to_dtype(DType::U8)?
                    .unsqueeze(1)?
                    .broadcast_as(scores.shape())?;
                let bias_vl_b = bias_vl.unsqueeze(0)?.broadcast_as(scores.shape())?;
                let bias_b = e_score_correction_bias
                    .unsqueeze(0)?
                    .broadcast_as(scores.shape())?;
                let eff_bias = mask_scores.where_cond(&bias_vl_b, &bias_b)?;
                (scores.clone() + eff_bias)?.topk(self.top_k)?.indices
            }
        };
        let mut weights = scores.gather(&indices, 1)?;
        if self.norm_topk_prob {
            let denom = (weights.sum_keepdim(D::Minus1)? + RENORM_EPS)?;
            weights = weights.broadcast_div(&denom)?;
        }
        weights = (weights * self.routed_scaling_factor)?;
        Ok((indices, weights))
    }
}

struct ClampedSharedMlp {
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
    limit: f64,
}

impl ClampedSharedMlp {
    fn load(cfg: &DeepseekV4Config, vb: ShardedVarBuilder, naming: Naming) -> Result<Self> {
        let inter = cfg.moe_intermediate_size * cfg.n_shared_experts;
        let [gate_name, up_name, down_name] = naming.mlp_projections();
        let gate_proj = inference_quant::linear_no_bias(
            cfg.hidden_size,
            inter,
            &cfg.quantization_config,
            vb.pp(gate_name),
        )?;
        let up_proj = inference_quant::linear_no_bias(
            cfg.hidden_size,
            inter,
            &cfg.quantization_config,
            vb.pp(up_name),
        )?;
        let down_proj = inference_quant::linear_no_bias(
            inter,
            cfg.hidden_size,
            &cfg.quantization_config,
            vb.pp(down_name),
        )?;
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
            limit: cfg.swiglu_limit,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate = self.gate_proj.forward(x)?;
        let up = self.up_proj.forward(x)?;
        let hidden = clamped_silu_mul(&gate, &up, self.limit, self.limit)?;
        self.down_proj.forward(&hidden)
    }
}

pub(crate) struct DeepseekV4SparseMoe {
    router: V4Router,
    experts: MoEExperts,
    shared_experts: Option<ClampedSharedMlp>,
}

impl DeepseekV4SparseMoe {
    pub(crate) fn load(
        cfg: &DeepseekV4Config,
        is_hash: bool,
        vb_mlp: ShardedVarBuilder,
        layer_device: Device,
        comm: &Arc<inference_quant::Comm>,
        loading_isq: bool,
        naming: Naming,
    ) -> Result<Self> {
        let router = V4Router::load(cfg, is_hash, vb_mlp.pp("gate"), naming)?;
        let expert_proj_names = if naming.upstream {
            ExpertProjNames::MIXTRAL
        } else {
            ExpertProjNames::DEFAULT
        };
        let moe_cfg = MoEExpertsConfig {
            num_experts: cfg.n_routed_experts,
            num_experts_per_tok: cfg.num_experts_per_tok,
            hidden_size: cfg.hidden_size,
            moe_intermediate_size: cfg.moe_intermediate_size,
            expert_proj_names,
            gated: true,
        };
        let experts = MoEExperts::new(
            &moe_cfg,
            vb_mlp.clone(),
            layer_device,
            comm,
            loading_isq,
            &cfg.quantization_config,
            Activation::silu_of_clamped(cfg.swiglu_limit),
        )?;
        let shared_experts = if cfg.n_shared_experts > 0 {
            Some(ClampedSharedMlp::load(
                cfg,
                vb_mlp.pp("shared_experts"),
                naming,
            )?)
        } else {
            None
        };
        Ok(Self {
            router,
            experts,
            shared_experts,
        })
    }

    fn add_residual(&self, uvb: &UnVarBuilder, naming: Naming, with_projections: bool) {
        self.router.add_residual(&uvb.pp("gate"), naming);
        if let Some(shared) = self.shared_experts.as_ref().filter(|_| with_projections) {
            let uvb = uvb.pp("shared_experts");
            let [gate, up, down] = naming.mlp_projections();
            add_layer(&uvb.pp(gate), &shared.gate_proj);
            add_layer(&uvb.pp(up), &shared.up_proj);
            add_layer(&uvb.pp(down), &shared.down_proj);
        }
    }

    pub(crate) fn forward(
        &self,
        x: &Tensor,
        input_ids_flat: &Tensor,
        image_mask_flat: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, s, h) = x.dims3()?;
        let flat = x.reshape((b * s, h))?;
        let (topk_ids, topk_weights) = self.router.route(&flat, input_ids_flat, image_mask_flat)?;
        let routed = self.experts.forward(x, topk_weights, &topk_ids)?;
        if let Some(shared) = &self.shared_experts {
            routed + shared.forward(x)?
        } else {
            Ok(routed)
        }
    }
}

// a layer's rotaries, over its own keys and the compressed ones
fn rotaries(cfg: &DeepseekV4Config, device: &Device) -> Result<[Dsv4Rotary; 2]> {
    let main = Dsv4RopeSpec::Default {
        theta: cfg.main_rope_theta(),
    };
    let dim = cfg.qk_rope_head_dim();
    Ok([
        Dsv4Rotary::new(dim, main, device)?,
        Dsv4Rotary::new(dim, cfg.compress_rope_params(), device)?,
    ])
}

pub(crate) fn into_streams(embeds: &Tensor, streams: usize) -> Result<Tensor> {
    let (b, s, hidden) = embeds.dims3()?;
    embeds
        .unsqueeze(2)?
        .expand((b, s, streams, hidden))?
        .contiguous()
}

/// F32 weights that take the first of a chunk's streams alone.
pub(crate) fn first_stream(shape: (usize, usize, usize), device: &Device) -> Result<Tensor> {
    let (batch, tokens, streams) = shape;
    let mut weights = vec![0f32; streams];
    weights[0] = 1.;
    Tensor::from_vec(weights, (1, 1, streams), device)?
        .broadcast_as((batch, tokens, streams))?
        .contiguous()
}

pub(crate) struct DeepseekV4Layer {
    pub(crate) attn_hc: HyperConnection,
    pub(crate) ffn_hc: HyperConnection,
    pub(crate) input_layernorm: RmsNorm,
    pub(crate) post_attention_layernorm: RmsNorm,
    pub(crate) self_attn: DeepseekV4Attention,
    pub(crate) mlp: DeepseekV4SparseMoe,
    engram: Option<Engram>,
}

// a layer's weights where they go, and what else it is built from
struct LayerParts {
    vb: ShardedVarBuilder,
    vb_quant: ShardedVarBuilder,
    layer_idx: usize,
    device: Device,
    comm: Arc<inference_quant::Comm>,
    is_hash: bool,
    loading_isq: bool,
    attention: AttentionImplementation,
}

impl DeepseekV4Layer {
    fn load(
        cfg: &DeepseekV4Config,
        kind: Dsv4LayerKind,
        naming: Naming,
        site: LayerSite<'_>,
    ) -> Result<Self> {
        let LayerSite {
            vb: vb_l,
            mapper,
            layer_idx,
            device,
            loading_isq,
            attention,
        } = site;
        Self::load_parts(
            cfg,
            kind,
            naming,
            LayerParts {
                vb: mapper.set_device(layer_idx, vb_l.clone(), false),
                vb_quant: mapper.set_device(layer_idx, vb_l, loading_isq),
                layer_idx,
                device,
                comm: mapper.get_comm_for(layer_idx)?,
                is_hash: cfg.is_hash_layer(layer_idx),
                loading_isq,
                attention,
            },
        )
    }

    /// A drafter's layer, which attends over the window alone and routes by score.
    pub(crate) fn load_drafting(
        cfg: &DeepseekV4Config,
        naming: Naming,
        vb: ShardedVarBuilder,
        layer_idx: usize,
        site: &crate::deepseek_v4_mtp::DrafterSite<'_>,
        loading_isq: bool,
    ) -> Result<Self> {
        Self::load_parts(
            cfg,
            Dsv4LayerKind::Sliding,
            naming,
            LayerParts {
                vb: site.mapper.set_nm_device(vb.clone(), false),
                vb_quant: site.mapper.set_nm_device(vb, loading_isq),
                layer_idx,
                device: site.device.clone(),
                comm: site.mapper.get_comm_for(cfg.num_hidden_layers)?,
                is_hash: false,
                loading_isq,
                attention: site.attention,
            },
        )
    }

    fn load_parts(
        cfg: &DeepseekV4Config,
        kind: Dsv4LayerKind,
        naming: Naming,
        parts: LayerParts,
    ) -> Result<Self> {
        let LayerParts {
            vb: vb_l_nm,
            vb_quant: vb_l_q,
            layer_idx,
            device,
            comm,
            is_hash,
            loading_isq,
            attention,
        } = parts;
        let (attn_hc, ffn_hc) = if naming.upstream {
            (
                HyperConnection::load(
                    cfg.hidden_size,
                    cfg.hc_mult,
                    cfg.hc_sinkhorn_iters,
                    cfg.hc_eps,
                    cfg.rms_norm_eps,
                    &vb_l_nm,
                    Some("hc_attn"),
                )?,
                HyperConnection::load(
                    cfg.hidden_size,
                    cfg.hc_mult,
                    cfg.hc_sinkhorn_iters,
                    cfg.hc_eps,
                    cfg.rms_norm_eps,
                    &vb_l_nm,
                    Some("hc_ffn"),
                )?,
            )
        } else {
            (
                HyperConnection::load(
                    cfg.hidden_size,
                    cfg.hc_mult,
                    cfg.hc_sinkhorn_iters,
                    cfg.hc_eps,
                    cfg.rms_norm_eps,
                    &vb_l_nm.pp("attn_hc"),
                    None,
                )?,
                HyperConnection::load(
                    cfg.hidden_size,
                    cfg.hc_mult,
                    cfg.hc_sinkhorn_iters,
                    cfg.hc_eps,
                    cfg.rms_norm_eps,
                    &vb_l_nm.pp("ffn_hc"),
                    None,
                )?,
            )
        };

        let input_layernorm = RmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb_l_nm.pp(naming.attn_norm_name()),
        )?;
        let post_attention_layernorm = RmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb_l_nm.pp(naming.ffn_norm_name()),
        )?;
        let paged_attn = match attention {
            AttentionImplementation::Eager => None,
            AttentionImplementation::PagedAttention => Some(PagedAttention::new(&device)?),
        };
        let self_attn = DeepseekV4Attention::load(
            cfg,
            layer_idx,
            kind,
            vb_l_q.pp(naming.attn_name()),
            naming,
            paged_attn,
        )?;
        let engram_vb = vb_l_q.pp("engram");
        let engram = Engram::load(
            cfg,
            layer_idx,
            &engram_vb,
            &vb_l_nm.pp("engram").set_device(Device::Cpu),
        )?;
        let mlp = DeepseekV4SparseMoe::load(
            cfg,
            is_hash,
            vb_l_q.pp(naming.mlp_name()),
            device.clone(),
            &comm,
            loading_isq,
            naming,
        )?;

        Ok(Self {
            attn_hc,
            ffn_hc,
            input_layernorm,
            post_attention_layernorm,
            self_attn,
            mlp,
            engram,
        })
    }

    /// The residual streams `(batch, tokens, streams, hidden)`. V4.1 collapses them for each block by the weights the
    /// block before it made, `carried`, where V4 has each block use its own.
    pub(crate) fn forward(
        &self,
        streams: &Tensor,
        mut carried: Option<&mut Tensor>,
        input_ids_flat: &Tensor,
        image_mask: Option<&Tensor>,
        attend: impl FnOnce(&DeepseekV4Attention, &Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let mut weights = |made: Tensor| match carried.as_deref_mut() {
            Some(carried) => std::mem::replace(carried, made),
            None => made,
        };
        let (made, attn_mix) = self.attn_hc.mixes(streams)?;
        let collapsed = collapse(streams, &weights(made))?;
        let attn_out = attend(&self.self_attn, &self.input_layernorm.forward(&collapsed)?)?;
        let streams = self.attn_hc.post_merge(&attn_out, streams, &attn_mix)?;
        let (made, ffn_mix) = self.ffn_hc.mixes(&streams)?;
        let collapsed = collapse(&streams, &weights(made))?;
        let normed = self.post_attention_layernorm.forward(&collapsed)?;
        let mlp_out = self.mlp.forward(&normed, input_ids_flat, image_mask)?;
        self.ffn_hc.post_merge(&mlp_out, &streams, &ffn_mix)
    }

    // the layer a run streams: a hash layer routes by its token ids
    fn streamed(cfg: &DeepseekV4Config, on: &BuildOn<'_>, naming: Naming) -> Result<RunLayer> {
        let layer_idx = on.unit.start;
        let kinds = cfg.resolved_layer_kinds()?;
        let site = on.site(layer_idx);
        let layer = Self::load(cfg, kinds[layer_idx], naming, site)?;
        let [main, compress] = rotaries(cfg, on.device)?;
        let by_id = cfg.is_hash_layer(layer_idx);
        Ok(Box::new(move |xs, run| {
            let ids = match run.ids {
                Some(rows) => Tensor::new(rows.concat(), run.device)?,
                None if by_id => {
                    inference_tensor::bail!("a layer routed by token ids streams with them")
                }
                None => Tensor::zeros(run.batch * run.tokens, DType::U32, run.device)?,
            };
            let mut cache = run.cache();
            let mut pool =
                inference_nn::kv_cache::Dsv4CompressorPool::new(kinds.clone(), run.batch);
            let (offsets, slots) = (vec![0; run.batch], (0..run.batch).collect::<Vec<_>>());
            layer.forward(xs, None, &ids, None, |attn, xn| {
                attn.forward(
                    xn,
                    &offsets,
                    &slots,
                    &main,
                    &compress,
                    Some(&mut cache),
                    Some(&mut pool),
                    None,
                    None,
                    None,
                    None,
                    &mut [],
                )
            })
        }))
    }

    /// What ISQ leaves alone, under the checkpoint's names; `with_projections` where it takes the experts alone.
    pub(crate) fn add_residual(&self, uvb: &UnVarBuilder, naming: Naming, with_projections: bool) {
        if naming.upstream {
            self.attn_hc.add_residual(uvb, Some("hc_attn"));
            self.ffn_hc.add_residual(uvb, Some("hc_ffn"));
        } else {
            self.attn_hc.add_residual(&uvb.pp("attn_hc"), None);
            self.ffn_hc.add_residual(&uvb.pp("ffn_hc"), None);
        }
        uvb.pp(naming.attn_norm_name()).add(&self.input_layernorm);
        uvb.pp(naming.ffn_norm_name())
            .add(&self.post_attention_layernorm);
        self.self_attn
            .add_residual(&uvb.pp(naming.attn_name()), naming, with_projections);
        self.mlp
            .add_residual(&uvb.pp(naming.mlp_name()), naming, with_projections);
        if let Some(engram) = &self.engram {
            engram.add_residual(&uvb.pp("engram"), with_projections);
        }
    }
}

pub(crate) fn add_hyper_head(head: &HyperHead, uvb: &UnVarBuilder, naming: Naming) {
    if naming.upstream {
        head.add_residual(uvb, "hc_head");
    } else {
        head.add_residual(&uvb.pp("hc_head"), "hc");
    }
}

pub(crate) struct Dsv4SpecCapture {
    pub(crate) hidden: Tensor,
    pub(crate) seqlen_offsets: Vec<usize>,
}

pub(crate) struct Dsv4PendingPromptTail {
    pub(crate) position: usize,
    pub(crate) hidden: Tensor,
}

pub struct DeepseekV4 {
    // where a run builds the layers one at a time, and none are loaded
    stream: Option<StackStream>,
    naming: Naming,
    embed_tokens: Arc<dyn QuantMethod>,
    pub(crate) layers: Vec<DeepseekV4Layer>,
    // none in V4.1, whose last layer makes the weights
    pub(crate) hc_head: Option<HyperHead>,
    pub(crate) norm: RmsNorm,
    engram_hash: Option<EngramHash>,
    pub(crate) lm_head: Arc<dyn QuantMethod>,
    main_rotaries: Vec<Dsv4Rotary>,
    pub(crate) compress_rotaries: Vec<Dsv4Rotary>,
    pub(crate) mtp: Option<crate::deepseek_v4_mtp::DeepseekV4MtpHead>,
    pub(crate) dspark: Option<crate::deepseek_v4_dspark::DsparkDrafter>,
    pub(crate) mtp_n_predict: AtomicUsize,
    pub(crate) mtp_auto_depth: AtomicBool,
    pub(crate) mtp_primary_depth: AtomicUsize,
    pub(crate) store_spec_hidden: AtomicBool,
    pub(crate) last_spec_capture: Mutex<Option<Dsv4SpecCapture>>,
    pub(crate) pending_prompt_tails: Mutex<HashMap<usize, Dsv4PendingPromptTail>>,
    pub(crate) draft_lm_head: Mutex<Option<Arc<dyn QuantMethod>>>,
    pub(crate) verify_rollback: Mutex<Option<Vec<Dsv4LayerRollbackEntry>>>,
    hc_mult: usize,
    dtype: DType,
    pub(crate) device: Device,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
    pub(crate) cache: EitherCache,
    cfg: ModelConfigMetadata,
    max_seq_len: usize,
}

impl DeepseekV4 {
    pub fn new(
        cfg: &DeepseekV4Config,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let cfg = &cfg.with_expert_dtype()?;
        let mapper = normal_loading_metadata.mapper;
        let real_device = normal_loading_metadata.real_device;
        let loading_isq = normal_loading_metadata.loading_isq;
        let dtype = vb.dtype();
        let naming = Naming::detect(&vb);
        let vb_root = naming.root(&vb);

        let embed_tokens = embedding_with_legacy_tied_uqff(
            cfg.vocab_size,
            cfg.hidden_size,
            mapper.set_nm_device(vb_root.pp(naming.embed_name()), false),
            cfg.tie_word_embeddings
                .then(|| mapper.set_nm_device(vb.pp(naming.lm_head_name()), false)),
            &cfg.quantization_config,
        )?;
        let norm = RmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            mapper.set_nm_device(vb_root.pp("norm"), false),
        )?;
        let (vb_head, head_prefix) = match naming.upstream {
            true => (vb_root.clone(), Some("hc_head")),
            false => (vb_root.pp("hc_head"), None),
        };
        let hc_head = match cfg.v41.is_some() {
            true => None,
            false => Some(HyperHead::load(
                cfg.hidden_size,
                cfg.hc_mult,
                cfg.hc_eps,
                cfg.rms_norm_eps,
                &mapper.set_nm_device(vb_head, false),
                head_prefix,
            )?),
        };
        let engram_hash = cfg.has_engram().then(|| EngramHash::new(cfg)).transpose()?;
        let lm_head = if cfg.tie_word_embeddings {
            embed_tokens.clone()
        } else {
            inference_quant::linear_no_bias(
                cfg.hidden_size,
                cfg.vocab_size,
                &cfg.quantization_config,
                mapper.set_nm_device(vb.pp(naming.lm_head_name()), loading_isq),
            )?
        };

        let layer_kinds = cfg.resolved_layer_kinds()?;
        let vb_layers = vb_root.pp("layers");
        let streamed = crate::decoder::layers_streamed();
        if streamed && hc_head.is_none() {
            inference_tensor::bail!(
                "DeepSeek V4.1's layers read one another's compressed keys, so they don't run one at a time"
            );
        }
        let loaded = if streamed { 0 } else { layer_kinds.len() };
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut main_rotaries = Vec::with_capacity(cfg.num_hidden_layers);
        let mut compress_rotaries = Vec::with_capacity(cfg.num_hidden_layers);
        let mut layer_devices = (0..cfg.num_hidden_layers)
            .map(|layer| {
                mapper
                    .device_for(layer, false)
                    .unwrap_or(&real_device)
                    .clone()
            })
            .collect::<Vec<_>>();

        for (layer_idx, &kind) in NiceProgressBar::<_, 'b'>(
            layer_kinds[..loaded].iter().enumerate(),
            "Loading repeating layers",
            &normal_loading_metadata.multi_progress,
        ) {
            let device = mapper
                .device_for(layer_idx, false)
                .unwrap_or(&real_device)
                .clone();
            layers.push(DeepseekV4Layer::load(
                cfg,
                kind,
                naming,
                LayerSite {
                    vb: vb_layers.pp(layer_idx),
                    mapper: &*mapper,
                    layer_idx,
                    device: device.clone(),
                    loading_isq,
                    attention: attention_mechanism,
                },
            )?);
            let [main, compress] = rotaries(cfg, &device)?;
            main_rotaries.push(main);
            compress_rotaries.push(compress);
        }

        let (mut mtp, mut dspark) = (None, None);
        if cfg.mtp {
            let site = crate::deepseek_v4_mtp::DrafterSite {
                mapper: mapper.as_ref(),
                device: &real_device,
                attention: attention_mechanism,
            };
            match crate::deepseek_v4_mtp::load_drafter(vb.clone(), dtype, cfg, &site, loading_isq)?
            {
                crate::deepseek_v4_mtp::Drafter::Mtp(head) => {
                    layer_devices.push(real_device.clone());
                    mtp = Some(*head);
                }
                crate::deepseek_v4_mtp::Drafter::Dspark(drafter) => dspark = Some(*drafter),
            }
        }
        let total_kv_layers = cfg.num_hidden_layers + usize::from(mtp.is_some());

        // One minimal auxiliary recurrent sentinel keeps HybridCache's slot allocator active
        // while `Dsv4CompressorPool` owns the per-slot HCA/CSA buffers and compressed KV streams.
        let cache = HybridCache::new(
            HybridCacheConfig {
                initial_capacity: None,
                layer_types: vec![HybridLayerType::Attention; total_kv_layers],
                max_seq_len: cfg.max_position_embeddings,
                recurrent: RecurrentLayerConfig {
                    conv_dim: 0,
                    conv_width: 1,
                    state: RecurrentStateSpec::Opaque { dims: vec![1] },
                    recurrent_dtype: Some(DType::F32),
                },
                auxiliary: vec![AuxiliaryRecurrent {
                    layer: 0,
                    config: RecurrentLayerConfig {
                        conv_dim: 0,
                        conv_width: 1,
                        state: RecurrentStateSpec::Opaque { dims: vec![1] },
                        recurrent_dtype: Some(DType::F32),
                    },
                }],
            },
            DType::F32,
            &layer_devices,
        )?
        .with_dsv4_compressor(layer_kinds);

        let (hc_mult, stream_head) = (cfg.hc_mult, hc_head.clone());
        let stream = stream_head.filter(|_| streamed).map(|hc_head| {
            let (norm, build_spec) = (norm.clone(), cfg.clone());
            StackStream {
                units: one_by_one(cfg.num_hidden_layers),
                vb_l: vb_layers.clone(),
                build: Box::new(move |on| DeepseekV4Layer::streamed(&build_spec, on, naming)),
                weights: OuterWeights {
                    vocab_size: cfg.vocab_size,
                    hidden_size: cfg.hidden_size,
                    quantization_config: cfg.quantization_config.clone(),
                    embed_prefix: Some(vb_root.pp(naming.embed_name()).prefix()),
                    head_prefix: (!cfg.tie_word_embeddings)
                        .then(|| vb.pp(naming.lm_head_name()).prefix()),
                },
                device: real_device.clone(),
                dtype,
                embed_tokens: embed_tokens.clone(),
                embedded: Box::new(move |xs| into_streams(&xs, hc_mult)),
                norm: Box::new(move |xs| norm.forward(&hc_head.forward(&xs)?)),
                lm_head: lm_head.clone(),
                finish: unchanged(),
            }
        });

        let meta = ModelConfigMetadata {
            max_seq_len: cfg.max_position_embeddings,
            num_layers: total_kv_layers,
            hidden_size: cfg.hidden_size,
            num_kv_heads: cfg.num_key_value_heads,
            num_attn_heads: cfg.num_attention_heads,
            sliding_window: Some(cfg.sliding_window),
            k_head_dim: cfg.head_dim,
            v_head_dim: cfg.head_dim,
            kv_cache_layout: inference_nn::paged_attention::KvCacheLayout::Standard,
        };

        Ok(Self {
            stream,
            naming,
            embed_tokens,
            layers,
            hc_head,
            norm,
            engram_hash,
            lm_head,
            main_rotaries,
            compress_rotaries,
            mtp,
            dspark,
            mtp_n_predict: AtomicUsize::new(0),
            mtp_auto_depth: AtomicBool::new(false),
            mtp_primary_depth: AtomicUsize::new(0),
            store_spec_hidden: AtomicBool::new(false),
            last_spec_capture: Mutex::new(None),
            pending_prompt_tails: Mutex::new(HashMap::new()),
            draft_lm_head: Mutex::new(None),
            verify_rollback: Mutex::new(None),
            hc_mult: cfg.hc_mult,
            dtype,
            device: real_device,
            mapper,
            cache: EitherCache::Hybrid(Arc::new(Mutex::new(cache))),
            cfg: meta,
            max_seq_len: cfg.max_position_embeddings,
        })
    }

    pub fn embed(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.embed_tokens.embedding_forward(input_ids, self.dtype)
    }

    pub(crate) fn embed_for_mtp(&self, input_ids: &Tensor) -> Result<Tensor> {
        match self
            .mtp
            .as_ref()
            .and_then(|head| head.embed_tokens.as_ref())
        {
            Some(embed) => embed.embedding_forward(input_ids, self.dtype),
            None => self.embed(input_ids),
        }
    }

    pub fn forward_embeds(
        &self,
        embeds: Tensor,
        input_ids: &Tensor,
        image_mask: Option<&Tensor>,
        image_spans: Option<&[Vec<Dsv4ImageSpan>]>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let (b, s) = input_ids.dims2()?;
        let seqlen_offsets = ctx.seqlen_offsets().to_vec();
        let slots: Vec<usize> = if let Some(host_slots) = ctx
            .recurrent_metadata()
            .and_then(|m| m.state_indices_host())
        {
            host_slots.iter().map(|&idx| idx as usize).collect()
        } else {
            (0..b).collect()
        };

        *self.verify_rollback.lock().expect("dsv4 rollback poisoned") = None;
        let is_verify = self.store_spec_hidden.load(Ordering::Relaxed)
            && s > 1
            && ctx
                .recurrent_metadata()
                .map_or(seqlen_offsets.iter().any(|&o| o > 0), |m| {
                    m.batch_kind() == RecurrentBatchKind::SpeculativeDecode
                });
        let mut rollback_entries = is_verify.then(Vec::new);

        let mut cache = self.cache.hybrid();
        // Direct non-pipeline calls start fresh when seqlen_offsets[bi] == 0.
        if ctx.recurrent_metadata().is_none() {
            if let Some(pool) = cache.dsv4_compressor_mut() {
                for bi in 0..b {
                    if seqlen_offsets[bi] == 0 {
                        pool.reset_slot(slots[bi]);
                    }
                }
            }
            // the rows share one length
            if seqlen_offsets.iter().all(|&past| past == 0) {
                for layer in &mut cache.caches {
                    if let HybridLayerCache::Attention(kv) = layer {
                        kv.reset();
                    }
                }
            }
        }

        let input_ids_flat = input_ids.reshape((b * s,))?;
        let mut hidden_streams = into_streams(&embeds, self.hc_mult)?;
        let mut carried = match &self.hc_head {
            Some(_) => None,
            None => Some(first_stream((b, s, self.hc_mult), &self.device)?),
        };
        let mut handed = vec![Handed::default(); b];
        // an image's tokens see one another both ways in V4 alone
        let image_spans = image_spans.filter(|_| carried.is_none());
        let window = match (&self.engram_hash, ctx.token_window()) {
            (None, _) => None,
            (Some(hash), Some(window)) => Some((hash, window)),
            (Some(_), None) => {
                inference_tensor::bail!("Engram reads the tokens before a chunk, and got none")
            }
        };

        let tapped = self
            .dspark
            .as_ref()
            .filter(|_| self.store_spec_hidden.load(Ordering::Relaxed));
        let mut taps = Vec::new();

        let paged = ctx.paged_metadata();

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            hidden_streams = self.mapper.map(hidden_streams, layer_idx)?;
            if let Some(carried) = &mut carried {
                *carried = carried.to_device(hidden_streams.device())?;
            }
            if let Some((engram, (hash, window))) = layer.engram.as_ref().zip(window) {
                hidden_streams = engram.forward(&hidden_streams, hash, window)?;
            }
            // V4.1's drafter reads what goes into a layer
            let taps_here = tapped.is_some_and(|dspark| dspark.taps(layer_idx));
            if taps_here && carried.is_some() {
                taps.push(hidden_streams.mean(2)?.to_device(&self.device)?);
            }
            let (kv_cache, dsv4_pool) = cache.attention_and_dsv4_mut(layer_idx);
            let (layer_paged_kv, layer_paged_meta) = match &paged {
                Some((caches, meta)) => (caches.get(layer_idx), Some(*meta)),
                None => (None, None),
            };
            let attend = |attn: &DeepseekV4Attention, xn: &Tensor| {
                attn.forward(
                    xn,
                    &seqlen_offsets,
                    &slots,
                    &self.main_rotaries[layer_idx],
                    &self.compress_rotaries[layer_idx],
                    kv_cache,
                    dsv4_pool,
                    layer_paged_kv,
                    layer_paged_meta,
                    image_spans,
                    rollback_entries.as_mut(),
                    &mut handed,
                )
            };
            hidden_streams = layer.forward(
                &hidden_streams,
                carried.as_mut(),
                &input_ids_flat,
                image_mask,
                attend,
            )?;
            if taps_here && carried.is_none() {
                taps.push(hidden_streams.mean(2)?.to_device(&self.device)?);
            }
        }

        if let Some(entries) = rollback_entries {
            *self.verify_rollback.lock().expect("dsv4 rollback poisoned") = Some(entries);
        }

        hidden_streams = hidden_streams.to_device(&self.device)?;
        if self.store_spec_hidden.load(Ordering::Relaxed) {
            *self
                .last_spec_capture
                .lock()
                .expect("dsv4 spec capture poisoned") = Some(Dsv4SpecCapture {
                hidden: match taps.is_empty() {
                    true => hidden_streams.clone(),
                    false => Tensor::cat(&taps, D::Minus1)?,
                },
                seqlen_offsets,
            });
        }
        let collapsed = match (&self.hc_head, &carried) {
            (Some(head), _) => head.forward(&hidden_streams)?,
            (None, Some(weights)) => collapse(&hidden_streams, &weights.to_device(&self.device)?)?,
            (None, None) => unreachable!("V4.1 carries its weights"),
        };
        let x = self.norm.forward(&collapsed)?;
        let x = ctx.logits(&x)?;
        ctx.lm_head(&*self.lm_head, &x)
    }
}

impl DeepseekV4 {
    // under the checkpoint's own names, which the quantized layers keep too
    fn residual(&self, with_projections: bool) -> Vec<(String, Tensor)> {
        let naming = self.naming;
        let uvb = UnVarBuilder::new();
        let root = uvb.pp(if naming.upstream { "" } else { "model" });
        root.pp(naming.embed_name()).add(&self.embed_tokens);
        root.pp("norm").add(&self.norm);
        if let Some(head) = &self.hc_head {
            add_hyper_head(head, &root, naming);
        }
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            layer.add_residual(&root.pp("layers").pp(layer_idx), naming, with_projections);
        }
        if with_projections {
            add_layer(&uvb.pp(naming.lm_head_name()), &self.lm_head);
        }
        if let Some(mtp) = &self.mtp {
            mtp.add_residual_tensors(&uvb, with_projections);
        }
        if let Some(dspark) = &self.dspark {
            dspark.add_residual_tensors(&uvb, with_projections);
        }
        uvb.to_safetensors()
    }
}

impl IsqModel for DeepseekV4 {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        self.residual(false)
    }

    fn residual_tensors_moe_experts_only(&self) -> Option<Vec<(String, Tensor)>> {
        Some(self.residual(true))
    }
}

impl NormalModel for DeepseekV4 {
    fn layer_stream(&self) -> Option<&dyn crate::model::LayerStream> {
        self.stream.as_ref().map(|stream| stream as _)
    }

    fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let embeds = self.embed(input_ids)?;
        self.forward_embeds(embeds, input_ids, None, None, ctx)
    }

    fn token_window(&self) -> Option<usize> {
        self.engram_hash.as_ref().map(EngramHash::preceding)
    }

    fn cache(&self) -> &EitherCache {
        &self.cache
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    fn config(&self) -> &ModelConfigMetadata {
        &self.cfg
    }
}

impl AnyMoeBaseModelMixin for DeepseekV4 {}
