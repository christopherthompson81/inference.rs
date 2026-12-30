//! DFlash block-diffusion draft models (<https://arxiv.org/abs/2602.06036>).
//!
//! A small stack of Qwen3-style layers drafts a whole block of tokens in one pass: queries come
//! from the noise block `[anchor, mask, mask, ...]`, keys/values from both the projected target
//! context features (hidden states tapped from intermediate target layers) and the noise itself.
//! Context keys accumulate in a per-sequence cache; only accepted positions are ever appended, so
//! a rejected tail needs no drafter rollback. DFlash 2 adds two-tap grouped dynamic convolutions
//! around each sublayer and a candidate path selector over the top-k logits per position.
//! DSpark (DeepSpec, SpecForge) drafts from every row, anchor included, and chains a low-rank Markov bias keyed on
//! the previous pick across the block. DSpine (`crate::dspine`) adds a code write after every layer and drafts by a
//! serial refinement of the last write over the head's top-k candidates.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::sync::{Arc, Mutex};

use inference_quant::nvfp4::gguf_blocks::{ModeloptNvfp4Weight, gguf_nvfp4_linear};
use inference_quant::{
    IsqType, NVFP4_BLOCK_SIZE, QuantMethod, QuantMethodConfig, QuantizeOntoGuard,
    ShardedVarBuilder, UnquantLinear,
};
use inference_tensor::cpu_fallback::ForwardScope;
use inference_tensor::{D, DType, Device, IndexOp, Module, Result, Tensor};
#[cfg(all(feature = "cuda", target_family = "unix"))]
use inference_tensor::{Var, cuda_backend::cudarc::driver::CudaStream};

mod formats;
mod gguf;
use inference_nn::kv_cache::PagedAuxiliaryPrefixState;

use crate::dspine::{BridgeStash, DSpineHead, DSpineKeys, DSpineSpec, SecondPass, TailInputs};
use crate::lilicorr::{LiLiCorrHead, LiLiCorrSpec, ScoreInputs};
use crate::markov::MarkovHead;
use inference_nn::layers::{
    Activation, RmsNorm, YarnRopeConfig, yarn_inv_freq_and_attention_factor,
};
#[cfg(all(feature = "cuda", target_family = "unix"))]
use inference_nn::paged_attention::AuxiliaryPagedLayers;

#[cfg(all(feature = "cuda", target_family = "unix"))]
mod paged_graph;
use inference_nn::speculative::{
    MtpConfig, MtpDraftSamplingMethod, SpeculativePrefixReplay, is_drafter_architecture,
};
use inference_nn::utils::varbuilder_utils::{DeviceForLoadTensor, from_mmaped_safetensors};
#[cfg(all(feature = "cuda", target_family = "unix"))]
pub(crate) use paged_graph::PagedGraphRun;

#[cfg(all(feature = "cuda", target_family = "unix"))]
use inference_nn::cuda::graph_capture::{
    CudaGraphComponent, CudaGraphDispatchMode, CudaGraphDispatchReason, CudaGraphEvent,
    CudaGraphEventGuard, CudaGraphEvictionReason, record_cuda_graph_dispatch,
    record_cuda_graph_evictions, record_cuda_graph_resident_entries,
    take_cuda_graph_capacity_eviction,
};
#[cfg(all(feature = "cuda", target_family = "unix"))]
use inference_nn::cuda::phase_timer::CudaPhaseTimer;
#[cfg(all(feature = "cuda", target_family = "unix"))]
use inference_nn::paged_attention::windowed_pool::{
    WindowedKvBatch, WindowedKvBatchTensors, WindowedKvCheckpoint, WindowedKvPool,
    WindowedKvPoolConfig, WindowedKvQuery,
};

const DEFAULT_BLOCK_SIZE: usize = 16;
// under the user's cache directory: a quantized drafter's weights, so a restart skips quantizing them (~6 s at q4k)
const DRAFTER_CACHE_DIR: &str = "inference-rs/drafters";
pub const DEFAULT_MAX_DRAFTS: usize = 7;
// depths an autotuned DFlash drafter chooses between, up to its n_predict (DSpine's 15-draft block reaches 11 and 15)
pub const AUTO_DEPTHS: [usize; 5] = [3, 5, 7, 11, 15];
const DSPARK_MARKOV_HEAD_TYPE: &str = "vanilla";
const DSPARK_RNN_HEAD_TYPE: &str = "rnn";
const ROPE_INTERLEAVED: &str = "interleave";
const SLIDING_ATTENTION: &str = "sliding_attention";
use inference_nn::speculative::{DSPINE_ARCHITECTURE as DSPINE, LILICORR_ARCHITECTURE};
// Eager forwards use this cache; CUDA graphs derive RoPE from their replayed position inputs.
const ROPE_CACHE_LEN: usize = 65536;
const MASK_CACHE_CAP: usize = 64;
#[cfg(all(feature = "cuda", target_family = "unix"))]
const DFLASH_CUDA_GRAPH_DEFAULT_CACHE_CAPACITY: usize = 40;
const ADAPT_FULL_DEPTH_MAX_BATCH: usize = 8;
const ADAPT_BATCH_DEPTH: usize = 3;
// a draft tree's deepest node and candidates per position: a 15-node tree's accepted paths rarely pass 7 (capped
// there it accepts as much, and the head scores 7 rows), and 32 candidates accept as many as 64 at a cheaper top-k
// (investigation Run 8)
const TREE_MAX_DEPTH: usize = 7;
const TREE_CANDIDATES: usize = 32;
const DFLASH_ADAPTIVE_ENV: &str = "INFERENCE_RS_DFLASH_ADAPTIVE";

fn select_dflash_depth(adaptive: bool, max_n: usize, batch: usize, live_sequences: usize) -> usize {
    if max_n == 0 || !adaptive || batch.max(live_sequences) <= ADAPT_FULL_DEPTH_MAX_BATCH {
        max_n
    } else {
        ADAPT_BATCH_DEPTH.min(max_n)
    }
}

fn dflash_adaptive_env_value(value: &str) -> bool {
    value == "1" || value.eq_ignore_ascii_case("true")
}

fn dflash_adaptive_supported(max_n: usize, max_live_sequences: usize) -> bool {
    max_n > ADAPT_BATCH_DEPTH && max_live_sequences > ADAPT_FULL_DEPTH_MAX_BATCH
}

#[cfg(any(all(feature = "cuda", target_family = "unix"), test))]
fn dflash_graph_positions_fit(start_positions: &[usize], block: usize) -> bool {
    block > 0
        && start_positions.iter().all(|start| {
            start
                .checked_add(block - 1)
                .is_some_and(|last| u32::try_from(last).is_ok())
        })
}

#[cfg(any(all(feature = "cuda", target_family = "unix"), test))]
fn dflash_rope_from_positions(
    positions: &Tensor,
    inv_freq: &Tensor,
    dtype: DType,
    attention_factor: f32,
) -> Result<(Tensor, Tensor)> {
    let positions = positions.flatten_all()?;
    #[cfg(feature = "cuda")]
    {
        let rope_dtype = if attention_factor == 1.0 {
            dtype
        } else {
            DType::F32
        };
        if let Some(rope) =
            inference_nn::ops::try_cuda_rope_sincos_positions(&positions, inv_freq, rope_dtype)?
        {
            return finalize_dflash_rope(rope, dtype, attention_factor);
        }
    }
    let positions = positions.to_dtype(DType::F32)?.unsqueeze(1)?;
    let inv_freq = inv_freq.to_dtype(DType::F32)?.unsqueeze(0)?;
    let freqs = positions.broadcast_mul(&inv_freq)?;
    finalize_dflash_rope((freqs.cos()?, freqs.sin()?), dtype, attention_factor)
}

fn finalize_dflash_rope(
    (mut cos, mut sin): (Tensor, Tensor),
    dtype: DType,
    attention_factor: f32,
) -> Result<(Tensor, Tensor)> {
    if attention_factor != 1.0 {
        cos = (cos * attention_factor as f64)?;
        sin = (sin * attention_factor as f64)?;
    }
    Ok((cos.to_dtype(dtype)?, sin.to_dtype(dtype)?))
}

pub fn dflash_adaptive_requested() -> bool {
    std::env::var(DFLASH_ADAPTIVE_ENV)
        .ok()
        .as_deref()
        .map(dflash_adaptive_env_value)
        .unwrap_or(true)
}

fn dflash_graph_plans(
    adaptive: bool,
    max_n: usize,
) -> Vec<inference_nn::speculative::SpeculativeGraphPlan> {
    if max_n == 0 {
        return Vec::new();
    }
    if !adaptive || max_n <= ADAPT_BATCH_DEPTH {
        return vec![inference_nn::speculative::SpeculativeGraphPlan::new(
            max_n, None,
        )];
    }
    vec![
        inference_nn::speculative::SpeculativeGraphPlan::new(
            max_n,
            Some(ADAPT_FULL_DEPTH_MAX_BATCH),
        ),
        inference_nn::speculative::SpeculativeGraphPlan::new(ADAPT_BATCH_DEPTH, None),
    ]
}

#[cfg(any(all(feature = "cuda", target_family = "unix"), test))]
fn dflash_graph_precapture_shapes(
    plans: &[inference_nn::speculative::SpeculativeGraphPlan],
    batches: impl IntoIterator<Item = usize>,
    sequence_capacity: usize,
    draft_row_offset: usize,
) -> Vec<(usize, usize)> {
    let batches = batches.into_iter().collect::<Vec<_>>();
    let mut shapes = Vec::new();
    for plan in plans {
        let max_batch = plan
            .max_batch_size
            .unwrap_or(sequence_capacity)
            .min(sequence_capacity);
        for batch in batches.iter().copied().filter(|batch| *batch <= max_batch) {
            shapes.push((batch, plan.proposal_len + draft_row_offset));
        }
    }
    shapes.sort_unstable();
    shapes.dedup();
    shapes
}

#[cfg(any(all(feature = "cuda", target_family = "unix"), test))]
fn drain_dflash_lru_entries<T>(entries: &mut Vec<T>, max_entries: usize) -> Vec<T> {
    let count = max_entries.min(entries.len());
    entries.drain(..count).collect()
}

fn dflash_prefix_replay(
    layer_windows: impl IntoIterator<Item = Option<usize>>,
) -> SpeculativePrefixReplay {
    let mut required = 0;
    for window in layer_windows {
        let Some(window) = window else {
            return SpeculativePrefixReplay::Full;
        };
        required = required.max(window);
    }
    if required == 0 {
        SpeculativePrefixReplay::NotRequired
    } else {
        SpeculativePrefixReplay::Suffix(required)
    }
}

fn config_names_dflash(value: &serde_json::Value) -> bool {
    value
        .get("architectures")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|architectures| {
            architectures
                .iter()
                .any(|architecture| architecture.as_str().is_some_and(is_drafter_architecture))
        })
}

#[derive(Debug, Clone, inference_json::FromJson, Default)]
pub struct DFlashSpecificConfig {
    pub target_layer_ids: Option<Vec<usize>>,
    pub block_size: Option<usize>,
    pub mask_token_id: Option<u32>,
    pub input_embedding_scale: Option<f64>,
    pub output_multiplier: Option<f64>,
    pub selector_rank: Option<usize>,
    pub selector_top_k: Option<usize>,
    pub conv_kernel_size: Option<usize>,
    pub conv_group_size: Option<usize>,
    // the target's final softcap on the selector's scores: on the logits before the selector's correction (the
    // default), or on each candidate's corrected score
    pub final_logit_softcapping: Option<f64>,
    pub selector_softcap_mode: Option<String>,
    // what a hyper-connection target hands the drafter at each tap layer (`HyperTap`'s names)
    pub target_hidden: Option<String>,
    // every layer slides, whatever `layer_types` says, over this window; `causal` overrides what a layer's type implies
    pub use_swa: Option<bool>,
    pub swa_window_size: Option<usize>,
    pub causal: Option<bool>,
    pub lilicorr_enabled: Option<bool>,
    pub lilicorr_candidate_topk: Option<usize>,
    pub lilicorr_hidden_size: Option<usize>,
    pub lilicorr_num_layers: Option<usize>,
    pub lilicorr_num_heads: Option<usize>,
    pub lilicorr_mlp_ratio: Option<f64>,
    pub lilicorr_factor_dim: Option<usize>,
    pub lilicorr_vector_eps: Option<f64>,
    pub lilicorr_logit_scale: Option<f64>,
}

/// Where a converted checkpoint came from; SpecForge writes it for its SGLang drafters.
#[derive(Debug, Clone, inference_json::FromJson, Default)]
pub struct SpecforgeArtifact {
    pub format: Option<String>,
}

const HYPER_TAP_STREAM_MEAN: &str = "stream_mean";
const HYPER_TAP_NEXT_LAYER_READ: &str = "next_layer_read";
const SPECFORGE_SGLANG_FORMAT: &str = "sglang";

/// A hyper-connection target's feature at a tap layer, one hidden-size row a token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HyperTap {
    /// The completed layer's streams averaged (incoai's Flash-Next capture).
    #[default]
    StreamMean,
    /// What the next layer's attention reads from those streams (SGLang's Qwen4 capture, measured: Run 66).
    NextLayerRead,
}

// the tap concatenation and the projected context beside the tapped rows a prompt chunk keeps
const PROMPT_ROW_COPIES: usize = 2;

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct DFlashConfig {
    pub architectures: Vec<String>,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: Option<usize>,
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,
    pub rms_norm_eps: f64,
    pub vocab_size: usize,
    pub rope_theta: Option<f64>,
    pub rope_parameters: Option<serde_json::Value>,
    pub num_target_layers: Option<usize>,
    pub sliding_window: Option<usize>,
    pub layer_types: Option<Vec<String>>,
    pub rope_pattern: Option<Vec<bool>>,
    pub no_rope_layers: Option<Vec<usize>>,
    pub is_causal: Option<bool>,
    // v1 checkpoints keep some fields at the top level instead of inside `dflash_config`
    pub block_size: Option<usize>,
    pub mask_token_id: Option<u32>,
    pub target_layer_ids: Option<Vec<usize>>,
    // DSpark: the Markov head's rank (0 or absent: no head), and whether row 0 (the anchor) drafts
    pub markov_rank: Option<usize>,
    pub markov_head_type: Option<String>,
    pub sample_from_anchor: Option<bool>,
    pub draft_vocab_size: Option<usize>,
    // Inkling 2's: the target's final softcap on the draft logits, and the vocabulary they are cut to (the head's
    // rows past it are padding)
    pub final_logit_softcapping: Option<f64>,
    pub logit_vocab_size: Option<usize>,
    // the MLP's gate activation, SiLU when unnamed
    pub hidden_act: Option<Activation>,
    // `interleave` rotates adjacent pairs of a head's dimensions, where the default rotates its halves
    pub rope_style: Option<String>,
    // a sliding layer's rows all see the window before the block and the whole block
    pub window_before_block: Option<bool>,
    // Gemma-style (1 + w) RMSNorm weights (MiniMax M3.1 DSpark safetensors; GGUF bakes the +1)
    #[serde(default)]
    pub rms_norm_unit_offset: bool,
    #[serde(default)]
    pub dflash_config: DFlashSpecificConfig,
    // DSpine: the serial refinement table, beside `dflash_config.selected_prefix_last_write_refine`
    pub code_bridge_second_pass: Option<SecondPass>,
    pub ubtree_config: Option<crate::ubtree::UBTreeConfig>,
    pub specforge_artifact: Option<SpecforgeArtifact>,
}

pub struct DFlashLoadTarget<'a> {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub yarn_rope_config: Option<&'a YarnRopeConfig>,
    pub device: &'a Device,
    pub dtype: DType,
    /// The target's vocabulary where its head has padding rows past it: the drafts are cut to it.
    pub logit_vocab: Option<usize>,
}

impl DFlashConfig {
    /// The feature a hyper-connection target taps: the config's `target_hidden`, else the next layer's read for
    /// SpecForge's SGLang drafters and the stream mean otherwise.
    pub fn hyper_tap(&self) -> Result<HyperTap> {
        match self.dflash_config.target_hidden.as_deref() {
            Some(HYPER_TAP_STREAM_MEAN) => Ok(HyperTap::StreamMean),
            Some(HYPER_TAP_NEXT_LAYER_READ) => Ok(HyperTap::NextLayerRead),
            Some(other) => inference_tensor::bail!(
                "unknown dflash_config.target_hidden `{other}` (expected {HYPER_TAP_STREAM_MEAN} or \
                 {HYPER_TAP_NEXT_LAYER_READ})"
            ),
            None => Ok(
                if self
                    .specforge_artifact
                    .as_ref()
                    .and_then(|artifact| artifact.format.as_deref())
                    == Some(SPECFORGE_SGLANG_FORMAT)
                {
                    HyperTap::NextLayerRead
                } else {
                    HyperTap::StreamMean
                },
            ),
        }
    }

    pub fn is_dflash(&self) -> bool {
        self.architectures
            .iter()
            .any(|a| is_drafter_architecture(a))
    }

    fn is_dspark(&self) -> bool {
        self.architectures.iter().any(|a| a.contains("DSpark"))
    }

    fn is_dspine(&self) -> bool {
        self.architectures.iter().any(|a| a.contains(DSPINE))
    }

    fn is_inkling(&self) -> bool {
        self.architectures
            .iter()
            .any(|a| a == crate::inkling::ARCHITECTURE)
    }

    /// What the drafter makes on the device beside its weights once serving (Inkling 2's folded head), in bytes.
    pub fn runtime_bytes(&self, dtype: DType, device: &Device) -> usize {
        match self.markov_rank {
            Some(rank)
                if self.is_inkling()
                    && crate::inkling::is_rnn_head(self.markov_head_type.as_deref()) =>
            {
                crate::inkling::fold_bytes(self.vocab_size, rank, dtype, device)
            }
            _ => 0,
        }
    }

    /// A prompt token's activations the drafter's prefill holds at once: the target's tapped rows, their concatenation
    /// and the projected context, each as wide as the target's hidden state.
    pub fn prompt_bytes_per_token(&self, dtype: DType) -> Result<usize> {
        let taps = self.target_layer_ids()?.len();
        Ok((taps + PROMPT_ROW_COPIES) * self.hidden_size * dtype.size_in_bytes())
    }

    /// What of the drafter's checkpoint stays in host memory once loaded (Inkling 2's `markov_w1` on CUDA), in bytes.
    pub fn host_bytes(&self, dtype: DType, device: &Device) -> usize {
        match self.markov_rank {
            Some(rank)
                if self.is_inkling()
                    && crate::inkling::is_rnn_head(self.markov_head_type.as_deref()) =>
            {
                crate::inkling::host_table_bytes(self.vocab_size, rank, dtype, device)
            }
            _ => 0,
        }
    }

    /// Whether a safetensors file of the drafter's directory holds its weights (an Inkling 2 checkpoint keeps its
    /// drafter apart from the target's shards).
    pub fn reads_weight_file(&self, path: &std::path::Path) -> bool {
        !self.is_inkling()
            || path
                .file_name()
                .is_some_and(|n| n == crate::inkling::WEIGHTS)
    }

    fn is_lilicorr(&self) -> bool {
        self.architectures
            .iter()
            .any(|a| a.contains(LILICORR_ARCHITECTURE))
    }

    // DFlash 2's dynamic convolutions, which a LiLiCorr drafter may have too
    fn has_convs(&self) -> bool {
        self.is_v2() || (self.is_lilicorr() && self.dflash_config.conv_kernel_size.is_some())
    }

    /// Whether a checkpoint tensor loads as stored under a drafter weight type (DSpine's code bridge, LiLiCorr's
    /// scorer).
    pub fn stays_unquantized(&self, tensor: &str) -> bool {
        if self.is_lilicorr() {
            return tensor.starts_with(crate::lilicorr::TENSOR_PREFIX);
        }
        self.is_dspine()
            && tensor.starts_with(crate::dspine::BRIDGE_PREFIX)
            && tensor != crate::dspine::CODEBOOK
    }

    /// The first noise row that drafts: DSpark's row j predicts position j + 1, DFlash's row j predicts position j.
    fn draft_row_offset(&self) -> usize {
        let sample_from_anchor = self.sample_from_anchor.unwrap_or(self.is_dspark());
        usize::from(!sample_from_anchor)
    }

    /// The most drafts one block yields, so a verify is one wider.
    pub fn max_drafts(&self) -> usize {
        self.block_size().saturating_sub(self.draft_row_offset())
    }

    /// Each layer whose context a windowed pool can hold (a finite window fattn takes).
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    fn pooled_layers(&self) -> Vec<bool> {
        (0..self.num_hidden_layers)
            .map(|layer| {
                windowed_kv_fits_fattn(
                    self.head_dim(),
                    self.block_size(),
                    [self.layer_attention(layer)],
                )
            })
            .collect()
    }

    /// Whether a CUDA drafter keeps its sliding layers in a windowed pool and its full-attention layers in the
    /// target's paged cache.
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    fn mixed_kv(&self) -> bool {
        let pooled = self.pooled_layers();
        inference_nn::attention::fattn_supports(self.head_dim(), false)
            && pooled.iter().any(|&p| p)
            && pooled.iter().any(|&p| !p)
    }

    /// The paged layers a drafter with a full-attention layer keeps in the target's cache, or None when the windowed
    /// pool holds it (every layer windowed) or the paged kernels can't run its head size.
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    pub fn auxiliary_paged_layers(&self) -> Option<AuxiliaryPagedLayers> {
        let layers = (0..self.num_hidden_layers)
            .map(|layer| self.layer_attention(layer))
            .collect::<Vec<_>>();
        let windowed = windowed_kv_fits_fattn(self.head_dim(), self.block_size(), layers);
        // a mixed drafter's sliding layers keep their windows in its pool, so only the others take paged blocks
        let count = if self.mixed_kv() {
            self.pooled_layers().iter().filter(|&&p| !p).count()
        } else {
            self.num_hidden_layers
        };
        (!windowed && inference_nn::attention::fattn_supports(self.head_dim(), false)).then(|| {
            AuxiliaryPagedLayers {
                count,
                num_attn_heads: self.num_attention_heads,
                num_kv_heads: self.num_key_value_heads,
                head_dim: self.head_dim(),
                attended: true,
                on_fattn: true,
                gathers_kept_cells: false,
                pooled_ratio: 0,
            }
        })
    }

    fn is_v2(&self) -> bool {
        self.architectures.iter().any(|a| a.contains("DFlash2"))
    }

    fn is_ubtree(&self) -> bool {
        self.architectures
            .iter()
            .any(|a| a.contains(crate::ubtree::ARCHITECTURE))
    }

    fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    fn rope_theta(&self) -> f64 {
        self.rope_theta
            .or_else(|| {
                self.rope_parameters
                    .as_ref()
                    .and_then(|p| p.get("rope_theta"))
                    .and_then(|v| v.as_f64())
            })
            .unwrap_or(1e7)
    }

    /// The drafter's own YaRN scaling (DSpark ships one), or None for default RoPE; other scalings are rejected.
    fn draft_yarn_rope_config(&self) -> Result<Option<YarnRopeConfig>> {
        let Some(parameters) = self.rope_parameters.as_ref() else {
            return Ok(None);
        };
        let parameters = parameters.as_object().ok_or_else(|| {
            inference_tensor::Error::msg("DFlash rope_parameters must be a JSON object")
        })?;
        let rope_type = parameters
            .get("rope_type")
            .map(|value| {
                value.as_str().ok_or_else(|| {
                    inference_tensor::Error::msg(
                        "DFlash rope_parameters.rope_type must be a string",
                    )
                })
            })
            .transpose()?;
        let legacy_type = parameters
            .get("type")
            .map(|value| {
                value.as_str().ok_or_else(|| {
                    inference_tensor::Error::msg("DFlash rope_parameters.type must be a string")
                })
            })
            .transpose()?;
        if let (Some(rope_type), Some(legacy_type)) = (rope_type, legacy_type)
            && rope_type != legacy_type
        {
            inference_tensor::bail!(
                "DFlash rope_parameters.rope_type `{rope_type}` conflicts with legacy type `{legacy_type}`"
            );
        }
        let rope_type = rope_type.or(legacy_type).unwrap_or("default");
        match rope_type {
            "default" => Ok(None),
            "yarn" => {
                let field = |name: &str| parameters.get(name).and_then(serde_json::Value::as_f64);
                let required = |name: &str| {
                    field(name).ok_or_else(|| {
                        inference_tensor::Error::msg(format!(
                            "DFlash draft-side YaRN needs rope_parameters.{name}"
                        ))
                    })
                };
                let max_position_embeddings = self.max_position_embeddings.ok_or_else(|| {
                    inference_tensor::Error::msg(
                        "DFlash draft-side YaRN needs max_position_embeddings",
                    )
                })?;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                Ok(Some(YarnRopeConfig {
                    base: self.rope_theta() as f32,
                    head_dim: self.head_dim(),
                    max_position_embeddings,
                    original_max_position_embeddings: required("original_max_position_embeddings")?
                        as usize,
                    factor: required("factor")? as f32,
                    beta_fast: field("beta_fast").unwrap_or(32.0) as f32,
                    beta_slow: field("beta_slow").unwrap_or(1.0) as f32,
                    mscale: field("mscale").unwrap_or(1.0) as f32,
                    mscale_all_dim: field("mscale_all_dim").unwrap_or(0.0) as f32,
                    attention_factor: field("attention_factor").map(|value| value as f32),
                    truncate: true,
                }))
            }
            _ => inference_tensor::bail!(
                "DFlash draft-side RoPE type `{rope_type}` is unsupported; configure RoPE scaling on the target model"
            ),
        }
    }

    /// The drafter's YaRN: its own when it ships one (and the target then must not scale too), else the target's.
    fn rope_yarn(&self, target: Option<&YarnRopeConfig>) -> Result<Option<YarnRopeConfig>> {
        match (self.draft_yarn_rope_config()?, target) {
            (Some(_), Some(_)) => inference_tensor::bail!(
                "DFlash drafter and target both scale RoPE with YaRN; this combination is unsupported"
            ),
            (Some(draft), None) => Ok(Some(draft)),
            (None, target) => self.yarn_rope_config(target),
        }
    }

    /// DSpark's Markov head rank, or None when the drafter has no head.
    fn markov_rank(&self) -> Result<Option<usize>> {
        let rank = self.markov_rank.filter(|rank| *rank > 0);
        let rnn =
            self.is_inkling() && crate::inkling::is_rnn_head(self.markov_head_type.as_deref());
        if rank.is_some()
            && !rnn
            && let Some(kind) = self.markov_head_type.as_deref()
            && kind != DSPARK_MARKOV_HEAD_TYPE
            && kind != DSPARK_RNN_HEAD_TYPE
        {
            inference_tensor::bail!("DSpark markov_head_type `{kind}` is unsupported");
        }
        Ok(rank)
    }

    /// The drafter's own vocabulary where it is smaller than its target's.
    fn reduced_vocab(&self) -> Result<Option<usize>> {
        let reduced = self
            .draft_vocab_size
            .filter(|&draft| draft != self.vocab_size);
        if let Some(draft) = reduced
            && (draft > self.vocab_size
                || self.is_v2()
                || self.is_ubtree()
                || self.is_dspine()
                || self.is_inkling()
                || self.is_lilicorr())
        {
            inference_tensor::bail!(
                "{:?} drafting over a vocabulary of {draft} for a target's {} is unsupported",
                self.architectures,
                self.vocab_size
            );
        }
        Ok(reduced)
    }

    fn rotates_adjacent_pairs(&self) -> Result<bool> {
        match self.rope_style.as_deref() {
            None => Ok(false),
            Some(ROPE_INTERLEAVED) => Ok(true),
            Some(other) => inference_tensor::bail!("DFlash rope_style `{other}` is unsupported"),
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    fn yarn_rope_config(&self, target: Option<&YarnRopeConfig>) -> Result<Option<YarnRopeConfig>> {
        let Some(target) = target else {
            return Ok(None);
        };
        let max_position_embeddings = self.max_position_embeddings.ok_or_else(|| {
            inference_tensor::Error::msg(
                "DFlash max_position_embeddings is required when the target uses YaRN",
            )
        })?;
        if max_position_embeddings != target.original_max_position_embeddings {
            inference_tensor::bail!(
                "DFlash native context length {} does not match target YaRN original context length {}",
                max_position_embeddings,
                target.original_max_position_embeddings
            );
        }
        let mut config = target.clone();
        config.base = self.rope_theta() as f32;
        config.head_dim = self.head_dim();
        Ok(Some(config))
    }

    pub fn block_size(&self) -> usize {
        self.dflash_config
            .block_size
            .or(self.block_size)
            .unwrap_or(DEFAULT_BLOCK_SIZE)
    }

    fn mask_token_id(&self) -> Result<u32> {
        self.dflash_config
            .mask_token_id
            .or(self.mask_token_id)
            .ok_or_else(|| inference_tensor::Error::msg("DFlash config has no mask_token_id"))
    }

    pub fn target_layer_ids(&self) -> Result<Vec<usize>> {
        if let Some(ids) = self
            .dflash_config
            .target_layer_ids
            .as_ref()
            .or(self.target_layer_ids.as_ref())
        {
            return Ok(ids.clone());
        }
        let Some(num_target_layers) = self.num_target_layers else {
            inference_tensor::bail!(
                "DFlash config has neither target_layer_ids nor num_target_layers"
            );
        };
        let n = self.num_hidden_layers;
        if n == 1 {
            return Ok(vec![num_target_layers / 2]);
        }
        // Mirrors the reference build_target_layer_ids: evenly spaced over [1, num_target_layers - 3]
        let (start, end) = (1, num_target_layers - 3);
        Ok((0..n)
            .map(|i| start + (i * (end - start) + (n - 1) / 2) / (n - 1))
            .collect())
    }

    /// Per-layer (is_causal, sliding_window), as vLLM resolves them: `use_swa` slides every layer of a config that
    /// types none as sliding, and a layer is causal exactly when it slides unless the config pins it.
    fn layer_attention(&self, layer_idx: usize) -> (bool, Option<usize>) {
        let types = self.layer_types.as_deref().unwrap_or_default();
        let slides = |layer_type: &String| layer_type == SLIDING_ATTENTION;
        let sliding = types.get(layer_idx).is_some_and(slides)
            || (self.dflash_config.use_swa == Some(true) && !types.iter().any(slides));
        let is_causal = self
            .is_causal
            .or(self.dflash_config.causal)
            .unwrap_or(sliding);
        let window = self.dflash_config.swa_window_size.or(self.sliding_window);
        (is_causal, sliding.then_some(window).flatten())
    }

    fn layer_has_rope(&self, layer_idx: usize) -> bool {
        if let Some(pattern) = &self.rope_pattern {
            return pattern.get(layer_idx).copied().unwrap_or(true);
        }
        if let Some(no_rope) = &self.no_rope_layers {
            if no_rope.len() == self.num_hidden_layers {
                return no_rope[layer_idx] != 0;
            }
            return !no_rope.contains(&layer_idx);
        }
        true
    }
}

/// A drafter's head over a reduced vocabulary, with the target id of each of its rows.
struct OwnHead {
    linear: Arc<dyn QuantMethod>,
    // `[draft vocab]` u32
    target_ids: Tensor,
}

/// `weight` `[heads * head_dim, hidden]` of a projection trained for RoPE over adjacent pairs, with each head's rows
/// reordered (even ones first) for RoPE over halves.
fn half_split_rows(weight: &Tensor, head_dim: usize) -> Result<Tensor> {
    let (rows, cols) = weight.dims2()?;
    weight
        .reshape((rows / head_dim, head_dim / 2, 2, cols))?
        .transpose(1, 2)?
        .contiguous()?
        .reshape((rows, cols))
}

enum Markov {
    Chained(MarkovHead),
    Inkling(crate::inkling::RnnMarkovHead),
}

// how context rows become each draft layer's keys and values
enum ContextProjection {
    // one `fc` over the taps side by side, normalized, then every layer's K and V in one product
    Fused {
        // each tap's norm ahead of `fc`, on drafters that have them
        tap_norms: Vec<RmsNorm>,
        fc: Arc<dyn QuantMethod>,
        hidden_norm: RmsNorm,
        kv_proj: gguf::FusedLinear,
    },
    DFlare(crate::inkling::DFlareContext),
}

struct DynamicConv {
    // [2, kernel_size, hidden]
    base_kernel: Tensor,
    kernel_projection: Tensor,
    kernel_size: usize,
    group_size: usize,
}

impl DynamicConv {
    fn load(vb: ShardedVarBuilder, cfg: &DFlashConfig) -> Result<Self> {
        let kernel_size = cfg.dflash_config.conv_kernel_size.ok_or_else(|| {
            inference_tensor::Error::msg("DFlash2 config has no conv_kernel_size")
        })?;
        let group_size = cfg
            .dflash_config
            .conv_group_size
            .ok_or_else(|| inference_tensor::Error::msg("DFlash2 config has no conv_group_size"))?;
        let groups = cfg.hidden_size / group_size;
        Ok(Self {
            base_kernel: vb.get((2, kernel_size, cfg.hidden_size), "base_kernel")?,
            kernel_projection: vb
                .pp("kernel_projection")
                .get((2 * kernel_size * groups, cfg.hidden_size), "weight")?,
            kernel_size,
            group_size,
        })
    }

    // base + dynamic two-tap causal depthwise conv, grouped so one dynamic scalar covers group_size
    // channels: out_t = sum_o (base[o] + dyn[t, o]) * x_{t-o}
    fn convolve(&self, hidden: &Tensor, dynamic: &Tensor, base: &Tensor) -> Result<Tensor> {
        let (b, len, h) = hidden.dims3()?;
        #[cfg(feature = "cuda")]
        if hidden.device().is_cuda()
            && self.kernel_size <= inference_nn::cuda::dynamic_conv::MAX_DYNAMIC_CONV_KERNEL_SIZE
        {
            return inference_nn::cuda::dynamic_conv::dynamic_conv(
                hidden,
                dynamic,
                base,
                self.kernel_size,
                self.group_size,
            );
        }
        let groups = h / self.group_size;
        let blocks = hidden.reshape((b, len, groups, self.group_size))?;
        // dynamic: [b, len, kernel_size, groups] -> broadcast over group_size
        let dynamic = dynamic.reshape((b, len, self.kernel_size, groups, 1))?;
        let mut output: Option<Tensor> = None;
        for offset in 0..self.kernel_size {
            let values = if offset == 0 {
                blocks.clone()
            } else {
                let kept = blocks.narrow(1, 0, len - offset)?;
                let pad = Tensor::zeros(
                    (b, offset, groups, self.group_size),
                    blocks.dtype(),
                    blocks.device(),
                )?;
                Tensor::cat(&[pad, kept], 1)?
            };
            let kernel = base
                .i(offset)?
                .reshape((1, 1, groups, self.group_size))?
                .to_dtype(hidden.dtype())?;
            let dyn_o = dynamic.i((.., .., offset))?;
            let term = values
                .broadcast_mul(&kernel)?
                .add(&values.broadcast_mul(&dyn_o)?)?;
            output = Some(match output {
                Some(acc) => acc.add(&term)?,
                None => term,
            });
        }
        output
            .ok_or_else(|| inference_tensor::Error::msg("empty conv kernel"))?
            .reshape((b, len, h))
    }

    fn prepare(&self, hidden: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, len, h) = hidden.dims3()?;
        let groups = h / self.group_size;
        let dynamic = hidden
            .broadcast_matmul(&self.kernel_projection.t()?.to_dtype(hidden.dtype())?)?
            .reshape((b, len, 2, self.kernel_size, groups))?;
        let pre = self.convolve(hidden, &dynamic.i((.., .., 0))?, &self.base_kernel.i(0)?)?;
        Ok((pre, dynamic.i((.., .., 1))?))
    }

    fn finish(&self, hidden: &Tensor, dynamic: &Tensor) -> Result<Tensor> {
        self.convolve(hidden, dynamic, &self.base_kernel.i(1)?)
    }
}

struct CandidateSelector {
    // [vocab, rank] each: raw parameters (no `.weight` suffix in the checkpoint), or UBTree's, built from the target's
    // token embedding by `factorizer` once it is reachable
    codebooks: std::sync::OnceLock<(Tensor, Tensor)>,
    factorizer: Option<crate::ubtree::TokenFactorizer>,
    depth_scales: Option<crate::ubtree::DepthScales>,
    hidden_projection: Tensor,
    top_k: usize,
    // the candidates' vocabulary: the codebooks' rows, and the logits' columns it reads
    vocab_size: usize,
    softcap: Option<SelectorSoftcap>,
}

// only CUDA samples, so only it reads the cap after the correction
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Clone, Copy)]
enum SelectorSoftcap {
    BeforeCorrection(f64),
    AfterCorrection(f32),
}

const SOFTCAP_BEFORE_CORRECTION: &str = "before_correction";
const SOFTCAP_AFTER_CORRECTION: &str = "after_correction";

fn resolve_dflash_sampling_policy(
    method: MtpDraftSamplingMethod,
    capability: std::result::Result<(), String>,
) -> Result<MtpDraftSamplingMethod> {
    match method {
        MtpDraftSamplingMethod::Auto => Ok(if capability.is_ok() {
            MtpDraftSamplingMethod::Probabilistic
        } else {
            MtpDraftSamplingMethod::Greedy
        }),
        MtpDraftSamplingMethod::Greedy => Ok(MtpDraftSamplingMethod::Greedy),
        MtpDraftSamplingMethod::Probabilistic => capability
            .map(|()| MtpDraftSamplingMethod::Probabilistic)
            .map_err(|reason| {
                inference_tensor::Error::msg(format!(
                    "probabilistic DFlash drafting is unavailable: {reason}"
                ))
            }),
    }
}

#[cfg(feature = "cuda")]
struct CandidateSelectorCudaSpec {
    device_is_cuda: bool,
    logits_dtype: DType,
    hidden_projection_dtype: DType,
    predecessor_dtype: DType,
    successor_dtype: DType,
    top_k: usize,
    vocab_size: usize,
    predecessor_vocab_size: Option<usize>,
    successor_vocab_size: Option<usize>,
}

#[cfg(feature = "cuda")]
fn validate_candidate_selector_cuda(
    spec: CandidateSelectorCudaSpec,
) -> std::result::Result<(), String> {
    if !spec.device_is_cuda {
        return Err("the draft model is not on CUDA".to_string());
    }
    if !matches!(spec.logits_dtype, DType::BF16 | DType::F16 | DType::F32) {
        return Err(format!(
            "CUDA ranked top-k does not support {:?} logits",
            spec.logits_dtype
        ));
    }
    for (name, dtype) in [
        ("hidden projection", spec.hidden_projection_dtype),
        ("predecessor codebook", spec.predecessor_dtype),
        ("successor codebook", spec.successor_dtype),
    ] {
        if !matches!(dtype, DType::BF16 | DType::F32) {
            return Err(format!(
                "CUDA candidate selection does not support {dtype:?} {name}"
            ));
        }
    }
    if spec.vocab_size == 0 {
        return Err("the vocabulary is empty".to_string());
    }
    if spec.vocab_size > inference_nn::ops::CUDA_TOPK_MAX_EXACT_PACKED_VOCAB {
        return Err(format!(
            "vocabulary size {} cannot be represented exactly by packed F32 indices",
            spec.vocab_size
        ));
    }
    for (name, codebook_vocab_size) in [
        ("predecessor", spec.predecessor_vocab_size),
        ("successor", spec.successor_vocab_size),
    ] {
        if codebook_vocab_size != Some(spec.vocab_size) {
            return Err(format!(
                "{name} codebook vocabulary {codebook_vocab_size:?} does not match logits vocabulary {}",
                spec.vocab_size
            ));
        }
    }
    let max_top_k = inference_nn::ops::cuda_topk_ranked_packed_max_k(spec.vocab_size)
        .expect("nonempty representable vocabulary checked above")
        .min(inference_nn::ops::CUDA_DFLASH_SELECTOR_MAX_K);
    if spec.top_k == 0 || spec.top_k > max_top_k {
        return Err(format!(
            "selector top_k={} must be in [1, {max_top_k}] for vocabulary {}",
            spec.top_k, spec.vocab_size
        ));
    }
    Ok(())
}

impl CandidateSelector {
    /// `logits` cut to the candidates' vocabulary (a padded head's extra columns dropped), softcapped when the cap
    /// comes before the correction.
    fn candidate_logits(&self, logits: &Tensor) -> Result<Tensor> {
        let logits = if logits.dim(D::Minus1)? > self.vocab_size {
            logits.narrow(D::Minus1, 0, self.vocab_size)?.contiguous()?
        } else {
            logits.clone()
        };
        let logits = match &self.depth_scales {
            Some(scales) => scales.scale_unary(&logits)?,
            None => logits,
        };
        match self.softcap {
            Some(SelectorSoftcap::BeforeCorrection(cap)) => (logits / cap)?.tanh()? * cap,
            _ => Ok(logits),
        }
    }

    // the corrected-score cap the sampling kernel applies (greedy picks keep their order without it)
    fn score_softcap(&self) -> Option<f32> {
        match self.softcap {
            Some(SelectorSoftcap::AfterCorrection(cap)) => Some(cap),
            _ => None,
        }
    }

    fn load(vb: ShardedVarBuilder, cfg: &DFlashConfig) -> Result<Self> {
        let rank = cfg
            .dflash_config
            .selector_rank
            .ok_or_else(|| inference_tensor::Error::msg("DFlash2 config has no selector_rank"))?;
        let top_k = cfg
            .dflash_config
            .selector_top_k
            .ok_or_else(|| inference_tensor::Error::msg("DFlash2 config has no selector_top_k"))?;
        let vocab = cfg.logit_vocab_size.unwrap_or(cfg.vocab_size);
        let specific = &cfg.dflash_config;
        #[allow(clippy::cast_possible_truncation)]
        let softcap = match (
            specific.final_logit_softcapping,
            specific.selector_softcap_mode.as_deref(),
        ) {
            (None, _) => None,
            (Some(cap), None | Some(SOFTCAP_BEFORE_CORRECTION)) => {
                Some(SelectorSoftcap::BeforeCorrection(cap))
            }
            (Some(cap), Some(SOFTCAP_AFTER_CORRECTION)) => {
                Some(SelectorSoftcap::AfterCorrection(cap as f32))
            }
            (Some(_), Some(mode)) => {
                inference_tensor::bail!("unknown DFlash2 selector_softcap_mode `{mode}`")
            }
        };
        // rows past the target's vocabulary are its head's padding, never a candidate
        let codebook = |name: &str| -> Result<Tensor> {
            let table = vb.get_unchecked(name)?;
            if table.dim(0)? > vocab {
                table.narrow(0, 0, vocab)?.contiguous()
            } else {
                Ok(table)
            }
        };
        Ok(Self {
            codebooks: std::sync::OnceLock::from((
                codebook("predecessor_codebook")?,
                codebook("successor_codebook")?,
            )),
            factorizer: None,
            depth_scales: None,
            hidden_projection: vb
                .pp("hidden_projection")
                .get((rank, cfg.hidden_size), "weight")?,
            top_k,
            vocab_size: vocab,
            softcap,
        })
    }

    fn load_ubtree(vb: ShardedVarBuilder, cfg: &DFlashConfig, device: &Device) -> Result<Self> {
        let ubtree = cfg
            .ubtree_config
            .as_ref()
            .ok_or_else(|| inference_tensor::Error::msg("UBTree config has no ubtree_config"))?;
        Ok(Self {
            codebooks: std::sync::OnceLock::new(),
            factorizer: Some(crate::ubtree::TokenFactorizer::load(&vb, ubtree)?),
            depth_scales: Some(crate::ubtree::DepthScales::load(
                &vb,
                ubtree.depth_condition_count,
                device,
            )?),
            hidden_projection: vb
                .pp("hidden_projection")
                .get((ubtree.rank, cfg.hidden_size), "weight")?,
            top_k: ubtree.candidate_k,
            vocab_size: cfg.logit_vocab_size.unwrap_or(cfg.vocab_size),
            softcap: None,
        })
    }

    /// Builds UBTree's codebooks from the target's token embedding the first time it is reachable.
    fn materialize(
        &self,
        device: &Device,
        embed: &dyn Fn(&Tensor) -> Result<Tensor>,
    ) -> Result<()> {
        let Some(factorizer) = &self.factorizer else {
            return Ok(());
        };
        if self.codebooks.get().is_none() {
            let built = factorizer.codebooks(self.vocab_size, device, embed)?;
            let _ = self.codebooks.set(built);
        }
        Ok(())
    }

    fn codebooks(&self) -> Result<(&Tensor, &Tensor)> {
        let (predecessor, successor) = self.codebooks.get().ok_or_else(|| {
            inference_tensor::Error::msg(
                "UBTree selector codebooks drafted before the target embedded a token",
            )
        })?;
        Ok((predecessor, successor))
    }

    fn project(
        &self,
        hidden: &Tensor,
        rows: usize,
        positions: usize,
        dtype: DType,
    ) -> Result<Tensor> {
        let projected = hidden
            .reshape((rows, ()))?
            .to_dtype(dtype)?
            .broadcast_matmul(&self.hidden_projection.t()?.to_dtype(dtype)?)?;
        match &self.depth_scales {
            Some(scales) => scales.scale_correction(&projected, positions),
            None => Ok(projected),
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_capability(
        &self,
        device_is_cuda: bool,
        logits_dtype: DType,
        vocab_size: usize,
    ) -> std::result::Result<(), String> {
        if vocab_size != self.vocab_size {
            return Err(format!(
                "logits vocabulary {vocab_size} does not match configured vocabulary {}",
                self.vocab_size
            ));
        }
        validate_candidate_selector_cuda(CandidateSelectorCudaSpec {
            device_is_cuda,
            logits_dtype,
            hidden_projection_dtype: self.hidden_projection.dtype(),
            // UBTree's codebooks are built later at the projection's dtype over the logits' vocabulary
            predecessor_dtype: self
                .codebooks
                .get()
                .map_or(self.hidden_projection.dtype(), |(p, _)| p.dtype()),
            successor_dtype: self
                .codebooks
                .get()
                .map_or(self.hidden_projection.dtype(), |(_, s)| s.dtype()),
            top_k: self.top_k,
            vocab_size,
            predecessor_vocab_size: self
                .codebooks
                .get()
                .map_or(Some(self.vocab_size), |(p, _)| p.dims().first().copied()),
            successor_vocab_size: self
                .codebooks
                .get()
                .map_or(Some(self.vocab_size), |(_, s)| s.dims().first().copied()),
        })
    }

    #[cfg(feature = "cuda")]
    fn configured_cuda_capability(
        &self,
        device_is_cuda: bool,
        logits_dtype: DType,
    ) -> std::result::Result<(), String> {
        self.cuda_capability(device_is_cuda, logits_dtype, self.vocab_size)
    }

    #[cfg(feature = "cuda")]
    fn cuda_candidates(
        &self,
        hidden: &Tensor,
        logits: &Tensor,
    ) -> Result<(inference_nn::ops::RankedTopKPackedOutput, Tensor)> {
        let (batch, positions, vocab) = logits.dims3()?;
        let rows = batch * positions;
        self.cuda_capability(logits.device().is_cuda(), logits.dtype(), vocab)
            .map_err(inference_tensor::Error::msg)?;
        let logits = logits.reshape((rows, vocab))?.contiguous()?;
        let topk = inference_nn::ops::cuda_topk_ranked_packed_batched(&logits, self.top_k)?;
        let projected = self
            .project(hidden, rows, positions, self.hidden_projection.dtype())?
            .contiguous()?;
        Ok((topk, projected))
    }

    #[cfg(feature = "cuda")]
    fn select_greedy_cuda(
        &self,
        hidden: &Tensor,
        logits: &Tensor,
        anchors: &Tensor,
    ) -> Result<Tensor> {
        let (topk, projected) = self.cuda_candidates(hidden, logits)?;
        let (predecessor, successor) = self.codebooks()?;
        inference_nn::ops::cuda_dflash_greedy_select(
            &topk,
            &projected,
            &predecessor.contiguous()?,
            &successor.contiguous()?,
            anchors,
        )
    }

    #[cfg(feature = "cuda")]
    fn select_sample_cuda(
        &self,
        hidden: &Tensor,
        logits: &Tensor,
        anchors: &Tensor,
        inverse_temperatures: &Tensor,
        uniforms: &Tensor,
    ) -> Result<inference_nn::ops::DFlashSelectorSampleOutput> {
        let (topk, projected) = self.cuda_candidates(hidden, logits)?;
        let (predecessor, successor) = self.codebooks()?;
        inference_nn::ops::cuda_dflash_sample_select(inference_nn::ops::DFlashSelectorSampleInput {
            topk: &topk,
            projected_hidden: &projected,
            predecessor_codebook: &predecessor.contiguous()?,
            successor_codebook: &successor.contiguous()?,
            anchors,
            inverse_temperatures,
            uniforms,
            softcap: self.score_softcap(),
        })
    }

    /// Each row's top-k logits on the device, `[rows, k]` F32, and their token ids on the host, `[rows * k]`.
    fn ranked_candidates(
        &self,
        logits: &Tensor,
        rows: usize,
        vocab: usize,
        k: usize,
    ) -> Result<(Tensor, Vec<u32>)> {
        let flat = logits.reshape((rows, vocab))?.contiguous()?;
        #[cfg(feature = "cuda")]
        if self
            .cuda_capability(logits.device().is_cuda(), logits.dtype(), vocab)
            .is_ok()
        {
            let packed = inference_nn::ops::cuda_topk_ranked_packed_batched(&flat, k)?.packed;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let ids = packed
                .narrow(1, k, k)?
                .to_vec2::<f32>()?
                .concat()
                .into_iter()
                .map(|id| id as u32)
                .collect();
            return Ok((packed.narrow(1, 0, k)?.contiguous()?, ids));
        }
        let (unary, ids) = topk_rows(&flat, k)?;
        let unary = Tensor::from_vec(unary.concat(), (rows, k), logits.device())?;
        Ok((unary, ids.concat()))
    }

    /// Each draft position's top-k candidates and the log-probabilities of every (predecessor, candidate) edge:
    /// `[batch, positions, k, k]` F32 (the anchor is each first position's predecessor) and the candidates,
    /// `[batch * positions * k]`.
    fn edge_log_probs(
        &self,
        hidden: &Tensor,
        logits: &Tensor,
        anchors: &[u32],
        k: usize,
    ) -> Result<(Tensor, Vec<u32>)> {
        let (batch, positions, vocab) = logits.dims3()?;
        let device = logits.device();
        let rows = batch * positions;
        let (unary, candidates) = self.ranked_candidates(logits, rows, vocab, k)?;
        let unary = unary.reshape((batch, positions, 1, k))?;
        let (predecessor_book, successor_book) = self.codebooks()?;
        let rank = self.hidden_projection.dim(0)?;
        let rows = |book: &Tensor, ids: Vec<u32>| -> Result<Tensor> {
            let n = ids.len();
            book.index_select(&Tensor::from_vec(ids, (n,), device)?, 0)?
                .to_dtype(DType::F32)?
                .reshape((batch * positions, k, rank))
        };
        let mut predecessors = Vec::with_capacity(candidates.len());
        for (row, &anchor) in anchors.iter().enumerate() {
            predecessors.extend(std::iter::repeat_n(anchor, k));
            let start = row * positions * k;
            predecessors.extend_from_slice(&candidates[start..start + (positions - 1) * k]);
        }
        let successors = rows(successor_book, candidates.clone())?;
        let projected = self
            .project(hidden, batch * positions, positions, DType::F32)?
            .reshape((batch * positions, 1, rank))?;
        let correction = rows(predecessor_book, predecessors)?
            .broadcast_mul(&projected)?
            .matmul(&successors.transpose(1, 2)?.contiguous()?)?
            .reshape((batch, positions, k, k))?;
        let edges =
            inference_tensor::nn::ops::log_softmax(&correction.broadcast_add(&unary)?, D::Minus1)?;
        Ok((edges, candidates))
    }

    fn host_sampling_capability(&self, vocab_size: usize) -> std::result::Result<(), String> {
        if vocab_size != self.vocab_size {
            return Err(format!(
                "logits vocabulary {vocab_size} does not match configured vocabulary {}",
                self.vocab_size
            ));
        }
        if vocab_size == 0 {
            return Err("the vocabulary is empty".to_string());
        }
        if self.top_k == 0 || self.top_k > vocab_size {
            return Err(format!(
                "selector top_k={} must be in [1, {vocab_size}] for vocabulary {vocab_size}",
                self.top_k
            ));
        }
        if let Some((predecessor, successor)) = self.codebooks.get() {
            for (name, codebook) in [("predecessor", predecessor), ("successor", successor)] {
                let codebook_vocab = codebook.dims().first().copied();
                if codebook_vocab != Some(vocab_size) {
                    return Err(format!(
                        "{name} codebook vocabulary {codebook_vocab:?} does not match logits vocabulary {vocab_size}"
                    ));
                }
            }
        }
        Ok(())
    }

    fn sampling_capability(
        &self,
        device: &Device,
        logits_dtype: DType,
        vocab_size: usize,
    ) -> std::result::Result<(), String> {
        #[cfg(feature = "cuda")]
        if device.is_cuda() {
            return self.cuda_capability(true, logits_dtype, vocab_size);
        }
        let _ = (device, logits_dtype);
        self.host_sampling_capability(vocab_size)
    }

    fn configured_sampling_capability(
        &self,
        device: &Device,
        logits_dtype: DType,
    ) -> std::result::Result<(), String> {
        self.sampling_capability(device, logits_dtype, self.vocab_size)
    }

    /// Gathers each row's top-k logits and the projected hidden / codebook slices needed for host
    /// candidate scoring in a single device-to-host readback.
    fn host_candidates(
        &self,
        hidden: &Tensor,
        logits: &Tensor,
        anchors: &[u32],
    ) -> Result<HostCandidates> {
        let (batch, positions, vocab) = logits.dims3()?;
        let k = self.top_k;
        let rows = batch * positions;
        let logits = logits.reshape((rows, vocab))?.contiguous()?;

        let (unary, candidates) = topk_rows(&logits, k)?;
        let hproj = self.project(hidden, rows, positions, DType::F32)?;
        let (predecessor, successor) = self.codebooks()?;
        let cand_flat = candidates.iter().flatten().copied().collect::<Vec<u32>>();
        let cand_ids = Tensor::from_vec(cand_flat.clone(), (rows * k,), logits.device())?;
        // gather the few candidate rows before upcasting rather than converting the full vocab table
        let succ = successor.index_select(&cand_ids, 0)?.to_dtype(DType::F32)?;
        let mut pred_ids = anchors.to_vec();
        pred_ids.extend_from_slice(&cand_flat);
        let pred_ids_t = Tensor::from_vec(pred_ids, (batch + rows * k,), logits.device())?;
        let pred = predecessor
            .index_select(&pred_ids_t, 0)?
            .to_dtype(DType::F32)?;
        let rank = hproj.dim(1)?;
        let _rb = inference_tensor::vulkan::readback_span("dflash_candidates");
        let packed = Tensor::cat(
            &[
                hproj.flatten_all()?,
                succ.flatten_all()?,
                pred.flatten_all()?,
            ],
            0,
        )?
        .to_vec1::<f32>()?;
        Ok(HostCandidates {
            unary,
            candidates,
            packed,
            rank,
            h_len: rows * rank,
            s_len: rows * k * rank,
        })
    }

    /// Greedy path walk over the per-position top-k candidates for every sequence at once; scores
    /// couple each candidate to the chosen predecessor through the low-rank codebooks gated by the
    /// position's hidden state. `hidden` is `[batch, n, hidden]` and `logits` is
    /// `[batch, n, vocab]`.
    fn select_greedy_batch(
        &self,
        hidden: &Tensor,
        logits: &Tensor,
        anchors: &[u32],
    ) -> Result<Vec<Vec<u32>>> {
        let (batch, positions, vocab) = logits.dims3()?;
        let k = self.top_k;

        #[cfg(feature = "cuda")]
        if self
            .cuda_capability(logits.device().is_cuda(), logits.dtype(), vocab)
            .is_ok()
        {
            let anchors = Tensor::from_vec(anchors.to_vec(), (batch,), logits.device())?;
            return self
                .select_greedy_cuda(hidden, logits, &anchors)?
                .to_vec2::<u32>();
        }

        let _ = vocab;
        let host = self.host_candidates(hidden, logits, anchors)?;
        let hproj: Vec<&[f32]> = host.packed[..host.h_len].chunks(host.rank).collect();
        let succ: Vec<&[f32]> = host.packed[host.h_len..host.h_len + host.s_len]
            .chunks(host.rank)
            .collect();
        let pred: Vec<&[f32]> = host.packed[host.h_len + host.s_len..]
            .chunks(host.rank)
            .collect();

        let mut paths = Vec::with_capacity(batch);
        for b in 0..batch {
            let mut path = Vec::with_capacity(positions);
            let mut pred_row = b;
            for pos in 0..positions {
                let row = b * positions + pos;
                let mut best = f32::NEG_INFINITY;
                let mut best_idx = 0usize;
                for cand in 0..k {
                    let mut dot = 0f32;
                    let sv = &succ[row * k + cand];
                    let pv = &pred[pred_row];
                    let hv = &hproj[row];
                    for r in 0..host.rank {
                        dot += pv[r] * hv[r] * sv[r];
                    }
                    let score = host.unary[row][cand] + dot;
                    if score > best {
                        best = score;
                        best_idx = cand;
                    }
                }
                path.push(host.candidates[row][best_idx]);
                pred_row = batch + row * k + best_idx;
            }
            paths.push(path);
        }
        Ok(paths)
    }

    /// Probabilistic path walk over the per-position top-k candidates on the host, matching the
    /// CUDA selector kernel's softcap, temperature scaling, and cumulative-sum draw.
    fn select_sample_batch_host(
        &self,
        hidden: &Tensor,
        logits: &Tensor,
        anchors: &[u32],
        sampling: DFlashSamplingInputs<'_>,
    ) -> Result<DFlashProposalBatch> {
        let (batch, positions, _) = logits.dims3()?;
        let k = self.top_k;
        let softcap = self.score_softcap();
        let host = self.host_candidates(hidden, logits, anchors)?;
        let hproj: Vec<&[f32]> = host.packed[..host.h_len].chunks(host.rank).collect();
        let succ: Vec<&[f32]> = host.packed[host.h_len..host.h_len + host.s_len]
            .chunks(host.rank)
            .collect();
        let pred: Vec<&[f32]> = host.packed[host.h_len + host.s_len..]
            .chunks(host.rank)
            .collect();

        let mut tokens = Vec::with_capacity(batch);
        let mut all_candidate_ids = Vec::with_capacity(batch * positions * k);
        let mut all_candidate_probs = Vec::with_capacity(batch * positions * k);
        let mut scores = vec![0.0f32; k];
        let mut probs = vec![0.0f32; k];

        for b in 0..batch {
            let inv_temp = sampling.inverse_temperatures[b];
            let mut path = Vec::with_capacity(positions);
            let mut pred_row = b;
            for pos in 0..positions {
                let row = b * positions + pos;
                let pv = &pred[pred_row];
                let hv = &hproj[row];
                for (cand, score_slot) in scores.iter_mut().enumerate() {
                    let sv = &succ[row * k + cand];
                    let mut dot = 0.0f32;
                    for r in 0..host.rank {
                        dot += pv[r] * hv[r] * sv[r];
                    }
                    let mut score = host.unary[row][cand] + dot;
                    if let Some(cap) = softcap
                        && cap > 0.0
                    {
                        score = cap * (score / cap).tanh();
                    }
                    *score_slot = score;
                }

                let mut selected_slot = None;
                if inv_temp <= 0.0 {
                    let mut best_score = f32::NEG_INFINITY;
                    let mut best_slot = 0usize;
                    for (cand, &score) in scores.iter().enumerate() {
                        if score > best_score {
                            best_score = score;
                            best_slot = cand;
                        }
                    }
                    probs.fill(0.0);
                    probs[best_slot] = 1.0;
                    selected_slot = Some(best_slot);
                } else if inv_temp.is_finite() {
                    let has_nan = scores.iter().any(|s| s.is_nan());
                    let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut denominator = 0.0f32;
                    if !has_nan && max_score.is_finite() {
                        for (prob_slot, &score) in probs.iter_mut().zip(&scores) {
                            let weight = ((score - max_score) * inv_temp).exp();
                            *prob_slot = weight;
                            denominator += weight;
                        }
                    }
                    let uniform = sampling.uniforms[row];
                    if !has_nan
                        && max_score.is_finite()
                        && denominator > 0.0
                        && denominator.is_finite()
                        && (0.0..1.0).contains(&uniform)
                    {
                        let target = (uniform * denominator).min(denominator.next_down());
                        let mut cumulative = 0.0f32;
                        for (cand, prob_slot) in probs.iter_mut().enumerate() {
                            let weight = *prob_slot;
                            *prob_slot = weight / denominator;
                            cumulative += weight;
                            if selected_slot.is_none() && target < cumulative {
                                selected_slot = Some(cand);
                            }
                        }
                        if selected_slot.is_none() {
                            selected_slot = probs.iter().rposition(|&p| p > 0.0);
                        }
                    }
                }

                let Some(slot) = selected_slot else {
                    inference_tensor::bail!(
                        "DFlash candidate selector sampling produced an invalid distribution at batch {b} position {pos}"
                    );
                };
                path.push(host.candidates[row][slot]);
                all_candidate_ids.extend_from_slice(&host.candidates[row]);
                all_candidate_probs.extend_from_slice(&probs);
                pred_row = batch + row * k + slot;
            }
            tokens.push(path);
        }

        let candidate_ids =
            Tensor::from_vec(all_candidate_ids, (batch, positions, k), &Device::Cpu)?;
        let candidate_probs =
            Tensor::from_vec(all_candidate_probs, (batch, positions, k), &Device::Cpu)?;
        Ok(DFlashProposalBatch::Sparse {
            tokens,
            candidate_ids,
            candidate_probs,
        })
    }
}

struct HostCandidates {
    unary: Vec<Vec<f32>>,
    candidates: Vec<Vec<u32>>,
    packed: Vec<f32>,
    rank: usize,
    h_len: usize,
    s_len: usize,
}

type TopkRows = (Vec<Vec<f32>>, Vec<Vec<u32>>);
// (is_causal, sliding_window, ctx_len, block)
type MaskKey = (bool, Option<usize>, usize, usize);

pub(crate) fn topk_rows(logits: &Tensor, k: usize) -> Result<TopkRows> {
    #[cfg(feature = "cuda")]
    if logits.device().is_cuda() {
        let logits = logits.to_dtype(DType::F32)?;
        let (rows, _) = logits.dims2()?;
        let ones = Tensor::ones((rows,), DType::F32, logits.device())?;
        let packed = inference_nn::ops::cuda_topk_logits_f32_packed_batched(&logits, k, &ones)?;
        let packed_rows = packed.packed.to_vec2::<f32>()?;
        let mut values = Vec::with_capacity(rows);
        let mut indices = Vec::with_capacity(rows);
        for row in packed_rows {
            values.push(row[..k].to_vec());
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            indices.push(row[k..2 * k].iter().map(|i| *i as u32).collect());
        }
        return Ok((values, indices));
    }
    // the device's sorted top-K, read back as K-wide rows rather than whole vocabularies
    if logits.device().is_vulkan()
        && k <= inference_tensor::vulkan::RANKED_TOP_K
        && logits.dim(1)? >= inference_tensor::vulkan::RANKED_TOP_K
    {
        const K: usize = inference_tensor::vulkan::RANKED_TOP_K;
        let _rb = inference_tensor::vulkan::readback_span("dflash_topk");
        let packed = inference_tensor::vulkan::ranked_top_k(logits, 1.0)?.to_vec2::<f32>()?;
        let values = packed.iter().map(|row| row[..k].to_vec()).collect();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let indices = packed
            .iter()
            .map(|row| row[K..K + k].iter().map(|&i| i as u32).collect())
            .collect();
        return Ok((values, indices));
    }
    let rows = logits.to_dtype(DType::F32)?.to_vec2::<f32>()?;
    let mut values = Vec::with_capacity(rows.len());
    let mut indices = Vec::with_capacity(rows.len());
    for row in rows {
        let mut order = (0..row.len()).collect::<Vec<_>>();
        let cmp = |&a: &usize, &b: &usize| row[b].total_cmp(&row[a]).then(a.cmp(&b));
        order.select_nth_unstable_by(k - 1, cmp);
        let top = &mut order[..k];
        top.sort_unstable_by(cmp);
        values.push(top.iter().map(|&i| row[i]).collect());
        #[allow(clippy::cast_possible_truncation)]
        indices.push(top.iter().map(|&i| i as u32).collect());
    }
    Ok((values, indices))
}

struct DFlashLayer {
    qkv_proj: gguf::FusedLinear,
    o_proj: Arc<dyn QuantMethod>,
    // None on a drafter that norms neither
    qk_norms: Option<(RmsNorm, RmsNorm)>,
    // a sigmoid gate per head on the attention's output, read from its input
    head_gate: Option<Arc<dyn QuantMethod>>,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    gate_up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
    attention_conv: Option<DynamicConv>,
    mlp_conv: Option<DynamicConv>,
    is_causal: bool,
    sliding_window: Option<usize>,
    has_rope: bool,
    // per-head f32 attention sinks `[heads]`: a logit that takes softmax mass and adds no value
    sinks: Option<Tensor>,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum DraftAttentionLayout {
    HeadsFirst,
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    TokensFirst,
}

/// Per-sequence accumulated context keys/values stacked over layers,
/// `[layers, kv_heads, len, head_dim]` with rotary already applied to the keys. `next_pos` is the
/// absolute position of the next token to append; `start_pos` the absolute position of the first
/// cached entry (after window trimming).
struct SeqCtxCache {
    k: Tensor,
    v: Tensor,
    start_pos: usize,
    next_pos: usize,
}

/// One sequence's context rows to append at absolute positions `start_pos..start_pos + rows`.
pub struct CtxAppend {
    pub seq_id: usize,
    pub rows: usize,
    pub start_pos: usize,
}

pub struct DFlashPreparedContext {
    k: Tensor,
    v: Tensor,
    rows: usize,
    // `[rows, hidden]` each row's recurrent Markov head context
    head_context: Option<Tensor>,
}

fn contiguous_row_range(indices: &[u32]) -> Option<(usize, usize)> {
    let start = usize::try_from(*indices.first()?).ok()?;
    indices
        .iter()
        .enumerate()
        .all(|(offset, index)| usize::try_from(*index).ok() == start.checked_add(offset))
        .then_some((start, indices.len()))
}

fn select_ctx_kv_rows(k: &Tensor, v: &Tensor, row_indices: &[u32]) -> Result<(Tensor, Tensor)> {
    if row_indices.is_empty() {
        return Ok((k.narrow(2, 0, 0)?, v.narrow(2, 0, 0)?));
    }
    if let Some((start, len)) = contiguous_row_range(row_indices) {
        return Ok((k.narrow(2, start, len)?, v.narrow(2, start, len)?));
    }
    let row_indices = Tensor::from_vec(row_indices.to_vec(), (row_indices.len(),), k.device())?;
    Ok((
        k.contiguous()?.index_select(&row_indices, 2)?,
        v.contiguous()?.index_select(&row_indices, 2)?,
    ))
}

fn gather_ctx_taps(taps: &[Tensor], flat_row_indices: Vec<u32>, device: &Device) -> Result<Tensor> {
    let Some(first) = taps.first() else {
        inference_tensor::bail!("DFlash context append has no taps");
    };
    let (source_batch, source_rows, _) = first.dims3()?;
    let source_len = source_batch
        .checked_mul(source_rows)
        .ok_or_else(|| inference_tensor::Error::msg("DFlash context tap row count overflow"))?;
    if flat_row_indices
        .iter()
        .any(|index| usize::try_from(*index).map_or(true, |index| index >= source_len))
    {
        inference_tensor::bail!("DFlash context tap row index is out of range");
    }
    #[cfg(feature = "cuda")]
    if let Some(packed) = inference_nn::cuda::dflash_context::pack_taps(taps, &flat_row_indices)? {
        return packed.unsqueeze(0);
    }
    let contiguous_range = contiguous_row_range(&flat_row_indices);
    let indices = if contiguous_range.is_none() {
        let len = flat_row_indices.len();
        Some(Tensor::from_vec(flat_row_indices, (len,), device)?)
    } else {
        None
    };
    let mut gathered = Vec::with_capacity(taps.len());
    for tap in taps {
        let (batch, rows, hidden) = tap.dims3()?;
        if (batch, rows) != (source_batch, source_rows) {
            inference_tensor::bail!("DFlash context tap row shapes changed");
        }
        if !tap.device().same_device(device) {
            inference_tensor::bail!("DFlash context taps must be on the draft device");
        }
        let tap = if tap.is_contiguous() {
            tap.clone()
        } else {
            tap.contiguous()?
        };
        let flat = tap.reshape((source_len, hidden))?;
        gathered.push(match contiguous_range {
            Some((start, len)) => flat.narrow(0, start, len)?,
            None => flat.index_select(indices.as_ref().expect("non-contiguous row indices"), 0)?,
        });
    }
    let packed = if gathered.len() == 1 {
        gathered.pop().expect("one DFlash tap")
    } else {
        Tensor::cat(&gathered.iter().collect::<Vec<_>>(), D::Minus1)?
    };
    packed.unsqueeze(0)
}

struct AdaptiveState {
    max_n: usize,
}

#[derive(Clone, Copy)]
enum DFlashSequenceEviction {
    Dormant,
    Released,
}

#[derive(Clone, Copy)]
pub struct DFlashSamplingInputs<'a> {
    pub inverse_temperatures: &'a [f32],
    pub uniforms: &'a [f32],
}

/// A draft block's normed rows `[batch, drafts, hidden]` at its drafting positions, with DSpine's last-write stash
/// over the same rows.
pub struct DraftHidden {
    pub rows: Tensor,
    stash: Option<BridgeStash>,
    // `[batch, hidden]` each sequence's drafting-head context
    head_context: Option<Tensor>,
}

pub enum DFlashProposalBatch {
    Tokens(Vec<Vec<u32>>),
    Sparse {
        tokens: Vec<Vec<u32>>,
        candidate_ids: Tensor,
        candidate_probs: Tensor,
    },
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    DeviceTokens(Tensor),
    #[cfg(feature = "cuda")]
    DeviceSparse {
        tokens: Tensor,
        candidate_ids: Tensor,
        candidate_probs: Tensor,
    },
}

fn lilicorr_proposals(
    head: &LiLiCorrHead,
    inputs: &ScoreInputs<'_>,
    sampling: Option<DFlashSamplingInputs<'_>>,
) -> Result<DFlashProposalBatch> {
    let (batch, positions, _) = inputs.rows.dims3()?;
    let device = inputs.rows.device();
    let Some(sampling) = sampling else {
        let tokens = head.greedy(inputs)?;
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        if tokens.device().is_cuda() {
            return Ok(DFlashProposalBatch::DeviceTokens(tokens.contiguous()?));
        }
        return Ok(DFlashProposalBatch::Tokens(tokens.to_vec2::<u32>()?));
    };
    // off CUDA the walk runs on the host
    let device = if device.is_cuda() {
        device
    } else {
        &Device::Cpu
    };
    let sampled = head.sample(
        inputs,
        &Tensor::from_vec(sampling.inverse_temperatures.to_vec(), (batch,), device)?,
        &Tensor::from_vec(sampling.uniforms.to_vec(), (batch, positions), device)?,
    )?;
    #[cfg(feature = "cuda")]
    if device.is_cuda() {
        return Ok(DFlashProposalBatch::DeviceSparse {
            tokens: sampled.tokens,
            candidate_ids: sampled.candidate_ids,
            candidate_probs: sampled.candidate_probs,
        });
    }
    Ok(DFlashProposalBatch::Sparse {
        tokens: sampled.tokens.to_vec2::<u32>()?,
        candidate_ids: sampled.candidate_ids,
        candidate_probs: sampled.candidate_probs,
    })
}

fn update_dormant_sequences(
    dormant: &mut HashSet<usize>,
    seq_ids: &[usize],
    eviction: DFlashSequenceEviction,
) {
    match eviction {
        DFlashSequenceEviction::Dormant => dormant.extend(seq_ids.iter().copied()),
        DFlashSequenceEviction::Released => {
            for seq_id in seq_ids {
                dormant.remove(seq_id);
            }
        }
    }
}

#[cfg(any(all(feature = "cuda", target_family = "unix"), test))]
struct DFlashGraphHostRows {
    token_ids: Vec<u32>,
    rope_indices: Vec<u32>,
    anchors: Vec<u32>,
    selector_inverse_temperatures: Option<Vec<f32>>,
    selector_uniforms: Option<Vec<f32>>,
}

#[cfg(any(all(feature = "cuda", target_family = "unix"), test))]
#[derive(Clone, Copy)]
struct DFlashGraphHostInput<'a> {
    anchors: &'a [u32],
    start_positions: &'a [usize],
    mask_token_id: u32,
    block: usize,
    batch_bucket: usize,
    sampling: Option<DFlashSamplingInputs<'a>>,
}

#[cfg(any(all(feature = "cuda", target_family = "unix"), test))]
impl DFlashGraphHostRows {
    fn update(&mut self, input: DFlashGraphHostInput<'_>) -> Result<()> {
        let DFlashGraphHostInput {
            anchors,
            start_positions,
            mask_token_id,
            block,
            batch_bucket,
            sampling,
        } = input;
        if anchors.is_empty() || anchors.len() != start_positions.len() {
            inference_tensor::bail!("DFlash graph inputs must contain matching non-empty rows");
        }
        if block == 0 || batch_bucket < anchors.len() {
            inference_tensor::bail!("DFlash graph input shape is invalid");
        }
        if let Some(sampling) = sampling {
            let expected_uniforms = anchors.len().checked_mul(block - 1).ok_or_else(|| {
                inference_tensor::Error::msg("DFlash sampling input size overflow")
            })?;
            if sampling.inverse_temperatures.len() != anchors.len()
                || sampling.uniforms.len() != expected_uniforms
            {
                inference_tensor::bail!("DFlash sampling inputs do not match the graph rows");
            }
        }

        self.token_ids.clear();
        self.rope_indices.clear();
        self.anchors.clear();
        self.token_ids.reserve(batch_bucket * block);
        self.rope_indices.reserve(batch_bucket * block);
        self.anchors.reserve(batch_bucket);
        for row in 0..batch_bucket {
            let source = row.min(anchors.len() - 1);
            let anchor = anchors[source];
            let start = start_positions[source];
            self.anchors.push(anchor);
            self.token_ids.push(anchor);
            self.token_ids
                .extend(std::iter::repeat_n(mask_token_id, block - 1));
            for offset in 0..block {
                let position = start.checked_add(offset).ok_or_else(|| {
                    inference_tensor::Error::msg("DFlash graph position overflow")
                })?;
                self.rope_indices
                    .push(u32::try_from(position).map_err(inference_tensor::Error::wrap)?);
            }
        }

        match sampling {
            Some(sampling) => {
                let inverse_temperatures = self
                    .selector_inverse_temperatures
                    .get_or_insert_with(Vec::new);
                inverse_temperatures.clear();
                inverse_temperatures.resize(batch_bucket, 0.0);
                inverse_temperatures[..anchors.len()]
                    .copy_from_slice(sampling.inverse_temperatures);
                let uniforms = self.selector_uniforms.get_or_insert_with(Vec::new);
                uniforms.clear();
                uniforms.resize(batch_bucket * (block - 1), 0.0);
                uniforms[..sampling.uniforms.len()].copy_from_slice(sampling.uniforms);
            }
            None => {
                self.selector_inverse_temperatures = None;
                self.selector_uniforms = None;
            }
        }
        Ok(())
    }
}

#[cfg(any(all(feature = "cuda", target_family = "unix"), test))]
fn dflash_graph_host_rows(input: DFlashGraphHostInput<'_>) -> Result<DFlashGraphHostRows> {
    let DFlashGraphHostInput {
        block,
        batch_bucket,
        sampling,
        ..
    } = input;
    let mut rows = DFlashGraphHostRows {
        token_ids: Vec::with_capacity(batch_bucket * block),
        rope_indices: Vec::with_capacity(batch_bucket * block),
        anchors: Vec::with_capacity(batch_bucket),
        selector_inverse_temperatures: sampling.map(|_| Vec::with_capacity(batch_bucket)),
        selector_uniforms: sampling.map(|_| Vec::with_capacity(batch_bucket * (block - 1))),
    };
    rows.update(input)?;
    Ok(rows)
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct DFlashCudaGraphKey {
    batch_bucket: usize,
    block: usize,
    selector_mode: DFlashSelectorMode,
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum DFlashSelectorMode {
    Disabled,
    Greedy,
    Sampling,
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
struct DFlashCudaGraphBuffers {
    token_ids: Var,
    rope_indices: Var,
    anchors: Var,
    block_tables: Var,
    slot_mapping: Var,
    cumulative_kv_lens: Var,
    cumulative_query_lens: Tensor,
    output_tokens: Var,
    selector_inverse_temperatures: Option<Var>,
    selector_uniforms: Option<Var>,
    output_candidate_ids: Option<Var>,
    output_candidate_probs: Option<Var>,
    // `[batch_bucket, hidden]` what the drafting head reads of each sequence
    head_contexts: Option<Var>,
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
struct DFlashCudaGraphEntry {
    key: DFlashCudaGraphKey,
    staging: inference_nn::cuda::graph_capture::CudaGraphHostStaging,
    buffers: DFlashCudaGraphBuffers,
    token_embedding: Arc<dyn QuantMethod>,
    lm_head: Arc<dyn QuantMethod>,
    mask_token_id: u32,
    host_rows: DFlashGraphHostRows,
    graph: inference_nn::cuda::graph_capture::CudaGraphHandle,
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
struct DFlashCudaGraphState {
    entries: Vec<DFlashCudaGraphEntry>,
    warmed: HashSet<DFlashCudaGraphKey>,
    failed: HashSet<DFlashCudaGraphKey>,
    capacity: usize,
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
impl Default for DFlashCudaGraphState {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            warmed: HashSet::new(),
            failed: HashSet::new(),
            capacity: DFLASH_CUDA_GRAPH_DEFAULT_CACHE_CAPACITY,
        }
    }
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
struct DFlashCudaGraphRun<'a> {
    model: &'a DFlashDraftModel,
    key: DFlashCudaGraphKey,
    anchors: &'a [u32],
    start_positions: &'a [usize],
    sampling: Option<DFlashSamplingInputs<'a>>,
    pass: DFlashGraphPass<'a>,
    real_batch: usize,
}

/// What a windowed graph's pass reads beside its host rows.
#[cfg(all(feature = "cuda", target_family = "unix"))]
#[derive(Clone, Copy)]
struct DFlashGraphPass<'a> {
    attention_batch: &'a WindowedKvBatch,
    // `[batch_bucket, hidden]`
    head_contexts: Option<&'a Tensor>,
    token_embedding: TargetEmbedding<'a>,
    lm_head: &'a Arc<dyn QuantMethod>,
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
struct DFlashGraphTemporarySequences<'a> {
    pool: &'a Mutex<WindowedKvPool>,
    seq_ids: Vec<usize>,
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
impl<'a> DFlashGraphTemporarySequences<'a> {
    fn acquire(pool: &'a Mutex<WindowedKvPool>, count: usize) -> Result<Self> {
        let mut locked = pool.lock().expect("dflash windowed pool poisoned");
        let mut seq_ids = Vec::with_capacity(count);
        let mut candidate = usize::MAX;
        while seq_ids.len() < count {
            if locked.sequence(candidate).is_none() {
                if let Err(err) = locked.acquire_at(candidate, 0) {
                    for seq_id in &seq_ids {
                        locked.release(*seq_id);
                    }
                    return Err(err);
                }
                seq_ids.push(candidate);
            }
            candidate = candidate.checked_sub(1).ok_or_else(|| {
                inference_tensor::Error::msg("DFlash graph temporary sequence id space exhausted")
            })?;
        }
        Ok(Self { pool, seq_ids })
    }

    fn attention_batch(&self, batch: usize, block: usize) -> Result<WindowedKvBatch> {
        let queries = self.seq_ids[..batch]
            .iter()
            .map(|seq_id| WindowedKvQuery {
                seq_id: *seq_id,
                query_len: block,
            })
            .collect::<Vec<_>>();
        self.pool
            .lock()
            .expect("dflash windowed pool poisoned")
            .scratch_graph_batch(&queries, batch)
    }
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
impl Drop for DFlashGraphTemporarySequences<'_> {
    fn drop(&mut self) {
        let mut pool = self.pool.lock().expect("dflash windowed pool poisoned");
        for seq_id in &self.seq_ids {
            pool.release(*seq_id);
        }
    }
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
struct DFlashCudaGraphOutput {
    tokens: Tensor,
    candidate_ids: Option<Tensor>,
    candidate_probs: Option<Tensor>,
}

#[cfg(any(all(feature = "cuda", target_family = "unix"), test))]
fn copy_dflash_graph_output_rows(output: &Tensor, real_batch: usize) -> Result<Tensor> {
    output.narrow(0, 0, real_batch)?.copy()
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
impl DFlashCudaGraphOutput {
    fn finish(self, real_batch: usize) -> Result<DFlashProposalBatch> {
        let tokens = copy_dflash_graph_output_rows(&self.tokens, real_batch)?;
        match (self.candidate_ids, self.candidate_probs) {
            (Some(candidate_ids), Some(candidate_probs)) => Ok(DFlashProposalBatch::DeviceSparse {
                tokens,
                candidate_ids: copy_dflash_graph_output_rows(&candidate_ids, real_batch)?,
                candidate_probs: copy_dflash_graph_output_rows(&candidate_probs, real_batch)?,
            }),
            (None, None) => Ok(DFlashProposalBatch::DeviceTokens(tokens)),
            _ => {
                inference_tensor::bail!("DFlash selector returned incomplete sparse probabilities")
            }
        }
    }
}

/// Rows `[tokens, kv_heads, head_dim]` into a drafter's paged layer at `slots`: a q8 cache quantizes (and rotates) them,
/// and a cache of halves rounds f32 ones.
#[cfg(all(feature = "cuda", target_family = "unix"))]
fn write_paged_rows(
    k: &Tensor,
    v: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    slots: &Tensor,
) -> Result<()> {
    if key_cache.dtype() == DType::U8 {
        return inference_paged_attn::reshape_and_cache_quant(k, v, key_cache, value_cache, slots);
    }
    let dtype = key_cache.dtype();
    inference_paged_attn::reshape_and_cache_flashinfer(
        &k.to_dtype(dtype)?,
        &v.to_dtype(dtype)?,
        key_cache,
        value_cache,
        slots,
        inference_paged_attn::DEFAULT_FP8_KV_CACHE_SCALES,
    )
}

/// A paged draft's rows on the host: `[batch, width]` block tables, its rows' slots and each sequence's length.
#[cfg(all(feature = "cuda", target_family = "unix"))]
struct PagedDraftSlots {
    tables: Vec<u32>,
    width: usize,
    slots: Vec<i64>,
    kv_lens: Vec<u32>,
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
/// A paged draft's attention inputs: `[batch, width]` block tables, its rows' slots, each sequence's length with its
/// rows, and the packed rows' offsets.
#[derive(Clone, Copy)]
struct PagedDraftMeta<'a> {
    block_tables: &'a Tensor,
    slot_mapping: &'a Tensor,
    seq_lens: &'a Tensor,
    cumulative_query_lens: &'a Tensor,
    // a mixed drafter's sliding layers: the windowed pool's tables, slots and windowed lengths for the same rows
    pool: Option<PoolDraftMeta<'a>>,
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
#[derive(Clone, Copy)]
struct PoolDraftMeta<'a> {
    block_tables: &'a Tensor,
    slot_mapping: &'a Tensor,
    seq_lens: &'a Tensor,
    cumulative_query_lens: &'a Tensor,
    max_query_len: usize,
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
struct DFlashWindowedForward<'a> {
    noise_embedding: &'a Tensor,
    anchors: Option<&'a Tensor>,
    q_cos: &'a Tensor,
    q_sin: &'a Tensor,
    batch: usize,
    block: usize,
    attention_batch: &'a WindowedKvBatch,
    metadata: &'a WindowedKvBatchTensors,
}

/// The target's paged cache, for a drafter whose layers live in it: every layer's K/V and the block manager.
#[derive(Clone, Copy)]
pub struct DFlashPagedCache<'a> {
    pub kv_cache: &'a [(Tensor, Tensor)],
    pub metadata: &'a inference_nn::paged_attention::PagedAttentionMeta,
}

pub struct DFlashDraftModel {
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    cuda_graphs: Mutex<DFlashCudaGraphState>,
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    paged_graphs: Mutex<paged_graph::PagedGraphState>,
    layers: Vec<DFlashLayer>,
    context: ContextProjection,
    #[cfg(feature = "cuda")]
    context_k_norm_weights: Option<Tensor>,
    norm: RmsNorm,
    selector: Option<CandidateSelector>,
    draft_sampling_method: MtpDraftSamplingMethod,
    inv_freq: Tensor,
    rope_attention_factor: f32,
    pub target_layer_ids: Vec<usize>,
    pub hyper_tap: HyperTap,
    mask_token_id: u32,
    // noise rows per block; the first `draft_row_offset` of them only condition, the rest draft
    block_size: usize,
    draft_row_offset: usize,
    markov: Option<Markov>,
    own_head: Option<OwnHead>,
    activation: Activation,
    lilicorr: Option<LiLiCorrHead>,
    // what the drafting head reads of each sequence's last committed row (Inkling 2's recurrent head, LiLiCorr)
    head_contexts: Mutex<HashMap<usize, Tensor>>,
    // local layers see the window before the block's start, whatever the row (Inkling 2's)
    windows_from_block_start: bool,
    dspine: Option<DSpineHead>,
    // a full-attention drafter keeps its layers in the target's paged cache, from this layer index on
    full_attention: bool,
    paged_first_layer: Option<usize>,
    paged_next_pos: Mutex<HashMap<usize, usize>>,
    // each layer's place in the windowed pool and among the paged layers (a mixed drafter splits them)
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    pool_layers: Vec<Option<usize>>,
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    paged_layers: Vec<Option<usize>>,
    // the config chose a mixed layout: sliding layers pooled, the rest paged
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    mixed_kv: bool,
    // the drafter's own embedding of its mask token, `[hidden]`, when its checkpoint carries a table (NVIDIA's
    // Lightning drafters train that one row and freeze the rest at the target's)
    mask_embedding: Option<Tensor>,
    input_embedding_scale: f64,
    output_multiplier: f64,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    dtype: DType,
    device: Device,
    ctx_cache: Mutex<HashMap<usize, SeqCtxCache>>,
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    windowed_pool: Option<Mutex<WindowedKvPool>>,
    dormant_seqs: Mutex<HashSet<usize>>,
    // cos/sin for positions 0..ROPE_CACHE_LEN, [len, head_dim/2]
    rope_table: (Tensor, Tensor),
    mask_cache: Mutex<HashMap<MaskKey, Tensor>>,
    adaptive: Mutex<Option<AdaptiveState>>,
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
struct DFlashPagedPrefixState {
    checkpoint: WindowedKvCheckpoint,
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
impl PagedAuxiliaryPrefixState for DFlashPagedPrefixState {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn bytes(&self) -> usize {
        self.checkpoint.bytes()
    }
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
impl DFlashCudaGraphBuffers {
    fn new(
        key: DFlashCudaGraphKey,
        rows: &DFlashGraphHostRows,
        batch: &WindowedKvBatch,
        head_contexts: Option<&Tensor>,
        model: &DFlashDraftModel,
    ) -> Result<Self> {
        let device = &model.device;
        let token_ids = Var::from_tensor(&Tensor::from_vec(
            rows.token_ids.clone(),
            (key.batch_bucket, key.block),
            device,
        )?)?;
        let rope_indices = Var::from_tensor(&Tensor::from_vec(
            rows.rope_indices.clone(),
            (key.batch_bucket * key.block,),
            device,
        )?)?;
        let anchors = Var::from_tensor(&Tensor::from_vec(
            rows.anchors.clone(),
            (key.batch_bucket,),
            device,
        )?)?;
        let block_tables = Var::from_tensor(&Tensor::from_vec(
            batch.block_tables_for_graph().to_vec(),
            (key.batch_bucket, batch.block_table_width_for_graph()),
            device,
        )?)?;
        let slot_mapping = Var::from_tensor(&Tensor::from_vec(
            batch.slot_mapping_for_graph().to_vec(),
            (key.batch_bucket * key.block,),
            device,
        )?)?;
        let cumulative_kv_lens = Var::from_tensor(&Tensor::from_vec(
            batch.cumulative_kv_lens_for_graph().to_vec(),
            (key.batch_bucket + 1,),
            device,
        )?)?;
        let cumulative_query_lens = Tensor::from_vec(
            batch.cumulative_query_lens_for_graph().to_vec(),
            (key.batch_bucket + 1,),
            device,
        )?;
        let output_tokens = Var::zeros(
            (key.batch_bucket, key.block - model.draft_row_offset),
            DType::U32,
            device,
        )?;
        let (
            selector_inverse_temperatures,
            selector_uniforms,
            output_candidate_ids,
            output_candidate_probs,
        ) = if key.selector_mode == DFlashSelectorMode::Sampling {
            let top_k = model
                .candidate_top_k()
                .expect("sampling graph key requires a selector");
            let inverse_temperatures = rows
                .selector_inverse_temperatures
                .as_ref()
                .expect("sampling graph rows require inverse temperatures");
            let uniforms = rows
                .selector_uniforms
                .as_ref()
                .expect("sampling graph rows require uniforms");
            (
                Some(Var::from_tensor(&Tensor::from_vec(
                    inverse_temperatures.clone(),
                    (key.batch_bucket,),
                    device,
                )?)?),
                Some(Var::from_tensor(&Tensor::from_vec(
                    uniforms.clone(),
                    (key.batch_bucket, key.block - 1),
                    device,
                )?)?),
                Some(Var::zeros(
                    (key.batch_bucket, key.block - 1, top_k),
                    DType::U32,
                    device,
                )?),
                Some(Var::zeros(
                    (key.batch_bucket, key.block - 1, top_k),
                    DType::F32,
                    device,
                )?),
            )
        } else {
            (None, None, None, None)
        };
        Ok(Self {
            token_ids,
            rope_indices,
            anchors,
            block_tables,
            slot_mapping,
            cumulative_kv_lens,
            cumulative_query_lens,
            output_tokens,
            selector_inverse_temperatures,
            selector_uniforms,
            output_candidate_ids,
            output_candidate_probs,
            head_contexts: head_contexts.map(Var::from_tensor).transpose()?,
        })
    }

    fn metadata(&self) -> WindowedKvBatchTensors {
        WindowedKvBatchTensors {
            block_tables: self.block_tables.as_detached_tensor(),
            slot_mapping: self.slot_mapping.as_detached_tensor(),
            cumulative_query_lens: self.cumulative_query_lens.clone(),
            cumulative_kv_lens: self.cumulative_kv_lens.as_detached_tensor(),
        }
    }

    fn update(
        &self,
        rows: &DFlashGraphHostRows,
        batch: &WindowedKvBatch,
        head_contexts: Option<&Tensor>,
        staging: &mut inference_nn::cuda::graph_capture::CudaGraphHostStaging,
    ) -> Result<()> {
        let location = self.token_ids.device().location();
        staging.update(|staging| {
            staging.copy_from_u32_slice(
                "dflash_token_ids",
                location,
                &rows.token_ids,
                &self.token_ids,
            )?;
            staging.copy_from_u32_slice(
                "dflash_rope_indices",
                location,
                &rows.rope_indices,
                &self.rope_indices,
            )?;
            staging.copy_from_u32_slice(
                "dflash_anchors",
                location,
                &rows.anchors,
                &self.anchors,
            )?;
            staging.copy_from_u32_slice(
                "dflash_block_tables",
                location,
                batch.block_tables_for_graph(),
                &self.block_tables,
            )?;
            staging.copy_from_i64_slice(
                "dflash_slot_mapping",
                location,
                batch.slot_mapping_for_graph(),
                &self.slot_mapping,
            )?;
            staging.copy_from_u32_slice(
                "dflash_cumulative_kv_lens",
                location,
                batch.cumulative_kv_lens_for_graph(),
                &self.cumulative_kv_lens,
            )?;
            match (
                &rows.selector_inverse_temperatures,
                &rows.selector_uniforms,
                &self.selector_inverse_temperatures,
                &self.selector_uniforms,
            ) {
                (
                    Some(inverse_temperatures),
                    Some(uniforms),
                    Some(dst_temperatures),
                    Some(dst_uniforms),
                ) => {
                    staging.copy_from_f32_slice(
                        "dflash_selector_inverse_temperatures",
                        location,
                        inverse_temperatures,
                        dst_temperatures,
                    )?;
                    staging.copy_from_f32_slice(
                        "dflash_selector_uniforms",
                        location,
                        uniforms,
                        dst_uniforms,
                    )
                }
                (None, None, None, None) => Ok(()),
                _ => inference_tensor::bail!("DFlash graph selector sampling state changed"),
            }
        })?;
        if let (Some(src), Some(dst)) = (head_contexts, &self.head_contexts) {
            inference_nn::cuda::graph::copy_tensor(src, &dst.as_detached_tensor())?;
        }
        Ok(())
    }
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
impl DFlashCudaGraphEntry {
    fn matches_dependencies(
        &self,
        table: &Arc<dyn QuantMethod>,
        lm_head: &Arc<dyn QuantMethod>,
    ) -> bool {
        Arc::ptr_eq(&self.token_embedding, table) && Arc::ptr_eq(&self.lm_head, lm_head)
    }

    fn launch(&mut self, real_batch: usize) -> Result<DFlashProposalBatch> {
        let graph_event =
            CudaGraphEventGuard::new(CudaGraphComponent::DFlash, CudaGraphEvent::Replay);
        let phase_timer = CudaPhaseTimer::start(self.graph.stream())?;
        self.graph.launch()?;
        self.staging.record_graph_complete()?;
        let output = DFlashCudaGraphOutput {
            tokens: self.buffers.output_tokens.as_detached_tensor(),
            candidate_ids: self
                .buffers
                .output_candidate_ids
                .as_ref()
                .map(Var::as_detached_tensor),
            candidate_probs: self
                .buffers
                .output_candidate_probs
                .as_ref()
                .map(Var::as_detached_tensor),
        }
        .finish(real_batch)?;
        if let Some(timer) = phase_timer {
            timer.finish("dflash_graph", real_batch, self.key.block)?;
        }
        graph_event.success();
        record_cuda_graph_dispatch(
            CudaGraphComponent::DFlash,
            CudaGraphDispatchMode::Replay,
            CudaGraphDispatchReason::CacheHit,
        );
        Ok(output)
    }

    fn replay(
        &mut self,
        anchors: &[u32],
        start_positions: &[usize],
        sampling: Option<DFlashSamplingInputs<'_>>,
        batch: &WindowedKvBatch,
        head_contexts: Option<&Tensor>,
        real_batch: usize,
    ) -> Result<DFlashProposalBatch> {
        self.host_rows.update(DFlashGraphHostInput {
            anchors,
            start_positions,
            mask_token_id: self.mask_token_id,
            block: self.key.block,
            batch_bucket: self.key.batch_bucket,
            sampling,
        })?;
        self.buffers
            .update(&self.host_rows, batch, head_contexts, &mut self.staging)?;
        self.staging.order_before_graph()?;
        self.launch(real_batch)
    }

    fn release(self) -> (Arc<CudaStream>, Result<()>) {
        let Self {
            key: _,
            staging,
            buffers,
            token_embedding,
            lm_head,
            mask_token_id: _,
            host_rows,
            graph,
        } = self;
        let release = inference_nn::cuda::graph_capture::release_cuda_graph_resources(
            CudaGraphComponent::DFlash,
            graph,
            (staging, buffers, host_rows),
        );
        drop((token_embedding, lm_head));
        release
    }
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
fn release_dflash_cuda_graphs(entries: Vec<DFlashCudaGraphEntry>) {
    let mut streams = Vec::new();
    for entry in entries {
        let (stream, release_result) = entry.release();
        if let Err(err) = release_result {
            tracing::warn!("Failed to release DFlash CUDA graph entry storage: {err:?}");
        }
        if !streams.iter().any(|known: &Arc<CudaStream>| {
            known.context().cu_device() == stream.context().cu_device()
        }) {
            streams.push(stream);
        }
    }
    for stream in streams {
        if let Err(err) = inference_nn::cuda::graph_capture::trim_cuda_graph_memory(&stream) {
            tracing::warn!("Failed to trim released DFlash CUDA graph memory: {err:?}");
        }
    }
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
fn release_dflash_cuda_graph(entry: DFlashCudaGraphEntry) {
    release_dflash_cuda_graphs(vec![entry]);
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
impl Drop for DFlashCudaGraphState {
    fn drop(&mut self) {
        let entries = std::mem::take(&mut self.entries);
        record_cuda_graph_resident_entries(CudaGraphComponent::DFlash, 0);
        release_dflash_cuda_graphs(entries);
    }
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
impl DFlashCudaGraphState {
    fn evict_lru_for_memory_pressure(&mut self, max_entries: usize) -> usize {
        let entries = drain_dflash_lru_entries(&mut self.entries, max_entries);
        let evicted = entries.len();
        if evicted == 0 {
            return 0;
        }
        record_cuda_graph_resident_entries(CudaGraphComponent::DFlash, self.entries.len());
        release_dflash_cuda_graphs(entries);
        record_cuda_graph_evictions(
            CudaGraphComponent::DFlash,
            CudaGraphEvictionReason::MemoryPressure,
            evicted,
        );
        evicted
    }

    fn store(&mut self, entry: DFlashCudaGraphEntry) {
        if let Some(evicted) = take_cuda_graph_capacity_eviction(&mut self.entries, self.capacity) {
            record_cuda_graph_evictions(
                CudaGraphComponent::DFlash,
                CudaGraphEvictionReason::Capacity,
                1,
            );
            release_dflash_cuda_graph(evicted);
        }
        self.warmed.remove(&entry.key);
        self.failed.remove(&entry.key);
        self.entries.push(entry);
        record_cuda_graph_resident_entries(CudaGraphComponent::DFlash, self.entries.len());
    }

    fn retire_failed_entry(
        &mut self,
        entry: DFlashCudaGraphEntry,
        operation: &str,
        failure: inference_tensor::Error,
    ) -> Result<()> {
        let key = entry.key;
        let synchronize_result = entry
            .graph
            .stream()
            .synchronize()
            .map_err(inference_tensor::Error::wrap);
        self.failed.insert(key);
        self.warmed.remove(&key);
        record_cuda_graph_resident_entries(CudaGraphComponent::DFlash, self.entries.len());
        release_dflash_cuda_graph(entry);
        match synchronize_result {
            Ok(()) => {
                tracing::warn!(
                    batch_bucket = key.batch_bucket,
                    block = key.block,
                    "DFlash CUDA graph {operation} failed; disabled this shape and retrying eagerly: {failure:?}"
                );
                Ok(())
            }
            Err(synchronize_err) => Err(inference_tensor::Error::msg(format!(
                "DFlash CUDA graph {operation} failed: {failure}; recovery synchronization failed: {synchronize_err}"
            ))),
        }
    }

    fn eager(
        model: &DFlashDraftModel,
        key: DFlashCudaGraphKey,
        rows: &DFlashGraphHostRows,
        pass: DFlashGraphPass<'_>,
        real_batch: usize,
    ) -> Result<DFlashProposalBatch> {
        let buffers = DFlashCudaGraphBuffers::new(
            key,
            rows,
            pass.attention_batch,
            pass.head_contexts,
            model,
        )?;
        let Device::Cuda(cuda_device) = &model.device else {
            inference_tensor::bail!("DFlash CUDA graph expected a CUDA device");
        };
        let _htod_cache_guard = cuda_device.enable_cuda_graph_htod_cache();
        model
            .cuda_graph_output(key, &buffers, pass)?
            .finish(real_batch)
    }

    fn capture(
        model: &DFlashDraftModel,
        key: DFlashCudaGraphKey,
        host_rows: DFlashGraphHostRows,
        pass: DFlashGraphPass<'_>,
    ) -> Result<DFlashCudaGraphEntry> {
        let graph_event =
            CudaGraphEventGuard::new(CudaGraphComponent::DFlash, CudaGraphEvent::Capture);
        let buffers = DFlashCudaGraphBuffers::new(
            key,
            &host_rows,
            pass.attention_batch,
            pass.head_contexts,
            model,
        )?;
        model.device.synchronize()?;
        let Device::Cuda(cuda_device) = &model.device else {
            inference_tensor::bail!("DFlash CUDA graph expected a CUDA device");
        };
        let stream = cuda_device.cuda_stream();
        let _memory_pool_guard =
            inference_nn::cuda::graph_capture::prepare_cuda_graph_memory_pool(&stream)?;
        let _htod_cache_guard = cuda_device.enable_cuda_graph_htod_cache();
        let capture = inference_nn::cuda::graph_capture::CudaCapture::begin(&stream)?;

        let output = model
            .cuda_graph_output(key, &buffers, pass)
            .map_err(|err| err.context("DFlash CUDA graph forward capture failed"))?;
        let copy_result = (|| {
            inference_nn::cuda::graph::copy_tensor(
                &output.tokens,
                &buffers.output_tokens.as_detached_tensor(),
            )?;
            match (
                output.candidate_ids,
                output.candidate_probs,
                &buffers.output_candidate_ids,
                &buffers.output_candidate_probs,
            ) {
                (Some(ids), Some(probs), Some(dst_ids), Some(dst_probs)) => {
                    inference_nn::cuda::graph::copy_tensor(&ids, &dst_ids.as_detached_tensor())?;
                    inference_nn::cuda::graph::copy_tensor(&probs, &dst_probs.as_detached_tensor())
                }
                (None, None, None, None) => Ok(()),
                _ => inference_tensor::bail!("DFlash graph selector output shape changed"),
            }
        })();
        copy_result.map_err(|err| err.context("DFlash CUDA graph output copy capture failed"))?;
        let graph = capture.finish()?;
        graph.upload()?;
        let staging = inference_nn::cuda::graph_capture::CudaGraphHostStaging::new(stream)?;
        let entry = DFlashCudaGraphEntry {
            key,
            staging,
            buffers,
            token_embedding: pass.token_embedding.table.clone(),
            lm_head: pass.lm_head.clone(),
            mask_token_id: model.mask_token_id,
            host_rows,
            graph,
        };
        graph_event.success();
        Ok(entry)
    }

    fn run(&mut self, run: DFlashCudaGraphRun<'_>) -> Result<Option<DFlashProposalBatch>> {
        let DFlashCudaGraphRun {
            model,
            key,
            anchors,
            start_positions,
            sampling,
            pass,
            real_batch,
        } = run;
        if let Some(position) = self.entries.iter().position(|entry| {
            entry.key == key && entry.matches_dependencies(pass.token_embedding.table, pass.lm_head)
        }) {
            let mut entry = self.entries.remove(position);
            match entry.replay(
                anchors,
                start_positions,
                sampling,
                pass.attention_batch,
                pass.head_contexts,
                real_batch,
            ) {
                Ok(tokens) => {
                    self.entries.push(entry);
                    return Ok(Some(tokens));
                }
                Err(err) => {
                    self.retire_failed_entry(entry, "replay", err)?;
                    let graph_event = CudaGraphEventGuard::new(
                        CudaGraphComponent::DFlash,
                        CudaGraphEvent::EagerFallback,
                    );
                    let result = Self::eager(
                        model,
                        key,
                        &dflash_graph_host_rows(DFlashGraphHostInput {
                            anchors,
                            start_positions,
                            mask_token_id: model.mask_token_id,
                            block: key.block,
                            batch_bucket: key.batch_bucket,
                            sampling,
                        })?,
                        pass,
                        real_batch,
                    )
                    .map(Some)
                    .map_err(|err| err.context("DFlash eager fallback after graph replay failed"));
                    if result.is_ok() {
                        graph_event.success();
                    }
                    return result;
                }
            }
        }
        let mismatched = self
            .entries
            .iter()
            .position(|entry| entry.key == key)
            .map(|position| self.entries.remove(position));
        if let Some(entry) = mismatched {
            record_cuda_graph_resident_entries(CudaGraphComponent::DFlash, self.entries.len());
            release_dflash_cuda_graph(entry);
        }
        if self.failed.contains(&key) {
            return Ok(None);
        }
        if self.warmed.insert(key) {
            let graph_event =
                CudaGraphEventGuard::new(CudaGraphComponent::DFlash, CudaGraphEvent::EagerFallback);
            let rows = dflash_graph_host_rows(DFlashGraphHostInput {
                anchors,
                start_positions,
                mask_token_id: model.mask_token_id,
                block: key.block,
                batch_bucket: key.batch_bucket,
                sampling,
            })?;
            let result = Self::eager(model, key, &rows, pass, real_batch).map(Some);
            if result.is_ok() {
                graph_event.success();
            }
            return result;
        }

        let rows = dflash_graph_host_rows(DFlashGraphHostInput {
            anchors,
            start_positions,
            mask_token_id: model.mask_token_id,
            block: key.block,
            batch_bucket: key.batch_bucket,
            sampling,
        })?;
        let mut entry = match Self::capture(model, key, rows, pass) {
            Ok(entry) => entry,
            Err(err) => {
                self.failed.insert(key);
                tracing::warn!(
                    batch_bucket = key.batch_bucket,
                    block = key.block,
                    "DFlash CUDA graph capture disabled for this shape: {err:?}"
                );
                return Ok(None);
            }
        };
        let tokens = match entry.launch(real_batch) {
            Ok(tokens) => tokens,
            Err(err) => {
                self.retire_failed_entry(entry, "first launch", err)?;
                let graph_event = CudaGraphEventGuard::new(
                    CudaGraphComponent::DFlash,
                    CudaGraphEvent::EagerFallback,
                );
                let result = Self::eager(
                    model,
                    key,
                    &dflash_graph_host_rows(DFlashGraphHostInput {
                        anchors,
                        start_positions,
                        mask_token_id: model.mask_token_id,
                        block: key.block,
                        batch_bucket: key.batch_bucket,
                        sampling,
                    })?,
                    pass,
                    real_batch,
                )
                .map(Some)
                .map_err(|err| {
                    err.context("DFlash eager fallback after first graph launch failed")
                });
                if result.is_ok() {
                    graph_event.success();
                }
                return result;
            }
        };
        tracing::debug!(
            batch_bucket = key.batch_bucket,
            block = key.block,
            "Captured DFlash CUDA graph"
        );
        self.store(entry);
        Ok(Some(tokens))
    }
}

// The drafter's projections, read from its quantized-weight cache when an earlier load wrote one
struct DrafterLinears<'a> {
    isq: Option<IsqType>,
    cache: Option<inference_quant::IsqCache>,
    device: &'a Device,
}

impl<'a> DrafterLinears<'a> {
    fn new(
        isq: Option<IsqType>,
        weight_paths: &[std::path::PathBuf],
        dtype: DType,
        device: &'a Device,
    ) -> Self {
        let cache = isq.and_then(|ty| {
            let dir = inference_tensor::kernel_library::user_cache()?.join(DRAFTER_CACHE_DIR);
            let stamps = weight_paths
                .iter()
                .map(|path| {
                    let meta = fs::metadata(path).ok()?;
                    Some(format!(
                        "{} {} {:?}",
                        path.display(),
                        meta.len(),
                        meta.modified().ok()?
                    ))
                })
                .collect::<Option<Vec<_>>>()?;
            let key = format!(
                "dflash {}\nisq {ty:?}\ndtype {dtype:?}\n{}",
                env!("CARGO_PKG_VERSION"),
                stamps.join("\n")
            );
            let group = weight_paths.first()?.parent()?.display().to_string();
            Some(inference_quant::IsqCache::open(&dir, &group, &key))
        });
        Self { isq, cache, device }
    }

    fn cached(&self) -> bool {
        self.cache
            .as_ref()
            .is_some_and(inference_quant::IsqCache::is_complete)
    }

    fn linear(
        &mut self,
        name: &str,
        weight: impl FnOnce() -> Result<Tensor>,
    ) -> Result<Arc<dyn QuantMethod>> {
        let (isq, device) = (self.isq, self.device);
        match (&mut self.cache, isq) {
            (Some(cache), Some(ty)) => cache.linear(name, ty, device, || {
                linear_from_weight(weight()?, isq, device)
            }),
            _ => linear_from_weight(weight()?, isq, device),
        }
    }

    // a fresh cache is written off the load path: about 1 GB at q4k
    fn finish(self) {
        let Some(cache) = self.cache else {
            return;
        };
        let path = cache.path().to_path_buf();
        if cache.is_complete() {
            tracing::info!("Read the quantized drafter from {}", path.display());
            return;
        }
        std::thread::spawn(move || match cache.finish() {
            Ok(()) => tracing::info!("Kept the quantized drafter in {}", path.display()),
            Err(error) => tracing::warn!(
                "Failed keeping the quantized drafter in {}: {error}",
                path.display()
            ),
        });
    }
}

fn linear_from_weight(
    weight: Tensor,
    isq: Option<IsqType>,
    device: &Device,
) -> Result<Arc<dyn QuantMethod>> {
    // quantization reads a host copy, so a quantized projection uploads only its packed weight
    let weight = match isq {
        Some(_) => weight,
        None => weight.to_device(device)?,
    };
    let layer: Arc<dyn QuantMethod> = Arc::new(UnquantLinear::new(
        QuantMethodConfig::Unquantized(inference_tensor::nn::Linear::new(weight, None)),
    )?);
    match isq {
        Some(ty) => layer.apply_isq(
            Some(ty),
            device.clone(),
            &std::sync::atomic::AtomicUsize::new(0),
            None,
            QuantizeOntoGuard::new(),
        ),
        None => Ok(layer),
    }
}

/// A ModelOpt NVFP4 projection `[rows, cols]` (`weight` U8, `weight_scale` E4M3 a 16-value group,
/// `weight_scale_2` F32), or None when the projection is stored unquantized.
fn modelopt_nvfp4(
    vb: &ShardedVarBuilder,
    rows: usize,
    cols: usize,
) -> Result<Option<ModeloptNvfp4Weight>> {
    if !vb.contains_tensor("weight_scale") {
        return Ok(None);
    }
    let weight =
        vb.get_with_hints_dtype((rows, cols / 2), "weight", Default::default(), DType::U8)?;
    let scales = vb.get_with_hints_dtype(
        (rows, cols / NVFP4_BLOCK_SIZE),
        "weight_scale",
        Default::default(),
        DType::F8E4M3,
    )?;
    let global_scale = vb
        .get_unchecked_dtype("weight_scale_2", DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let [global_scale] = global_scale[..] else {
        inference_tensor::bail!("NVFP4 weight_scale_2 must be one value per projection");
    };
    Ok(Some(ModeloptNvfp4Weight {
        weight,
        scales,
        global_scale,
    }))
}

/// Reads only the drafter's config when it identifies a DFlash checkpoint.
// a drafter directory's config.json; `None` for a single-file drafter (an EAGLE-3 GGUF), which is no DFlash one
fn drafter_config_text(config: &MtpConfig) -> Result<Option<String>> {
    let path = config.resolve_path()?;
    if path.is_file() {
        return gguf::open(&path)?
            .map(|archive| gguf::config(&archive).map(|cfg| cfg.to_string()))
            .transpose();
    }
    let raw = fs::read_to_string(path.join("config.json")).map_err(|e| {
        inference_tensor::Error::Msg(format!("failed to read MTP model config: {e}"))
    })?;
    let Ok(value) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return Ok(Some(raw));
    };
    // an Inkling 2 checkpoint's own drafter is described by its `mtp_config`
    let config = crate::inkling::drafter_config(&value).or_else(|| formats::drafter_config(&value));
    Ok(Some(config.map_or(raw, |config| config.to_string())))
}

pub fn peek_config(config: &MtpConfig) -> Result<Option<DFlashConfig>> {
    let Some(raw) = drafter_config_text(config)? else {
        return Ok(None);
    };
    let value: serde_json::Value =
        serde_json::from_str(&raw).map_err(inference_tensor::Error::msg)?;
    if !config_names_dflash(&value) {
        return Ok(None);
    }
    serde_json::from_value(value)
        .map(Some)
        .map_err(inference_tensor::Error::msg)
}

pub use inference_nn::kv_cache::{windowed_kv_capacities, windowed_kv_checkpoint_capacity};

// Whether fattn reads the windowed pool: its head dim on a Turing+ device, and non-causal windows no narrower than a
// draft block (fattn bounds a non-causal window on the left only; a wider block would see too far right)
#[cfg(all(feature = "cuda", target_family = "unix"))]
fn windowed_kv_fits_fattn(
    head_dim: usize,
    block_size: usize,
    layers: impl IntoIterator<Item = (bool, Option<usize>)>,
) -> bool {
    inference_nn::attention::fattn_supports(head_dim, false)
        && layers
            .into_iter()
            .all(|(is_causal, window)| window.is_some_and(|w| is_causal || w >= block_size))
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
pub fn windowed_kv_cache_size_in_bytes(
    config: &MtpConfig,
    live_sequence_capacity: usize,
    retained_prefixes: usize,
    page_size: usize,
) -> Result<usize> {
    let Some(raw) = drafter_config_text(config)? else {
        return Ok(0);
    };
    let value: serde_json::Value =
        serde_json::from_str(&raw).map_err(inference_tensor::Error::msg)?;
    if !config_names_dflash(&value) {
        return Ok(0);
    }
    let cfg: DFlashConfig = serde_json::from_str(&raw).map_err(inference_tensor::Error::msg)?;
    let layers = (0..cfg.num_hidden_layers)
        .map(|layer| cfg.layer_attention(layer))
        .collect::<Vec<_>>();
    // the pool holds every layer of a windowed drafter, a mixed one's sliding layers
    let pooled = if windowed_kv_fits_fattn(cfg.head_dim(), cfg.block_size(), layers.iter().copied())
    {
        vec![true; layers.len()]
    } else if cfg.mixed_kv() {
        cfg.pooled_layers()
    } else {
        return Ok(0);
    };
    let pooled_count = pooled.iter().filter(|&&p| p).count();
    let windows = layers
        .into_iter()
        .zip(&pooled)
        .filter(|(_, pooled)| **pooled)
        .map(|((_, window), _)| window)
        .collect::<Vec<_>>();
    let max_window = windows
        .into_iter()
        .flatten()
        .max()
        .expect("DFlash has at least one layer");
    let retained_tokens = max_window
        .checked_sub(1)
        .and_then(|value| value.checked_add(cfg.block_size()))
        .and_then(|value| value.checked_add(page_size - 1))
        .ok_or_else(|| inference_tensor::Error::msg("DFlash windowed KV capacity overflow"))?;
    let pages_per_sequence = retained_tokens.div_ceil(page_size);
    let checkpoint_capacity = windowed_kv_checkpoint_capacity(retained_prefixes)?;
    let slot_capacity = live_sequence_capacity
        .checked_add(checkpoint_capacity)
        .ok_or_else(|| inference_tensor::Error::msg("DFlash windowed KV slot capacity overflow"))?;
    let elements = pooled_count
        .checked_mul(slot_capacity)
        .and_then(|value| value.checked_mul(pages_per_sequence))
        .and_then(|value| value.checked_mul(cfg.num_key_value_heads))
        .and_then(|value| value.checked_mul(page_size))
        .and_then(|value| value.checked_mul(cfg.head_dim()))
        .and_then(|value| value.checked_mul(2))
        .ok_or_else(|| inference_tensor::Error::msg("DFlash windowed KV size overflow"))?;
    elements
        .checked_mul(DType::BF16.size_in_bytes())
        .ok_or_else(|| inference_tensor::Error::msg("DFlash windowed KV byte size overflow"))
}

/// The target's token embedding: its table, which keys the captured graphs, and the function a draft embeds with
/// (the table, then a norm on targets that have one).
#[derive(Clone, Copy)]
pub struct TargetEmbedding<'a> {
    pub table: &'a Arc<dyn QuantMethod>,
    pub embed: &'a dyn Fn(&Tensor) -> Result<Tensor>,
}

pub struct DFlashGraphProposalInputs<'a> {
    pub seq_ids: &'a [usize],
    pub anchors: &'a [u32],
    pub start_positions: &'a [usize],
    pub n_predict: usize,
    pub sampling: Option<DFlashSamplingInputs<'a>>,
    pub token_embedding: TargetEmbedding<'a>,
    pub lm_head: &'a Arc<dyn QuantMethod>,
}

impl DFlashDraftModel {
    /// The head that scores the drafts: the drafter's own over a reduced vocabulary, else the target's.
    pub fn scoring_head(&self, target: Arc<dyn QuantMethod>) -> Arc<dyn QuantMethod> {
        match &self.own_head {
            Some(own) => own.linear.clone(),
            None => target,
        }
    }

    pub fn evict_cuda_graphs_lru(&self, max_entries: usize) -> usize {
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        {
            self.clear_poison();
            let windowed = self
                .cuda_graphs
                .lock()
                .expect("dflash CUDA graph cache poisoned")
                .evict_lru_for_memory_pressure(max_entries);
            windowed + self.evict_paged_graphs(max_entries - windowed)
        }
        #[cfg(not(all(feature = "cuda", target_family = "unix")))]
        {
            let _ = max_entries;
            0
        }
    }

    /// Loads a DFlash/DFlash2 drafter from a local path or HF repo. Target metadata validates the
    /// checkpoint against the target model and supplies any shared RoPE scaling parameters.
    pub fn load(config: &MtpConfig, target: DFlashLoadTarget<'_>, silent: bool) -> Result<Self> {
        let DFlashLoadTarget {
            num_layers: target_num_layers,
            hidden_size: target_hidden_size,
            yarn_rope_config,
            device,
            dtype,
            logit_vocab,
        } = target;
        let path = config.resolve_path()?;
        let raw = drafter_config_text(config)?.ok_or_else(|| {
            inference_tensor::Error::msg("a DFlash draft model is a directory with its config")
        })?;
        let mut cfg: DFlashConfig =
            serde_json::from_str(&raw).map_err(inference_tensor::Error::msg)?;
        if logit_vocab.is_some() {
            cfg.logit_vocab_size = logit_vocab;
        }
        if !cfg.is_dflash() {
            inference_tensor::bail!(
                "`--mtp-model` for this target must be a DFlash draft model; got architectures {:?}",
                cfg.architectures
            );
        }
        let yarn = cfg.rope_yarn(yarn_rope_config)?;
        let markov_rank = cfg.markov_rank()?;
        let reduced_vocab = cfg.reduced_vocab()?;
        let adjacent_pairs = cfg.rotates_adjacent_pairs()?;
        if cfg.hidden_size != target_hidden_size {
            inference_tensor::bail!(
                "DFlash hidden size {} does not match target hidden size {target_hidden_size}",
                cfg.hidden_size
            );
        }
        let target_layer_ids = cfg.target_layer_ids()?;
        if let Some(max) = target_layer_ids.iter().max()
            && *max >= target_num_layers
        {
            inference_tensor::bail!(
                "DFlash taps target layer {max} but the target has {target_num_layers} layers"
            );
        }
        let head_dim = cfg.head_dim();
        let (inv_freq, rope_attention_factor) = match yarn {
            Some(yarn) => {
                tracing::info!(
                    factor = yarn.factor,
                    original_max_position_embeddings = yarn.original_max_position_embeddings,
                    max_position_embeddings = yarn.max_position_embeddings,
                    "Using YaRN scaling for DFlash rotary embeddings"
                );
                yarn_inv_freq_and_attention_factor(&yarn, device)?
            }
            None => {
                #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
                let inv_freq = (0..head_dim)
                    .step_by(2)
                    .map(|i| 1f32 / (cfg.rope_theta() as f32).powf(i as f32 / head_dim as f32))
                    .collect::<Vec<_>>();
                (Tensor::from_vec(inv_freq, (head_dim / 2,), device)?, 1.0)
            }
        };

        let gguf = gguf::open(&path)?;
        let mut weight_paths = if gguf.is_some() {
            Vec::new()
        } else {
            fs::read_dir(&path)
                .map_err(|e| {
                    inference_tensor::Error::Msg(format!("failed to list {}: {e}", path.display()))
                })?
                .filter_map(|entry| entry.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|ext| ext == "safetensors"))
                .filter(|p| cfg.reads_weight_file(p))
                .collect::<Vec<_>>()
        };
        weight_paths.sort();
        if weight_paths.is_empty() && gguf.is_none() {
            inference_tensor::bail!(
                "DFlash model directory {} has no safetensors",
                path.display()
            );
        }
        let safetensors = |device: &Device| {
            from_mmaped_safetensors(
                weight_paths.clone(),
                Some(dtype),
                device,
                Vec::new(),
                silent,
                None,
                |_| true,
                Arc::new(|_| DeviceForLoadTensor::Base),
            )
        };
        // the projections are read on the host and reach the device one at a time, already in their weight type,
        // so a quantized drafter never holds its whole BF16 checkpoint in VRAM
        let (vb, vb_host) = match &gguf {
            Some(archive) => (
                gguf::var_builder(archive, cfg.num_hidden_layers, dtype, device)?,
                gguf::var_builder(archive, cfg.num_hidden_layers, dtype, &Device::Cpu)?,
            ),
            None => {
                let (vb, vb_host) = (safetensors(device)?, safetensors(&Device::Cpu)?);
                let nested = vb_host.pp("language_model").pp("model").pp("dspark");
                if nested.contains_tensor("final_norm.weight")
                    || nested.contains_tensor("norm.weight")
                    || nested.contains_tensor("fc.weight")
                {
                    (vb.pp("language_model").pp("model").pp("dspark"), nested)
                } else {
                    (vb, vb_host)
                }
            }
        };
        let add_one_norm = cfg.rms_norm_unit_offset && gguf.is_none();
        let load_rms_norm = |dim: usize, norm_vb: ShardedVarBuilder| -> Result<RmsNorm> {
            if add_one_norm {
                let w =
                    (norm_vb.get(dim, "weight")?.to_dtype(DType::F32)? + 1.0)?.to_dtype(dtype)?;
                RmsNorm::from_w(w, cfg.rms_norm_eps)
            } else {
                RmsNorm::new(dim, cfg.rms_norm_eps, norm_vb)
            }
        };
        // a GGUF drafter's projections keep their blocks, stacked where the drafter fuses them
        let fused = |names: &[String]| {
            gguf.as_ref()
                .map(|archive| gguf::FusedLinear::open(archive, names, device))
                .transpose()
        };
        let stored = |name: String| {
            gguf.as_ref()
                .map(|archive| gguf::stacked_linear(archive, &[name], 1.0, device))
                .transpose()
        };
        let layer_tensors = |i: usize, names: &[&str]| {
            names
                .iter()
                .map(|name| gguf::layer_tensor(i, name))
                .collect::<Vec<_>>()
        };

        // The drafter conditions on quantized target hiddens already; its own precision is a
        // tunable acceptance/speed trade (bf16 reads ~4 GB per draft block, q4k ~1.1 GB).
        let isq = config.drafter_isq.or(config.draft_lm_head_isq);
        let mut linears = DrafterLinears::new(isq, &weight_paths, dtype, device);
        let cached = linears.cached();
        let hidden = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut context_kv_weights = Vec::with_capacity(cfg.num_hidden_layers * 2);
        for i in 0..cfg.num_hidden_layers {
            let mut vb_l = vb.pp("layers").pp(i);
            let mut host_l = vb_host.pp("layers").pp(i);
            if host_l
                .pp("decoder_layer")
                .contains_tensor("input_layernorm.weight")
            {
                vb_l = vb_l.pp("decoder_layer");
                host_l = host_l.pp("decoder_layer");
            }
            let vb_attn = vb_l.pp("self_attn");
            let host_attn = host_l.pp("self_attn");
            let host_mlp = host_l.pp("mlp");
            let (is_causal, sliding_window) = cfg.layer_attention(i);
            let q_size = cfg.num_attention_heads * head_dim;
            let kv_size = cfg.num_key_value_heads * head_dim;
            // a cached drafter reads none of these, its context projection included (Inkling 2's projects its own)
            let qkv_weights = (gguf.is_none() && (!cached || cfg.is_inkling()))
                .then(|| -> Result<[Tensor; 3]> {
                    let [mut q, mut k, v] = if host_attn.contains_tensor("q_k_v_proj.weight") {
                        let fused = host_attn
                            .pp("q_k_v_proj")
                            .get((q_size + 2 * kv_size, hidden), "weight")?;
                        [
                            fused.narrow(0, 0, q_size)?,
                            fused.narrow(0, q_size, kv_size)?,
                            fused.narrow(0, q_size + kv_size, kv_size)?,
                        ]
                    } else {
                        [
                            host_attn.pp("q_proj").get((q_size, hidden), "weight")?,
                            host_attn.pp("k_proj").get((kv_size, hidden), "weight")?,
                            host_attn.pp("v_proj").get((kv_size, hidden), "weight")?,
                        ]
                    };
                    if adjacent_pairs {
                        q = half_split_rows(&q, head_dim)?;
                        k = half_split_rows(&k, head_dim)?;
                    }
                    Ok([q, k, v])
                })
                .transpose()?;
            if let Some([_, k, v]) = &qkv_weights {
                context_kv_weights.extend([k.clone(), v.clone()]);
            }
            let qkv_proj = match fused(&layer_tensors(
                i,
                &["attn_q.weight", "attn_k.weight", "attn_v.weight"],
            ))? {
                Some(linear) => linear,
                None => linears
                    .linear(&format!("layers.{i}.qkv_proj"), || {
                        let weights = qkv_weights
                            .as_ref()
                            .expect("read unless a cache holds every projection");
                        Tensor::cat(weights, 0)
                    })?
                    .into(),
            };
            let o_proj = match stored(gguf::layer_tensor(i, "attn_output.weight"))? {
                Some(linear) => linear,
                None => linears.linear(&format!("layers.{i}.o_proj"), || {
                    let name = ["o_proj", "out_proj"]
                        .into_iter()
                        .find(|name| host_attn.contains_tensor(&format!("{name}.weight")))
                        .unwrap_or("o_proj");
                    host_attn.pp(name).get((hidden, q_size), "weight")
                })?,
            };
            let nvfp4 = (
                modelopt_nvfp4(&host_mlp.pp("gate_proj"), cfg.intermediate_size, hidden)?,
                modelopt_nvfp4(&host_mlp.pp("up_proj"), cfg.intermediate_size, hidden)?,
                modelopt_nvfp4(&host_mlp.pp("down_proj"), hidden, cfg.intermediate_size)?,
            );
            let (gate_up_proj, down_proj) = match nvfp4 {
                (Some(gate), Some(up), Some(mut down)) => {
                    let (gate_up, ratios) = gguf_nvfp4_linear(&[gate, up], device)?;
                    // the fused matrix scales both halves by the gate's tensor scale; the MLP is linear in its up
                    // half, so the up half's ratio to it moves into the down projection's scale
                    down.global_scale *= ratios[0];
                    (gate_up, gguf_nvfp4_linear(&[down], device)?.0)
                }
                (None, None, None) if gguf.is_some() => {
                    let archive = gguf.as_ref().expect("checked by the guard");
                    let gate_up = layer_tensors(i, &["ffn_gate.weight", "ffn_up.weight"]);
                    let ratio = gguf::scale_ratio(archive, &gate_up[1], &gate_up[0])?;
                    (
                        gguf::stacked_linear(archive, &gate_up, 1.0, device)?,
                        gguf::stacked_linear(
                            archive,
                            &layer_tensors(i, &["ffn_down.weight"]),
                            ratio,
                            device,
                        )?,
                    )
                }
                (None, None, None) => (
                    linears.linear(&format!("layers.{i}.gate_up_proj"), || {
                        let gate_weight = host_mlp
                            .pp("gate_proj")
                            .get((cfg.intermediate_size, hidden), "weight")?;
                        let up_weight = host_mlp
                            .pp("up_proj")
                            .get((cfg.intermediate_size, hidden), "weight")?;
                        Tensor::cat(&[&gate_weight, &up_weight], 0)
                    })?,
                    linears.linear(&format!("layers.{i}.down_proj"), || {
                        host_mlp
                            .pp("down_proj")
                            .get((hidden, cfg.intermediate_size), "weight")
                    })?,
                ),
                _ => inference_tensor::bail!(
                    "DFlash layer {i} quantizes only some of its MLP projections with NVFP4"
                ),
            };
            let sinks = vb_attn
                .contains_tensor("attention_sink_bias")
                .then(|| {
                    vb_attn
                        .get(cfg.num_attention_heads, "attention_sink_bias")?
                        .to_dtype(DType::F32)
                })
                .transpose()?;
            let qk_norms = vb_attn
                .contains_tensor("q_norm.weight")
                .then(|| -> Result<_> {
                    if adjacent_pairs {
                        inference_tensor::bail!(
                            "a DFlash drafter with an interleaved RoPE and Q/K norms is unsupported"
                        );
                    }
                    Ok((
                        load_rms_norm(head_dim, vb_attn.pp("q_norm"))?,
                        load_rms_norm(head_dim, vb_attn.pp("k_norm"))?,
                    ))
                })
                .transpose()?;
            // a few rows, so it stays at the drafter's dtype
            let head_gate = vb_attn
                .contains_tensor("g_proj.weight")
                .then(|| {
                    let weight = vb_attn
                        .pp("g_proj")
                        .get((cfg.num_attention_heads, hidden), "weight")?;
                    linear_from_weight(weight, None, device)
                })
                .transpose()?;
            layers.push(DFlashLayer {
                sinks,
                qk_norms,
                head_gate,
                qkv_proj,
                o_proj,
                input_layernorm: load_rms_norm(hidden, vb_l.pp("input_layernorm"))?,
                post_attention_layernorm: load_rms_norm(
                    hidden,
                    vb_l.pp("post_attention_layernorm"),
                )?,
                gate_up_proj,
                down_proj,
                attention_conv: cfg
                    .has_convs()
                    .then(|| DynamicConv::load(vb_l.pp("attention_conv"), &cfg))
                    .transpose()?,
                mlp_conv: cfg
                    .has_convs()
                    .then(|| DynamicConv::load(vb_l.pp("mlp_conv"), &cfg))
                    .transpose()?,
                is_causal,
                sliding_window,
                has_rope: cfg.layer_has_rope(i),
            });
        }
        let context = if cfg.is_inkling() {
            ContextProjection::DFlare(crate::inkling::DFlareContext::load(
                &vb,
                crate::inkling::DFlareShape {
                    layers: cfg.num_hidden_layers,
                    taps: target_layer_ids.len(),
                    hidden,
                    kv_size: cfg.num_key_value_heads * head_dim,
                    head_dim,
                    eps,
                },
                &mut |name: &str, weight: Tensor| linears.linear(name, || Ok(weight)),
            )?)
        } else {
            let context_kv = (0..cfg.num_hidden_layers)
                .flat_map(|i| layer_tensors(i, &["attn_k.weight", "attn_v.weight"]))
                .collect::<Vec<_>>();
            let kv_proj = match fused(&context_kv)? {
                Some(linear) => linear,
                None => linears
                    .linear("context_kv_proj", || {
                        Tensor::cat(&context_kv_weights.iter().collect::<Vec<_>>(), 0)
                    })?
                    .into(),
            };
            let fc_cols = target_layer_ids.len() * hidden;
            let fc = match modelopt_nvfp4(&vb_host.pp("fc"), hidden, fc_cols)? {
                Some(weight) => gguf_nvfp4_linear(&[weight], device)?.0,
                None => match stored("fc.weight".to_string())? {
                    Some(linear) => linear,
                    None => linears
                        .linear("fc", || vb_host.pp("fc").get((hidden, fc_cols), "weight"))?,
                },
            };
            let taps = target_layer_ids.len();
            let tap_norms = if vb.contains_tensor(gguf::TAP_NORM_ROWS) {
                let rows = vb.get((taps, hidden), gguf::TAP_NORM_ROWS)?;
                (0..taps)
                    .map(|i| RmsNorm::from_w(rows.i(i)?, eps))
                    .collect::<Result<Vec<_>>>()?
            } else {
                (0..taps)
                    .map(|i| vb.pp("fc_norm").pp(i))
                    .filter(|vb| vb.contains_tensor("weight"))
                    .map(|vb| load_rms_norm(hidden, vb))
                    .collect::<Result<Vec<_>>>()?
            };
            if !tap_norms.is_empty() && tap_norms.len() != target_layer_ids.len() {
                inference_tensor::bail!("the drafter norms only some of its taps");
            }
            ContextProjection::Fused {
                tap_norms,
                fc,
                hidden_norm: load_rms_norm(hidden, vb.pp("hidden_norm"))?,
                kv_proj,
            }
        };
        #[cfg(feature = "cuda")]
        let context_k_norm_weights = (0..layers.len())
            .map(|i| match &context {
                ContextProjection::DFlare(dflare) => Some(dflare.k_norms[i].weight().clone()),
                ContextProjection::Fused { .. } => {
                    layers[i].qk_norms.as_ref().map(|(_, k)| k.weight().clone())
                }
            })
            .collect::<Option<Vec<_>>>()
            .filter(|_| device.is_cuda())
            .map(|weights| Tensor::stack(&weights, 0))
            .transpose()?;
        let dspine_spec = cfg
            .is_dspine()
            .then(|| -> Result<DSpineSpec> {
                if cfg
                    .draft_vocab_size
                    .is_some_and(|draft| draft != cfg.vocab_size)
                {
                    inference_tensor::bail!(
                        "DSpine drafts over a reduced vocabulary, which is unsupported"
                    );
                }
                let json: serde_json::Value =
                    serde_json::from_str(&raw).map_err(inference_tensor::Error::msg)?;
                let keys: DSpineKeys =
                    serde_json::from_value(json.get("dflash_config").cloned().unwrap_or_default())
                        .map_err(inference_tensor::Error::msg)?;
                DSpineSpec::from_config(
                    &keys,
                    cfg.code_bridge_second_pass.as_ref(),
                    cfg.num_hidden_layers,
                )
            })
            .transpose()?;
        // the codebook is only gathered by row, so it takes the drafter's weight type like a token embedding
        let dspine_codebook = dspine_spec
            .as_ref()
            .map(|spec| {
                linears.linear(crate::dspine::CODEBOOK, || {
                    vb_host.get(
                        (cfg.vocab_size, spec.bridge.code_size),
                        crate::dspine::CODEBOOK,
                    )
                })
            })
            .transpose()?;
        let own_head = reduced_vocab
            .map(|draft_vocab| -> Result<OwnHead> {
                let linear = match stored("output.weight".to_string())? {
                    Some(linear) => linear,
                    None => linears.linear("lm_head", || {
                        vb_host.pp("lm_head").get((draft_vocab, hidden), "weight")
                    })?,
                };
                let ids = inference_nn::speculative::draft_target_ids(
                    &vb_host,
                    gguf.as_deref(),
                    draft_vocab,
                    cfg.vocab_size,
                )?;
                Ok(OwnHead {
                    linear,
                    target_ids: Tensor::from_vec(ids, draft_vocab, device)?,
                })
            })
            .transpose()?;
        linears.finish();
        let gguf_mask = vb_host
            .contains_tensor(gguf::MASK_EMBEDDINGS)
            .then(|| -> Result<Tensor> {
                let rows = vb_host
                    .get((cfg.block_size() - 1, hidden), gguf::MASK_EMBEDDINGS)?
                    .to_dtype(DType::F32)?;
                let first = rows.narrow(0, 0, 1)?;
                if rows
                    .broadcast_sub(&first)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?
                    > 0.0
                {
                    inference_tensor::bail!(
                        "a DSpark drafter whose mask rows differ by position is unsupported"
                    );
                }
                first.reshape(hidden)?.to_dtype(dtype)?.to_device(device)
            })
            .transpose()?;
        let inkling_mask = crate::inkling::mask_embedding(&vb_host, hidden, dtype, device)?;
        let mask_embedding = vb_host
            .pp("embed_tokens")
            .contains_tensor("weight")
            .then(|| -> Result<Tensor> {
                let mask =
                    usize::try_from(cfg.mask_token_id()?).map_err(inference_tensor::Error::wrap)?;
                vb_host
                    .pp("embed_tokens")
                    .get_with_hints(
                        (1, hidden),
                        "weight",
                        inference_quant::Shard::Offset {
                            dim: 0,
                            offset: mask,
                            len: 1,
                        },
                    )?
                    .reshape(hidden)?
                    .to_dtype(dtype)?
                    .to_device(device)
            })
            .transpose()?
            .or(inkling_mask)
            .or(gguf_mask);
        let selector = if cfg.is_ubtree() {
            Some(CandidateSelector::load_ubtree(
                vb.pp(crate::ubtree::SELECTOR_PREFIX),
                &cfg,
                device,
            )?)
        } else {
            cfg.is_v2()
                .then(|| CandidateSelector::load(vb.pp("candidate_selector"), &cfg))
                .transpose()?
        };
        let markov = markov_rank
            .map(|rank| -> Result<Markov> {
                if cfg.is_inkling() {
                    let softcap = cfg.final_logit_softcapping.ok_or_else(|| {
                        inference_tensor::Error::msg(
                            "Inkling 2's drafter needs the target's softcap",
                        )
                    })?;
                    return Ok(Markov::Inkling(crate::inkling::RnnMarkovHead::load(
                        vb.pp("markov_head"),
                        vb_host.pp("markov_head"),
                        crate::inkling::RnnShape {
                            dtype,
                            padded_vocab: cfg.vocab_size,
                            vocab: cfg.logit_vocab_size.unwrap_or(cfg.vocab_size),
                            rank,
                            hidden,
                            softcap,
                        },
                    )?));
                }
                let vb = vb.pp("markov_head");
                let draft_vocab = reduced_vocab.unwrap_or(cfg.vocab_size);
                let w2 = match modelopt_nvfp4(&vb.pp("markov_w2"), draft_vocab, rank)? {
                    Some(weight) => gguf_nvfp4_linear(&[weight], device)?.0,
                    None => match stored("markov_w2.weight".to_string())? {
                        Some(linear) => linear,
                        None => linear_from_weight(
                            vb.pp("markov_w2").get((draft_vocab, rank), "weight")?,
                            None,
                            device,
                        )?,
                    },
                };
                let joint = (cfg.markov_head_type.as_deref() == Some(DSPARK_RNN_HEAD_TYPE))
                    .then(|| {
                        let vb = vb.pp("joint_proj");
                        crate::markov::JointProjection::new(
                            &vb.get((3 * rank, 2 * rank + hidden), "weight")?,
                            &vb.get(3 * rank, "bias")?,
                        )
                    })
                    .transpose()?;
                Ok(Markov::Chained(MarkovHead {
                    w1: vb.pp("markov_w1").get((cfg.vocab_size, rank), "weight")?,
                    w2,
                    joint,
                }))
            })
            .transpose()?;
        let dspine = dspine_spec
            .zip(dspine_codebook)
            .map(|(spec, codebook)| {
                DSpineHead::load(&vb, spec, codebook, hidden, cfg.num_hidden_layers, device)
            })
            .transpose()?;
        let lilicorr = cfg
            .is_lilicorr()
            .then(|| {
                if vb_host.pp("lm_head").contains_tensor("weight") {
                    inference_tensor::bail!(
                        "a LiLiCorr drafter with its own lm_head is unsupported"
                    );
                }
                let spec =
                    LiLiCorrSpec::from_config(&cfg.dflash_config, cfg.block_size(), hidden, eps)?;
                let host = vb_host.pp(crate::lilicorr::PREFIX);
                let stored = |name: &str, rows: usize, cols: usize| {
                    if let Some(archive) = &gguf {
                        let name = gguf::lilicorr_tensor(name, cfg.num_hidden_layers, spec.layers);
                        return gguf::stacked_linear(archive, &[name], 1.0, device);
                    }
                    let nvfp4 = match name.strip_suffix(".weight") {
                        Some(module) => modelopt_nvfp4(&host.pp(module), rows, cols)?,
                        None => None,
                    };
                    match nvfp4 {
                        Some(weight) => Ok(gguf_nvfp4_linear(&[weight], device)?.0),
                        None => linear_from_weight(host.get((rows, cols), name)?, None, device),
                    }
                };
                LiLiCorrHead::load(&vb.pp(crate::lilicorr::PREFIX), spec.clone(), &stored)
            })
            .transpose()?;
        let selector_capability = match selector.as_ref() {
            None if lilicorr.is_some() => Ok(()),
            // DSpine samples with tensor ops; the sparse proposals it returns are CUDA-only
            None if dspine.is_some() => {
                if cfg!(feature = "cuda") && device.is_cuda() {
                    Ok(())
                } else {
                    Err("probabilistic DSpine drafting needs a CUDA device".to_string())
                }
            }
            None => Err("a DFlash2 checkpoint with a candidate selector is required".to_string()),
            Some(selector) => selector.configured_sampling_capability(device, dtype),
        };
        let draft_sampling_method =
            resolve_dflash_sampling_policy(config.draft_sampling_method, selector_capability)?;

        let rope_table = {
            #[allow(clippy::cast_precision_loss)]
            let pos: Vec<f32> = (0..ROPE_CACHE_LEN).map(|p| p as f32).collect();
            let pos = Tensor::from_vec(pos, (ROPE_CACHE_LEN, 1), device)?;
            let freqs = pos.broadcast_matmul(&inv_freq.reshape((1, ()))?)?;
            finalize_dflash_rope((freqs.cos()?, freqs.sin()?), dtype, rope_attention_factor)?
        };

        Ok(Self {
            #[cfg(all(feature = "cuda", target_family = "unix"))]
            cuda_graphs: Mutex::new(DFlashCudaGraphState::default()),
            #[cfg(all(feature = "cuda", target_family = "unix"))]
            paged_graphs: Mutex::new(paged_graph::PagedGraphState::default()),
            layers,
            context,
            #[cfg(feature = "cuda")]
            context_k_norm_weights,
            norm: load_rms_norm(
                hidden,
                if !vb_host.pp("norm").contains_tensor("weight")
                    && vb_host.pp("final_norm").contains_tensor("weight")
                {
                    vb.pp("final_norm")
                } else {
                    vb.pp("norm")
                },
            )?,
            selector,
            draft_sampling_method,
            inv_freq,
            rope_attention_factor,
            target_layer_ids,
            hyper_tap: cfg.hyper_tap()?,
            mask_token_id: cfg.mask_token_id()?,
            block_size: cfg.block_size(),
            draft_row_offset: cfg.draft_row_offset(),
            markov,
            own_head,
            activation: cfg.hidden_act.unwrap_or(Activation::Silu),
            lilicorr,
            head_contexts: Mutex::new(HashMap::new()),
            windows_from_block_start: cfg.is_inkling() || cfg.window_before_block == Some(true),
            dspine,
            #[cfg(all(feature = "cuda", target_family = "unix"))]
            full_attention: cfg.auxiliary_paged_layers().is_some(),
            #[cfg(not(all(feature = "cuda", target_family = "unix")))]
            full_attention: false,
            paged_first_layer: None,
            paged_next_pos: Mutex::new(HashMap::new()),
            #[cfg(all(feature = "cuda", target_family = "unix"))]
            pool_layers: (0..cfg.num_hidden_layers).map(Some).collect(),
            #[cfg(all(feature = "cuda", target_family = "unix"))]
            paged_layers: (0..cfg.num_hidden_layers).map(Some).collect(),
            #[cfg(all(feature = "cuda", target_family = "unix"))]
            mixed_kv: cfg.mixed_kv(),
            mask_embedding,
            input_embedding_scale: cfg.dflash_config.input_embedding_scale.unwrap_or(1.0),
            output_multiplier: cfg.dflash_config.output_multiplier.unwrap_or(1.0),
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim,
            intermediate_size: cfg.intermediate_size,
            dtype,
            device: device.clone(),
            ctx_cache: Mutex::new(HashMap::new()),
            #[cfg(all(feature = "cuda", target_family = "unix"))]
            windowed_pool: None,
            dormant_seqs: Mutex::new(HashSet::new()),
            rope_table,
            mask_cache: Mutex::new(HashMap::new()),
            adaptive: Mutex::new(None),
        })
    }

    /// Keeps a full-attention drafter's context in the target's paged cache from `first_layer` on, where the
    /// speculative config declared its layers before load; false when the windowed pool or the eager path holds it.
    pub fn enable_paged_kv(&mut self, first_layer: usize) -> bool {
        if !self.full_attention || !self.device.is_cuda() {
            return false;
        }
        self.paged_first_layer = Some(first_layer);
        true
    }

    pub fn uses_paged_kv(&self) -> bool {
        self.paged_first_layer.is_some()
    }

    /// Whether the windowed pool holds every layer (not a mixed drafter's sliding layers only).
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    fn windowed_only(&self) -> bool {
        self.windowed_pool.is_some() && !self.uses_paged_kv()
    }

    /// A mixed drafter's layout: its full-attention layers in the target's paged cache from `first_layer` on, its
    /// sliding layers in a windowed pool; false where the config isn't mixed or the pool can't hold them.
    pub fn enable_mixed_kv(
        &mut self,
        first_layer: usize,
        live_sequence_capacity: usize,
        retained_prefixes: usize,
    ) -> Result<bool> {
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        {
            if !self.mixed_kv
                || !self.full_attention
                || self.dtype != DType::BF16
                || !self.device.is_cuda()
            {
                return Ok(false);
            }
            let pooled = self.layers.iter().map(|layer| {
                windowed_kv_fits_fattn(
                    self.head_dim,
                    self.block_size,
                    [(layer.is_causal, layer.sliding_window)],
                )
            });
            let (mut pool_layers, mut paged_layers, mut windows) =
                (Vec::new(), Vec::new(), Vec::new());
            for (layer, pooled) in self.layers.iter().zip(pooled) {
                if pooled {
                    pool_layers.push(Some(windows.len()));
                    paged_layers.push(None);
                    windows.push(layer.sliding_window);
                } else {
                    pool_layers.push(None);
                    paged_layers.push(Some(paged_layers.iter().flatten().count()));
                }
            }
            let checkpoint_capacity = windowed_kv_checkpoint_capacity(retained_prefixes)?;
            let config = WindowedKvPoolConfig::new_with_capacities(
                live_sequence_capacity,
                checkpoint_capacity,
                windows,
                self.block_size,
                inference_nn::paged_attention::DEFAULT_PAGED_ATTENTION_BLOCK_SIZE,
                self.num_kv_heads,
                self.head_dim,
            )?;
            self.windowed_pool = Some(Mutex::new(WindowedKvPool::new(
                config,
                &self.device,
                "dflash",
            )?));
            self.pool_layers = pool_layers;
            self.paged_layers = paged_layers;
            self.paged_first_layer = Some(first_layer);
            Ok(true)
        }
        #[cfg(not(all(feature = "cuda", target_family = "unix")))]
        {
            let _ = (first_layer, live_sequence_capacity, retained_prefixes);
            Ok(false)
        }
    }

    pub fn enable_windowed_kv(
        &mut self,
        live_sequence_capacity: usize,
        retained_prefixes: usize,
    ) -> Result<bool> {
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        {
            if self.dtype != DType::BF16 || !self.device.is_cuda() {
                return Ok(false);
            }
            let layer_windows = self
                .layers
                .iter()
                .map(|layer| layer.sliding_window)
                .collect::<Vec<_>>();
            let fits = windowed_kv_fits_fattn(
                self.head_dim,
                self.block_size,
                self.layers
                    .iter()
                    .map(|layer| (layer.is_causal, layer.sliding_window)),
            );
            if !fits {
                return Ok(false);
            }
            let checkpoint_capacity = windowed_kv_checkpoint_capacity(retained_prefixes)?;
            let config = WindowedKvPoolConfig::new_with_capacities(
                live_sequence_capacity,
                checkpoint_capacity,
                layer_windows,
                self.block_size,
                inference_nn::paged_attention::DEFAULT_PAGED_ATTENTION_BLOCK_SIZE,
                self.num_kv_heads,
                self.head_dim,
            )?;
            let pages = config.pages_per_sequence();
            self.windowed_pool = Some(Mutex::new(WindowedKvPool::new(
                config,
                &self.device,
                "dflash",
            )?));
            tracing::info!(
                live_sequence_capacity,
                retained_prefixes,
                checkpoint_capacity,
                pages_per_sequence = pages,
                "Using bounded paged KV (fattn) for DFlash"
            );
            Ok(true)
        }
        #[cfg(not(all(feature = "cuda", target_family = "unix")))]
        {
            let _ = (live_sequence_capacity, retained_prefixes);
            Ok(false)
        }
    }

    #[cfg(all(feature = "cuda", target_family = "unix"))]
    pub fn precapture_cuda_graphs(
        &self,
        max_n: usize,
        token_embedding: TargetEmbedding<'_>,
        lm_head: &Arc<dyn QuantMethod>,
    ) -> Result<()> {
        if !inference_nn::cuda::graph_capture::cuda_decode_graphs_enabled()
            || max_n == 0
            || !self.windowed_only()
        {
            return Ok(());
        }
        let Some(pool) = &self.windowed_pool else {
            return Ok(());
        };
        let use_selector = self.has_selector();
        if let Some(selector) = &self.selector
            && selector
                .configured_cuda_capability(self.device.is_cuda(), self.dtype)
                .is_err()
        {
            return Ok(());
        }
        let selector_modes = match (use_selector, self.draft_sampling_method) {
            (false, _) => vec![DFlashSelectorMode::Disabled],
            (true, MtpDraftSamplingMethod::Auto) => {
                unreachable!("DFlash draft sampling is resolved during loading")
            }
            (true, MtpDraftSamplingMethod::Greedy) => vec![DFlashSelectorMode::Greedy],
            (true, MtpDraftSamplingMethod::Probabilistic) => {
                vec![DFlashSelectorMode::Sampling, DFlashSelectorMode::Greedy]
            }
        };
        let sequence_capacity = pool
            .lock()
            .expect("dflash windowed pool poisoned")
            .config()
            .sequence_capacity();
        let shapes = dflash_graph_precapture_shapes(
            &self.graph_plans(max_n),
            inference_nn::cuda::graph_capture::cuda_graph_precapture_batches(
                CudaGraphComponent::DFlash,
                self.query_rows(max_n),
            ),
            sequence_capacity,
            self.draft_row_offset,
        );
        let Some(max_batch) = shapes.iter().map(|(batch, _)| *batch).max() else {
            return Ok(());
        };
        let temporary = DFlashGraphTemporarySequences::acquire(pool, max_batch)?;
        let started = std::time::Instant::now();
        let mut captured = 0usize;
        let mut state = self
            .cuda_graphs
            .lock()
            .expect("dflash CUDA graph cache poisoned");
        state.capacity = state
            .capacity
            .max(shapes.len().saturating_mul(selector_modes.len()));
        for selector_mode in selector_modes {
            for &(batch_bucket, block) in &shapes {
                let key = DFlashCudaGraphKey {
                    batch_bucket,
                    block,
                    selector_mode,
                };
                if state.entries.iter().any(|entry| {
                    entry.key == key && entry.matches_dependencies(token_embedding.table, lm_head)
                }) || state.failed.contains(&key)
                {
                    continue;
                }
                if let Some(position) = state.entries.iter().position(|entry| entry.key == key) {
                    release_dflash_cuda_graph(state.entries.remove(position));
                    record_cuda_graph_resident_entries(
                        CudaGraphComponent::DFlash,
                        state.entries.len(),
                    );
                }
                let attention_batch = temporary.attention_batch(batch_bucket, block)?;
                let head_contexts = self
                    .lilicorr
                    .as_ref()
                    .map(|_| {
                        Tensor::zeros(
                            (batch_bucket, self.norm.weight().dim(0)?),
                            self.dtype,
                            &self.device,
                        )
                    })
                    .transpose()?;
                let anchors = vec![0u32; batch_bucket];
                let start_positions = vec![0usize; batch_bucket];
                let sampling_values = (selector_mode == DFlashSelectorMode::Sampling).then(|| {
                    (
                        vec![1.0f32; batch_bucket],
                        vec![0.5f32; batch_bucket * (block - 1)],
                    )
                });
                let sampling = sampling_values
                    .as_ref()
                    .map(|(inverse_temperatures, uniforms)| DFlashSamplingInputs {
                        inverse_temperatures,
                        uniforms,
                    });
                let pass = DFlashGraphPass {
                    attention_batch: &attention_batch,
                    head_contexts: head_contexts.as_ref(),
                    token_embedding,
                    lm_head,
                };
                let rows = dflash_graph_host_rows(DFlashGraphHostInput {
                    anchors: &anchors,
                    start_positions: &start_positions,
                    mask_token_id: self.mask_token_id,
                    block,
                    batch_bucket,
                    sampling,
                })?;
                DFlashCudaGraphState::eager(self, key, &rows, pass, batch_bucket)?;
                state.warmed.insert(key);
                let entry = DFlashCudaGraphState::capture(self, key, rows, pass)?;
                state.store(entry);
                captured += 1;
            }
        }
        if captured > 0 {
            tracing::info!(
                "Captured {captured} DFlash CUDA graphs through batch bucket {max_batch} in {:.2?}",
                started.elapsed()
            );
        }
        Ok(())
    }

    pub fn proposals_cuda_graph(
        &self,
        inputs: &DFlashGraphProposalInputs<'_>,
    ) -> Result<Option<DFlashProposalBatch>> {
        let DFlashGraphProposalInputs {
            seq_ids,
            anchors,
            start_positions,
            n_predict,
            sampling,
            token_embedding,
            lm_head,
        } = *inputs;
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        {
            if !inference_nn::cuda::graph_capture::cuda_decode_graphs_enabled()
                || !self.windowed_only()
                || seq_ids.is_empty()
                || seq_ids.len() != anchors.len()
                || seq_ids.len() != start_positions.len()
                || n_predict == 0
            {
                return Ok(None);
            }
            let block = self.query_rows(n_predict);
            if block > self.block_size || !dflash_graph_positions_fit(start_positions, block) {
                return Ok(None);
            }
            let Some(batch_bucket) = inference_nn::cuda::graph_capture::cuda_graph_batch_bucket(
                CudaGraphComponent::DFlash,
                block,
                seq_ids.len(),
            ) else {
                return Ok(None);
            };
            let use_selector = self.has_selector();
            if let Some(selector) = &self.selector
                && selector
                    .configured_cuda_capability(self.device.is_cuda(), self.dtype)
                    .is_err()
            {
                return Ok(None);
            }
            let selector_mode = match (use_selector, sampling.is_some()) {
                (false, _) => DFlashSelectorMode::Disabled,
                (true, false) => DFlashSelectorMode::Greedy,
                (true, true) => DFlashSelectorMode::Sampling,
            };
            let key = DFlashCudaGraphKey {
                batch_bucket,
                block,
                selector_mode,
            };
            let sampling = sampling.filter(|_| selector_mode == DFlashSelectorMode::Sampling);
            let attention_batch = {
                let pool = self
                    .windowed_pool
                    .as_ref()
                    .expect("windowed pool checked above")
                    .lock()
                    .expect("dflash windowed pool poisoned");
                for (seq_id, start_position) in seq_ids.iter().zip(start_positions) {
                    let state = pool.sequence(*seq_id).ok_or_else(|| {
                        inference_tensor::Error::msg(format!(
                            "DFlash draft requested for sequence {seq_id} without paged context"
                        ))
                    })?;
                    if state.next_committed_pos != *start_position {
                        inference_tensor::bail!(
                            "DFlash draft at position {start_position} but paged context ends at {}",
                            state.next_committed_pos
                        );
                    }
                }
                let queries = seq_ids
                    .iter()
                    .map(|seq_id| WindowedKvQuery {
                        seq_id: *seq_id,
                        query_len: block,
                    })
                    .collect::<Vec<_>>();
                pool.scratch_graph_batch(&queries, batch_bucket)?
            };
            let head_contexts = self.stacked_head_contexts(seq_ids, batch_bucket)?;
            return self
                .cuda_graphs
                .lock()
                .expect("dflash CUDA graph cache poisoned")
                .run(DFlashCudaGraphRun {
                    model: self,
                    key,
                    anchors,
                    start_positions,
                    sampling,
                    pass: DFlashGraphPass {
                        attention_batch: &attention_batch,
                        head_contexts: head_contexts.as_ref(),
                        token_embedding,
                        lm_head,
                    },
                    real_batch: seq_ids.len(),
                });
        }
        #[cfg(not(all(feature = "cuda", target_family = "unix")))]
        {
            let _ = (
                seq_ids,
                anchors,
                start_positions,
                n_predict,
                sampling,
                token_embedding,
                lm_head,
            );
            Ok(None)
        }
    }

    pub fn enable_adaptive(&self, max_n: usize, max_live_sequences: usize) -> bool {
        if !dflash_adaptive_supported(max_n, max_live_sequences) {
            return false;
        }
        *self.adaptive.lock().expect("dflash adaptive poisoned") = Some(AdaptiveState { max_n });
        true
    }

    pub fn plan_n(&self, max_n: usize, batch: usize) -> usize {
        let adaptive = {
            let guard = self.adaptive.lock().expect("dflash adaptive poisoned");
            if let Some(adaptive) = guard.as_ref() {
                debug_assert_eq!(adaptive.max_n, max_n);
            }
            guard.is_some()
        };
        select_dflash_depth(adaptive, max_n, batch, self.live_sequence_count())
    }

    pub fn graph_plans(
        &self,
        max_n: usize,
    ) -> Vec<inference_nn::speculative::SpeculativeGraphPlan> {
        let guard = self.adaptive.lock().expect("dflash adaptive poisoned");
        if let Some(adaptive) = guard.as_ref() {
            debug_assert_eq!(adaptive.max_n, max_n);
        }
        dflash_graph_plans(guard.is_some(), max_n)
    }

    fn live_sequence_count(&self) -> usize {
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        if let Some(pool) = &self.windowed_pool {
            return pool
                .lock()
                .expect("dflash windowed pool poisoned")
                .live_sequence_count();
        }
        self.ctx_cache.lock().expect("dflash cache poisoned").len()
    }

    /// The most drafts one block yields.
    pub fn max_drafts(&self) -> usize {
        self.block_size - self.draft_row_offset
    }

    /// Noise rows (`[anchor, mask, ...]`) that draft `drafts` tokens.
    pub fn query_rows(&self, drafts: usize) -> usize {
        drafts + self.draft_row_offset
    }

    pub fn prefix_replay(&self) -> SpeculativePrefixReplay {
        // paged layers save and restore with the target's blocks
        if self.uses_paged_kv() {
            return SpeculativePrefixReplay::NotRequired;
        }
        dflash_prefix_replay(self.layers.iter().map(|layer| layer.sliding_window))
    }

    pub fn supports_paged_auxiliary_prefix_state(&self) -> bool {
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        {
            self.windowed_pool.as_ref().is_some_and(|pool| {
                pool.lock()
                    .expect("dflash windowed pool poisoned")
                    .config()
                    .checkpoint_capacity()
                    > 0
            })
        }
        #[cfg(not(all(feature = "cuda", target_family = "unix")))]
        {
            false
        }
    }

    pub fn capture_paged_auxiliary_prefix_state(
        &self,
        sequence_id: usize,
        cached_tokens: usize,
    ) -> Result<Option<Arc<dyn PagedAuxiliaryPrefixState>>> {
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        {
            let Some(pool) = &self.windowed_pool else {
                return Ok(None);
            };
            let mut pool = pool.lock().expect("dflash windowed pool poisoned");
            let state = pool.sequence(sequence_id).ok_or_else(|| {
                inference_tensor::Error::msg(format!(
                    "DFlash sequence {sequence_id} has no context to checkpoint"
                ))
            })?;
            if state.next_committed_pos != cached_tokens {
                inference_tensor::bail!(
                    "DFlash sequence {sequence_id} is at position {}, expected checkpoint boundary {cached_tokens}",
                    state.next_committed_pos
                );
            }
            if !pool.sequence_query_ready(sequence_id) {
                inference_tensor::bail!(
                    "DFlash sequence {sequence_id} is not ready at checkpoint boundary {cached_tokens}"
                );
            }
            // a full pool is the caller's to make room in (or to cache this prefix without the checkpoint)
            if pool.free_checkpoint_capacity() == 0 {
                return Ok(None);
            }
            let checkpoint = pool.snapshot_sequence(sequence_id)?;
            metrics::counter!("inference_speculative_prefix_cache_captures_total").increment(1);
            Ok(Some(Arc::new(DFlashPagedPrefixState { checkpoint })))
        }
        #[cfg(not(all(feature = "cuda", target_family = "unix")))]
        {
            let _ = (sequence_id, cached_tokens);
            Ok(None)
        }
    }

    pub fn restore_paged_auxiliary_prefix_state(
        &self,
        sequence_id: usize,
        cached_tokens: usize,
        state: &dyn PagedAuxiliaryPrefixState,
    ) -> Result<()> {
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        {
            let state = state
                .as_any()
                .downcast_ref::<DFlashPagedPrefixState>()
                .ok_or_else(|| {
                    inference_tensor::Error::msg("invalid DFlash prefix checkpoint type")
                })?;
            if state.checkpoint.next_committed_pos() != cached_tokens {
                inference_tensor::bail!(
                    "DFlash prefix checkpoint is at position {}, expected {cached_tokens}",
                    state.checkpoint.next_committed_pos()
                );
            }
            let pool = self.windowed_pool.as_ref().ok_or_else(|| {
                inference_tensor::Error::msg(
                    "DFlash windowed KV is unavailable during prefix restore",
                )
            })?;
            let started = std::time::Instant::now();
            pool.lock()
                .expect("dflash windowed pool poisoned")
                .restore_sequence(sequence_id, &state.checkpoint)?;
            self.activate_seqs(&[sequence_id]);
            metrics::counter!("inference_speculative_prefix_cache_restore_copies_total")
                .increment(1);
            metrics::histogram!("inference_speculative_prefix_cache_restore_seconds")
                .record(started.elapsed().as_secs_f64());
            Ok(())
        }
        #[cfg(not(all(feature = "cuda", target_family = "unix")))]
        {
            let _ = (sequence_id, cached_tokens, state);
            inference_tensor::bail!("DFlash auxiliary prefix restore requires CUDA")
        }
    }

    /// A prefix checkpoint's pages and positions copied to the host.
    pub fn export_paged_auxiliary_prefix_state(
        &self,
        state: &dyn PagedAuxiliaryPrefixState,
    ) -> Result<Option<inference_nn::kv_cache::PagedAuxiliaryPrefixData>> {
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        {
            let (Some(state), Some(pool)) = (
                state.as_any().downcast_ref::<DFlashPagedPrefixState>(),
                self.windowed_pool.as_ref(),
            ) else {
                return Ok(None);
            };
            pool.lock()
                .expect("dflash windowed pool poisoned")
                .export_checkpoint(&state.checkpoint)
                .map(Some)
        }
        #[cfg(not(all(feature = "cuda", target_family = "unix")))]
        {
            let _ = state;
            Ok(None)
        }
    }

    /// A prefix checkpoint of this drafter's windowed pool rebuilt from exported pages.
    pub fn import_paged_auxiliary_prefix_state(
        &self,
        data: &inference_nn::kv_cache::PagedAuxiliaryPrefixData,
    ) -> Result<Option<Arc<dyn PagedAuxiliaryPrefixState>>> {
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        {
            let Some(pool) = self.windowed_pool.as_ref() else {
                return Ok(None);
            };
            let mut pool = pool.lock().expect("dflash windowed pool poisoned");
            if pool.free_checkpoint_capacity() == 0 {
                return Ok(None);
            }
            let checkpoint = pool.import_checkpoint(data)?;
            Ok(Some(Arc::new(DFlashPagedPrefixState { checkpoint })))
        }
        #[cfg(not(all(feature = "cuda", target_family = "unix")))]
        {
            let _ = data;
            Ok(None)
        }
    }

    pub fn paged_auxiliary_prefix_signature(&self) -> Option<String> {
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        {
            self.windowed_pool.as_ref().map(|pool| {
                pool.lock()
                    .expect("dflash windowed pool poisoned")
                    .checkpoint_signature()
            })
        }
        #[cfg(not(all(feature = "cuda", target_family = "unix")))]
        {
            None
        }
    }

    pub fn kind(&self) -> &'static str {
        if self.markov.is_some() {
            "DSpark"
        } else if self.selector.is_some() {
            "DFlash2"
        } else if self.dspine.is_some() {
            DSPINE
        } else if self.lilicorr.is_some() {
            LILICORR_ARCHITECTURE
        } else {
            "DFlash"
        }
    }

    // the candidates per draft row a selecting drafter samples over
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    fn candidate_top_k(&self) -> Option<usize> {
        self.selector
            .as_ref()
            .map(|selector| selector.top_k)
            .or_else(|| self.dspine.as_ref().map(DSpineHead::head_topk))
            .or_else(|| self.lilicorr.as_ref().map(LiLiCorrHead::top_k))
    }

    /// Builds what the selector derives from the target's token embedding (UBTree's codebooks), once.
    pub fn materialize_selector(&self, embed: &dyn Fn(&Tensor) -> Result<Tensor>) -> Result<()> {
        match &self.selector {
            Some(selector) => selector.materialize(&self.device, embed),
            None => Ok(()),
        }
    }

    /// Whether drafts come from a path over per-row candidates (DFlash 2's selector, DSpine's refinement, LiLiCorr's
    /// lattice), which can also sample with their distributions.
    pub fn has_selector(&self) -> bool {
        self.selector.is_some() || self.dspine.is_some() || self.lilicorr.is_some()
    }

    pub fn draft_sampling_method(&self) -> MtpDraftSamplingMethod {
        self.draft_sampling_method
    }

    pub fn mask_token_id(&self) -> u32 {
        self.mask_token_id
    }

    /// A noise block `[batch, rows, hidden]` (the anchor, then mask tokens) with the drafter's own mask embedding
    /// in place of the target's, unscaled.
    pub fn with_own_mask_rows(&self, noise: Tensor) -> Result<Tensor> {
        let Some(mask) = &self.mask_embedding else {
            return Ok(noise);
        };
        let (batch, rows, hidden) = noise.dims3()?;
        if rows < 2 {
            return Ok(noise);
        }
        let masks = mask
            .to_dtype(noise.dtype())?
            .reshape((1, 1, hidden))?
            .broadcast_as((batch, rows - 1, hidden))?;
        Tensor::cat(&[&noise.narrow(1, 0, 1)?, &masks], 1)
    }

    pub fn input_embedding_scale(&self) -> f64 {
        self.input_embedding_scale
    }

    /// Absolute position of the next context token a sequence expects, or None if unseen.
    pub fn ctx_next_pos(&self, seq_id: usize) -> Option<usize> {
        if self.uses_paged_kv() {
            return self
                .paged_next_pos
                .lock()
                .expect("dflash paged positions poisoned")
                .get(&seq_id)
                .copied();
        }
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        if let Some(pool) = &self.windowed_pool {
            return pool
                .lock()
                .expect("dflash windowed pool poisoned")
                .sequence(seq_id)
                .map(|state| state.next_committed_pos);
        }
        self.ctx_cache
            .lock()
            .expect("dflash cache poisoned")
            .get(&seq_id)
            .map(|c| c.next_pos)
    }

    pub fn contexts_ready_for_draft(&self, seq_ids: &[usize]) -> bool {
        // behind a cached prefix the sliding layers draft from what followed it: the target checks every draft
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        if let Some(pool) = &self.windowed_pool {
            let pool = pool.lock().expect("dflash windowed pool poisoned");
            if !seq_ids
                .iter()
                .all(|seq_id| pool.sequence_has_context(*seq_id))
            {
                return false;
            }
            if self.windowed_only() {
                return true;
            }
        }
        if self.uses_paged_kv() {
            let positions = self
                .paged_next_pos
                .lock()
                .expect("dflash paged positions poisoned");
            return seq_ids.iter().all(|seq_id| positions.contains_key(seq_id));
        }
        let cache = self.ctx_cache.lock().expect("dflash cache poisoned");
        seq_ids.iter().all(|seq_id| cache.contains_key(seq_id))
    }

    // a forward that panicked holding one of these left it poisoned, and ended the engine whose sequences it held
    fn clear_poison(&self) {
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        {
            self.cuda_graphs.clear_poison();
            self.paged_graphs.clear_poison();
            if let Some(pool) = &self.windowed_pool {
                pool.clear_poison();
            }
        }
        self.ctx_cache.clear_poison();
        self.paged_next_pos.clear_poison();
        self.head_contexts.clear_poison();
        self.mask_cache.clear_poison();
        self.dormant_seqs.clear_poison();
    }

    fn release_seq_storage(&self, seq_ids: &[usize]) {
        self.clear_poison();
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        if let Some(pool) = &self.windowed_pool {
            let mut pool = pool.lock().expect("dflash windowed pool poisoned");
            for seq_id in seq_ids {
                pool.release(*seq_id);
            }
        }
        let mut ctx_cache = self.ctx_cache.lock().expect("dflash cache poisoned");
        let mut paged = self
            .paged_next_pos
            .lock()
            .expect("dflash paged positions poisoned");
        let mut contexts = self
            .head_contexts
            .lock()
            .expect("dflash head contexts poisoned");
        for seq_id in seq_ids {
            ctx_cache.remove(seq_id);
            paged.remove(seq_id);
            contexts.remove(seq_id);
        }
    }

    pub fn mark_seqs_dormant(&self, seq_ids: &[usize]) {
        self.release_seq_storage(seq_ids);
        let mut dormant = self
            .dormant_seqs
            .lock()
            .expect("dflash dormant set poisoned");
        update_dormant_sequences(&mut dormant, seq_ids, DFlashSequenceEviction::Dormant);
    }

    pub fn release_seqs(&self, seq_ids: &[usize]) {
        self.release_seq_storage(seq_ids);
        let mut dormant = self
            .dormant_seqs
            .lock()
            .expect("dflash dormant set poisoned");
        update_dormant_sequences(&mut dormant, seq_ids, DFlashSequenceEviction::Released);
    }

    pub fn activate_seqs(&self, seq_ids: &[usize]) {
        self.dormant_seqs
            .lock()
            .expect("dflash dormant set poisoned")
            .retain(|id| !seq_ids.contains(id));
    }

    pub fn has_dormant_seq(&self, seq_ids: &[usize]) -> bool {
        let dormant = self
            .dormant_seqs
            .lock()
            .expect("dflash dormant set poisoned");
        seq_ids.iter().any(|id| dormant.contains(id))
    }

    pub fn clear(&self) {
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        if let Some(pool) = &self.windowed_pool {
            pool.lock().expect("dflash windowed pool poisoned").clear();
        }
        self.ctx_cache
            .lock()
            .expect("dflash cache poisoned")
            .clear();
        self.paged_next_pos
            .lock()
            .expect("dflash paged positions poisoned")
            .clear();
        self.head_contexts
            .lock()
            .expect("dflash head contexts poisoned")
            .clear();
        self.dormant_seqs
            .lock()
            .expect("dflash dormant set poisoned")
            .clear();
    }

    /// cos/sin for the contiguous positions `start..start + len`, from the precomputed table.
    fn cos_sin(&self, start: usize, len: usize) -> Result<(Tensor, Tensor)> {
        if start + len <= ROPE_CACHE_LEN {
            return Ok((
                self.rope_table.0.narrow(0, start, len)?,
                self.rope_table.1.narrow(0, start, len)?,
            ));
        }
        #[allow(clippy::cast_precision_loss)]
        let pos: Vec<f32> = (start..start + len).map(|p| p as f32).collect();
        let pos = Tensor::from_vec(pos, (len, 1), &self.device)?;
        let freqs = pos.broadcast_matmul(&self.inv_freq.reshape((1, ()))?)?;
        finalize_dflash_rope(
            (freqs.cos()?, freqs.sin()?),
            self.dtype,
            self.rope_attention_factor,
        )
    }

    fn rope(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        inference_quant::rotary::apply_rotary_q_preselected(x, cos, sin, true)?.contiguous()
    }

    /// Projects tap features and appends context keys/values for every entry at once: the fc and
    /// per-layer k/v projections read their weights once over all sequences' rows packed together.
    pub fn append_ctx_batch(
        &self,
        taps: &[Tensor],
        flat_row_indices: Vec<u32>,
        entries: &[CtxAppend],
        paged: Option<DFlashPagedCache<'_>>,
    ) -> Result<()> {
        let total = entries.iter().map(|entry| entry.rows).sum::<usize>();
        if total == 0 {
            return Ok(());
        }
        let prepared = self.prepare_ctx_batch(taps, flat_row_indices, entries)?;
        let row_indices = (0..total)
            .map(|row| u32::try_from(row).map_err(inference_tensor::Error::wrap))
            .collect::<Result<Vec<_>>>()?;
        self.commit_prepared_ctx_batch(&prepared, row_indices, entries, paged)
    }

    #[allow(clippy::cast_possible_truncation)]
    pub fn prepare_ctx_batch(
        &self,
        taps: &[Tensor],
        flat_row_indices: Vec<u32>,
        entries: &[CtxAppend],
    ) -> Result<DFlashPreparedContext> {
        let rows = entries.iter().map(|entry| entry.rows).collect::<Vec<_>>();
        let total: usize = rows.iter().sum();
        if total == 0 {
            inference_tensor::bail!("DFlash context preparation requires at least one row");
        }
        if taps.len() != self.target_layer_ids.len() {
            inference_tensor::bail!("DFlash context append tap count changed");
        }
        if flat_row_indices.len() != total {
            inference_tensor::bail!("DFlash context append row count changed");
        }
        let packed = gather_ctx_taps(taps, flat_row_indices, &self.device)?;
        let (raw_k, v_all, head_context) = match &self.context {
            ContextProjection::Fused {
                tap_norms,
                fc,
                hidden_norm,
                kv_proj,
            } => {
                let mut packed = packed.to_dtype(self.dtype)?;
                if !tap_norms.is_empty() {
                    let width = packed.dim(D::Minus1)? / tap_norms.len();
                    let normed = tap_norms
                        .iter()
                        .enumerate()
                        .map(|(i, norm)| {
                            norm.forward(&packed.narrow(D::Minus1, i * width, width)?.contiguous()?)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    packed = Tensor::cat(&normed, D::Minus1)?;
                }
                let ctx_hidden = hidden_norm.forward(&fc.forward(&packed)?)?;
                let all_kv = kv_proj
                    .forward(&ctx_hidden)?
                    .squeeze(0)?
                    .reshape((
                        total,
                        self.layers.len(),
                        2,
                        self.num_kv_heads,
                        self.head_dim,
                    ))?
                    .permute((2, 1, 3, 0, 4))?
                    .contiguous()?;
                let head_context = self
                    .lilicorr
                    .is_some()
                    .then(|| ctx_hidden.squeeze(0))
                    .transpose()?;
                (all_kv.i(0)?, all_kv.i(1)?, head_context)
            }
            ContextProjection::DFlare(dflare) => {
                let packed = packed.squeeze(0)?;
                let (k, v) =
                    dflare.project(&packed, self.num_kv_heads, self.head_dim, self.dtype)?;
                let head_context = matches!(self.markov, Some(Markov::Inkling(_)))
                    .then(|| dflare.head_context(&packed))
                    .transpose()?;
                (k, v, head_context)
            }
        };
        #[cfg(feature = "cuda")]
        let fused_k = if entries.iter().all(|entry| {
            entry
                .start_pos
                .checked_add(entry.rows)
                .is_some_and(|end| end <= ROPE_CACHE_LEN)
        }) {
            if let (Some(norm_weights), Some(norm)) =
                (&self.context_k_norm_weights, self.context_k_norm(0))
            {
                let mut positions = Vec::with_capacity(total);
                for entry in entries {
                    for position in entry.start_pos..entry.start_pos + entry.rows {
                        positions
                            .push(u32::try_from(position).map_err(inference_tensor::Error::wrap)?);
                    }
                }
                let positions = Tensor::from_vec(positions, (total,), &self.device)?;
                inference_nn::cuda::dflash_context::context_keys(
                    &raw_k,
                    norm_weights,
                    &self.rope_table.0,
                    &self.rope_table.1,
                    &positions,
                    norm.eps() as f32,
                )?
            } else {
                None
            }
        } else {
            None
        };
        #[cfg(not(feature = "cuda"))]
        let fused_k: Option<Tensor> = None;
        let k_all = if let Some(k) = fused_k {
            k
        } else {
            let mut coss = Vec::with_capacity(entries.len());
            let mut sins = Vec::with_capacity(entries.len());
            for (entry, rows) in entries.iter().zip(&rows) {
                if *rows == 0 {
                    continue;
                }
                let (cos, sin) = self.cos_sin(entry.start_pos, *rows)?;
                coss.push(cos);
                sins.push(sin);
            }
            let (cos, sin) = (Tensor::cat(&coss, 0)?, Tensor::cat(&sins, 0)?);
            let mut ks = Vec::with_capacity(self.layers.len());
            for i in 0..self.layers.len() {
                let raw = raw_k.narrow(0, i, 1)?;
                let k = match self.context_k_norm(i) {
                    Some(norm) => norm.forward(&raw)?,
                    None => raw,
                };
                let k = if self.layers[i].has_rope {
                    self.rope(&k, &cos, &sin)?
                } else {
                    k.contiguous()?
                };
                ks.push(k.squeeze(0)?);
            }
            Tensor::stack(&ks, 0)?
        };

        Ok(DFlashPreparedContext {
            k: k_all,
            v: v_all,
            rows: total,
            head_context,
        })
    }

    // layer `i`'s norm of its context keys: its own (Inkling 2's) or its block keys'
    fn context_k_norm(&self, i: usize) -> Option<&RmsNorm> {
        match &self.context {
            ContextProjection::DFlare(dflare) => Some(&dflare.k_norms[i]),
            ContextProjection::Fused { .. } => self.layers[i].qk_norms.as_ref().map(|(_, k)| k),
        }
    }

    pub fn commit_prepared_ctx_batch(
        &self,
        prepared: &DFlashPreparedContext,
        row_indices: Vec<u32>,
        entries: &[CtxAppend],
        paged: Option<DFlashPagedCache<'_>>,
    ) -> Result<()> {
        let rows = entries.iter().map(|entry| entry.rows).collect::<Vec<_>>();
        let total = rows.iter().sum::<usize>();
        if total == 0 {
            return Ok(());
        }
        if row_indices.len() != total
            || row_indices
                .iter()
                .any(|row| usize::try_from(*row).map_or(true, |row| row >= prepared.rows))
        {
            inference_tensor::bail!("DFlash prepared context row selection is invalid");
        }
        if let Some(rows_context) = &prepared.head_context {
            let mut contexts = self
                .head_contexts
                .lock()
                .expect("dflash head contexts poisoned");
            let mut end = 0;
            for (entry, rows) in entries.iter().zip(&rows) {
                end += rows;
                if *rows > 0 {
                    let last = usize::try_from(row_indices[end - 1])
                        .map_err(inference_tensor::Error::wrap)?;
                    contexts.insert(entry.seq_id, rows_context.i(last)?);
                }
            }
        }
        let (k_all, v_all) = select_ctx_kv_rows(&prepared.k, &prepared.v, &row_indices)?;
        self.append_projected_ctx_batch(entries, &rows, &k_all, &v_all, paged)
    }

    fn append_projected_ctx_batch(
        &self,
        entries: &[CtxAppend],
        rows: &[usize],
        k_all: &Tensor,
        v_all: &Tensor,
        paged: Option<DFlashPagedCache<'_>>,
    ) -> Result<()> {
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        if self.uses_paged_kv() {
            // a finished sequence's last rows reach only a mixed drafter's pool, for its final prefix snapshot
            if paged.is_none() && self.windowed_pool.is_some() {
                return self.append_ctx_windowed(entries, rows, k_all, v_all);
            }
            let paged = paged.ok_or_else(|| {
                inference_tensor::Error::msg(
                    "a paged DFlash drafter needs the target's paged cache",
                )
            })?;
            return self.append_ctx_paged(entries, rows, k_all, v_all, paged);
        }
        #[cfg(not(all(feature = "cuda", target_family = "unix")))]
        let _ = paged;
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        if self.windowed_pool.is_some() {
            return self.append_ctx_windowed(entries, rows, k_all, v_all);
        }

        // Sliding layers never look further back than their window; trim by the widest window plus
        // a block so every layer keeps what it can see (full-attention layers keep everything).
        let keep = self
            .layers
            .iter()
            .map(|l| match l.sliding_window {
                Some(w) => w + self.block_size,
                None => usize::MAX,
            })
            .max()
            .unwrap_or(usize::MAX);

        let mut cache = self.ctx_cache.lock().expect("dflash cache poisoned");
        let mut offset = 0;
        for (e, r) in entries.iter().zip(rows.iter()) {
            if *r == 0 {
                continue;
            }
            let k = k_all.narrow(2, offset, *r)?;
            let v = v_all.narrow(2, offset, *r)?;
            offset += r;
            let entry = match cache.get_mut(&e.seq_id) {
                Some(entry) => {
                    if entry.next_pos != e.start_pos {
                        inference_tensor::bail!(
                            "DFlash context append at position {} but cache expects {}",
                            e.start_pos,
                            entry.next_pos
                        );
                    }
                    entry.k = Tensor::cat(&[&entry.k, &k], 2)?;
                    entry.v = Tensor::cat(&[&entry.v, &v], 2)?;
                    entry.next_pos = e.start_pos + r;
                    entry
                }
                None => {
                    cache.insert(
                        e.seq_id,
                        SeqCtxCache {
                            k: k.contiguous()?,
                            v: v.contiguous()?,
                            start_pos: e.start_pos,
                            next_pos: e.start_pos + r,
                        },
                    );
                    cache.get_mut(&e.seq_id).expect("just inserted")
                }
            };
            if keep != usize::MAX {
                let len = entry.next_pos - entry.start_pos;
                if len > keep {
                    let drop = len - keep;
                    entry.k = entry.k.narrow(2, drop, keep)?.contiguous()?;
                    entry.v = entry.v.narrow(2, drop, keep)?.contiguous()?;
                    entry.start_pos += drop;
                }
            }
        }
        Ok(())
    }

    /// The paged layers' K and V for `layer` of this drafter.
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    fn paged_layer(&self, paged: DFlashPagedCache<'_>, layer: usize) -> Result<(Tensor, Tensor)> {
        let first = self
            .paged_first_layer
            .expect("paged layers checked by the caller");
        let layer = self.paged_layers[layer].ok_or_else(|| {
            inference_tensor::Error::msg(format!(
                "DFlash layer {layer} keeps its context in the windowed pool"
            ))
        })?;
        let (k, v) = paged.kv_cache.get(first + layer).ok_or_else(|| {
            inference_tensor::Error::msg(format!(
                "the paged cache has no DFlash layer {}, so it was sized without the drafter",
                first + layer
            ))
        })?;
        Ok((k.clone(), v.clone()))
    }

    #[cfg(all(feature = "cuda", target_family = "unix"))]
    fn append_ctx_paged(
        &self,
        entries: &[CtxAppend],
        rows: &[usize],
        k_all: &Tensor,
        v_all: &Tensor,
        paged: DFlashPagedCache<'_>,
    ) -> Result<()> {
        let mut slots = Vec::with_capacity(rows.iter().sum());
        {
            let manager = inference_nn::get_mut_arcmutex!(paged.metadata.kv_cache_manager);
            for (entry, rows) in entries.iter().zip(rows) {
                let mapping = manager
                    .get_slot_mapping(entry.seq_id, entry.start_pos, *rows)
                    .ok_or_else(|| {
                        inference_tensor::Error::msg(format!(
                            "DFlash context for sequence {} at {}..{} has no paged slots",
                            entry.seq_id,
                            entry.start_pos,
                            entry.start_pos + rows
                        ))
                    })?;
                slots.extend(mapping);
            }
        }
        let slot_mapping = Tensor::from_vec(slots, (k_all.dim(2)?,), &self.device)?;
        for layer in (0..self.layers.len()).filter(|&layer| self.paged_layers[layer].is_some()) {
            let (key_cache, value_cache) = self.paged_layer(paged, layer)?;
            // [kv_heads, tokens, head_dim] -> [tokens, kv_heads, head_dim], row-major even for one token
            let k = k_all.i(layer)?.transpose(0, 1)?.force_contiguous()?;
            let v = v_all.i(layer)?.transpose(0, 1)?.force_contiguous()?;
            write_paged_rows(&k, &v, &key_cache, &value_cache, &slot_mapping)?;
        }
        let mut positions = self
            .paged_next_pos
            .lock()
            .expect("dflash paged positions poisoned");
        for (entry, rows) in entries.iter().zip(rows) {
            positions.insert(entry.seq_id, entry.start_pos + rows);
        }
        drop(positions);
        // a mixed drafter's sliding layers keep their windows in the pool
        if self.windowed_pool.is_some() {
            return self.append_ctx_windowed(entries, rows, k_all, v_all);
        }
        Ok(())
    }

    /// One draft over the paged context: the noise rows' K/V go into the slots reserved for the verify positions,
    /// which the committed context later overwrites, and every row attends the whole block.
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    fn draft_hidden_paged(
        &self,
        seq_ids: &[usize],
        noise_embedding: &Tensor,
        anchors: Option<&Tensor>,
        start_positions: &[usize],
        paged: DFlashPagedCache<'_>,
    ) -> Result<DraftHidden> {
        let (batch, block, _) = noise_embedding.dims3()?;
        let PagedDraftSlots {
            tables: block_tables,
            width,
            slots,
            kv_lens,
        } = self.paged_draft_slots(seq_ids, start_positions, block, 0, paged)?;
        let block_tables = Tensor::from_vec(block_tables, (batch, width), &self.device)?;
        let slot_mapping = Tensor::from_vec(slots, (batch * block,), &self.device)?;
        let seq_lens = Tensor::from_vec(kv_lens, (batch,), &self.device)?;
        let block_u32 = u32::try_from(block).map_err(inference_tensor::Error::wrap)?;
        let cumulative_query_lens = Tensor::from_vec(
            (0..=batch)
                .map(|row| u32::try_from(row).map(|row| row * block_u32))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(inference_tensor::Error::wrap)?,
            (batch + 1,),
            &self.device,
        )?;
        let (q_cos, q_sin) = {
            let mut coss = Vec::with_capacity(batch);
            let mut sins = Vec::with_capacity(batch);
            for start in start_positions {
                let (c, s) = self.cos_sin(*start, block)?;
                coss.push(c);
                sins.push(s);
            }
            (Tensor::stack(&coss, 0)?, Tensor::stack(&sins, 0)?)
        };
        let pool_batch = match &self.windowed_pool {
            Some(pool) => {
                let queries = seq_ids
                    .iter()
                    .map(|seq_id| WindowedKvQuery {
                        seq_id: *seq_id,
                        query_len: block,
                    })
                    .collect::<Vec<_>>();
                let batch = pool
                    .lock()
                    .expect("dflash windowed pool poisoned")
                    .scratch_batch(&queries)?;
                let tensors = batch.to_tensors(&self.device)?;
                let seq_lens = (tensors.cumulative_kv_lens.narrow(0, 1, seq_ids.len())?
                    - tensors.cumulative_kv_lens.narrow(0, 0, seq_ids.len())?)?;
                Some((batch.max_query_len(), tensors, seq_lens))
            }
            None => None,
        };
        self.draft_hidden_paged_tensors(
            noise_embedding,
            anchors,
            (&q_cos, &q_sin),
            &PagedDraftMeta {
                block_tables: &block_tables,
                slot_mapping: &slot_mapping,
                seq_lens: &seq_lens,
                cumulative_query_lens: &cumulative_query_lens,
                pool: pool_batch
                    .as_ref()
                    .map(|(max_query_len, tensors, seq_lens)| PoolDraftMeta {
                        block_tables: &tensors.block_tables,
                        slot_mapping: &tensors.slot_mapping,
                        seq_lens,
                        cumulative_query_lens: &tensors.cumulative_query_lens,
                        max_query_len: *max_query_len,
                    }),
            },
            paged,
        )
    }

    #[cfg(all(feature = "cuda", target_family = "unix"))]
    /// Slots for each sequence's draft rows at `start..start + block` in the paged cache, and the attention's block
    /// tables (at least `min_width` wide) and lengths.
    fn paged_draft_slots(
        &self,
        seq_ids: &[usize],
        start_positions: &[usize],
        block: usize,
        min_width: usize,
        paged: DFlashPagedCache<'_>,
    ) -> Result<PagedDraftSlots> {
        let mut manager = inference_nn::get_mut_arcmutex!(paged.metadata.kv_cache_manager);
        let page = manager.block_size();
        let width = start_positions
            .iter()
            .map(|start| (start + block).div_ceil(page))
            .max()
            .unwrap_or(1)
            .max(min_width);
        let batch = seq_ids.len();
        let mut tables = Vec::with_capacity(batch * width);
        let mut slots = Vec::with_capacity(batch * block);
        let mut kv_lens = Vec::with_capacity(batch);
        for (seq_id, start) in seq_ids.iter().zip(start_positions) {
            if manager
                .allocate_slots(*seq_id, start + block, &[])
                .is_none()
            {
                inference_tensor::bail!("no paged blocks left for DFlash draft rows");
            }
            let mapping = manager
                .get_slot_mapping(*seq_id, *start, block)
                .ok_or_else(|| inference_tensor::Error::msg("DFlash draft rows have no slots"))?;
            slots.extend(mapping);
            let table = manager
                .get_block_table(*seq_id, width)
                .ok_or_else(|| inference_tensor::Error::msg("DFlash draft has no block table"))?;
            tables.extend(table.into_iter().map(|block| block.max(0).unsigned_abs()));
            kv_lens.push(u32::try_from(start + block).map_err(inference_tensor::Error::wrap)?);
        }
        Ok(PagedDraftSlots {
            tables,
            width,
            slots,
            kv_lens,
        })
    }

    #[cfg(all(feature = "cuda", target_family = "unix"))]
    /// The paged draft from its attention inputs on the device, which a CUDA graph keeps in its own buffers.
    fn draft_hidden_paged_tensors(
        &self,
        noise_embedding: &Tensor,
        anchors: Option<&Tensor>,
        (q_cos, q_sin): (&Tensor, &Tensor),
        meta: &PagedDraftMeta<'_>,
        paged: DFlashPagedCache<'_>,
    ) -> Result<DraftHidden> {
        let (batch, block, _) = noise_embedding.dims3()?;
        let PagedDraftMeta {
            block_tables,
            slot_mapping,
            seq_lens,
            cumulative_query_lens,
            pool: pool_meta,
        } = *meta;
        let pool = self
            .windowed_pool
            .as_ref()
            .map(|pool| pool.lock().expect("dflash windowed pool poisoned"));
        #[allow(clippy::cast_precision_loss)]
        let scale = 1f32 / (self.head_dim as f32).sqrt();
        let hs = self.run_draft_layers(
            noise_embedding,
            anchors,
            q_cos,
            q_sin,
            DraftAttentionLayout::TokensFirst,
            |layer_idx, layer, q, k_noise, v_noise| {
                // a mixed drafter's sliding layer attends over its window in the pool
                if let (Some(pool_idx), Some(pool), Some(pm)) =
                    (self.pool_layers[layer_idx], &pool, pool_meta)
                    && self.paged_layers[layer_idx].is_none()
                {
                    let (key_cache, value_cache) = pool.layer_cache(pool_idx)?;
                    inference_paged_attn::reshape_and_cache_flashinfer(
                        k_noise,
                        v_noise,
                        &key_cache,
                        &value_cache,
                        pm.slot_mapping,
                        inference_paged_attn::DEFAULT_FP8_KV_CACHE_SCALES,
                    )?;
                    let window = layer
                        .sliding_window
                        .expect("pooled layers have finite windows");
                    let q = q.reshape((batch * block, self.num_heads, self.head_dim))?;
                    let opts = inference_fattn::FattnOptions {
                        scale,
                        causal: layer.is_causal,
                        window_left: Some(window - 1),
                        sinks: layer.sinks.clone(),
                        ..Default::default()
                    };
                    let kv = inference_fattn::PagedKv {
                        k_cache: &key_cache,
                        v_cache: &value_cache,
                        block_table: pm.block_tables,
                        seq_lens: pm.seq_lens,
                        full_lens: None,
                        keep_lens: None,
                    };
                    let q_seqs = inference_fattn::Packed {
                        cu_seqlens: pm.cumulative_query_lens,
                        max_len: pm.max_query_len,
                    };
                    let out = inference_fattn::flash_attn_paged_varlen(&q, &q_seqs, &kv, &opts)?;
                    return out.reshape((batch, block, self.num_heads * self.head_dim));
                }
                let (key_cache, value_cache) = self.paged_layer(paged, layer_idx)?;
                write_paged_rows(k_noise, v_noise, &key_cache, &value_cache, slot_mapping)?;
                let q = q.reshape((batch * block, self.num_heads, self.head_dim))?;
                let mut opts = inference_fattn::FattnOptions {
                    scale,
                    causal: layer.is_causal,
                    window_left: layer.sliding_window.map(|window| window - 1),
                    sinks: layer.sinks.clone(),
                    ..Default::default()
                };
                // a q8 cache holds K and V Hadamard-rotated: Q goes in rotated as K was, the output comes out
                // rotated as V was
                let quant = (key_cache.dtype() == DType::U8)
                    .then(|| {
                        inference_paged_attn::quant_cache_bits(
                            &key_cache,
                            &value_cache,
                            self.head_dim,
                        )
                    })
                    .flatten();
                let q = match quant {
                    Some((k, v)) => {
                        opts.kv_bits = Some(inference_fattn::KvBits { k, v });
                        inference_paged_attn::hadamard(
                            &q,
                            inference_paged_attn::kv_quant::k_rotation(self.head_dim),
                        )?
                    }
                    None => q,
                };
                let kv = inference_fattn::PagedKv {
                    k_cache: &key_cache,
                    v_cache: &value_cache,
                    block_table: block_tables,
                    seq_lens,
                    full_lens: None,
                    keep_lens: None,
                };
                let q_seqs = inference_fattn::Packed {
                    cu_seqlens: cumulative_query_lens,
                    max_len: block,
                };
                let mut out = inference_fattn::flash_attn_paged_varlen(&q, &q_seqs, &kv, &opts)?;
                if quant.is_some() {
                    out = inference_paged_attn::hadamard(
                        &out,
                        inference_paged_attn::kv_quant::v_rotation(self.head_dim),
                    )?;
                }
                out.reshape((batch, block, self.num_heads * self.head_dim))
            },
        )?;
        self.draft_rows(hs, block)
    }

    #[cfg(all(feature = "cuda", target_family = "unix"))]
    fn append_ctx_windowed(
        &self,
        entries: &[CtxAppend],
        rows: &[usize],
        k_all: &Tensor,
        v_all: &Tensor,
    ) -> Result<()> {
        let mut pool = self
            .windowed_pool
            .as_ref()
            .expect("windowed pool checked by caller")
            .lock()
            .expect("dflash windowed pool poisoned");
        let mut writes = Vec::with_capacity(entries.len());
        for (entry, row_count) in entries.iter().zip(rows) {
            pool.acquire_at(entry.seq_id, entry.start_pos)?;
            writes.push(pool.plan_context_write(entry.seq_id, *row_count)?);
        }

        let retained_total = writes
            .iter()
            .map(|write| write.retained_input_range().len())
            .sum();
        if retained_total == 0 {
            for write in &writes {
                pool.commit_context(write)?;
            }
            return Ok(());
        }
        let mut retained_indices = Vec::with_capacity(retained_total);
        let mut slot_mapping = Vec::with_capacity(retained_total);
        let mut offset = 0;
        for (write, row_count) in writes.iter().zip(rows) {
            for row in write.retained_input_range() {
                retained_indices
                    .push(u32::try_from(offset + row).map_err(inference_tensor::Error::wrap)?);
            }
            slot_mapping.extend_from_slice(write.slot_mapping());
            offset += *row_count;
        }
        let slot_mapping = Tensor::from_vec(slot_mapping, (retained_total,), &self.device)?;
        let (k_retained, v_retained) = select_ctx_kv_rows(k_all, v_all, &retained_indices)?;
        let k_packed = k_retained.permute((0, 2, 1, 3))?.contiguous()?;
        let v_packed = v_retained.permute((0, 2, 1, 3))?.contiguous()?;
        for (layer_idx, pool_idx) in self
            .pool_layers
            .iter()
            .enumerate()
            .filter_map(|(l, p)| p.map(|p| (l, p)))
        {
            let (key_cache, value_cache) = pool.layer_cache(pool_idx)?;
            inference_paged_attn::reshape_and_cache_flashinfer(
                &k_packed.narrow(0, layer_idx, 1)?,
                &v_packed.narrow(0, layer_idx, 1)?,
                &key_cache,
                &value_cache,
                &slot_mapping,
                inference_paged_attn::DEFAULT_FP8_KV_CACHE_SCALES,
            )?;
        }
        for write in &writes {
            pool.commit_context(write)?;
        }
        Ok(())
    }

    /// One block draft for every sequence at once: noise `[anchor, mask * n_drafts]` rows at each
    /// sequence's `start_positions[i]..`, attending to that sequence's accumulated context left-
    /// padded to the batch maximum (pad columns are masked out). Every weight is read once for the
    /// whole batch. Returns the normed hidden states `[batch, n_drafts, hidden]`.
    pub fn draft_hidden_batch(
        &self,
        seq_ids: &[usize],
        noise_embedding: &Tensor,
        anchors: &[u32],
        start_positions: &[usize],
        paged: Option<DFlashPagedCache<'_>>,
    ) -> Result<DraftHidden> {
        let mut drafted =
            self.draft_hidden_rows(seq_ids, noise_embedding, anchors, start_positions, paged)?;
        drafted.head_context = self.stacked_head_contexts(seq_ids, seq_ids.len())?;
        Ok(drafted)
    }

    /// Each sequence's drafting-head context `[bucket, hidden]`, rows past the sequences zero; None for a drafter
    /// whose head reads none.
    fn stacked_head_contexts(&self, seq_ids: &[usize], bucket: usize) -> Result<Option<Tensor>> {
        if !matches!(self.markov, Some(Markov::Inkling(_))) && self.lilicorr.is_none() {
            return Ok(None);
        }
        let contexts = self
            .head_contexts
            .lock()
            .expect("dflash head contexts poisoned");
        let rows = seq_ids
            .iter()
            .map(|seq_id| {
                contexts.get(seq_id).cloned().ok_or_else(|| {
                    inference_tensor::Error::msg(
                        "a drafting head needs the context of a sequence with no committed rows",
                    )
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let stacked = Tensor::stack(&rows, 0)?;
        let pad = bucket - seq_ids.len();
        if pad == 0 {
            return Ok(Some(stacked));
        }
        let padding = Tensor::zeros((pad, stacked.dim(1)?), stacked.dtype(), stacked.device())?;
        Ok(Some(Tensor::cat(&[&stacked, &padding], 0)?))
    }

    fn draft_hidden_rows(
        &self,
        seq_ids: &[usize],
        noise_embedding: &Tensor,
        anchors: &[u32],
        start_positions: &[usize],
        paged: Option<DFlashPagedCache<'_>>,
    ) -> Result<DraftHidden> {
        let (b, block, _) = noise_embedding.dims3()?;
        let anchors = self.bridge_anchors(anchors)?;
        let anchors = anchors.as_ref();
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        if self.uses_paged_kv() {
            let paged = paged.ok_or_else(|| {
                inference_tensor::Error::msg(
                    "a paged DFlash drafter needs the target's paged cache",
                )
            })?;
            return self.draft_hidden_paged(
                seq_ids,
                noise_embedding,
                anchors,
                start_positions,
                paged,
            );
        }
        #[cfg(not(all(feature = "cuda", target_family = "unix")))]
        let _ = paged;
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        if self.windowed_pool.is_some() {
            return self.draft_hidden_windowed(
                seq_ids,
                noise_embedding,
                anchors,
                start_positions,
                b,
                block,
            );
        }
        let cache = self.ctx_cache.lock().expect("dflash cache poisoned");
        let mut lens = Vec::with_capacity(b);
        for (seq_id, start_pos) in seq_ids.iter().zip(start_positions.iter()) {
            let entry = cache.get(seq_id).ok_or_else(|| {
                inference_tensor::Error::msg(
                    "DFlash draft requested for a sequence with no context cache",
                )
            })?;
            if entry.next_pos != *start_pos {
                inference_tensor::bail!(
                    "DFlash draft at position {start_pos} but context ends at {}",
                    entry.next_pos
                );
            }
            lens.push(entry.next_pos - entry.start_pos);
        }
        let max_ctx = *lens.iter().max().expect("non-empty batch");
        let mut padded_k = Vec::with_capacity(b);
        let mut padded_v = Vec::with_capacity(b);
        for (seq_id, len) in seq_ids.iter().zip(lens.iter()) {
            let entry = cache.get(seq_id).expect("validated above");
            if *len == max_ctx {
                padded_k.push(entry.k.clone());
                padded_v.push(entry.v.clone());
            } else {
                let pad = Tensor::zeros(
                    (
                        self.layers.len(),
                        self.num_kv_heads,
                        max_ctx - len,
                        self.head_dim,
                    ),
                    self.dtype,
                    &self.device,
                )?;
                padded_k.push(Tensor::cat(&[&pad, &entry.k], 2)?);
                padded_v.push(Tensor::cat(&[&pad, &entry.v], 2)?);
            }
        }
        drop(cache);
        // [layers, batch, kv_heads, max_ctx, head_dim]
        let ctx_k = Tensor::stack(&padded_k, 1)?;
        let ctx_v = Tensor::stack(&padded_v, 1)?;

        // One mask per attention kind, shared by every layer of that kind
        let mut kind_masks: HashMap<(bool, Option<usize>), Tensor> = HashMap::new();
        for layer in &self.layers {
            let kind = (layer.is_causal, layer.sliding_window);
            if kind_masks.contains_key(&kind) {
                continue;
            }
            let mut rows = Vec::with_capacity(b);
            for len in &lens {
                let geometry = self.geometry_mask(kind.0, kind.1, *len, block)?;
                if *len == max_ctx {
                    rows.push(geometry);
                } else {
                    let pad = Tensor::full(
                        f32::NEG_INFINITY,
                        (1, 1, block, max_ctx - len),
                        &self.device,
                    )?
                    .to_dtype(self.dtype)?;
                    rows.push(Tensor::cat(&[pad, geometry], 3)?);
                }
            }
            kind_masks.insert(kind, Tensor::cat(&rows, 0)?);
        }

        let (q_cos, q_sin) = {
            let mut coss = Vec::with_capacity(b);
            let mut sins = Vec::with_capacity(b);
            for start_pos in start_positions {
                let (c, s) = self.cos_sin(*start_pos, block)?;
                coss.push(c);
                sins.push(s);
            }
            // [batch, block, head_dim/2]
            (Tensor::stack(&coss, 0)?, Tensor::stack(&sins, 0)?)
        };
        #[allow(clippy::cast_precision_loss)]
        let scale = 1f64 / (self.head_dim as f64).sqrt();
        let groups = self.num_heads / self.num_kv_heads;
        let hs = self.run_draft_layers(
            noise_embedding,
            anchors,
            &q_cos,
            &q_sin,
            DraftAttentionLayout::HeadsFirst,
            |i, layer, q, k_noise, v_noise| {
                let ctx_k = ctx_k.narrow(0, i, 1)?.squeeze(0)?;
                let ctx_v = ctx_v.narrow(0, i, 1)?.squeeze(0)?;
                let k = Tensor::cat(&[&ctx_k, k_noise], 2)?;
                let v = Tensor::cat(&[&ctx_v, v_noise], 2)?;
                let mask = &kind_masks[&(layer.is_causal, layer.sliding_window)];
                let k = repeat_kv(&k, groups)?;
                let v = repeat_kv(&v, groups)?;
                let att = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
                let att = att.broadcast_add(mask)?;
                let att = match &layer.sinks {
                    Some(sinks) => {
                        let (batch, heads, queries, keys) = att.dims4()?;
                        let sink = sinks
                            .to_dtype(att.dtype())?
                            .reshape((1, heads, 1, 1))?
                            .broadcast_as((batch, heads, queries, 1))?;
                        let att = Tensor::cat(&[&att, &sink.contiguous()?], 3)?;
                        inference_tensor::nn::ops::softmax_last_dim(&att)?.narrow(3, 0, keys)?
                    }
                    None => inference_tensor::nn::ops::softmax_last_dim(&att)?,
                };
                let out = att.matmul(&v)?;
                out.transpose(1, 2)?
                    .reshape((b, block, self.num_heads * self.head_dim))
            },
        )?;

        self.draft_rows(hs, block)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn run_draft_layers<F>(
        &self,
        noise_embedding: &Tensor,
        anchors: Option<&Tensor>,
        q_cos: &Tensor,
        q_sin: &Tensor,
        attention_layout: DraftAttentionLayout,
        mut attention: F,
    ) -> Result<(Tensor, Option<BridgeStash>)>
    where
        F: FnMut(usize, &DFlashLayer, &Tensor, &Tensor, &Tensor) -> Result<Tensor>,
    {
        let (batch, block, _) = noise_embedding.dims3()?;
        let q_size = self.num_heads * self.head_dim;
        let kv_size = self.num_kv_heads * self.head_dim;
        let mut hs = noise_embedding.to_dtype(self.dtype)?;
        let mut stash = None;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let residual = &hs;
            let mut x = layer.input_layernorm.forward(&hs)?;
            let attn_kernel = match &layer.attention_conv {
                Some(conv) => {
                    let (pre, kernel) = conv.prepare(&x)?;
                    x = pre;
                    Some(kernel)
                }
                None => None,
            };
            let qkv = layer.qkv_proj.forward(&x)?;
            let q_input = qkv
                .narrow(D::Minus1, 0, q_size)?
                .reshape((batch, block, self.num_heads, self.head_dim))?
                .transpose(1, 2)?;
            let k_input = qkv
                .narrow(D::Minus1, q_size, kv_size)?
                .reshape((batch, block, self.num_kv_heads, self.head_dim))?
                .transpose(1, 2)?;
            #[cfg(feature = "cuda")]
            let fused_qk = if layer.has_rope
                && let Some((q_norm, k_norm)) = &layer.qk_norms
            {
                let cos = q_cos.reshape((batch * block, ()))?;
                let sin = q_sin.reshape((batch * block, ()))?;
                let output_layout = match attention_layout {
                    DraftAttentionLayout::HeadsFirst => {
                        inference_nn::ops::QkRopeOutputLayout::HeadsFirst
                    }
                    #[cfg(all(feature = "cuda", target_family = "unix"))]
                    DraftAttentionLayout::TokensFirst => {
                        inference_nn::ops::QkRopeOutputLayout::TokensFirst
                    }
                };
                inference_nn::ops::try_cuda_qk_rms_norm_rope(
                    &q_input,
                    Some(&k_input),
                    q_norm.weight(),
                    Some(k_norm.weight()),
                    q_norm.eps() as f32,
                    k_norm.eps() as f32,
                    &cos,
                    &sin,
                    true,
                    output_layout,
                )?
            } else {
                None
            };
            #[cfg(not(feature = "cuda"))]
            let fused_qk: Option<(Tensor, Option<Tensor>)> = None;
            let (q, k_noise) = match fused_qk {
                Some((q, Some(k))) => (q, k),
                Some((_, None)) => unreachable!("DFlash fused Q/K omitted K output"),
                None => {
                    let (q, k) = match &layer.qk_norms {
                        Some((q_norm, k_norm)) => {
                            (q_norm.forward(&q_input)?, k_norm.forward(&k_input)?)
                        }
                        None => (q_input.contiguous()?, k_input.contiguous()?),
                    };
                    let (q, k) = if layer.has_rope {
                        inference_quant::rotary::apply_rotary_qk_preselected(
                            &q, &k, q_cos, q_sin, true,
                        )?
                    } else {
                        (q, k)
                    };
                    match attention_layout {
                        DraftAttentionLayout::HeadsFirst => (q.contiguous()?, k.contiguous()?),
                        #[cfg(all(feature = "cuda", target_family = "unix"))]
                        DraftAttentionLayout::TokensFirst => (
                            q.transpose(1, 2)?.contiguous()?,
                            k.transpose(1, 2)?.contiguous()?,
                        ),
                    }
                }
            };
            let v_tokens = qkv.narrow(D::Minus1, q_size + kv_size, kv_size)?.reshape((
                batch,
                block,
                self.num_kv_heads,
                self.head_dim,
            ))?;
            let v_noise = match attention_layout {
                DraftAttentionLayout::HeadsFirst => v_tokens.transpose(1, 2)?.contiguous()?,
                #[cfg(all(feature = "cuda", target_family = "unix"))]
                DraftAttentionLayout::TokensFirst => v_tokens,
            };
            let mut out = attention(layer_idx, layer, &q, &k_noise, &v_noise)?;
            if let Some(gate) = &layer.head_gate {
                let gate = inference_tensor::nn::ops::sigmoid(&gate.forward(&x)?)?;
                out = out
                    .reshape((batch, block, self.num_heads, self.head_dim))?
                    .broadcast_mul(&gate.unsqueeze(D::Minus1)?)?
                    .reshape((batch, block, q_size))?;
            }
            let mut out = layer.o_proj.forward(&out)?;
            if let (Some(conv), Some(kernel)) = (&layer.attention_conv, attn_kernel) {
                out = conv.finish(&out, &kernel)?;
            }
            hs = (residual + out)?;

            let residual = &hs;
            let mut x = layer.post_attention_layernorm.forward(&hs)?;
            let mlp_kernel = match &layer.mlp_conv {
                Some(conv) => {
                    let (pre, kernel) = conv.prepare(&x)?;
                    x = pre;
                    Some(kernel)
                }
                None => None,
            };
            let gate_up = layer.gate_up_proj.forward(&x)?;
            let mut out = match inference_nn::ops::try_fused_split_glu_quantized_forward(
                &gate_up,
                self.intermediate_size,
                self.activation,
                &*layer.down_proj,
            )? {
                Some(output) => output,
                _ => {
                    let inter = inference_nn::ops::split_mul_and_act(
                        &gate_up,
                        self.intermediate_size,
                        self.activation,
                    )?;
                    layer.down_proj.forward(&inter)?
                }
            };
            if let (Some(conv), Some(kernel)) = (&layer.mlp_conv, mlp_kernel) {
                out = conv.finish(&out, &kernel)?;
            }
            hs = (residual + out)?;
            if let Some(head) = &self.dspine {
                let anchors = anchors.ok_or_else(|| {
                    inference_tensor::Error::msg("a DSpine draft needs its blocks' anchors")
                })?;
                let (written, layer_stash) = head.write(&hs, anchors, layer_idx)?;
                hs = written;
                stash = layer_stash.or(stash);
            }
        }
        Ok((hs, stash))
    }

    // the final norm over the drafting rows, the bridge's stash narrowed alike
    fn draft_rows(
        &self,
        (hs, stash): (Tensor, Option<BridgeStash>),
        block: usize,
    ) -> Result<DraftHidden> {
        let (start, len) = (self.draft_row_offset, block - self.draft_row_offset);
        Ok(DraftHidden {
            rows: self.norm.forward(&hs)?.narrow(1, start, len)?,
            stash: stash
                .map(|stash| stash.narrow_rows(start, len))
                .transpose()?,
            head_context: None,
        })
    }

    // the anchors `[batch]` a DSpine bridge codes its first rows by
    fn bridge_anchors(&self, anchors: &[u32]) -> Result<Option<Tensor>> {
        self.dspine
            .as_ref()
            .map(|_| Tensor::from_vec(anchors.to_vec(), (anchors.len(),), &self.device))
            .transpose()
    }

    #[cfg(all(feature = "cuda", target_family = "unix"))]
    fn draft_hidden_windowed(
        &self,
        seq_ids: &[usize],
        noise_embedding: &Tensor,
        anchors: Option<&Tensor>,
        start_positions: &[usize],
        batch: usize,
        block: usize,
    ) -> Result<DraftHidden> {
        let attention_batch = {
            let pool = self
                .windowed_pool
                .as_ref()
                .expect("windowed pool checked by caller")
                .lock()
                .expect("dflash windowed pool poisoned");
            for (seq_id, start_pos) in seq_ids.iter().zip(start_positions) {
                let state = pool.sequence(*seq_id).ok_or_else(|| {
                    inference_tensor::Error::msg(format!(
                        "DFlash draft requested for sequence {seq_id} without paged context"
                    ))
                })?;
                if state.next_committed_pos != *start_pos {
                    inference_tensor::bail!(
                        "DFlash draft at position {start_pos} but paged context ends at {}",
                        state.next_committed_pos
                    );
                }
            }
            let queries = seq_ids
                .iter()
                .map(|seq_id| WindowedKvQuery {
                    seq_id: *seq_id,
                    query_len: block,
                })
                .collect::<Vec<_>>();
            pool.scratch_batch(&queries)?
        };
        let metadata = attention_batch.to_tensors(&self.device)?;

        let (q_cos, q_sin) = {
            let mut coss = Vec::with_capacity(batch);
            let mut sins = Vec::with_capacity(batch);
            for start_pos in start_positions {
                let (cos, sin) = self.cos_sin(*start_pos, block)?;
                coss.push(cos);
                sins.push(sin);
            }
            (Tensor::stack(&coss, 0)?, Tensor::stack(&sins, 0)?)
        };
        self.draft_hidden_windowed_tensors(DFlashWindowedForward {
            noise_embedding,
            anchors,
            q_cos: &q_cos,
            q_sin: &q_sin,
            batch,
            block,
            attention_batch: &attention_batch,
            metadata: &metadata,
        })
    }

    #[cfg(all(feature = "cuda", target_family = "unix"))]
    fn draft_hidden_windowed_tensors(
        &self,
        forward: DFlashWindowedForward<'_>,
    ) -> Result<DraftHidden> {
        let DFlashWindowedForward {
            noise_embedding,
            anchors,
            q_cos,
            q_sin,
            batch,
            block,
            attention_batch,
            metadata,
        } = forward;
        let pool = self
            .windowed_pool
            .as_ref()
            .expect("windowed pool checked by caller")
            .lock()
            .expect("dflash windowed pool poisoned");
        #[allow(clippy::cast_precision_loss)]
        let scale = 1f32 / (self.head_dim as f32).sqrt();
        let seq_lens = (metadata.cumulative_kv_lens.narrow(0, 1, batch)?
            - metadata.cumulative_kv_lens.narrow(0, 0, batch)?)?;
        let hs = self.run_draft_layers(
            noise_embedding,
            anchors,
            q_cos,
            q_sin,
            DraftAttentionLayout::TokensFirst,
            |layer_idx, layer, q, k_noise, v_noise| {
                let (key_cache, value_cache) = pool.layer_cache(layer_idx)?;
                inference_paged_attn::reshape_and_cache_flashinfer(
                    k_noise,
                    v_noise,
                    &key_cache,
                    &value_cache,
                    &metadata.slot_mapping,
                    inference_paged_attn::DEFAULT_FP8_KV_CACHE_SCALES,
                )?;
                let window = layer
                    .sliding_window
                    .expect("windowed pool requires finite windows");
                let q = q.reshape((batch * block, self.num_heads, self.head_dim))?;
                // each draft block sits at the end of its keys, so a non-causal layer's window bounds the left only
                let opts = inference_fattn::FattnOptions {
                    scale,
                    causal: layer.is_causal,
                    window_left: Some(window - 1),
                    sinks: layer.sinks.clone(),
                    ..Default::default()
                };
                let kv = inference_fattn::PagedKv {
                    k_cache: &key_cache,
                    v_cache: &value_cache,
                    block_table: &metadata.block_tables,
                    seq_lens: &seq_lens,
                    full_lens: None,
                    keep_lens: None,
                };
                let q_seqs = inference_fattn::Packed {
                    cu_seqlens: &metadata.cumulative_query_lens,
                    max_len: attention_batch.max_query_len(),
                };
                let out = inference_fattn::flash_attn_paged_varlen(&q, &q_seqs, &kv, &opts)?;
                out.reshape((batch, block, self.num_heads * self.head_dim))
            },
        )?;
        self.draft_rows(hs, block)
    }

    #[cfg(all(feature = "cuda", target_family = "unix"))]
    fn cuda_graph_output(
        &self,
        key: DFlashCudaGraphKey,
        buffers: &DFlashCudaGraphBuffers,
        pass: DFlashGraphPass<'_>,
    ) -> Result<DFlashCudaGraphOutput> {
        let DFlashGraphPass {
            attention_batch,
            token_embedding,
            lm_head,
            head_contexts: _,
        } = pass;
        let mut noise = self.with_own_mask_rows((token_embedding.embed)(
            &buffers.token_ids.as_detached_tensor(),
        )?)?;
        if (self.input_embedding_scale - 1.0).abs() > f64::EPSILON {
            noise = (noise * self.input_embedding_scale)?;
        }
        let rope_indices = buffers.rope_indices.as_detached_tensor();
        let (q_cos, q_sin) = dflash_rope_from_positions(
            &rope_indices,
            &self.inv_freq,
            self.dtype,
            self.rope_attention_factor,
        )?;
        let q_cos = q_cos.reshape((key.batch_bucket, key.block, self.head_dim / 2))?;
        let q_sin = q_sin.reshape((key.batch_bucket, key.block, self.head_dim / 2))?;
        let metadata = buffers.metadata();
        let anchors = buffers.anchors.as_detached_tensor();
        let drafted = self.draft_hidden_windowed_tensors(DFlashWindowedForward {
            noise_embedding: &noise,
            anchors: Some(&anchors),
            q_cos: &q_cos,
            q_sin: &q_sin,
            batch: key.batch_bucket,
            block: key.block,
            attention_batch,
            metadata: &metadata,
        })?;
        if let (Some(head), Some(stash)) = (&self.dspine, &drafted.stash) {
            return match key.selector_mode {
                DFlashSelectorMode::Sampling => {
                    let (tokens, candidate_ids, candidate_probs) = head.sample(
                        &TailInputs {
                            rows: &drafted.rows,
                            stash,
                            anchors: &anchors,
                            norm: &self.norm,
                            lm_head: &**lm_head,
                        },
                        &buffers
                            .selector_inverse_temperatures
                            .as_ref()
                            .expect("sampling graph requires inverse temperatures")
                            .as_detached_tensor(),
                        &buffers
                            .selector_uniforms
                            .as_ref()
                            .expect("sampling graph requires uniforms")
                            .as_detached_tensor(),
                    )?;
                    Ok(DFlashCudaGraphOutput {
                        tokens: tokens.contiguous()?,
                        candidate_ids: Some(candidate_ids.contiguous()?),
                        candidate_probs: Some(candidate_probs.contiguous()?),
                    })
                }
                _ => Ok(DFlashCudaGraphOutput {
                    tokens: head
                        .greedy(&TailInputs {
                            rows: &drafted.rows,
                            stash,
                            anchors: &anchors,
                            norm: &self.norm,
                            lm_head: &**lm_head,
                        })?
                        .contiguous()?,
                    candidate_ids: None,
                    candidate_probs: None,
                }),
            };
        }
        let mut logits = lm_head.forward(&drafted.rows)?;
        if (self.output_multiplier - 1.0).abs() > f64::EPSILON {
            logits = (logits * self.output_multiplier)?;
        }
        let hidden = &drafted.rows;
        if let (Some(head), Some(contexts)) = (&self.lilicorr, &buffers.head_contexts) {
            let inputs = ScoreInputs {
                rows: hidden,
                logits: &logits,
                contexts: &contexts.as_detached_tensor(),
                token_embedding: &**token_embedding.table,
            };
            let (Some(inverse_temperatures), Some(uniforms)) = (
                &buffers.selector_inverse_temperatures,
                &buffers.selector_uniforms,
            ) else {
                return Ok(DFlashCudaGraphOutput {
                    tokens: head.greedy(&inputs)?.contiguous()?,
                    candidate_ids: None,
                    candidate_probs: None,
                });
            };
            let sampled = head.sample(
                &inputs,
                &inverse_temperatures.as_detached_tensor(),
                &uniforms.as_detached_tensor(),
            )?;
            return Ok(DFlashCudaGraphOutput {
                tokens: sampled.tokens.contiguous()?,
                candidate_ids: Some(sampled.candidate_ids.contiguous()?),
                candidate_probs: Some(sampled.candidate_probs.contiguous()?),
            });
        }
        if let Some(selector) = &self.selector {
            logits = selector.candidate_logits(&logits)?;
        }
        match key.selector_mode {
            DFlashSelectorMode::Disabled => Ok(DFlashCudaGraphOutput {
                tokens: self
                    .pick_greedy(&drafted, &logits, &anchors, &**lm_head)?
                    .contiguous()?,
                candidate_ids: None,
                candidate_probs: None,
            }),
            DFlashSelectorMode::Greedy => Ok(DFlashCudaGraphOutput {
                tokens: self
                    .selector
                    .as_ref()
                    .expect("selector graph key requires a selector")
                    .select_greedy_cuda(hidden, &logits, &anchors)?
                    .contiguous()?,
                candidate_ids: None,
                candidate_probs: None,
            }),
            DFlashSelectorMode::Sampling => {
                let selected = self
                    .selector
                    .as_ref()
                    .expect("selector graph key requires a selector")
                    .select_sample_cuda(
                        hidden,
                        &logits,
                        &anchors,
                        &buffers
                            .selector_inverse_temperatures
                            .as_ref()
                            .expect("sampling graph requires inverse temperatures")
                            .as_detached_tensor(),
                        &buffers
                            .selector_uniforms
                            .as_ref()
                            .expect("sampling graph requires uniforms")
                            .as_detached_tensor(),
                    )?;
                Ok(DFlashCudaGraphOutput {
                    tokens: selected.tokens.contiguous()?,
                    candidate_ids: Some(selected.candidate_ids.contiguous()?),
                    candidate_probs: Some(selected.candidate_probs.contiguous()?),
                })
            }
        }
    }

    /// Each sequence's best-first draft tree of `budget` nodes over its block's selector edges.
    pub fn tree_proposals(
        &self,
        drafted: &DraftHidden,
        anchors: &[u32],
        lm_head: &Arc<dyn QuantMethod>,
        budget: usize,
    ) -> Result<Vec<inference_nn::speculative::SpeculativeTree>> {
        let selector = self.selector.as_ref().ok_or_else(|| {
            inference_tensor::Error::msg("tree drafting needs a candidate selector")
        })?;
        // the whole block drafts, but only the first positions a tree reaches are scored
        let depth = drafted.rows.dim(1)?.min(TREE_MAX_DEPTH);
        let hidden = &drafted.rows.narrow(1, 0, depth)?;
        let (batch, depths, _) = hidden.dims3()?;
        let mut logits = lm_head.forward(hidden)?;
        if (self.output_multiplier - 1.0).abs() > f64::EPSILON {
            logits = (logits * self.output_multiplier)?;
        }
        let logits = selector.candidate_logits(&logits)?;
        let k = selector.top_k.min(TREE_CANDIDATES);
        let (edges, candidates) = selector.edge_log_probs(hidden, &logits, anchors, k)?;
        let edges = edges.flatten_all()?.to_vec1::<f32>()?;
        let lattice = depths * k * k;
        Ok((0..batch)
            .map(|row| {
                let nodes = crate::ubtree::best_first_tree(
                    &edges[row * lattice..(row + 1) * lattice],
                    &candidates[row * depths * k..(row + 1) * depths * k],
                    depths,
                    k,
                    budget,
                );
                inference_nn::speculative::SpeculativeTree {
                    tokens: nodes.iter().map(|(token, _)| *token).collect(),
                    parents: nodes
                        .iter()
                        .map(|(_, parent)| i32::try_from(*parent).expect("a tree is short") - 1)
                        .collect(),
                }
            })
            .collect())
    }

    pub fn finish_proposals(
        &self,
        drafted: &DraftHidden,
        anchors: &[u32],
        sampling: Option<DFlashSamplingInputs<'_>>,
        token_embedding: &Arc<dyn QuantMethod>,
        lm_head: &Arc<dyn QuantMethod>,
    ) -> Result<DFlashProposalBatch> {
        let hidden = &drafted.rows;
        let (batch, positions, _) = hidden.dims3()?;
        if anchors.len() != batch {
            inference_tensor::bail!("DFlash anchors do not match draft rows");
        }
        if let Some(sampling) = sampling
            && (sampling.inverse_temperatures.len() != batch
                || sampling.uniforms.len() != batch * positions)
        {
            inference_tensor::bail!("DFlash selector sampling inputs do not match draft rows");
        }
        if let (Some(head), Some(stash)) = (&self.dspine, &drafted.stash) {
            return self.dspine_proposals(head, drafted, stash, anchors, sampling, lm_head);
        }
        let mut logits = lm_head.forward(hidden)?;
        if (self.output_multiplier - 1.0).abs() > f64::EPSILON {
            logits = (logits * self.output_multiplier)?;
        }
        if let (Some(head), Some(contexts)) = (&self.lilicorr, &drafted.head_context) {
            return lilicorr_proposals(
                head,
                &ScoreInputs {
                    rows: hidden,
                    logits: &logits,
                    contexts,
                    token_embedding: &**token_embedding,
                },
                sampling,
            );
        }
        if let Some(selector) = &self.selector {
            logits = selector.candidate_logits(&logits)?;
        }
        if let Some(sampling) = sampling {
            let selector = self.selector.as_ref().ok_or_else(|| {
                inference_tensor::Error::msg(
                    "probabilistic DFlash drafting requires a DFlash2 candidate selector",
                )
            })?;
            let vocab = logits.dim(D::Minus1)?;
            selector
                .sampling_capability(logits.device(), logits.dtype(), vocab)
                .map_err(|reason| {
                    inference_tensor::Error::msg(format!(
                        "probabilistic DFlash drafting is unavailable: {reason}"
                    ))
                })?;
            #[cfg(feature = "cuda")]
            if logits.device().is_cuda() {
                let anchors = Tensor::from_vec(anchors.to_vec(), (batch,), logits.device())?;
                let inverse_temperatures = Tensor::from_vec(
                    sampling.inverse_temperatures.to_vec(),
                    (batch,),
                    logits.device(),
                )?;
                let uniforms = Tensor::from_vec(
                    sampling.uniforms.to_vec(),
                    (batch, positions),
                    logits.device(),
                )?;
                let selected = selector.select_sample_cuda(
                    hidden,
                    &logits,
                    &anchors,
                    &inverse_temperatures,
                    &uniforms,
                )?;
                return Ok(DFlashProposalBatch::DeviceSparse {
                    tokens: selected.tokens,
                    candidate_ids: selected.candidate_ids,
                    candidate_probs: selected.candidate_probs,
                });
            }
            return selector.select_sample_batch_host(hidden, &logits, anchors, sampling);
        }

        let tokens_per_seq = match &self.selector {
            Some(selector) => selector.select_greedy_batch(hidden, &logits, anchors)?,
            None => {
                let anchors = Tensor::from_vec(anchors.to_vec(), (batch,), logits.device())?;
                let picks = self.pick_greedy(drafted, &logits, &anchors, &**lm_head)?;
                // CUDA drafts stay on the device: the verify packs them into its input, so the step needs no readback
                #[cfg(all(feature = "cuda", target_family = "unix"))]
                if picks.device().is_cuda() {
                    return Ok(DFlashProposalBatch::DeviceTokens(picks.contiguous()?));
                }
                ForwardScope::outside(|| picks.to_vec2::<u32>())?
            }
        };
        Ok(DFlashProposalBatch::Tokens(tokens_per_seq))
    }

    fn dspine_proposals(
        &self,
        head: &DSpineHead,
        drafted: &DraftHidden,
        stash: &BridgeStash,
        anchors: &[u32],
        sampling: Option<DFlashSamplingInputs<'_>>,
        lm_head: &Arc<dyn QuantMethod>,
    ) -> Result<DFlashProposalBatch> {
        let batch = drafted.rows.dim(0)?;
        let anchors = Tensor::from_vec(anchors.to_vec(), (batch,), &self.device)?;
        if let Some(sampling) = sampling {
            #[cfg(feature = "cuda")]
            {
                let positions = drafted.rows.dim(1)?;
                let (tokens, candidate_ids, candidate_probs) = head.sample(
                    &TailInputs {
                        rows: &drafted.rows,
                        stash,
                        anchors: &anchors,
                        norm: &self.norm,
                        lm_head: &**lm_head,
                    },
                    &Tensor::from_vec(
                        sampling.inverse_temperatures.to_vec(),
                        (batch,),
                        &self.device,
                    )?,
                    &Tensor::from_vec(
                        sampling.uniforms.to_vec(),
                        (batch, positions),
                        &self.device,
                    )?,
                )?;
                return Ok(DFlashProposalBatch::DeviceSparse {
                    tokens,
                    candidate_ids,
                    candidate_probs,
                });
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = sampling;
                inference_tensor::bail!(
                    "probabilistic DSpine drafting is unavailable: this build returns sparse proposals on CUDA only"
                );
            }
        }
        let tokens = head.greedy(&TailInputs {
            rows: &drafted.rows,
            stash,
            anchors: &anchors,
            norm: &self.norm,
            lm_head: &**lm_head,
        })?;
        let tokens = ForwardScope::outside(|| tokens.to_vec2::<u32>())?;
        Ok(DFlashProposalBatch::Tokens(tokens))
    }

    /// Greedy drafts `[batch, drafts]` without a selector: DSpark chains its Markov bias, DFlash takes the argmax.
    fn pick_greedy(
        &self,
        drafted: &DraftHidden,
        logits: &Tensor,
        anchors: &Tensor,
        lm_head: &dyn QuantMethod,
    ) -> Result<Tensor> {
        let target_ids = self.own_head.as_ref().map(|own| &own.target_ids);
        match &self.markov {
            Some(Markov::Chained(markov)) => {
                markov.chain_greedy(&drafted.rows, logits, anchors, target_ids)
            }
            Some(Markov::Inkling(markov)) => {
                let contexts = drafted.head_context.as_ref().ok_or_else(|| {
                    inference_tensor::Error::msg("a recurrent Markov head needs each context")
                })?;
                markov.chain_greedy(&drafted.rows, logits, contexts, anchors, lm_head)
            }
            None => crate::markov::to_target(logits.argmax(D::Minus1)?, target_ids),
        }
    }

    fn geometry_mask(
        &self,
        is_causal: bool,
        sliding_window: Option<usize>,
        ctx_len: usize,
        block: usize,
    ) -> Result<Tensor> {
        // Visibility depends only on relative geometry (the context always ends right before the
        // block), so one cached mask per (layer kind, ctx_len, block) covers every step.
        let key = (is_causal, sliding_window, ctx_len, block);
        if let Some(mask) = self
            .mask_cache
            .lock()
            .expect("dflash mask cache poisoned")
            .get(&key)
        {
            return Ok(mask.clone());
        }
        let total = ctx_len + block;
        let mut mask = vec![0f32; block * total];
        for qi in 0..block {
            let qp = ctx_len + qi;
            for kj in 0..total {
                let kp = if kj < ctx_len {
                    kj
                } else {
                    ctx_len + (kj - ctx_len)
                };
                let mut visible = true;
                if is_causal {
                    visible &= kp <= qp;
                }
                match sliding_window {
                    // the block sees itself and the window before its start
                    Some(w) if self.windows_from_block_start => {
                        visible &= kj >= ctx_len || ctx_len - kp <= w;
                    }
                    Some(w) => {
                        visible &= qp.saturating_sub(kp) < w;
                        if !is_causal {
                            visible &= kp.saturating_sub(qp) < w;
                        }
                    }
                    None => {}
                }
                if !visible {
                    mask[qi * total + kj] = f32::NEG_INFINITY;
                }
            }
        }
        let mask =
            Tensor::from_vec(mask, (1, 1, block, total), &self.device)?.to_dtype(self.dtype)?;
        let mut cache = self.mask_cache.lock().expect("dflash mask cache poisoned");
        if cache.len() >= MASK_CACHE_CAP {
            cache.clear();
        }
        cache.insert(key, mask.clone());
        Ok(mask)
    }
}

fn repeat_kv(x: &Tensor, groups: usize) -> Result<Tensor> {
    if groups == 1 {
        return Ok(x.clone());
    }
    let (b, kv_heads, len, hd) = x.dims4()?;
    x.unsqueeze(2)?
        .expand((b, kv_heads, groups, len, hd))?
        .reshape((b, kv_heads * groups, len, hd))
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
mod tests {
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    use inference_nn::skip_without_cuda;
    use std::{
        collections::{HashMap, HashSet},
        sync::Arc,
    };

    // the drafter's candidates on Vulkan come from the device's sorted top-K: the same values and ids as the CPU's
    #[test]
    fn vulkan_topk_rows_match_the_cpu() -> Result<()> {
        let Ok(vk) = Device::new_vulkan(0) else {
            return Ok(());
        };
        const ROWS: usize = 3;
        const VOCAB: usize = 50_000;
        const K: usize = 16;
        let logits = Tensor::randn(0f32, 4.0, (ROWS, VOCAB), &Device::Cpu)?;
        let (cpu_values, cpu_ids) = super::topk_rows(&logits, K)?;
        let (vk_values, vk_ids) = super::topk_rows(&logits.to_device(&vk)?, K)?;
        for r in 0..ROWS {
            let mut want: Vec<(u32, f32)> = cpu_ids[r]
                .iter()
                .copied()
                .zip(cpu_values[r].iter().copied())
                .collect();
            want.sort_by(|a, b| b.1.total_cmp(&a.1));
            let got: Vec<(u32, f32)> = vk_ids[r]
                .iter()
                .copied()
                .zip(vk_values[r].iter().copied())
                .collect();
            assert_eq!(got, want, "row {r}");
        }
        Ok(())
    }

    use inference_quant::QuantMethod;
    use inference_tensor::{D, DType, Device, Result, Tensor};

    #[cfg(all(feature = "cuda", target_family = "unix"))]
    use super::windowed_kv_fits_fattn;
    use super::{
        ADAPT_FULL_DEPTH_MAX_BATCH, CandidateSelector, DEFAULT_BLOCK_SIZE, DFlashConfig,
        DFlashGraphHostInput, DFlashProposalBatch, DFlashSamplingInputs, DFlashSequenceEviction,
        HyperTap, SelectorSoftcap, contiguous_row_range, copy_dflash_graph_output_rows,
        dflash_adaptive_env_value, dflash_adaptive_supported, dflash_graph_host_rows,
        dflash_graph_plans, dflash_graph_positions_fit, dflash_graph_precapture_shapes,
        dflash_prefix_replay, dflash_rope_from_positions, drain_dflash_lru_entries,
        gather_ctx_taps, linear_from_weight, resolve_dflash_sampling_policy, select_ctx_kv_rows,
        select_dflash_depth, update_dormant_sequences,
    };
    #[cfg(feature = "cuda")]
    use super::{CandidateSelectorCudaSpec, validate_candidate_selector_cuda};
    #[cfg(feature = "cuda")]
    use inference_nn::cuda::graph_capture::{
        CUDA_GRAPH_MAX_BATCH_BUCKET, CudaGraphComponent, cuda_graph_precapture_batches,
    };
    use inference_nn::layers::{YarnRopeConfig, yarn_inv_freq_and_attention_factor};
    use inference_nn::speculative::MtpDraftSamplingMethod;
    use inference_nn::speculative::{SpeculativeGraphPlan, SpeculativePrefixReplay};

    #[cfg(all(feature = "cuda", target_family = "unix"))]
    #[test]
    fn windowed_kv_needs_every_layer_windowed_and_non_causal_windows_past_a_block() {
        let fattn = inference_nn::attention::fattn_supports(128, false);
        assert_eq!(
            windowed_kv_fits_fattn(128, 16, [(true, Some(8)), (false, Some(16))]),
            fattn
        );
        // a non-causal window narrower than the block would let early draft rows see too far right
        assert!(!windowed_kv_fits_fattn(
            128,
            16,
            [(true, Some(8)), (false, Some(8))]
        ));
        assert!(!windowed_kv_fits_fattn(128, 16, [(true, None)]));
        assert!(!windowed_kv_fits_fattn(40, 16, [(true, Some(8))]));
    }

    #[cfg(feature = "cuda")]
    fn selector_cuda_spec(vocab_size: usize, top_k: usize) -> CandidateSelectorCudaSpec {
        CandidateSelectorCudaSpec {
            device_is_cuda: true,
            logits_dtype: inference_tensor::DType::BF16,
            hidden_projection_dtype: inference_tensor::DType::BF16,
            predecessor_dtype: inference_tensor::DType::BF16,
            successor_dtype: inference_tensor::DType::BF16,
            top_k,
            vocab_size,
            predecessor_vocab_size: Some(vocab_size),
            successor_vocab_size: Some(vocab_size),
        }
    }

    #[test]
    fn dflash_draft_sampling_resolves_once_at_load() {
        assert_eq!(
            resolve_dflash_sampling_policy(MtpDraftSamplingMethod::Auto, Ok(())).unwrap(),
            MtpDraftSamplingMethod::Probabilistic
        );
        assert_eq!(
            resolve_dflash_sampling_policy(
                MtpDraftSamplingMethod::Auto,
                Err("missing selector".to_string()),
            )
            .unwrap(),
            MtpDraftSamplingMethod::Greedy
        );
        assert_eq!(
            resolve_dflash_sampling_policy(
                MtpDraftSamplingMethod::Greedy,
                Err("unsupported dtype".to_string()),
            )
            .unwrap(),
            MtpDraftSamplingMethod::Greedy
        );
        assert_eq!(
            resolve_dflash_sampling_policy(MtpDraftSamplingMethod::Probabilistic, Ok(())).unwrap(),
            MtpDraftSamplingMethod::Probabilistic
        );

        let missing = resolve_dflash_sampling_policy(
            MtpDraftSamplingMethod::Probabilistic,
            Err("a DFlash2 checkpoint with a candidate selector is required".to_string()),
        )
        .expect_err("probabilistic drafting must not silently use greedy selection");
        assert!(
            missing
                .to_string()
                .contains("DFlash2 checkpoint with a candidate selector is required")
        );

        let unsupported = resolve_dflash_sampling_policy(
            MtpDraftSamplingMethod::Probabilistic,
            Err("unsupported dtype".to_string()),
        )
        .expect_err("probabilistic drafting must reject an unsupported CUDA selector");
        assert!(unsupported.to_string().contains("unsupported dtype"));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_selector_top_k_respects_the_ranked_workspace_bound() {
        let vocab_size = 1_000_000;
        let max_top_k = inference_nn::ops::cuda_topk_ranked_packed_max_k(vocab_size)
            .expect("test vocabulary is representable")
            .min(inference_nn::ops::CUDA_DFLASH_SELECTOR_MAX_K);
        assert!(
            validate_candidate_selector_cuda(selector_cuda_spec(vocab_size, max_top_k)).is_ok()
        );
        let error = validate_candidate_selector_cuda(selector_cuda_spec(vocab_size, max_top_k + 1))
            .expect_err("top_k above the ranked workspace bound must be rejected");
        assert!(error.contains(&format!("[1, {max_top_k}]")));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_selector_rejects_unrepresentable_vocabularies() {
        let vocab_size = inference_nn::ops::CUDA_TOPK_MAX_EXACT_PACKED_VOCAB + 1;
        let error = validate_candidate_selector_cuda(selector_cuda_spec(vocab_size, 1))
            .expect_err("packed F32 indices must represent every vocabulary id exactly");
        assert!(error.contains("cannot be represented exactly"));
    }

    #[test]
    fn final_sequence_release_does_not_leave_dormant_ids() {
        let mut dormant = HashSet::from([1, 2]);
        update_dormant_sequences(&mut dormant, &[2, 3], DFlashSequenceEviction::Dormant);
        assert_eq!(dormant, HashSet::from([1, 2, 3]));

        update_dormant_sequences(&mut dormant, &[2, 3], DFlashSequenceEviction::Released);
        assert_eq!(dormant, HashSet::from([1]));
    }

    #[test]
    fn packed_projection_preserves_component_layout() -> Result<()> {
        let device = Device::Cpu;
        let input = Tensor::new(&[[2f32, 3., 5.], [7., 11., 13.]], &device)?;
        let weights = [
            Tensor::new(&[[1f32, 2., 3.], [4., 5., 6.]], &device)?,
            Tensor::new(&[[7f32, 8., 9.]], &device)?,
            Tensor::new(&[[10f32, 11., 12.]], &device)?,
        ];
        let components = weights
            .iter()
            .map(|weight| linear_from_weight(weight.clone(), None, &device))
            .collect::<Result<Vec<Arc<dyn QuantMethod>>>>()?;
        let packed_weight = Tensor::cat(&weights.iter().collect::<Vec<_>>(), 0)?;
        let packed = linear_from_weight(packed_weight, None, &device)?.forward(&input)?;

        let mut offset = 0;
        for component in components {
            let expected = component.forward(&input)?;
            let rows = expected.dim(D::Minus1)?;
            assert_eq!(
                packed.narrow(D::Minus1, offset, rows)?.to_vec2::<f32>()?,
                expected.to_vec2::<f32>()?
            );
            offset += rows;
        }
        Ok(())
    }

    #[allow(clippy::cast_precision_loss)]
    #[test]
    fn context_tap_gather_preserves_flat_row_order() -> Result<()> {
        let device = Device::Cpu;
        let tap_a = Tensor::from_vec(
            (0..12)
                .flat_map(|row| [row as f32, 100.0 + row as f32])
                .collect::<Vec<_>>(),
            (3, 4, 2),
            &device,
        )?;
        let tap_b = Tensor::from_vec(
            (0..12).map(|row| -(row as f32)).collect::<Vec<_>>(),
            (3, 4, 1),
            &device,
        )?;
        let packed = gather_ctx_taps(&[tap_a, tap_b], vec![9, 10, 1, 6, 7], &device)?;
        assert_eq!(
            packed.to_vec3::<f32>()?,
            [vec![
                vec![9.0, 109.0, -9.0],
                vec![10.0, 110.0, -10.0],
                vec![1.0, 101.0, -1.0],
                vec![6.0, 106.0, -6.0],
                vec![7.0, 107.0, -7.0],
            ]]
        );
        Ok(())
    }

    #[allow(clippy::cast_precision_loss)]
    #[test]
    fn context_tap_gather_handles_contiguous_rows_without_reordering() -> Result<()> {
        let device = Device::Cpu;
        let tap = Tensor::from_vec((0..12).map(|row| row as f32).collect(), (3, 4, 1), &device)?;
        let packed = gather_ctx_taps(&[tap], vec![4, 5, 6, 7], &device)?;
        assert_eq!(
            packed.to_vec3::<f32>()?,
            [vec![vec![4.0], vec![5.0], vec![6.0], vec![7.0]]]
        );
        Ok(())
    }

    #[test]
    fn prepared_context_row_selection_detects_only_ordered_ranges() {
        assert_eq!(contiguous_row_range(&[4, 5, 6, 7]), Some((4, 4)));
        assert_eq!(contiguous_row_range(&[4, 6, 7]), None);
        assert_eq!(contiguous_row_range(&[7, 6, 5]), None);
        assert_eq!(contiguous_row_range(&[]), None);
    }

    #[allow(clippy::cast_precision_loss)]
    #[test]
    fn context_kv_row_selection_handles_narrowed_sources() -> Result<()> {
        let device = Device::Cpu;
        let source = Tensor::from_vec(
            (0..32).map(|value| value as f32).collect(),
            (2, 2, 4, 2),
            &device,
        )?;
        let narrowed = source.narrow(2, 1, 3)?;
        assert!(!narrowed.is_contiguous());
        let (k, v) = select_ctx_kv_rows(&narrowed, &narrowed, &[0, 2])?;
        assert_eq!(
            k.flatten_all()?.to_vec1::<f32>()?,
            v.flatten_all()?.to_vec1::<f32>()?
        );
        assert_eq!(
            k.flatten_all()?.to_vec1::<f32>()?,
            [
                2.0, 3.0, 6.0, 7.0, 10.0, 11.0, 14.0, 15.0, 18.0, 19.0, 22.0, 23.0, 26.0, 27.0,
                30.0, 31.0,
            ]
        );
        assert_eq!(k.dims(), &[2, 2, 2, 2]);
        let (empty_k, empty_v) = select_ctx_kv_rows(&narrowed, &narrowed, &[])?;
        assert_eq!(empty_k.dims(), &[2, 2, 0, 2]);
        assert_eq!(empty_v.dims(), &[2, 2, 0, 2]);
        Ok(())
    }

    #[test]
    fn adaptive_depth_is_full_for_small_batches() {
        assert_eq!(select_dflash_depth(true, 7, 1, 1), 7);
        assert_eq!(
            select_dflash_depth(true, 7, ADAPT_FULL_DEPTH_MAX_BATCH, 1),
            7
        );
    }

    #[test]
    fn adaptive_depth_keeps_a_live_draft_at_large_batches() {
        for max_n in 1..=7 {
            for batch in [9, 16, 64] {
                assert!(select_dflash_depth(true, max_n, batch, batch) > 0);
            }
        }
        assert_eq!(select_dflash_depth(true, 7, 16, 16), 3);
    }

    #[test]
    fn adaptive_depth_uses_global_live_load_for_fragmented_batches() {
        assert_eq!(select_dflash_depth(true, 7, 1, 9), 3);
        assert_eq!(select_dflash_depth(true, 7, 8, 9), 3);
        assert_eq!(select_dflash_depth(true, 7, 8, 8), 7);
    }

    #[test]
    fn fixed_depth_ignores_batch_size() {
        assert_eq!(select_dflash_depth(false, 7, 1, 1), 7);
        assert_eq!(select_dflash_depth(false, 7, 16, 16), 7);
    }

    #[test]
    fn prefix_replay_covers_every_dflash_attention_window() {
        assert_eq!(
            dflash_prefix_replay([Some(1024), Some(2048), Some(512)]),
            SpeculativePrefixReplay::Suffix(2048)
        );
        assert_eq!(
            dflash_prefix_replay([Some(2048), None, Some(1024)]),
            SpeculativePrefixReplay::Full
        );
    }

    #[test]
    fn adaptive_env_parses_explicit_values() {
        assert!(dflash_adaptive_env_value("1"));
        assert!(dflash_adaptive_env_value("true"));
        assert!(dflash_adaptive_env_value("TRUE"));
        for value in ["", "0", "false", "yes", "on", "7"] {
            assert!(!dflash_adaptive_env_value(value));
        }
    }

    #[test]
    fn adaptive_mode_requires_depth_and_serving_headroom() {
        assert!(dflash_adaptive_supported(7, 16));
        assert!(!dflash_adaptive_supported(3, 16));
        assert!(!dflash_adaptive_supported(7, 8));
    }

    #[test]
    fn graph_plans_cover_every_batch_without_a_zero_depth_gap() {
        assert_eq!(
            dflash_graph_plans(false, 7),
            vec![SpeculativeGraphPlan::new(7, None)]
        );
        assert_eq!(
            dflash_graph_plans(true, 7),
            vec![
                SpeculativeGraphPlan::new(7, Some(ADAPT_FULL_DEPTH_MAX_BATCH)),
                SpeculativeGraphPlan::new(3, None),
            ]
        );
        assert_eq!(
            dflash_graph_plans(true, 3),
            vec![SpeculativeGraphPlan::new(3, None)]
        );
    }

    #[test]
    fn graph_precapture_shapes_follow_depth_batch_limits_and_pool_capacity() {
        let batches = (1..=8).chain(std::iter::once(16)).collect::<Vec<_>>();
        assert_eq!(
            dflash_graph_precapture_shapes(&dflash_graph_plans(false, 7), batches.clone(), 16, 1),
            vec![
                (1, 8),
                (2, 8),
                (3, 8),
                (4, 8),
                (5, 8),
                (6, 8),
                (7, 8),
                (8, 8),
                (16, 8),
            ]
        );
        assert_eq!(
            dflash_graph_precapture_shapes(&dflash_graph_plans(true, 7), batches, 16, 1),
            vec![
                (1, 4),
                (1, 8),
                (2, 4),
                (2, 8),
                (3, 4),
                (3, 8),
                (4, 4),
                (4, 8),
                (5, 4),
                (5, 8),
                (6, 4),
                (6, 8),
                (7, 4),
                (7, 8),
                (8, 4),
                (8, 8),
                (16, 4),
            ]
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn graph_precapture_shapes_cover_large_shared_batch_buckets() {
        let shapes = dflash_graph_precapture_shapes(
            &dflash_graph_plans(false, 7),
            cuda_graph_precapture_batches(CudaGraphComponent::DFlash, 8),
            CUDA_GRAPH_MAX_BATCH_BUCKET,
            1,
        );
        assert_eq!(
            shapes.len(),
            cuda_graph_precapture_batches(CudaGraphComponent::DFlash, 8).count()
        );
        assert_eq!(shapes.last(), Some(&(CUDA_GRAPH_MAX_BATCH_BUCKET, 8)));
    }

    #[test]
    fn graph_pressure_eviction_drains_lru_entries_in_one_batch() {
        let mut entries = vec![10, 20, 30, 40];
        assert!(drain_dflash_lru_entries(&mut entries, 0).is_empty());
        assert_eq!(drain_dflash_lru_entries(&mut entries, 2), vec![10, 20]);
        assert_eq!(entries, vec![30, 40]);
        assert_eq!(
            drain_dflash_lru_entries(&mut entries, usize::MAX),
            vec![30, 40]
        );
        assert!(entries.is_empty());
    }

    #[test]
    fn graph_outputs_do_not_alias_reclaimable_buffers() -> Result<()> {
        use inference_tensor::Var;

        let source = Var::from_tensor(&Tensor::from_vec(
            vec![1u32, 2, 3, 4, 5, 6],
            (2, 3),
            &Device::Cpu,
        )?)?;
        let output = copy_dflash_graph_output_rows(&source.as_detached_tensor(), 1)?;
        source.set(&Tensor::from_vec(
            vec![11u32, 12, 13, 14, 15, 16],
            (2, 3),
            &Device::Cpu,
        )?)?;
        assert_eq!(output.to_vec2::<u32>()?, vec![vec![1, 2, 3]]);
        Ok(())
    }

    #[cfg(all(feature = "cuda", target_family = "unix"))]
    #[test]
    fn graph_release_waits_for_detached_output_copies() -> anyhow::Result<()> {
        skip_without_cuda!();
        use inference_tensor::Var;

        use inference_nn::cuda::graph_capture::{
            CudaCapture, CudaGraphHostStaging, prepare_cuda_graph_memory_pool,
        };

        let device = Device::new_cuda(0)?;
        let stream = device.as_cuda_device()?.cuda_stream();
        let _memory_pool_guard = prepare_cuda_graph_memory_pool(&stream)?;
        let input = Var::from_tensor(&Tensor::from_vec(
            vec![1f32, 2.0, 3.0, 4.0, 5.0, 6.0],
            (2, 3),
            &device,
        )?)?;
        let output = Var::zeros((2, 3), inference_tensor::DType::F32, &device)?;
        device.synchronize()?;

        let capture = CudaCapture::begin(&stream)?;
        let captured = input.as_detached_tensor().affine(2.0, 1.0)?;
        inference_nn::cuda::graph::copy_tensor(&captured, &output.as_detached_tensor())?;
        let graph = capture.finish()?;
        graph.upload()?;

        let mut staging = CudaGraphHostStaging::new(stream)?;
        graph.launch()?;
        staging.record_graph_complete()?;
        let detached = copy_dflash_graph_output_rows(&output.as_detached_tensor(), 1)?;
        let (_, release_result) = inference_nn::cuda::graph_capture::release_cuda_graph_resources(
            inference_nn::cuda::graph_capture::CudaGraphComponent::DFlash,
            graph,
            (staging, input, output, captured),
        );
        release_result?;

        assert_eq!(detached.to_vec2::<f32>()?, vec![vec![3.0, 5.0, 7.0]]);
        Ok(())
    }

    #[test]
    fn graph_positions_support_long_contexts_and_preserve_fallback_bounds() {
        assert!(dflash_graph_positions_fit(&[65_529, 100_000, 250_000], 8));
        assert!(dflash_graph_positions_fit(&[u32::MAX as usize - 7], 8));
        assert!(!dflash_graph_positions_fit(&[u32::MAX as usize - 6], 8));
        assert!(!dflash_graph_positions_fit(&[100_000], 0));
    }

    #[test]
    fn hyper_tap_follows_the_converter_unless_the_config_names_one() {
        let config = |extra: &str, top: &str| -> DFlashConfig {
            serde_json::from_str(&format!(
                r#"{{
                    "architectures": ["DFlash2DraftModel"],
                    "hidden_size": 2,
                    "intermediate_size": 4,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 1,
                    "num_key_value_heads": 1,
                    "rms_norm_eps": 1e-6,
                    "vocab_size": 6,
                    "dflash_config": {{"block_size": 4{extra}}}{top}
                }}"#
            ))
            .unwrap()
        };
        let sglang = r#", "specforge_artifact": {"format": "sglang", "version": 1}"#;
        assert_eq!(config("", "").hyper_tap().unwrap(), HyperTap::StreamMean);
        assert_eq!(
            config("", sglang).hyper_tap().unwrap(),
            HyperTap::NextLayerRead
        );
        assert_eq!(
            config(r#", "target_hidden": "stream_mean""#, sglang)
                .hyper_tap()
                .unwrap(),
            HyperTap::StreamMean
        );
        assert_eq!(
            config(r#", "target_hidden": "next_layer_read""#, "")
                .hyper_tap()
                .unwrap(),
            HyperTap::NextLayerRead
        );
        assert!(
            config(r#", "target_hidden": "streams""#, "")
                .hyper_tap()
                .is_err()
        );
    }

    fn selector_config(extra: &str) -> DFlashConfig {
        serde_json::from_str(&format!(
            r#"{{
                "architectures": ["DFlash2DraftModel"],
                "hidden_size": 2,
                "intermediate_size": 4,
                "num_hidden_layers": 1,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "rms_norm_eps": 1e-6,
                "vocab_size": 6,
                "logit_vocab_size": 4,
                "dflash_config": {{"selector_rank": 2, "selector_top_k": 2{extra}}}
            }}"#
        ))
        .unwrap()
    }

    fn tiny_selector(cfg: &DFlashConfig) -> Result<CandidateSelector> {
        let device = Device::Cpu;
        let table = Tensor::arange(0f32, 12., &device)?.reshape((6, 2))?;
        let vb = inference_quant::ShardedSafeTensors::wrap(
            HashMap::from([
                ("predecessor_codebook".to_string(), table.clone()),
                ("successor_codebook".to_string(), table),
                (
                    "hidden_projection.weight".to_string(),
                    Tensor::ones((2, 2), DType::F32, &device)?,
                ),
            ]),
            DType::F32,
            device,
        );
        CandidateSelector::load(vb, cfg)
    }

    // a padded head's rows past the target's vocabulary are never candidates: the codebooks and logits are cut to it
    #[test]
    fn a_padded_head_is_cut_to_the_target_vocabulary() -> Result<()> {
        let selector = tiny_selector(&selector_config(""))?;
        let (predecessor, successor) = selector.codebooks()?;
        assert_eq!(predecessor.dims(), [4, 2]);
        assert_eq!(successor.dims(), [4, 2]);
        // the padding columns hold the largest logits
        let logits = Tensor::new(&[[[0.5f32, 0.1, 0.2, 0.3, 9.0, 9.0]]], &Device::Cpu)?;
        let cut = selector.candidate_logits(&logits)?;
        assert_eq!(cut.to_vec3::<f32>()?, [[[0.5, 0.1, 0.2, 0.3]]]);
        let hidden = Tensor::zeros((1, 1, 2), DType::F32, &Device::Cpu)?;
        assert_eq!(selector.select_greedy_batch(&hidden, &cut, &[0])?, [[0]]);
        Ok(())
    }

    #[test]
    fn the_selector_softcap_goes_where_its_mode_says() -> Result<()> {
        let cap = ", \"final_logit_softcapping\": 2.0";
        let logits = Tensor::new(&[[[4.0f32, -4.0, 1.0, 0.0]]], &Device::Cpu)?;
        let before = tiny_selector(&selector_config(cap))?.candidate_logits(&logits)?;
        let expected = [4f32, -4., 1., 0.].map(|x| 2. * (x / 2.).tanh());
        for (got, want) in before.flatten_all()?.to_vec1::<f32>()?.iter().zip(expected) {
            assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        }
        // after the correction, the logits pass as they are and the sampling kernel caps each corrected score
        let after = tiny_selector(&selector_config(&format!(
            "{cap}, \"selector_softcap_mode\": \"after_correction\""
        )))?;
        assert_eq!(
            after.candidate_logits(&logits)?.to_vec3::<f32>()?,
            logits.to_vec3::<f32>()?
        );
        assert!(matches!(after.softcap, Some(SelectorSoftcap::AfterCorrection(c)) if c == 2.0));
        assert!(
            tiny_selector(&selector_config(&format!(
                "{cap}, \"selector_softcap_mode\": \"sideways\""
            )))
            .is_err()
        );
        Ok(())
    }

    fn qwen35_dflash_config() -> DFlashConfig {
        serde_json::from_str(
            r#"{
                "architectures": ["DFlash2DraftModel"],
                "hidden_size": 5120,
                "intermediate_size": 17408,
                "num_hidden_layers": 5,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "max_position_embeddings": 262144,
                "rms_norm_eps": 1e-6,
                "vocab_size": 248320,
                "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
                "num_target_layers": 64
            }"#,
        )
        .unwrap()
    }

    fn qwen35_target_yarn() -> YarnRopeConfig {
        YarnRopeConfig {
            base: 10_000_000.0,
            head_dim: 64,
            max_position_embeddings: 1_048_576,
            original_max_position_embeddings: 262_144,
            factor: 4.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            mscale: 1.0,
            mscale_all_dim: 0.0,
            attention_factor: None,
            truncate: true,
        }
    }

    #[test]
    fn dflash_yarn_uses_draft_geometry_and_target_scaling() -> Result<()> {
        let cfg = qwen35_dflash_config();
        let yarn = cfg
            .yarn_rope_config(Some(&qwen35_target_yarn()))?
            .expect("target uses YaRN");
        assert_eq!(yarn.base, 10_000_000.0);
        assert_eq!(yarn.head_dim, 128);
        assert_eq!(yarn.factor, 4.0);
        assert_eq!(yarn.original_max_position_embeddings, 262_144);

        let (inv_freq, attention_factor) = yarn_inv_freq_and_attention_factor(&yarn, &Device::Cpu)?;
        let inv_freq = inv_freq.to_vec1::<f32>()?;
        assert_eq!(inv_freq.len(), 64);
        assert!((inv_freq[0] - 1.0).abs() < 1e-6);
        let unscaled_last = 1.0 / yarn.base.powf(126.0 / 128.0);
        assert!((inv_freq[63] - unscaled_last / yarn.factor).abs() < 1e-8);
        assert!((attention_factor - (1.0 + 0.1 * yarn.factor.ln())).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn dflash_yarn_rejects_a_mismatched_native_context() {
        let cfg = qwen35_dflash_config();
        let mut target = qwen35_target_yarn();
        target.original_max_position_embeddings = 131_072;
        let error = cfg
            .yarn_rope_config(Some(&target))
            .expect_err("mismatched native context must not silently change draft RoPE");
        assert!(error.to_string().contains("native context length"));
    }

    #[test]
    fn dflash_native_rope_does_not_require_a_declared_context() -> Result<()> {
        let mut cfg = qwen35_dflash_config();
        cfg.max_position_embeddings = None;
        assert!(cfg.yarn_rope_config(None)?.is_none());
        let error = cfg
            .yarn_rope_config(Some(&qwen35_target_yarn()))
            .expect_err("YaRN must validate the draft's native context");
        assert!(
            error
                .to_string()
                .contains("max_position_embeddings is required")
        );
        Ok(())
    }

    #[test]
    fn dflash_rejects_draft_side_rope_scalings_other_than_yarn() {
        for key in ["rope_type", "type"] {
            let mut cfg = qwen35_dflash_config();
            cfg.rope_parameters = Some(serde_json::json!({
                "rope_theta": 10_000_000,
                (key): "linear",
            }));
            let error = cfg
                .draft_yarn_rope_config()
                .expect_err("draft-side scaling must not be silently ignored");
            assert!(
                error
                    .to_string()
                    .contains("configure RoPE scaling on the target")
            );
        }
    }

    #[test]
    fn dflash_rejects_conflicting_rope_type_aliases() {
        let mut cfg = qwen35_dflash_config();
        cfg.rope_parameters = Some(serde_json::json!({
            "rope_type": "default",
            "type": "yarn",
        }));
        let error = cfg
            .draft_yarn_rope_config()
            .expect_err("conflicting aliases must not be accepted");
        assert!(error.to_string().contains("conflicts with legacy type"));
    }

    // RadixArk/Qwen3.8-27B-DSpark's settings: block 7 drafting from the anchor, a rank-256 head, YaRN 32x over 8K
    fn qwen38_dspark_config() -> DFlashConfig {
        serde_json::from_str(
            r#"{
                "architectures": ["DSparkDraftModel"],
                "hidden_size": 5120,
                "intermediate_size": 17408,
                "num_hidden_layers": 5,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "max_position_embeddings": 262144,
                "rms_norm_eps": 1e-6,
                "vocab_size": 248320,
                "draft_vocab_size": 248320,
                "block_size": 7,
                "mask_token_id": 248070,
                "markov_rank": 256,
                "markov_head_type": "vanilla",
                "target_layer_ids": [5, 19, 33, 47, 61],
                "rope_parameters": {
                    "rope_theta": 10000000, "rope_type": "yarn", "factor": 32.0,
                    "original_max_position_embeddings": 8192, "beta_fast": 32.0, "beta_slow": 1.0
                },
                "layer_types": ["full_attention", "full_attention", "full_attention", "full_attention", "full_attention"]
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn a_layer_slides_and_looks_ahead_as_the_config_says() -> Result<()> {
        let attention = |config: serde_json::Value, layer: usize| {
            let mut full = serde_json::json!({
                "architectures": ["LiLiCorrDraftModel"],
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "rms_norm_eps": 1e-6,
                "vocab_size": 40,
                "sliding_window": 2048,
            });
            for (key, value) in config.as_object().expect("an object") {
                full[key] = value.clone();
            }
            serde_json::from_value::<DFlashConfig>(full)
                .map(|cfg| cfg.layer_attention(layer))
                .map_err(inference_tensor::Error::wrap)
        };
        let mixed = serde_json::json!(["full_attention", "sliding_attention"]);
        let full = serde_json::json!(["full_attention", "full_attention"]);
        for (config, layer, want) in [
            (serde_json::json!({}), 0, (false, None)),
            (
                serde_json::json!({ "layer_types": mixed }),
                0,
                (false, None),
            ),
            (
                serde_json::json!({ "layer_types": mixed }),
                1,
                (true, Some(2048)),
            ),
            (
                serde_json::json!({ "layer_types": mixed, "dflash_config": { "use_swa": true } }),
                0,
                (false, None),
            ),
            (
                serde_json::json!({
                    "layer_types": mixed,
                    "dflash_config": { "causal": false, "swa_window_size": 1024 }
                }),
                1,
                (false, Some(1024)),
            ),
            (
                serde_json::json!({
                    "layer_types": full,
                    "dflash_config": { "use_swa": true, "causal": false }
                }),
                0,
                (false, Some(2048)),
            ),
            (
                serde_json::json!({ "is_causal": true, "dflash_config": { "causal": false } }),
                0,
                (true, None),
            ),
        ] {
            assert_eq!(
                attention(config.clone(), layer)?,
                want,
                "{config} layer {layer}"
            );
        }
        Ok(())
    }

    #[test]
    fn dspark_drafts_from_the_anchor_row_with_its_markov_head() -> Result<()> {
        let cfg = qwen38_dspark_config();
        assert!(cfg.is_dflash());
        assert_eq!(cfg.draft_row_offset(), 0);
        assert_eq!(cfg.max_drafts(), 7);
        assert_eq!(cfg.markov_rank()?, Some(256));
        assert_eq!(cfg.target_layer_ids()?, vec![5, 19, 33, 47, 61]);
        assert_eq!(cfg.layer_attention(0), (false, None));
        // a DFlash 2 block drafts from rows 1.., one fewer than it runs
        let dflash = qwen35_dflash_config();
        assert_eq!(dflash.draft_row_offset(), 1);
        assert_eq!(dflash.max_drafts(), DEFAULT_BLOCK_SIZE - 1);
        assert_eq!(dflash.markov_rank()?, None);
        Ok(())
    }

    #[test]
    fn dspark_rejects_heads_and_vocabularies_it_cannot_run() {
        let mut cfg = qwen38_dspark_config();
        cfg.markov_head_type = Some("gated".to_string());
        assert!(cfg.markov_rank().is_err());
        let mut cfg = qwen38_dspark_config();
        cfg.draft_vocab_size = Some(32_000);
        assert!(matches!(cfg.reduced_vocab(), Ok(Some(32_000))));
        cfg.draft_vocab_size = Some(300_000);
        assert!(cfg.reduced_vocab().is_err());
        cfg.draft_vocab_size = Some(32_000);
        cfg.architectures = vec!["DFlash2DraftModel".to_string()];
        assert!(cfg.reduced_vocab().is_err());
    }

    #[test]
    fn dspark_uses_its_own_yarn_and_refuses_a_second_scaling() -> Result<()> {
        let cfg = qwen38_dspark_config();
        let yarn = cfg
            .rope_yarn(None)?
            .expect("the drafter scales RoPE itself");
        assert_eq!(yarn.factor, 32.0);
        assert_eq!(yarn.original_max_position_embeddings, 8192);
        assert_eq!(yarn.max_position_embeddings, 262_144);
        assert_eq!(yarn.base, 10_000_000.0);
        assert_eq!(yarn.head_dim, 128);
        let error = cfg
            .rope_yarn(Some(&qwen35_target_yarn()))
            .expect_err("two YaRN scalings must not compose silently");
        assert!(error.to_string().contains("both scale RoPE"));
        Ok(())
    }

    #[allow(clippy::cast_precision_loss)]
    #[test]
    fn graph_rope_uses_each_replayed_long_position() -> Result<()> {
        let device = Device::Cpu;
        let positions = [65_535u32, 65_536, 100_000, 131_071];
        let frequencies = [1.0f32, 0.5, 0.01];
        let positions_tensor = Tensor::from_vec(positions.to_vec(), (positions.len(),), &device)?;
        let inv_freq = Tensor::from_vec(frequencies.to_vec(), (frequencies.len(),), &device)?;
        let (cos, sin) = dflash_rope_from_positions(
            &positions_tensor,
            &inv_freq,
            inference_tensor::DType::F32,
            1.0,
        )?;
        let cos = cos.to_vec2::<f32>()?;
        let sin = sin.to_vec2::<f32>()?;

        for (row, position) in positions.into_iter().enumerate() {
            for (column, frequency) in frequencies.into_iter().enumerate() {
                let angle = position as f32 * frequency;
                assert!((cos[row][column] - angle.cos()).abs() < 1e-5);
                assert!((sin[row][column] - angle.sin()).abs() < 1e-5);
            }
        }
        Ok(())
    }

    #[test]
    fn graph_rope_applies_yarn_attention_scaling() -> Result<()> {
        let positions = Tensor::from_vec(vec![0u32, 1], 2, &Device::Cpu)?;
        let inv_freq = Tensor::from_vec(vec![1.0f32, 0.25], 2, &Device::Cpu)?;
        let attention_factor = 1.25;
        let (cos, sin) = dflash_rope_from_positions(
            &positions,
            &inv_freq,
            inference_tensor::DType::F32,
            attention_factor,
        )?;
        let cos = cos.to_vec2::<f32>()?;
        let sin = sin.to_vec2::<f32>()?;
        assert_eq!(cos[0], vec![attention_factor, attention_factor]);
        assert_eq!(sin[0], vec![0.0, 0.0]);
        assert!((cos[1][0] - attention_factor * 1.0f32.cos()).abs() < 1e-6);
        assert!((sin[1][1] - attention_factor * 0.25f32.sin()).abs() < 1e-6);
        Ok(())
    }

    #[cfg(all(feature = "cuda", target_family = "unix"))]
    #[test]
    fn graph_rope_replays_mixed_long_positions_on_cuda() -> anyhow::Result<()> {
        skip_without_cuda!();
        use inference_tensor::{Var, cuda_backend::cudarc::driver::sys};

        use inference_nn::cuda::graph_capture::{CudaCapture, prepare_cuda_graph_memory_pool};

        const BATCH: usize = 16;
        const BLOCK: usize = 8;
        const HEAD_DIM: usize = 128;
        const ROPE_THETA: f32 = 10_000_000.0;
        const BENCH_WARMUP: usize = 100;
        const BENCH_ITERATIONS: usize = 10_000;

        let device = Device::new_cuda(0)?;
        let stream = device.as_cuda_device()?.cuda_stream();
        let _memory_pool_guard = prepare_cuda_graph_memory_pool(&stream)?;
        let inv_freq_values = (0..HEAD_DIM)
            .step_by(2)
            .map(|index| 1.0 / ROPE_THETA.powf(index as f32 / HEAD_DIM as f32))
            .collect::<Vec<_>>();
        let replay_positions = |bases: [u32; BATCH]| {
            bases
                .into_iter()
                .flat_map(|base| (0..BLOCK).map(move |offset| base + offset as u32))
                .collect::<Vec<_>>()
        };
        let first_positions = replay_positions([
            65_532, 65_536, 70_000, 80_000, 90_000, 100_000, 110_000, 120_000, 130_000, 140_000,
            150_000, 160_000, 180_000, 200_000, 225_000, 250_000,
        ]);
        let positions = Var::from_tensor(&Tensor::from_vec(
            first_positions.clone(),
            BATCH * BLOCK,
            &device,
        )?)?;
        let inv_freq = Tensor::from_vec(inv_freq_values.clone(), HEAD_DIM / 2, &device)?;
        let warmup = dflash_rope_from_positions(
            &positions.as_detached_tensor(),
            &inv_freq,
            inference_tensor::DType::BF16,
            1.0,
        )?;
        device.synchronize()?;
        drop(warmup);

        let capture = CudaCapture::begin(&stream)?;
        let (cos, sin) = dflash_rope_from_positions(
            &positions.as_detached_tensor(),
            &inv_freq,
            inference_tensor::DType::BF16,
            1.0,
        )?;
        let graph = capture.finish()?;
        graph.upload()?;

        for replayed in [
            first_positions,
            replay_positions([
                100_003, 110_000, 120_000, 130_000, 131_072, 140_000, 150_000, 160_000, 175_000,
                190_000, 200_000, 210_000, 220_000, 230_000, 240_000, 250_000,
            ]),
        ] {
            positions.set(&Tensor::from_vec(replayed.clone(), BATCH * BLOCK, &device)?)?;
            graph.launch()?;
            stream.synchronize()?;
            let cos = cos
                .to_dtype(inference_tensor::DType::F32)?
                .to_vec2::<f32>()?;
            let sin = sin
                .to_dtype(inference_tensor::DType::F32)?
                .to_vec2::<f32>()?;
            for (row, position) in replayed.into_iter().enumerate() {
                for (column, frequency) in inv_freq_values.iter().copied().enumerate() {
                    let angle = position as f32 * frequency;
                    assert!((cos[row][column] - angle.cos()).abs() < 0.005);
                    assert!((sin[row][column] - angle.sin()).abs() < 0.005);
                }
            }
        }

        for _ in 0..BENCH_WARMUP {
            graph.launch()?;
        }
        stream.synchronize()?;
        let start = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        for _ in 0..BENCH_ITERATIONS {
            graph.launch()?;
        }
        let end = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        end.synchronize()?;
        let latency_us = f64::from(start.elapsed_ms(&end)?) * 1_000.0 / BENCH_ITERATIONS as f64;
        eprintln!("DFlash C16/block8 RoPE graph latency: {latency_us:.3} us");

        drop(graph);
        drop(cos);
        drop(sin);
        device.synchronize()?;
        Ok(())
    }

    #[test]
    fn graph_rows_keep_mixed_positions_across_the_old_table_boundary() -> Result<()> {
        let rows = dflash_graph_host_rows(DFlashGraphHostInput {
            anchors: &[5, 7],
            start_positions: &[65_532, 100_000],
            mask_token_id: 9,
            block: 8,
            batch_bucket: 2,
            sampling: None,
        })?;
        assert_eq!(
            rows.rope_indices,
            [
                65_532, 65_533, 65_534, 65_535, 65_536, 65_537, 65_538, 65_539, 100_000, 100_001,
                100_002, 100_003, 100_004, 100_005, 100_006, 100_007,
            ]
        );
        Ok(())
    }

    #[test]
    fn graph_rows_pad_with_a_valid_alias() -> Result<()> {
        let rows = dflash_graph_host_rows(DFlashGraphHostInput {
            anchors: &[5, 7],
            start_positions: &[100, 200],
            mask_token_id: 9,
            block: 4,
            batch_bucket: 4,
            sampling: None,
        })?;
        assert_eq!(
            rows.token_ids,
            [5, 9, 9, 9, 7, 9, 9, 9, 7, 9, 9, 9, 7, 9, 9, 9]
        );
        assert_eq!(rows.anchors, [5, 7, 7, 7]);
        assert!(rows.selector_inverse_temperatures.is_none());
        assert!(rows.selector_uniforms.is_none());
        assert_eq!(
            rows.rope_indices,
            [
                100, 101, 102, 103, 200, 201, 202, 203, 200, 201, 202, 203, 200, 201, 202, 203,
            ]
        );
        Ok(())
    }

    #[test]
    fn graph_rows_pad_selector_sampling_inputs_with_inert_rows() -> Result<()> {
        let rows = dflash_graph_host_rows(DFlashGraphHostInput {
            anchors: &[5, 7],
            start_positions: &[100, 200],
            mask_token_id: 9,
            block: 4,
            batch_bucket: 4,
            sampling: Some(DFlashSamplingInputs {
                inverse_temperatures: &[1.0, 0.5],
                uniforms: &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            }),
        })?;
        assert_eq!(
            rows.selector_inverse_temperatures.as_deref(),
            Some(&[1.0, 0.5, 0.0, 0.0][..])
        );
        assert_eq!(
            rows.selector_uniforms.as_deref(),
            Some(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0][..])
        );
        Ok(())
    }

    #[test]
    fn graph_rows_reuse_bucket_storage() -> Result<()> {
        let mut rows = dflash_graph_host_rows(DFlashGraphHostInput {
            anchors: &[5, 7],
            start_positions: &[100, 200],
            mask_token_id: 9,
            block: 4,
            batch_bucket: 4,
            sampling: Some(DFlashSamplingInputs {
                inverse_temperatures: &[1.0, 0.5],
                uniforms: &[0.1; 6],
            }),
        })?;
        let capacities = (
            rows.token_ids.capacity(),
            rows.rope_indices.capacity(),
            rows.anchors.capacity(),
            rows.selector_inverse_temperatures
                .as_ref()
                .expect("sampling temperatures")
                .capacity(),
            rows.selector_uniforms
                .as_ref()
                .expect("sampling uniforms")
                .capacity(),
        );
        rows.update(DFlashGraphHostInput {
            anchors: &[11, 13],
            start_positions: &[300, 400],
            mask_token_id: 17,
            block: 4,
            batch_bucket: 4,
            sampling: Some(DFlashSamplingInputs {
                inverse_temperatures: &[0.25, 0.75],
                uniforms: &[0.2; 6],
            }),
        })?;
        assert_eq!(rows.token_ids[0], 11);
        assert_eq!(rows.token_ids[4], 13);
        assert_eq!(rows.rope_indices[0], 300);
        assert_eq!(rows.rope_indices[4], 400);
        assert_eq!(
            capacities,
            (
                rows.token_ids.capacity(),
                rows.rope_indices.capacity(),
                rows.anchors.capacity(),
                rows.selector_inverse_temperatures
                    .as_ref()
                    .expect("sampling temperatures")
                    .capacity(),
                rows.selector_uniforms
                    .as_ref()
                    .expect("sampling uniforms")
                    .capacity(),
            )
        );
        Ok(())
    }

    #[test]
    fn host_selector_sampling_matches_greedy_and_softcap_distribution() -> Result<()> {
        let vocab = 300usize;
        let rank = 4usize;
        let hidden_dim = 6usize;
        let top_k = 8usize;
        let batch = 2usize;
        let positions = 3usize;

        let make_selector = |device: &Device, dtype: DType| -> Result<CandidateSelector> {
            let pred_data: Vec<f32> = (0..vocab * rank)
                .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.05)
                .collect();
            let succ_data: Vec<f32> = (0..vocab * rank)
                .map(|i| (((i * 23 + 7) % 31) as f32 - 15.0) * 0.05)
                .collect();
            let proj_data: Vec<f32> = (0..rank * hidden_dim)
                .map(|i| (((i * 13 + 5) % 19) as f32 - 9.0) * 0.1)
                .collect();
            Ok(CandidateSelector {
                codebooks: std::sync::OnceLock::from((
                    Tensor::from_vec(pred_data, (vocab, rank), device)?.to_dtype(dtype)?,
                    Tensor::from_vec(succ_data, (vocab, rank), device)?.to_dtype(dtype)?,
                )),
                factorizer: None,
                depth_scales: None,
                hidden_projection: Tensor::from_vec(proj_data, (rank, hidden_dim), device)?
                    .to_dtype(dtype)?,
                top_k,
                vocab_size: vocab,
                softcap: Some(SelectorSoftcap::AfterCorrection(20.0)),
            })
        };

        let hidden_data: Vec<f32> = (0..batch * positions * hidden_dim)
            .map(|i| (((i * 11 + 1) % 23) as f32 - 11.0) * 0.15)
            .collect();
        let logits_data: Vec<f32> = (0..batch * positions * vocab)
            .map(|i| (((i * 37 + 13) % 101) as f32 - 50.0) * 0.2)
            .collect();
        let anchors = [17u32, 42u32];
        let inverse_temperatures = [1.25f32, 0.0f32];
        let uniforms = [0.2f32, 0.75, 0.4, 0.5, 0.5, 0.5];

        let cpu_selector = make_selector(&Device::Cpu, DType::F32)?;
        assert!(
            cpu_selector
                .configured_sampling_capability(&Device::Cpu, DType::F32)
                .is_ok()
        );
        let cpu_hidden = Tensor::from_vec(
            hidden_data.clone(),
            (batch, positions, hidden_dim),
            &Device::Cpu,
        )?;
        let cpu_logits =
            Tensor::from_vec(logits_data.clone(), (batch, positions, vocab), &Device::Cpu)?;
        let greedy = cpu_selector.select_greedy_batch(&cpu_hidden, &cpu_logits, &anchors)?;
        let DFlashProposalBatch::Sparse {
            tokens,
            candidate_ids,
            candidate_probs,
        } = cpu_selector.select_sample_batch_host(
            &cpu_hidden,
            &cpu_logits,
            &anchors,
            DFlashSamplingInputs {
                inverse_temperatures: &inverse_temperatures,
                uniforms: &uniforms,
            },
        )?
        else {
            panic!("host selector sampling must return host sparse proposals");
        };

        // sequence 1 has inv_temp == 0.0 and must match greedy selection with a one-hot distribution
        assert_eq!(tokens[1], greedy[1]);
        let ids_vec = candidate_ids.to_vec3::<u32>()?;
        let probs_vec = candidate_probs.to_vec3::<f32>()?;
        for b in 0..batch {
            for pos in 0..positions {
                let sum: f32 = probs_vec[b][pos].iter().sum();
                assert!((sum - 1.0).abs() < 1e-5, "row ({b},{pos}) sum={sum}");
                let chosen = tokens[b][pos];
                let slot = ids_vec[b][pos]
                    .iter()
                    .position(|&id| id == chosen)
                    .expect("chosen token must be in candidate ids");
                assert!(probs_vec[b][pos][slot] > 0.0);
                if b == 1 {
                    assert_eq!(probs_vec[b][pos][slot], 1.0);
                }
            }
        }

        // on Vulkan, exercise ranked_top_k and BF16 codebooks with the same inputs
        #[cfg(feature = "vulkan")]
        if let Ok(vk) = Device::new_vulkan(0) {
            let vk_selector = make_selector(&vk, DType::BF16)?;
            assert!(
                vk_selector
                    .configured_sampling_capability(&vk, DType::BF16)
                    .is_ok()
            );
            let vk_hidden = Tensor::from_vec(hidden_data, (batch, positions, hidden_dim), &vk)?
                .to_dtype(DType::BF16)?;
            let vk_logits = Tensor::from_vec(logits_data, (batch, positions, vocab), &vk)?
                .to_dtype(DType::BF16)?;
            let DFlashProposalBatch::Sparse {
                tokens: vk_tokens,
                candidate_ids: vk_ids,
                candidate_probs: vk_probs,
            } = vk_selector.select_sample_batch_host(
                &vk_hidden,
                &vk_logits,
                &anchors,
                DFlashSamplingInputs {
                    inverse_temperatures: &inverse_temperatures,
                    uniforms: &uniforms,
                },
            )?
            else {
                panic!("Vulkan selector sampling must return host sparse proposals");
            };
            assert_eq!(vk_tokens, tokens);
            assert_eq!(vk_ids.to_vec3::<u32>()?, ids_vec);
            let vk_probs = vk_probs.to_vec3::<f32>()?;
            for b in 0..batch {
                for pos in 0..positions {
                    for k in 0..top_k {
                        assert!(
                            (vk_probs[b][pos][k] - probs_vec[b][pos][k]).abs() < 2e-2,
                            "bf16 Vulkan prob mismatch at ({b},{pos},{k})"
                        );
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod rope_order_tests {
    use super::*;

    const HEAD_DIM: usize = 8;
    const HIDDEN: usize = 3;
    const ENTRIES: i64 = 48;
    const ANGLES: [f32; HEAD_DIM / 2] = [0.3, 0.7, 1.1, 1.9];

    fn rotated(x: &[f32], pair: impl Fn(usize) -> (usize, usize)) -> Vec<f32> {
        let mut out = x.to_vec();
        for (i, angle) in ANGLES.iter().enumerate() {
            let (a, b) = pair(i);
            out[a] = x[a] * angle.cos() - x[b] * angle.sin();
            out[b] = x[a] * angle.sin() + x[b] * angle.cos();
        }
        out
    }

    // reordered rows under the half-split rotation give the product adjacent pairs do
    #[test]
    fn reordered_rows_rotate_as_adjacent_pairs() -> Result<()> {
        let weight = |salt: f64| {
            let rows = Tensor::arange(0i64, ENTRIES, &Device::Cpu)?.to_dtype(DType::F32)?;
            ((rows * 0.37)? + salt)?
                .sin()?
                .reshape((2 * HEAD_DIM, HIDDEN))
        };
        let x = Tensor::new(&[0.4f32, -1.2, 0.9], &Device::Cpu)?.reshape((HIDDEN, 1))?;
        let heads = |w: &Tensor| w.matmul(&x)?.reshape((2, HEAD_DIM))?.to_vec2::<f32>();
        let (q, k) = (weight(0.0)?, weight(1.0)?);
        let reference = heads(&q)?.into_iter().zip(heads(&k)?);
        let ours = heads(&half_split_rows(&q, HEAD_DIM)?)?
            .into_iter()
            .zip(heads(&half_split_rows(&k, HEAD_DIM)?)?);
        for ((q, k), (q_half, k_half)) in reference.zip(ours) {
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
            let want = dot(&rotated(&q, |i| (2 * i, 2 * i + 1)), &k);
            let got = dot(&rotated(&q_half, |i| (i, i + HEAD_DIM / 2)), &k_half);
            assert!((want - got).abs() < 1e-5, "{got} vs {want}");
        }
        Ok(())
    }

    #[test]
    fn layer_has_rope_respects_rope_pattern_and_no_rope_layers() {
        let base = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "vocab_size": 128
        });
        let parse = |extra: serde_json::Value| -> DFlashConfig {
            let mut obj = base.clone();
            obj.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            serde_json::from_value(obj).unwrap()
        };
        let default_cfg = parse(serde_json::json!({}));
        assert_eq!(
            (0..4)
                .map(|i| default_cfg.layer_has_rope(i))
                .collect::<Vec<_>>(),
            vec![true, true, true, true]
        );
        let pat_cfg = parse(serde_json::json!({ "rope_pattern": [true, false, true, false] }));
        assert_eq!(
            (0..4)
                .map(|i| pat_cfg.layer_has_rope(i))
                .collect::<Vec<_>>(),
            vec![true, false, true, false]
        );
        let mask_cfg = parse(serde_json::json!({ "no_rope_layers": [1, 0, 1, 0] }));
        assert_eq!(
            (0..4)
                .map(|i| mask_cfg.layer_has_rope(i))
                .collect::<Vec<_>>(),
            vec![true, false, true, false]
        );
        let idx_cfg = parse(serde_json::json!({ "no_rope_layers": [1, 3] }));
        assert_eq!(
            (0..4)
                .map(|i| idx_cfg.layer_has_rope(i))
                .collect::<Vec<_>>(),
            vec![true, false, true, false]
        );
    }
}
