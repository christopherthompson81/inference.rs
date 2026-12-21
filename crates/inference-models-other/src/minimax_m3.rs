//! MiniMax-M3 text backbone (`MiniMaxM3SparseForCausalLM`, `MiniMaxM3VLForCausalLM`): GQA with
//! Gemma-style per-head QK RMSNorm and partial RoPE, MiniMax Sparse Attention (MSA) block-sparse
//! KV indexer, leading dense SwiGLU-OAI layers, and sigmoid bias-routed Mixtral-named experts
//! with a shared SwiGLU-OAI expert.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use inference_quant::{
    ColumnParallelLayer, QuantMethod, QuantizedConfig, ReplicatedLayer, RowParallelLayer,
    ShardedVarBuilder,
};
use inference_tensor::{DType, Device, Module, Result, Tensor};
use serde::Serialize;

use crate::{
    attention::{AttentionMask, SdpaParams},
    device_map::{DeviceMappedMask, DeviceMapper},
    dsa::{DsaIndexer, gather_paged_indexer_keys_raw, gather_standard_paged_kv},
    kv_cache::{EitherCache, KvCache, NormalCache},
    layers::{
        self, Activation, CausalMasker, GemmaRmsNorm, Mlp, RmsNorm, RotaryEmbedding, Sdpa,
        embedding_with_legacy_tied_uqff,
        masker::{CausalMaskConfig, PastKvLenCache},
    },
    model::{ForwardMaskCache, IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel},
    moe::{ExpertProjNames, MoEExperts, MoEExpertsConfig},
    ops::{MoeRouterScoreFunction, MoeRouterSelectedWeight, MoeRouterTopKConfig},
    paged_attention::{
        AttentionImplementation, AuxiliaryPagedKvCacheConfig, AuxiliaryPagedLayers, KvCacheLayout,
        ModelConfigLike, ModelConfigMetadata, PagedAttention, PagedAttentionInputMetadata,
    },
    serde_default_fn,
    utils::{progress::NiceProgressBar, unvarbuilder::UnVarBuilder},
};

const DEFAULT_RMS_NORM_EPS: f64 = 1e-6;
const DEFAULT_ROPE_THETA: f64 = 5_000_000.0;
const DEFAULT_MAX_POSITIONS: usize = 524_288;
const DEFAULT_SWIGLU_ALPHA: f64 = 1.702;
const DEFAULT_SWIGLU_LIMIT: f64 = 7.0;
const DEFAULT_ROUTED_SCALING: f64 = 2.0;
const DEFAULT_INDEX_HEADS: usize = 4;
const DEFAULT_INDEX_DIM: usize = 128;
const DEFAULT_INDEX_BLOCK_SIZE: usize = 128;
const DEFAULT_INDEX_TOPK_BLOCKS: usize = 16;
const DEFAULT_INDEX_LOCAL_BLOCKS: usize = 1;
const MAX_ROPE_TABLE_POSITIONS: usize = 131_072;
const SIGMOID_NORM_MIN: f32 = 1e-20;
const MOE_MODULE: &str = "block_sparse_moe";
const MLP_MODULE: &str = "mlp";
const SHARED_EXPERTS: &str = "shared_experts";
const ROUTER: &str = "gate";
const SELECTION_BIAS: &str = "e_score_correction_bias";

serde_default_fn!(f64, default_rms_norm_eps, DEFAULT_RMS_NORM_EPS);
serde_default_fn!(usize, default_max_positions, DEFAULT_MAX_POSITIONS);
serde_default_fn!(bool, default_true, true);
serde_default_fn!(f64, default_swiglu_alpha, DEFAULT_SWIGLU_ALPHA);
serde_default_fn!(f64, default_swiglu_limit, DEFAULT_SWIGLU_LIMIT);
serde_default_fn!(f64, default_routed_scaling, DEFAULT_ROUTED_SCALING);
serde_default_fn!(usize, default_one, 1);
serde_default_fn!(usize, default_index_heads, DEFAULT_INDEX_HEADS);
serde_default_fn!(usize, default_index_dim, DEFAULT_INDEX_DIM);
serde_default_fn!(usize, default_index_block_size, DEFAULT_INDEX_BLOCK_SIZE);
serde_default_fn!(usize, default_index_topk_blocks, DEFAULT_INDEX_TOPK_BLOCKS);
serde_default_fn!(
    usize,
    default_index_local_blocks,
    DEFAULT_INDEX_LOCAL_BLOCKS
);

#[derive(Debug, Clone, Default, Serialize, inference_json::FromJson)]
pub struct MiniMaxM3RopeParameters {
    pub rope_type: Option<String>,
    pub rope_theta: Option<f64>,
    pub partial_rotary_factor: Option<f64>,
}

#[derive(Debug, Clone, Default, Serialize, inference_json::FromJson)]
pub struct SparseAttentionConfig {
    #[serde(default = "default_true")]
    pub use_sparse_attention: bool,
    #[serde(default = "default_index_heads")]
    pub sparse_num_index_heads: usize,
    #[serde(default = "default_index_dim")]
    pub sparse_index_dim: usize,
    #[serde(default = "default_index_block_size")]
    pub sparse_block_size: usize,
    #[serde(default = "default_index_topk_blocks")]
    pub sparse_topk_blocks: usize,
    #[serde(default = "default_index_local_blocks")]
    pub sparse_local_block: usize,
    #[serde(default)]
    pub sparse_init_block: usize,
    pub sparse_attention_freq: Option<Vec<u8>>,
}

#[derive(Debug, Clone, Default, Serialize, inference_json::FromJson)]
pub struct TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub dense_intermediate_size: Option<usize>,
    pub shared_intermediate_size: Option<usize>,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: Option<usize>,
    #[serde(default = "default_max_positions")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_true")]
    pub use_gemma_norm: bool,
    pub rope_theta: Option<f64>,
    pub rotary_dim: Option<usize>,
    pub partial_rotary_factor: Option<f64>,
    pub rope_parameters: Option<MiniMaxM3RopeParameters>,
    pub rope_scaling: Option<MiniMaxM3RopeParameters>,
    #[serde(alias = "num_experts")]
    pub num_local_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default = "default_one")]
    pub n_shared_experts: usize,
    #[serde(default = "default_routed_scaling")]
    pub routed_scaling_factor: f64,
    #[serde(default = "default_swiglu_alpha")]
    pub swiglu_alpha: f64,
    #[serde(default = "default_swiglu_limit")]
    pub swiglu_limit: f64,
    pub moe_layer_freq: Option<Vec<u8>>,
    pub mlp_layer_types: Option<Vec<String>>,
    pub leading_dense_block_count: Option<usize>,
    pub layer_types: Option<Vec<String>>,
    pub sparse_attention_config: Option<SparseAttentionConfig>,
    pub index_n_heads: Option<usize>,
    pub index_head_dim: Option<usize>,
    pub index_block_size: Option<usize>,
    pub index_topk_blocks: Option<usize>,
    pub index_local_blocks: Option<usize>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

/// Top-level MiniMax-M3 config accepting either flat text JSON or a nested `text_config` wrapper.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Config {
    pub text_config: Option<Box<TextConfig>>,
    #[serde(flatten)]
    pub flat: TextConfig,
}

impl<'de> serde::Deserialize<'de> for Config {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = serde_json::Value::deserialize(deserializer)?;
        if let Some(tc_val) = value.get("text_config").filter(|v| !v.is_null()) {
            let mut tc: TextConfig =
                inference_json::from_value(tc_val).map_err(serde::de::Error::custom)?;
            if tc.quantization_config.is_none()
                && let Some(q_val) = value.get("quantization_config").filter(|v| !v.is_null())
            {
                tc.quantization_config =
                    Some(inference_json::from_value(q_val).map_err(serde::de::Error::custom)?);
            }
            if !tc.tie_word_embeddings
                && value
                    .get("tie_word_embeddings")
                    .and_then(serde_json::Value::as_bool)
                    == Some(true)
            {
                tc.tie_word_embeddings = true;
            }
            Ok(Self {
                text_config: Some(Box::new(tc)),
                flat: TextConfig::default(),
            })
        } else {
            let flat: TextConfig =
                inference_json::from_value(&value).map_err(serde::de::Error::custom)?;
            Ok(Self {
                text_config: None,
                flat,
            })
        }
    }
}

inference_json::via_serde!(Config);

impl Config {
    pub fn text(&self) -> &TextConfig {
        self.text_config.as_deref().unwrap_or(&self.flat)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct IndexerParams {
    pub num_heads: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub topk_blocks: usize,
    pub local_blocks: usize,
    pub init_block: usize,
}

impl TextConfig {
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn dense_intermediate_size(&self) -> usize {
        self.dense_intermediate_size
            .unwrap_or(self.intermediate_size)
    }

    pub fn shared_intermediate_size(&self) -> usize {
        self.shared_intermediate_size
            .unwrap_or(self.intermediate_size * self.n_shared_experts)
    }

    pub fn activation(&self) -> Activation {
        Activation::SwigluOai(self.swiglu_alpha, self.swiglu_limit)
    }

    pub fn effective_rope_theta(&self) -> f64 {
        self.rope_parameters
            .as_ref()
            .and_then(|p| p.rope_theta)
            .or_else(|| self.rope_scaling.as_ref().and_then(|p| p.rope_theta))
            .or(self.rope_theta)
            .unwrap_or(DEFAULT_ROPE_THETA)
    }

    pub fn effective_rotary_dim(&self) -> usize {
        let head_dim = self.head_dim();
        if let Some(dim) = self.rotary_dim {
            return dim;
        }
        let factor = self
            .rope_parameters
            .as_ref()
            .and_then(|p| p.partial_rotary_factor)
            .or_else(|| {
                self.rope_scaling
                    .as_ref()
                    .and_then(|p| p.partial_rotary_factor)
            })
            .or(self.partial_rotary_factor);
        factor
            .map(|f| (head_dim as f64 * f).round() as usize)
            .unwrap_or(head_dim)
    }

    pub fn indexer_params(&self) -> IndexerParams {
        if let Some(sac) = &self.sparse_attention_config {
            IndexerParams {
                num_heads: sac.sparse_num_index_heads,
                head_dim: sac.sparse_index_dim,
                block_size: sac.sparse_block_size,
                topk_blocks: sac.sparse_topk_blocks,
                local_blocks: sac.sparse_local_block,
                init_block: sac.sparse_init_block,
            }
        } else {
            IndexerParams {
                num_heads: self.index_n_heads.unwrap_or(DEFAULT_INDEX_HEADS),
                head_dim: self.index_head_dim.unwrap_or(DEFAULT_INDEX_DIM),
                block_size: self.index_block_size.unwrap_or(DEFAULT_INDEX_BLOCK_SIZE),
                topk_blocks: self.index_topk_blocks.unwrap_or(DEFAULT_INDEX_TOPK_BLOCKS),
                local_blocks: self
                    .index_local_blocks
                    .unwrap_or(DEFAULT_INDEX_LOCAL_BLOCKS),
                init_block: 0,
            }
        }
    }

    pub fn is_moe_layer(&self, layer: usize) -> bool {
        if let Some(freq) = &self.moe_layer_freq {
            return freq.get(layer).copied().unwrap_or(1) != 0;
        }
        if let Some(types) = &self.mlp_layer_types {
            return types.get(layer).is_some_and(|t| t == "sparse");
        }
        layer >= self.leading_dense_block_count.unwrap_or(0)
    }

    pub fn is_sparse_layer(&self, layer: usize) -> bool {
        if let Some(sac) = &self.sparse_attention_config {
            if !sac.use_sparse_attention {
                return false;
            }
            if let Some(freq) = &sac.sparse_attention_freq {
                return freq.get(layer).copied().unwrap_or(0) != 0;
            }
        }
        if let Some(types) = &self.layer_types {
            return types.get(layer).is_some_and(|t| t == "minimax_m3_sparse");
        }
        false
    }

    pub fn sparse_layer_count(&self) -> usize {
        (0..self.num_hidden_layers)
            .filter(|&layer| self.is_sparse_layer(layer))
            .count()
    }

    pub fn auxiliary_paged_layers(&self) -> Option<AuxiliaryPagedLayers> {
        let count = self.sparse_layer_count();
        (count > 0).then(|| AuxiliaryPagedLayers {
            count,
            num_attn_heads: 1,
            num_kv_heads: 1,
            head_dim: self.indexer_params().head_dim,
            attended: false,
            quantized: false,
            gathers_kept_cells: false,
            pooled_ratio: 0,
        })
    }

    pub fn validate(&self) -> Result<()> {
        let head_dim = self.head_dim();
        let rotary_dim = self.effective_rotary_dim();
        if rotary_dim == 0 || rotary_dim > head_dim || !rotary_dim.is_multiple_of(2) {
            inference_tensor::bail!(
                "MiniMax-M3 rotary_dim ({rotary_dim}) must be positive, even, and <= head_dim ({head_dim})"
            );
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            inference_tensor::bail!(
                "MiniMax-M3 num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                self.num_attention_heads,
                self.num_key_value_heads
            );
        }
        if self.sparse_layer_count() > 0 {
            let idx = self.indexer_params();
            if idx.block_size == 0 || idx.topk_blocks == 0 || idx.num_heads == 0 {
                inference_tensor::bail!("MiniMax-M3 indexer parameters must be positive");
            }
            if !self.num_attention_heads.is_multiple_of(idx.num_heads) {
                inference_tensor::bail!(
                    "MiniMax-M3 num_attention_heads ({}) must be divisible by index_n_heads ({})",
                    self.num_attention_heads,
                    idx.num_heads
                );
            }
            if rotary_dim > idx.head_dim {
                inference_tensor::bail!(
                    "MiniMax-M3 rotary_dim ({rotary_dim}) exceeds index_head_dim ({})",
                    idx.head_dim
                );
            }
        }
        Ok(())
    }
}

enum NormLayer {
    Gemma(GemmaRmsNorm),
    Rms(RmsNorm),
}

impl NormLayer {
    fn load(dim: usize, eps: f64, use_gemma: bool, vb: ShardedVarBuilder) -> Result<Self> {
        if use_gemma {
            Ok(Self::Gemma(GemmaRmsNorm::new(dim, eps, vb)?))
        } else {
            Ok(Self::Rms(RmsNorm::new(dim, eps, vb)?))
        }
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Gemma(n) => n.forward(x),
            Self::Rms(n) => n.forward(x),
        }
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        match self {
            Self::Gemma(n) => uvb.add(n),
            Self::Rms(n) => uvb.add(n),
        }
    }
}

struct MiniMaxM3Rotary {
    table: RotaryEmbedding,
    table_len: usize,
    inv_freq: Tensor,
    is_gpt_neox: bool,
}

impl MiniMaxM3Rotary {
    fn new(
        theta: f32,
        rotary_dim: usize,
        max_position_embeddings: usize,
        device: &Device,
        is_gpt_neox: bool,
        dtype: DType,
    ) -> Result<Self> {
        let table_len = max_position_embeddings.clamp(1, MAX_ROPE_TABLE_POSITIONS);
        let table =
            RotaryEmbedding::new_partial(theta, rotary_dim, table_len, device, is_gpt_neox, dtype)?;
        let inv_freq_vals: Vec<f32> = (0..rotary_dim)
            .step_by(2)
            .map(|i| 1.0_f32 / theta.powf(i as f32 / rotary_dim as f32))
            .collect();
        let half = inv_freq_vals.len();
        let inv_freq = Tensor::from_vec(inv_freq_vals, (1, half), device)?;
        Ok(Self {
            table,
            table_len,
            inv_freq,
            is_gpt_neox,
        })
    }

    fn forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        positions: &Tensor,
        max_pos: usize,
    ) -> Result<(Tensor, Tensor)> {
        if max_pos <= self.table_len {
            return self.table.forward(q, k, positions);
        }
        let pos_f = positions.to_dtype(DType::F32)?.reshape(((), 1))?;
        let freqs = pos_f.matmul(&self.inv_freq)?;
        let cos = freqs.cos()?.to_dtype(q.dtype())?;
        let sin = freqs.sin()?.to_dtype(q.dtype())?;
        layers::apply_rotary_preselected_qk(q, k, &cos, &sin, self.is_gpt_neox)
    }
}

struct MiniMaxM3Indexer {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    q_norm: NormLayer,
    k_norm: NormLayer,
    params: IndexerParams,
    aux_layer_idx: usize,
    rotary_emb: Arc<MiniMaxM3Rotary>,
    eager_keys: Mutex<Option<Tensor>>,
}

impl MiniMaxM3Indexer {
    fn load(
        cfg: &TextConfig,
        aux_layer_idx: usize,
        vb_attn: ShardedVarBuilder,
        vb_norm: ShardedVarBuilder,
        rotary_emb: Arc<MiniMaxM3Rotary>,
    ) -> Result<Self> {
        let params = cfg.indexer_params();
        let q = &cfg.quantization_config;
        let q_proj = ReplicatedLayer::new(
            cfg.hidden_size,
            params.num_heads * params.head_dim,
            q,
            false,
            vb_attn.pp("index_q_proj"),
        )?;
        let k_proj = ReplicatedLayer::new(
            cfg.hidden_size,
            params.head_dim,
            q,
            false,
            vb_attn.pp("index_k_proj"),
        )?;
        let q_norm = NormLayer::load(
            params.head_dim,
            cfg.rms_norm_eps,
            cfg.use_gemma_norm,
            vb_norm.pp("index_q_norm"),
        )?;
        let k_norm = NormLayer::load(
            params.head_dim,
            cfg.rms_norm_eps,
            cfg.use_gemma_norm,
            vb_norm.pp("index_k_norm"),
        )?;
        Ok(Self {
            q_proj,
            k_proj,
            q_norm,
            k_norm,
            params,
            aux_layer_idx,
            rotary_emb,
            eager_keys: Mutex::new(None),
        })
    }

    fn project_and_rotate(
        &self,
        x: &Tensor,
        positions: &Tensor,
        max_pos: usize,
    ) -> Result<(Tensor, Tensor)> {
        let (b, t, _) = x.dims3()?;
        let (h, d) = (self.params.num_heads, self.params.head_dim);
        let iq = self
            .q_norm
            .forward(&self.q_proj.forward(x)?.reshape((b, t, h, d))?)?
            .transpose(1, 2)?
            .contiguous()?;
        let ik = self
            .k_norm
            .forward(&self.k_proj.forward(x)?.reshape((b, t, 1, d))?)?
            .transpose(1, 2)?
            .contiguous()?;
        self.rotary_emb.forward(&iq, &ik, positions, max_pos)
    }

    fn update_eager(&self, ik_b1td: &Tensor, cached_len: usize) -> Result<Tensor> {
        let ik_seq = ik_b1td.squeeze(1)?;
        let mut guard = self
            .eager_keys
            .lock()
            .map_err(|_| inference_tensor::Error::msg("MiniMax-M3 indexer cache lock poisoned"))?;
        let full = if cached_len == 0 {
            ik_seq.clone()
        } else {
            let prev = guard.as_ref().ok_or_else(|| {
                inference_tensor::Error::msg("MiniMax-M3 eager indexer cache missing history")
            })?;
            let prev = if prev.dim(1)? == cached_len {
                prev.clone()
            } else {
                prev.narrow(1, 0, cached_len)?
            };
            Tensor::cat(&[&prev, &ik_seq], 1)?
        };
        *guard = Some(full.clone());
        Ok(full)
    }

    /// Returns selected block indices per `(index_head, query)` when `num_blocks > topk_blocks`.
    fn select_blocks_seq(
        &self,
        iq_h_q_d: &Tensor,
        ik_t_d: &Tensor,
        offset: usize,
    ) -> Result<Option<Vec<Vec<Vec<usize>>>>> {
        let (h, q_len, d) = iq_h_q_d.dims3()?;
        let total_len = ik_t_d.dim(0)?;
        let blk = self.params.block_size;
        let num_blocks = total_len.div_ceil(blk);
        if num_blocks <= self.params.topk_blocks {
            return Ok(None);
        }
        let scores = iq_h_q_d
            .to_dtype(DType::F32)?
            .reshape((h * q_len, d))?
            .matmul(&ik_t_d.to_dtype(DType::F32)?.t()?.contiguous()?)?
            .reshape((h, q_len, total_len))?;
        let scores_vec = scores.to_vec3::<f32>()?;
        let topk = self.params.topk_blocks.min(num_blocks);
        let mut selected = vec![Vec::with_capacity(q_len); h];
        for (hi, h_rows) in scores_vec.iter().enumerate() {
            for (r, row) in h_rows.iter().enumerate() {
                let q_pos = offset + r;
                let q_block = q_pos / blk;
                let mut block_scores = vec![f32::NEG_INFINITY; num_blocks];
                for (bi, bs) in block_scores.iter_mut().enumerate() {
                    let start = bi * blk;
                    let end = (start + blk).min(total_len).min(q_pos + 1);
                    if start >= end {
                        continue;
                    }
                    let mut mx = f32::NEG_INFINITY;
                    for &s in &row[start..end] {
                        if s > mx {
                            mx = s;
                        }
                    }
                    *bs = mx;
                }
                for l in 0..self.params.local_blocks {
                    if q_block >= l {
                        block_scores[q_block - l] = f32::INFINITY;
                    }
                }
                for slot in block_scores
                    .iter_mut()
                    .take(self.params.init_block.min(q_block + 1))
                {
                    *slot = f32::INFINITY;
                }
                let mut order: Vec<(usize, f32)> = block_scores
                    .into_iter()
                    .enumerate()
                    .filter(|&(_, s)| s > f32::NEG_INFINITY)
                    .collect();
                order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let mut kept: Vec<usize> = order.into_iter().take(topk).map(|(bi, _)| bi).collect();
                kept.sort_unstable();
                selected[hi].push(kept);
            }
        }
        Ok(Some(selected))
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        self.q_norm.add_residual(&uvb.pp("index_q_norm"));
        self.k_norm.add_residual(&uvb.pp("index_k_norm"));
    }
}

struct Attention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    q_norm: NormLayer,
    k_norm: NormLayer,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_emb: Arc<MiniMaxM3Rotary>,
    paged_attn: Option<PagedAttention>,
    sdpa_params: SdpaParams,
    indexer: Option<MiniMaxM3Indexer>,
}

impl Attention {
    #[allow(clippy::too_many_arguments)]
    fn load(
        cfg: &TextConfig,
        aux_layer_idx: Option<usize>,
        vb_attn: ShardedVarBuilder,
        vb_norm: ShardedVarBuilder,
        rotary_emb: Arc<MiniMaxM3Rotary>,
        paged_attn: Option<PagedAttention>,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Self> {
        let head_dim = cfg.head_dim();
        let q = &cfg.quantization_config;
        let q_proj = ColumnParallelLayer::new(
            cfg.hidden_size,
            cfg.num_attention_heads * head_dim,
            q,
            false,
            comm,
            vb_attn.pp("q_proj"),
        )?;
        let kv_shard = inference_quant::compute_kv_shard(cfg.num_key_value_heads, head_dim, comm)?;
        let k_proj = ColumnParallelLayer::new_with_shard(
            cfg.hidden_size,
            cfg.num_key_value_heads * head_dim,
            q,
            false,
            comm,
            kv_shard,
            vb_attn.pp("k_proj"),
        )?;
        let v_proj = ColumnParallelLayer::new_with_shard(
            cfg.hidden_size,
            cfg.num_key_value_heads * head_dim,
            q,
            false,
            comm,
            kv_shard,
            vb_attn.pp("v_proj"),
        )?;
        let o_proj = RowParallelLayer::new(
            cfg.num_attention_heads * head_dim,
            cfg.hidden_size,
            q,
            false,
            comm,
            vb_attn.pp("o_proj"),
        )?;
        let q_norm = NormLayer::load(
            head_dim,
            cfg.rms_norm_eps,
            cfg.use_gemma_norm,
            vb_norm.pp("q_norm"),
        )?;
        let k_norm = NormLayer::load(
            head_dim,
            cfg.rms_norm_eps,
            cfg.use_gemma_norm,
            vb_norm.pp("k_norm"),
        )?;
        let indexer = aux_layer_idx
            .map(|aux_idx| {
                MiniMaxM3Indexer::load(
                    cfg,
                    aux_idx,
                    vb_attn.clone(),
                    vb_norm.clone(),
                    rotary_emb.clone(),
                )
            })
            .transpose()?;
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads: cfg.num_attention_heads / comm.world_size(),
            num_kv_heads: (cfg.num_key_value_heads / comm.world_size()).max(1),
            head_dim,
            rotary_emb,
            paged_attn,
            sdpa_params: SdpaParams {
                n_kv_groups: inference_quant::compute_n_kv_groups(
                    cfg.num_key_value_heads,
                    cfg.num_attention_heads,
                    comm,
                )?,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: None,
                sinks: None,
                chunk: None,
            },
            indexer,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn sparse_attend_seq(
        &self,
        q_b: &Tensor,       // [H, q_len, D]
        k_seq_thd: &Tensor, // [total_len, H_kv, D]
        v_seq_thd: &Tensor, // [total_len, H_kv, D]
        selected: &[Vec<Vec<usize>>],
        blk: usize,
        offset: usize,
        dtype: DType,
    ) -> Result<Tensor> {
        let (_, q_len, head_dim) = q_b.dims3()?;
        let total_len = k_seq_thd.dim(0)?;
        let n_idx_heads = selected.len();
        let q_per_idx = self.num_heads / n_idx_heads;
        let q_per_kv = self.num_heads / self.num_kv_heads;
        let device = q_b.device();

        if q_len == 1 {
            // Decode path: gather only kept blocks per indexer head group.
            let mut group_outs = Vec::with_capacity(n_idx_heads);
            for (hi, h_sel) in selected.iter().enumerate() {
                let mut positions = Vec::new();
                for &bi in &h_sel[0] {
                    let start = bi * blk;
                    let end = (start + blk).min(total_len).min(offset + 1);
                    for p in start..end {
                        positions.push(p as u32);
                    }
                }
                let kept_len = positions.len();
                let pos_t =
                    Tensor::from_vec(positions, (kept_len,), &Device::Cpu)?.to_device(device)?;
                let q_g = q_b.narrow(0, hi * q_per_idx, q_per_idx)?.unsqueeze(0)?;
                let kv_start = (hi * q_per_idx) / q_per_kv;
                let kv_count = (q_per_idx / q_per_kv).max(1);
                let k_g = k_seq_thd
                    .index_select(&pos_t, 0)?
                    .narrow(1, kv_start, kv_count)?
                    .transpose(0, 1)?
                    .contiguous()?
                    .unsqueeze(0)?;
                let v_g = v_seq_thd
                    .index_select(&pos_t, 0)?
                    .narrow(1, kv_start, kv_count)?
                    .transpose(0, 1)?
                    .contiguous()?
                    .unsqueeze(0)?;
                let g_params = SdpaParams {
                    n_kv_groups: (q_per_idx / kv_count).max(1),
                    softcap: None,
                    softmax_scale: self.sdpa_params.softmax_scale,
                    sliding_window: None,
                    sinks: None,
                    chunk: None,
                };
                let o_g =
                    Sdpa.run_attention(&q_g, &k_g, &v_g, &AttentionMask::None, None, &g_params)?;
                group_outs.push(o_g);
            }
            let refs: Vec<&Tensor> = group_outs.iter().collect();
            return Tensor::cat(&refs, 1)?.reshape((1, self.num_heads * head_dim));
        }

        // Prefill path: additive block-sparse causal mask over [1, H, q_len, total_len].
        let mut mask = vec![f32::NEG_INFINITY; self.num_heads * q_len * total_len];
        for (hi, h_sel) in selected.iter().enumerate() {
            for (r, kept_blocks) in h_sel.iter().enumerate() {
                let q_pos = offset + r;
                for &bi in kept_blocks {
                    let start = bi * blk;
                    let end = (start + blk).min(total_len).min(q_pos + 1);
                    for qh in hi * q_per_idx..(hi + 1) * q_per_idx {
                        let base = (qh * q_len + r) * total_len;
                        for slot in &mut mask[base + start..base + end] {
                            *slot = 0.0;
                        }
                    }
                }
            }
        }
        let mask_t = Tensor::from_vec(mask, (1, self.num_heads, q_len, total_len), &Device::Cpu)?
            .to_device(device)?
            .to_dtype(dtype)?;
        let q_4d = q_b.unsqueeze(0)?;
        let k_4d = k_seq_thd.transpose(0, 1)?.contiguous()?.unsqueeze(0)?;
        let v_4d = v_seq_thd.transpose(0, 1)?.contiguous()?.unsqueeze(0)?;
        let y = Sdpa.run_attention(
            &q_4d,
            &k_4d,
            &v_4d,
            &AttentionMask::Custom(mask_t),
            None,
            &self.sdpa_params,
        )?;
        y.transpose(1, 2)?
            .contiguous()?
            .reshape((q_len, self.num_heads * head_dim))
    }

    fn forward(
        &self,
        x: &Tensor,
        attention_mask: &AttentionMask,
        kv_cache: &mut KvCache,
        ctx: &mut ModelForwardContext<'_>,
        layer_idx: usize,
    ) -> Result<Tensor> {
        let (b_sz, seq_len, _) = x.dims3()?;
        let (q_raw, k_raw, v_raw) =
            crate::ops::qkv_projections(x, &*self.q_proj, &*self.k_proj, &*self.v_proj)?;
        let q_normed = self
            .q_norm
            .forward(&q_raw.reshape((b_sz, seq_len, self.num_heads, self.head_dim))?)?
            .transpose(1, 2)?
            .contiguous()?;
        let k_normed = self
            .k_norm
            .forward(&k_raw.reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?)?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v_raw
            .reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let offsets = ctx.seqlen_offsets().to_vec();
        let max_pos = offsets.iter().copied().max().unwrap_or(0) + seq_len;
        let rope_positions = ctx
            .text_positions(q_normed.device(), q_normed.dim(2)?)?
            .ok_or_else(|| inference_tensor::Error::msg("missing RoPE positions"))?
            .clone();
        let (q, k) = self
            .rotary_emb
            .forward(&q_normed, &k_normed, &rope_positions, max_pos)?;

        if let Some(indexer) = &self.indexer {
            let (iq, ik) =
                indexer.project_and_rotate(&x.contiguous()?, &rope_positions, max_pos)?;
            if let Some(paged_attn) = &self.paged_attn
                && let Some(((key_cache, value_cache), input_metadata)) = ctx.paged_layer(layer_idx)
            {
                let (key_cache, value_cache) = (key_cache.clone(), value_cache.clone());
                let input_metadata = input_metadata.clone();
                let slot_mapping = input_metadata
                    .slot_mappings
                    .get(&k.device().location())
                    .ok_or_else(|| inference_tensor::Error::msg("MiniMax-M3 missing slot_mapping"))?
                    .clone();
                let (aux_k, aux_v) = ctx
                    .paged_layer(indexer.aux_layer_idx)
                    .map(|((ak, av), _)| (ak.clone(), av.clone()))
                    .ok_or_else(|| {
                        inference_tensor::Error::msg(format!(
                            "MiniMax-M3 missing auxiliary KV layer {}",
                            indexer.aux_layer_idx
                        ))
                    })?;
                paged_attn.write_rows(&ik, &ik, &aux_k, &aux_v, &slot_mapping)?;
                let batch = DsaIndexer::paged_batch_layout(
                    b_sz,
                    seq_len,
                    &offsets,
                    k.device(),
                    &input_metadata,
                )?;
                let mut selections = Vec::with_capacity(b_sz);
                let mut any_sparse = false;
                for b in 0..b_sz {
                    let cached_len = batch.cached_lens[b];
                    let total_len = cached_len + batch.cur_lens[b];
                    let ik_seq = if cached_len == 0 {
                        ik.narrow(0, b, 1)?.squeeze(0)?.squeeze(0)?.contiguous()?
                    } else {
                        gather_paged_indexer_keys_raw(
                            &aux_k,
                            &aux_v,
                            &batch,
                            b,
                            total_len,
                            indexer.params.head_dim,
                        )?
                    };
                    let iq_b = iq.narrow(0, b, 1)?.squeeze(0)?.contiguous()?;
                    let sel = indexer.select_blocks_seq(&iq_b, &ik_seq, cached_len)?;
                    any_sparse |= sel.is_some();
                    selections.push((cached_len, total_len, sel));
                }
                if !any_sparse {
                    let y = paged_attn.forward(
                        &q,
                        &k,
                        &v,
                        attention_mask,
                        Some(key_cache),
                        Some(value_cache),
                        &input_metadata,
                        &self.sdpa_params,
                        Some(ctx.flash_params()),
                    )?;
                    let y = if !matches!(attention_mask, AttentionMask::None) {
                        y.transpose(1, 2)?
                            .contiguous()?
                            .reshape((b_sz, seq_len, ()))?
                    } else {
                        y.reshape((b_sz, seq_len, ()))?
                    };
                    return self.o_proj.forward(&y);
                }
                paged_attn.write_rows(&k, &v, &key_cache, &value_cache, &slot_mapping)?;
                let mut seq_outs = Vec::with_capacity(b_sz);
                for (b, (cached_len, total_len, sel)) in selections.into_iter().enumerate() {
                    let q_b = q.narrow(0, b, 1)?.squeeze(0)?.contiguous()?;
                    let (k_thd, v_thd) = if cached_len == 0 {
                        (
                            k.narrow(0, b, 1)?
                                .squeeze(0)?
                                .transpose(0, 1)?
                                .contiguous()?,
                            v.narrow(0, b, 1)?
                                .squeeze(0)?
                                .transpose(0, 1)?
                                .contiguous()?,
                        )
                    } else {
                        gather_standard_paged_kv(
                            &key_cache,
                            &value_cache,
                            &batch,
                            b,
                            total_len,
                            self.head_dim,
                        )?
                    };
                    let out_b = if let Some(selected) = sel {
                        self.sparse_attend_seq(
                            &q_b,
                            &k_thd,
                            &v_thd,
                            &selected,
                            indexer.params.block_size,
                            cached_len,
                            q.dtype(),
                        )?
                    } else {
                        let k_4d = k_thd.transpose(0, 1)?.contiguous()?.unsqueeze(0)?;
                        let v_4d = v_thd.transpose(0, 1)?.contiguous()?.unsqueeze(0)?;
                        let y = Sdpa.run_attention(
                            &q_b.unsqueeze(0)?,
                            &k_4d,
                            &v_4d,
                            attention_mask,
                            None,
                            &self.sdpa_params,
                        )?;
                        y.transpose(1, 2)?
                            .contiguous()?
                            .reshape((seq_len, self.num_heads * self.head_dim))?
                    };
                    seq_outs.push(out_b.unsqueeze(0)?);
                }
                let refs: Vec<&Tensor> = seq_outs.iter().collect();
                let y = if seq_outs.len() == 1 {
                    seq_outs.pop().expect("non-empty")
                } else {
                    Tensor::cat(&refs, 0)?
                };
                return self.o_proj.forward(&y);
            }

            // Eager path with indexer.
            let cached_len = kv_cache.current_seq_len();
            let ik_all = indexer.update_eager(&ik, cached_len)?;
            let (k_all, v_all) = kv_cache.append(&k, &v)?;
            let mut selections = Vec::with_capacity(b_sz);
            let mut any_sparse = false;
            for b in 0..b_sz {
                let iq_b = iq.narrow(0, b, 1)?.squeeze(0)?.contiguous()?;
                let ik_b = ik_all.narrow(0, b, 1)?.squeeze(0)?.contiguous()?;
                let sel = indexer.select_blocks_seq(&iq_b, &ik_b, cached_len)?;
                any_sparse |= sel.is_some();
                selections.push(sel);
            }
            if !any_sparse {
                let y = Sdpa.run_attention(
                    &q,
                    &k_all,
                    &v_all,
                    attention_mask,
                    Some(ctx.flash_params()),
                    &self.sdpa_params,
                )?;
                let y = if !matches!(attention_mask, AttentionMask::None) {
                    y.transpose(1, 2)?
                        .contiguous()?
                        .reshape((b_sz, seq_len, ()))?
                } else {
                    y.reshape((b_sz, seq_len, ()))?
                };
                return self.o_proj.forward(&y);
            }
            let mut seq_outs = Vec::with_capacity(b_sz);
            for (b, sel) in selections.into_iter().enumerate() {
                let q_b = q.narrow(0, b, 1)?.squeeze(0)?.contiguous()?;
                let k_thd = k_all
                    .narrow(0, b, 1)?
                    .squeeze(0)?
                    .transpose(0, 1)?
                    .contiguous()?;
                let v_thd = v_all
                    .narrow(0, b, 1)?
                    .squeeze(0)?
                    .transpose(0, 1)?
                    .contiguous()?;
                let out_b = if let Some(selected) = sel {
                    self.sparse_attend_seq(
                        &q_b,
                        &k_thd,
                        &v_thd,
                        &selected,
                        indexer.params.block_size,
                        cached_len,
                        q.dtype(),
                    )?
                } else {
                    let y = Sdpa.run_attention(
                        &q_b.unsqueeze(0)?,
                        &k_all.narrow(0, b, 1)?,
                        &v_all.narrow(0, b, 1)?,
                        attention_mask,
                        None,
                        &self.sdpa_params,
                    )?;
                    y.transpose(1, 2)?
                        .contiguous()?
                        .reshape((seq_len, self.num_heads * self.head_dim))?
                };
                seq_outs.push(out_b.unsqueeze(0)?);
            }
            let refs: Vec<&Tensor> = seq_outs.iter().collect();
            let y = if seq_outs.len() == 1 {
                seq_outs.pop().expect("non-empty")
            } else {
                Tensor::cat(&refs, 0)?
            };
            return self.o_proj.forward(&y);
        }

        // Dense attention layer.
        let y = match &self.paged_attn {
            Some(paged_attn) => match ctx.paged_layer(layer_idx) {
                Some(((key_cache, value_cache), input_metadata)) => paged_attn.forward(
                    &q,
                    &k,
                    &v,
                    attention_mask,
                    Some(key_cache),
                    Some(value_cache),
                    input_metadata,
                    &self.sdpa_params,
                    Some(ctx.flash_params()),
                )?,
                None => {
                    let input_metadata = PagedAttentionInputMetadata::dummy(q.device())?;
                    paged_attn.forward(
                        &q,
                        &k,
                        &v,
                        attention_mask,
                        None,
                        None,
                        &input_metadata,
                        &self.sdpa_params,
                        Some(ctx.flash_params()),
                    )?
                }
            },
            None => {
                let (k, v) = kv_cache.append(&k, &v)?;
                Sdpa.run_attention(
                    &q,
                    &k,
                    &v,
                    attention_mask,
                    Some(ctx.flash_params()),
                    &self.sdpa_params,
                )?
            }
        };
        let y = if !matches!(attention_mask, AttentionMask::None) {
            y.transpose(1, 2)?
                .contiguous()?
                .reshape((b_sz, seq_len, ()))?
        } else {
            y.reshape((b_sz, seq_len, ()))?
        };
        self.o_proj.forward(&y)
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        self.q_norm.add_residual(&uvb.pp("q_norm"));
        self.k_norm.add_residual(&uvb.pp("k_norm"));
        if let Some(indexer) = &self.indexer {
            indexer.add_residual(uvb);
        }
    }
}

struct SparseMoeBlock {
    gate: inference_tensor::nn::Linear,
    bias: Tensor,
    experts: MoEExperts,
    shared_experts: Option<Mlp>,
    top_k: usize,
    routed_scaling_factor: f32,
}

impl SparseMoeBlock {
    fn load(
        cfg: &TextConfig,
        vb_moe: ShardedVarBuilder,
        device: &Device,
        comm: &Arc<inference_quant::Comm>,
        loading_isq: bool,
    ) -> Result<Self> {
        let gate = layers::linear_no_bias(
            cfg.hidden_size,
            cfg.num_local_experts,
            vb_moe
                .pp(ROUTER)
                .set_device(device.clone())
                .set_dtype(DType::F32),
        )?;
        let bias = vb_moe
            .clone()
            .set_device(device.clone())
            .get_with_hints_dtype(
                cfg.num_local_experts,
                SELECTION_BIAS,
                Default::default(),
                DType::F32,
            )?
            .reshape((1, cfg.num_local_experts))?;
        let act = cfg.activation();
        let experts = MoEExperts::new(
            &MoEExpertsConfig {
                num_experts: cfg.num_local_experts,
                num_experts_per_tok: cfg.num_experts_per_tok,
                hidden_size: cfg.hidden_size,
                moe_intermediate_size: cfg.intermediate_size,
                expert_proj_names: ExpertProjNames::MIXTRAL,
                gated: true,
            },
            vb_moe.clone(),
            device.clone(),
            comm,
            loading_isq,
            &cfg.quantization_config,
            act,
        )?;
        let shared_inter = cfg.shared_intermediate_size();
        let shared_experts = (shared_inter > 0)
            .then(|| {
                Mlp::new(
                    vb_moe.pp(SHARED_EXPERTS),
                    cfg.hidden_size,
                    shared_inter,
                    &cfg.quantization_config,
                    act,
                    comm,
                )
            })
            .transpose()?;
        Ok(Self {
            gate,
            bias,
            experts,
            shared_experts,
            top_k: cfg.num_experts_per_tok,
            routed_scaling_factor: cfg.routed_scaling_factor as f32,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b_size, seq_len, hidden) = xs.dims3()?;
        let xs_flat = xs.reshape(((), hidden))?;
        let logits = inference_tensor::vulkan::exact_f32_products(|| {
            self.gate.forward(&xs_flat.to_dtype(DType::F32)?)
        })?;
        let topk = crate::ops::moe_router_topk(
            &logits,
            MoeRouterTopKConfig {
                top_k: self.top_k,
                score_function: MoeRouterScoreFunction::Sigmoid,
                selected_weight: MoeRouterSelectedWeight::Score,
                renormalize: true,
                norm_min: SIGMOID_NORM_MIN,
                output_scale: self.routed_scaling_factor,
                logit_clip: None,
            },
            Some(&self.bias),
            None,
        )?;
        let Some(shared) = &self.shared_experts else {
            return self
                .experts
                .forward(xs, topk.values, &topk.indices)?
                .reshape((b_size, seq_len, hidden))?
                .to_dtype(xs.dtype());
        };
        let (routed, shared_out) =
            self.experts
                .forward_overlapping(xs, topk.values, &topk.indices, &mut || shared.forward(xs))?;
        routed
            .reshape((b_size, seq_len, hidden))?
            .to_dtype(xs.dtype())?
            + shared_out
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp(ROUTER).add(&self.gate);
        uvb.add_tensor(
            SELECTION_BIAS,
            self.bias.flatten_all().expect("contiguous selection bias"),
        );
    }
}

enum FeedForward {
    Dense(Mlp),
    Moe(SparseMoeBlock),
}

impl FeedForward {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(mlp) => mlp.forward(xs),
            Self::Moe(moe) => moe.forward(xs),
        }
    }
}

struct DecoderLayer {
    input_layernorm: NormLayer,
    post_attention_layernorm: NormLayer,
    self_attn: Attention,
    ffn: FeedForward,
    ffn_name: &'static str,
}

pub struct Model {
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<DecoderLayer>,
    norm: NormLayer,
    lm_head: Arc<dyn QuantMethod>,
    cache: EitherCache,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
    device: Device,
    dtype: DType,
    cfg: ModelConfigMetadata,
    auxiliary_paged_layers: Option<AuxiliaryPagedLayers>,
    max_seq_len: usize,
    prefix: &'static str,
}

impl Model {
    pub fn new(
        cfg: &Config,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let text = cfg.text();
        text.validate()?;
        let (prefix, vb_root, vb_m) = if vb
            .pp("language_model")
            .pp("model")
            .contains_tensor("norm.weight")
        {
            let root = vb.pp("language_model");
            ("language_model", root.clone(), root.pp("model"))
        } else {
            ("", vb.clone(), vb.pp("model"))
        };
        let mapper = normal_loading_metadata.mapper;
        let loading_isq = normal_loading_metadata.loading_isq;
        let real_device = normal_loading_metadata.real_device.clone();
        let dtype = vb.dtype();
        let head_dim = text.head_dim();
        let rotary_dim = text.effective_rotary_dim();
        let theta = text.effective_rope_theta() as f32;

        let embed_tokens = embedding_with_legacy_tied_uqff(
            text.vocab_size,
            text.hidden_size,
            mapper.set_nm_device(vb_m.pp("embed_tokens"), false),
            text.tie_word_embeddings
                .then(|| mapper.set_nm_device(vb_root.pp("lm_head"), false)),
            &text.quantization_config,
        )?;
        let lm_head = if text.tie_word_embeddings {
            embed_tokens.clone()
        } else {
            ReplicatedLayer::new(
                text.hidden_size,
                text.vocab_size,
                &text.quantization_config,
                false,
                mapper.set_nm_device(vb_root.pp("lm_head"), loading_isq),
            )?
        };
        let norm = NormLayer::load(
            text.hidden_size,
            text.rms_norm_eps,
            text.use_gemma_norm,
            mapper.set_nm_device(vb_m.pp("norm"), false),
        )?;

        let mut ropes = HashMap::new();
        for layer_idx in 0..text.num_hidden_layers {
            let device = mapper.device_for(layer_idx, false).unwrap_or(&real_device);
            if let std::collections::hash_map::Entry::Vacant(entry) = ropes.entry(device.location())
            {
                entry.insert(Arc::new(MiniMaxM3Rotary::new(
                    theta,
                    rotary_dim,
                    text.max_position_embeddings,
                    device,
                    is_gptx,
                    dtype,
                )?));
            }
        }

        let mut next_aux = text.num_hidden_layers;
        let aux_indices: Vec<Option<usize>> = (0..text.num_hidden_layers)
            .map(|layer| {
                if text.is_sparse_layer(layer) {
                    let idx = next_aux;
                    next_aux += 1;
                    Some(idx)
                } else {
                    None
                }
            })
            .collect();

        let vb_l = vb_m.pp("layers");
        let layers = NiceProgressBar::<_, 'b'>(
            0..text.num_hidden_layers,
            "Loading repeating layers",
            &normal_loading_metadata.multi_progress,
        )
        .par_iter_if_isq(|layer_idx| {
            let vb_layer = vb_l.pp(layer_idx);
            let device = mapper
                .device_for(layer_idx, false)
                .unwrap_or(&real_device)
                .clone();
            let comm = mapper.get_comm_for(layer_idx)?;
            let vb_norms = mapper.set_device(layer_idx, vb_layer.clone(), false);
            let input_layernorm = NormLayer::load(
                text.hidden_size,
                text.rms_norm_eps,
                text.use_gemma_norm,
                vb_norms.pp("input_layernorm"),
            )?;
            let post_attention_layernorm = NormLayer::load(
                text.hidden_size,
                text.rms_norm_eps,
                text.use_gemma_norm,
                vb_norms.pp("post_attention_layernorm"),
            )?;
            let rotary = ropes
                .get(&device.location())
                .expect("rope built for every layer device")
                .clone();
            let paged_attn = match attention_mechanism {
                AttentionImplementation::Eager => None,
                AttentionImplementation::PagedAttention => {
                    Some(PagedAttention::new(head_dim, &device, None)?)
                }
            };
            let self_attn = Attention::load(
                text,
                aux_indices[layer_idx],
                mapper.set_device(layer_idx, vb_layer.pp("self_attn"), loading_isq),
                vb_norms.pp("self_attn"),
                rotary,
                paged_attn,
                &comm,
            )?;
            let (ffn, ffn_name) = if text.is_moe_layer(layer_idx) {
                (
                    FeedForward::Moe(SparseMoeBlock::load(
                        text,
                        mapper.set_device(layer_idx, vb_layer.pp(MOE_MODULE), loading_isq),
                        &device,
                        &comm,
                        loading_isq,
                    )?),
                    MOE_MODULE,
                )
            } else {
                (
                    FeedForward::Dense(Mlp::new(
                        mapper.set_device(layer_idx, vb_layer.pp(MLP_MODULE), loading_isq),
                        text.hidden_size,
                        text.dense_intermediate_size(),
                        &text.quantization_config,
                        text.activation(),
                        &comm,
                    )?),
                    MLP_MODULE,
                )
            };
            Ok(DecoderLayer {
                input_layernorm,
                post_attention_layernorm,
                self_attn,
                ffn,
                ffn_name,
            })
        })?;

        let cache = NormalCache::new(text.num_hidden_layers, text.max_position_embeddings);
        let world_size = mapper.get_comm_for(0)?.world_size();
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            cache: EitherCache::Normal(cache),
            mapper,
            device: real_device,
            dtype,
            cfg: ModelConfigMetadata {
                max_seq_len: text.max_position_embeddings,
                num_layers: text.num_hidden_layers,
                hidden_size: text.hidden_size,
                num_kv_heads: (text.num_key_value_heads / world_size).max(1),
                num_attn_heads: text.num_attention_heads / world_size,
                sliding_window: None,
                k_head_dim: head_dim,
                v_head_dim: head_dim,
                kv_cache_layout: KvCacheLayout::Standard,
            },
            auxiliary_paged_layers: text.auxiliary_paged_layers(),
            max_seq_len: text.max_position_embeddings,
            prefix,
        })
    }

    pub fn embed(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.embed_tokens.embedding_forward(input_ids, self.dtype)
    }

    pub fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        self.forward_embeds(input_ids, self.embed(input_ids)?, ctx)
    }

    pub fn forward_embeds(
        &self,
        input_ids: &Tensor,
        input_embeds: Tensor,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let mut x = input_embeds;
        let mut cache = self.cache.normal();
        let mask = if ctx.is_paged() {
            CausalMasker.make_causal_mask(
                input_ids,
                &ForwardMaskCache::Paged(ctx.seqlen_offsets()),
                x.dtype(),
                &CausalMaskConfig::default(),
            )?
        } else {
            CausalMasker.make_causal_mask(
                input_ids,
                &cache.0 as &dyn PastKvLenCache,
                x.dtype(),
                &CausalMaskConfig::default(),
            )?
        };
        let mask = DeviceMappedMask::new(mask, &*self.mapper)?;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            x = self.mapper.map(x, layer_idx)?;
            let xn = layer.input_layernorm.forward(&x)?;
            let attn_out = layer.self_attn.forward(
                &xn,
                &mask.get(xn.device()),
                &mut cache.0[layer_idx],
                ctx,
                layer_idx,
            )?;
            let x_attn = (x + attn_out)?;
            let ffn_out = layer
                .ffn
                .forward(&layer.post_attention_layernorm.forward(&x_attn)?)?;
            x = (x_attn + ffn_out)?;
        }
        let x = self.mapper.cast_nm_device(&x, false)?;
        let x = self.norm.forward(&x)?;
        let x = ctx.logits(&x)?;
        ctx.lm_head(&*self.lm_head, &x)
    }
}

impl IsqModel for Model {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_m = if self.prefix.is_empty() {
            uvb.pp("model")
        } else {
            uvb.pp(self.prefix).pp("model")
        };
        uvb_m.pp("embed_tokens").add(&self.embed_tokens);
        self.norm.add_residual(&uvb_m.pp("norm"));
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let uvb_l = uvb_m.pp("layers").pp(layer_idx);
            layer
                .input_layernorm
                .add_residual(&uvb_l.pp("input_layernorm"));
            layer
                .post_attention_layernorm
                .add_residual(&uvb_l.pp("post_attention_layernorm"));
            layer.self_attn.add_residual(&uvb_l.pp("self_attn"));
            if let FeedForward::Moe(moe) = &layer.ffn {
                moe.add_residual(&uvb_l.pp(layer.ffn_name));
            }
        }
        uvb.to_safetensors()
    }
}

impl crate::speculative::SpeculativeTargetMixin for Model {}

impl NormalModel for Model {
    fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        self.forward(input_ids, ctx)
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

    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        let base: Arc<dyn ModelConfigLike + Send + Sync> = Arc::new(self.cfg.clone());
        match self.auxiliary_paged_layers {
            Some(auxiliary) => Arc::new(AuxiliaryPagedKvCacheConfig::new(base, auxiliary)),
            None => base,
        }
    }
}

impl crate::amoe::AnyMoeBaseModelMixin for Model {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_deserializes_flat_and_nested_text_config() {
        let flat_json = r#"{
            "vocab_size": 128,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_local_experts": 4,
            "num_experts_per_tok": 2
        }"#;
        let flat = Config::from_json(flat_json).expect("flat config should parse");
        assert!(flat.text_config.is_none());
        assert_eq!(flat.text().vocab_size, 128);
        assert_eq!(flat.text().hidden_size, 32);
        assert!(!flat.text().tie_word_embeddings);

        let nested_json = r#"{
            "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
            "tie_word_embeddings": true,
            "text_config": {
                "vocab_size": 256,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "num_local_experts": 8,
                "num_experts_per_tok": 2
            }
        }"#;
        let nested = Config::from_json(nested_json).expect("nested text_config should parse");
        assert!(nested.text_config.is_some());
        assert_eq!(nested.text().vocab_size, 256);
        assert_eq!(nested.text().hidden_size, 64);
        assert!(nested.text().tie_word_embeddings);
    }
}
