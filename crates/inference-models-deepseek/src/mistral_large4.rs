//! Mistral Large 4 (`MistralLarge4ForConditionalGeneration` / `mistral-large4`):
//! MLA (no `q_lora_rank`), DSA lightning indexer (`full`/`shared` with `q_input_norm` and `k_norm`
//! LayerNorms), SSMax scaling (`s * log(pos + 1) + b`) on both attention and indexer, LeRoPE
//! (`lerope.alpha` / `rope_freqs`), per-layer NoPE (`nope` / `rope_pattern`), KV sharing
//! (`kv_sharing` / `kv_source_map`), softmax-routed SwiGLU MoE + shared expert, and final logit
//! softcapping (`softmax_tanh_gating`).
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::collections::HashMap;
use std::sync::Arc;

use inference_quant::{QuantMethod, QuantizedConfig, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, DeviceLocation, IndexOp, Module, Result, Tensor};

use crate::amoe::{AnyMoeBaseModelMixin, AnyMoeLoraTarget, MlpLayer};
use crate::attention::AttentionMask;
use crate::device_map::{DeviceMappedMask, DeviceMapper};
use crate::dsa::{DsaIndexer, DsaPagedBatch};
use crate::kv_cache::{EitherCache, KvCache, NormalCache};
use crate::layers::{
    Activation, CausalMaskConfig, CausalMasker, DeepSeekV2RopeScaling, RmsNorm, ScaledRopeType,
    embedding,
};
use crate::mla::MlaKvBProjection;
use crate::model::{
    BlockDiffusionMixin, IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel,
};
use crate::moe::{
    ExpertProjNames, GroupedRouter, GroupedRouterConfig, MoEExperts, MoEExpertsConfig,
    RouterMethod, RouterRenorm, RouterScoring,
};
use crate::paged_attention::{
    AttentionImplementation, AuxiliaryPagedKvCacheConfig, AuxiliaryPagedLayers, KvCacheLayout,
    ModelConfigLike, ModelConfigMetadata, PagedAttention, PagedAttentionInputMetadata,
};
use crate::speculative::SpeculativeTargetMixin;
use crate::utils::progress::NiceProgressBar;
use crate::utils::unvarbuilder::UnVarBuilder;

fn default_rms_norm_eps() -> f64 {
    1e-5
}

fn default_indexer_norm_eps() -> f64 {
    1e-6
}

fn default_routed_scaling() -> f64 {
    1.0
}

fn default_true() -> bool {
    true
}

fn default_rope_theta() -> f32 {
    1_000_000.0
}

#[derive(inference_json::FromJson, Clone, Debug)]
pub struct MistralLarge4DsaConfig {
    pub n_heads: usize,
    pub head_dim: usize,
    pub topk: usize,
    pub sharing: Option<String>,
    #[serde(default = "default_indexer_norm_eps")]
    pub norm_eps: f64,
    pub rope_head_dim: Option<usize>,
    #[serde(default = "default_true")]
    pub match_nope: bool,
    #[serde(default = "default_true")]
    pub ssmax_scaling: bool,
}

#[derive(inference_json::FromJson, Clone, Debug)]
pub struct MistralLarge4KvSharingConfig {
    pub source_layers_str: Option<String>,
}

#[derive(inference_json::FromJson, Clone, Debug)]
pub struct MistralLarge4Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    pub rope_scaling: Option<DeepSeekV2RopeScaling>,
    pub yarn: Option<serde_json::Value>,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub dsa: MistralLarge4DsaConfig,
    pub nope: Option<String>,
    pub rope_pattern: Option<Vec<bool>>,
    pub indexer_types: Option<Vec<bool>>,
    pub kv_sharing: Option<MistralLarge4KvSharingConfig>,
    pub kv_source_map: Option<Vec<usize>>,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(alias = "num_local_experts")]
    pub n_routed_experts: Option<usize>,
    pub num_experts_per_tok: Option<usize>,
    #[serde(default = "default_one")]
    pub n_shared_experts: usize,
    #[serde(default = "default_routed_scaling")]
    pub routed_scaling_factor: f64,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(alias = "final_logit_softcapping")]
    pub softmax_tanh_gating: Option<f64>,
    #[serde(alias = "quantization")]
    pub quantization_config: Option<QuantizedConfig>,
}

fn default_one() -> usize {
    1
}

fn expand_pattern(pattern: &str, n_layers: usize) -> Vec<String> {
    let parts: Vec<&str> = pattern.split(',').map(str::trim).collect();
    (0..n_layers)
        .map(|i| parts[i % parts.len()].to_string())
        .collect()
}

impl MistralLarge4Config {
    pub fn from_json(json: &str) -> serde_json::Result<Self> {
        let raw: serde_json::Value = serde_json::from_str(json)?;
        let merged = match raw
            .get("text_config")
            .and_then(serde_json::Value::as_object)
        {
            Some(tc) => {
                let mut map = tc.clone();
                if let Some(root) = raw.as_object() {
                    for (k, v) in root {
                        if k != "text_config" && !map.contains_key(k) {
                            map.insert(k.clone(), v.clone());
                        }
                    }
                }
                serde_json::Value::Object(map)
            }
            None => raw,
        };
        let s = serde_json::to_string(&merged)?;
        inference_json::from_str(&s).map_err(serde::de::Error::custom)
    }

    pub fn q_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    pub fn layer_has_rope(&self) -> Vec<bool> {
        if let Some(pat) = &self.rope_pattern
            && pat.len() == self.num_hidden_layers
        {
            return pat.clone();
        }
        let pat = self.nope.as_deref().unwrap_or("rope");
        expand_pattern(pat, self.num_hidden_layers)
            .into_iter()
            .map(|v| v == "rope")
            .collect()
    }

    pub fn layer_indexer_full(&self) -> Vec<bool> {
        if let Some(types) = &self.indexer_types
            && types.len() == self.num_hidden_layers
        {
            return types.clone();
        }
        let pat = self.dsa.sharing.as_deref().unwrap_or("full");
        expand_pattern(pat, self.num_hidden_layers)
            .into_iter()
            .map(|v| v == "full")
            .collect()
    }

    pub fn layer_kv_source(&self) -> Vec<usize> {
        if let Some(map) = &self.kv_source_map
            && map.len() == self.num_hidden_layers
        {
            return map.clone();
        }
        if let Some(s) = self
            .kv_sharing
            .as_ref()
            .and_then(|k| k.source_layers_str.as_deref())
        {
            let parsed: Vec<usize> = s
                .split(',')
                .filter_map(|v| v.trim().parse::<usize>().ok())
                .collect();
            if parsed.len() == self.num_hidden_layers {
                return parsed;
            }
        }
        (0..self.num_hidden_layers).collect()
    }

    pub fn full_indexer_count(&self) -> usize {
        self.layer_indexer_full().into_iter().filter(|&x| x).count()
    }

    pub fn effective_rope_scaling(&self) -> Option<DeepSeekV2RopeScaling> {
        if let Some(rs) = &self.rope_scaling {
            return Some(rs.clone());
        }
        let yarn = self.yarn.as_ref()?.as_object()?;
        let factor = yarn.get("factor").and_then(|v| v.as_f64()).unwrap_or(1.0);
        if (factor - 1.0).abs() < 1e-6 {
            return None;
        }
        let orig = yarn
            .get("original_max_position_embeddings")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(self.max_position_embeddings);
        let beta_fast = yarn
            .get("beta_fast")
            .and_then(|v| v.as_f64())
            .unwrap_or(32.0) as f32;
        let beta_slow = yarn
            .get("beta_slow")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32;
        Some(DeepSeekV2RopeScaling::Yarn {
            original_max_position_embeddings: orig,
            beta_fast,
            beta_slow,
            mscale: 1.0,
            mscale_all_dim: 1.0,
            factor: factor as f32,
            scaling_type: ScaledRopeType::Yarn,
        })
    }
}

struct LeRopeTables {
    cos: Tensor,
    sin: Tensor,
    rot_dim: usize,
}

impl LeRopeTables {
    fn new(
        rot_dim: usize,
        max_pos: usize,
        theta: f32,
        scaling: Option<&DeepSeekV2RopeScaling>,
        freq_factors: Option<&[f32]>,
        device: &Device,
    ) -> Result<Self> {
        let half = rot_dim / 2;
        let mut inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0f32 / theta.powf((2 * i) as f32 / rot_dim as f32))
            .collect();
        if let Some(DeepSeekV2RopeScaling::Yarn {
            original_max_position_embeddings,
            beta_fast,
            beta_slow,
            factor,
            ..
        }) = scaling
        {
            let orig = *original_max_position_embeddings as f32;
            let find_dim = |rot: f32| -> f32 {
                (rot_dim as f32 * (orig / (rot * 2.0 * std::f32::consts::PI)).ln())
                    / (2.0 * theta.ln())
            };
            let low = find_dim(*beta_fast).floor().max(0.0);
            let high = find_dim(*beta_slow).ceil().min((rot_dim - 1) as f32);
            for (i, freq) in inv_freq.iter_mut().enumerate() {
                let ramp = if (high - low).abs() < 1e-6 {
                    if (i as f32) < low { 0.0 } else { 1.0 }
                } else {
                    ((i as f32 - low) / (high - low)).clamp(0.0, 1.0)
                };
                let smooth = 1.0 - ramp;
                *freq = *freq / *factor * (1.0 - smooth) + *freq * smooth;
            }
        }
        if let Some(factors) = freq_factors {
            for (f, &fac) in inv_freq.iter_mut().zip(factors.iter()) {
                *f /= fac;
            }
        }
        let mut cos_v = Vec::with_capacity(max_pos * half);
        let mut sin_v = Vec::with_capacity(max_pos * half);
        for p in 0..max_pos {
            for &w in &inv_freq {
                let ang = (p as f32) * w;
                cos_v.push(ang.cos());
                sin_v.push(ang.sin());
            }
        }
        let cos = Tensor::from_vec(cos_v, (max_pos, half), &Device::Cpu)?.to_device(device)?;
        let sin = Tensor::from_vec(sin_v, (max_pos, half), &Device::Cpu)?.to_device(device)?;
        Ok(Self { cos, sin, rot_dim })
    }

    /// Adjacent-pair RoPE on the leading `rot_dim` features of `x` (`[bs, heads, seq_len, dim]`).
    fn apply(&self, x: &Tensor, positions: &Tensor) -> Result<Tensor> {
        let (bs, heads, seq_len, dim) = x.dims4()?;
        let half = self.rot_dim / 2;
        let flat_pos = positions.reshape((bs * seq_len,))?.to_dtype(DType::U32)?;
        let cos = self
            .cos
            .index_select(&flat_pos, 0)?
            .reshape((bs, 1, seq_len, half))?;
        let sin = self
            .sin
            .index_select(&flat_pos, 0)?
            .reshape((bs, 1, seq_len, half))?;

        let x_rot = if dim > self.rot_dim {
            x.narrow(D::Minus1, 0, self.rot_dim)?
        } else {
            x.clone()
        };
        let pairs = x_rot
            .to_dtype(DType::F32)?
            .reshape((bs, heads, seq_len, half, 2))?;
        let x0 = pairs.narrow(D::Minus1, 0, 1)?.squeeze(D::Minus1)?;
        let x1 = pairs.narrow(D::Minus1, 1, 1)?.squeeze(D::Minus1)?;
        let y0 = (x0.broadcast_mul(&cos)? - x1.broadcast_mul(&sin)?)?;
        let y1 = (x0.broadcast_mul(&sin)? + x1.broadcast_mul(&cos)?)?;
        let rotated = Tensor::stack(&[&y0, &y1], D::Minus1)?
            .reshape((bs, heads, seq_len, self.rot_dim))?
            .to_dtype(x.dtype())?;
        if dim > self.rot_dim {
            let pass = x.narrow(D::Minus1, self.rot_dim, dim - self.rot_dim)?;
            Tensor::cat(&[&rotated, &pass], D::Minus1)
        } else {
            Ok(rotated)
        }
    }
}

fn layer_norm_f32(x: &Tensor, weight: &Tensor, bias: &Tensor, eps: f64) -> Result<Tensor> {
    let x_f32 = x.to_dtype(DType::F32)?;
    let mean = x_f32.mean_keepdim(D::Minus1)?;
    let centered = x_f32.broadcast_sub(&mean)?;
    let var = centered.sqr()?.mean_keepdim(D::Minus1)?;
    let norm = centered.broadcast_div(&(var + eps)?.sqrt()?)?;
    let w = weight.to_dtype(DType::F32)?;
    let b = bias.to_dtype(DType::F32)?;
    norm.broadcast_mul(&w)?
        .broadcast_add(&b)?
        .to_dtype(x.dtype())
}

fn apply_ssmax(x: &Tensor, positions: &Tensor, s: &Tensor, b: &Tensor) -> Result<Tensor> {
    let (bs, heads, seq_len, _) = x.dims4()?;
    let log_pos = (positions.to_dtype(DType::F32)? + 1.0)?
        .log()?
        .reshape((bs, 1, seq_len, 1))?;
    let s = s.to_dtype(DType::F32)?.reshape((1, heads, 1, 1))?;
    let b = b.to_dtype(DType::F32)?.reshape((1, heads, 1, 1))?;
    let scale = log_pos.broadcast_mul(&s)?.broadcast_add(&b)?;
    x.to_dtype(DType::F32)?
        .broadcast_mul(&scale)?
        .to_dtype(x.dtype())
}

#[derive(Clone)]
enum IndexerSelection {
    Dense,
    EagerMask(Tensor),
    PagedTopk(Vec<Option<Tensor>>),
}

struct MistralLarge4Indexer {
    q_input_norm_w: Tensor,
    q_input_norm_b: Tensor,
    wq_b: Arc<dyn QuantMethod>,
    wk: Arc<dyn QuantMethod>,
    k_norm_w: Tensor,
    k_norm_b: Tensor,
    weights_proj: Arc<dyn QuantMethod>,
    ssmax_s: Tensor,
    ssmax_b: Tensor,
    n_heads: usize,
    head_dim: usize,
    topk: usize,
    norm_eps: f64,
    use_rope: bool,
    aux_layer_idx: usize,
}

impl MistralLarge4Indexer {
    fn load(
        vb_attn: &ShardedVarBuilder,
        cfg: &MistralLarge4Config,
        use_rope: bool,
        aux_layer_idx: usize,
    ) -> Result<Self> {
        let vb = vb_attn.pp("indexer");
        let hidden = cfg.hidden_size;
        let n_heads = cfg.dsa.n_heads;
        let head_dim = cfg.dsa.head_dim;
        let qc = &cfg.quantization_config;

        let vb_qnorm = if vb.pp("q_input_norm").contains_tensor("weight") {
            vb.pp("q_input_norm")
        } else {
            vb.pp("q_norm")
        };
        let q_input_norm_w = vb_qnorm.get(hidden, "weight")?;
        let q_input_norm_b = vb_qnorm.get(hidden, "bias")?;
        let wq_b = ReplicatedLayer::new(hidden, n_heads * head_dim, qc, false, vb.pp("wq_b"))?;
        let wk = ReplicatedLayer::new(hidden, head_dim, qc, false, vb.pp("wk"))?;
        let k_norm_w = vb.pp("k_norm").get(head_dim, "weight")?;
        let k_norm_b = vb.pp("k_norm").get(head_dim, "bias")?;
        let weights_proj = ReplicatedLayer::new(hidden, n_heads, qc, false, vb.pp("weights_proj"))?;
        let (ssmax_s, ssmax_b) = if vb.pp("ssmax_scaling").contains_tensor("s") {
            (
                vb.pp("ssmax_scaling").get(n_heads, "s")?,
                vb.pp("ssmax_scaling").get(n_heads, "b")?,
            )
        } else {
            (
                vb.pp("ssmax").get(n_heads, "weight")?,
                vb.pp("ssmax").get(n_heads, "bias")?,
            )
        };

        Ok(Self {
            q_input_norm_w,
            q_input_norm_b,
            wq_b,
            wk,
            k_norm_w,
            k_norm_b,
            weights_proj,
            ssmax_s,
            ssmax_b,
            n_heads,
            head_dim,
            topk: cfg.dsa.topk,
            norm_eps: cfg.dsa.norm_eps,
            use_rope,
            aux_layer_idx,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        cur: &Tensor,
        positions: &Tensor,
        rope: &LeRopeTables,
        eager_cache: &mut KvCache,
        paged_attn: Option<&PagedAttention>,
        aux_meta: Option<((Tensor, Tensor), &PagedAttentionInputMetadata)>,
        batch: Option<&DsaPagedBatch>,
    ) -> Result<IndexerSelection> {
        let (bs, seq_len, _) = cur.dims3()?;
        let device = cur.device();

        let q_in = layer_norm_f32(
            cur,
            &self.q_input_norm_w,
            &self.q_input_norm_b,
            self.norm_eps,
        )?;
        let mut iq = self
            .wq_b
            .forward(&q_in)?
            .reshape((bs, seq_len, self.n_heads, self.head_dim))?
            .transpose(1, 2)?;
        iq = apply_ssmax(&iq, positions, &self.ssmax_s, &self.ssmax_b)?;

        let ik_lin = self.wk.forward(cur)?;
        let mut ik = layer_norm_f32(&ik_lin, &self.k_norm_w, &self.k_norm_b, self.norm_eps)?
            .reshape((bs, seq_len, 1, self.head_dim))?
            .transpose(1, 2)?;

        if self.use_rope {
            iq = rope.apply(&iq, positions)?;
            ik = rope.apply(&ik, positions)?;
        }

        let w_scale = 1.0f64 / ((self.head_dim * self.n_heads) as f64).sqrt();
        let iw = (self.weights_proj.forward(cur)?.to_dtype(DType::F32)? * w_scale)?;

        if let (Some(paged_attn), Some(((aux_kc, aux_vc), input_metadata)), Some(batch)) =
            (paged_attn, &aux_meta, batch)
        {
            let slots = input_metadata
                .slot_mappings
                .get(&device.location())
                .ok_or_else(|| {
                    inference_tensor::Error::msg("MistralLarge4 indexer missing slot_mapping")
                })?;
            let k_contig = ik.contiguous()?;
            paged_attn.write_rows(&k_contig, &k_contig, aux_kc, aux_vc, slots)?;

            if batch.max_total_len() <= self.topk {
                return Ok(IndexerSelection::Dense);
            }

            let mut topk_per_seq = Vec::with_capacity(bs);
            for b in 0..bs {
                let cur_len = batch.cur_lens[b];
                let cached_len = batch.cached_lens[b];
                let total_len = cached_len + cur_len;
                if cur_len == 0 || total_len <= self.topk {
                    topk_per_seq.push(None);
                    continue;
                }
                let k_all = gather_indexer_keys_paged(aux_kc, batch, b, total_len, self.head_dim)?;
                let iq_b = iq.i((b, .., 0..cur_len, ..))?.to_dtype(DType::F32)?;
                let iw_b = iw.i((b, 0..cur_len, ..))?;
                let topk_b = select_topk_seq(
                    &iq_b,
                    &k_all.to_dtype(DType::F32)?,
                    &iw_b,
                    cached_len,
                    self.topk,
                )?;
                topk_per_seq.push(Some(topk_b));
            }
            return Ok(IndexerSelection::PagedTopk(topk_per_seq));
        }

        // Eager path
        let k_contig = ik.contiguous()?;
        let (k_all, _) = eager_cache.append(&k_contig, &k_contig)?;
        let total_len = k_all.dim(2)?;
        if total_len <= self.topk {
            return Ok(IndexerSelection::Dense);
        }
        let offset = total_len - seq_len;
        let mut masks = Vec::with_capacity(bs);
        for b in 0..bs {
            let iq_b = iq.i(b)?.to_dtype(DType::F32)?;
            let k_b = k_all.i((b, 0))?.to_dtype(DType::F32)?;
            let iw_b = iw.i(b)?;
            let topk_b = select_topk_seq(&iq_b, &k_b, &iw_b, offset, self.topk)?;
            let mask_b = topk_to_additive_mask(&topk_b, seq_len, total_len, offset, cur.dtype())?;
            masks.push(mask_b.unsqueeze(0)?.unsqueeze(0)?);
        }
        let mask = if masks.len() == 1 {
            masks.pop().unwrap()
        } else {
            Tensor::cat(&masks, 0)?
        };
        Ok(IndexerSelection::EagerMask(mask))
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp("q_input_norm")
            .add_tensor("weight", self.q_input_norm_w.clone());
        uvb.pp("q_input_norm")
            .add_tensor("bias", self.q_input_norm_b.clone());
        uvb.pp("k_norm").add_tensor("weight", self.k_norm_w.clone());
        uvb.pp("k_norm").add_tensor("bias", self.k_norm_b.clone());
        uvb.pp("ssmax").add_tensor("weight", self.ssmax_s.clone());
        uvb.pp("ssmax").add_tensor("bias", self.ssmax_b.clone());
    }
}

fn gather_indexer_keys_paged(
    aux_kc: &Tensor,
    batch: &DsaPagedBatch,
    b: usize,
    total_len: usize,
    head_dim: usize,
) -> Result<Tensor> {
    let device = aux_kc.device();
    let cells = batch.seq_cells(b, total_len)?;
    let cells_t = Tensor::from_vec(cells, (total_len,), &Device::Cpu)?.to_device(device)?;
    let dims = aux_kc.dims();
    match dims.len() {
        4 => {
            // [num_blocks, kv_heads=1, block_size, head_dim]
            let (nb, _, bs, _) = aux_kc.dims4()?;
            let flat = aux_kc.squeeze(1)?.reshape((nb * bs, head_dim))?;
            flat.index_select(&cells_t, 0)
        }
        5 => {
            // CUDA 5D: [num_blocks, kv_heads=1, head_dim/x, block_size, x]
            let (nb, _, dx, bs, x) = aux_kc.dims5()?;
            let flat = aux_kc
                .squeeze(1)?
                .permute((0, 2, 1, 3))?
                .contiguous()?
                .reshape((nb * bs, dx * x))?;
            flat.index_select(&cells_t, 0)
        }
        _ => inference_tensor::bail!("unexpected indexer cache rank: {dims:?}"),
    }
}

/// Computes `score[q, k] = sum_h (iw[q, h] * relu(iq[h, q] · k[k]))` with causal mask and returns
/// top-k logical positions `[cur_len, k_sel]` (U32).
fn select_topk_seq(
    iq_b: &Tensor, // [H, cur_len, D] F32
    k_b: &Tensor,  // [total_len, D] F32
    iw_b: &Tensor, // [cur_len, H] F32
    offset: usize,
    topk: usize,
) -> Result<Tensor> {
    let (_h, cur_len, _d) = iq_b.dims3()?;
    let total_len = k_b.dim(0)?;
    let device = iq_b.device();

    // [H, cur_len, total_len]
    let dots = iq_b
        .contiguous()?
        .broadcast_matmul(&k_b.t()?.contiguous()?)?
        .relu()?;
    // [cur_len, H, 1] * [cur_len, H, total_len] -> sum over H -> [cur_len, total_len]
    let weighted = dots
        .transpose(0, 1)?
        .broadcast_mul(&iw_b.unsqueeze(2)?)?
        .sum(1)?;
    let scores_cpu = weighted.to_device(&Device::Cpu)?.to_vec2::<f32>()?;
    let k_sel = topk.min(total_len);
    let mut out = Vec::with_capacity(cur_len * k_sel);
    let mut pairs: Vec<(f32, u32)> = Vec::with_capacity(total_len);
    for (r, row) in scores_cpu.iter().enumerate() {
        let valid_end = (offset + r + 1).min(total_len);
        pairs.clear();
        for (t, &val) in row.iter().enumerate().take(valid_end) {
            pairs.push((val, t as u32));
        }
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for j in 0..k_sel {
            if j < pairs.len() {
                out.push(pairs[j].1);
            } else {
                // Sentinel for queries with fewer than k_sel causal positions
                out.push(total_len as u32);
            }
        }
    }
    Tensor::from_vec(out, (cur_len, k_sel), &Device::Cpu)?.to_device(device)
}

fn topk_to_additive_mask(
    topk_b: &Tensor,
    cur_len: usize,
    total_len: usize,
    offset: usize,
    dtype: DType,
) -> Result<Tensor> {
    let device = topk_b.device();
    let indices = topk_b.to_device(&Device::Cpu)?.to_vec2::<u32>()?;
    let mut data = vec![f32::NEG_INFINITY; cur_len * total_len];
    for (r, row) in indices.iter().enumerate() {
        let max_valid = (offset + r + 1).min(total_len);
        for &idx in row {
            let t = idx as usize;
            if t < max_valid {
                data[r * total_len + t] = 0.0;
            }
        }
    }
    Tensor::from_vec(data, (cur_len, total_len), &Device::Cpu)?
        .to_device(device)?
        .to_dtype(dtype)
}

struct MistralLarge4Attention {
    wq: Arc<dyn QuantMethod>,
    wkv_a_mqa: Option<Arc<dyn QuantMethod>>,
    kv_a_layernorm: Option<RmsNorm>,
    kv_b_proj: MlaKvBProjection,
    wo: Arc<dyn QuantMethod>,
    ssmax_s: Tensor,
    ssmax_b: Tensor,
    indexer: Option<MistralLarge4Indexer>,
    rope: Arc<LeRopeTables>,
    paged_attn: Option<PagedAttention>,
    num_heads: usize,
    kv_lora_rank: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    use_rope: bool,
    kv_source: usize,
    softmax_scale: f32,
}

impl MistralLarge4Attention {
    #[allow(clippy::too_many_arguments)]
    fn load(
        vb_layer: &ShardedVarBuilder,
        cfg: &MistralLarge4Config,
        layer_idx: usize,
        use_rope: bool,
        kv_source: usize,
        indexer_full: bool,
        aux_layer_idx: Option<usize>,
        rope: Arc<LeRopeTables>,
        paged_attn: Option<PagedAttention>,
    ) -> Result<Self> {
        let vb = if vb_layer.pp("self_attn").contains_tensor("q_proj.weight") {
            vb_layer.pp("self_attn")
        } else {
            vb_layer.pp("attention")
        };
        let hidden = cfg.hidden_size;
        let num_heads = cfg.num_attention_heads;
        let kv_lora_rank = cfg.kv_lora_rank;
        let qk_rope_head_dim = cfg.qk_rope_head_dim;
        let n_rot_l = if use_rope { qk_rope_head_dim } else { 0 };
        let qk_nope_l = cfg.q_head_dim() - n_rot_l;
        let v_head_dim = cfg.v_head_dim;
        let q_head_dim = cfg.q_head_dim();
        let qc = &cfg.quantization_config;

        let wq = if vb.pp("q_proj").contains_tensor("weight") {
            ReplicatedLayer::new(hidden, num_heads * q_head_dim, qc, false, vb.pp("q_proj"))?
        } else {
            ReplicatedLayer::new(hidden, num_heads * q_head_dim, qc, false, vb.pp("wq"))?
        };

        let has_kv = kv_source == layer_idx;
        let (wkv_a_mqa, kv_a_layernorm) = if has_kv {
            let proj = if vb.pp("kv_a_proj_with_mqa").contains_tensor("weight") {
                ReplicatedLayer::new(
                    hidden,
                    kv_lora_rank + n_rot_l,
                    qc,
                    false,
                    vb.pp("kv_a_proj_with_mqa"),
                )?
            } else {
                ReplicatedLayer::new(
                    hidden,
                    kv_lora_rank + n_rot_l,
                    qc,
                    false,
                    vb.pp("wkv_a_with_mqa"),
                )?
            };
            let norm = RmsNorm::new(kv_lora_rank, cfg.rms_norm_eps, vb.pp("kv_a_layernorm"))?;
            (Some(proj), Some(norm))
        } else {
            (None, None)
        };

        let kv_b_proj = if vb.pp("k_b_proj").contains_tensor("weight") {
            MlaKvBProjection::split(
                ReplicatedLayer::new(
                    qk_nope_l,
                    num_heads * kv_lora_rank,
                    qc,
                    false,
                    vb.pp("k_b_proj"),
                )?,
                ReplicatedLayer::new(
                    kv_lora_rank,
                    num_heads * v_head_dim,
                    qc,
                    false,
                    vb.pp("v_b_proj"),
                )?,
            )
        } else {
            let fused_name = if vb.pp("kv_b_proj").contains_tensor("weight") {
                "kv_b_proj"
            } else {
                "wkv_b"
            };
            let fused = ReplicatedLayer::new(
                kv_lora_rank,
                num_heads * (qk_nope_l + v_head_dim),
                qc,
                false,
                vb.pp(fused_name),
            )?;
            // Materialize split (k_b, v_b) directly so both RoPE and NoPE layers run absorbed MLA uniformly.
            let w_full =
                fused
                    .dequantize_w()?
                    .reshape((num_heads, qk_nope_l + v_head_dim, kv_lora_rank))?;
            let k_b = w_full
                .narrow(1, 0, qk_nope_l)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((num_heads * kv_lora_rank, qk_nope_l))?;
            let v_b = w_full
                .narrow(1, qk_nope_l, v_head_dim)?
                .contiguous()?
                .reshape((num_heads * v_head_dim, kv_lora_rank))?;
            let k_lin: Arc<dyn QuantMethod> = Arc::new(inference_quant::UnquantLinear::new(
                inference_quant::QuantMethodConfig::Unquantized(inference_tensor::nn::Linear::new(
                    k_b, None,
                )),
            )?);
            let v_lin: Arc<dyn QuantMethod> = Arc::new(inference_quant::UnquantLinear::new(
                inference_quant::QuantMethodConfig::Unquantized(inference_tensor::nn::Linear::new(
                    v_b, None,
                )),
            )?);
            MlaKvBProjection::split(k_lin, v_lin)
        };

        let wo = if vb.pp("o_proj").contains_tensor("weight") {
            ReplicatedLayer::new(num_heads * v_head_dim, hidden, qc, false, vb.pp("o_proj"))?
        } else {
            ReplicatedLayer::new(num_heads * v_head_dim, hidden, qc, false, vb.pp("wo"))?
        };

        let (ssmax_s, ssmax_b) = if vb.pp("ssmax_scaling").contains_tensor("s") {
            (
                vb.pp("ssmax_scaling").get(num_heads, "s")?,
                vb.pp("ssmax_scaling").get(num_heads, "b")?,
            )
        } else {
            (
                vb.pp("ssmax").get(num_heads, "weight")?,
                vb.pp("ssmax").get(num_heads, "bias")?,
            )
        };

        let indexer = if indexer_full {
            Some(MistralLarge4Indexer::load(
                &vb,
                cfg,
                use_rope,
                aux_layer_idx.expect("full indexer requires aux_layer_idx"),
            )?)
        } else {
            None
        };

        Ok(Self {
            wq,
            wkv_a_mqa,
            kv_a_layernorm,
            kv_b_proj,
            wo,
            ssmax_s,
            ssmax_b,
            indexer,
            rope,
            paged_attn,
            num_heads,
            kv_lora_rank,
            qk_nope_head_dim: qk_nope_l,
            qk_rope_head_dim,
            use_rope,
            kv_source,
            softmax_scale: 1.0f32 / (q_head_dim as f32).sqrt(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        cur: &Tensor,
        positions: &Tensor,
        full_mask: &AttentionMask,
        kv_caches: &mut [KvCache],
        indexer_caches: &mut [KvCache],
        prev_selection: &mut Option<IndexerSelection>,
        ctx: &mut ModelForwardContext<'_>,
        layer_idx: usize,
        full_indexer_slot: Option<usize>,
    ) -> Result<Tensor> {
        let (bs, seq_len, _) = cur.dims3()?;
        let device = cur.device();
        let dtype = cur.dtype();
        let q_head_dim = self.qk_nope_head_dim
            + if self.use_rope {
                self.qk_rope_head_dim
            } else {
                0
            };

        let src_meta = ctx.paged_layer(self.kv_source);
        let batch = match &src_meta {
            Some((_, input_metadata)) => Some(DsaIndexer::paged_batch_layout(
                bs,
                seq_len,
                ctx.seqlen_offsets(),
                device,
                input_metadata,
            )?),
            None => None,
        };

        let selection = if let Some(indexer) = &self.indexer {
            let aux_meta = ctx.paged_layer(indexer.aux_layer_idx);
            let slot = full_indexer_slot.expect("full indexer slot missing");
            let sel = indexer.forward(
                cur,
                positions,
                &self.rope,
                &mut indexer_caches[slot],
                self.paged_attn.as_ref(),
                aux_meta,
                batch.as_ref(),
            )?;
            *prev_selection = Some(sel.clone());
            sel
        } else {
            prev_selection.clone().ok_or_else(|| {
                inference_tensor::Error::msg("shared indexer has no prior full layer")
            })?
        };

        let q = self
            .wq
            .forward(cur)?
            .reshape((bs, seq_len, self.num_heads, q_head_dim))?
            .transpose(1, 2)?;
        let q_nope = if self.use_rope {
            q.narrow(D::Minus1, 0, self.qk_nope_head_dim)?
        } else {
            q.clone()
        };
        let q_nope_abs = self.kv_b_proj.project_query(&q_nope)?;
        let q_abs = if self.use_rope {
            let q_pe = q.narrow(D::Minus1, self.qk_nope_head_dim, self.qk_rope_head_dim)?;
            let q_pe = self.rope.apply(&q_pe, positions)?;
            Tensor::cat(&[&q_nope_abs, &q_pe], D::Minus1)?
        } else {
            let zeros = Tensor::zeros(
                (bs, self.num_heads, seq_len, self.qk_rope_head_dim),
                dtype,
                device,
            )?;
            Tensor::cat(&[&q_nope_abs, &zeros], D::Minus1)?
        };
        let q_abs = apply_ssmax(&q_abs, positions, &self.ssmax_s, &self.ssmax_b)?;

        // Produce (ckv, k_pe) if this layer owns its KV cache.
        let own_kv = if let (Some(wkv_a), Some(norm)) = (&self.wkv_a_mqa, &self.kv_a_layernorm) {
            let kv_a = wkv_a.forward(cur)?;
            let ckv = norm.forward(&kv_a.narrow(D::Minus1, 0, self.kv_lora_rank)?)?;
            let k_pe = if self.use_rope {
                let raw_pe = kv_a
                    .narrow(D::Minus1, self.kv_lora_rank, self.qk_rope_head_dim)?
                    .reshape((bs, seq_len, 1, self.qk_rope_head_dim))?
                    .transpose(1, 2)?;
                self.rope.apply(&raw_pe, positions)?
            } else {
                Tensor::zeros((bs, 1, seq_len, self.qk_rope_head_dim), dtype, device)?
            };
            Some((ckv, k_pe))
        } else {
            None
        };

        // PagedAttention path (uniform across CUDA MLA cache and CPU standard cache).
        if let (Some(paged_attn), Some(((kc, vc), input_metadata)), Some(batch)) =
            (&self.paged_attn, &src_meta, batch.as_ref())
        {
            let mla_cache = kc.dims().len() == 3;
            if let Some((ckv, k_pe)) = &own_kv {
                if mla_cache {
                    crate::dsa::write_mla_paged(ckv, k_pe, kc, vc, input_metadata)?;
                } else {
                    let k_lat =
                        Tensor::cat(&[&ckv.unsqueeze(1)?, k_pe], D::Minus1)?.contiguous()?;
                    let slots = input_metadata
                        .slot_mappings
                        .get(&device.location())
                        .ok_or_else(|| {
                            inference_tensor::Error::msg("MistralLarge4 KV missing slot_mapping")
                        })?;
                    paged_attn.write_rows(&k_lat, &k_lat, kc, vc, slots)?;
                }
            }

            let out_latent = attend_absorbed_paged(
                &q_abs,
                (kc, vc),
                mla_cache,
                batch,
                &selection,
                self.kv_lora_rank,
                self.qk_rope_head_dim,
                self.softmax_scale,
            )?;
            let out_v = self.kv_b_proj.project_value(&out_latent)?;
            let attn_out = out_v.transpose(1, 2)?.reshape((bs, seq_len, ()))?;
            return self.wo.forward(&attn_out);
        }

        // Eager path: store [bs, 1, seq_len, kv_lora_rank + qk_rope_head_dim] in kv_caches[kv_source].
        if let Some((ckv, k_pe)) = own_kv {
            if kv_caches[layer_idx].current_seq_len() == 0 {
                kv_caches[layer_idx].reset();
            }
            let k_lat = Tensor::cat(&[&ckv.unsqueeze(1)?, &k_pe], D::Minus1)?.contiguous()?;
            kv_caches[layer_idx].append(&k_lat, &ckv.unsqueeze(1)?.contiguous()?)?;
        }
        let k_all = kv_caches[self.kv_source]
            .k()?
            .ok_or_else(|| inference_tensor::Error::msg("MistralLarge4 missing source K cache"))?;
        let v_all = kv_caches[self.kv_source]
            .v()?
            .ok_or_else(|| inference_tensor::Error::msg("MistralLarge4 missing source V cache"))?;
        let total_len = k_all.dim(2)?;
        let offset = total_len - seq_len;

        let mask = match &selection {
            IndexerSelection::EagerMask(m) => m.to_dtype(DType::F32)?,
            IndexerSelection::Dense => match full_mask {
                AttentionMask::Custom(t) => {
                    let t = if t.dims().len() == 2 {
                        t.unsqueeze(0)?.unsqueeze(0)?
                    } else if t.dims().len() == 3 {
                        t.unsqueeze(1)?
                    } else {
                        t.clone()
                    };
                    t.broadcast_as((bs, 1, seq_len, total_len))?
                        .to_dtype(DType::F32)?
                }
                _ => causal_mask_f32(bs, seq_len, total_len, offset, device)?,
            },
            IndexerSelection::PagedTopk(_) => {
                inference_tensor::bail!("eager MistralLarge4 received paged top-k selection")
            }
        };

        let q_f32 = q_abs.to_dtype(DType::F32)?.contiguous()?;
        let k_f32 = k_all.to_dtype(DType::F32)?;
        let v_f32 = v_all.to_dtype(DType::F32)?;
        let scores = (q_f32.broadcast_matmul(&k_f32.transpose(2, 3)?.contiguous()?)?
            * f64::from(self.softmax_scale))?
        .broadcast_add(&mask)?;
        let probs = inference_tensor::nn::ops::softmax_last_dim(&scores)?;
        let out_latent = probs.broadcast_matmul(&v_f32)?.to_dtype(dtype)?;
        let out_v = self.kv_b_proj.project_value(&out_latent)?;
        let attn_out = out_v.transpose(1, 2)?.reshape((bs, seq_len, ()))?;
        self.wo.forward(&attn_out)
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        if let Some(norm) = &self.kv_a_layernorm {
            uvb.pp("kv_a_layernorm").add(norm);
        }
        uvb.pp("ssmax").add_tensor("weight", self.ssmax_s.clone());
        uvb.pp("ssmax").add_tensor("bias", self.ssmax_b.clone());
        if let Some(idx) = &self.indexer {
            idx.add_residual(&uvb.pp("indexer"));
        }
    }
}

fn causal_mask_f32(
    bs: usize,
    seq_len: usize,
    total_len: usize,
    offset: usize,
    device: &Device,
) -> Result<Tensor> {
    let mut data = vec![0f32; seq_len * total_len];
    for r in 0..seq_len {
        let valid = (offset + r + 1).min(total_len);
        for t in valid..total_len {
            data[r * total_len + t] = f32::NEG_INFINITY;
        }
    }
    Tensor::from_vec(data, (1, 1, seq_len, total_len), &Device::Cpu)?
        .to_device(device)?
        .broadcast_as((bs, 1, seq_len, total_len))
}

#[allow(clippy::too_many_arguments)]
fn attend_absorbed_paged(
    q_abs: &Tensor,
    cache: (&Tensor, &Tensor),
    mla_cache: bool,
    batch: &DsaPagedBatch,
    selection: &IndexerSelection,
    kv_lora_rank: usize,
    qk_rope_head_dim: usize,
    softmax_scale: f32,
) -> Result<Tensor> {
    let (bs, num_heads, seq_len, q_dim) = q_abs.dims4()?;
    let dtype = q_abs.dtype();
    let device = q_abs.device();
    let (kc, vc) = cache;

    let mut seq_outputs = Vec::with_capacity(bs);
    for b in 0..bs {
        let cur_len = batch.cur_lens[b];
        let cached_len = batch.cached_lens[b];
        let total_len = cached_len + cur_len;
        if cur_len == 0 {
            seq_outputs.push(Tensor::zeros(
                (1, num_heads, seq_len, kv_lora_rank),
                dtype,
                device,
            )?);
            continue;
        }
        let cells = batch.seq_cells(b, total_len)?;
        let cells_t = Tensor::from_vec(cells, (total_len,), &Device::Cpu)?.to_device(device)?;
        let (k_seq, v_seq) = if mla_cache {
            let (nb, bs_blk, _) = kc.dims3()?;
            let ckv = kc
                .reshape((nb * bs_blk, kv_lora_rank))?
                .index_select(&cells_t, 0)?;
            let kpe = vc
                .reshape((nb * bs_blk, qk_rope_head_dim))?
                .index_select(&cells_t, 0)?;
            (Tensor::cat(&[&ckv, &kpe], D::Minus1)?, ckv)
        } else {
            let k_lat = gather_indexer_keys_paged(kc, batch, b, total_len, q_dim)?;
            let ckv = k_lat.narrow(D::Minus1, 0, kv_lora_rank)?;
            (k_lat, ckv)
        };

        let mask = match selection {
            IndexerSelection::PagedTopk(per_seq)
                if per_seq.get(b).and_then(Option::as_ref).is_some() =>
            {
                let topk_b = per_seq[b].as_ref().unwrap();
                topk_to_additive_mask(topk_b, cur_len, total_len, cached_len, DType::F32)?
            }
            _ => causal_mask_f32(1, cur_len, total_len, cached_len, device)?
                .squeeze(0)?
                .squeeze(0)?,
        };

        let q_b = q_abs
            .i((b, .., 0..cur_len, ..))?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let scores = (q_b.broadcast_matmul(&k_seq.to_dtype(DType::F32)?.t()?.contiguous()?)?
            * f64::from(softmax_scale))?
        .broadcast_add(&mask.unsqueeze(0)?)?;
        let probs = inference_tensor::nn::ops::softmax_last_dim(&scores)?;
        let out_b = probs
            .broadcast_matmul(&v_seq.to_dtype(DType::F32)?)?
            .to_dtype(dtype)?;
        let out_b = if cur_len < seq_len {
            let pad = Tensor::zeros((num_heads, seq_len - cur_len, kv_lora_rank), dtype, device)?;
            Tensor::cat(&[&out_b, &pad], 1)?
        } else {
            out_b
        };
        seq_outputs.push(out_b.unsqueeze(0)?);
    }

    if seq_outputs.len() == 1 {
        Ok(seq_outputs.pop().unwrap())
    } else {
        Tensor::cat(&seq_outputs, 0)
    }
}

struct SwiGluMlp {
    gate: Arc<dyn QuantMethod>,
    up: Arc<dyn QuantMethod>,
    down: Arc<dyn QuantMethod>,
}

impl SwiGluMlp {
    fn load(
        vb: ShardedVarBuilder,
        hidden: usize,
        inter: usize,
        qc: &Option<QuantizedConfig>,
    ) -> Result<Self> {
        let (g_name, u_name, d_name) = if vb.pp("gate_proj").contains_tensor("weight") {
            ("gate_proj", "up_proj", "down_proj")
        } else {
            ("w1", "w3", "w2")
        };
        Ok(Self {
            gate: ReplicatedLayer::new(hidden, inter, qc, false, vb.pp(g_name))?,
            up: ReplicatedLayer::new(hidden, inter, qc, false, vb.pp(u_name))?,
            down: ReplicatedLayer::new(inter, hidden, qc, false, vb.pp(d_name))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = (self.gate.forward(xs)?.silu()? * self.up.forward(xs)?)?;
        self.down.forward(&h)
    }
}

struct MistralLarge4Moe {
    gate_w: Tensor,
    router: GroupedRouter,
    experts: MoEExperts,
    shared_expert: SwiGluMlp,
}

impl MistralLarge4Moe {
    fn load(
        vb_layer: &ShardedVarBuilder,
        cfg: &MistralLarge4Config,
        layer_idx: usize,
        mapper: &dyn DeviceMapper,
        real_device: Device,
        loading_isq: bool,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Self> {
        let vb = if vb_layer.pp("mlp").pp("gate").contains_tensor("weight") {
            vb_layer.pp("mlp")
        } else {
            vb_layer.pp("feed_forward")
        };
        let n_exp = cfg.n_routed_experts.unwrap_or(1);
        let top_k = cfg.num_experts_per_tok.unwrap_or(1);
        let gate_w = mapper
            .set_device(layer_idx, vb.pp("gate"), false)
            .get((n_exp, cfg.hidden_size), "weight")?;
        let router_cfg = GroupedRouterConfig {
            scoring: RouterScoring::Softmax,
            method: RouterMethod::Greedy,
            n_group: 1,
            topk_group: 1,
            routed_scaling_factor: cfg.routed_scaling_factor,
            renorm: RouterRenorm::TopkProb {
                norm_topk_prob: cfg.norm_topk_prob,
            },
        };
        let router = GroupedRouter::load(router_cfg, top_k, &vb.pp("gate"), "", n_exp)?;
        let expert_names = if vb.pp("experts").pp("0").pp("w1").contains_tensor("weight") {
            ExpertProjNames::MIXTRAL
        } else {
            ExpertProjNames::DEFAULT
        };
        let moe_cfg = MoEExpertsConfig {
            num_experts: n_exp,
            num_experts_per_tok: top_k,
            hidden_size: cfg.hidden_size,
            moe_intermediate_size: cfg.moe_intermediate_size,
            expert_proj_names: expert_names,
            gated: true,
        };
        let experts = MoEExperts::new(
            &moe_cfg,
            mapper.set_device(layer_idx, vb.clone(), loading_isq),
            real_device,
            comm,
            loading_isq,
            &cfg.quantization_config,
            Activation::Silu,
        )?;
        let shared_inter = cfg.moe_intermediate_size * cfg.n_shared_experts.max(1);
        let vb_shared = if vb
            .pp("shared_experts")
            .pp("gate_proj")
            .contains_tensor("weight")
            || vb.pp("shared_experts").pp("w1").contains_tensor("weight")
        {
            vb.pp("shared_experts")
        } else {
            vb.pp("shared_expert")
        };
        let shared_expert = SwiGluMlp::load(
            mapper.set_device(layer_idx, vb_shared, loading_isq),
            cfg.hidden_size,
            shared_inter,
            &cfg.quantization_config,
        )?;
        Ok(Self {
            gate_w,
            router,
            experts,
            shared_expert,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (bs, seq_len, h) = xs.dims3()?;
        let flat = xs.reshape((bs * seq_len, h))?.to_dtype(DType::F32)?;
        let logits = flat.broadcast_matmul(&self.gate_w.t()?.to_dtype(DType::F32)?)?;
        let (topk_idx, topk_w) = self.router.route(&logits)?;
        let routed = self
            .experts
            .forward(xs, topk_w, &topk_idx)?
            .reshape((bs, seq_len, h))?;
        let shared = self.shared_expert.forward(xs)?;
        routed + shared
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp("gate").add_tensor("weight", self.gate_w.clone());
    }
}

enum MistralLarge4Ffn {
    Dense(SwiGluMlp),
    Moe(Box<MistralLarge4Moe>),
}

impl MistralLarge4Ffn {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(mlp) => mlp.forward(xs),
            Self::Moe(moe) => moe.forward(xs),
        }
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        if let Self::Moe(moe) = self {
            moe.add_residual(uvb);
        }
    }
}

struct MistralLarge4Layer {
    input_layernorm: RmsNorm,
    self_attn: MistralLarge4Attention,
    post_attention_layernorm: RmsNorm,
    ffn: MistralLarge4Ffn,
    full_indexer_slot: Option<usize>,
}

pub struct MistralLarge4Model {
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<MistralLarge4Layer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    final_logit_softcapping: Option<f64>,
    cache: EitherCache,
    indexer_cache: std::sync::Mutex<Vec<KvCache>>,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
    cfg: ModelConfigMetadata,
    model_config: Arc<dyn ModelConfigLike + Send + Sync>,
    max_seq_len: usize,
    device: Device,
    dtype: DType,
}

impl MistralLarge4Model {
    pub fn new(
        cfg: &MistralLarge4Config,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let real_device = normal_loading_metadata.real_device.clone();
        let dtype = vb.dtype();
        let mapper = normal_loading_metadata.mapper;
        let loading_isq = normal_loading_metadata.loading_isq;
        let n_layers = cfg.num_hidden_layers;

        let vb_m = if vb.pp("model").pp("embed_tokens").contains_tensor("weight") {
            vb.pp("model")
        } else {
            vb.clone()
        };
        let embed_vb = if vb_m.pp("embed_tokens").contains_tensor("weight") {
            vb_m.pp("embed_tokens")
        } else {
            vb_m.pp("tok_embeddings")
        };
        let embed_tokens = embedding(
            cfg.vocab_size,
            cfg.hidden_size,
            mapper.set_nm_device(embed_vb, false),
            &cfg.quantization_config,
        )?;
        let norm = RmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            mapper.set_nm_device(vb_m.pp("norm"), false),
        )?;
        let lm_head = if !cfg.tie_word_embeddings {
            let head_vb = if vb.pp("lm_head").contains_tensor("weight") {
                vb.pp("lm_head")
            } else {
                vb.pp("output")
            };
            ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.vocab_size,
                &cfg.quantization_config,
                false,
                mapper.set_nm_device(head_vb, loading_isq),
            )?
        } else {
            embed_tokens.clone()
        };

        // Load optional LeRoPE frequencies: HF `lerope.alpha` -> exp(-alpha), GGUF `rope_freqs.weight`.
        let half_rot = cfg.qk_rope_head_dim / 2;
        let freq_factors: Option<Vec<f32>> = if vb_m.pp("lerope").contains_tensor("alpha") {
            let alpha = vb_m
                .pp("lerope")
                .get(half_rot, "alpha")?
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?;
            Some(alpha.into_iter().map(|a| (-a).exp()).collect())
        } else if vb.pp("lerope").contains_tensor("alpha") {
            let alpha = vb
                .pp("lerope")
                .get(half_rot, "alpha")?
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?;
            Some(alpha.into_iter().map(|a| (-a).exp()).collect())
        } else if vb_m.pp("rope_freqs").contains_tensor("weight") {
            Some(
                vb_m.pp("rope_freqs")
                    .get(half_rot, "weight")?
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .to_vec1::<f32>()?,
            )
        } else {
            None
        };

        let rope_scaling = cfg.effective_rope_scaling();
        let mut ropes: HashMap<DeviceLocation, Arc<LeRopeTables>> = HashMap::new();
        for layer_idx in 0..n_layers {
            let dev = mapper.device_for(layer_idx, false).unwrap_or(&real_device);
            if let std::collections::hash_map::Entry::Vacant(e) = ropes.entry(dev.location()) {
                e.insert(Arc::new(LeRopeTables::new(
                    cfg.qk_rope_head_dim,
                    cfg.max_position_embeddings,
                    cfg.rope_theta,
                    rope_scaling.as_ref(),
                    freq_factors.as_deref(),
                    dev,
                )?));
            }
        }

        let has_rope = cfg.layer_has_rope();
        let indexer_full = cfg.layer_indexer_full();
        let kv_source = cfg.layer_kv_source();
        let vb_l = vb_m.pp("layers");
        let mut layers = Vec::with_capacity(n_layers);
        let mut full_seen = 0usize;

        for layer_idx in NiceProgressBar::<_, 'b'>(
            0..n_layers,
            "Loading repeating layers",
            &normal_loading_metadata.multi_progress,
        ) {
            let dev = mapper.device_for(layer_idx, false).unwrap_or(&real_device);
            let comm = mapper.get_comm_for(layer_idx)?;
            let vb_layer = mapper.set_device(layer_idx, vb_l.pp(layer_idx), loading_isq);
            let vb_norm = mapper.set_device(layer_idx, vb_l.pp(layer_idx), false);

            let input_layernorm = if vb_norm.pp("input_layernorm").contains_tensor("weight") {
                RmsNorm::new(
                    cfg.hidden_size,
                    cfg.rms_norm_eps,
                    vb_norm.pp("input_layernorm"),
                )?
            } else {
                RmsNorm::new(
                    cfg.hidden_size,
                    cfg.rms_norm_eps,
                    vb_norm.pp("attention_norm"),
                )?
            };
            let post_attention_layernorm = if vb_norm
                .pp("post_attention_layernorm")
                .contains_tensor("weight")
            {
                RmsNorm::new(
                    cfg.hidden_size,
                    cfg.rms_norm_eps,
                    vb_norm.pp("post_attention_layernorm"),
                )?
            } else {
                RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb_norm.pp("ffn_norm"))?
            };

            let is_full = indexer_full[layer_idx];
            let (full_slot, aux_idx) = if is_full {
                let s = full_seen;
                full_seen += 1;
                (Some(s), Some(n_layers + s))
            } else {
                (None, None)
            };
            let paged_attn = match attention_mechanism {
                AttentionImplementation::Eager => None,
                AttentionImplementation::PagedAttention => Some(PagedAttention::new(dev)?),
            };
            let self_attn = MistralLarge4Attention::load(
                &vb_layer,
                cfg,
                layer_idx,
                has_rope[layer_idx],
                kv_source[layer_idx],
                is_full,
                aux_idx,
                ropes[&dev.location()].clone(),
                paged_attn,
            )?;

            let ffn = if layer_idx < cfg.first_k_dense_replace || cfg.n_routed_experts.is_none() {
                let vb_mlp = if vb_layer.pp("mlp").pp("gate_proj").contains_tensor("weight") {
                    vb_layer.pp("mlp")
                } else {
                    vb_layer.pp("feed_forward")
                };
                MistralLarge4Ffn::Dense(SwiGluMlp::load(
                    vb_mlp,
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    &cfg.quantization_config,
                )?)
            } else {
                MistralLarge4Ffn::Moe(Box::new(MistralLarge4Moe::load(
                    &vb_l.pp(layer_idx),
                    cfg,
                    layer_idx,
                    &*mapper,
                    real_device.clone(),
                    loading_isq,
                    &comm,
                )?))
            };

            layers.push(MistralLarge4Layer {
                input_layernorm,
                self_attn,
                post_attention_layernorm,
                ffn,
                full_indexer_slot: full_slot,
            });
        }

        let kv_width = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
        let use_mla_layout = real_device.is_cuda();
        let metadata = ModelConfigMetadata {
            max_seq_len: cfg.max_position_embeddings,
            num_layers: n_layers,
            hidden_size: cfg.hidden_size,
            num_kv_heads: 1,
            num_attn_heads: cfg.num_attention_heads,
            sliding_window: None,
            k_head_dim: kv_width,
            v_head_dim: if use_mla_layout {
                cfg.kv_lora_rank
            } else {
                kv_width
            },
            kv_cache_layout: if use_mla_layout {
                KvCacheLayout::Mla {
                    kv_lora_rank: cfg.kv_lora_rank,
                    kpe_head_dim: cfg.qk_rope_head_dim,
                }
            } else {
                KvCacheLayout::Standard
            },
        };
        let model_config: Arc<dyn ModelConfigLike + Send + Sync> = if full_seen > 0 {
            Arc::new(AuxiliaryPagedKvCacheConfig::new(
                Arc::new(metadata.clone()),
                AuxiliaryPagedLayers {
                    count: full_seen,
                    num_attn_heads: 1,
                    num_kv_heads: 1,
                    head_dim: cfg.dsa.head_dim,
                    attended: false,
                    on_fattn: false,
                    gathers_kept_cells: true,
                    pooled_ratio: 1,
                },
            ))
        } else {
            Arc::new(metadata.clone())
        };

        let cache = EitherCache::Normal(NormalCache::new(n_layers, cfg.max_position_embeddings));
        let indexer_cache = std::sync::Mutex::new(
            (0..full_seen)
                .map(|_| {
                    KvCache::new_normal(
                        2,
                        cfg.max_position_embeddings,
                        cfg.max_position_embeddings.min(256),
                    )
                })
                .collect(),
        );

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            final_logit_softcapping: cfg.softmax_tanh_gating.filter(|&c| c > 0.0),
            cache,
            indexer_cache,
            mapper,
            cfg: metadata,
            model_config,
            max_seq_len: cfg.max_position_embeddings,
            device: real_device,
            dtype,
        })
    }

    pub fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let mut x = self.embed_tokens.embedding_forward(input_ids, self.dtype)?;
        let (_, q_len, _) = x.dims3()?;
        let mut cache = self.cache.normal();
        let mut idx_cache = self
            .indexer_cache
            .lock()
            .expect("indexer_cache lock poisoned");
        // Reset eager indexer cache on fresh prompts (seqlen_offsets all 0).
        if ctx.seqlen_offsets().iter().all(|&o| o == 0) {
            for c in idx_cache.iter_mut() {
                c.reset();
            }
        }
        let mask_cache = ctx.mask_cache(&cache.0);
        let full_mask = CausalMasker.make_causal_mask(
            input_ids,
            &mask_cache,
            x.dtype(),
            &CausalMaskConfig::default(),
        )?;
        let full_mapped = DeviceMappedMask::new(full_mask, &*self.mapper)?;
        let mut prev_selection: Option<IndexerSelection> = None;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            x = self.mapper.map(x, layer_idx)?;
            let mask = full_mapped.get(x.device());
            let positions =
                ctx.text_positions_from_offsets(ctx.seqlen_offsets(), q_len, x.device())?;
            let residual = x.clone();
            let hidden = layer.input_layernorm.forward(&x)?;
            let attn = layer.self_attn.forward(
                &hidden,
                &positions,
                &mask,
                &mut cache.0,
                &mut idx_cache,
                &mut prev_selection,
                ctx,
                layer_idx,
                layer.full_indexer_slot,
            )?;
            x = (residual + attn)?;
            let residual = x.clone();
            let hidden = layer.post_attention_layernorm.forward(&x)?;
            let ffn = layer.ffn.forward(&hidden)?;
            x = (residual + ffn)?;
        }

        let x = self.mapper.cast_nm_device(&x, false)?;
        let x = self.norm.forward(&x)?;
        let x = ctx.logits(&x)?;
        let mut logits = ctx.lm_head(&*self.lm_head, &x)?;
        if let Some(cap) = self.final_logit_softcapping {
            logits =
                ((logits.to_dtype(DType::F32)? / cap)?.tanh()? * cap)?.to_dtype(logits.dtype())?;
        }
        Ok(logits)
    }
}

impl IsqModel for MistralLarge4Model {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_m = uvb.pp("model");
        uvb_m.pp("embed_tokens").add(&self.embed_tokens);
        uvb_m.pp("norm").add(&self.norm);
        for (idx, layer) in self.layers.iter().enumerate() {
            let uvb_l = uvb_m.pp("layers").pp(idx);
            uvb_l.pp("input_layernorm").add(&layer.input_layernorm);
            uvb_l
                .pp("post_attention_layernorm")
                .add(&layer.post_attention_layernorm);
            layer.self_attn.add_residual(&uvb_l.pp("self_attn"));
            layer.ffn.add_residual(&uvb_l.pp("mlp"));
        }
        uvb.to_safetensors()
    }
}

impl NormalModel for MistralLarge4Model {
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
        self.model_config.clone()
    }

    fn supports_packed_prefill(&self) -> bool {
        false
    }
}

impl SpeculativeTargetMixin for MistralLarge4Model {}
impl BlockDiffusionMixin for MistralLarge4Model {}

impl AnyMoeBaseModelMixin for MistralLarge4Model {
    fn get_mlps(&self) -> Vec<&dyn MlpLayer> {
        Vec::new()
    }

    fn get_mlps_mut(&mut self) -> Vec<&mut Box<dyn MlpLayer>> {
        Vec::new()
    }

    fn amoe_lora_targets(&self) -> &'static [AnyMoeLoraTarget] {
        &[]
    }

    fn amoe_fine_tuned_expert(
        &self,
        _layer: usize,
        _base: &dyn MlpLayer,
        _vb: ShardedVarBuilder,
    ) -> Result<Box<dyn MlpLayer>> {
        inference_tensor::bail!("AnyMoE is not supported for MistralLarge4Model")
    }

    fn amoe_supported(&self) -> bool {
        false
    }
}
