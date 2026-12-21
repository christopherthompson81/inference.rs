//! MiniMax-Text-01 and MiniMax-M1 (`MiniMaxText01ForCausalLM`, `MiniMaxM1ForCausalLM`,
//! `MiniMaxForCausalLM`): hybrid lightning linear attention and softmax GQA with partial RoPE,
//! scaled post-norm residuals, and Mixtral-named top-k softmax MoE.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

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
    kv_cache::{
        EitherCache, HybridCache, HybridCacheConfig, HybridLayerCache, HybridLayerType, KvCache,
        RecurrentLayerConfig, RecurrentStateSpec,
    },
    layers::{
        self, Activation, CausalMasker, RmsNorm, RotaryEmbedding, Sdpa,
        embedding_with_legacy_tied_uqff,
        masker::{CausalMaskConfig, PastKvLenCache},
    },
    model::{ForwardMaskCache, IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel},
    moe::{ExpertProjNames, MoEExperts, MoEExpertsConfig},
    ops::{MoeRouterScoreFunction, MoeRouterSelectedWeight, MoeRouterTopKConfig},
    paged_attention::{
        AttentionImplementation, HybridPagedKvCacheConfig, KvCacheLayout, ModelConfigLike,
        ModelConfigMetadata, PagedAttention, PagedAttentionInputMetadata,
    },
    serde_default_fn,
    utils::{progress::NiceProgressBar, unvarbuilder::UnVarBuilder},
};

const DEFAULT_RMS_NORM_EPS: f64 = 1e-5;
const DEFAULT_LIGHTNING_NORM_EPS: f64 = 1e-6;
const DEFAULT_ROPE_THETA: f64 = 1_000_000.0;
const DEFAULT_MAX_POSITIONS: usize = 131_072;
const DEFAULT_BLOCK_SIZE: usize = 256;
const DEFAULT_FULL_ATTN_INTERVAL: usize = 8;
const MAX_ROPE_TABLE_POSITIONS: usize = 131_072;
const STATE_DTYPE: DType = DType::F32;
const MOE_MODULE: &str = "block_sparse_moe";
const SLOPE_LAYER_EPS: f64 = 1e-5;

serde_default_fn!(Activation, default_silu, Activation::Silu);
serde_default_fn!(f64, default_rms_norm_eps, DEFAULT_RMS_NORM_EPS);
serde_default_fn!(usize, default_max_positions, DEFAULT_MAX_POSITIONS);
serde_default_fn!(usize, default_block_size, DEFAULT_BLOCK_SIZE);
serde_default_fn!(bool, default_true, true);
serde_default_fn!(f64, default_one_f64, 1.0);

#[derive(Debug, Clone, Default, Serialize, inference_json::FromJson)]
pub struct MiniMax01RopeParameters {
    pub rope_type: Option<String>,
    pub rope_theta: Option<f64>,
    pub partial_rotary_factor: Option<f64>,
}

#[derive(Debug, Clone, Default, Serialize, inference_json::FromJson)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: Option<usize>,
    pub head_dim: Option<usize>,
    #[serde(default = "default_silu")]
    pub hidden_act: Activation,
    #[serde(default = "default_max_positions")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    pub rope_theta: Option<f64>,
    pub rotary_dim: Option<usize>,
    pub rope_parameters: Option<MiniMax01RopeParameters>,
    pub rope_scaling: Option<MiniMax01RopeParameters>,
    #[serde(alias = "num_experts")]
    pub num_local_experts: usize,
    pub num_experts_per_tok: usize,
    pub attn_type_list: Option<Vec<u8>>,
    pub layer_types: Option<Vec<String>>,
    pub full_attention_interval: Option<usize>,
    #[serde(default = "default_block_size")]
    pub block_size: usize,
    #[serde(default = "default_true")]
    pub postnorm: bool,
    #[serde(default = "default_one_f64", alias = "full_attn_alpha_factor")]
    pub layernorm_full_attention_alpha: f64,
    #[serde(default = "default_one_f64", alias = "full_attn_beta_factor")]
    pub layernorm_full_attention_beta: f64,
    #[serde(default = "default_one_f64", alias = "linear_attn_alpha_factor")]
    pub layernorm_linear_attention_alpha: f64,
    #[serde(default = "default_one_f64", alias = "linear_attn_beta_factor")]
    pub layernorm_linear_attention_beta: f64,
    #[serde(default = "default_one_f64", alias = "mlp_alpha_factor")]
    pub layernorm_mlp_alpha: f64,
    #[serde(default = "default_one_f64", alias = "mlp_beta_factor")]
    pub layernorm_mlp_beta: f64,
    #[serde(default)]
    pub shared_intermediate_size: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl Config {
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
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
        self.rope_parameters
            .as_ref()
            .and_then(|p| p.partial_rotary_factor)
            .or_else(|| {
                self.rope_scaling
                    .as_ref()
                    .and_then(|p| p.partial_rotary_factor)
            })
            .map(|factor| (head_dim as f64 * factor).round() as usize)
            .unwrap_or(head_dim)
    }

    pub fn is_full_attention(&self, layer: usize) -> bool {
        if let Some(types) = &self.layer_types {
            return types
                .get(layer)
                .is_some_and(|t| t.as_str() == "full_attention");
        }
        if let Some(list) = &self.attn_type_list {
            return list.get(layer).copied() == Some(1);
        }
        let interval = self
            .full_attention_interval
            .unwrap_or(DEFAULT_FULL_ATTN_INTERVAL);
        (layer + 1).is_multiple_of(interval)
    }

    pub fn linear_layers(&self) -> usize {
        (0..self.num_hidden_layers)
            .filter(|&layer| !self.is_full_attention(layer))
            .count()
    }

    /// A sequence's recurrent state bytes across all lightning attention layers.
    pub fn recurrent_state_bytes(&self, dtype: DType) -> usize {
        let head_dim = self.head_dim();
        let matrix = self.num_attention_heads * head_dim * head_dim * STATE_DTYPE.size_in_bytes();
        self.linear_layers() * (dtype.size_in_bytes() + matrix)
    }

    pub fn validate(&self) -> Result<()> {
        if self.block_size == 0 {
            inference_tensor::bail!("MiniMax-01 block_size must be positive");
        }
        if self.shared_intermediate_size > 0 {
            inference_tensor::bail!(
                "MiniMax-01 shared_intermediate_size ({}) is not supported",
                self.shared_intermediate_size
            );
        }
        let head_dim = self.head_dim();
        let rotary_dim = self.effective_rotary_dim();
        if rotary_dim == 0 || rotary_dim > head_dim || !rotary_dim.is_multiple_of(2) {
            inference_tensor::bail!(
                "MiniMax-01 rotary_dim ({rotary_dim}) must be positive, even, and <= head_dim ({head_dim})"
            );
        }
        if let Some(types) = &self.layer_types {
            if types.len() != self.num_hidden_layers {
                inference_tensor::bail!(
                    "MiniMax-01 layer_types length ({}) does not match num_hidden_layers ({})",
                    types.len(),
                    self.num_hidden_layers
                );
            }
            for t in types {
                if t != "linear_attention" && t != "full_attention" {
                    inference_tensor::bail!("MiniMax-01 unsupported layer_type `{t}`");
                }
            }
        }
        if let Some(list) = &self.attn_type_list {
            if list.len() != self.num_hidden_layers {
                inference_tensor::bail!(
                    "MiniMax-01 attn_type_list length ({}) does not match num_hidden_layers ({})",
                    list.len(),
                    self.num_hidden_layers
                );
            }
            for &entry in list {
                if entry > 1 {
                    inference_tensor::bail!("MiniMax-01 unsupported attn_type_list entry {entry}");
                }
            }
        }
        if let Some(interval) = self.full_attention_interval
            && interval == 0
        {
            inference_tensor::bail!("MiniMax-01 full_attention_interval must be positive");
        }
        Ok(())
    }
}

fn lightning_slopes(num_heads: usize) -> Vec<f64> {
    fn power_of_two_slopes(n: usize) -> Vec<f64> {
        let start = 2.0_f64.powf(-(2.0_f64.powf(-(f64::from(n as u32).log2() - 3.0))));
        (0..n).map(|i| start * start.powi(i as i32)).collect()
    }
    if num_heads.is_power_of_two() {
        return power_of_two_slopes(num_heads);
    }
    let closest = 1usize << num_heads.ilog2();
    let mut slopes = power_of_two_slopes(closest);
    let extra = power_of_two_slopes(2 * closest);
    slopes.extend(extra.into_iter().step_by(2).take(num_heads - closest));
    slopes
}

fn scaled_layer_slopes(num_heads: usize, layer_idx: usize, num_layers: usize) -> Vec<f32> {
    let denom = num_layers.saturating_sub(1) as f64 + SLOPE_LAYER_EPS;
    let factor = 1.0 - layer_idx as f64 / denom + SLOPE_LAYER_EPS;
    lightning_slopes(num_heads)
        .into_iter()
        .map(|s| (s * factor) as f32)
        .collect()
}

fn chunk_decays(
    slopes: &[f32],
    m: usize,
    device: &Device,
) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
    let h = slopes.len();
    let mut q_decay = Vec::with_capacity(h * m);
    let mut k_decay = Vec::with_capacity(h * m);
    let mut diag_decay = Vec::with_capacity(h * m * m);
    let mut block_decay = Vec::with_capacity(h);
    for &s in slopes {
        for j in 0..m {
            q_decay.push((-s * (j + 1) as f32).exp());
            k_decay.push((-s * (m - 1 - j) as f32).exp());
            for u in 0..m {
                diag_decay.push(if j >= u {
                    (-s * (j - u) as f32).exp()
                } else {
                    0.0
                });
            }
        }
        block_decay.push((-s * m as f32).exp());
    }
    Ok((
        Tensor::from_vec(q_decay, (1, h, m, 1), device)?,
        Tensor::from_vec(k_decay, (1, h, m, 1), device)?,
        Tensor::from_vec(diag_decay, (1, h, m, m), device)?,
        Tensor::from_vec(block_decay, (1, h, 1, 1), device)?,
    ))
}

struct LightningAttention {
    qkv_proj: Arc<dyn QuantMethod>,
    output_gate: Arc<dyn QuantMethod>,
    out_proj: Arc<dyn QuantMethod>,
    norm: RmsNorm,
    act: Activation,
    num_heads: usize,
    head_dim: usize,
    block_size: usize,
    slope_rate_f32: Vec<f32>,
    step_decay: Tensor,
}

impl LightningAttention {
    fn load(
        cfg: &Config,
        layer_idx: usize,
        vb_attn: ShardedVarBuilder,
        vb_norm: ShardedVarBuilder,
        device: &Device,
    ) -> Result<Self> {
        let head_dim = cfg.head_dim();
        let width = cfg.num_attention_heads * head_dim;
        let q = &cfg.quantization_config;
        let qkv_proj =
            ReplicatedLayer::new(cfg.hidden_size, 3 * width, q, false, vb_attn.pp("qkv_proj"))?;
        let output_gate =
            ReplicatedLayer::new(cfg.hidden_size, width, q, false, vb_attn.pp("output_gate"))?;
        let out_proj =
            ReplicatedLayer::new(width, cfg.hidden_size, q, false, vb_attn.pp("out_proj"))?;
        let norm = RmsNorm::new(width, DEFAULT_LIGHTNING_NORM_EPS, vb_norm.pp("norm"))?;
        let slope_rate_f32 =
            scaled_layer_slopes(cfg.num_attention_heads, layer_idx, cfg.num_hidden_layers);
        let step_vals: Vec<f32> = slope_rate_f32.iter().map(|s| (-s).exp()).collect();
        let step_decay = Tensor::from_vec(step_vals, (1, cfg.num_attention_heads, 1, 1), device)?;
        Ok(Self {
            qkv_proj,
            output_gate,
            out_proj,
            norm,
            act: cfg.hidden_act,
            num_heads: cfg.num_attention_heads,
            head_dim,
            block_size: cfg.block_size,
            slope_rate_f32,
            step_decay,
        })
    }

    fn forward(&self, x: &Tensor, state: &mut Tensor) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let (h, d) = (self.num_heads, self.head_dim);
        let qkv = self.qkv_proj.forward(x)?.apply(&self.act)?;
        let qkv = qkv.reshape((b, t, h, 3 * d))?;
        let q = qkv
            .narrow(3, 0, d)?
            .transpose(1, 2)?
            .contiguous()?
            .to_dtype(STATE_DTYPE)?;
        let k = qkv
            .narrow(3, d, d)?
            .transpose(1, 2)?
            .contiguous()?
            .to_dtype(STATE_DTYPE)?;
        let v = qkv
            .narrow(3, 2 * d, d)?
            .transpose(1, 2)?
            .contiguous()?
            .to_dtype(STATE_DTYPE)?;
        let dev = x.device();

        let out = if t == 1 {
            let kt = k.transpose(2, 3)?.contiguous()?;
            let kv_cur = kt.matmul(&v)?;
            let new_state = state.broadcast_mul(&self.step_decay)?.add(&kv_cur)?;
            let out = q.matmul(&new_state)?;
            *state = new_state;
            out
        } else {
            let mut kv = state.clone();
            let mut outs = Vec::with_capacity(t.div_ceil(self.block_size));
            let mut start = 0;
            while start < t {
                let m = (t - start).min(self.block_size);
                let qi = q.narrow(2, start, m)?.contiguous()?;
                let ki = k.narrow(2, start, m)?.contiguous()?;
                let vi = v.narrow(2, start, m)?.contiguous()?;
                let (q_decay, k_decay, diag_decay, block_decay) =
                    chunk_decays(&self.slope_rate_f32, m, dev)?;
                let inter = qi.broadcast_mul(&q_decay)?.matmul(&kv)?;
                let ki_t = ki.transpose(2, 3)?.contiguous()?;
                let intra = qi.matmul(&ki_t)?.broadcast_mul(&diag_decay)?.matmul(&vi)?;
                outs.push((inter + intra)?);
                let k_dec_t = ki.broadcast_mul(&k_decay)?.transpose(2, 3)?.contiguous()?;
                let kv_cur = k_dec_t.matmul(&vi)?;
                kv = (kv.broadcast_mul(&block_decay)? + kv_cur)?;
                start += m;
            }
            *state = kv;
            if outs.len() == 1 {
                outs.pop().expect("checked non-empty")
            } else {
                let refs: Vec<&Tensor> = outs.iter().collect();
                Tensor::cat(&refs, 2)?
            }
        };

        let out = out
            .to_dtype(x.dtype())?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, t, h * d))?;
        let out = self.norm.forward(&out)?;
        let gate = inference_tensor::nn::ops::sigmoid(&self.output_gate.forward(x)?)?;
        self.out_proj.forward(&(out * gate)?)
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp("norm").add(&self.norm);
    }
}

struct MiniMax01Rotary {
    table: RotaryEmbedding,
    table_len: usize,
    inv_freq: Tensor,
    is_gpt_neox: bool,
}

impl MiniMax01Rotary {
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
        // Positions past the precomputed cap compute cos/sin on demand to avoid huge tables.
        let pos_f = positions.to_dtype(DType::F32)?.reshape(((), 1))?;
        let freqs = pos_f.matmul(&self.inv_freq)?;
        let cos = freqs.cos()?.to_dtype(q.dtype())?;
        let sin = freqs.sin()?.to_dtype(q.dtype())?;
        layers::apply_rotary_preselected_qk(q, k, &cos, &sin, self.is_gpt_neox)
    }
}

struct FullAttention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_emb: Arc<MiniMax01Rotary>,
    paged_attn: Option<PagedAttention>,
    sdpa_params: SdpaParams,
}

impl FullAttention {
    #[allow(clippy::too_many_arguments)]
    fn load(
        cfg: &Config,
        vb_attn: ShardedVarBuilder,
        rotary_emb: Arc<MiniMax01Rotary>,
        paged_attn: Option<PagedAttention>,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Self> {
        let head_dim = cfg.head_dim();
        let num_kv_heads = cfg.num_kv_heads();
        let q = &cfg.quantization_config;
        let q_proj = ColumnParallelLayer::new(
            cfg.hidden_size,
            cfg.num_attention_heads * head_dim,
            q,
            false,
            comm,
            vb_attn.pp("q_proj"),
        )?;
        let kv_shard = inference_quant::compute_kv_shard(num_kv_heads, head_dim, comm)?;
        let k_proj = ColumnParallelLayer::new_with_shard(
            cfg.hidden_size,
            num_kv_heads * head_dim,
            q,
            false,
            comm,
            kv_shard,
            vb_attn.pp("k_proj"),
        )?;
        let v_proj = ColumnParallelLayer::new_with_shard(
            cfg.hidden_size,
            num_kv_heads * head_dim,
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
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            num_heads: cfg.num_attention_heads / comm.world_size(),
            num_kv_heads: (num_kv_heads / comm.world_size()).max(1),
            head_dim,
            rotary_emb,
            paged_attn,
            sdpa_params: SdpaParams {
                n_kv_groups: inference_quant::compute_n_kv_groups(
                    num_kv_heads,
                    cfg.num_attention_heads,
                    comm,
                )?,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: None,
                sinks: None,
                chunk: None,
            },
        })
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
        let (mut q, mut k, mut v) =
            crate::ops::qkv_projections(x, &*self.q_proj, &*self.k_proj, &*self.v_proj)?;
        (q, k, v) = if seq_len != 1 {
            (
                q.reshape((b_sz, seq_len, self.num_heads, self.head_dim))?
                    .transpose(1, 2)?,
                k.reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?
                    .transpose(1, 2)?,
                v.reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?
                    .transpose(1, 2)?,
            )
        } else {
            (
                q.reshape((b_sz, self.num_heads, seq_len, self.head_dim))?,
                k.reshape((b_sz, self.num_kv_heads, seq_len, self.head_dim))?,
                v.reshape((b_sz, self.num_kv_heads, seq_len, self.head_dim))?,
            )
        };
        let max_pos = ctx.seqlen_offsets().iter().copied().max().unwrap_or(0) + seq_len;
        let rope_positions = ctx
            .text_positions(q.device(), q.dim(2)?)?
            .ok_or_else(|| inference_tensor::Error::msg("missing RoPE positions"))?;
        (q, k) = self.rotary_emb.forward(&q, &k, rope_positions, max_pos)?;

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
}

struct SparseMoeBlock {
    gate: inference_tensor::nn::Linear,
    experts: MoEExperts,
    top_k: usize,
}

impl SparseMoeBlock {
    fn load(
        cfg: &Config,
        vb_moe: ShardedVarBuilder,
        device: &Device,
        comm: &Arc<inference_quant::Comm>,
        loading_isq: bool,
    ) -> Result<Self> {
        let gate = layers::linear_no_bias(
            cfg.hidden_size,
            cfg.num_local_experts,
            vb_moe.pp("gate").set_device(device.clone()),
        )?;
        let experts = MoEExperts::new(
            &MoEExpertsConfig {
                num_experts: cfg.num_local_experts,
                num_experts_per_tok: cfg.num_experts_per_tok,
                hidden_size: cfg.hidden_size,
                moe_intermediate_size: cfg.intermediate_size,
                expert_proj_names: ExpertProjNames::MIXTRAL,
                gated: true,
            },
            vb_moe,
            device.clone(),
            comm,
            loading_isq,
            &cfg.quantization_config,
            cfg.hidden_act,
        )?;
        Ok(Self {
            gate,
            experts,
            top_k: cfg.num_experts_per_tok,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b_size, seq_len, hidden) = xs.dims3()?;
        let xs_flat = xs.reshape(((), hidden))?;
        let logits = inference_tensor::vulkan::exact_f32_products(|| self.gate.forward(&xs_flat))?;
        let topk = crate::ops::moe_router_topk(
            &logits,
            MoeRouterTopKConfig {
                top_k: self.top_k,
                score_function: MoeRouterScoreFunction::Softmax,
                selected_weight: MoeRouterSelectedWeight::Score,
                renormalize: true,
                norm_min: 0.0,
                output_scale: 1.0,
                logit_clip: None,
            },
            None,
            None,
        )?;
        self.experts
            .forward(xs, topk.values, &topk.indices)?
            .reshape((b_size, seq_len, hidden))?
            .to_dtype(xs.dtype())
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp("gate").add(&self.gate);
    }
}

enum Mixer {
    Lightning(LightningAttention),
    Full(FullAttention),
}

struct DecoderLayer {
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    mixer: Mixer,
    moe: SparseMoeBlock,
    postnorm: bool,
    attn_alpha: f64,
    attn_beta: f64,
    mlp_alpha: f64,
    mlp_beta: f64,
}

fn scale_add(residual: &Tensor, alpha: f64, update: &Tensor, beta: f64) -> Result<Tensor> {
    let lhs = if alpha == 1.0 {
        residual.clone()
    } else {
        (residual * alpha)?
    };
    let rhs = if beta == 1.0 {
        update.clone()
    } else {
        (update * beta)?
    };
    lhs + rhs
}

pub struct Model {
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<DecoderLayer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    cache: EitherCache,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
    device: Device,
    dtype: DType,
    cfg: ModelConfigMetadata,
    paged_layers: Vec<bool>,
    recurrent_state_bytes: usize,
    max_seq_len: usize,
}

impl Model {
    pub fn new(
        cfg: &Config,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        cfg.validate()?;
        let vb_m = vb.pp("model");
        let mapper = normal_loading_metadata.mapper;
        let loading_isq = normal_loading_metadata.loading_isq;
        let real_device = normal_loading_metadata.real_device.clone();
        let dtype = vb.dtype();
        let head_dim = cfg.head_dim();
        let num_kv_heads = cfg.num_kv_heads();
        let rotary_dim = cfg.effective_rotary_dim();
        let theta = cfg.effective_rope_theta() as f32;

        let embed_tokens = embedding_with_legacy_tied_uqff(
            cfg.vocab_size,
            cfg.hidden_size,
            mapper.set_nm_device(vb_m.pp("embed_tokens"), false),
            cfg.tie_word_embeddings
                .then(|| mapper.set_nm_device(vb.pp("lm_head"), false)),
            &cfg.quantization_config,
        )?;
        let lm_head = if cfg.tie_word_embeddings {
            embed_tokens.clone()
        } else {
            ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.vocab_size,
                &cfg.quantization_config,
                false,
                mapper.set_nm_device(vb.pp("lm_head"), loading_isq),
            )?
        };
        let norm = RmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            mapper.set_nm_device(vb_m.pp("norm"), false),
        )?;

        let mut ropes = std::collections::HashMap::new();
        for layer_idx in 0..cfg.num_hidden_layers {
            if !cfg.is_full_attention(layer_idx) {
                continue;
            }
            let device = mapper.device_for(layer_idx, false).unwrap_or(&real_device);
            if let std::collections::hash_map::Entry::Vacant(entry) = ropes.entry(device.location())
            {
                entry.insert(Arc::new(MiniMax01Rotary::new(
                    theta,
                    rotary_dim,
                    cfg.max_position_embeddings,
                    device,
                    is_gptx,
                    dtype,
                )?));
            }
        }

        let vb_l = vb_m.pp("layers");
        let layers = NiceProgressBar::<_, 'b'>(
            0..cfg.num_hidden_layers,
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
            let input_layernorm = RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb_norms.pp("input_layernorm"),
            )?;
            let post_attention_layernorm = RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb_norms.pp("post_attention_layernorm"),
            )?;
            let vb_attn = mapper.set_device(layer_idx, vb_layer.pp("self_attn"), loading_isq);
            let is_full = cfg.is_full_attention(layer_idx);
            let (mixer, attn_alpha, attn_beta) = if is_full {
                let rotary = ropes
                    .get(&device.location())
                    .expect("rope built for every full attention layer device")
                    .clone();
                let paged_attn = match attention_mechanism {
                    AttentionImplementation::Eager => None,
                    AttentionImplementation::PagedAttention => {
                        Some(PagedAttention::new(head_dim, &device, None)?)
                    }
                };
                (
                    Mixer::Full(FullAttention::load(
                        cfg, vb_attn, rotary, paged_attn, &comm,
                    )?),
                    cfg.layernorm_full_attention_alpha,
                    cfg.layernorm_full_attention_beta,
                )
            } else {
                (
                    Mixer::Lightning(LightningAttention::load(
                        cfg,
                        layer_idx,
                        vb_attn,
                        vb_norms.pp("self_attn"),
                        &device,
                    )?),
                    cfg.layernorm_linear_attention_alpha,
                    cfg.layernorm_linear_attention_beta,
                )
            };
            let moe = SparseMoeBlock::load(
                cfg,
                mapper.set_device(layer_idx, vb_layer.pp(MOE_MODULE), loading_isq),
                &device,
                &comm,
                loading_isq,
            )?;
            Ok(DecoderLayer {
                input_layernorm,
                post_attention_layernorm,
                mixer,
                moe,
                postnorm: cfg.postnorm,
                attn_alpha,
                attn_beta,
                mlp_alpha: cfg.layernorm_mlp_alpha,
                mlp_beta: cfg.layernorm_mlp_beta,
            })
        })?;

        let paged_layers: Vec<bool> = (0..cfg.num_hidden_layers)
            .map(|layer| cfg.is_full_attention(layer))
            .collect();
        let layer_devices: Vec<Device> = (0..cfg.num_hidden_layers)
            .map(|layer| {
                mapper
                    .device_for(layer, false)
                    .unwrap_or(&real_device)
                    .clone()
            })
            .collect();
        let cache = HybridCache::new(
            HybridCacheConfig {
                initial_capacity: None,
                layer_types: paged_layers
                    .iter()
                    .map(|&full| {
                        if full {
                            HybridLayerType::Attention
                        } else {
                            HybridLayerType::Recurrent
                        }
                    })
                    .collect(),
                max_seq_len: cfg.max_position_embeddings,
                recurrent: RecurrentLayerConfig {
                    conv_dim: 1,
                    conv_width: 1,
                    state: RecurrentStateSpec::Opaque {
                        dims: vec![cfg.num_attention_heads, head_dim, head_dim],
                    },
                    recurrent_dtype: Some(STATE_DTYPE),
                },
                auxiliary: Vec::new(),
            },
            dtype,
            &layer_devices,
        )?;
        let world_size = mapper.get_comm_for(0)?.world_size();
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            cache: EitherCache::Hybrid(Arc::new(Mutex::new(cache))),
            mapper,
            device: real_device,
            dtype,
            cfg: ModelConfigMetadata {
                max_seq_len: cfg.max_position_embeddings,
                num_layers: cfg.num_hidden_layers,
                hidden_size: cfg.hidden_size,
                num_kv_heads: (num_kv_heads / world_size).max(1),
                num_attn_heads: cfg.num_attention_heads / world_size,
                sliding_window: None,
                k_head_dim: head_dim,
                v_head_dim: head_dim,
                kv_cache_layout: KvCacheLayout::Standard,
            },
            paged_layers,
            recurrent_state_bytes: cfg.recurrent_state_bytes(dtype),
            max_seq_len: cfg.max_position_embeddings,
        })
    }

    fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let mut x = self.embed_tokens.embedding_forward(input_ids, self.dtype)?;
        let has_linear = self.paged_layers.iter().any(|&full| !full);
        let metadata = ctx.recurrent_metadata().cloned();
        if has_linear && metadata.is_none() {
            inference_tensor::bail!(
                "MiniMax-01 needs the hybrid cache's recurrent metadata for lightning layers"
            );
        }
        let mut cache = self.cache.hybrid();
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
                &*cache as &dyn PastKvLenCache,
                x.dtype(),
                &CausalMaskConfig::default(),
            )?
        };
        let mask = DeviceMappedMask::new(mask, &*self.mapper)?;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            x = self.mapper.map(x, layer_idx)?;
            let xn = layer.input_layernorm.forward(&x)?;
            let residual = if layer.postnorm { &xn } else { &x };
            let out = match &layer.mixer {
                Mixer::Full(attn) => {
                    let Some(HybridLayerCache::Attention(kv_cache)) = cache.get_mut(layer_idx)
                    else {
                        inference_tensor::bail!("MiniMax-01 layer {layer_idx} has no KV cache");
                    };
                    attn.forward(&xn, &mask.get(xn.device()), kv_cache, ctx, layer_idx)?
                }
                Mixer::Lightning(attn) => {
                    let metadata = metadata
                        .as_ref()
                        .expect("checked above: lightning layers require recurrent metadata");
                    let indices = cache.state_indices_for_layer(layer_idx)?.ok_or_else(|| {
                        inference_tensor::Error::msg(format!(
                            "MiniMax-01 layer {layer_idx} has no recurrent state indices"
                        ))
                    })?;
                    let Some(HybridLayerCache::Recurrent(pool)) = cache.get_mut(layer_idx) else {
                        inference_tensor::bail!("MiniMax-01 layer {layer_idx} is not recurrent");
                    };
                    // Copy gathered state so updates never mutate a snapshotted row in place.
                    let mut state = pool.gather_recurrent_state(&indices)?.copy()?;
                    let out = attn.forward(&xn, &mut state)?;
                    pool.scatter_recurrent_state_with_host_indices(
                        &indices,
                        metadata.state_indices_host(),
                        &state,
                    )?;
                    out
                }
            };
            let x_attn = scale_add(residual, layer.attn_alpha, &out, layer.attn_beta)?;
            let fn_in = layer.post_attention_layernorm.forward(&x_attn)?;
            let mlp_residual = if layer.postnorm { &fn_in } else { &x_attn };
            let mlp_out = layer.moe.forward(&fn_in)?;
            x = scale_add(mlp_residual, layer.mlp_alpha, &mlp_out, layer.mlp_beta)?;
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
        let uvb_m = uvb.pp("model");
        uvb_m.pp("embed_tokens").add(&self.embed_tokens);
        uvb_m.pp("norm").add(&self.norm);
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let uvb_l = uvb_m.pp("layers").pp(layer_idx);
            uvb_l.pp("input_layernorm").add(&layer.input_layernorm);
            uvb_l
                .pp("post_attention_layernorm")
                .add(&layer.post_attention_layernorm);
            if let Mixer::Lightning(attn) = &layer.mixer {
                attn.add_residual(&uvb_l.pp("self_attn"));
            }
            layer.moe.add_residual(&uvb_l.pp(MOE_MODULE));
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
        Arc::new(
            HybridPagedKvCacheConfig::new(self.cfg.clone(), self.paged_layers.clone())
                .with_recurrent_state_bytes(self.recurrent_state_bytes),
        )
    }
}

impl crate::amoe::AnyMoeBaseModelMixin for Model {}
