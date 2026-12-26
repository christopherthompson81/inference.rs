//! Gated DeltaProduct (NemoChonk's recurrent layers): the gated delta rule with several updates per token, a product of
//! Householder-like steps. A token decays its state before the first update and reads it after the last, so each token
//! runs as that many of GDN's own steps, on GDN's conv, recurrence and hybrid-pool state.

use std::sync::Arc;

use inference_quant::{QuantMethod, QuantizedConfig, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, Result, Tensor};

use super::backend::{apply_recurrence, causal_conv1d, l2_norm};
use super::config::{GdnDims, GdnVHeadLayout};
use super::{GdnLayerCache, RecurrentBatchKind};
use crate::kv_cache::RecurrentStateLayout;

const QK_NORM_EPS: f64 = 1e-6;
const PACKED_CONV: &str = "conv1d";
// the decay's rate per head, or the log of its size that the published checkpoints hold
const DECAY_RATE: &str = "rate";
const DECAY_LOG: &str = "A_log";
// the convs over q, k and v, packed in this order
const CONVS: [&str; 3] = ["q_conv1d", "k_conv1d", "v_conv1d"];

/// A Gated DeltaProduct layer's widths.
#[derive(Clone, Debug)]
pub struct GdpConfig {
    pub hidden_size: usize,
    pub heads: usize,
    pub k_head_dim: usize,
    pub v_head_dim: usize,
    pub conv_kernel: usize,
    /// Updates of the state per token.
    pub householder: usize,
    /// k, v and beta hold every head of an update together (llama.cpp's order), not every update of a head.
    pub updates_outermost: bool,
    pub decay_lower_bound: Option<f64>,
    pub norm_eps: f64,
    pub quantization_config: Option<QuantizedConfig>,
}

impl GdpConfig {
    fn q_width(&self) -> usize {
        self.heads * self.k_head_dim
    }

    fn v_width(&self) -> usize {
        self.heads * self.v_head_dim
    }

    // q's, k's and v's conv channels
    fn conv_widths(&self) -> [usize; 3] {
        let k = self.q_width() * self.householder;
        [self.q_width(), k, self.v_width() * self.householder]
    }

    /// The conv channels a sequence's state holds.
    pub fn conv_dim(&self) -> usize {
        self.conv_widths().iter().sum()
    }

    /// Elements of the matrix states a sequence holds.
    pub fn state_elems(&self) -> usize {
        self.heads * self.k_head_dim * self.v_head_dim
    }

    /// Zeroed states for `batch` sequences.
    pub fn fresh_state(
        &self,
        batch: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<GdnLayerCache> {
        Ok(GdnLayerCache::gathered(
            Tensor::zeros((batch, self.conv_dim(), self.conv_kernel), dtype, device)?,
            Tensor::zeros(
                (batch, self.heads, self.k_head_dim, self.v_head_dim),
                DType::F32,
                device,
            )?,
            RecurrentStateLayout::GdnKeyMajor,
        ))
    }

    fn dims(&self) -> GdnDims {
        GdnDims {
            hidden_size: self.hidden_size,
            num_k_heads: self.heads,
            num_v_heads: self.heads,
            head_k_dim: self.k_head_dim,
            head_v_dim: self.v_head_dim,
            conv_kernel_size: self.conv_kernel,
            key_dim: self.q_width(),
            value_dim: self.v_width(),
            conv_dim: self.conv_dim(),
            v_per_group: 1,
            v_head_layout: GdnVHeadLayout::Grouped,
        }
    }
}

pub struct GatedDeltaProduct {
    wq: Arc<dyn QuantMethod>,
    wk: Arc<dyn QuantMethod>,
    wv: Arc<dyn QuantMethod>,
    // `(conv channels, 1, kernel)`: q's, k's and v's
    conv_weight: Tensor,
    w_beta: Arc<dyn QuantMethod>,
    w_decay: Arc<dyn QuantMethod>,
    // `(1, 1, heads)`, f32
    dt_bias: Tensor,
    decay_rate: Tensor,
    wo_gate: Arc<dyn QuantMethod>,
    // one scale per output channel, over a norm of each head
    o_norm: Tensor,
    wo: Arc<dyn QuantMethod>,
    cfg: GdpConfig,
}

/// A step's projections before the conv, which advance the states again over the rows a verify step keeps.
#[derive(Clone)]
pub struct GdpReplayInputs {
    mixed: Tensor,
    beta: Tensor,
    decay: Tensor,
}

impl GdpReplayInputs {
    fn map(&self, f: impl Fn(&Tensor) -> Result<Tensor>) -> Result<Self> {
        Ok(Self {
            mixed: f(&self.mixed)?,
            beta: f(&self.beta)?,
            decay: f(&self.decay)?,
        })
    }

    pub fn select_rows(&self, rows: &Tensor) -> Result<Self> {
        self.map(|t| t.contiguous()?.index_select(rows, 0))
    }
}

impl GatedDeltaProduct {
    /// Reads the layer's projections from `vb` and what ISQ leaves alone from `vb_plain`, both the layer's prefix.
    pub fn load(
        cfg: &GdpConfig,
        vb: ShardedVarBuilder,
        vb_plain: ShardedVarBuilder,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let [q_width, k_width, v_width] = cfg.conv_widths();
        let proj = |size_in, size_out, name: &str| {
            let quantization = &cfg.quantization_config;
            ReplicatedLayer::new(size_in, size_out, quantization, false, vb.pp(name))
        };
        let packed = vb_plain.pp(PACKED_CONV);
        let conv_weight = if packed.contains_tensor("weight") {
            packed.get_unchecked("weight")?
        } else {
            let convs = CONVS
                .iter()
                .zip(cfg.conv_widths())
                .map(|(name, width)| {
                    vb_plain
                        .pp(name)
                        .get_unchecked("weight")?
                        .reshape((width, cfg.conv_kernel))
                })
                .collect::<Result<Vec<_>>>()?;
            Tensor::cat(&convs, 0)?
        }
        .reshape((cfg.conv_dim(), 1, cfg.conv_kernel))?;
        let vb_decay = vb_plain.pp("decay").set_dtype(DType::F32);
        let per_head = |name: &str| vb_decay.get(cfg.heads, name)?.reshape((1, 1, cfg.heads));
        let decay_rate = if vb_decay.contains_tensor(DECAY_RATE) {
            per_head(DECAY_RATE)?
        } else {
            per_head(DECAY_LOG)?.exp()?.neg()?
        };
        Ok(Self {
            wq: proj(h, q_width, "wq")?,
            wk: proj(h, k_width, "wk")?,
            wv: proj(h, v_width, "wv")?,
            conv_weight,
            w_beta: proj(h, cfg.heads * cfg.householder, "w_beta")?,
            w_decay: proj(h, cfg.heads, "w_decay")?,
            dt_bias: per_head("dt_bias")?,
            decay_rate,
            wo_gate: proj(h, cfg.v_width(), "wo_gate")?,
            o_norm: vb_plain.pp("o_norm").get(cfg.v_width(), "weight")?,
            wo: proj(cfg.v_width(), h, "wo")?,
            cfg: cfg.clone(),
        })
    }

    fn project(&self, x: &Tensor) -> Result<GdpReplayInputs> {
        let mixed = [&self.wq, &self.wk, &self.wv]
            .into_iter()
            .map(|proj| proj.forward(x))
            .collect::<Result<Vec<_>>>()?;
        Ok(GdpReplayInputs {
            mixed: Tensor::cat(&mixed, D::Minus1)?,
            beta: self.w_beta.forward(x)?,
            decay: self.w_decay.forward(x)?,
        })
    }

    // `(batch, tokens, updates * heads * width)` in the checkpoint's order as `(batch, tokens * updates, heads, width)`
    fn updates(&self, xs: &Tensor, width: usize) -> Result<Tensor> {
        let (batch, tokens, _) = xs.dims3()?;
        let (heads, updates) = (self.cfg.heads, self.cfg.householder);
        let xs = if self.cfg.updates_outermost {
            xs.reshape((batch, tokens, updates, heads, width))?
        } else {
            xs.reshape((batch, tokens, heads, updates, width))?
                .transpose(2, 3)?
                .contiguous()?
        };
        xs.reshape((batch, tokens * updates, heads, width))
    }

    // `(batch, tokens, heads, width)` in one of a token's updates, `at`, and zeros in the others
    fn in_update(&self, xs: &Tensor, at: usize) -> Result<Tensor> {
        let (batch, tokens, heads, width) = xs.dims4()?;
        let updates = self.cfg.householder;
        xs.unsqueeze(2)?
            .pad_with_zeros(2, at, updates - 1 - at)?
            .reshape((batch, tokens * updates, heads, width))
    }

    /// The state's reads, `(batch, tokens, heads * v_head_dim)`, `cache` advanced.
    fn run_core(
        &self,
        inputs: &GdpReplayInputs,
        cache: &mut GdnLayerCache,
        batch_kind: RecurrentBatchKind,
    ) -> Result<Tensor> {
        let cfg = &self.cfg;
        let (batch, tokens, _) = inputs.mixed.dims3()?;
        let dims = cfg.dims();
        let convolved = causal_conv1d(&inputs.mixed, &self.conv_weight, &dims, cache, batch_kind)?
            .to_dtype(DType::F32)?;
        let [q_width, k_width, v_width] = cfg.conv_widths();
        let part = |at, width| convolved.narrow(D::Minus1, at, width);
        let q = part(0, q_width)?.reshape((batch, tokens, cfg.heads, cfg.k_head_dim))?;
        let k = self.updates(&part(q_width, k_width)?, cfg.k_head_dim)?;
        let v = self.updates(&part(q_width + k_width, v_width)?, cfg.v_head_dim)?;

        let beta = inference_tensor::nn::ops::sigmoid(&inputs.beta.to_dtype(DType::F32)?)?;
        let beta = self.updates(&beta, 1)?.squeeze(3)?;
        let decay = inputs
            .decay
            .to_dtype(DType::F32)?
            .broadcast_add(&self.dt_bias)?;
        let decay = super::backend::softplus(&decay)?.broadcast_mul(&self.decay_rate)?;
        let decay = match cfg.decay_lower_bound {
            Some(bound) => decay.clamp(bound, 0.)?,
            None => decay,
        };
        let decay = self.in_update(&decay.unsqueeze(3)?, 0)?.squeeze(3)?;

        let last = cfg.householder - 1;
        let steps = tokens * cfg.householder;
        let reads = apply_recurrence(
            &self.in_update(&l2_norm(&q, QK_NORM_EPS)?, last)?,
            &l2_norm(&k, QK_NORM_EPS)?,
            &v,
            &decay,
            &beta,
            &dims,
            batch,
            steps,
            cache,
            DType::F32,
        )?;
        reads
            .contiguous()?
            .reshape((batch, tokens, cfg.householder, cfg.v_width()))?
            .narrow(2, last, 1)?
            .squeeze(2)
    }

    fn output(&self, x: &Tensor, reads: &Tensor) -> Result<Tensor> {
        let (batch, tokens, width) = reads.dims3()?;
        let gate = self.wo_gate.forward(x)?.to_dtype(DType::F32)?.silu()?;
        let gated =
            (reads * gate)?.reshape((batch, tokens, self.cfg.heads, self.cfg.v_head_dim))?;
        let rms = (gated.sqr()?.mean_keepdim(D::Minus1)? + self.cfg.norm_eps)?.sqrt()?;
        let normed = gated
            .broadcast_div(&rms)?
            .reshape((batch, tokens, width))?
            .broadcast_mul(&self.o_norm.to_dtype(DType::F32)?)?;
        self.wo.forward(&normed.to_dtype(x.dtype())?)
    }

    /// `x` normed `(b, s, hidden)` through the layer, `cache` the sequences' conv and recurrent state (advanced).
    pub fn forward(
        &self,
        x: &Tensor,
        cache: &mut GdnLayerCache,
        batch_kind: RecurrentBatchKind,
    ) -> Result<Tensor> {
        self.forward_replayable(x, cache, batch_kind)
            .map(|(out, _)| out)
    }

    /// Runs the layer and returns the projected inputs so [`Self::replay`] can restore a prefix of the step.
    pub fn forward_replayable(
        &self,
        x: &Tensor,
        cache: &mut GdnLayerCache,
        batch_kind: RecurrentBatchKind,
    ) -> Result<(Tensor, GdpReplayInputs)> {
        let inputs = self.project(x)?;
        let reads = self.run_core(&inputs, cache, batch_kind)?;
        Ok((self.output(x, &reads)?, inputs))
    }

    /// Re-advances `cache` across the first `keep_rows` tokens of a prior [`Self::forward_replayable`] call.
    pub fn replay(
        &self,
        inputs: &GdpReplayInputs,
        cache: &mut GdnLayerCache,
        keep_rows: usize,
    ) -> Result<()> {
        if keep_rows == 0 {
            return Ok(());
        }
        let kept = inputs.map(|t| t.narrow(1, 0, keep_rows))?;
        self.run_core(&kept, cache, RecurrentBatchKind::SpeculativeDecode)?;
        Ok(())
    }

    /// The tensors ISQ leaves alone, under the layer's prefix.
    pub fn add_residual(&self, uvb: &crate::utils::unvarbuilder::UnVarBuilder) {
        uvb.pp(PACKED_CONV)
            .add_tensor("weight", self.conv_weight.clone());
        let decay = uvb.pp("decay");
        for (name, tensor) in [("dt_bias", &self.dt_bias), (DECAY_RATE, &self.decay_rate)] {
            if let Ok(tensor) = tensor.flatten_all() {
                decay.add_tensor(name, tensor);
            }
        }
        uvb.pp("o_norm").add_tensor("weight", self.o_norm.clone());
    }
}
