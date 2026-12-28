//! Kimi Delta Attention: GDN's delta rule with a decay per key channel. Its own q, k and v convs run as one over the
//! packed q|k|v, on GDN's conv and its hybrid-pool state; the recurrence and the gated output norm are
//! [`crate::ops::kda`].

use std::sync::Arc;

use inference_quant::{QuantMethod, QuantizedConfig, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, Result, Tensor};

use super::config::{GdnDims, GdnVHeadLayout};
use super::{GdnLayerCache, RecurrentBatchKind};
use crate::kv_cache::RecurrentStateLayout;

// the convs over q, k and v, packed in this order
const CONVS: [&str; 3] = ["q_conv1d", "k_conv1d", "v_conv1d"];

/// A KDA layer's widths.
#[derive(Clone)]
pub struct KdaConfig {
    pub hidden_size: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub norm_eps: f64,
    pub full_rank_forget: bool,
    pub full_rank_gate: bool,
    /// Low-rank bottleneck width for `f_a_proj`/`f_b_proj`; defaults to `head_dim`.
    pub decay_rank: Option<usize>,
    pub gate_lower_bound: Option<f32>,
    /// Raon Delta Attention: separate write gate `rda_w_proj` folded into `v`.
    pub rda_write_gate: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl KdaConfig {
    pub fn width(&self) -> usize {
        self.heads * self.head_dim
    }

    /// The conv channels a sequence's state holds: q, k and v.
    pub fn conv_dim(&self) -> usize {
        3 * self.width()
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
                (batch, self.heads, self.head_dim, self.head_dim),
                DType::F32,
                device,
            )?,
            RecurrentStateLayout::Opaque,
        ))
    }

    fn dims(&self) -> GdnDims {
        let width = self.width();
        GdnDims {
            hidden_size: self.hidden_size,
            num_k_heads: self.heads,
            num_v_heads: self.heads,
            head_k_dim: self.head_dim,
            head_v_dim: self.head_dim,
            conv_kernel_size: self.conv_kernel,
            key_dim: width,
            value_dim: width,
            conv_dim: self.conv_dim(),
            v_per_group: 1,
            v_head_layout: GdnVHeadLayout::Grouped,
        }
    }
}

/// A low-rank projection, `up(down(x))`.
struct LowRank {
    down: Arc<dyn QuantMethod>,
    up: Arc<dyn QuantMethod>,
}

impl LowRank {
    fn load(cfg: &KdaConfig, name: char, rank: usize, vb: &ShardedVarBuilder) -> Result<Self> {
        let q = &cfg.quantization_config;
        Ok(Self {
            down: ReplicatedLayer::new(
                cfg.hidden_size,
                rank,
                q,
                false,
                vb.pp(format!("{name}_a_proj")),
            )?,
            up: ReplicatedLayer::new(rank, cfg.width(), q, false, vb.pp(format!("{name}_b_proj")))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.up.forward(&self.down.forward(x)?)
    }
}

/// The forget or the output gate's projection: LoRA-like `{name}_a_proj` and `{name}_b_proj`, or one `{name}_proj`.
enum KdaGate {
    LowRank(LowRank),
    Full(Arc<dyn QuantMethod>),
}

impl KdaGate {
    fn load(
        cfg: &KdaConfig,
        name: char,
        full_rank: bool,
        rank: usize,
        vb: &ShardedVarBuilder,
    ) -> Result<Self> {
        if !full_rank {
            return Ok(Self::LowRank(LowRank::load(cfg, name, rank, vb)?));
        }
        Ok(Self::Full(ReplicatedLayer::new(
            cfg.hidden_size,
            cfg.width(),
            &cfg.quantization_config,
            false,
            vb.pp(format!("{name}_proj")),
        )?))
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::LowRank(lr) => lr.forward(x),
            Self::Full(proj) => proj.forward(x),
        }
    }
}

pub struct KimiDeltaAttention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    // `(3 width, 1, kernel)`: q's, k's and v's
    conv_weight: Tensor,
    forget: KdaGate,
    gate: KdaGate,
    b_proj: Arc<dyn QuantMethod>,
    rda_w_proj: Option<Arc<dyn QuantMethod>>,
    dt_bias: Tensor,
    a_log: Tensor,
    o_norm: Tensor,
    o_proj: Arc<dyn QuantMethod>,
    cfg: KdaConfig,
}

/// Saved inputs of a speculative KDA forward pass so rejected draft rows can be rolled back.
#[derive(Clone)]
pub struct KdaReplayInputs {
    mixed: Tensor,
    f: Tensor,
    gate: Tensor,
    b: Tensor,
    delta: Option<Tensor>,
}

impl KdaReplayInputs {
    pub fn select_rows(&self, rows: &Tensor) -> Result<Self> {
        Ok(Self {
            mixed: self.mixed.contiguous()?.index_select(rows, 0)?,
            f: self.f.contiguous()?.index_select(rows, 0)?,
            gate: self.gate.contiguous()?.index_select(rows, 0)?,
            b: self.b.contiguous()?.index_select(rows, 0)?,
            delta: self
                .delta
                .as_ref()
                .map(|d| d.contiguous()?.index_select(rows, 0))
                .transpose()?,
        })
    }
}

impl KimiDeltaAttention {
    pub fn load(cfg: &KdaConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let (h, width) = (cfg.hidden_size, cfg.width());
        let q = &cfg.quantization_config;
        let proj = |name: &str| ReplicatedLayer::new(h, width, q, false, vb.pp(name));
        let packed_conv_vb = vb.pp("conv1d");
        let conv_weight = if packed_conv_vb.contains_tensor("weight") {
            packed_conv_vb
                .get_unchecked("weight")?
                .reshape((cfg.conv_dim(), 1, cfg.conv_kernel))?
        } else {
            let convs = CONVS
                .iter()
                .map(|name| {
                    vb.pp(name)
                        .get_unchecked("weight")?
                        .reshape((width, 1, cfg.conv_kernel))
                })
                .collect::<Result<Vec<_>>>()?;
            Tensor::cat(&convs, 0)?
        };
        let fg_vb = vb.pp("forget_gate");
        let forget_vb = if fg_vb.contains_tensor("dt_bias") || fg_vb.contains_tensor("A_log") {
            fg_vb
        } else {
            vb.clone()
        };
        let decay_rank = cfg.decay_rank.unwrap_or(cfg.head_dim);
        let rda_w_proj = cfg
            .rda_write_gate
            .then(|| ReplicatedLayer::new(h, cfg.heads, q, false, vb.pp("rda_w_proj")))
            .transpose()?;
        let f32 = |t: Tensor| t.to_dtype(DType::F32);
        Ok(Self {
            q_proj: proj("q_proj")?,
            k_proj: proj("k_proj")?,
            v_proj: proj("v_proj")?,
            conv_weight,
            forget: KdaGate::load(cfg, 'f', cfg.full_rank_forget, decay_rank, &forget_vb)?,
            gate: KdaGate::load(cfg, 'g', cfg.full_rank_gate, cfg.head_dim, &vb)?,
            b_proj: ReplicatedLayer::new(h, cfg.heads, q, false, vb.pp("b_proj"))?,
            rda_w_proj,
            dt_bias: f32(forget_vb.get(width, "dt_bias")?)?,
            a_log: f32(forget_vb.get_unchecked("A_log")?.flatten_all()?)?,
            o_norm: f32(vb.pp("o_norm").get(cfg.head_dim, "weight")?)?,
            o_proj: ReplicatedLayer::new(width, h, q, false, vb.pp("o_proj"))?,
            cfg: cfg.clone(),
        })
    }

    fn project(&self, x: &Tensor) -> Result<KdaReplayInputs> {
        let mixed = Tensor::cat(
            &[
                self.q_proj.forward(x)?,
                self.k_proj.forward(x)?,
                self.v_proj.forward(x)?,
            ],
            D::Minus1,
        )?;
        let f = self.forget.forward(x)?;
        let gate = self.gate.forward(x)?;
        let b = self.b_proj.forward(x)?;
        let delta = self
            .rda_w_proj
            .as_ref()
            .map(|proj| proj.forward(x))
            .transpose()?;
        Ok(KdaReplayInputs {
            mixed,
            f,
            gate,
            b,
            delta,
        })
    }

    fn run_core(
        &self,
        inputs: &KdaReplayInputs,
        cache: &mut GdnLayerCache,
        batch_kind: RecurrentBatchKind,
    ) -> Result<Tensor> {
        let width = self.cfg.width();
        let convolved = super::backend::causal_conv1d(
            &inputs.mixed,
            &self.conv_weight,
            &self.cfg.dims(),
            cache,
            batch_kind,
        )?;
        let part = |i: usize| convolved.narrow(D::Minus1, i * width, width);
        let q = part(0)?;
        let k = part(1)?;
        let v = part(2)?;
        let v = if let Some(delta) = &inputs.delta {
            let b_f32 = inputs.b.to_dtype(DType::F32)?;
            let d_f32 = delta.to_dtype(DType::F32)?;
            let erase = stable_softplus(&b_f32.neg()?)?;
            let write = stable_softplus(&(&b_f32 + &d_f32)?.neg()?)?;
            let ratio = (erase - write)?.exp()?;
            let (batch, seq, _) = v.dims3()?;
            v.reshape((batch, seq, self.cfg.heads, self.cfg.head_dim))?
                .to_dtype(DType::F32)?
                .broadcast_mul(&ratio.unsqueeze(D::Minus1)?)?
                .to_dtype(v.dtype())?
                .reshape((batch, seq, width))?
        } else {
            v
        };
        crate::ops::kda(
            crate::ops::Kda {
                q: &q,
                k: &k,
                v: &v,
                f: &inputs.f,
                gate: &inputs.gate,
                b: &inputs.b,
                dt_bias: &self.dt_bias,
                a_log: &self.a_log,
                norm_w: &self.o_norm,
                norm_eps: self.cfg.norm_eps,
                heads: self.cfg.heads,
                head_dim: self.cfg.head_dim,
                slots: cache.slots.as_ref(),
                gate_lower_bound: self.cfg.gate_lower_bound,
            },
            &cache.recurrent_state,
        )
    }

    /// `x` normed `(b, s, hidden)` through the layer, `cache` the sequences' conv and recurrent state (advanced).
    pub fn forward(
        &self,
        x: &Tensor,
        cache: &mut GdnLayerCache,
        batch_kind: RecurrentBatchKind,
    ) -> Result<Tensor> {
        let inputs = self.project(x)?;
        let y = self.run_core(&inputs, cache, batch_kind)?;
        self.o_proj.forward(&y)
    }

    /// Runs the layer and returns the projected inputs so [`Self::replay`] can restore a prefix of the step.
    pub fn forward_replayable(
        &self,
        x: &Tensor,
        cache: &mut GdnLayerCache,
        batch_kind: RecurrentBatchKind,
    ) -> Result<(Tensor, KdaReplayInputs)> {
        let inputs = self.project(x)?;
        let y = self.run_core(&inputs, cache, batch_kind)?;
        let out = self.o_proj.forward(&y)?;
        Ok((out, inputs))
    }

    /// Re-advances `cache` across the first `keep_rows` tokens of a prior [`Self::forward_replayable`] call.
    pub fn replay(
        &self,
        inputs: &KdaReplayInputs,
        cache: &mut GdnLayerCache,
        keep_rows: usize,
    ) -> Result<()> {
        if keep_rows == 0 {
            return Ok(());
        }
        let prefix = KdaReplayInputs {
            mixed: inputs.mixed.narrow(1, 0, keep_rows)?,
            f: inputs.f.narrow(1, 0, keep_rows)?,
            gate: inputs.gate.narrow(1, 0, keep_rows)?,
            b: inputs.b.narrow(1, 0, keep_rows)?,
            delta: inputs
                .delta
                .as_ref()
                .map(|d| d.narrow(1, 0, keep_rows))
                .transpose()?,
        };
        let _ = self.run_core(&prefix, cache, RecurrentBatchKind::SpeculativeDecode)?;
        Ok(())
    }

    /// The tensors ISQ leaves alone, under the layer's prefix.
    pub fn add_residual(&self, uvb: &crate::utils::unvarbuilder::UnVarBuilder) {
        let width = self.cfg.width();
        for (i, name) in CONVS.iter().enumerate() {
            if let Ok(conv) = self.conv_weight.narrow(0, i * width, width) {
                uvb.pp(name).add_tensor("weight", conv);
            }
        }
        uvb.add_tensor("dt_bias", self.dt_bias.clone());
        if let Ok(a_log) = self.a_log.reshape((1, 1, self.cfg.heads, 1)) {
            uvb.add_tensor("A_log", a_log);
        }
        uvb.pp("o_norm").add_tensor("weight", self.o_norm.clone());
    }
}

fn stable_softplus(x: &Tensor) -> Result<Tensor> {
    let zero = x.zeros_like()?;
    let pos = x.maximum(&zero)?;
    let neg_abs = x.abs()?.neg()?;
    pos + (neg_abs.exp()? + 1.0)?.log()?
}
