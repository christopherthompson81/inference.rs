//! Zipformer2 (`TZF3`, causal) encoder on `inference_tensor::Tensor`.
//! Supports both full-context encoding and chunked streaming with per-layer caches.

use inference_tensor::{DType, Device, Error, IndexOp, Result, Tensor, nn::ops};

use super::source::WeightSource;

pub(crate) const FW: usize = 19;
pub(crate) const C3: usize = 128;

pub(crate) struct DenseLinear {
    w_t: Tensor,
    b: Option<Tensor>,
    out_dim: usize,
}

impl DenseLinear {
    pub(crate) fn load(
        w: &mut WeightSource,
        prefix: &str,
        bias: bool,
        expected_out: Option<usize>,
        expected_in: usize,
        device: &Device,
    ) -> Result<Self> {
        let (dims, vals) = w.take_raw(&format!("{prefix}.weight"))?;
        let rows = *dims
            .first()
            .ok_or_else(|| Error::Msg(format!("TinyASR `{prefix}.weight` empty shape")))?;
        let cols: usize = dims[1..].iter().product();
        if rows == 0 || expected_out.is_some_and(|e| e != rows) || cols != expected_in {
            return Err(Error::Msg(format!(
                "TinyASR `{prefix}.weight` shape {dims:?} does not match ({expected_out:?}, {expected_in})"
            )));
        }
        let w_t = Tensor::from_vec(vals, (rows, cols), device)?
            .t()?
            .contiguous()?;
        let b = if bias {
            Some(w.take_tensor_shaped(&format!("{prefix}.bias"), &[rows], device)?)
        } else {
            None
        };
        Ok(Self {
            w_t,
            b,
            out_dim: rows,
        })
    }

    pub(crate) fn out_dim(&self) -> usize {
        self.out_dim
    }

    pub(crate) fn apply(&self, x: &Tensor) -> Result<Tensor> {
        let y = x.matmul(&self.w_t)?;
        match &self.b {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }
}

/// `softplus(x) = max(x, 0) + ln(1 + exp(-|x|))`.
pub(crate) fn softplus(x: &Tensor) -> Result<Tensor> {
    let pos = x.relu()?;
    let rest = x.abs()?.neg()?.exp()?.affine(1.0, 1.0)?.log()?;
    pos.add(&rest)
}

fn swoosh_l(x: &Tensor) -> Result<Tensor> {
    // softplus(x - 4.0) - 0.08 * x - 0.035
    let sp = softplus(&x.affine(1.0, -4.0)?)?;
    sp.add(&x.affine(-0.08, -0.035)?)
}

fn swoosh_r(x: &Tensor) -> Result<Tensor> {
    // softplus(x - 1.0) - 0.08 * x - 0.3132617
    let sp = softplus(&x.affine(1.0, -1.0)?)?;
    sp.add(&x.affine(-0.08, -0.313_261_7)?)
}

/// `conv2d` with stride `(st, sf)` and frequency padding `pf`, no time padding.
pub(crate) fn conv2d_asym(
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    st: usize,
    sf: usize,
    pf: usize,
) -> Result<Tensor> {
    let x = if pf > 0 {
        x.pad_with_zeros(3, pf, pf)?
    } else {
        x.clone()
    };
    let y = if st == sf {
        x.conv2d(weight, 0, st, 1, 1)?
    } else {
        let full = x.conv2d(weight, 0, 1, 1, 1)?;
        let (_, _, t_out, f_out) = full.dims4()?;
        let t_sub = if st > 1 {
            let idx: Vec<u32> = (0..t_out).step_by(st).map(|i| i as u32).collect();
            let idx = Tensor::from_vec(idx, (t_out.div_ceil(st),), full.device())?;
            full.index_select(&idx, 2)?
        } else {
            full
        };
        if sf > 1 {
            let idx: Vec<u32> = (0..f_out).step_by(sf).map(|i| i as u32).collect();
            let idx = Tensor::from_vec(idx, (f_out.div_ceil(sf),), t_sub.device())?;
            t_sub.index_select(&idx, 3)?
        } else {
            t_sub
        }
    };
    let c = bias.dims1()?;
    y.broadcast_add(&bias.reshape((1, c, 1, 1))?)
}

/// `BiasNorm`: `x * exp(log_scale) / rms(x - bias)` per row.
struct BiasNorm {
    bias: Tensor,
    scale: f64,
}

impl BiasNorm {
    fn load(w: &mut WeightSource, prefix: &str, dim: usize, device: &Device) -> Result<Self> {
        let bias = w.take_tensor_shaped(&format!("{prefix}.bias"), &[dim], device)?;
        let log_scale = w.take_scalar(&format!("{prefix}.log_scale"))?;
        Ok(Self {
            bias,
            scale: (log_scale as f64).exp(),
        })
    }

    fn apply(&self, x: &Tensor) -> Result<Tensor> {
        let diff = x.broadcast_sub(&self.bias)?;
        let rms = diff.sqr()?.mean_keepdim(1)?.sqrt()?;
        let mult = rms.recip()?.affine(self.scale, 0.0)?;
        x.broadcast_mul(&mult)
    }
}

fn bypass(orig: &Tensor, x: &Tensor, scale: &Tensor) -> Result<Tensor> {
    orig.add(&x.sub(orig)?.broadcast_mul(scale)?)
}

/// Compact relative positional encoding (`CompactRelPositionalEncoding`) for relative positions
/// `-(left + t - 1) ..= (t - 1)`.
fn rel_pe_table(left: usize, t: usize, pos_dim: usize, device: &Device) -> Result<Tensor> {
    let np = left + 2 * t - 1;
    let cl = (pos_dim as f32).sqrt();
    let ls = pos_dim as f32 / (2.0 * std::f32::consts::PI);
    let mut pe = vec![0.0f32; np * pos_dim];
    for i in 0..np {
        let v = i as f32 - (left + t - 1) as f32;
        let xc = cl * v.signum() * ((v.abs() + cl).ln() - cl.ln());
        let a = (xc / ls).atan();
        let row = &mut pe[i * pos_dim..(i + 1) * pos_dim];
        for f in 0..pos_dim / 2 {
            let (s, c) = (a * (f + 1) as f32).sin_cos();
            row[2 * f] = c;
            row[2 * f + 1] = s;
        }
        row[pos_dim - 1] = 1.0;
    }
    Tensor::from_vec(pe, (np, pos_dim), device)
}

/// Gather relative position scores `pos_all[h, i, t - 1 - i + j]` for `i in 0..t, j in 0..tk`.
pub(crate) fn gather_rel_pos(
    pos_all: &Tensor,
    heads: usize,
    t: usize,
    tk: usize,
    np: usize,
) -> Result<Tensor> {
    // pos_all: (heads, t, np) -> flatten last two dims to (heads, t * np)
    let flat = pos_all.reshape((heads, t * np))?;
    let mut idx = Vec::with_capacity(t * tk);
    for i in 0..t {
        let base = i * np + (t - 1 - i);
        for j in 0..tk {
            idx.push((base + j) as u32);
        }
    }
    let idx = Tensor::from_vec(idx, (t * tk,), pos_all.device())?;
    flat.index_select(&idx, 1)?.reshape((heads, t, tk))
}

struct FeedForward {
    inp: DenseLinear,
    out: DenseLinear,
}

impl FeedForward {
    fn load(w: &mut WeightSource, prefix: &str, dim: usize, device: &Device) -> Result<Self> {
        let inp = DenseLinear::load(w, &format!("{prefix}.in_proj"), true, None, dim, device)?;
        let out = DenseLinear::load(
            w,
            &format!("{prefix}.out_proj"),
            true,
            Some(dim),
            inp.out_dim(),
            device,
        )?;
        Ok(Self { inp, out })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = swoosh_l(&self.inp.apply(x)?)?;
        self.out.apply(&h)
    }
}

fn cat_cache(cache: Option<&mut Tensor>, new: Tensor) -> Result<Tensor> {
    match cache {
        None => Ok(new),
        Some(c) => {
            let keep = c.dim(0)?;
            let all = Tensor::cat(&[&*c, &new], 0)?;
            let total = all.dim(0)?;
            *c = all.narrow(0, total - keep, keep)?.contiguous()?;
            Ok(all)
        }
    }
}

struct AttnWeights {
    in_proj: DenseLinear,
    pos: DenseLinear,
    heads: usize,
    qd: usize,
    pd: usize,
}

impl AttnWeights {
    fn apply(
        &self,
        x: &Tensor,
        keys: Option<&mut Tensor>,
        left: usize,
        masked: &[bool],
        pe: &Tensor,
    ) -> Result<Tensor> {
        let t = x.dim(0)?;
        let (h, qd, pd) = (self.heads, self.qd, self.pd);
        let qdim = h * qd;
        let tk = left + t;
        let np = left + 2 * t - 1;

        let y = self.in_proj.apply(x)?;
        let q = y
            .narrow(1, 0, qdim)?
            .reshape((t, h, qd))?
            .transpose(0, 1)?
            .contiguous()?;
        let k_new = y.narrow(1, qdim, qdim)?.contiguous()?;
        let k_all = cat_cache(keys, k_new)?;
        let k = k_all
            .reshape((tk, h, qd))?
            .transpose(0, 1)?
            .transpose(1, 2)?
            .contiguous()?;
        let pq = y
            .narrow(1, 2 * qdim, h * pd)?
            .reshape((t, h, pd))?
            .transpose(0, 1)?
            .contiguous()?;

        // Content scores: (h, t, tk)
        let content = q.matmul(&k)?;

        // Position scores: p = (np, h*pd) -> (h, pd, np); pq @ p = (h, t, np) -> gather (h, t, tk)
        let p = self
            .pos
            .apply(pe)?
            .reshape((np, h, pd))?
            .permute((1, 2, 0))?
            .contiguous()?;
        let pos_all = pq.matmul(&p)?;
        let pos = gather_rel_pos(&pos_all, h, t, tk, np)?;

        let mut scores = content.add(&pos)?;
        if masked.iter().any(|&m| m) {
            let mask_vals: Vec<f32> = masked.iter().map(|&m| if m { 1.0 } else { 0.0 }).collect();
            let mask = Tensor::from_vec(mask_vals, (1, 1, tk), x.device())?;
            let neg = Tensor::new(-1000.0f32, x.device())?.broadcast_as((h, t, tk))?;
            let cond = mask.gt(0.5f32)?.broadcast_as((h, t, tk))?;
            scores = cond.where_cond(&neg, &scores)?;
        }
        ops::softmax_last_dim(&scores)
    }
}

struct SelfAttn {
    inp: DenseLinear,
    out: DenseLinear,
    heads: usize,
}

impl SelfAttn {
    fn load(
        w: &mut WeightSource,
        prefix: &str,
        dim: usize,
        heads: usize,
        device: &Device,
    ) -> Result<Self> {
        let inp = DenseLinear::load(w, &format!("{prefix}.in_proj"), true, None, dim, device)?;
        if !inp.out_dim().is_multiple_of(heads) {
            return Err(Error::Msg(format!(
                "TinyASR `{prefix}.in_proj` out {} not divisible by heads {heads}",
                inp.out_dim()
            )));
        }
        let out = DenseLinear::load(
            w,
            &format!("{prefix}.out_proj"),
            true,
            Some(dim),
            inp.out_dim(),
            device,
        )?;
        Ok(Self { inp, out, heads })
    }

    fn forward(
        &self,
        x: &Tensor,
        wts: &Tensor,
        tk: usize,
        cache: Option<&mut Tensor>,
    ) -> Result<Tensor> {
        let t = x.dim(0)?;
        let v_all = cat_cache(cache, self.inp.apply(x)?)?;
        let d = self.inp.out_dim() / self.heads;
        let v = v_all
            .reshape((tk, self.heads, d))?
            .transpose(0, 1)?
            .contiguous()?;
        // (h, t, tk) @ (h, tk, d) -> (h, t, d) -> (t, h * d)
        let o = wts
            .matmul(&v)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((t, self.heads * d))?;
        self.out.apply(&o)
    }
}

struct NonlinAttn {
    inp: DenseLinear,
    out: DenseLinear,
    hid: usize,
}

impl NonlinAttn {
    fn forward(&self, x: &Tensor, wts: &Tensor, cache: Option<&mut Tensor>) -> Result<Tensor> {
        let hid = self.hid;
        let z = self.inp.apply(x)?;
        let s = z.narrow(1, 0, hid)?.tanh()?;
        let v_in = z.narrow(1, hid, hid)?;
        let c_out = z.narrow(1, 2 * hid, hid)?;
        let xs = cat_cache(cache, v_in.mul(&s)?)?;
        // Head 0 of wts: (t, tk) @ (tk, hid) -> (t, hid)
        let w0 = wts.i(0)?;
        let o = w0.matmul(&xs)?.mul(&c_out)?;
        self.out.apply(&o)
    }
}

struct ZipConv {
    inp: DenseLinear,
    causal_w: Tensor, // (dim, 1, half)
    causal_b: Tensor, // (1, dim, 1)
    chunk_w: Tensor,  // (dim, 1, kernel)
    chunk_b: Tensor,  // (1, dim, 1)
    scale_l: Tensor,  // (dim, kernel)
    scale_r: Tensor,  // (dim, kernel)
    out: DenseLinear,
    dim: usize,
    kernel: usize,
}

impl ZipConv {
    fn load(
        w: &mut WeightSource,
        prefix: &str,
        dim: usize,
        kernel: usize,
        device: &Device,
    ) -> Result<Self> {
        let half = kernel / 2 + 1;
        let sc = w.take_tensor_shaped(
            &format!("{prefix}.depthwise_conv.chunkwise_conv_scale"),
            &[2, dim, kernel],
            device,
        )?;
        let scale_l = sc.i(0)?.contiguous()?;
        let scale_r = sc.i(1)?.contiguous()?;
        Ok(Self {
            inp: DenseLinear::load(
                w,
                &format!("{prefix}.in_proj"),
                true,
                Some(2 * dim),
                dim,
                device,
            )?,
            causal_w: w.take_tensor_shaped(
                &format!("{prefix}.depthwise_conv.causal_conv.weight"),
                &[dim, 1, half],
                device,
            )?,
            causal_b: w
                .take_tensor_shaped(
                    &format!("{prefix}.depthwise_conv.causal_conv.bias"),
                    &[dim],
                    device,
                )?
                .reshape((1, dim, 1))?,
            chunk_w: w.take_tensor_shaped(
                &format!("{prefix}.depthwise_conv.chunkwise_conv.weight"),
                &[dim, 1, kernel],
                device,
            )?,
            chunk_b: w
                .take_tensor_shaped(
                    &format!("{prefix}.depthwise_conv.chunkwise_conv.bias"),
                    &[dim],
                    device,
                )?
                .reshape((1, dim, 1))?,
            scale_l,
            scale_r,
            out: DenseLinear::load(
                w,
                &format!("{prefix}.out_proj"),
                true,
                Some(dim),
                dim,
                device,
            )?,
            dim,
            kernel,
        })
    }

    fn forward(&self, x: &Tensor, cache: Option<&mut Tensor>) -> Result<Tensor> {
        let t = x.dim(0)?;
        let (d, k) = (self.dim, self.kernel);
        let lp = k / 2;

        let z = self.inp.apply(x)?;
        let g = z
            .narrow(1, 0, d)?
            .mul(&ops::sigmoid(&z.narrow(1, d, d)?)?)?;
        // (1, d, t)
        let g_ct = g.t()?.contiguous()?.unsqueeze(0)?;

        let pad = match cache {
            Some(c) => {
                let combined = Tensor::cat(&[&*c, &g_ct], 2)?;
                let total = combined.dim(2)?;
                *c = combined.narrow(2, total - lp, lp)?.contiguous()?;
                combined
            }
            None => g_ct.pad_with_zeros(2, lp, 0)?,
        };

        let causal = pad
            .conv1d(&self.causal_w, 0, 1, 1, d)?
            .broadcast_add(&self.causal_b)?;
        let chunk = g_ct
            .conv1d(&self.chunk_w, lp, 1, 1, d)?
            .broadcast_add(&self.chunk_b)?;

        // Edge scaling: (1, d, t)
        let edge = if t < k {
            let l = self.scale_l.narrow(1, 0, t)?;
            let r = self.scale_r.narrow(1, k - t, t)?;
            l.add(&r)?.affine(1.0, 1.0)?.unsqueeze(0)?
        } else {
            let l = self.scale_l.pad_with_zeros(1, 0, t - k)?;
            let r = self.scale_r.pad_with_zeros(1, t - k, 0)?;
            l.add(&r)?.affine(1.0, 1.0)?.unsqueeze(0)?
        };

        let combined = causal.add(&chunk.mul(&edge)?)?;
        let yo = swoosh_r(&combined.squeeze(0)?.t()?.contiguous()?)?;
        self.out.apply(&yo)
    }
}

/// Streaming state for one Zipformer2 layer.
#[derive(Clone)]
pub struct ZipLayerState {
    key: Tensor,    // (left, heads * qd)
    nonlin: Tensor, // (left, hid)
    val1: Tensor,   // (left, sa1_dim)
    val2: Tensor,   // (left, sa2_dim)
    conv1: Tensor,  // (1, dim, k1/2)
    conv2: Tensor,  // (1, dim, k2/2)
}

struct ZipLayer {
    attn: AttnWeights,
    ff1: FeedForward,
    ff2: FeedForward,
    ff3: FeedForward,
    nonlin: NonlinAttn,
    sa1: SelfAttn,
    sa2: SelfAttn,
    conv1: ZipConv,
    conv2: ZipConv,
    norm: BiasNorm,
    bypass: Tensor,
    bypass_mid: Tensor,
}

impl ZipLayer {
    fn forward(
        &self,
        mut x: Tensor,
        st: Option<&mut ZipLayerState>,
        left: usize,
        masked: &[bool],
        pe: &Tensor,
    ) -> Result<Tensor> {
        let orig = x.clone();
        let t = x.dim(0)?;
        let tk = left + t;
        let (mut key, mut nl, mut v1, mut v2, mut c1, mut c2) =
            (None, None, None, None, None, None);
        if let Some(s) = st {
            key = Some(&mut s.key);
            nl = Some(&mut s.nonlin);
            v1 = Some(&mut s.val1);
            v2 = Some(&mut s.val2);
            c1 = Some(&mut s.conv1);
            c2 = Some(&mut s.conv2);
        }

        let w = self.attn.apply(&x, key, left, masked, pe)?;
        x = x.add(&self.ff1.forward(&x)?)?;
        x = x.add(&self.nonlin.forward(&x, &w, nl)?)?;
        x = x.add(&self.sa1.forward(&x, &w, tk, v1)?)?;
        x = x.add(&self.conv1.forward(&x, c1)?)?;
        x = x.add(&self.ff2.forward(&x)?)?;
        x = bypass(&orig, &x, &self.bypass_mid)?;
        x = x.add(&self.sa2.forward(&x, &w, tk, v2)?)?;
        x = x.add(&self.conv2.forward(&x, c2)?)?;
        x = x.add(&self.ff3.forward(&x)?)?;
        x = self.norm.apply(&x)?;
        bypass(&orig, &x, &self.bypass)
    }
}

struct ZipStack {
    layers: Vec<ZipLayer>,
    dim: usize,
    ds: usize,
    down: Vec<f32>,
    combine: Option<Tensor>,
}

fn softmax_vec(b: &[f32]) -> Vec<f32> {
    let m = b.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = b.iter().map(|&v| (v - m).exp()).collect();
    let s: f32 = e.iter().sum();
    e.into_iter().map(|v| v / s).collect()
}

/// `SimpleDownsample`: softmax-weighted sum of `w.len()` consecutive rows (last row repeated as pad).
fn downsample(x: &Tensor, w: &[f32]) -> Result<Tensor> {
    let (t, d) = x.dims2()?;
    let ds = w.len();
    let dt = t.div_ceil(ds);
    let pad = dt * ds - t;
    let x_pad = if pad > 0 {
        let last = x.narrow(0, t - 1, 1)?.repeat((pad, 1))?;
        Tensor::cat(&[x, &last], 0)?
    } else {
        x.clone()
    };
    // (dt, ds, d) -> weighted sum over dim 1
    let reshaped = x_pad.reshape((dt, ds, d))?;
    let wt = Tensor::from_vec(w.to_vec(), (1, ds, 1), x.device())?;
    reshaped.broadcast_mul(&wt)?.sum(1)
}

impl ZipStack {
    fn forward(
        &self,
        x: Tensor,
        st: Option<&mut [ZipLayerState]>,
        left_full: usize,
        masked_full: &[bool],
        pos_dim: usize,
    ) -> Result<Tensor> {
        let t = x.dim(0)?;
        let left = left_full / self.ds;
        let mut masked: Vec<bool> = (0..left)
            .map(|j| masked_full.get(j * self.ds).copied().unwrap_or(false))
            .collect();
        if self.ds == 1 {
            masked.resize(left + t, false);
            return run_layers(&self.layers, x, st, left, &masked, pos_dim);
        }
        let orig = x.clone();
        let y = downsample(&x, &self.down)?;
        let dt = y.dim(0)?;
        masked.resize(left + dt, false);
        let y = run_layers(&self.layers, y, st, left, &masked, pos_dim)?;
        // Repeat each frame `ds` times and slice to `t`
        let up = y
            .unsqueeze(1)?
            .repeat((1, self.ds, 1))?
            .reshape((dt * self.ds, self.dim))?
            .narrow(0, 0, t)?
            .contiguous()?;
        bypass(
            &orig,
            &up,
            self.combine.as_ref().expect("ds > 1 has combine"),
        )
    }
}

fn run_layers(
    layers: &[ZipLayer],
    mut x: Tensor,
    st: Option<&mut [ZipLayerState]>,
    left: usize,
    masked: &[bool],
    pos_dim: usize,
) -> Result<Tensor> {
    let t = x.dim(0)?;
    let pe = rel_pe_table(left, t, pos_dim, x.device())?;
    match st {
        Some(states) => {
            for (layer, s) in layers.iter().zip(states.iter_mut()) {
                x = layer.forward(x, Some(s), left, masked, &pe)?;
            }
        }
        None => {
            for layer in layers {
                x = layer.forward(x, None, left, masked, &pe)?;
            }
        }
    }
    Ok(x)
}

struct ZipEmbed {
    c0_w: Tensor,
    c0_b: Tensor,
    c1_w: Tensor,
    c1_b: Tensor,
    c2_w: Tensor,
    c2_b: Tensor,
    dw_w: Tensor,
    dw_b: Tensor,
    pw1: DenseLinear,
    pw2: DenseLinear,
    out: DenseLinear,
    norm: BiasNorm,
}

impl ZipEmbed {
    fn load(w: &mut WeightSource, d0: usize, device: &Device) -> Result<Self> {
        let pw1 = DenseLinear::load(
            w,
            "encoder_embed.convnext.pointwise_conv1",
            true,
            None,
            C3,
            device,
        )?;
        let pw2 = DenseLinear::load(
            w,
            "encoder_embed.convnext.pointwise_conv2",
            true,
            Some(C3),
            pw1.out_dim(),
            device,
        )?;
        Ok(Self {
            c0_w: w.take_tensor_shaped("encoder_embed.conv.0.weight", &[8, 1, 3, 3], device)?,
            c0_b: w.take_tensor_shaped("encoder_embed.conv.0.bias", &[8], device)?,
            c1_w: w.take_tensor_shaped("encoder_embed.conv.4.weight", &[32, 8, 3, 3], device)?,
            c1_b: w.take_tensor_shaped("encoder_embed.conv.4.bias", &[32], device)?,
            c2_w: w.take_tensor_shaped("encoder_embed.conv.7.weight", &[C3, 32, 3, 3], device)?,
            c2_b: w.take_tensor_shaped("encoder_embed.conv.7.bias", &[C3], device)?,
            dw_w: w.take_tensor_shaped(
                "encoder_embed.convnext.depthwise_conv.weight",
                &[C3, 1, 7, 7],
                device,
            )?,
            dw_b: w
                .take_tensor_shaped("encoder_embed.convnext.depthwise_conv.bias", &[C3], device)?
                .reshape((1, C3, 1, 1))?,
            pw1,
            pw2,
            out: DenseLinear::load(w, "encoder_embed.out", true, Some(d0), C3 * FW, device)?,
            norm: BiasNorm::load(w, "encoder_embed.out_norm", d0, device)?,
        })
    }

    /// `(t, 80)` -> `(1, C3, tc, FW)`.
    fn convs(&self, feats: &Tensor) -> Result<Tensor> {
        let (t, f) = feats.dims2()?;
        let x = feats.reshape((1, 1, t, f))?;
        let x = swoosh_r(&conv2d_asym(&x, &self.c0_w, &self.c0_b, 1, 1, 1)?)?;
        let x = swoosh_r(&conv2d_asym(&x, &self.c1_w, &self.c1_b, 2, 2, 0)?)?;
        swoosh_r(&conv2d_asym(&x, &self.c2_w, &self.c2_b, 1, 2, 0)?)
    }

    /// `rows`: `(1, C3, t_in, FW)` with 3 rows of context on each side -> `(1, C3, t_in - 6, FW)`.
    fn convnext(&self, rows: &Tensor) -> Result<Tensor> {
        let (_, _, t_in, _) = rows.dims4()?;
        let t = t_in - 6;
        let padded = rows.pad_with_zeros(3, 3, 3)?;
        let y = padded
            .conv2d(&self.dw_w, 0, 1, 1, C3)?
            .broadcast_add(&self.dw_b)?;
        // (1, C3, t, FW) -> (t * FW, C3) -> pw1 -> swoosh_l -> pw2 -> (1, C3, t, FW)
        let y_tf = y
            .permute((0, 2, 3, 1))?
            .contiguous()?
            .reshape((t * FW, C3))?;
        let h = swoosh_l(&self.pw1.apply(&y_tf)?)?;
        let z = self
            .pw2
            .apply(&h)?
            .reshape((1, t, FW, C3))?
            .permute((0, 3, 1, 2))?
            .contiguous()?;
        let res = rows.narrow(2, 3, t)?;
        z.add(&res)
    }

    /// `(1, C3, tc, FW)` -> `(tc, d0)` with `BiasNorm`.
    fn finish(&self, x: &Tensor) -> Result<Tensor> {
        let (_, _, tc, _) = x.dims4()?;
        let flat = x
            .permute((0, 2, 1, 3))?
            .contiguous()?
            .reshape((tc, C3 * FW))?;
        self.norm.apply(&self.out.apply(&flat)?)
    }
}

pub struct ZipEncoder {
    embed: ZipEmbed,
    stacks: Vec<ZipStack>,
    out_down: Vec<f32>,
    pos_dim: usize,
    pub d0: usize,
    pub enc_dim: usize,
    device: Device,
}

impl ZipEncoder {
    pub fn load(w: &mut WeightSource, device: &Device) -> Result<Self> {
        let ns = w.c("n_stacks", 1, 16)?;
        let pos_dim = w.c("pos_dim", 2, 1024)?;
        let mut stacks = Vec::with_capacity(ns);
        for s in 0..ns {
            let dim = w.c(&format!("encoder_dim.{s}"), 4, 4096)?;
            let nl = w.c(&format!("num_encoder_layers.{s}"), 1, 64)?;
            let ds = w.c(&format!("downsampling_factor.{s}"), 1, 64)?;
            let heads = w.c(&format!("num_heads.{s}"), 1, 64)?;
            let qd = w.c(&format!("query_head_dim.{s}"), 1, 1024)?;
            let pd = w.c(&format!("pos_head_dim.{s}"), 1, 1024)?;
            let kernel = w.c(&format!("cnn_module_kernel.{s}"), 1, 255)?;
            let hid = 3 * dim / 4;
            let base = if ds == 1 {
                format!("encoder.encoders.{s}")
            } else {
                format!("encoder.encoders.{s}.encoder")
            };
            let mut layers = Vec::with_capacity(nl);
            for l in 0..nl {
                let p = format!("{base}.layers.{l}");
                let layer = ZipLayer {
                    attn: AttnWeights {
                        in_proj: DenseLinear::load(
                            w,
                            &format!("{p}.self_attn_weights.in_proj"),
                            true,
                            Some(2 * heads * qd + heads * pd),
                            dim,
                            device,
                        )?,
                        pos: DenseLinear::load(
                            w,
                            &format!("{p}.self_attn_weights.linear_pos"),
                            false,
                            Some(heads * pd),
                            pos_dim,
                            device,
                        )?,
                        heads,
                        qd,
                        pd,
                    },
                    ff1: FeedForward::load(w, &format!("{p}.feed_forward1"), dim, device)?,
                    ff2: FeedForward::load(w, &format!("{p}.feed_forward2"), dim, device)?,
                    ff3: FeedForward::load(w, &format!("{p}.feed_forward3"), dim, device)?,
                    nonlin: NonlinAttn {
                        inp: DenseLinear::load(
                            w,
                            &format!("{p}.nonlin_attention.in_proj"),
                            true,
                            Some(3 * hid),
                            dim,
                            device,
                        )?,
                        out: DenseLinear::load(
                            w,
                            &format!("{p}.nonlin_attention.out_proj"),
                            true,
                            Some(dim),
                            hid,
                            device,
                        )?,
                        hid,
                    },
                    sa1: SelfAttn::load(w, &format!("{p}.self_attn1"), dim, heads, device)?,
                    sa2: SelfAttn::load(w, &format!("{p}.self_attn2"), dim, heads, device)?,
                    conv1: ZipConv::load(w, &format!("{p}.conv_module1"), dim, kernel, device)?,
                    conv2: ZipConv::load(w, &format!("{p}.conv_module2"), dim, kernel, device)?,
                    norm: BiasNorm::load(w, &format!("{p}.norm"), dim, device)?,
                    bypass: w.take_tensor_shaped(
                        &format!("{p}.bypass.bypass_scale"),
                        &[dim],
                        device,
                    )?,
                    bypass_mid: w.take_tensor_shaped(
                        &format!("{p}.bypass_mid.bypass_scale"),
                        &[dim],
                        device,
                    )?,
                };
                layers.push(layer);
            }
            let (down, combine) = if ds == 1 {
                (Vec::new(), None)
            } else {
                let b = w.take_vec(&format!("encoder.encoders.{s}.downsample.bias"), ds)?;
                let c = w.take_tensor_shaped(
                    &format!("encoder.encoders.{s}.out_combiner.bypass_scale"),
                    &[dim],
                    device,
                )?;
                (softmax_vec(&b), Some(c))
            };
            stacks.push(ZipStack {
                layers,
                dim,
                ds,
                down,
                combine,
            });
        }

        let d0 = stacks[0].dim;
        let enc_dim = stacks.iter().map(|s| s.dim).max().unwrap_or(d0);
        let (_, out_down_bias) = w.take_raw("encoder.downsample_output.bias")?;
        if out_down_bias.is_empty() || out_down_bias.len() > 64 {
            return Err(Error::Msg("TinyASR invalid downsample_output.bias".into()));
        }
        let out_down = softmax_vec(&out_down_bias);
        let embed = ZipEmbed::load(w, d0, device)?;

        Ok(Self {
            embed,
            stacks,
            out_down,
            pos_dim,
            d0,
            enc_dim,
            device: device.clone(),
        })
    }

    pub fn new_stream_state(&self, left: usize) -> Result<(Tensor, Vec<Vec<ZipLayerState>>)> {
        let embed_cache = Tensor::zeros((1, C3, 3, FW), DType::F32, &self.device)?;
        let mut states = Vec::with_capacity(self.stacks.len());
        for st in &self.stacks {
            let l_left = left / st.ds;
            let d = st.dim;
            let l0 = &st.layers[0];
            let mut layer_states = Vec::with_capacity(st.layers.len());
            for _ in 0..st.layers.len() {
                layer_states.push(ZipLayerState {
                    key: Tensor::zeros(
                        (l_left, l0.attn.heads * l0.attn.qd),
                        DType::F32,
                        &self.device,
                    )?,
                    nonlin: Tensor::zeros((l_left, l0.nonlin.hid), DType::F32, &self.device)?,
                    val1: Tensor::zeros((l_left, l0.sa1.inp.out_dim()), DType::F32, &self.device)?,
                    val2: Tensor::zeros((l_left, l0.sa2.inp.out_dim()), DType::F32, &self.device)?,
                    conv1: Tensor::zeros((1, d, l0.conv1.kernel / 2), DType::F32, &self.device)?,
                    conv2: Tensor::zeros((1, d, l0.conv2.kernel / 2), DType::F32, &self.device)?,
                });
            }
            states.push(layer_states);
        }
        Ok((embed_cache, states))
    }

    fn encode_stacks(
        &self,
        mut cur: Tensor,
        mut states: Option<&mut [Vec<ZipLayerState>]>,
        left: usize,
        masked: &[bool],
    ) -> Result<Tensor> {
        let t = cur.dim(0)?;
        let mut outs = Vec::with_capacity(self.stacks.len());
        let mut cd = self.stacks[0].dim;
        for (s, st) in self.stacks.iter().enumerate() {
            if st.dim != cd {
                cur = if st.dim < cd {
                    cur.narrow(1, 0, st.dim)?.contiguous()?
                } else {
                    cur.pad_with_zeros(1, 0, st.dim - cd)?
                };
                cd = st.dim;
            }
            let ls = states.as_deref_mut().map(|all| &mut all[s][..]);
            cur = st.forward(cur, ls, left, masked, self.pos_dim)?;
            outs.push(cur.clone());
        }

        let last = self.stacks.len() - 1;
        let mut slices = vec![outs[last].clone()];
        let mut od = self.stacks[last].dim;
        for i in (0..last).rev() {
            let d = self.stacks[i].dim;
            if d > od {
                slices.push(outs[i].narrow(1, od, d - od)?.contiguous()?);
                od = d;
            }
        }
        let full = if slices.len() == 1 {
            slices.pop().expect("one slice")
        } else {
            let refs: Vec<&Tensor> = slices.iter().collect();
            Tensor::cat(&refs, 1)?
        };
        let _ = t;
        downsample(&full, &self.out_down)
    }

    /// Full-context encode: `feats` is `(t, 80)` F32 on `self.device`.
    pub fn encode_full(&self, feats: &Tensor, lang_vec: &Tensor) -> Result<Tensor> {
        let rows = self.embed.convs(feats)?.pad_with_zeros(2, 3, 3)?;
        let x = self.embed.convnext(&rows)?;
        let e = self.embed.finish(&x)?.broadcast_add(lang_vec)?;
        self.encode_stacks(e, None, 0, &[])
    }

    /// Streaming chunk encode: `feats` is `(win, 80)` F32 on `self.device`.
    pub fn encode_chunk(
        &self,
        feats: &Tensor,
        lang_vec: &Tensor,
        embed_cache: &mut Tensor,
        states: &mut [Vec<ZipLayerState>],
        left: usize,
        masked: &[bool],
    ) -> Result<Tensor> {
        let x = self.embed.convs(feats)?;
        let tc = x.dim(2)?;
        let rows = Tensor::cat(&[&*embed_cache, &x], 2)?;
        let t = tc - 3;
        let y = self.embed.convnext(&rows)?;
        *embed_cache = rows.narrow(2, t, 3)?.contiguous()?;
        let e = self.embed.finish(&y)?.broadcast_add(lang_vec)?;
        self.encode_stacks(e, Some(states), left, masked)
    }
}
