//! Zapformer (`TZF7`, causal) encoder on `inference_tensor::Tensor`.
//! Supports both full-context encoding (`chunk_size == 0`) and causal chunked streaming.

use inference_tensor::{DType, Device, Error, Result, Tensor, nn::ops};

use super::source::WeightSource;
use super::zipformer::{C3, DenseLinear, FW, conv2d_asym, gather_rel_pos, softplus};

const NUM_FREQS: usize = 64;

/// `Swash(x) = 0.25 * softplus(4*x - 1.0) - 0.08 * x - 0.07831542`.
fn swash(x: &Tensor) -> Result<Tensor> {
    let sp = softplus(&x.affine(4.0, -1.0)?)?;
    sp.affine(0.25, 0.0)?.add(&x.affine(-0.08, -0.078_315_42)?)
}

struct RmsNorm {
    scale: f64,
    eps2: f64,
}

impl RmsNorm {
    fn load(w: &mut WeightSource, prefix: &str) -> Result<Self> {
        let scale = w.take_scalar(&format!("{prefix}.scale"))?;
        let eps = w.take_scalar(&format!("{prefix}.eps"))?;
        if !scale.is_finite() || !eps.is_finite() {
            return Err(Error::Msg(format!("TinyASR non-finite RmsNorm `{prefix}`")));
        }
        Ok(Self {
            scale: scale as f64,
            eps2: ((eps * eps) as f64).max(1e-12),
        })
    }

    fn apply(&self, x: &Tensor) -> Result<Tensor> {
        let rms = x.sqr()?.mean_keepdim(1)?.affine(1.0, self.eps2)?.sqrt()?;
        let mult = rms.recip()?.affine(self.scale, 0.0)?;
        x.broadcast_mul(&mult)
    }
}

struct CausalSeqNorm {
    scale: f64,
    offset: f64,
    ballast_frames: f64,
    ballast_sum: f64,
}

impl CausalSeqNorm {
    fn load(w: &mut WeightSource, prefix: &str) -> Result<Self> {
        let scale = w.take_scalar(&format!("{prefix}.scale"))?;
        let offset = w.take_scalar(&format!("{prefix}.offset"))?;
        let ballast_rms = w.take_scalar(&format!("{prefix}.ballast_rms"))?;
        let bf_raw = w.take_scalar(&format!("{prefix}.ballast_frames"))?;
        if !scale.is_finite()
            || !offset.is_finite()
            || !ballast_rms.is_finite()
            || !bf_raw.is_finite()
        {
            return Err(Error::Msg(format!(
                "TinyASR non-finite CausalSeqNorm `{prefix}`"
            )));
        }
        let ballast_frames = 100.0 * (bf_raw as f64).abs();
        let ballast_sum = ballast_frames * (ballast_rms as f64) * (ballast_rms as f64);
        Ok(Self {
            scale: scale as f64,
            offset: offset as f64,
            ballast_frames,
            ballast_sum,
        })
    }

    fn apply(&self, x: &Tensor) -> Result<Tensor> {
        let t = x.dim(0)?;
        let ms = x.sqr()?.mean_keepdim(1)?; // (t, 1)
        let run = ms
            .cumsum(0)?
            .affine(1.0, self.ballast_sum)?
            .clamp(1e-12f32, f32::MAX)?;
        let lens: Vec<f32> = (1..=t)
            .map(|i| (self.ballast_frames + i as f64) as f32)
            .collect();
        let len_t = Tensor::from_vec(lens, (t, 1), x.device())?;
        let mult = len_t.div(&run)?.sqrt()?.affine(self.scale, self.offset)?;
        x.broadcast_mul(&mult)
    }
}

/// Triangular angular-frequency basis `(2*t - 1, 2 * NUM_FREQS)`.
fn angular_freq_basis(t: usize, device: &Device) -> Result<Tensor> {
    let low = 0.001f64;
    let lo = low.ln();
    let hi = (1.0 + low).ln();
    let mut freqs = [0.0f64; NUM_FREQS];
    for (k, freq) in freqs.iter_mut().enumerate().skip(1) {
        let a = lo + (hi - lo) * (k as f64) / ((NUM_FREQS - 1) as f64);
        *freq = std::f64::consts::PI * (a.exp() - low);
    }
    let mut wl = [0.0f64; NUM_FREQS];
    let mut wr = [0.0f64; NUM_FREQS];
    let mut sf = [0.0f64; NUM_FREQS];
    for k in 0..NUM_FREQS {
        wl[k] = if k == 0 {
            freqs[1] - freqs[0]
        } else {
            freqs[k] - freqs[k - 1]
        };
        wr[k] = if k + 1 == NUM_FREQS {
            freqs[NUM_FREQS - 1] - freqs[NUM_FREQS - 2]
        } else {
            freqs[k + 1] - freqs[k]
        };
        sf[k] = 0.5 * (wl[k] + wr[k]);
    }

    let n_lags = 2 * t - 1;
    let nf2 = 2 * NUM_FREQS;
    let mut basis = vec![0.0f32; n_lags * nf2];
    let zero_idx = t - 1;
    for k in 0..NUM_FREQS {
        basis[zero_idx * nf2 + k] = 1.0;
    }
    for d in 1..t {
        let dt = d as f64;
        let t2 = dt * dt;
        let pos_off = (zero_idx + d) * nf2;
        let neg_off = (zero_idx - d) * nf2;
        for k in 0..NUM_FREQS {
            let c = freqs[k];
            let ang = c * dt;
            let ang_r = (c - wr[k]) * dt;
            let ang_l = (c + wl[k]) * dt;
            let inv_sf = 1.0 / sf[k];
            let re = (((ang.cos() - ang_r.cos()) / (wr[k] * t2)
                + (ang.cos() - ang_l.cos()) / (wl[k] * t2))
                * inv_sf) as f32;
            let im = (((ang.sin() - ang_r.sin()) / (wr[k] * t2)
                + (ang.sin() - ang_l.sin()) / (wl[k] * t2))
                * inv_sf) as f32;
            basis[pos_off + k] = re;
            basis[pos_off + NUM_FREQS + k] = im;
            basis[neg_off + k] = re;
            basis[neg_off + NUM_FREQS + k] = -im;
        }
    }
    Tensor::from_vec(basis, (n_lags, nf2), device)
}

fn causal_weighted_mean(x: &Tensor, wm_w: &Tensor) -> Result<Tensor> {
    let t = x.dim(0)?;
    let inv_n: Vec<f32> = (1..=t).map(|i| 1.0 / i as f32).collect();
    let inv_t = Tensor::from_vec(inv_n, (t, 1), x.device())?;
    x.cumsum(0)?.broadcast_mul(&inv_t)?.broadcast_mul(wm_w)
}

struct ZapEmbed {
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
}

impl ZapEmbed {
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
            c0_w: w.take_tensor_shaped("encoder_embed.conv.0.weight", &[16, 1, 3, 3], device)?,
            c0_b: w.take_tensor_shaped("encoder_embed.conv.0.bias", &[16], device)?,
            c1_w: w.take_tensor_shaped("encoder_embed.conv.3.weight", &[64, 16, 3, 3], device)?,
            c1_b: w.take_tensor_shaped("encoder_embed.conv.3.bias", &[64], device)?,
            c2_w: w.take_tensor_shaped("encoder_embed.conv.5.weight", &[C3, 64, 3, 3], device)?,
            c2_b: w.take_tensor_shaped("encoder_embed.conv.5.bias", &[C3], device)?,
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
        })
    }

    fn forward(&self, feats: &Tensor) -> Result<Tensor> {
        let (t, f) = feats.dims2()?;
        let x = feats.reshape((1, 1, t, f))?;
        let x = swash(&conv2d_asym(&x, &self.c0_w, &self.c0_b, 1, 1, 1)?)?;
        let x = swash(&conv2d_asym(&x, &self.c1_w, &self.c1_b, 2, 2, 0)?)?;
        let rows = swash(&conv2d_asym(&x, &self.c2_w, &self.c2_b, 1, 2, 0)?)?;
        let (_, _, tc, _) = rows.dims4()?;

        let y = rows
            .conv2d(&self.dw_w, 3, 1, 1, C3)?
            .broadcast_add(&self.dw_b)?;
        let y_tf = y
            .permute((0, 2, 3, 1))?
            .contiguous()?
            .reshape((tc * FW, C3))?;
        let h = swash(&self.pw1.apply(&y_tf)?)?;
        let z = self
            .pw2
            .apply(&h)?
            .reshape((1, tc, FW, C3))?
            .permute((0, 3, 1, 2))?
            .contiguous()?
            .add(&rows)?;

        let flat = z
            .permute((0, 2, 1, 3))?
            .contiguous()?
            .reshape((tc, C3 * FW))?;
        self.out.apply(&flat)?.affine(0.15, 0.0)
    }
}

struct ZapFfn {
    in_proj: DenseLinear,
    out_proj: DenseLinear,
}

impl ZapFfn {
    fn load(w: &mut WeightSource, prefix: &str, dim: usize, device: &Device) -> Result<Self> {
        let in_proj = DenseLinear::load(w, &format!("{prefix}.in_proj"), true, None, dim, device)?;
        let out_proj = DenseLinear::load(
            w,
            &format!("{prefix}.out_proj"),
            true,
            Some(dim),
            in_proj.out_dim(),
            device,
        )?;
        Ok(Self { in_proj, out_proj })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = ops::silu(&self.in_proj.apply(x)?)?;
        self.out_proj.apply(&h)
    }
}

struct ZapConv {
    in_proj: DenseLinear,
    dw_w: Tensor, // (dim, 1, kernel)
    wm_w: Tensor, // (dim,)
    out_proj: DenseLinear,
    dim: usize,
    kernel: usize,
}

impl ZapConv {
    fn load(
        w: &mut WeightSource,
        prefix: &str,
        dim: usize,
        kernel: usize,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            in_proj: DenseLinear::load(
                w,
                &format!("{prefix}.in_proj"),
                true,
                Some(2 * dim),
                dim,
                device,
            )?,
            dw_w: w.take_tensor_shaped(
                &format!("{prefix}.depthwise_conv.weight"),
                &[dim, 1, kernel],
                device,
            )?,
            wm_w: w.take_tensor_shaped(
                &format!("{prefix}.weighted_mean.weights"),
                &[dim],
                device,
            )?,
            out_proj: DenseLinear::load(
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

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let d = self.dim;
        let xy = self.in_proj.apply(&x.affine(3.0, 0.0)?)?;
        let x_part = xy.narrow(1, 0, d)?.contiguous()?;
        let y_gate = ops::sigmoid(&xy.narrow(1, d, d)?)?;

        let x_ct = x_part
            .t()?
            .contiguous()?
            .unsqueeze(0)?
            .pad_with_zeros(2, self.kernel - 1, 0)?;
        let dw = x_ct
            .conv1d(&self.dw_w, 0, 1, 1, d)?
            .squeeze(0)?
            .t()?
            .contiguous()?;
        let wm = causal_weighted_mean(&x_part, &self.wm_w)?;
        let h = ops::silu(&dw.add(&wm)?.mul(&y_gate)?)?;
        self.out_proj.apply(&h)
    }
}

struct ZapAttn {
    in_norm: RmsNorm,
    qkp_in_proj: DenseLinear,
    rel_w: Tensor, // (heads * pd, 2 * NUM_FREQS)
    vg_in_proj: DenseLinear,
    wm_w: Tensor, // (heads * vd,)
    out_proj: DenseLinear,
    heads: usize,
    qd: usize,
    pd: usize,
    vd: usize,
}

impl ZapAttn {
    #[allow(clippy::too_many_arguments)]
    fn load(
        w: &mut WeightSource,
        prefix: &str,
        dim: usize,
        heads: usize,
        qd: usize,
        pd: usize,
        vd: usize,
        device: &Device,
    ) -> Result<Self> {
        let nf2 = 2 * NUM_FREQS;
        Ok(Self {
            in_norm: RmsNorm::load(w, &format!("{prefix}.in_norm"))?,
            qkp_in_proj: DenseLinear::load(
                w,
                &format!("{prefix}.qkp_in_proj"),
                true,
                Some(heads * (2 * qd + pd)),
                dim,
                device,
            )?,
            rel_w: w.take_tensor_shaped(
                &format!("{prefix}.rel_pos.weight"),
                &[heads * pd, nf2],
                device,
            )?,
            vg_in_proj: DenseLinear::load(
                w,
                &format!("{prefix}.vg_in_proj"),
                true,
                Some(3 * heads * vd),
                dim,
                device,
            )?,
            wm_w: w.take_tensor_shaped(
                &format!("{prefix}.weighted_mean.weights"),
                &[heads * vd],
                device,
            )?,
            out_proj: DenseLinear::load(
                w,
                &format!("{prefix}.out_proj"),
                true,
                Some(dim),
                heads * vd,
                device,
            )?,
            heads,
            qd,
            pd,
            vd,
        })
    }

    fn forward(
        &self,
        x_qkp: &Tensor,
        x_vg: &Tensor,
        basis_t: &Tensor,
        chunk_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let t = x_qkp.dim(0)?;
        let (h, qd, pd, vd) = (self.heads, self.qd, self.pd, self.vd);
        let qdim = h * qd;
        let vdim = h * vd;
        let n_lags = 2 * t - 1;
        let k_scale = 1.0 / (qd as f64).sqrt();

        let qkp = self.qkp_in_proj.apply(&self.in_norm.apply(x_qkp)?)?;
        let q = qkp
            .narrow(1, 0, qdim)?
            .affine(k_scale, 0.0)?
            .reshape((t, h, qd))?
            .transpose(0, 1)?
            .contiguous()?;
        let k = qkp
            .narrow(1, qdim, qdim)?
            .reshape((t, h, qd))?
            .transpose(0, 1)?
            .transpose(1, 2)?
            .contiguous()?;
        let p = qkp
            .narrow(1, 2 * qdim, h * pd)?
            .reshape((t, h, pd))?
            .transpose(0, 1)?
            .contiguous()?;

        // rwb: (h * pd, n_lags) -> (h, pd, n_lags)
        let rwb = self
            .rel_w
            .matmul(basis_t)?
            .reshape((h, pd, n_lags))?
            .contiguous()?;
        let pos_all = p.matmul(&rwb)?;
        let pos = gather_rel_pos(&pos_all, h, t, t, n_lags)?;

        let mut scores = q.matmul(&k)?.add(&pos)?;
        if let Some(cond) = chunk_mask {
            let neg = Tensor::new(-1000.0f32, x_qkp.device())?.broadcast_as((h, t, t))?;
            scores = cond.broadcast_as((h, t, t))?.where_cond(&neg, &scores)?;
        }
        let attn = ops::softmax_last_dim(&scores)?;

        let vg = self.vg_in_proj.apply(x_vg)?;
        let v_raw = vg.narrow(1, 0, vdim)?;
        let g_in = ops::sigmoid(&vg.narrow(1, vdim, vdim)?)?;
        let g_out = ops::sigmoid(&vg.narrow(1, 2 * vdim, vdim)?)?;
        let v_all = v_raw.mul(&g_in)?;
        let wm = causal_weighted_mean(&v_all, &self.wm_w)?;

        let v = v_all.reshape((t, h, vd))?.transpose(0, 1)?.contiguous()?;
        let out_v = attn
            .matmul(&v)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((t, vdim))?;
        let gated = out_v.add(&wm)?.mul(&g_out)?;
        self.out_proj.apply(&gated)
    }
}

struct ZapLayer {
    ff1: ZapFfn,
    attn: ZapAttn,
    conv: Option<ZapConv>,
    ff2: Option<ZapFfn>,
    norm: CausalSeqNorm,
}

impl ZapLayer {
    fn forward(
        &self,
        mut src: Tensor,
        basis_t: &Tensor,
        chunk_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let src_orig = src.clone();
        src = src.add(&self.ff1.forward(&src)?)?;
        src = src.add(&self.attn.forward(&src_orig, &src, basis_t, chunk_mask)?)?;
        if let Some(conv) = &self.conv {
            src = src.add(&conv.forward(&src)?)?;
            if let Some(ff2) = &self.ff2 {
                src = src.add(&ff2.forward(&src)?)?;
            }
        }
        // src = src_orig + 0.25 * (src - src_orig)
        let blended = src_orig.add(&src.sub(&src_orig)?.affine(0.25, 0.0)?)?;
        self.norm.apply(&blended)?.clamp(-5.0f32, 5.0f32)
    }
}

struct ZapStack {
    ds: usize,
    proj_w_t: Tensor, // (d0*ds, dim)
    proj_w: Tensor,   // (dim, d0*ds)
    input_scale: f64,
    residual_scales: Vec<f64>,
    layers: Vec<ZapLayer>,
}

impl ZapStack {
    fn forward(
        &self,
        x_full: &Tensor,
        t_pad: usize,
        d0: usize,
        chunk_size: usize,
        left_chunks: usize,
    ) -> Result<Tensor> {
        let t = t_pad / self.ds;
        let full_dim = d0 * self.ds;
        let chunk_s = if chunk_size >= self.ds {
            chunk_size / self.ds
        } else {
            0
        };

        let grouped = x_full.reshape((t, full_dim))?;
        let mut src = grouped.matmul(&self.proj_w_t)?;
        let mut bypass = src.affine(self.residual_scales[0], 0.0)?;
        src = src.affine(self.input_scale, 0.0)?;

        let basis_t = angular_freq_basis(t, x_full.device())?.t()?.contiguous()?;
        let chunk_mask = (chunk_s > 0)
            .then(|| {
                let mut m = vec![0u8; t * t];
                for i in 0..t {
                    let tc = i.checked_div(chunk_s).unwrap_or(0);
                    let lo_j = tc.saturating_sub(left_chunks) * chunk_s;
                    let hi_j = ((tc + 1) * chunk_s).min(t);
                    for j in 0..t {
                        if j < lo_j || j >= hi_j {
                            m[i * t + j] = 1;
                        }
                    }
                }
                Tensor::from_vec(m, (1, t, t), x_full.device())?.ne(0u8)
            })
            .transpose()?;

        for (l, layer) in self.layers.iter().enumerate() {
            src = layer.forward(src, &basis_t, chunk_mask.as_ref())?;
            bypass = bypass.add(&src.affine(self.residual_scales[l + 1], 0.0)?)?;
        }

        let delta = bypass.matmul(&self.proj_w)?.reshape((t_pad, d0))?;
        x_full.add(&delta)
    }
}

pub struct ZapEncoder {
    embed: ZapEmbed,
    stacks: Vec<ZapStack>,
    out_norm: RmsNorm,
    pub d0: usize,
    pub enc_dim: usize,
    ds_max: usize,
    out_ds: usize,
}

impl ZapEncoder {
    pub fn load(w: &mut WeightSource, device: &Device) -> Result<Self> {
        let ns = w.c("n_stacks", 1, 16)?;
        let d0 = w.c("encoder_dim.0", 4, 4096)?;
        let out_ds = if w.cfg.contains_key("output_downsampling_factor") {
            w.c("output_downsampling_factor", 1, 16)?
        } else {
            2
        };
        let enc_dim = d0 * out_ds;

        let mut stacks = Vec::with_capacity(ns);
        let mut ds_max = 1usize;
        for s in 0..ns {
            let dim = w.c(&format!("encoder_dim.{s}"), 4, 4096)?;
            let nl = w.c(&format!("num_encoder_layers.{s}"), 1, 64)?;
            let ds = w.c(&format!("downsampling_factor.{s}"), 1, 64)?;
            let heads = w.c(&format!("num_heads.{s}"), 1, 64)?;
            let qd = w.c(&format!("query_head_dim.{s}"), 1, 1024)?;
            let vd = w.c(&format!("value_head_dim.{s}"), 1, 1024)?;
            let pd = w.c(&format!("pos_head_dim.{s}"), 1, 1024)?;
            let kernel = w.c(&format!("cnn_module_kernel.{s}"), 0, 255)?;
            ds_max = ds_max.max(ds);

            let base = format!("encoder.encoders.{s}");
            let full_dim = d0 * ds;
            let proj_w =
                w.take_tensor_shaped(&format!("{base}.proj.weight"), &[dim, full_dim], device)?;
            let proj_w_t = proj_w.t()?.contiguous()?;
            let input_scale = w.take_scalar(&format!("{base}.input_scale"))? as f64;
            let residual_scales: Vec<f64> = w
                .take_vec(&format!("{base}.residual_scales"), nl + 1)?
                .into_iter()
                .map(|v| v as f64)
                .collect();

            let mut layers = Vec::with_capacity(nl);
            for l in 0..nl {
                let p = format!("{base}.layers.{l}");
                let ff1 = ZapFfn::load(w, &format!("{p}.feed_forward1"), dim, device)?;
                let attn =
                    ZapAttn::load(w, &format!("{p}.self_attn"), dim, heads, qd, pd, vd, device)?;
                let (conv, ff2) = if kernel > 0 {
                    (
                        Some(ZapConv::load(
                            w,
                            &format!("{p}.conv_module"),
                            dim,
                            kernel,
                            device,
                        )?),
                        Some(ZapFfn::load(w, &format!("{p}.feed_forward2"), dim, device)?),
                    )
                } else {
                    (None, None)
                };
                let norm = CausalSeqNorm::load(w, &format!("{p}.norm"))?;
                layers.push(ZapLayer {
                    ff1,
                    attn,
                    conv,
                    ff2,
                    norm,
                });
            }
            stacks.push(ZapStack {
                ds,
                proj_w_t,
                proj_w,
                input_scale,
                residual_scales,
                layers,
            });
        }

        if !ds_max.is_multiple_of(out_ds) {
            return Err(Error::Msg(
                "TinyASR Zapformer ds_max not divisible by output_downsampling_factor".into(),
            ));
        }
        let out_norm = RmsNorm::load(w, "encoder.out_norm")?;
        let embed = ZapEmbed::load(w, d0, device)?;

        Ok(Self {
            embed,
            stacks,
            out_norm,
            d0,
            enc_dim,
            ds_max,
            out_ds,
        })
    }

    /// Encodes fbank features `(t, 80)` -> `(t_out, enc_dim)`.
    /// `chunk_size == 0` runs full-context; `chunk_size > 0` runs causal chunked streaming.
    pub fn encode(
        &self,
        feats: &Tensor,
        lang_vec: &Tensor,
        chunk_size: usize,
        left_frames: usize,
    ) -> Result<Tensor> {
        let t = feats.dim(0)?;
        if t < 7 {
            return Tensor::zeros((0, self.enc_dim), DType::F32, feats.device());
        }
        let mut e = self.embed.forward(feats)?.broadcast_add(lang_vec)?;
        let tc = e.dim(0)?;
        if tc == 0 {
            return Tensor::zeros((0, self.enc_dim), DType::F32, feats.device());
        }
        let t_pad = tc.div_ceil(self.ds_max) * self.ds_max;
        if t_pad > tc {
            let last = e.narrow(0, tc - 1, 1)?.repeat((t_pad - tc, 1))?;
            e = Tensor::cat(&[&e, &last], 0)?;
        }

        let left_chunks = left_frames.checked_div(chunk_size).unwrap_or(0);
        for st in &self.stacks {
            e = st.forward(&e, t_pad, self.d0, chunk_size, left_chunks)?;
        }

        let t_out = tc.div_ceil(self.out_ds);
        let down = e
            .reshape((t_pad / self.out_ds, self.enc_dim))?
            .narrow(0, 0, t_out)?
            .contiguous()?;
        self.out_norm.apply(&down)
    }
}
