//! 3D/1D split and interleaved rotary positional embeddings and video/audio patchifiers.

use inference_tensor::{DType, Device, Result, Tensor};

/// Rotary embedding layout used by LTX-2.x transformers and connectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum LtxRopeType {
    Interleaved,
    #[default]
    Split,
}

impl LtxRopeType {
    pub fn from_str_name(s: &str) -> Self {
        match s {
            "interleaved" => Self::Interleaved,
            _ => Self::Split,
        }
    }
}

/// Spatio-temporal downsampling factors of the Video VAE (8x time, 32x height, 32x width).
#[derive(Clone, Copy, Debug)]
pub struct SpatioTemporalScaleFactors {
    pub time: usize,
    pub height: usize,
    pub width: usize,
}

impl Default for SpatioTemporalScaleFactors {
    fn default() -> Self {
        Self {
            time: 8,
            height: 32,
            width: 32,
        }
    }
}

/// Generates the base frequency grid `(dim / (2 * n_pos_dims),)` in f32.
pub fn generate_freq_grid(
    theta: f64,
    n_pos_dims: usize,
    inner_dim: usize,
    double_precision: bool,
    device: &Device,
) -> Result<Tensor> {
    let n_elem = 2 * n_pos_dims;
    let count = inner_dim / n_elem;
    let mut vals = Vec::with_capacity(count);
    let log_theta = theta.ln();
    for i in 0..count {
        let frac = if count <= 1 {
            0.0
        } else {
            i as f64 / (count - 1) as f64
        };
        let v = if double_precision {
            (frac * log_theta).exp() * (std::f64::consts::PI / 2.0)
        } else {
            let f32_exp = (frac as f32) * (log_theta as f32);
            (f32_exp.exp() * (std::f32::consts::FRAC_PI_2)) as f64
        };
        vals.push(v as f32);
    }
    Tensor::from_vec(vals, (count,), device)
}

/// Precomputes `(cos, sin)` rotary embeddings for `indices_grid` of shape `(B, n_dims, T)` or `(B, n_dims, T, 2)`.
#[allow(clippy::too_many_arguments)]
pub fn precompute_freqs_cis(
    indices_grid: &Tensor,
    dim: usize,
    out_dtype: DType,
    theta: f64,
    max_pos: &[usize],
    use_middle_indices_grid: bool,
    num_attention_heads: usize,
    rope_type: LtxRopeType,
    double_precision: bool,
) -> Result<(Tensor, Tensor)> {
    let device = indices_grid.device();
    let n_pos_dims = indices_grid.dim(1)?;
    if n_pos_dims != max_pos.len() {
        inference_tensor::bail!(
            "indices_grid pos dims ({n_pos_dims}) != max_pos len ({})",
            max_pos.len()
        );
    }

    let grid_3d = if indices_grid.rank() == 4 {
        let start = indices_grid.narrow(3, 0, 1)?.squeeze(3)?;
        if use_middle_indices_grid {
            let end = indices_grid.narrow(3, 1, 1)?.squeeze(3)?;
            ((start + end)? * 0.5)?
        } else {
            start
        }
    } else {
        indices_grid.clone()
    };
    let grid_3d = grid_3d.to_dtype(DType::F32)?;

    let (b, _, t) = grid_3d.dims3()?;
    let mut frac_dims = Vec::with_capacity(n_pos_dims);
    for (i, &mp) in max_pos.iter().enumerate() {
        let d = (grid_3d.narrow(1, i, 1)?.squeeze(1)? / (mp as f64))?;
        frac_dims.push(d);
    }
    // (B, T, n_pos_dims)
    let frac = Tensor::stack(&frac_dims, 2)?;
    let indices = generate_freq_grid(theta, n_pos_dims, dim, double_precision, device)?;
    let count = indices.dim(0)?;

    // (B, T, n_pos_dims, 1) * 2 - 1 -> (B, T, n_pos_dims, count) -> transpose(-1,-2) -> (B, T, count * n_pos_dims)
    let scaled = ((frac.unsqueeze(3)? * 2.0)? - 1.0)?;
    let freqs = scaled
        .broadcast_mul(&indices.reshape((1, 1, 1, count))?)?
        .transpose(2, 3)?
        .reshape((b, t, count * n_pos_dims))?;

    let n_elem = 2 * n_pos_dims;
    let pad_size = dim % n_elem;

    let (cos, sin) = match rope_type {
        LtxRopeType::Split => {
            let mut cos = freqs.cos()?;
            let mut sin = freqs.sin()?;
            let half_pad = pad_size / 2;
            if half_pad > 0 {
                let cos_pad = Tensor::ones((b, t, half_pad), DType::F32, device)?;
                let sin_pad = Tensor::zeros((b, t, half_pad), DType::F32, device)?;
                cos = Tensor::cat(&[&cos_pad, &cos], 2)?;
                sin = Tensor::cat(&[&sin_pad, &sin], 2)?;
            }
            let half_head = (dim / 2) / num_attention_heads;
            let cos = cos
                .reshape((b, t, num_attention_heads, half_head))?
                .transpose(1, 2)?
                .contiguous()?;
            let sin = sin
                .reshape((b, t, num_attention_heads, half_head))?
                .transpose(1, 2)?
                .contiguous()?;
            (cos, sin)
        }
        LtxRopeType::Interleaved => {
            let cos = freqs
                .cos()?
                .unsqueeze(3)?
                .repeat((1, 1, 1, 2))?
                .flatten(2, 3)?;
            let sin = freqs
                .sin()?
                .unsqueeze(3)?
                .repeat((1, 1, 1, 2))?
                .flatten(2, 3)?;
            if pad_size > 0 {
                let cos_pad = Tensor::ones((b, t, pad_size), DType::F32, device)?;
                let sin_pad = Tensor::zeros((b, t, pad_size), DType::F32, device)?;
                (
                    Tensor::cat(&[&cos_pad, &cos], 2)?,
                    Tensor::cat(&[&sin_pad, &sin], 2)?,
                )
            } else {
                (cos, sin)
            }
        }
    };

    Ok((cos.to_dtype(out_dtype)?, sin.to_dtype(out_dtype)?))
}

/// Applies split or interleaved RoPE to `x` of shape `(B, T, H*D)`.
pub fn apply_rotary_emb(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    rope_type: LtxRopeType,
) -> Result<Tensor> {
    match rope_type {
        LtxRopeType::Split => {
            let (b, t, hd) = x.dims3()?;
            let h = cos.dim(1)?;
            let d = hd / h;
            let half = d / 2;
            let x4 = x.reshape((b, t, h, d))?.transpose(1, 2)?; // (B, H, T, D)
            let x1 = x4.narrow(3, 0, half)?;
            let x2 = x4.narrow(3, half, half)?;
            let cos = cos.to_dtype(x.dtype())?;
            let sin = sin.to_dtype(x.dtype())?;
            let o1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
            let o2 = (x2.broadcast_mul(&cos)? + x1.broadcast_mul(&sin)?)?;
            Tensor::cat(&[&o1, &o2], 3)?
                .transpose(1, 2)?
                .reshape((b, t, hd))
        }
        LtxRopeType::Interleaved => {
            let (b, t, hd) = x.dims3()?;
            let pairs = x.reshape((b, t, hd / 2, 2))?;
            let t1 = pairs.narrow(3, 0, 1)?;
            let t2 = pairs.narrow(3, 1, 1)?;
            let rot = Tensor::cat(&[&t2.neg()?, &t1], 3)?.reshape((b, t, hd))?;
            let cos = cos.to_dtype(x.dtype())?;
            let sin = sin.to_dtype(x.dtype())?;
            x.broadcast_mul(&cos)? + rot.broadcast_mul(&sin)?
        }
    }
}

/// Patchifies `(B, C, F, H, W)` video latents with patch_size=1 into `(B, F*H*W, C)`.
pub fn patchify_video(latents: &Tensor) -> Result<Tensor> {
    let (b, c, f, h, w) = latents.dims5()?;
    latents
        .permute((0, 2, 3, 4, 1))?
        .contiguous()?
        .reshape((b, f * h * w, c))
}

/// Unpatchifies `(B, F*H*W, C)` back into `(B, C, F, H, W)`.
pub fn unpatchify_video(tokens: &Tensor, f: usize, h: usize, w: usize) -> Result<Tensor> {
    let (b, _n, c) = tokens.dims3()?;
    tokens
        .reshape((b, f, h, w, c))?
        .permute((0, 4, 1, 2, 3))?
        .contiguous()
}

/// Builds pixel-space `[start, end)` coordinate bounds `(B, 3, F*H*W, 2)` for video latents.
#[allow(clippy::too_many_arguments)]
pub fn video_pixel_coords(
    batch: usize,
    frames: usize,
    height: usize,
    width: usize,
    scale: SpatioTemporalScaleFactors,
    fps: f32,
    causal_fix: bool,
    device: &Device,
) -> Result<Tensor> {
    let n = frames * height * width;
    let mut t_bounds = Vec::with_capacity(n * 2);
    let mut h_bounds = Vec::with_capacity(n * 2);
    let mut w_bounds = Vec::with_capacity(n * 2);

    for fi in 0..frames {
        let mut ts = (fi * scale.time) as f32;
        let mut te = ((fi + 1) * scale.time) as f32;
        if causal_fix {
            ts = (ts + 1.0 - scale.time as f32).max(0.0);
            te = (te + 1.0 - scale.time as f32).max(0.0);
        }
        ts /= fps;
        te /= fps;
        for hi in 0..height {
            let hs = (hi * scale.height) as f32;
            let he = ((hi + 1) * scale.height) as f32;
            for wi in 0..width {
                let ws = (wi * scale.width) as f32;
                let we = ((wi + 1) * scale.width) as f32;
                t_bounds.push(ts);
                t_bounds.push(te);
                h_bounds.push(hs);
                h_bounds.push(he);
                w_bounds.push(ws);
                w_bounds.push(we);
            }
        }
    }

    let mut all = Vec::with_capacity(batch * 3 * n * 2);
    for _ in 0..batch {
        all.extend_from_slice(&t_bounds);
        all.extend_from_slice(&h_bounds);
        all.extend_from_slice(&w_bounds);
    }
    Tensor::from_vec(all, (batch, 3, n, 2), device)
}

/// Patchifies `(B, C, T, M)` audio latents into `(B, T, C*M)`.
pub fn patchify_audio(latents: &Tensor) -> Result<Tensor> {
    let (b, c, t, m) = latents.dims4()?;
    latents
        .permute((0, 2, 1, 3))?
        .contiguous()?
        .reshape((b, t, c * m))
}

/// Unpatchifies `(B, T, C*M)` back into `(B, C, T, M)`.
pub fn unpatchify_audio(tokens: &Tensor, c: usize, m: usize) -> Result<Tensor> {
    let (b, t, _cm) = tokens.dims3()?;
    tokens
        .reshape((b, t, c, m))?
        .permute((0, 2, 1, 3))?
        .contiguous()
}

/// Builds audio latent timestamp bounds `(B, 1, T, 2)` in seconds.
pub fn audio_time_coords(
    batch: usize,
    frames: usize,
    sample_rate: usize,
    hop_length: usize,
    downsample_factor: usize,
    is_causal: bool,
    device: &Device,
) -> Result<Tensor> {
    let mut vals = Vec::with_capacity(batch * frames * 2);
    let causal_offset = if is_causal { 1.0 } else { 0.0 };
    let sec_per_frame = hop_length as f32 / sample_rate as f32;
    let ds = downsample_factor as f32;
    for _ in 0..batch {
        for fi in 0..frames {
            let s_idx = (fi as f32 * ds + causal_offset - ds).max(0.0);
            let e_idx = ((fi + 1) as f32 * ds + causal_offset - ds).max(0.0);
            vals.push(s_idx * sec_per_frame);
            vals.push(e_idx * sec_per_frame);
        }
    }
    Tensor::from_vec(vals, (batch, 1, frames, 2), device)
}
