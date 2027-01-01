//! MAGI-2 4-axis multimodal Fourier RoPE, shared video/audio clock, sinusoidal diffusion-time
//! embedding, and token sequence builder (`[video] [audio] [text] [refs]`).

use inference_tensor::{DType, Device, Result, Tensor};

use crate::magi2::{
    AUDIO_MODALITY, Magi2DataProxyConfig, TEXT_MODALITY, VIDEO_MODALITY,
    transformer::Magi2Transformer,
};

const REFERENCE_VIDEO_FPS: f64 = 12.5;

/// Reference media latents in slot order per modality.
#[derive(Clone, Default)]
pub struct Magi2References {
    /// `[T, 64]` normalized audio latents.
    pub audios: Vec<Tensor>,
    /// `[C, 1, H, W]` video/image latents.
    pub images: Vec<Tensor>,
    /// `[C, T, H, W]` video latents.
    pub videos: Vec<Tensor>,
    /// Index of the parent video for each audio track, or `-1` for standalone audio.
    pub audio_parents: Vec<i32>,
}

/// Flatten `[C, T, H, W]` latent into `[T * H * W, C]` token rows in `(t, h, w)` order.
pub fn latent_to_tokens(latent: &Tensor) -> Result<Tensor> {
    let (c, t, h, w) = latent.dims4()?;
    latent
        .reshape((c, t * h * w))?
        .transpose(0, 1)?
        .contiguous()
}

/// Sinusoidal 1D diffusion-time embedding: `position * 1000` -> `[N, dim]` `[cos | sin]` in F32.
pub fn sinusoidal_embedding_1d(dim: usize, position: &Tensor) -> Result<Tensor> {
    let half = dim / 2;
    let pos = position.to_dtype(DType::F32)?.flatten_all()?;
    let n = pos.elem_count();
    let freqs_vec: Vec<f32> = (0..half)
        .map(|i| (-10000.0f64.ln() * (i as f64) / (half as f64)).exp() as f32)
        .collect();
    let freqs = Tensor::from_vec(freqs_vec, (1, half), pos.device())?;
    let args = (pos.reshape((n, 1))? * 1000.0)?.broadcast_mul(&freqs)?;
    Tensor::cat(&[&args.cos()?, &args.sin()?], 1)
}

/// 3-axis `[T*H*W, 9]` coordinates `(t, h, w, T, H, W, ref_T, ref_H, ref_W)`.
pub fn get_coords(
    shape: (usize, usize, usize),
    ref_shape: (usize, usize, usize),
    time_positions: Option<&[f32]>,
    device: &Device,
) -> Result<Tensor> {
    let (t_len, h_len, w_len) = shape;
    let (rt, rh, rw) = ref_shape;
    let n = t_len * h_len * w_len;
    let mut data = Vec::with_capacity(n * 9);
    for ti in 0..t_len {
        let tv = time_positions.map_or(ti as f32, |tp| tp[ti]);
        for hi in 0..h_len {
            for wi in 0..w_len {
                data.extend_from_slice(&[
                    tv,
                    hi as f32,
                    wi as f32,
                    t_len as f32,
                    h_len as f32,
                    w_len as f32,
                    rt as f32,
                    rh as f32,
                    rw as f32,
                ]);
            }
        }
    }
    Tensor::from_vec(data, (n, 9), device)
}

/// Prepend the text-order axis to 9-dim coords -> `[N, 10]`; text rows zero out `(t, h, w)`.
pub fn to_4axis(coords_9: &Tensor, text_pos: &[f32], zero_thw: bool) -> Result<Tensor> {
    let n = coords_9.dim(0)?;
    let axis = Tensor::from_vec(text_pos.to_vec(), (n, 1), coords_9.device())?;
    let thw = if zero_thw {
        Tensor::zeros((n, 3), DType::F32, coords_9.device())?
    } else {
        coords_9.narrow(1, 0, 3)?
    };
    let tail = coords_9.narrow(1, 3, 6)?;
    Tensor::cat(&[&axis, &thw, &tail], 1)
}

/// Compute `[sin | cos]` Fourier RoPE features `[L, rope_dim]` from 3-axis `[L, 9]` or 4-axis `[L, 10]` coords.
pub struct FourierRope {
    pub head_dim: usize,
    pub multimodal: bool,
    bands: Tensor,
}

impl FourierRope {
    pub fn new(head_dim: usize, multimodal: bool, device: &Device) -> Result<Self> {
        let num_bands = (head_dim / 8).max(1);
        let bands_vec: Vec<f32> = (0..num_bands)
            .map(|i| 1.0f32 / 10000.0f32.powf((i as f32) / (num_bands as f32)))
            .collect();
        let bands = Tensor::from_vec(bands_vec, (1, 1, num_bands), device)?;
        Ok(Self {
            head_dim,
            multimodal,
            bands,
        })
    }

    pub fn forward(&self, coords: &Tensor) -> Result<Tensor> {
        let coords_f = coords.to_dtype(DType::F32)?;
        let n = coords_f.dim(0)?;
        let first = usize::from(self.multimodal);
        let thw = coords_f.narrow(1, first, 3)?;
        let sizes = coords_f.narrow(1, first + 3, 3)?;
        let refs = coords_f.narrow(1, first + 6, 3)?;

        let ones = Tensor::ones_like(&sizes)?;
        let sizes_m1 = (&sizes - &ones)?;
        let refs_m1 = (&refs - &ones)?;
        // Where both sizes == 1 and refs == 1, scale = 1.0 (avoid 0/0).
        let both_one = sizes
            .eq(&ones)?
            .to_dtype(DType::F32)?
            .mul(&refs.eq(&ones)?.to_dtype(DType::F32)?)?;
        let safe_denom = (&sizes_m1 + &both_one)?;
        let raw_scale = (&refs_m1 / &safe_denom)?;
        let scales = (raw_scale * (&ones - &both_one)?)? + &both_one;
        let scales = scales?;

        // centers = (sizes - 1) / 2, with time center forced to 0.
        let half_sizes = (&sizes_m1 * 0.5)?;
        let zero_t = Tensor::zeros((n, 1), DType::F32, coords.device())?;
        let centers = Tensor::cat(&[&zero_t, &half_sizes.narrow(1, 1, 2)?], 1)?;

        let pos_thw = ((&thw - &centers)? * &scales)?;
        let pos = if self.multimodal {
            Tensor::cat(&[&coords_f.narrow(1, 0, 1)?, &pos_thw], 1)?
        } else {
            pos_thw
        };
        let n_axes = pos.dim(1)?;
        let num_bands = self.bands.dim(2)?;
        let proj = pos.reshape((n, n_axes, 1))?.broadcast_mul(&self.bands)?;
        Tensor::cat(&[&proj.sin()?, &proj.cos()?], 1)?.reshape((n, 2 * n_axes * num_bands))
    }
}

/// Rotate the first `rope.dim(1)` features of `x [S, H, D]` by `[sin | cos]` in `rope [S, rope_dim]`.
pub fn apply_rope(x: &Tensor, rope: &Tensor, out_dtype: DType) -> Result<Tensor> {
    let (s, h, d) = x.dims3()?;
    let rope_dim = rope.dim(1)?;
    let half = rope_dim / 2;
    let rope_f = rope.to_dtype(DType::F32)?;
    let sin = rope_f.narrow(1, 0, half)?.reshape((s, 1, half))?;
    let cos = rope_f.narrow(1, half, half)?.reshape((s, 1, half))?;

    let xf = x.to_dtype(DType::F32)?;
    let x1 = xf.narrow(2, 0, half)?;
    let x2 = xf.narrow(2, half, half)?;
    let r1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
    let r2 = (x2.broadcast_mul(&cos)? + x1.broadcast_mul(&sin)?)?;
    let rotated = if 2 * half < d {
        let rest = xf.narrow(2, 2 * half, d - 2 * half)?;
        Tensor::cat(&[&r1, &r2, &rest], 2)?
    } else {
        Tensor::cat(&[&r1, &r2], 2)?
    };
    debug_assert_eq!(rotated.dims3()?, (s, h, d));
    rotated.to_dtype(out_dtype)
}

struct Clock<'a> {
    cfg: &'a Magi2DataProxyConfig,
    stride: usize,
}

impl<'a> Clock<'a> {
    fn video_seconds(&self, latent_t: usize, fps: f64) -> f64 {
        if latent_t == 0 {
            0.0
        } else {
            (1.0 + ((latent_t - 1) * self.stride) as f64) / fps
        }
    }

    fn audio_seconds(&self, n: usize) -> f64 {
        if n == 0 {
            0.0
        } else {
            (n as f64) / self.cfg.audio_latent_fps
        }
    }

    fn video_positions(&self, latent_t: usize, fps: f64, seconds: Option<f64>) -> Vec<f32> {
        let secs = seconds.unwrap_or_else(|| self.video_seconds(latent_t, fps));
        if latent_t <= 1 {
            return vec![0.0; latent_t];
        }
        let chunk = (secs - 1.0 / fps) / ((latent_t - 1) as f64);
        let mut out = Vec::with_capacity(latent_t);
        out.push(0.0);
        for idx in 0..(latent_t - 1) {
            let t = (1.0 / fps + chunk * (idx as f64 + 0.5)) * self.cfg.time_pos_fps;
            out.push(t as f32);
        }
        out
    }

    fn audio_positions(&self, n: usize, start: f64, seconds: Option<f64>) -> Vec<f32> {
        let step = match seconds {
            Some(s) => s / (n as f64),
            None => 1.0 / self.cfg.audio_latent_fps,
        };
        (0..n)
            .map(|i| (start + (i as f64 + 0.5) * step * self.cfg.time_pos_fps) as f32)
            .collect()
    }
}

/// Precomputed multimodal sequence layout shared across all denoising steps of one request.
pub struct Magi2Sequence {
    pub cfg: Magi2DataProxyConfig,
    pub grid: (usize, usize, usize),
    pub v_tokens: usize,
    pub a_tokens: usize,
    pub valid: usize,
    pub modality: Vec<u32>,
    pub coords: Tensor,
    pub static_x: Tensor,
    pub text: Tensor,
    pub device: Device,
}

impl Magi2Sequence {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: Magi2DataProxyConfig,
        grid: (usize, usize, usize),
        fps: f64,
        stride: usize,
        audio_len: usize,
        text: Tensor,
        refs: &Magi2References,
        device: &Device,
    ) -> Result<Self> {
        let (t_len, h_len, w_len) = grid;
        let v_tokens = t_len * h_len * w_len;
        let l_tokens = text.dim(0)?;

        let mut ref_chunks: Vec<(u32, Tensor)> = Vec::new();
        for a in &refs.audios {
            ref_chunks.push((AUDIO_MODALITY, a.to_dtype(DType::F32)?));
        }
        for img in &refs.images {
            ref_chunks.push((VIDEO_MODALITY, latent_to_tokens(img)?.to_dtype(DType::F32)?));
        }
        for vid in &refs.videos {
            ref_chunks.push((VIDEO_MODALITY, latent_to_tokens(vid)?.to_dtype(DType::F32)?));
        }

        let mut modality = Vec::with_capacity(v_tokens + audio_len + l_tokens);
        modality.resize(v_tokens, VIDEO_MODALITY);
        modality.resize(v_tokens + audio_len, AUDIO_MODALITY);
        modality.resize(v_tokens + audio_len + l_tokens, TEXT_MODALITY);
        for (m, rows) in &ref_chunks {
            modality.resize(modality.len() + rows.dim(0)?, *m);
        }
        let valid = modality.len();

        // Build 4-axis multimodal coordinates matching SandAI's `_coords`.
        let clock = Clock { cfg: &cfg, stride };
        let seconds = clock
            .video_seconds(t_len, fps)
            .max(clock.audio_seconds(audio_len));
        let mut coord_parts: Vec<Tensor> = Vec::new();
        let mut cursor = 0usize;

        let video_pos = clock.video_positions(t_len, fps, Some(seconds));
        let v_coords = get_coords(grid, grid, Some(&video_pos), device)?;
        coord_parts.push(to_4axis(&v_coords, &vec![cursor as f32; v_tokens], false)?);
        cursor += 1;

        if audio_len > 0 {
            let a_pos = clock.audio_positions(audio_len, 0.0, Some(seconds));
            let a_coords = get_coords((audio_len, 1, 1), (audio_len, 1, 1), Some(&a_pos), device)?;
            coord_parts.push(to_4axis(&a_coords, &vec![cursor as f32; audio_len], false)?);
            cursor += 1;
        }
        if l_tokens > 0 {
            let t_coords = get_coords((l_tokens, 1, 1), (1, 1, 1), None, device)?;
            let axis: Vec<f32> = (0..l_tokens).map(|i| (cursor + i) as f32).collect();
            coord_parts.push(to_4axis(&t_coords, &axis, true)?);
            cursor += l_tokens + 1;
        }

        // Reference slots follow generated clip at 1s spacing.
        let mut start_t = (seconds + 1.0) * cfg.time_pos_fps;
        for (k, a) in refs.audios.iter().enumerate() {
            let n = a.dim(0)?;
            let pos = clock.audio_positions(n, start_t, None);
            let c = get_coords((n, 1, 1), (n, 1, 1), Some(&pos), device)?;
            coord_parts.push(to_4axis(&c, &vec![cursor as f32; n], false)?);
            let parent = refs.audio_parents.get(k).copied().unwrap_or(-1);
            if parent == -1 {
                cursor += 1;
                start_t += (clock.audio_seconds(n) + 1.0) * cfg.time_pos_fps;
            }
        }
        for img in &refs.images {
            let (_, _, ih, iw) = img.dims4()?;
            let c = get_coords((1, ih, iw), (1, ih, iw), Some(&[start_t as f32]), device)?;
            coord_parts.push(to_4axis(&c, &vec![cursor as f32; ih * iw], false)?);
            cursor += 1;
            start_t += cfg.time_pos_fps;
        }
        for vid in &refs.videos {
            let (_, vt, vh, vw) = vid.dims4()?;
            let pos: Vec<f32> = clock
                .video_positions(vt, REFERENCE_VIDEO_FPS, None)
                .into_iter()
                .map(|p| p + start_t as f32)
                .collect();
            let c = get_coords((vt, vh, vw), (vt, vh, vw), Some(&pos), device)?;
            coord_parts.push(to_4axis(&c, &vec![cursor as f32; vt * vh * vw], false)?);
            cursor += 1;
            start_t += (clock.video_seconds(vt, REFERENCE_VIDEO_FPS) + 1.0) * cfg.time_pos_fps;
        }

        let refs_coords: Vec<&Tensor> = coord_parts.iter().collect();
        let coords = Tensor::cat(&refs_coords, 0)?;

        // Static latent rows [valid, max_latent_dim] (64 channels, matching audio_in_channels).
        let static_rows = {
            let mut parts = Vec::new();
            let base_zeros =
                Tensor::zeros((v_tokens + audio_len + l_tokens, 64), DType::F32, device)?;
            parts.push(base_zeros);
            for (_, rows) in &ref_chunks {
                let r_n = rows.dim(0)?;
                let r_c = rows.dim(1)?;
                if r_c < 64 {
                    let pad = Tensor::zeros((r_n, 64 - r_c), DType::F32, device)?;
                    parts.push(Tensor::cat(&[&rows.to_device(device)?, &pad], 1)?);
                } else {
                    parts.push(rows.narrow(1, 0, 64)?.to_device(device)?);
                }
            }
            let r_refs: Vec<&Tensor> = parts.iter().collect();
            Tensor::cat(&r_refs, 0)?
        };

        Ok(Self {
            cfg,
            grid,
            v_tokens,
            a_tokens: audio_len,
            valid,
            modality,
            coords,
            static_x: static_rows,
            text: text.to_device(device)?,
            device: device.clone(),
        })
    }

    /// Run one denoising forward step for noisy `video [C_v, T, H, W]` (`video_t [T]`) and
    /// `audio [A, C_a]` (`audio_t`), returning `(v_video [C_v, T, H, W], v_audio [A, C_a])` in F32.
    pub fn forward(
        &self,
        model: &Magi2Transformer,
        video: &Tensor,
        video_t: &[f32],
        audio: &Tensor,
        audio_t: f32,
    ) -> Result<(Tensor, Tensor)> {
        let (c_v, t_len, h_len, w_len) = video.dims4()?;
        let c_a = audio.dim(1)?;
        let out_dim = c_v.max(c_a).max(64);

        let v_tok = latent_to_tokens(video)?.to_dtype(DType::F32)?;
        let v_padded = if c_v < out_dim {
            let pad = Tensor::zeros((self.v_tokens, out_dim - c_v), DType::F32, &self.device)?;
            Tensor::cat(&[&v_tok, &pad], 1)?
        } else {
            v_tok
        };

        let mut x_parts: Vec<Tensor> = vec![v_padded];
        if self.a_tokens > 0 {
            let a_f = audio.to_dtype(DType::F32)?;
            let a_padded = if c_a < out_dim {
                let pad = Tensor::zeros((self.a_tokens, out_dim - c_a), DType::F32, &self.device)?;
                Tensor::cat(&[&a_f, &pad], 1)?
            } else {
                a_f
            };
            x_parts.push(a_padded);
        }
        let rest_start = self.v_tokens + self.a_tokens;
        if rest_start < self.valid {
            x_parts.push(
                self.static_x
                    .narrow(0, rest_start, self.valid - rest_start)?,
            );
        }
        let x_refs: Vec<&Tensor> = x_parts.iter().collect();
        let x = Tensor::cat(&x_refs, 0)?;

        let spatial = h_len * w_len;
        let mut raw_t = vec![0.0f32; self.valid];
        for (ti, &tv) in video_t.iter().enumerate() {
            let base = ti * spatial;
            for s in 0..spatial {
                raw_t[base + s] = tv;
            }
        }
        for s in 0..self.a_tokens {
            raw_t[self.v_tokens + s] = audio_t;
        }
        let raw_t_tensor = Tensor::from_vec(raw_t, (self.valid,), &self.device)?;
        let time_features = sinusoidal_embedding_1d(self.cfg.time_channel_dim, &raw_t_tensor)?;

        let out = model.forward(
            &x,
            &self.text,
            &self.coords,
            &self.modality,
            &time_features,
            self.valid,
        )?;
        let video_v = out
            .narrow(0, 0, self.v_tokens)?
            .narrow(1, 0, c_v)?
            .reshape((t_len, h_len, w_len, c_v))?
            .permute((3, 0, 1, 2))?
            .contiguous()?;
        let audio_v = if self.a_tokens > 0 {
            out.narrow(0, self.v_tokens, self.a_tokens)?
                .narrow(1, 0, c_a)?
                .contiguous()?
        } else {
            Tensor::zeros((0, c_a), DType::F32, &self.device)?
        };
        Ok((video_v, audio_v))
    }
}
