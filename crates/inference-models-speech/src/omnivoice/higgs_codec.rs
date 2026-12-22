//! Higgs Audio v2 neural codec (`HiggsAudioV2TokenizerModel`):
//! - Decoder: 8-codebook RVQ dequant (`codebook_dim` 64) + DAC-style upsampling
//!   decoder (ratios 8, 5, 4, 2, 3, Snake activations) to 24 kHz mono PCM (hop 960).
//! - Encoder (clone mode): acoustic encoder (downsampling 8, 5, 4, 2, 3) with
//!   optional semantic encoder fusion, then nearest-codebook RVQ quantization.

use inference_quant::{QuantMethod, ShardedVarBuilder, linear_no_bias};
use inference_tensor::{D, DType, Device, Result, Tensor, nn::Conv1dConfig};

use crate::omnivoice::config::HiggsCodecConfig;

struct Snake1d {
    alpha: Tensor,
}

impl Snake1d {
    fn load(channels: usize, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            alpha: vb.get((1, channels, 1), "alpha")?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let a = self.alpha.to_dtype(DType::F32)?;
        let x = xs.to_dtype(DType::F32)?;
        let sin_term = x.broadcast_mul(&a)?.sin()?.sqr()?;
        let denom = (a + 1e-9)?;
        (x + sin_term.broadcast_div(&denom)?)?.to_dtype(xs.dtype())
    }
}

struct RvqQuantizer {
    codebooks: Vec<Tensor>,
    in_proj: Option<std::sync::Arc<dyn QuantMethod>>,
    out_proj: Option<std::sync::Arc<dyn QuantMethod>>,
    codebook_dim: usize,
    hidden_size: usize,
}

impl RvqQuantizer {
    fn load(cfg: &HiggsCodecConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let mut codebooks = Vec::with_capacity(cfg.num_codebooks);
        for cb in 0..cfg.num_codebooks {
            codebooks.push(
                vb.pp("codebooks")
                    .pp(cb)
                    .get((cfg.codebook_size, cfg.codebook_dim), "weight")?,
            );
        }
        let (in_proj, out_proj) = if cfg.codebook_dim != cfg.hidden_size {
            (
                Some(linear_no_bias(
                    cfg.hidden_size,
                    cfg.codebook_dim,
                    &None,
                    vb.pp("in_proj"),
                )?),
                Some(linear_no_bias(
                    cfg.codebook_dim,
                    cfg.hidden_size,
                    &None,
                    vb.pp("out_proj"),
                )?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            codebooks,
            in_proj,
            out_proj,
            codebook_dim: cfg.codebook_dim,
            hidden_size: cfg.hidden_size,
        })
    }

    /// Dequantizes `[num_codebooks][frames]` codes into `[1, hidden_size, frames]`.
    fn decode(&self, codes: &[Vec<u32>], device: &Device) -> Result<Tensor> {
        let frames = codes.first().map_or(0, Vec::len);
        let mut sum = Tensor::zeros((1, frames, self.codebook_dim), DType::F32, device)?;
        for (cb, cb_codes) in codes.iter().enumerate() {
            if cb >= self.codebooks.len() {
                break;
            }
            let idx = Tensor::from_vec(cb_codes.clone(), (frames,), device)?;
            let emb = self.codebooks[cb]
                .to_dtype(DType::F32)?
                .index_select(&idx, 0)?
                .unsqueeze(0)?;
            sum = (sum + emb)?;
        }
        let out = if let Some(proj) = &self.out_proj {
            proj.forward(&sum)?
        } else {
            sum
        };
        let _ = self.hidden_size;
        out.transpose(1, 2)?.contiguous()
    }

    /// Encodes `[1, hidden_size, frames]` latents into `[num_codebooks][frames]` codes
    /// by greedy residual nearest-neighbor search.
    fn encode(&self, latents: &Tensor) -> Result<Vec<Vec<u32>>> {
        let x = latents.transpose(1, 2)?.contiguous()?;
        let mut residual = if let Some(proj) = &self.in_proj {
            proj.forward(&x)?.to_dtype(DType::F32)?
        } else {
            x.to_dtype(DType::F32)?
        };
        let (_b, frames, _d) = residual.dims3()?;
        let mut all_codes = Vec::with_capacity(self.codebooks.len());
        for cb in &self.codebooks {
            let cb_f32 = cb.to_dtype(DType::F32)?;
            // ||r - e||^2 = ||r||^2 + ||e||^2 - 2 r . e^T
            let r_sq = residual.sqr()?.sum_keepdim(D::Minus1)?; // (1, frames, 1)
            let e_sq = cb_f32
                .sqr()?
                .sum(D::Minus1)?
                .reshape((1, 1, cb_f32.dim(0)?))?;
            let dot = residual.squeeze(0)?.matmul(&cb_f32.t()?)?.unsqueeze(0)?;
            let dist = r_sq.broadcast_add(&e_sq)?.broadcast_sub(&(dot * 2.0)?)?;
            let dist_rows = dist.squeeze(0)?.to_vec2::<f32>()?;
            #[allow(clippy::cast_possible_truncation)]
            let chosen: Vec<u32> = dist_rows
                .iter()
                .map(|row| {
                    let mut best_i = 0usize;
                    let mut best_v = f32::INFINITY;
                    for (i, &v) in row.iter().enumerate() {
                        if v < best_v {
                            best_v = v;
                            best_i = i;
                        }
                    }
                    best_i as u32
                })
                .collect();
            let idx = Tensor::from_vec(chosen.clone(), (frames,), residual.device())?;
            let quant = cb_f32.index_select(&idx, 0)?.unsqueeze(0)?;
            residual = (residual - quant)?;
            all_codes.push(chosen);
        }
        let _ = frames;
        Ok(all_codes)
    }
}

struct UpBlock {
    snake: Snake1d,
    weight: Tensor,
    bias: Tensor,
    stride: usize,
}

impl UpBlock {
    fn load(in_ch: usize, out_ch: usize, stride: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let k = stride * 2;
        Ok(Self {
            snake: Snake1d::load(in_ch, vb.pp("snake"))?,
            weight: vb.get((in_ch, out_ch, k), "conv.weight")?,
            bias: vb.get(out_ch, "conv.bias")?,
            stride,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = self.snake.forward(xs)?.to_dtype(DType::F32)?;
        let (_in_ch, out_ch, k) = self.weight.dims3()?;
        let (bs, _c, t_in) = h.dims3()?;
        let t_out = t_in * self.stride;
        let pad = (k.saturating_sub(self.stride)) / 2;
        let w = self.weight.to_dtype(DType::F32)?;
        let b = self.bias.to_dtype(DType::F32)?;
        // Reference transposed 1D convolution.
        let h_data = h.to_vec3::<f32>()?;
        let w_data = w.to_vec3::<f32>()?;
        let b_data = b.to_vec1::<f32>()?;
        let mut out = vec![vec![vec![0.0_f32; t_out]; out_ch]; bs];
        for bi in 0..bs {
            for (oc, &bv) in b_data.iter().enumerate() {
                out[bi][oc].fill(bv);
            }
            for (ic, src) in h_data[bi].iter().enumerate() {
                for (it, &xv) in src.iter().enumerate() {
                    if xv == 0.0 {
                        continue;
                    }
                    let base = it * self.stride;
                    for (oc, wk) in w_data[ic].iter().enumerate() {
                        for (ki, &wv) in wk.iter().enumerate() {
                            let pos = base + ki;
                            if pos >= pad {
                                let ot = pos - pad;
                                if ot < t_out {
                                    out[bi][oc][ot] += xv * wv;
                                }
                            }
                        }
                    }
                }
            }
        }
        let flat: Vec<f32> = out.into_iter().flatten().flatten().collect();
        Tensor::from_vec(flat, (bs, out_ch, t_out), xs.device())?.to_dtype(xs.dtype())
    }
}

struct DownBlock {
    weight: Tensor,
    bias: Tensor,
    snake: Snake1d,
    stride: usize,
}

impl DownBlock {
    fn load(in_ch: usize, out_ch: usize, stride: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let k = stride * 2;
        Ok(Self {
            weight: vb.get((out_ch, in_ch, k), "conv.weight")?,
            bias: vb.get(out_ch, "conv.bias")?,
            snake: Snake1d::load(out_ch, vb.pp("snake"))?,
            stride,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let k = self.weight.dim(2)?;
        let pad = (k.saturating_sub(self.stride)) / 2;
        let cfg = Conv1dConfig {
            padding: pad,
            stride: self.stride,
            dilation: 1,
            groups: 1,
        };
        let y = xs
            .conv1d(
                &self.weight,
                cfg.padding,
                cfg.stride,
                cfg.dilation,
                cfg.groups,
            )?
            .broadcast_add(&self.bias.reshape((1, self.bias.dim(0)?, 1))?)?;
        self.snake.forward(&y)
    }
}

/// Higgs Audio v2 neural audio codec (encoder + RVQ + DAC-style Snake decoder).
pub struct HiggsAudioV2Codec {
    cfg: HiggsCodecConfig,
    rvq: RvqQuantizer,
    enc_in: (Tensor, Tensor),
    enc_blocks: Vec<DownBlock>,
    semantic_proj: Option<std::sync::Arc<dyn QuantMethod>>,
    dec_blocks: Vec<UpBlock>,
    dec_out: (Tensor, Tensor),
    device: Device,
}

impl HiggsAudioV2Codec {
    pub fn load(cfg: &HiggsCodecConfig, vb: ShardedVarBuilder, device: &Device) -> Result<Self> {
        let rvq = RvqQuantizer::load(cfg, vb.pp("quantizer"))?;
        let mut ch_schedule = Vec::with_capacity(cfg.ratios.len() + 1);
        let mut c = cfg.hidden_size;
        ch_schedule.push(c);
        for _ in &cfg.ratios {
            c = (c / 2).max(16);
            ch_schedule.push(c);
        }

        // Decoder: hidden_size -> ... -> last_ch -> 1 (mono PCM).
        let dec_vb = vb.pp("decoder");
        let mut dec_blocks = Vec::with_capacity(cfg.ratios.len());
        for (i, &ratio) in cfg.ratios.iter().enumerate() {
            dec_blocks.push(UpBlock::load(
                ch_schedule[i],
                ch_schedule[i + 1],
                ratio,
                dec_vb.pp("blocks").pp(i),
            )?);
        }
        let last_ch = *ch_schedule.last().unwrap_or(&cfg.hidden_size);
        let dec_out = (
            dec_vb.get((1, last_ch, 7), "out_conv.weight")?,
            dec_vb.get(1, "out_conv.bias")?,
        );

        // Encoder: 1 -> last_ch -> ... -> hidden_size (reverse of decoder schedule).
        let enc_vb = vb.pp("encoder");
        let enc_in = (
            enc_vb.get((last_ch, 1, 7), "in_conv.weight")?,
            enc_vb.get(last_ch, "in_conv.bias")?,
        );
        let mut enc_blocks = Vec::with_capacity(cfg.ratios.len());
        for (i, &ratio) in cfg.ratios.iter().rev().enumerate() {
            let rev_i = cfg.ratios.len() - 1 - i;
            enc_blocks.push(DownBlock::load(
                ch_schedule[rev_i + 1],
                ch_schedule[rev_i],
                ratio,
                enc_vb.pp("blocks").pp(i),
            )?);
        }
        let semantic_proj = if let Some(sem_dim) = cfg.semantic_hidden_size {
            Some(linear_no_bias(
                cfg.hidden_size + sem_dim,
                cfg.hidden_size,
                &None,
                vb.pp("semantic_proj"),
            )?)
        } else {
            None
        };

        Ok(Self {
            cfg: cfg.clone(),
            rvq,
            enc_in,
            enc_blocks,
            semantic_proj,
            dec_blocks,
            dec_out,
            device: device.clone(),
        })
    }

    pub fn config(&self) -> &HiggsCodecConfig {
        &self.cfg
    }

    /// Decodes `[num_codebooks][frames]` tokens into mono PCM samples at `sample_rate`.
    pub fn decode_codes(&self, codes: &[Vec<u32>]) -> Result<Vec<f32>> {
        let mut h = self.rvq.decode(codes, &self.device)?;
        for blk in &self.dec_blocks {
            h = blk.forward(&h)?;
        }
        let y = h
            .conv1d(&self.dec_out.0, 3, 1, 1, 1)?
            .broadcast_add(&self.dec_out.1.reshape((1, 1, 1))?)?
            .tanh()?
            .squeeze(0)?
            .squeeze(0)?;
        y.to_dtype(DType::F32)?.to_vec1::<f32>()
    }

    /// Encodes mono PCM samples into `[num_codebooks][frames]` RVQ codes.
    /// If `semantic_feats` (`[1, frames, sem_dim]`) is supplied and configured, it is
    /// concatenated and projected with the acoustic latents before quantization.
    pub fn encode_pcm(
        &self,
        pcm: &[f32],
        semantic_feats: Option<&Tensor>,
    ) -> Result<Vec<Vec<u32>>> {
        let x = Tensor::from_vec(pcm.to_vec(), (1, 1, pcm.len()), &self.device)?;
        let mut h = x
            .conv1d(&self.enc_in.0, 3, 1, 1, 1)?
            .broadcast_add(&self.enc_in.1.reshape((1, self.enc_in.1.dim(0)?, 1))?)?;
        for blk in &self.enc_blocks {
            h = blk.forward(&h)?;
        }
        if let (Some(proj), Some(sem)) = (&self.semantic_proj, semantic_feats) {
            let ac = h.transpose(1, 2)?;
            let fused = Tensor::cat(&[ac, sem.to_dtype(h.dtype())?], D::Minus1)?;
            h = proj.forward(&fused)?.transpose(1, 2)?.contiguous()?;
        }
        self.rvq.encode(&h)
    }
}
