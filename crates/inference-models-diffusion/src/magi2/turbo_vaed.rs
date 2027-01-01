//! MAGI-2 TurboVAED 3D video decoder (`sand-ai/MAGI-2-TurboVAED`).
//!
//! Decodes 48-channel Wan2.2 video latents `[B, 48, T, H, W]` into RGB video
//! `[B, 3, T_out, H * 16, W * 16]` using overlapping temporal sliding windows.

use std::path::Path;

use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::ops;
use inference_tensor::{DType, Device, Result, Tensor};
use serde::{Deserialize, Serialize};

use crate::ltx2::{conv3d_ncdhw, open_safetensors};

/// Wan2.2 48-channel video latent mean.
pub const WAN22_LATENT_MEAN: [f32; 48] = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382, 0.0542, 0.2813,
    0.0891, 0.1570, -0.0098, 0.0375, -0.1825, -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108,
    -0.2158, 0.2502, -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230, -0.0313,
    -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748, 0.0152, 0.1957, 0.1433, -0.2944,
    0.3573, -0.0548, -0.1681, -0.0667,
];

/// Wan2.2 48-channel video latent standard deviation.
pub const WAN22_LATENT_STD: [f32; 48] = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013, 0.8158, 1.0344, 0.5894, 1.0901,
    0.6885, 0.6165, 0.8454, 0.4978, 0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093, 0.5709, 0.6065, 0.6415, 0.4944,
    0.5726, 1.2042, 0.5458, 1.6887, 0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
];

/// Configuration for `TurboVAED` (matches `sand-ai/MAGI-2-TurboVAED/config.json`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TurboVaedConfig {
    #[serde(default = "default_out_channels")]
    pub out_channels: usize,
    #[serde(default = "default_latent_channels")]
    pub latent_channels: usize,
    #[serde(default = "default_block_out_channels")]
    pub decoder_block_out_channels: Vec<usize>,
    #[serde(default = "default_layers_per_block")]
    pub decoder_layers_per_block: Vec<usize>,
    #[serde(default = "default_spatio_temporal_scaling")]
    pub decoder_spatio_temporal_scaling: Vec<bool>,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_patch_size_t")]
    pub patch_size_t: usize,
    #[serde(default = "default_resnet_norm_eps")]
    pub resnet_norm_eps: f64,
    #[serde(default)]
    pub decoder_causal: bool,
    #[serde(default = "default_spatio_only")]
    pub decoder_spatio_only: Vec<bool>,
    #[serde(default = "default_first_chunk_size")]
    pub first_chunk_size: usize,
    #[serde(default = "default_step_size")]
    pub step_size: usize,
    #[serde(default = "default_spatial_compression_ratio")]
    pub spatial_compression_ratio: usize,
    #[serde(default = "default_temporal_compression_ratio")]
    pub temporal_compression_ratio: usize,
    #[serde(default = "default_use_unpatchify")]
    pub use_unpatchify: bool,
}

fn default_out_channels() -> usize {
    3
}
fn default_latent_channels() -> usize {
    48
}
fn default_block_out_channels() -> Vec<usize> {
    vec![128, 256, 512, 512]
}
fn default_layers_per_block() -> Vec<usize> {
    vec![4, 3, 3, 3, 4]
}
fn default_spatio_temporal_scaling() -> Vec<bool> {
    vec![true, true, true, false]
}
fn default_patch_size() -> usize {
    2
}
fn default_patch_size_t() -> usize {
    1
}
fn default_resnet_norm_eps() -> f64 {
    1e-6
}
fn default_spatio_only() -> Vec<bool> {
    vec![false, false, false, false]
}
fn default_first_chunk_size() -> usize {
    7
}
fn default_step_size() -> usize {
    7
}
fn default_spatial_compression_ratio() -> usize {
    16
}
fn default_temporal_compression_ratio() -> usize {
    4
}
fn default_use_unpatchify() -> bool {
    true
}

impl Default for TurboVaedConfig {
    fn default() -> Self {
        Self {
            out_channels: default_out_channels(),
            latent_channels: default_latent_channels(),
            decoder_block_out_channels: default_block_out_channels(),
            decoder_layers_per_block: default_layers_per_block(),
            decoder_spatio_temporal_scaling: default_spatio_temporal_scaling(),
            patch_size: default_patch_size(),
            patch_size_t: default_patch_size_t(),
            resnet_norm_eps: default_resnet_norm_eps(),
            decoder_causal: false,
            decoder_spatio_only: default_spatio_only(),
            first_chunk_size: default_first_chunk_size(),
            step_size: default_step_size(),
            spatial_compression_ratio: default_spatial_compression_ratio(),
            temporal_compression_ratio: default_temporal_compression_ratio(),
            use_unpatchify: default_use_unpatchify(),
        }
    }
}

/// Channel-wise parameter-free RMS normalization over dim 1 (`[B, C, T, H, W]`).
fn channel_rms_norm(x: &Tensor, eps: f64) -> Result<Tensor> {
    let orig_dtype = x.dtype();
    let xf = x.to_dtype(DType::F32)?;
    let variance = xf.sqr()?.mean_keepdim(1)?;
    let inv_rms = (variance + eps)?.sqrt()?.recip()?;
    xf.broadcast_mul(&inv_rms)?.to_dtype(orig_dtype)
}

/// Spatial unpatchify matching `_turbo_unpatchify` in `turbo_vaed.py`.
///
/// `[B, C * p * p, F, H, W]` -> `[B, C, F, H * p, W * p]`.
pub fn turbo_unpatchify(x: &Tensor, patch_size: usize) -> Result<Tensor> {
    if patch_size <= 1 {
        return Ok(x.clone());
    }
    let (b, c_patches, f, h, w) = x.dims5()?;
    let p2 = patch_size * patch_size;
    if !c_patches.is_multiple_of(p2) {
        inference_tensor::bail!(
            "turbo_unpatchify channels {c_patches} not divisible by patch_size^2 {p2}"
        );
    }
    let c = c_patches / p2;
    x.reshape([b, c, patch_size, patch_size, f, h, w].as_slice())?
        .permute([0, 1, 4, 5, 3, 6, 2].as_slice())?
        .contiguous()?
        .reshape((b, c, f, h * patch_size, w * patch_size))
}

/// 2D pixel shuffle with upscale factor `r`: `[B, C * r^2, H, W]` -> `[B, C, H * r, W * r]`.
fn pixel_shuffle_2d(x: &Tensor, r: usize) -> Result<Tensor> {
    let (b, c_in, h, w) = x.dims4()?;
    let c = c_in / (r * r);
    x.reshape((b, c, r, r, h, w))?
        .permute((0, 1, 4, 2, 5, 3))?
        .contiguous()?
        .reshape((b, c, h * r, w * r))
}

/// Symmetric-replicate temporal padded 3D convolution (`TurboVAEDCausalConv3d` with `is_causal=False`).
struct TurboConv3d {
    weight: Tensor,
    bias: Option<Tensor>,
    kt: usize,
    kh: usize,
    kw: usize,
}

impl TurboConv3d {
    fn load(
        in_c: usize,
        out_c: usize,
        kernel: (usize, usize, usize),
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let (kt, kh, kw) = kernel;
        let conv_vb = vb.pp("conv");
        let weight = conv_vb.get((out_c, in_c, kt, kh, kw), "weight")?;
        let bias = conv_vb.get(out_c, "bias").ok();
        Ok(Self {
            weight,
            bias,
            kt,
            kh,
            kw,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let padded = if self.kt > 1 {
            let pad = (self.kt - 1) / 2;
            let t = x.dim(2)?;
            let first = x.narrow(2, 0, 1)?;
            let last = x.narrow(2, t - 1, 1)?;
            let mut parts: Vec<Tensor> = Vec::with_capacity(2 * pad + 1);
            for _ in 0..pad {
                parts.push(first.clone());
            }
            parts.push(x.clone());
            for _ in 0..pad {
                parts.push(last.clone());
            }
            let refs: Vec<&Tensor> = parts.iter().collect();
            Tensor::cat(&refs, 2)?
        } else {
            x.clone()
        };
        conv3d_ncdhw(
            &padded,
            &self.weight,
            self.bias.as_ref(),
            (1, 1, 1),
            (0, self.kh / 2, self.kw / 2),
        )
    }
}

/// `TurboVAEDResNetBlock3d`.
struct TurboResNetBlock3d {
    conv1: TurboConv3d,
    conv2: TurboConv3d,
    conv_shortcut: Option<TurboConv3d>,
    norm3_eps: f64,
    is_upsampler_modified: bool,
}

impl TurboResNetBlock3d {
    fn load(
        in_c: usize,
        out_c: usize,
        norm_eps: f64,
        is_upsampler_modified: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let conv1 = TurboConv3d::load(in_c, out_c, (3, 3, 3), vb.pp("conv1"))?;
        let conv2 = TurboConv3d::load(out_c, out_c, (3, 3, 3), vb.pp("conv2"))?;
        let conv_shortcut = if in_c != out_c {
            Some(TurboConv3d::load(
                in_c,
                out_c,
                (1, 1, 1),
                vb.pp("conv_shortcut"),
            )?)
        } else {
            None
        };
        Ok(Self {
            conv1,
            conv2,
            conv_shortcut,
            norm3_eps: norm_eps,
            is_upsampler_modified,
        })
    }

    fn forward(&self, inputs: &Tensor) -> Result<Tensor> {
        let mut h = channel_rms_norm(inputs, 1e-8)?;
        h = if self.is_upsampler_modified {
            h.relu()?
        } else {
            ops::silu(&h)?
        };
        h = self.conv1.forward(&h)?;
        h = channel_rms_norm(&h, 1e-8)?;
        h = ops::silu(&h)?;
        h = self.conv2.forward(&h)?;

        let residual = if let Some(shortcut) = &self.conv_shortcut {
            let r = channel_rms_norm(inputs, self.norm3_eps)?;
            shortcut.forward(&r)?
        } else {
            inputs.clone()
        };
        h + residual
    }
}

/// `WanResample` (2D or 3D spatial/temporal upsampler).
struct WanResample {
    upsample_3d: bool,
    time_conv: Option<TurboConv3d>,
    conv2d_weight: Tensor,
    conv2d_bias: Option<Tensor>,
}

impl WanResample {
    fn load(dim: usize, upsample_3d: bool, vb: ShardedVarBuilder) -> Result<Self> {
        let time_conv = if upsample_3d {
            Some(TurboConv3d::load(
                dim,
                dim * 2,
                (3, 1, 1),
                vb.pp("time_conv"),
            )?)
        } else {
            None
        };
        let conv_vb = vb.pp("resample").pp("1");
        let conv2d_weight = conv_vb.get((dim, dim, 3, 3), "weight")?;
        let conv2d_bias = conv_vb.get(dim, "bias").ok();
        Ok(Self {
            upsample_3d,
            time_conv,
            conv2d_weight,
            conv2d_bias,
        })
    }

    fn forward(&self, x: &Tensor, is_first_chunk: bool) -> Result<Tensor> {
        let mut h = x.clone();
        let (b, c, t_in, h_in, w_in) = h.dims5()?;
        let t_cur = if self.upsample_3d {
            let tc = self
                .time_conv
                .as_ref()
                .expect("time_conv present for upsample3d");
            h = tc.forward(&h)?;
            // rearrange: b (n_split c) t h w -> b c (t n_split) h w with n_split=2
            h = h
                .reshape((b, 2, c, t_in, h_in, w_in))?
                .permute((0, 2, 3, 1, 4, 5))?
                .contiguous()?
                .reshape((b, c, t_in * 2, h_in, w_in))?;
            if is_first_chunk {
                h = h.narrow(2, 1, t_in * 2 - 1)?;
                t_in * 2 - 1
            } else {
                t_in * 2
            }
        } else {
            t_in
        };

        // Spatial 2x nearest-neighbor upsample + 3x3 Conv2d per frame.
        let orig_dtype = h.dtype();
        let h_2d = h
            .permute((0, 2, 1, 3, 4))?
            .contiguous()?
            .reshape((b * t_cur, c, h_in, w_in))?;
        let up = h_2d
            .to_dtype(DType::F32)?
            .upsample_nearest2d(h_in * 2, w_in * 2)?
            .to_dtype(self.conv2d_weight.dtype())?;
        let mut out = up.conv2d(&self.conv2d_weight, 1, 1, 1, 1)?;
        if let Some(bias) = &self.conv2d_bias {
            let b_t = bias.to_dtype(out.dtype())?.reshape((1, c, 1, 1))?;
            out = out.broadcast_add(&b_t)?;
        }
        out.to_dtype(orig_dtype)?
            .reshape((b, t_cur, c, h_in * 2, w_in * 2))?
            .permute((0, 2, 1, 3, 4))?
            .contiguous()
    }
}

/// `TurboVAEDUpBlock3d`.
struct TurboUpBlock3d {
    conv_in: Option<TurboResNetBlock3d>,
    upsampler: Option<WanResample>,
    resnets: Vec<TurboResNetBlock3d>,
}

impl TurboUpBlock3d {
    #[allow(clippy::too_many_arguments)]
    fn load(
        in_c: usize,
        out_c: usize,
        num_layers: usize,
        norm_eps: f64,
        spatio_temporal_scale: bool,
        spatio_only: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let conv_in = if in_c != out_c {
            Some(TurboResNetBlock3d::load(
                in_c,
                out_c,
                norm_eps,
                false,
                vb.pp("conv_in"),
            )?)
        } else {
            None
        };
        let upsampler = if spatio_temporal_scale {
            Some(WanResample::load(
                out_c,
                !spatio_only,
                vb.pp("upsamplers").pp("0"),
            )?)
        } else {
            None
        };
        let mut resnets = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            resnets.push(TurboResNetBlock3d::load(
                out_c,
                out_c,
                norm_eps,
                spatio_temporal_scale,
                vb.pp("resnets").pp(i.to_string()),
            )?);
        }
        Ok(Self {
            conv_in,
            upsampler,
            resnets,
        })
    }

    fn forward(&self, x: &Tensor, is_first_chunk: bool) -> Result<Tensor> {
        let mut h = if let Some(ci) = &self.conv_in {
            ci.forward(x)?
        } else {
            x.clone()
        };
        if let Some(up) = &self.upsampler {
            h = up.forward(&h, is_first_chunk)?;
        }
        for r in &self.resnets {
            h = r.forward(&h)?;
        }
        Ok(h)
    }
}

/// Optional 2D split upsampler used when `use_unpatchify == false`.
struct SplitUpsampler2d {
    weight: Tensor,
    bias: Option<Tensor>,
}

impl SplitUpsampler2d {
    fn load(channels: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let conv_vb = vb.pp("conv");
        let weight = conv_vb.get((channels, channels, 3, 3), "weight")?;
        let bias = conv_vb.get(channels, "bias").ok();
        Ok(Self { weight, bias })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, t, h, w) = x.dims5()?;
        let x2d = x
            .permute((0, 2, 1, 3, 4))?
            .contiguous()?
            .reshape((b * t, c, h, w))?
            .to_dtype(self.weight.dtype())?;
        let mut y = x2d.conv2d(&self.weight, 1, 1, 1, 1)?;
        if let Some(bias) = &self.bias {
            let b_t = bias.to_dtype(y.dtype())?.reshape((1, c, 1, 1))?;
            y = y.broadcast_add(&b_t)?;
        }
        let y = pixel_shuffle_2d(&y, 2)?;
        let (_, c_out, h_out, w_out) = y.dims4()?;
        y.reshape((b, t, c_out, h_out, w_out))?
            .permute((0, 2, 1, 3, 4))?
            .contiguous()
    }
}

/// `TurboVAEDDecoder3d`.
struct TurboDecoder3d {
    conv_in: TurboConv3d,
    mid_resnets: Vec<TurboResNetBlock3d>,
    up_blocks: Vec<TurboUpBlock3d>,
    upsampler2d_1: Option<SplitUpsampler2d>,
    conv_out: TurboConv3d,
    patch_size: usize,
    use_unpatchify: bool,
}

impl TurboDecoder3d {
    fn load(cfg: &TurboVaedConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let block_out_channels: Vec<usize> = cfg
            .decoder_block_out_channels
            .iter()
            .copied()
            .rev()
            .collect();
        let spatio_temporal_scaling: Vec<bool> = cfg
            .decoder_spatio_temporal_scaling
            .iter()
            .copied()
            .rev()
            .collect();
        let layers_per_block: Vec<usize> =
            cfg.decoder_layers_per_block.iter().copied().rev().collect();
        let spatio_only: Vec<bool> = cfg.decoder_spatio_only.iter().copied().rev().collect();

        let mut cur_ch = block_out_channels[0];
        let conv_in = TurboConv3d::load(cfg.latent_channels, cur_ch, (3, 3, 3), vb.pp("conv_in"))?;

        let mut mid_resnets = Vec::with_capacity(layers_per_block[0]);
        for i in 0..layers_per_block[0] {
            mid_resnets.push(TurboResNetBlock3d::load(
                cur_ch,
                cur_ch,
                cfg.resnet_norm_eps,
                false,
                vb.pp("mid_block").pp("resnets").pp(i.to_string()),
            )?);
        }

        let mut up_blocks = Vec::with_capacity(block_out_channels.len());
        for i in 0..block_out_channels.len() {
            let in_c = cur_ch;
            cur_ch = block_out_channels[i];
            up_blocks.push(TurboUpBlock3d::load(
                in_c,
                cur_ch,
                layers_per_block[i + 1],
                cfg.resnet_norm_eps,
                spatio_temporal_scaling[i],
                spatio_only[i],
                vb.pp("up_blocks").pp(i.to_string()),
            )?);
        }

        let upsampler2d_1 = if !cfg.use_unpatchify {
            let up = SplitUpsampler2d::load(cur_ch, vb.pp("upsampler2d_1"))?;
            cur_ch /= 4;
            Some(up)
        } else {
            None
        };

        let conv_out_c = if cfg.use_unpatchify && cfg.patch_size >= 2 {
            cfg.out_channels * cfg.patch_size * cfg.patch_size
        } else {
            cfg.out_channels
        };
        let conv_out = TurboConv3d::load(cur_ch, conv_out_c, (3, 3, 3), vb.pp("conv_out"))?;

        Ok(Self {
            conv_in,
            mid_resnets,
            up_blocks,
            upsampler2d_1,
            conv_out,
            patch_size: cfg.patch_size,
            use_unpatchify: cfg.use_unpatchify,
        })
    }

    fn forward(&self, x: &Tensor, is_first_chunk: bool) -> Result<Tensor> {
        let mut h = self.conv_in.forward(x)?;
        for r in &self.mid_resnets {
            h = r.forward(&h)?;
        }
        for up in &self.up_blocks {
            h = up.forward(&h, is_first_chunk)?;
        }
        if let Some(up2d) = &self.upsampler2d_1 {
            h = channel_rms_norm(&h, 1e-8)?;
            h = ops::silu(&h)?;
            h = up2d.forward(&h)?;
        }
        h = channel_rms_norm(&h, 1e-8)?;
        h = ops::silu(&h)?;
        h = self.conv_out.forward(&h)?;
        if self.use_unpatchify {
            h = turbo_unpatchify(&h, self.patch_size)?;
        }
        Ok(h)
    }
}

/// Complete TurboVAED video decoder with sliding-window temporal chunking.
pub struct TurboVaed {
    pub config: TurboVaedConfig,
    decoder: TurboDecoder3d,
    mean: Tensor,
    std: Tensor,
}

impl TurboVaed {
    /// Loads TurboVAED from a directory containing `config.json` and `model.safetensors`.
    pub fn load_dir(dir: &Path, dtype: DType, device: &Device) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let cfg: TurboVaedConfig = if cfg_path.is_file() {
            let raw = std::fs::read_to_string(&cfg_path).map_err(inference_tensor::Error::wrap)?;
            serde_json::from_str(&raw).map_err(inference_tensor::Error::wrap)?
        } else {
            TurboVaedConfig::default()
        };
        let weights_path = dir.join("model.safetensors");
        let vb = open_safetensors(&weights_path, dtype, device)?;
        Self::load(&cfg, vb, device)
    }

    /// Loads TurboVAED from a `ShardedVarBuilder`.
    pub fn load(cfg: &TurboVaedConfig, vb: ShardedVarBuilder, device: &Device) -> Result<Self> {
        let decoder = TurboDecoder3d::load(cfg, vb.pp("decoder"))?;
        let (mean_vec, std_vec) = if cfg.latent_channels == 48 {
            (WAN22_LATENT_MEAN.to_vec(), WAN22_LATENT_STD.to_vec())
        } else {
            (
                vec![0.0f32; cfg.latent_channels],
                vec![1.0f32; cfg.latent_channels],
            )
        };
        let mean = Tensor::from_vec(mean_vec, (1, cfg.latent_channels, 1, 1, 1), device)?;
        let std = Tensor::from_vec(std_vec, (1, cfg.latent_channels, 1, 1, 1), device)?;
        Ok(Self {
            config: cfg.clone(),
            decoder,
            mean,
            std,
        })
    }

    /// Decodes video latents `[B, C, T, H, W]` into RGB video `[B, 3, T_out, H_out, W_out]`
    /// in approximately `[-1, 1]`.
    pub fn decode(&self, z: &Tensor) -> Result<Tensor> {
        let orig_dtype = z.dtype();
        let z_f32 = z
            .to_dtype(DType::F32)?
            .broadcast_mul(&self.std)?
            .broadcast_add(&self.mean)?
            .to_dtype(orig_dtype)?;

        let first_chunk_size = self.config.first_chunk_size;
        let step = self.config.step_size;
        let overlap_px = self.config.temporal_compression_ratio;
        let mut num_frames = z_f32.dim(2)?;

        let num_padding = if num_frames < first_chunk_size {
            first_chunk_size - num_frames
        } else if !(num_frames - first_chunk_size).is_multiple_of(step) {
            step - (num_frames - first_chunk_size) % step
        } else {
            0
        };

        let z_padded = if num_padding > 0 {
            let last = z_f32.narrow(2, num_frames - 1, 1)?;
            let mut parts = vec![z_f32];
            for _ in 0..num_padding {
                parts.push(last.clone());
            }
            let refs: Vec<&Tensor> = parts.iter().collect();
            num_frames += num_padding;
            Tensor::cat(&refs, 2)?
        } else {
            z_f32
        };

        let mut out_chunks: Vec<Tensor> = Vec::new();
        if num_frames == first_chunk_size {
            out_chunks.push(self.decoder.forward(&z_padded, true)?);
        } else {
            let first = self
                .decoder
                .forward(&z_padded.narrow(2, 0, first_chunk_size + 1)?, true)?;
            let first_t = first.dim(2)?;
            out_chunks.push(first.narrow(2, 0, first_t - overlap_px)?);

            let mut i = first_chunk_size;
            while i < num_frames {
                let is_last = i + step == num_frames;
                let left = i - 1;
                let right = if is_last { i + step } else { i + step + 1 };
                let chunk = self
                    .decoder
                    .forward(&z_padded.narrow(2, left, right - left)?, false)?;
                let ct = chunk.dim(2)?;
                let trimmed = if is_last {
                    chunk.narrow(2, overlap_px, ct - overlap_px)?
                } else {
                    chunk.narrow(2, overlap_px, ct - 2 * overlap_px)?
                };
                out_chunks.push(trimmed);
                i += step;
            }
        }

        let refs: Vec<&Tensor> = out_chunks.iter().collect();
        let mut out = Tensor::cat(&refs, 2)?;
        if num_padding > 0 {
            let total_t = out.dim(2)?;
            let keep = total_t - num_padding * self.config.temporal_compression_ratio;
            out = out.narrow(2, 0, keep)?;
        }
        Ok(out)
    }
}
