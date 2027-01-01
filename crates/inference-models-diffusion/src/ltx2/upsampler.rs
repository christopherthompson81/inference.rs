//! LTX-2.5 x2 spatial/temporal latent upsampler (`ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors`).

use std::path::Path;

use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::ops;
use inference_tensor::{DType, Device, Result, Tensor};
use serde_json::Value;

use crate::ltx2::video_vae::PerChannelStats;
use crate::ltx2::{conv3d_ncdhw, group_norm_nd, read_safetensors_config};

const NORM_GROUPS: usize = 32;
const NORM_EPS: f64 = 1e-5;

#[derive(Clone, Debug)]
pub struct LatentUpsamplerConfig {
    pub in_channels: usize,
    pub mid_channels: usize,
    pub num_blocks_per_stage: usize,
    pub dims: usize,
    pub spatial_upsample: bool,
    pub temporal_upsample: bool,
}

impl Default for LatentUpsamplerConfig {
    fn default() -> Self {
        Self {
            in_channels: 128,
            mid_channels: 512,
            num_blocks_per_stage: 4,
            dims: 3,
            spatial_upsample: true,
            temporal_upsample: false,
        }
    }
}

impl LatentUpsamplerConfig {
    pub fn from_metadata_json(root: &Value) -> Self {
        let mut cfg = Self::default();
        let u = root.get("upsampler").unwrap_or(root);
        let get_u = |k: &str, d: usize| u.get(k).and_then(|v| v.as_u64()).map_or(d, |x| x as usize);
        let get_b = |k: &str, d: bool| u.get(k).and_then(|v| v.as_bool()).unwrap_or(d);
        cfg.in_channels = get_u("in_channels", cfg.in_channels);
        cfg.mid_channels = get_u("mid_channels", cfg.mid_channels);
        cfg.num_blocks_per_stage = get_u("num_blocks_per_stage", cfg.num_blocks_per_stage);
        cfg.dims = get_u("dims", cfg.dims);
        cfg.spatial_upsample = get_b("spatial_upsample", cfg.spatial_upsample);
        cfg.temporal_upsample = get_b("temporal_upsample", cfg.temporal_upsample);
        cfg
    }
}

struct ConvNd {
    weight: Tensor,
    bias: Option<Tensor>,
    dims: usize,
}

impl ConvNd {
    fn load(in_c: usize, out_c: usize, dims: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let weight = if dims == 2 {
            vb.get((out_c, in_c, 3, 3), "weight")?
        } else {
            vb.get((out_c, in_c, 3, 3, 3), "weight")?
        };
        let bias = if vb.contains_tensor("bias") {
            Some(vb.get(out_c, "bias")?)
        } else {
            None
        };
        Ok(Self { weight, bias, dims })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if self.dims == 2 {
            let x = if x.dtype() == self.weight.dtype() {
                x.clone()
            } else {
                x.to_dtype(self.weight.dtype())?
            };
            let y = x.conv2d(&self.weight, 1, 1, 1, 1)?;
            match &self.bias {
                Some(b) => {
                    let c = b.dim(0)?;
                    y.broadcast_add(&b.to_dtype(y.dtype())?.reshape((1, c, 1, 1))?)
                }
                None => Ok(y),
            }
        } else {
            conv3d_ncdhw(x, &self.weight, self.bias.as_ref(), (1, 1, 1), (1, 1, 1))
        }
    }
}

struct ResBlock {
    conv1: ConvNd,
    norm1_w: Tensor,
    norm1_b: Tensor,
    conv2: ConvNd,
    norm2_w: Tensor,
    norm2_b: Tensor,
}

impl ResBlock {
    fn load(channels: usize, dims: usize, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            conv1: ConvNd::load(channels, channels, dims, vb.pp("conv1"))?,
            norm1_w: vb.pp("norm1").get(channels, "weight")?,
            norm1_b: vb.pp("norm1").get(channels, "bias")?,
            conv2: ConvNd::load(channels, channels, dims, vb.pp("conv2"))?,
            norm2_w: vb.pp("norm2").get(channels, "weight")?,
            norm2_b: vb.pp("norm2").get(channels, "bias")?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = self.conv1.forward(x)?;
        h = group_norm_nd(&h, NORM_GROUPS, &self.norm1_w, &self.norm1_b, NORM_EPS)?;
        h = ops::silu(&h)?;
        h = self.conv2.forward(&h)?;
        h = group_norm_nd(&h, NORM_GROUPS, &self.norm2_w, &self.norm2_b, NORM_EPS)?;
        ops::silu(&(x + h)?)
    }
}

/// 2x spatial (and/or temporal) latent upsampler used between Stage 1 and Stage 2 of LTX-2.5.
pub struct LatentUpsampler {
    pub config: LatentUpsamplerConfig,
    initial_conv: ConvNd,
    initial_norm_w: Tensor,
    initial_norm_b: Tensor,
    res_blocks: Vec<ResBlock>,
    upsampler_conv: ConvNd,
    post_res_blocks: Vec<ResBlock>,
    final_conv: ConvNd,
}

impl LatentUpsampler {
    pub fn load_safetensors(path: &Path, dtype: DType, device: &Device) -> Result<Self> {
        let meta = read_safetensors_config(path)?;
        let cfg = LatentUpsamplerConfig::from_metadata_json(&meta);
        let vb = crate::ltx2::open_safetensors(path, dtype, device)?;
        Self::load(&cfg, vb)
    }

    pub fn load(cfg: &LatentUpsamplerConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let initial_conv = ConvNd::load(
            cfg.in_channels,
            cfg.mid_channels,
            cfg.dims,
            vb.pp("initial_conv"),
        )?;
        let initial_norm_w = vb.pp("initial_norm").get(cfg.mid_channels, "weight")?;
        let initial_norm_b = vb.pp("initial_norm").get(cfg.mid_channels, "bias")?;

        let mut res_blocks = Vec::with_capacity(cfg.num_blocks_per_stage);
        for i in 0..cfg.num_blocks_per_stage {
            res_blocks.push(ResBlock::load(
                cfg.mid_channels,
                cfg.dims,
                vb.pp("res_blocks").pp(i),
            )?);
        }

        let upsampler_conv = if cfg.spatial_upsample && cfg.temporal_upsample {
            ConvNd::load(
                cfg.mid_channels,
                8 * cfg.mid_channels,
                3,
                vb.pp("upsampler").pp("0"),
            )?
        } else if cfg.spatial_upsample {
            ConvNd::load(
                cfg.mid_channels,
                4 * cfg.mid_channels,
                2,
                vb.pp("upsampler").pp("0"),
            )?
        } else {
            ConvNd::load(
                cfg.mid_channels,
                2 * cfg.mid_channels,
                3,
                vb.pp("upsampler").pp("0"),
            )?
        };

        let mut post_res_blocks = Vec::with_capacity(cfg.num_blocks_per_stage);
        for i in 0..cfg.num_blocks_per_stage {
            post_res_blocks.push(ResBlock::load(
                cfg.mid_channels,
                cfg.dims,
                vb.pp("post_upsample_res_blocks").pp(i),
            )?);
        }
        let final_conv = ConvNd::load(
            cfg.mid_channels,
            cfg.in_channels,
            cfg.dims,
            vb.pp("final_conv"),
        )?;

        Ok(Self {
            config: cfg.clone(),
            initial_conv,
            initial_norm_w,
            initial_norm_b,
            res_blocks,
            upsampler_conv,
            post_res_blocks,
            final_conv,
        })
    }

    /// Upsamples an un-normalized video latent `(B, C, F, H, W)`.
    pub fn forward(&self, latent: &Tensor) -> Result<Tensor> {
        let (b, _, f, h, w) = latent.dims5()?;
        if self.config.dims == 2 {
            let mut x = latent.permute((0, 2, 1, 3, 4))?.contiguous()?.reshape((
                b * f,
                self.config.in_channels,
                h,
                w,
            ))?;
            x = self.initial_conv.forward(&x)?;
            x = group_norm_nd(
                &x,
                NORM_GROUPS,
                &self.initial_norm_w,
                &self.initial_norm_b,
                NORM_EPS,
            )?;
            x = ops::silu(&x)?;
            for blk in &self.res_blocks {
                x = blk.forward(&x)?;
            }
            x = self.pixel_shuffle_2d(&self.upsampler_conv.forward(&x)?)?;
            for blk in &self.post_res_blocks {
                x = blk.forward(&x)?;
            }
            x = self.final_conv.forward(&x)?;
            let (_, c_out, h2, w2) = x.dims4()?;
            return x
                .reshape((b, f, c_out, h2, w2))?
                .permute((0, 2, 1, 3, 4))?
                .contiguous();
        }

        let mut x = self.initial_conv.forward(latent)?;
        x = group_norm_nd(
            &x,
            NORM_GROUPS,
            &self.initial_norm_w,
            &self.initial_norm_b,
            NORM_EPS,
        )?;
        x = ops::silu(&x)?;
        for blk in &self.res_blocks {
            x = blk.forward(&x)?;
        }

        if self.config.temporal_upsample && self.config.spatial_upsample {
            let y = self.upsampler_conv.forward(&x)?;
            let (_, c8, t, hh, ww) = y.dims5()?;
            let c = c8 / 8;
            let y = y
                .reshape(&[b, c, 2, 2, 2, t, hh, ww][..])?
                .permute(&[0, 1, 5, 2, 6, 3, 7, 4][..])?
                .contiguous()?
                .reshape((b, c, t * 2, hh * 2, ww * 2))?;
            x = y.narrow(2, 1, t * 2 - 1)?;
        } else if self.config.temporal_upsample {
            let y = self.upsampler_conv.forward(&x)?;
            let (_, c2, t, hh, ww) = y.dims5()?;
            let c = c2 / 2;
            let y = y
                .reshape((b, c, 2, t, hh, ww))?
                .permute((0, 1, 3, 2, 4, 5))?
                .contiguous()?
                .reshape((b, c, t * 2, hh, ww))?;
            x = y.narrow(2, 1, t * 2 - 1)?;
        } else {
            let (_, cm, t, hh, ww) = x.dims5()?;
            let x2 = x
                .permute((0, 2, 1, 3, 4))?
                .contiguous()?
                .reshape((b * t, cm, hh, ww))?;
            let y2 = self.pixel_shuffle_2d(&self.upsampler_conv.forward(&x2)?)?;
            x = y2
                .reshape((b, t, cm, hh * 2, ww * 2))?
                .permute((0, 2, 1, 3, 4))?
                .contiguous()?;
        }

        for blk in &self.post_res_blocks {
            x = blk.forward(&x)?;
        }
        self.final_conv.forward(&x)
    }

    fn pixel_shuffle_2d(&self, x: &Tensor) -> Result<Tensor> {
        let (bf, c4, h, w) = x.dims4()?;
        let c = c4 / 4;
        x.reshape((bf, c, 2, 2, h, w))?
            .permute((0, 1, 4, 2, 5, 3))?
            .contiguous()?
            .reshape((bf, c, h * 2, w * 2))
    }

    /// Un-normalizes latent with Video VAE stats, upsamples, and re-normalizes.
    pub fn upsample_normalized(&self, latent: &Tensor, stats: &PerChannelStats) -> Result<Tensor> {
        let unnorm = stats.un_normalize(latent)?;
        let up = self.forward(&unnorm)?;
        stats.normalize(&up)
    }
}
