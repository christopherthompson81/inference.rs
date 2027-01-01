//! LTX-2.5 3D causal convolutional Video VAE (decoder + encoder for I2V conditioning).

use std::path::Path;

use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::ops;
use inference_tensor::{DType, Device, Result, Tensor};
use serde_json::Value;

use crate::ltx2::transformer::PixArtTimestepEmbedder;
use crate::ltx2::{conv3d_ncdhw, group_norm_nd, read_safetensors_config};

const DEFAULT_DECODE_TIMESTEP: f32 = 0.05;
const NORM_EPS: f64 = 1e-6;
const NORM_GROUPS: usize = 32;

/// Per-channel latent mean and std statistics used to normalize/denormalize video latents.
#[derive(Clone, Debug)]
pub struct PerChannelStats {
    mean: Tensor,
    std: Tensor,
}

impl PerChannelStats {
    pub fn load(channels: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let mean = vb.get(channels, "mean-of-means")?;
        let std = vb.get(channels, "std-of-means")?;
        Ok(Self { mean, std })
    }

    pub fn un_normalize(&self, x: &Tensor) -> Result<Tensor> {
        let c = self.mean.dim(0)?;
        let mean = self.mean.to_dtype(x.dtype())?.reshape((1, c, 1, 1, 1))?;
        let std = self.std.to_dtype(x.dtype())?.reshape((1, c, 1, 1, 1))?;
        x.broadcast_mul(&std)?.broadcast_add(&mean)
    }

    pub fn normalize(&self, x: &Tensor) -> Result<Tensor> {
        let c = self.mean.dim(0)?;
        let mean = self.mean.to_dtype(x.dtype())?.reshape((1, c, 1, 1, 1))?;
        let std = self.std.to_dtype(x.dtype())?.reshape((1, c, 1, 1, 1))?;
        x.broadcast_sub(&mean)?.broadcast_div(&std)
    }
}

/// Channel-wise RMS normalization (LTX `PixelNorm`).
pub fn pixel_norm(x: &Tensor, eps: f64) -> Result<Tensor> {
    let orig = x.dtype();
    let xf = x.to_dtype(DType::F32)?;
    let mean_sq = xf.sqr()?.mean_keepdim(1)?;
    xf.broadcast_mul(&(mean_sq + eps)?.sqrt()?.recip()?)?
        .to_dtype(orig)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpatialPadMode {
    Zeros,
    Reflect,
}

/// Reflect-pads `(B, C, T, H, W)` along height and width by `pad` on each side.
fn spatial_pad_5d(x: &Tensor, pad: usize, mode: SpatialPadMode) -> Result<Tensor> {
    if pad == 0 {
        return Ok(x.clone());
    }
    match mode {
        SpatialPadMode::Zeros => x.pad_with_zeros(3, pad, pad)?.pad_with_zeros(4, pad, pad),
        SpatialPadMode::Reflect => {
            let (_b, _c, _t, h, w) = x.dims5()?;
            let mut y = x.clone();
            if h > pad {
                let mut top = Vec::with_capacity(pad);
                let mut bot = Vec::with_capacity(pad);
                for i in (1..=pad).rev() {
                    top.push(y.narrow(3, i, 1)?);
                }
                for i in 1..=pad {
                    bot.push(y.narrow(3, h - 1 - i, 1)?);
                }
                let mut parts: Vec<&Tensor> = top.iter().collect();
                parts.push(&y);
                parts.extend(bot.iter());
                y = Tensor::cat(&parts, 3)?;
            } else {
                y = y.pad_with_zeros(3, pad, pad)?;
            }
            if w > pad {
                let mut left = Vec::with_capacity(pad);
                let mut right = Vec::with_capacity(pad);
                for i in (1..=pad).rev() {
                    left.push(y.narrow(4, i, 1)?);
                }
                for i in 1..=pad {
                    right.push(y.narrow(4, w - 1 - i, 1)?);
                }
                let mut parts: Vec<&Tensor> = left.iter().collect();
                parts.push(&y);
                parts.extend(right.iter());
                y = Tensor::cat(&parts, 4)?;
            } else {
                y = y.pad_with_zeros(4, pad, pad)?;
            }
            Ok(y)
        }
    }
}

/// 3D causal/symmetric convolution matching `ltx_core.model.video_vae.convolution.CausalConv3d`.
struct CausalConv3d {
    weight: Tensor,
    bias: Option<Tensor>,
    kt: usize,
    kh: usize,
    spatial_pad_mode: SpatialPadMode,
}

impl CausalConv3d {
    fn load(
        in_c: usize,
        out_c: usize,
        k: usize,
        spatial_pad_mode: SpatialPadMode,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let conv_vb = if vb.contains_tensor("conv.weight") {
            vb.pp("conv")
        } else {
            vb
        };
        let weight = conv_vb.get((out_c, in_c, k, k, k), "weight")?;
        let bias = if conv_vb.contains_tensor("bias") {
            Some(conv_vb.get(out_c, "bias")?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            kt: k,
            kh: k,
            spatial_pad_mode,
        })
    }

    fn forward(&self, x: &Tensor, causal: bool) -> Result<Tensor> {
        let sp = self.kh / 2;
        let x = spatial_pad_5d(x, sp, self.spatial_pad_mode)?;
        let x = if self.kt > 1 {
            let t = x.dim(2)?;
            if causal {
                let first = x.narrow(2, 0, 1)?;
                let mut parts = Vec::with_capacity(self.kt);
                for _ in 0..(self.kt - 1) {
                    parts.push(&first);
                }
                parts.push(&x);
                Tensor::cat(&parts, 2)?
            } else {
                let pad = (self.kt - 1) / 2;
                let first = x.narrow(2, 0, 1)?;
                let last = x.narrow(2, t - 1, 1)?;
                let mut parts = Vec::with_capacity(2 * pad + 1);
                for _ in 0..pad {
                    parts.push(&first);
                }
                parts.push(&x);
                for _ in 0..pad {
                    parts.push(&last);
                }
                Tensor::cat(&parts, 2)?
            }
        } else {
            x
        };
        conv3d_ncdhw(&x, &self.weight, self.bias.as_ref(), (1, 1, 1), (0, 0, 0))
    }
}

enum Norm3d {
    Pixel,
    Group {
        weight: Tensor,
        bias: Tensor,
        groups: usize,
    },
}

impl Norm3d {
    fn load(channels: usize, pixel: bool, groups: usize, vb: ShardedVarBuilder) -> Result<Self> {
        if pixel {
            Ok(Self::Pixel)
        } else {
            Ok(Self::Group {
                weight: vb.get(channels, "weight")?,
                bias: vb.get(channels, "bias")?,
                groups,
            })
        }
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Pixel => pixel_norm(x, NORM_EPS),
            Self::Group {
                weight,
                bias,
                groups,
            } => group_norm_nd(x, *groups, weight, bias, NORM_EPS),
        }
    }
}

struct ResnetBlock3d {
    norm1: Norm3d,
    conv1: CausalConv3d,
    norm2: Norm3d,
    conv2: CausalConv3d,
    shortcut: Option<(Tensor, Tensor, CausalConv3d)>, // (norm3_w, norm3_b, 1x1x1 conv)
    scale_shift_table: Option<Tensor>,
}

impl ResnetBlock3d {
    #[allow(clippy::too_many_arguments)]
    fn load(
        in_c: usize,
        out_c: usize,
        pixel_norm_flag: bool,
        timestep_cond: bool,
        pad_mode: SpatialPadMode,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let norm1 = Norm3d::load(in_c, pixel_norm_flag, NORM_GROUPS, vb.pp("norm1"))?;
        let conv1 = CausalConv3d::load(in_c, out_c, 3, pad_mode, vb.pp("conv1"))?;
        let norm2 = Norm3d::load(out_c, pixel_norm_flag, NORM_GROUPS, vb.pp("norm2"))?;
        let conv2 = CausalConv3d::load(out_c, out_c, 3, pad_mode, vb.pp("conv2"))?;
        let shortcut = if in_c != out_c {
            let nw = vb.pp("norm3").get(in_c, "weight")?;
            let nb = vb.pp("norm3").get(in_c, "bias")?;
            let sc = CausalConv3d::load(
                in_c,
                out_c,
                1,
                SpatialPadMode::Zeros,
                vb.pp("conv_shortcut"),
            )?;
            Some((nw, nb, sc))
        } else {
            None
        };
        let scale_shift_table = if timestep_cond {
            Some(vb.get((4, in_c), "scale_shift_table")?)
        } else {
            None
        };
        Ok(Self {
            norm1,
            conv1,
            norm2,
            conv2,
            shortcut,
            scale_shift_table,
        })
    }

    fn forward(&self, x: &Tensor, causal: bool, temb: Option<&Tensor>) -> Result<Tensor> {
        let b = x.dim(0)?;
        let mut h = self.norm1.forward(x)?;
        let mut shift2_scale2 = None;
        if let (Some(sst), Some(t)) = (&self.scale_shift_table, temb) {
            let c = sst.dim(1)?;
            let ada = sst
                .reshape((1, 4, c, 1, 1, 1))?
                .to_dtype(h.dtype())?
                .broadcast_add(&t.reshape((b, 4, c, 1, 1, 1))?)?;
            let shift1 = ada.narrow(1, 0, 1)?.squeeze(1)?;
            let scale1 = ada.narrow(1, 1, 1)?.squeeze(1)?;
            let shift2 = ada.narrow(1, 2, 1)?.squeeze(1)?;
            let scale2 = ada.narrow(1, 3, 1)?.squeeze(1)?;
            h = h.broadcast_mul(&(scale1 + 1.0)?)?.broadcast_add(&shift1)?;
            shift2_scale2 = Some((shift2, scale2));
        }
        h = ops::silu(&h)?;
        h = self.conv1.forward(&h, causal)?;
        h = self.norm2.forward(&h)?;
        if let Some((shift2, scale2)) = shift2_scale2 {
            h = h.broadcast_mul(&(scale2 + 1.0)?)?.broadcast_add(&shift2)?;
        }
        h = ops::silu(&h)?;
        h = self.conv2.forward(&h, causal)?;

        let residual = match &self.shortcut {
            Some((nw, nb, sc)) => {
                let r = group_norm_nd(x, 1, nw, nb, NORM_EPS)?;
                sc.forward(&r, causal)?
            }
            None => x.clone(),
        };
        residual + h
    }
}

struct MidBlock3d {
    time_embedder: Option<PixArtTimestepEmbedder>,
    resnets: Vec<ResnetBlock3d>,
}

impl MidBlock3d {
    fn load(
        channels: usize,
        num_layers: usize,
        pixel_norm_flag: bool,
        timestep_cond: bool,
        pad_mode: SpatialPadMode,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let time_embedder = if timestep_cond {
            Some(PixArtTimestepEmbedder::load(
                channels * 4,
                vb.pp("time_embedder"),
            )?)
        } else {
            None
        };
        let mut resnets = Vec::with_capacity(num_layers);
        let rvb = vb.pp("res_blocks");
        for i in 0..num_layers {
            resnets.push(ResnetBlock3d::load(
                channels,
                channels,
                pixel_norm_flag,
                timestep_cond,
                pad_mode,
                rvb.pp(i),
            )?);
        }
        Ok(Self {
            time_embedder,
            resnets,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        causal: bool,
        scaled_timestep: Option<&Tensor>,
    ) -> Result<Tensor> {
        let temb = match (&self.time_embedder, scaled_timestep) {
            (Some(te), Some(ts)) => Some(te.forward(ts, x.dtype())?),
            _ => None,
        };
        let mut h = x.clone();
        for r in &self.resnets {
            h = r.forward(&h, causal, temb.as_ref())?;
        }
        Ok(h)
    }
}

struct DepthToSpaceUpsample {
    conv: CausalConv3d,
    stride: (usize, usize, usize),
    residual: bool,
    reduction: usize,
}

impl DepthToSpaceUpsample {
    fn load(
        in_c: usize,
        stride: (usize, usize, usize),
        residual: bool,
        reduction: usize,
        pad_mode: SpatialPadMode,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let factor = stride.0 * stride.1 * stride.2;
        let out_c = factor * in_c / reduction;
        let conv = CausalConv3d::load(in_c, out_c, 3, pad_mode, vb.pp("conv"))?;
        Ok(Self {
            conv,
            stride,
            residual,
            reduction,
        })
    }

    fn depth_to_space(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c_all, t, h, w) = x.dims5()?;
        let (pt, ph, pw) = self.stride;
        let c = c_all / (pt * ph * pw);
        // (B, c, pt, ph, pw, t, h, w) -> (B, c, t, pt, h, ph, w, pw) -> (B, c, t*pt, h*ph, w*pw)
        let y = x
            .reshape(&[b, c, pt, ph, pw, t, h, w][..])?
            .permute(&[0, 1, 5, 2, 6, 3, 7, 4][..])?
            .contiguous()?
            .reshape((b, c, t * pt, h * ph, w * pw))?;
        if pt == 2 {
            y.narrow(2, 1, t * pt - 1)
        } else {
            Ok(y)
        }
    }

    fn forward(&self, x: &Tensor, causal: bool) -> Result<Tensor> {
        let y = self.depth_to_space(&self.conv.forward(x, causal)?)?;
        if self.residual {
            let mut r = self.depth_to_space(x)?;
            let factor = self.stride.0 * self.stride.1 * self.stride.2;
            let num_repeat = factor / self.reduction;
            if num_repeat > 1 {
                r = r.repeat((1, num_repeat, 1, 1, 1))?;
            }
            y + r
        } else {
            Ok(y)
        }
    }
}

enum DecoderBlock {
    Mid(MidBlock3d),
    Res(ResnetBlock3d),
    Upsample(DepthToSpaceUpsample),
}

/// Unpatchifies `(B, C*p*p, T, H, W)` -> `(B, C, T, H*p, W*p)`.
pub fn unpatchify_spatial(x: &Tensor, patch_size: usize) -> Result<Tensor> {
    if patch_size == 1 {
        return Ok(x.clone());
    }
    let (b, c_all, t, h, w) = x.dims5()?;
    let c = c_all / (patch_size * patch_size);
    // Matches `einops.rearrange(x, "b (c r q) f h w -> b c f (h q) (w r)")`
    x.reshape(&[b, c, patch_size, patch_size, t, h, w][..])?
        .permute(&[0, 1, 4, 5, 3, 6, 2][..])?
        .contiguous()?
        .reshape((b, c, t, h * patch_size, w * patch_size))
}

/// Patchifies `(B, C, T, H*p, W*p)` -> `(B, C*p*p, T, H, W)`.
pub fn patchify_spatial(x: &Tensor, patch_size: usize) -> Result<Tensor> {
    if patch_size == 1 {
        return Ok(x.clone());
    }
    let (b, c, t, h_full, w_full) = x.dims5()?;
    let h = h_full / patch_size;
    let w = w_full / patch_size;
    x.reshape(&[b, c, t, h, patch_size, w, patch_size][..])?
        .permute(&[0, 1, 6, 4, 2, 3, 5][..])?
        .contiguous()?
        .reshape((b, c * patch_size * patch_size, t, h, w))
}

/// Block specification parsed from `config.vae.decoder_blocks` (or `encoder_blocks`).
#[derive(Clone, Debug)]
pub struct VaeBlockSpec {
    pub name: String,
    pub num_layers: usize,
    pub multiplier: usize,
    pub residual: bool,
}

fn parse_block_specs(val: Option<&Value>) -> Vec<VaeBlockSpec> {
    let Some(arr) = val.and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in arr {
        let Some(pair) = item.as_array() else {
            continue;
        };
        let Some(name) = pair.first().and_then(|v| v.as_str()) else {
            continue;
        };
        let param = pair.get(1);
        let (num_layers, multiplier, residual) = match param {
            Some(Value::Number(n)) => (n.as_u64().unwrap_or(1) as usize, 1, false),
            Some(Value::Object(m)) => (
                m.get("num_layers").and_then(|v| v.as_u64()).unwrap_or(1) as usize,
                m.get("multiplier")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(if name == "res_x_y" { 2 } else { 1 }) as usize,
                m.get("residual").and_then(|v| v.as_bool()).unwrap_or(false),
            ),
            _ => (1, 1, false),
        };
        out.push(VaeBlockSpec {
            name: name.to_string(),
            num_layers,
            multiplier,
            residual,
        });
    }
    out
}

/// Configuration for `ConvVideoDecoder`.
#[derive(Clone, Debug)]
pub struct ConvVideoVaeConfig {
    pub latent_channels: usize,
    pub out_channels: usize,
    pub patch_size: usize,
    pub base_channels: usize,
    pub pixel_norm: bool,
    pub causal_decoder: bool,
    pub timestep_conditioning: bool,
    pub spatial_padding_mode: SpatialPadMode,
    pub decoder_blocks: Vec<VaeBlockSpec>,
}

impl Default for ConvVideoVaeConfig {
    fn default() -> Self {
        Self {
            latent_channels: 128,
            out_channels: 3,
            patch_size: 4,
            base_channels: 128,
            pixel_norm: true,
            causal_decoder: false,
            timestep_conditioning: true,
            spatial_padding_mode: SpatialPadMode::Reflect,
            decoder_blocks: vec![
                VaeBlockSpec {
                    name: "res_x".into(),
                    num_layers: 2,
                    multiplier: 1,
                    residual: false,
                },
                VaeBlockSpec {
                    name: "compress_all".into(),
                    num_layers: 1,
                    multiplier: 2,
                    residual: true,
                },
            ],
        }
    }
}

impl ConvVideoVaeConfig {
    pub fn from_metadata_json(root: &Value) -> Self {
        let vae = root.get("vae").unwrap_or(root);
        let mut cfg = Self::default();
        let get_u = |k: &str, d: usize| {
            vae.get(k)
                .and_then(|v| v.as_u64())
                .map_or(d, |x| x as usize)
        };
        let get_b = |k: &str, d: bool| vae.get(k).and_then(|v| v.as_bool()).unwrap_or(d);
        cfg.latent_channels = get_u("latent_channels", cfg.latent_channels);
        cfg.out_channels = get_u("out_channels", cfg.out_channels);
        cfg.patch_size = get_u("patch_size", cfg.patch_size);
        cfg.base_channels = get_u("decoder_base_channels", cfg.base_channels);
        cfg.pixel_norm = vae.get("norm_layer").and_then(|v| v.as_str()) != Some("group_norm");
        cfg.causal_decoder = get_b("causal_decoder", cfg.causal_decoder);
        cfg.timestep_conditioning = get_b("timestep_conditioning", cfg.timestep_conditioning);
        cfg.spatial_padding_mode = match vae.get("spatial_padding_mode").and_then(|v| v.as_str()) {
            Some("zeros") => SpatialPadMode::Zeros,
            _ => SpatialPadMode::Reflect,
        };
        let blocks = parse_block_specs(vae.get("decoder_blocks"));
        if !blocks.is_empty() {
            cfg.decoder_blocks = blocks;
        }
        cfg
    }
}

/// 3D causal convolutional Video VAE decoder (`ltx-2.5-video-vae-conv-bf16.safetensors`).
pub struct ConvVideoDecoder {
    pub config: ConvVideoVaeConfig,
    pub per_channel_statistics: PerChannelStats,
    conv_in: CausalConv3d,
    up_blocks: Vec<DecoderBlock>,
    conv_norm_out: Norm3d,
    conv_out: CausalConv3d,
    timestep_scale_multiplier: Option<Tensor>,
    last_time_embedder: Option<PixArtTimestepEmbedder>,
    last_scale_shift_table: Option<Tensor>,
}

impl ConvVideoDecoder {
    pub fn load_safetensors(path: &Path, dtype: DType, device: &Device) -> Result<Self> {
        let meta = read_safetensors_config(path)?;
        let cfg = ConvVideoVaeConfig::from_metadata_json(&meta);
        let vb = crate::ltx2::open_safetensors(path, dtype, device)?;
        let root = if vb.contains_tensor("vae.decoder.conv_in.conv.weight")
            || vb.contains_tensor("vae.decoder.conv_in.weight")
        {
            vb.pp("vae")
        } else {
            vb
        };
        Self::load(&cfg, root)
    }

    pub fn load(cfg: &ConvVideoVaeConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let stats_vb = if vb.contains_tensor("per_channel_statistics.mean-of-means") {
            vb.pp("per_channel_statistics")
        } else {
            vb.pp("decoder").pp("per_channel_statistics")
        };
        let per_channel_statistics = PerChannelStats::load(cfg.latent_channels, stats_vb)?;
        let dec_vb = if vb.contains_tensor("decoder.conv_in.conv.weight")
            || vb.contains_tensor("decoder.conv_in.weight")
        {
            vb.pp("decoder")
        } else {
            vb
        };

        let mut mult = 1usize;
        for spec in &cfg.decoder_blocks {
            if matches!(
                spec.name.as_str(),
                "compress_time" | "compress_space" | "compress_all" | "res_x_y"
            ) {
                mult *= spec.multiplier;
            }
        }
        let mut feat_c = cfg.base_channels * mult;
        let conv_in = CausalConv3d::load(
            cfg.latent_channels,
            feat_c,
            3,
            cfg.spatial_padding_mode,
            dec_vb.pp("conv_in"),
        )?;

        let mut up_blocks = Vec::with_capacity(cfg.decoder_blocks.len());
        let uvb = dec_vb.pp("up_blocks");
        for (idx, spec) in cfg.decoder_blocks.iter().rev().enumerate() {
            let bvb = uvb.pp(idx);
            let block = match spec.name.as_str() {
                "res_x" | "attn_res_x" => DecoderBlock::Mid(MidBlock3d::load(
                    feat_c,
                    spec.num_layers,
                    cfg.pixel_norm,
                    cfg.timestep_conditioning,
                    cfg.spatial_padding_mode,
                    bvb,
                )?),
                "res_x_y" => {
                    let out_c = feat_c / spec.multiplier;
                    let blk = ResnetBlock3d::load(
                        feat_c,
                        out_c,
                        cfg.pixel_norm,
                        false,
                        cfg.spatial_padding_mode,
                        bvb,
                    )?;
                    feat_c = out_c;
                    DecoderBlock::Res(blk)
                }
                "compress_time" => {
                    let blk = DepthToSpaceUpsample::load(
                        feat_c,
                        (2, 1, 1),
                        spec.residual,
                        spec.multiplier,
                        cfg.spatial_padding_mode,
                        bvb,
                    )?;
                    feat_c /= spec.multiplier;
                    DecoderBlock::Upsample(blk)
                }
                "compress_space" => {
                    let blk = DepthToSpaceUpsample::load(
                        feat_c,
                        (1, 2, 2),
                        spec.residual,
                        spec.multiplier,
                        cfg.spatial_padding_mode,
                        bvb,
                    )?;
                    feat_c /= spec.multiplier;
                    DecoderBlock::Upsample(blk)
                }
                "compress_all" => {
                    let blk = DepthToSpaceUpsample::load(
                        feat_c,
                        (2, 2, 2),
                        spec.residual,
                        spec.multiplier,
                        cfg.spatial_padding_mode,
                        bvb,
                    )?;
                    feat_c /= spec.multiplier;
                    DecoderBlock::Upsample(blk)
                }
                other => inference_tensor::bail!("unsupported video VAE decoder block `{other}`"),
            };
            up_blocks.push(block);
        }

        let conv_norm_out = Norm3d::load(
            feat_c,
            cfg.pixel_norm,
            NORM_GROUPS,
            dec_vb.pp("conv_norm_out"),
        )?;
        let conv_out = CausalConv3d::load(
            feat_c,
            cfg.out_channels * cfg.patch_size * cfg.patch_size,
            3,
            cfg.spatial_padding_mode,
            dec_vb.pp("conv_out"),
        )?;

        let (timestep_scale_multiplier, last_time_embedder, last_scale_shift_table) = if cfg
            .timestep_conditioning
        {
            let mult = if dec_vb.contains_tensor("timestep_scale_multiplier") {
                dec_vb.get((), "timestep_scale_multiplier")?
            } else {
                Tensor::full(1000.0f32, (), dec_vb.device())?
            };
            let lte = PixArtTimestepEmbedder::load(feat_c * 2, dec_vb.pp("last_time_embedder"))?;
            let lsst = dec_vb.get((2, feat_c), "last_scale_shift_table")?;
            (Some(mult), Some(lte), Some(lsst))
        } else {
            (None, None, None)
        };

        Ok(Self {
            config: cfg.clone(),
            per_channel_statistics,
            conv_in,
            up_blocks,
            conv_norm_out,
            conv_out,
            timestep_scale_multiplier,
            last_time_embedder,
            last_scale_shift_table,
        })
    }

    /// Decodes video latent `(B, 128, F', H', W')` into RGB video `(B, 3, F, H, W)` in `[-1, 1]`.
    pub fn decode(&self, latent: &Tensor, timestep: Option<f32>) -> Result<Tensor> {
        let b = latent.dim(0)?;
        let device = latent.device();
        let mut h = self.per_channel_statistics.un_normalize(latent)?;
        h = self.conv_in.forward(&h, self.config.causal_decoder)?;

        let scaled_ts = if self.config.timestep_conditioning {
            let ts = Tensor::full(timestep.unwrap_or(DEFAULT_DECODE_TIMESTEP), (b,), device)?;
            let mult = self
                .timestep_scale_multiplier
                .as_ref()
                .expect("ts mult")
                .to_dtype(DType::F32)?;
            Some(ts.broadcast_mul(&mult)?)
        } else {
            None
        };

        for block in &self.up_blocks {
            h = match block {
                DecoderBlock::Mid(m) => {
                    m.forward(&h, self.config.causal_decoder, scaled_ts.as_ref())?
                }
                DecoderBlock::Res(r) => r.forward(&h, self.config.causal_decoder, None)?,
                DecoderBlock::Upsample(u) => u.forward(&h, self.config.causal_decoder)?,
            };
        }

        h = self.conv_norm_out.forward(&h)?;
        if let (Some(lte), Some(lsst), Some(ts)) = (
            &self.last_time_embedder,
            &self.last_scale_shift_table,
            &scaled_ts,
        ) {
            let c = lsst.dim(1)?;
            let emb = lte.forward(ts, h.dtype())?;
            let ada = lsst
                .reshape((1, 2, c, 1, 1, 1))?
                .to_dtype(h.dtype())?
                .broadcast_add(&emb.reshape((b, 2, c, 1, 1, 1))?)?;
            let shift = ada.narrow(1, 0, 1)?.squeeze(1)?;
            let scale = ada.narrow(1, 1, 1)?.squeeze(1)?;
            h = h.broadcast_mul(&(scale + 1.0)?)?.broadcast_add(&shift)?;
        }

        h = ops::silu(&h)?;
        h = self.conv_out.forward(&h, self.config.causal_decoder)?;
        unpatchify_spatial(&h, self.config.patch_size)
    }
}
