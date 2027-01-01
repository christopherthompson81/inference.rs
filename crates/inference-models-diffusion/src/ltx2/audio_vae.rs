//! LTX-2.5 2D causal Audio VAE decoder and BigVGAN-style stereo vocoder.

use std::path::Path;

use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::ops;
use inference_tensor::{DType, Device, Result, Tensor};
use serde_json::Value;

use crate::ltx2::rope::{patchify_audio, unpatchify_audio};
use crate::ltx2::video_vae::pixel_norm;
use crate::ltx2::{group_norm_nd, read_safetensors_config};

const LATENT_DOWNSAMPLE_FACTOR: usize = 4;
const NORM_GROUPS: usize = 32;
const NORM_EPS: f64 = 1e-6;
const SNAKE_EPS: f64 = 1e-9;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CausalityAxis {
    None,
    Height,
    Width,
}

impl CausalityAxis {
    fn from_str_name(s: &str) -> Self {
        match s {
            "none" | "None" => Self::None,
            "height" => Self::Height,
            _ => Self::Width,
        }
    }
}

struct CausalConv2d {
    weight: Tensor,
    bias: Option<Tensor>,
    axis: CausalityAxis,
}

impl CausalConv2d {
    fn load(
        in_c: usize,
        out_c: usize,
        k: usize,
        axis: CausalityAxis,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let cvb = if vb.contains_tensor("conv.weight") {
            vb.pp("conv")
        } else {
            vb
        };
        let weight = cvb.get((out_c, in_c, k, k), "weight")?;
        let bias = if cvb.contains_tensor("bias") {
            Some(cvb.get(out_c, "bias")?)
        } else {
            None
        };
        Ok(Self { weight, bias, axis })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let k = self.weight.dim(2)?;
        let pad = k - 1;
        let x = if pad > 0 {
            match self.axis {
                CausalityAxis::None => {
                    x.pad_with_zeros(2, pad / 2, pad / 2)?
                        .pad_with_zeros(3, pad / 2, pad / 2)?
                }
                CausalityAxis::Height => {
                    x.pad_with_zeros(2, pad, 0)?
                        .pad_with_zeros(3, pad / 2, pad / 2)?
                }
                CausalityAxis::Width => x
                    .pad_with_zeros(2, pad / 2, pad / 2)?
                    .pad_with_zeros(3, pad, 0)?,
            }
        } else {
            x.clone()
        };
        let x = if x.dtype() == self.weight.dtype() {
            x
        } else {
            x.to_dtype(self.weight.dtype())?
        };
        let y = x.conv2d(&self.weight, 0, 1, 1, 1)?;
        match &self.bias {
            Some(b) => {
                let c = b.dim(0)?;
                y.broadcast_add(&b.to_dtype(y.dtype())?.reshape((1, c, 1, 1))?)
            }
            None => Ok(y),
        }
    }
}

enum AudioNorm2d {
    Pixel,
    Group { weight: Tensor, bias: Tensor },
}

impl AudioNorm2d {
    fn load(channels: usize, is_pixel: bool, vb: ShardedVarBuilder) -> Result<Self> {
        if is_pixel || !vb.contains_tensor("weight") {
            Ok(Self::Pixel)
        } else {
            Ok(Self::Group {
                weight: vb.get(channels, "weight")?,
                bias: vb.get(channels, "bias")?,
            })
        }
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Pixel => pixel_norm(x, NORM_EPS),
            Self::Group { weight, bias } => {
                group_norm_nd(x, NORM_GROUPS.min(weight.dim(0)?), weight, bias, NORM_EPS)
            }
        }
    }
}

struct AudioResBlock2d {
    norm1: AudioNorm2d,
    conv1: CausalConv2d,
    norm2: AudioNorm2d,
    conv2: CausalConv2d,
    shortcut: Option<CausalConv2d>,
}

impl AudioResBlock2d {
    fn load(
        in_c: usize,
        out_c: usize,
        is_pixel: bool,
        axis: CausalityAxis,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let shortcut = if in_c != out_c {
            let svb = if vb.contains_tensor("nin_shortcut.weight")
                || vb.contains_tensor("nin_shortcut.conv.weight")
            {
                vb.pp("nin_shortcut")
            } else {
                vb.pp("conv_shortcut")
            };
            Some(CausalConv2d::load(
                in_c,
                out_c,
                1,
                CausalityAxis::None,
                svb,
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1: AudioNorm2d::load(in_c, is_pixel, vb.pp("norm1"))?,
            conv1: CausalConv2d::load(in_c, out_c, 3, axis, vb.pp("conv1"))?,
            norm2: AudioNorm2d::load(out_c, is_pixel, vb.pp("norm2"))?,
            conv2: CausalConv2d::load(out_c, out_c, 3, axis, vb.pp("conv2"))?,
            shortcut,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = self.norm1.forward(x)?;
        h = ops::silu(&h)?;
        h = self.conv1.forward(&h)?;
        h = self.norm2.forward(&h)?;
        h = ops::silu(&h)?;
        h = self.conv2.forward(&h)?;
        let res = match &self.shortcut {
            Some(sc) => sc.forward(x)?,
            None => x.clone(),
        };
        res + h
    }
}

struct AudioUpsample2d {
    conv: CausalConv2d,
    axis: CausalityAxis,
}

impl AudioUpsample2d {
    fn load(channels: usize, axis: CausalityAxis, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            conv: CausalConv2d::load(channels, channels, 3, axis, vb.pp("conv"))?,
            axis,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        // 2x nearest-neighbor upsampling in H and W.
        let mut y = x
            .unsqueeze(3)?
            .repeat((1, 1, 1, 2, 1))?
            .reshape((b, c, h * 2, w))?
            .unsqueeze(4)?
            .repeat((1, 1, 1, 1, 2))?
            .reshape((b, c, h * 2, w * 2))?;
        y = self.conv.forward(&y)?;
        match self.axis {
            CausalityAxis::Height if h * 2 > 1 => y.narrow(2, 1, h * 2 - 1),
            CausalityAxis::Width if w * 2 > 1 => y.narrow(3, 1, w * 2 - 1),
            _ => Ok(y),
        }
    }
}

struct AudioUpStage {
    blocks: Vec<AudioResBlock2d>,
    upsample: Option<AudioUpsample2d>,
}

/// Configuration for `AudioVaeDecoder`.
#[derive(Clone, Debug)]
pub struct AudioVaeConfig {
    pub ch: usize,
    pub out_ch: usize,
    pub ch_mult: Vec<usize>,
    pub num_res_blocks: usize,
    pub z_channels: usize,
    pub causality_axis: CausalityAxis,
    pub mel_bins: usize,
    pub is_pixel_norm: bool,
}

impl Default for AudioVaeConfig {
    fn default() -> Self {
        Self {
            ch: 128,
            out_ch: 2,
            ch_mult: vec![1, 2, 4],
            num_res_blocks: 2,
            z_channels: 8,
            causality_axis: CausalityAxis::Height,
            mel_bins: 64,
            is_pixel_norm: false,
        }
    }
}

impl AudioVaeConfig {
    pub fn from_metadata_json(root: &Value) -> Self {
        let mut cfg = Self::default();
        let dd = root
            .get("audio_vae")
            .and_then(|a| a.get("model"))
            .and_then(|m| m.get("params"))
            .and_then(|p| p.get("ddconfig"))
            .or_else(|| root.get("audio_vae"))
            .unwrap_or(root);
        let get_u =
            |k: &str, d: usize| dd.get(k).and_then(|v| v.as_u64()).map_or(d, |x| x as usize);
        cfg.ch = get_u("ch", cfg.ch);
        cfg.out_ch = get_u("out_ch", cfg.out_ch);
        cfg.num_res_blocks = get_u("num_res_blocks", cfg.num_res_blocks);
        cfg.z_channels = get_u("z_channels", cfg.z_channels);
        cfg.mel_bins = get_u("mel_bins", cfg.mel_bins);
        if let Some(arr) = dd.get("ch_mult").and_then(|v| v.as_array()) {
            let v: Vec<usize> = arr
                .iter()
                .filter_map(|x| x.as_u64().map(|u| u as usize))
                .collect();
            if !v.is_empty() {
                cfg.ch_mult = v;
            }
        }
        if let Some(s) = dd.get("causality_axis").and_then(|v| v.as_str()) {
            cfg.causality_axis = CausalityAxis::from_str_name(s);
        }
        cfg.is_pixel_norm = dd.get("norm_type").and_then(|v| v.as_str()) == Some("pixel");
        cfg
    }
}

/// 2D causal Audio VAE decoder: latent `(B, z_c, T_lat, M_lat)` -> stereo mel `(B, 2, T_mel, 64)`.
pub struct AudioVaeDecoder {
    pub config: AudioVaeConfig,
    stats_mean: Tensor,
    stats_std: Tensor,
    conv_in: CausalConv2d,
    mid_block_1: AudioResBlock2d,
    mid_block_2: AudioResBlock2d,
    up_stages: Vec<AudioUpStage>,
    norm_out: AudioNorm2d,
    conv_out: CausalConv2d,
}

impl AudioVaeDecoder {
    pub fn load(cfg: &AudioVaeConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let stats_vb = if vb.contains_tensor("audio_vae.per_channel_statistics.mean-of-means") {
            vb.pp("audio_vae").pp("per_channel_statistics")
        } else {
            vb.pp("per_channel_statistics")
        };
        let stats_dim = cfg.ch;
        let stats_mean = stats_vb.get(stats_dim, "mean-of-means")?;
        let stats_std = stats_vb.get(stats_dim, "std-of-means")?;

        let dvb = if vb.contains_tensor("audio_vae.decoder.conv_in.conv.weight")
            || vb.contains_tensor("audio_vae.decoder.conv_in.weight")
        {
            vb.pp("audio_vae").pp("decoder")
        } else if vb.contains_tensor("decoder.conv_in.conv.weight")
            || vb.contains_tensor("decoder.conv_in.weight")
        {
            vb.pp("decoder")
        } else {
            vb
        };

        let mut block_in = cfg.ch * *cfg.ch_mult.last().unwrap_or(&1);
        let conv_in = CausalConv2d::load(
            cfg.z_channels,
            block_in,
            3,
            cfg.causality_axis,
            dvb.pp("conv_in"),
        )?;
        let mid_block_1 = AudioResBlock2d::load(
            block_in,
            block_in,
            cfg.is_pixel_norm,
            cfg.causality_axis,
            dvb.pp("mid").pp("block_1"),
        )?;
        let mid_block_2 = AudioResBlock2d::load(
            block_in,
            block_in,
            cfg.is_pixel_norm,
            cfg.causality_axis,
            dvb.pp("mid").pp("block_2"),
        )?;

        let n_res = cfg.ch_mult.len();
        let mut up_stages = Vec::with_capacity(n_res);
        for level in (0..n_res).rev() {
            let block_out = cfg.ch * cfg.ch_mult[level];
            let svb = dvb.pp("up").pp(level);
            let mut blocks = Vec::with_capacity(cfg.num_res_blocks + 1);
            for i in 0..=cfg.num_res_blocks {
                blocks.push(AudioResBlock2d::load(
                    block_in,
                    block_out,
                    cfg.is_pixel_norm,
                    cfg.causality_axis,
                    svb.pp("block").pp(i),
                )?);
                block_in = block_out;
            }
            let upsample = if level != 0 {
                Some(AudioUpsample2d::load(
                    block_in,
                    cfg.causality_axis,
                    svb.pp("upsample"),
                )?)
            } else {
                None
            };
            up_stages.push(AudioUpStage { blocks, upsample });
        }

        let norm_out = AudioNorm2d::load(block_in, cfg.is_pixel_norm, dvb.pp("norm_out"))?;
        let conv_out = CausalConv2d::load(
            block_in,
            cfg.out_ch,
            3,
            cfg.causality_axis,
            dvb.pp("conv_out"),
        )?;

        Ok(Self {
            config: cfg.clone(),
            stats_mean,
            stats_std,
            conv_in,
            mid_block_1,
            mid_block_2,
            up_stages,
            norm_out,
            conv_out,
        })
    }

    pub fn decode(&self, latent: &Tensor) -> Result<Tensor> {
        let (_b, c, t_lat, m_lat) = latent.dims4()?;
        // Denormalize via patchified channels (matching `AudioDecoder._denormalize_latents`).
        let patched = patchify_audio(latent)?;
        let mean = self
            .stats_mean
            .to_dtype(patched.dtype())?
            .reshape((1, 1, self.config.ch))?;
        let std = self
            .stats_std
            .to_dtype(patched.dtype())?
            .reshape((1, 1, self.config.ch))?;
        let denorm = unpatchify_audio(
            &patched.broadcast_mul(&std)?.broadcast_add(&mean)?,
            c,
            m_lat,
        )?;

        let mut h = self.conv_in.forward(&denorm)?;
        h = self.mid_block_1.forward(&h)?;
        h = self.mid_block_2.forward(&h)?;
        for stage in &self.up_stages {
            for blk in &stage.blocks {
                h = blk.forward(&h)?;
            }
            if let Some(up) = &stage.upsample {
                h = up.forward(&h)?;
            }
        }
        h = self.norm_out.forward(&h)?;
        h = ops::silu(&h)?;
        h = self.conv_out.forward(&h)?;

        // Adjust output time/freq to match exact target shape.
        let mut target_t = t_lat * LATENT_DOWNSAMPLE_FACTOR;
        if self.config.causality_axis != CausalityAxis::None {
            target_t = target_t.saturating_sub(LATENT_DOWNSAMPLE_FACTOR - 1).max(1);
        }
        let target_f = self.config.mel_bins;
        let (_, _, cur_t, cur_f) = h.dims4()?;
        let crop_t = cur_t.min(target_t);
        let crop_f = cur_f.min(target_f);
        h = h.narrow(2, 0, crop_t)?.narrow(3, 0, crop_f)?;
        if crop_t < target_t {
            h = h.pad_with_zeros(2, 0, target_t - crop_t)?;
        }
        if crop_f < target_f {
            h = h.pad_with_zeros(3, 0, target_f - crop_f)?;
        }
        Ok(h)
    }
}

// --- BigVGAN / HiFiGAN Vocoder ---

struct Conv1dLayer {
    weight: Tensor,
    bias: Option<Tensor>,
    padding: usize,
    stride: usize,
    dilation: usize,
}

impl Conv1dLayer {
    #[allow(clippy::too_many_arguments)]
    fn load(
        in_c: usize,
        out_c: usize,
        k: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        bias: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let weight = vb.get((out_c, in_c, k), "weight")?;
        let bias_t = if bias && vb.contains_tensor("bias") {
            Some(vb.get(out_c, "bias")?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias: bias_t,
            padding,
            stride,
            dilation,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = x.to_dtype(self.weight.dtype())?;
        let y = x.conv1d(&self.weight, self.padding, self.stride, self.dilation, 1)?;
        match &self.bias {
            Some(b) => {
                let c = b.dim(0)?;
                y.broadcast_add(&b.to_dtype(y.dtype())?.reshape((1, c, 1))?)
            }
            None => Ok(y),
        }
    }
}

struct ConvTranspose1dLayer {
    weight: Tensor,
    bias: Option<Tensor>,
    stride: usize,
    padding: usize,
}

impl ConvTranspose1dLayer {
    fn load(
        in_c: usize,
        out_c: usize,
        k: usize,
        stride: usize,
        padding: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let weight = vb.get((in_c, out_c, k), "weight")?;
        let bias = if vb.contains_tensor("bias") {
            Some(vb.get(out_c, "bias")?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            stride,
            padding,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = x.to_dtype(self.weight.dtype())?;
        let y = x.conv_transpose1d(&self.weight, self.padding, 0, self.stride, 1, 1)?;
        match &self.bias {
            Some(b) => {
                let c = b.dim(0)?;
                y.broadcast_add(&b.to_dtype(y.dtype())?.reshape((1, c, 1))?)
            }
            None => Ok(y),
        }
    }
}

struct SnakeAct {
    alpha: Tensor,
    beta: Option<Tensor>,
}

impl SnakeAct {
    fn load(channels: usize, is_beta: bool, vb: ShardedVarBuilder) -> Result<Self> {
        let avb = if vb.contains_tensor("act.alpha") {
            vb.pp("act")
        } else {
            vb
        };
        let alpha = avb.get(channels, "alpha")?;
        let beta = if is_beta {
            Some(avb.get(channels, "beta")?)
        } else {
            None
        };
        Ok(Self { alpha, beta })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig = x.dtype();
        let c = self.alpha.dim(0)?;
        let xf = x.to_dtype(DType::F32)?;
        let a = self.alpha.to_dtype(DType::F32)?.exp()?.reshape((1, c, 1))?;
        let b = match &self.beta {
            Some(bt) => bt.to_dtype(DType::F32)?.exp()?.reshape((1, c, 1))?,
            None => a.clone(),
        };
        let sin2 = xf.broadcast_mul(&a)?.sin()?.sqr()?;
        let inv_b = (b + SNAKE_EPS)?.recip()?;
        (xf + sin2.broadcast_mul(&inv_b)?)?.to_dtype(orig)
    }
}

struct VocoderResBlock {
    convs1: Vec<Conv1dLayer>,
    convs2: Vec<Conv1dLayer>,
    acts: Vec<SnakeAct>,
}

impl VocoderResBlock {
    fn load(
        channels: usize,
        kernel: usize,
        dilations: &[usize],
        is_beta: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let mut convs1 = Vec::with_capacity(dilations.len());
        let mut convs2 = Vec::with_capacity(dilations.len());
        let mut acts = Vec::with_capacity(dilations.len() * 2);
        for (i, &d) in dilations.iter().enumerate() {
            let pad1 = (kernel * d - d) / 2;
            let pad2 = (kernel - 1) / 2;
            convs1.push(Conv1dLayer::load(
                channels,
                channels,
                kernel,
                1,
                pad1,
                d,
                true,
                vb.pp("convs1").pp(i),
            )?);
            convs2.push(Conv1dLayer::load(
                channels,
                channels,
                kernel,
                1,
                pad2,
                1,
                true,
                vb.pp("convs2").pp(i),
            )?);
            let (act1_vb, act2_vb) =
                if vb.contains_tensor("acts1.0.act.alpha") || vb.contains_tensor("acts1.0.alpha") {
                    (vb.pp("acts1").pp(i), vb.pp("acts2").pp(i))
                } else {
                    (vb.pp("acts").pp(i * 2), vb.pp("acts").pp(i * 2 + 1))
                };
            acts.push(SnakeAct::load(channels, is_beta, act1_vb)?);
            acts.push(SnakeAct::load(channels, is_beta, act2_vb)?);
        }
        Ok(Self {
            convs1,
            convs2,
            acts,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = x.clone();
        for i in 0..self.convs1.len() {
            let mut xt = self.acts[i * 2].forward(&h)?;
            xt = self.convs1[i].forward(&xt)?;
            xt = self.acts[i * 2 + 1].forward(&xt)?;
            xt = self.convs2[i].forward(&xt)?;
            h = (h + xt)?;
        }
        Ok(h)
    }
}

/// Vocoder configuration parsed from `config.vocoder`.
#[derive(Clone, Debug)]
pub struct VocoderConfig {
    pub in_channels: usize,
    pub upsample_initial_channel: usize,
    pub upsample_rates: Vec<usize>,
    pub upsample_kernel_sizes: Vec<usize>,
    pub resblock_kernel_sizes: Vec<usize>,
    pub resblock_dilation_sizes: Vec<Vec<usize>>,
    pub is_snake_beta: bool,
    pub output_sampling_rate: u32,
}

impl Default for VocoderConfig {
    fn default() -> Self {
        Self {
            in_channels: 128,
            upsample_initial_channel: 1024,
            upsample_rates: vec![6, 5, 2, 2, 2],
            upsample_kernel_sizes: vec![16, 15, 8, 4, 4],
            resblock_kernel_sizes: vec![3, 7, 11],
            resblock_dilation_sizes: vec![vec![1, 3, 5], vec![1, 3, 5], vec![1, 3, 5]],
            is_snake_beta: true,
            output_sampling_rate: 24_000,
        }
    }
}

impl VocoderConfig {
    pub fn from_metadata_json(root: &Value) -> Self {
        let mut cfg = Self::default();
        let top = root.get("vocoder").unwrap_or(root);
        let v = top.get("vocoder").unwrap_or(top);
        let get_u = |k: &str, d: usize| v.get(k).and_then(|x| x.as_u64()).map_or(d, |u| u as usize);
        let get_vec = |k: &str, d: Vec<usize>| {
            v.get(k)
                .and_then(|x| x.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|e| e.as_u64().map(|u| u as usize))
                        .collect()
                })
                .filter(|v: &Vec<usize>| !v.is_empty())
                .unwrap_or(d)
        };
        cfg.in_channels = get_u("in_channels", cfg.in_channels);
        cfg.upsample_initial_channel =
            get_u("upsample_initial_channel", cfg.upsample_initial_channel);
        cfg.upsample_rates = get_vec("upsample_rates", cfg.upsample_rates);
        cfg.upsample_kernel_sizes = get_vec("upsample_kernel_sizes", cfg.upsample_kernel_sizes);
        cfg.resblock_kernel_sizes = get_vec("resblock_kernel_sizes", cfg.resblock_kernel_sizes);
        cfg.is_snake_beta = v.get("activation").and_then(|x| x.as_str()) == Some("snakebeta");
        let bwe_in_sr = top
            .get("bwe")
            .and_then(|b| b.get("input_sampling_rate"))
            .and_then(|x| x.as_u64())
            .map(|u| u as u32);
        cfg.output_sampling_rate = bwe_in_sr.unwrap_or_else(|| {
            get_u("output_sampling_rate", cfg.output_sampling_rate as usize) as u32
        });
        cfg
    }
}

/// Stereo BigVGAN vocoder converting `(B, 2, T_mel, 64)` mel spectrograms to `(B, 2, samples)` PCM.
pub struct Ltx2Vocoder {
    pub config: VocoderConfig,
    conv_pre: Conv1dLayer,
    ups: Vec<ConvTranspose1dLayer>,
    resblocks: Vec<VocoderResBlock>,
    act_post: SnakeAct,
    conv_post: Conv1dLayer,
}

impl Ltx2Vocoder {
    pub fn load(cfg: &VocoderConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let vvb = if vb.contains_tensor("vocoder.vocoder.conv_pre.weight") {
            vb.pp("vocoder").pp("vocoder")
        } else if vb.contains_tensor("vocoder.conv_pre.weight") {
            vb.pp("vocoder")
        } else {
            vb
        };
        let conv_pre = Conv1dLayer::load(
            cfg.in_channels,
            cfg.upsample_initial_channel,
            7,
            1,
            3,
            1,
            true,
            vvb.pp("conv_pre"),
        )?;

        let mut ups = Vec::with_capacity(cfg.upsample_rates.len());
        let mut resblocks = Vec::new();
        let mut ch = cfg.upsample_initial_channel;
        for (i, (&u, &k)) in cfg
            .upsample_rates
            .iter()
            .zip(&cfg.upsample_kernel_sizes)
            .enumerate()
        {
            let next_ch = ch / 2;
            let pad = (k - u) / 2;
            ups.push(ConvTranspose1dLayer::load(
                ch,
                next_ch,
                k,
                u,
                pad,
                vvb.pp("ups").pp(i),
            )?);
            ch = next_ch;
            for (j, &rk) in cfg.resblock_kernel_sizes.iter().enumerate() {
                let dils = cfg
                    .resblock_dilation_sizes
                    .get(j)
                    .map(Vec::as_slice)
                    .unwrap_or(&[1, 3, 5]);
                let rb_idx = i * cfg.resblock_kernel_sizes.len() + j;
                resblocks.push(VocoderResBlock::load(
                    ch,
                    rk,
                    dils,
                    cfg.is_snake_beta,
                    vvb.pp("resblocks").pp(rb_idx),
                )?);
            }
        }
        let act_post = SnakeAct::load(ch, cfg.is_snake_beta, vvb.pp("act_post"))?;
        let conv_post = Conv1dLayer::load(ch, 2, 7, 1, 3, 1, true, vvb.pp("conv_post"))?;

        Ok(Self {
            config: cfg.clone(),
            conv_pre,
            ups,
            resblocks,
            act_post,
            conv_post,
        })
    }

    /// Converts stereo mel `(B, 2, T_mel, 64)` into stereo waveform `(B, 2, samples)` in `[-1, 1]`.
    pub fn forward(&self, mel: &Tensor) -> Result<Tensor> {
        let (b, c, t, m) = mel.dims4()?;
        // (B, 2, T, 64) -> (B, 2*64, T)
        let x = mel
            .permute((0, 1, 3, 2))?
            .contiguous()?
            .reshape((b, c * m, t))?;
        let mut h = self.conv_pre.forward(&x)?;
        let n_kernels = self.config.resblock_kernel_sizes.len();
        for (i, up) in self.ups.iter().enumerate() {
            h = up.forward(&h)?;
            let mut acc: Option<Tensor> = None;
            for j in 0..n_kernels {
                let rb = &self.resblocks[i * n_kernels + j];
                let y = rb.forward(&h)?;
                acc = Some(match acc {
                    None => y,
                    Some(prev) => (prev + y)?,
                });
            }
            h = (acc.expect("resblocks non-empty") / (n_kernels as f64))?;
        }
        h = self.act_post.forward(&h)?;
        h = self.conv_post.forward(&h)?;
        h.tanh()
    }
}

/// Bundled Audio VAE decoder + BigVGAN vocoder loaded from `ltx-2.5-audio-vae-bf16.safetensors`.
pub struct Ltx2AudioPipeline {
    pub decoder: AudioVaeDecoder,
    pub vocoder: Ltx2Vocoder,
}

impl Ltx2AudioPipeline {
    pub fn load_safetensors(path: &Path, dtype: DType, device: &Device) -> Result<Self> {
        let meta = read_safetensors_config(path)?;
        let vae_cfg = AudioVaeConfig::from_metadata_json(&meta);
        let voc_cfg = VocoderConfig::from_metadata_json(&meta);
        let vb = crate::ltx2::open_safetensors(path, dtype, device)?;
        let decoder = AudioVaeDecoder::load(&vae_cfg, vb.clone())?;
        let vocoder = Ltx2Vocoder::load(&voc_cfg, vb)?;
        Ok(Self { decoder, vocoder })
    }

    /// Decodes audio latent `(B, z_c, T_lat, M_lat)` to `(waveform [2, samples], sample_rate)`.
    pub fn decode_waveform(&self, latent: &Tensor) -> Result<(Tensor, u32)> {
        let mel = self.decoder.decode(latent)?;
        let wav = self
            .vocoder
            .forward(&mel)?
            .squeeze(0)?
            .to_dtype(DType::F32)?;
        Ok((wav, self.vocoder.config.output_sampling_rate))
    }
}
