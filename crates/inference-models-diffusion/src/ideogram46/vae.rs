//! FLUX.2 AutoencoderKL (`AutoencoderKLFlux2`) with 32 latent channels, `quant_conv` /
//! `post_quant_conv`, and 128-channel batch-norm statistics over 2x2 patchified latents.
//!
//! Loads both Diffusers (`vae/diffusion_pytorch_model.safetensors`) and ComfyUI
//! (`vae/flux2-vae.safetensors`) key layouts.

use inference_nn::layers::{MatMul, conv2d};
use inference_quant::{Convolution, ShardedVarBuilder, is_out_of_memory};
use inference_tensor::nn::{Conv2d, Conv2dConfig, GroupNorm};
use inference_tensor::{D, DType, Device, Module, Result, Tensor};

// scratch a convolution's unfolded input, a norm's F32 copy or an attention matrix may hold; past it they run in parts
const SCRATCH_BYTES: usize = 512 << 20;
// the parts a norm's groups split into
const NORM_PARTS: usize = 8;

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Flux2VaeConfig {
    #[serde(default = "default_in_out_ch")]
    pub in_channels: usize,
    #[serde(default = "default_in_out_ch")]
    pub out_channels: usize,
    #[serde(default = "default_block_out_channels")]
    pub block_out_channels: Vec<usize>,
    #[serde(default = "default_layers_per_block")]
    pub layers_per_block: usize,
    #[serde(default = "default_latent_channels")]
    pub latent_channels: usize,
    #[serde(default = "default_norm_num_groups")]
    pub norm_num_groups: usize,
    #[serde(default = "default_bn_eps")]
    pub batch_norm_eps: f64,
    #[serde(default = "default_true")]
    pub use_quant_conv: bool,
    #[serde(default = "default_true")]
    pub use_post_quant_conv: bool,
}

fn default_in_out_ch() -> usize {
    3
}
fn default_block_out_channels() -> Vec<usize> {
    vec![128, 256, 512, 512]
}
fn default_layers_per_block() -> usize {
    2
}
fn default_latent_channels() -> usize {
    32
}
fn default_norm_num_groups() -> usize {
    32
}
fn default_bn_eps() -> f64 {
    1e-4
}
fn default_true() -> bool {
    true
}

impl Default for Flux2VaeConfig {
    fn default() -> Self {
        Self {
            in_channels: default_in_out_ch(),
            out_channels: default_in_out_ch(),
            block_out_channels: default_block_out_channels(),
            layers_per_block: default_layers_per_block(),
            latent_channels: default_latent_channels(),
            norm_num_groups: default_norm_num_groups(),
            batch_norm_eps: default_bn_eps(),
            use_quant_conv: true,
            use_post_quant_conv: true,
        }
    }
}

impl Flux2VaeConfig {
    pub fn scale_factor(&self) -> usize {
        1usize << self.block_out_channels.len().saturating_sub(1)
    }
}

fn load_conv1x1_or_linear(c_in: usize, c_out: usize, vb: ShardedVarBuilder) -> Result<Conv2d> {
    let w = if vb.contains_tensor("weight") {
        vb.get((c_out, c_in, 1, 1), "weight").or_else(|_| {
            vb.get((c_out, c_in), "weight")?
                .reshape((c_out, c_in, 1, 1))
        })?
    } else {
        inference_tensor::bail!("missing weight in VAE 1x1 conv");
    };
    let b = vb.get(c_out, "bias").ok();
    Ok(Conv2d::new(w, b, Conv2dConfig::default()))
}

struct AttnBlock {
    q: Conv2d,
    k: Conv2d,
    v: Conv2d,
    proj_out: Conv2d,
    norm: ImageNorm,
}

impl AttnBlock {
    fn load(c: usize, groups: usize, is_diffusers: bool, vb: ShardedVarBuilder) -> Result<Self> {
        let (norm, q, k, v, proj_out) = if is_diffusers {
            (
                ImageNorm::load(groups, c, vb.pp("group_norm"))?,
                load_conv1x1_or_linear(c, c, vb.pp("to_q"))?,
                load_conv1x1_or_linear(c, c, vb.pp("to_k"))?,
                load_conv1x1_or_linear(c, c, vb.pp("to_v"))?,
                load_conv1x1_or_linear(c, c, vb.pp("to_out.0"))?,
            )
        } else {
            (
                ImageNorm::load(groups, c, vb.pp("norm"))?,
                conv2d(c, c, 1, Default::default(), vb.pp("q"))?,
                conv2d(c, c, 1, Default::default(), vb.pp("k"))?,
                conv2d(c, c, 1, Default::default(), vb.pp("v"))?,
                conv2d(c, c, 1, Default::default(), vb.pp("proj_out"))?,
            )
        };
        Ok(Self {
            q,
            k,
            v,
            proj_out,
            norm,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let normed = self.norm.forward(xs)?;
        let q = Convolution.forward_2d(&self.q, &normed)?;
        let k = Convolution.forward_2d(&self.k, &normed)?;
        let v = Convolution.forward_2d(&self.v, &normed)?;
        let (b, c, h, w) = q.dims4()?;
        let q = q.flatten_from(2)?.t()?.unsqueeze(1)?;
        let k = k.flatten_from(2)?.t()?.unsqueeze(1)?;
        let v = v.flatten_from(2)?.t()?.unsqueeze(1)?;
        let out = attention(&q, &k, &v, SCRATCH_BYTES)?;
        let out = out.squeeze(1)?.t()?.reshape((b, c, h, w))?;
        Convolution.forward_2d(&self.proj_out, &out)? + xs
    }
}

// a 3x3, stride 1, padding 1 convolution in row strips: each reads one row past its edges, so the result is the same
fn conv3x3(conv: &Conv2d, xs: &Tensor, scratch: usize) -> Result<Tensor> {
    let (b, c, h, w) = xs.dims4()?;
    let (_, _, kh, kw) = conv.weight().dims4()?;
    let rows = (scratch / (b * c * kh * kw * w * xs.dtype().size_in_bytes())).max(1);
    if rows >= h {
        return Convolution.forward_2d(conv, xs);
    }
    let c_out = conv.weight().dim(0)?;
    let out = Tensor::zeros((b, c_out, h, w), xs.dtype(), xs.device())?;
    for y in (0..h).step_by(rows) {
        let len = rows.min(h - y);
        let above = y.min(1);
        let below = (h - y - len).min(1);
        let strip = xs.narrow(2, y - above, above + len + below)?;
        let strip = Convolution.forward_2d(conv, &strip.contiguous()?)?;
        out.slice_set(&strip.narrow(2, above, len)?.contiguous()?, 2, y)?;
    }
    Ok(out)
}

// A GroupNorm whose groups can run a few at a time; its statistics always cover the whole image.
struct ImageNorm {
    whole: GroupNorm,
    parts: Vec<GroupNorm>,
    part_channels: usize,
}

impl ImageNorm {
    fn load(groups: usize, c: usize, vb: ShardedVarBuilder) -> Result<Self> {
        const EPS: f64 = 1e-6;
        let weight = vb.get(c, "weight")?;
        let bias = vb.get(c, "bias")?;
        let part_groups = groups.div_ceil(NORM_PARTS);
        let part_channels = part_groups * (c / groups);
        let parts = (0..c)
            .step_by(part_channels)
            .map(|at| {
                let len = part_channels.min(c - at);
                let (w, b) = (weight.narrow(0, at, len)?, bias.narrow(0, at, len)?);
                GroupNorm::new(w, b, len, len / (c / groups), EPS)
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            whole: GroupNorm::new(weight, bias, c, groups, EPS)?,
            parts,
            part_channels,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.whole.forward(xs)
    }

    fn forward_silu(&self, xs: &Tensor, scratch: usize) -> Result<Tensor> {
        if xs.elem_count() * DType::F32.size_in_bytes() <= scratch {
            return inference_tensor::nn::ops::silu(&self.whole.forward(xs)?);
        }
        let out = Tensor::zeros(xs.shape(), xs.dtype(), xs.device())?;
        for (i, norm) in self.parts.iter().enumerate() {
            let at = i * self.part_channels;
            let len = self.part_channels.min(xs.dim(1)? - at);
            let part = norm.forward(&xs.narrow(1, at, len)?.contiguous()?)?;
            out.slice_set(&inference_tensor::nn::ops::silu(&part)?, 1, at)?;
        }
        Ok(out)
    }
}

// single-head attention over `(b, 1, n, c)`, a run of queries at a time
fn attention(q: &Tensor, k: &Tensor, v: &Tensor, scratch: usize) -> Result<Tensor> {
    let (b, _, n, c) = q.dims4()?;
    let scale = 1.0 / (c as f64).sqrt();
    let k = k.t()?.contiguous()?;
    let v = v.contiguous()?;
    let rows = (scratch / (b * n * q.dtype().size_in_bytes())).clamp(1, n);
    let parts = (0..n)
        .step_by(rows)
        .map(|at| {
            let q = q.narrow(2, at, rows.min(n - at))?.contiguous()?;
            let attn = (MatMul.matmul(&q, &k)? * scale)?;
            MatMul.matmul(&inference_tensor::nn::ops::softmax_last_dim(&attn)?, &v)
        })
        .collect::<Result<Vec<_>>>()?;
    Tensor::cat(&parts, 2)
}

struct ResnetBlock {
    norm1: ImageNorm,
    conv1: Conv2d,
    norm2: ImageNorm,
    conv2: Conv2d,
    shortcut: Option<Conv2d>,
}

impl ResnetBlock {
    fn load(
        in_c: usize,
        out_c: usize,
        groups: usize,
        is_diffusers: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let cfg3 = Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        let norm1 = ImageNorm::load(groups, in_c, vb.pp("norm1"))?;
        let conv1 = conv2d(in_c, out_c, 3, cfg3, vb.pp("conv1"))?;
        let norm2 = ImageNorm::load(groups, out_c, vb.pp("norm2"))?;
        let conv2 = conv2d(out_c, out_c, 3, cfg3, vb.pp("conv2"))?;
        let shortcut = if in_c != out_c {
            let name = if is_diffusers {
                "conv_shortcut"
            } else {
                "nin_shortcut"
            };
            Some(conv2d(in_c, out_c, 1, Default::default(), vb.pp(name))?)
        } else {
            None
        };
        Ok(Self {
            norm1,
            conv1,
            norm2,
            conv2,
            shortcut,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = self.norm1.forward_silu(xs, SCRATCH_BYTES)?;
        let h = conv3x3(&self.conv1, &h, SCRATCH_BYTES)?;
        let h = self.norm2.forward_silu(&h, SCRATCH_BYTES)?;
        let h = conv3x3(&self.conv2, &h, SCRATCH_BYTES)?;
        let skip = match &self.shortcut {
            Some(s) => Convolution.forward_2d(s, xs)?,
            None => xs.clone(),
        };
        h + skip
    }
}

struct Downsample {
    conv: Conv2d,
}

impl Downsample {
    fn load(c: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let cfg = Conv2dConfig {
            stride: 2,
            ..Default::default()
        };
        let conv = conv2d(c, c, 3, cfg, vb.pp("conv"))?;
        Ok(Self { conv })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = xs.pad_with_zeros(D::Minus1, 0, 1)?;
        let xs = xs.pad_with_zeros(D::Minus2, 0, 1)?;
        Convolution.forward_2d(&self.conv, &xs)
    }
}

struct Upsample {
    conv: Conv2d,
}

impl Upsample {
    fn load(c: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let cfg = Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        let conv = conv2d(c, c, 3, cfg, vb.pp("conv"))?;
        Ok(Self { conv })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (_, _, h, w) = xs.dims4()?;
        let xs = xs.upsample_nearest2d(h * 2, w * 2)?;
        conv3x3(&self.conv, &xs, SCRATCH_BYTES)
    }
}

struct Encoder {
    conv_in: Conv2d,
    down_blocks: Vec<(Vec<ResnetBlock>, Option<Downsample>)>,
    mid_block1: ResnetBlock,
    mid_attn: AttnBlock,
    mid_block2: ResnetBlock,
    norm_out: ImageNorm,
    conv_out: Conv2d,
}

impl Encoder {
    fn load(cfg: &Flux2VaeConfig, is_diffusers: bool, vb: ShardedVarBuilder) -> Result<Self> {
        let cfg3 = Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        let conv_in = conv2d(
            cfg.in_channels,
            cfg.block_out_channels[0],
            3,
            cfg3,
            vb.pp("conv_in"),
        )?;
        let mut down_blocks = Vec::with_capacity(cfg.block_out_channels.len());
        let mut block_in = cfg.block_out_channels[0];
        let num_res = cfg.block_out_channels.len();
        for (i, &block_out) in cfg.block_out_channels.iter().enumerate() {
            let block_vb = if is_diffusers {
                vb.pp(format!("down_blocks.{i}"))
            } else {
                vb.pp(format!("down.{i}"))
            };
            let mut resnets = Vec::with_capacity(cfg.layers_per_block);
            for j in 0..cfg.layers_per_block {
                let res_vb = if is_diffusers {
                    block_vb.pp(format!("resnets.{j}"))
                } else {
                    block_vb.pp(format!("block.{j}"))
                };
                resnets.push(ResnetBlock::load(
                    block_in,
                    block_out,
                    cfg.norm_num_groups,
                    is_diffusers,
                    res_vb,
                )?);
                block_in = block_out;
            }
            let downsample = if i + 1 < num_res {
                let ds_vb = if is_diffusers {
                    block_vb.pp("downsamplers.0")
                } else {
                    block_vb.pp("downsample")
                };
                Some(Downsample::load(block_in, ds_vb)?)
            } else {
                None
            };
            down_blocks.push((resnets, downsample));
        }

        let (mid_block1, mid_attn, mid_block2) = if is_diffusers {
            let mid = vb.pp("mid_block");
            (
                ResnetBlock::load(
                    block_in,
                    block_in,
                    cfg.norm_num_groups,
                    true,
                    mid.pp("resnets.0"),
                )?,
                AttnBlock::load(block_in, cfg.norm_num_groups, true, mid.pp("attentions.0"))?,
                ResnetBlock::load(
                    block_in,
                    block_in,
                    cfg.norm_num_groups,
                    true,
                    mid.pp("resnets.1"),
                )?,
            )
        } else {
            let mid = vb.pp("mid");
            (
                ResnetBlock::load(
                    block_in,
                    block_in,
                    cfg.norm_num_groups,
                    false,
                    mid.pp("block_1"),
                )?,
                AttnBlock::load(block_in, cfg.norm_num_groups, false, mid.pp("attn_1"))?,
                ResnetBlock::load(
                    block_in,
                    block_in,
                    cfg.norm_num_groups,
                    false,
                    mid.pp("block_2"),
                )?,
            )
        };

        let norm_name = if is_diffusers {
            "conv_norm_out"
        } else {
            "norm_out"
        };
        let norm_out = ImageNorm::load(cfg.norm_num_groups, block_in, vb.pp(norm_name))?;
        let conv_out = conv2d(
            block_in,
            2 * cfg.latent_channels,
            3,
            cfg3,
            vb.pp("conv_out"),
        )?;
        Ok(Self {
            conv_in,
            down_blocks,
            mid_block1,
            mid_attn,
            mid_block2,
            norm_out,
            conv_out,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let mut h = Convolution.forward_2d(&self.conv_in, xs)?;
        for (resnets, downsample) in &self.down_blocks {
            for r in resnets {
                h = r.forward(&h)?;
            }
            if let Some(ds) = downsample {
                h = ds.forward(&h)?;
            }
        }
        h = self.mid_block1.forward(&h)?;
        h = self.mid_attn.forward(&h)?;
        h = self.mid_block2.forward(&h)?;
        h = self.norm_out.forward_silu(&h, SCRATCH_BYTES)?;
        conv3x3(&self.conv_out, &h, SCRATCH_BYTES)
    }
}

struct Decoder {
    conv_in: Conv2d,
    mid_block1: ResnetBlock,
    mid_attn: AttnBlock,
    mid_block2: ResnetBlock,
    up_blocks: Vec<(Vec<ResnetBlock>, Option<Upsample>)>,
    norm_out: ImageNorm,
    conv_out: Conv2d,
}

impl Decoder {
    fn load(cfg: &Flux2VaeConfig, is_diffusers: bool, vb: ShardedVarBuilder) -> Result<Self> {
        let cfg3 = Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        let num_res = cfg.block_out_channels.len();
        let mut block_in = cfg.block_out_channels[num_res - 1];
        let conv_in = conv2d(cfg.latent_channels, block_in, 3, cfg3, vb.pp("conv_in"))?;

        let (mid_block1, mid_attn, mid_block2) = if is_diffusers {
            let mid = vb.pp("mid_block");
            (
                ResnetBlock::load(
                    block_in,
                    block_in,
                    cfg.norm_num_groups,
                    true,
                    mid.pp("resnets.0"),
                )?,
                AttnBlock::load(block_in, cfg.norm_num_groups, true, mid.pp("attentions.0"))?,
                ResnetBlock::load(
                    block_in,
                    block_in,
                    cfg.norm_num_groups,
                    true,
                    mid.pp("resnets.1"),
                )?,
            )
        } else {
            let mid = vb.pp("mid");
            (
                ResnetBlock::load(
                    block_in,
                    block_in,
                    cfg.norm_num_groups,
                    false,
                    mid.pp("block_1"),
                )?,
                AttnBlock::load(block_in, cfg.norm_num_groups, false, mid.pp("attn_1"))?,
                ResnetBlock::load(
                    block_in,
                    block_in,
                    cfg.norm_num_groups,
                    false,
                    mid.pp("block_2"),
                )?,
            )
        };

        let mut up_blocks = Vec::with_capacity(num_res);
        let res_per_up = cfg.layers_per_block + 1;
        for (stage, &block_out) in cfg.block_out_channels.iter().rev().enumerate() {
            let block_vb = if is_diffusers {
                vb.pp(format!("up_blocks.{stage}"))
            } else {
                let comfy_idx = num_res - 1 - stage;
                vb.pp(format!("up.{comfy_idx}"))
            };
            let mut resnets = Vec::with_capacity(res_per_up);
            for j in 0..res_per_up {
                let res_vb = if is_diffusers {
                    block_vb.pp(format!("resnets.{j}"))
                } else {
                    block_vb.pp(format!("block.{j}"))
                };
                resnets.push(ResnetBlock::load(
                    block_in,
                    block_out,
                    cfg.norm_num_groups,
                    is_diffusers,
                    res_vb,
                )?);
                block_in = block_out;
            }
            let upsample = if stage + 1 < num_res {
                let us_vb = if is_diffusers {
                    block_vb.pp("upsamplers.0")
                } else {
                    block_vb.pp("upsample")
                };
                Some(Upsample::load(block_in, us_vb)?)
            } else {
                None
            };
            up_blocks.push((resnets, upsample));
        }

        let norm_name = if is_diffusers {
            "conv_norm_out"
        } else {
            "norm_out"
        };
        let norm_out = ImageNorm::load(cfg.norm_num_groups, block_in, vb.pp(norm_name))?;
        let conv_out = conv2d(block_in, cfg.out_channels, 3, cfg3, vb.pp("conv_out"))?;
        Ok(Self {
            conv_in,
            mid_block1,
            mid_attn,
            mid_block2,
            up_blocks,
            norm_out,
            conv_out,
        })
    }

    fn forward(&self, z: &Tensor) -> Result<Tensor> {
        let mut h = Convolution.forward_2d(&self.conv_in, z)?;
        h = self.mid_block1.forward(&h)?;
        h = self.mid_attn.forward(&h)?;
        h = self.mid_block2.forward(&h)?;
        for (resnets, upsample) in &self.up_blocks {
            for r in resnets {
                h = r.forward(&h)?;
            }
            if let Some(us) = upsample {
                h = us.forward(&h)?;
            }
        }
        h = self.norm_out.forward_silu(&h, SCRATCH_BYTES)?;
        conv3x3(&self.conv_out, &h, SCRATCH_BYTES)
    }
}

pub struct Flux2Vae {
    pub config: Flux2VaeConfig,
    encoder: Encoder,
    decoder: Decoder,
    quant_conv: Option<Conv2d>,
    post_quant_conv: Option<Conv2d>,
    bn_mean: Tensor, // [128] F32
    bn_std: Tensor,  // [128] F32
    dtype: DType,
    device: Device,
}

impl Flux2Vae {
    pub fn load(config: Flux2VaeConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let is_diffusers = vb.contains_tensor("decoder.conv_norm_out.weight");
        let dtype = vb.dtype();
        let device = vb.device().clone();

        let encoder = Encoder::load(&config, is_diffusers, vb.pp("encoder"))?;
        let decoder = Decoder::load(&config, is_diffusers, vb.pp("decoder"))?;

        let quant_conv = if config.use_quant_conv {
            let qvb = if vb.contains_tensor("quant_conv.weight") {
                vb.pp("quant_conv")
            } else {
                vb.pp("encoder.quant_conv")
            };
            Some(conv2d(
                2 * config.latent_channels,
                2 * config.latent_channels,
                1,
                Default::default(),
                qvb,
            )?)
        } else {
            None
        };
        let post_quant_conv = if config.use_post_quant_conv {
            let pqvb = if vb.contains_tensor("post_quant_conv.weight") {
                vb.pp("post_quant_conv")
            } else {
                vb.pp("decoder.post_quant_conv")
            };
            Some(conv2d(
                config.latent_channels,
                config.latent_channels,
                1,
                Default::default(),
                pqvb,
            )?)
        } else {
            None
        };

        let packed_dim = config.latent_channels * 4;
        let bn_mean_raw = vb.pp("bn").get_with_hints_dtype(
            packed_dim,
            "running_mean",
            Default::default(),
            DType::F32,
        )?;
        let bn_var_raw = vb.pp("bn").get_with_hints_dtype(
            packed_dim,
            "running_var",
            Default::default(),
            DType::F32,
        )?;
        let bn_std_raw = (bn_var_raw + config.batch_norm_eps)?.sqrt()?;
        // ComfyUI `flux2-vae.safetensors` stores `bn` in `(ae_ch, 2, 2)` order, whereas
        // Diffusers `Ideogram-4.6-dev` stores `bn` in `(2, 2, ae_ch)` packed token order.
        let (bn_mean, bn_std) = if is_diffusers {
            (bn_mean_raw, bn_std_raw)
        } else {
            let ae = config.latent_channels;
            let perm = |t: Tensor| -> Result<Tensor> {
                t.reshape((ae, 2, 2))?
                    .permute((1, 2, 0))?
                    .contiguous()?
                    .reshape((packed_dim,))
            };
            (perm(bn_mean_raw)?, perm(bn_std_raw)?)
        };

        Ok(Self {
            config,
            encoder,
            decoder,
            quant_conv,
            post_quant_conv,
            bn_mean,
            bn_std,
            dtype,
            device,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Denormalizes packed `[B, grid_h * grid_w, 128]` latents with `bn`, unpatches 2x2 -> `[B, 32, grid_h*2, grid_w*2]`,
    /// and decodes to RGB `[B, 3, H, W]` in `[-1, 1]` (F32).
    pub fn decode_packed(&self, latents: &Tensor, grid_h: usize, grid_w: usize) -> Result<Tensor> {
        let (b, _, packed_dim) = latents.dims3()?;
        let patch = 2usize;
        let ae_ch = packed_dim / (patch * patch);
        let z = latents.to_device(&self.device)?.to_dtype(DType::F32)?;
        let mean = self.bn_mean.reshape((1, 1, packed_dim))?;
        let std = self.bn_std.reshape((1, 1, packed_dim))?;
        let z = z.broadcast_mul(&std)?.broadcast_add(&mean)?;
        let z = z
            .reshape((b, grid_h, grid_w, patch, patch, ae_ch))?
            .permute((0, 5, 1, 3, 2, 4))?
            .contiguous()?
            .reshape((b, ae_ch, grid_h * patch, grid_w * patch))?
            .to_dtype(self.dtype)?;
        let z = match &self.post_quant_conv {
            Some(c) => Convolution.forward_2d(c, &z)?,
            None => z,
        };
        // tiles each normalize by their own statistics, which shifts colors between them
        match self.decoder.forward(&z) {
            Err(e) if is_out_of_memory(&e) => {
                tracing::warn!(
                    "The image does not fit in memory whole; decoding tiles, whose colors can differ."
                );
                self.decode_tiled(&z)
            }
            decoded => decoded?.to_dtype(DType::F32),
        }
    }

    /// Decodes overlapping 64x64-latent tiles and blends their edges, for images too large to decode whole.
    fn decode_tiled(&self, z: &Tensor) -> Result<Tensor> {
        const TILE_LATENT: usize = 64;
        const OVERLAP_LATENT: usize = 8;
        let (b, _, lh, lw) = z.dims4()?;
        if lh <= TILE_LATENT && lw <= TILE_LATENT {
            return self.decoder.forward(z)?.to_dtype(DType::F32);
        }

        let sf = self.config.scale_factor();
        let out_h = lh * sf;
        let out_w = lw * sf;
        let stride = TILE_LATENT - OVERLAP_LATENT;
        let c_out = self.config.out_channels;

        let mut ys = Vec::new();
        let mut y = 0usize;
        while y < lh {
            let y0 = y.min(lh.saturating_sub(TILE_LATENT));
            ys.push(y0);
            if y0 + TILE_LATENT >= lh {
                break;
            }
            y += stride;
        }
        let mut xs = Vec::new();
        let mut x = 0usize;
        while x < lw {
            let x0 = x.min(lw.saturating_sub(TILE_LATENT));
            xs.push(x0);
            if x0 + TILE_LATENT >= lw {
                break;
            }
            x += stride;
        }

        let mut acc = Tensor::zeros((b, c_out, out_h, out_w), DType::F32, &self.device)?;
        let mut wsum = Tensor::zeros((1, 1, out_h, out_w), DType::F32, &self.device)?;

        let overlap_px = OVERLAP_LATENT * sf;
        for (yi, &y0) in ys.iter().enumerate() {
            let th = TILE_LATENT.min(lh - y0);
            let py0 = y0 * sf;
            let pth = th * sf;
            let has_top = yi > 0;
            let has_bot = yi + 1 < ys.len();
            let wy_vec: Vec<f32> = (0..pth)
                .map(|dy| {
                    let mut w = 1.0f32;
                    if has_top && dy < overlap_px {
                        w = w.min((dy + 1) as f32 / (overlap_px + 1) as f32);
                    }
                    if has_bot && dy >= pth.saturating_sub(overlap_px) {
                        w = w.min((pth - dy) as f32 / (overlap_px + 1) as f32);
                    }
                    w
                })
                .collect();
            let wy_t = Tensor::from_vec(wy_vec, (1, 1, pth, 1), &self.device)?;

            for (xi, &x0) in xs.iter().enumerate() {
                let tw = TILE_LATENT.min(lw - x0);
                let px0 = x0 * sf;
                let ptw = tw * sf;
                let has_left = xi > 0;
                let has_right = xi + 1 < xs.len();
                let wx_vec: Vec<f32> = (0..ptw)
                    .map(|dx| {
                        let mut w = 1.0f32;
                        if has_left && dx < overlap_px {
                            w = w.min((dx + 1) as f32 / (overlap_px + 1) as f32);
                        }
                        if has_right && dx >= ptw.saturating_sub(overlap_px) {
                            w = w.min((ptw - dx) as f32 / (overlap_px + 1) as f32);
                        }
                        w
                    })
                    .collect();
                let wx_t = Tensor::from_vec(wx_vec, (1, 1, 1, ptw), &self.device)?;
                let w_tile = wy_t.broadcast_mul(&wx_t)?;

                let tile = z.narrow(2, y0, th)?.narrow(3, x0, tw)?.contiguous()?;
                let dec = self.decoder.forward(&tile)?.to_dtype(DType::F32)?;
                let weighted = dec.broadcast_mul(&w_tile)?;

                let pad_top = py0;
                let pad_bot = out_h - py0 - pth;
                let pad_left = px0;
                let pad_right = out_w - px0 - ptw;

                let weighted_full = weighted
                    .pad_with_zeros(2, pad_top, pad_bot)?
                    .pad_with_zeros(3, pad_left, pad_right)?;
                let w_full = w_tile
                    .pad_with_zeros(2, pad_top, pad_bot)?
                    .pad_with_zeros(3, pad_left, pad_right)?;

                acc = (acc + weighted_full)?;
                wsum = (wsum + w_full)?;
            }
        }

        acc.broadcast_div(&wsum)
    }

    /// Encodes a preprocessed reference image `[1, 3, H, W]` in `[-1, 1]` into BN-normalized
    /// 4x4-patchified reference tokens `[grid_h * grid_w, 512]` (F32) and `(grid_h, grid_w)`.
    pub fn encode_reference(&self, pixel_values: &Tensor) -> Result<(Tensor, (usize, usize))> {
        let h = self.encoder.forward(&pixel_values.to_dtype(self.dtype)?)?;
        let moments = match &self.quant_conv {
            Some(c) => Convolution.forward_2d(c, &h)?,
            None => h,
        };
        let ae_ch = self.config.latent_channels;
        // Mode of diagonal Gaussian = mean (first `ae_ch` channels)
        let z = moments.narrow(1, 0, ae_ch)?.to_dtype(DType::F32)?;
        let (_, _, latent_h, latent_w) = z.dims4()?;

        let patch = 2usize;
        let shift = self
            .bn_mean
            .reshape((patch, patch, ae_ch))?
            .permute((2, 0, 1))?
            .contiguous()?
            .unsqueeze(0)?;
        let scale = self
            .bn_std
            .reshape((patch, patch, ae_ch))?
            .permute((2, 0, 1))?
            .contiguous()?
            .unsqueeze(0)?;
        let th = latent_h / patch;
        let tw = latent_w / patch;
        let shift = shift.repeat((1, 1, th, tw))?;
        let scale = scale.repeat((1, 1, th, tw))?;
        let z = z.broadcast_sub(&shift)?.broadcast_div(&scale)?;

        let ref_patch = 4usize;
        let grid_h = latent_h / ref_patch;
        let grid_w = latent_w / ref_patch;
        let ref_dim = ae_ch * ref_patch * ref_patch;
        let tokens = z
            .reshape((1, ae_ch, grid_h, ref_patch, grid_w, ref_patch))?
            .permute((0, 2, 4, 3, 5, 1))?
            .contiguous()?
            .reshape((grid_h * grid_w, ref_dim))?;
        Ok((tokens, (grid_h, grid_w)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inference_quant::ShardedSafeTensors;
    use std::collections::HashMap;

    fn bits(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1().unwrap()
    }

    fn close(a: &Tensor, b: &Tensor) {
        assert_eq!(a.dims(), b.dims());
        for (x, y) in bits(a).iter().zip(bits(b)) {
            assert!((x - y).abs() < 1e-5, "{x} vs {y}");
        }
    }

    #[test]
    fn split_operations_match_whole_ones() {
        let dev = Device::Cpu;
        let (c, h, w) = (24, 11, 7);
        let xs = Tensor::randn(0.5f32, 2.0, (1, c, h, w), &dev).unwrap();

        let weight = Tensor::randn(0f32, 1.0, (5, c, 3, 3), &dev).unwrap();
        let bias = Tensor::randn(0f32, 1.0, 5, &dev).unwrap();
        let cfg = Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        let conv = Conv2d::new(weight, Some(bias), cfg);
        let whole = conv3x3(&conv, &xs, usize::MAX).unwrap();
        let row = c * 9 * w * 4;
        for rows in [1, 2, 4, 10] {
            close(&conv3x3(&conv, &xs, rows * row).unwrap(), &whole);
        }

        // 12 groups split 2 at a time
        let norm_weights = [("weight", 1f32), ("bias", 0.3)]
            .map(|(n, at)| (n.to_string(), Tensor::randn(at, 0.5, c, &dev).unwrap()));
        let vb = ShardedSafeTensors::wrap(HashMap::from(norm_weights), DType::F32, dev.clone());
        let norm = ImageNorm::load(12, c, vb).unwrap();
        assert_eq!(norm.parts.len(), 6);
        let whole = norm.forward_silu(&xs, usize::MAX).unwrap();
        close(&norm.forward_silu(&xs, 0).unwrap(), &whole);

        let qkv = [0; 3].map(|_| Tensor::randn(0f32, 1.0, (1, 1, h * w, c), &dev).unwrap());
        let whole = attention(&qkv[0], &qkv[1], &qkv[2], usize::MAX).unwrap();
        for rows in [1, 10] {
            let split = attention(&qkv[0], &qkv[1], &qkv[2], rows * h * w * 4).unwrap();
            close(&split, &whole);
        }
    }
}
