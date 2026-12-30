//! AudioVAE V2: the Descript codec's halves made causal and depthwise, a normal latent between them in place of codes. It
//! hears 16 kHz and speaks 48 kHz.

use std::collections::HashMap;
use std::path::Path;

use inference_tensor::nn::{Conv1dConfig, ConvTranspose1dConfig, Module, VarBuilder};
use inference_tensor::pickle::PthTensors;
use inference_tensor::{DType, Device, Result, Tensor};

use super::config::VaeConfig;
use crate::dac::{DILATIONS, snake};
use crate::mimi::{CausalConv, CausalTransConv};
use crate::weight_norm::{Snake1d, conv_transpose1d_weight_norm, conv1d_weight_norm};

const STATE_DICT: &str = "state_dict";
const KERNEL: usize = 7;
const MEAN_KERNEL: usize = 3;
// latents decoded at once, four seconds: the widest layers hold 32 channels at 48 kHz
const DECODED: usize = 100;

// what each convolution keeps of the steps before the next ones
#[derive(Default)]
pub(crate) struct Pasts {
    kept: Vec<Option<Tensor>>,
    at: usize,
}

impl Pasts {
    /// Before the layers run again, over the steps after.
    pub(crate) fn rewind(&mut self) {
        self.at = 0;
    }

    pub(crate) fn next(&mut self) -> &mut Option<Tensor> {
        if self.at == self.kept.len() {
            self.kept.push(None);
        }
        self.at += 1;
        &mut self.kept[self.at - 1]
    }
}

fn conv(
    in_c: usize,
    out_c: usize,
    kernel: usize,
    config: Conv1dConfig,
    vb: VarBuilder,
) -> Result<CausalConv> {
    CausalConv::of(&conv1d_weight_norm(in_c, out_c, kernel, true, config, vb)?)
}

fn plain(in_c: usize, out_c: usize, kernel: usize, vb: VarBuilder) -> Result<CausalConv> {
    conv(in_c, out_c, kernel, Conv1dConfig::default(), vb)
}

pub(crate) struct Unit {
    pub(crate) act1: Snake1d,
    pub(crate) conv1: CausalConv,
    pub(crate) act2: Snake1d,
    pub(crate) conv2: CausalConv,
}

impl Unit {
    fn new(dim: usize, dilation: usize, vb: &VarBuilder) -> Result<Self> {
        let each = Conv1dConfig {
            dilation,
            groups: dim,
            ..Default::default()
        };
        Ok(Self {
            act1: snake(dim, vb.pp(0))?,
            conv1: conv(dim, dim, KERNEL, each, vb.pp(1))?,
            act2: snake(dim, vb.pp(2))?,
            conv2: plain(dim, dim, 1, vb.pp(3))?,
        })
    }

    pub(crate) fn step(&self, xs: &Tensor, pasts: &mut Pasts) -> Result<Tensor> {
        let ys = self.conv1.step(&self.act1.forward(xs)?, pasts.next())?;
        xs + self.conv2.step(&self.act2.forward(&ys)?, pasts.next())?
    }
}

fn units(dim: usize, first: usize, vb: &VarBuilder) -> Result<Vec<Unit>> {
    DILATIONS
        .iter()
        .zip(first..)
        .map(|(&dilation, at)| Unit::new(dim, dilation, &vb.pp(at).pp("block")))
        .collect()
}

struct Downsample {
    units: Vec<Unit>,
    act: Snake1d,
    conv: CausalConv,
}

struct Encoder {
    first: CausalConv,
    blocks: Vec<Downsample>,
    mean: CausalConv,
}

impl Encoder {
    fn new(cfg: &VaeConfig, vb: &VarBuilder) -> Result<Self> {
        let blocks = vb.pp("block");
        let mut width = cfg.encoder_dim;
        let first = plain(1, width, KERNEL, blocks.pp(0))?;
        let mut down = Vec::with_capacity(cfg.encoder_rates.len());
        for (i, &stride) in cfg.encoder_rates.iter().enumerate() {
            let vb = blocks.pp(i + 1).pp("block");
            let config = Conv1dConfig {
                stride,
                ..Default::default()
            };
            down.push(Downsample {
                units: units(width, 0, &vb)?,
                act: snake(width, vb.pp(3))?,
                conv: conv(width, 2 * width, 2 * stride, config, vb.pp(4))?,
            });
            width *= 2;
        }
        Ok(Self {
            first,
            blocks: down,
            mean: plain(width, cfg.latent_dim, MEAN_KERNEL, vb.pp("fc_mu"))?,
        })
    }
}

struct Upsample {
    // (1, channels, 1), learned for the rate spoken at
    scale: Tensor,
    bias: Tensor,
    act: Snake1d,
    conv: CausalTransConv,
    units: Vec<Unit>,
}

struct Decoder {
    // each latent's own, then across them
    first: [CausalConv; 2],
    blocks: Vec<Upsample>,
    act: Snake1d,
    last: CausalConv,
}

impl Decoder {
    fn new(cfg: &VaeConfig, vb: &VarBuilder) -> Result<Self> {
        let (model, rates) = (vb.pp("model"), vb.pp("sr_cond_model"));
        let latent = cfg.latent_dim;
        let each = Conv1dConfig {
            groups: latent,
            ..Default::default()
        };
        // `torch.bucketize`
        let boundaries = &cfg.sr_bin_boundaries;
        let bucket = boundaries
            .iter()
            .filter(|&&b| b < cfg.out_sample_rate)
            .count();
        let mut width = cfg.decoder_dim;
        let first = [
            conv(latent, latent, KERNEL, each, model.pp(0))?,
            plain(latent, width, 1, model.pp(1))?,
        ];
        let mut blocks = Vec::with_capacity(cfg.decoder_rates.len());
        for (i, &stride) in cfg.decoder_rates.iter().enumerate() {
            let (vb, rates) = (model.pp(i + 2).pp("block"), rates.pp(i + 2));
            let of_rate = |name: &str| {
                rates
                    .pp(name)
                    .get((boundaries.len() + 1, width), "weight")?
                    .get(bucket)?
                    .reshape((1, width, 1))
            };
            let config = ConvTranspose1dConfig {
                stride,
                ..Default::default()
            };
            blocks.push(Upsample {
                scale: of_rate("scale_embed")?,
                bias: of_rate("bias_embed")?,
                act: snake(width, vb.pp(0))?,
                conv: CausalTransConv::of(&conv_transpose1d_weight_norm(
                    width,
                    width / 2,
                    2 * stride,
                    true,
                    config,
                    vb.pp(1),
                )?)?,
                units: units(width / 2, 2, &vb)?,
            });
            width /= 2;
        }
        let after = cfg.decoder_rates.len() + 2;
        Ok(Self {
            first,
            blocks,
            act: snake(width, model.pp(after))?,
            last: plain(width, 1, KERNEL, model.pp(after + 1))?,
        })
    }

    fn step(&self, latents: &Tensor, pasts: &mut Pasts) -> Result<Tensor> {
        pasts.rewind();
        let mut xs = latents.clone();
        for conv in &self.first {
            xs = conv.step(&xs, pasts.next())?;
        }
        for block in &self.blocks {
            xs = xs.broadcast_mul(&block.scale)?.broadcast_add(&block.bias)?;
            xs = block.conv.step(&block.act.forward(&xs)?, pasts.next())?;
            for unit in &block.units {
                xs = unit.step(&xs, pasts)?;
            }
        }
        self.last
            .step(&self.act.forward(&xs)?, pasts.next())?
            .tanh()
    }
}

pub struct AudioVae {
    encoder: Encoder,
    decoder: Decoder,
    device: Device,
    /// The rate it hears.
    pub heard_rate: usize,
    /// The rate it speaks.
    pub spoken_rate: usize,
    /// Samples heard in a latent.
    pub hop: usize,
}

impl AudioVae {
    pub fn load(path: &Path, cfg: &VaeConfig, device: &Device) -> Result<Self> {
        // either the weights alone or a training checkpoint around them
        let nested = PthTensors::new(path, Some(STATE_DICT));
        let file = match nested {
            Ok(file) if !file.tensor_infos().is_empty() => file,
            _ => PthTensors::new(path, None)?,
        };
        let tensors = file
            .tensor_infos()
            .keys()
            .filter_map(|name| Some((name.clone(), file.get(name).transpose()?)))
            .map(|(name, tensor)| Ok((name, tensor?)))
            .collect::<Result<HashMap<_, _>>>()?;
        let vb = VarBuilder::from_tensors(tensors, DType::F32, device);
        Ok(Self {
            encoder: Encoder::new(cfg, &vb.pp("encoder"))?,
            decoder: Decoder::new(cfg, &vb.pp("decoder"))?,
            device: device.clone(),
            heard_rate: cfg.sample_rate,
            spoken_rate: cfg.out_sample_rate,
            hop: cfg.encoder_rates.iter().product(),
        })
    }

    /// The latents `(1, width, steps)` of samples that fill whole steps.
    pub fn encode(&self, samples: &[f32]) -> Result<Tensor> {
        let encoder = &self.encoder;
        let xs = Tensor::from_slice(samples, (1, 1, samples.len()), &self.device)?;
        let mut xs = encoder.first.forward(&xs)?;
        for block in &encoder.blocks {
            for unit in &block.units {
                xs = unit.step(&xs, &mut Pasts::default())?;
            }
            xs = block.conv.forward(&block.act.forward(&xs)?)?;
        }
        encoder.mean.forward(&xs)
    }

    /// The samples of latents `(1, width, steps)`.
    pub fn decode(&self, latents: &Tensor) -> Result<Vec<f32>> {
        let latents = latents.to_dtype(DType::F32)?;
        let steps = latents.dim(2)?;
        let mut pasts = Pasts::default();
        let mut samples = Vec::new();
        for start in (0..steps).step_by(DECODED) {
            let some = latents.narrow(2, start, DECODED.min(steps - start))?;
            let spoken = self.decoder.step(&some.contiguous()?, &mut pasts)?;
            samples.extend(spoken.flatten_all()?.to_vec1::<f32>()?);
        }
        Ok(samples)
    }
}
