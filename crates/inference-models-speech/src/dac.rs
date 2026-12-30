//! Implementation of the Descript Audio Codec (DAC) model
//!
//! See: [Descript Audio Codec](https://github.com/descriptinc/descript-audio-codec)
//!
use inference_quant::Convolution;
use inference_tensor::nn::{
    Conv1d, Conv1dConfig, ConvTranspose1d, ConvTranspose1dConfig, VarBuilder,
};
use inference_tensor::{D, IndexOp, Result, Tensor};

use crate::weight_norm::{
    Snake1d, conv_transpose1d, conv_transpose1d_weight_norm, conv1d, conv1d_weight_norm,
};

// DAC's Snake guards a zero alpha
const SNAKE_EPS: f64 = 1e-9;
pub(crate) const DILATIONS: [usize; 3] = [1, 3, 9];

pub(crate) fn snake(channels: usize, vb: VarBuilder) -> Result<Snake1d> {
    Snake1d::new(vb.get((1, channels, 1), "alpha")?, SNAKE_EPS)
}

/// How a checkpoint names the parts and keeps the convolutions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Layout {
    /// `descript-audio-codec`: parts by their position, weight-normed convolutions.
    Descript,
    /// transformers' `DacModel`: named parts, plain convolutions.
    Transformers,
    /// `stable-audio-tools`' Oobleck: Descript's order with SnakeBeta, a last block that keeps its width and no bias on the
    /// last convolution.
    Oobleck,
    /// diffusers' MiniMax-Music3 vocoder: transformers' names inside a block and others outside, weight-normed convolutions.
    Diffusers,
}

impl Layout {
    fn conv(
        self,
        in_c: usize,
        out_c: usize,
        kernel: usize,
        cfg: Conv1dConfig,
        vb: VarBuilder,
    ) -> Result<Conv1d> {
        match self {
            Self::Descript | Self::Oobleck | Self::Diffusers => {
                conv1d_weight_norm(in_c, out_c, kernel, true, cfg, vb)
            }
            Self::Transformers => conv1d(in_c, out_c, kernel, cfg, vb),
        }
    }

    fn conv_transpose(
        self,
        in_c: usize,
        out_c: usize,
        kernel: usize,
        cfg: ConvTranspose1dConfig,
        vb: VarBuilder,
    ) -> Result<ConvTranspose1d> {
        match self {
            Self::Descript | Self::Oobleck | Self::Diffusers => {
                conv_transpose1d_weight_norm(in_c, out_c, kernel, true, cfg, vb)
            }
            Self::Transformers => conv_transpose1d(in_c, out_c, kernel, cfg, vb),
        }
    }

    fn last_conv(
        self,
        in_c: usize,
        out_c: usize,
        kernel: usize,
        cfg: Conv1dConfig,
        vb: VarBuilder,
    ) -> Result<Conv1d> {
        match self {
            Self::Oobleck => conv1d_weight_norm(in_c, out_c, kernel, false, cfg, vb),
            _ => self.conv(in_c, out_c, kernel, cfg, vb),
        }
    }

    fn snake(self, channels: usize, vb: VarBuilder) -> Result<Snake1d> {
        match self {
            Self::Oobleck => {
                Snake1d::of_logs(&vb.get(channels, "alpha")?, &vb.get(channels, "beta")?)
            }
            _ => snake(channels, vb),
        }
    }

    // a residual unit's activations and convolutions, in order
    fn unit(self) -> [&'static str; 4] {
        match self {
            Self::Descript => ["block.0", "block.1", "block.2", "block.3"],
            Self::Transformers | Self::Diffusers => ["snake1", "conv1", "snake2", "conv2"],
            Self::Oobleck => ["layers.0", "layers.1", "layers.2", "layers.3"],
        }
    }

    // a decoder block's activation, upsampling and residual units
    fn decoder_block(self) -> [&'static str; 5] {
        match self {
            Self::Descript => ["block.0", "block.1", "block.2", "block.3", "block.4"],
            Self::Transformers | Self::Diffusers => {
                ["snake1", "conv_t1", "res_unit1", "res_unit2", "res_unit3"]
            }
            Self::Oobleck => ["layers.0", "layers.1", "layers.2", "layers.3", "layers.4"],
        }
    }

    // a coder's first convolution, blocks, activation and last convolution
    fn coder(self, blocks: usize) -> (String, Vec<String>, String, String) {
        match self {
            Self::Descript | Self::Oobleck => (
                "0".to_string(),
                (1..=blocks).map(|i| i.to_string()).collect(),
                (blocks + 1).to_string(),
                (blocks + 2).to_string(),
            ),
            Self::Transformers => (
                "conv1".to_string(),
                (0..blocks).map(|i| format!("block.{i}")).collect(),
                "snake1".to_string(),
                "conv2".to_string(),
            ),
            Self::Diffusers => (
                "conv_in".to_string(),
                (0..blocks).map(|i| format!("blocks.{i}")).collect(),
                "snake_out".to_string(),
                "conv_out".to_string(),
            ),
        }
    }
}

#[derive(inference_json::FromJson, Debug, Clone)]
pub struct Config {
    pub num_codebooks: usize,
    pub codebook_size: usize,
    pub latent_dim: usize,
}

impl Config {
    pub fn dia() -> Self {
        Self {
            num_codebooks: 9,
            codebook_size: 1024,
            latent_dim: 1024,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ResidualUnit {
    snake1: Snake1d,
    conv1: Conv1d,
    snake2: Snake1d,
    conv2: Conv1d,
}

impl ResidualUnit {
    pub fn new(dim: usize, dilation: usize, layout: Layout, vb: VarBuilder) -> Result<Self> {
        let pad = ((7 - 1) * dilation) / 2;
        let [act1, first, act2, second] = layout.unit();
        let snake1 = layout.snake(dim, vb.pp(act1))?;
        let cfg1 = Conv1dConfig {
            dilation,
            padding: pad,
            ..Default::default()
        };
        let conv1 = layout.conv(dim, dim, 7, cfg1, vb.pp(first))?;
        let snake2 = layout.snake(dim, vb.pp(act2))?;
        let conv2 = layout.conv(dim, dim, 1, Default::default(), vb.pp(second))?;
        Ok(Self {
            snake1,
            conv1,
            snake2,
            conv2,
        })
    }
}

impl inference_tensor::Module for ResidualUnit {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let mut ys = self.snake1.forward(xs)?;
        ys = Convolution.forward_1d(&self.conv1, &ys)?;
        ys = self.snake2.forward(&ys)?;
        ys = Convolution.forward_1d(&self.conv2, &ys)?;
        let pad = (xs.dim(D::Minus1)? - ys.dim(D::Minus1)?) / 2;
        if pad > 0 {
            &ys + xs.narrow(D::Minus1, pad, ys.dim(D::Minus1)?)
        } else {
            ys + xs
        }
    }
}

fn units(dim: usize, names: &[&str], layout: Layout, vb: &VarBuilder) -> Result<Vec<ResidualUnit>> {
    DILATIONS
        .iter()
        .zip(names)
        .map(|(&dilation, name)| ResidualUnit::new(dim, dilation, layout, vb.pp(name)))
        .collect()
}

#[derive(Debug, Clone)]
pub struct DecoderBlock {
    snake1: Snake1d,
    conv_tr1: ConvTranspose1d,
    units: Vec<ResidualUnit>,
}

impl DecoderBlock {
    fn new(
        in_dim: usize,
        out_dim: usize,
        stride: usize,
        shape: &DecoderShape<'_>,
        vb: VarBuilder,
    ) -> Result<Self> {
        let [act, upsample, residual @ ..] = shape.layout.decoder_block();
        let cfg = ConvTranspose1dConfig {
            stride,
            padding: stride.div_ceil(2),
            output_padding: if shape.whole_odd_strides {
                stride % 2
            } else {
                0
            },
            ..Default::default()
        };
        Ok(Self {
            snake1: shape.layout.snake(in_dim, vb.pp(act))?,
            conv_tr1: shape.layout.conv_transpose(
                in_dim,
                out_dim,
                2 * stride,
                cfg,
                vb.pp(upsample),
            )?,
            units: units(out_dim, &residual, shape.layout, &vb)?,
        })
    }
}

impl inference_tensor::nn::Module for DecoderBlock {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let mut xs = xs.apply(&self.snake1)?.apply(&self.conv_tr1)?;
        for unit in &self.units {
            xs = xs.apply(unit)?;
        }
        Ok(xs)
    }
}

pub struct DecoderShape<'a> {
    pub in_c: usize,
    pub out_c: usize,
    /// The first block's width; each block halves it.
    pub channels: usize,
    pub rates: &'a [usize],
    pub layout: Layout,
    /// Pads an odd stride's upsampling to a whole `stride` samples per step (Higgs Audio).
    pub whole_odd_strides: bool,
}

#[derive(Debug, Clone)]
pub struct Decoder {
    conv1: Conv1d,
    blocks: Vec<DecoderBlock>,
    snake1: Snake1d,
    conv2: Conv1d,
}

impl Decoder {
    pub fn new(shape: &DecoderShape<'_>, vb: VarBuilder) -> Result<Self> {
        let layout = shape.layout;
        let cfg1 = Conv1dConfig {
            padding: 3,
            ..Default::default()
        };
        let mut channels = shape.channels;
        let (first, block_names, act, last) = layout.coder(shape.rates.len());
        let conv1 = layout.conv(shape.in_c, channels, 7, cfg1, vb.pp(first))?;
        let mut blocks = Vec::with_capacity(shape.rates.len());
        for (i, (name, stride)) in block_names.iter().zip(shape.rates).enumerate() {
            let keeps_width = layout == Layout::Oobleck && i + 1 == shape.rates.len();
            let out = if keeps_width { channels } else { channels / 2 };
            let block = DecoderBlock::new(channels, out, *stride, shape, vb.pp(name))?;
            channels = out;
            blocks.push(block)
        }
        let snake1 = layout.snake(channels, vb.pp(act))?;
        let conv2 = layout.last_conv(channels, shape.out_c, 7, cfg1, vb.pp(last))?;
        Ok(Self {
            conv1,
            blocks,
            snake1,
            conv2,
        })
    }
}

impl inference_tensor::Module for Decoder {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let mut xs = Convolution.forward_1d(&self.conv1, xs)?;
        for block in self.blocks.iter() {
            xs = xs.apply(block)?
        }
        xs = self.snake1.forward(&xs)?;
        Convolution.forward_1d(&self.conv2, &xs)
    }
}

struct EncoderBlock {
    units: Vec<ResidualUnit>,
    snake1: Snake1d,
    conv1: Conv1d,
}

/// Samples to frames, as transformers' `DacModel` keeps it.
pub struct Encoder {
    conv1: Conv1d,
    blocks: Vec<EncoderBlock>,
    snake1: Snake1d,
    conv2: Conv1d,
    rates: Vec<usize>,
}

impl Encoder {
    /// `channels` wide at first, doubled by each of `rates`, `out_c` at the end.
    pub fn new(channels: usize, rates: &[usize], out_c: usize, vb: VarBuilder) -> Result<Self> {
        let layout = Layout::Transformers;
        let padded = |padding| Conv1dConfig {
            padding,
            ..Default::default()
        };
        let mut width = channels;
        let blocks = rates
            .iter()
            .enumerate()
            .map(|(i, &stride)| {
                let vb = vb.pp("block").pp(i);
                let down = Conv1dConfig {
                    stride,
                    ..padded(stride.div_ceil(2))
                };
                let block = EncoderBlock {
                    units: units(width, &["res_unit1", "res_unit2", "res_unit3"], layout, &vb)?,
                    snake1: snake(width, vb.pp("snake1"))?,
                    conv1: layout.conv(width, 2 * width, 2 * stride, down, vb.pp("conv1"))?,
                };
                width *= 2;
                Ok(block)
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            conv1: layout.conv(1, channels, 7, padded(3), vb.pp("conv1"))?,
            blocks,
            snake1: snake(width, vb.pp("snake1"))?,
            conv2: layout.conv(width, out_c, 3, padded(1), vb.pp("conv2"))?,
            rates: rates.to_vec(),
        })
    }

    /// The frames `samples` come out as.
    pub fn frames(&self, samples: usize) -> usize {
        self.rates.iter().fold(samples, |len, &stride| {
            (len + 2 * stride.div_ceil(2)).saturating_sub(2 * stride) / stride + 1
        })
    }
}

impl inference_tensor::Module for Encoder {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let mut xs = Convolution.forward_1d(&self.conv1, xs)?;
        for block in &self.blocks {
            for unit in &block.units {
                xs = xs.apply(unit)?;
            }
            xs = Convolution.forward_1d(&block.conv1, &xs.apply(&block.snake1)?)?;
        }
        Convolution.forward_1d(&self.conv2, &xs.apply(&self.snake1)?)
    }
}

#[derive(Clone, Debug)]
pub struct VectorQuantizer {
    out_proj: Conv1d,
    codebook: inference_tensor::nn::Embedding,
}

impl VectorQuantizer {
    pub fn new(in_dim: usize, cb_size: usize, cb_dim: usize, vb: VarBuilder) -> Result<Self> {
        let out_proj = conv1d_weight_norm(
            cb_dim,
            in_dim,
            1,
            true,
            Default::default(),
            vb.pp("out_proj"),
        )?;
        let codebook = inference_tensor::nn::embedding(cb_size, cb_dim, vb.pp("codebook"))?;
        Ok(Self { out_proj, codebook })
    }

    pub fn embed_code(&self, embed_id: &Tensor) -> Result<Tensor> {
        embed_id.apply(&self.codebook)
    }

    pub fn decode_code(&self, embed_id: &Tensor) -> Result<Tensor> {
        self.embed_code(embed_id)?.transpose(1, 2)
    }
}

#[derive(Clone, Debug)]
pub struct ResidualVectorQuantizer {
    quantizers: Vec<VectorQuantizer>,
}

impl ResidualVectorQuantizer {
    pub fn new(
        input_dim: usize,
        n_codebooks: usize,
        cb_size: usize,
        cb_dim: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let vb = &vb.pp("quantizers");
        let quantizers = (0..n_codebooks)
            .map(|i| VectorQuantizer::new(input_dim, cb_size, cb_dim, vb.pp(i)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { quantizers })
    }

    #[allow(clippy::wrong_self_convention)]
    pub fn from_codes(&self, codes: &Tensor) -> Result<Tensor> {
        let mut sum = None;
        for (idx, quantizer) in self.quantizers.iter().enumerate() {
            let z_p_i = quantizer.decode_code(&codes.i((.., idx))?)?;
            let z_q_i = z_p_i.apply(&quantizer.out_proj)?;
            let s = match sum {
                None => z_q_i,
                Some(s) => (s + z_q_i)?,
            };
            sum = Some(s)
        }
        match sum {
            Some(s) => Ok(s),
            None => inference_tensor::bail!("empty codebooks"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Model {
    // pub encoder: Encoder,
    pub quantizer: ResidualVectorQuantizer,
    pub decoder: Decoder,
}

impl Model {
    pub fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        // let encoder = Encoder::new(64, &[2, 4, 8, 8], cfg.latent_dim, vb.pp("encoder").pp("model"))?;
        let quantizer = ResidualVectorQuantizer::new(
            cfg.latent_dim,
            cfg.num_codebooks,
            cfg.codebook_size,
            8,
            vb.pp("quantizer"),
        )?;
        let shape = DecoderShape {
            in_c: cfg.latent_dim,
            out_c: 1,
            channels: 1536,
            rates: &[8, 8, 4, 2],
            layout: Layout::Descript,
            whole_odd_strides: false,
        };
        let decoder = Decoder::new(&shape, vb.pp("decoder").pp("model"))?;
        Ok(Self {
            // encoder,
            decoder,
            quantizer,
        })
    }

    pub fn decode_codes(&self, audio_codes: &Tensor) -> Result<Tensor> {
        let audio_values = self.quantizer.from_codes(audio_codes)?;
        audio_values.apply(&self.decoder)
    }
}
