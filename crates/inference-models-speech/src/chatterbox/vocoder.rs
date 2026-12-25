//! HiFTNet, S3Gen's vocoder: harmonics of the pitch it hears in the mels, shaped by a HiFi-GAN into short spectra.

use inference_tensor::nn::ops::leaky_relu;
use inference_tensor::nn::{
    Conv1d, Conv1dConfig, ConvTranspose1d, ConvTranspose1dConfig, Linear, Module, VarBuilder,
    linear,
};
use inference_tensor::{Result, Tensor};
use rayon::prelude::*;

use super::{Draw, Noise, SAMPLE_RATE};
use crate::kokoro::dsp::{istft, stft_parts};
use crate::weight_norm::{
    Snake1d, conv_transpose1d, conv_transpose1d_weight_norm, conv1d, conv1d_weight_norm,
};

const N_FFT: usize = 16;
const HOP: usize = 4;
const RATES: [usize; 3] = [8, 5, 3];
/// Samples a mel frame is spoken in.
pub const FRAME: usize = 480;
const RESIDUAL_KERNELS: usize = 3;
const DILATIONS: [usize; 3] = [1, 3, 5];
const SLOPE: f64 = 0.1;
const LAST_SLOPE: f64 = 0.01;
const SNAKE_EPS: f64 = 1e-9;
const ELU_ALPHA: f64 = 1.0;
const HARMONICS: usize = 9;
const VOICED: f32 = 10.0;
const HARMONIC_LEVEL: f32 = 0.1;
const VOICED_NOISE: f32 = 0.003;
const UNVOICED_NOISE: f32 = HARMONIC_LEVEL / 3.0;
const LARGEST_MAGNITUDE: f32 = 100.0;
const LIMIT: f32 = 0.99;

fn same(kernel: usize, dilation: usize) -> Conv1dConfig {
    Conv1dConfig {
        padding: (kernel - 1) * dilation / 2,
        dilation,
        ..Default::default()
    }
}

// a weight-normed convolution that keeps its input's length, its sizes the checkpoint's
fn normed(dilation: usize, vb: &VarBuilder) -> Result<Conv1d> {
    let (folded, (to, from, kernel)) = sizes(vb)?;
    let config = same(kernel, dilation);
    if folded {
        return conv1d(from, to, kernel, config, vb.clone());
    }
    conv1d_weight_norm(from, to, kernel, true, config, vb.clone())
}

// a weight's sizes, and whether a converter has folded its norm into it
fn sizes(vb: &VarBuilder) -> Result<(bool, (usize, usize, usize))> {
    let folded = vb.contains_tensor("weight");
    let weight = if folded {
        vb.get_unchecked("weight")?
    } else {
        vb.get_unchecked("parametrizations.weight.original1")?
    };
    Ok((folded, weight.dims3()?))
}

struct ResBlock(Vec<(Snake1d, Conv1d, Snake1d, Conv1d)>);

impl ResBlock {
    fn new(vb: &VarBuilder) -> Result<Self> {
        let snake = |vb: VarBuilder| {
            let alpha = vb.get_unchecked("alpha")?.reshape((1, (), 1))?;
            Snake1d::new(alpha, SNAKE_EPS)
        };
        let units = DILATIONS
            .iter()
            .enumerate()
            .map(|(i, &dilation)| {
                Ok((
                    snake(vb.pp("activations1").pp(i))?,
                    normed(dilation, &vb.pp("convs1").pp(i))?,
                    snake(vb.pp("activations2").pp(i))?,
                    normed(1, &vb.pp("convs2").pp(i))?,
                ))
            })
            .collect::<Result<_>>()?;
        Ok(Self(units))
    }
}

impl Module for ResBlock {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.0
            .iter()
            .try_fold(xs.clone(), |xs, (snake1, conv1, snake2, conv2)| {
                let ys = conv1.forward(&snake1.forward(&xs)?)?;
                conv2.forward(&snake2.forward(&ys)?)? + xs
            })
    }
}

struct Stage {
    up: ConvTranspose1d,
    source: Conv1d,
    source_block: ResBlock,
    blocks: Vec<ResBlock>,
}

pub struct Vocoder {
    pitch: Vec<Conv1d>,
    pitch_out: Linear,
    harmonics: (Vec<f32>, f32),
    input: Conv1d,
    stages: Vec<Stage>,
    out: Conv1d,
}

impl Vocoder {
    pub fn new(vb: &VarBuilder) -> Result<Self> {
        let pitch = vb.pp("f0_predictor");
        // an ELU sits between them
        let layers = (0..)
            .step_by(2)
            .map(|i| pitch.pp("condnet").pp(i))
            .take_while(|vb| vb.contains_tensor("bias"))
            .map(|vb| normed(1, &vb))
            .collect::<Result<_>>()?;
        let hidden = pitch.pp("classifier").get_unchecked("weight")?.dim(1)?;
        let merge = vb.pp("m_source").pp("l_linear");
        let stages = RATES
            .iter()
            .enumerate()
            .map(|(i, &rate)| {
                let up = vb.pp("ups").pp(i);
                let (folded, (from, to, kernel)) = sizes(&up)?;
                let padding = ConvTranspose1dConfig {
                    stride: rate,
                    padding: (kernel - rate) / 2,
                    ..Default::default()
                };
                let source = vb.pp("source_downs").pp(i);
                let (_, parts, reach) = source.get_unchecked("weight")?.dims3()?;
                // the spectra are as frequent as the last stage's steps
                let stride: usize = RATES[i + 1..].iter().product();
                let down = Conv1dConfig {
                    stride,
                    padding: if stride == 1 { 0 } else { stride / 2 },
                    ..Default::default()
                };
                let up = if folded {
                    conv_transpose1d(from, to, kernel, padding, up)?
                } else {
                    conv_transpose1d_weight_norm(from, to, kernel, true, padding, up)?
                };
                Ok(Stage {
                    up,
                    source: conv1d(parts, to, reach, down, source)?,
                    source_block: ResBlock::new(&vb.pp("source_resblocks").pp(i))?,
                    blocks: (0..RESIDUAL_KERNELS)
                        .map(|j| ResBlock::new(&vb.pp("resblocks").pp(RESIDUAL_KERNELS * i + j)))
                        .collect::<Result<_>>()?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            pitch: layers,
            pitch_out: linear(hidden, 1, pitch.pp("classifier"))?,
            harmonics: (
                merge
                    .get((1, HARMONICS), "weight")?
                    .flatten_all()?
                    .to_vec1()?,
                merge.get(1, "bias")?.to_vec1::<f32>()?[0],
            ),
            input: normed(1, &vb.pp("conv_pre"))?,
            stages,
            out: normed(1, &vb.pp("conv_post"))?,
        })
    }

    /// The pitch in Hz of each frame of `mels` `(1, mels, frames)`.
    pub fn pitch(&self, mels: &Tensor) -> Result<Vec<f32>> {
        let hidden = self
            .pitch
            .iter()
            .try_fold(mels.clone(), |xs, conv| conv.forward(&xs)?.elu(ELU_ALPHA))?;
        self.pitch_out
            .forward(&hidden.transpose(1, 2)?)?
            .abs()?
            .flatten_all()?
            .to_vec1()
    }

    // the harmonics of each sample's pitch, or noise where there is none
    fn source(&self, pitch: &[f32], noise: Noise) -> Vec<f32> {
        let len = pitch.len() * FRAME;
        let mut phases = vec![0f32; HARMONICS];
        noise(Draw::Uniform, &mut phases);
        let mut draws = vec![0f32; HARMONICS * len];
        noise(Draw::Normal, &mut draws);
        let mut out = vec![self.harmonics.1; len];
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let waves = (0..HARMONICS)
            .into_par_iter()
            .map(|h| {
                let weight = self.harmonics.0[h];
                let start = if h == 0 {
                    0.0
                } else {
                    (2.0 * phases[h] - 1.0) * std::f32::consts::PI
                };
                let mut turns = 0f64;
                draws[h * len..(h + 1) * len]
                    .iter()
                    .enumerate()
                    .map(|(n, draw)| {
                        let hertz = pitch[n / FRAME];
                        turns += f64::from(hertz * (h + 1) as f32 / SAMPLE_RATE as f32);
                        let wave = if hertz > VOICED {
                            // torch sums in f64 and keeps f32
                            let angle = 2.0 * std::f32::consts::PI * (turns as f32).fract();
                            HARMONIC_LEVEL * (angle + start).sin() + VOICED_NOISE * draw
                        } else {
                            UNVOICED_NOISE * draw
                        };
                        weight * wave
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        for wave in waves {
            out.iter_mut().zip(wave).for_each(|(sum, x)| *sum += x);
        }
        out.iter_mut().for_each(|x| *x = x.tanh());
        out
    }

    /// The samples of `mels` `(1, mels, frames)`.
    pub fn samples(&self, mels: &Tensor, noise: Noise) -> Result<Vec<f32>> {
        let source = self.source(&self.pitch(mels)?, noise);
        let (parts, spectra) = stft_parts(&source, N_FFT, HOP);
        let source = Tensor::from_vec(parts, (1, N_FFT + 2, spectra), mels.device())?;
        let mut xs = self.input.forward(mels)?;
        for (i, stage) in self.stages.iter().enumerate() {
            xs = stage.up.forward(&leaky_relu(&xs, SLOPE)?)?;
            if i + 1 == self.stages.len() {
                xs = Tensor::cat(&[&xs.narrow(2, 1, 1)?, &xs], 2)?;
            }
            xs = (xs
                + stage
                    .source_block
                    .forward(&stage.source.forward(&source)?)?)?;
            let mut sum = stage.blocks[0].forward(&xs)?;
            for block in &stage.blocks[1..] {
                sum = (sum + block.forward(&xs)?)?;
            }
            #[allow(clippy::cast_precision_loss)]
            let blocks = RESIDUAL_KERNELS as f64;
            xs = (sum / blocks)?;
        }
        let mut rows = self
            .out
            .forward(&leaky_relu(&xs, LAST_SLOPE)?)?
            .squeeze(0)?
            .to_vec2::<f32>()?;
        let loudest = LARGEST_MAGNITUDE.ln();
        for magnitude in rows[..N_FFT / 2 + 1].iter_mut().flatten() {
            *magnitude = magnitude.min(loudest);
        }
        let mut samples = istft(&rows, N_FFT, HOP);
        samples.iter_mut().for_each(|x| *x = x.clamp(-LIMIT, LIMIT));
        Ok(samples)
    }
}
