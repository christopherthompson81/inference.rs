//! From what a song was written from to its latents: the encoder of the writers' states and the flow that draws latents
//! after them.

use inference_nn::decoder::DecoderStack;
use inference_quant::{Convolution, ShardedVarBuilder};
use inference_tensor::nn::{Conv1d, Conv1dConfig, Linear, Module, VarBuilder};
use inference_tensor::{D, DType, Device, Result, Tensor};

use super::config::{ConditionConfig, FLOW_PARTS, FlowConfig, TIMES};
use crate::Watch;
use crate::mimi::linear;
use crate::stack;
use crate::weight_norm::conv1d;

const KERNEL: usize = 3;
// what is left of the noise at the end of the path
const NOISE_LEFT: f64 = 1e-6;

pub struct ConditionEncoder {
    // `(codes)`, how much of each code's state a frame is, its scale in it
    weights: Tensor,
    conv: Conv1d,
    cfg: ConditionConfig,
}

impl ConditionEncoder {
    pub fn new(cfg: ConditionConfig, vb: VarBuilder) -> Result<Self> {
        let logits = vb.get(cfg.num_condition_layers, "layer_weight_logits")?;
        let weights = inference_tensor::nn::ops::softmax(&logits, D::Minus1)?;
        let padded = Conv1dConfig {
            padding: KERNEL / 2,
            ..Default::default()
        };
        let (from, to) = (cfg.condition_hidden_dim, cfg.out_dim);
        Ok(Self {
            weights: weights.broadcast_mul(&vb.get(1, "layer_scale")?)?,
            conv: conv1d(from, to, KERNEL, padded, vb.pp("proj"))?,
            cfg,
        })
    }

    /// One frame's states `(1, codes, width)` as one `(1, 1, width)`.
    pub fn mix(&self, states: &Tensor) -> Result<Tensor> {
        let weights = self.weights.reshape((1, self.weights.dim(0)?, 1))?;
        states
            .to_dtype(DType::F32)?
            .broadcast_mul(&weights)?
            .sum_keepdim(1)
    }

    /// What the latents of mixed `frames` `(1, frames, width)` are drawn after, `(1, latents, out)`.
    pub fn forward(&self, frames: &Tensor) -> Result<Tensor> {
        let xs = frames.transpose(1, 2)?.contiguous()?;
        let xs = Convolution.forward_1d(&self.conv, &xs)?.transpose(1, 2)?;
        let frames = xs.dim(1)?;
        let latents = self.cfg.latents(frames);
        // torch's nearest, which scales in f32
        #[allow(clippy::cast_precision_loss)]
        let scale = frames as f32 / latents as f32;
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        #[allow(clippy::cast_sign_loss)]
        let nearest = (0..latents)
            .map(|i| ((i as f32 * scale) as usize).min(frames - 1) as u32)
            .collect::<Vec<_>>();
        let nearest = Tensor::from_vec(nearest, latents, xs.device())?;
        xs.contiguous()?.index_select(&nearest, 1)
    }

    pub fn latents(&self, frames: usize) -> usize {
        self.cfg.latents(frames)
    }
}

pub struct FlowDecoder {
    stack: DecoderStack,
    // each added to what it reads
    before: Linear,
    after: Linear,
    input: Linear,
    output: Linear,
    waves: Tensor,
    time: [Linear; 2],
    cfg: FlowConfig,
    dtype: DType,
    device: Device,
}

/// What a window's first latents are drawn towards, and what they are drawn after: the window before's.
#[derive(Clone)]
pub struct Overlap {
    /// `(1, latents, channels)`
    pub latents: Tensor,
    /// `(1, latents, condition)`
    pub condition: Tensor,
}

/// How a window is drawn.
#[derive(Clone, Copy)]
pub struct Solve<'a> {
    pub steps: usize,
    pub guidance: f32,
    pub watch: &'a Watch<'a>,
}

fn pointwise(channels: usize, vb: &ShardedVarBuilder) -> Result<Linear> {
    let weight = vb.get((channels, channels, 1), "weight")?.squeeze(2)?;
    Ok(Linear::new(weight, None))
}

// the first of `xs` replaced
pub fn with_first(xs: &Tensor, first: &Tensor) -> Result<Tensor> {
    let (len, first_len) = (xs.dim(1)?, first.dim(1)?);
    if first_len == len {
        return Ok(first.clone());
    }
    Tensor::cat(&[first, &xs.narrow(1, first_len, len - first_len)?], 1)
}

impl FlowDecoder {
    /// A flow of windows of up to `latents`.
    pub fn new(
        cfg: FlowConfig,
        latents: usize,
        vb: &ShardedVarBuilder,
        device: &Device,
    ) -> Result<Self> {
        let (channels, width) = (cfg.in_channels, cfg.width());
        let read = 2 * channels + cfg.condition_dim;
        let time = vb.pp("time_embed");
        Ok(Self {
            stack: stack::load(
                &cfg.spec(TIMES + latents),
                vb.clone().with_stored_parts(&FLOW_PARTS),
                device,
            )?,
            before: pointwise(read, &vb.pp("preprocess_conv"))?,
            after: pointwise(channels, &vb.pp("postprocess_conv"))?,
            input: linear(read, width, false, &vb.pp("proj_in"))?,
            output: linear(width, channels, false, &vb.pp("proj_out"))?,
            waves: vb
                .get((cfg.fourier_embedding_dim / 2, 1), "time_proj.weight")?
                .to_dtype(DType::F32)?
                .reshape((1, 1, cfg.fourier_embedding_dim / 2))?,
            time: [
                linear(cfg.fourier_embedding_dim, width, true, &time.pp("linear_1"))?,
                linear(width, width, true, &time.pp("linear_2"))?,
            ],
            cfg,
            dtype: vb.dtype(),
            device: device.clone(),
        })
    }

    pub fn channels(&self) -> usize {
        self.cfg.in_channels
    }

    fn time(&self, time: f64) -> Result<Tensor> {
        let angles = (&self.waves * (std::f64::consts::TAU * time))?;
        let waves = Tensor::cat(&[angles.cos()?, angles.sin()?], 2)?.to_dtype(self.dtype)?;
        self.time[1].forward(&self.time[0].forward(&waves)?.silu()?)
    }

    /// Where latents `(1, latents, channels)` move at `time`, from 0, which is noise, after each row of `conditions`.
    pub fn velocities(&self, xs: &Tensor, conditions: &Tensor, time: f64) -> Result<Tensor> {
        let rows = conditions.dim(0)?;
        let xs = xs.to_dtype(self.dtype)?.repeat((rows, 1, 1))?;
        let xs = Tensor::cat(&[&xs, &xs.zeros_like()?, conditions], 2)?;
        let xs = self.input.forward(&(self.before.forward(&xs)? + xs)?)?;
        let time = self.time(time)?.repeat((rows, 1, 1))?;
        let latents = xs.dim(1)?;
        let hidden = self
            .stack
            .forward_bidirectional(Tensor::cat(&[&time, &xs], 1)?)?;
        let xs = self.output.forward(&hidden.narrow(1, TIMES, latents)?)?;
        (self.after.forward(&xs)? + xs)?.to_dtype(DType::F32)
    }

    /// The latents `noise` `(1, latents, channels)` becomes after `condition`, the first of them `overlap`'s.
    pub fn solve(
        &self,
        condition: &Tensor,
        noise: Tensor,
        overlap: Option<&Overlap>,
        how: &Solve,
    ) -> anyhow::Result<Tensor> {
        let condition = condition.to_dtype(self.dtype)?;
        let conditions = if how.guidance == 1.0 {
            condition
        } else {
            Tensor::cat(&[&condition, &condition.zeros_like()?], 0)?
        };
        let overlap = overlap.map(|overlap| &overlap.latents);
        let noise_there = overlap
            .map(|latents| noise.narrow(1, 0, latents.dim(1)?))
            .transpose()?;
        let mut xs = noise;
        #[allow(clippy::cast_precision_loss)]
        let steps = how.steps as f64;
        for step in 0..how.steps {
            how.watch.go_on()?;
            #[allow(clippy::cast_precision_loss)]
            let time = step as f64 / steps;
            if let (Some(latents), Some(noise)) = (overlap, &noise_there) {
                let left = 1.0 - (1.0 - NOISE_LEFT) * time;
                xs = with_first(&xs, &((noise * left)? + (latents * time)?)?)?;
            }
            let there = self.velocities(&xs, &conditions, time)?;
            let there = if there.dim(0)? == 1 {
                there
            } else {
                let (asked, unasked) = (there.narrow(0, 0, 1)?, there.narrow(0, 1, 1)?);
                (&unasked + ((asked - &unasked)? * f64::from(how.guidance))?)?
            };
            xs = (xs + (there / steps)?)?;
            // or every step would be under way before a stop is seen
            self.device.synchronize()?;
            how.watch.rendered();
        }
        Ok(match overlap {
            Some(latents) => with_first(&xs, latents)?,
            None => xs,
        })
    }
}
