//! The flow that draws a patch of latents from noise, after the language models' states and the patch before.

use inference_nn::decoder::DecoderStack;
use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{Linear, Module};
use inference_tensor::{DType, Device, Result, Tensor};

use super::config::{VoxCpm2Config, VoxCpm2Sampling};
use crate::mimi::linear;
use crate::stack;

// a time is read as angles up to this many radians, over wavelengths up to this base
const TIME_SCALE: f64 = 1000.0;
const TIME_BASE: f64 = 10_000.0;
// how much further the first steps go than the last
const SWAY: f64 = 1.0;
// this part of the times, and one at least, leaves the noise as it is
const IDLE_PART: f64 = 0.04;
const SCALE_EPS: f64 = 1e-8;
/// The two language models' states, before the time.
pub const STATES: usize = 2;

pub struct FlowDecoder {
    stack: DecoderStack,
    input: Linear,
    previous: Linear,
    output: Linear,
    time: [Linear; 2],
    // the time step's embedding, which the flow is trained to be given as zero
    step: Tensor,
    width: usize,
    patch: usize,
    dtype: DType,
    device: Device,
}

/// What each step of the flow is given beside the patch, the same for every patch.
pub struct Times {
    /// Each step's embedding `(1, 1, width)` and how far it goes; none leaves the noise as it is.
    steps: Vec<(Tensor, f64)>,
}

fn mlp(layers: &[Linear; 2], xs: &Tensor) -> Result<Tensor> {
    layers[1].forward(&layers[0].forward(xs)?.silu()?)
}

impl FlowDecoder {
    pub fn new(cfg: &VoxCpm2Config, vb: &ShardedVarBuilder, device: &Device) -> Result<Self> {
        let width = cfg.dit_config.hidden_dim;
        let embedding = |name: &str| -> Result<[Linear; 2]> {
            let vb = vb.pp(name);
            Ok([
                linear(width, width, true, &vb.pp("linear_1"))?,
                linear(width, width, true, &vb.pp("linear_2"))?,
            ])
        };
        // the states, the time, the patch before and this one
        let positions = STATES + 1 + 2 * cfg.patch_size;
        let spec = cfg.local(&cfg.dit_config, positions);
        let mut flow = Self {
            stack: stack::load(&spec, vb.pp("decoder"), device)?,
            input: linear(cfg.feat_dim, width, true, &vb.pp("in_proj"))?,
            previous: linear(cfg.feat_dim, width, true, &vb.pp("cond_proj"))?,
            output: linear(width, cfg.feat_dim, true, &vb.pp("out_proj"))?,
            time: embedding("time_mlp")?,
            step: Tensor::zeros((1, width), vb.dtype(), device)?,
            width,
            patch: cfg.patch_size,
            dtype: vb.dtype(),
            device: device.clone(),
        };
        flow.step = mlp(&embedding("delta_time_mlp")?, &flow.waves(0.0)?)?;
        Ok(flow)
    }

    fn waves(&self, time: f64) -> Result<Tensor> {
        let half = self.width / 2;
        #[allow(clippy::cast_precision_loss)]
        let angles = (0..half)
            .map(|i| TIME_SCALE * time * TIME_BASE.powf(-(i as f64) / (half - 1) as f64))
            .collect::<Vec<_>>();
        #[allow(clippy::cast_possible_truncation)]
        let waves = angles
            .iter()
            .map(|x| x.sin() as f32)
            .chain(angles.iter().map(|x| x.cos() as f32))
            .collect::<Vec<_>>();
        Tensor::from_vec(waves, (1, 2 * half), &self.device)?.to_dtype(self.dtype)
    }

    pub fn times(&self, steps: usize) -> Result<Times> {
        #[allow(clippy::cast_precision_loss)]
        let time = |step: usize| {
            let t = 1.0 - step as f64 / steps as f64;
            t + SWAY * ((std::f64::consts::FRAC_PI_2 * t).cos() - 1.0 + t)
        };
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        #[allow(clippy::cast_sign_loss)]
        let idle = (((steps + 1) as f64 * IDLE_PART) as usize).max(1);
        let steps = (idle..steps)
            .map(|step| {
                let embedding = (mlp(&self.time, &self.waves(time(step))?)? + &self.step)?;
                Ok((embedding.unsqueeze(0)?, time(step + 1) - time(step)))
            })
            .collect::<Result<_>>()?;
        Ok(Times { steps })
    }

    /// Where a patch `xs` moves `(2, patch, latent)`, given its states and not.
    fn velocities(
        &self,
        states: &Tensor,
        time: &Tensor,
        previous: &Tensor,
        xs: &Tensor,
    ) -> Result<Tensor> {
        let xs = self.input.forward(&xs.to_dtype(self.dtype)?)?;
        let rest = Tensor::cat(&[time, previous, &xs], 1)?;
        let tokens = Tensor::cat(&[states, &rest.repeat((2, 1, 1))?], 1)?;
        let start = tokens.dim(1)? - self.patch;
        let hidden = self.stack.forward_bidirectional(tokens)?;
        self.output
            .forward(&hidden.narrow(1, start, self.patch)?)?
            .to_dtype(DType::F32)
    }

    /// The patch `noise` `(1, patch, latent)` becomes after `states` `(1, 2, width)` and the patch `previous`.
    pub fn draw(
        &self,
        states: &Tensor,
        previous: &Tensor,
        noise: Tensor,
        times: &Times,
        sampling: &VoxCpm2Sampling,
    ) -> Result<Tensor> {
        let states = Tensor::cat(&[states, &states.zeros_like()?], 0)?;
        let previous = self.previous.forward(&previous.to_dtype(self.dtype)?)?;
        let mut xs = noise;
        for (time, length) in &times.steps {
            let both = self.velocities(&states, time, &previous, &xs)?;
            let (given, free) = (both.narrow(0, 0, 1)?, both.narrow(0, 1, 1)?);
            // the free velocity's projection on the given one
            let along = (&given * &free)?.sum_all()?;
            let along = (along / (free.sqr()?.sum_all()? + SCALE_EPS)?)?;
            let free = free.broadcast_mul(&along)?;
            let guided = (&free + ((given - &free)? * f64::from(sampling.guidance_scale))?)?;
            xs = (xs + (guided * *length)?)?;
        }
        Ok(xs)
    }
}
