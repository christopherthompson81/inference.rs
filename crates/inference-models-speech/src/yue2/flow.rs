//! The flow that draws the song's latents from noise, reading what the writer kept of the prompt and the codes.

use inference_nn::decoder::DecoderStack;
use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{Linear, Module};
use inference_tensor::{DType, Device, Result, Tensor};

use super::config::Yue2Config;
use crate::Stopped;
use crate::mimi::linear;
use crate::music::unless;
use crate::stack::{self, StackCache};

const TIME_WIDTH: usize = 256;
const TIME_BASE: f64 = 10_000.0;
// the ends of the times are read as this far out on the logistic curve
const LOGIT_LIMIT: f64 = 20.0;
/// The latents are read between a zero one on each side.
pub const EDGES: usize = 2;

pub struct FlowDecoder {
    stack: DecoderStack,
    input: Linear,
    output: Linear,
    time: [Linear; 2],
    // `(positions, width)`
    places: Tensor,
    shift: f64,
    latent: usize,
    dtype: DType,
    device: Device,
}

/// The writer's keys and values of a prompt and its codes, and what the latents after them share in every step.
pub struct Heard<'a> {
    pub cache: &'a mut StackCache,
    pub len: usize,
}

impl FlowDecoder {
    pub fn new(cfg: &Yue2Config, vb: &ShardedVarBuilder, device: &Device) -> Result<Self> {
        let (width, latent) = (cfg.hidden_size, cfg.latent_dim);
        let time = vb.pp("time_embedder").pp("mlp");
        Ok(Self {
            stack: stack::load(&cfg.flow(), vb.pp("model"), device)?,
            input: linear(latent, width, true, &vb.pp("vae2llm"))?,
            output: linear(width, latent, true, &vb.pp("llm2vae"))?,
            time: [
                linear(TIME_WIDTH, width, true, &time.pp(0))?,
                linear(width, width, true, &time.pp(2))?,
            ],
            places: vb.get((cfg.max_latent_frames, width), "latent_pos_embed.pe")?,
            shift: cfg.timestep_shift,
            latent,
            dtype: vb.dtype(),
            device: device.clone(),
        })
    }

    /// The embedding `(1, 1, width)` of a time from 1, which is noise, to 0.
    fn time(&self, time: f64) -> Result<Tensor> {
        let logit = (time / (1.0 - time)).ln().clamp(-LOGIT_LIMIT, LOGIT_LIMIT);
        let time = 1.0 / (1.0 + (-logit).exp());
        let time = self.shift * time / (1.0 + (self.shift - 1.0) * time);
        let half = TIME_WIDTH / 2;
        #[allow(clippy::cast_precision_loss)]
        let angles = (0..half)
            .map(|i| time * TIME_BASE.powf(-(i as f64) / half as f64))
            .collect::<Vec<_>>();
        #[allow(clippy::cast_possible_truncation)]
        let waves = angles
            .iter()
            .map(|x| x.cos() as f32)
            .chain(angles.iter().map(|x| x.sin() as f32))
            .collect::<Vec<_>>();
        let waves = Tensor::from_vec(waves, (1, 1, TIME_WIDTH), &self.device)?;
        let hidden = self.time[0].forward(&waves.to_dtype(self.dtype)?)?;
        self.time[1].forward(&hidden.silu()?)
    }

    /// Where latents `(1, frames, latent)` move at `time`.
    pub fn velocity(&self, heard: &mut Heard, xs: &Tensor, time: f64) -> Result<Tensor> {
        let frames = xs.dim(1)?;
        let edge = Tensor::zeros((1, 1, self.latent), self.dtype, &self.device)?;
        let xs = Tensor::cat(&[&edge, &xs.to_dtype(self.dtype)?, &edge], 1)?;
        let places = self.places.narrow(0, 0, frames + EDGES)?.unsqueeze(0)?;
        let xs = (self.input.forward(&xs)?.broadcast_add(&self.time(time)?)? + places)?;
        let hidden = self
            .stack
            .forward_block(xs, &mut heard.cache.0, heard.len)?;
        for layer in &mut heard.cache.0 {
            layer.set_len(heard.len)?;
        }
        self.output
            .forward(&hidden.narrow(1, 1, frames)?)?
            .to_dtype(DType::F32)
    }

    /// The latents `noise` `(1, frames, latent)` becomes in so many midpoint steps.
    pub fn solve(
        &self,
        heard: &mut Heard,
        noise: Tensor,
        steps: usize,
        stopped: Stopped,
    ) -> anyhow::Result<Tensor> {
        #[allow(clippy::cast_precision_loss)]
        let length = 1.0 / steps as f64;
        let mut xs = noise;
        for step in 0..steps {
            #[allow(clippy::cast_precision_loss)]
            let time = 1.0 - step as f64 * length;
            unless(stopped)?;
            let there = self.velocity(heard, &xs, time)?;
            let half = (&xs - (there * (length / 2.0))?)?;
            // or every step would be under way before a stop is seen
            self.device.synchronize()?;
            unless(stopped)?;
            let there = self.velocity(heard, &half, time - length / 2.0)?;
            xs = (xs - (there * length)?)?;
            self.device.synchronize()?;
        }
        Ok(xs)
    }
}
