//! The flow head: a small MLP, modulated by the language model's state, that turns noise into the next audio frame.

use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{LayerNorm, Linear, Module};
use inference_tensor::{D, Device, Result, Tensor};

use super::release::{Family, Flow, Release};
use crate::mimi::linear;

const LAYER_NORM_EPS: f64 = 1e-6;
const RMS_EPS: f64 = 1e-5;

struct TimeEmbedding {
    freqs: Tensor,
    up: Linear,
    out: Linear,
    alpha: Tensor,
    true_rms: bool,
}

impl TimeEmbedding {
    fn new(width: usize, true_rms: bool, vb: &ShardedVarBuilder) -> Result<Self> {
        let freqs = vb.get_unchecked("freqs")?;
        let mlp = vb.pp("mlp");
        Ok(Self {
            up: linear(2 * freqs.elem_count(), width, true, &mlp.pp(0))?,
            freqs,
            out: linear(width, width, true, &mlp.pp(2))?,
            alpha: mlp.pp(3).get(width, "alpha")?,
            true_rms,
        })
    }

    fn forward(&self, time: f64) -> Result<Tensor> {
        let angles = (&self.freqs * time)?;
        let waves = Tensor::cat(&[angles.cos()?, angles.sin()?], 0)?.unsqueeze(0)?;
        let ys = self.out.forward(&self.up.forward(&waves)?.silu()?)?;
        let power = if self.true_rms {
            ys.sqr()?.mean_keepdim(D::Minus1)?
        } else {
            // Kyutai's "RMS" norm divides by the unbiased deviation and leaves the mean on
            #[allow(clippy::cast_precision_loss)]
            let unbiased = (ys.dim(D::Minus1)? - 1) as f64;
            let centred = ys.broadcast_sub(&ys.mean_keepdim(D::Minus1)?)?;
            (centred.sqr()?.sum_keepdim(D::Minus1)? / unbiased)?
        };
        let scale = (power + RMS_EPS)?.sqrt()?.recip()?;
        ys.broadcast_mul(&self.alpha)?.broadcast_mul(&scale)
    }
}

struct Block {
    norm: LayerNorm,
    up: Linear,
    down: Linear,
    modulation: Linear,
}

pub struct FlowHead {
    kind: Flow,
    times: Vec<TimeEmbedding>,
    condition: Linear,
    input: Linear,
    blocks: Vec<Block>,
    last_norm: LayerNorm,
    last_modulation: Linear,
    output: Linear,
}

fn modulate(xs: &Tensor, shift: &Tensor, scale: &Tensor) -> Result<Tensor> {
    ((xs * (scale + 1.0)?)? + shift)?.contiguous()
}

impl FlowHead {
    pub fn new(release: &Release, vb: &ShardedVarBuilder, device: &Device) -> Result<Self> {
        let true_rms = release.family == Family::Phonon;
        let (width, latent) = vb.pp("input_proj").get_unchecked("weight")?.dims2()?;
        let condition = vb.pp("cond_embed").get_unchecked("weight")?.dim(1)?;
        let count = |module: &str, tensor: &str| {
            (0..)
                .take_while(|i| vb.pp(module).pp(i).contains_tensor(tensor))
                .count()
        };
        let times = (0..count("time_embed", "freqs"))
            .map(|i| TimeEmbedding::new(width, true_rms, &vb.pp("time_embed").pp(i)))
            .collect::<Result<Vec<_>>>()?;
        let kind = match times.len() {
            0 if release.residual_flow => Flow::Residual,
            0 => Flow::Direct,
            1 => Flow::OneTime,
            2 => Flow::TwoTimes,
            n => inference_tensor::bail!("no flow reads {n} times"),
        };
        let blocks = (0..count("res_blocks", "in_ln.weight"))
            .map(|i| {
                let vb = vb.pp("res_blocks").pp(i);
                let norm = vb.pp("in_ln");
                Ok(Block {
                    norm: LayerNorm::new(
                        norm.get(width, "weight")?,
                        norm.get(width, "bias")?,
                        LAYER_NORM_EPS,
                    ),
                    up: linear(width, width, true, &vb.pp("mlp").pp(0))?,
                    down: linear(width, width, true, &vb.pp("mlp").pp(2))?,
                    modulation: linear(width, 3 * width, true, &vb.pp("adaLN_modulation").pp(1))?,
                })
            })
            .collect::<Result<_>>()?;
        let last = vb.pp("final_layer");
        Ok(Self {
            kind,
            times,
            condition: linear(condition, width, true, &vb.pp("cond_embed"))?,
            input: linear(latent, width, true, &vb.pp("input_proj"))?,
            blocks,
            last_norm: LayerNorm::new_no_bias(
                Tensor::ones(width, vb.dtype(), device)?,
                LAYER_NORM_EPS,
            ),
            last_modulation: linear(width, 2 * width, true, &last.pp("adaLN_modulation").pp(1))?,
            output: linear(width, latent, true, &last.pp("linear"))?,
        })
    }

    /// What each of a frame's `steps` adds to the condition, the same for every frame; empty for a flow without times.
    pub fn times(&self, steps: usize) -> Result<Vec<Tensor>> {
        let Some((first, rest)) = self.times.split_first() else {
            return Ok(Vec::new());
        };
        #[allow(clippy::cast_precision_loss)]
        let time = |step: usize| step as f64 / steps as f64;
        (0..steps)
            .map(|step| {
                let sum = rest
                    .iter()
                    .try_fold(first.forward(time(step))?, |sum, next| {
                        sum + next.forward(time(step + 1))?
                    })?;
                #[allow(clippy::cast_precision_loss)]
                let count = self.times.len() as f64;
                sum / count
            })
            .collect()
    }

    fn head(&self, state: &Tensor, time: Option<&Tensor>, xs: &Tensor) -> Result<Tensor> {
        let mut condition = self.condition.forward(state)?;
        if let Some(time) = time {
            condition = (condition + time)?;
        }
        let condition = condition.silu()?;
        let mut xs = self.input.forward(xs)?;
        for block in &self.blocks {
            let parts = block.modulation.forward(&condition)?.chunk(3, D::Minus1)?;
            let ys = modulate(&block.norm.forward(&xs)?, &parts[0], &parts[1])?;
            let ys = block.down.forward(&block.up.forward(&ys)?.silu()?)?;
            xs = (xs + (&parts[2] * ys)?)?;
        }
        let parts = self
            .last_modulation
            .forward(&condition)?
            .chunk(2, D::Minus1)?;
        self.output.forward(&modulate(
            &self.last_norm.forward(&xs)?,
            &parts[0],
            &parts[1],
        )?)
    }

    /// The frame `noise` `(1, latent)` becomes, a step for each of `times`, given the language model's `state` `(1, width)`.
    pub fn decode(&self, state: &Tensor, noise: &Tensor, times: &[Tensor]) -> Result<Tensor> {
        match self.kind {
            Flow::Direct => self.head(state, None, noise),
            Flow::Residual => noise + self.head(state, None, noise)?,
            Flow::OneTime | Flow::TwoTimes => times.iter().try_fold(noise.clone(), |xs, time| {
                let velocity = self.head(state, Some(time), &xs)?;
                #[allow(clippy::cast_precision_loss)]
                let moved = (velocity / times.len() as f64)?;
                xs + moved
            }),
        }
    }
}
