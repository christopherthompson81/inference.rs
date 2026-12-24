//! CAM++, the speaker embedding S3Gen speaks from: a small 2D front end, densely connected TDNN blocks gated by the
//! context around each frame, and statistics pooling, over Kaldi's log-mels.

use inference_audio::kaldi::fbank;
use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::ops::sigmoid;
use inference_tensor::{Device, Result, Tensor};

use super::RATE_16K;
use crate::ecapa::BatchNorm;

const N_MELS: usize = 80;
// mel bins left after three halvings
const BINS: usize = N_MELS / 8;
const DILATIONS: [usize; 3] = [1, 2, 2];
const CONTEXT_FRAMES: usize = 100;
const STEM_KERNEL: usize = 5;

/// A square kernel over (mel, time) that can halve the mels, then its norm.
struct Conv2dNorm {
    weight: Tensor,
    norm: BatchNorm,
    halve: bool,
}

impl Conv2dNorm {
    fn new(halve: bool, conv: &ShardedVarBuilder, norm: &ShardedVarBuilder) -> Result<Self> {
        let weight = conv.get_unchecked("weight")?;
        Ok(Self {
            norm: BatchNorm::new(weight.dim(0)?, norm)?,
            weight,
            halve,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let kernel = self.weight.dim(2)?;
        let ys = xs.conv2d(&self.weight, kernel / 2, 1, 1, 1)?;
        // the reference strides over mels alone, which is keeping every other row
        let ys = if self.halve {
            every_other_row(&ys)?
        } else {
            ys
        };
        let (b, c, mels, frames) = ys.dims4()?;
        self.norm
            .forward(&ys.reshape((b, c, mels * frames))?)?
            .reshape((b, c, mels, frames))
    }
}

fn every_other_row(xs: &Tensor) -> Result<Tensor> {
    let (b, c, rows, cols) = xs.dims4()?;
    let xs = if rows % 2 == 1 {
        xs.pad_with_zeros(2, 0, 1)?
    } else {
        xs.clone()
    };
    xs.reshape((b, c, rows.div_ceil(2), 2 * cols))?
        .narrow(3, 0, cols)?
        .contiguous()
}

struct ResBlock {
    conv1: Conv2dNorm,
    conv2: Conv2dNorm,
    shortcut: Option<Conv2dNorm>,
}

impl ResBlock {
    fn new(halve: bool, vb: &ShardedVarBuilder) -> Result<Self> {
        let shortcut = vb.pp("shortcut");
        Ok(Self {
            conv1: Conv2dNorm::new(halve, &vb.pp("conv1"), &vb.pp("bn1"))?,
            conv2: Conv2dNorm::new(false, &vb.pp("conv2"), &vb.pp("bn2"))?,
            shortcut: halve
                .then(|| Conv2dNorm::new(true, &shortcut.pp(0), &shortcut.pp(1)))
                .transpose()?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let ys = self.conv2.forward(&self.conv1.forward(xs)?.relu()?)?;
        let xs = match &self.shortcut {
            Some(shortcut) => shortcut.forward(xs)?,
            None => xs.clone(),
        };
        (ys + xs)?.relu()
    }
}

struct DenseLayer {
    norm1: BatchNorm,
    narrow: Tensor,
    norm2: BatchNorm,
    local: Tensor,
    context: (Tensor, Tensor),
    gate: (Tensor, Tensor),
    dilation: usize,
}

fn pointwise(xs: &Tensor, (weight, bias): &(Tensor, Tensor)) -> Result<Tensor> {
    xs.conv1d(weight, 0, 1, 1, 1)?
        .broadcast_add(&bias.reshape((1, (), 1))?)
}

/// Each frame's mean over its own stretch of `CONTEXT_FRAMES`, plus the mean over all.
fn context(xs: &Tensor) -> Result<Tensor> {
    let (b, c, frames) = xs.dims3()?;
    let stretches = (0..frames)
        .step_by(CONTEXT_FRAMES)
        .map(|start| {
            let len = CONTEXT_FRAMES.min(frames - start);
            xs.narrow(2, start, len)?
                .mean_keepdim(2)?
                .expand((b, c, len))
        })
        .collect::<Result<Vec<_>>>()?;
    Tensor::cat(&stretches, 2)?.broadcast_add(&xs.mean_keepdim(2)?)
}

impl DenseLayer {
    fn new(dilation: usize, vb: &ShardedVarBuilder) -> Result<Self> {
        let narrow = vb.pp("linear1").get_unchecked("weight")?;
        let (inner, width, _) = narrow.dims3()?;
        let cam = vb.pp("cam_layer");
        let conv = |vb: ShardedVarBuilder| -> Result<_> {
            Ok((vb.get_unchecked("weight")?, vb.get_unchecked("bias")?))
        };
        Ok(Self {
            norm1: BatchNorm::new(width, &vb.pp("nonlinear1").pp("batchnorm"))?,
            narrow,
            norm2: BatchNorm::new(inner, &vb.pp("nonlinear2").pp("batchnorm"))?,
            local: cam.pp("linear_local").get_unchecked("weight")?,
            context: conv(cam.pp("linear1"))?,
            gate: conv(cam.pp("linear2"))?,
            dilation,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = self
            .norm1
            .forward(xs)?
            .relu()?
            .conv1d(&self.narrow, 0, 1, 1, 1)?;
        let xs = self.norm2.forward(&xs)?.relu()?;
        let ys = xs.conv1d(&self.local, self.dilation, 1, self.dilation, 1)?;
        let gate = pointwise(&context(&xs)?, &self.context)?.relu()?;
        ys * sigmoid(&pointwise(&gate, &self.gate)?)?
    }
}

struct DenseBlock {
    layers: Vec<DenseLayer>,
    transit_norm: BatchNorm,
    transit: Tensor,
}

pub struct CamPlus {
    first: Conv2dNorm,
    blocks2d: Vec<ResBlock>,
    last: Conv2dNorm,
    stem: Tensor,
    stem_norm: BatchNorm,
    blocks: Vec<DenseBlock>,
    out_norm: BatchNorm,
    dense: Tensor,
    dense_norm: BatchNorm,
    device: Device,
}

impl CamPlus {
    pub fn new(vb: &ShardedVarBuilder) -> Result<Self> {
        let head = vb.pp("head");
        let blocks2d = ["layer1", "layer2"]
            .iter()
            .flat_map(|layer| [(layer, 0), (layer, 1)])
            .map(|(layer, i)| ResBlock::new(i == 0, &head.pp(layer).pp(i)))
            .collect::<Result<_>>()?;
        let vb = vb.pp("xvector");
        let stem = vb.pp("tdnn").pp("linear").get_unchecked("weight")?;
        let blocks = (1..)
            .zip(DILATIONS)
            .map(|(i, dilation)| {
                let block = vb.pp(format!("block{i}"));
                let layers = (1..)
                    .map(|j| block.pp(format!("tdnnd{j}")))
                    .take_while(|vb| vb.contains_tensor("linear1.weight"))
                    .map(|vb| DenseLayer::new(dilation, &vb))
                    .collect::<Result<_>>()?;
                let transit = vb.pp(format!("transit{i}"));
                let weight = transit.pp("linear").get_unchecked("weight")?;
                Ok(DenseBlock {
                    layers,
                    transit_norm: BatchNorm::new(
                        weight.dim(1)?,
                        &transit.pp("nonlinear").pp("batchnorm"),
                    )?,
                    transit: weight,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let dense = vb.pp("dense").pp("linear").get_unchecked("weight")?;
        let (out, stats, _) = dense.dims3()?;
        Ok(Self {
            first: Conv2dNorm::new(false, &head.pp("conv1"), &head.pp("bn1"))?,
            blocks2d,
            last: Conv2dNorm::new(true, &head.pp("conv2"), &head.pp("bn2"))?,
            stem_norm: BatchNorm::new(
                stem.dim(0)?,
                &vb.pp("tdnn").pp("nonlinear").pp("batchnorm"),
            )?,
            stem,
            blocks,
            out_norm: BatchNorm::new(stats / 2, &vb.pp("out_nonlinear").pp("batchnorm"))?,
            dense_norm: BatchNorm::plain(out, &vb.pp("dense").pp("nonlinear").pp("batchnorm"))?,
            dense,
            device: vb.device().clone(),
        })
    }

    /// The x-vector `(1, width)` of 16 kHz samples.
    pub fn embed(&self, samples: &[f32]) -> Result<Tensor> {
        let mut mels = fbank(samples, RATE_16K, N_MELS);
        let frames = mels.len();
        #[allow(clippy::cast_precision_loss)]
        for bin in 0..N_MELS {
            let mean = mels.iter().map(|row| row[bin]).sum::<f32>() / frames as f32;
            mels.iter_mut().for_each(|row| row[bin] -= mean);
        }
        let xs = Tensor::from_vec(mels.concat(), (1, 1, frames, N_MELS), &self.device)?
            .transpose(2, 3)?
            .contiguous()?;
        let mut xs = self.first.forward(&xs)?.relu()?;
        for block in &self.blocks2d {
            xs = block.forward(&xs)?;
        }
        let xs = self.last.forward(&xs)?.relu()?;
        let channels = xs.dim(1)?;
        let xs = xs.reshape((1, channels * BINS, frames))?;
        let xs = xs.conv1d(&self.stem, STEM_KERNEL / 2, 2, 1, 1)?;
        let mut xs = self.stem_norm.forward(&xs)?.relu()?;
        for block in &self.blocks {
            for layer in &block.layers {
                xs = Tensor::cat(&[&xs, &layer.forward(&xs)?], 1)?;
            }
            xs = block
                .transit_norm
                .forward(&xs)?
                .relu()?
                .conv1d(&block.transit, 0, 1, 1, 1)?;
        }
        let xs = self.out_norm.forward(&xs)?.relu()?;
        let mean = xs.mean_keepdim(2)?;
        #[allow(clippy::cast_precision_loss)]
        let degrees = (xs.dim(2)? - 1) as f64;
        let std = (xs.broadcast_sub(&mean)?.sqr()?.sum_keepdim(2)? / degrees)?.sqrt()?;
        let ys = Tensor::cat(&[mean, std], 1)?.conv1d(&self.dense, 0, 1, 1, 1)?;
        self.dense_norm.forward(&ys)?.squeeze(2)
    }
}
