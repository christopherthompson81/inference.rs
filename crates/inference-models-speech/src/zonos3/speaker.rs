//! The encoder of a clip's speaker: residual convolutions over a mel spectrogram with a small transformer after each few,
//! whose stages are mixed and pooled over time.

use inference_audio::kaldi::{FrameWindow, fbank_windowed};
use inference_audio::mel::resample_hann;
use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{LayerNorm, Linear, Module, ops};
use inference_tensor::{D, Device, Result, Tensor};

use super::codec::{layer_norm, pointwise};
use super::config::SpeakerConfig;
use crate::bidirectional::Attention;
use crate::ecapa::BatchNorm;
use crate::mimi::linear;

const RATE: u32 = 16_000;
const PCM_SCALE: f32 = 32_768.0;
const KERNEL: usize = 3;
const VARIANCE_MIN: f64 = 1e-7;

/// Every `stride`th row of `dim`.
fn every(xs: &Tensor, dim: usize, stride: usize) -> Result<Tensor> {
    if stride == 1 {
        return Ok(xs.clone());
    }
    let len = xs.dim(dim)?;
    let kept = (0..len)
        .step_by(stride)
        .map(|i| i as i64)
        .collect::<Vec<_>>();
    xs.index_select(&Tensor::new(kept, xs.device())?, dim)
}

// a map `(1, channels, bins, frames)` with its bins and frames strided apart, which `conv2d` does not do
fn strided(xs: &Tensor, (bins, frames): (usize, usize)) -> Result<Tensor> {
    every(&every(xs, 2, bins)?, 3, frames)
}

struct Conv {
    weight: Tensor,
    bias: Option<Tensor>,
    groups: usize,
}

impl Conv {
    fn new(
        (from, to, kernel, groups): (usize, usize, usize, usize),
        bias: bool,
        vb: &ShardedVarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            weight: vb.get((to, from / groups, kernel, kernel), "weight")?,
            bias: bias
                .then(|| vb.get(to, "bias")?.reshape((1, to, 1, 1)))
                .transpose()?,
            groups,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let padding = self.weight.dim(3)? / 2;
        let ys = xs.conv2d(&self.weight, padding, 1, 1, self.groups)?;
        match &self.bias {
            Some(bias) => ys.broadcast_add(bias),
            None => Ok(ys),
        }
    }
}

/// A norm of each channel over a map.
fn normed(norm: &BatchNorm, xs: &Tensor) -> Result<Tensor> {
    norm.forward(&xs.flatten_from(2)?)?.reshape(xs.shape())
}

struct Shortcut {
    conv: Conv,
    norm: BatchNorm,
}

struct ResidualBlock {
    convs: [Conv; 2],
    points: [Conv; 2],
    norms: [BatchNorm; 2],
    shortcut: Option<Shortcut>,
    stride: (usize, usize),
}

impl ResidualBlock {
    fn new(from: usize, to: usize, stride: (usize, usize), vb: &ShardedVarBuilder) -> Result<Self> {
        let depthwise = |name, wide| Conv::new((wide, to, KERNEL, from), false, &vb.pp(name));
        let point = |name| Conv::new((to, to, 1, 1), true, &vb.pp(name));
        let shortcut = (stride != (1, 1) || from != to)
            .then(|| -> Result<_> {
                let vb = vb.pp("shortcut");
                Ok(Shortcut {
                    conv: Conv::new((from, to, 1, 1), false, &vb.pp("convolution"))?,
                    norm: BatchNorm::new(to, &vb.pp("normalization"))?,
                })
            })
            .transpose()?;
        Ok(Self {
            convs: [depthwise("conv1", from)?, depthwise("conv2", to)?],
            points: [point("pointwise_conv1")?, point("pointwise_conv2")?],
            norms: [
                BatchNorm::new(to, &vb.pp("norm1"))?,
                BatchNorm::new(to, &vb.pp("norm2"))?,
            ],
            shortcut,
            stride,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let residual = match &self.shortcut {
            Some(way) => normed(&way.norm, &way.conv.forward(&strided(xs, self.stride)?)?)?,
            None => xs.clone(),
        };
        let mut ys = xs.clone();
        for (i, conv) in self.convs.iter().enumerate() {
            ys = conv.forward(&ys)?;
            if i == 0 {
                ys = strided(&ys, self.stride)?;
            }
            ys = normed(&self.norms[i], &self.points[i].forward(&ys)?)?.relu()?;
        }
        ys + residual
    }
}

/// Four experts that every step reads, mixed by a gate.
struct SoftExperts {
    gate: Linear,
    experts: Linear,
    out: Linear,
}

impl SoftExperts {
    fn new(cfg: &SpeakerConfig, vb: &ShardedVarBuilder) -> Result<Self> {
        let (width, count, into) = (
            cfg.hidden_size,
            cfg.num_experts,
            vb.pp("intermediate_dense"),
        );
        Ok(Self {
            gate: linear(width, count, false, &into.pp("gate"))?,
            experts: linear(width, count * width, false, &into.pp("experts"))?,
            out: linear(width, width, true, &vb.pp("output_dense"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, steps, width) = xs.dims3()?;
        let weights = ops::softmax_last_dim(&self.gate.forward(xs)?)?.unsqueeze(D::Minus1)?;
        let experts = self.experts.forward(xs)?.gelu()?;
        let mixed = experts
            .reshape((b, steps, (), width))?
            .broadcast_mul(&weights)?
            .sum(2)?;
        // the activation comes twice
        self.out.forward(&mixed.gelu()?)
    }
}

struct Block {
    convs: Vec<ResidualBlock>,
    reduce: Option<(Conv, BatchNorm)>,
    into: Linear,
    into_norm: LayerNorm,
    positions: Tensor,
    positions_bias: Tensor,
    positions_norm: BatchNorm,
    positions_out: Linear,
    attention: Attention,
    attention_norm: LayerNorm,
    experts: SoftExperts,
    norm: LayerNorm,
    out: Linear,
    frame_stride: usize,
}

impl Block {
    fn new(
        cfg: &SpeakerConfig,
        from: usize,
        [count, channels, bin_stride, frame_stride, expansion]: [usize; 5],
        vb: &ShardedVarBuilder,
    ) -> Result<Self> {
        let (wide, width) = (channels * expansion, cfg.hidden_size);
        let convs = (0..count)
            .map(|i| {
                let (from, stride) = match i {
                    0 => (from, (bin_stride, frame_stride)),
                    _ => (wide, (1, 1)),
                };
                ResidualBlock::new(from, wide, stride, &vb.pp("res_blocks").pp(i))
            })
            .collect::<Result<_>>()?;
        let reduce = (expansion > 1)
            .then(|| -> Result<_> {
                Ok((
                    Conv::new((wide, channels, 1, 1), true, &vb.pp("reduce_conv"))?,
                    BatchNorm::new(channels, &vb.pp("reduce_norm"))?,
                ))
            })
            .transpose()?;
        let features = cfg.in_channels * cfg.num_mel_bins;
        let (positions, layer) = (vb.pp("pos_conv"), vb.pp("layer"));
        let attention = layer.pp("attention");
        let square = |name: &str| linear(width, width, true, &attention.pp(name));
        let conv = positions.pp("conv");
        Ok(Self {
            convs,
            reduce,
            into: pointwise(features, width, true, &vb.pp("reduce_proj"))?,
            into_norm: layer_norm(width, cfg.channel_norm_eps, &vb.pp("reduce_layer_norm"))?,
            positions: conv.get((width, 1, cfg.num_conv_pos_embeddings), "weight")?,
            positions_bias: conv.get(width, "bias")?.reshape((1, width, 1))?,
            positions_norm: BatchNorm::new(width, &positions.pp("norm"))?,
            positions_out: pointwise(width, width, true, &positions.pp("proj"))?,
            attention: Attention {
                q: square("q_proj")?,
                k: square("k_proj")?,
                v: square("v_proj")?,
                out: square("out_proj")?,
                heads: cfg.num_attention_heads,
            },
            attention_norm: layer_norm(width, cfg.layer_norm_eps, &layer.pp("layer_norm"))?,
            experts: SoftExperts::new(cfg, &layer.pp("feed_forward"))?,
            norm: layer_norm(width, cfg.layer_norm_eps, &layer.pp("final_layer_norm"))?,
            out: pointwise(width, features, true, &vb.pp("expansion_proj"))?,
            frame_stride,
        })
    }

    /// `(1, frames, width)` with a wide convolution's look around each step added.
    fn placed(&self, xs: &Tensor) -> Result<Tensor> {
        let ys = xs.transpose(1, 2)?.contiguous()?.conv1d(
            &self.positions,
            self.positions.dim(2)? / 2,
            1,
            1,
            self.positions.dim(0)?,
        )?;
        let ys = self
            .positions_norm
            .forward(&ys.broadcast_add(&self.positions_bias)?)?
            .gelu_erf()?;
        xs + self
            .positions_out
            .forward(&ys.transpose(1, 2)?.contiguous()?)?
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let frames = xs.dim(3)?;
        let mut ys = xs.clone();
        for conv in &self.convs {
            ys = conv.forward(&ys)?;
        }
        if let Some((conv, norm)) = &self.reduce {
            ys = normed(norm, &conv.forward(&ys)?)?;
        }
        let (_, channels, bins, _) = ys.dims4()?;
        let features = by_frame(&ys)?;
        let ys = self.placed(&self.into_norm.forward(&self.into.forward(&features)?)?)?;
        let ys = self
            .attention_norm
            .forward(&(&ys + self.attention.forward(&ys, &ys)?)?)?;
        let ys = self.norm.forward(&(&ys + self.experts.forward(&ys)?)?)?;
        let mut ys = (features + self.out.forward(&ys)?)?;
        if self.frame_stride > 1 {
            let kept = (0..frames)
                .map(|i| (i / self.frame_stride) as i64)
                .collect::<Vec<_>>();
            ys = ys.index_select(&Tensor::new(kept, ys.device())?, 1)?;
        }
        (ys + by_frame(xs)?)?
            .reshape((1, frames, bins, channels))?
            .transpose(1, 3)?
            .contiguous()
    }
}

/// A map `(1, channels, bins, frames)` as `(1, frames, bins * channels)`.
fn by_frame(xs: &Tensor) -> Result<Tensor> {
    xs.transpose(1, 3)?.contiguous()?.flatten_from(2)
}

pub struct SpeakerEncoder {
    stem: Conv,
    stem_norm: BatchNorm,
    stages: Vec<Vec<Block>>,
    // each stage's part of every feature, `(stages, 1, features)`
    weights: Tensor,
    pool: [Linear; 2],
    norm: BatchNorm,
    out: Linear,
    mels: usize,
    device: Device,
}

impl SpeakerEncoder {
    /// `vb` is in f32.
    pub fn new(cfg: &SpeakerConfig, vb: &ShardedVarBuilder) -> Result<Self> {
        let features = cfg.in_channels * cfg.num_mel_bins;
        let mut from = cfg.in_channels;
        let mut stages = Vec::with_capacity(cfg.stage_block_specs.len());
        for (i, specs) in cfg.stage_block_specs.iter().enumerate() {
            let mut stage = Vec::with_capacity(specs.len());
            for (j, &spec) in specs.iter().enumerate() {
                stage.push(Block::new(cfg, from, spec, &vb.pp("stages").pp(i).pp(j))?);
                from = spec[1];
            }
            stages.push(stage);
        }
        let weights = vb
            .get((1, stages.len(), features, 1), "stage_weights")?
            .reshape((stages.len(), features))?;
        let pooling = vb.pp("pooling");
        Ok(Self {
            stem: Conv::new((1, cfg.in_channels, KERNEL, 1), true, &vb.pp("stem_conv"))?,
            stem_norm: BatchNorm::new(cfg.in_channels, &vb.pp("stem_norm"))?,
            weights: ops::softmax(&weights, 0)?.unsqueeze(1)?,
            stages,
            pool: [
                pointwise(features, cfg.bottleneck_size, true, &pooling.pp("conv1"))?,
                pointwise(cfg.bottleneck_size, features, true, &pooling.pp("conv2"))?,
            ],
            norm: BatchNorm::new(2 * features, &vb.pp("norm"))?,
            out: linear(2 * features, cfg.embedding_size, false, &vb.pp("proj"))?,
            mels: cfg.num_mel_bins,
            device: vb.device().clone(),
        })
    }

    /// The embedding `(1, width)` of a clip.
    pub fn embed(&self, clip: &[f32], sample_rate: u32) -> Result<Tensor> {
        let mut samples = resample_hann(clip, sample_rate, RATE).into_owned();
        samples.iter_mut().for_each(|x| *x *= PCM_SCALE);
        let mut rows = fbank_windowed(&samples, RATE, self.mels, FrameWindow::Hamming);
        let frames = rows.len();
        #[allow(clippy::cast_precision_loss)]
        for mel in 0..self.mels {
            let mean = rows.iter().map(|row| row[mel]).sum::<f32>() / frames as f32;
            rows.iter_mut().for_each(|row| row[mel] -= mean);
        }
        let xs = Tensor::from_vec(rows.concat(), (1, 1, frames, self.mels), &self.device)?;
        self.forward(&xs.transpose(2, 3)?.contiguous()?)
    }

    fn forward(&self, mel: &Tensor) -> Result<Tensor> {
        let mut xs = normed(&self.stem_norm, &self.stem.forward(mel)?)?;
        let mut stages = Vec::with_capacity(self.stages.len());
        for stage in &self.stages {
            for block in stage {
                xs = block.forward(&xs)?;
            }
            stages.push(by_frame(&xs)?);
        }
        let xs = Tensor::cat(&stages, 0)?
            .broadcast_mul(&self.weights)?
            .sum_keepdim(0)?;
        let weights = self.pool[1].forward(&self.pool[0].forward(&xs)?.tanh()?)?;
        let weights = ops::softmax(&weights, 1)?;
        let mean = (&weights * &xs)?.sum(1)?;
        let variance = ((weights * xs.sqr()?)?.sum(1)? - mean.sqr()?)?;
        let spread = variance.clamp(VARIANCE_MIN, f64::INFINITY)?.sqrt()?;
        let pooled = Tensor::cat(&[&mean, &spread], 1)?;
        self.out.forward(&self.norm.forward_2d(&pooled)?)
    }
}
