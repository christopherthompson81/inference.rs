//! The alignment heads: a CTC classifier over one encoder block, and a small dilated conv net over a later block and the
//! spectrogram that scores where words start and end.

use inference_tensor::cpu_fallback::ForwardScope;
use inference_tensor::nn::{
    Conv1d, Conv1dConfig, GroupNorm, Linear, Module, VarBuilder, linear, ops,
};
use inference_tensor::{DType, Result, Tensor};

use super::align::ChunkScores;
use super::{AlignmentConfig, EncoderConfig};

const GROUP_NORM_EPS: f64 = 1e-5;
const MEL_KERNEL: usize = 5;
// logits of a word starting and of one ending
const BOUNDARIES: usize = 2;

struct Block {
    norm: GroupNorm,
    conv: Conv1d,
    pointwise: Conv1d,
}

pub struct Heads {
    ctc: Linear,
    encoder_projection: Linear,
    // (1, 1, subsampling factor, hidden)
    subframes: Tensor,
    mel_projection: Conv1d,
    blocks: Vec<Block>,
    classifier: Conv1d,
    layers: [usize; 2],
}

fn same_padded(kernel: usize, dilation: usize) -> Conv1dConfig {
    Conv1dConfig {
        padding: dilation * (kernel / 2),
        dilation,
        ..Default::default()
    }
}

fn conv1d(
    input: usize,
    output: usize,
    kernel: usize,
    config: Conv1dConfig,
    vb: VarBuilder,
) -> Result<Conv1d> {
    Ok(Conv1d::new(
        vb.get((output, input, kernel), "weight")?,
        Some(vb.get(output, "bias")?),
        config,
    ))
}

fn log_sigmoid(x: f32) -> f64 {
    let x = f64::from(x);
    x.min(0.) - (-x.abs()).exp().ln_1p()
}

impl Heads {
    /// `vb` is the checkpoint's `aux_ctc`; the heads run in f32 whatever the model does.
    pub fn new(cfg: &AlignmentConfig, encoder: &EncoderConfig, vb: VarBuilder) -> Result<Self> {
        let vb = vb.to_dtype(DType::F32);
        let (h, wide) = (cfg.hidden_size, encoder.hidden_size);
        let ctc = vb.pp("heads").pp(cfg.word_timestamp_layer).pp("net.1");
        let boundary = vb.pp("boundary_head");
        let plain = Conv1dConfig::default;
        let blocks = cfg
            .word_boundary_dilations
            .iter()
            .enumerate()
            .map(|(i, &dilation)| {
                let vb = boundary.pp("blocks").pp(i);
                let norm = vb.pp("norm");
                Ok(Block {
                    norm: GroupNorm::new(
                        norm.get(h, "weight")?,
                        norm.get(h, "bias")?,
                        h,
                        1,
                        GROUP_NORM_EPS,
                    )?,
                    conv: conv1d(
                        h,
                        h,
                        cfg.kernel_size,
                        same_padded(cfg.kernel_size, dilation),
                        vb.pp("conv"),
                    )?,
                    pointwise: conv1d(h, h, 1, plain(), vb.pp("pw"))?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            ctc: Linear::new(
                ctc.get((cfg.vocab_size, wide, 1), "weight")?.squeeze(2)?,
                Some(ctc.get(cfg.vocab_size, "bias")?),
            ),
            encoder_projection: linear(wide, h, boundary.pp("enc_proj"))?,
            subframes: boundary
                .get((encoder.subsampling_factor, h), "sub")?
                .reshape((1, 1, encoder.subsampling_factor, h))?,
            mel_projection: conv1d(
                encoder.num_mel_bins,
                h,
                MEL_KERNEL,
                same_padded(MEL_KERNEL, 1),
                boundary.pp("mel_proj"),
            )?,
            blocks,
            classifier: conv1d(h, BOUNDARIES, 1, plain(), boundary.pp("out"))?,
            layers: [cfg.word_timestamp_layer, cfg.word_boundary_layer],
        })
    }

    /// The encoder blocks the CTC head and the boundary head read.
    pub fn layers(&self) -> &[usize; 2] {
        &self.layers
    }

    // `(spectrogram frames, 2)` logits
    fn boundaries(&self, encoded: &Tensor, features: &Tensor) -> Result<Tensor> {
        let frames = features.dim(1)?;
        let xs = self
            .encoder_projection
            .forward(encoded)?
            .unsqueeze(2)?
            .broadcast_add(&self.subframes)?
            .flatten(1, 2)?;
        let xs = match frames.checked_sub(xs.dim(1)?) {
            Some(missing) => xs.pad_with_zeros(1, 0, missing)?,
            None => xs.narrow(1, 0, frames)?,
        };
        let mel = features.transpose(1, 2)?.contiguous()?;
        let mut xs = (xs.transpose(1, 2)?.contiguous()? + self.mel_projection.forward(&mel)?)?;
        for block in &self.blocks {
            let ys = block.conv.forward(&block.norm.forward(&xs)?)?;
            xs = (xs + block.pointwise.forward(&ys.gelu_erf()?)?)?;
        }
        self.classifier.forward(&xs)?.squeeze(0)?.t()?.contiguous()
    }

    // the CTC logits `(encoder frames, labels)` and the boundary logits `(spectrogram frames, 2)`
    pub(super) fn logits(&self, states: &[Tensor], features: &Tensor) -> Result<(Tensor, Tensor)> {
        let state = |i: usize| states[i].to_dtype(DType::F32);
        Ok((
            self.ctc.forward(&state(0)?.squeeze(0)?)?,
            self.boundaries(&state(1)?, &features.to_dtype(DType::F32)?)?,
        ))
    }

    /// `states`, the blocks [`Self::layers`] names, and `(1, frames, mels)` features scored for `classes`.
    pub fn scores(
        &self,
        states: &[Tensor],
        features: &Tensor,
        classes: &[u32],
    ) -> Result<ChunkScores> {
        let (logits, boundaries) = self.logits(states, features)?;
        let log_probs = ops::log_softmax(&logits, 1)?
            .index_select(&Tensor::new(classes, logits.device())?, 1)?
            .flatten_all()?;
        let log_probs = ForwardScope::outside(|| log_probs.to_vec1::<f32>())?;
        let boundaries = boundaries.flatten_all()?;
        let boundaries = ForwardScope::outside(|| boundaries.to_vec1::<f32>())?;
        let side = |side: usize| {
            boundaries
                .iter()
                .skip(side)
                .step_by(BOUNDARIES)
                .map(|&x| log_sigmoid(x))
                .collect()
        };
        Ok(ChunkScores {
            frames: features.dim(1)?,
            log_probs,
            starts: side(0),
            ends: side(1),
        })
    }
}
