//! The speaker embedding T3 speaks from: a GE2E LSTM over overlapping windows of a clip's mel powers.

use inference_audio::whisper::WhisperLogMel;
use inference_tensor::nn::{Linear, Module, VarBuilder, linear};
use inference_tensor::{D, Device, IndexOp, Result, Tensor};
use rayon::prelude::*;

use super::RATE_16K;
use crate::kokoro::lstm::Direction;

const LAYERS: usize = 3;
const MEL: WhisperLogMel = WhisperLogMel {
    sample_rate: RATE_16K,
    n_fft: 400,
    hop_length: 160,
    n_mels: 40,
};
const WINDOW: usize = 160;
// 1.3 windows a second
const STEP: usize = 77;
const MIN_COVERAGE: f32 = 0.8;
// silence at either end more than this far under the loudest frame is cut, in librosa's frames
const TRIM_DB: f32 = 20.0;
const TRIM_FRAME: usize = 2048;
const TRIM_HOP: usize = 512;
const TRIM_FLOOR: f32 = 1e-5;

pub struct VoiceEncoder {
    layers: Vec<Direction>,
    proj: Linear,
}

/// `librosa.effects.trim`.
fn trimmed(samples: &[f32]) -> &[f32] {
    let pad = TRIM_FRAME / 2;
    #[allow(clippy::cast_precision_loss)]
    let level = |t: usize| {
        let (start, end) = (t * TRIM_HOP, t * TRIM_HOP + TRIM_FRAME);
        let inside =
            &samples[start.saturating_sub(pad)..end.saturating_sub(pad).min(samples.len())];
        let rms = (inside.iter().map(|x| x * x).sum::<f32>() / TRIM_FRAME as f32).sqrt();
        20.0 * rms.max(TRIM_FLOOR).log10()
    };
    let levels = (0..=samples.len() / TRIM_HOP)
        .map(level)
        .collect::<Vec<_>>();
    let loudest = levels.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let loud = |db: &f32| *db > loudest - TRIM_DB;
    match (levels.iter().position(loud), levels.iter().rposition(loud)) {
        (Some(first), Some(last)) => {
            &samples[first * TRIM_HOP..((last + 1) * TRIM_HOP).min(samples.len())]
        }
        _ => samples,
    }
}

// how many windows cover `frames`, the last one kept when enough of it is filled
fn windows(frames: usize) -> usize {
    let past = (frames + STEP).saturating_sub(WINDOW);
    let (whole, rest) = (past / STEP, past % STEP);
    #[allow(clippy::cast_precision_loss)]
    let covered = (rest + WINDOW - STEP) as f32 / WINDOW as f32;
    whole + usize::from(whole == 0 || covered >= MIN_COVERAGE)
}

impl VoiceEncoder {
    /// Runs on the host, where its small recurrence is fastest: `vb` is on the CPU.
    pub fn new(vb: &VarBuilder) -> Result<Self> {
        let lstm = vb.pp("lstm");
        let (out, hidden) = vb.pp("proj").get_unchecked("weight")?.dims2()?;
        let layers = (0..LAYERS)
            .map(|i| {
                let from = if i == 0 { MEL.n_mels } else { hidden };
                Direction::new(from, hidden, &format!("l{i}"), &lstm)
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            layers,
            proj: linear(hidden, out, vb.pp("proj"))?,
        })
    }

    fn window(&self, mels: &[Vec<f32>]) -> Result<Tensor> {
        let mut rows = mels.concat();
        rows.resize(WINDOW * MEL.n_mels, 0.0);
        let mut xs = Tensor::from_vec(rows, (1, WINDOW, MEL.n_mels), &Device::Cpu)?;
        for layer in &self.layers {
            xs = layer.run(&xs, false)?;
        }
        unit(&self.proj.forward(&xs.i((.., WINDOW - 1))?)?.relu()?)
    }

    /// The unit embedding `(1, width)` of 16 kHz samples.
    pub fn embed(&self, samples: &[f32]) -> Result<Tensor> {
        let samples = trimmed(samples);
        let mels = MEL.powers(samples, 0..MEL.frame_count(samples.len()) + 1);
        let embeds = (0..windows(mels.len()))
            .into_par_iter()
            .map(|i| {
                let start = (i * STEP).min(mels.len());
                self.window(&mels[start..(start + WINDOW).min(mels.len())])
            })
            .collect::<Result<Vec<_>>>()?;
        unit(&Tensor::cat(&embeds, 0)?.mean_keepdim(0)?)
    }
}

fn unit(xs: &Tensor) -> Result<Tensor> {
    xs.broadcast_div(&xs.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?)
}
