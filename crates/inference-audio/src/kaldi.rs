//! Kaldi's log-mel filterbank at the settings `torchaudio.compliance.kaldi.fbank` has by default, which speaker encoders
//! trained on it read: 25 ms frames every 10 ms, no centering, no dither.

use rayon::prelude::*;

use crate::fft::{Complex32, plan_forward_f32};
use crate::mel::FilterBands;

const FRAME_SECONDS: f32 = 0.025;
const HOP_SECONDS: f32 = 0.010;
const PREEMPHASIS: f32 = 0.97;
const LOW_HERTZ: f32 = 20.0;
const POVEY_POWER: f32 = 0.85;
const HAMMING: f64 = 0.54;

fn mel(hertz: f32) -> f32 {
    1127.0 * (1.0 + hertz / 700.0).ln()
}

// triangles in mel over the bins below Nyquist, which Kaldi leaves out
fn filterbank(sample_rate: f32, n_fft: usize, n_mels: usize) -> Vec<Vec<f32>> {
    let (low, high) = (mel(LOW_HERTZ), mel(sample_rate / 2.0));
    let step = (high - low) / (n_mels + 1) as f32;
    let bins = (0..n_fft / 2)
        .map(|i| mel(sample_rate / n_fft as f32 * i as f32))
        .collect::<Vec<_>>();
    (0..n_mels)
        .map(|m| {
            let left = low + m as f32 * step;
            let (center, right) = (left + step, left + 2.0 * step);
            bins.iter()
                .map(|&bin| {
                    let (up, down) = ((bin - left) / step, (right - bin) / (right - center));
                    up.min(down).max(0.0)
                })
                .collect()
        })
        .collect()
}

/// What a frame is weighed by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameWindow {
    /// Kaldi's own, a Hann window to a power.
    Povey,
    Hamming,
}

impl FrameWindow {
    fn at(self, angle: f64) -> f32 {
        match self {
            Self::Povey => ((0.5 - 0.5 * angle.cos()) as f32).powf(POVEY_POWER),
            Self::Hamming => (HAMMING - (1.0 - HAMMING) * angle.cos()) as f32,
        }
    }
}

/// `[frames][n_mels]` natural-log mel powers of mono `samples`; none when they are shorter than a frame.
pub fn fbank(samples: &[f32], sample_rate: u32, n_mels: usize) -> Vec<Vec<f32>> {
    fbank_windowed(samples, sample_rate, n_mels, FrameWindow::Povey)
}

/// As [`fbank`], with another window.
pub fn fbank_windowed(
    samples: &[f32],
    sample_rate: u32,
    n_mels: usize,
    window: FrameWindow,
) -> Vec<Vec<f32>> {
    let rate = sample_rate as f32;
    let (len, hop) = (
        (rate * FRAME_SECONDS) as usize,
        (rate * HOP_SECONDS) as usize,
    );
    if samples.len() < len {
        return Vec::new();
    }
    let n_fft = len.next_power_of_two();
    let window = (0..len)
        .map(|n| window.at(2.0 * std::f64::consts::PI * n as f64 / (len - 1) as f64))
        .collect::<Vec<_>>();
    let bands = FilterBands::new(&filterbank(rate, n_fft, n_mels));
    let fft = plan_forward_f32(n_fft);
    (0..=(samples.len() - len) / hop)
        .into_par_iter()
        .map(|t| {
            let frame = &samples[t * hop..t * hop + len];
            let mean = frame.iter().sum::<f32>() / len as f32;
            let at = |n: usize| frame[n] - mean;
            let mut buffer = vec![Complex32::new(0.0, 0.0); n_fft];
            for (n, slot) in buffer[..len].iter_mut().enumerate() {
                slot.re = (at(n) - PREEMPHASIS * at(n.saturating_sub(1))) * window[n];
            }
            fft.process(&mut buffer);
            let power: Vec<f32> = buffer.iter().map(Complex32::norm_sqr).collect();
            bands
                .sums(&power)
                .map(|power| power.max(f32::EPSILON).ln())
                .collect()
        })
        .collect()
}
