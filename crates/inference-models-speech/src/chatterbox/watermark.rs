//! Perth's implicit watermark (Resemble AI, MIT), which the authors' code puts in all that Chatterbox says: a small
//! network adds to the magnitudes below 2 kHz what an ear does not notice and Perth's detector does.

use std::collections::HashMap;
use std::path::Path;

use inference_audio::fft::plan_forward_f32;
use inference_audio::mel::resample_poly;
use inference_tensor::nn::ops::leaky_relu;
use inference_tensor::nn::{Conv1d, Conv1dConfig, Module, VarBuilder};
use inference_tensor::pickle::PthTensors;
use inference_tensor::{DType, Device, Result, Tensor};
use rayon::prelude::*;
use rustfft::num_complex::Complex;

use crate::weight_norm::conv1d;

const RATE: u32 = 32_000;
const N_FFT: usize = 2048;
const BINS: usize = N_FFT / 2 + 1;
const HOP: usize = 320;
const SLOPE: f64 = 0.01;
// decibels run from this floor to a headroom over full scale, as 0 to 1
const FLOOR_DB: f32 = -180.0;
const HEADROOM_DB: f32 = 15.0;
const LEAST_MAGNITUDE: f32 = 1e-9;
const LARGEST_DECADES: f32 = 10.0;
// frames under this part of the fullest one are left alone
const AUDIBLE: f32 = 0.05;
const STATE_DICT: &str = "model";

pub struct Watermark {
    layers: Vec<Conv1d>,
    bins: usize,
    device: Device,
}

fn window() -> Vec<f32> {
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    (0..N_FFT)
        .map(|n| (0.5 - 0.5 * (std::f64::consts::TAU * n as f64 / N_FFT as f64).cos()) as f32)
        .collect()
}

/// `torch.stft(center=True)`'s frames.
fn spectra(samples: &[f32]) -> Vec<Vec<Complex<f32>>> {
    let (fft, window) = (plan_forward_f32(N_FFT), window());
    let last = samples.len() - 1;
    let at = |i: usize| match i.checked_sub(N_FFT / 2) {
        None => samples[N_FFT / 2 - i],
        Some(i) if i > last => samples[2 * last - i],
        Some(i) => samples[i],
    };
    (0..=samples.len() / HOP)
        .into_par_iter()
        .map(|t| {
            let mut frame = (0..N_FFT)
                .map(|n| Complex::new(at(t * HOP + n) * window[n], 0.0))
                .collect::<Vec<_>>();
            fft.process(&mut frame);
            frame.truncate(BINS);
            frame
        })
        .collect()
}

/// `torch.istft(center=True)`.
fn samples(spectra: &[Vec<Complex<f32>>]) -> Vec<f32> {
    let (fft, window) = (plan_forward_f32(N_FFT), window());
    #[allow(clippy::cast_precision_loss)]
    let scale = 1.0 / N_FFT as f32;
    let frames = spectra
        .par_iter()
        .map(|bins| {
            // the inverse of a real signal's spectrum is the forward transform of its conjugate
            let mut frame = vec![Complex::new(0f32, 0f32); N_FFT];
            for (k, bin) in bins.iter().enumerate() {
                frame[k] = bin.conj();
                if k > 0 && k < BINS - 1 {
                    frame[N_FFT - k] = *bin;
                }
            }
            frame[0].im = 0.0;
            frame[BINS - 1].im = 0.0;
            fft.process(&mut frame);
            frame.iter().map(|x| x.re * scale).collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let total = N_FFT + HOP * (spectra.len() - 1);
    let (mut sum, mut weight) = (vec![0f32; total], vec![0f32; total]);
    for (t, frame) in frames.iter().enumerate() {
        for (n, (x, w)) in frame.iter().zip(&window).enumerate() {
            sum[t * HOP + n] += x * w;
            weight[t * HOP + n] += w * w;
        }
    }
    let kept = N_FFT / 2..total - N_FFT / 2;
    kept.map(|i| sum[i] / weight[i]).collect()
}

impl Watermark {
    /// The `.pth.tar` Perth publishes.
    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        let file = PthTensors::new(path, Some(STATE_DICT))?;
        let tensors = file
            .tensor_infos()
            .keys()
            .filter_map(|name| Some((name.clone(), file.get(name).transpose()?)))
            .map(|(name, tensor)| Ok((name, tensor?)))
            .collect::<Result<HashMap<_, _>>>()?;
        Self::new(&VarBuilder::from_tensors(tensors, DType::F32, device))
    }

    pub fn new(vb: &VarBuilder) -> Result<Self> {
        let layers = (0..)
            .map(|i| vb.pp("encoder").pp("layers").pp(i).pp("conv"))
            .take_while(|vb| vb.contains_tensor("weight"))
            .map(|vb| {
                let (to, from, kernel) = vb.get_unchecked("weight")?.dims3()?;
                let same = Conv1dConfig {
                    padding: kernel / 2,
                    ..Default::default()
                };
                conv1d(from, to, kernel, same, vb)
            })
            .collect::<Result<Vec<_>>>()?;
        let Some(last) = layers.last() else {
            inference_tensor::bail!("the watermark's weights have no `encoder.layers`")
        };
        Ok(Self {
            bins: last.weight().dim(0)?,
            layers,
            device: vb.device().clone(),
        })
    }

    /// Marks samples at the rate the network reads.
    fn mark(&self, clean: &[f32]) -> Result<Vec<f32>> {
        let mut spectra = spectra(clean);
        let frames = spectra.len();
        let levels = spectra
            .iter()
            .map(|bins| {
                let level = |bin: &Complex<f32>| {
                    let db = 20.0 * bin.norm().max(LEAST_MAGNITUDE).log10();
                    (db - FLOOR_DB) / (HEADROOM_DB - FLOOR_DB)
                };
                bins.iter().map(level).collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let sums = levels
            .iter()
            .map(|row| row.iter().sum::<f32>())
            .collect::<Vec<_>>();
        let audible = sums.iter().copied().fold(f32::NEG_INFINITY, f32::max) * AUDIBLE;
        let heard = levels
            .iter()
            .flat_map(|row| row[..self.bins].iter().copied())
            .collect::<Vec<_>>();
        let mut xs = Tensor::from_vec(heard, (1, frames, self.bins), &self.device)?
            .transpose(1, 2)?
            .contiguous()?;
        for (i, layer) in self.layers.iter().enumerate() {
            xs = layer.forward(&xs)?;
            if i + 1 < self.layers.len() {
                xs = leaky_relu(&xs, SLOPE)?;
            }
        }
        let added = xs.transpose(1, 2)?.squeeze(0)?.to_vec2::<f32>()?;
        for (t, bins) in spectra.iter_mut().enumerate() {
            for (k, bin) in bins.iter_mut().enumerate() {
                let mut level = levels[t][k];
                if k < self.bins && sums[t] > audible {
                    level += added[t][k];
                }
                let db = level * (HEADROOM_DB - FLOOR_DB) + FLOOR_DB;
                let magnitude = 10f32.powf((db / 20.0).min(LARGEST_DECADES));
                *bin = Complex::from_polar(magnitude, bin.arg());
            }
        }
        Ok(samples(&spectra))
    }

    /// `clean` at `rate`, marked.
    pub fn apply(&self, clean: &[f32], rate: u32) -> Result<Vec<f32>> {
        let mut wide = resample_poly(clean, rate, RATE).into_owned();
        // whole frames, and no less than the reflections at its ends need
        let len = wide.len().next_multiple_of(HOP).max(N_FFT);
        wide.resize(len, 0.0);
        let mut marked = resample_poly(&self.mark(&wide)?, RATE, rate).into_owned();
        marked.truncate(clean.len());
        Ok(marked)
    }
}
