//! What `scripts/speech_reference.py` draws, drawn again here, and how goldens of speech are compared.

use std::collections::HashMap;

use inference_tensor::{DType, Device, Tensor};

/// A weight the fixture names and the script drew.
#[derive(serde::Deserialize)]
pub struct Weight {
    pub name: String,
    pub shape: Vec<usize>,
    pub scale: f32,
    pub seed: u64,
}

/// `noise` of the script.
pub fn noise(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    (0..len as u64)
        .map(|i| {
            let mut z = (i + (seed << 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 40) as f32 / (1u32 << 23) as f32 - 1.0) * scale
        })
        .collect()
}

pub fn drawn(weights: &[Weight]) -> anyhow::Result<HashMap<String, Tensor>> {
    weights
        .iter()
        .map(|weight| {
            let values = noise(weight.seed, weight.shape.iter().product(), weight.scale);
            let tensor = Tensor::from_vec(values, weight.shape.as_slice(), &Device::Cpu)?;
            Ok((weight.name.clone(), tensor))
        })
        .collect()
}

/// `Draws.uniform` of the script: the n-th call draws from seed `first + n`.
pub fn uniform(first: u64) -> impl FnMut(usize) -> Vec<f32> {
    let mut seed = first;
    move |len| {
        seed += 1;
        noise(seed - 1, len, 1.0)
            .into_iter()
            .map(|x| f32::midpoint(x, 1.0))
            .collect()
    }
}

/// `clip` of the script: noise of each length and scale in turn.
pub fn clip(segments: &[(usize, f32)], first_seed: u64) -> Vec<f32> {
    segments
        .iter()
        .zip(first_seed..)
        .flat_map(|(&(len, scale), seed)| noise(seed, len, scale))
        .collect()
}

/// The largest difference from every `stride`th sample of the reference, as a part of its largest.
pub fn samples_off_by(samples: &[f32], stride: usize, expected: &[f32]) -> anyhow::Result<f32> {
    let ours = samples.iter().step_by(stride).copied().collect::<Vec<_>>();
    anyhow::ensure!(
        ours.len() == expected.len(),
        "{} samples kept for {}",
        ours.len(),
        expected.len()
    );
    let largest = expected.iter().fold(0f32, |max, x| max.max(x.abs()));
    let apart = ours.iter().zip(expected).map(|(a, b)| (a - b).abs());
    Ok(apart.fold(0f32, f32::max) / largest)
}

pub fn values(xs: &Tensor) -> anyhow::Result<Vec<f32>> {
    Ok(xs.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?)
}

/// Collects what is off by more than a tolerance.
pub struct Checks {
    pub device: String,
    pub tol: f32,
    pub failures: Vec<String>,
}

impl Checks {
    pub fn off(&mut self, part: &str, off: f32, tol: f32) {
        let line = format!("{}: {part} off by {off}", self.device);
        eprintln!("{line}");
        if off > tol {
            self.failures.push(line);
        }
    }

    pub fn values(
        &mut self,
        part: &str,
        ours: &[f32],
        stride: usize,
        kept: &[f32],
    ) -> anyhow::Result<()> {
        self.off(part, samples_off_by(ours, stride, kept)?, self.tol);
        Ok(())
    }

    pub fn chances(&mut self, part: &str, ours: &[(u32, f32)], kept: &[(u32, f32)]) {
        let of = |id: u32, chances: &[(u32, f32)]| {
            let found = chances.iter().find(|(other, _)| *other == id);
            found.map_or(0.0, |(_, chance)| *chance)
        };
        let ids = ours.iter().chain(kept).map(|(id, _)| *id);
        let off = ids.map(|id| (of(id, ours) - of(id, kept)).abs());
        self.off(part, off.fold(0.0, f32::max), self.tol);
    }
}
