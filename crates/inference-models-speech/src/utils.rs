#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::io::Write;

use inference_tensor::{Result, Tensor};
use rand::Rng;
use rand_isaac::Isaac64Rng;

use super::bs1770;

pub(crate) fn normalize_loudness(
    wav: &Tensor,
    sample_rate: u32,
    loudness_compressor: bool,
) -> Result<Tensor> {
    let energy = wav.sqr()?.mean_all()?.sqrt()?.to_vec0::<f32>()?;
    if energy < 2e-3 {
        return Ok(wav.clone());
    }
    let wav_array = wav.to_vec1::<f32>()?;
    let mut meter = bs1770::ChannelLoudnessMeter::new(sample_rate);
    meter.push(wav_array.into_iter());
    let power = meter.as_100ms_windows();
    let loudness = match bs1770::gated_mean(power) {
        None => return Ok(wav.clone()),
        Some(gp) => gp.loudness_lkfs() as f64,
    };
    let delta_loudness = -14. - loudness;
    let gain = 10f64.powf(delta_loudness / 20.);
    let wav = (wav * gain)?;
    if loudness_compressor {
        wav.tanh()
    } else {
        Ok(wav)
    }
}

pub trait Sample {
    fn to_i16(&self) -> i16;
}

impl Sample for f32 {
    fn to_i16(&self) -> i16 {
        (self.clamp(-1.0, 1.0) * 32767.0) as i16
    }
}

impl Sample for f64 {
    fn to_i16(&self) -> i16 {
        (self.clamp(-1.0, 1.0) * 32767.0) as i16
    }
}

impl Sample for i16 {
    fn to_i16(&self) -> i16 {
        *self
    }
}

/// `samples` as headerless 16-bit little-endian PCM.
pub fn pcm16_bytes(samples: &[f32]) -> Vec<u8> {
    samples
        .iter()
        .flat_map(|sample| sample.to_i16().to_le_bytes())
        .collect()
}

pub fn write_pcm_as_wav<W: Write, S: Sample>(
    w: &mut W,
    samples: &[S],
    sample_rate: u32,
    n_channels: u16,
) -> std::io::Result<()> {
    let len = 12u32; // header
    let len = len + 24u32; // fmt
    let len = len + samples.len() as u32 * 2 + 8; // data
    let bytes_per_second = sample_rate * 2 * n_channels as u32;
    w.write_all(b"RIFF")?;
    w.write_all(&(len - 8).to_le_bytes())?; // total length minus 8 bytes
    w.write_all(b"WAVE")?;

    // Format block
    w.write_all(b"fmt ")?;
    w.write_all(&16u32.to_le_bytes())?; // block len minus 8 bytes
    w.write_all(&1u16.to_le_bytes())?; // PCM
    w.write_all(&n_channels.to_le_bytes())?; // one channel
    w.write_all(&sample_rate.to_le_bytes())?;
    w.write_all(&bytes_per_second.to_le_bytes())?;
    let block_align = 2 * n_channels;
    w.write_all(&block_align.to_le_bytes())?; // 2 bytes of data per sample
    w.write_all(&16u16.to_le_bytes())?; // bits per sample

    // Data block
    w.write_all(b"data")?;
    w.write_all(&(samples.len() as u32 * 2).to_le_bytes())?;
    for sample in samples.iter() {
        w.write_all(&sample.to_i16().to_le_bytes())?
    }
    Ok(())
}

/// Divides the likelihood of the tokens `seen`, once for each time a token is among them.
pub fn penalize(logits: &mut [f32], seen: &[u32], penalty: f32) {
    for &id in seen {
        let logit = &mut logits[id as usize];
        *logit = if *logit < 0.0 {
            *logit * penalty
        } else {
            *logit / penalty
        };
    }
}

/// Which tokens can be drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Likeliest {
    pub temperature: f32,
    /// 0 for all.
    pub top_k: usize,
    pub top_p: f32,
    /// Kept however much of the mass they have.
    pub least: usize,
}

/// Draws from the `top_k` likeliest (0 for all) within `top_p` of the mass; a temperature of 0 takes the likeliest.
pub fn sample_token(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut Isaac64Rng,
) -> u32 {
    let among = Likeliest {
        temperature,
        top_k,
        top_p,
        least: 1,
    };
    sample_among(logits, &among, rng)
}

/// [`sample_token`] of the tokens `among` keeps.
pub fn sample_among(logits: &[f32], among: &Likeliest, rng: &mut Isaac64Rng) -> u32 {
    let argmax = || {
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i)
    };
    if among.temperature <= 0.0 {
        return u32::try_from(argmax()).expect("vocab fits u32");
    }
    let (ranked, probs) = likeliest(logits, among);
    let mut draw: f32 = rng.random();
    for (p, (i, _)) in probs.iter().zip(&ranked) {
        draw -= p;
        if draw <= 0.0 {
            return u32::try_from(*i).expect("vocab fits u32");
        }
    }
    u32::try_from(ranked.last().map_or_else(argmax, |r| r.0)).expect("vocab fits u32")
}

/// Leaves only what [`sample_token`] would draw from; a temperature of 0 filters as 1 does.
pub fn keep_top(logits: &mut [f32], temperature: f32, top_k: usize, top_p: f32) {
    let temperature = if temperature > 0.0 { temperature } else { 1.0 };
    let among = Likeliest {
        temperature,
        top_k,
        top_p,
        least: 1,
    };
    let (ranked, _) = likeliest(logits, &among);
    let kept: Vec<(usize, f32)> = ranked.iter().map(|&(i, _)| (i, logits[i])).collect();
    logits.fill(f32::NEG_INFINITY);
    for (i, logit) in kept {
        logits[i] = logit;
    }
}

/// The tokens kept, by likelihood, with their logits over the temperature, and their probabilities.
pub(crate) fn likeliest(logits: &[f32], among: &Likeliest) -> (Vec<(usize, f32)>, Vec<f32>) {
    let &Likeliest {
        temperature,
        top_k,
        top_p,
        least,
    } = among;
    let mut ranked: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(_, l)| l.is_finite())
        .map(|(i, &l)| (i, l / temperature))
        .collect();
    let by_likelihood = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1);
    // a vocabulary is much longer than what is kept of it
    if top_k > 0 && top_k < ranked.len() {
        ranked.select_nth_unstable_by(top_k, by_likelihood);
        ranked.truncate(top_k);
    }
    ranked.sort_unstable_by(by_likelihood);
    let max = ranked.first().map_or(0.0, |r| r.1);
    let mut probs: Vec<f32> = ranked.iter().map(|r| (r.1 - max).exp()).collect();
    let total: f32 = probs.iter().sum();
    probs.iter_mut().for_each(|p| *p /= total);
    if top_p < 1.0 {
        let mut mass = 0.0;
        let keep = probs
            .iter()
            .position(|&p| {
                mass += p;
                mass >= top_p
            })
            .map_or(probs.len(), |i| (i + 1).max(least).min(probs.len()));
        probs.truncate(keep);
        ranked.truncate(keep);
        let total: f32 = probs.iter().sum();
        probs.iter_mut().for_each(|p| *p /= total);
    }
    (ranked, probs)
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;

    use super::*;

    #[test]
    fn greedy_and_top_k_sampling() {
        let mut rng = Isaac64Rng::seed_from_u64(7);
        let logits = [0.0, 5.0, 1.0, f32::NEG_INFINITY];
        assert_eq!(sample_token(&logits, 0.0, 0, 1.0, &mut rng), 1);
        for _ in 0..50 {
            assert_eq!(sample_token(&logits, 1.0, 1, 1.0, &mut rng), 1);
            assert_ne!(sample_token(&logits, 1.0, 3, 1.0, &mut rng), 3);
        }
    }

    #[test]
    fn the_least_kept_can_be_drawn_past_the_mass() {
        let mut rng = Isaac64Rng::seed_from_u64(7);
        let logits = [2.0, 1.0, 0.0, -1.0];
        let mut drawn = |least| {
            let among = Likeliest {
                temperature: 1.0,
                top_k: 0,
                top_p: 0.1,
                least,
            };
            let mut seen = [false; 4];
            (0..200).for_each(|_| seen[sample_among(&logits, &among, &mut rng) as usize] = true);
            seen
        };
        assert_eq!(drawn(1), [true, false, false, false]);
        assert_eq!(drawn(3), [true, true, true, false]);
    }

    #[test]
    fn only_the_likeliest_are_kept() {
        const GONE: f32 = f32::NEG_INFINITY;
        let kept = |temperature, top_k, top_p| {
            let mut logits = [0.0, 5.0, 1.0, 4.0];
            keep_top(&mut logits, temperature, top_k, top_p);
            logits
        };
        assert_eq!(kept(1.0, 2, 1.0), [GONE, 5.0, GONE, 4.0]);
        assert_eq!(kept(1.0, 0, 0.7), [GONE, 5.0, GONE, GONE]);
        assert_eq!(kept(0.0, 0, 0.7), [GONE, 5.0, GONE, GONE]);
        assert_eq!(kept(2.0, 0, 0.7), [GONE, 5.0, GONE, 4.0]);
    }
}
