//! The authors' clean-up of clips and speech (pydub's silence search): 16-bit samples, whole milliseconds, a threshold on
//! each window's level.

use std::borrow::Cow;

const THRESHOLD_DB: f64 = -50.0;
const FULL_SCALE: f64 = 32768.0;
// how far apart silent windows are tried, and how long the ones at the edges are, in milliseconds
const SEEK_MS: usize = 10;
const EDGE_MS: usize = 10;
// a gap between joined pieces of speech, a third of it faded out, a third silent and a third faded in
const JOIN_SECONDS: f64 = 0.3;

struct Clip {
    samples: Vec<i16>,
    rate: usize,
}

impl Clip {
    #[allow(clippy::cast_possible_truncation)]
    fn new(samples: &[f32], rate: usize) -> Self {
        let samples = samples
            .iter()
            .map(|x| (x * 32768.0).clamp(-32768.0, 32767.0) as i16)
            .collect();
        Self { samples, rate }
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    #[allow(clippy::cast_sign_loss)]
    fn millis(&self) -> usize {
        // Python's round: halves to even
        (1000.0 * (self.samples.len() as f64 / self.rate as f64)).round_ties_even() as usize
    }

    // a length that rounded up to its last millisecond is filled with zeros
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    #[allow(clippy::cast_sign_loss)]
    fn slice(&self, start: usize, end: usize) -> Cow<'_, [i16]> {
        let len = self.millis();
        let at = |ms: usize| (ms.min(len) as f64 * (self.rate as f64 / 1000.0)) as usize;
        let (start, end) = (at(start), at(end).max(at(start)));
        let samples = &self.samples[start.min(self.samples.len())..end.min(self.samples.len())];
        if samples.is_empty() || samples.len() == end - start {
            return Cow::Borrowed(samples);
        }
        let mut samples = samples.to_vec();
        samples.resize(end - start, 0);
        Cow::Owned(samples)
    }

    fn silent_ranges(&self, min_ms: usize) -> Vec<(usize, usize)> {
        let len = self.millis();
        if len < min_ms {
            return Vec::new();
        }
        let quiet = 10f64.powf(THRESHOLD_DB / 20.0) * FULL_SCALE;
        let last = len - min_ms;
        let odd_end = (!last.is_multiple_of(SEEK_MS)).then_some(last);
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut previous = 0;
        for start in (0..=last).step_by(SEEK_MS).chain(odd_end) {
            if level(&self.slice(start, start + min_ms)) > quiet {
                continue;
            }
            match ranges.last_mut() {
                Some(range) if start <= previous + min_ms => range.1 = start + min_ms,
                _ => ranges.push((start, start + min_ms)),
            }
            previous = start;
        }
        ranges
    }

    fn spoken_ranges(&self, min_silence_ms: usize) -> Vec<(usize, usize)> {
        let len = self.millis();
        let silent = self.silent_ranges(min_silence_ms);
        if silent.is_empty() {
            return vec![(0, len)];
        }
        let mut spoken = Vec::with_capacity(silent.len() + 1);
        let mut from = 0;
        for (start, end) in silent {
            if (from, start) != (0, 0) {
                spoken.push((from, start));
            }
            from = end;
        }
        if from != len {
            spoken.push((from, len));
        }
        spoken
    }

    // the speech with at most `keep` ms of each silence between it, halves of a shorter one to either side
    fn without_long_silences(&self, keep: usize) -> Self {
        let mut ranges = self
            .spoken_ranges(keep)
            .into_iter()
            .map(|(start, end)| (start as i64 - keep as i64, (end + keep) as i64))
            .collect::<Vec<_>>();
        for i in 1..ranges.len() {
            if ranges[i].0 < ranges[i - 1].1 {
                let middle = (ranges[i - 1].1 + ranges[i].0).div_euclid(2);
                ranges[i - 1].1 = middle;
                ranges[i].0 = middle;
            }
        }
        #[allow(clippy::cast_sign_loss)]
        let samples = ranges
            .into_iter()
            .flat_map(|(start, end)| {
                self.slice(start.max(0) as usize, end.max(0) as usize)
                    .into_owned()
            })
            .collect();
        Self {
            samples,
            rate: self.rate,
        }
    }

    fn trim_start(&mut self, keep: usize) {
        let len = self.millis();
        let quiet = |at: usize| {
            let level = level(&self.slice(at, at + EDGE_MS));
            level == 0.0 || 20.0 * (level / FULL_SCALE).log10() < THRESHOLD_DB
        };
        let mut silent = 0;
        while silent < len && quiet(silent) {
            silent += EDGE_MS;
        }
        let from = silent.min(len).saturating_sub(keep);
        self.samples = self.slice(from, len).into_owned();
    }
}

// `audioop.rms`: a whole number
#[allow(clippy::cast_precision_loss)]
fn level(samples: &[i16]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum = samples.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
    (sum / samples.len() as f64).sqrt().floor()
}

/// `samples` with no silence inside longer than `inside` ms, and at most `lead` and `trail` ms of it at the ends.
pub fn remove_silence(
    samples: &[f32],
    rate: usize,
    inside: usize,
    lead: usize,
    trail: usize,
) -> Vec<f32> {
    let mut clip = Clip::new(samples, rate).without_long_silences(inside);
    clip.trim_start(lead);
    clip.samples.reverse();
    clip.trim_start(trail);
    clip.samples.reverse();
    clip.samples
        .into_iter()
        .map(|x| f32::from(x) / 32768.0)
        .collect()
}

// numpy's linspace(0, 1, n)
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn ramp(i: usize, n: usize) -> f32 {
    if n < 2 {
        return 0.0;
    }
    (i as f64 * (1.0 / (n - 1) as f64)) as f32
}

fn fade_in(samples: &mut [f32], len: usize) {
    for (i, x) in samples.iter_mut().take(len).enumerate() {
        *x *= ramp(i, len);
    }
}

// a one-sample fade out leaves its sample as it was
fn fade_out(samples: &mut [f32], len: usize) {
    if len > 1 {
        for (i, x) in samples.iter_mut().rev().take(len).enumerate() {
            *x *= ramp(i, len);
        }
    }
}

/// Fades both ends over `fade` samples and puts `pad` zeros around.
pub fn fade_and_pad(mut samples: Vec<f32>, fade: usize, pad: usize) -> Vec<f32> {
    if samples.is_empty() {
        return samples;
    }
    let fade = fade.min(samples.len() / 2);
    fade_in(&mut samples, fade);
    fade_out(&mut samples, fade);
    let mut out = vec![0.0; pad];
    out.append(&mut samples);
    out.resize(out.len() + pad, 0.0);
    out
}

/// Pieces of speech one after the other, each join faded through silence.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
#[allow(clippy::cast_sign_loss)]
pub fn join(pieces: Vec<Vec<f32>>, rate: usize) -> Vec<f32> {
    let fade = (JOIN_SECONDS * rate as f64) as usize / 3;
    let mut pieces = pieces.into_iter();
    let mut joined = pieces.next().unwrap_or_default();
    for mut piece in pieces {
        let len = fade.min(joined.len());
        fade_out(&mut joined, len);
        joined.resize(joined.len() + fade, 0.0);
        let len = fade.min(piece.len());
        fade_in(&mut piece, len);
        joined.append(&mut piece);
    }
    joined
}
