use anyhow::Result;

use crate::fft::{Complex32, plan_forward_f32};

const MIN_LOG_HERTZ: f32 = 1000.0;
const MIN_LOG_MEL: f32 = 15.0;
// 27 / ln(6.4) and its inverse, the Slaney scale's log steps above 1 kHz
const MELS_PER_LOG_HERTZ: f32 = 27.0 / 1.856_298;
const LOG_HERTZ_PER_MEL: f32 = 1.856_298 / 27.0;

/// Slaney mel scale: Hz to mel.
pub fn hertz_to_mel(freq: f32) -> f32 {
    if freq >= MIN_LOG_HERTZ {
        MIN_LOG_MEL + (freq / MIN_LOG_HERTZ).ln() * MELS_PER_LOG_HERTZ
    } else {
        3.0 * freq / 200.0
    }
}

/// Slaney mel scale: mel to Hz.
pub fn mel_to_hertz(mel: f32) -> f32 {
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HERTZ * (LOG_HERTZ_PER_MEL * (mel - MIN_LOG_MEL)).exp()
    } else {
        200.0 * mel / 3.0
    }
}

/// `[n_mels][n_fft / 2 + 1]` Slaney filters over 0 to Nyquist with Slaney area normalization, as librosa's
/// `filters.mel(norm="slaney")` and `mistral_common`'s `mel_filter_bank` build them.
pub fn slaney_filterbank(sample_rate: u32, n_fft: usize, n_mels: usize) -> Vec<Vec<f32>> {
    slaney_filterbank_to(sample_rate, n_fft, n_mels, sample_rate as f32 / 2.0)
}

/// [`slaney_filterbank`] over 0 to `f_max`.
pub fn slaney_filterbank_to(
    sample_rate: u32,
    n_fft: usize,
    n_mels: usize,
    f_max: f32,
) -> Vec<Vec<f32>> {
    let n_freqs = n_fft / 2 + 1;
    let nyquist = sample_rate as f32 / 2.0;
    let fft_freqs: Vec<f32> = (0..n_freqs)
        .map(|i| i as f32 * nyquist / (n_freqs - 1) as f32)
        .collect();
    let (mel_min, mel_max) = (hertz_to_mel(0.0), hertz_to_mel(f_max));
    let filter_freqs: Vec<f32> = (0..n_mels + 2)
        .map(|i| mel_to_hertz(mel_min + (mel_max - mel_min) * i as f32 / (n_mels + 1) as f32))
        .collect();
    let filter_diff: Vec<f32> = filter_freqs.windows(2).map(|w| w[1] - w[0]).collect();
    (0..n_mels)
        .map(|m| {
            let enorm = 2.0 / (filter_freqs[m + 2] - filter_freqs[m]);
            fft_freqs
                .iter()
                .map(|&f| {
                    let rising = (f - filter_freqs[m]) / filter_diff[m];
                    let falling = (filter_freqs[m + 2] - f) / filter_diff[m + 1];
                    0f32.max(rising.min(falling)) * enorm
                })
                .collect()
        })
        .collect()
}

/// Filters by the bins each weighs, a few of the spectrum's: the first of them and the weights from there.
pub struct FilterBands(Vec<(usize, Vec<f32>)>);

impl FilterBands {
    /// `filters`: `[n_mels][bins]`.
    pub fn new(filters: &[Vec<f32>]) -> Self {
        let band = |filter: &Vec<f32>| {
            let first = filter.iter().position(|&w| w != 0.0).unwrap_or(0);
            let end = filter.iter().rposition(|&w| w != 0.0).map_or(0, |l| l + 1);
            (first, filter[first..end].to_vec())
        };
        Self(filters.iter().map(band).collect())
    }

    /// Each filter's sum over one frame's `spectrum`.
    pub fn sums<'a>(&'a self, spectrum: &'a [f32]) -> impl Iterator<Item = f32> + 'a {
        (self.0.iter()).map(|(first, weights)| {
            weights
                .iter()
                .zip(&spectrum[*first..])
                .map(|(w, p)| w * p)
                .sum()
        })
    }
}

/// `[n_mels][n_fft / 2 + 1]` triangles on the HTK mel scale over 0 to Nyquist, not normalized, as torchaudio's
/// `melscale_fbanks` has them.
pub fn htk_filterbank(sample_rate: u32, n_fft: usize, n_mels: usize) -> Vec<Vec<f32>> {
    let to_mel = |hertz: f64| HTK_MELS * (1.0 + hertz / HTK_BREAK_HERTZ).log10();
    let to_hertz = |mel: f64| HTK_BREAK_HERTZ * (10f64.powf(mel / HTK_MELS) - 1.0);
    let n_freqs = n_fft / 2 + 1;
    let nyquist = f64::from(sample_rate) / 2.0;
    let top = to_mel(nyquist);
    let edges = (0..n_mels + 2)
        .map(|i| to_hertz(top * i as f64 / (n_mels + 1) as f64))
        .collect::<Vec<_>>();
    edges
        .windows(3)
        .map(|edge| {
            (0..n_freqs)
                .map(|i| {
                    let hertz = i as f64 * nyquist / (n_freqs - 1) as f64;
                    let rising = (hertz - edge[0]) / (edge[1] - edge[0]);
                    let falling = (edge[2] - hertz) / (edge[2] - edge[1]);
                    rising.min(falling).max(0.0) as f32
                })
                .collect()
        })
        .collect()
}

const HTK_MELS: f64 = 2595.0;
const HTK_BREAK_HERTZ: f64 = 700.0;
const MAGNITUDE_EPS: f32 = 1e-9;
const LOG_MEL_FLOOR: f32 = 1e-5;

/// HiFi-GAN's log-mel, which flow decoders and speaker encoders share: `(n_fft - hop) / 2` of reflect padding each side,
/// uncentered periodic-Hann magnitudes, Slaney filters, natural log.
#[derive(Clone, Copy, Debug)]
pub struct VocoderLogMel {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub hop: usize,
    pub n_mels: usize,
    pub f_max: f32,
}

impl VocoderLogMel {
    /// `[frames][n_mels]`.
    pub fn frames(&self, pcm: &[f32]) -> Vec<Vec<f32>> {
        MagnitudeLogMel {
            n_fft: self.n_fft,
            hop: self.hop,
            pad: (self.n_fft - self.hop) / 2,
            magnitude_eps: MAGNITUDE_EPS,
            floor: LOG_MEL_FLOOR,
            filters: slaney_filterbank_to(self.sample_rate, self.n_fft, self.n_mels, self.f_max),
        }
        .frames(pcm)
    }
}

/// The natural log of filtered periodic-Hann magnitudes, the samples padded by reflection.
#[derive(Clone, Debug)]
pub struct MagnitudeLogMel {
    pub n_fft: usize,
    pub hop: usize,
    /// The padding of each side.
    pub pad: usize,
    /// Added to each squared magnitude.
    pub magnitude_eps: f32,
    pub floor: f32,
    /// `[n_mels][n_fft / 2 + 1]`
    pub filters: Vec<Vec<f32>>,
}

impl MagnitudeLogMel {
    /// `[frames][n_mels]`.
    pub fn frames(&self, pcm: &[f32]) -> Vec<Vec<f32>> {
        let (n_fft, hop, pad) = (self.n_fft, self.hop, self.pad);
        let len = pcm.len();
        let at = |i: isize| -> f32 {
            let last = len as isize - 1;
            let i = if i < 0 {
                -i
            } else if i > last {
                2 * last - i
            } else {
                i
            };
            pcm[i.clamp(0, last) as usize]
        };
        #[allow(clippy::cast_precision_loss)]
        let window: Vec<f32> = (0..n_fft)
            .map(|n| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * n as f32 / n_fft as f32).cos())
            .collect();
        let bands = FilterBands::new(&self.filters);
        let fft = plan_forward_f32(n_fft);
        let padded = len + 2 * pad;
        let frames = if padded < n_fft {
            0
        } else {
            (padded - n_fft) / hop + 1
        };
        let mut buffer = vec![Complex32::new(0f32, 0f32); n_fft];
        (0..frames)
            .map(|t| {
                let start = (t * hop) as isize - pad as isize;
                for (n, slot) in buffer.iter_mut().enumerate() {
                    *slot = Complex32::new(at(start + n as isize) * window[n], 0.0);
                }
                fft.process(&mut buffer);
                let mags: Vec<f32> = buffer[..n_fft / 2 + 1]
                    .iter()
                    .map(|c| (c.norm_sqr() + self.magnitude_eps).sqrt())
                    .collect();
                bands
                    .sums(&mags)
                    .map(|sum| sum.max(self.floor).ln())
                    .collect()
            })
            .collect()
    }
}

// windowed-sinc settings every model's audio path has used: a long filter, cut just under Nyquist
const SINC_LEN: usize = 256;
const SINC_CUTOFF: f32 = 0.95;
const SINC_OVERSAMPLING: usize = 256;
const MAX_RATIO_RELATIVE: f64 = 2.0;
// input frames per resampler call when streaming
const STREAM_CHUNK: usize = 1024;

/// Band-limited sinc resampling of mono `samples`; returns them unchanged at the same rate.
pub fn resample(
    samples: &[f32],
    from_rate: u32,
    to_rate: u32,
) -> Result<std::borrow::Cow<'_, [f32]>> {
    use rubato::Resampler;
    // borrowed at the same rate: a long recording's samples are tens of MB a copy
    if from_rate == to_rate {
        return Ok(std::borrow::Cow::Borrowed(samples));
    }
    let mut resampler = rubato::SincFixedIn::<f32>::new(
        to_rate as f64 / from_rate as f64,
        MAX_RATIO_RELATIVE,
        sinc_parameters(),
        samples.len(),
        1,
    )?;
    Ok(std::borrow::Cow::Owned(
        resampler.process(&[samples], None)?.swap_remove(0),
    ))
}

// torchaudio's defaults: zero crossings each side, and the cutoff as a part of the lower Nyquist
const HANN_LOWPASS_WIDTH: usize = 6;
const HANN_ROLLOFF: f64 = 0.99;

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// `torchaudio.functional.resample` at its defaults (a short Hann-windowed sinc), for a model whose own code resamples so.
pub fn resample_hann(samples: &[f32], from_rate: u32, to_rate: u32) -> std::borrow::Cow<'_, [f32]> {
    resample_hann_to(samples, from_rate, to_rate, HANN_LOWPASS_WIDTH)
}

/// As [`resample_hann`] with `crossings` of the sinc each side.
pub fn resample_hann_to(
    samples: &[f32],
    from_rate: u32,
    to_rate: u32,
    crossings: usize,
) -> std::borrow::Cow<'_, [f32]> {
    if from_rate == to_rate {
        return std::borrow::Cow::Borrowed(samples);
    }
    let (from, to) = (from_rate as usize, to_rate as usize);
    let common = gcd(from, to);
    let (from, to) = (from / common, to / common);
    let crossings = crossings as f64;
    let cutoff = from.min(to) as f64 * HANN_ROLLOFF;
    let width = (crossings * from as f64 / cutoff).ceil() as usize;
    let taps = 2 * width + from;
    // one filter per output phase, over the taps around an input step of `from` samples: where it starts, and its values
    // from there to the window's end
    let filters = (0..to)
        .map(|phase| {
            let at = |i: usize| {
                let t = (i as f64 - width as f64) / from as f64 - phase as f64 / to as f64;
                t * cutoff
            };
            let first = (0..taps).find(|&i| at(i) > -crossings).unwrap_or(taps);
            let values = (first..taps)
                .map(at)
                .take_while(|&t| t < crossings)
                .map(|t| {
                    let window = (t * std::f64::consts::PI / crossings / 2.0).cos().powi(2);
                    let sinc = if t == 0.0 {
                        1.0
                    } else {
                        (t * std::f64::consts::PI).sin() / (t * std::f64::consts::PI)
                    };
                    (sinc * window * cutoff / from as f64) as f32
                })
                .collect::<Vec<_>>();
            (first, values)
        })
        .collect::<Vec<_>>();
    let len = (samples.len() * to).div_ceil(from);
    let at = |i: usize| {
        let (first, filter) = &filters[i % to];
        // the filter's first tap, past the `width` samples of silence before the first one
        let start = (i / to) * from + first;
        let skipped = width.saturating_sub(start);
        let from = samples.len().min((start + skipped).saturating_sub(width));
        filter
            .iter()
            .skip(skipped)
            .zip(&samples[from..])
            .map(|(tap, sample)| tap * sample)
            .sum::<f32>()
    };
    std::borrow::Cow::Owned((0..len).map(at).collect())
}

// scipy's `resample_poly` defaults: a Kaiser window of this shape over ten zero crossings each side
const POLY_BETA: f64 = 5.0;
const POLY_CROSSINGS: usize = 10;

// the zeroth modified Bessel function of the first kind
fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, mut n) = (1.0, 1.0, 1.0);
    while term > sum * f64::EPSILON {
        term *= (x / 2.0 / n).powi(2);
        sum += term;
        n += 1.0;
    }
    sum
}

/// `scipy.signal.resample_poly` at its defaults (a Kaiser-windowed sinc), for a model whose own code resamples so.
pub fn resample_poly(samples: &[f32], from_rate: u32, to_rate: u32) -> std::borrow::Cow<'_, [f32]> {
    if from_rate == to_rate {
        return std::borrow::Cow::Borrowed(samples);
    }
    let (down, up) = (from_rate as usize, to_rate as usize);
    let common = gcd(down, up);
    let (down, up) = (down / common, up / common);
    let slower = down.max(up) as f64;
    let half = POLY_CROSSINGS * down.max(up);
    let mut filter = (0..=2 * half)
        .map(|i| {
            let at = i as f64 - half as f64;
            let angle = at / slower * std::f64::consts::PI;
            let sinc = if at == 0.0 { 1.0 } else { angle.sin() / angle };
            sinc * bessel_i0(POLY_BETA * (1.0 - (at / half as f64).powi(2)).max(0.0).sqrt())
        })
        .collect::<Vec<_>>();
    let gain = up as f64 / filter.iter().sum::<f64>();
    filter.iter_mut().for_each(|x| *x *= gain);
    let len = (samples.len() * up).div_ceil(down);
    let at = |i: usize| {
        let center = i * down + half;
        let first = center.saturating_sub(2 * half).div_ceil(up);
        let last = (center / up + 1).min(samples.len());
        (first..last)
            .map(|k| filter[center - k * up] * f64::from(samples[k]))
            .sum::<f64>() as f32
    };
    std::borrow::Cow::Owned((0..len).map(at).collect())
}

/// [`resample`] over audio that arrives in pieces: rubato's sinc resampler fed fixed chunks, its state carried
/// across pushes, so a stream at another rate reaches a model at its own.
pub struct StreamResampler {
    // rubato's sinc tables are not Sync; a resampler is used by one stream at a time
    inner: Option<std::sync::Mutex<rubato::SincFixedIn<f32>>>,
    pending: Vec<f32>,
    ratio: f64,
    taken: usize,
    given: usize,
}

impl StreamResampler {
    pub fn new(from_rate: u32, to_rate: u32) -> Result<Self> {
        let ratio = to_rate as f64 / from_rate as f64;
        let inner = (from_rate != to_rate)
            .then(|| {
                rubato::SincFixedIn::<f32>::new(
                    ratio,
                    MAX_RATIO_RELATIVE,
                    sinc_parameters(),
                    STREAM_CHUNK,
                    1,
                )
                .map(std::sync::Mutex::new)
            })
            .transpose()?;
        Ok(Self {
            inner,
            pending: Vec::new(),
            ratio,
            taken: 0,
            given: 0,
        })
    }

    /// The resampled audio `samples` complete; the rest waits for the next push or `finish`.
    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<f32>> {
        use rubato::Resampler;
        self.taken += samples.len();
        let Some(inner) = self.inner.as_mut() else {
            self.given += samples.len();
            return Ok(samples.to_vec());
        };
        let inner = inner.get_mut().expect("get_mut takes no lock to poison");
        self.pending.extend_from_slice(samples);
        let mut out = Vec::new();
        while self.pending.len() >= inner.input_frames_next() {
            let n = inner.input_frames_next();
            out.extend(inner.process(&[&self.pending[..n]], None)?.swap_remove(0));
            self.pending.drain(..n);
        }
        Ok(self.deliver(out))
    }

    /// The rest of the audio, its length rounded to the whole stream's at the new rate.
    pub fn finish(&mut self) -> Result<Vec<f32>> {
        use rubato::Resampler;
        let Some(inner) = self.inner.as_mut() else {
            return Ok(Vec::new());
        };
        let inner = inner.get_mut().expect("get_mut takes no lock to poison");
        // nothing pending (the input filled whole chunks) has no partial step: rubato refuses an empty one
        let mut out = if self.pending.is_empty() {
            Vec::new()
        } else {
            inner
                .process_partial(Some(&[&self.pending]), None)?
                .swap_remove(0)
        };
        self.pending.clear();
        // the input still inside the filter comes out with the silence pushed after it
        out.extend(inner.process_partial::<&[f32]>(None, None)?.swap_remove(0));
        let before = self.given;
        let mut out = self.deliver(out);
        let total = (self.taken as f64 * self.ratio).round() as usize;
        out.truncate(total.saturating_sub(before));
        self.given = before + out.len();
        Ok(out)
    }

    fn deliver(&mut self, out: Vec<f32>) -> Vec<f32> {
        self.given += out.len();
        out
    }
}

fn sinc_parameters() -> rubato::SincInterpolationParameters {
    rubato::SincInterpolationParameters {
        sinc_len: SINC_LEN,
        f_cutoff: SINC_CUTOFF,
        interpolation: rubato::SincInterpolationType::Linear,
        oversampling_factor: SINC_OVERSAMPLING,
        window: rubato::WindowFunction::BlackmanHarris2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // output samples at 16 kHz by which the sinc filter lags its 24 kHz input
    const FILTER_DELAY: f32 = 36.0;

    #[test]
    fn a_streamed_resample_lasts_as_long_as_its_input_and_keeps_its_tone() -> Result<()> {
        let tone: Vec<f32> = (0..24_000 * 3 + 17)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 24_000.0).sin() * 0.5)
            .collect();
        for piece in [7, 480, 4096] {
            let mut stream = StreamResampler::new(24_000, 16_000)?;
            let mut out = Vec::new();
            for chunk in tone.chunks(piece) {
                out.extend(stream.push(chunk)?);
            }
            out.extend(stream.finish()?);
            assert_eq!(
                out.len(),
                (tone.len() as f64 * 2.0 / 3.0).round() as usize,
                "{piece}"
            );
            // past the sinc's warm-up, a 440 Hz tone at 16 kHz still peaks near its amplitude
            let peak = out[4000..40_000].iter().fold(0f32, |m, v| m.max(v.abs()));
            assert!((peak - 0.5).abs() < 0.02, "{piece}: {peak}");
            // the filter delays the output about 2 ms, 36 samples at 16 kHz, as the batch resample does
            let drift = (4000..40_000)
                .map(|i| {
                    let t = (i as f32 - FILTER_DELAY) * 1.5 / 24_000.0;
                    (out[i] - (2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.5).abs()
                })
                .fold(0f32, f32::max);
            assert!(drift < 0.02, "{piece}: {drift}");
        }
        let mut same = StreamResampler::new(16_000, 16_000)?;
        assert_eq!(same.push(&tone[..100])?, tone[..100]);
        assert!(same.finish()?.is_empty());
        Ok(())
    }

    #[test]
    fn slaney_scale_round_trips_and_is_linear_below_one_kilohertz() {
        for hz in [0.0, 200.0, 999.0, 1000.0, 4321.0, 8000.0] {
            assert!((mel_to_hertz(hertz_to_mel(hz)) - hz).abs() < 1e-2, "{hz}");
        }
        assert_eq!(hertz_to_mel(600.0), 9.0);
    }

    // librosa.filters.mel(sr=16000, n_fft=512, n_mels=128, norm="slaney"): filter 0's one tap, filter 127's peak
    #[test]
    fn filterbank_matches_librosa() {
        let fb = slaney_filterbank(16000, 512, 128);
        let spectrum: Vec<f32> = (0..257).map(|i| (i * 37 % 101) as f32 * 0.13).collect();
        let dense: Vec<f32> = fb
            .iter()
            .map(|f| f.iter().zip(&spectrum).map(|(w, p)| w * p).sum())
            .collect();
        assert_eq!(
            FilterBands::new(&fb).sums(&spectrum).collect::<Vec<_>>(),
            dense
        );
        assert_eq!((fb.len(), fb[0].len()), (128, 257));
        let close = |a: f32, b: f32| (a - b).abs() <= 1e-4 * b.abs();
        assert!(close(fb[0][1], 0.028_377_542), "{}", fb[0][1]);
        assert_eq!(fb[0].iter().filter(|&&v| v > 0.0).count(), 1);
        let peak = fb[127].iter().cloned().fold(0f32, f32::max);
        assert!(close(peak, 0.005_223_188_5), "{peak}");
    }
}
