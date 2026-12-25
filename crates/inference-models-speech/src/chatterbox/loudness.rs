//! How loud a clip is by ITU-R BS.1770, with the filters and rounding of the `pyloudnorm` package.

use std::f64::consts::{FRAC_1_SQRT_2, TAU};

const SHELF_DB: f64 = 4.0;
const SHELF_HZ: f64 = 1500.0;
const PASS_HZ: f64 = 38.0;
const PASS_Q: f64 = 0.5;
const BLOCK_SECONDS: f64 = 0.4;
// blocks start this part of one apart
const STEP: f64 = 0.25;
const OFFSET: f64 = -0.691;
const SILENCE: f64 = -70.0;
// blocks this much quieter than the rest are left out
const QUIETER: f64 = 10.0;

struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
}

impl Biquad {
    fn new(b: [f64; 3], a: [f64; 3]) -> Self {
        Self {
            b: b.map(|x| x / a[0]),
            a: [a[1] / a[0], a[2] / a[0]],
        }
    }

    fn high_shelf(rate: f64) -> Self {
        let gain = 10f64.powf(SHELF_DB / 40.0);
        let (sin, cos) = (TAU * SHELF_HZ / rate).sin_cos();
        let (more, less) = (gain + 1.0, gain - 1.0);
        let slope = gain.sqrt() * sin / FRAC_1_SQRT_2;
        Self::new(
            [
                gain * (more + less * cos + slope),
                -2.0 * gain * (less + more * cos),
                gain * (more + less * cos - slope),
            ],
            [
                more - less * cos + slope,
                2.0 * (less - more * cos),
                more - less * cos - slope,
            ],
        )
    }

    fn high_pass(rate: f64) -> Self {
        let (sin, cos) = (TAU * PASS_HZ / rate).sin_cos();
        let alpha = sin / (2.0 * PASS_Q);
        let half = f64::midpoint(1.0, cos);
        Self::new(
            [half, -2.0 * half, half],
            [1.0 + alpha, -2.0 * cos, 1.0 - alpha],
        )
    }

    fn filter(&self, xs: &mut [f64]) {
        let [mut s0, mut s1] = [0.0; 2];
        for x in xs {
            let y = self.b[0] * *x + s0;
            s0 = self.b[1] * *x - self.a[0] * y + s1;
            s1 = self.b[2] * *x - self.a[1] * y;
            *x = y;
        }
    }
}

fn lufs(power: f64) -> f64 {
    OFFSET + 10.0 * power.log10()
}

/// The gated loudness of `samples`, not finite for one with no sound in it.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn loudness(samples: &[f32], rate: u32) -> f64 {
    let rate = f64::from(rate);
    let mut xs = samples.iter().map(|&x| f64::from(x)).collect::<Vec<_>>();
    Biquad::high_shelf(rate).filter(&mut xs);
    Biquad::high_pass(rate).filter(&mut xs);
    let seconds = xs.len() as f64 / rate;
    let blocks =
        ((seconds - BLOCK_SECONDS) / (BLOCK_SECONDS * STEP)).round_ties_even() as usize + 1;
    let at = |blocks: f64| ((BLOCK_SECONDS * blocks * rate) as usize).min(xs.len());
    let powers = (0..blocks)
        .map(|i| {
            let start = i as f64 * STEP;
            let block = &xs[at(start)..at(start + 1.0)];
            block.iter().map(|x| x * x).sum::<f64>() / (BLOCK_SECONDS * rate)
        })
        .collect::<Vec<_>>();
    let mean = |louder: f64| {
        let (sum, count) = powers
            .iter()
            .filter(|&&power| lufs(power) > louder)
            .fold((0.0, 0.0), |(sum, count), power| (sum + power, count + 1.0));
        lufs(sum / count)
    };
    mean((mean(SILENCE) - QUIETER).max(SILENCE))
}

/// `samples` as loud as `target` LUFS; silence stays as it is.
pub fn normalized(samples: &[f32], rate: u32, target: f64) -> Vec<f32> {
    let gain = 10f64.powf((target - loudness(samples, rate)) / 20.0);
    if !gain.is_finite() {
        return samples.to_vec();
    }
    #[allow(clippy::cast_possible_truncation)]
    let gain = gain as f32;
    samples.iter().map(|x| x * gain).collect()
}
