//! `torch.nn.functional.interpolate(mode="bicubic", antialias=True, align_corners=False)` on float images, its
//! `mode="bilinear"` and its `antialias=False`.

use inference_tensor::{Result, Tensor};

// the cubic kernel's coefficient on PyTorch's antialiased path (plain bicubic's is -0.75)
const AA_CUBIC_A: f64 = -0.5;
const CUBIC_A: f64 = -0.75;

/// Each output index's (input index, weight) taps.
type Taps = Vec<Vec<(usize, f64)>>;

fn cubic(a: f64, x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
    } else {
        0.0
    }
}

// PyTorch's antialiased taps for a kernel that is zero past `support`
fn aa_weights(input: usize, output: usize, support: f64, kernel: fn(f64) -> f64) -> Taps {
    let scale = input as f64 / output as f64;
    let stretch = scale.max(1.0);
    let (support, inv) = (support * stretch, 1.0 / stretch);
    (0..output)
        .map(|i| {
            let center = scale * (i as f64 + 0.5);
            let lo = ((center - support + 0.5) as isize).max(0) as usize;
            let hi = ((center + support + 0.5) as usize).min(input);
            let taps = (lo..hi)
                .map(|j| (j, kernel((j as f64 - center + 0.5) * inv)))
                .collect::<Vec<_>>();
            let total: f64 = taps.iter().map(|t| t.1).sum();
            taps.into_iter().map(|(j, w)| (j, w / total)).collect()
        })
        .collect()
}

/// Each output index's (input index, weight) taps for resampling `input` samples to `output` with antialiased bicubic.
pub fn aa_bicubic_weights(input: usize, output: usize) -> Vec<Vec<(usize, f64)>> {
    aa_weights(input, output, 2.0, |x| cubic(AA_CUBIC_A, x))
}

fn aa_bilinear_weights(input: usize, output: usize) -> Taps {
    aa_weights(input, output, 1.0, |x| (1.0 - x.abs()).max(0.0))
}

fn bicubic_weights(input: usize, output: usize) -> Taps {
    let scale = input as f64 / output as f64;
    (0..output)
        .map(|i| {
            let center = scale * (i as f64 + 0.5) - 0.5;
            let first = center.floor();
            (-1..=2)
                .map(|tap| {
                    let at = first as isize + tap;
                    let index = at.clamp(0, input as isize - 1) as usize;
                    (index, cubic(CUBIC_A, center - at as f64))
                })
                .collect()
        })
        .collect()
}

fn bilinear_weights(input: usize, output: usize) -> Taps {
    let scale = input as f64 / output as f64;
    (0..output)
        .map(|i| {
            let at = (scale * (i as f64 + 0.5) - 0.5).clamp(0., (input - 1) as f64);
            let (first, share) = (at.floor() as usize, at.fract());
            vec![(first, 1. - share), ((first + 1).min(input - 1), share)]
        })
        .collect()
}

/// Planar `[channels][height][width]` floats resampled to `(out_height, out_width)`, width first as PyTorch does.
pub fn aa_bicubic_resize_planar(
    planes: &[f32],
    channels: usize,
    (height, width): (usize, usize),
    (out_height, out_width): (usize, usize),
) -> Vec<f32> {
    let cols = aa_bicubic_weights(width, out_width);
    let rows = aa_bicubic_weights(height, out_height);
    resize_planar(planes, channels, (height, width), &rows, &cols)
}

/// As [`aa_bicubic_resize_planar`] with the bilinear kernel.
pub fn aa_bilinear_resize_planar(
    planes: &[f32],
    channels: usize,
    (height, width): (usize, usize),
    (out_height, out_width): (usize, usize),
) -> Vec<f32> {
    let cols = aa_bilinear_weights(width, out_width);
    let rows = aa_bilinear_weights(height, out_height);
    resize_planar(planes, channels, (height, width), &rows, &cols)
}

/// As [`aa_bicubic_resize_planar`] without antialiasing: four taps whatever the scale.
pub fn bicubic_resize_planar(
    planes: &[f32],
    channels: usize,
    (height, width): (usize, usize),
    (out_height, out_width): (usize, usize),
) -> Vec<f32> {
    let cols = bicubic_weights(width, out_width);
    let rows = bicubic_weights(height, out_height);
    resize_planar(planes, channels, (height, width), &rows, &cols)
}

/// [`bicubic_resize_planar`] of a `(channels, height, width)` tensor.
pub fn bicubic_resize(image: &Tensor, out: (usize, usize)) -> Result<Tensor> {
    let (channels, height, width) = image.dims3()?;
    let planes = image.flatten_all()?.to_vec1::<f32>()?;
    let resized = bicubic_resize_planar(&planes, channels, (height, width), out);
    Tensor::from_vec(resized, (channels, out.0, out.1), image.device())
}

/// As [`aa_bilinear_resize_planar`] without antialiasing: two taps whatever the scale.
pub fn bilinear_resize_planar(
    planes: &[f32],
    channels: usize,
    (height, width): (usize, usize),
    (out_height, out_width): (usize, usize),
) -> Vec<f32> {
    let cols = bilinear_weights(width, out_width);
    let rows = bilinear_weights(height, out_height);
    resize_planar(planes, channels, (height, width), &rows, &cols)
}

fn resize_planar(
    planes: &[f32],
    channels: usize,
    (height, width): (usize, usize),
    rows: &Taps,
    cols: &Taps,
) -> Vec<f32> {
    let (out_height, out_width) = (rows.len(), cols.len());
    let mut wide = vec![0f32; channels * height * out_width];
    for (src, dst) in planes
        .chunks_exact(width)
        .zip(wide.chunks_exact_mut(out_width))
    {
        for (o, taps) in dst.iter_mut().zip(cols) {
            *o = taps.iter().map(|&(j, w)| src[j] * w as f32).sum();
        }
    }
    let mut out = vec![0f32; channels * out_height * out_width];
    for (src, dst) in wide
        .chunks_exact(height * out_width)
        .zip(out.chunks_exact_mut(out_height * out_width))
    {
        for (row, taps) in dst.chunks_exact_mut(out_width).zip(rows) {
            for &(j, w) in taps {
                for (o, v) in row.iter_mut().zip(&src[j * out_width..][..out_width]) {
                    *o += v * w as f32;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn taps_sum_to_one_and_a_same_size_resize_is_the_identity() {
        for (input, output) in [(7, 3), (3, 7), (16, 16), (128, 37)] {
            let taps = [aa_bicubic_weights, aa_bilinear_weights, bicubic_weights]
                .map(|weights| weights(input, output));
            for taps in taps.concat() {
                assert!((taps.iter().map(|t| t.1).sum::<f64>() - 1.0).abs() < 1e-12);
            }
        }
        let planes = (0..2 * 5 * 6).map(|i| i as f32).collect::<Vec<_>>();
        for resize in [
            aa_bicubic_resize_planar,
            aa_bilinear_resize_planar,
            bicubic_resize_planar,
        ] {
            let same = resize(&planes, 2, (5, 6), (5, 6));
            for (a, b) in same.iter().zip(&planes) {
                assert!((a - b).abs() < 1e-4, "{a} != {b}");
            }
        }
    }
}
