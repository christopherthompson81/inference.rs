const TAPS: usize = 4;
const CUBIC_A: f32 = -0.75;
const COEF_SCALE: f32 = 2048.0;

/// For each of `dst` samples the source sample its four taps start at, and their fixed-point weights.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn cubic_taps(src: usize, dst: usize) -> Vec<(isize, [i32; TAPS])> {
    let scale = 1.0 / (dst as f64 / src as f64);
    let taps = |i: usize| {
        let center = ((i as f64 + 0.5) * scale - 0.5) as f32;
        let first = center.floor();
        let (a, x) = (CUBIC_A, center - first);
        let near = |x: f32| ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
        let outer = ((a * (x + 1.0) - 5.0 * a) * (x + 1.0) + 8.0 * a) * (x + 1.0) - 4.0 * a;
        let (left, right) = (near(x), near(1.0 - x));
        let weights = [outer, left, right, 1.0 - outer - left - right];
        let fixed = weights.map(|weight| (weight * COEF_SCALE).round_ties_even() as i32);
        (first as isize - 1, fixed)
    };
    (0..dst).map(taps).collect()
}

/// Pixels of `channels` bytes each resized as OpenCV's `INTER_CUBIC`, which reads four samples a side however much it
/// shrinks. OpenCV's builds with IPP round some values the other way.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#[allow(clippy::cast_possible_wrap, clippy::cast_precision_loss)]
pub fn cv_resize_cubic(
    pixels: &[u8],
    channels: usize,
    (width, height): (usize, usize),
    (new_width, new_height): (usize, usize),
) -> Vec<u8> {
    if (width, height) == (new_width, new_height) {
        return pixels.to_vec();
    }
    let inside = |at: isize, len: usize| at.clamp(0, len as isize - 1) as usize;
    let across = cubic_taps(width, new_width);
    let mut rows = Vec::with_capacity(new_width * height * channels);
    for row in pixels.chunks_exact(width * channels) {
        for (first, weights) in &across {
            for channel in 0..channels {
                let taps = weights.iter().enumerate().map(|(tap, weight)| {
                    let column = inside(first + tap as isize, width);
                    weight * i32::from(row[column * channels + channel])
                });
                rows.push(taps.sum::<i32>() as f32);
            }
        }
    }
    let stride = new_width * channels;
    let mut out = Vec::with_capacity(stride * new_height);
    for (first, weights) in cubic_taps(height, new_height) {
        let taps: [(&[f32], f32); TAPS] = std::array::from_fn(|tap| {
            let row = inside(first + tap as isize, height) * stride;
            let weight = weights[tap] as f32 / (COEF_SCALE * COEF_SCALE);
            (&rows[row..row + stride], weight)
        });
        out.extend((0..stride).map(|i| {
            // the last tap first, as OpenCV adds them
            let taps = taps.iter().rev().map(|(row, weight)| row[i] * weight);
            let value = taps.reduce(|sum, tap| tap + sum).unwrap_or_default();
            value.round_ties_even().clamp(0.0, 255.0) as u8
        }));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::cv_resize_cubic;

    // cv2.resize(..., interpolation=cv2.INTER_CUBIC) of OpenCV 5.0 with IPP off
    #[test]
    fn resizes_as_opencv() {
        let (width, height) = (7, 5);
        let pixels: Vec<u8> = (0..width * height)
            .map(|i| (i * i * 37 % 256) as u8)
            .collect();
        let resized = |size| cv_resize_cubic(&pixels, 1, (width, height), size);
        assert_eq!(resized((3, 2)), [22, 99, 185, 228, 87, 155]);
        assert_eq!(
            resized((9, 6))[..18],
            [
                0, 12, 94, 143, 75, 67, 132, 130, 42, 7, 22, 125, 188, 99, 91, 180, 185, 77
            ]
        );
        assert_eq!(resized((width, height)), pixels);
    }
}
