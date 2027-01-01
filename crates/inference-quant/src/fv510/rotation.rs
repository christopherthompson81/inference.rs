pub const TILE: usize = 576;
pub const STEPS: usize = TILE / 4;

pub fn pad_in_features(in_features: usize) -> usize {
    in_features.max(1).div_ceil(TILE) * TILE
}

// 576 = 9 * 64, so every multiple of TILE is divisible by 64 (and 1152 by 128, 2304 by 256)
pub fn choose_rotation_dims(in_padded: usize) -> (usize, usize) {
    debug_assert!(in_padded.is_multiple_of(TILE));
    let had_size = if in_padded.is_multiple_of(256) {
        256
    } else if in_padded.is_multiple_of(128) {
        128
    } else {
        64
    };
    (had_size, in_padded / had_size)
}

// normalized Sylvester-Hadamard transform in place (symmetric and orthogonal: H^T = H, H^2 = I)
pub fn hadamard_inplace(x: &mut [f32]) {
    let n = x.len();
    debug_assert!(n.is_power_of_two());
    let mut h = 1;
    while h < n {
        for block in x.chunks_exact_mut(2 * h) {
            let (a, b) = block.split_at_mut(h);
            for (u, v) in a.iter_mut().zip(b.iter_mut()) {
                let sum = *u + *v;
                let diff = *u - *v;
                *u = sum;
                *v = diff;
            }
        }
        h <<= 1;
    }
    let scale = 1.0 / (n as f32).sqrt();
    for v in x.iter_mut() {
        *v *= scale;
    }
}

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_f64_open(&mut self) -> f64 {
        // uniform in (0, 1)
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        u.clamp(1e-12, 1.0 - 1e-12)
    }

    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64_open();
        let u2 = self.next_f64_open();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// Deterministic rotation factors `(signs, q_matrix)` for `R = diag(s) (Q^T kron H)`.
/// `signs` has length `in_padded` (+-1.0); `q_matrix` is `[q_size, q_size]` row-major orthogonal.
pub fn generate_rotation(in_padded: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let (_had_size, q_size) = choose_rotation_dims(in_padded);
    let mut rng = XorShift64::new(seed);
    let signs: Vec<f32> = (0..in_padded)
        .map(|_| {
            if (rng.next_u64() >> 63) == 0 {
                1.0
            } else {
                -1.0
            }
        })
        .collect();

    let mut q = vec![0.0f64; q_size * q_size];
    for v in &mut q {
        *v = rng.next_normal();
    }
    // two-pass modified Gram-Schmidt over rows for machine-precision orthogonality
    for _pass in 0..2 {
        for i in 0..q_size {
            for j in 0..i {
                let mut dot = 0.0f64;
                for k in 0..q_size {
                    dot += q[i * q_size + k] * q[j * q_size + k];
                }
                for k in 0..q_size {
                    q[i * q_size + k] -= dot * q[j * q_size + k];
                }
            }
            let mut norm_sq = 0.0f64;
            for k in 0..q_size {
                norm_sq += q[i * q_size + k] * q[i * q_size + k];
            }
            let inv_norm = if norm_sq > 1e-24 {
                1.0 / norm_sq.sqrt()
            } else {
                1.0
            };
            for k in 0..q_size {
                q[i * q_size + k] *= inv_norm;
            }
        }
    }
    let q_f32: Vec<f32> = q.into_iter().map(|v| v as f32).collect();
    (signs, q_f32)
}

/// Applies `row -> row * R` (equivalently `x -> R^T * x` for column vectors) where `R = diag(s) (Q^T kron H)`.
/// Because `W_rot = W * R` and `x_rot = R^T * x`, `W_rot * x_rot = W * x`.
pub fn rotate_row(
    src: &[f32],
    dst: &mut [f32],
    signs: &[f32],
    q: &[f32],
    had_size: usize,
    q_size: usize,
) {
    let n = had_size * q_size;
    debug_assert_eq!(dst.len(), n);
    debug_assert_eq!(signs.len(), n);
    debug_assert_eq!(q.len(), q_size * q_size);

    let mut buf = vec![0.0f32; n];
    let copy_len = src.len().min(n);
    for i in 0..copy_len {
        buf[i] = src[i] * signs[i];
    }
    for block in buf.chunks_exact_mut(had_size) {
        hadamard_inplace(block);
    }
    for j in 0..q_size {
        let out_block = &mut dst[j * had_size..(j + 1) * had_size];
        out_block.fill(0.0);
        let q_row = &q[j * q_size..(j + 1) * q_size];
        for (i, &qji) in q_row.iter().enumerate() {
            let in_block = &buf[i * had_size..(i + 1) * had_size];
            for (o, &v) in out_block.iter_mut().zip(in_block.iter()) {
                *o += qji * v;
            }
        }
    }
}

/// Inverse of `rotate_row`: applies `w_rot -> w_rot * R^T` to recover unrotated weights.
pub fn unrotate_row(
    src: &[f32],
    dst: &mut [f32],
    signs: &[f32],
    q: &[f32],
    had_size: usize,
    q_size: usize,
) {
    let n = had_size * q_size;
    debug_assert_eq!(src.len(), n);
    debug_assert_eq!(dst.len(), n);
    debug_assert_eq!(signs.len(), n);
    debug_assert_eq!(q.len(), q_size * q_size);

    dst.fill(0.0);
    for j in 0..q_size {
        let in_block = &src[j * had_size..(j + 1) * had_size];
        let q_row = &q[j * q_size..(j + 1) * q_size];
        for (i, &qji) in q_row.iter().enumerate() {
            let out_block = &mut dst[i * had_size..(i + 1) * had_size];
            for (o, &v) in out_block.iter_mut().zip(in_block.iter()) {
                *o += qji * v;
            }
        }
    }
    for block in dst.chunks_exact_mut(had_size) {
        hadamard_inplace(block);
    }
    for (o, &s) in dst.iter_mut().zip(signs.iter()) {
        *o *= s;
    }
}
