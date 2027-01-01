use std::sync::OnceLock;

pub const LUT_ENTRIES: usize = 1024;
pub const STEP_WEIGHTS: usize = 4;
pub const CODEBOOK_SCALE: f32 = 36.0;
pub const STATES: usize = 65_536;

static DEFAULT_LUT: OnceLock<[[i8; STEP_WEIGHTS]; LUT_ENTRIES]> = OnceLock::new();
static DEFAULT_EXPANDED: OnceLock<Vec<[f32; STEP_WEIGHTS]>> = OnceLock::new();

#[inline]
pub fn scramble_state(state: u16) -> u16 {
    let mut m = state;
    m ^= m >> 8;
    m = m.wrapping_mul(0x88B5);
    m ^= m >> 7;
    m = m.wrapping_mul(0xDB2D);
    m ^= m >> 9;
    m
}

#[inline]
pub fn decode_state(state: u16, lut: &[[i8; STEP_WEIGHTS]; LUT_ENTRIES]) -> [f32; STEP_WEIGHTS] {
    let m = scramble_state(state);
    let base = lut[(m & 0x3FF) as usize];
    let rot = ((m >> 14) & 3) as usize;
    let signs = (m >> 10) & 0xF;
    let inv_scale = 1.0 / CODEBOOK_SCALE;
    let mut out = [0f32; STEP_WEIGHTS];
    for (i, slot) in out.iter_mut().enumerate() {
        let v = f32::from(base[(i + rot) & 3]) * inv_scale;
        *slot = if ((signs >> i) & 1) != 0 { -v } else { v };
    }
    out
}

pub fn expand_lut(lut: &[[i8; STEP_WEIGHTS]; LUT_ENTRIES]) -> Vec<[f32; STEP_WEIGHTS]> {
    (0..STATES).map(|s| decode_state(s as u16, lut)).collect()
}

pub fn default_lut_i8() -> &'static [[i8; STEP_WEIGHTS]; LUT_ENTRIES] {
    DEFAULT_LUT.get_or_init(build_gaussian_lut_i8)
}

pub fn default_expanded_lut() -> &'static Vec<[f32; STEP_WEIGHTS]> {
    DEFAULT_EXPANDED.get_or_init(|| expand_lut(default_lut_i8()))
}

pub fn lut_from_u8_slice(
    bytes: &[u8],
) -> inference_tensor::Result<[[i8; STEP_WEIGHTS]; LUT_ENTRIES]> {
    if bytes.len() != LUT_ENTRIES * STEP_WEIGHTS {
        inference_tensor::bail!(
            "FV510 LUT expects {} bytes, got {}",
            LUT_ENTRIES * STEP_WEIGHTS,
            bytes.len()
        );
    }
    let mut lut = [[0i8; STEP_WEIGHTS]; LUT_ENTRIES];
    for (row, chunk) in lut.iter_mut().zip(bytes.as_chunks::<STEP_WEIGHTS>().0) {
        for (dst, &src) in row.iter_mut().zip(chunk) {
            *dst = src as i8;
        }
    }
    Ok(lut)
}

pub fn lut_to_u8_vec(lut: &[[i8; STEP_WEIGHTS]; LUT_ENTRIES]) -> Vec<u8> {
    let mut out = Vec::with_capacity(LUT_ENTRIES * STEP_WEIGHTS);
    for row in lut {
        for &v in row {
            out.push(v as u8);
        }
    }
    out
}

// 4D Halton quasi-Monte Carlo mapped through the inverse half-normal CDF; 4 sign bits and 2 rot bits cover all 64 symmetries
fn build_gaussian_lut_i8() -> [[i8; STEP_WEIGHTS]; LUT_ENTRIES] {
    const BASES: [u32; STEP_WEIGHTS] = [2, 3, 5, 7];
    let mut lut = [[0i8; STEP_WEIGHTS]; LUT_ENTRIES];
    for (idx, entry) in lut.iter_mut().enumerate().skip(1) {
        let n = idx as u32;
        for (d, &base) in BASES.iter().enumerate() {
            let u = halton(n, base);
            // map u in (0, 1) to p in (0.5, 1.0) for the half-normal quantile
            let p = 0.5 + 0.5 * u.clamp(1e-6, 1.0 - 1e-6);
            let q = inv_norm_cdf(p) as f32;
            entry[d] = (q * CODEBOOK_SCALE).round().clamp(0.0, 127.0) as i8;
        }
    }
    lut
}

fn halton(mut index: u32, base: u32) -> f64 {
    let mut f = 1.0f64;
    let mut r = 0.0f64;
    let b = f64::from(base);
    while index > 0 {
        f /= b;
        r += f * f64::from(index % base);
        index /= base;
    }
    r
}

// Acklam's rational approximation for the standard normal inverse CDF (max rel error ~1.15e-9)
fn inv_norm_cdf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383_577_518_672_69e2,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}
