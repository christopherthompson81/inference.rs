//! Ternary quantization block codecs matching llama.cpp's `ggml-quants.c`:
//! - `TQ1_0` (type 34, base-3 fixed-point packed, 54 bytes / 256 values)
//! - `TQ2_0` (type 35, 2-bit interleaved packed, 66 bytes / 256 values)
//! - `PTQ1_0` (type 143, packed as `TQ1_0` is, 28 bytes / 128 values)

use half::f16;

pub const QK_TQ: usize = 256;
pub const TQ1_0_BLOCK_BYTES: usize = 54;
pub const TQ2_0_BLOCK_BYTES: usize = 66;
pub const QK_PTQ1_0: usize = 128;
pub const PTQ1_0_BLOCK_BYTES: usize = 28;

const TQ1_0_QS: usize = 48;
const TQ1_0_QH: usize = 4;
const PTQ1_0_QS: usize = 24;
const PTQ1_0_QH: usize = 2;
// Runs of bytes `qs` is filled in: value m + n * run is digit n of a run's byte m
const TQ1_0_RUNS: [usize; 2] = [32, 16];
const PTQ1_0_RUNS: [usize; 2] = [16, 8];
// The base-3 digits a byte of `qs` and one of `qh` hold, and their powers
const QS_TRITS: usize = 5;
const QH_TRITS: usize = 4;
const QS_POW3: u16 = 243;
const QH_POW3: u16 = 81;
const POW3: [u8; QS_TRITS] = [1, 3, 9, 27, 81];

/// One `TQ1_0` block: 240 values in `qs` (5 trits/byte) + 16 values in `qh` (4 trits/byte) + `f16` scale.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockTq1_0 {
    pub qs: [u8; TQ1_0_QS],
    pub qh: [u8; TQ1_0_QH],
    pub d: f16,
}

/// One `TQ2_0` block: 256 values in `qs` (4 values/byte, 2 bits each) + `f16` scale.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockTq2_0 {
    pub qs: [u8; 64],
    pub d: f16,
}

/// One `PTQ1_0` block: 120 values in `qs` (5 trits/byte) + 8 values in `qh` (4 trits/byte) + `f16` scale.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockPtq1_0 {
    pub qs: [u8; PTQ1_0_QS],
    pub qh: [u8; PTQ1_0_QH],
    pub d: f16,
}

/// A block's largest magnitude as its f16 scale, and the inverse of the f32 one, which the codes are rounded with.
pub(super) fn amax_scale(xs: &[f32]) -> (f16, f32) {
    let amax = xs.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
    let inv = if amax > 0.0 { 1.0 / amax } else { 0.0 };
    (f16::from_f32(amax), inv)
}

fn to_trit(v: f32, inv_d: f32) -> u8 {
    let q = (v * inv_d).round().clamp(-1.0, 1.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let out = (q + 1.0) as u8;
    out
}

// Codes (0, 1, 2) into bytes of `trits` each: code m + n * bytes.len() is digit n (the first the most significant) of
// byte m
fn pack_run(codes: &[u8], trits: usize, pow3: u16, bytes: &mut [u8]) {
    let run = bytes.len();
    for (m, byte) in bytes.iter_mut().enumerate() {
        let q = (0..trits).fold(0u16, |q, n| q * 3 + u16::from(codes[m + n * run]));
        #[allow(clippy::cast_possible_truncation)]
        let packed = (q * 256).div_ceil(pow3) as u8;
        *byte = packed;
    }
}

fn unpack_run(bytes: &[u8], trits: usize, d: f32, out: &mut [f32]) {
    for (&p, out) in POW3[..trits].iter().zip(out.chunks_exact_mut(bytes.len())) {
        for (&byte, out) in bytes.iter().zip(out) {
            let digit = (u16::from(byte.wrapping_mul(p)) * 3) >> 8;
            *out = (f32::from(digit) - 1.0) * d;
        }
    }
}

fn pack_trits(codes: &[u8], runs: [usize; 2], qs: &mut [u8], qh: &mut [u8]) {
    let (first, second) = qs.split_at_mut(runs[0]);
    let (c0, rest) = codes.split_at(QS_TRITS * runs[0]);
    let (c1, c2) = rest.split_at(QS_TRITS * runs[1]);
    pack_run(c0, QS_TRITS, QS_POW3, first);
    pack_run(c1, QS_TRITS, QS_POW3, second);
    pack_run(c2, QH_TRITS, QH_POW3, qh);
}

fn unpack_trits(qs: &[u8], qh: &[u8], runs: [usize; 2], d: f16, out: &mut [f32]) {
    let d = d.to_f32();
    let (first, second) = qs.split_at(runs[0]);
    let (y0, rest) = out.split_at_mut(QS_TRITS * runs[0]);
    let (y1, y2) = rest.split_at_mut(QS_TRITS * runs[1]);
    unpack_run(first, QS_TRITS, d, y0);
    unpack_run(second, QS_TRITS, d, y1);
    unpack_run(qh, QH_TRITS, d, y2);
}

/// Quantizes 256 `f32` values into a `TQ1_0` block matching `quantize_row_tq1_0_ref`.
pub fn quantize_tq1_0(xs: &[f32; QK_TQ]) -> BlockTq1_0 {
    let (d, inv_d) = amax_scale(xs);
    let (mut qs, mut qh) = ([0; TQ1_0_QS], [0; TQ1_0_QH]);
    pack_trits(&xs.map(|v| to_trit(v, inv_d)), TQ1_0_RUNS, &mut qs, &mut qh);
    BlockTq1_0 { qs, qh, d }
}

/// Dequantizes a `TQ1_0` block into 256 `f32` values matching `dequantize_row_tq1_0`.
pub fn dequantize_tq1_0(blk: &BlockTq1_0, out: &mut [f32; QK_TQ]) {
    unpack_trits(&blk.qs, &blk.qh, TQ1_0_RUNS, blk.d, out);
}

/// Quantizes 128 `f32` values into a `PTQ1_0` block matching `quantize_row_ptq1_0_ref`.
pub fn quantize_ptq1_0(xs: &[f32; QK_PTQ1_0]) -> BlockPtq1_0 {
    let (d, inv_d) = amax_scale(xs);
    pack_ptq1_0(d, &xs.map(|v| to_trit(v, inv_d)))
}

/// The `PTQ1_0` block of 128 codes (0, 1, 2 for -1, 0, 1).
pub fn pack_ptq1_0(d: f16, codes: &[u8; QK_PTQ1_0]) -> BlockPtq1_0 {
    let (mut qs, mut qh) = ([0; PTQ1_0_QS], [0; PTQ1_0_QH]);
    pack_trits(codes, PTQ1_0_RUNS, &mut qs, &mut qh);
    BlockPtq1_0 { qs, qh, d }
}

/// Dequantizes a `PTQ1_0` block into 128 `f32` values matching `dequantize_row_ptq1_0`.
pub fn dequantize_ptq1_0(blk: &BlockPtq1_0, out: &mut [f32; QK_PTQ1_0]) {
    unpack_trits(&blk.qs, &blk.qh, PTQ1_0_RUNS, blk.d, out);
}

/// Computes the dot product of a `TQ1_0` weight block against 256 `f32` activations.
pub fn dot_tq1_0_f32(blk: &BlockTq1_0, ys: &[f32; QK_TQ]) -> f32 {
    let mut deq = [0.0_f32; QK_TQ];
    dequantize_tq1_0(blk, &mut deq);
    deq.iter().zip(ys.iter()).map(|(&a, &b)| a * b).sum()
}

/// Quantizes 256 `f32` values into a `TQ2_0` block matching `quantize_row_tq2_0_ref`.
pub fn quantize_tq2_0(xs: &[f32; QK_TQ]) -> BlockTq2_0 {
    let (d, inv_d) = amax_scale(xs);
    let mut qs = [0u8; 64];
    for j in (0..64).step_by(32) {
        let base = j * 4;
        for m in 0..32 {
            let mut byte = 0u8;
            for l in 0..4 {
                byte |= to_trit(xs[base + l * 32 + m], inv_d) << (l * 2);
            }
            qs[j + m] = byte;
        }
    }
    BlockTq2_0 { qs, d }
}

/// Dequantizes a `TQ2_0` block into 256 `f32` values matching `dequantize_row_tq2_0`.
pub fn dequantize_tq2_0(blk: &BlockTq2_0, out: &mut [f32; QK_TQ]) {
    let d = blk.d.to_f32();
    let mut y = 0usize;
    for j in (0..64).step_by(32) {
        for l in 0..4 {
            for m in 0..32 {
                let code = (blk.qs[j + m] >> (l * 2)) & 0x03;
                let xi = i8::try_from(code).unwrap_or(1) - 1;
                out[y] = f32::from(xi) * d;
                y += 1;
            }
        }
    }
}

/// Computes the dot product of a `TQ2_0` weight block against 256 `f32` activations.
pub fn dot_tq2_0_f32(blk: &BlockTq2_0, ys: &[f32; QK_TQ]) -> f32 {
    let mut deq = [0.0_f32; QK_TQ];
    dequantize_tq2_0(blk, &mut deq);
    deq.iter().zip(ys.iter()).map(|(&a, &b)| a * b).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_sizes_match_ggml_spec() {
        assert_eq!(std::mem::size_of::<BlockTq1_0>(), TQ1_0_BLOCK_BYTES);
        assert_eq!(std::mem::size_of::<BlockTq2_0>(), TQ2_0_BLOCK_BYTES);
        assert_eq!(std::mem::size_of::<BlockPtq1_0>(), PTQ1_0_BLOCK_BYTES);
    }

    #[test]
    fn tq1_0_and_tq2_0_roundtrip_and_dot() {
        let mut xs = [0.0_f32; QK_TQ];
        for (i, x) in xs.iter_mut().enumerate() {
            *x = match i % 3 {
                0 => -2.0,
                1 => 0.0,
                _ => 2.0,
            };
        }
        let mut ys = [0.0_f32; QK_TQ];
        for (i, y) in ys.iter_mut().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let v = (i as f32) * 0.01;
            *y = v;
        }
        let expected_dot: f32 = xs.iter().zip(ys.iter()).map(|(&a, &b)| a * b).sum();

        let b1 = quantize_tq1_0(&xs);
        let mut out1 = [0.0_f32; QK_TQ];
        dequantize_tq1_0(&b1, &mut out1);
        for (&a, &b) in xs.iter().zip(out1.iter()) {
            assert!((a - b).abs() < 1e-3);
        }
        assert!((dot_tq1_0_f32(&b1, &ys) - expected_dot).abs() < 1e-2);

        let b2 = quantize_tq2_0(&xs);
        let mut out2 = [0.0_f32; QK_TQ];
        dequantize_tq2_0(&b2, &mut out2);
        for (&a, &b) in xs.iter().zip(out2.iter()) {
            assert!((a - b).abs() < 1e-3);
        }
        assert!((dot_tq2_0_f32(&b2, &ys) - expected_dot).abs() < 1e-2);
    }
}
