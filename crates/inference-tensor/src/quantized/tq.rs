//! Ternary quantization block codecs matching llama.cpp's `TQ1_0` (type 34, base-3 packed,
//! 54 bytes / 256 values) and `TQ2_0` (type 35, 2-bit packed, 66 bytes / 256 values).

use half::f16;

pub const QK_TQ: usize = 256;
pub const TQ1_0_BLOCK_BYTES: usize = 54;
pub const TQ2_0_BLOCK_BYTES: usize = 66;

const POW3_5: [u8; 5] = [1, 3, 9, 27, 81];

/// One `TQ1_0` block: 240 values in `qs` (5 trits/byte) + 16 values in `qh` (4 trits/byte) + `f16` scale.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockTq1_0 {
    pub qs: [u8; 48],
    pub qh: [u8; 4],
    pub d: f16,
}

/// One `TQ2_0` block: 256 values in `qs` (4 values/byte, 2 bits each) + `f16` scale.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockTq2_0 {
    pub qs: [u8; 64],
    pub d: f16,
}

fn block_scale(xs: &[f32; QK_TQ]) -> f16 {
    let amax = xs.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
    f16::from_f32(amax)
}

fn to_trit(v: f32, inv_d: f32) -> u8 {
    let q = (v * inv_d).round().clamp(-1.0, 1.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let out = (q + 1.0) as u8;
    out
}

/// Quantizes 256 `f32` values into a `TQ1_0` block.
pub fn quantize_tq1_0(xs: &[f32; QK_TQ]) -> BlockTq1_0 {
    let d = block_scale(xs);
    let d_f32 = d.to_f32();
    let inv_d = if d_f32 > 0.0 { 1.0 / d_f32 } else { 0.0 };
    let mut qs = [0u8; 48];
    for (i, byte) in qs.iter_mut().enumerate() {
        let base = i * 5;
        let mut acc = 0u8;
        for (j, &p) in POW3_5.iter().enumerate() {
            acc += to_trit(xs[base + j], inv_d) * p;
        }
        *byte = acc;
    }
    let mut qh = [0u8; 4];
    for (i, byte) in qh.iter_mut().enumerate() {
        let base = 240 + i * 4;
        let mut acc = 0u8;
        for (j, &p) in POW3_5[..4].iter().enumerate() {
            acc += to_trit(xs[base + j], inv_d) * p;
        }
        *byte = acc;
    }
    BlockTq1_0 { qs, qh, d }
}

/// Dequantizes a `TQ1_0` block into 256 `f32` values.
pub fn dequantize_tq1_0(blk: &BlockTq1_0, out: &mut [f32; QK_TQ]) {
    let d = blk.d.to_f32();
    for (i, &byte) in blk.qs.iter().enumerate() {
        let base = i * 5;
        let mut rem = byte;
        for j in 0..5 {
            let trit = i8::try_from(rem % 3).unwrap_or(1) - 1;
            out[base + j] = f32::from(trit) * d;
            rem /= 3;
        }
    }
    for (i, &byte) in blk.qh.iter().enumerate() {
        let base = 240 + i * 4;
        let mut rem = byte;
        for j in 0..4 {
            let trit = i8::try_from(rem % 3).unwrap_or(1) - 1;
            out[base + j] = f32::from(trit) * d;
            rem /= 3;
        }
    }
}

/// Computes the dot product of a `TQ1_0` weight block against 256 `f32` activations.
pub fn dot_tq1_0_f32(blk: &BlockTq1_0, ys: &[f32; QK_TQ]) -> f32 {
    let mut deq = [0.0_f32; QK_TQ];
    dequantize_tq1_0(blk, &mut deq);
    deq.iter().zip(ys.iter()).map(|(&a, &b)| a * b).sum()
}

/// Quantizes 256 `f32` values into a `TQ2_0` block.
pub fn quantize_tq2_0(xs: &[f32; QK_TQ]) -> BlockTq2_0 {
    let d = block_scale(xs);
    let d_f32 = d.to_f32();
    let inv_d = if d_f32 > 0.0 { 1.0 / d_f32 } else { 0.0 };
    let mut qs = [0u8; 64];
    for (i, byte) in qs.iter_mut().enumerate() {
        let base = i * 4;
        let mut acc = 0u8;
        for j in 0..4 {
            acc |= to_trit(xs[base + j], inv_d) << (j * 2);
        }
        *byte = acc;
    }
    BlockTq2_0 { qs, d }
}

/// Dequantizes a `TQ2_0` block into 256 `f32` values.
pub fn dequantize_tq2_0(blk: &BlockTq2_0, out: &mut [f32; QK_TQ]) {
    let d = blk.d.to_f32();
    for (i, &byte) in blk.qs.iter().enumerate() {
        let base = i * 4;
        for j in 0..4 {
            let code = (byte >> (j * 2)) & 0x03;
            let trit = i8::try_from(code).unwrap_or(1) - 1;
            out[base + j] = f32::from(trit) * d;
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
