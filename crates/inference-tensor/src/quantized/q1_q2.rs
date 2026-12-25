//! Symmetric low-bit block codecs matching mainline llama.cpp's `ggml-quants.c`:
//! - `Q1_0` (type 41, 1-bit sign with L1-mean scale, 18 bytes / 128 values)
//! - `Q2_0` (type 42, 2-bit symmetric with amax scale, 18 bytes / 64 values)
//! - `PQ2_0` (type 142, `Q2_0` with one scale to 128 values, 34 bytes)

use half::f16;

use super::tq::amax_scale;

pub const QK1_0: usize = 128;
pub const Q1_0_BLOCK_BYTES: usize = 18;
pub const QK2_0: usize = 64;
pub const Q2_0_BLOCK_BYTES: usize = 18;
pub const QK_PQ2_0: usize = 128;
pub const PQ2_0_BLOCK_BYTES: usize = 34;

/// One `Q1_0` block: 128 sign bits packed LSB-first in `qs` + `f16` mean-abs scale `d`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockQ1_0 {
    pub d: f16,
    pub qs: [u8; QK1_0 / 8],
}

/// One `Q2_0` block: 64 2-bit codes (`0=-1, 1=0, 2=+1, 3=+2`) packed LSB-first in `qs` + `f16` amax scale `d`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockQ2_0 {
    pub d: f16,
    pub qs: [u8; QK2_0 / 4],
}

/// Quantizes 128 `f32` values into a `Q1_0` block matching `quantize_row_q1_0_ref`.
pub fn quantize_q1_0(xs: &[f32; QK1_0]) -> BlockQ1_0 {
    let mut sum_abs = 0.0_f32;
    for &v in xs {
        sum_abs += v.abs();
    }
    let d = f16::from_f32(sum_abs / QK1_0 as f32);
    let mut qs = [0u8; QK1_0 / 8];
    for (j, &v) in xs.iter().enumerate() {
        if v >= 0.0 {
            qs[j / 8] |= 1u8 << (j % 8);
        }
    }
    BlockQ1_0 { d, qs }
}

/// Dequantizes a `Q1_0` block into 128 `f32` values matching `dequantize_row_q1_0`.
pub fn dequantize_q1_0(blk: &BlockQ1_0, out: &mut [f32; QK1_0]) {
    let d = blk.d.to_f32();
    let neg_d = -d;
    for (j, dst) in out.iter_mut().enumerate() {
        let bit = (blk.qs[j / 8] >> (j % 8)) & 1;
        *dst = if bit != 0 { d } else { neg_d };
    }
}

// 2-bit codes of `xs` over its largest magnitude, which is returned
fn pack_crumbs(xs: &[f32], qs: &mut [u8]) -> f16 {
    let (d, id) = amax_scale(xs);
    for (four, byte) in xs.as_chunks::<4>().0.iter().zip(qs) {
        *byte = four.iter().enumerate().fold(0, |b, (j, &v)| {
            let q = (v * id).round().clamp(-1.0, 2.0);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let code = (q + 1.0) as u8;
            b | (code << (j * 2))
        });
    }
    d
}

/// Quantizes 64 `f32` values into a `Q2_0` block matching `quantize_row_q2_0_ref`.
pub fn quantize_q2_0(xs: &[f32; QK2_0]) -> BlockQ2_0 {
    let mut qs = [0; QK2_0 / 4];
    let d = pack_crumbs(xs, &mut qs);
    BlockQ2_0 { d, qs }
}

/// Quantizes 128 `f32` values into a `PQ2_0` block (its f16 scale, then its codes) matching `quantize_row_pq2_0_ref`.
pub fn quantize_pq2_0(xs: &[f32; QK_PQ2_0]) -> [u8; PQ2_0_BLOCK_BYTES] {
    let mut out = [0; PQ2_0_BLOCK_BYTES];
    let (scale, qs) = out.split_at_mut(size_of::<f16>());
    let d = pack_crumbs(xs, qs);
    scale.copy_from_slice(&d.to_le_bytes());
    out
}

/// Dequantizes a `Q2_0` block into 64 `f32` values matching `dequantize_row_q2_0`.
pub fn dequantize_q2_0(blk: &BlockQ2_0, out: &mut [f32; QK2_0]) {
    let d = blk.d.to_f32();
    for (j, dst) in out.iter_mut().enumerate() {
        let q = (blk.qs[j / 4] >> ((j % 4) * 2)) & 0x03;
        *dst = f32::from(i8::try_from(q).unwrap_or(1) - 1) * d;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_sizes_match_ggml_spec() {
        assert_eq!(std::mem::size_of::<BlockQ1_0>(), Q1_0_BLOCK_BYTES);
        assert_eq!(std::mem::size_of::<BlockQ2_0>(), Q2_0_BLOCK_BYTES);
    }

    #[test]
    fn q1_0_round_trips() {
        let mut xs = [0.0_f32; QK1_0];
        for (i, x) in xs.iter_mut().enumerate() {
            *x = if i % 2 == 0 { 1.5 } else { -1.5 };
        }
        let blk = quantize_q1_0(&xs);
        let mut out = [0.0_f32; QK1_0];
        dequantize_q1_0(&blk, &mut out);
        assert_eq!(out, xs);
    }

    #[test]
    fn q2_0_round_trips() {
        let mut xs = [0.0_f32; QK2_0];
        for (i, x) in xs.iter_mut().enumerate() {
            *x = match i % 4 {
                0 => -2.0,
                1 => 0.0,
                2 => 2.0,
                _ => 2.0,
            };
        }
        let blk = quantize_q2_0(&xs);
        let mut out = [0.0_f32; QK2_0];
        dequantize_q2_0(&blk, &mut out);
        assert_eq!(out, xs);
    }
}
