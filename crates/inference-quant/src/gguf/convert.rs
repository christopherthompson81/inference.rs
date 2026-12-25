//! Stored GGUF types no kernel reads, whose values another type holds: they convert while they are read.

use half::f16;
use inference_tensor::Result;

use super::iqk_dequant::IQ4K_VALUES;

const Q8_0: u32 = 8;
const I2_S: u32 = 36;
const Q2_0: u32 = 42;
const Q6_0: u32 = 133;
const IQ1_BN: u32 = 134;
const IQ2_BN: u32 = 135;
const PQ2_0: u32 = 142;
const IQ4_KS_R16: u32 = 345;

const SCALE: usize = size_of::<f16>();
const F32_SCALE: usize = size_of::<f32>();
const Q2_0_ELEMS: usize = 64;
const PQ2_0_ELEMS: usize = 128;
const PQ2_0_BYTES: usize = SCALE + PQ2_0_ELEMS / 4;

/// The ggml type id that rows of `cols` elements of type `id` load as, where that is another one.
pub const fn loaded_as(id: u32, cols: usize) -> Option<u32> {
    match id {
        Q6_0 => Some(Q8_0),
        // its blocks are of 32, IQ4_KS's of 256
        IQ4_KS_R16 if !cols.is_multiple_of(IQ4_KS_ELEMS) => Some(Q8_0),
        I2_S | IQ1_BN | IQ2_BN | PQ2_0 => Some(Q2_0),
        _ => None,
    }
}

/// The rows of `cols` elements in `bytes` of type `id`, as the type [`loaded_as`] names.
pub fn convert(id: u32, cols: usize, bytes: &[u8]) -> Result<Vec<u8>> {
    let (elems, row_bytes): (usize, usize) = match id {
        I2_S => (I2_S_ELEMS, cols / I2_S_ELEMS * I2_S_BYTES),
        IQ1_BN => (BN_ELEMS, SCALE + cols / BN_ELEMS * IQ1_BN_BYTES),
        IQ2_BN => (BN_ELEMS, F32_SCALE + cols / BN_ELEMS * IQ2_BN_BYTES),
        PQ2_0 => (PQ2_0_ELEMS, cols / PQ2_0_ELEMS * PQ2_0_BYTES),
        Q6_0 => (Q8_0_ELEMS, cols / Q8_0_ELEMS * Q6_0_BYTES),
        IQ4_KS_R16 => {
            let group = GROUP_ROWS * F32_SCALE + cols / Q8_0_ELEMS * IQ4_KS_R16_BYTES;
            (Q8_0_ELEMS, group)
        }
        _ => inference_tensor::bail!("ggml type {id} is not converted while loading"),
    };
    let (rows, tail) = match id {
        I2_S => bytes.split_at(bytes.len().saturating_sub(I2_S_TAIL)),
        _ => (bytes, &[][..]),
    };
    if cols == 0 || !cols.is_multiple_of(elems) || !rows.len().is_multiple_of(row_bytes) {
        inference_tensor::bail!(
            "ggml type {id} needs rows of whole {elems}-element blocks, got {cols} elements"
        );
    }
    let mut out = Vec::new();
    match id {
        Q6_0 => {
            for block in rows.as_chunks::<Q6_0_BYTES>().0 {
                let scale = f16::from_le_bytes([block[0], block[1]]);
                push_q8_0(scale, |j| q6_0_value(block, j), &mut out);
            }
        }
        IQ4_KS_R16 => {
            for group in rows.chunks_exact(row_bytes) {
                iq4_ks_r16(group, &mut out);
            }
        }
        I2_S => i2_s(rows, f16::from_f32(f32_at(tail)), &mut out),
        PQ2_0 => {
            for block in rows.as_chunks::<PQ2_0_BYTES>().0 {
                pq2_0(block, &mut out);
            }
        }
        IQ1_BN => {
            for row in rows.chunks_exact(row_bytes) {
                let (scale, blocks) = row.split_at(SCALE);
                for block in blocks.as_chunks::<IQ1_BN_BYTES>().0 {
                    let scale = f16::from_le_bytes([scale[0], scale[1]]);
                    push_q2_0(scale, |j| iq1_bn_code(block, j), &mut out);
                }
            }
        }
        _ => {
            for row in rows.chunks_exact(row_bytes) {
                let (scale, blocks) = row.split_at(F32_SCALE);
                let scale = f16::from_f32(f32_at(scale));
                for block in blocks.as_chunks::<IQ2_BN_BYTES>().0 {
                    let code = |j: usize| (block[j % 16] >> (2 * (j / 16))) & 3;
                    push_q2_0(scale, code, &mut out);
                }
            }
        }
    }
    Ok(out)
}

/// What a tensor's converted values are still to be multiplied by, where it has an f32 scale its f16 ones only round.
/// `None` too for rows of different scales, which stay rounded; `group` rows lead with their scales together.
pub fn residual_scale(id: u32, cols: usize, group: usize, bytes: &[u8]) -> Option<f32> {
    let scale = match id {
        I2_S => f32_at(bytes.get(bytes.len().checked_sub(I2_S_TAIL)?..)?),
        IQ2_BN => {
            let row_bytes = F32_SCALE + cols / BN_ELEMS * IQ2_BN_BYTES;
            let mut scales = bytes
                .chunks_exact(group * row_bytes)
                .flat_map(|rows| rows[..group * F32_SCALE].as_chunks::<F32_SCALE>().0)
                .map(|scale| f32::from_le_bytes(*scale))
                // a row of zeros
                .filter(|&scale| scale != 0.0);
            let first = scales.next()?;
            if scales.any(|scale| scale != first) {
                return None;
            }
            first
        }
        _ => return None,
    };
    let residual = scale / f16::from_f32(scale).to_f32();
    (residual.is_finite() && residual != 1.0).then_some(residual)
}

fn f32_at(bytes: &[u8]) -> f32 {
    f32::from_le_bytes(std::array::from_fn(|i| bytes[i]))
}

fn push_q2_0(scale: f16, code: impl Fn(usize) -> u8, out: &mut Vec<u8>) {
    out.extend_from_slice(&scale.to_le_bytes());
    for j in (0..Q2_0_ELEMS).step_by(4) {
        out.push((0..4).fold(0, |byte, k| byte | code(j + k) << (2 * k)));
    }
}

const Q8_0_ELEMS: usize = 32;

fn push_q8_0(scale: f16, value: impl Fn(usize) -> i8, out: &mut Vec<u8>) {
    out.extend_from_slice(&scale.to_le_bytes());
    out.extend((0..Q8_0_ELEMS).map(|j| value(j).cast_unsigned()));
}

// ik_llama.cpp's Q6_0: an f16 scale, the two high bits of values j, j + 8, j + 16 and j + 24, then nibbles as Q4_0's
const Q6_0_BYTES: usize = 26;
const Q6_0_QH: usize = SCALE;
const Q6_0_QS: usize = Q6_0_QH + Q8_0_ELEMS / 4;

fn q6_0_value(block: &[u8; Q6_0_BYTES], j: usize) -> i8 {
    // bits 0..1 and 4..5 hold the first 16 values', 2..3 and 6..7 the others'
    let (half, j) = (j / 16, j % 16);
    let low = (block[Q6_0_QS + j] >> (4 * half)) & 0xf;
    let high = (block[Q6_0_QH + j % 8] >> (4 * (j / 8) + 2 * half)) & 3;
    (low | high << 4).cast_signed() - 32
}

const IQ4_KS_ELEMS: usize = 256;
const GROUP_ROWS: usize = 16;
const IQ4_KS_R16_BYTES: usize = GROUP_ROWS + GROUP_ROWS * Q8_0_ELEMS / 2;

// 16 interleaved rows, a block's scale rounded to the f16 Q8_0 keeps
fn iq4_ks_r16(group: &[u8], out: &mut Vec<u8>) {
    let (scales, blocks) = group.split_at(GROUP_ROWS * F32_SCALE);
    for (k, row_scale) in scales.as_chunks::<F32_SCALE>().0.iter().enumerate() {
        for block in blocks.as_chunks::<IQ4_KS_R16_BYTES>().0 {
            let ls = block[k];
            let scale = f32::from_le_bytes(*row_scale) * f32::from(i16::from(ls & 254) - 127);
            let table = usize::from(ls & 1) << 4;
            let value = |j: usize| {
                let (half, j) = (j / 16, j % 16);
                let byte = block[GROUP_ROWS + 4 * GROUP_ROWS * (j / 4) + 4 * k + j % 4];
                IQ4K_VALUES[table + usize::from((byte >> (4 * half)) & 0xf)]
            };
            push_q8_0(f16::from_f32(scale), value, out);
        }
    }
}

// Microsoft's BitNet type: 128 codes to 32 bytes, each byte's from 32 apart with the first highest, and after all of
// the tensor's codes its f32 scale
const I2_S_ELEMS: usize = 128;
const I2_S_BYTES: usize = I2_S_ELEMS / 4;
pub const I2_S_TAIL: usize = 32;

fn i2_s(codes: &[u8], scale: f16, out: &mut Vec<u8>) {
    for group in codes.as_chunks::<I2_S_BYTES>().0 {
        for half in [0, Q2_0_ELEMS] {
            let code = |j: usize| {
                let j = half + j;
                (group[j % I2_S_BYTES] >> (6 - 2 * (j / I2_S_BYTES))) & 3
            };
            push_q2_0(scale, code, out);
        }
    }
}

const BN_ELEMS: usize = 64;
const IQ1_BN_BYTES: usize = 13;
const IQ2_BN_BYTES: usize = BN_ELEMS / 4;

// ik_llama.cpp's IQ1_BN: in every 16 values three bytes of five base-3 digits, the 16th values' four in the last byte
fn iq1_bn_code(block: &[u8; IQ1_BN_BYTES], j: usize) -> u8 {
    const POW3: [u8; 5] = [81, 27, 9, 3, 1];
    let (run, at) = (j / 16, j % 16);
    let (byte, digit) = match at {
        15 => (block[IQ1_BN_BYTES - 1], run),
        _ => (block[3 * run + at / 5], at % 5),
    };
    #[allow(clippy::cast_possible_truncation)]
    let code = ((u16::from(byte.wrapping_mul(POW3[digit])) * 3) >> 8) as u8;
    code
}

// Q2_0's codes, with one scale to two of its blocks
fn pq2_0(block: &[u8], out: &mut Vec<u8>) {
    let (scale, qs) = block.split_at(SCALE);
    for half in qs.chunks_exact(qs.len() / 2) {
        out.extend_from_slice(scale);
        out.extend_from_slice(half);
    }
}
