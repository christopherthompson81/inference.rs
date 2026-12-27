#![allow(clippy::needless_range_loop)]

use super::k_quants::{
    BlockQ2K, BlockQ3K, BlockQ4_0, BlockQ4K, BlockQ5K, BlockQ6K, BlockQ8_0, BlockQ8K, QK_K, QK8_0,
};
#[cfg(target_arch = "aarch64")]
use super::repack::BlockQ4_0x4;
#[cfg(target_arch = "aarch64")]
use super::repack::BlockQ8_0x4;
use byteorder::{ByteOrder, LittleEndian};
use half::f16;

#[allow(unused_imports)]
#[cfg(target_arch = "arm")]
use core::arch::arm::*;

#[allow(unused_imports)]
#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn vdotq_s32(a: int8x16_t, b: int8x16_t) -> int32x4_t {
    unsafe {
        let mut acc: int32x4_t = vdupq_n_s32(0);
        core::arch::asm!(
            "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(nostack, nomem),
        );
        acc
    }
}

/// Two SDOT ops into one accumulator
#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn vdotq_s32_pair(a0: int8x16_t, b0: int8x16_t, a1: int8x16_t, b1: int8x16_t) -> int32x4_t {
    unsafe {
        let mut acc: int32x4_t = vdupq_n_s32(0);
        core::arch::asm!(
            "sdot {acc:v}.4s, {a0:v}.16b, {b0:v}.16b",
            "sdot {acc:v}.4s, {a1:v}.16b, {b1:v}.16b",
            acc = inout(vreg) acc,
            a0 = in(vreg) a0,
            b0 = in(vreg) b0,
            a1 = in(vreg) a1,
            b1 = in(vreg) b1,
            options(nostack, nomem),
        );
        acc
    }
}

/// Accumulating SDOT: acc += dot4(a, b) for each lane.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "dotprod")]
pub(super) unsafe fn sdot_acc(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    unsafe {
        let mut out = acc;
        core::arch::asm!(
            "sdot {out:v}.4s, {a:v}.16b, {b:v}.16b",
            out = inout(vreg) out,
            a   = in(vreg) a,
            b   = in(vreg) b,
            options(nostack, nomem),
        );
        out
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn sdot_laneq_s32<const LANE: i32>(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    unsafe {
        sdot_acc(
            acc,
            a,
            vreinterpretq_s8_s32(vdupq_laneq_s32::<LANE>(vreinterpretq_s32_s8(b))),
        )
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "i8mm")]
pub(super) unsafe fn smmla_s32(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    unsafe {
        let mut out = acc;
        core::arch::asm!(
            "smmla {out:v}.4s, {a:v}.16b, {b:v}.16b",
            out = inout(vreg) out,
            a = in(vreg) a,
            b = in(vreg) b,
            options(nostack, nomem),
        );
        out
    }
}

#[inline(always)]
unsafe fn merge_signed_max(
    abs_a: float32x4_t,
    smax_a: float32x4_t,
    abs_b: float32x4_t,
    smax_b: float32x4_t,
) -> (float32x4_t, float32x4_t) {
    unsafe {
        (
            vmaxq_f32(abs_a, abs_b),
            vbslq_f32(vcgtq_f32(abs_b, abs_a), smax_b, smax_a),
        )
    }
}

#[inline(always)]
pub(crate) fn vec_dot_q4_0_q8_0(n: usize, xs: &[BlockQ4_0], ys: &[BlockQ8_0]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK8_0),
        "vec_dot_q4_0_q8_0: {n} is not divisible by {QK8_0}"
    );
    let nb = n / QK8_0;
    unsafe {
        let mut sumv0 = vdupq_n_f32(0.0f32);
        for i in 0..nb {
            let x0 = &xs[i];
            let y0 = &ys[i];

            let m4b = vdupq_n_u8(0x0F);
            let s8b = vdupq_n_s8(0x8);

            let v0_0 = vld1q_u8(x0.qs.as_ptr());

            // 4-bit -> 8-bit
            let v0_0l = vreinterpretq_s8_u8(vandq_u8(v0_0, m4b));
            let v0_0h = vreinterpretq_s8_u8(vshrq_n_u8(v0_0, 4));

            // sub 8
            let v0_0ls = vsubq_s8(v0_0l, s8b);
            let v0_0hs = vsubq_s8(v0_0h, s8b);

            // load y
            let v1_0l = vld1q_s8(y0.qs.as_ptr());
            let v1_0h = vld1q_s8(y0.qs.as_ptr().add(16));

            let pl0 = vdotq_s32(v0_0ls, v1_0l);
            let ph0 = vdotq_s32(v0_0hs, v1_0h);
            sumv0 = vmlaq_n_f32(
                sumv0,
                vcvtq_f32_s32(vaddq_s32(pl0, ph0)),
                x0.d.to_f32() * y0.d.to_f32(),
            );
        }
        vaddvq_f32(sumv0)
    }
}

#[inline(always)]
pub(crate) fn vec_dot_q8_0_q8_0(n: usize, xs: &[BlockQ8_0], ys: &[BlockQ8_0]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK8_0),
        "vec_dot_q8_0_q8_0: {n} is not divisible by {QK8_0}"
    );
    let nb = n / QK8_0;
    unsafe {
        let mut sumv0 = vdupq_n_f32(0.0f32);
        for i in 0..nb {
            let x0 = &xs[i];
            let y0 = &ys[i];

            let x0_0 = vld1q_s8(x0.qs.as_ptr());
            let x0_1 = vld1q_s8(x0.qs.as_ptr().add(16));

            // load y
            let y0_0 = vld1q_s8(y0.qs.as_ptr());
            let y0_1 = vld1q_s8(y0.qs.as_ptr().add(16));

            let p0 = vdotq_s32(x0_0, y0_0);
            let p1 = vdotq_s32(x0_1, y0_1);

            sumv0 = vmlaq_n_f32(
                sumv0,
                vcvtq_f32_s32(vaddq_s32(p0, p1)),
                x0.d.to_f32() * y0.d.to_f32(),
            );
        }
        vaddvq_f32(sumv0)
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) fn quantize_q8_0(xs: &[f32], ys: &mut [BlockQ8_0]) {
    debug_assert!(xs.len().is_multiple_of(QK8_0));
    debug_assert_eq!(ys.len(), xs.len() / QK8_0);

    let (x_chunks, _) = xs.as_chunks::<QK8_0>();
    for (chunk, y) in x_chunks.iter().zip(ys.iter_mut()) {
        unsafe {
            let p = chunk.as_ptr();
            let v0 = vld1q_f32(p);
            let v1 = vld1q_f32(p.add(4));
            let v2 = vld1q_f32(p.add(8));
            let v3 = vld1q_f32(p.add(12));
            let v4 = vld1q_f32(p.add(16));
            let v5 = vld1q_f32(p.add(20));
            let v6 = vld1q_f32(p.add(24));
            let v7 = vld1q_f32(p.add(28));

            let a01 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
            let a23 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
            let a45 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
            let a67 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
            let amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(a01, a23), vmaxq_f32(a45, a67)));
            let d = amax / ((1 << 7) - 1) as f32;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            y.d = f16::from_f32(d);
            let id = vdupq_n_f32(id);

            let s01 = vcombine_s16(
                vqmovn_s32(vcvtaq_s32_f32(vmulq_f32(v0, id))),
                vqmovn_s32(vcvtaq_s32_f32(vmulq_f32(v1, id))),
            );
            let s23 = vcombine_s16(
                vqmovn_s32(vcvtaq_s32_f32(vmulq_f32(v2, id))),
                vqmovn_s32(vcvtaq_s32_f32(vmulq_f32(v3, id))),
            );
            let q0 = vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23));
            vst1q_s8(y.qs.as_mut_ptr(), q0);

            let s45 = vcombine_s16(
                vqmovn_s32(vcvtaq_s32_f32(vmulq_f32(v4, id))),
                vqmovn_s32(vcvtaq_s32_f32(vmulq_f32(v5, id))),
            );
            let s67 = vcombine_s16(
                vqmovn_s32(vcvtaq_s32_f32(vmulq_f32(v6, id))),
                vqmovn_s32(vcvtaq_s32_f32(vmulq_f32(v7, id))),
            );
            let q1 = vcombine_s8(vqmovn_s16(s45), vqmovn_s16(s67));
            vst1q_s8(y.qs.as_mut_ptr().add(16), q1);
        }
    }
}

#[inline(always)]
pub(crate) fn vec_dot_4_q8_0_q8_0(
    n: usize,
    xs0: &[BlockQ8_0],
    xs1: &[BlockQ8_0],
    xs2: &[BlockQ8_0],
    xs3: &[BlockQ8_0],
    ys: &[BlockQ8_0],
) -> (f32, f32, f32, f32) {
    debug_assert!(
        n.is_multiple_of(QK8_0),
        "vec_dot_4_q8_0_q8_0: {n} is not divisible by {QK8_0}"
    );
    let nb = n / QK8_0;
    unsafe {
        let mut sum0 = vdupq_n_f32(0.0f32);
        let mut sum1 = vdupq_n_f32(0.0f32);
        let mut sum2 = vdupq_n_f32(0.0f32);
        let mut sum3 = vdupq_n_f32(0.0f32);
        for i in 0..nb {
            let y = &ys[i];
            let y0 = vld1q_s8(y.qs.as_ptr());
            let y1 = vld1q_s8(y.qs.as_ptr().add(16));
            let yd = y.d.to_f32();
            let x0 = &xs0[i];
            let x1 = &xs1[i];
            let x2 = &xs2[i];
            let x3 = &xs3[i];
            // Each column uses 2 SDOTs fused into one accumulator via vdotq_s32_pair.
            // All 4 columns share y0/y1 and have independent accumulators.
            let p0 = vdotq_s32_pair(
                vld1q_s8(x0.qs.as_ptr()),
                y0,
                vld1q_s8(x0.qs.as_ptr().add(16)),
                y1,
            );
            let p1 = vdotq_s32_pair(
                vld1q_s8(x1.qs.as_ptr()),
                y0,
                vld1q_s8(x1.qs.as_ptr().add(16)),
                y1,
            );
            let p2 = vdotq_s32_pair(
                vld1q_s8(x2.qs.as_ptr()),
                y0,
                vld1q_s8(x2.qs.as_ptr().add(16)),
                y1,
            );
            let p3 = vdotq_s32_pair(
                vld1q_s8(x3.qs.as_ptr()),
                y0,
                vld1q_s8(x3.qs.as_ptr().add(16)),
                y1,
            );
            sum0 = vmlaq_n_f32(sum0, vcvtq_f32_s32(p0), x0.d.to_f32() * yd);
            sum1 = vmlaq_n_f32(sum1, vcvtq_f32_s32(p1), x1.d.to_f32() * yd);
            sum2 = vmlaq_n_f32(sum2, vcvtq_f32_s32(p2), x2.d.to_f32() * yd);
            sum3 = vmlaq_n_f32(sum3, vcvtq_f32_s32(p3), x3.d.to_f32() * yd);
        }
        (
            vaddvq_f32(sum0),
            vaddvq_f32(sum1),
            vaddvq_f32(sum2),
            vaddvq_f32(sum3),
        )
    }
}

#[cfg(target_arch = "aarch64")]
fn quantize_q8_0x4_interleaved<const BLOCK_LEN: usize>(
    lhs: &[f32],
    k: usize,
    row: usize,
    out: &mut [BlockQ8_0x4],
) {
    let k_in_blocks = k / QK8_0;
    for b in 0..k_in_blocks {
        let mut p = BlockQ8_0x4 {
            d: [f16::ZERO; 4],
            qs: [0; QK8_0 * 4],
        };
        let mut ids = [0f32; 4];
        for r in 0..4 {
            let xs = &lhs[(row + r) * k + b * QK8_0..(row + r) * k + (b + 1) * QK8_0];
            let mut amax = 0f32;
            for &x in xs {
                amax = amax.max(x.abs());
            }
            let d = amax / ((1 << 7) - 1) as f32;
            ids[r] = if d != 0f32 { 1. / d } else { 0. };
            p.d[r] = f16::from_f32(d);
        }
        for r in 0..4 {
            let xs = &lhs[(row + r) * k + b * QK8_0..(row + r) * k + (b + 1) * QK8_0];
            for (j, &x) in xs.iter().enumerate() {
                p.qs[(j / BLOCK_LEN) * BLOCK_LEN * 4 + r * BLOCK_LEN + j % BLOCK_LEN] =
                    (x * ids[r]).round() as i8;
            }
        }
        out[b] = p;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_4_q4_0x4_q8_0_4x4(n: usize, xs: &[BlockQ4_0x4], ys: &[BlockQ8_0]) -> [f32; 4] {
    unsafe {
        debug_assert!(n.is_multiple_of(QK8_0));
        let mut out = [0f32; 4];
        let high_mask = vdupq_n_u8(0xf0);
        let mut acc = vdupq_n_f32(0.);

        for (x, y) in xs.iter().zip(ys.iter()) {
            let bd = load_f16x4(x.d.as_ptr());
            let ad = vdupq_n_f32(y.d.to_f32());
            let a0 = vld1q_s8(y.qs.as_ptr());
            let a1 = vld1q_s8(y.qs.as_ptr().add(16));
            let b0 = vld1q_s8(x.qs.as_ptr());
            let b1 = vld1q_s8(x.qs.as_ptr().add(16));
            let b2 = vld1q_s8(x.qs.as_ptr().add(32));
            let b3 = vld1q_s8(x.qs.as_ptr().add(48));
            let mut ret = vdupq_n_s32(0);

            macro_rules! dot_lane {
                ($lane:literal, $b:expr, $a:expr) => {{
                    ret = sdot_laneq_s32::<$lane>(ret, $b, $a);
                }};
            }

            dot_lane!(
                0,
                vreinterpretq_s8_u8(vshlq_n_u8(vreinterpretq_u8_s8(b0), 4)),
                a0
            );
            dot_lane!(
                1,
                vreinterpretq_s8_u8(vshlq_n_u8(vreinterpretq_u8_s8(b1), 4)),
                a0
            );
            dot_lane!(
                2,
                vreinterpretq_s8_u8(vshlq_n_u8(vreinterpretq_u8_s8(b2), 4)),
                a0
            );
            dot_lane!(
                3,
                vreinterpretq_s8_u8(vshlq_n_u8(vreinterpretq_u8_s8(b3), 4)),
                a0
            );
            dot_lane!(
                0,
                vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(b0), high_mask)),
                a1
            );
            dot_lane!(
                1,
                vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(b1), high_mask)),
                a1
            );
            dot_lane!(
                2,
                vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(b2), high_mask)),
                a1
            );
            dot_lane!(
                3,
                vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(b3), high_mask)),
                a1
            );

            acc = vmlaq_f32(
                acc,
                vmulq_n_f32(vcvtq_f32_s32(ret), 1. / 16.),
                vmulq_f32(ad, bd),
            );
        }

        vst1q_f32(out.as_mut_ptr(), acc);
        out
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_4_q4_0x4_q8_0_4x8(n: usize, xs: &[BlockQ4_0x4], ys: &[BlockQ8_0]) -> [f32; 4] {
    unsafe {
        debug_assert!(n.is_multiple_of(QK8_0));
        let mut out = [0f32; 4];
        let high_mask = vdupq_n_u8(0xf0);
        let mut acc = vdupq_n_f32(0.);

        for (x, y) in xs.iter().zip(ys.iter()) {
            let bd = load_f16x4(x.d.as_ptr());
            let ad = vdupq_n_f32(y.d.to_f32());
            let a0 = vreinterpretq_s8_s64(vld1q_dup_s64(y.qs.as_ptr() as *const i64));
            let a1 = vreinterpretq_s8_s64(vld1q_dup_s64(y.qs.as_ptr().add(8) as *const i64));
            let a2 = vreinterpretq_s8_s64(vld1q_dup_s64(y.qs.as_ptr().add(16) as *const i64));
            let a3 = vreinterpretq_s8_s64(vld1q_dup_s64(y.qs.as_ptr().add(24) as *const i64));
            let b0 = vld1q_s8(x.qs.as_ptr());
            let b1 = vld1q_s8(x.qs.as_ptr().add(16));
            let b2 = vld1q_s8(x.qs.as_ptr().add(32));
            let b3 = vld1q_s8(x.qs.as_ptr().add(48));
            let mut ret0 = vdupq_n_s32(0);
            let mut ret1 = vdupq_n_s32(0);

            ret0 = sdot_acc(
                ret0,
                vreinterpretq_s8_u8(vshlq_n_u8(vreinterpretq_u8_s8(b0), 4)),
                a0,
            );
            ret1 = sdot_acc(
                ret1,
                vreinterpretq_s8_u8(vshlq_n_u8(vreinterpretq_u8_s8(b1), 4)),
                a0,
            );
            ret0 = sdot_acc(
                ret0,
                vreinterpretq_s8_u8(vshlq_n_u8(vreinterpretq_u8_s8(b2), 4)),
                a1,
            );
            ret1 = sdot_acc(
                ret1,
                vreinterpretq_s8_u8(vshlq_n_u8(vreinterpretq_u8_s8(b3), 4)),
                a1,
            );
            ret0 = sdot_acc(
                ret0,
                vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(b0), high_mask)),
                a2,
            );
            ret1 = sdot_acc(
                ret1,
                vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(b1), high_mask)),
                a2,
            );
            ret0 = sdot_acc(
                ret0,
                vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(b2), high_mask)),
                a3,
            );
            ret1 = sdot_acc(
                ret1,
                vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(b3), high_mask)),
                a3,
            );

            let ret = vpaddq_s32(ret0, ret1);
            acc = vmlaq_f32(
                acc,
                vmulq_n_f32(vcvtq_f32_s32(ret), 1. / 16.),
                vmulq_f32(ad, bd),
            );
        }

        vst1q_f32(out.as_mut_ptr(), acc);
        out
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn vec_dot_4_q4_0x4_q8_0(n: usize, xs: &[BlockQ4_0x4], ys: &[BlockQ8_0]) -> [f32; 4] {
    unsafe {
        if crate::cpu::features::get().i8mm {
            vec_dot_4_q4_0x4_q8_0_4x8(n, xs, ys)
        } else {
            vec_dot_4_q4_0x4_q8_0_4x4(n, xs, ys)
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn matmul_q4_0_x4_gemv(
    (_m, k, n): (usize, usize, usize),
    lhs: &[f32],
    repacked: &[BlockQ4_0x4],
    dst: &mut [f32],
) -> crate::Result<()> {
    debug_assert!(k.is_multiple_of(QK8_0));
    debug_assert!(n.is_multiple_of(4));
    let k_in_blocks = k / QK8_0;
    let n_groups = n / 4;

    thread_local! {
        static LHS_Q4_0_GEMV_SCRATCH: std::cell::RefCell<Vec<u64>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    let elem_size = std::mem::size_of::<BlockQ8_0>();
    let required_len = (k_in_blocks * elem_size).div_ceil(8);
    LHS_Q4_0_GEMV_SCRATCH.with(|cell| -> crate::Result<()> {
        let mut scratch = cell.borrow_mut();
        if scratch.len() < required_len {
            scratch.resize(required_len, 0);
        }
        let lhs_b: &mut [BlockQ8_0] = unsafe {
            std::slice::from_raw_parts_mut(scratch.as_mut_ptr() as *mut BlockQ8_0, k_in_blocks)
        };
        <BlockQ8_0 as super::GgmlType>::from_float(lhs, lhs_b);

        let pool = crate::utils::barrier_pool();
        let lhs_ptr = lhs_b.as_ptr() as usize;
        let repacked_ptr = repacked.as_ptr() as usize;
        let dst_ptr = dst.as_mut_ptr() as usize;
        let x4_block_bytes = std::mem::size_of::<BlockQ4_0x4>();

        pool.execute_chunked(n_groups, |range| {
            let lhs_row =
                unsafe { std::slice::from_raw_parts(lhs_ptr as *const BlockQ8_0, k_in_blocks) };
            let dst_ptr = dst_ptr as *mut f32;
            for g in range {
                let xs = unsafe {
                    std::slice::from_raw_parts(
                        (repacked_ptr + g * k_in_blocks * x4_block_bytes) as *const BlockQ4_0x4,
                        k_in_blocks,
                    )
                };
                let results = vec_dot_4_q4_0x4_q8_0(k, xs, lhs_row);
                unsafe {
                    std::ptr::copy_nonoverlapping(results.as_ptr(), dst_ptr.add(g * 4), 4);
                }
            }
        });

        Ok(())
    })
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn store_q4_0x4_4x4(
    dst: *mut f32,
    n: usize,
    row: usize,
    col: usize,
    lhs: &[BlockQ8_0x4],
    rhs: &[BlockQ4_0x4],
    k_in_blocks: usize,
) {
    unsafe {
        let mut sum0 = vdupq_n_f32(0.);
        let mut sum1 = vdupq_n_f32(0.);
        let mut sum2 = vdupq_n_f32(0.);
        let mut sum3 = vdupq_n_f32(0.);
        let high_mask = vdupq_n_u8(0xf0);

        for i in 0..k_in_blocks {
            let x = &rhs[i];
            let y = &lhs[i];
            let bd = [
                x.d[0].to_f32(),
                x.d[1].to_f32(),
                x.d[2].to_f32(),
                x.d[3].to_f32(),
            ];
            let bd = vld1q_f32(bd.as_ptr());
            let ad = [
                y.d[0].to_f32(),
                y.d[1].to_f32(),
                y.d[2].to_f32(),
                y.d[3].to_f32(),
            ];

            let mut ret0 = vdupq_n_s32(0);
            let mut ret1 = vdupq_n_s32(0);
            let mut ret2 = vdupq_n_s32(0);
            let mut ret3 = vdupq_n_s32(0);

            macro_rules! dot_rows {
                ($xv:expr, $yv:expr) => {{
                    ret0 = sdot_laneq_s32::<0>(ret0, $xv, $yv);
                    ret1 = sdot_laneq_s32::<1>(ret1, $xv, $yv);
                    ret2 = sdot_laneq_s32::<2>(ret2, $xv, $yv);
                    ret3 = sdot_laneq_s32::<3>(ret3, $xv, $yv);
                }};
            }

            for j in 0..QK8_0 / 8 {
                let q4 = vld1q_s8(x.qs.as_ptr().add(j * 16));
                let q4lo = vreinterpretq_s8_u8(vshlq_n_u8(vreinterpretq_u8_s8(q4), 4));
                let q4hi = vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(q4), high_mask));
                dot_rows!(q4lo, vld1q_s8(y.qs.as_ptr().add(j * 16)));
                dot_rows!(q4hi, vld1q_s8(y.qs.as_ptr().add((j + 4) * 16)));
            }

            sum0 = vmlaq_f32(
                sum0,
                vmulq_n_f32(vcvtq_f32_s32(ret0), 1. / 16.),
                vmulq_n_f32(bd, ad[0]),
            );
            sum1 = vmlaq_f32(
                sum1,
                vmulq_n_f32(vcvtq_f32_s32(ret1), 1. / 16.),
                vmulq_n_f32(bd, ad[1]),
            );
            sum2 = vmlaq_f32(
                sum2,
                vmulq_n_f32(vcvtq_f32_s32(ret2), 1. / 16.),
                vmulq_n_f32(bd, ad[2]),
            );
            sum3 = vmlaq_f32(
                sum3,
                vmulq_n_f32(vcvtq_f32_s32(ret3), 1. / 16.),
                vmulq_n_f32(bd, ad[3]),
            );
        }

        vst1q_f32(dst.add(row * n + col), sum0);
        vst1q_f32(dst.add((row + 1) * n + col), sum1);
        vst1q_f32(dst.add((row + 2) * n + col), sum2);
        vst1q_f32(dst.add((row + 3) * n + col), sum3);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub(crate) fn matmul_q4_0_x4(
    (m, k, n): (usize, usize, usize),
    lhs: &[f32],
    repacked: &[BlockQ4_0x4],
    dst: &mut [f32],
) -> crate::Result<()> {
    debug_assert!(k.is_multiple_of(QK8_0));
    debug_assert!(n.is_multiple_of(4));
    if m == 1 {
        return matmul_q4_0_x4_gemv((m, k, n), lhs, repacked, dst);
    }
    debug_assert!(m.is_multiple_of(4));
    let k_in_blocks = k / QK8_0;
    let n_groups = n / 4;
    let row_groups = m / 4;

    thread_local! {
        static LHS_Q4_0_X4_SCRATCH: std::cell::RefCell<Vec<u64>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    let elem_size = std::mem::size_of::<BlockQ8_0x4>();
    let required_len = (row_groups * k_in_blocks * elem_size).div_ceil(8);
    LHS_Q4_0_X4_SCRATCH.with(|cell| -> crate::Result<()> {
        let mut scratch = cell.borrow_mut();
        if scratch.len() < required_len {
            scratch.resize(required_len, 0);
        }
        let lhs_x4: &mut [BlockQ8_0x4] = unsafe {
            std::slice::from_raw_parts_mut(
                scratch.as_mut_ptr() as *mut BlockQ8_0x4,
                row_groups * k_in_blocks,
            )
        };
        for group in 0..row_groups {
            quantize_q8_0x4_interleaved::<4>(
                lhs,
                k,
                group * 4,
                &mut lhs_x4[group * k_in_blocks..(group + 1) * k_in_blocks],
            );
        }

        let tiles_total = row_groups * n_groups;
        let pool = crate::utils::barrier_pool();
        let lhs_ptr = lhs_x4.as_ptr() as usize;
        let repacked_ptr = repacked.as_ptr() as usize;
        let dst_ptr = dst.as_mut_ptr() as usize;

        pool.execute_chunked(tiles_total, |range| {
            let lhs_ptr = lhs_ptr as *const BlockQ8_0x4;
            let repacked_ptr = repacked_ptr as *const BlockQ4_0x4;
            let dst_ptr = dst_ptr as *mut f32;
            for tile in range {
                let row_group = tile / n_groups;
                let col_group = tile - row_group * n_groups;
                let row = row_group * 4;
                let col = col_group * 4;
                let lhs_tile = unsafe {
                    std::slice::from_raw_parts(lhs_ptr.add(row_group * k_in_blocks), k_in_blocks)
                };
                let rhs_tile = unsafe {
                    std::slice::from_raw_parts(
                        repacked_ptr.add(col_group * k_in_blocks),
                        k_in_blocks,
                    )
                };
                unsafe { store_q4_0x4_4x4(dst_ptr, n, row, col, lhs_tile, rhs_tile, k_in_blocks) };
            }
        });

        Ok(())
    })
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
unsafe fn store_q4_0x4_4x4_i8mm(
    dst: *mut f32,
    n: usize,
    row: usize,
    col: usize,
    lhs: &[BlockQ8_0x4],
    rhs: &[BlockQ4_0x4],
    k_in_blocks: usize,
) {
    unsafe {
        let high_mask = vdupq_n_u8(0xf0);
        let mut sum0 = vdupq_n_f32(0.);
        let mut sum1 = vdupq_n_f32(0.);
        let mut sum2 = vdupq_n_f32(0.);
        let mut sum3 = vdupq_n_f32(0.);

        for i in 0..k_in_blocks {
            let x = &rhs[i];
            let y = &lhs[i];
            let bd = [
                x.d[0].to_f32(),
                x.d[1].to_f32(),
                x.d[2].to_f32(),
                x.d[3].to_f32(),
            ];
            let bd = vld1q_f32(bd.as_ptr());
            let ad = [
                y.d[0].to_f32(),
                y.d[1].to_f32(),
                y.d[2].to_f32(),
                y.d[3].to_f32(),
            ];

            let mut acc00 = vdupq_n_s32(0);
            let mut acc01 = vdupq_n_s32(0);
            let mut acc10 = vdupq_n_s32(0);
            let mut acc11 = vdupq_n_s32(0);

            for chunk in 0..2 {
                let q4_offset = chunk * 32;
                let q8_lo_offset = chunk * 32;
                let q8_hi_offset = (chunk + 2) * 32;

                let q4_01 = vld1q_s8(x.qs.as_ptr().add(q4_offset));
                let q4_23 = vld1q_s8(x.qs.as_ptr().add(q4_offset + 16));
                let q4lo_01 = vreinterpretq_s8_u8(vshlq_n_u8(vreinterpretq_u8_s8(q4_01), 4));
                let q4lo_23 = vreinterpretq_s8_u8(vshlq_n_u8(vreinterpretq_u8_s8(q4_23), 4));
                let q4hi_01 = vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(q4_01), high_mask));
                let q4hi_23 = vreinterpretq_s8_u8(vandq_u8(vreinterpretq_u8_s8(q4_23), high_mask));

                let a01 = vld1q_s8(y.qs.as_ptr().add(q8_lo_offset));
                let a23 = vld1q_s8(y.qs.as_ptr().add(q8_lo_offset + 16));
                acc00 = smmla_s32(acc00, a01, q4lo_01);
                acc01 = smmla_s32(acc01, a01, q4lo_23);
                acc10 = smmla_s32(acc10, a23, q4lo_01);
                acc11 = smmla_s32(acc11, a23, q4lo_23);

                let a01 = vld1q_s8(y.qs.as_ptr().add(q8_hi_offset));
                let a23 = vld1q_s8(y.qs.as_ptr().add(q8_hi_offset + 16));
                acc00 = smmla_s32(acc00, a01, q4hi_01);
                acc01 = smmla_s32(acc01, a01, q4hi_23);
                acc10 = smmla_s32(acc10, a23, q4hi_01);
                acc11 = smmla_s32(acc11, a23, q4hi_23);
            }

            let row0 = vcombine_s32(vget_low_s32(acc00), vget_low_s32(acc01));
            let row1 = vcombine_s32(vget_high_s32(acc00), vget_high_s32(acc01));
            let row2 = vcombine_s32(vget_low_s32(acc10), vget_low_s32(acc11));
            let row3 = vcombine_s32(vget_high_s32(acc10), vget_high_s32(acc11));

            sum0 = vmlaq_f32(
                sum0,
                vmulq_n_f32(vcvtq_f32_s32(row0), 1. / 16.),
                vmulq_n_f32(bd, ad[0]),
            );
            sum1 = vmlaq_f32(
                sum1,
                vmulq_n_f32(vcvtq_f32_s32(row1), 1. / 16.),
                vmulq_n_f32(bd, ad[1]),
            );
            sum2 = vmlaq_f32(
                sum2,
                vmulq_n_f32(vcvtq_f32_s32(row2), 1. / 16.),
                vmulq_n_f32(bd, ad[2]),
            );
            sum3 = vmlaq_f32(
                sum3,
                vmulq_n_f32(vcvtq_f32_s32(row3), 1. / 16.),
                vmulq_n_f32(bd, ad[3]),
            );
        }

        vst1q_f32(dst.add(row * n + col), sum0);
        vst1q_f32(dst.add((row + 1) * n + col), sum1);
        vst1q_f32(dst.add((row + 2) * n + col), sum2);
        vst1q_f32(dst.add((row + 3) * n + col), sum3);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
pub(crate) fn matmul_q4_0_x4_i8mm(
    (m, k, n): (usize, usize, usize),
    lhs: &[f32],
    repacked: &[BlockQ4_0x4],
    dst: &mut [f32],
) -> crate::Result<()> {
    debug_assert!(k.is_multiple_of(QK8_0));
    debug_assert!(n.is_multiple_of(4));
    debug_assert!(m.is_multiple_of(4));
    let k_in_blocks = k / QK8_0;
    let n_groups = n / 4;
    let row_groups = m / 4;

    thread_local! {
        static LHS_Q4_0_X4_I8MM_SCRATCH: std::cell::RefCell<Vec<u64>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    let elem_size = std::mem::size_of::<BlockQ8_0x4>();
    let required_len = (row_groups * k_in_blocks * elem_size).div_ceil(8);
    LHS_Q4_0_X4_I8MM_SCRATCH.with(|cell| -> crate::Result<()> {
        let mut scratch = cell.borrow_mut();
        if scratch.len() < required_len {
            scratch.resize(required_len, 0);
        }
        let lhs_x4: &mut [BlockQ8_0x4] = unsafe {
            std::slice::from_raw_parts_mut(
                scratch.as_mut_ptr() as *mut BlockQ8_0x4,
                row_groups * k_in_blocks,
            )
        };
        for group in 0..row_groups {
            quantize_q8_0x4_interleaved::<8>(
                lhs,
                k,
                group * 4,
                &mut lhs_x4[group * k_in_blocks..(group + 1) * k_in_blocks],
            );
        }

        let tiles_total = row_groups * n_groups;
        let pool = crate::utils::barrier_pool();
        let lhs_ptr = lhs_x4.as_ptr() as usize;
        let repacked_ptr = repacked.as_ptr() as usize;
        let dst_ptr = dst.as_mut_ptr() as usize;

        pool.execute_chunked(tiles_total, |range| {
            let lhs_ptr = lhs_ptr as *const BlockQ8_0x4;
            let repacked_ptr = repacked_ptr as *const BlockQ4_0x4;
            let dst_ptr = dst_ptr as *mut f32;
            for tile in range {
                let row_group = tile / n_groups;
                let col_group = tile - row_group * n_groups;
                let row = row_group * 4;
                let col = col_group * 4;
                let lhs_tile = unsafe {
                    std::slice::from_raw_parts(lhs_ptr.add(row_group * k_in_blocks), k_in_blocks)
                };
                let rhs_tile = unsafe {
                    std::slice::from_raw_parts(
                        repacked_ptr.add(col_group * k_in_blocks),
                        k_in_blocks,
                    )
                };
                unsafe {
                    store_q4_0x4_4x4_i8mm(dst_ptr, n, row, col, lhs_tile, rhs_tile, k_in_blocks)
                };
            }
        });

        Ok(())
    })
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) unsafe fn load_f16x4(ptr: *const f16) -> float32x4_t {
    unsafe {
        let raw = vld1_u64(ptr as *const u64);
        let mut result: float32x4_t;
        core::arch::asm!(
            "fcvtl {out:v}.4s, {inp:v}.4h",
            inp = in(vreg) raw,
            out = out(vreg) result,
            options(nostack, nomem),
        );
        result
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn store_q8_0x4_4x4(
    dst: *mut f32,
    n: usize,
    row: usize,
    col: usize,
    lhs: &[BlockQ8_0x4],
    rhs: &[BlockQ8_0x4],
    k_in_blocks: usize,
) {
    unsafe {
        let mut sum0 = vdupq_n_f32(0.);
        let mut sum1 = vdupq_n_f32(0.);
        let mut sum2 = vdupq_n_f32(0.);
        let mut sum3 = vdupq_n_f32(0.);

        for i in 0..k_in_blocks {
            let x = &rhs[i];
            let y = &lhs[i];
            let bd = [
                x.d[0].to_f32(),
                x.d[1].to_f32(),
                x.d[2].to_f32(),
                x.d[3].to_f32(),
            ];
            let bd = vld1q_f32(bd.as_ptr());
            let ad = [
                y.d[0].to_f32(),
                y.d[1].to_f32(),
                y.d[2].to_f32(),
                y.d[3].to_f32(),
            ];

            let mut ret0 = vdupq_n_s32(0);
            let mut ret1 = vdupq_n_s32(0);
            let mut ret2 = vdupq_n_s32(0);
            let mut ret3 = vdupq_n_s32(0);

            macro_rules! dot_rows {
                ($xv:expr, $yv:expr) => {{
                    ret0 = sdot_laneq_s32::<0>(ret0, $xv, $yv);
                    ret1 = sdot_laneq_s32::<1>(ret1, $xv, $yv);
                    ret2 = sdot_laneq_s32::<2>(ret2, $xv, $yv);
                    ret3 = sdot_laneq_s32::<3>(ret3, $xv, $yv);
                }};
            }

            let y0 = vld1q_s8_x4(y.qs.as_ptr());
            let x0 = vld1q_s8_x4(x.qs.as_ptr());
            dot_rows!(x0.0, y0.0);
            dot_rows!(x0.1, y0.1);
            dot_rows!(x0.2, y0.2);
            dot_rows!(x0.3, y0.3);

            let y1 = vld1q_s8_x4(y.qs.as_ptr().add(64));
            let x1 = vld1q_s8_x4(x.qs.as_ptr().add(64));
            dot_rows!(x1.0, y1.0);
            dot_rows!(x1.1, y1.1);
            dot_rows!(x1.2, y1.2);
            dot_rows!(x1.3, y1.3);

            sum0 = vmlaq_f32(sum0, vcvtq_f32_s32(ret0), vmulq_n_f32(bd, ad[0]));
            sum1 = vmlaq_f32(sum1, vcvtq_f32_s32(ret1), vmulq_n_f32(bd, ad[1]));
            sum2 = vmlaq_f32(sum2, vcvtq_f32_s32(ret2), vmulq_n_f32(bd, ad[2]));
            sum3 = vmlaq_f32(sum3, vcvtq_f32_s32(ret3), vmulq_n_f32(bd, ad[3]));
        }

        vst1q_f32(dst.add(row * n + col), sum0);
        vst1q_f32(dst.add((row + 1) * n + col), sum1);
        vst1q_f32(dst.add((row + 2) * n + col), sum2);
        vst1q_f32(dst.add((row + 3) * n + col), sum3);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_4_q8_0x4_q8_0_4x4(n: usize, xs: &[BlockQ8_0x4], ys: &[BlockQ8_0]) -> [f32; 4] {
    unsafe {
        debug_assert!(n.is_multiple_of(QK8_0));
        let mut out = [0f32; 4];
        let mut acc = vdupq_n_f32(0.);

        for (x, y) in xs.iter().zip(ys.iter()) {
            let bd = load_f16x4(x.d.as_ptr());
            let ad = vdupq_n_f32(y.d.to_f32());
            let y0 = vld1q_s8(y.qs.as_ptr());
            let y1 = vld1q_s8(y.qs.as_ptr().add(16));
            let x0 = vld1q_s8_x4(x.qs.as_ptr());
            let x1 = vld1q_s8_x4(x.qs.as_ptr().add(64));
            let mut ret = vdupq_n_s32(0);

            ret = sdot_laneq_s32::<0>(ret, x0.0, y0);
            ret = sdot_laneq_s32::<1>(ret, x0.1, y0);
            ret = sdot_laneq_s32::<2>(ret, x0.2, y0);
            ret = sdot_laneq_s32::<3>(ret, x0.3, y0);
            ret = sdot_laneq_s32::<0>(ret, x1.0, y1);
            ret = sdot_laneq_s32::<1>(ret, x1.1, y1);
            ret = sdot_laneq_s32::<2>(ret, x1.2, y1);
            ret = sdot_laneq_s32::<3>(ret, x1.3, y1);

            acc = vmlaq_f32(acc, vcvtq_f32_s32(ret), vmulq_f32(ad, bd));
        }

        vst1q_f32(out.as_mut_ptr(), acc);
        out
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_4_q8_0x4_q8_0_4x8(n: usize, xs: &[BlockQ8_0x4], ys: &[BlockQ8_0]) -> [f32; 4] {
    unsafe {
        debug_assert!(n.is_multiple_of(QK8_0));
        let mut out = [0f32; 4];
        let mut acc = vdupq_n_f32(0.);

        for (x, y) in xs.iter().zip(ys.iter()) {
            let bd = load_f16x4(x.d.as_ptr());
            let ad = vdupq_n_f32(y.d.to_f32());
            let a0 = vreinterpretq_s8_s64(vld1q_dup_s64(y.qs.as_ptr() as *const i64));
            let a1 = vreinterpretq_s8_s64(vld1q_dup_s64(y.qs.as_ptr().add(8) as *const i64));
            let a2 = vreinterpretq_s8_s64(vld1q_dup_s64(y.qs.as_ptr().add(16) as *const i64));
            let a3 = vreinterpretq_s8_s64(vld1q_dup_s64(y.qs.as_ptr().add(24) as *const i64));
            let x0 = vld1q_s8_x4(x.qs.as_ptr());
            let x1 = vld1q_s8_x4(x.qs.as_ptr().add(64));
            let mut ret0 = vdupq_n_s32(0);
            let mut ret1 = vdupq_n_s32(0);

            ret0 = sdot_acc(ret0, x0.0, a0);
            ret1 = sdot_acc(ret1, x0.1, a0);
            ret0 = sdot_acc(ret0, x0.2, a1);
            ret1 = sdot_acc(ret1, x0.3, a1);
            ret0 = sdot_acc(ret0, x1.0, a2);
            ret1 = sdot_acc(ret1, x1.1, a2);
            ret0 = sdot_acc(ret0, x1.2, a3);
            ret1 = sdot_acc(ret1, x1.3, a3);

            let ret = vpaddq_s32(ret0, ret1);
            acc = vmlaq_f32(acc, vcvtq_f32_s32(ret), vmulq_f32(ad, bd));
        }

        vst1q_f32(out.as_mut_ptr(), acc);
        out
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) fn vec_dot_4_q8_0x4_q8_0(n: usize, xs: &[BlockQ8_0x4], ys: &[BlockQ8_0]) -> [f32; 4] {
    unsafe {
        if crate::cpu::features::get().i8mm {
            vec_dot_4_q8_0x4_q8_0_4x8(n, xs, ys)
        } else {
            vec_dot_4_q8_0x4_q8_0_4x4(n, xs, ys)
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn matmul_q8_0_x4_gemv(
    (_m, k, n): (usize, usize, usize),
    lhs: &[f32],
    repacked: &[BlockQ8_0x4],
    dst: &mut [f32],
) -> crate::Result<()> {
    debug_assert!(k.is_multiple_of(QK8_0));
    debug_assert!(n.is_multiple_of(4));
    let k_in_blocks = k / QK8_0;
    let n_groups = n / 4;

    thread_local! {
        static LHS_Q8_0_GEMV_SCRATCH: std::cell::RefCell<Vec<u64>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    let elem_size = std::mem::size_of::<BlockQ8_0>();
    let required_len = (k_in_blocks * elem_size).div_ceil(8);
    LHS_Q8_0_GEMV_SCRATCH.with(|cell| -> crate::Result<()> {
        let mut scratch = cell.borrow_mut();
        if scratch.len() < required_len {
            scratch.resize(required_len, 0);
        }
        let lhs_b: &mut [BlockQ8_0] = unsafe {
            std::slice::from_raw_parts_mut(scratch.as_mut_ptr() as *mut BlockQ8_0, k_in_blocks)
        };
        <BlockQ8_0 as super::GgmlType>::from_float(lhs, lhs_b);

        let pool = crate::utils::barrier_pool();
        let lhs_ptr = lhs_b.as_ptr() as usize;
        let repacked_ptr = repacked.as_ptr() as usize;
        let dst_ptr = dst.as_mut_ptr() as usize;
        let x4_block_bytes = std::mem::size_of::<BlockQ8_0x4>();

        pool.execute_chunked(n_groups, |range| {
            let lhs_row =
                unsafe { std::slice::from_raw_parts(lhs_ptr as *const BlockQ8_0, k_in_blocks) };
            let dst_ptr = dst_ptr as *mut f32;
            for g in range {
                let xs = unsafe {
                    std::slice::from_raw_parts(
                        (repacked_ptr + g * k_in_blocks * x4_block_bytes) as *const BlockQ8_0x4,
                        k_in_blocks,
                    )
                };
                let results = vec_dot_4_q8_0x4_q8_0(k, xs, lhs_row);
                unsafe {
                    std::ptr::copy_nonoverlapping(results.as_ptr(), dst_ptr.add(g * 4), 4);
                }
            }
        });

        Ok(())
    })
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub(crate) fn matmul_q8_0_x4(
    (m, k, n): (usize, usize, usize),
    lhs: &[f32],
    repacked: &[BlockQ8_0x4],
    dst: &mut [f32],
) -> crate::Result<()> {
    debug_assert!(k.is_multiple_of(QK8_0));
    debug_assert!(n.is_multiple_of(4));
    if m == 1 {
        return matmul_q8_0_x4_gemv((m, k, n), lhs, repacked, dst);
    }
    debug_assert!(m.is_multiple_of(4));
    let k_in_blocks = k / QK8_0;
    let n_groups = n / 4;
    let row_groups = m / 4;

    thread_local! {
        static LHS_X4_SCRATCH: std::cell::RefCell<Vec<u64>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    let elem_size = std::mem::size_of::<BlockQ8_0x4>();
    let required_len = (row_groups * k_in_blocks * elem_size).div_ceil(8);
    LHS_X4_SCRATCH.with(|cell| -> crate::Result<()> {
        let mut scratch = cell.borrow_mut();
        if scratch.len() < required_len {
            scratch.resize(required_len, 0);
        }
        let lhs_x4: &mut [BlockQ8_0x4] = unsafe {
            std::slice::from_raw_parts_mut(
                scratch.as_mut_ptr() as *mut BlockQ8_0x4,
                row_groups * k_in_blocks,
            )
        };
        for group in 0..row_groups {
            quantize_q8_0x4_interleaved::<4>(
                lhs,
                k,
                group * 4,
                &mut lhs_x4[group * k_in_blocks..(group + 1) * k_in_blocks],
            );
        }

        let tiles_total = row_groups * n_groups;
        let pool = crate::utils::barrier_pool();
        let lhs_ptr = lhs_x4.as_ptr() as usize;
        let repacked_ptr = repacked.as_ptr() as usize;
        let dst_ptr = dst.as_mut_ptr() as usize;

        pool.execute_chunked(tiles_total, |range| {
            let lhs_ptr = lhs_ptr as *const BlockQ8_0x4;
            let repacked_ptr = repacked_ptr as *const BlockQ8_0x4;
            let dst_ptr = dst_ptr as *mut f32;
            for tile in range {
                let row_group = tile / n_groups;
                let col_group = tile - row_group * n_groups;
                let row = row_group * 4;
                let col = col_group * 4;
                let lhs_tile = unsafe {
                    std::slice::from_raw_parts(lhs_ptr.add(row_group * k_in_blocks), k_in_blocks)
                };
                let rhs_tile = unsafe {
                    std::slice::from_raw_parts(
                        repacked_ptr.add(col_group * k_in_blocks),
                        k_in_blocks,
                    )
                };
                unsafe { store_q8_0x4_4x4(dst_ptr, n, row, col, lhs_tile, rhs_tile, k_in_blocks) };
            }
        });

        Ok(())
    })
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
unsafe fn store_q8_0x4_4x4_i8mm(
    dst: *mut f32,
    n: usize,
    row: usize,
    col: usize,
    lhs: &[BlockQ8_0x4],
    rhs: &[BlockQ8_0x4],
    k_in_blocks: usize,
) {
    unsafe {
        let mut sum0 = vdupq_n_f32(0.);
        let mut sum1 = vdupq_n_f32(0.);
        let mut sum2 = vdupq_n_f32(0.);
        let mut sum3 = vdupq_n_f32(0.);

        for i in 0..k_in_blocks {
            let x = &rhs[i];
            let y = &lhs[i];
            let bd = [
                x.d[0].to_f32(),
                x.d[1].to_f32(),
                x.d[2].to_f32(),
                x.d[3].to_f32(),
            ];
            let bd = vld1q_f32(bd.as_ptr());
            let ad = [
                y.d[0].to_f32(),
                y.d[1].to_f32(),
                y.d[2].to_f32(),
                y.d[3].to_f32(),
            ];

            let mut acc00 = vdupq_n_s32(0);
            let mut acc01 = vdupq_n_s32(0);
            let mut acc10 = vdupq_n_s32(0);
            let mut acc11 = vdupq_n_s32(0);

            for chunk in 0..4 {
                let offset = chunk * 32;
                let a01 = vld1q_s8(y.qs.as_ptr().add(offset));
                let a23 = vld1q_s8(y.qs.as_ptr().add(offset + 16));
                let b01 = vld1q_s8(x.qs.as_ptr().add(offset));
                let b23 = vld1q_s8(x.qs.as_ptr().add(offset + 16));

                acc00 = smmla_s32(acc00, a01, b01);
                acc01 = smmla_s32(acc01, a01, b23);
                acc10 = smmla_s32(acc10, a23, b01);
                acc11 = smmla_s32(acc11, a23, b23);
            }

            let row0 = vcombine_s32(vget_low_s32(acc00), vget_low_s32(acc01));
            let row1 = vcombine_s32(vget_high_s32(acc00), vget_high_s32(acc01));
            let row2 = vcombine_s32(vget_low_s32(acc10), vget_low_s32(acc11));
            let row3 = vcombine_s32(vget_high_s32(acc10), vget_high_s32(acc11));

            sum0 = vmlaq_f32(sum0, vcvtq_f32_s32(row0), vmulq_n_f32(bd, ad[0]));
            sum1 = vmlaq_f32(sum1, vcvtq_f32_s32(row1), vmulq_n_f32(bd, ad[1]));
            sum2 = vmlaq_f32(sum2, vcvtq_f32_s32(row2), vmulq_n_f32(bd, ad[2]));
            sum3 = vmlaq_f32(sum3, vcvtq_f32_s32(row3), vmulq_n_f32(bd, ad[3]));
        }

        vst1q_f32(dst.add(row * n + col), sum0);
        vst1q_f32(dst.add((row + 1) * n + col), sum1);
        vst1q_f32(dst.add((row + 2) * n + col), sum2);
        vst1q_f32(dst.add((row + 3) * n + col), sum3);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
pub(crate) fn matmul_q8_0_x4_i8mm(
    (m, k, n): (usize, usize, usize),
    lhs: &[f32],
    repacked: &[BlockQ8_0x4],
    dst: &mut [f32],
) -> crate::Result<()> {
    debug_assert!(k.is_multiple_of(QK8_0));
    debug_assert!(n.is_multiple_of(4));
    debug_assert!(m.is_multiple_of(4));
    let k_in_blocks = k / QK8_0;
    let n_groups = n / 4;
    let row_groups = m / 4;

    thread_local! {
        static LHS_X4_I8MM_SCRATCH: std::cell::RefCell<Vec<u64>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    let elem_size = std::mem::size_of::<BlockQ8_0x4>();
    let required_len = (row_groups * k_in_blocks * elem_size).div_ceil(8);
    LHS_X4_I8MM_SCRATCH.with(|cell| -> crate::Result<()> {
        let mut scratch = cell.borrow_mut();
        if scratch.len() < required_len {
            scratch.resize(required_len, 0);
        }
        let lhs_x4: &mut [BlockQ8_0x4] = unsafe {
            std::slice::from_raw_parts_mut(
                scratch.as_mut_ptr() as *mut BlockQ8_0x4,
                row_groups * k_in_blocks,
            )
        };
        for group in 0..row_groups {
            quantize_q8_0x4_interleaved::<8>(
                lhs,
                k,
                group * 4,
                &mut lhs_x4[group * k_in_blocks..(group + 1) * k_in_blocks],
            );
        }

        let tiles_total = row_groups * n_groups;
        let pool = crate::utils::barrier_pool();
        let lhs_ptr = lhs_x4.as_ptr() as usize;
        let repacked_ptr = repacked.as_ptr() as usize;
        let dst_ptr = dst.as_mut_ptr() as usize;
        pool.execute_chunked(tiles_total, |range| {
            let lhs_ptr = lhs_ptr as *const BlockQ8_0x4;
            let repacked_ptr = repacked_ptr as *const BlockQ8_0x4;
            let dst_ptr = dst_ptr as *mut f32;
            for tile in range {
                let row_group = tile / n_groups;
                let col_group = tile - row_group * n_groups;
                let row = row_group * 4;
                let col = col_group * 4;
                let lhs_tile = unsafe {
                    std::slice::from_raw_parts(lhs_ptr.add(row_group * k_in_blocks), k_in_blocks)
                };
                let rhs_tile = unsafe {
                    std::slice::from_raw_parts(
                        repacked_ptr.add(col_group * k_in_blocks),
                        k_in_blocks,
                    )
                };
                unsafe {
                    store_q8_0x4_4x4_i8mm(dst_ptr, n, row, col, lhs_tile, rhs_tile, k_in_blocks)
                }
            }
        });
        Ok(())
    })
}

#[inline(always)]
pub(crate) fn vec_dot_q8k_q8k(n: usize, xs: &[BlockQ8K], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_q8k_q8k: {n} is not divisible by {QK_K}"
    );
    let mut sumf = 0f32;
    for (xs, ys) in xs.iter().zip(ys.iter()) {
        unsafe {
            let mut sum_i = vdupq_n_s32(0);
            let scale = xs.d * ys.d;
            let xs = xs.qs.as_ptr();
            let ys = ys.qs.as_ptr();
            for i in (0..QK_K).step_by(16) {
                let xs = vld1q_s8(xs.add(i));
                let ys = vld1q_s8(ys.add(i));
                let xy = vdotq_s32(xs, ys);
                sum_i = vaddq_s32(sum_i, xy)
            }
            sumf += vaddvq_s32(sum_i) as f32 * scale
        }
    }
    sumf
}

#[inline(always)]
pub(crate) fn vec_dot_q6k_q8k(n: usize, xs: &[BlockQ6K], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_q6k_q8k: {n} is not divisible by {QK_K}"
    );
    let mut sum = 0f32;
    unsafe {
        let m4b = vdupq_n_u8(0xF);

        let mone = vdupq_n_u8(3);

        for (x, y) in xs.iter().zip(ys.iter()) {
            let d_all = x.d.to_f32();

            let mut q6 = x.ql.as_ptr();
            let mut qh = x.qh.as_ptr();
            let mut q8 = y.qs.as_ptr();

            let mut scale = x.scales.as_ptr();

            let q8sums = vld1q_s16_x2(y.bsums.as_ptr());
            let scales = vld1q_s8(scale);
            let q6scales = int16x8x2_t(
                vmovl_s8(vget_low_s8(scales)),
                vmovl_s8(vget_high_s8(scales)),
            );

            let prod = vaddq_s32(
                vaddq_s32(
                    vmull_s16(vget_low_s16(q8sums.0), vget_low_s16(q6scales.0)),
                    vmull_s16(vget_high_s16(q8sums.0), vget_high_s16(q6scales.0)),
                ),
                vaddq_s32(
                    vmull_s16(vget_low_s16(q8sums.1), vget_low_s16(q6scales.1)),
                    vmull_s16(vget_high_s16(q8sums.1), vget_high_s16(q6scales.1)),
                ),
            );
            let isum_mins = vaddvq_s32(prod);

            let mut isum = 0i32;

            for _j in 0..QK_K / 128 {
                let qhbits = vld1q_u8_x2(qh);
                qh = qh.add(32);
                let q6bits = vld1q_u8_x4(q6);
                q6 = q6.add(64);
                let q8bytes = vld1q_s8_x4(q8);
                q8 = q8.add(64);

                let q6h_0 = vshlq_n_u8(vandq_u8(mone, qhbits.0), 4);
                let q6h_1 = vshlq_n_u8(vandq_u8(mone, qhbits.1), 4);
                let shifted = vshrq_n_u8(qhbits.0, 2);
                let q6h_2 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
                let shifted = vshrq_n_u8(qhbits.1, 2);
                let q6h_3 = vshlq_n_u8(vandq_u8(mone, shifted), 4);

                let q6bytes_0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.0, m4b), q6h_0));
                let q6bytes_1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.1, m4b), q6h_1));
                let q6bytes_2 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.2, m4b), q6h_2));
                let q6bytes_3 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6bits.3, m4b), q6h_3));

                let p0 = vdotq_s32(q6bytes_0, q8bytes.0);
                let p1 = vdotq_s32(q6bytes_1, q8bytes.1);
                let (scale0, scale1) = (*scale as i32, *scale.add(1) as i32);
                isum += vaddvq_s32(p0) * scale0 + vaddvq_s32(p1) * scale1;
                scale = scale.add(2);

                let p2 = vdotq_s32(q6bytes_2, q8bytes.2);
                let p3 = vdotq_s32(q6bytes_3, q8bytes.3);
                let (scale0, scale1) = (*scale as i32, *scale.add(1) as i32);
                isum += vaddvq_s32(p2) * scale0 + vaddvq_s32(p3) * scale1;
                scale = scale.add(2);

                let q8bytes = vld1q_s8_x4(q8);
                q8 = q8.add(64);

                let shifted = vshrq_n_u8(qhbits.0, 4);
                let q6h_0 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
                let shifted = vshrq_n_u8(qhbits.1, 4);
                let q6h_1 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
                let shifted = vshrq_n_u8(qhbits.0, 6);
                let q6h_2 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
                let shifted = vshrq_n_u8(qhbits.1, 6);
                let q6h_3 = vshlq_n_u8(vandq_u8(mone, shifted), 4);

                let q6bytes_0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.0, 4), q6h_0));
                let q6bytes_1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.1, 4), q6h_1));
                let q6bytes_2 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.2, 4), q6h_2));
                let q6bytes_3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6bits.3, 4), q6h_3));

                let p0 = vdotq_s32(q6bytes_0, q8bytes.0);
                let p1 = vdotq_s32(q6bytes_1, q8bytes.1);
                let (scale0, scale1) = (*scale as i32, *scale.add(1) as i32);
                isum += vaddvq_s32(p0) * scale0 + vaddvq_s32(p1) * scale1;
                scale = scale.add(2);

                let p2 = vdotq_s32(q6bytes_2, q8bytes.2);
                let p3 = vdotq_s32(q6bytes_3, q8bytes.3);
                let (scale0, scale1) = (*scale as i32, *scale.add(1) as i32);
                isum += vaddvq_s32(p2) * scale0 + vaddvq_s32(p3) * scale1;
                scale = scale.add(2);
            }
            sum += d_all * y.d * ((isum - 32 * isum_mins) as f32);
        }
    }
    sum
}

#[inline(always)]
pub(crate) fn vec_dot_q5k_q8k(n: usize, xs: &[BlockQ5K], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_q5k_q8k: {n} is not divisible by {QK_K}"
    );
    let mut sumf = 0f32;
    let mut utmp = [0u32; 4];
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    unsafe {
        let m4b = vdupq_n_u8(0xF);
        let mone = vdupq_n_u8(1);
        let mtwo = vdupq_n_u8(2);

        for (x, y) in xs.iter().zip(ys.iter()) {
            let d = y.d * x.d.to_f32();
            let dmin = y.d * x.dmin.to_f32();

            let q8sums = vpaddq_s16(
                vld1q_s16(y.bsums.as_ptr()),
                vld1q_s16(y.bsums.as_ptr().add(8)),
            );

            LittleEndian::read_u32_into(&x.scales, &mut utmp[0..3]);

            utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
            let uaux = utmp[1] & KMASK1;
            utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
            utmp[2] = uaux;
            utmp[0] &= KMASK1;

            let mins8 = vld1_u8((utmp.as_ptr() as *const u8).add(8));
            let mins = vreinterpretq_s16_u16(vmovl_u8(mins8));
            let prod = vaddq_s32(
                vmull_s16(vget_low_s16(q8sums), vget_low_s16(mins)),
                vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)),
            );
            let sumi_mins = vaddvq_s32(prod);

            let mut scales = utmp.as_ptr() as *const u8;

            let mut q5 = x.qs.as_ptr();
            let mut q8 = y.qs.as_ptr();

            let mut qhbits = vld1q_u8_x2(x.qh.as_ptr());

            let mut sumi = 0i32;

            for _j in 0..QK_K / 64 {
                let q5bits = vld1q_u8_x2(q5);
                q5 = q5.add(32);
                let q8bytes = vld1q_s8_x4(q8);
                q8 = q8.add(64);

                let q5h_0 = vshlq_n_u8(vandq_u8(mone, qhbits.0), 4);
                let q5h_1 = vshlq_n_u8(vandq_u8(mone, qhbits.1), 4);
                let q5h_2 = vshlq_n_u8(vandq_u8(mtwo, qhbits.0), 3);
                let q5h_3 = vshlq_n_u8(vandq_u8(mtwo, qhbits.1), 3);
                qhbits.0 = vshrq_n_u8(qhbits.0, 2);
                qhbits.1 = vshrq_n_u8(qhbits.1, 2);

                let q5bytes_0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q5bits.0, m4b), q5h_0));
                let q5bytes_1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q5bits.1, m4b), q5h_1));
                let q5bytes_2 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q5bits.0, 4), q5h_2));
                let q5bytes_3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q5bits.1, 4), q5h_3));

                let p0 = vdotq_s32(q5bytes_0, q8bytes.0);
                let p1 = vdotq_s32(q5bytes_1, q8bytes.1);
                sumi += vaddvq_s32(vaddq_s32(p0, p1)) * *scales as i32;
                scales = scales.add(1);

                let p2 = vdotq_s32(q5bytes_2, q8bytes.2);
                let p3 = vdotq_s32(q5bytes_3, q8bytes.3);
                sumi += vaddvq_s32(vaddq_s32(p2, p3)) * *scales as i32;
                scales = scales.add(1);
            }
            sumf += d * sumi as f32 - dmin * sumi_mins as f32;
        }
    }
    sumf
}

#[inline(always)]
pub(crate) fn vec_dot_q4k_q8k(n: usize, xs: &[BlockQ4K], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_q4k_q8k: {n} is not divisible by {QK_K}"
    );
    let mut sumf = 0f32;
    let mut utmp = [0u32; 4];
    let mut scales = [0u8; 16];
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    unsafe {
        let m4b = vdupq_n_u8(0xF);

        for (x, y) in xs.iter().zip(ys.iter()) {
            let d = y.d * x.d.to_f32();
            let dmin = y.d * x.dmin.to_f32();

            let q8sums = vpaddq_s16(
                vld1q_s16(y.bsums.as_ptr()),
                vld1q_s16(y.bsums.as_ptr().add(8)),
            );

            LittleEndian::read_u32_into(&x.scales, &mut utmp[0..3]);

            let mins8 = vld1_u32(
                [
                    utmp[1] & KMASK1,
                    ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4),
                ]
                .as_ptr(),
            );
            utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
            utmp[0] &= KMASK1;

            let mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins8)));
            let prod = vaddq_s32(
                vmull_s16(vget_low_s16(q8sums), vget_low_s16(mins)),
                vmull_s16(vget_high_s16(q8sums), vget_high_s16(mins)),
            );
            sumf -= dmin * vaddvq_s32(prod) as f32;

            LittleEndian::write_u32_into(&utmp, &mut scales);

            let mut q4 = x.qs.as_ptr();
            let mut q8 = y.qs.as_ptr();

            let mut sumi1 = 0i32;
            let mut sumi2 = 0i32;

            for j in 0..QK_K / 64 {
                let q4bits = vld1q_u8_x2(q4);
                q4 = q4.add(32);
                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                let q4bytes = int8x16x2_t(
                    vreinterpretq_s8_u8(vandq_u8(q4bits.0, m4b)),
                    vreinterpretq_s8_u8(vandq_u8(q4bits.1, m4b)),
                );
                let p0 = vdotq_s32(q4bytes.0, q8bytes.0);
                let p1 = vdotq_s32(q4bytes.1, q8bytes.1);
                sumi1 += vaddvq_s32(vaddq_s32(p0, p1)) * scales[2 * j] as i32;

                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                let q4bytes = int8x16x2_t(
                    vreinterpretq_s8_u8(vshrq_n_u8(q4bits.0, 4)),
                    vreinterpretq_s8_u8(vshrq_n_u8(q4bits.1, 4)),
                );
                let p2 = vdotq_s32(q4bytes.0, q8bytes.0);
                let p3 = vdotq_s32(q4bytes.1, q8bytes.1);
                sumi2 += vaddvq_s32(vaddq_s32(p2, p3)) * scales[2 * j + 1] as i32;
            }
            sumf += d * (sumi1 + sumi2) as f32;
        }
    }
    sumf
}

#[inline(always)]
pub(crate) fn vec_dot_q3k_q8k(n: usize, xs: &[BlockQ3K], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_q3k_q8k: {n} is not divisible by {QK_K}"
    );
    let mut sumf = 0f32;
    let mut utmp = [0u32; 4];
    let mut aux = [0u32; 3];
    const KMASK1: u32 = 0x03030303;
    const KMASK2: u32 = 0x0f0f0f0f;

    unsafe {
        let m3b = vdupq_n_u8(0x3);
        let m0 = vdupq_n_u8(1);
        let m1 = vshlq_n_u8(m0, 1);
        let m2 = vshlq_n_u8(m0, 2);
        let m3 = vshlq_n_u8(m0, 3);
        for (x, y) in xs.iter().zip(ys.iter()) {
            let d = y.d * x.d.to_f32();
            let mut q3 = x.qs.as_ptr();
            let qh = x.hmask.as_ptr();
            let mut q8 = y.qs.as_ptr();

            let mut qhbits = vld1q_u8_x2(qh);

            let mut isum = 0i32;

            // Set up scales
            LittleEndian::read_u32_into(&x.scales, &mut aux);

            utmp[3] = ((aux[1] >> 4) & KMASK2) | (((aux[2] >> 6) & KMASK1) << 4);
            utmp[2] = ((aux[0] >> 4) & KMASK2) | (((aux[2] >> 4) & KMASK1) << 4);
            utmp[1] = (aux[1] & KMASK2) | (((aux[2] >> 2) & KMASK1) << 4);
            utmp[0] = (aux[0] & KMASK2) | ((aux[2] & KMASK1) << 4);

            let mut scale = utmp.as_mut_ptr() as *mut i8;
            for j in 0..16 {
                *scale.add(j) -= 32i8
            }

            for j in 0..QK_K / 128 {
                let q3bits = vld1q_u8_x2(q3);
                q3 = q3.add(32);
                let q8bytes_1 = vld1q_s8_x4(q8);
                q8 = q8.add(64);
                let q8bytes_2 = vld1q_s8_x4(q8);
                q8 = q8.add(64);

                let q3h_0 = vshlq_n_u8(vbicq_u8(m0, qhbits.0), 2);
                let q3h_1 = vshlq_n_u8(vbicq_u8(m0, qhbits.1), 2);
                let q3h_2 = vshlq_n_u8(vbicq_u8(m1, qhbits.0), 1);
                let q3h_3 = vshlq_n_u8(vbicq_u8(m1, qhbits.1), 1);

                let q3bytes_0 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(q3bits.0, m3b)),
                    vreinterpretq_s8_u8(q3h_0),
                );
                let q3bytes_1 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(q3bits.1, m3b)),
                    vreinterpretq_s8_u8(q3h_1),
                );
                let q3bytes_2 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.0, 2), m3b)),
                    vreinterpretq_s8_u8(q3h_2),
                );
                let q3bytes_3 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.1, 2), m3b)),
                    vreinterpretq_s8_u8(q3h_3),
                );

                let p0 = vdotq_s32(q3bytes_0, q8bytes_1.0);
                let p1 = vdotq_s32(q3bytes_1, q8bytes_1.1);
                let p2 = vdotq_s32(q3bytes_2, q8bytes_1.2);
                let p3 = vdotq_s32(q3bytes_3, q8bytes_1.3);
                isum += vaddvq_s32(p0) * *scale as i32
                    + vaddvq_s32(p1) * *scale.add(1) as i32
                    + vaddvq_s32(p2) * *scale.add(2) as i32
                    + vaddvq_s32(p3) * *scale.add(3) as i32;
                scale = scale.add(4);

                let q3h_0 = vbicq_u8(m2, qhbits.0);
                let q3h_1 = vbicq_u8(m2, qhbits.1);
                let q3h_2 = vshrq_n_u8(vbicq_u8(m3, qhbits.0), 1);
                let q3h_3 = vshrq_n_u8(vbicq_u8(m3, qhbits.1), 1);

                let q3bytes_0 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.0, 4), m3b)),
                    vreinterpretq_s8_u8(q3h_0),
                );
                let q3bytes_1 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.1, 4), m3b)),
                    vreinterpretq_s8_u8(q3h_1),
                );
                let q3bytes_2 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.0, 6), m3b)),
                    vreinterpretq_s8_u8(q3h_2),
                );
                let q3bytes_3 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q3bits.1, 6), m3b)),
                    vreinterpretq_s8_u8(q3h_3),
                );

                let p0 = vdotq_s32(q3bytes_0, q8bytes_2.0);
                let p1 = vdotq_s32(q3bytes_1, q8bytes_2.1);
                let p2 = vdotq_s32(q3bytes_2, q8bytes_2.2);
                let p3 = vdotq_s32(q3bytes_3, q8bytes_2.3);
                isum += vaddvq_s32(p0) * *scale as i32
                    + vaddvq_s32(p1) * *scale.add(1) as i32
                    + vaddvq_s32(p2) * *scale.add(2) as i32
                    + vaddvq_s32(p3) * *scale.add(3) as i32;
                scale = scale.add(4);

                if j == 0 {
                    qhbits.0 = vshrq_n_u8(qhbits.0, 4);
                    qhbits.1 = vshrq_n_u8(qhbits.1, 4);
                }
            }
            sumf += d * isum as f32;
        }
    }
    sumf
}

#[inline(always)]
pub(crate) fn vec_dot_q2k_q8k(n: usize, xs: &[BlockQ2K], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_q2k_q8k: {n} is not divisible by {QK_K}"
    );
    let mut sumf = 0f32;
    let mut aux = [0u8; 16];

    unsafe {
        let m3 = vdupq_n_u8(0x3);
        let m4 = vdupq_n_u8(0xF);

        for (x, y) in xs.iter().zip(ys.iter()) {
            let d = y.d * x.d.to_f32();
            let dmin = -y.d * x.dmin.to_f32();

            let mut q2 = x.qs.as_ptr();
            let mut q8 = y.qs.as_ptr();
            let sc = x.scales.as_ptr();

            let mins_and_scales = vld1q_u8(sc);
            let scales = vandq_u8(mins_and_scales, m4);
            vst1q_u8(aux.as_mut_ptr(), scales);

            let mins = vshrq_n_u8(mins_and_scales, 4);
            let q8sums = vld1q_s16_x2(y.bsums.as_ptr());
            let mins16 = int16x8x2_t(
                vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(mins))),
                vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(mins))),
            );
            let s0 = vaddq_s32(
                vmull_s16(vget_low_s16(mins16.0), vget_low_s16(q8sums.0)),
                vmull_s16(vget_high_s16(mins16.0), vget_high_s16(q8sums.0)),
            );
            let s1 = vaddq_s32(
                vmull_s16(vget_low_s16(mins16.1), vget_low_s16(q8sums.1)),
                vmull_s16(vget_high_s16(mins16.1), vget_high_s16(q8sums.1)),
            );
            sumf += dmin * vaddvq_s32(vaddq_s32(s0, s1)) as f32;

            let mut isum = 0i32;
            let mut is = 0usize;

            // TODO: dotprod
            for _j in 0..QK_K / 128 {
                let q2bits = vld1q_u8_x2(q2);
                q2 = q2.add(32);

                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                let mut q2bytes = int8x16x2_t(
                    vreinterpretq_s8_u8(vandq_u8(q2bits.0, m3)),
                    vreinterpretq_s8_u8(vandq_u8(q2bits.1, m3)),
                );
                isum += multiply_accum_with_scale(&aux, is, 0, q2bytes, q8bytes);

                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                q2bytes.0 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.0, 2), m3));
                q2bytes.1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.1, 2), m3));
                isum += multiply_accum_with_scale(&aux, is, 2, q2bytes, q8bytes);

                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                q2bytes.0 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.0, 4), m3));
                q2bytes.1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.1, 4), m3));
                isum += multiply_accum_with_scale(&aux, is, 4, q2bytes, q8bytes);

                let q8bytes = vld1q_s8_x2(q8);
                q8 = q8.add(32);
                q2bytes.0 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.0, 6), m3));
                q2bytes.1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q2bits.1, 6), m3));
                isum += multiply_accum_with_scale(&aux, is, 6, q2bytes, q8bytes);

                is += 8;
            }
            sumf += d * isum as f32;
        }
    }
    sumf
}

/// Quantize a row of f32 activations into Q8K format
#[inline(always)]
pub(crate) fn quantize_row_q8k(xs: &[f32], ys: &mut [BlockQ8K]) {
    debug_assert!(
        xs.len().is_multiple_of(QK_K),
        "quantize_row_q8k: {} is not a multiple of {QK_K}",
        xs.len()
    );
    unsafe {
        let (x_chunks, _) = xs.as_chunks::<QK_K>();
        for (chunk, y) in x_chunks.iter().zip(ys.iter_mut()) {
            // Find the element with the maximum absolute value, preserving its sign.
            let (mut vabs_max0, mut vsmax0) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut vabs_max1, mut vsmax1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut vabs_max2, mut vsmax2) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut vabs_max3, mut vsmax3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let mut p = chunk.as_ptr();
            for _ in 0..QK_K / 16 {
                let (v0, v1) = (vld1q_f32(p), vld1q_f32(p.add(4)));
                let (v2, v3) = (vld1q_f32(p.add(8)), vld1q_f32(p.add(12)));
                p = p.add(16);
                (vabs_max0, vsmax0) = merge_signed_max(vabs_max0, vsmax0, vabsq_f32(v0), v0);
                (vabs_max1, vsmax1) = merge_signed_max(vabs_max1, vsmax1, vabsq_f32(v1), v1);
                (vabs_max2, vsmax2) = merge_signed_max(vabs_max2, vsmax2, vabsq_f32(v2), v2);
                (vabs_max3, vsmax3) = merge_signed_max(vabs_max3, vsmax3, vabsq_f32(v3), v3);
            }
            // Tree-reduce 4 accumulators to 1.
            let (abs01, smax01) = merge_signed_max(vabs_max0, vsmax0, vabs_max1, vsmax1);
            let (abs23, smax23) = merge_signed_max(vabs_max2, vsmax2, vabs_max3, vsmax3);
            let (abs_v, smax_v) = merge_signed_max(abs01, smax01, abs23, smax23);
            // Cross lane reduce to scalar
            let mask_lohi = vcgt_f32(vget_high_f32(abs_v), vget_low_f32(abs_v));
            let abs_pair = vmax_f32(vget_low_f32(abs_v), vget_high_f32(abs_v));
            let smax_pair = vbsl_f32(mask_lohi, vget_high_f32(smax_v), vget_low_f32(smax_v));
            let max_signed = if vget_lane_f32(abs_pair, 1) > vget_lane_f32(abs_pair, 0) {
                vget_lane_f32(smax_pair, 1)
            } else {
                vget_lane_f32(smax_pair, 0)
            };

            if max_signed == 0.0f32 {
                y.d = 0.0f32;
                y.qs.fill(0);
                y.bsums.fill(0);
                continue;
            }

            let iscale = -127.0f32 / max_signed;
            let vscale = vdupq_n_f32(iscale);

            // Quantize f32 -> i8. Multiply, round-to-nearest, saturating narrow.
            let mut out = y.qs.as_mut_ptr();
            let mut p = chunk.as_ptr();
            for j in 0..QK_K / 16 {
                let f0 = vmulq_f32(vld1q_f32(p), vscale);
                let f1 = vmulq_f32(vld1q_f32(p.add(4)), vscale);
                let f2 = vmulq_f32(vld1q_f32(p.add(8)), vscale);
                let f3 = vmulq_f32(vld1q_f32(p.add(12)), vscale);
                p = p.add(16);
                let s01 = vcombine_s16(
                    vqmovn_s32(vcvtaq_s32_f32(f0)),
                    vqmovn_s32(vcvtaq_s32_f32(f1)),
                );
                let s23 = vcombine_s16(
                    vqmovn_s32(vcvtaq_s32_f32(f2)),
                    vqmovn_s32(vcvtaq_s32_f32(f3)),
                );
                let q = vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23));
                vst1q_s8(out, q);
                out = out.add(16);
                y.bsums[j] = vaddvq_s32(vpaddlq_s16(vpaddlq_s8(q))) as i16;
            }

            y.d = 1.0f32 / iscale;
        }
    }
}

#[inline(always)]
unsafe fn multiply_accum_with_scale(
    aux: &[u8; 16],
    is: usize,
    index: usize,
    q2bytes: int8x16x2_t,
    q8bytes: int8x16x2_t,
) -> i32 {
    unsafe {
        let p1 = vdotq_s32(q2bytes.0, q8bytes.0);
        let p2 = vdotq_s32(q2bytes.1, q8bytes.1);
        vaddvq_s32(p1) * aux[is + index] as i32 + vaddvq_s32(p2) * aux[is + 1 + index] as i32
    }
}
