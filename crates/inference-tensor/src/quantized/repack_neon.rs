//! NEON kernels of the K-quant matmuls, over activations with a scale per 32 values. q4k, q5k and q6k weights pack 8
//! output rows together, 8 values at a time; q2k, q3k, and output counts 8 does not divide, read the weight's blocks.
//! The kernels spell arrays out: `array::map` and `from_fn` do not inline without LTO.

use super::act32::{self, ActQ8_0, Q8_0_PER_SUPERBLOCK};
use super::k_quants::{BlockQ2K, BlockQ3K, BlockQ4K, BlockQ5K, BlockQ6K, QK_K, QK8_0};
use super::neon::{load_f16x4, sdot_acc, smmla_s32};
use super::repack::{BlockQ4Kx8, BlockQ5Kx8, BlockQ6Kx8};
use super::{GgmlDType, QuantizedType};
use core::arch::aarch64::*;

const TILE_N: usize = 8;
// activation rows an i8mm tile takes
const TILE_M: usize = 4;
// values of one output row that lie together in a tile
const RUN: usize = 8;
const RUNS_PER_32: usize = QK8_0 / RUN;
// 32-value subblocks whose quants share bytes in pairs
const PAIRS: usize = Q8_0_PER_SUPERBLOCK / 2;

/// One superblock of 8 output rows. A pair of 32-value subblocks lies in the low and the high bits of the same bytes.
pub(crate) trait TileX8: Sync {
    /// The subblocks each pair holds.
    const SUBBLOCKS: [[usize; 2]; PAIRS];
    /// Scales per 32 values: 1 or 2.
    const SCALES: usize;
    const HAS_MINS: bool;
    type Factors;

    /// Output rows `2 * cols` and the next, `RUN` values each, of both subblocks.
    unsafe fn quants(&self, pair: usize, run: usize, cols: usize) -> [int8x16_t; 2];
    /// The integer scales and mins of the superblock, which `scales` and `mins` pick from.
    unsafe fn factors(&self) -> Self::Factors;
    /// Each output row's scales for one subblock.
    unsafe fn scales(f: &Self::Factors, sub: usize) -> [[int32x4_t; 2]; 2];
    /// Each output row's min for one subblock.
    unsafe fn mins(f: &Self::Factors, sub: usize) -> [int32x4_t; 2];
    /// Each output row's mins times `sums`, added up over the subblocks.
    unsafe fn min_products(f: &Self::Factors, sums: &[i32; Q8_0_PER_SUPERBLOCK]) -> [int32x4_t; 2];
    /// Output rows `4 * half` to the fourth after: the superblock's scale and min.
    unsafe fn d_dmin(&self, half: usize) -> (float32x4_t, float32x4_t);
}

/// A q4k or q5k tile's 6-bit scales and mins: by output rows 0 to 3 and 4 to 7, four subblocks to a vector.
pub(crate) struct K4Factors {
    scales: [[uint8x16_t; 2]; 2],
    mins: [[uint8x16_t; 2]; 2],
}

impl K4Factors {
    // 12 bytes a subblock, as ggml packs one row's: rows 0 to 3's scales, their mins, and the low nibbles of rows 4 to
    // 7's scales and mins, whose top bits are the first eight bytes'
    #[inline(always)]
    unsafe fn unpack(bytes: &[u8; 96]) -> Self {
        unsafe {
            let (first, second) = (
                Self::unpack_4(bytes.as_ptr()),
                Self::unpack_4(bytes.as_ptr().add(48)),
            );
            Self {
                scales: [[first[0], second[0]], [first[1], second[1]]],
                mins: [[first[2], second[2]], [first[3], second[3]]],
            }
        }
    }

    #[inline(always)]
    unsafe fn unpack_4(p: *const u8) -> [uint8x16_t; 4] {
        unsafe {
            let words = vld3q_u32(p as *const u32);
            let (scales, mins, nibbles) = (
                vreinterpretq_u8_u32(words.0),
                vreinterpretq_u8_u32(words.1),
                vreinterpretq_u8_u32(words.2),
            );
            let low6 = vdupq_n_u8(0x3f);
            let (low, high) = (vandq_u8(nibbles, vdupq_n_u8(0x0f)), vshrq_n_u8(nibbles, 4));
            [
                vandq_u8(scales, low6),
                vsliq_n_u8(low, vshrq_n_u8(scales, 6), 4),
                vandq_u8(mins, low6),
                vsliq_n_u8(high, vshrq_n_u8(mins, 6), 4),
            ]
        }
    }

    // Four rows' factors times `by`, added up over the subblocks
    #[inline(always)]
    unsafe fn weigh(v: &[uint8x16_t; 2], by: [int32x4_t; 2]) -> int32x4_t {
        unsafe {
            let acc = vmulq_laneq_s32::<0>(lane_4(v[0], 0), by[0]);
            let acc = vmlaq_laneq_s32::<1>(acc, lane_4(v[0], 1), by[0]);
            let acc = vmlaq_laneq_s32::<2>(acc, lane_4(v[0], 2), by[0]);
            let acc = vmlaq_laneq_s32::<3>(acc, lane_4(v[0], 3), by[0]);
            let acc = vmlaq_laneq_s32::<0>(acc, lane_4(v[1], 0), by[1]);
            let acc = vmlaq_laneq_s32::<1>(acc, lane_4(v[1], 1), by[1]);
            let acc = vmlaq_laneq_s32::<2>(acc, lane_4(v[1], 2), by[1]);
            vmlaq_laneq_s32::<3>(acc, lane_4(v[1], 3), by[1])
        }
    }

    #[inline(always)]
    unsafe fn of(v: &[[uint8x16_t; 2]; 2], sub: usize) -> [int32x4_t; 2] {
        unsafe {
            [
                lane_4(v[0][sub / 4], sub % 4),
                lane_4(v[1][sub / 4], sub % 4),
            ]
        }
    }
}

// Bytes `4 * lane` to the fourth after
#[inline(always)]
unsafe fn lane_4(v: uint8x16_t, lane: usize) -> int32x4_t {
    unsafe {
        let half = if lane < 2 {
            vmovl_u8(vget_low_u8(v))
        } else {
            vmovl_high_u8(v)
        };
        vreinterpretq_s32_u32(if lane.is_multiple_of(2) {
            vmovl_u16(vget_low_u16(half))
        } else {
            vmovl_high_u16(half)
        })
    }
}

// What q4k and q5k tiles have in common
macro_rules! k4_factors {
    () => {
        type Factors = K4Factors;

        #[inline(always)]
        unsafe fn factors(&self) -> K4Factors {
            unsafe { K4Factors::unpack(&self.scales) }
        }

        #[inline(always)]
        unsafe fn scales(f: &K4Factors, sub: usize) -> [[int32x4_t; 2]; 2] {
            unsafe { [K4Factors::of(&f.scales, sub); 2] }
        }

        #[inline(always)]
        unsafe fn mins(f: &K4Factors, sub: usize) -> [int32x4_t; 2] {
            unsafe { K4Factors::of(&f.mins, sub) }
        }

        #[inline(always)]
        unsafe fn min_products(f: &K4Factors, sums: &[i32; Q8_0_PER_SUPERBLOCK]) -> [int32x4_t; 2] {
            unsafe {
                let sums = [vld1q_s32(sums.as_ptr()), vld1q_s32(sums.as_ptr().add(4))];
                [
                    K4Factors::weigh(&f.mins[0], sums),
                    K4Factors::weigh(&f.mins[1], sums),
                ]
            }
        }

        #[inline(always)]
        unsafe fn d_dmin(&self, half: usize) -> (float32x4_t, float32x4_t) {
            unsafe {
                (
                    load_f16x4(self.d.as_ptr().add(4 * half)),
                    load_f16x4(self.dmin.as_ptr().add(4 * half)),
                )
            }
        }
    };
}

impl TileX8 for BlockQ4Kx8 {
    const SUBBLOCKS: [[usize; 2]; PAIRS] = [[0, 1], [2, 3], [4, 5], [6, 7]];
    const SCALES: usize = 1;
    const HAS_MINS: bool = true;

    #[inline(always)]
    unsafe fn quants(&self, pair: usize, run: usize, cols: usize) -> [int8x16_t; 2] {
        unsafe {
            let bytes = vld1q_u8(self.qs.as_ptr().add(tile_offset(pair, run, cols)));
            [
                vreinterpretq_s8_u8(vandq_u8(bytes, vdupq_n_u8(0x0f))),
                vreinterpretq_s8_u8(vshrq_n_u8(bytes, 4)),
            ]
        }
    }

    k4_factors!();
}

impl TileX8 for BlockQ5Kx8 {
    const SUBBLOCKS: [[usize; 2]; PAIRS] = BlockQ4Kx8::SUBBLOCKS;
    const SCALES: usize = 1;
    const HAS_MINS: bool = true;

    #[inline(always)]
    unsafe fn quants(&self, pair: usize, run: usize, cols: usize) -> [int8x16_t; 2] {
        unsafe {
            let fifth = vdupq_n_u8(0x10);
            let bytes = vld1q_u8(self.qs.as_ptr().add(tile_offset(pair, run, cols)));
            let high = vld1q_u8(self.qh.as_ptr().add(tile_offset(0, run, cols)));
            // subblock `s`'s fifth bits are bit `s` of `qh`
            let first = vshlq_u8(high, vdupq_n_s8(4 - 2 * pair as i8));
            let second = vshlq_u8(high, vdupq_n_s8(3 - 2 * pair as i8));
            [
                vreinterpretq_s8_u8(vbslq_u8(fifth, first, vandq_u8(bytes, vdupq_n_u8(0x0f)))),
                vreinterpretq_s8_u8(vbslq_u8(fifth, second, vshrq_n_u8(bytes, 4))),
            ]
        }
    }

    k4_factors!();
}

impl TileX8 for BlockQ6Kx8 {
    const SUBBLOCKS: [[usize; 2]; PAIRS] = [[0, 2], [1, 3], [4, 6], [5, 7]];
    const SCALES: usize = 2;
    const HAS_MINS: bool = false;

    // each value signed and times 4: its six bits at the top of the byte, whose top one the packing flipped
    #[inline(always)]
    unsafe fn quants(&self, pair: usize, run: usize, cols: usize) -> [int8x16_t; 2] {
        unsafe {
            let bytes = vld1q_u8(self.ql.as_ptr().add(tile_offset(pair, run, cols)));
            let high = vld1q_u8(self.qh.as_ptr().add(tile_offset(pair / 2, run, cols)));
            let (first, second) = if pair.is_multiple_of(2) {
                (high, vshrq_n_u8(high, 4))
            } else {
                (vshrq_n_u8(high, 2), vshrq_n_u8(high, 6))
            };
            let low = vandq_u8(vshrq_n_u8(bytes, 2), vdupq_n_u8(0x3c));
            [
                vreinterpretq_s8_u8(vsliq_n_u8(vshlq_n_u8(bytes, 2), first, 6)),
                vreinterpretq_s8_u8(vsliq_n_u8(low, second, 6)),
            ]
        }
    }

    type Factors = [int8x16_t; Q8_0_PER_SUPERBLOCK];

    #[inline(always)]
    unsafe fn factors(&self) -> Self::Factors {
        unsafe {
            let p = self.scales.as_ptr();
            [
                vld1q_s8(p),
                vld1q_s8(p.add(16)),
                vld1q_s8(p.add(32)),
                vld1q_s8(p.add(48)),
                vld1q_s8(p.add(64)),
                vld1q_s8(p.add(80)),
                vld1q_s8(p.add(96)),
                vld1q_s8(p.add(112)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn scales(f: &Self::Factors, sub: usize) -> [[int32x4_t; 2]; 2] {
        unsafe {
            [
                widen(vmovl_s8(vget_low_s8(f[sub]))),
                widen(vmovl_high_s8(f[sub])),
            ]
        }
    }

    #[inline(always)]
    unsafe fn mins(_f: &Self::Factors, _sub: usize) -> [int32x4_t; 2] {
        unsafe { [vdupq_n_s32(0); 2] }
    }

    #[inline(always)]
    unsafe fn min_products(
        _f: &Self::Factors,
        _sums: &[i32; Q8_0_PER_SUPERBLOCK],
    ) -> [int32x4_t; 2] {
        unsafe { [vdupq_n_s32(0); 2] }
    }

    #[inline(always)]
    unsafe fn d_dmin(&self, half: usize) -> (float32x4_t, float32x4_t) {
        unsafe {
            let d = load_f16x4(self.d.as_ptr().add(4 * half));
            (vmulq_n_f32(d, 0.25), vdupq_n_f32(0.0))
        }
    }
}

#[inline(always)]
fn tile_offset(pair: usize, run: usize, cols: usize) -> usize {
    ((pair * RUNS_PER_32 + run) * TILE_N + 2 * cols) * RUN
}

#[inline(always)]
unsafe fn widen(x: int16x8_t) -> [int32x4_t; 2] {
    unsafe { [vmovl_s16(vget_low_s16(x)), vmovl_high_s16(x)] }
}

#[inline(always)]
unsafe fn floats(x: [int32x4_t; 2]) -> [float32x4_t; 2] {
    unsafe { [vcvtq_f32_s32(x[0]), vcvtq_f32_s32(x[1])] }
}

// The quants of a pair of subblocks for output rows `2 * cols` and the next, by run and subblock
type Quants = [[int8x16_t; 2]; RUNS_PER_32];

#[inline(always)]
unsafe fn decode<B: TileX8>(x: &B, pair: usize, cols: usize) -> Quants {
    unsafe {
        [
            x.quants(pair, 0, cols),
            x.quants(pair, 1, cols),
            x.quants(pair, 2, cols),
            x.quants(pair, 3, cols),
        ]
    }
}

// Subblock `s`'s products by `$step`, one sum a scale
macro_rules! dot_runs {
    ($B:ty, $step:ident, $q:expr, $s:literal, $q8:expr) => {{
        let (zero, q, q8) = (vdupq_n_s32(0), &$q, $q8);
        let first = $step($step(zero, q[0][$s], q8[0]), q[1][$s], q8[1]);
        let start = if <$B>::SCALES == 2 { zero } else { first };
        [first, $step($step(start, q[2][$s], q8[2]), q[3][$s], q8[3])]
    }};
}

// Sums as `dot_runs!` gives them, times their scales
#[inline(always)]
unsafe fn scaled<B: TileX8>(dots: [int32x4_t; 2], scales: [int32x4_t; 2]) -> float32x4_t {
    unsafe {
        let last = vmulq_s32(dots[1], scales[1]);
        vcvtq_f32_s32(if B::SCALES == 2 {
            vmlaq_s32(last, dots[0], scales[0])
        } else {
            last
        })
    }
}

type RowSums<const M: usize> = [[float32x4_t; 2]; M];

// The runs of a subblock's activations, twice each
#[inline(always)]
unsafe fn act_runs(act: &ActQ8_0, sub: usize) -> [int8x16_t; RUNS_PER_32] {
    unsafe {
        let at = act.qs.as_ptr().add(sub * QK8_0) as *const i64;
        [
            vreinterpretq_s8_s64(vld1q_dup_s64(at)),
            vreinterpretq_s8_s64(vld1q_dup_s64(at.add(1))),
            vreinterpretq_s8_s64(vld1q_dup_s64(at.add(2))),
            vreinterpretq_s8_s64(vld1q_dup_s64(at.add(3))),
        ]
    }
}

#[inline(always)]
unsafe fn dot_pair<B: TileX8, const M: usize>(
    x: &B,
    f: &B::Factors,
    pair: usize,
    acts: &[&ActQ8_0; M],
    sum: &mut RowSums<M>,
) {
    unsafe {
        let subs = B::SUBBLOCKS[pair];
        let scales = [B::scales(f, subs[0]), B::scales(f, subs[1])];
        macro_rules! half {
            ($half:literal) => {
                let q = [decode(x, pair, 2 * $half), decode(x, pair, 2 * $half + 1)];
                for r in 0..M {
                    macro_rules! subblock {
                        ($s:literal) => {
                            let q8 = act_runs(acts[r], subs[$s]);
                            let a = dot_runs!(B, sdot_acc, q[0], $s, q8);
                            let b = dot_runs!(B, sdot_acc, q[1], $s, q8);
                            let dots = [vpaddq_s32(a[0], b[0]), vpaddq_s32(a[1], b[1])];
                            let dots =
                                scaled::<B>(dots, [scales[$s][0][$half], scales[$s][1][$half]]);
                            sum[r][$half] = vfmaq_n_f32(sum[r][$half], dots, acts[r].d[subs[$s]]);
                        };
                    }
                    subblock!(0);
                    subblock!(1);
                }
            };
        }
        half!(0);
        half!(1);
    }
}

/// 8 output rows against `M` activation rows, with dotprod.
#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn dot_rows<B: TileX8, const M: usize>(xs: &[B], ys: [&[ActQ8_0]; M]) -> [[f32; TILE_N]; M] {
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let mut total = [[zero; 2]; M];
        for (b, x) in xs.iter().enumerate() {
            let mut acts = [&ys[0][b]; M];
            for r in 0..M {
                acts[r] = &ys[r][b];
            }
            let mut sum = [[zero; 2]; M];
            let f = x.factors();
            dot_pair(x, &f, 0, &acts, &mut sum);
            dot_pair(x, &f, 1, &acts, &mut sum);
            dot_pair(x, &f, 2, &acts, &mut sum);
            dot_pair(x, &f, 3, &acts, &mut sum);
            let (d0, d1) = (x.d_dmin(0), x.d_dmin(1));
            for r in 0..M {
                total[r][0] = vfmaq_f32(total[r][0], sum[r][0], d0.0);
                total[r][1] = vfmaq_f32(total[r][1], sum[r][1], d1.0);
                if B::HAS_MINS {
                    let mins = floats(B::min_products(&f, &acts[r].scaled_sums));
                    let d = acts[r].sum_d;
                    total[r][0] = vfmsq_f32(total[r][0], mins[0], vmulq_n_f32(d0.1, d));
                    total[r][1] = vfmsq_f32(total[r][1], mins[1], vmulq_n_f32(d1.1, d));
                }
            }
        }
        let mut out = [[0.0; TILE_N]; M];
        for r in 0..M {
            out[r] = store(total[r]);
        }
        out
    }
}

#[inline(always)]
unsafe fn store(t: [float32x4_t; 2]) -> [f32; TILE_N] {
    unsafe {
        let mut out = [0f32; TILE_N];
        vst1q_f32(out.as_mut_ptr(), t[0]);
        vst1q_f32(out.as_mut_ptr().add(4), t[1]);
        out
    }
}

// Each subblock's activation sum times its scale
#[inline(always)]
unsafe fn act_sums(act: &ActQ8_0) -> [f32; Q8_0_PER_SUPERBLOCK] {
    let mut out = [0.0; Q8_0_PER_SUPERBLOCK];
    for j in 0..Q8_0_PER_SUPERBLOCK {
        out[j] = act.sums[j] as f32 * act.d[j];
    }
    out
}

/// 8 output rows of `n` values against one activation row.
#[inline]
#[target_feature(enable = "dotprod")]
pub(crate) fn vec_dot_8<B: TileX8>(n: usize, xs: &[B], ys: &[ActQ8_0]) -> [f32; TILE_N] {
    debug_assert!(xs.len() == n / QK_K && ys.len() == xs.len());
    unsafe { dot_rows::<B, 1>(xs, [ys])[0] }
}

// One superblock of 4 activation rows, two rows' runs of 8 together, as smmla reads them
#[repr(C)]
struct ActQ8_0x4 {
    // rows [0, 1, 0, 1] and [2, 3, 2, 3]
    d: [[[f32; 4]; 2]; Q8_0_PER_SUPERBLOCK],
    // sums times scales
    sums: [[f32; TILE_M]; Q8_0_PER_SUPERBLOCK],
    qs: [[[i8; 2 * RUN]; 2]; QK_K / RUN],
}

impl ActQ8_0x4 {
    const ZERO: Self = Self {
        d: [[[0.0; 4]; 2]; Q8_0_PER_SUPERBLOCK],
        sums: [[0.0; TILE_M]; Q8_0_PER_SUPERBLOCK],
        qs: [[[0; 2 * RUN]; 2]; QK_K / RUN],
    };

    // The runs of a subblock's activation rows `2 * two` and the next
    #[inline(always)]
    unsafe fn runs(&self, sub: usize, two: usize) -> [int8x16_t; RUNS_PER_32] {
        unsafe {
            let at = self.qs.as_ptr().add(sub * RUNS_PER_32) as *const i8;
            let at = at.add(two * 2 * RUN);
            [
                vld1q_s8(at),
                vld1q_s8(at.add(4 * RUN)),
                vld1q_s8(at.add(8 * RUN)),
                vld1q_s8(at.add(12 * RUN)),
            ]
        }
    }

    fn set_row(&mut self, r: usize, act: &ActQ8_0) {
        let sums = unsafe { act_sums(act) };
        for j in 0..Q8_0_PER_SUPERBLOCK {
            self.d[j][r / 2][r % 2] = act.d[j];
            self.d[j][r / 2][r % 2 + 2] = act.d[j];
            self.sums[j][r] = sums[j];
        }
        for (out, qs) in self.qs.iter_mut().zip(act.qs.as_chunks::<RUN>().0) {
            out[r / 2][r % 2 * RUN..][..RUN].copy_from_slice(qs);
        }
    }
}

// Each two columns' scales, twice each
#[inline(always)]
unsafe fn column_scales(scales: [[int32x4_t; 2]; 2]) -> [[int32x4_t; 2]; 4] {
    unsafe {
        let (a, b) = (twice_each(scales[0]), twice_each(scales[1]));
        [[a[0], b[0]], [a[1], b[1]], [a[2], b[2]], [a[3], b[3]]]
    }
}

#[inline(always)]
unsafe fn smmla_pair<B: TileX8>(
    x: &B,
    f: &B::Factors,
    pair: usize,
    y: &ActQ8_0x4,
    sum: &mut [[float32x4_t; 4]; 2],
    min_sum: &mut RowSums<TILE_M>,
) {
    unsafe {
        let subs = B::SUBBLOCKS[pair];
        let scales = [
            column_scales(B::scales(f, subs[0])),
            column_scales(B::scales(f, subs[1])),
        ];
        macro_rules! columns {
            ($cols:literal) => {
                let q = decode(x, pair, $cols);
                columns!($cols, q, 0, 0);
                columns!($cols, q, 0, 1);
                columns!($cols, q, 1, 0);
                columns!($cols, q, 1, 1);
            };
            ($cols:literal, $q:ident, $s:literal, $two:literal) => {
                let dots = dot_runs!(B, smmla_s32, $q, $s, y.runs(subs[$s], $two));
                let dots = scaled::<B>(dots, scales[$s][$cols]);
                let d = vld1q_f32(y.d[subs[$s]][$two].as_ptr());
                sum[$two][$cols] = vfmaq_f32(sum[$two][$cols], dots, d);
            };
        }
        columns!(0);
        columns!(1);
        columns!(2);
        columns!(3);
        if B::HAS_MINS {
            macro_rules! mins {
                ($s:literal) => {
                    let mins = floats(B::mins(f, subs[$s]));
                    let sums = vld1q_f32(y.sums[subs[$s]].as_ptr());
                    mins!(mins, sums, 0, 1, 2, 3);
                };
                ($mins:ident, $sums:ident, $($r:literal),*) => {$(
                    min_sum[$r][0] = vfmaq_laneq_f32::<$r>(min_sum[$r][0], $mins[0], $sums);
                    min_sum[$r][1] = vfmaq_laneq_f32::<$r>(min_sum[$r][1], $mins[1], $sums);
                )*};
            }
            mins!(0);
            mins!(1);
        }
    }
}

/// 8 output rows against 4 activation rows, with i8mm.
#[inline]
#[target_feature(enable = "i8mm")]
unsafe fn tile_i8mm<B: TileX8>(xs: &[B], ys: &[ActQ8_0x4]) -> [[f32; TILE_N]; TILE_M] {
    unsafe {
        let zero = vdupq_n_f32(0.0);
        // [activation row pair][column pair], each two columns by two rows
        let mut total = [[zero; 4]; 2];
        let mut total_min = [[zero; 2]; TILE_M];
        for (x, y) in xs.iter().zip(ys) {
            let mut sum = [[zero; 4]; 2];
            let mut min_sum = [[zero; 2]; TILE_M];
            let f = x.factors();
            smmla_pair(x, &f, 0, y, &mut sum, &mut min_sum);
            smmla_pair(x, &f, 1, y, &mut sum, &mut min_sum);
            smmla_pair(x, &f, 2, y, &mut sum, &mut min_sum);
            smmla_pair(x, &f, 3, y, &mut sum, &mut min_sum);
            for half in 0..2 {
                let (d, dmin) = x.d_dmin(half);
                let (low, high) = (vzip1q_f32(d, d), vzip2q_f32(d, d));
                for two in 0..2 {
                    let (total, sum) = (&mut total[two], &sum[two]);
                    total[2 * half] = vfmaq_f32(total[2 * half], sum[2 * half], low);
                    total[2 * half + 1] = vfmaq_f32(total[2 * half + 1], sum[2 * half + 1], high);
                }
                if B::HAS_MINS {
                    for r in 0..TILE_M {
                        total_min[r][half] = vfmaq_f32(total_min[r][half], min_sum[r][half], dmin);
                    }
                }
            }
        }
        let mut out = [[0.0; TILE_N]; TILE_M];
        for (r, out) in out.iter_mut().enumerate() {
            let t = &total[r / 2];
            let mut row = [zero; 2];
            for half in 0..2 {
                let (a, b) = (t[2 * half], t[2 * half + 1]);
                let sums = if r % 2 == 0 {
                    vuzp1q_f32(a, b)
                } else {
                    vuzp2q_f32(a, b)
                };
                row[half] = vsubq_f32(sums, total_min[r][half]);
            }
            *out = store(row);
        }
        out
    }
}

// [a, a, b, b] of each two columns
#[inline(always)]
unsafe fn twice_each([low, high]: [int32x4_t; 2]) -> [int32x4_t; 4] {
    unsafe {
        [
            vzip1q_s32(low, low),
            vzip2q_s32(low, low),
            vzip1q_s32(high, high),
            vzip2q_s32(high, high),
        ]
    }
}

/// A matmul over packed weights: 4 activation rows at a time, then what is left one by one. Needs dotprod, and i8mm to
/// be passed only where the CPU has it.
pub(crate) fn matmul_x8<B: TileX8>(
    (m, k, n): (usize, usize, usize),
    lhs: &[f32],
    packed: &[B],
    dst: &mut [f32],
    i8mm: bool,
) {
    let kb = k / QK_K;
    let groups = n / TILE_N;
    assert!(packed.len() >= groups * kb && dst.len() >= m * n);
    let acts = act32::quantize_lhs(lhs, m, k);
    let row = |r: usize| &acts[r * kb..][..kb];
    let quads = m / TILE_M;
    let tiled = if i8mm {
        interleave(&acts, quads, kb)
    } else {
        Vec::new()
    };
    let units = quads + m % TILE_M;
    let dst_ptr = dst.as_mut_ptr() as usize;
    crate::utils::barrier_pool().execute_chunked(groups * units, |range| {
        let dst_ptr = dst_ptr as *mut f32;
        for item in range {
            // all activations of one weight tile in turn, so the weights stay in L1
            let (group, unit) = (item / units, item % units);
            let xs = &packed[group * kb..][..kb];
            let store = |r: usize, out: &[f32]| unsafe {
                // each output is one item's
                let at = dst_ptr.add(r * n + group * TILE_N);
                std::ptr::copy_nonoverlapping(out.as_ptr(), at, TILE_N);
            };
            if unit >= quads {
                let r = quads * TILE_M + unit - quads;
                store(r, &unsafe { vec_dot_8(k, xs, row(r)) });
                continue;
            }
            let out = unsafe {
                if i8mm {
                    tile_i8mm(xs, &tiled[unit * kb..][..kb])
                } else {
                    let r = unit * TILE_M;
                    dot_rows(xs, [row(r), row(r + 1), row(r + 2), row(r + 3)])
                }
            };
            for (i, out) in out.iter().enumerate() {
                store(unit * TILE_M + i, out);
            }
        }
    });
}

fn interleave(acts: &[ActQ8_0], quads: usize, kb: usize) -> Vec<ActQ8_0x4> {
    let mut out = Vec::with_capacity(quads * kb);
    let out_ptr = out.as_mut_ptr() as usize;
    crate::utils::barrier_pool().execute_chunked(quads, |range| {
        let out_ptr = out_ptr as *mut ActQ8_0x4;
        for i in range.start * kb..range.end * kb {
            let (quad, b) = (i / kb, i % kb);
            let mut tile = ActQ8_0x4::ZERO;
            for r in 0..TILE_M {
                tile.set_row(r, &acts[(quad * TILE_M + r) * kb + b]);
            }
            unsafe { out_ptr.add(i).write(tile) };
        }
    });
    // every element was written above
    unsafe { out.set_len(quads * kb) };
    out
}

/// One superblock of one output row.
trait Superblock {
    fn d_dmin(&self) -> (f32, f32);
    /// Per 32 values, the products times their subblocks' scales, and for a type with mins the activations' sums times
    /// theirs.
    unsafe fn weighted(&self, y: &ActQ8_0) -> ([int32x4_t; 2], Option<[int32x4_t; 2]>);
}

#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_act32<B: Superblock>(xs: &[B], ys: &[ActQ8_0]) -> f32 {
    unsafe {
        let mut acc = [vdupq_n_f32(0.0); 2];
        let mut mins = [vdupq_n_f32(0.0); 2];
        for (x, y) in xs.iter().zip(ys) {
            let (d, dmin) = x.d_dmin();
            let (dots, min_sums) = x.weighted(y);
            for i in 0..2 {
                let act_d = vld1q_f32(y.d.as_ptr().add(4 * i));
                acc[i] = vfmaq_f32(acc[i], vcvtq_f32_s32(dots[i]), vmulq_n_f32(act_d, d));
                if let Some(sums) = min_sums {
                    mins[i] = vfmaq_f32(mins[i], vcvtq_f32_s32(sums[i]), vmulq_n_f32(act_d, dmin));
                }
            }
        }
        vaddvq_f32(vaddq_f32(acc[0], acc[1])) - vaddvq_f32(vaddq_f32(mins[0], mins[1]))
    }
}

// Each vector's sum, in order
#[inline(always)]
unsafe fn sums_of_4(v: [int32x4_t; 4]) -> int32x4_t {
    unsafe { vpaddq_s32(vpaddq_s32(v[0], v[1]), vpaddq_s32(v[2], v[3])) }
}

#[inline(always)]
unsafe fn dot_16(acc: int32x4_t, q: uint8x16_t, q8: *const i8) -> int32x4_t {
    unsafe { sdot_acc(acc, vreinterpretq_s8_u8(q), vld1q_s8(q8)) }
}

// The products of each 32 values, whose quants `quants` gives
#[inline(always)]
unsafe fn dots_32(y: &ActQ8_0, quants: impl Fn(usize) -> [uint8x16_t; 2]) -> [int32x4_t; 2] {
    unsafe {
        let dot = |sub: usize| {
            let q = quants(sub);
            let q8 = y.qs.as_ptr().add(sub * QK8_0);
            let first = dot_16(vdupq_n_s32(0), q[0], q8);
            dot_16(first, q[1], q8.add(16))
        };
        [
            sums_of_4([dot(0), dot(1), dot(2), dot(3)]),
            sums_of_4([dot(4), dot(5), dot(6), dot(7)]),
        ]
    }
}

// The products of each 16 values
#[inline(always)]
unsafe fn dots_16(y: &ActQ8_0, quants: impl Fn(usize) -> [uint8x16_t; 2]) -> [int32x4_t; 4] {
    unsafe {
        let two = |sub: usize| {
            let q = quants(sub);
            let q8 = y.qs.as_ptr().add(sub * QK8_0);
            vpaddq_s32(
                dot_16(vdupq_n_s32(0), q[0], q8),
                dot_16(vdupq_n_s32(0), q[1], q8.add(16)),
            )
        };
        [
            vpaddq_s32(two(0), two(1)),
            vpaddq_s32(two(2), two(3)),
            vpaddq_s32(two(4), two(5)),
            vpaddq_s32(two(6), two(7)),
        ]
    }
}

// Sixteen sums times their factors, added up per 32 values
#[inline(always)]
unsafe fn weigh_16(sums: [int32x4_t; 4], factors: [int32x4_t; 4]) -> [int32x4_t; 2] {
    unsafe {
        let mut out = [vdupq_n_s32(0); 2];
        for i in 0..2 {
            out[i] = vpaddq_s32(
                vmulq_s32(sums[2 * i], factors[2 * i]),
                vmulq_s32(sums[2 * i + 1], factors[2 * i + 1]),
            );
        }
        out
    }
}

#[inline(always)]
unsafe fn widen_8(x: int8x16_t) -> [int32x4_t; 4] {
    unsafe {
        let [a, b] = widen(vmovl_s8(vget_low_s8(x)));
        let [c, d] = widen(vmovl_high_s8(x));
        [a, b, c, d]
    }
}

#[inline(always)]
unsafe fn half_sums(y: &ActQ8_0) -> [int32x4_t; 4] {
    unsafe {
        let p = y.half_sums.as_ptr();
        [
            vld1q_s32(p),
            vld1q_s32(p.add(4)),
            vld1q_s32(p.add(8)),
            vld1q_s32(p.add(12)),
        ]
    }
}

// Sixteen dots of quants stored `offset` above their values, corrected
#[inline(always)]
unsafe fn less_offset(mut dots: [int32x4_t; 4], y: &ActQ8_0, offset: i32) -> [int32x4_t; 4] {
    unsafe {
        let sums = half_sums(y);
        for i in 0..4 {
            dots[i] = vmlsq_n_s32(dots[i], sums[i], offset);
        }
        dots
    }
}

#[inline(always)]
unsafe fn load_32(p: *const u8) -> [uint8x16_t; 2] {
    unsafe { [vld1q_u8(p), vld1q_u8(p.add(16))] }
}

// The low nibbles, or the `high` ones
#[inline(always)]
unsafe fn nibble(bytes: uint8x16_t, high: usize) -> uint8x16_t {
    unsafe {
        if high == 0 {
            vandq_u8(bytes, vdupq_n_u8(0x0f))
        } else {
            vshrq_n_u8(bytes, 4)
        }
    }
}

// Subblock `sub` of nibbles laid out as q4k's
#[inline(always)]
unsafe fn nibbles(qs: &[u8; QK_K / 2], sub: usize) -> [uint8x16_t; 2] {
    unsafe {
        let bytes = load_32(qs.as_ptr().add(sub / 2 * QK8_0));
        [nibble(bytes[0], sub % 2), nibble(bytes[1], sub % 2)]
    }
}

#[inline(always)]
unsafe fn weigh_k4(
    dots: [int32x4_t; 2],
    y: &ActQ8_0,
    scales: &[u8; 12],
) -> ([int32x4_t; 2], Option<[int32x4_t; 2]>) {
    unsafe {
        let (scales, mins) = act32::get_scales_mins_k4(scales);
        let scales = widen(vreinterpretq_s16_u16(vmovl_u8(vcreate_u8(scales))));
        let mins = widen(vreinterpretq_s16_u16(vmovl_u8(vcreate_u8(mins))));
        let sums = [
            vld1q_s32(y.sums.as_ptr()),
            vld1q_s32(y.sums.as_ptr().add(4)),
        ];
        (
            [vmulq_s32(dots[0], scales[0]), vmulq_s32(dots[1], scales[1])],
            Some([vmulq_s32(sums[0], mins[0]), vmulq_s32(sums[1], mins[1])]),
        )
    }
}

impl Superblock for BlockQ4K {
    fn d_dmin(&self) -> (f32, f32) {
        (self.d.to_f32(), self.dmin.to_f32())
    }

    #[inline(always)]
    unsafe fn weighted(&self, y: &ActQ8_0) -> ([int32x4_t; 2], Option<[int32x4_t; 2]>) {
        unsafe {
            let dots = dots_32(y, |sub| nibbles(&self.qs, sub));
            weigh_k4(dots, y, &self.scales)
        }
    }
}

impl Superblock for BlockQ5K {
    fn d_dmin(&self) -> (f32, f32) {
        (self.d.to_f32(), self.dmin.to_f32())
    }

    #[inline(always)]
    unsafe fn weighted(&self, y: &ActQ8_0) -> ([int32x4_t; 2], Option<[int32x4_t; 2]>) {
        unsafe {
            let high = load_32(self.qh.as_ptr());
            let dots = dots_32(y, |sub| {
                let low = nibbles(&self.qs, sub);
                let with_fifth = |low, high| {
                    let fifth = vshlq_u8(high, vdupq_n_s8(4 - sub as i8));
                    vbslq_u8(vdupq_n_u8(0x10), fifth, low)
                };
                [with_fifth(low[0], high[0]), with_fifth(low[1], high[1])]
            });
            weigh_k4(dots, y, &self.scales)
        }
    }
}

impl Superblock for BlockQ6K {
    fn d_dmin(&self) -> (f32, f32) {
        (self.d.to_f32(), 0.0)
    }

    #[inline(always)]
    unsafe fn weighted(&self, y: &ActQ8_0) -> ([int32x4_t; 2], Option<[int32x4_t; 2]>) {
        unsafe {
            let dots = dots_16(y, |sub| {
                // 64 values' low nibbles, then the next 64's in the high ones
                let low = load_32(self.ql.as_ptr().add((sub / 4 * 2 + sub % 2) * QK8_0));
                let high = load_32(self.qh.as_ptr().add(sub / 4 * QK8_0));
                let with_top = |low, high| {
                    let top = vshlq_u8(high, vdupq_n_s8(4 - 2 * (sub % 4) as i8));
                    vbslq_u8(vdupq_n_u8(0x30), top, nibble(low, sub % 4 / 2))
                };
                [with_top(low[0], high[0]), with_top(low[1], high[1])]
            });
            let scales = widen_8(vld1q_s8(self.scales.as_ptr()));
            (weigh_16(less_offset(dots, y, 32), scales), None)
        }
    }
}

// Subblock `sub` of the 2-bit planes q2k and q3k share
#[inline(always)]
unsafe fn two_bits(qs: &[u8; QK_K / 4], sub: usize) -> [uint8x16_t; 2] {
    unsafe {
        let bytes = load_32(qs.as_ptr().add(sub / 4 * QK8_0));
        let pair = |b| {
            let shifted = vshlq_u8(b, vdupq_n_s8(-2 * (sub % 4) as i8));
            vandq_u8(shifted, vdupq_n_u8(3))
        };
        [pair(bytes[0]), pair(bytes[1])]
    }
}

impl Superblock for BlockQ2K {
    fn d_dmin(&self) -> (f32, f32) {
        (self.d.to_f32(), self.dmin.to_f32())
    }

    #[inline(always)]
    unsafe fn weighted(&self, y: &ActQ8_0) -> ([int32x4_t; 2], Option<[int32x4_t; 2]>) {
        unsafe {
            let dots = dots_16(y, |sub| two_bits(&self.qs, sub));
            let bytes = vld1q_u8(self.scales.as_ptr());
            let scales = widen_8(vreinterpretq_s8_u8(nibble(bytes, 0)));
            let mins = widen_8(vreinterpretq_s8_u8(nibble(bytes, 1)));
            (weigh_16(dots, scales), Some(weigh_16(half_sums(y), mins)))
        }
    }
}

impl Superblock for BlockQ3K {
    fn d_dmin(&self) -> (f32, f32) {
        (self.d.to_f32(), 0.0)
    }

    #[inline(always)]
    unsafe fn weighted(&self, y: &ActQ8_0) -> ([int32x4_t; 2], Option<[int32x4_t; 2]>) {
        unsafe {
            let high = load_32(self.hmask.as_ptr());
            let dots = dots_16(y, |sub| {
                let low = two_bits(&self.qs, sub);
                let with_third = |low, high| {
                    let third = vshlq_u8(high, vdupq_n_s8(2 - sub as i8));
                    vbslq_u8(vdupq_n_u8(4), third, low)
                };
                [with_third(low[0], high[0]), with_third(low[1], high[1])]
            });
            let scales = widen_8(vld1q_s8(act32::q3k_scales(&self.scales).as_ptr()));
            (weigh_16(less_offset(dots, y, 4), scales), None)
        }
    }
}

/// A K-quant matmul straight from the weight's blocks. False for other types and for CPUs without dotprod.
pub(crate) fn matmul_compact(
    storage: &dyn QuantizedType,
    mkn: (usize, usize, usize),
    lhs: &[f32],
    dst: &mut [f32],
) -> bool {
    fn run<B: Superblock + Sync>(
        storage: &dyn QuantizedType,
        mkn: (usize, usize, usize),
        lhs: &[f32],
        dst: &mut [f32],
    ) {
        let len = storage.storage_size_in_bytes() / std::mem::size_of::<B>();
        let blocks = unsafe { std::slice::from_raw_parts(storage.as_ptr() as *const B, len) };
        act32::compact_rows(blocks, mkn, lhs, dst, |x, y| unsafe { vec_dot_act32(x, y) });
    }
    if !crate::cpu::features::get().dotprod {
        return false;
    }
    let run = match storage.dtype() {
        GgmlDType::Q2K => run::<BlockQ2K>,
        GgmlDType::Q3K => run::<BlockQ3K>,
        GgmlDType::Q4K => run::<BlockQ4K>,
        GgmlDType::Q5K => run::<BlockQ5K>,
        GgmlDType::Q6K => run::<BlockQ6K>,
        _ => return false,
    };
    run(storage, mkn, lhs, dst);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantized::QTensor;
    use crate::quantized::repack::{pack_to_q4kx8, pack_to_q5kx8, pack_to_q6kx8};
    use crate::{Device, Tensor};

    const K: usize = 1024;
    const N: usize = 24;
    // two tiles of activation rows and three more
    const M: usize = 11;

    fn tiles_match_the_blocks<B: Superblock, T: TileX8>(
        dtype: GgmlDType,
        pack: impl Fn(&[B], usize) -> Vec<T>,
    ) -> crate::Result<()> {
        const TOLERANCE: f32 = 1e-5;
        let dev = Device::Cpu;
        let q = QTensor::quantize(&Tensor::randn(0f32, 1., (N, K), &dev)?, dtype)?;
        let bytes = q.data()?;
        let len = bytes.len() / std::mem::size_of::<B>();
        let packed = pack(
            unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const B, len) },
            N,
        );
        let mut x = Tensor::randn(0f32, 1., M * K, &dev)?.to_vec1::<f32>()?;
        x.iter_mut().step_by(64).for_each(|v| *v *= 60.0);
        let mut want = vec![0f32; M * N];
        let storage = q.storage.host_blocks().expect("a CPU tensor");
        assert!(matmul_compact(storage, (M, K, N), &x, &mut want));
        let most = want.iter().fold(0f32, |most, v| most.max(v.abs()));
        for i8mm in [false, true] {
            if i8mm && !crate::cpu::features::get().i8mm {
                continue;
            }
            let mut got = vec![0f32; M * N];
            matmul_x8((M, K, N), &x, &packed, &mut got, i8mm);
            for (i, (got, want)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (got - want).abs() < TOLERANCE * most,
                    "{dtype:?} i8mm={i8mm} [{}][{}]: {got} against {want}",
                    i / N,
                    i % N
                );
            }
        }
        Ok(())
    }

    // a CPU with i8mm never takes the dotprod tiles otherwise
    #[test]
    fn tiles_match_the_blocks_with_and_without_i8mm() -> crate::Result<()> {
        if !crate::cpu::features::get().dotprod {
            return Ok(());
        }
        tiles_match_the_blocks(GgmlDType::Q4K, pack_to_q4kx8)?;
        tiles_match_the_blocks(GgmlDType::Q5K, pack_to_q5kx8)?;
        tiles_match_the_blocks(GgmlDType::Q6K, pack_to_q6kx8)
    }
}
