//! CPU attention kernels over rows of F32, F16 or BF16 keys and values, accumulating in f32: the plain cache's and the
//! paged one's.

use half::{bf16, f16};

use crate::DType;

#[cfg(target_arch = "x86_64")]
mod avx;
mod decode;
#[cfg(target_arch = "aarch64")]
mod neon;
mod prefetch;

pub use super::erf::fast_exp;
pub use decode::{DecodeAttention, Operands, RowRun, ScoreTerms};
pub use prefetch::prefetch;

/// Positions scored per tile; keeps the score tile and softmax pass in L1.
pub const KV_BLOCK: usize = 128;

/// Whether this CPU has vector kernels for rows of `dtype`; the others are scalar loops.
pub fn has_row_kernels(dtype: DType) -> bool {
    #[cfg(target_arch = "aarch64")]
    return match dtype {
        DType::F32 => true,
        DType::F16 => neon::fp16_fast(),
        DType::BF16 => neon::bf16_fast(),
        _ => false,
    };
    #[cfg(target_arch = "x86_64")]
    return matches!(dtype, DType::F32 | DType::F16) && (avx::avx512() || avx::avx2_f16c());
    #[allow(unreachable_code)]
    {
        let _ = dtype;
        false
    }
}

#[cfg(target_arch = "x86_64")]
use avx::{dot_f32, mad_f32, scale_f32};
#[cfg(target_arch = "aarch64")]
use neon::{dot_f32, mad_f32, scale_f32};

#[inline(always)]
pub fn simd_max_f32(xs: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    return neon::max_f32(xs);
    #[cfg(target_arch = "x86_64")]
    return avx::max_f32(xs);
    #[allow(unreachable_code)]
    xs.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}

#[inline(always)]
pub fn simd_softmax_row_f32(row: &mut [f32], m: f32) -> f32 {
    #[cfg(target_arch = "aarch64")]
    return neon::softmax_row_f32(row, m);
    #[cfg(target_arch = "x86_64")]
    return avx::softmax_row_f32(row, m);
    #[allow(unreachable_code)]
    {
        let mut sum = 0f32;
        for v in row.iter_mut() {
            *v = fast_exp(*v - m);
            sum += *v;
        }
        sum
    }
}

const DOT_CHUNK: usize = 4;

pub trait DowncastF32 {
    fn cast(x: f32) -> Self;
}

impl DowncastF32 for f32 {
    #[inline(always)]
    fn cast(x: f32) -> Self {
        x
    }
}

impl DowncastF32 for f16 {
    #[inline(always)]
    fn cast(x: f32) -> Self {
        f16::from_f32(x)
    }
}

impl DowncastF32 for bf16 {
    #[inline(always)]
    fn cast(x: f32) -> Self {
        bf16::from_f32(x)
    }
}

pub trait ElemOps: Copy + DowncastF32 {
    const USE_BARRIER_POOL: bool = false;
    // score via a once-expanded f32 K tile instead of converting per q-row dot
    const EXPAND_SCORE: bool = false;

    fn to_f32(self) -> f32;
    fn operands(rows: [&[Self]; 3]) -> Operands<'_>;
    fn dot(a: &[Self], b: &[Self]) -> f32;

    fn dot4(q: &[Self], k0: &[Self], k1: &[Self], k2: &[Self], k3: &[Self]) -> [f32; 4] {
        [
            Self::dot(q, k0),
            Self::dot(q, k1),
            Self::dot(q, k2),
            Self::dot(q, k3),
        ]
    }

    #[inline(always)]
    fn scale_acc(xs: &mut [f32], scale: f32) {
        for v in xs {
            *v *= scale;
        }
    }

    #[inline(always)]
    fn mad(acc: &mut [f32], values: &[Self], scale: f32) {
        for (acc, value) in acc.iter_mut().zip(values.iter()) {
            *acc += value.to_f32() * scale;
        }
    }

    // widen a row into f32 scratch (vectorized where the arch provides it)
    #[inline(always)]
    fn expand_row(dst: &mut [f32], src: &[Self]) {
        for (d, s) in dst.iter_mut().zip(src.iter()) {
            *d = s.to_f32();
        }
    }

    // gemm-structured tile scoring over transposed K scratch; false = per-row dot path
    #[allow(clippy::too_many_arguments)]
    fn score_block(
        _q_rows: &[f32],
        _nq: usize,
        _d: usize,
        _k_data: &[Self],
        _row_of: &dyn Fn(usize) -> usize,
        _bs: usize,
        _bn: usize,
        _kt: &mut [f32],
        _scale: f32,
        _s_tile: &mut [f32],
        _tile_stride: usize,
    ) -> bool {
        false
    }

    // P.V over a kv tile for `group` q-rows with evenly strided accumulators; returns
    // false to fall back to the per-row mad loop.
    #[allow(clippy::too_many_arguments)]
    fn pv_tile(
        _rows: &mut [f32],
        _vkq_stride: usize,
        _group: usize,
        _dv: usize,
        _v_data: &[Self],
        _v_row_of: &dyn Fn(usize) -> usize,
        _bs: usize,
        _be: usize,
        _p_tile: &[f32],
        _tile_stride: usize,
    ) -> bool {
        false
    }
}

impl ElemOps for f32 {
    const USE_BARRIER_POOL: bool = true;
    const EXPAND_SCORE: bool = cfg!(target_arch = "x86_64");

    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }

    fn operands(rows: [&[Self]; 3]) -> Operands<'_> {
        Operands::F32(rows)
    }

    #[inline(always)]
    fn dot(a: &[Self], b: &[Self]) -> f32 {
        dot_f32(a, b)
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn dot4(q: &[Self], k0: &[Self], k1: &[Self], k2: &[Self], k3: &[Self]) -> [f32; 4] {
        neon::dot4_f32(q, k0, k1, k2, k3)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn dot4(q: &[Self], k0: &[Self], k1: &[Self], k2: &[Self], k3: &[Self]) -> [f32; 4] {
        avx::dot4_f32(q, k0, k1, k2, k3)
    }

    #[inline(always)]
    fn scale_acc(xs: &mut [f32], scale: f32) {
        scale_f32(xs, scale)
    }

    #[inline(always)]
    fn mad(acc: &mut [f32], values: &[Self], scale: f32) {
        mad_f32(acc, values, scale)
    }

    #[cfg(target_arch = "x86_64")]
    #[allow(clippy::too_many_arguments)]
    fn score_block(
        q_rows: &[f32],
        nq: usize,
        d: usize,
        k_data: &[Self],
        row_of: &dyn Fn(usize) -> usize,
        bs: usize,
        bn: usize,
        kt: &mut [f32],
        scale: f32,
        s_tile: &mut [f32],
        tile_stride: usize,
    ) -> bool {
        avx::score_block_256(
            q_rows,
            nq,
            d,
            k_data,
            row_of,
            bs,
            bn,
            kt,
            scale,
            s_tile,
            tile_stride,
        )
    }

    #[cfg(target_arch = "x86_64")]
    #[allow(clippy::too_many_arguments)]
    fn pv_tile(
        rows: &mut [f32],
        vkq_stride: usize,
        group: usize,
        dv: usize,
        v_data: &[Self],
        v_row_of: &dyn Fn(usize) -> usize,
        bs: usize,
        be: usize,
        p_tile: &[f32],
        tile_stride: usize,
    ) -> bool {
        avx::pv_tile_256(
            rows.as_mut_ptr(),
            vkq_stride,
            group,
            dv,
            v_data,
            v_row_of,
            bs,
            be,
            p_tile,
            tile_stride,
        )
    }
}

impl ElemOps for f16 {
    // f32 accumulators everywhere; only the K/V streams are half precision
    const USE_BARRIER_POOL: bool = cfg!(any(target_arch = "aarch64", target_arch = "x86_64"));
    const EXPAND_SCORE: bool = cfg!(target_arch = "x86_64");

    #[inline(always)]
    fn to_f32(self) -> f32 {
        self.to_f32()
    }

    fn operands(rows: [&[Self]; 3]) -> Operands<'_> {
        Operands::F16(rows)
    }

    #[inline(always)]
    fn dot(a: &[Self], b: &[Self]) -> f32 {
        #[cfg(target_arch = "aarch64")]
        if neon::fp16_fast() {
            return neon::dot_f16(a, b);
        }
        #[cfg(target_arch = "x86_64")]
        if let Some(v) = avx::dot_f16(a, b) {
            return v;
        }
        dot_cast(a, b)
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[inline(always)]
    fn dot4(q: &[Self], k0: &[Self], k1: &[Self], k2: &[Self], k3: &[Self]) -> [f32; 4] {
        #[cfg(target_arch = "aarch64")]
        if neon::fp16_fast() {
            return neon::dot4_f16(q, k0, k1, k2, k3);
        }
        #[cfg(target_arch = "x86_64")]
        if let Some(v) = avx::dot4_f16(q, k0, k1, k2, k3) {
            return v;
        }
        [
            dot_cast(q, k0),
            dot_cast(q, k1),
            dot_cast(q, k2),
            dot_cast(q, k3),
        ]
    }

    #[inline(always)]
    fn scale_acc(xs: &mut [f32], scale: f32) {
        scale_f32(xs, scale)
    }

    #[inline(always)]
    fn mad(acc: &mut [f32], values: &[Self], scale: f32) {
        #[cfg(target_arch = "aarch64")]
        if neon::fp16_fast() {
            return neon::mad_f16(acc, values, scale);
        }
        #[cfg(target_arch = "x86_64")]
        if avx::mad_f16(acc, values, scale) {
            return;
        }
        for (acc, value) in acc.iter_mut().zip(values.iter()) {
            *acc += value.to_f32() * scale;
        }
    }

    #[inline(always)]
    fn expand_row(dst: &mut [f32], src: &[Self]) {
        #[cfg(target_arch = "x86_64")]
        if avx::expand_f16(dst, src) {
            return;
        }
        for (d, s) in dst.iter_mut().zip(src.iter()) {
            *d = s.to_f32();
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[allow(clippy::too_many_arguments)]
    fn score_block(
        q_rows: &[f32],
        nq: usize,
        d: usize,
        k_data: &[Self],
        row_of: &dyn Fn(usize) -> usize,
        bs: usize,
        bn: usize,
        kt: &mut [f32],
        scale: f32,
        s_tile: &mut [f32],
        tile_stride: usize,
    ) -> bool {
        avx::score_block_f16(
            q_rows,
            nq,
            d,
            k_data,
            row_of,
            bs,
            bn,
            kt,
            scale,
            s_tile,
            tile_stride,
        )
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[allow(clippy::too_many_arguments)]
    fn pv_tile(
        rows: &mut [f32],
        vkq_stride: usize,
        group: usize,
        dv: usize,
        v_data: &[Self],
        v_row_of: &dyn Fn(usize) -> usize,
        bs: usize,
        be: usize,
        p_tile: &[f32],
        tile_stride: usize,
    ) -> bool {
        #[cfg(target_arch = "aarch64")]
        return neon::pv_tile_f16(
            rows.as_mut_ptr(),
            vkq_stride,
            group,
            dv,
            v_data,
            v_row_of,
            bs,
            be,
            p_tile,
            tile_stride,
        );
        #[cfg(target_arch = "x86_64")]
        avx::pv_tile_f16(
            rows.as_mut_ptr(),
            vkq_stride,
            group,
            dv,
            v_data,
            v_row_of,
            bs,
            be,
            p_tile,
            tile_stride,
        )
    }
}

impl ElemOps for bf16 {
    const USE_BARRIER_POOL: bool = cfg!(target_arch = "aarch64");

    #[inline(always)]
    fn to_f32(self) -> f32 {
        self.to_f32()
    }

    fn operands(rows: [&[Self]; 3]) -> Operands<'_> {
        Operands::BF16(rows)
    }

    #[inline(always)]
    fn dot(a: &[Self], b: &[Self]) -> f32 {
        #[cfg(target_arch = "aarch64")]
        if neon::bf16_fast() {
            return neon::dot_bf16(a, b);
        }
        dot_cast(a, b)
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn dot4(q: &[Self], k0: &[Self], k1: &[Self], k2: &[Self], k3: &[Self]) -> [f32; 4] {
        if neon::bf16_fast() {
            return neon::dot4_bf16(q, k0, k1, k2, k3);
        }
        [
            dot_cast(q, k0),
            dot_cast(q, k1),
            dot_cast(q, k2),
            dot_cast(q, k3),
        ]
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn scale_acc(xs: &mut [f32], scale: f32) {
        scale_f32(xs, scale)
    }

    #[inline(always)]
    fn mad(acc: &mut [f32], values: &[Self], scale: f32) {
        #[cfg(target_arch = "aarch64")]
        if neon::bf16_fast() {
            return neon::mad_bf16(acc, values, scale);
        }
        for (acc, value) in acc.iter_mut().zip(values.iter()) {
            *acc += value.to_f32() * scale;
        }
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0f32;
    let chunks = a.len() / DOT_CHUNK;
    for i in 0..chunks {
        let i = i * DOT_CHUNK;
        sum += a[i] * b[i] + a[i + 1] * b[i + 1] + a[i + 2] * b[i + 2] + a[i + 3] * b[i + 3];
    }
    for i in (chunks * DOT_CHUNK)..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
fn scale_f32(xs: &mut [f32], scale: f32) {
    for v in xs {
        *v *= scale;
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
fn mad_f32(acc: &mut [f32], values: &[f32], scale: f32) {
    for (acc, value) in acc.iter_mut().zip(values.iter()) {
        *acc += *value * scale;
    }
}

#[inline(always)]
fn dot_cast<T: ElemOps>(a: &[T], b: &[T]) -> f32 {
    let mut sum = 0f32;
    let chunks = a.len() / DOT_CHUNK;
    for i in 0..chunks {
        let i = i * DOT_CHUNK;
        sum += a[i].to_f32() * b[i].to_f32()
            + a[i + 1].to_f32() * b[i + 1].to_f32()
            + a[i + 2].to_f32() * b[i + 2].to_f32()
            + a[i + 3].to_f32() * b[i + 3].to_f32();
    }
    for i in (chunks * DOT_CHUNK)..a.len() {
        sum += a[i].to_f32() * b[i].to_f32();
    }
    sum
}
