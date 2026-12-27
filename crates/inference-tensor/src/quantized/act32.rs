//! Activations with a scale per 32 values, which the K-quant kernels of x86 and ARM take, and what those share.

use super::k_quants::{BlockQ8_0, GgmlType, QK_K, QK8_0};
use half::f16;

pub(crate) const Q8_0_PER_SUPERBLOCK: usize = QK_K / QK8_0;

// Eight of these times 6-bit mins still add up within an i32
#[cfg(target_arch = "aarch64")]
const MOST_SCALED_SUM: f32 = (1 << 22) as f32;

// Output rows one parallel item of a compact matmul covers
const COMPACT_ROWS: usize = 8;

// One superblock's 256 activations: eight 32-value q8_0 blocks, each with its scale and integer sum, and the sums of
// its halves, which the 16-value subblocks of q2k, q3k and q6k read
#[derive(Clone)]
#[repr(C)]
pub(crate) struct ActQ8_0 {
    // sums times scales over `sum_d`, for the ARM one-row kernels
    #[cfg(target_arch = "aarch64")]
    pub(super) scaled_sums: [i32; Q8_0_PER_SUPERBLOCK],
    #[cfg(target_arch = "aarch64")]
    pub(super) sum_d: f32,
    pub(crate) d: [f32; Q8_0_PER_SUPERBLOCK],
    pub(crate) sums: [i32; Q8_0_PER_SUPERBLOCK],
    pub(crate) half_sums: [i32; 2 * Q8_0_PER_SUPERBLOCK],
    pub(crate) qs: [i8; QK_K],
}

impl ActQ8_0 {
    #[cfg(target_arch = "aarch64")]
    fn scale_sums(&mut self) {
        let mut sums = [0f32; Q8_0_PER_SUPERBLOCK];
        let mut most = 0f32;
        for j in 0..Q8_0_PER_SUPERBLOCK {
            sums[j] = self.sums[j] as f32 * self.d[j];
            most = most.max(sums[j].abs());
        }
        self.sum_d = most / MOST_SCALED_SUM;
        let inverse = if self.sum_d > 0.0 {
            1.0 / self.sum_d
        } else {
            0.0
        };
        for j in 0..Q8_0_PER_SUPERBLOCK {
            self.scaled_sums[j] = (sums[j] * inverse).round_ties_even() as i32;
        }
    }

    const ZERO: Self = Self {
        #[cfg(target_arch = "aarch64")]
        scaled_sums: [0; Q8_0_PER_SUPERBLOCK],
        #[cfg(target_arch = "aarch64")]
        sum_d: 0.0,
        d: [0.0; Q8_0_PER_SUPERBLOCK],
        sums: [0; Q8_0_PER_SUPERBLOCK],
        half_sums: [0; 2 * Q8_0_PER_SUPERBLOCK],
        qs: [0; QK_K],
    };

    // ggml's quantize_row_q8_0 per 32 values, f16 scales included, so it matches the compact q8_0 path
    pub(crate) fn from_float(row: &[f32], out: &mut [Self]) {
        const HALF: usize = QK8_0 / 2;
        const ZERO: BlockQ8_0 = BlockQ8_0 {
            d: f16::ZERO,
            qs: [0; QK8_0],
        };
        let mut blocks = [ZERO; Q8_0_PER_SUPERBLOCK];
        for (xs, act) in row.as_chunks::<QK_K>().0.iter().zip(out) {
            BlockQ8_0::from_float(xs, &mut blocks);
            let (qs, _) = act.qs.as_chunks_mut::<QK8_0>();
            for (j, blk) in blocks.iter().enumerate() {
                let (mut first, mut second) = (0, 0);
                for i in 0..HALF {
                    first += blk.qs[i] as i32;
                    second += blk.qs[HALF + i] as i32;
                }
                act.d[j] = blk.d.to_f32();
                act.half_sums[2 * j] = first;
                act.half_sums[2 * j + 1] = second;
                act.sums[j] = first + second;
                qs[j] = blk.qs;
            }
            #[cfg(target_arch = "aarch64")]
            act.scale_sums();
        }
    }
}

/// Superblocks per row: a Q8_0 row short of a whole one is padded with zero-scale tiles and zero activations.
#[inline]
pub(crate) fn superblocks(k: usize) -> usize {
    k.div_ceil(QK_K)
}

// Quantize lhs rows as the tiles read them, parallelizing only when there are multiple rows.
pub(crate) fn quantize_lhs(lhs: &[f32], m: usize, k: usize) -> Vec<ActQ8_0> {
    let kb = superblocks(k);
    let mut out = vec![ActQ8_0::ZERO; m * kb];
    // a row short of whole superblocks quantizes from a zero-padded copy
    let padded = |row: &[f32], dst: &mut [ActQ8_0]| {
        if row.len() == kb * QK_K {
            ActQ8_0::from_float(row, dst);
        } else {
            let mut full = row.to_vec();
            full.resize(kb * QK_K, 0.0);
            ActQ8_0::from_float(&full, dst);
        }
    };
    if m == 1 {
        padded(&lhs[..k], &mut out);
        return out;
    }
    let out_ptr = out.as_mut_ptr() as usize;
    crate::utils::barrier_pool().execute_chunked(m, |range| {
        let out_ptr = out_ptr as *mut ActQ8_0;
        for r in range {
            let row = &lhs[r * k..(r + 1) * k];
            let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr.add(r * kb), kb) };
            padded(row, dst);
        }
    });
    out
}

// A matmul straight from the weight's blocks, `dot` taking one weight row and one activation row
pub(crate) fn compact_rows<B: Sync>(
    blocks: &[B],
    (m, k, n): (usize, usize, usize),
    lhs: &[f32],
    dst: &mut [f32],
    dot: impl Fn(&[B], &[ActQ8_0]) -> f32 + Sync,
) {
    let kb = superblocks(k);
    let acts = quantize_lhs(lhs, m, k);
    assert!(blocks.len() >= n * kb && dst.len() >= m * n);
    let dst_ptr = dst.as_mut_ptr() as usize;
    crate::utils::barrier_pool().execute_chunked(n.div_ceil(COMPACT_ROWS), |range| {
        let dst_ptr = dst_ptr as *mut f32;
        for row in range.start * COMPACT_ROWS..(range.end * COMPACT_ROWS).min(n) {
            let weight = &blocks[row * kb..][..kb];
            for (i, act) in acts.chunks_exact(kb).enumerate() {
                // each output is one item's
                unsafe { *dst_ptr.add(i * n + row) = dot(weight, act) };
            }
        }
    });
}

// Every subblock's scale and min as ggml's `get_scale_min_k4` unpacks them, one a byte
#[inline]
pub(crate) fn get_scales_mins_k4(scales: &[u8; 12]) -> (u64, u64) {
    const LOW6: u32 = 0x3f3f_3f3f;
    const LOW4: u32 = 0x0f0f_0f0f;
    const LOW2: u32 = 0x0303_0303;
    let word = |i: usize| u32::from_le_bytes(std::array::from_fn(|j| scales[4 * i + j]));
    let (a, b, c) = (word(0), word(1), word(2));
    let join = |first: u32, last: u32, top: u32| {
        u64::from(first & LOW6) | u64::from(last & LOW4 | (top >> 6 & LOW2) << 4) << 32
    };
    (join(a, c, a), join(b, c >> 4, b))
}

// ggml's sixteen 6-bit scales, stored +32: the low nibbles in eight bytes, then the top bit pairs in four
#[inline]
pub(crate) fn q3k_scales(scales: &[u8; 12]) -> [i8; QK_K / 16] {
    std::array::from_fn(|j| {
        let low = scales[j % 8] >> (4 * (j / 8)) & 0x0F;
        let high = scales[8 + j % 4] >> (2 * (j / 4)) & 3;
        (low | high << 4) as i8 - 32
    })
}
