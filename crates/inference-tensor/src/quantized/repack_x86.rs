//! x86 repacked quantized kernels: weights tiled [n/16][k-blocks][16 rows] so one
//! vpdpbusd (AVX512-VNNI) produces 16 output columns for 4 k-values per instruction.
//! Activations are q8_0 blocks (a scale per 32) for every type. ggml pairs the K-quants with Q8_K, one scale per 256,
//! which rounds more and is no faster here. q4k/q6k quants are unsigned so vpdpbusd applies directly with the
//! min/offset terms corrected through the activation sums. q8_0 weights are stored offset by +128; q5_0 tiles keep
//! the blocks' 5.5 bits, stored +16 (unsigned) and widened in the kernel. q2k and q3k tiles keep their 2-bit planes and
//! integer scales, so they are the size of the blocks and serve one-row matmuls too.

use super::k_quants::{
    BlockQ2K, BlockQ3K, BlockQ4K, BlockQ5_0, BlockQ5K, BlockQ6K, BlockQ8_0, QK_K, QK8_0,
};
use super::{GgmlType, QuantizedType};
use half::f16;

pub(crate) const TILE_N: usize = 16;

// One k-superblock (256 values) for 16 output rows.
#[repr(C)]
pub(crate) struct TileQ4K {
    // per-subblock (8) per-row (16) effective scales/mins, pre-unpacked from the 6-bit fields
    pub(crate) scales: [[f32; TILE_N]; 8],
    pub(crate) mins: [[f32; TILE_N]; 8],
    // nibble-packed: [k8-group (32)][row (16)][4 bytes]; byte j = q[8g+j] | q[8g+j+4] << 4
    pub(crate) qs: [u8; QK_K / 8 * TILE_N * 4],
}

#[repr(C)]
pub(crate) struct TileQ6K {
    pub(crate) scales: [[f32; TILE_N]; 16],
    // raw 6-bit values as u8 (0..63; real value is v - 32): [k4-group (64)][row (16)][4 bytes]
    pub(crate) qs: [u8; QK_K / 4 * TILE_N * 4],
}

// One 32-value block group for 16 rows of q8_0 weights, stored offset by +128.
#[repr(C)]
pub(crate) struct TileQ8_0 {
    pub(crate) d: [f16; TILE_N],
    pub(crate) qs: [u8; QK8_0 * TILE_N],
}

// One 32-value block for 16 rows of q5_0 weights, the size of the 16 blocks.
#[repr(C)]
pub(crate) struct TileQ5_0 {
    pub(crate) d: [f16; TILE_N],
    // low nibbles as TileQ4K packs them: [k8-group (4)][row (16)][4 bytes]
    pub(crate) qs: [u8; QK8_0 / 8 * TILE_N * 4],
    // per k4-group (8): bit 4r+j is the fifth bit of row r's value 4g+j
    pub(crate) qh: [u64; QK8_0 / 4],
}

// One superblock for 16 rows of q5k weights: q4k's tile over the low nibbles, the fifth bits apart as TileQ5_0 has them.
#[repr(C)]
pub(crate) struct TileQ5K {
    pub(crate) low: TileQ4K,
    pub(crate) qh: [u64; QK_K / 4],
}

// One superblock for 16 rows of q2k weights.
#[repr(C)]
pub(crate) struct TileQ2K {
    pub(crate) d: [f32; TILE_N],
    pub(crate) dmin: [f32; TILE_N],
    // per 16-value subblock and row, the scale in the low nibble and the min in the high one
    pub(crate) scales: [[u8; TILE_N]; QK_K / 16],
    // [subblock (16)][row (16)][4 bytes]; bits 2p.. of byte j are q[16s + 4p + j]
    pub(crate) qs: [u8; QK_K / 16 * TILE_N * 4],
}

// One superblock for 16 rows of q3k weights, stored offset by +4.
#[repr(C)]
pub(crate) struct TileQ3K {
    pub(crate) d: [f32; TILE_N],
    pub(crate) scales: [[i8; TILE_N]; QK_K / 16],
    // the low two bits as TileQ2K packs them
    pub(crate) qs: [u8; QK_K / 16 * TILE_N * 4],
    // per k4-group (64): bit 4r+j is the third bit of row r's value 4g+j
    pub(crate) qh: [u64; QK_K / 4],
}

pub(crate) enum PackedX86 {
    Q2K(Vec<TileQ2K>),
    Q3K(Vec<TileQ3K>),
    Q4K(Vec<TileQ4K>),
    Q5K(Vec<TileQ5K>),
    Q5_0(Vec<TileQ5_0>),
    Q6K(Vec<TileQ6K>),
    Q8_0(Vec<TileQ8_0>),
}

const Q8_0_PER_SUPERBLOCK: usize = QK_K / QK8_0;

// One superblock's 256 activations: eight 32-value q8_0 blocks, each with its scale and integer sum, and the sums of
// its halves, which the 16-value subblocks of q2k, q3k and q6k read
#[derive(Clone)]
#[repr(C)]
pub(crate) struct ActQ8_0 {
    pub(crate) d: [f32; Q8_0_PER_SUPERBLOCK],
    pub(crate) sums: [i32; Q8_0_PER_SUPERBLOCK],
    pub(crate) half_sums: [i32; 2 * Q8_0_PER_SUPERBLOCK],
    pub(crate) qs: [i8; QK_K],
}

impl ActQ8_0 {
    const ZERO: Self = Self {
        d: [0.0; Q8_0_PER_SUPERBLOCK],
        sums: [0; Q8_0_PER_SUPERBLOCK],
        half_sums: [0; 2 * Q8_0_PER_SUPERBLOCK],
        qs: [0; QK_K],
    };

    // ggml's quantize_row_q8_0 per 32 values, f16 scales included, so it matches the compact q8_0 path
    fn quantize_row(row: &[f32], out: &mut [Self]) {
        let mut blocks: [BlockQ8_0; Q8_0_PER_SUPERBLOCK] =
            std::array::from_fn(|_| BlockQ8_0::zeros());
        for (xs, act) in row.as_chunks::<QK_K>().0.iter().zip(out) {
            BlockQ8_0::from_float(xs, &mut blocks);
            for (j, blk) in blocks.iter().enumerate() {
                act.d[j] = blk.d.to_f32();
                let (first, second) = blk.qs.split_at(QK8_0 / 2);
                let halves = [first, second].map(|h| h.iter().map(|&q| q as i32).sum::<i32>());
                act.half_sums[2 * j..2 * j + 2].copy_from_slice(&halves);
                act.sums[j] = halves[0] + halves[1];
                act.qs[j * QK8_0..(j + 1) * QK8_0].copy_from_slice(&blk.qs);
            }
        }
    }
}

#[inline(always)]
fn act_rows<T>(lhs: &[T], m0: usize, mt: usize, kb: usize, b: usize) -> [&T; kernels::MAX_MT] {
    std::array::from_fn(|i| &lhs[(m0 + i.min(mt - 1)) * kb + b])
}

pub(crate) fn select(dtype: super::GgmlDType, m: usize, n: usize, k: usize) -> bool {
    use super::GgmlDType as D;
    let Some(lv) = level() else {
        return false;
    };
    // 32-value block rows pad to whole superblocks (zero activations under zero weight scales); the K-quants' are whole
    let block = if block32(dtype) { QK8_0 } else { QK_K };
    if k == 0 || !n.is_multiple_of(TILE_N) || !k.is_multiple_of(block) {
        return false;
    }
    match dtype {
        // no larger than the blocks
        D::Q2K | D::Q3K => true,
        D::Q4K => true,
        // Keep Q5K and Q6K GEMV on compact weights (`matmul_compact`); expanded tiles cost bandwidth
        // without reuse across multiple activation rows.
        D::Q5K | D::Q6K => m > 1,
        // without dpbusd the sign-moved maddubs costs more than the compact gemv at one row
        D::Q8_0 => lv != X86Level::Avx2 || m > 1,
        D::Q5_0 => true,
        _ => false,
    }
}

// The types of 32-value blocks, whose rows need not be whole superblocks.
fn block32(dtype: super::GgmlDType) -> bool {
    use super::GgmlDType as D;
    matches!(dtype, D::Q5_0 | D::Q8_0)
}

/// Superblocks per row: a Q8_0 row short of a whole one is padded with zero-scale tiles and zero activations.
fn superblocks(k: usize) -> usize {
    k.div_ceil(QK_K)
}

fn blocks<B>(storage: &dyn QuantizedType) -> &[B] {
    let data = storage.storage_size_in_bytes();
    let ptr = storage.as_ptr() as *const B;
    unsafe { std::slice::from_raw_parts(ptr, data / std::mem::size_of::<B>()) }
}

// q5_0 stores value i's low nibble in byte i % 16 (the high nibble past 16) and its fifth bit in bit i of qh
fn q5_0_value(blk: &BlockQ5_0, i: usize) -> (u8, u64) {
    let half = QK8_0 / 2;
    let byte = blk.qs[i % half];
    let low = if i < half { byte & 0x0F } else { byte >> 4 };
    (low, ((u32::from_le_bytes(blk.qh) >> i) & 1) as u64)
}

pub(crate) fn pack_q5_0(blocks: &[BlockQ5_0], n: usize, k: usize) -> PackedX86 {
    use rayon::prelude::*;
    let row_blocks = k / QK8_0;
    let kb = superblocks(k) * Q8_0_PER_SUPERBLOCK;
    // past the row a zero scale makes any value a zero weight
    let zero = || TileQ5_0 {
        d: [f16::ZERO; TILE_N],
        qs: [0; QK8_0 / 8 * TILE_N * 4],
        qh: [0; QK8_0 / 4],
    };
    let mut out: Vec<TileQ5_0> = (0..n / TILE_N * kb).map(|_| zero()).collect();
    out.par_chunks_mut(kb).enumerate().for_each(|(t, tiles)| {
        for (b, tile) in tiles[..row_blocks].iter_mut().enumerate() {
            for r in 0..TILE_N {
                let blk = &blocks[(t * TILE_N + r) * row_blocks + b];
                tile.d[r] = blk.d;
                for g in 0..QK8_0 / 8 {
                    for j in 0..4 {
                        let (lo, lo_bit) = q5_0_value(blk, 8 * g + j);
                        let (hi, hi_bit) = q5_0_value(blk, 8 * g + j + 4);
                        tile.qs[(g * TILE_N + r) * 4 + j] = lo | hi << 4;
                        tile.qh[2 * g] |= lo_bit << (4 * r + j);
                        tile.qh[2 * g + 1] |= hi_bit << (4 * r + j);
                    }
                }
            }
        }
    });
    PackedX86::Q5_0(out)
}

// ggml's 6-bit scale/min unpack for q4k/q5k superblocks.
fn get_scale_min_k4(j: usize, scales: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

// Every subblock's scale and min as `get_scale_min_k4` unpacks them, one a byte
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

// Value `v`'s low two bits: each 128 values are 32 bytes, 32 values to a bit pair
fn two_bits(qs: &[u8; QK_K / 4], v: usize) -> u8 {
    qs[v / 128 * 32 + v % 32] >> (2 * (v % 128 / 32)) & 3
}

// ggml's sixteen 6-bit scales, stored +32: the low nibbles in eight bytes, then the top bit pairs in four
pub(crate) fn q3k_scales(scales: &[u8; 12]) -> [i8; QK_K / 16] {
    std::array::from_fn(|j| {
        let low = scales[j % 8] >> (4 * (j / 8)) & 0x0F;
        let high = scales[8 + j % 4] >> (2 * (j / 4)) & 3;
        (low | high << 4) as i8 - 32
    })
}

fn pack_q2k(storage: &dyn QuantizedType, n: usize, k: usize) -> PackedX86 {
    use rayon::prelude::*;
    let blocks = blocks::<BlockQ2K>(storage);
    let kb = superblocks(k);
    let tile = |i: usize| {
        let (t, b) = (i / kb, i % kb);
        let mut tile = TileQ2K {
            d: [0.0; TILE_N],
            dmin: [0.0; TILE_N],
            scales: [[0; TILE_N]; QK_K / 16],
            qs: [0; QK_K / 16 * TILE_N * 4],
        };
        for r in 0..TILE_N {
            let blk = &blocks[(t * TILE_N + r) * kb + b];
            tile.d[r] = blk.d.to_f32();
            tile.dmin[r] = blk.dmin.to_f32();
            for (scales, &scale) in tile.scales.iter_mut().zip(&blk.scales) {
                scales[r] = scale;
            }
            for v in 0..QK_K {
                let (plane, at) = (v % 16 / 4, v % 4);
                tile.qs[(v / 16 * TILE_N + r) * 4 + at] |= two_bits(&blk.qs, v) << (2 * plane);
            }
        }
        tile
    };
    PackedX86::Q2K((0..n / TILE_N * kb).into_par_iter().map(tile).collect())
}

fn pack_q3k(storage: &dyn QuantizedType, n: usize, k: usize) -> PackedX86 {
    use rayon::prelude::*;
    let blocks = blocks::<BlockQ3K>(storage);
    let kb = superblocks(k);
    let tile = |i: usize| {
        let (t, b) = (i / kb, i % kb);
        let mut tile = TileQ3K {
            d: [0.0; TILE_N],
            scales: [[0; TILE_N]; QK_K / 16],
            qs: [0; QK_K / 16 * TILE_N * 4],
            qh: [0; QK_K / 4],
        };
        for r in 0..TILE_N {
            let blk = &blocks[(t * TILE_N + r) * kb + b];
            tile.d[r] = blk.d.to_f32();
            for (scales, scale) in tile.scales.iter_mut().zip(q3k_scales(&blk.scales)) {
                scales[r] = scale;
            }
            for v in 0..QK_K {
                let (plane, at) = (v % 16 / 4, v % 4);
                tile.qs[(v / 16 * TILE_N + r) * 4 + at] |= two_bits(&blk.qs, v) << (2 * plane);
                let third = (blk.hmask[v % 32] >> (v / 32) & 1) as u64;
                tile.qh[v / 4] |= third << (4 * r + at);
            }
        }
        tile
    };
    PackedX86::Q3K((0..n / TILE_N * kb).into_par_iter().map(tile).collect())
}

pub(crate) fn pack_q4k(storage: &dyn QuantizedType, n: usize, k: usize) -> PackedX86 {
    let blocks = blocks::<BlockQ4K>(storage);
    let kb = superblocks(k);
    let n_tiles = n / TILE_N;
    let mut out: Vec<TileQ4K> = Vec::with_capacity(n_tiles * kb);
    for t in 0..n_tiles {
        for b in 0..kb {
            let mut tile = TileQ4K {
                scales: [[0.0; TILE_N]; 8],
                mins: [[0.0; TILE_N]; 8],
                qs: [0; QK_K / 8 * TILE_N * 4],
            };
            for r in 0..TILE_N {
                let blk = &blocks[(t * TILE_N + r) * kb + b];
                let d = blk.d.to_f32();
                let dmin = blk.dmin.to_f32();
                for sub in 0..8 {
                    let (sc, mn) = get_scale_min_k4(sub, &blk.scales);
                    tile.scales[sub][r] = d * sc as f32;
                    tile.mins[sub][r] = dmin * mn as f32;
                }
                // q4k qs: 32-byte chunks c hold values [c*64, c*64+32) in the low nibbles
                // and [c*64+32, c*64+64) in the high nibbles
                let mut vals = [0u8; QK_K];
                for c in 0..4 {
                    for j in 0..32 {
                        let byte = blk.qs[c * 32 + j];
                        vals[c * 64 + j] = byte & 0x0F;
                        vals[c * 64 + 32 + j] = byte >> 4;
                    }
                }
                for g in 0..QK_K / 8 {
                    for j in 0..4 {
                        tile.qs[(g * TILE_N + r) * 4 + j] =
                            vals[g * 8 + j] | (vals[g * 8 + j + 4] << 4);
                    }
                }
            }
            out.push(tile);
        }
    }
    PackedX86::Q4K(out)
}

pub(crate) fn pack_q5k(storage: &dyn QuantizedType, n: usize, k: usize) -> PackedX86 {
    use rayon::prelude::*;
    let blocks = blocks::<BlockQ5K>(storage);
    let kb = superblocks(k);
    let tile = |i: usize| {
        let (t, b) = (i / kb, i % kb);
        let mut tile = TileQ5K {
            low: TileQ4K {
                scales: [[0.0; TILE_N]; 8],
                mins: [[0.0; TILE_N]; 8],
                qs: [0; QK_K / 8 * TILE_N * 4],
            },
            qh: [0; QK_K / 4],
        };
        for r in 0..TILE_N {
            let blk = &blocks[(t * TILE_N + r) * kb + b];
            let (d, dmin) = (blk.d.to_f32(), blk.dmin.to_f32());
            for sub in 0..8 {
                let (sc, mn) = get_scale_min_k4(sub, &blk.scales);
                tile.low.scales[sub][r] = d * sc as f32;
                tile.low.mins[sub][r] = dmin * mn as f32;
            }
            for v in 0..QK_K {
                // each 64 values are 32 bytes, low nibbles first, their fifth bits two bits further up each qh byte
                let (c, high, j) = (v / 64, v % 64 / 32, v % 32);
                let nibble = blk.qs[c * 32 + j] >> (4 * high) & 0x0F;
                let fifth = (blk.qh[j] >> (2 * c + high) & 1) as u64;
                let (g4, at) = (v / 4, v % 4);
                tile.low.qs[(g4 / 2 * TILE_N + r) * 4 + at] |= nibble << (4 * (g4 % 2));
                tile.qh[g4] |= fifth << (4 * r + at);
            }
        }
        tile
    };
    PackedX86::Q5K((0..n / TILE_N * kb).into_par_iter().map(tile).collect())
}

pub(crate) fn pack_q6k(storage: &dyn QuantizedType, n: usize, k: usize) -> PackedX86 {
    let blocks = blocks::<BlockQ6K>(storage);
    let kb = superblocks(k);
    let n_tiles = n / TILE_N;
    let mut out: Vec<TileQ6K> = Vec::with_capacity(n_tiles * kb);
    for t in 0..n_tiles {
        for b in 0..kb {
            let mut tile = TileQ6K {
                scales: [[0.0; TILE_N]; 16],
                qs: [0; QK_K / 4 * TILE_N * 4],
            };
            for r in 0..TILE_N {
                let blk = &blocks[(t * TILE_N + r) * kb + b];
                let d = blk.d.to_f32();
                for sub in 0..16 {
                    tile.scales[sub][r] = d * blk.scales[sub] as f32;
                }
                // q6k: ql 128 bytes (low 4 bits), qh 64 bytes (high 2 bits), in 128-value halves
                let mut vals = [0u8; QK_K];
                for h in 0..2 {
                    let ql = &blk.ql[h * 64..];
                    let qh = &blk.qh[h * 32..];
                    for j in 0..32 {
                        vals[h * 128 + j] = (ql[j] & 0x0F) | ((qh[j] & 3) << 4);
                        vals[h * 128 + j + 32] = (ql[j + 32] & 0x0F) | (((qh[j] >> 2) & 3) << 4);
                        vals[h * 128 + j + 64] = (ql[j] >> 4) | (((qh[j] >> 4) & 3) << 4);
                        vals[h * 128 + j + 96] = (ql[j + 32] >> 4) | (((qh[j] >> 6) & 3) << 4);
                    }
                }
                for g in 0..QK_K / 4 {
                    for j in 0..4 {
                        tile.qs[(g * TILE_N + r) * 4 + j] = vals[g * 4 + j];
                    }
                }
            }
            out.push(tile);
        }
    }
    PackedX86::Q6K(out)
}

pub(crate) fn pack_q8_0(storage: &dyn QuantizedType, n: usize, k: usize) -> PackedX86 {
    let blocks = blocks::<BlockQ8_0>(storage);
    // the row's blocks, then zero-scale ones up to a whole superblock (+128 is a zero weight)
    let row_blocks = k / QK8_0;
    let kb = superblocks(k) * Q8_0_PER_SUPERBLOCK;
    let n_tiles = n / TILE_N;
    let mut out: Vec<TileQ8_0> = Vec::with_capacity(n_tiles * kb);
    for t in 0..n_tiles {
        for b in 0..kb {
            let mut tile = TileQ8_0 {
                d: [f16::ZERO; TILE_N],
                qs: [0; QK8_0 * TILE_N],
            };
            if b >= row_blocks {
                tile.qs.fill(128);
                out.push(tile);
                continue;
            }
            for r in 0..TILE_N {
                let blk = &blocks[(t * TILE_N + r) * row_blocks + b];
                tile.d[r] = blk.d;
                for g in 0..QK8_0 / 4 {
                    for j in 0..4 {
                        tile.qs[(g * TILE_N + r) * 4 + j] = (blk.qs[g * 4 + j] as i16 + 128) as u8;
                    }
                }
            }
            out.push(tile);
        }
    }
    PackedX86::Q8_0(out)
}

#[cfg(target_arch = "x86_64")]
/// A CPU q5_0 matrix held as its tiles alone (the same bytes as its blocks), which every shape `select` takes;
/// whatever reads it as blocks gets them rebuilt.
pub(crate) struct TiledQ5_0 {
    tiles: PackedX86,
    n: usize,
    k: usize,
}

#[cfg(target_arch = "x86_64")]
/// A CPU 2-D q5_0 storage the tiles serve swapped for them, so the blocks' memory goes.
pub(crate) fn tile_cpu_storage(storage: super::QStorage, shape: &crate::Shape) -> super::QStorage {
    let super::QStorage::Cpu(blocks) = &storage else {
        return storage;
    };
    let Ok((n, k)) = shape.dims2() else {
        return storage;
    };
    if blocks.dtype() != super::GgmlDType::Q5_0
        || blocks.x86_tiles().is_some()
        || !select(super::GgmlDType::Q5_0, 1, n, k)
    {
        return storage;
    }
    let tiles = pack_q5_0(self::blocks::<BlockQ5_0>(blocks.as_ref()), n, k);
    super::QStorage::Cpu(Box::new(TiledQ5_0 { tiles, n, k }))
}

#[cfg(target_arch = "x86_64")]
impl TiledQ5_0 {
    fn tiles(&self) -> &[TileQ5_0] {
        match &self.tiles {
            PackedX86::Q5_0(tiles) => tiles,
            _ => unreachable!("built from q5_0 blocks"),
        }
    }

    fn row_blocks(&self) -> usize {
        self.k / QK8_0
    }

    // row `row`'s blocks, rebuilt from its tiles
    fn row(&self, row: usize, out: &mut [BlockQ5_0]) {
        let padded = superblocks(self.k) * Q8_0_PER_SUPERBLOCK;
        let r = row % TILE_N;
        let tiles = &self.tiles()[row / TILE_N * padded..];
        for (blk, tile) in out.iter_mut().zip(tiles) {
            blk.d = tile.d[r];
            blk.qs = [0; QK8_0 / 2];
            let mut qh = 0u32;
            for g in 0..QK8_0 / 8 {
                for j in 0..4 {
                    let byte = tile.qs[(g * TILE_N + r) * 4 + j];
                    for (i, nibble, g4) in [
                        (8 * g + j, byte & 0x0F, 2 * g),
                        (8 * g + j + 4, byte >> 4, 2 * g + 1),
                    ] {
                        blk.qs[i % (QK8_0 / 2)] |= if i < QK8_0 / 2 { nibble } else { nibble << 4 };
                        qh |= (((tile.qh[g4] >> (4 * r + j)) & 1) as u32) << i;
                    }
                }
            }
            blk.qh = qh.to_le_bytes();
        }
    }

    fn blocks(&self) -> Vec<BlockQ5_0> {
        let row_blocks = self.row_blocks();
        let mut out = vec![BlockQ5_0::zeros(); self.n * row_blocks];
        for (row, blocks) in out.chunks_mut(row_blocks).enumerate() {
            self.row(row, blocks);
        }
        out
    }

    fn requantize(&mut self, quantize: impl FnOnce(&mut Vec<BlockQ5_0>)) {
        let mut blocks = vec![BlockQ5_0::zeros(); self.n * self.row_blocks()];
        quantize(&mut blocks);
        self.tiles = pack_q5_0(&blocks, self.n, self.k);
    }
}

#[cfg(target_arch = "x86_64")]
impl QuantizedType for TiledQ5_0 {
    fn dtype(&self) -> super::GgmlDType {
        super::GgmlDType::Q5_0
    }

    fn matmul_t(
        &self,
        (m, k, n): (usize, usize, usize),
        lhs: &[f32],
        dst: &mut [f32],
    ) -> crate::Result<()> {
        let lhs_q = quantize_lhs(lhs, m, k);
        matmul_tiles(&self.tiles, &lhs_q, m, k, n, dst);
        Ok(())
    }

    fn matmul_t_f16(
        &self,
        mkn: (usize, usize, usize),
        lhs: &[f16],
        dst: &mut [f16],
    ) -> crate::Result<()> {
        super::k_quants::matmul_f16(mkn, lhs, &self.blocks(), dst)
    }

    fn embedding(
        &self,
        ids: &[u32],
        rows: usize,
        hidden: usize,
    ) -> crate::Result<crate::CpuStorage> {
        if rows != self.n || hidden != self.k {
            crate::bail!(
                "q5_0 tiles of {}x{} looked up as {rows}x{hidden}",
                self.n,
                self.k
            )
        }
        let mut blocks = vec![BlockQ5_0::zeros(); self.row_blocks()];
        let mut out = vec![0f32; ids.len() * hidden];
        for (&id, dst) in ids.iter().zip(out.chunks_mut(hidden)) {
            if id as usize >= rows {
                crate::bail!("embedding id {id} is out of range for {rows} rows")
            }
            self.row(id as usize, &mut blocks);
            BlockQ5_0::to_float(&blocks, dst);
        }
        Ok(crate::CpuStorage::F32(out))
    }

    fn dequantize(&self, elem_count: usize) -> crate::Result<crate::CpuStorage> {
        let mut ys = vec![0f32; elem_count];
        BlockQ5_0::to_float(&self.blocks(), &mut ys);
        Ok(crate::CpuStorage::F32(ys))
    }

    fn storage_size_in_bytes(&self) -> usize {
        self.n * self.row_blocks() * std::mem::size_of::<BlockQ5_0>()
    }

    fn as_ptr(&self) -> *const u8 {
        unreachable!("tiled q5_0 has no block bytes in place; read data()")
    }

    fn block_size(&self) -> usize {
        QK8_0
    }

    fn from_float(&mut self, xs: &[f32]) {
        self.requantize(|blocks| QuantizedType::from_float(blocks, xs));
    }

    fn from_float_imatrix(&mut self, xs: &[f32], imatrix_weights: &[f32], n_per_row: usize) {
        self.requantize(|blocks| {
            QuantizedType::from_float_imatrix(blocks, xs, imatrix_weights, n_per_row)
        });
    }

    fn size(&self) -> usize {
        self.storage_size_in_bytes()
    }

    fn data(&self) -> std::borrow::Cow<'_, [u8]> {
        let blocks = self.blocks();
        let bytes = unsafe {
            std::slice::from_raw_parts(blocks.as_ptr() as *const u8, self.storage_size_in_bytes())
        };
        std::borrow::Cow::Owned(bytes.to_vec())
    }

    fn x86_tiles(&self) -> Option<&PackedX86> {
        Some(&self.tiles)
    }
}

#[cfg(target_arch = "x86_64")]
mod kernels {
    use super::*;
    use core::arch::x86_64::*;

    // acc[m][16] f32 for up to MT activation rows against one 16-row weight tile
    pub(crate) const MAX_MT: usize = 4;

    #[inline(always)]
    unsafe fn bcast4(act: &[i8], off: usize) -> __m512i {
        unsafe { _mm512_set1_epi32(std::ptr::read_unaligned(act.as_ptr().add(off) as *const i32)) }
    }

    // q4k: one superblock tile against `mt` q8k activation blocks. Subblocks are
    // processed in pairs with independent integer accumulators to break the dpbusd
    // latency chain when mt is small (decode gemv).
    #[target_feature(enable = "avx512f,avx512vnni,avx512bw")]
    pub(crate) unsafe fn q4k_tile(tile: &TileQ4K, acts: &[&ActQ8_0], acc: &mut [[__m512; 1]]) {
        unsafe {
            let mask = _mm512_set1_epi8(0x0F_u8 as i8);
            for sub2 in 0..4 {
                let sa = sub2 * 2;
                let sb = sa + 1;
                let mut isum_a = [_mm512_setzero_si512(); MAX_MT];
                let mut isum_b = [_mm512_setzero_si512(); MAX_MT];
                for g4 in 0..4 {
                    let ga = sa * 4 + g4;
                    let gb = sb * 4 + g4;
                    let wa = _mm512_loadu_si512(tile.qs.as_ptr().add(ga * TILE_N * 4) as *const _);
                    let wb = _mm512_loadu_si512(tile.qs.as_ptr().add(gb * TILE_N * 4) as *const _);
                    let lo_a = _mm512_and_si512(wa, mask);
                    let hi_a = _mm512_and_si512(_mm512_srli_epi16(wa, 4), mask);
                    let lo_b = _mm512_and_si512(wb, mask);
                    let hi_b = _mm512_and_si512(_mm512_srli_epi16(wb, 4), mask);
                    for (m, act) in acts.iter().enumerate() {
                        isum_a[m] =
                            _mm512_dpbusd_epi32(isum_a[m], lo_a, bcast4(&act.qs, sa * 32 + g4 * 8));
                        isum_a[m] = _mm512_dpbusd_epi32(
                            isum_a[m],
                            hi_a,
                            bcast4(&act.qs, sa * 32 + g4 * 8 + 4),
                        );
                        isum_b[m] =
                            _mm512_dpbusd_epi32(isum_b[m], lo_b, bcast4(&act.qs, sb * 32 + g4 * 8));
                        isum_b[m] = _mm512_dpbusd_epi32(
                            isum_b[m],
                            hi_b,
                            bcast4(&act.qs, sb * 32 + g4 * 8 + 4),
                        );
                    }
                }
                for (sub, isum) in [(sa, &isum_a), (sb, &isum_b)] {
                    let scale = _mm512_loadu_ps(tile.scales[sub].as_ptr());
                    let min = _mm512_loadu_ps(tile.mins[sub].as_ptr());
                    for (m, act) in acts.iter().enumerate() {
                        let dall = act.d[sub];
                        let f = _mm512_cvtepi32_ps(isum[m]);
                        acc[m][0] = _mm512_fmadd_ps(
                            f,
                            _mm512_mul_ps(scale, _mm512_set1_ps(dall)),
                            acc[m][0],
                        );
                        let bsum = act.sums[sub] as f32;
                        acc[m][0] = _mm512_fnmadd_ps(min, _mm512_set1_ps(dall * bsum), acc[m][0]);
                    }
                }
            }
        }
    }

    // A 16-value subblock's sums times its scales. Both fit 16 bits, and madd is cheaper than mullo; the scale's upper
    // half is cleared, since a negative sum's is -1
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn scaled(sums: __m512i, scales: __m512i) -> __m512i {
        _mm512_madd_epi16(sums, _mm512_and_si512(scales, _mm512_set1_epi32(0xFFFF)))
    }

    #[target_feature(enable = "avx512f,avx512vnni,avx512bw")]
    pub(crate) unsafe fn q2k_tile(tile: &TileQ2K, acts: &[&ActQ8_0], acc: &mut [[__m512; 1]]) {
        unsafe {
            let pair = _mm512_set1_epi8(3);
            let nibble = _mm512_set1_epi32(0x0F);
            let d = _mm512_loadu_ps(tile.d.as_ptr());
            let dmin = _mm512_loadu_ps(tile.dmin.as_ptr());
            for sub32 in 0..8 {
                let mut total = [_mm512_setzero_si512(); MAX_MT];
                let mut mins = [_mm512_setzero_si512(); MAX_MT];
                for sub in 2 * sub32..2 * sub32 + 2 {
                    let packed =
                        _mm512_loadu_si512(tile.qs.as_ptr().add(sub * TILE_N * 4) as *const _);
                    let planes = [
                        _mm512_and_si512(packed, pair),
                        _mm512_and_si512(_mm512_srli_epi16(packed, 2), pair),
                        _mm512_and_si512(_mm512_srli_epi16(packed, 4), pair),
                        _mm512_and_si512(_mm512_srli_epi16(packed, 6), pair),
                    ];
                    let both = _mm_loadu_si128(tile.scales[sub].as_ptr() as *const _);
                    let both = _mm512_cvtepu8_epi32(both);
                    let scale = _mm512_and_si512(both, nibble);
                    let min = _mm512_srli_epi32(both, 4);
                    for (m, act) in acts.iter().enumerate() {
                        let mut isum = _mm512_setzero_si512();
                        for (p, &w) in planes.iter().enumerate() {
                            isum = _mm512_dpbusd_epi32(isum, w, bcast4(&act.qs, sub * 16 + p * 4));
                        }
                        total[m] = _mm512_add_epi32(total[m], scaled(isum, scale));
                        let sum = _mm512_set1_epi32(act.half_sums[sub]);
                        mins[m] = _mm512_add_epi32(mins[m], scaled(sum, min));
                    }
                }
                for (m, act) in acts.iter().enumerate() {
                    let act_d = _mm512_set1_ps(act.d[sub32]);
                    let total = _mm512_cvtepi32_ps(total[m]);
                    let mins = _mm512_cvtepi32_ps(mins[m]);
                    acc[m][0] = _mm512_fmadd_ps(total, _mm512_mul_ps(d, act_d), acc[m][0]);
                    acc[m][0] = _mm512_fnmadd_ps(mins, _mm512_mul_ps(dmin, act_d), acc[m][0]);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512vnni,avx512bw")]
    pub(crate) unsafe fn q3k_tile(tile: &TileQ3K, acts: &[&ActQ8_0], acc: &mut [[__m512; 1]]) {
        unsafe {
            let pair = _mm512_set1_epi8(3);
            let third = _mm512_set1_epi8(4);
            let d = _mm512_loadu_ps(tile.d.as_ptr());
            for sub32 in 0..8 {
                let mut total = [_mm512_setzero_si512(); MAX_MT];
                for sub in 2 * sub32..2 * sub32 + 2 {
                    let packed =
                        _mm512_loadu_si512(tile.qs.as_ptr().add(sub * TILE_N * 4) as *const _);
                    let mut planes = [
                        _mm512_and_si512(packed, pair),
                        _mm512_and_si512(_mm512_srli_epi16(packed, 2), pair),
                        _mm512_and_si512(_mm512_srli_epi16(packed, 4), pair),
                        _mm512_and_si512(_mm512_srli_epi16(packed, 6), pair),
                    ];
                    for (p, w) in planes.iter_mut().enumerate() {
                        *w = _mm512_mask_add_epi8(*w, tile.qh[sub * 4 + p], *w, third);
                    }
                    let scale = _mm_loadu_si128(tile.scales[sub].as_ptr() as *const _);
                    let scale = _mm512_cvtepi8_epi32(scale);
                    for (m, act) in acts.iter().enumerate() {
                        let mut isum = _mm512_set1_epi32(-4 * act.half_sums[sub]);
                        for (p, &w) in planes.iter().enumerate() {
                            isum = _mm512_dpbusd_epi32(isum, w, bcast4(&act.qs, sub * 16 + p * 4));
                        }
                        total[m] = _mm512_add_epi32(total[m], scaled(isum, scale));
                    }
                }
                for (m, act) in acts.iter().enumerate() {
                    let scale = _mm512_mul_ps(d, _mm512_set1_ps(act.d[sub32]));
                    acc[m][0] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(total[m]), scale, acc[m][0]);
                }
            }
        }
    }

    // q5k: q4k with a fifth bit; prompt rows only, so one accumulator a subblock keeps dpbusd busy
    #[target_feature(enable = "avx512f,avx512vnni,avx512bw")]
    pub(crate) unsafe fn q5k_tile(tile: &TileQ5K, acts: &[&ActQ8_0], acc: &mut [[__m512; 1]]) {
        unsafe {
            let low = _mm512_set1_epi8(0x0F);
            let fifth = _mm512_set1_epi8(0x10);
            for sub in 0..8 {
                let mut isum = [_mm512_setzero_si512(); MAX_MT];
                for g in sub * 4..sub * 4 + 4 {
                    let packed =
                        _mm512_loadu_si512(tile.low.qs.as_ptr().add(g * TILE_N * 4) as *const _);
                    let nibbles = [
                        _mm512_and_si512(packed, low),
                        _mm512_and_si512(_mm512_srli_epi16(packed, 4), low),
                    ];
                    for (h, nibble) in nibbles.into_iter().enumerate() {
                        let g4 = 2 * g + h;
                        let w = _mm512_mask_add_epi8(nibble, tile.qh[g4], nibble, fifth);
                        for (m, act) in acts.iter().enumerate() {
                            isum[m] = _mm512_dpbusd_epi32(isum[m], w, bcast4(&act.qs, g4 * 4));
                        }
                    }
                }
                let scale = _mm512_loadu_ps(tile.low.scales[sub].as_ptr());
                let min = _mm512_loadu_ps(tile.low.mins[sub].as_ptr());
                for (m, act) in acts.iter().enumerate() {
                    let f = _mm512_cvtepi32_ps(isum[m]);
                    let scale = _mm512_mul_ps(scale, _mm512_set1_ps(act.d[sub]));
                    let sum = _mm512_set1_ps(act.d[sub] * act.sums[sub] as f32);
                    acc[m][0] = _mm512_fmadd_ps(f, scale, acc[m][0]);
                    acc[m][0] = _mm512_fnmadd_ps(min, sum, acc[m][0]);
                }
            }
        }
    }

    // q6k: values are v-32; vpdpbusd on raw u6 then subtract 32 * bsum per 16-value subblock.
    #[target_feature(enable = "avx512f,avx512vnni,avx512bw")]
    pub(crate) unsafe fn q6k_tile(tile: &TileQ6K, acts: &[&ActQ8_0], acc: &mut [[__m512; 1]]) {
        unsafe {
            for sub in 0..16 {
                let mut isum = [_mm512_setzero_si512(); MAX_MT];
                // subblock = 16 k-values = 4 k4-groups
                for g4 in 0..4 {
                    let g = sub * 4 + g4;
                    let w = _mm512_loadu_si512(tile.qs.as_ptr().add(g * TILE_N * 4) as *const _);
                    for (m, act) in acts.iter().enumerate() {
                        let a = bcast4(&act.qs, sub * 16 + g4 * 4);
                        isum[m] = _mm512_dpbusd_epi32(isum[m], w, a);
                    }
                }
                let scale = _mm512_loadu_ps(tile.scales[sub].as_ptr());
                for (m, act) in acts.iter().enumerate() {
                    let dall = act.d[sub / 2];
                    let bsum = act.half_sums[sub] as f32;
                    let f = _mm512_sub_ps(_mm512_cvtepi32_ps(isum[m]), _mm512_set1_ps(32.0 * bsum));
                    acc[m][0] =
                        _mm512_fmadd_ps(f, _mm512_mul_ps(scale, _mm512_set1_ps(dall)), acc[m][0]);
                }
            }
        }
    }

    // q8_0 (+128 offset weights), two 32-value block groups per call with independent
    // integer accumulators so the dpbusd latency chain never serializes at small m.
    #[target_feature(enable = "avx512f,avx512vnni,avx512bw")]
    pub(crate) unsafe fn q5_0_tile(
        t: &TileQ5_0,
        acts: &[&ActQ8_0],
        sub32: usize,
        acc: &mut [[__m512; 1]],
    ) {
        unsafe {
            let low = _mm512_set1_epi8(0x0F);
            let fifth = _mm512_set1_epi8(0x10);
            let mut isum = [_mm512_setzero_si512(); MAX_MT];
            for g in 0..QK8_0 / 8 {
                let packed = _mm512_loadu_si512(t.qs.as_ptr().add(g * TILE_N * 4) as *const _);
                let nibbles = [
                    _mm512_and_si512(packed, low),
                    _mm512_and_si512(_mm512_srli_epi16(packed, 4), low),
                ];
                for (h, nibble) in nibbles.into_iter().enumerate() {
                    let g4 = 2 * g + h;
                    let w = _mm512_mask_add_epi8(nibble, t.qh[g4], nibble, fifth);
                    for (m, act) in acts.iter().enumerate() {
                        isum[m] =
                            _mm512_dpbusd_epi32(isum[m], w, bcast4(&act.qs, sub32 * 32 + g4 * 4));
                    }
                }
            }
            let dw = _mm512_cvtph_ps(_mm256_loadu_si256(t.d.as_ptr() as *const _));
            for (m, act) in acts.iter().enumerate() {
                let f = _mm512_sub_ps(
                    _mm512_cvtepi32_ps(isum[m]),
                    _mm512_set1_ps(16.0 * act.sums[sub32] as f32),
                );
                acc[m][0] = _mm512_fmadd_ps(
                    f,
                    _mm512_mul_ps(dw, _mm512_set1_ps(act.d[sub32])),
                    acc[m][0],
                );
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512vnni,avx512bw")]
    pub(crate) unsafe fn q8_0_tile2(
        t0: &TileQ8_0,
        t1: &TileQ8_0,
        acts: &[&ActQ8_0],
        sub32: usize,
        acc: &mut [[__m512; 1]],
    ) {
        unsafe {
            let mut isum_a = [_mm512_setzero_si512(); MAX_MT];
            let mut isum_b = [_mm512_setzero_si512(); MAX_MT];
            for g4 in 0..8 {
                let wa = _mm512_loadu_si512(t0.qs.as_ptr().add(g4 * TILE_N * 4) as *const _);
                let wb = _mm512_loadu_si512(t1.qs.as_ptr().add(g4 * TILE_N * 4) as *const _);
                for (m, act) in acts.iter().enumerate() {
                    isum_a[m] =
                        _mm512_dpbusd_epi32(isum_a[m], wa, bcast4(&act.qs, sub32 * 32 + g4 * 4));
                    isum_b[m] = _mm512_dpbusd_epi32(
                        isum_b[m],
                        wb,
                        bcast4(&act.qs, (sub32 + 1) * 32 + g4 * 4),
                    );
                }
            }
            for (blk, isum, tile) in [(sub32, &isum_a, t0), (sub32 + 1, &isum_b, t1)] {
                let dw = _mm512_cvtph_ps(_mm256_loadu_si256(tile.d.as_ptr() as *const _));
                for (m, act) in acts.iter().enumerate() {
                    let bsum = act.sums[blk] as f32;
                    let f =
                        _mm512_sub_ps(_mm512_cvtepi32_ps(isum[m]), _mm512_set1_ps(128.0 * bsum));
                    acc[m][0] = _mm512_fmadd_ps(
                        f,
                        _mm512_mul_ps(dw, _mm512_set1_ps(act.d[blk])),
                        acc[m][0],
                    );
                }
            }
        }
    }

    // One q5k row from its blocks, 64 values a step: each holds two subblocks, 8 of dpbusd's lanes apiece
    #[target_feature(enable = "avx512f,avx512vnni,avx512bw")]
    pub(crate) unsafe fn q5k_row(row: &[BlockQ5K], acts: &[ActQ8_0]) -> f32 {
        unsafe {
            let low = _mm512_set1_epi8(0x0F);
            let fifth = _mm512_set1_epi8(0x10);
            let nibble_shift = _mm512_inserti64x4(_mm512_setzero_si512(), _mm256_set1_epi16(4), 1);
            // four sums, so no fmadd waits on the last
            let mut acc = [_mm512_setzero_ps(); 4];
            let mut mins = _mm256_setzero_ps();
            for (blk, act) in row.iter().zip(acts) {
                let (scales, min) = super::super::avx::q5k_scales_mins(blk, act);
                let sums = _mm256_loadu_si256(act.sums.as_ptr() as *const _);
                mins = _mm256_fmadd_ps(min, _mm256_cvtepi32_ps(sums), mins);
                let qh = _mm512_broadcast_i64x4(_mm256_loadu_si256(blk.qh.as_ptr() as *const _));
                for c in 0..4 {
                    let bytes = _mm256_loadu_si256(blk.qs.as_ptr().add(c * 32) as *const _);
                    let nibbles = _mm512_and_si512(
                        _mm512_srlv_epi16(_mm512_broadcast_i64x4(bytes), nibble_shift),
                        low,
                    );
                    let bits = _mm512_inserti64x4(
                        _mm512_set1_epi8((1u8 << (2 * c)) as i8),
                        _mm256_set1_epi8((2u8 << (2 * c)) as i8),
                        1,
                    );
                    let q5 = _mm512_mask_add_epi8(
                        nibbles,
                        _mm512_test_epi8_mask(qh, bits),
                        nibbles,
                        fifth,
                    );
                    let q8 = _mm512_loadu_si512(act.qs.as_ptr().add(c * 64) as *const _);
                    let sum = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q5, q8);
                    let scale = _mm512_mask_blend_ps(
                        0xFF00,
                        _mm512_set1_ps(scales[2 * c]),
                        _mm512_set1_ps(scales[2 * c + 1]),
                    );
                    acc[c] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum), scale, acc[c]);
                }
            }
            _mm512_reduce_add_ps(_mm512_add_ps(
                _mm512_add_ps(acc[0], acc[1]),
                _mm512_add_ps(acc[2], acc[3]),
            )) - super::super::avx::hsum_float_8(mins)
        }
    }

    // One q6k row from its blocks, 64 values a step: each holds four subblocks, 4 of dpbusd's lanes apiece
    #[target_feature(enable = "avx512f,avx512vnni,avx512bw")]
    pub(crate) unsafe fn q6k_row(row: &[BlockQ6K], acts: &[ActQ8_0]) -> f32 {
        unsafe {
            let low = _mm512_set1_epi8(0x0F);
            let high = _mm512_set1_epi8(0x30);
            let twice = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
            let lanes = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
            // each 64's top two bits, moved to bits 4 and 5
            let up = _mm512_inserti64x4(_mm512_set1_epi16(4), _mm256_set1_epi16(2), 1);
            let down = _mm512_inserti64x4(_mm512_setzero_si512(), _mm256_set1_epi16(2), 1);
            let mut acc = [_mm512_setzero_ps(); 4];
            let mut offsets = _mm512_setzero_ps();
            for (blk, act) in row.iter().zip(acts) {
                let act_d = _mm512_castps256_ps512(_mm256_loadu_ps(act.d.as_ptr()));
                let scales = _mm_loadu_si128(blk.scales.as_ptr() as *const _);
                let scales = _mm512_mul_ps(
                    _mm512_mul_ps(
                        _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(scales)),
                        _mm512_permutexvar_ps(twice, act_d),
                    ),
                    _mm512_set1_ps(blk.d.to_f32()),
                );
                let sums = _mm512_loadu_si512(act.half_sums.as_ptr() as *const _);
                offsets = _mm512_fmadd_ps(scales, _mm512_cvtepi32_ps(sums), offsets);
                for half in 0..2 {
                    let ql = _mm512_loadu_si512(blk.ql.as_ptr().add(half * 64) as *const _);
                    let qh = _mm256_loadu_si256(blk.qh.as_ptr().add(half * 32) as *const _);
                    let qh = _mm512_broadcast_i64x4(qh);
                    let quants = [
                        (ql, _mm512_sllv_epi16(qh, up)),
                        (_mm512_srli_epi16(ql, 4), _mm512_srlv_epi16(qh, down)),
                    ];
                    for (j, (lo, hi)) in quants.into_iter().enumerate() {
                        let c = 2 * half + j;
                        let q6 =
                            _mm512_or_si512(_mm512_and_si512(lo, low), _mm512_and_si512(hi, high));
                        let q8 = _mm512_loadu_si512(act.qs.as_ptr().add(c * 64) as *const _);
                        let sum = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q6, q8);
                        let at = _mm512_add_epi32(lanes, _mm512_set1_epi32(4 * c as i32));
                        acc[c] = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(sum),
                            _mm512_permutexvar_ps(at, scales),
                            acc[c],
                        );
                    }
                }
            }
            _mm512_reduce_add_ps(_mm512_add_ps(
                _mm512_add_ps(acc[0], acc[1]),
                _mm512_add_ps(acc[2], acc[3]),
            )) - 32.0 * _mm512_reduce_add_ps(offsets)
        }
    }
}

// Full matmul over the packed tiles: lhs is m rows already quantized,
// parallelized over (m-tiles x n-tiles) on the barrier pool by the caller's chunker.
// Per-unit bodies live in #[target_feature] fns so intrinsics inline under portable
// (target-cpu=generic) release builds; closures cannot carry the attribute.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni,avx512bw")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_unit_512(
    packed: &PackedX86,
    lhs_q: &[ActQ8_0],
    kb: usize,
    nt: usize,
    m0: usize,
    mt: usize,
    dst_ptr: *mut f32,
    n: usize,
) {
    unsafe {
        use core::arch::x86_64::*;
        let mut acc = [[_mm512_setzero_ps(); 1]; kernels::MAX_MT];
        for b in 0..kb {
            match packed {
                PackedX86::Q2K(tiles) => kernels::q2k_tile(
                    &tiles[nt * kb + b],
                    &act_rows(lhs_q, m0, mt, kb, b)[..mt],
                    &mut acc,
                ),
                PackedX86::Q3K(tiles) => kernels::q3k_tile(
                    &tiles[nt * kb + b],
                    &act_rows(lhs_q, m0, mt, kb, b)[..mt],
                    &mut acc,
                ),
                PackedX86::Q4K(tiles) => kernels::q4k_tile(
                    &tiles[nt * kb + b],
                    &act_rows(lhs_q, m0, mt, kb, b)[..mt],
                    &mut acc,
                ),
                PackedX86::Q5K(tiles) => kernels::q5k_tile(
                    &tiles[nt * kb + b],
                    &act_rows(lhs_q, m0, mt, kb, b)[..mt],
                    &mut acc,
                ),
                PackedX86::Q6K(tiles) => kernels::q6k_tile(
                    &tiles[nt * kb + b],
                    &act_rows(lhs_q, m0, mt, kb, b)[..mt],
                    &mut acc,
                ),
                PackedX86::Q5_0(tiles) => {
                    let acts = act_rows(lhs_q, m0, mt, kb, b);
                    for s in 0..Q8_0_PER_SUPERBLOCK {
                        let tile = &tiles[(nt * kb + b) * Q8_0_PER_SUPERBLOCK + s];
                        kernels::q5_0_tile(tile, &acts[..mt], s, &mut acc);
                    }
                }
                PackedX86::Q8_0(tiles) => {
                    let acts = act_rows(lhs_q, m0, mt, kb, b);
                    // q8_0 tiles cover 32 k-values each; 8 tiles per superblock
                    for s in (0..8).step_by(2) {
                        kernels::q8_0_tile2(
                            &tiles[nt * (kb * 8) + b * 8 + s],
                            &tiles[nt * (kb * 8) + b * 8 + s + 1],
                            &acts[..mt],
                            s,
                            &mut acc,
                        );
                    }
                }
            }
        }
        for (i, row) in acc[..mt].iter().enumerate() {
            _mm512_storeu_ps(dst_ptr.add((m0 + i) * n + nt * TILE_N), row[0]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_unit_256(
    packed: &PackedX86,
    lhs_q: &[ActQ8_0],
    kb: usize,
    nt: usize,
    m0: usize,
    mt: usize,
    dst_ptr: *mut f32,
    n: usize,
    vnni: bool,
) {
    unsafe {
        use core::arch::x86_64::*;
        let mut acc = [[_mm256_setzero_ps(); 2]; kernels::MAX_MT];
        for b in 0..kb {
            match packed {
                PackedX86::Q2K(tiles) => {
                    let (t, acts) = (&tiles[nt * kb + b], act_rows(lhs_q, m0, mt, kb, b));
                    if vnni {
                        kernels256::q2k_tile_avxvnni(t, &acts[..mt], &mut acc)
                    } else {
                        kernels256::q2k_tile_avx2(t, &acts[..mt], &mut acc)
                    }
                }
                PackedX86::Q3K(tiles) => {
                    let (t, acts) = (&tiles[nt * kb + b], act_rows(lhs_q, m0, mt, kb, b));
                    if vnni {
                        kernels256::q3k_tile_avxvnni(t, &acts[..mt], &mut acc)
                    } else {
                        kernels256::q3k_tile_avx2(t, &acts[..mt], &mut acc)
                    }
                }
                PackedX86::Q4K(tiles) => {
                    let (t, acts) = (&tiles[nt * kb + b], act_rows(lhs_q, m0, mt, kb, b));
                    if vnni {
                        kernels256::q4k_tile_avxvnni(t, &acts[..mt], &mut acc)
                    } else {
                        kernels256::q4k_tile_avx2(t, &acts[..mt], &mut acc)
                    }
                }
                PackedX86::Q5K(tiles) => {
                    let (t, acts) = (&tiles[nt * kb + b], act_rows(lhs_q, m0, mt, kb, b));
                    if vnni {
                        kernels256::q5k_tile_avxvnni(t, &acts[..mt], &mut acc)
                    } else {
                        kernels256::q5k_tile_avx2(t, &acts[..mt], &mut acc)
                    }
                }
                PackedX86::Q6K(tiles) => {
                    let (t, acts) = (&tiles[nt * kb + b], act_rows(lhs_q, m0, mt, kb, b));
                    if vnni {
                        kernels256::q6k_tile_avxvnni(t, &acts[..mt], &mut acc)
                    } else {
                        kernels256::q6k_tile_avx2(t, &acts[..mt], &mut acc)
                    }
                }
                PackedX86::Q5_0(tiles) => {
                    let acts = act_rows(lhs_q, m0, mt, kb, b);
                    for s in 0..Q8_0_PER_SUPERBLOCK {
                        let tile = &tiles[(nt * kb + b) * Q8_0_PER_SUPERBLOCK + s];
                        if vnni {
                            kernels256::q5_0_tile_avxvnni(tile, &acts[..mt], s, &mut acc);
                        } else {
                            kernels256::q5_0_tile_avx2(tile, &acts[..mt], s, &mut acc);
                        }
                    }
                }
                PackedX86::Q8_0(tiles) => {
                    let acts = act_rows(lhs_q, m0, mt, kb, b);
                    for s in (0..8).step_by(2) {
                        let (t0, t1) = (
                            &tiles[nt * (kb * 8) + b * 8 + s],
                            &tiles[nt * (kb * 8) + b * 8 + s + 1],
                        );
                        if vnni {
                            kernels256::q8_0_tile2_avxvnni(t0, t1, &acts[..mt], s, &mut acc);
                        } else {
                            kernels256::q8_0_tile2_avx2(t0, t1, &acts[..mt], s, &mut acc);
                        }
                    }
                }
            }
        }
        for (i, row) in acc[..mt].iter().enumerate() {
            _mm256_storeu_ps(dst_ptr.add((m0 + i) * n + nt * TILE_N), row[0]);
            _mm256_storeu_ps(dst_ptr.add((m0 + i) * n + nt * TILE_N + 8), row[1]);
        }
    }
}

pub(crate) fn matmul_tiles(
    packed: &PackedX86,
    lhs_q: &[ActQ8_0],
    m: usize,
    k: usize,
    n: usize,
    dst: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        let lv = level().expect("select() gated");
        let kb = superblocks(k);
        let n_tiles = n / TILE_N;
        let mt_step = kernels::MAX_MT;
        let dst_ptr = dst.as_mut_ptr() as usize;
        let total_units = n_tiles * m.div_ceil(mt_step);
        let m_units = m.div_ceil(mt_step);
        crate::utils::barrier_pool().execute_chunked(total_units, |range| {
            let dst_ptr = dst_ptr as *mut f32;
            for unit in range {
                let nt = unit / m_units;
                let m0 = (unit % m_units) * mt_step;
                let mt = (m - m0).min(mt_step);
                unsafe {
                    if lv == X86Level::Avx512Vnni {
                        matmul_unit_512(packed, lhs_q, kb, nt, m0, mt, dst_ptr, n);
                    } else {
                        matmul_unit_256(
                            packed,
                            lhs_q,
                            kb,
                            nt,
                            m0,
                            mt,
                            dst_ptr,
                            n,
                            lv == X86Level::AvxVnni,
                        );
                    }
                }
            }
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (packed, lhs_q, m, k, n, dst);
        unreachable!("x86 repack kernels on non-x86 arch");
    }
}

pub(crate) fn pack(
    dtype: super::GgmlDType,
    storage: &dyn QuantizedType,
    n: usize,
    k: usize,
) -> PackedX86 {
    use super::GgmlDType as D;
    match dtype {
        D::Q2K => pack_q2k(storage, n, k),
        D::Q3K => pack_q3k(storage, n, k),
        D::Q4K => pack_q4k(storage, n, k),
        D::Q5K => pack_q5k(storage, n, k),
        D::Q6K => pack_q6k(storage, n, k),
        D::Q5_0 => pack_q5_0(blocks::<BlockQ5_0>(storage), n, k),
        D::Q8_0 => pack_q8_0(storage, n, k),
        _ => unreachable!("select() gates dtypes"),
    }
}

// Output rows one parallel item of a compact matmul covers
const COMPACT_ROWS: usize = 8;

/// A q2k, q3k, q5k or q6k matmul straight from the weight's blocks, with the tiles' activations, where no tile runs: one
/// activation row, or an output count the tiles do not divide. False for other types, widths and CPUs.
pub(crate) fn matmul_compact(
    storage: &dyn QuantizedType,
    (m, k, n): (usize, usize, usize),
    lhs: &[f32],
    dst: &mut [f32],
) -> bool {
    use super::GgmlDType as D;
    let Some(level) = level() else {
        return false;
    };
    if k == 0 || !k.is_multiple_of(QK_K) {
        return false;
    }
    let wide = level == X86Level::Avx512Vnni;
    match storage.dtype() {
        D::Q2K => compact_rows(
            blocks::<BlockQ2K>(storage),
            (m, k, n),
            lhs,
            dst,
            |x, y| unsafe { super::avx::vec_dot_q2k_act32(x, y) },
        ),
        D::Q3K => compact_rows(
            blocks::<BlockQ3K>(storage),
            (m, k, n),
            lhs,
            dst,
            |x, y| unsafe { super::avx::vec_dot_q3k_act32(x, y) },
        ),
        D::Q5K => compact_rows(
            blocks::<BlockQ5K>(storage),
            (m, k, n),
            lhs,
            dst,
            |x, y| unsafe {
                if wide {
                    kernels::q5k_row(x, y)
                } else {
                    super::avx::vec_dot_q5k_act32(x, y)
                }
            },
        ),
        D::Q6K => compact_rows(
            blocks::<BlockQ6K>(storage),
            (m, k, n),
            lhs,
            dst,
            |x, y| unsafe {
                if wide {
                    kernels::q6k_row(x, y)
                } else {
                    super::avx::vec_dot_q6k_act32(x, y)
                }
            },
        ),
        _ => return false,
    }
    true
}

fn compact_rows<B: Sync>(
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

// Quantize lhs rows as the tiles read them, parallelizing only when there are multiple rows.
pub(crate) fn quantize_lhs(lhs: &[f32], m: usize, k: usize) -> Vec<ActQ8_0> {
    let kb = superblocks(k);
    let mut out = vec![ActQ8_0::ZERO; m * kb];
    // a row short of whole superblocks quantizes from a zero-padded copy
    let padded = |row: &[f32], dst: &mut [ActQ8_0]| {
        if row.len() == kb * QK_K {
            ActQ8_0::quantize_row(row, dst);
        } else {
            let mut full = row.to_vec();
            full.resize(kb * QK_K, 0.0);
            ActQ8_0::quantize_row(&full, dst);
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

// Fused multi-projection gemv: one lhs quantization and one barrier region across
// all projections sharing the same activations (qkv, gate/up). 512-bit only; the
// per-unit body reuses matmul_unit_512 so intrinsics inline in portable builds.
pub(crate) fn gemv_fused(
    parts: &[(&PackedX86, usize)],
    lhs_q: &[ActQ8_0],
    m: usize,
    k: usize,
    dsts: &mut [Vec<f32>],
) {
    #[cfg(target_arch = "x86_64")]
    {
        let kb = superblocks(k);
        let mt_step = kernels::MAX_MT;
        let m_units = m.div_ceil(mt_step);
        // (n, dst ptr, unit offset)
        let mut metas: Vec<(usize, usize, usize)> = Vec::with_capacity(parts.len());
        let mut total = 0usize;
        for (i, (_p, n)) in parts.iter().enumerate() {
            metas.push((*n, dsts[i].as_mut_ptr() as usize, total));
            total += (n / TILE_N) * m_units;
        }
        let parts_ref = parts;
        crate::utils::barrier_pool().execute_chunked(total, |range| {
            for unit in range {
                let pi = metas
                    .iter()
                    .rposition(|(_n, _d, off)| unit >= *off)
                    .unwrap();
                let (n, dst_ptr, off) = metas[pi];
                let local = unit - off;
                let nt = local / m_units;
                let m0 = (local % m_units) * mt_step;
                let mt = (m - m0).min(mt_step);
                unsafe {
                    matmul_unit_512(
                        parts_ref[pi].0,
                        lhs_q,
                        kb,
                        nt,
                        m0,
                        mt,
                        dst_ptr as *mut f32,
                        n,
                    );
                }
            }
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (parts, lhs_q, m, k, dsts);
        unreachable!("x86 repack kernels on non-x86 arch");
    }
}

// AMX-int8 path for large-m (prefill) q4k matmuls: weights unpacked to i8 in tile
// layout (B tile = 8 rows x 64 bytes = 32k x 16n VNNI-paired), activations repacked
// per 16-row block, tdpbssd accumulating 16x16 i32 per 32-k subblock so the q4k
// per-subblock scales apply exactly.
#[repr(C)]
pub(crate) struct TileQ4KAmx {
    pub(crate) scales: [[f32; TILE_N]; 8],
    pub(crate) mins: [[f32; TILE_N]; 8],
    // [subblock (8)][k4-row (8)][16 cols * 4 k] unsigned 4-bit values as i8
    pub(crate) qs: [u8; QK_K * TILE_N],
}

pub(crate) fn amx_available() -> bool {
    use std::sync::OnceLock;
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        // forced downlevel testing must exercise the 256-bit paths end to end
        if level() != Some(X86Level::Avx512Vnni) {
            return false;
        }
        // is_x86_feature_detected!("amx-int8") is unstable; read CPUID leaf 7 directly
        #[cfg(target_arch = "x86_64")]
        let has_amx = {
            let info = core::arch::x86_64::__cpuid_count(7, 0);
            info.edx & (1 << 25) != 0 && info.edx & (1 << 24) != 0
        };
        #[cfg(not(target_arch = "x86_64"))]
        let has_amx = false;
        if !has_amx {
            return false;
        }
        // Linux gates AMX tile state behind a per-process permission request; other
        // OSes would need their own enablement, so AMX stays off there.
        #[cfg(target_os = "linux")]
        {
            const ARCH_REQ_XCOMP_PERM: i32 = 0x1023;
            const XFEATURE_XTILEDATA: u64 = 18;
            let r = unsafe {
                libc::syscall(
                    libc::SYS_arch_prctl,
                    ARCH_REQ_XCOMP_PERM,
                    XFEATURE_XTILEDATA,
                )
            };
            r == 0
        }
        #[cfg(not(target_os = "linux"))]
        false
    })
}

pub(crate) fn pack_q4k_amx(storage: &dyn QuantizedType, n: usize, k: usize) -> Vec<TileQ4KAmx> {
    let blocks = blocks::<BlockQ4K>(storage);
    let kb = superblocks(k);
    let n_tiles = n / TILE_N;
    let mut out: Vec<TileQ4KAmx> = Vec::with_capacity(n_tiles * kb);
    for t in 0..n_tiles {
        for b in 0..kb {
            let mut tile = TileQ4KAmx {
                scales: [[0.0; TILE_N]; 8],
                mins: [[0.0; TILE_N]; 8],
                qs: [0; QK_K * TILE_N],
            };
            for r in 0..TILE_N {
                let blk = &blocks[(t * TILE_N + r) * kb + b];
                let d = blk.d.to_f32();
                let dmin = blk.dmin.to_f32();
                for sub in 0..8 {
                    let (sc, mn) = get_scale_min_k4(sub, &blk.scales);
                    tile.scales[sub][r] = d * sc as f32;
                    tile.mins[sub][r] = dmin * mn as f32;
                }
                let mut vals = [0u8; QK_K];
                for c in 0..4 {
                    for j in 0..32 {
                        let byte = blk.qs[c * 32 + j];
                        vals[c * 64 + j] = byte & 0x0F;
                        vals[c * 64 + 32 + j] = byte >> 4;
                    }
                }
                for sub in 0..8 {
                    for krow in 0..8 {
                        for j in 0..4 {
                            tile.qs[((sub * 8 + krow) * TILE_N + r) * 4 + j] =
                                vals[sub * 32 + krow * 4 + j];
                        }
                    }
                }
            }
            out.push(tile);
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
mod amx {
    use super::*;
    use core::arch::x86_64::*;

    #[repr(C, align(64))]
    struct TileCfg {
        palette: u8,
        start_row: u8,
        _rsvd: [u8; 14],
        colsb: [u16; 16],
        rows: [u8; 16],
    }

    // tmm0 = C (16x16 i32), tmm1 = A (16 x 32 i8), tmm2 = B (8 x 64 i8)
    unsafe fn configure() {
        unsafe {
            let mut cfg = TileCfg {
                palette: 1,
                start_row: 0,
                _rsvd: [0; 14],
                colsb: [0; 16],
                rows: [0; 16],
            };
            const _: () = assert!(std::mem::size_of::<TileCfg>() == 64);
            // tmm0-3: C (16x16 i32); tmm4-5: A (16x32 i8); tmm6-7: B (8x64 i8)
            for t in 0..4 {
                cfg.colsb[t] = 64;
                cfg.rows[t] = 16;
            }
            for t in 4..6 {
                cfg.colsb[t] = 32;
                cfg.rows[t] = 16;
            }
            for t in 6..8 {
                cfg.colsb[t] = 64;
                cfg.rows[t] = 8;
            }
            core::arch::asm!(
                "ldtilecfg [{cfg}]",
                cfg = in(reg) &cfg,
                options(nostack)
            );
        }
    }

    thread_local! {
        static AMX_READY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    fn ensure_configured() {
        AMX_READY.with(|f| {
            if !f.get() {
                unsafe { configure() };
                f.set(true);
            }
        });
    }

    // One (m16-block, n-tile) product over the full k range.
    // a_pack: [kb][8 subs][16 rows * 32 bytes]; returns via dst rows of n floats.
    // 32m x 32n macro-tile: 4 C tiles per (2 A, 2 B) loads so tdp throughput is not
    // gated on tile loads. a_pack holds 32 m-rows (two 16-row halves interleaved by sub).
    #[target_feature(enable = "avx512f,avx512bw")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn q4k_m32(
        tiles: &[TileQ4KAmx],
        nt0: usize,
        n_tiles: usize,
        kb: usize,
        a_pack: &[i8],
        acts: &[&[ActQ8_0]],
        mt: usize,
        dst: *mut f32,
        n: usize,
    ) {
        ensure_configured();
        let two_n = nt0 + 1 < n_tiles;
        let mut c_scratch = [0i32; 4 * 16 * 16];
        let mut facc = [0f32; 32 * 32];
        let a_half = kb * 8 * 16 * 32;
        unsafe {
            for b in 0..kb {
                let t0 = &tiles[nt0 * kb + b];
                let t1 = &tiles[(nt0 + two_n as usize) * kb + b];
                for sub in 0..8 {
                    let a0 = a_pack.as_ptr().add((b * 8 + sub) * 16 * 32);
                    let a1 = a_pack.as_ptr().add(a_half + (b * 8 + sub) * 16 * 32);
                    let b0 = t0.qs.as_ptr().add(sub * 8 * TILE_N * 4);
                    let b1 = t1.qs.as_ptr().add(sub * 8 * TILE_N * 4);
                    core::arch::asm!(
                        "tilezero tmm0",
                        "tilezero tmm1",
                        "tilezero tmm2",
                        "tilezero tmm3",
                        "tileloadd tmm4, [{a0} + {sa}*1]",
                        "tileloadd tmm6, [{b0} + {sb}*1]",
                        "tdpbssd tmm0, tmm4, tmm6",
                        "tileloadd tmm7, [{b1} + {sb}*1]",
                        "tdpbssd tmm1, tmm4, tmm7",
                        "tileloadd tmm5, [{a1} + {sa}*1]",
                        "tdpbssd tmm2, tmm5, tmm6",
                        "tdpbssd tmm3, tmm5, tmm7",
                        "tilestored [{c} + {sc}*1], tmm0",
                        "tilestored [{c} + {sc}*1 + 1024], tmm1",
                        "tilestored [{c} + {sc}*1 + 2048], tmm2",
                        "tilestored [{c} + {sc}*1 + 3072], tmm3",
                        a0 = in(reg) a0,
                        a1 = in(reg) a1,
                        b0 = in(reg) b0,
                        b1 = in(reg) b1,
                        c = in(reg) c_scratch.as_mut_ptr(),
                        sa = in(reg) 32usize,
                        sb = in(reg) 64usize,
                        sc = in(reg) 64usize,
                        options(nostack)
                    );
                    for half in 0..2 {
                        let rows = if half == 0 {
                            mt.min(16)
                        } else {
                            mt.saturating_sub(16)
                        };
                        if rows == 0 {
                            continue;
                        }
                        for ntl in 0..1 + two_n as usize {
                            let tile = if ntl == 0 { t0 } else { t1 };
                            let scale = _mm512_loadu_ps(tile.scales[sub].as_ptr());
                            let min = _mm512_loadu_ps(tile.mins[sub].as_ptr());
                            let cbase = (half * 2 + ntl) * 256;
                            for mi in 0..rows {
                                let act = &acts[half * 16 + mi][b];
                                let dall = act.d[sub];
                                let ci = _mm512_loadu_si512(
                                    c_scratch.as_ptr().add(cbase + mi * 16) as *const _,
                                );
                                let cf = _mm512_cvtepi32_ps(ci);
                                let f_off = (half * 16 + mi) * 32 + ntl * 16;
                                let f = _mm512_loadu_ps(facc.as_ptr().add(f_off));
                                let bsum = act.sums[sub] as f32;
                                let f = _mm512_fmadd_ps(
                                    cf,
                                    _mm512_mul_ps(scale, _mm512_set1_ps(dall)),
                                    f,
                                );
                                let f = _mm512_fnmadd_ps(min, _mm512_set1_ps(dall * bsum), f);
                                _mm512_storeu_ps(facc.as_mut_ptr().add(f_off), f);
                            }
                        }
                    }
                }
            }
            let n_cols = 16 * (1 + two_n as usize);
            for mi in 0..mt {
                std::ptr::copy_nonoverlapping(
                    facc.as_ptr().add(mi * 32),
                    dst.add(mi * n + nt0 * TILE_N),
                    n_cols,
                );
            }
        }
    }
}

// AMX matmul: m >= 32, q4k only.
pub(crate) fn matmul_amx_q4k(
    tiles: &[TileQ4KAmx],
    lhs_q: &[ActQ8_0],
    m: usize,
    k: usize,
    n: usize,
    dst: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        let kb = superblocks(k);
        let n_tiles = n / TILE_N;
        let m_blocks = m.div_ceil(32);
        let dst_ptr = dst.as_mut_ptr() as usize;
        let lhs_ref = lhs_q;
        crate::utils::barrier_pool().execute_chunked(m_blocks, |range| {
            let dst_ptr = dst_ptr as *mut f32;
            // per-thread activation repack buffer (two 16-row halves), reused across n
            let a_half = kb * 8 * 16 * 32;
            let mut a_pack = vec![0i8; 2 * a_half];
            let mut act_rows: Vec<&[ActQ8_0]> = Vec::with_capacity(32);
            for mb in range {
                let m0 = mb * 32;
                let mt = (m - m0).min(32);
                act_rows.clear();
                for i in 0..mt {
                    act_rows.push(&lhs_ref[(m0 + i) * kb..(m0 + i + 1) * kb]);
                }
                a_pack.fill(0);
                for (i, row) in act_rows.iter().enumerate() {
                    let base = (i / 16) * a_half;
                    let r = i % 16;
                    for b in 0..kb {
                        let qs = &row[b].qs;
                        for sub in 0..8 {
                            let dst_off = base + ((b * 8 + sub) * 16 + r) * 32;
                            a_pack[dst_off..dst_off + 32]
                                .copy_from_slice(&qs[sub * 32..sub * 32 + 32]);
                        }
                    }
                }
                let mut nt = 0;
                while nt < n_tiles {
                    unsafe {
                        amx::q4k_m32(
                            tiles,
                            nt,
                            n_tiles,
                            kb,
                            &a_pack,
                            &act_rows,
                            mt,
                            dst_ptr.add(m0 * n),
                            n,
                        )
                    };
                    nt += 2;
                }
            }
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (tiles, lhs_q, m, k, n, dst);
        unreachable!()
    }
}

// 256-bit kernel tier for CPUs without AVX512: AVX-VNNI (vpdpbusd ymm) or pure AVX2
// (maddubs+madd, safe for the u4/u6 x i8 operand ranges). Same tile layout, each
// 16-column group processed as two ymm halves.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum X86Level {
    Avx512Vnni,
    AvxVnni,
    Avx2,
}

pub(crate) fn level() -> Option<X86Level> {
    use std::sync::OnceLock;
    static LEVEL: OnceLock<Option<X86Level>> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let force_avx2 = std::env::var("MISTRALRS_FORCE_AVX2").as_deref() == Ok("1");
        let force_vnni = std::env::var("MISTRALRS_FORCE_AVXVNNI").as_deref() == Ok("1");
        if !force_avx2
            && !force_vnni
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vnni")
        {
            return Some(X86Level::Avx512Vnni);
        }
        if !force_avx2
            && (force_vnni || is_x86_feature_detected!("avxvnni"))
            && is_x86_feature_detected!("avx2")
        {
            return Some(X86Level::AvxVnni);
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return Some(X86Level::Avx2);
        }
        None
    })
}

#[cfg(target_arch = "x86_64")]
mod kernels256 {
    use super::kernels::MAX_MT;
    use super::*;
    use core::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    unsafe fn bcast4_256(act: &[i8], off: usize) -> __m256i {
        unsafe { _mm256_set1_epi32(std::ptr::read_unaligned(act.as_ptr().add(off) as *const i32)) }
    }

    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn dp_vnni(acc: __m256i, w_u8: __m256i, a_i8: __m256i) -> __m256i {
        _mm256_dpbusd_avx_epi32(acc, w_u8, a_i8)
    }

    // dpbusd stand-in for pure AVX2: maddubs (u8 x i8 -> i16 pairs) then madd against ones.
    #[target_feature(enable = "avx2")]
    unsafe fn dp_avx2(acc: __m256i, w_u8: __m256i, a_i8: __m256i) -> __m256i {
        let prod16 = _mm256_maddubs_epi16(w_u8, a_i8);
        _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, _mm256_set1_epi16(1)))
    }

    macro_rules! q4k_tile_256 {
        ($fname:ident, $dp:path, $feat:literal) => {
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn $fname(
                tile: &TileQ4K,
                acts: &[&ActQ8_0],
                acc: &mut [[__m256; 2]],
            ) {
                unsafe {
                    let mask = _mm256_set1_epi8(0x0F_u8 as i8);
                    for sub in 0..8 {
                        let mut isum = [[_mm256_setzero_si256(); 2]; MAX_MT];
                        for g4 in 0..4 {
                            let g = sub * 4 + g4;
                            for h in 0..2 {
                                let w = _mm256_loadu_si256(
                                    tile.qs.as_ptr().add(g * TILE_N * 4 + h * 32) as *const _,
                                );
                                let lo = _mm256_and_si256(w, mask);
                                let hi = _mm256_and_si256(_mm256_srli_epi16(w, 4), mask);
                                for (m, act) in acts.iter().enumerate() {
                                    let a_lo = bcast4_256(&act.qs, sub * 32 + g4 * 8);
                                    let a_hi = bcast4_256(&act.qs, sub * 32 + g4 * 8 + 4);
                                    isum[m][h] = $dp(isum[m][h], lo, a_lo);
                                    isum[m][h] = $dp(isum[m][h], hi, a_hi);
                                }
                            }
                        }
                        for h in 0..2 {
                            let scale = _mm256_loadu_ps(tile.scales[sub].as_ptr().add(h * 8));
                            let min = _mm256_loadu_ps(tile.mins[sub].as_ptr().add(h * 8));
                            for (m, act) in acts.iter().enumerate() {
                                let dall = act.d[sub];
                                let f = _mm256_cvtepi32_ps(isum[m][h]);
                                acc[m][h] = _mm256_fmadd_ps(
                                    f,
                                    _mm256_mul_ps(scale, _mm256_set1_ps(dall)),
                                    acc[m][h],
                                );
                                let bsum = act.sums[sub] as f32;
                                acc[m][h] =
                                    _mm256_fnmadd_ps(min, _mm256_set1_ps(dall * bsum), acc[m][h]);
                            }
                        }
                    }
                }
            }
        };
    }
    q4k_tile_256!(q4k_tile_avxvnni, dp_vnni, "avx2,avxvnni,fma");
    q4k_tile_256!(q4k_tile_avx2, dp_avx2, "avx2,fma");

    macro_rules! q6k_tile_256 {
        ($fname:ident, $dp:path, $feat:literal) => {
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn $fname(
                tile: &TileQ6K,
                acts: &[&ActQ8_0],
                acc: &mut [[__m256; 2]],
            ) {
                unsafe {
                    for sub in 0..16 {
                        let mut isum = [[_mm256_setzero_si256(); 2]; MAX_MT];
                        for g4 in 0..4 {
                            let g = sub * 4 + g4;
                            for h in 0..2 {
                                let w = _mm256_loadu_si256(
                                    tile.qs.as_ptr().add(g * TILE_N * 4 + h * 32) as *const _,
                                );
                                for (m, act) in acts.iter().enumerate() {
                                    let a = bcast4_256(&act.qs, sub * 16 + g4 * 4);
                                    isum[m][h] = $dp(isum[m][h], w, a);
                                }
                            }
                        }
                        for h in 0..2 {
                            let scale = _mm256_loadu_ps(tile.scales[sub].as_ptr().add(h * 8));
                            for (m, act) in acts.iter().enumerate() {
                                let dall = act.d[sub / 2];
                                let bsum = act.half_sums[sub] as f32;
                                let f = _mm256_sub_ps(
                                    _mm256_cvtepi32_ps(isum[m][h]),
                                    _mm256_set1_ps(32.0 * bsum),
                                );
                                acc[m][h] = _mm256_fmadd_ps(
                                    f,
                                    _mm256_mul_ps(scale, _mm256_set1_ps(dall)),
                                    acc[m][h],
                                );
                            }
                        }
                    }
                }
            }
        };
    }
    q6k_tile_256!(q6k_tile_avxvnni, dp_vnni, "avx2,avxvnni,fma");
    q6k_tile_256!(q6k_tile_avx2, dp_avx2, "avx2,fma");

    // 0x10 in byte i where bit i of `bits` is set
    #[target_feature(enable = "avx2")]
    unsafe fn fifth_bits_256(bits: u32) -> __m256i {
        let shuffle = _mm256_set_epi64x(
            0x0303_0303_0303_0303,
            0x0202_0202_0202_0202,
            0x0101_0101_0101_0101,
            0,
        );
        let bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(bits as i32), shuffle);
        let others = _mm256_set1_epi64x(0x7fbf_dfef_f7fb_fdfe);
        let set = _mm256_cmpeq_epi8(_mm256_or_si256(bytes, others), _mm256_set1_epi64x(-1));
        _mm256_and_si256(set, _mm256_set1_epi8(0x10))
    }

    // the +16 values (0..31) leave maddubs' i16 pairs far from saturating, so pure AVX2 needs no sign move
    macro_rules! q5_0_tile_256 {
        ($fname:ident, $dp:path, $feat:literal) => {
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn $fname(
                t: &TileQ5_0,
                acts: &[&ActQ8_0],
                sub32: usize,
                acc: &mut [[__m256; 2]],
            ) {
                unsafe {
                    let low = _mm256_set1_epi8(0x0F);
                    let mut isum = [[_mm256_setzero_si256(); 2]; MAX_MT];
                    for g in 0..QK8_0 / 8 {
                        for h in 0..2 {
                            let packed = _mm256_loadu_si256(
                                t.qs.as_ptr().add(g * TILE_N * 4 + h * 32) as *const _,
                            );
                            let nibbles = [
                                _mm256_and_si256(packed, low),
                                _mm256_and_si256(_mm256_srli_epi16(packed, 4), low),
                            ];
                            for (half, nibble) in nibbles.into_iter().enumerate() {
                                let g4 = 2 * g + half;
                                let bits = (t.qh[g4] >> (32 * h)) as u32;
                                let w = _mm256_or_si256(nibble, fifth_bits_256(bits));
                                for (m, act) in acts.iter().enumerate() {
                                    let a = bcast4_256(&act.qs, sub32 * 32 + g4 * 4);
                                    isum[m][h] = $dp(isum[m][h], w, a);
                                }
                            }
                        }
                    }
                    for h in 0..2 {
                        let dw =
                            _mm256_cvtph_ps(_mm_loadu_si128(t.d.as_ptr().add(h * 8) as *const _));
                        for (m, act) in acts.iter().enumerate() {
                            let f = _mm256_sub_ps(
                                _mm256_cvtepi32_ps(isum[m][h]),
                                _mm256_set1_ps(16.0 * act.sums[sub32] as f32),
                            );
                            acc[m][h] = _mm256_fmadd_ps(
                                f,
                                _mm256_mul_ps(dw, _mm256_set1_ps(act.d[sub32])),
                                acc[m][h],
                            );
                        }
                    }
                }
            }
        };
    }
    q5_0_tile_256!(q5_0_tile_avxvnni, dp_vnni, "avx2,avxvnni,fma");
    q5_0_tile_256!(q5_0_tile_avx2, dp_avx2, "avx2,fma");

    // as the 512-bit one
    #[target_feature(enable = "avx2")]
    unsafe fn scaled(sums: __m256i, scales: __m256i) -> __m256i {
        _mm256_madd_epi16(sums, _mm256_and_si256(scales, _mm256_set1_epi32(0xFFFF)))
    }

    macro_rules! q2k_tile_256 {
        ($fname:ident, $dp:path, $feat:literal) => {
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn $fname(
                tile: &TileQ2K,
                acts: &[&ActQ8_0],
                acc: &mut [[__m256; 2]],
            ) {
                unsafe {
                    let pair = _mm256_set1_epi8(3);
                    let nibble = _mm256_set1_epi32(0x0F);
                    for h in 0..2 {
                        let d = _mm256_loadu_ps(tile.d.as_ptr().add(h * 8));
                        let dmin = _mm256_loadu_ps(tile.dmin.as_ptr().add(h * 8));
                        for sub32 in 0..8 {
                            let mut total = [_mm256_setzero_si256(); MAX_MT];
                            let mut mins = [_mm256_setzero_si256(); MAX_MT];
                            for sub in 2 * sub32..2 * sub32 + 2 {
                                let packed = _mm256_loadu_si256(
                                    tile.qs.as_ptr().add(sub * TILE_N * 4 + h * 32) as *const _,
                                );
                                let planes = [
                                    _mm256_and_si256(packed, pair),
                                    _mm256_and_si256(_mm256_srli_epi16(packed, 2), pair),
                                    _mm256_and_si256(_mm256_srli_epi16(packed, 4), pair),
                                    _mm256_and_si256(_mm256_srli_epi16(packed, 6), pair),
                                ];
                                let both = _mm_loadl_epi64(
                                    tile.scales[sub].as_ptr().add(h * 8) as *const _
                                );
                                let both = _mm256_cvtepu8_epi32(both);
                                let scale = _mm256_and_si256(both, nibble);
                                let min = _mm256_srli_epi32(both, 4);
                                for (m, act) in acts.iter().enumerate() {
                                    let mut isum = _mm256_setzero_si256();
                                    for (p, &w) in planes.iter().enumerate() {
                                        isum = $dp(isum, w, bcast4_256(&act.qs, sub * 16 + p * 4));
                                    }
                                    total[m] = _mm256_add_epi32(total[m], scaled(isum, scale));
                                    let sum = _mm256_set1_epi32(act.half_sums[sub]);
                                    mins[m] = _mm256_add_epi32(mins[m], scaled(sum, min));
                                }
                            }
                            for (m, act) in acts.iter().enumerate() {
                                let act_d = _mm256_set1_ps(act.d[sub32]);
                                let total = _mm256_cvtepi32_ps(total[m]);
                                acc[m][h] =
                                    _mm256_fmadd_ps(total, _mm256_mul_ps(d, act_d), acc[m][h]);
                                let mins = _mm256_cvtepi32_ps(mins[m]);
                                acc[m][h] =
                                    _mm256_fnmadd_ps(mins, _mm256_mul_ps(dmin, act_d), acc[m][h]);
                            }
                        }
                    }
                }
            }
        };
    }
    q2k_tile_256!(q2k_tile_avxvnni, dp_vnni, "avx2,avxvnni,fma");
    q2k_tile_256!(q2k_tile_avx2, dp_avx2, "avx2,fma");

    macro_rules! q3k_tile_256 {
        ($fname:ident, $dp:path, $feat:literal) => {
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn $fname(
                tile: &TileQ3K,
                acts: &[&ActQ8_0],
                acc: &mut [[__m256; 2]],
            ) {
                unsafe {
                    let pair = _mm256_set1_epi8(3);
                    for h in 0..2 {
                        let d = _mm256_loadu_ps(tile.d.as_ptr().add(h * 8));
                        for sub32 in 0..8 {
                            let mut total = [_mm256_setzero_si256(); MAX_MT];
                            for sub in 2 * sub32..2 * sub32 + 2 {
                                let packed = _mm256_loadu_si256(
                                    tile.qs.as_ptr().add(sub * TILE_N * 4 + h * 32) as *const _,
                                );
                                let mut planes = [
                                    _mm256_and_si256(packed, pair),
                                    _mm256_and_si256(_mm256_srli_epi16(packed, 2), pair),
                                    _mm256_and_si256(_mm256_srli_epi16(packed, 4), pair),
                                    _mm256_and_si256(_mm256_srli_epi16(packed, 6), pair),
                                ];
                                for (p, w) in planes.iter_mut().enumerate() {
                                    let bits = (tile.qh[sub * 4 + p] >> (32 * h)) as u32;
                                    // bit 4 down to bit 2
                                    let third = _mm256_srli_epi16(fifth_bits_256(bits), 2);
                                    *w = _mm256_or_si256(*w, third);
                                }
                                let scale = _mm_loadl_epi64(
                                    tile.scales[sub].as_ptr().add(h * 8) as *const _
                                );
                                let scale = _mm256_cvtepi8_epi32(scale);
                                for (m, act) in acts.iter().enumerate() {
                                    let mut isum = _mm256_set1_epi32(-4 * act.half_sums[sub]);
                                    for (p, &w) in planes.iter().enumerate() {
                                        isum = $dp(isum, w, bcast4_256(&act.qs, sub * 16 + p * 4));
                                    }
                                    total[m] = _mm256_add_epi32(total[m], scaled(isum, scale));
                                }
                            }
                            for (m, act) in acts.iter().enumerate() {
                                let act_d = _mm256_set1_ps(act.d[sub32]);
                                let total = _mm256_cvtepi32_ps(total[m]);
                                acc[m][h] =
                                    _mm256_fmadd_ps(total, _mm256_mul_ps(d, act_d), acc[m][h]);
                            }
                        }
                    }
                }
            }
        };
    }
    q3k_tile_256!(q3k_tile_avxvnni, dp_vnni, "avx2,avxvnni,fma");
    q3k_tile_256!(q3k_tile_avx2, dp_avx2, "avx2,fma");

    macro_rules! q5k_tile_256 {
        ($fname:ident, $dp:path, $feat:literal) => {
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn $fname(
                tile: &TileQ5K,
                acts: &[&ActQ8_0],
                acc: &mut [[__m256; 2]],
            ) {
                unsafe {
                    let low = _mm256_set1_epi8(0x0F);
                    for sub in 0..8 {
                        for h in 0..2 {
                            let mut isum = [_mm256_setzero_si256(); MAX_MT];
                            for g in sub * 4..sub * 4 + 4 {
                                let packed = _mm256_loadu_si256(
                                    tile.low.qs.as_ptr().add(g * TILE_N * 4 + h * 32) as *const _,
                                );
                                let nibbles = [
                                    _mm256_and_si256(packed, low),
                                    _mm256_and_si256(_mm256_srli_epi16(packed, 4), low),
                                ];
                                for (half, nibble) in nibbles.into_iter().enumerate() {
                                    let g4 = 2 * g + half;
                                    let bits = (tile.qh[g4] >> (32 * h)) as u32;
                                    let w = _mm256_or_si256(nibble, fifth_bits_256(bits));
                                    for (m, act) in acts.iter().enumerate() {
                                        isum[m] = $dp(isum[m], w, bcast4_256(&act.qs, g4 * 4));
                                    }
                                }
                            }
                            let scale = _mm256_loadu_ps(tile.low.scales[sub].as_ptr().add(h * 8));
                            let min = _mm256_loadu_ps(tile.low.mins[sub].as_ptr().add(h * 8));
                            for (m, act) in acts.iter().enumerate() {
                                let f = _mm256_cvtepi32_ps(isum[m]);
                                let scale = _mm256_mul_ps(scale, _mm256_set1_ps(act.d[sub]));
                                let sum = _mm256_set1_ps(act.d[sub] * act.sums[sub] as f32);
                                acc[m][h] = _mm256_fmadd_ps(f, scale, acc[m][h]);
                                acc[m][h] = _mm256_fnmadd_ps(min, sum, acc[m][h]);
                            }
                        }
                    }
                }
            }
        };
    }
    q5k_tile_256!(q5k_tile_avxvnni, dp_vnni, "avx2,avxvnni,fma");
    q5k_tile_256!(q5k_tile_avx2, dp_avx2, "avx2,fma");

    // +128 weights overflow maddubs' i16 pairs, so |w| takes the unsigned side and its sign moves to the activation
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn q8_0_tile2_avx2(
        t0: &TileQ8_0,
        t1: &TileQ8_0,
        acts: &[&ActQ8_0],
        sub32: usize,
        acc: &mut [[__m256; 2]],
    ) {
        unsafe {
            let offset = _mm256_set1_epi8(i8::MIN);
            let ones = _mm256_set1_epi16(1);
            let mut isum_a = [[_mm256_setzero_si256(); 2]; MAX_MT];
            let mut isum_b = [[_mm256_setzero_si256(); 2]; MAX_MT];
            for g4 in 0..8 {
                for h in 0..2 {
                    let wa = _mm256_xor_si256(
                        _mm256_loadu_si256(t0.qs.as_ptr().add(g4 * TILE_N * 4 + h * 32) as *const _),
                        offset,
                    );
                    let wb = _mm256_xor_si256(
                        _mm256_loadu_si256(t1.qs.as_ptr().add(g4 * TILE_N * 4 + h * 32) as *const _),
                        offset,
                    );
                    let (abs_a, abs_b) = (_mm256_sign_epi8(wa, wa), _mm256_sign_epi8(wb, wb));
                    for (m, act) in acts.iter().enumerate() {
                        let xa = _mm256_sign_epi8(bcast4_256(&act.qs, sub32 * 32 + g4 * 4), wa);
                        let xb =
                            _mm256_sign_epi8(bcast4_256(&act.qs, (sub32 + 1) * 32 + g4 * 4), wb);
                        isum_a[m][h] = _mm256_add_epi32(
                            isum_a[m][h],
                            _mm256_madd_epi16(_mm256_maddubs_epi16(abs_a, xa), ones),
                        );
                        isum_b[m][h] = _mm256_add_epi32(
                            isum_b[m][h],
                            _mm256_madd_epi16(_mm256_maddubs_epi16(abs_b, xb), ones),
                        );
                    }
                }
            }
            for (blk, isum, tile) in [(sub32, &isum_a, t0), (sub32 + 1, &isum_b, t1)] {
                for h in 0..2 {
                    let dw =
                        _mm256_cvtph_ps(_mm_loadu_si128(tile.d.as_ptr().add(h * 8) as *const _));
                    for (m, act) in acts.iter().enumerate() {
                        acc[m][h] = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(isum[m][h]),
                            _mm256_mul_ps(dw, _mm256_set1_ps(act.d[blk])),
                            acc[m][h],
                        );
                    }
                }
            }
        }
    }

    // q8_0 with dpbusd takes the +128 weights as they are and corrects through the bsums
    #[target_feature(enable = "avx2,avxvnni,fma")]
    pub(crate) unsafe fn q8_0_tile2_avxvnni(
        t0: &TileQ8_0,
        t1: &TileQ8_0,
        acts: &[&ActQ8_0],
        sub32: usize,
        acc: &mut [[__m256; 2]],
    ) {
        unsafe {
            let mut isum_a = [[_mm256_setzero_si256(); 2]; MAX_MT];
            let mut isum_b = [[_mm256_setzero_si256(); 2]; MAX_MT];
            for g4 in 0..8 {
                for h in 0..2 {
                    let wa = _mm256_loadu_si256(
                        t0.qs.as_ptr().add(g4 * TILE_N * 4 + h * 32) as *const _
                    );
                    let wb = _mm256_loadu_si256(
                        t1.qs.as_ptr().add(g4 * TILE_N * 4 + h * 32) as *const _
                    );
                    for (m, act) in acts.iter().enumerate() {
                        isum_a[m][h] = _mm256_dpbusd_avx_epi32(
                            isum_a[m][h],
                            wa,
                            bcast4_256(&act.qs, sub32 * 32 + g4 * 4),
                        );
                        isum_b[m][h] = _mm256_dpbusd_avx_epi32(
                            isum_b[m][h],
                            wb,
                            bcast4_256(&act.qs, (sub32 + 1) * 32 + g4 * 4),
                        );
                    }
                }
            }
            for (blk, isum, tile) in [(sub32, &isum_a, t0), (sub32 + 1, &isum_b, t1)] {
                for h in 0..2 {
                    let dw =
                        _mm256_cvtph_ps(_mm_loadu_si128(tile.d.as_ptr().add(h * 8) as *const _));
                    for (m, act) in acts.iter().enumerate() {
                        let bsum = act.sums[blk] as f32;
                        let f = _mm256_sub_ps(
                            _mm256_cvtepi32_ps(isum[m][h]),
                            _mm256_set1_ps(128.0 * bsum),
                        );
                        acc[m][h] = _mm256_fmadd_ps(
                            f,
                            _mm256_mul_ps(dw, _mm256_set1_ps(act.d[blk])),
                            acc[m][h],
                        );
                    }
                }
            }
        }
    }
}
