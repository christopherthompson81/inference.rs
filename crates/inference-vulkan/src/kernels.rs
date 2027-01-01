use std::sync::Arc;

use crate::dequant;
use crate::gsplat;
use crate::kit::{Pipeline, PipelineCache, PipelineSpec};
use crate::map::{Half, MAP_BINDINGS, MAP_PUSH_BYTES};
use crate::ops;
use crate::scatter;
use crate::sort;
use crate::spatial;
use crate::{Bound, Buffer};
use crate::{Error, Recorder, Result, shaders};

// values a block of the 32-value types holds
pub(crate) const BLOCK_VALUES: usize = 32;
// rows one matvec workgroup takes (the shader's `ROWS`), and the most workgroups one grid dimension holds
const MATVEC_ROWS: usize = 2;
// the plain multi-row builds' weight rows a workgroup (mat_vec_head.glsl's specialization constant) from this many
// weight rows: the activations' int8 blocks read once for 4 rows, not 2 (8 rows, 248320 x 5120 Q6_K 2750 -> 2000 us),
// where a smaller matrix's fewer workgroups leave the device idle (1024 x 5120: 4 -> 12 us)
const MATVEC_WIDE_ROWS: usize = 4;
const MATVEC_WIDE_MIN_ROWS: usize = 4096;
// MATVEC_WIDE_ROWS as the wide builds' specialization constant
const WIDE: u32 = MATVEC_WIDE_ROWS as u32;
// rows from this long take the 64-thread build where one exists (780M: Q4_0 2816 x 8192 181 -> 169 us, Q8_0 2688 x
// 4096 161 -> 146; Q6_K's 262144 x 2816 head and the shorter rows run as fast or faster at 32)
const MATVEC_LONG_COLS: usize = 4096;
// rows this short (a hyper-connection's 256-wide mix-up) take the build whose lanes stride over (row, block) pairs:
// 8 rows a workgroup (mul_mat_vecs_short_*'s MATVEC_ROWS)
const MATVEC_SHORT_COLS: usize = 512;
const MATVEC_SHORT_ROWS: usize = 8;
// the single-row matvec rows a workgroup for the types whose shared grid is 2 KiB or more, copied once for them (4096
// x 4096, 1 row: IQ1_S 41 -> 24 us, IQ2_S 29 -> 25, IQ3_S 28 -> 24; the smaller grids gain nothing)
const MATVEC_GRID_ROWS: usize = 8;
// activation rows from which the matvecs take their unrolled builds (vulkan_kernel_kit_investigation.md Runs 12-13)
const MATVEC_UNROLL_ROWS: usize = 3;
const GLU_MATVEC_UNROLL_ROWS: usize = 2;
// the matvecs' buffers and push constants, and an int8 block's bytes (8 packed words, then its (d, d * sum q) in the
// same buffer)
const MATVECS_BINDINGS: usize = 4;
const MATVECS_PUSH_BYTES: u32 = 7 * 4;
// the matvec's, plus the up weight and its offset and the GLU's op
const GLU_MATVECS_BINDINGS: usize = 5;
const GLU_MATVECS_PUSH_BYTES: u32 = 11 * 4;
// with the output's int8 blocks, and the stream's block counters
const GLU_Q8_BINDINGS: usize = 8;
const GLU_Q8_PUSH_BYTES: u32 = 12 * 4;
const EMBED_BINDINGS: usize = 3;
const EMBED_PUSH_BYTES: u32 = 5 * 4;
const EMBED_THREADS: usize = 64;
pub(crate) const Q8_WORD_BYTES: usize = 32;
pub(crate) const Q8_SCALE_BYTES: usize = 8;
// the most values a producer quantizes as it writes them: a decode step's activations (a few rows of a few thousand)
pub(crate) const FUSED_Q8_MAX: usize = 1 << 16;
const QUANTIZE_BINDINGS: usize = 3;
const QUANTIZE_PUSH_BYTES: u32 = 4 * 4;
// a matvec's activation-row count with this bit set reads each row's residual blocks too (they follow the rows')
const RESIDUAL_ROWS: usize = 1 << 16;
// mat_vec_main.glsl's pc.m bit for y stored as bf16
const Y_BF16_ROWS: usize = 1 << 17;
// and for y stored as f16
const Y_F16_ROWS: usize = 1 << 18;
// quantize_q8_1's and convert_f16's X_BF16
const X_BF16: u32 = 1;
// quantize_q8_1's MODE bit for mma fragment order (tc_layout.glsl)
const X_FRAGMENTS: u32 = 2;
// quantize_q8_1.comp's MODE bit for f16 rows
const X_F16: u32 = 4;
// the type constant of convert_f16.comp and split_k_sum.comp for f16 values (bf16 is X_BF16)
const TYPE_F16: u32 = 2;
// tc_layout.glsl's words a 32-value block, for the 8 activation rows its order holds
const TC_BLOCK_BYTES: usize = 80 * 4;
// a fused kernel's ACT_BF16: its activations (and their weights) bf16
const ACT_BF16: u32 = 1;
// moe_combine.comp's TYPES for route outputs and output both bf16, or both f16
const COMBINE_BF16_BF16: u32 = ACT_BF16 | (ACT_BF16 << 2);
const COMBINE_F16_F16: u32 = TYPE_F16 | (TYPE_F16 << 2);
// kda.comp's and the RWKV time-mix kernels' ACT constant for their 16-bit activations
const KDA_BF16: u32 = 1;
const KDA_F16: u32 = 2;
// hadamard_32.comp's HALVES
const HADAMARD_FROM_BF16: u32 = ACT_BF16;
const HADAMARD_FROM_F16: u32 = TYPE_F16;
const HADAMARD_TO_BF16: u32 = ACT_BF16 << 2;
const HADAMARD_TO_F16: u32 = TYPE_F16 << 2;

// quantize_q8_1's blocks a workgroup: 64 threads, 8 lanes a block
const QUANTIZE_BLOCKS_A_GROUP: usize = 8;
// the most activation rows the matvec kernels take (their MAX_M); more take the tiled matmul, its tile's weight rows
// and tokens
pub const MATVEC_MAX_ROWS: usize = 8;
const MATMUL_Q_TILE_N: usize = 64;
const MATMUL_Q_TILE_M: usize = 64;
// mul_mmq_cm's tile, weight rows by tokens, and the fewest tokens it takes (780M, Q8_0 131072 x 2688: 64 tokens 8 %
// slower than mul_mm, 512 tokens 13 % faster)
pub(crate) const MMQ_CM_TILE: usize = 128;
// mul_mvq_tc's weight rows a workgroup (a verify step's few tokens on int8 matrix cores), and the fewest rows it takes:
// its time is flat in the rows, the multi-row matvec's ties it at 4 (Q4_K 4096 x 4096, 23.6 us) and it quantizes its own
const MVQ_TC_ROWS: usize = 16;
const MVQ_TC_KSPLIT: usize = 8;
const MVQ_TC_KSPLIT_Q6K: usize = 4;
const MVQ_TC_MIN_ROWS: usize = 6;
const MVQ_TC_SUPERBLOCK: usize = 256;
// split K across gl_WorkGroupID.y when row tiles underfill the GPU's resident wave
const MVQ_TC_SPLIT_MIN_K: usize = 1024;
const MVQ_TC_SPLIT_MAX: usize = 8;

fn mvq_tc_ksplit(ty: BlockType) -> usize {
    if ty == BlockType::Q6K {
        MVQ_TC_KSPLIT_Q6K
    } else {
        MVQ_TC_KSPLIT
    }
}

fn mvq_tc_splits(tiles: usize, cols: usize, slots: usize, ksplit: usize) -> usize {
    if slots == 0 || tiles == 0 || tiles >= slots {
        return 1;
    }
    let groups = cols.div_ceil(MVQ_TC_SUPERBLOCK);
    // never split past one superblock per subgroup across all splits
    let max_splits = (cols / MVQ_TC_SPLIT_MIN_K)
        .min(MVQ_TC_SPLIT_MAX)
        .min(groups.div_ceil(ksplit));
    if max_splits <= 1 {
        return 1;
    }
    // pick the split count minimizing waves * slowest-subgroup superblocks plus split_k_sum overhead
    let mut best_splits = 1;
    let mut best_cost = groups.div_ceil(ksplit);
    for splits in 2..=max_splits {
        let waves = (tiles * splits).div_ceil(slots);
        let cost = waves * groups.div_ceil(ksplit * splits) + 1 + splits / 4;
        if cost < best_cost {
            best_cost = cost;
            best_splits = splits;
        }
    }
    best_splits
}
// the int8 product depth whose fragment layouts kit_matrix_layout.glsl pins (NVIDIA's)
const NV_INT8_DEPTH: u32 = 32;
// the bit of a dense mul_mmq_cm's activation-row count that has it store bf16 (its Y_BF16_BIT)
const MMQ_Y_BF16: usize = 1 << 31;
const MMQ_Y_F16: usize = 1 << 30;
// the bit of the prompt matmuls' (mul_mmc, mul_mmcl, mul_mm) y_base that stores y as bf16 (mul_mmc_head.glsl's and
// mat_mul_q_head.glsl's)
const MMC_Y_BF16: usize = 1 << 31;
const MMC_Y_F16: usize = 1 << 30;

// an activation's bytes a value: f32, or a 16-bit float
fn value_bytes(half: Option<Half>) -> usize {
    if half.is_some() { 2 } else { 4 }
}

// the flag a kernel takes for a 16-bit output of this format
fn half_bit(half: Option<Half>, bf16: usize, f16: usize) -> usize {
    match half {
        None => 0,
        Some(Half::Bf16) => bf16,
        Some(Half::F16) => f16,
    }
}
// mul_mmq_cm_main.glsl's step (BK blocks): Q8_0 rows read whole words a step, so each row's steps must be
const MMQ_CM_K_STEP: usize = 4 * BLOCK_VALUES;

// whether mul_mmq_cm_main.glsl takes these weights: Q8_0's word-wise tile rows need whole steps from a 4-byte offset,
// Q5_K's (whole 176-byte super-blocks) the offset
pub(crate) fn mmq_cm_takes(ty: BlockType, cols: usize, weight_offset: u64) -> bool {
    match ty {
        BlockType::Q8_0 => cols.is_multiple_of(MMQ_CM_K_STEP) && weight_offset.is_multiple_of(4),
        BlockType::Q5K => weight_offset.is_multiple_of(4),
        _ => true,
    }
}
const MATMUL_Q_PUSH_BYTES: u32 = 6 * 4;
// mul_mvq_tc's blocks a lane loads at once (its LANE_BLOCKS: a k-quant's superblock, 8 of the 32-value types')
const MVQ_TC_LANE_VALUES: usize = 8 * BLOCK_VALUES;

// whether mul_mvq_tc's lane loads fit: whole groups of LANE_BLOCKS a row, and 4-byte weights for the types read by
// word (Q4_0, Q8_0 and Q6_K blocks sit at odd u16s and are read 16 bits at a time)
fn mvq_tc_takes(ty: BlockType, cols: usize, weight_offset: u64) -> bool {
    let by_word = !matches!(ty, BlockType::Q4_0 | BlockType::Q8_0 | BlockType::Q6K);
    cols.is_multiple_of(MVQ_TC_LANE_VALUES) && (!by_word || weight_offset.is_multiple_of(4))
}

/// Every kernel's pipeline on one device: its field, its embedded SPIR-V, its storage buffers and push-constant bytes.
macro_rules! kernels {
    ($($name:ident: $spirv:ident, $bindings:expr, $push:expr $(, $constant:expr)? $(=> $modifier:ident)?;)*) => {
        pub(crate) struct Kernels {
            $(pub(crate) $name: Pipeline,)*
        }

        impl Kernels {
    fn mul_mm(&self, ty: BlockType) -> &Pipeline {
        match ty {
            BlockType::Q8_0 => &self.mul_mm_q8_0,
            BlockType::Q5_0 => &self.mul_mm_q5_0,
            BlockType::Q4_0 => &self.mul_mm_q4_0,
            BlockType::Q4_1 => &self.mul_mm_q4_1,
            BlockType::Q5_1 => &self.mul_mm_q5_1,
            BlockType::Q4K => &self.mul_mm_q4_k,
            BlockType::Q5K => &self.mul_mm_q5_k,
            BlockType::Q6K => &self.mul_mm_q6_k,
            BlockType::IQ4XS => &self.mul_mm_iq4_xs,
            BlockType::IQ4NL => &self.mul_mm_iq4_nl,
            BlockType::NVFP4 => &self.mul_mm_nvfp4,
            BlockType::IQ4KS => &self.mul_mm_iq4_ks,
            BlockType::IQ3S => &self.mul_mm_iq3_s,
            BlockType::IQ2XXS => &self.mul_mm_iq2_xxs,
            BlockType::IQ2XS => &self.mul_mm_iq2_xs,
            BlockType::IQ2S => &self.mul_mm_iq2_s,
            BlockType::IQ3XXS => &self.mul_mm_iq3_xxs,
            BlockType::IQ1S => &self.mul_mm_iq1_s,
            BlockType::IQ1M => &self.mul_mm_iq1_m,
            BlockType::IQ2K => &self.mul_mm_iq2_k,
            BlockType::IQ3K => &self.mul_mm_iq3_k,
            BlockType::IQ4K => &self.mul_mm_iq4_k,
            BlockType::IQ2KS => &self.mul_mm_iq2_ks,
            BlockType::IQ3KS => &self.mul_mm_iq3_ks,
            BlockType::IQ4KSS => &self.mul_mm_iq4_kss,
            BlockType::IQ2KL => &self.mul_mm_iq2_kl,
            BlockType::IQ1KT => &self.mul_mm_iq1_kt,
            BlockType::IQ2KT => &self.mul_mm_iq2_kt,
            BlockType::IQ3KT => &self.mul_mm_iq3_kt,
            BlockType::IQ4KT => &self.mul_mm_iq4_kt,
            BlockType::IQ5K => &self.mul_mm_iq5_k,
            BlockType::IQ6K => &self.mul_mm_iq6_k,
            BlockType::IQ5KS => &self.mul_mm_iq5_ks,
            BlockType::TQ1_0 => &self.mul_mm_tq1_0,
            BlockType::TQ2_0 => &self.mul_mm_tq2_0,
            BlockType::Q1_0 => &self.mul_mm_q1_0,
            BlockType::Q2_0 => &self.mul_mm_q2_0,
            BlockType::PTQ1_0 => &self.mul_mm_ptq1_0,
            BlockType::Q3K => &self.mul_mm_q3_k,
            BlockType::Q2K => &self.mul_mm_q2_k,
            BlockType::Q8K => &self.mul_mm_q8_k,
            BlockType::MXFP4 => &self.mul_mm_mxfp4,
        }
    }

            #[cfg(test)]
            const NAMES: &[&str] = &[$(stringify!($name),)*];

            pub(crate) fn new(device: &crate::kit::Device, cache: &PipelineCache) -> Result<Self> {
                let specs = [$(PipelineSpec::new(shaders::$spirv, $bindings, $push, stringify!($name))$(.constant($constant))?$(.$modifier())?,)*];
                // one destructure, not a checked take a field: 500-odd of those overflowed LLVM's GVN stack
                let built: [Pipeline; [$(stringify!($name),)*].len()] = cache
                    .build_all(device, &specs)?
                    .try_into()
                    .unwrap_or_else(|_| unreachable!("a pipeline a spec"));
                let [$($name,)*] = built;
                Ok(Self { $($name,)* })
            }

            pub(crate) fn all(&self) -> impl Iterator<Item = &Pipeline> {
                [$(&self.$name,)*].into_iter()
            }

            /// # Safety
            /// No submit may still use the pipelines.
            pub(crate) unsafe fn destroy(&self, device: &crate::kit::ash::Device) {
                for pipeline in self.all() {
                    // SAFETY: the caller's contract
                    unsafe { pipeline.destroy(device) };
                }
            }
        }
    };
}

macro_rules! weight_encoders {
    ($($name:ident: $spirv:ident, $bindings:expr, $push:expr;)*) => {
        /// The weight encoders, each built on first use: NVIDIA's driver takes 540 MiB on a 3090 as soon as the pipelines
        /// exist (scratch memory for their private arrays, by the look of it).
        #[derive(Default)]
        pub(crate) struct WeightEncoders {
            building: std::sync::Mutex<()>,
            $($name: std::sync::OnceLock<Pipeline>,)*
        }

        impl WeightEncoders {
            $(pub(crate) fn $name(&self, device: &crate::kit::Device) -> Result<&Pipeline> {
                // their divisions correct a quotient by its exact remainder
                let spec = PipelineSpec::new(shaders::$spirv, $bindings, $push, stringify!($name)).fused_fma();
                self.built(&self.$name, device, spec)
            })*

            #[cfg(test)]
            pub(crate) fn all(&self, device: &crate::kit::Device) -> Result<Vec<&Pipeline>> {
                Ok(vec![$(self.$name(device)?,)*])
            }

            /// # Safety
            /// No submit may still use the pipelines.
            pub(crate) unsafe fn destroy(&self, device: &crate::kit::ash::Device) {
                for pipeline in [$(self.$name.get(),)*].into_iter().flatten() {
                    // SAFETY: the caller's contract
                    unsafe { pipeline.destroy(device) };
                }
            }
        }
    };
}

weight_encoders! {
    quantize_weight: QUANTIZE_WEIGHT, crate::quantize::QUANTIZE_WEIGHT_BINDINGS, crate::quantize::QUANTIZE_WEIGHT_PUSH_BYTES;
    quantize_k_weight: QUANTIZE_K_WEIGHT, crate::quantize::IQ_IMAT_QUANTIZE_BINDINGS, crate::quantize::IQ_IMAT_QUANTIZE_PUSH_BYTES;
    afq_quantize: AFQ_QUANTIZE, crate::quantize::AFQ_QUANTIZE_BINDINGS, crate::quantize::QUANTIZE_WEIGHT_PUSH_BYTES;
    hqq_bitpack: HQQ_BITPACK, crate::quantize::QUANTIZE_WEIGHT_BINDINGS, crate::quantize::QUANTIZE_WEIGHT_PUSH_BYTES;
    quantize_iq4_ks: QUANTIZE_IQ4_KS, crate::quantize::IQ_IMAT_QUANTIZE_BINDINGS, crate::quantize::IQ_IMAT_QUANTIZE_PUSH_BYTES;
    quantize_iq4_xs: QUANTIZE_IQ4_XS, crate::quantize::IQ_IMAT_QUANTIZE_BINDINGS, crate::quantize::IQ_IMAT_QUANTIZE_PUSH_BYTES;
    quantize_q2k_q3k_nvfp4: QUANTIZE_Q2K_Q3K_NVFP4, crate::quantize::QUANTIZE_WEIGHT_BINDINGS, crate::quantize::QUANTIZE_WEIGHT_PUSH_BYTES;
    quantize_iq_k: QUANTIZE_IQ_K, crate::quantize::IQ_IMAT_QUANTIZE_BINDINGS, crate::quantize::IQ_IMAT_QUANTIZE_PUSH_BYTES;
    quantize_iq_ks_kl: QUANTIZE_IQ_KS_KL, crate::quantize::IQ_IMAT_QUANTIZE_BINDINGS, crate::quantize::IQ_IMAT_QUANTIZE_PUSH_BYTES;
    quantize_iq_grid: QUANTIZE_IQ_GRID, crate::quantize::IQ_GRID_QUANTIZE_BINDINGS, crate::quantize::IQ_GRID_QUANTIZE_PUSH_BYTES;
    quantize_kt: QUANTIZE_KT, crate::quantize::KT_QUANTIZE_BINDINGS, crate::quantize::KT_QUANTIZE_PUSH_BYTES;
    quantize_tq: QUANTIZE_TQ, crate::quantize::QUANTIZE_WEIGHT_BINDINGS, crate::quantize::QUANTIZE_WEIGHT_PUSH_BYTES;
}

impl WeightEncoders {
    fn built<'a>(
        &self,
        slot: &'a std::sync::OnceLock<Pipeline>,
        device: &crate::kit::Device,
        spec: PipelineSpec,
    ) -> Result<&'a Pipeline> {
        if let Some(pipeline) = slot.get() {
            return Ok(pipeline);
        }
        let _building = self.building.lock().expect("weight encoders poisoned");
        if let Some(pipeline) = slot.get() {
            return Ok(pipeline);
        }
        let cache = PipelineCache::open(device)?;
        let built = cache.build_all(device, &[spec]);
        cache.finish(device);
        let pipeline = built?.pop().expect("a pipeline a spec");
        Ok(slot.get_or_init(|| pipeline))
    }
}

kernels! {
    mat_vecs_q8_0: MUL_MAT_VECS_Q8_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    embed_q8_0: EMBED_Q8_0, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_q5_0: EMBED_Q5_0, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_q4_0: EMBED_Q4_0, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_q4_1: EMBED_Q4_1, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_q5_1: EMBED_Q5_1, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_q4_k: EMBED_Q4_K, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_q5_k: EMBED_Q5_K, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_q6_k: EMBED_Q6_K, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_iq4_xs: EMBED_IQ4_XS, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_iq4_nl: EMBED_IQ4_NL, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_nvfp4: EMBED_NVFP4, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_iq4_ks: EMBED_IQ4_KS, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_iq3_s: EMBED_IQ3_S, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_iq2_xxs: EMBED_IQ2_XXS, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_iq2_xs: EMBED_IQ2_XS, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_iq2_s: EMBED_IQ2_S, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_iq3_xxs: EMBED_IQ3_XXS, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_iq1_s: EMBED_IQ1_S, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_iq1_m: EMBED_IQ1_M, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_iq2_k: EMBED_IQ2_K, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_iq3_k: EMBED_IQ3_K, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_iq4_k: EMBED_IQ4_K, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_iq2_ks: EMBED_IQ2_KS, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_iq3_ks: EMBED_IQ3_KS, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_iq4_kss: EMBED_IQ4_KSS, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_iq2_kl: EMBED_IQ2_KL, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_iq1_kt: EMBED_IQ1_KT, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_iq2_kt: EMBED_IQ2_KT, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_iq3_kt: EMBED_IQ3_KT, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_iq4_kt: EMBED_IQ4_KT, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_iq5_k: EMBED_IQ5_K, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_iq6_k: EMBED_IQ6_K, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_iq5_ks: EMBED_IQ5_KS, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_tq1_0: EMBED_TQ1_0, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_tq2_0: EMBED_TQ2_0, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_q1_0: EMBED_Q1_0, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_q2_0: EMBED_Q2_0, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_ptq1_0: EMBED_PTQ1_0, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_q3_k: EMBED_Q3_K, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_q2_k: EMBED_Q2_K, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_q8_k: EMBED_Q8_K, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    embed_mxfp4: EMBED_MXFP4, EMBED_BINDINGS, EMBED_PUSH_BYTES;
    mat_vecs_q5_0: MUL_MAT_VECS_Q5_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_q4_0: MUL_MAT_VECS_Q4_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_long_q4_0: MUL_MAT_VECS_LONG_Q4_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_pair_q4_0: MUL_MAT_VECS_PAIR_Q4_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_long_q8_0: MUL_MAT_VECS_LONG_Q8_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_short_q6_k: MUL_MAT_VECS_SHORT_Q6_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_q4_1: MUL_MAT_VECS_Q4_1, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_q5_1: MUL_MAT_VECS_Q5_1, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_q4_k: MUL_MAT_VECS_Q4_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_q5_k: MUL_MAT_VECS_Q5_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_q6_k: MUL_MAT_VECS_Q6_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_iq4_xs: MUL_MAT_VECS_IQ4_XS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_iq4_nl: MUL_MAT_VECS_IQ4_NL, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_nvfp4: MUL_MAT_VECS_NVFP4, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_iq4_ks: MUL_MAT_VECS_IQ4_KS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_iq3_s: MUL_MAT_VECS_IQ3_S, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_iq2_xxs: MUL_MAT_VECS_IQ2_XXS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_iq2_xs: MUL_MAT_VECS_IQ2_XS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_iq2_s: MUL_MAT_VECS_IQ2_S, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_iq3_xxs: MUL_MAT_VECS_IQ3_XXS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_iq1_s: MUL_MAT_VECS_IQ1_S, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_iq1_m: MUL_MAT_VECS_IQ1_M, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_iq2_k: MUL_MAT_VECS_IQ2_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_iq3_k: MUL_MAT_VECS_IQ3_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_iq4_k: MUL_MAT_VECS_IQ4_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_iq2_ks: MUL_MAT_VECS_IQ2_KS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_iq3_ks: MUL_MAT_VECS_IQ3_KS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_iq4_kss: MUL_MAT_VECS_IQ4_KSS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_iq2_kl: MUL_MAT_VECS_IQ2_KL, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_iq1_kt: MUL_MAT_VECS_IQ1_KT, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_iq2_kt: MUL_MAT_VECS_IQ2_KT, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_iq3_kt: MUL_MAT_VECS_IQ3_KT, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_iq4_kt: MUL_MAT_VECS_IQ4_KT, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_iq5_k: MUL_MAT_VECS_IQ5_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_iq6_k: MUL_MAT_VECS_IQ6_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_iq5_ks: MUL_MAT_VECS_IQ5_KS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_tq1_0: MUL_MAT_VECS_TQ1_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_tq2_0: MUL_MAT_VECS_TQ2_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_q1_0: MUL_MAT_VECS_Q1_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_q2_0: MUL_MAT_VECS_Q2_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_ptq1_0: MUL_MAT_VECS_PTQ1_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_q3_k: MUL_MAT_VECS_Q3_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_q2_k: MUL_MAT_VECS_Q2_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_q8_k: MUL_MAT_VECS_Q8_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_mxfp4: MUL_MAT_VECS_MXFP4, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    glu_mat_vecs_q8_0: MUL_MAT_VECS_GLU_Q8_0, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_q8_0_q8: MUL_MAT_VECS_GLU_Q8_0_Q8, GLU_Q8_BINDINGS, GLU_Q8_PUSH_BYTES;
    glu_mat_vecs_q5_0: MUL_MAT_VECS_GLU_Q5_0, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_q4_0: MUL_MAT_VECS_GLU_Q4_0, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_q4_1: MUL_MAT_VECS_GLU_Q4_1, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_q5_1: MUL_MAT_VECS_GLU_Q5_1, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_q4_k: MUL_MAT_VECS_GLU_Q4_K, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_q5_k: MUL_MAT_VECS_GLU_Q5_K, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_q6_k: MUL_MAT_VECS_GLU_Q6_K, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_iq4_xs: MUL_MAT_VECS_GLU_IQ4_XS, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_iq4_nl: MUL_MAT_VECS_GLU_IQ4_NL, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_nvfp4: MUL_MAT_VECS_GLU_NVFP4, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_iq4_ks: MUL_MAT_VECS_GLU_IQ4_KS, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_iq3_s: MUL_MAT_VECS_GLU_IQ3_S, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_iq2_xxs: MUL_MAT_VECS_GLU_IQ2_XXS, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_iq2_xs: MUL_MAT_VECS_GLU_IQ2_XS, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_iq2_s: MUL_MAT_VECS_GLU_IQ2_S, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_iq3_xxs: MUL_MAT_VECS_GLU_IQ3_XXS, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_iq1_s: MUL_MAT_VECS_GLU_IQ1_S, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_iq1_m: MUL_MAT_VECS_GLU_IQ1_M, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_iq2_k: MUL_MAT_VECS_GLU_IQ2_K, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_iq3_k: MUL_MAT_VECS_GLU_IQ3_K, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_iq4_k: MUL_MAT_VECS_GLU_IQ4_K, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_iq2_ks: MUL_MAT_VECS_GLU_IQ2_KS, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_iq3_ks: MUL_MAT_VECS_GLU_IQ3_KS, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_iq4_kss: MUL_MAT_VECS_GLU_IQ4_KSS, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_iq2_kl: MUL_MAT_VECS_GLU_IQ2_KL, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_iq1_kt: MUL_MAT_VECS_GLU_IQ1_KT, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_iq2_kt: MUL_MAT_VECS_GLU_IQ2_KT, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_iq3_kt: MUL_MAT_VECS_GLU_IQ3_KT, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_iq4_kt: MUL_MAT_VECS_GLU_IQ4_KT, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_iq5_k: MUL_MAT_VECS_GLU_IQ5_K, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_iq6_k: MUL_MAT_VECS_GLU_IQ6_K, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_iq5_ks: MUL_MAT_VECS_GLU_IQ5_KS, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_tq1_0: MUL_MAT_VECS_GLU_TQ1_0, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_tq2_0: MUL_MAT_VECS_GLU_TQ2_0, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_q1_0: MUL_MAT_VECS_GLU_Q1_0, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_q2_0: MUL_MAT_VECS_GLU_Q2_0, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_ptq1_0: MUL_MAT_VECS_GLU_PTQ1_0, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_q3_k: MUL_MAT_VECS_GLU_Q3_K, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_q2_k: MUL_MAT_VECS_GLU_Q2_K, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_q8_k: MUL_MAT_VECS_GLU_Q8_K, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_mxfp4: MUL_MAT_VECS_GLU_MXFP4, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    mat_vecs_multi_q8_0: MUL_MAT_VECS_MULTI_Q8_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_wide_q8_0: MUL_MAT_VECS_MULTI_Q8_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_q5_0: MUL_MAT_VECS_MULTI_Q5_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_wide_q5_0: MUL_MAT_VECS_MULTI_Q5_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_q4_0: MUL_MAT_VECS_MULTI_Q4_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_wide_q4_0: MUL_MAT_VECS_MULTI_Q4_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_q4_1: MUL_MAT_VECS_MULTI_Q4_1, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_wide_q4_1: MUL_MAT_VECS_MULTI_Q4_1, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_q5_1: MUL_MAT_VECS_MULTI_Q5_1, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_wide_q5_1: MUL_MAT_VECS_MULTI_Q5_1, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_q4_k: MUL_MAT_VECS_MULTI_Q4_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_wide_q4_k: MUL_MAT_VECS_MULTI_Q4_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_q5_k: MUL_MAT_VECS_MULTI_Q5_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_wide_q5_k: MUL_MAT_VECS_MULTI_Q5_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_q6_k: MUL_MAT_VECS_MULTI_Q6_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_wide_q6_k: MUL_MAT_VECS_MULTI_Q6_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_iq4_xs: MUL_MAT_VECS_MULTI_IQ4_XS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_wide_iq4_xs: MUL_MAT_VECS_MULTI_IQ4_XS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_iq4_nl: MUL_MAT_VECS_MULTI_IQ4_NL, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_nvfp4: MUL_MAT_VECS_MULTI_NVFP4, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_wide_iq4_nl: MUL_MAT_VECS_MULTI_IQ4_NL, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_nvfp4: MUL_MAT_VECS_MULTI_NVFP4, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_iq4_ks: MUL_MAT_VECS_MULTI_IQ4_KS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_wide_iq4_ks: MUL_MAT_VECS_MULTI_IQ4_KS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_iq3_s: MUL_MAT_VECS_MULTI_IQ3_S, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_iq2_xxs: MUL_MAT_VECS_MULTI_IQ2_XXS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_iq2_xs: MUL_MAT_VECS_MULTI_IQ2_XS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_iq2_s: MUL_MAT_VECS_MULTI_IQ2_S, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_iq3_xxs: MUL_MAT_VECS_MULTI_IQ3_XXS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_iq1_s: MUL_MAT_VECS_MULTI_IQ1_S, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_iq1_m: MUL_MAT_VECS_MULTI_IQ1_M, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_iq2_k: MUL_MAT_VECS_MULTI_IQ2_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_iq3_k: MUL_MAT_VECS_MULTI_IQ3_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_iq4_k: MUL_MAT_VECS_MULTI_IQ4_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_iq2_ks: MUL_MAT_VECS_MULTI_IQ2_KS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_iq3_ks: MUL_MAT_VECS_MULTI_IQ3_KS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_iq4_kss: MUL_MAT_VECS_MULTI_IQ4_KSS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_iq2_kl: MUL_MAT_VECS_MULTI_IQ2_KL, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_iq1_kt: MUL_MAT_VECS_MULTI_IQ1_KT, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_iq2_kt: MUL_MAT_VECS_MULTI_IQ2_KT, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_iq3_kt: MUL_MAT_VECS_MULTI_IQ3_KT, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_iq4_kt: MUL_MAT_VECS_MULTI_IQ4_KT, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_iq5_k: MUL_MAT_VECS_MULTI_IQ5_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_iq6_k: MUL_MAT_VECS_MULTI_IQ6_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_iq5_ks: MUL_MAT_VECS_MULTI_IQ5_KS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_tq1_0: MUL_MAT_VECS_MULTI_TQ1_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_tq2_0: MUL_MAT_VECS_MULTI_TQ2_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_q1_0: MUL_MAT_VECS_MULTI_Q1_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_q2_0: MUL_MAT_VECS_MULTI_Q2_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_ptq1_0: MUL_MAT_VECS_MULTI_PTQ1_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_wide_iq3_s: MUL_MAT_VECS_MULTI_IQ3_S, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_iq2_xxs: MUL_MAT_VECS_MULTI_IQ2_XXS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_iq2_xs: MUL_MAT_VECS_MULTI_IQ2_XS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_iq2_s: MUL_MAT_VECS_MULTI_IQ2_S, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_iq3_xxs: MUL_MAT_VECS_MULTI_IQ3_XXS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_iq1_s: MUL_MAT_VECS_MULTI_IQ1_S, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_iq1_m: MUL_MAT_VECS_MULTI_IQ1_M, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_iq2_k: MUL_MAT_VECS_MULTI_IQ2_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_iq3_k: MUL_MAT_VECS_MULTI_IQ3_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_iq4_k: MUL_MAT_VECS_MULTI_IQ4_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_iq2_ks: MUL_MAT_VECS_MULTI_IQ2_KS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_iq3_ks: MUL_MAT_VECS_MULTI_IQ3_KS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_iq4_kss: MUL_MAT_VECS_MULTI_IQ4_KSS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_iq2_kl: MUL_MAT_VECS_MULTI_IQ2_KL, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_iq1_kt: MUL_MAT_VECS_MULTI_IQ1_KT, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_iq2_kt: MUL_MAT_VECS_MULTI_IQ2_KT, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_iq3_kt: MUL_MAT_VECS_MULTI_IQ3_KT, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_iq4_kt: MUL_MAT_VECS_MULTI_IQ4_KT, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_iq5_k: MUL_MAT_VECS_MULTI_IQ5_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_iq6_k: MUL_MAT_VECS_MULTI_IQ6_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_iq5_ks: MUL_MAT_VECS_MULTI_IQ5_KS, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_tq1_0: MUL_MAT_VECS_MULTI_TQ1_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_tq2_0: MUL_MAT_VECS_MULTI_TQ2_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_q1_0: MUL_MAT_VECS_MULTI_Q1_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_q2_0: MUL_MAT_VECS_MULTI_Q2_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_ptq1_0: MUL_MAT_VECS_MULTI_PTQ1_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_q3_k: MUL_MAT_VECS_MULTI_Q3_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_q2_k: MUL_MAT_VECS_MULTI_Q2_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_q8_k: MUL_MAT_VECS_MULTI_Q8_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_wide_q3_k: MUL_MAT_VECS_MULTI_Q3_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_q2_k: MUL_MAT_VECS_MULTI_Q2_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_wide_q8_k: MUL_MAT_VECS_MULTI_Q8_K, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_mxfp4: MUL_MAT_VECS_MULTI_MXFP4, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_wide_mxfp4: MUL_MAT_VECS_MULTI_MXFP4, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, WIDE;
    mat_vecs_multi_long_q8_0: MUL_MAT_VECS_MULTI_LONG_Q8_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    mat_vecs_multi_long_q4_0: MUL_MAT_VECS_MULTI_LONG_Q4_0, MATVECS_BINDINGS, MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_q8_0: MUL_MAT_VECS_GLU_MULTI_Q8_0, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_q5_0: MUL_MAT_VECS_GLU_MULTI_Q5_0, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_q4_0: MUL_MAT_VECS_GLU_MULTI_Q4_0, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_q4_1: MUL_MAT_VECS_GLU_MULTI_Q4_1, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_q5_1: MUL_MAT_VECS_GLU_MULTI_Q5_1, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_q4_k: MUL_MAT_VECS_GLU_MULTI_Q4_K, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_q5_k: MUL_MAT_VECS_GLU_MULTI_Q5_K, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_q6_k: MUL_MAT_VECS_GLU_MULTI_Q6_K, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_iq4_xs: MUL_MAT_VECS_GLU_MULTI_IQ4_XS, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_iq4_nl: MUL_MAT_VECS_GLU_MULTI_IQ4_NL, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_nvfp4: MUL_MAT_VECS_GLU_MULTI_NVFP4, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_iq4_ks: MUL_MAT_VECS_GLU_MULTI_IQ4_KS, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_iq3_s: MUL_MAT_VECS_GLU_MULTI_IQ3_S, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_iq2_xxs: MUL_MAT_VECS_GLU_MULTI_IQ2_XXS, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_iq2_xs: MUL_MAT_VECS_GLU_MULTI_IQ2_XS, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_iq2_s: MUL_MAT_VECS_GLU_MULTI_IQ2_S, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_iq3_xxs: MUL_MAT_VECS_GLU_MULTI_IQ3_XXS, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_iq1_s: MUL_MAT_VECS_GLU_MULTI_IQ1_S, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_iq1_m: MUL_MAT_VECS_GLU_MULTI_IQ1_M, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_iq2_k: MUL_MAT_VECS_GLU_MULTI_IQ2_K, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_iq3_k: MUL_MAT_VECS_GLU_MULTI_IQ3_K, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_iq4_k: MUL_MAT_VECS_GLU_MULTI_IQ4_K, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_iq2_ks: MUL_MAT_VECS_GLU_MULTI_IQ2_KS, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_iq3_ks: MUL_MAT_VECS_GLU_MULTI_IQ3_KS, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_iq4_kss: MUL_MAT_VECS_GLU_MULTI_IQ4_KSS, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_iq2_kl: MUL_MAT_VECS_GLU_MULTI_IQ2_KL, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_iq1_kt: MUL_MAT_VECS_GLU_MULTI_IQ1_KT, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_iq2_kt: MUL_MAT_VECS_GLU_MULTI_IQ2_KT, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_iq3_kt: MUL_MAT_VECS_GLU_MULTI_IQ3_KT, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_iq4_kt: MUL_MAT_VECS_GLU_MULTI_IQ4_KT, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_iq5_k: MUL_MAT_VECS_GLU_MULTI_IQ5_K, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_iq6_k: MUL_MAT_VECS_GLU_MULTI_IQ6_K, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_iq5_ks: MUL_MAT_VECS_GLU_MULTI_IQ5_KS, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_tq1_0: MUL_MAT_VECS_GLU_MULTI_TQ1_0, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_tq2_0: MUL_MAT_VECS_GLU_MULTI_TQ2_0, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_q1_0: MUL_MAT_VECS_GLU_MULTI_Q1_0, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_q2_0: MUL_MAT_VECS_GLU_MULTI_Q2_0, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_ptq1_0: MUL_MAT_VECS_GLU_MULTI_PTQ1_0, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_q3_k: MUL_MAT_VECS_GLU_MULTI_Q3_K, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_q2_k: MUL_MAT_VECS_GLU_MULTI_Q2_K, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_q8_k: MUL_MAT_VECS_GLU_MULTI_Q8_K, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_mxfp4: MUL_MAT_VECS_GLU_MULTI_MXFP4, GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES;
    glu_mat_vecs_multi_q8_0_q8: MUL_MAT_VECS_GLU_MULTI_Q8_0_Q8, GLU_Q8_BINDINGS, GLU_Q8_PUSH_BYTES;
    quantize_q8_1: QUANTIZE_Q8_1, QUANTIZE_BINDINGS, QUANTIZE_PUSH_BYTES;
    quantize_q8_1_bf16: QUANTIZE_Q8_1, QUANTIZE_BINDINGS, QUANTIZE_PUSH_BYTES, X_BF16;
    quantize_q8_1_f16: QUANTIZE_Q8_1, QUANTIZE_BINDINGS, QUANTIZE_PUSH_BYTES, X_F16;
    quantize_fragments: QUANTIZE_Q8_1, QUANTIZE_BINDINGS, QUANTIZE_PUSH_BYTES, X_FRAGMENTS;
    quantize_fragments_bf16: QUANTIZE_Q8_1, QUANTIZE_BINDINGS, QUANTIZE_PUSH_BYTES, X_BF16 | X_FRAGMENTS;
    quantize_fragments_f16: QUANTIZE_Q8_1, QUANTIZE_BINDINGS, QUANTIZE_PUSH_BYTES, X_F16 | X_FRAGMENTS;
    widen_f16: WIDEN_F16, CONVERT_BINDINGS, CONVERT_PUSH_BYTES;
    widen_u32: WIDEN_U32, CONVERT_BINDINGS, CONVERT_PUSH_BYTES;
    widen_u32_i64: WIDEN_U32_I64, CONVERT_BINDINGS, CONVERT_PUSH_BYTES;
    widen_u8: WIDEN_U8, CONVERT_BINDINGS, CONVERT_PUSH_BYTES;
    to_u32: TO_U32, CONVERT_BINDINGS, CONVERT_PUSH_BYTES;
    convert_bf16: CONVERT_BF16, CONVERT_BINDINGS, CONVERT_BF16_PUSH_BYTES;
    convert_half_f16: CONVERT_BF16, CONVERT_BINDINGS, CONVERT_BF16_PUSH_BYTES, HALF_F16;
    convert_i64: CONVERT_I64, CONVERT_BINDINGS, CONVERT_BF16_PUSH_BYTES;
    mul_mm_q8_0: MUL_MM_Q8_0, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_q5_0: MUL_MM_Q5_0, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_q4_0: MUL_MM_Q4_0, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_q4_1: MUL_MM_Q4_1, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_q5_1: MUL_MM_Q5_1, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_q4_k: MUL_MM_Q4_K, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_q5_k: MUL_MM_Q5_K, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_q6_k: MUL_MM_Q6_K, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_iq4_xs: MUL_MM_IQ4_XS, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_iq4_nl: MUL_MM_IQ4_NL, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_nvfp4: MUL_MM_NVFP4, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_iq4_ks: MUL_MM_IQ4_KS, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_iq3_s: MUL_MM_IQ3_S, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_iq2_xxs: MUL_MM_IQ2_XXS, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_iq2_xs: MUL_MM_IQ2_XS, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_iq2_s: MUL_MM_IQ2_S, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_iq3_xxs: MUL_MM_IQ3_XXS, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_iq1_s: MUL_MM_IQ1_S, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_iq1_m: MUL_MM_IQ1_M, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_iq2_k: MUL_MM_IQ2_K, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_iq3_k: MUL_MM_IQ3_K, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_iq4_k: MUL_MM_IQ4_K, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_iq2_ks: MUL_MM_IQ2_KS, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_iq3_ks: MUL_MM_IQ3_KS, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_iq4_kss: MUL_MM_IQ4_KSS, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_iq2_kl: MUL_MM_IQ2_KL, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_iq1_kt: MUL_MM_IQ1_KT, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_iq2_kt: MUL_MM_IQ2_KT, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_iq3_kt: MUL_MM_IQ3_KT, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_iq4_kt: MUL_MM_IQ4_KT, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_iq5_k: MUL_MM_IQ5_K, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_iq6_k: MUL_MM_IQ6_K, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_iq5_ks: MUL_MM_IQ5_KS, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_tq1_0: MUL_MM_TQ1_0, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_tq2_0: MUL_MM_TQ2_0, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_q1_0: MUL_MM_Q1_0, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_q2_0: MUL_MM_Q2_0, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_ptq1_0: MUL_MM_PTQ1_0, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_q3_k: MUL_MM_Q3_K, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_q2_k: MUL_MM_Q2_K, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_q8_k: MUL_MM_Q8_K, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    mul_mm_mxfp4: MUL_MM_MXFP4, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES;
    map_f32: MAP_F32, MAP_BINDINGS, MAP_PUSH_BYTES;
    map_bf16: MAP_BF16, MAP_BINDINGS, MAP_PUSH_BYTES;
    map_f16: MAP_BF16, MAP_BINDINGS, MAP_PUSH_BYTES, HALF_F16;
    copy_b32: COPY_B32, MAP_BINDINGS, MAP_PUSH_BYTES;
    copy_b16: COPY_B16, MAP_BINDINGS, MAP_PUSH_BYTES;
    copy_b8: COPY_B8, MAP_BINDINGS, MAP_PUSH_BYTES;
    cmp_f32: CMP_F32, MAP_BINDINGS, MAP_PUSH_BYTES;
    cmp_bf16: CMP_BF16, MAP_BINDINGS, MAP_PUSH_BYTES;
    cmp_f16: CMP_BF16, MAP_BINDINGS, MAP_PUSH_BYTES, HALF_F16;
    cmp_u32: CMP_U32, MAP_BINDINGS, MAP_PUSH_BYTES;
    cmp_i64: CMP_I64, MAP_BINDINGS, MAP_PUSH_BYTES;
    map_u32: MAP_U32, MAP_BINDINGS, MAP_PUSH_BYTES;
    map_i64: MAP_I64, MAP_BINDINGS, MAP_PUSH_BYTES;
    where_b32: WHERE_B32, crate::map::WHERE_BINDINGS, crate::map::WHERE_PUSH_BYTES;
    where_b16: WHERE_B16, crate::map::WHERE_BINDINGS, crate::map::WHERE_PUSH_BYTES;
    rows_f32: ROWS_F32, ops::ROWS_BINDINGS, ops::ROWS_PUSH_BYTES;
    rows_bf16: ROWS_BF16, ops::ROWS_BINDINGS, ops::ROWS_PUSH_BYTES;
    rows_f16: ROWS_BF16, ops::ROWS_BINDINGS, ops::ROWS_PUSH_BYTES, HALF_F16;
    rows_u32: ROWS_U32, ops::ROWS_U32_BINDINGS, ops::ROWS_U32_PUSH_BYTES;
    nonzero_count: NONZERO_COUNT, ops::NONZERO_COUNT_BINDINGS, ops::NONZERO_COUNT_PUSH_BYTES;
    nonzero_write: NONZERO_WRITE, ops::NONZERO_WRITE_BINDINGS, ops::NONZERO_WRITE_PUSH_BYTES;
    gsplat_project_fwd: GSPLAT_PROJECT_FWD, gsplat::PROJECT_FWD_BINDINGS, gsplat::PROJECT_FWD_PUSH_BYTES;
    gsplat_project_bwd: GSPLAT_PROJECT_BWD, gsplat::PROJECT_BWD_BINDINGS, gsplat::PROJECT_BWD_PUSH_BYTES;
    gsplat_tile_count: GSPLAT_TILE_COUNT, gsplat::TILE_COUNT_BINDINGS, gsplat::TILE_COUNT_PUSH_BYTES;
    gsplat_tile_scatter: GSPLAT_TILE_SCATTER, gsplat::TILE_SCATTER_BINDINGS, gsplat::TILE_SCATTER_PUSH_BYTES;
    gsplat_tile_sort: GSPLAT_TILE_SORT, gsplat::TILE_SORT_BINDINGS, gsplat::TILE_SORT_PUSH_BYTES;
    gsplat_bitonic_step: GSPLAT_BITONIC_STEP, gsplat::BITONIC_STEP_BINDINGS, gsplat::BITONIC_STEP_PUSH_BYTES;
    gsplat_raster_fwd: GSPLAT_RASTER_FWD, gsplat::RASTER_FWD_BINDINGS, gsplat::RASTER_FWD_PUSH_BYTES;
    gsplat_raster_bwd: GSPLAT_RASTER_BWD, gsplat::RASTER_BWD_BINDINGS, gsplat::RASTER_BWD_PUSH_BYTES;
    gsplat_densify_stats: GSPLAT_DENSIFY_STATS, gsplat::DENSIFY_STATS_BINDINGS, gsplat::DENSIFY_STATS_PUSH_BYTES;
    rms_norm_q8: RMS_NORM_Q8, ops::RMS_Q8_BINDINGS, ops::RMS_Q8_PUSH_BYTES;
    rms_norm_q8_bf16: RMS_NORM_Q8, ops::RMS_Q8_BINDINGS, ops::RMS_Q8_PUSH_BYTES, ACT_BF16;
    map_q8: MAP_Q8, crate::map::MAP_Q8_BINDINGS, MAP_PUSH_BYTES;
    index_b32: INDEX_B32, ops::BINDINGS, ops::INDEX_PUSH_BYTES;
    index_b16: INDEX_B16, ops::BINDINGS, ops::INDEX_PUSH_BYTES;
    index_b64: INDEX_B64, ops::BINDINGS, ops::INDEX_PUSH_BYTES;
    asort_rows_f32: ASORT_ROWS, sort::SORT_ROWS_BINDINGS, sort::SORT_ROWS_PUSH_BYTES, 0;
    asort_rows_bf16: ASORT_ROWS, sort::SORT_ROWS_BINDINGS, sort::SORT_ROWS_PUSH_BYTES, 1;
    asort_rows_f16: ASORT_ROWS, sort::SORT_ROWS_BINDINGS, sort::SORT_ROWS_PUSH_BYTES, 2;
    asort_rows_u32: ASORT_ROWS, sort::SORT_ROWS_BINDINGS, sort::SORT_ROWS_PUSH_BYTES, 3;
    asort_fill_f32: ASORT_FILL, sort::SORT_FILL_BINDINGS, sort::SORT_FILL_PUSH_BYTES, 0;
    asort_fill_bf16: ASORT_FILL, sort::SORT_FILL_BINDINGS, sort::SORT_FILL_PUSH_BYTES, 1;
    asort_fill_f16: ASORT_FILL, sort::SORT_FILL_BINDINGS, sort::SORT_FILL_PUSH_BYTES, 2;
    asort_fill_u32: ASORT_FILL, sort::SORT_FILL_BINDINGS, sort::SORT_FILL_PUSH_BYTES, 3;
    conv_fold: CONV_FOLD, spatial::CONV_FOLD_BINDINGS, spatial::CONV_FOLD_PUSH_BYTES;
    conv_transpose_f32: CONV_TRANSPOSE, spatial::CONV_TRANSPOSE_BINDINGS, spatial::CONV_TRANSPOSE_PUSH_BYTES, 0;
    conv_transpose_bf16: CONV_TRANSPOSE, spatial::CONV_TRANSPOSE_BINDINGS, spatial::CONV_TRANSPOSE_PUSH_BYTES, 1;
    conv_transpose_f16: CONV_TRANSPOSE, spatial::CONV_TRANSPOSE_BINDINGS, spatial::CONV_TRANSPOSE_PUSH_BYTES, 2;
    pool2d_f32: POOL2D, spatial::POOL_BINDINGS, spatial::POOL_PUSH_BYTES, 0;
    pool2d_bf16: POOL2D, spatial::POOL_BINDINGS, spatial::POOL_PUSH_BYTES, 1;
    pool2d_f16: POOL2D, spatial::POOL_BINDINGS, spatial::POOL_PUSH_BYTES, 2;
    upsample2d_f32: UPSAMPLE2D, spatial::UPSAMPLE_BINDINGS, spatial::UPSAMPLE_PUSH_BYTES, 0;
    upsample2d_bf16: UPSAMPLE2D, spatial::UPSAMPLE_BINDINGS, spatial::UPSAMPLE_PUSH_BYTES, 1;
    upsample2d_f16: UPSAMPLE2D, spatial::UPSAMPLE_BINDINGS, spatial::UPSAMPLE_PUSH_BYTES, 2;
    scatter_f32: SCATTER, scatter::SCATTER_BINDINGS, scatter::SCATTER_PUSH_BYTES, 0;
    scatter_bf16: SCATTER, scatter::SCATTER_BINDINGS, scatter::SCATTER_PUSH_BYTES, 1;
    scatter_f16: SCATTER, scatter::SCATTER_BINDINGS, scatter::SCATTER_PUSH_BYTES, 2;
    asort_step: ASORT_STEP, sort::SORT_STEP_BINDINGS, sort::SORT_STEP_PUSH_BYTES;
    asort_unpad: ASORT_UNPAD, sort::SORT_UNPAD_BINDINGS, sort::SORT_UNPAD_PUSH_BYTES;
    matmul_f32: MATMUL_F32, ops::BINDINGS, ops::MATMUL_PUSH_BYTES;
    conv2d_f32: CONV2D_F32, ops::BINDINGS, ops::CONV2D_PUSH_BYTES;
    conv2d_bf16: CONV2D_BF16, ops::BINDINGS, ops::CONV2D_PUSH_BYTES;
    conv2d_f16: CONV2D_BF16, ops::BINDINGS, ops::CONV2D_PUSH_BYTES, HALF_F16;
    im2col_bf16: IM2COL_BF16, ops::IM2COL_BINDINGS, ops::CONV2D_PUSH_BYTES;
    im2col_b32: IM2COL_B32, ops::IM2COL_BINDINGS, ops::CONV2D_PUSH_BYTES;
    matmul_f32_dot: MATMUL_F32_DOT, ops::BINDINGS, ops::MATMUL_PUSH_BYTES;
    fp8_mat_vec: FP8_MAT_VEC, crate::fp8::FP8_MATVEC_BINDINGS, crate::fp8::FP8_MATVEC_PUSH_BYTES;
    fp8_mat_vec_bf16: FP8_MAT_VEC, crate::fp8::FP8_MATVEC_BINDINGS, crate::fp8::FP8_MATVEC_PUSH_BYTES, ACT_BF16;
    fp8_mat_vec_f16: FP8_MAT_VEC, crate::fp8::FP8_MATVEC_BINDINGS, crate::fp8::FP8_MATVEC_PUSH_BYTES, TYPE_F16;
    fp8_dequant: FP8_DEQUANT, crate::fp8::FP8_DEQUANT_BINDINGS, crate::fp8::FP8_DEQUANT_PUSH_BYTES;
    fp8_dequant_bf16: FP8_DEQUANT_HALF, crate::fp8::FP8_DEQUANT_BINDINGS, crate::fp8::FP8_DEQUANT_PUSH_BYTES;
    fp8_dequant_f16: FP8_DEQUANT_HALF, crate::fp8::FP8_DEQUANT_BINDINGS, crate::fp8::FP8_DEQUANT_PUSH_BYTES, HALF_F16;
    bnb_dequant: BNB_DEQUANT, dequant::BNB_DEQUANT_BINDINGS, dequant::BNB_DEQUANT_PUSH_BYTES;
    afq_dequant: AFQ_DEQUANT, dequant::AFQ_DEQUANT_BINDINGS, dequant::AFQ_DEQUANT_PUSH_BYTES;
    bnb_dequant_bf16: BNB_DEQUANT_HALF, dequant::BNB_DEQUANT_BINDINGS, dequant::BNB_DEQUANT_PUSH_BYTES;
    bnb_dequant_f16: BNB_DEQUANT_HALF, dequant::BNB_DEQUANT_BINDINGS, dequant::BNB_DEQUANT_PUSH_BYTES, HALF_F16;
    hqq_dequant: HQQ_DEQUANT, dequant::HQQ_DEQUANT_BINDINGS, dequant::HQQ_DEQUANT_PUSH_BYTES;
    hqq_dequant_bf16: HQQ_DEQUANT_HALF, dequant::HQQ_DEQUANT_BINDINGS, dequant::HQQ_DEQUANT_PUSH_BYTES;
    hqq_dequant_f16: HQQ_DEQUANT_HALF, dequant::HQQ_DEQUANT_BINDINGS, dequant::HQQ_DEQUANT_PUSH_BYTES, HALF_F16;
    fv510_rotate: FV510_ROTATE, crate::fv510::FV510_ROTATE_BINDINGS, crate::fv510::FV510_ROTATE_PUSH_BYTES;
    fv510_tb_gemv: FV510_TB_GEMV, crate::fv510::FV510_TB_GEMV_BINDINGS, crate::fv510::FV510_TB_GEMV_PUSH_BYTES;
    fv510_tb_gather_gemv: FV510_TB_GATHER_GEMV, crate::fv510::FV510_TB_GATHER_GEMV_BINDINGS, crate::fv510::FV510_TB_GATHER_GEMV_PUSH_BYTES;
    fv510_group_count: FV510_GROUP_COUNT, crate::fv510::FV510_GROUP_COUNT_BINDINGS, crate::fv510::FV510_GROUP_COUNT_PUSH_BYTES;
    fv510_group_prefix: FV510_GROUP_PREFIX, crate::fv510::FV510_GROUP_PREFIX_BINDINGS, crate::fv510::FV510_GROUP_PREFIX_PUSH_BYTES;
    fv510_group_scatter: FV510_GROUP_SCATTER, crate::fv510::FV510_GROUP_SCATTER_BINDINGS, crate::fv510::FV510_GROUP_SCATTER_PUSH_BYTES;
    fv510_tb_grouped_gemm: FV510_TB_GROUPED_GEMM, crate::fv510::FV510_TB_GROUPED_GEMM_BINDINGS, crate::fv510::FV510_TB_GROUPED_GEMM_PUSH_BYTES;
    fv510_tb_dequant: FV510_TB_DEQUANT, crate::fv510::FV510_TB_DEQUANT_BINDINGS, crate::fv510::FV510_TB_DEQUANT_PUSH_BYTES;
    neutrino_nf_gemv_3: NEUTRINO_NF_GEMV, crate::fv510::NEUTRINO_NF_GEMV_BINDINGS, crate::fv510::NEUTRINO_NF_GEMV_PUSH_BYTES, 3;
    neutrino_nf_gemv_4: NEUTRINO_NF_GEMV, crate::fv510::NEUTRINO_NF_GEMV_BINDINGS, crate::fv510::NEUTRINO_NF_GEMV_PUSH_BYTES, 4;
    neutrino_nf_gemv_5: NEUTRINO_NF_GEMV, crate::fv510::NEUTRINO_NF_GEMV_BINDINGS, crate::fv510::NEUTRINO_NF_GEMV_PUSH_BYTES, 5;
    neutrino_nf_dequant: NEUTRINO_NF_DEQUANT, crate::fv510::NEUTRINO_NF_DEQUANT_BINDINGS, crate::fv510::NEUTRINO_NF_DEQUANT_PUSH_BYTES;
    neutrino_head_gather: NEUTRINO_HEAD_GATHER, crate::fv510::NEUTRINO_HEAD_GATHER_BINDINGS, crate::fv510::NEUTRINO_HEAD_GATHER_PUSH_BYTES;
    matmul_f32_dot_vec4: MATMUL_F32_DOT_VEC4, ops::BINDINGS, ops::MATMUL_PUSH_BYTES;
    matmul_bf16: MATMUL_BF16, ops::BINDINGS, ops::MATMUL_PUSH_BYTES;
    matmul_f16: MATMUL_BF16, ops::BINDINGS, ops::MATMUL_PUSH_BYTES, HALF_F16;
    matmul_bf16_dot: MATMUL_BF16_DOT, ops::BINDINGS, ops::MATMUL_PUSH_BYTES;
    matmul_f16_dot: MATMUL_BF16_DOT, ops::BINDINGS, ops::MATMUL_PUSH_BYTES, HALF_F16;
    matmul_bf16_dot_vec4: MATMUL_BF16_DOT_VEC4, ops::BINDINGS, ops::MATMUL_PUSH_BYTES;
    matmul_f16_dot_vec4: MATMUL_BF16_DOT_VEC4, ops::BINDINGS, ops::MATMUL_PUSH_BYTES, HALF_F16;
    matmul_f32_bf16_b_dot: MATMUL_F32_HALF_B_DOT, ops::BINDINGS, ops::MATMUL_PUSH_BYTES;
    matmul_f32_f16_b_dot: MATMUL_F32_HALF_B_DOT, ops::BINDINGS, ops::MATMUL_PUSH_BYTES, HALF_F16;
    matmul_f32_bf16_b_dot_vec4: MATMUL_F32_HALF_B_DOT_VEC4, ops::BINDINGS, ops::MATMUL_PUSH_BYTES;
    matmul_f32_f16_b_dot_vec4: MATMUL_F32_HALF_B_DOT_VEC4, ops::BINDINGS, ops::MATMUL_PUSH_BYTES, HALF_F16;
    matmul_f32_tiled: MATMUL_F32_TILED, ops::BINDINGS, ops::MATMUL_PUSH_BYTES;
    matmul_f32_tiled32: MATMUL_F32_TILED32, ops::BINDINGS, ops::MATMUL_PUSH_BYTES;
    matmul_f32_split: MATMUL_F32_SPLIT, ops::BINDINGS, ops::MATMUL_PUSH_BYTES => resident;
    matmul_f32_split_vec4: MATMUL_F32_SPLIT_VEC4, ops::BINDINGS, ops::MATMUL_PUSH_BYTES => resident;
    split_k_sum: SPLIT_K_SUM, SPLIT_K_SUM_BINDINGS, SPLIT_K_SUM_PUSH_BYTES;
    split_k_sum_bf16: SPLIT_K_SUM, SPLIT_K_SUM_BINDINGS, SPLIT_K_SUM_PUSH_BYTES, X_BF16;
    split_k_sum_f16: SPLIT_K_SUM, SPLIT_K_SUM_BINDINGS, SPLIT_K_SUM_PUSH_BYTES, TYPE_F16;
    ssm_conv_step: SSM_CONV_STEP, ops::CONV_STEP_BINDINGS, ops::CONV_STEP_PUSH_BYTES;
    ssm_conv_step_bf16: SSM_CONV_STEP, ops::CONV_STEP_BINDINGS, ops::CONV_STEP_PUSH_BYTES, ACT_BF16;
    ssm_conv_prompt: SSM_CONV_PROMPT, ops::CONV_STEP_BINDINGS, ops::CONV_STEP_PUSH_BYTES;
    ssm_conv_prompt_bf16: SSM_CONV_PROMPT, ops::CONV_STEP_BINDINGS, ops::CONV_STEP_PUSH_BYTES, ACT_BF16;
    short_conv_step: SHORT_CONV_STEP, ops::CONV_STEP_BINDINGS, ops::SHORT_CONV_STEP_PUSH_BYTES;
    row_norm: ROW_NORM, ops::ROW_NORM_BINDINGS, ops::ROW_NORM_PUSH_BYTES;
    depth_mix: DEPTH_MIX, ops::DEPTH_MIX_BINDINGS, ops::DEPTH_MIX_PUSH_BYTES;
    ssm_scan_step_1: SSM_SCAN_STEP, ops::SCAN_STEP_BINDINGS, ops::SCAN_STEP_PUSH_BYTES, 1;
    ssm_scan_step_2: SSM_SCAN_STEP, ops::SCAN_STEP_BINDINGS, ops::SCAN_STEP_PUSH_BYTES, 2;
    ssm_scan_step_4: SSM_SCAN_STEP, ops::SCAN_STEP_BINDINGS, ops::SCAN_STEP_PUSH_BYTES, 4;
    ssm_scan_step_8: SSM_SCAN_STEP, ops::SCAN_STEP_BINDINGS, ops::SCAN_STEP_PUSH_BYTES, 8;
    gdn_recurrence: GDN_RECURRENCE, ops::GDN_BINDINGS, ops::GDN_PUSH_BYTES;
    gdn_recurrence_bf16: GDN_RECURRENCE, ops::GDN_BINDINGS, ops::GDN_PUSH_BYTES, ACT_BF16;
    kda: KDA, ops::KDA_BINDINGS, ops::KDA_PUSH_BYTES;
    kda_bf16: KDA, ops::KDA_BINDINGS, ops::KDA_PUSH_BYTES, KDA_BF16;
    kda_f16: KDA, ops::KDA_BINDINGS, ops::KDA_PUSH_BYTES, KDA_F16;
    rwkv7_time_mix: RWKV7_TIME_MIX, ops::RWKV_BINDINGS, ops::RWKV_PUSH_BYTES;
    rwkv7_time_mix_bf16: RWKV7_TIME_MIX, ops::RWKV_BINDINGS, ops::RWKV_PUSH_BYTES, KDA_BF16;
    rwkv7_time_mix_f16: RWKV7_TIME_MIX, ops::RWKV_BINDINGS, ops::RWKV_PUSH_BYTES, KDA_F16;
    rwkv6_time_mix: RWKV6_TIME_MIX, ops::RWKV_BINDINGS, ops::RWKV_PUSH_BYTES;
    rwkv6_time_mix_bf16: RWKV6_TIME_MIX, ops::RWKV_BINDINGS, ops::RWKV_PUSH_BYTES, KDA_BF16;
    rwkv6_time_mix_f16: RWKV6_TIME_MIX, ops::RWKV_BINDINGS, ops::RWKV_PUSH_BYTES, KDA_F16;
    qrwkv6_time_mix: QRWKV6_TIME_MIX, ops::RWKV_BINDINGS, ops::RWKV_PUSH_BYTES;
    qrwkv6_time_mix_bf16: QRWKV6_TIME_MIX, ops::RWKV_BINDINGS, ops::RWKV_PUSH_BYTES, KDA_BF16;
    qrwkv6_time_mix_f16: QRWKV6_TIME_MIX, ops::RWKV_BINDINGS, ops::RWKV_PUSH_BYTES, KDA_F16;
    rope: ROPE, ops::ROPE_BINDINGS, ops::ROPE_PUSH_BYTES;
    rope_bf16: ROPE, ops::ROPE_BINDINGS, ops::ROPE_PUSH_BYTES, ACT_BF16;
    qkv_norm_rope: QKV_NORM_ROPE, ops::QKV_NORM_ROPE_BINDINGS, ops::QKV_NORM_ROPE_PUSH_BYTES;
    ssd_chunk_state: SSD_CHUNK_STATE, ops::SSD_BINDINGS, ops::SCAN_STEP_PUSH_BYTES;
    ssd_state_pass: SSD_STATE_PASS, ops::SSD_BINDINGS, ops::SCAN_STEP_PUSH_BYTES;
    ssd_chunk_out: SSD_CHUNK_OUT, ops::SSD_BINDINGS, ops::SCAN_STEP_PUSH_BYTES;
    moe_mat_vecs_q8_0: MOE_MAT_VECS_Q8_0, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_q5_0: MOE_MAT_VECS_Q5_0, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_q4_0: MOE_MAT_VECS_Q4_0, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_q4_1: MOE_MAT_VECS_Q4_1, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_q5_1: MOE_MAT_VECS_Q5_1, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_q4_k: MOE_MAT_VECS_Q4_K, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_q5_k: MOE_MAT_VECS_Q5_K, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_q6_k: MOE_MAT_VECS_Q6_K, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_iq4_xs: MOE_MAT_VECS_IQ4_XS, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_iq4_nl: MOE_MAT_VECS_IQ4_NL, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_nvfp4: MOE_MAT_VECS_NVFP4, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_iq4_ks: MOE_MAT_VECS_IQ4_KS, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_iq3_s: MOE_MAT_VECS_IQ3_S, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_iq2_xxs: MOE_MAT_VECS_IQ2_XXS, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_iq2_xs: MOE_MAT_VECS_IQ2_XS, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_iq2_s: MOE_MAT_VECS_IQ2_S, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_iq3_xxs: MOE_MAT_VECS_IQ3_XXS, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_iq1_s: MOE_MAT_VECS_IQ1_S, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_iq1_m: MOE_MAT_VECS_IQ1_M, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_iq2_k: MOE_MAT_VECS_IQ2_K, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_iq3_k: MOE_MAT_VECS_IQ3_K, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_iq4_k: MOE_MAT_VECS_IQ4_K, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_iq2_ks: MOE_MAT_VECS_IQ2_KS, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_iq3_ks: MOE_MAT_VECS_IQ3_KS, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_iq4_kss: MOE_MAT_VECS_IQ4_KSS, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_iq2_kl: MOE_MAT_VECS_IQ2_KL, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_iq1_kt: MOE_MAT_VECS_IQ1_KT, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_iq2_kt: MOE_MAT_VECS_IQ2_KT, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_iq3_kt: MOE_MAT_VECS_IQ3_KT, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_iq4_kt: MOE_MAT_VECS_IQ4_KT, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_iq5_k: MOE_MAT_VECS_IQ5_K, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_iq6_k: MOE_MAT_VECS_IQ6_K, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_iq5_ks: MOE_MAT_VECS_IQ5_KS, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_tq1_0: MOE_MAT_VECS_TQ1_0, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_tq2_0: MOE_MAT_VECS_TQ2_0, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_q1_0: MOE_MAT_VECS_Q1_0, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_q2_0: MOE_MAT_VECS_Q2_0, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_ptq1_0: MOE_MAT_VECS_PTQ1_0, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_q3_k: MOE_MAT_VECS_Q3_K, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_q2_k: MOE_MAT_VECS_Q2_K, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_q8_k: MOE_MAT_VECS_Q8_K, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_mxfp4: MOE_MAT_VECS_MXFP4, ops::MOE_MATVEC_BINDINGS, ops::MOE_MATVEC_PUSH_BYTES;
    moe_mat_vecs_split_q8_0: MOE_MAT_VECS_SPLIT_Q8_0, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_q5_0: MOE_MAT_VECS_SPLIT_Q5_0, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_q4_0: MOE_MAT_VECS_SPLIT_Q4_0, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_q4_1: MOE_MAT_VECS_SPLIT_Q4_1, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_q5_1: MOE_MAT_VECS_SPLIT_Q5_1, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_q4_k: MOE_MAT_VECS_SPLIT_Q4_K, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_q5_k: MOE_MAT_VECS_SPLIT_Q5_K, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_q6_k: MOE_MAT_VECS_SPLIT_Q6_K, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_iq4_xs: MOE_MAT_VECS_SPLIT_IQ4_XS, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_iq4_nl: MOE_MAT_VECS_SPLIT_IQ4_NL, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_nvfp4: MOE_MAT_VECS_SPLIT_NVFP4, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_iq4_ks: MOE_MAT_VECS_SPLIT_IQ4_KS, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_iq3_s: MOE_MAT_VECS_SPLIT_IQ3_S, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_iq2_xxs: MOE_MAT_VECS_SPLIT_IQ2_XXS, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_iq2_xs: MOE_MAT_VECS_SPLIT_IQ2_XS, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_iq2_s: MOE_MAT_VECS_SPLIT_IQ2_S, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_iq3_xxs: MOE_MAT_VECS_SPLIT_IQ3_XXS, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_iq1_s: MOE_MAT_VECS_SPLIT_IQ1_S, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_iq1_m: MOE_MAT_VECS_SPLIT_IQ1_M, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_iq2_k: MOE_MAT_VECS_SPLIT_IQ2_K, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_iq3_k: MOE_MAT_VECS_SPLIT_IQ3_K, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_iq4_k: MOE_MAT_VECS_SPLIT_IQ4_K, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_iq2_ks: MOE_MAT_VECS_SPLIT_IQ2_KS, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_iq3_ks: MOE_MAT_VECS_SPLIT_IQ3_KS, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_iq4_kss: MOE_MAT_VECS_SPLIT_IQ4_KSS, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_iq2_kl: MOE_MAT_VECS_SPLIT_IQ2_KL, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_iq1_kt: MOE_MAT_VECS_SPLIT_IQ1_KT, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_iq2_kt: MOE_MAT_VECS_SPLIT_IQ2_KT, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_iq3_kt: MOE_MAT_VECS_SPLIT_IQ3_KT, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_iq4_kt: MOE_MAT_VECS_SPLIT_IQ4_KT, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_iq5_k: MOE_MAT_VECS_SPLIT_IQ5_K, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_iq6_k: MOE_MAT_VECS_SPLIT_IQ6_K, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_iq5_ks: MOE_MAT_VECS_SPLIT_IQ5_KS, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_tq1_0: MOE_MAT_VECS_SPLIT_TQ1_0, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_tq2_0: MOE_MAT_VECS_SPLIT_TQ2_0, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_q1_0: MOE_MAT_VECS_SPLIT_Q1_0, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_q2_0: MOE_MAT_VECS_SPLIT_Q2_0, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_ptq1_0: MOE_MAT_VECS_SPLIT_PTQ1_0, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_q3_k: MOE_MAT_VECS_SPLIT_Q3_K, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_q2_k: MOE_MAT_VECS_SPLIT_Q2_K, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_q8_k: MOE_MAT_VECS_SPLIT_Q8_K, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_mat_vecs_split_mxfp4: MOE_MAT_VECS_SPLIT_MXFP4, ops::MOE_SPLIT_BINDINGS, ops::MOE_SPLIT_PUSH_BYTES;
    moe_sort: MOE_SORT, ops::MOE_SORT_BINDINGS, ops::MOE_SORT_PUSH_BYTES;
    qsa_gather: QSA_GATHER, ops::QSA_GATHER_BINDINGS, ops::QSA_GATHER_PUSH_BYTES;
    qsa_cache: QSA_CACHE, ops::QSA_CACHE_BINDINGS, ops::QSA_CACHE_PUSH_BYTES;
    qsa_gather_cached: QSA_GATHER_CACHED, ops::QSA_GATHER_CACHED_BINDINGS, ops::QSA_GATHER_PUSH_BYTES;
    qsa_cache_invalidate: QSA_CACHE_INVALIDATE, ops::QSA_INVALIDATE_BINDINGS, ops::QSA_INVALIDATE_PUSH_BYTES;
    hyper: HYPER, ops::HYPER_BINDINGS, ops::HYPER_PUSH_BYTES;
    moe_combine: MOE_COMBINE, ops::BINDINGS, ops::MOE_COMBINE_PUSH_BYTES;
    moe_combine_bf16: MOE_COMBINE, ops::BINDINGS, ops::MOE_COMBINE_PUSH_BYTES, ACT_BF16;
    moe_combine_f16: MOE_COMBINE, ops::BINDINGS, ops::MOE_COMBINE_PUSH_BYTES, TYPE_F16;
    moe_combine_bf16_bf16: MOE_COMBINE, ops::BINDINGS, ops::MOE_COMBINE_PUSH_BYTES, COMBINE_BF16_BF16;
    moe_combine_f16_f16: MOE_COMBINE, ops::BINDINGS, ops::MOE_COMBINE_PUSH_BYTES, COMBINE_F16_F16;
    hyper_bf16: HYPER, ops::HYPER_BINDINGS, ops::HYPER_PUSH_BYTES, ACT_BF16;
    hyper_inject_norm: HYPER_INJECT_NORM, ops::HYPER_INJECT_NORM_BINDINGS, ops::HYPER_INJECT_NORM_PUSH_BYTES;
    hyper_inject_norm_bf16: HYPER_INJECT_NORM, ops::HYPER_INJECT_NORM_BINDINGS, ops::HYPER_INJECT_NORM_PUSH_BYTES, ACT_BF16;
    gdn_chunk_inputs: GDN_CHUNK_INPUTS, ops::GDN_INPUTS_BINDINGS, ops::GDN_INPUTS_PUSH_BYTES;
    gdn_chunk_inputs_bf16: GDN_CHUNK_INPUTS, ops::GDN_INPUTS_BINDINGS, ops::GDN_INPUTS_PUSH_BYTES, ACT_BF16;
    gdn_chunk_prepare: GDN_CHUNK_PREPARE, ops::GDN_PREPARE_BINDINGS, ops::GDN_PREPARE_PUSH_BYTES;
    gdn_chunk_scan: GDN_CHUNK_SCAN, ops::GDN_SCAN_BINDINGS, ops::GDN_SCAN_PUSH_BYTES;
    gdn_chunk_scan_bf16: GDN_CHUNK_SCAN, ops::GDN_SCAN_BINDINGS, ops::GDN_SCAN_PUSH_BYTES, ACT_BF16;
    hyper_q8: HYPER_Q8, ops::HYPER_Q8_BINDINGS, ops::HYPER_Q8_PUSH_BYTES;
    hyper_q8_bf16: HYPER_Q8, ops::HYPER_Q8_BINDINGS, ops::HYPER_Q8_PUSH_BYTES, ACT_BF16;
    rows_split: ROWS_SPLIT, ops::ROWS_SPLIT_BINDINGS, ops::ROWS_SPLIT_PUSH_BYTES;
    softmax_split_f32: SOFTMAX_SPLIT_F32, ops::SOFTMAX_SPLIT_BINDINGS, ops::SOFTMAX_SPLIT_PUSH_BYTES;
    softmax_split_bf16: SOFTMAX_SPLIT_BF16, ops::SOFTMAX_SPLIT_BINDINGS, ops::SOFTMAX_SPLIT_PUSH_BYTES;
    softmax_split_f16: SOFTMAX_SPLIT_BF16, ops::SOFTMAX_SPLIT_BINDINGS, ops::SOFTMAX_SPLIT_PUSH_BYTES, HALF_F16;
    mat_vec_exact_q8_0: MAT_VEC_EXACT_Q8_0, ops::EXACT_BINDINGS, ops::EXACT_PUSH_BYTES;
    mat_vec_exact_q8_0_bf16: MAT_VEC_EXACT_Q8_0, ops::EXACT_BINDINGS, ops::EXACT_PUSH_BYTES, ACT_BF16;
    qsa_select_cells: QSA_SELECT_CELLS, ops::QSA_SELECT_BINDINGS, ops::QSA_SELECT_PUSH_BYTES;
    kv_dequant_f16: KV_DEQUANT_F16, ops::KV_DEQUANT_BINDINGS, ops::KV_DEQUANT_PUSH_BYTES;
    kv_gather: KV_GATHER, ops::KV_GATHER_BINDINGS, ops::KV_GATHER_PUSH_BYTES;
    qsa_scores_bf16: QSA_SCORES, ops::QSA_SCORES_BINDINGS, ops::QSA_SCORES_PUSH_BYTES;
    qsa_scores_f16: QSA_SCORES, ops::QSA_SCORES_BINDINGS, ops::QSA_SCORES_PUSH_BYTES, HALF_F16;
    qsa_keep_bits: QSA_KEEP_BITS, ops::QSA_KEEP_BITS_BINDINGS, ops::QSA_KEEP_BITS_PUSH_BYTES;
    qsa_decode_plan: QSA_DECODE_PLAN, ops::QSA_PLAN_BINDINGS, ops::QSA_PLAN_PUSH_BYTES;
    copy_rows: COPY_ROWS, ops::COPY_ROWS_BINDINGS, ops::COPY_ROWS_PUSH_BYTES;
    copy_rows_halves: COPY_ROWS, ops::COPY_ROWS_BINDINGS, ops::COPY_ROWS_PUSH_BYTES, COPY_HALVES;
    paged_rows_write: PAGED_ROWS_WRITE, ops::ROWS_WRITE_BINDINGS, ops::ROWS_WRITE_PUSH_BYTES;
    paged_rows_write_bf16: PAGED_ROWS_WRITE_F32, ops::ROWS_WRITE_BINDINGS, ops::ROWS_WRITE_PUSH_BYTES;
    paged_rows_write_f16: PAGED_ROWS_WRITE_F32, ops::ROWS_WRITE_BINDINGS, ops::ROWS_WRITE_PUSH_BYTES, HALF_F16;
    moe_mm_q8_0: MOE_MM_Q8_0, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_q5_0: MOE_MM_Q5_0, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_q4_0: MOE_MM_Q4_0, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_q4_1: MOE_MM_Q4_1, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_q5_1: MOE_MM_Q5_1, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_q4_k: MOE_MM_Q4_K, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_q5_k: MOE_MM_Q5_K, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_q6_k: MOE_MM_Q6_K, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_iq4_xs: MOE_MM_IQ4_XS, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_iq4_nl: MOE_MM_IQ4_NL, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_nvfp4: MOE_MM_NVFP4, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_iq4_ks: MOE_MM_IQ4_KS, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_iq3_s: MOE_MM_IQ3_S, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_iq2_xxs: MOE_MM_IQ2_XXS, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_iq2_xs: MOE_MM_IQ2_XS, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_iq2_s: MOE_MM_IQ2_S, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_iq3_xxs: MOE_MM_IQ3_XXS, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_iq1_s: MOE_MM_IQ1_S, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_iq1_m: MOE_MM_IQ1_M, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_iq2_k: MOE_MM_IQ2_K, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_iq3_k: MOE_MM_IQ3_K, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_iq4_k: MOE_MM_IQ4_K, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_iq2_ks: MOE_MM_IQ2_KS, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_iq3_ks: MOE_MM_IQ3_KS, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_iq4_kss: MOE_MM_IQ4_KSS, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_iq2_kl: MOE_MM_IQ2_KL, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_iq1_kt: MOE_MM_IQ1_KT, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_iq2_kt: MOE_MM_IQ2_KT, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_iq3_kt: MOE_MM_IQ3_KT, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_iq4_kt: MOE_MM_IQ4_KT, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_iq5_k: MOE_MM_IQ5_K, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_iq6_k: MOE_MM_IQ6_K, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_iq5_ks: MOE_MM_IQ5_KS, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_tq1_0: MOE_MM_TQ1_0, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_tq2_0: MOE_MM_TQ2_0, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_q1_0: MOE_MM_Q1_0, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_q2_0: MOE_MM_Q2_0, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_ptq1_0: MOE_MM_PTQ1_0, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_q3_k: MOE_MM_Q3_K, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_q2_k: MOE_MM_Q2_K, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_q8_k: MOE_MM_Q8_K, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_mm_mxfp4: MOE_MM_MXFP4, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES;
    moe_router: MOE_ROUTER, ops::ROUTER_BINDINGS, ops::ROUTER_PUSH_BYTES;
    moe_router_bf16: MOE_ROUTER, ops::ROUTER_BINDINGS, ops::ROUTER_PUSH_BYTES, ACT_BF16;
    moe_router_256: MOE_ROUTER_256, ops::ROUTER_BINDINGS, ops::ROUTER_PUSH_BYTES;
    moe_router_256_bf16: MOE_ROUTER_256, ops::ROUTER_BINDINGS, ops::ROUTER_PUSH_BYTES, ACT_BF16;
    moe_offload_route: MOE_OFFLOAD_ROUTE, ops::OFFLOAD_ROUTE_BINDINGS, ops::OFFLOAD_ROUTE_PUSH_BYTES;
    paged_cache_write: PAGED_CACHE_WRITE, ops::PAGED_WRITE_BINDINGS, ops::PAGED_WRITE_PUSH_BYTES;
    paged_cache_write_f16: PAGED_CACHE_WRITE_F16, ops::PAGED_WRITE_BINDINGS, ops::PAGED_WRITE_PUSH_BYTES;
    paged_cache_write_f16_bf16: PAGED_CACHE_WRITE_F16, ops::PAGED_WRITE_BINDINGS, ops::PAGED_WRITE_PUSH_BYTES, ACT_BF16;
    paged_cache_write_f16_f16: PAGED_CACHE_WRITE_F16, ops::PAGED_WRITE_BINDINGS, ops::PAGED_WRITE_PUSH_BYTES, TYPE_F16;
    paged_decode: PAGED_DECODE, ops::PAGED_DECODE_BINDINGS, ops::PAGED_DECODE_PUSH_BYTES;
    paged_decode_f16: PAGED_DECODE_F16, ops::PAGED_DECODE_BINDINGS, ops::PAGED_DECODE_PUSH_BYTES;
    paged_decode_reduce: PAGED_DECODE_REDUCE, ops::PAGED_REDUCE_BINDINGS, ops::PAGED_REDUCE_PUSH_BYTES;
    flash_attn: FLASH_ATTN, ops::FLASH_BINDINGS, ops::FLASH_PUSH_BYTES;
    flash_decode_split: FLASH_DECODE_SPLIT, ops::FLASH_BINDINGS, ops::FLASH_SPLIT_PUSH_BYTES;
    flash_decode_split_bf16: FLASH_DECODE_SPLIT_BF16, ops::FLASH_BINDINGS, ops::FLASH_SPLIT_PUSH_BYTES;
    flash_decode_split_f16: FLASH_DECODE_SPLIT_BF16, ops::FLASH_BINDINGS, ops::FLASH_SPLIT_PUSH_BYTES, HALF_F16;
    biased_decode: BIASED_DECODE, ops::FLASH_BINDINGS, ops::BIASED_DECODE_PUSH_BYTES;
    gated_rmsnorm: GATED_RMSNORM, ops::GATED_RMSNORM_BINDINGS, ops::GATED_RMSNORM_PUSH_BYTES;
    gated_rmsnorm_bf16: GATED_RMSNORM, ops::GATED_RMSNORM_BINDINGS, ops::GATED_RMSNORM_PUSH_BYTES, ACT_BF16;
    gated_rmsnorm_q8: GATED_RMSNORM_Q8, ops::GATED_Q8_BINDINGS, ops::GATED_Q8_PUSH_BYTES;
    gated_rmsnorm_q8_bf16: GATED_RMSNORM_Q8, ops::GATED_Q8_BINDINGS, ops::GATED_Q8_PUSH_BYTES, ACT_BF16;
    paged_prefill: PAGED_PREFILL, ops::PAGED_PREFILL_BINDINGS, ops::PAGED_PREFILL_PUSH_BYTES;
    paged_prefill_f16: PAGED_PREFILL_F16, ops::PAGED_PREFILL_BINDINGS, ops::PAGED_PREFILL_PUSH_BYTES;
    ranked_topk: RANKED_TOPK, ops::RANKED_BINDINGS, ops::RANKED_PUSH_BYTES;
    ranked_topk_part: RANKED_TOPK_PART, ops::RANKED_BINDINGS, ops::RANKED_PART_PUSH_BYTES;
    ranked_topk_part_bf16: RANKED_TOPK_PART_BF16, ops::RANKED_BINDINGS, ops::RANKED_PART_PUSH_BYTES;
    ranked_topk_part_f16: RANKED_TOPK_PART_BF16, ops::RANKED_BINDINGS, ops::RANKED_PART_PUSH_BYTES, HALF_F16;
    ranked_draw: RANKED_DRAW, ops::RANKED_DRAW_BINDINGS, ops::RANKED_DRAW_PUSH_BYTES;
    penalize: PENALIZE, ops::PENALIZE_BINDINGS, ops::PENALIZE_PUSH_BYTES;
    ms_deform_attn: MS_DEFORM_ATTN, ops::MS_DEFORM_ATTN_BINDINGS, ops::MS_DEFORM_ATTN_PUSH_BYTES;
    ms_deform_attn_bf16: MS_DEFORM_ATTN_BF16, ops::MS_DEFORM_ATTN_BINDINGS, ops::MS_DEFORM_ATTN_PUSH_BYTES;
    ms_deform_attn_f16: MS_DEFORM_ATTN_BF16, ops::MS_DEFORM_ATTN_BINDINGS, ops::MS_DEFORM_ATTN_PUSH_BYTES, HALF_F16;
    mask_to_box: MASK_TO_BOX, ops::MASK_TO_BOX_BINDINGS, ops::MASK_TO_BOX_PUSH_BYTES;
    paged_prefill_quant: PAGED_PREFILL_QUANT, ops::PAGED_PREFILL_BINDINGS, ops::PAGED_PREFILL_PUSH_BYTES;
    paged_prefill_h256: PAGED_PREFILL_H256, ops::PAGED_PREFILL_BINDINGS, ops::PAGED_PREFILL_PUSH_BYTES;
    paged_prefill_h256_f16: PAGED_PREFILL_H256_F16, ops::PAGED_PREFILL_BINDINGS, ops::PAGED_PREFILL_PUSH_BYTES;
    paged_prefill_h256_quant: PAGED_PREFILL_H256_QUANT, ops::PAGED_PREFILL_BINDINGS, ops::PAGED_PREFILL_PUSH_BYTES;
    // softcap.glsl's capped twins (constant 0 set)
    paged_prefill_capped: PAGED_PREFILL, ops::PAGED_PREFILL_BINDINGS, ops::PAGED_PREFILL_PUSH_BYTES, 1;
    paged_prefill_f16_capped: PAGED_PREFILL_F16, ops::PAGED_PREFILL_BINDINGS, ops::PAGED_PREFILL_PUSH_BYTES, 1;
    paged_prefill_quant_capped: PAGED_PREFILL_QUANT, ops::PAGED_PREFILL_BINDINGS, ops::PAGED_PREFILL_PUSH_BYTES, 1;
    paged_prefill_h256_capped: PAGED_PREFILL_H256, ops::PAGED_PREFILL_BINDINGS, ops::PAGED_PREFILL_PUSH_BYTES, 1;
    paged_prefill_h256_f16_capped: PAGED_PREFILL_H256_F16, ops::PAGED_PREFILL_BINDINGS, ops::PAGED_PREFILL_PUSH_BYTES, 1;
    paged_prefill_h256_quant_capped: PAGED_PREFILL_H256_QUANT, ops::PAGED_PREFILL_BINDINGS, ops::PAGED_PREFILL_PUSH_BYTES, 1;
    paged_decode_quant: PAGED_DECODE_QUANT, ops::PAGED_DECODE_BINDINGS, ops::PAGED_DECODE_PUSH_BYTES;
    paged_decode_h256: PAGED_DECODE_H256, ops::PAGED_DECODE_BINDINGS, ops::PAGED_DECODE_PUSH_BYTES;
    paged_decode_h256_quant: PAGED_DECODE_H256_QUANT, ops::PAGED_DECODE_BINDINGS, ops::PAGED_DECODE_PUSH_BYTES;
    paged_decode_quant_rows: PAGED_DECODE_QUANT_ROWS, ops::PAGED_DECODE_BINDINGS, ops::PAGED_DECODE_PUSH_BYTES;
    paged_decode_quant_rows_c32: PAGED_DECODE_QUANT_ROWS_C32, ops::PAGED_DECODE_BINDINGS, ops::PAGED_DECODE_PUSH_BYTES;
    paged_decode_h512: PAGED_DECODE_H512, ops::PAGED_DECODE_BINDINGS, ops::PAGED_DECODE_PUSH_BYTES;
    paged_decode_stream_f16: PAGED_DECODE_STREAM_F16, ops::PAGED_DECODE_BINDINGS, ops::PAGED_DECODE_PUSH_BYTES, 128;
    paged_decode_stream_c64_f16: PAGED_DECODE_STREAM_F16, ops::PAGED_DECODE_BINDINGS, ops::PAGED_DECODE_PUSH_BYTES, 64;
    paged_decode_stream_c32_f16: PAGED_DECODE_STREAM_F16, ops::PAGED_DECODE_BINDINGS, ops::PAGED_DECODE_PUSH_BYTES, 32;
    paged_decode_stream_wide_f16: PAGED_DECODE_STREAM_WIDE_F16, ops::PAGED_DECODE_BINDINGS, ops::PAGED_DECODE_PUSH_BYTES, 128;
    paged_decode_stream_wide_c64_f16: PAGED_DECODE_STREAM_WIDE_F16, ops::PAGED_DECODE_BINDINGS, ops::PAGED_DECODE_PUSH_BYTES, 64;
    paged_decode_stream_wide_c32_f16: PAGED_DECODE_STREAM_WIDE_F16, ops::PAGED_DECODE_BINDINGS, ops::PAGED_DECODE_PUSH_BYTES, 32;
    paged_decode_stream_wide_c16_f16: PAGED_DECODE_STREAM_WIDE_F16, ops::PAGED_DECODE_BINDINGS, ops::PAGED_DECODE_PUSH_BYTES, 16;
    paged_decode_h512_quant: PAGED_DECODE_H512_QUANT, ops::PAGED_DECODE_BINDINGS, ops::PAGED_DECODE_PUSH_BYTES;
    paged_cache_write_quant: PAGED_CACHE_WRITE_QUANT, ops::PAGED_WRITE_BINDINGS, ops::PAGED_WRITE_QUANT_PUSH_BYTES;
    paged_cache_write_quant_bf16: PAGED_CACHE_WRITE_QUANT, ops::PAGED_WRITE_BINDINGS, ops::PAGED_WRITE_QUANT_PUSH_BYTES, ACT_BF16;
    paged_cache_write_quant_f16: PAGED_CACHE_WRITE_QUANT, ops::PAGED_WRITE_BINDINGS, ops::PAGED_WRITE_QUANT_PUSH_BYTES, TYPE_F16;
    hadamard_32: HADAMARD_32, ops::HADAMARD_BINDINGS, ops::HADAMARD_PUSH_BYTES;
    hadamard_32_from_bf16: HADAMARD_32, ops::HADAMARD_BINDINGS, ops::HADAMARD_PUSH_BYTES, HADAMARD_FROM_BF16;
    hadamard_32_to_bf16: HADAMARD_32, ops::HADAMARD_BINDINGS, ops::HADAMARD_PUSH_BYTES, HADAMARD_TO_BF16;
    hadamard_32_from_f16: HADAMARD_32, ops::HADAMARD_BINDINGS, ops::HADAMARD_PUSH_BYTES, HADAMARD_FROM_F16;
    hadamard_32_to_f16: HADAMARD_32, ops::HADAMARD_BINDINGS, ops::HADAMARD_PUSH_BYTES, HADAMARD_TO_F16;
    hadamard_blocks: HADAMARD_BLOCKS, ops::HADAMARD_BLOCKS_BINDINGS, ops::HADAMARD_BLOCKS_PUSH_BYTES;
    hadamard_blocks_bf16: HADAMARD_BLOCKS, ops::HADAMARD_BLOCKS_BINDINGS, ops::HADAMARD_BLOCKS_PUSH_BYTES, ACT_BF16;
    hadamard_blocks_f16: HADAMARD_BLOCKS, ops::HADAMARD_BLOCKS_BINDINGS, ops::HADAMARD_BLOCKS_PUSH_BYTES, TYPE_F16;
}

impl Kernels {
    /// The paged-cache kernels for a cache of `shape`'s element type.
    // bf16 rows only into an f16 cache
    pub(crate) fn paged_cache_write(
        &self,
        shape: ops::CacheShape,
        half: Option<crate::Half>,
    ) -> &Pipeline {
        match (shape.f16, half) {
            (true, Some(crate::Half::Bf16)) => &self.paged_cache_write_f16_bf16,
            (true, Some(crate::Half::F16)) => &self.paged_cache_write_f16_f16,
            (true, None) => &self.paged_cache_write_f16,
            (false, _) => &self.paged_cache_write,
        }
    }

    // none for an f16 cache past 128-wide heads: the stream builds take every shape a plain one would
    pub(crate) fn paged_decode(&self, shape: ops::CacheShape) -> Option<&Pipeline> {
        if shape.head_size > ops::MAX_PAGED_WIDE_HEAD {
            return match (shape.quant.is_some(), shape.f16) {
                (true, _) => Some(&self.paged_decode_h512_quant),
                (false, true) => None,
                (false, false) => Some(&self.paged_decode_h512),
            };
        }
        let wide = shape.head_size > ops::MAX_PAGED_NARROW_HEAD;
        match (shape.quant.is_some(), shape.f16, wide) {
            (true, _, false) => Some(&self.paged_decode_quant),
            (true, _, true) => Some(&self.paged_decode_h256_quant),
            (false, true, false) => Some(&self.paged_decode_f16),
            (false, true, true) => None,
            (false, false, false) => Some(&self.paged_decode),
            (false, false, true) => Some(&self.paged_decode_h256),
        }
    }

    /// paged_decode_stream's build for `chunk` positions a workgroup (128, 64 or 32; and 16 where `wide`), on 512
    /// threads where `wide` (heads of a multiple of 256), else 128.
    pub(crate) fn paged_decode_stream(&self, chunk: usize, wide: bool) -> &Pipeline {
        match (wide, chunk) {
            (true, 16) => &self.paged_decode_stream_wide_c16_f16,
            (true, 32) => &self.paged_decode_stream_wide_c32_f16,
            (true, 64) => &self.paged_decode_stream_wide_c64_f16,
            (true, _) => &self.paged_decode_stream_wide_f16,
            (false, 32) => &self.paged_decode_stream_c32_f16,
            (false, 64) => &self.paged_decode_stream_c64_f16,
            (false, _) => &self.paged_decode_stream_f16,
        }
    }

    // `capped`: the softcap build
    pub(crate) fn paged_prefill(&self, shape: ops::CacheShape, capped: bool) -> &Pipeline {
        let wide = shape.head_size > ops::MAX_PAGED_NARROW_HEAD;
        match (shape.quant.is_some(), shape.f16, wide, capped) {
            (true, _, false, false) => &self.paged_prefill_quant,
            (true, _, true, false) => &self.paged_prefill_h256_quant,
            (false, true, false, false) => &self.paged_prefill_f16,
            (false, true, true, false) => &self.paged_prefill_h256_f16,
            (false, false, false, false) => &self.paged_prefill,
            (false, false, true, false) => &self.paged_prefill_h256,
            (true, _, false, true) => &self.paged_prefill_quant_capped,
            (true, _, true, true) => &self.paged_prefill_h256_quant_capped,
            (false, true, false, true) => &self.paged_prefill_f16_capped,
            (false, true, true, true) => &self.paged_prefill_h256_f16_capped,
            (false, false, false, true) => &self.paged_prefill_capped,
            (false, false, true, true) => &self.paged_prefill_h256_capped,
        }
    }

    /// The decode matvec over a gate and an up weight of `ty`'s blocks, ending in their GLU; `multi` for its build
    /// unrolled over 2-8 activation rows.
    pub(crate) fn glu_mat_vecs(&self, ty: BlockType, multi: bool) -> &Pipeline {
        match (ty, multi) {
            (BlockType::Q8_0, false) => &self.glu_mat_vecs_q8_0,
            (BlockType::Q8_0, true) => &self.glu_mat_vecs_multi_q8_0,
            (BlockType::Q5_0, false) => &self.glu_mat_vecs_q5_0,
            (BlockType::Q5_0, true) => &self.glu_mat_vecs_multi_q5_0,
            (BlockType::Q4_0, false) => &self.glu_mat_vecs_q4_0,
            (BlockType::Q4_0, true) => &self.glu_mat_vecs_multi_q4_0,
            (BlockType::Q4_1, false) => &self.glu_mat_vecs_q4_1,
            (BlockType::Q4_1, true) => &self.glu_mat_vecs_multi_q4_1,
            (BlockType::Q5_1, false) => &self.glu_mat_vecs_q5_1,
            (BlockType::Q5_1, true) => &self.glu_mat_vecs_multi_q5_1,
            (BlockType::Q4K, false) => &self.glu_mat_vecs_q4_k,
            (BlockType::Q4K, true) => &self.glu_mat_vecs_multi_q4_k,
            (BlockType::Q5K, false) => &self.glu_mat_vecs_q5_k,
            (BlockType::Q5K, true) => &self.glu_mat_vecs_multi_q5_k,
            (BlockType::Q6K, false) => &self.glu_mat_vecs_q6_k,
            (BlockType::Q6K, true) => &self.glu_mat_vecs_multi_q6_k,
            (BlockType::IQ4XS, false) => &self.glu_mat_vecs_iq4_xs,
            (BlockType::IQ4XS, true) => &self.glu_mat_vecs_multi_iq4_xs,
            (BlockType::IQ4NL, false) => &self.glu_mat_vecs_iq4_nl,
            (BlockType::NVFP4, false) => &self.glu_mat_vecs_nvfp4,
            (BlockType::IQ4KS, false) => &self.glu_mat_vecs_iq4_ks,
            (BlockType::IQ4NL, true) => &self.glu_mat_vecs_multi_iq4_nl,
            (BlockType::NVFP4, true) => &self.glu_mat_vecs_multi_nvfp4,
            (BlockType::IQ4KS, true) => &self.glu_mat_vecs_multi_iq4_ks,
            (BlockType::IQ3S, false) => &self.glu_mat_vecs_iq3_s,
            (BlockType::IQ2XXS, false) => &self.glu_mat_vecs_iq2_xxs,
            (BlockType::IQ2XS, false) => &self.glu_mat_vecs_iq2_xs,
            (BlockType::IQ2S, false) => &self.glu_mat_vecs_iq2_s,
            (BlockType::IQ3XXS, false) => &self.glu_mat_vecs_iq3_xxs,
            (BlockType::IQ1S, false) => &self.glu_mat_vecs_iq1_s,
            (BlockType::IQ1M, false) => &self.glu_mat_vecs_iq1_m,
            (BlockType::IQ2K, false) => &self.glu_mat_vecs_iq2_k,
            (BlockType::IQ3K, false) => &self.glu_mat_vecs_iq3_k,
            (BlockType::IQ4K, false) => &self.glu_mat_vecs_iq4_k,
            (BlockType::IQ2KS, false) => &self.glu_mat_vecs_iq2_ks,
            (BlockType::IQ3KS, false) => &self.glu_mat_vecs_iq3_ks,
            (BlockType::IQ4KSS, false) => &self.glu_mat_vecs_iq4_kss,
            (BlockType::IQ2KL, false) => &self.glu_mat_vecs_iq2_kl,
            (BlockType::IQ1KT, false) => &self.glu_mat_vecs_iq1_kt,
            (BlockType::IQ2KT, false) => &self.glu_mat_vecs_iq2_kt,
            (BlockType::IQ3KT, false) => &self.glu_mat_vecs_iq3_kt,
            (BlockType::IQ4KT, false) => &self.glu_mat_vecs_iq4_kt,
            (BlockType::IQ5K, false) => &self.glu_mat_vecs_iq5_k,
            (BlockType::IQ6K, false) => &self.glu_mat_vecs_iq6_k,
            (BlockType::IQ5KS, false) => &self.glu_mat_vecs_iq5_ks,
            (BlockType::TQ1_0, false) => &self.glu_mat_vecs_tq1_0,
            (BlockType::TQ2_0, false) => &self.glu_mat_vecs_tq2_0,
            (BlockType::Q1_0, false) => &self.glu_mat_vecs_q1_0,
            (BlockType::Q2_0, false) => &self.glu_mat_vecs_q2_0,
            (BlockType::PTQ1_0, false) => &self.glu_mat_vecs_ptq1_0,
            (BlockType::IQ3S, true) => &self.glu_mat_vecs_multi_iq3_s,
            (BlockType::IQ2XXS, true) => &self.glu_mat_vecs_multi_iq2_xxs,
            (BlockType::IQ2XS, true) => &self.glu_mat_vecs_multi_iq2_xs,
            (BlockType::IQ2S, true) => &self.glu_mat_vecs_multi_iq2_s,
            (BlockType::IQ3XXS, true) => &self.glu_mat_vecs_multi_iq3_xxs,
            (BlockType::IQ1S, true) => &self.glu_mat_vecs_multi_iq1_s,
            (BlockType::IQ1M, true) => &self.glu_mat_vecs_multi_iq1_m,
            (BlockType::IQ2K, true) => &self.glu_mat_vecs_multi_iq2_k,
            (BlockType::IQ3K, true) => &self.glu_mat_vecs_multi_iq3_k,
            (BlockType::IQ4K, true) => &self.glu_mat_vecs_multi_iq4_k,
            (BlockType::IQ2KS, true) => &self.glu_mat_vecs_multi_iq2_ks,
            (BlockType::IQ3KS, true) => &self.glu_mat_vecs_multi_iq3_ks,
            (BlockType::IQ4KSS, true) => &self.glu_mat_vecs_multi_iq4_kss,
            (BlockType::IQ2KL, true) => &self.glu_mat_vecs_multi_iq2_kl,
            (BlockType::IQ1KT, true) => &self.glu_mat_vecs_multi_iq1_kt,
            (BlockType::IQ2KT, true) => &self.glu_mat_vecs_multi_iq2_kt,
            (BlockType::IQ3KT, true) => &self.glu_mat_vecs_multi_iq3_kt,
            (BlockType::IQ4KT, true) => &self.glu_mat_vecs_multi_iq4_kt,
            (BlockType::IQ5K, true) => &self.glu_mat_vecs_multi_iq5_k,
            (BlockType::IQ6K, true) => &self.glu_mat_vecs_multi_iq6_k,
            (BlockType::IQ5KS, true) => &self.glu_mat_vecs_multi_iq5_ks,
            (BlockType::TQ1_0, true) => &self.glu_mat_vecs_multi_tq1_0,
            (BlockType::TQ2_0, true) => &self.glu_mat_vecs_multi_tq2_0,
            (BlockType::Q1_0, true) => &self.glu_mat_vecs_multi_q1_0,
            (BlockType::Q2_0, true) => &self.glu_mat_vecs_multi_q2_0,
            (BlockType::PTQ1_0, true) => &self.glu_mat_vecs_multi_ptq1_0,
            (BlockType::Q3K, false) => &self.glu_mat_vecs_q3_k,
            (BlockType::Q2K, false) => &self.glu_mat_vecs_q2_k,
            (BlockType::Q8K, false) => &self.glu_mat_vecs_q8_k,
            (BlockType::Q3K, true) => &self.glu_mat_vecs_multi_q3_k,
            (BlockType::Q2K, true) => &self.glu_mat_vecs_multi_q2_k,
            (BlockType::Q8K, true) => &self.glu_mat_vecs_multi_q8_k,
            (BlockType::MXFP4, false) => &self.glu_mat_vecs_mxfp4,
            (BlockType::MXFP4, true) => &self.glu_mat_vecs_multi_mxfp4,
        }
    }

    /// The expert matvec over `ty`'s blocks.
    pub(crate) fn moe_mat_vecs(&self, ty: BlockType) -> &Pipeline {
        match ty {
            BlockType::Q8_0 => &self.moe_mat_vecs_q8_0,
            BlockType::Q5_0 => &self.moe_mat_vecs_q5_0,
            BlockType::Q4_0 => &self.moe_mat_vecs_q4_0,
            BlockType::Q4_1 => &self.moe_mat_vecs_q4_1,
            BlockType::Q5_1 => &self.moe_mat_vecs_q5_1,
            BlockType::Q4K => &self.moe_mat_vecs_q4_k,
            BlockType::Q5K => &self.moe_mat_vecs_q5_k,
            BlockType::Q6K => &self.moe_mat_vecs_q6_k,
            BlockType::IQ4XS => &self.moe_mat_vecs_iq4_xs,
            BlockType::IQ4NL => &self.moe_mat_vecs_iq4_nl,
            BlockType::NVFP4 => &self.moe_mat_vecs_nvfp4,
            BlockType::IQ4KS => &self.moe_mat_vecs_iq4_ks,
            BlockType::IQ3S => &self.moe_mat_vecs_iq3_s,
            BlockType::IQ2XXS => &self.moe_mat_vecs_iq2_xxs,
            BlockType::IQ2XS => &self.moe_mat_vecs_iq2_xs,
            BlockType::IQ2S => &self.moe_mat_vecs_iq2_s,
            BlockType::IQ3XXS => &self.moe_mat_vecs_iq3_xxs,
            BlockType::IQ1S => &self.moe_mat_vecs_iq1_s,
            BlockType::IQ1M => &self.moe_mat_vecs_iq1_m,
            BlockType::IQ2K => &self.moe_mat_vecs_iq2_k,
            BlockType::IQ3K => &self.moe_mat_vecs_iq3_k,
            BlockType::IQ4K => &self.moe_mat_vecs_iq4_k,
            BlockType::IQ2KS => &self.moe_mat_vecs_iq2_ks,
            BlockType::IQ3KS => &self.moe_mat_vecs_iq3_ks,
            BlockType::IQ4KSS => &self.moe_mat_vecs_iq4_kss,
            BlockType::IQ2KL => &self.moe_mat_vecs_iq2_kl,
            BlockType::IQ1KT => &self.moe_mat_vecs_iq1_kt,
            BlockType::IQ2KT => &self.moe_mat_vecs_iq2_kt,
            BlockType::IQ3KT => &self.moe_mat_vecs_iq3_kt,
            BlockType::IQ4KT => &self.moe_mat_vecs_iq4_kt,
            BlockType::IQ5K => &self.moe_mat_vecs_iq5_k,
            BlockType::IQ6K => &self.moe_mat_vecs_iq6_k,
            BlockType::IQ5KS => &self.moe_mat_vecs_iq5_ks,
            BlockType::TQ1_0 => &self.moe_mat_vecs_tq1_0,
            BlockType::TQ2_0 => &self.moe_mat_vecs_tq2_0,
            BlockType::Q1_0 => &self.moe_mat_vecs_q1_0,
            BlockType::Q2_0 => &self.moe_mat_vecs_q2_0,
            BlockType::PTQ1_0 => &self.moe_mat_vecs_ptq1_0,
            BlockType::Q3K => &self.moe_mat_vecs_q3_k,
            BlockType::Q2K => &self.moe_mat_vecs_q2_k,
            BlockType::Q8K => &self.moe_mat_vecs_q8_k,
            BlockType::MXFP4 => &self.moe_mat_vecs_mxfp4,
        }
    }

    /// The expert matvec over a cache and a host stack of `ty`'s blocks.
    pub(crate) fn moe_mat_vecs_split(&self, ty: BlockType) -> &Pipeline {
        match ty {
            BlockType::Q8_0 => &self.moe_mat_vecs_split_q8_0,
            BlockType::Q5_0 => &self.moe_mat_vecs_split_q5_0,
            BlockType::Q4_0 => &self.moe_mat_vecs_split_q4_0,
            BlockType::Q4_1 => &self.moe_mat_vecs_split_q4_1,
            BlockType::Q5_1 => &self.moe_mat_vecs_split_q5_1,
            BlockType::Q4K => &self.moe_mat_vecs_split_q4_k,
            BlockType::Q5K => &self.moe_mat_vecs_split_q5_k,
            BlockType::Q6K => &self.moe_mat_vecs_split_q6_k,
            BlockType::IQ4XS => &self.moe_mat_vecs_split_iq4_xs,
            BlockType::IQ4NL => &self.moe_mat_vecs_split_iq4_nl,
            BlockType::NVFP4 => &self.moe_mat_vecs_split_nvfp4,
            BlockType::IQ4KS => &self.moe_mat_vecs_split_iq4_ks,
            BlockType::IQ3S => &self.moe_mat_vecs_split_iq3_s,
            BlockType::IQ2XXS => &self.moe_mat_vecs_split_iq2_xxs,
            BlockType::IQ2XS => &self.moe_mat_vecs_split_iq2_xs,
            BlockType::IQ2S => &self.moe_mat_vecs_split_iq2_s,
            BlockType::IQ3XXS => &self.moe_mat_vecs_split_iq3_xxs,
            BlockType::IQ1S => &self.moe_mat_vecs_split_iq1_s,
            BlockType::IQ1M => &self.moe_mat_vecs_split_iq1_m,
            BlockType::IQ2K => &self.moe_mat_vecs_split_iq2_k,
            BlockType::IQ3K => &self.moe_mat_vecs_split_iq3_k,
            BlockType::IQ4K => &self.moe_mat_vecs_split_iq4_k,
            BlockType::IQ2KS => &self.moe_mat_vecs_split_iq2_ks,
            BlockType::IQ3KS => &self.moe_mat_vecs_split_iq3_ks,
            BlockType::IQ4KSS => &self.moe_mat_vecs_split_iq4_kss,
            BlockType::IQ2KL => &self.moe_mat_vecs_split_iq2_kl,
            BlockType::IQ1KT => &self.moe_mat_vecs_split_iq1_kt,
            BlockType::IQ2KT => &self.moe_mat_vecs_split_iq2_kt,
            BlockType::IQ3KT => &self.moe_mat_vecs_split_iq3_kt,
            BlockType::IQ4KT => &self.moe_mat_vecs_split_iq4_kt,
            BlockType::IQ5K => &self.moe_mat_vecs_split_iq5_k,
            BlockType::IQ6K => &self.moe_mat_vecs_split_iq6_k,
            BlockType::IQ5KS => &self.moe_mat_vecs_split_iq5_ks,
            BlockType::TQ1_0 => &self.moe_mat_vecs_split_tq1_0,
            BlockType::TQ2_0 => &self.moe_mat_vecs_split_tq2_0,
            BlockType::Q1_0 => &self.moe_mat_vecs_split_q1_0,
            BlockType::Q2_0 => &self.moe_mat_vecs_split_q2_0,
            BlockType::PTQ1_0 => &self.moe_mat_vecs_split_ptq1_0,
            BlockType::Q3K => &self.moe_mat_vecs_split_q3_k,
            BlockType::Q2K => &self.moe_mat_vecs_split_q2_k,
            BlockType::Q8K => &self.moe_mat_vecs_split_q8_k,
            BlockType::MXFP4 => &self.moe_mat_vecs_split_mxfp4,
        }
    }

    /// The prompt's expert matmul (routes sorted by expert, rows streamed) over `ty`'s blocks.
    pub(crate) fn moe_mm(&self, ty: BlockType) -> &Pipeline {
        match ty {
            BlockType::Q8_0 => &self.moe_mm_q8_0,
            BlockType::Q5_0 => &self.moe_mm_q5_0,
            BlockType::Q4_0 => &self.moe_mm_q4_0,
            BlockType::Q4_1 => &self.moe_mm_q4_1,
            BlockType::Q5_1 => &self.moe_mm_q5_1,
            BlockType::Q4K => &self.moe_mm_q4_k,
            BlockType::Q5K => &self.moe_mm_q5_k,
            BlockType::Q6K => &self.moe_mm_q6_k,
            BlockType::IQ4XS => &self.moe_mm_iq4_xs,
            BlockType::IQ4NL => &self.moe_mm_iq4_nl,
            BlockType::NVFP4 => &self.moe_mm_nvfp4,
            BlockType::IQ4KS => &self.moe_mm_iq4_ks,
            BlockType::IQ3S => &self.moe_mm_iq3_s,
            BlockType::IQ2XXS => &self.moe_mm_iq2_xxs,
            BlockType::IQ2XS => &self.moe_mm_iq2_xs,
            BlockType::IQ2S => &self.moe_mm_iq2_s,
            BlockType::IQ3XXS => &self.moe_mm_iq3_xxs,
            BlockType::IQ1S => &self.moe_mm_iq1_s,
            BlockType::IQ1M => &self.moe_mm_iq1_m,
            BlockType::IQ2K => &self.moe_mm_iq2_k,
            BlockType::IQ3K => &self.moe_mm_iq3_k,
            BlockType::IQ4K => &self.moe_mm_iq4_k,
            BlockType::IQ2KS => &self.moe_mm_iq2_ks,
            BlockType::IQ3KS => &self.moe_mm_iq3_ks,
            BlockType::IQ4KSS => &self.moe_mm_iq4_kss,
            BlockType::IQ2KL => &self.moe_mm_iq2_kl,
            BlockType::IQ1KT => &self.moe_mm_iq1_kt,
            BlockType::IQ2KT => &self.moe_mm_iq2_kt,
            BlockType::IQ3KT => &self.moe_mm_iq3_kt,
            BlockType::IQ4KT => &self.moe_mm_iq4_kt,
            BlockType::IQ5K => &self.moe_mm_iq5_k,
            BlockType::IQ6K => &self.moe_mm_iq6_k,
            BlockType::IQ5KS => &self.moe_mm_iq5_ks,
            BlockType::TQ1_0 => &self.moe_mm_tq1_0,
            BlockType::TQ2_0 => &self.moe_mm_tq2_0,
            BlockType::Q1_0 => &self.moe_mm_q1_0,
            BlockType::Q2_0 => &self.moe_mm_q2_0,
            BlockType::PTQ1_0 => &self.moe_mm_ptq1_0,
            BlockType::Q3K => &self.moe_mm_q3_k,
            BlockType::Q2K => &self.moe_mm_q2_k,
            BlockType::Q8K => &self.moe_mm_q8_k,
            BlockType::MXFP4 => &self.moe_mm_mxfp4,
        }
    }
}

/// The matrix-core prompt matmuls (`mul_mmc_*`), on a device with VK_KHR_cooperative_matrix's f16 16 x 16 x 16
/// shape: weights, activations (f32) and outputs bound, and their push constants.
const MMC_BINDINGS: usize = 3;
const MMC_PUSH_BYTES: u32 = 6 * 4;
// a matrix-core workgroup's tile: weight rows by tokens
const MMC_TILE_N: usize = 64;
pub(crate) const MMC_TILE_M: usize = 64;
// mul_mmcl's tile, for matrices of MMCL_MIN_ROWS rows or more (on a 3090 at 512 tokens, 4096 and 10304 rows ran 26
// and 11 % faster than in 64 x 64 tiles, 2688 and 3712 rows 13-25 % slower), and the tokens the scratch pads to
// (whole tiles of either)
const MMCL_TILE: usize = 128;
const MMCL_MIN_ROWS: usize = 4096;
const MMC_PAD_M: usize = 128;
// the verify matvec on matrix cores (mul_mvc): its bindings and push constants, plain and GLU; the activation rows it
// reads (whatever the step's count), its output rows a workgroup, and the values a step, which a row is a multiple of
const MVC_BINDINGS: usize = 3;
const MVC_PUSH_BYTES: u32 = 6 * 4;
const MVC_GLU_BINDINGS: usize = 4;
const MVC_GLU_PUSH_BYTES: u32 = 10 * 4;
const MVC_X_ROWS: usize = 8;
const MVC_ROWS: usize = 32;
const MVC_GLU_ROWS: usize = 16;
const MVC_STEP_VALUES: usize = 64;
// the fewest activation rows the verify matvec takes over the int8 one
const MVC_MIN_ROWS: usize = 6;
// the smallest weight (values) it takes: 6144 x 5120 lost at 8 rows (too few workgroups), 10240 x 5120 won
const MVC_MIN_VALUES: usize = 40 << 20;
// the halves mul_mmcl loads a token's row by, so a row starts whole
const MMCL_ALIGN: usize = 8;

pub(crate) struct CoopKernels {
    // by BlockType
    mul_mmc: Vec<Pipeline>,
    // by BlockType: 128 x 128 tiles
    mul_mmcl: Vec<Pipeline>,
    pub(crate) convert_f16: Pipeline,
    convert_f16_bf16: Pipeline,
    convert_f16_f16: Pipeline,
    // by BlockType, where the type has it: the verify matvec on matrix cores, plain and GLU
    mul_mvc: Vec<Option<[Pipeline; 2]>>,
    // by BlockType
    moe_mmc: Vec<Pipeline>,
    pub(crate) moe_gather_f16: Pipeline,
    moe_gather_f16_bf16: Pipeline,
    moe_gather_f16_f16: Pipeline,
    // prompt attention over f32, f16 and quantized paged caches
    // f32, f16 and quantized caches, then the same for heads past 128
    paged_prefill: [Pipeline; PREFILL_CM_BUILDS],
    // prompt attention over contiguous f32 keys and values
    pub(crate) flash_attn: Pipeline,
    // matmul_f32_tiled's product, its tiles in f16
    pub(crate) matmul_f32: Pipeline,
    // the same over an f16 b
    pub(crate) matmul_f32_bh: Pipeline,
    pub(crate) matmul_bf16_cm: Pipeline,
    pub(crate) matmul_f16_cm: Pipeline,
    // the four in 64 x 64 tiles: f32, f16 b, bf16, f16
    pub(crate) matmul_cm64: [Pipeline; 4],
    // prompt attention with a relative-position term
    pub(crate) flash_attn_relpos: Pipeline,
    // FV510 TB grouped MoE prefill on matrix cores (f16 16x16x16 -> f32)
    pub(crate) fv510_tb_grouped_cm: Pipeline,
    // Q4_0 experts on NV_cooperative_matrix2, where the device has it: a build a tile width, 16 to 128 routes
    // by BlockType, where the type has decode functions
    moe_mm_cm2: Vec<Option<[Pipeline; 4]>>,
    // by BlockType, the same: the prompt matmul on NV_cooperative_matrix2
    mul_mm_cm2: Vec<Option<Pipeline>>,
    // the f16-cache, 256-wide-head prompt attention on NV_cooperative_matrix2
    // f16 caches, then quantized ones
    // the f16 and quantized prompt attentions, then QSA's gathered rows over each
    // f16 and quantized prompt builds at 256, QSA's two, then the prompt builds at 512, 128, 64, plus capped twins
    paged_prefill_cm2: Option<[Pipeline; CM2_PREFILL_BUILDS]>,
    // contiguous-KV cm2 prompt builds at 64, 128, 256, 512 and their capped twins
    flash_prompt_cm2: Option<[Pipeline; CM2_FLASH_PROMPT_BUILDS]>,
    // by BlockType, where the device has int8 matrix cores (RDNA3's, or NVIDIA's for the types they win there): the
    // prompt matmul on them, and the many-route expert matmul
    mul_mmq_cm: Vec<Option<Pipeline>>,
    // per-type register-fed int8 matrix-core verify matvec (NVIDIA only)
    mul_mvq_tc: Vec<Option<Pipeline>>,
    moe_mmq_cm: Vec<Option<Pipeline>>,
}
/// The matrix-core prompt attention's builds: heads to 128, to 256, and 512.
#[derive(Clone, Copy)]
pub(crate) enum PrefillWidth {
    Narrow,
    Wide,
    H512,
}

// the matrix-core prompt attention's cache types (f32, f16, quantized), a set for each PrefillWidth
const PREFILL_CACHE_TYPES: usize = 3;
// PrefillWidth's variants
const PREFILL_WIDTHS: usize = 3;
// a build a width and cache type, and each one's softcap twin
const PREFILL_CM_BUILDS: usize = 2 * PREFILL_WIDTHS * PREFILL_CACHE_TYPES;
// six prompt builds (three head sizes, f16 and quantized), QSA's two rows builds, the prompt builds' capped twins
const CM2_PREFILL_BUILDS: usize = 18;
// four contiguous-KV prompt builds (64, 128, 256, 512) x 3 KV types (f32, bf16, f16) x 2 (plain, capped)
const CM2_FLASH_PROMPT_BUILDS: usize = 24;
// BlockType's variants
const BLOCK_TYPES: usize = BlockType::PTQ1_0 as usize + 1;
// the cm2 kernels' tile (weight rows, and tokens of the prompt matmul), and their K step: a row a whole number of them
const CM2_TILE: usize = 128;
pub(crate) const CM2_K_STEP: usize = 64;
pub(crate) const MOE_CM2_BINDINGS: usize = 4;
pub(crate) const MOE_CM2_PUSH_BYTES: u32 = 8 * 4;
// the dense builds' push constants add a split's K and its partials' stride
const MUL_CM2_PUSH_BYTES: u32 = 10 * 4;
pub(crate) const SPLIT_K_SUM_BINDINGS: usize = 2;
pub(crate) const SPLIT_K_SUM_PUSH_BYTES: u32 = 4 * 4;
pub(crate) const SPLIT_K_SUM_THREADS: usize = 256;
// the most K splits: each adds a slice of partial sums to write and add
const CM2_SPLIT_MAX: usize = 16;
// a split's least K: superblock types' scales are a superblock's, and fewer steps leave little to split
const CM2_SPLIT_MIN_K: usize = 256;

// (splits, K a split) for a dense cm2 matmul of `tiles` workgroups over `cols` on `slots` resident at once: K split
// only while the grid still fits one wave, so a split's workgroup runs beside the others (more waves of shorter
// workgroups lost on Gemma 4's down projection, 1061 -> 1170 us at 2 and worse past it: the tiles run near the
// tensor cores' rate already), at least CM2_SPLIT_MIN_K a split
pub(crate) fn cm2_splits(tiles: usize, cols: usize, slots: usize) -> (usize, usize) {
    let splits = (slots / tiles.max(1))
        .min(cols / CM2_SPLIT_MIN_K)
        .min(CM2_SPLIT_MAX);
    if splits < 2 {
        return (1, cols);
    }
    let k_split = cols.div_ceil(splits).next_multiple_of(CM2_SPLIT_MIN_K);
    (cols.div_ceil(k_split), k_split)
}
pub(crate) const MOE_MMC_BINDINGS: usize = 4;
pub(crate) const MOE_MMC_PUSH_BYTES: u32 = 7 * 4;
pub(crate) const MOE_GATHER_BINDINGS: usize = 3;
pub(crate) const MOE_GATHER_PUSH_BYTES: u32 = 4 * 4;
const CONVERT_BINDINGS: usize = 2;
const CONVERT_PUSH_BYTES: u32 = 3 * 4;
// count, the two bases, the direction, and TO_NIBBLES' low half offset
const CONVERT_BF16_PUSH_BYTES: u32 = 5 * 4;
// the 16-bit float kernels' specialization constant: their values f16 rather than bf16
const HALF_F16: u32 = 1;
// copy_rows' HALVES
const COPY_HALVES: u32 = 1;
pub(crate) const CONVERT_THREADS: usize = 256;
// convert_bf16.comp's modes
const CONVERT_NARROW: usize = 0;
const CONVERT_WIDEN: usize = 1;
const CONVERT_FROM_OTHER: usize = 2;
const CONVERT_TO_E4M3: usize = 3;
const CONVERT_FROM_E4M3: usize = 4;
const CONVERT_TO_U8: usize = 5;
const CONVERT_TO_NIBBLES: usize = 6;
// E4M3 values a word, the unit the E4M3 conversions take
pub const E4M3_WORD: usize = 4;

/// A conversion involving signed 64-bit integers (`convert_i64.comp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum I64Convert {
    ToU32 = 0,
    ToF32 = 1,
    FromF32 = 2,
}

impl CoopKernels {
    pub(crate) fn new(
        device: &crate::kit::Device,
        cache: &PipelineCache,
        subgroup: Option<u32>,
        cm2: bool,
        // the int8 products' depth (16 or 32), 0 without them
        int8_depth: u32,
    ) -> Result<Self> {
        let int8 = int8_depth > 0;
        let mul_mmc: [_; BLOCK_TYPES] = [
            (shaders::MUL_MMC_Q8_0, "mul_mmc_q8_0"),
            (shaders::MUL_MMC_Q5_0, "mul_mmc_q5_0"),
            (shaders::MUL_MMC_Q4_0, "mul_mmc_q4_0"),
            (shaders::MUL_MMC_Q4_1, "mul_mmc_q4_1"),
            (shaders::MUL_MMC_Q5_1, "mul_mmc_q5_1"),
            (shaders::MUL_MMC_Q4_K, "mul_mmc_q4_k"),
            (shaders::MUL_MMC_Q5_K, "mul_mmc_q5_k"),
            (shaders::MUL_MMC_Q6_K, "mul_mmc_q6_k"),
            (shaders::MUL_MMC_IQ4_XS, "mul_mmc_iq4_xs"),
            (shaders::MUL_MMC_IQ3_S, "mul_mmc_iq3_s"),
            (shaders::MUL_MMC_Q3_K, "mul_mmc_q3_k"),
            (shaders::MUL_MMC_MXFP4, "mul_mmc_mxfp4"),
            (shaders::MUL_MMC_IQ4_NL, "mul_mmc_iq4_nl"),
            (shaders::MUL_MMC_IQ4_KS, "mul_mmc_iq4_ks"),
            (shaders::MUL_MMC_NVFP4, "mul_mmc_nvfp4"),
            (shaders::MUL_MMC_Q2_K, "mul_mmc_q2_k"),
            (shaders::MUL_MMC_Q8_K, "mul_mmc_q8_k"),
            (shaders::MUL_MMC_IQ2_XXS, "mul_mmc_iq2_xxs"),
            (shaders::MUL_MMC_IQ2_XS, "mul_mmc_iq2_xs"),
            (shaders::MUL_MMC_IQ2_S, "mul_mmc_iq2_s"),
            (shaders::MUL_MMC_IQ3_XXS, "mul_mmc_iq3_xxs"),
            (shaders::MUL_MMC_IQ1_S, "mul_mmc_iq1_s"),
            (shaders::MUL_MMC_IQ1_M, "mul_mmc_iq1_m"),
            (shaders::MUL_MMC_IQ2_K, "mul_mmc_iq2_k"),
            (shaders::MUL_MMC_IQ3_K, "mul_mmc_iq3_k"),
            (shaders::MUL_MMC_IQ4_K, "mul_mmc_iq4_k"),
            (shaders::MUL_MMC_IQ2_KS, "mul_mmc_iq2_ks"),
            (shaders::MUL_MMC_IQ3_KS, "mul_mmc_iq3_ks"),
            (shaders::MUL_MMC_IQ4_KSS, "mul_mmc_iq4_kss"),
            (shaders::MUL_MMC_IQ2_KL, "mul_mmc_iq2_kl"),
            (shaders::MUL_MMC_IQ1_KT, "mul_mmc_iq1_kt"),
            (shaders::MUL_MMC_IQ2_KT, "mul_mmc_iq2_kt"),
            (shaders::MUL_MMC_IQ3_KT, "mul_mmc_iq3_kt"),
            (shaders::MUL_MMC_IQ4_KT, "mul_mmc_iq4_kt"),
            (shaders::MUL_MMC_IQ5_K, "mul_mmc_iq5_k"),
            (shaders::MUL_MMC_IQ6_K, "mul_mmc_iq6_k"),
            (shaders::MUL_MMC_IQ5_KS, "mul_mmc_iq5_ks"),
            (shaders::MUL_MMC_TQ1_0, "mul_mmc_tq1_0"),
            (shaders::MUL_MMC_TQ2_0, "mul_mmc_tq2_0"),
            (shaders::MUL_MMC_Q1_0, "mul_mmc_q1_0"),
            (shaders::MUL_MMC_Q2_0, "mul_mmc_q2_0"),
            (shaders::MUL_MMC_PTQ1_0, "mul_mmc_ptq1_0"),
        ]
        .map(|(spirv, name)| {
            PipelineSpec::new(spirv, MMC_BINDINGS, MMC_PUSH_BYTES, name).subgroup(subgroup)
        });
        let mul_mmcl: [_; BLOCK_TYPES] = [
            (shaders::MUL_MMCL_Q8_0, "mul_mmcl_q8_0"),
            (shaders::MUL_MMCL_Q5_0, "mul_mmcl_q5_0"),
            (shaders::MUL_MMCL_Q4_0, "mul_mmcl_q4_0"),
            (shaders::MUL_MMCL_Q4_1, "mul_mmcl_q4_1"),
            (shaders::MUL_MMCL_Q5_1, "mul_mmcl_q5_1"),
            (shaders::MUL_MMCL_Q4_K, "mul_mmcl_q4_k"),
            (shaders::MUL_MMCL_Q5_K, "mul_mmcl_q5_k"),
            (shaders::MUL_MMCL_Q6_K, "mul_mmcl_q6_k"),
            (shaders::MUL_MMCL_IQ4_XS, "mul_mmcl_iq4_xs"),
            (shaders::MUL_MMCL_IQ3_S, "mul_mmcl_iq3_s"),
            (shaders::MUL_MMCL_Q3_K, "mul_mmcl_q3_k"),
            (shaders::MUL_MMCL_MXFP4, "mul_mmcl_mxfp4"),
            (shaders::MUL_MMCL_IQ4_NL, "mul_mmcl_iq4_nl"),
            (shaders::MUL_MMCL_IQ4_KS, "mul_mmcl_iq4_ks"),
            (shaders::MUL_MMCL_NVFP4, "mul_mmcl_nvfp4"),
            (shaders::MUL_MMCL_Q2_K, "mul_mmcl_q2_k"),
            (shaders::MUL_MMCL_Q8_K, "mul_mmcl_q8_k"),
            (shaders::MUL_MMCL_IQ2_XXS, "mul_mmcl_iq2_xxs"),
            (shaders::MUL_MMCL_IQ2_XS, "mul_mmcl_iq2_xs"),
            (shaders::MUL_MMCL_IQ2_S, "mul_mmcl_iq2_s"),
            (shaders::MUL_MMCL_IQ3_XXS, "mul_mmcl_iq3_xxs"),
            (shaders::MUL_MMCL_IQ1_S, "mul_mmcl_iq1_s"),
            (shaders::MUL_MMCL_IQ1_M, "mul_mmcl_iq1_m"),
            (shaders::MUL_MMCL_IQ2_K, "mul_mmcl_iq2_k"),
            (shaders::MUL_MMCL_IQ3_K, "mul_mmcl_iq3_k"),
            (shaders::MUL_MMCL_IQ4_K, "mul_mmcl_iq4_k"),
            (shaders::MUL_MMCL_IQ2_KS, "mul_mmcl_iq2_ks"),
            (shaders::MUL_MMCL_IQ3_KS, "mul_mmcl_iq3_ks"),
            (shaders::MUL_MMCL_IQ4_KSS, "mul_mmcl_iq4_kss"),
            (shaders::MUL_MMCL_IQ2_KL, "mul_mmcl_iq2_kl"),
            (shaders::MUL_MMCL_IQ1_KT, "mul_mmcl_iq1_kt"),
            (shaders::MUL_MMCL_IQ2_KT, "mul_mmcl_iq2_kt"),
            (shaders::MUL_MMCL_IQ3_KT, "mul_mmcl_iq3_kt"),
            (shaders::MUL_MMCL_IQ4_KT, "mul_mmcl_iq4_kt"),
            (shaders::MUL_MMCL_IQ5_K, "mul_mmcl_iq5_k"),
            (shaders::MUL_MMCL_IQ6_K, "mul_mmcl_iq6_k"),
            (shaders::MUL_MMCL_IQ5_KS, "mul_mmcl_iq5_ks"),
            (shaders::MUL_MMCL_TQ1_0, "mul_mmcl_tq1_0"),
            (shaders::MUL_MMCL_TQ2_0, "mul_mmcl_tq2_0"),
            (shaders::MUL_MMCL_Q1_0, "mul_mmcl_q1_0"),
            (shaders::MUL_MMCL_Q2_0, "mul_mmcl_q2_0"),
            (shaders::MUL_MMCL_PTQ1_0, "mul_mmcl_ptq1_0"),
        ]
        .map(|(spirv, name)| {
            PipelineSpec::new(spirv, MMC_BINDINGS, MMC_PUSH_BYTES, name).subgroup(subgroup)
        });
        let moe_mmc: [_; BLOCK_TYPES] = [
            (shaders::MOE_MMC_Q8_0, "moe_mmc_q8_0"),
            (shaders::MOE_MMC_Q5_0, "moe_mmc_q5_0"),
            (shaders::MOE_MMC_Q4_0, "moe_mmc_q4_0"),
            (shaders::MOE_MMC_Q4_1, "moe_mmc_q4_1"),
            (shaders::MOE_MMC_Q5_1, "moe_mmc_q5_1"),
            (shaders::MOE_MMC_Q4_K, "moe_mmc_q4_k"),
            (shaders::MOE_MMC_Q5_K, "moe_mmc_q5_k"),
            (shaders::MOE_MMC_Q6_K, "moe_mmc_q6_k"),
            (shaders::MOE_MMC_IQ4_XS, "moe_mmc_iq4_xs"),
            (shaders::MOE_MMC_IQ3_S, "moe_mmc_iq3_s"),
            (shaders::MOE_MMC_Q3_K, "moe_mmc_q3_k"),
            (shaders::MOE_MMC_MXFP4, "moe_mmc_mxfp4"),
            (shaders::MOE_MMC_IQ4_NL, "moe_mmc_iq4_nl"),
            (shaders::MOE_MMC_IQ4_KS, "moe_mmc_iq4_ks"),
            (shaders::MOE_MMC_NVFP4, "moe_mmc_nvfp4"),
            (shaders::MOE_MMC_Q2_K, "moe_mmc_q2_k"),
            (shaders::MOE_MMC_Q8_K, "moe_mmc_q8_k"),
            (shaders::MOE_MMC_IQ2_XXS, "moe_mmc_iq2_xxs"),
            (shaders::MOE_MMC_IQ2_XS, "moe_mmc_iq2_xs"),
            (shaders::MOE_MMC_IQ2_S, "moe_mmc_iq2_s"),
            (shaders::MOE_MMC_IQ3_XXS, "moe_mmc_iq3_xxs"),
            (shaders::MOE_MMC_IQ1_S, "moe_mmc_iq1_s"),
            (shaders::MOE_MMC_IQ1_M, "moe_mmc_iq1_m"),
            (shaders::MOE_MMC_IQ2_K, "moe_mmc_iq2_k"),
            (shaders::MOE_MMC_IQ3_K, "moe_mmc_iq3_k"),
            (shaders::MOE_MMC_IQ4_K, "moe_mmc_iq4_k"),
            (shaders::MOE_MMC_IQ2_KS, "moe_mmc_iq2_ks"),
            (shaders::MOE_MMC_IQ3_KS, "moe_mmc_iq3_ks"),
            (shaders::MOE_MMC_IQ4_KSS, "moe_mmc_iq4_kss"),
            (shaders::MOE_MMC_IQ2_KL, "moe_mmc_iq2_kl"),
            (shaders::MOE_MMC_IQ1_KT, "moe_mmc_iq1_kt"),
            (shaders::MOE_MMC_IQ2_KT, "moe_mmc_iq2_kt"),
            (shaders::MOE_MMC_IQ3_KT, "moe_mmc_iq3_kt"),
            (shaders::MOE_MMC_IQ4_KT, "moe_mmc_iq4_kt"),
            (shaders::MOE_MMC_IQ5_K, "moe_mmc_iq5_k"),
            (shaders::MOE_MMC_IQ6_K, "moe_mmc_iq6_k"),
            (shaders::MOE_MMC_IQ5_KS, "moe_mmc_iq5_ks"),
            (shaders::MOE_MMC_TQ1_0, "moe_mmc_tq1_0"),
            (shaders::MOE_MMC_TQ2_0, "moe_mmc_tq2_0"),
            (shaders::MOE_MMC_Q1_0, "moe_mmc_q1_0"),
            (shaders::MOE_MMC_Q2_0, "moe_mmc_q2_0"),
            (shaders::MOE_MMC_PTQ1_0, "moe_mmc_ptq1_0"),
        ]
        .map(|(spirv, name)| {
            PipelineSpec::new(spirv, MOE_MMC_BINDINGS, MOE_MMC_PUSH_BYTES, name).subgroup(subgroup)
        });
        // each build, then its softcap twin (softcap.glsl's constant 0 set)
        let prefill = [
            (
                shaders::PAGED_PREFILL_CM,
                "paged_prefill_cm",
                "paged_prefill_cm_capped",
            ),
            (
                shaders::PAGED_PREFILL_CM_F16,
                "paged_prefill_cm_f16",
                "paged_prefill_cm_f16_capped",
            ),
            (
                shaders::PAGED_PREFILL_CM_QUANT,
                "paged_prefill_cm_quant",
                "paged_prefill_cm_quant_capped",
            ),
            (
                shaders::PAGED_PREFILL_CM_WIDE,
                "paged_prefill_cm_wide",
                "paged_prefill_cm_wide_capped",
            ),
            (
                shaders::PAGED_PREFILL_CM_WIDE_F16,
                "paged_prefill_cm_wide_f16",
                "paged_prefill_cm_wide_f16_capped",
            ),
            (
                shaders::PAGED_PREFILL_CM_WIDE_QUANT,
                "paged_prefill_cm_wide_quant",
                "paged_prefill_cm_wide_quant_capped",
            ),
            (
                shaders::PAGED_PREFILL_CM_H512,
                "paged_prefill_cm_h512",
                "paged_prefill_cm_h512_capped",
            ),
            (
                shaders::PAGED_PREFILL_CM_H512_F16,
                "paged_prefill_cm_h512_f16",
                "paged_prefill_cm_h512_f16_capped",
            ),
            (
                shaders::PAGED_PREFILL_CM_H512_QUANT,
                "paged_prefill_cm_h512_quant",
                "paged_prefill_cm_h512_quant_capped",
            ),
        ];
        let prefill_spec = |spirv, name| {
            PipelineSpec::new(
                spirv,
                ops::PAGED_PREFILL_BINDINGS,
                ops::PAGED_PREFILL_PUSH_BYTES,
                name,
            )
            .subgroup(subgroup)
        };
        let prefill = prefill
            .map(|(spirv, name, _)| prefill_spec(spirv, name))
            .into_iter()
            .chain(prefill.map(|(spirv, _, capped)| prefill_spec(spirv, capped).constant(1)));
        let cm2_spec =
            |(spirv, name)| PipelineSpec::new(spirv, MOE_CM2_BINDINGS, MOE_CM2_PUSH_BYTES, name);
        let mul_mm_cm2_types = [
            (BlockType::Q8_0, shaders::MUL_MM_CM2_Q8_0, "mul_mm_cm2_q8_0"),
            (BlockType::Q5_0, shaders::MUL_MM_CM2_Q5_0, "mul_mm_cm2_q5_0"),
            (BlockType::Q4_0, shaders::MUL_MM_CM2_Q4_0, "mul_mm_cm2_q4_0"),
            (BlockType::Q4_1, shaders::MUL_MM_CM2_Q4_1, "mul_mm_cm2_q4_1"),
            (BlockType::Q5_1, shaders::MUL_MM_CM2_Q5_1, "mul_mm_cm2_q5_1"),
            (BlockType::Q4K, shaders::MUL_MM_CM2_Q4_K, "mul_mm_cm2_q4_k"),
            (BlockType::Q5K, shaders::MUL_MM_CM2_Q5_K, "mul_mm_cm2_q5_k"),
            (BlockType::Q6K, shaders::MUL_MM_CM2_Q6_K, "mul_mm_cm2_q6_k"),
            (
                BlockType::IQ4XS,
                shaders::MUL_MM_CM2_IQ4_XS,
                "mul_mm_cm2_iq4_xs",
            ),
            (BlockType::Q3K, shaders::MUL_MM_CM2_Q3_K, "mul_mm_cm2_q3_k"),
            (BlockType::Q2K, shaders::MUL_MM_CM2_Q2_K, "mul_mm_cm2_q2_k"),
            (BlockType::Q8K, shaders::MUL_MM_CM2_Q8_K, "mul_mm_cm2_q8_k"),
            (
                BlockType::NVFP4,
                shaders::MUL_MM_CM2_NVFP4,
                "mul_mm_cm2_nvfp4",
            ),
        ];
        let moe_mm_cm2_types = [
            (
                BlockType::Q8_0,
                [
                    (shaders::MOE_MM_CM2_Q8_0_N16, "moe_mm_cm2_q8_0_n16"),
                    (shaders::MOE_MM_CM2_Q8_0_N32, "moe_mm_cm2_q8_0_n32"),
                    (shaders::MOE_MM_CM2_Q8_0_N64, "moe_mm_cm2_q8_0_n64"),
                    (shaders::MOE_MM_CM2_Q8_0_N128, "moe_mm_cm2_q8_0_n128"),
                ],
            ),
            (
                BlockType::Q5_0,
                [
                    (shaders::MOE_MM_CM2_Q5_0_N16, "moe_mm_cm2_q5_0_n16"),
                    (shaders::MOE_MM_CM2_Q5_0_N32, "moe_mm_cm2_q5_0_n32"),
                    (shaders::MOE_MM_CM2_Q5_0_N64, "moe_mm_cm2_q5_0_n64"),
                    (shaders::MOE_MM_CM2_Q5_0_N128, "moe_mm_cm2_q5_0_n128"),
                ],
            ),
            (
                BlockType::Q4_0,
                [
                    (shaders::MOE_MM_CM2_Q4_0_N16, "moe_mm_cm2_q4_0_n16"),
                    (shaders::MOE_MM_CM2_Q4_0_N32, "moe_mm_cm2_q4_0_n32"),
                    (shaders::MOE_MM_CM2_Q4_0_N64, "moe_mm_cm2_q4_0_n64"),
                    (shaders::MOE_MM_CM2_Q4_0_N128, "moe_mm_cm2_q4_0_n128"),
                ],
            ),
            (
                BlockType::Q4_1,
                [
                    (shaders::MOE_MM_CM2_Q4_1_N16, "moe_mm_cm2_q4_1_n16"),
                    (shaders::MOE_MM_CM2_Q4_1_N32, "moe_mm_cm2_q4_1_n32"),
                    (shaders::MOE_MM_CM2_Q4_1_N64, "moe_mm_cm2_q4_1_n64"),
                    (shaders::MOE_MM_CM2_Q4_1_N128, "moe_mm_cm2_q4_1_n128"),
                ],
            ),
            (
                BlockType::Q5_1,
                [
                    (shaders::MOE_MM_CM2_Q5_1_N16, "moe_mm_cm2_q5_1_n16"),
                    (shaders::MOE_MM_CM2_Q5_1_N32, "moe_mm_cm2_q5_1_n32"),
                    (shaders::MOE_MM_CM2_Q5_1_N64, "moe_mm_cm2_q5_1_n64"),
                    (shaders::MOE_MM_CM2_Q5_1_N128, "moe_mm_cm2_q5_1_n128"),
                ],
            ),
            (
                BlockType::Q4K,
                [
                    (shaders::MOE_MM_CM2_Q4_K_N16, "moe_mm_cm2_q4_k_n16"),
                    (shaders::MOE_MM_CM2_Q4_K_N32, "moe_mm_cm2_q4_k_n32"),
                    (shaders::MOE_MM_CM2_Q4_K_N64, "moe_mm_cm2_q4_k_n64"),
                    (shaders::MOE_MM_CM2_Q4_K_N128, "moe_mm_cm2_q4_k_n128"),
                ],
            ),
            (
                BlockType::Q5K,
                [
                    (shaders::MOE_MM_CM2_Q5_K_N16, "moe_mm_cm2_q5_k_n16"),
                    (shaders::MOE_MM_CM2_Q5_K_N32, "moe_mm_cm2_q5_k_n32"),
                    (shaders::MOE_MM_CM2_Q5_K_N64, "moe_mm_cm2_q5_k_n64"),
                    (shaders::MOE_MM_CM2_Q5_K_N128, "moe_mm_cm2_q5_k_n128"),
                ],
            ),
            (
                BlockType::Q6K,
                [
                    (shaders::MOE_MM_CM2_Q6_K_N16, "moe_mm_cm2_q6_k_n16"),
                    (shaders::MOE_MM_CM2_Q6_K_N32, "moe_mm_cm2_q6_k_n32"),
                    (shaders::MOE_MM_CM2_Q6_K_N64, "moe_mm_cm2_q6_k_n64"),
                    (shaders::MOE_MM_CM2_Q6_K_N128, "moe_mm_cm2_q6_k_n128"),
                ],
            ),
            (
                BlockType::IQ4XS,
                [
                    (shaders::MOE_MM_CM2_IQ4_XS_N16, "moe_mm_cm2_iq4_xs_n16"),
                    (shaders::MOE_MM_CM2_IQ4_XS_N32, "moe_mm_cm2_iq4_xs_n32"),
                    (shaders::MOE_MM_CM2_IQ4_XS_N64, "moe_mm_cm2_iq4_xs_n64"),
                    (shaders::MOE_MM_CM2_IQ4_XS_N128, "moe_mm_cm2_iq4_xs_n128"),
                ],
            ),
            (
                BlockType::Q3K,
                [
                    (shaders::MOE_MM_CM2_Q3_K_N16, "moe_mm_cm2_q3_k_n16"),
                    (shaders::MOE_MM_CM2_Q3_K_N32, "moe_mm_cm2_q3_k_n32"),
                    (shaders::MOE_MM_CM2_Q3_K_N64, "moe_mm_cm2_q3_k_n64"),
                    (shaders::MOE_MM_CM2_Q3_K_N128, "moe_mm_cm2_q3_k_n128"),
                ],
            ),
            (
                BlockType::Q2K,
                [
                    (shaders::MOE_MM_CM2_Q2_K_N16, "moe_mm_cm2_q2_k_n16"),
                    (shaders::MOE_MM_CM2_Q2_K_N32, "moe_mm_cm2_q2_k_n32"),
                    (shaders::MOE_MM_CM2_Q2_K_N64, "moe_mm_cm2_q2_k_n64"),
                    (shaders::MOE_MM_CM2_Q2_K_N128, "moe_mm_cm2_q2_k_n128"),
                ],
            ),
            (
                BlockType::Q8K,
                [
                    (shaders::MOE_MM_CM2_Q8_K_N16, "moe_mm_cm2_q8_k_n16"),
                    (shaders::MOE_MM_CM2_Q8_K_N32, "moe_mm_cm2_q8_k_n32"),
                    (shaders::MOE_MM_CM2_Q8_K_N64, "moe_mm_cm2_q8_k_n64"),
                    (shaders::MOE_MM_CM2_Q8_K_N128, "moe_mm_cm2_q8_k_n128"),
                ],
            ),
            (
                BlockType::NVFP4,
                [
                    (shaders::MOE_MM_CM2_NVFP4_N16, "moe_mm_cm2_nvfp4_n16"),
                    (shaders::MOE_MM_CM2_NVFP4_N32, "moe_mm_cm2_nvfp4_n32"),
                    (shaders::MOE_MM_CM2_NVFP4_N64, "moe_mm_cm2_nvfp4_n64"),
                    (shaders::MOE_MM_CM2_NVFP4_N128, "moe_mm_cm2_nvfp4_n128"),
                ],
            ),
        ];
        let mut specs = Vec::new();
        specs.extend(mul_mmc);
        specs.extend(mul_mmcl);
        specs.extend(moe_mmc);
        specs.extend(prefill);
        specs.push(
            PipelineSpec::new(
                shaders::FLASH_ATTN_CM,
                ops::FLASH_BINDINGS,
                ops::FLASH_PUSH_BYTES,
                "flash_attn_cm",
            )
            .subgroup(subgroup),
        );
        specs.push(
            PipelineSpec::new(
                shaders::MATMUL_F32_CM,
                ops::BINDINGS,
                ops::MATMUL_PUSH_BYTES,
                "matmul_f32_cm",
            )
            .subgroup(subgroup),
        );
        specs.push(
            PipelineSpec::new(
                shaders::MATMUL_F32_CM_BH,
                ops::BINDINGS,
                ops::MATMUL_PUSH_BYTES,
                "matmul_f32_cm_bh",
            )
            .subgroup(subgroup),
        );
        specs.push(
            PipelineSpec::new(
                shaders::MATMUL_BF16_CM,
                ops::BINDINGS,
                ops::MATMUL_PUSH_BYTES,
                "matmul_bf16_cm",
            )
            .subgroup(subgroup),
        );
        specs.push(
            PipelineSpec::new(
                shaders::MATMUL_BF16_CM,
                ops::BINDINGS,
                ops::MATMUL_PUSH_BYTES,
                "matmul_f16_cm",
            )
            .subgroup(subgroup)
            .constant(HALF_F16),
        );
        for (spirv, name, constant) in [
            (shaders::MATMUL_F32_CM64, "matmul_f32_cm64", None),
            (shaders::MATMUL_F32_CM64_BH, "matmul_f32_cm64_bh", None),
            (shaders::MATMUL_BF16_CM64, "matmul_bf16_cm64", None),
            (shaders::MATMUL_BF16_CM64, "matmul_f16_cm64", Some(HALF_F16)),
        ] {
            let spec = PipelineSpec::new(spirv, ops::BINDINGS, ops::MATMUL_PUSH_BYTES, name)
                .subgroup(subgroup);
            specs.push(match constant {
                Some(value) => spec.constant(value),
                None => spec,
            });
        }
        specs.push(
            PipelineSpec::new(
                shaders::FLASH_ATTN_RELPOS_CM,
                ops::RELPOS_BINDINGS,
                ops::RELPOS_PUSH_BYTES,
                "flash_attn_relpos_cm",
            )
            .subgroup(subgroup),
        );
        specs.push(
            PipelineSpec::new(
                shaders::FV510_TB_GROUPED_CM,
                crate::fv510::FV510_TB_GROUPED_GEMM_BINDINGS,
                crate::fv510::FV510_TB_GROUPED_GEMM_PUSH_BYTES,
                "fv510_tb_grouped_cm",
            )
            .subgroup(subgroup),
        );
        specs.push(PipelineSpec::new(
            shaders::CONVERT_F16,
            CONVERT_BINDINGS,
            CONVERT_PUSH_BYTES,
            "convert_f16",
        ));
        specs.push(
            PipelineSpec::new(
                shaders::CONVERT_F16,
                CONVERT_BINDINGS,
                CONVERT_PUSH_BYTES,
                "convert_f16_bf16",
            )
            .constant(X_BF16),
        );
        specs.push(
            PipelineSpec::new(
                shaders::CONVERT_F16,
                CONVERT_BINDINGS,
                CONVERT_PUSH_BYTES,
                "convert_f16_f16",
            )
            .constant(TYPE_F16),
        );
        specs.push(PipelineSpec::new(
            shaders::MOE_GATHER_F16,
            MOE_GATHER_BINDINGS,
            MOE_GATHER_PUSH_BYTES,
            "moe_gather_f16",
        ));
        specs.push(
            PipelineSpec::new(
                shaders::MOE_GATHER_F16,
                MOE_GATHER_BINDINGS,
                MOE_GATHER_PUSH_BYTES,
                "moe_gather_f16_bf16",
            )
            .constant(X_BF16),
        );
        specs.push(
            PipelineSpec::new(
                shaders::MOE_GATHER_F16,
                MOE_GATHER_BINDINGS,
                MOE_GATHER_PUSH_BYTES,
                "moe_gather_f16_f16",
            )
            .constant(TYPE_F16),
        );
        // the verify matvec on matrix cores, plain and GLU, for the types that have it
        let mul_mvc_types = [(
            BlockType::IQ4KS,
            [
                (
                    shaders::MUL_MVC_IQ4_KS,
                    "mul_mvc_iq4_ks",
                    MVC_BINDINGS,
                    MVC_PUSH_BYTES,
                ),
                (
                    shaders::MUL_MVC_GLU_IQ4_KS,
                    "mul_mvc_glu_iq4_ks",
                    MVC_GLU_BINDINGS,
                    MVC_GLU_PUSH_BYTES,
                ),
            ],
        )];
        for (_, builds) in &mul_mvc_types {
            for &(spirv, name, bindings, push) in builds {
                specs.push(PipelineSpec::new(spirv, bindings, push, name).subgroup(subgroup));
            }
        }
        // the types whose blocks take one scale and offset (mul_mmq_cm_main.glsl's)
        let mul_mmq_cm_types = [
            (BlockType::Q8_0, shaders::MUL_MMQ_CM_Q8_0, "mul_mmq_cm_q8_0"),
            (BlockType::Q5_0, shaders::MUL_MMQ_CM_Q5_0, "mul_mmq_cm_q5_0"),
            (BlockType::Q4_0, shaders::MUL_MMQ_CM_Q4_0, "mul_mmq_cm_q4_0"),
            (BlockType::Q4_1, shaders::MUL_MMQ_CM_Q4_1, "mul_mmq_cm_q4_1"),
            (BlockType::Q5_1, shaders::MUL_MMQ_CM_Q5_1, "mul_mmq_cm_q5_1"),
            (BlockType::Q4K, shaders::MUL_MMQ_CM_Q4_K, "mul_mmq_cm_q4_k"),
            (BlockType::Q5K, shaders::MUL_MMQ_CM_Q5_K, "mul_mmq_cm_q5_k"),
            (
                BlockType::IQ4XS,
                shaders::MUL_MMQ_CM_IQ4_XS,
                "mul_mmq_cm_iq4_xs",
            ),
            (
                BlockType::IQ3S,
                shaders::MUL_MMQ_CM_IQ3_S,
                "mul_mmq_cm_iq3_s",
            ),
            (
                BlockType::IQ2XXS,
                shaders::MUL_MMQ_CM_IQ2_XXS,
                "mul_mmq_cm_iq2_xxs",
            ),
            (
                BlockType::IQ3XXS,
                shaders::MUL_MMQ_CM_IQ3_XXS,
                "mul_mmq_cm_iq3_xxs",
            ),
            (
                BlockType::IQ2KS,
                shaders::MUL_MMQ_CM_IQ2_KS,
                "mul_mmq_cm_iq2_ks",
            ),
            (
                BlockType::IQ3KS,
                shaders::MUL_MMQ_CM_IQ3_KS,
                "mul_mmq_cm_iq3_ks",
            ),
            (
                BlockType::IQ4KSS,
                shaders::MUL_MMQ_CM_IQ4_KSS,
                "mul_mmq_cm_iq4_kss",
            ),
            (
                BlockType::IQ2KL,
                shaders::MUL_MMQ_CM_IQ2_KL,
                "mul_mmq_cm_iq2_kl",
            ),
            (
                BlockType::IQ1KT,
                shaders::MUL_MMQ_CM_IQ1_KT,
                "mul_mmq_cm_iq1_kt",
            ),
            (
                BlockType::IQ2KT,
                shaders::MUL_MMQ_CM_IQ2_KT,
                "mul_mmq_cm_iq2_kt",
            ),
            (
                BlockType::IQ3KT,
                shaders::MUL_MMQ_CM_IQ3_KT,
                "mul_mmq_cm_iq3_kt",
            ),
            (
                BlockType::IQ4KT,
                shaders::MUL_MMQ_CM_IQ4_KT,
                "mul_mmq_cm_iq4_kt",
            ),
            (
                BlockType::IQ5KS,
                shaders::MUL_MMQ_CM_IQ5_KS,
                "mul_mmq_cm_iq5_ks",
            ),
            (
                BlockType::TQ1_0,
                shaders::MUL_MMQ_CM_TQ1_0,
                "mul_mmq_cm_tq1_0",
            ),
            (
                BlockType::TQ2_0,
                shaders::MUL_MMQ_CM_TQ2_0,
                "mul_mmq_cm_tq2_0",
            ),
            (BlockType::Q1_0, shaders::MUL_MMQ_CM_Q1_0, "mul_mmq_cm_q1_0"),
            (BlockType::Q2_0, shaders::MUL_MMQ_CM_Q2_0, "mul_mmq_cm_q2_0"),
            (
                BlockType::PTQ1_0,
                shaders::MUL_MMQ_CM_PTQ1_0,
                "mul_mmq_cm_ptq1_0",
            ),
            (
                BlockType::MXFP4,
                shaders::MUL_MMQ_CM_MXFP4,
                "mul_mmq_cm_mxfp4",
            ),
            (
                BlockType::IQ4NL,
                shaders::MUL_MMQ_CM_IQ4_NL,
                "mul_mmq_cm_iq4_nl",
            ),
            (
                BlockType::IQ4KS,
                shaders::MUL_MMQ_CM_IQ4_KS,
                "mul_mmq_cm_iq4_ks",
            ),
        ];
        let moe_mmq_cm_types = [
            (BlockType::Q8_0, shaders::MOE_MMQ_CM_Q8_0, "moe_mmq_cm_q8_0"),
            (BlockType::Q5_0, shaders::MOE_MMQ_CM_Q5_0, "moe_mmq_cm_q5_0"),
            (BlockType::Q4_0, shaders::MOE_MMQ_CM_Q4_0, "moe_mmq_cm_q4_0"),
            (BlockType::Q4_1, shaders::MOE_MMQ_CM_Q4_1, "moe_mmq_cm_q4_1"),
            (BlockType::Q5_1, shaders::MOE_MMQ_CM_Q5_1, "moe_mmq_cm_q5_1"),
            (BlockType::Q4K, shaders::MOE_MMQ_CM_Q4_K, "moe_mmq_cm_q4_k"),
            (BlockType::Q5K, shaders::MOE_MMQ_CM_Q5_K, "moe_mmq_cm_q5_k"),
            (
                BlockType::IQ4XS,
                shaders::MOE_MMQ_CM_IQ4_XS,
                "moe_mmq_cm_iq4_xs",
            ),
            (
                BlockType::IQ3S,
                shaders::MOE_MMQ_CM_IQ3_S,
                "moe_mmq_cm_iq3_s",
            ),
            (
                BlockType::IQ2XXS,
                shaders::MOE_MMQ_CM_IQ2_XXS,
                "moe_mmq_cm_iq2_xxs",
            ),
            (
                BlockType::IQ3XXS,
                shaders::MOE_MMQ_CM_IQ3_XXS,
                "moe_mmq_cm_iq3_xxs",
            ),
            (
                BlockType::IQ2KS,
                shaders::MOE_MMQ_CM_IQ2_KS,
                "moe_mmq_cm_iq2_ks",
            ),
            (
                BlockType::IQ3KS,
                shaders::MOE_MMQ_CM_IQ3_KS,
                "moe_mmq_cm_iq3_ks",
            ),
            (
                BlockType::IQ4KSS,
                shaders::MOE_MMQ_CM_IQ4_KSS,
                "moe_mmq_cm_iq4_kss",
            ),
            (
                BlockType::IQ2KL,
                shaders::MOE_MMQ_CM_IQ2_KL,
                "moe_mmq_cm_iq2_kl",
            ),
            (
                BlockType::IQ1KT,
                shaders::MOE_MMQ_CM_IQ1_KT,
                "moe_mmq_cm_iq1_kt",
            ),
            (
                BlockType::IQ2KT,
                shaders::MOE_MMQ_CM_IQ2_KT,
                "moe_mmq_cm_iq2_kt",
            ),
            (
                BlockType::IQ3KT,
                shaders::MOE_MMQ_CM_IQ3_KT,
                "moe_mmq_cm_iq3_kt",
            ),
            (
                BlockType::IQ4KT,
                shaders::MOE_MMQ_CM_IQ4_KT,
                "moe_mmq_cm_iq4_kt",
            ),
            (
                BlockType::IQ5KS,
                shaders::MOE_MMQ_CM_IQ5_KS,
                "moe_mmq_cm_iq5_ks",
            ),
            (
                BlockType::TQ1_0,
                shaders::MOE_MMQ_CM_TQ1_0,
                "moe_mmq_cm_tq1_0",
            ),
            (
                BlockType::TQ2_0,
                shaders::MOE_MMQ_CM_TQ2_0,
                "moe_mmq_cm_tq2_0",
            ),
            (BlockType::Q1_0, shaders::MOE_MMQ_CM_Q1_0, "moe_mmq_cm_q1_0"),
            (BlockType::Q2_0, shaders::MOE_MMQ_CM_Q2_0, "moe_mmq_cm_q2_0"),
            (
                BlockType::PTQ1_0,
                shaders::MOE_MMQ_CM_PTQ1_0,
                "moe_mmq_cm_ptq1_0",
            ),
            (
                BlockType::IQ1S,
                shaders::MOE_MMQ_CM_IQ1_S,
                "moe_mmq_cm_iq1_s",
            ),
            (
                BlockType::MXFP4,
                shaders::MOE_MMQ_CM_MXFP4,
                "moe_mmq_cm_mxfp4",
            ),
            (
                BlockType::IQ4NL,
                shaders::MOE_MMQ_CM_IQ4_NL,
                "moe_mmq_cm_iq4_nl",
            ),
            (
                BlockType::IQ4KS,
                shaders::MOE_MMQ_CM_IQ4_KS,
                "moe_mmq_cm_iq4_ks",
            ),
        ];
        // beside cm2 on NVIDIA, int8 only where it beats cm2's f16 (Runs 88, 112: the dense Q8_0 and Q5_K prompt
        // matmuls) or where cm2 has no build for the type (the KHR f16 tiles are slower still)
        let nvidia_beside_cm2 = cm2 && int8_depth == NV_INT8_DEPTH;
        let mul_mmq_cm_types: Vec<_> = mul_mmq_cm_types
            .into_iter()
            .filter(|&(ty, ..)| {
                !nvidia_beside_cm2
                    || matches!(ty, BlockType::Q8_0 | BlockType::Q5K)
                    || !mul_mm_cm2_types.iter().any(|&(t, ..)| t == ty)
            })
            .collect();
        // the 16x8x32 int8 builds for a verify step's tokens, beside cm2 too (whose 128-token tiles waste them), where
        // the device lists 16x8x32 int8 and NVIDIA's accumulator layout holds
        let has_16x8x32 = device.cooperative_matrix_shapes().iter().any(|p| {
            (p.m, p.n, p.k) == (MVQ_TC_ROWS as u32, MATVEC_MAX_ROWS as u32, NV_INT8_DEPTH)
                && p.a == crate::kit::vk::ComponentTypeKHR::SINT8
                && p.b == crate::kit::vk::ComponentTypeKHR::SINT8
                && p.c == crate::kit::vk::ComponentTypeKHR::SINT32
                && p.result == crate::kit::vk::ComponentTypeKHR::SINT32
                && p.scope == crate::kit::vk::ScopeKHR::SUBGROUP
        });
        let tc = int8 && int8_depth == NV_INT8_DEPTH && has_16x8x32;
        let mul_mvq_tc_types = [
            (BlockType::Q4K, shaders::MUL_MVQ_TC_Q4_K, "mul_mvq_tc_q4_k"),
            (
                BlockType::IQ4KS,
                shaders::MUL_MVQ_TC_IQ4_KS,
                "mul_mvq_tc_iq4_ks",
            ),
            (BlockType::Q5K, shaders::MUL_MVQ_TC_Q5_K, "mul_mvq_tc_q5_k"),
            (
                BlockType::IQ4XS,
                shaders::MUL_MVQ_TC_IQ4_XS,
                "mul_mvq_tc_iq4_xs",
            ),
            (BlockType::Q4_0, shaders::MUL_MVQ_TC_Q4_0, "mul_mvq_tc_q4_0"),
            (BlockType::Q8_0, shaders::MUL_MVQ_TC_Q8_0, "mul_mvq_tc_q8_0"),
            (BlockType::Q6K, shaders::MUL_MVQ_TC_Q6_K, "mul_mvq_tc_q6_k"),
        ];
        let moe_mmq_cm_types: Vec<_> = moe_mmq_cm_types
            .into_iter()
            .filter(|&(ty, ..)| {
                !nvidia_beside_cm2 || !moe_mm_cm2_types.iter().any(|&(t, _)| t == ty)
            })
            .collect();
        if int8 {
            specs.extend(mul_mmq_cm_types.iter().map(|&(_, spirv, name)| {
                PipelineSpec::new(spirv, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES, name)
                    .subgroup(subgroup)
                    .constant(int8_depth)
            }));
            specs.extend(moe_mmq_cm_types.iter().map(|&(_, spirv, name)| {
                PipelineSpec::new(spirv, ops::MOE_MM_BINDINGS, ops::MOE_MM_PUSH_BYTES, name)
                    .subgroup(subgroup)
                    .constant(int8_depth)
            }));
        }
        if tc {
            specs.extend(mul_mvq_tc_types.iter().map(|&(_, spirv, name)| {
                // its workgroups a compute unit decide its K splits
                PipelineSpec::new(spirv, MATVECS_BINDINGS, MATMUL_Q_PUSH_BYTES, name)
                    .subgroup(subgroup)
                    .resident()
            }));
        }
        if cm2 {
            specs.extend(mul_mm_cm2_types.map(|(_, spirv, name)| {
                // its workgroups a compute unit decide its K splits
                PipelineSpec::new(spirv, MOE_CM2_BINDINGS, MUL_CM2_PUSH_BYTES, name).resident()
            }));
            specs.extend(
                moe_mm_cm2_types
                    .iter()
                    .flat_map(|(_, builds)| builds.map(cm2_spec)),
            );
            for (spirv, name) in [
                (shaders::PAGED_PREFILL_CM2, "paged_prefill_cm2"),
                (shaders::PAGED_PREFILL_CM2_QUANT, "paged_prefill_cm2_quant"),
            ] {
                specs.push(PipelineSpec::new(
                    spirv,
                    ops::PAGED_PREFILL_BINDINGS,
                    ops::PAGED_PREFILL_PUSH_BYTES,
                    name,
                ));
            }
            for (spirv, name) in [
                (shaders::QSA_ROWS_CM2, "qsa_rows_cm2"),
                (shaders::QSA_ROWS_CM2_QUANT, "qsa_rows_cm2_quant"),
            ] {
                specs.push(PipelineSpec::new(
                    spirv,
                    ops::QSA_ROWS_BINDINGS,
                    ops::QSA_ROWS_PUSH_BYTES,
                    name,
                ));
            }
            for (spirv, name) in [
                (shaders::PAGED_PREFILL_CM2_H512, "paged_prefill_cm2_h512"),
                (
                    shaders::PAGED_PREFILL_CM2_H512_QUANT,
                    "paged_prefill_cm2_h512_quant",
                ),
                (shaders::PAGED_PREFILL_CM2_H128, "paged_prefill_cm2_h128"),
                (
                    shaders::PAGED_PREFILL_CM2_H128_QUANT,
                    "paged_prefill_cm2_h128_quant",
                ),
                (shaders::PAGED_PREFILL_CM2_H64, "paged_prefill_cm2_h64"),
                (
                    shaders::PAGED_PREFILL_CM2_H64_QUANT,
                    "paged_prefill_cm2_h64_quant",
                ),
            ] {
                specs.push(PipelineSpec::new(
                    spirv,
                    ops::PAGED_PREFILL_BINDINGS,
                    ops::PAGED_PREFILL_PUSH_BYTES,
                    name,
                ));
            }
            // the prompt builds' softcap twins (softcap.glsl's constant 0 set)
            for (spirv, name) in [
                (shaders::PAGED_PREFILL_CM2, "paged_prefill_cm2_capped"),
                (
                    shaders::PAGED_PREFILL_CM2_QUANT,
                    "paged_prefill_cm2_quant_capped",
                ),
                (
                    shaders::PAGED_PREFILL_CM2_H512,
                    "paged_prefill_cm2_h512_capped",
                ),
                (
                    shaders::PAGED_PREFILL_CM2_H512_QUANT,
                    "paged_prefill_cm2_h512_quant_capped",
                ),
                (
                    shaders::PAGED_PREFILL_CM2_H128,
                    "paged_prefill_cm2_h128_capped",
                ),
                (
                    shaders::PAGED_PREFILL_CM2_H128_QUANT,
                    "paged_prefill_cm2_h128_quant_capped",
                ),
                (
                    shaders::PAGED_PREFILL_CM2_H64,
                    "paged_prefill_cm2_h64_capped",
                ),
                (
                    shaders::PAGED_PREFILL_CM2_H64_QUANT,
                    "paged_prefill_cm2_h64_quant_capped",
                ),
            ] {
                specs.push(
                    PipelineSpec::new(
                        spirv,
                        ops::PAGED_PREFILL_BINDINGS,
                        ops::PAGED_PREFILL_PUSH_BYTES,
                        name,
                    )
                    .constant(1),
                );
            }
            const FLASH_PROMPT_CONSTS: [[u32; 2]; 6] =
                [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]];
            for (spirv, names) in [
                (
                    shaders::FLASH_PROMPT_CM2_H64,
                    [
                        "flash_prompt_cm2_h64_f32",
                        "flash_prompt_cm2_h64_bf16",
                        "flash_prompt_cm2_h64_f16",
                        "flash_prompt_cm2_h64_f32_capped",
                        "flash_prompt_cm2_h64_bf16_capped",
                        "flash_prompt_cm2_h64_f16_capped",
                    ],
                ),
                (
                    shaders::FLASH_PROMPT_CM2_H128,
                    [
                        "flash_prompt_cm2_h128_f32",
                        "flash_prompt_cm2_h128_bf16",
                        "flash_prompt_cm2_h128_f16",
                        "flash_prompt_cm2_h128_f32_capped",
                        "flash_prompt_cm2_h128_bf16_capped",
                        "flash_prompt_cm2_h128_f16_capped",
                    ],
                ),
                (
                    shaders::FLASH_PROMPT_CM2,
                    [
                        "flash_prompt_cm2_f32",
                        "flash_prompt_cm2_bf16",
                        "flash_prompt_cm2_f16",
                        "flash_prompt_cm2_f32_capped",
                        "flash_prompt_cm2_bf16_capped",
                        "flash_prompt_cm2_f16_capped",
                    ],
                ),
                (
                    shaders::FLASH_PROMPT_CM2_H512,
                    [
                        "flash_prompt_cm2_h512_f32",
                        "flash_prompt_cm2_h512_bf16",
                        "flash_prompt_cm2_h512_f16",
                        "flash_prompt_cm2_h512_f32_capped",
                        "flash_prompt_cm2_h512_bf16_capped",
                        "flash_prompt_cm2_h512_f16_capped",
                    ],
                ),
            ] {
                for (name, consts) in names.into_iter().zip(&FLASH_PROMPT_CONSTS) {
                    specs.push(
                        PipelineSpec::new(
                            spirv,
                            ops::PAGED_PREFILL_BINDINGS,
                            ops::PAGED_PREFILL_PUSH_BYTES,
                            name,
                        )
                        .constants(consts),
                    );
                }
            }
        }
        let mut built = cache.build_all(device, &specs)?.into_iter();
        let mut take = |n: usize| built.by_ref().take(n).collect::<Vec<_>>();
        let mul_mmc = take(BLOCK_TYPES);
        let mul_mmcl = take(BLOCK_TYPES);
        let moe_mmc = take(BLOCK_TYPES);
        let paged_prefill: [Pipeline; PREFILL_CM_BUILDS] = take(PREFILL_CM_BUILDS)
            .try_into()
            .ok()
            .expect("the prefill pipelines and their capped twins");
        let [flash_attn]: [Pipeline; 1] = take(1).try_into().ok().expect("one attention pipeline");
        let [matmul_f32, matmul_f32_bh, matmul_bf16_cm, matmul_f16_cm]: [Pipeline; 4] =
            take(4).try_into().ok().expect("four matmul pipelines");
        let matmul_cm64: [Pipeline; 4] = take(4)
            .try_into()
            .ok()
            .expect("four 64-tile matmul pipelines");
        let [flash_attn_relpos]: [Pipeline; 1] = take(1)
            .try_into()
            .ok()
            .expect("one relative-position pipeline");
        let [fv510_tb_grouped_cm]: [Pipeline; 1] = take(1)
            .try_into()
            .ok()
            .expect("one fv510 grouped cooperative-matrix pipeline");
        let [
            convert_f16,
            convert_f16_bf16,
            convert_f16_f16,
            moe_gather_f16,
            moe_gather_f16_bf16,
            moe_gather_f16_f16,
        ]: [Pipeline; 6] = take(6).try_into().ok().expect("six pipelines");
        let mut mul_mvc: Vec<Option<[Pipeline; 2]>> = (0..BLOCK_TYPES).map(|_| None).collect();
        for (ty, _) in mul_mvc_types {
            mul_mvc[ty as usize] = Some(take(2).try_into().ok().expect("a plain and a GLU build"));
        }
        let mut mul_mmq_cm: Vec<Option<Pipeline>> = (0..BLOCK_TYPES).map(|_| None).collect();
        if int8 {
            let count = mul_mmq_cm_types.len();
            for ((ty, _, _), pipeline) in mul_mmq_cm_types.into_iter().zip(take(count)) {
                mul_mmq_cm[ty as usize] = Some(pipeline);
            }
        }
        let mut moe_mmq_cm: Vec<Option<Pipeline>> = (0..BLOCK_TYPES).map(|_| None).collect();
        if int8 {
            let count = moe_mmq_cm_types.len();
            for ((ty, _, _), pipeline) in moe_mmq_cm_types.into_iter().zip(take(count)) {
                moe_mmq_cm[ty as usize] = Some(pipeline);
            }
        }
        let mut mul_mvq_tc: Vec<Option<Pipeline>> = (0..BLOCK_TYPES).map(|_| None).collect();
        if tc {
            let count = mul_mvq_tc_types.len();
            for ((ty, _, _), pipeline) in mul_mvq_tc_types.into_iter().zip(take(count)) {
                mul_mvq_tc[ty as usize] = Some(pipeline);
            }
        }
        let mut moe_mm_cm2: Vec<Option<[Pipeline; 4]>> = (0..BLOCK_TYPES).map(|_| None).collect();
        let mut mul_mm_cm2: Vec<Option<Pipeline>> = (0..BLOCK_TYPES).map(|_| None).collect();
        if cm2 {
            for ((ty, _, _), pipeline) in mul_mm_cm2_types
                .into_iter()
                .zip(take(mul_mm_cm2_types.len()))
            {
                mul_mm_cm2[ty as usize] = Some(pipeline);
            }
            for (ty, _) in moe_mm_cm2_types {
                moe_mm_cm2[ty as usize] = Some(take(4).try_into().ok().expect("four tile widths"));
            }
        }
        let paged_prefill_cm2: Option<[Pipeline; CM2_PREFILL_BUILDS]> = cm2.then(|| {
            take(CM2_PREFILL_BUILDS)
                .try_into()
                .ok()
                .expect("the cm2 prefill pipelines, QSA's rows and the capped twins")
        });
        let flash_prompt_cm2: Option<[Pipeline; CM2_FLASH_PROMPT_BUILDS]> = cm2.then(|| {
            take(CM2_FLASH_PROMPT_BUILDS)
                .try_into()
                .ok()
                .expect("the contiguous-KV cm2 prompt pipelines and their capped twins")
        });
        Ok(Self {
            mul_mmc,
            mul_mmcl,
            convert_f16,
            convert_f16_bf16,
            convert_f16_f16,
            mul_mvc,
            moe_mmc,
            moe_gather_f16,
            moe_gather_f16_bf16,
            moe_gather_f16_f16,
            paged_prefill,
            flash_attn,
            matmul_f32,
            matmul_f32_bh,
            matmul_bf16_cm,
            matmul_f16_cm,
            matmul_cm64,
            flash_attn_relpos,
            fv510_tb_grouped_cm,
            moe_mm_cm2,
            mul_mm_cm2,
            paged_prefill_cm2,
            flash_prompt_cm2,
            mul_mmq_cm,
            mul_mvq_tc,
            moe_mmq_cm,
        })
    }

    pub(crate) fn moe_mmq_cm(&self, ty: BlockType) -> Option<&Pipeline> {
        self.moe_mmq_cm[ty as usize].as_ref()
    }

    // the routed activations' gather to f16, from f32, bf16 or f16
    pub(crate) fn moe_gather_from(&self, half: Option<Half>) -> &Pipeline {
        match half {
            None => &self.moe_gather_f16,
            Some(Half::Bf16) => &self.moe_gather_f16_bf16,
            Some(Half::F16) => &self.moe_gather_f16_f16,
        }
    }

    fn convert_f16_from(&self, half: Option<Half>) -> &Pipeline {
        match half {
            None => &self.convert_f16,
            Some(Half::Bf16) => &self.convert_f16_bf16,
            Some(Half::F16) => &self.convert_f16_f16,
        }
    }

    /// The verify matvec on matrix cores over `ty`, plain or GLU, where the type has one.
    fn mul_mvc(&self, ty: BlockType, glu: bool) -> Option<&Pipeline> {
        self.mul_mvc[ty as usize]
            .as_ref()
            .map(|[plain, fused]| if glu { fused } else { plain })
    }

    pub(crate) fn mul_mmq_cm(&self, ty: BlockType) -> Option<&Pipeline> {
        self.mul_mmq_cm[ty as usize].as_ref()
    }

    pub(crate) fn mul_mvq_tc(&self, ty: BlockType) -> Option<&Pipeline> {
        self.mul_mvq_tc[ty as usize].as_ref()
    }

    /// Prompt attention over `shape`'s cache on matrix cores, where this device runs it, for heads of `width`.
    pub(crate) fn paged_prefill(
        &self,
        shape: ops::CacheShape,
        width: PrefillWidth,
        capped: bool,
    ) -> &Pipeline {
        let at = (usize::from(capped) * PREFILL_WIDTHS + width as usize) * PREFILL_CACHE_TYPES;
        let [f32, f16, quant] = [0, 1, 2].map(|i| &self.paged_prefill[at + i]);
        if shape.quant.is_some() {
            quant
        } else if shape.f16 {
            f16
        } else {
            f32
        }
    }

    /// Whether the device has the cm2 prompt attention.
    pub(crate) fn has_paged_prefill_cm2(&self) -> bool {
        self.paged_prefill_cm2.is_some()
    }

    /// The cm2 prompt attention for an f16 or quantized cache of `shape` (heads of 64, 128, 256 or 512), its softcap twin
    /// where `capped`, and its (row, head) pairs a workgroup.
    pub(crate) fn paged_prefill_cm2(
        &self,
        shape: ops::CacheShape,
        capped: bool,
    ) -> Option<(&Pipeline, usize)> {
        let [
            f16,
            quant,
            _,
            _,
            f16_512,
            quant_512,
            f16_128,
            quant_128,
            f16_64,
            quant_64,
            c_f16,
            c_quant,
            c_f16_512,
            c_quant_512,
            c_f16_128,
            c_quant_128,
            c_f16_64,
            c_quant_64,
        ] = self.paged_prefill_cm2.as_ref()?;
        let [
            f16,
            quant,
            f16_512,
            quant_512,
            f16_128,
            quant_128,
            f16_64,
            quant_64,
        ] = if capped {
            [
                c_f16,
                c_quant,
                c_f16_512,
                c_quant_512,
                c_f16_128,
                c_quant_128,
                c_f16_64,
                c_quant_64,
            ]
        } else {
            [
                f16, quant, f16_512, quant_512, f16_128, quant_128, f16_64, quant_64,
            ]
        };
        let (f16, quant, rows) = match shape.head_size {
            ops::PREFILL_CM2_NARROWEST_HEAD => (f16_64, quant_64, ops::PREFILL_CM2_ROWS),
            ops::PREFILL_CM2_NARROW_HEAD => (f16_128, quant_128, ops::PREFILL_CM2_ROWS),
            ops::PREFILL_CM2_HEAD => (f16, quant, ops::PREFILL_CM2_ROWS),
            ops::PREFILL_CM2_WIDE_HEAD => (f16_512, quant_512, ops::PREFILL_CM2_WIDE_ROWS),
            _ => return None,
        };
        match shape.quant {
            Some(_) => Some((quant, rows)),
            None => shape.f16.then_some((f16, rows)),
        }
    }

    /// Whether `pipeline` is one of the cm2 prompt builds (which write their output themselves over one split).
    pub(crate) fn is_paged_prefill_cm2(&self, pipeline: &Pipeline) -> bool {
        self.paged_prefill_cm2
            .iter()
            .flatten()
            .any(|p| std::ptr::eq(p, pipeline))
    }

    /// The contiguous-KV cm2 prompt attention for `head_size` (64, 128, 256 or 512), its softcap twin where `capped`,
    /// specialized for `kv_half` (f32, bf16, f16), and its (row, head) pairs a workgroup.
    pub(crate) fn flash_prompt_cm2(
        &self,
        head_size: usize,
        capped: bool,
        kv_half: Option<Half>,
    ) -> Option<(&Pipeline, usize)> {
        let builds = self.flash_prompt_cm2.as_ref()?;
        let (head_i, rows) = match head_size {
            ops::PREFILL_CM2_NARROWEST_HEAD => (0, ops::PREFILL_CM2_ROWS),
            ops::PREFILL_CM2_NARROW_HEAD => (1, ops::PREFILL_CM2_ROWS),
            ops::PREFILL_CM2_HEAD => (2, ops::PREFILL_CM2_ROWS),
            ops::PREFILL_CM2_WIDE_HEAD => (3, ops::PREFILL_CM2_WIDE_ROWS),
            _ => return None,
        };
        let ty = match kv_half {
            None => 0,
            Some(Half::Bf16) => 1,
            Some(Half::F16) => 2,
        };
        Some((&builds[head_i * 6 + usize::from(capped) * 3 + ty], rows))
    }

    pub(crate) fn qsa_rows_cm2(&self, shape: ops::CacheShape) -> Option<&Pipeline> {
        let [_, _, f16, quant, ..] = self.paged_prefill_cm2.as_ref()?;
        if shape.head_size != ops::PREFILL_CM2_HEAD {
            return None;
        }
        match shape.quant {
            Some(_) => Some(quant),
            None => shape.f16.then_some(f16),
        }
    }

    fn mul_mmc(&self, ty: BlockType) -> &Pipeline {
        &self.mul_mmc[ty as usize]
    }

    fn mul_mmcl(&self, ty: BlockType) -> &Pipeline {
        &self.mul_mmcl[ty as usize]
    }

    pub(crate) fn moe_mmc(&self, ty: BlockType) -> &Pipeline {
        &self.moe_mmc[ty as usize]
    }

    /// The expert matmul on NV_cooperative_matrix2 over `ty`'s blocks, where the device and type have one: a build
    /// each for the tiles of up to 16, 32, 64 and 128 routes.
    pub(crate) fn moe_mm_cm2(&self, ty: BlockType) -> Option<&[Pipeline; 4]> {
        self.moe_mm_cm2[ty as usize].as_ref()
    }

    pub(crate) fn all(&self) -> impl Iterator<Item = &Pipeline> {
        self.mul_mmc
            .iter()
            .chain(&self.mul_mmcl)
            .chain(&self.moe_mmc)
            .chain([
                &self.convert_f16,
                &self.convert_f16_bf16,
                &self.convert_f16_f16,
                &self.moe_gather_f16,
                &self.moe_gather_f16_bf16,
                &self.moe_gather_f16_f16,
                &self.flash_attn,
                &self.matmul_f32,
                &self.matmul_f32_bh,
                &self.matmul_bf16_cm,
                &self.matmul_f16_cm,
                &self.flash_attn_relpos,
                &self.fv510_tb_grouped_cm,
            ])
            .chain(&self.matmul_cm64)
            .chain(&self.paged_prefill)
            .chain(self.mul_mvc.iter().flatten().flatten())
            .chain(self.moe_mm_cm2.iter().flatten().flatten())
            .chain(self.mul_mm_cm2.iter().flatten())
            .chain(self.paged_prefill_cm2.iter().flatten())
            .chain(self.flash_prompt_cm2.iter().flatten())
            .chain(self.mul_mmq_cm.iter().flatten())
            .chain(self.mul_mvq_tc.iter().flatten())
            .chain(self.moe_mmq_cm.iter().flatten())
    }

    /// # Safety
    /// No submit may still use the pipelines.
    pub(crate) unsafe fn destroy(&self, device: &crate::kit::ash::Device) {
        for pipeline in self.all() {
            // SAFETY: the caller's contract
            unsafe { pipeline.destroy(device) };
        }
    }
}

/// A GGUF weight's block format the matvec kernels read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BlockType {
    /// an f16 scale and 32 int8 values
    Q8_0,
    /// an f16 scale, 32 fifth bits and 32 low nibbles, values offset by 16
    Q5_0,
    /// an f16 scale and 32 nibbles, values offset by 8
    Q4_0,
    /// f16 scale and min, 32 nibbles
    Q4_1,
    /// f16 scale and min, 32 fifth bits and 32 low nibbles
    Q5_1,
    /// 256 values in eight 32-value sub-blocks of nibbles, each with a 6-bit scale and min
    Q4K,
    /// Q4K with a fifth bit a value
    Q5K,
    /// 256 six-bit values, an int8 scale per 16
    Q6K,
    /// 256 values as indices into a 16-entry nonlinear table, a 6-bit scale per 32
    IQ4XS,
    /// 256 values from a 512-entry grid of four, with signs, a 4-bit scale per 32
    IQ3S,
    /// 256 three-bit values (a high bit apart), a 6-bit scale per 16
    Q3K,
    /// an E8M0 scale byte (padded to two) and 32 E2M1 nibbles, the file's 17-byte block widened at upload so blocks start on u16s
    MXFP4,
    /// an f16 scale and 32 nibbles as indices into IQ4XS's 16-entry nonlinear table
    IQ4NL,
    /// 256 values as indices into IQ4NL's table or its +4 shift (a bit a 32), a 7-bit scale per 32 under an f32 row
    /// scale; uploaded in groups of [`IQ4_KS_GROUP_ROWS`] rows ([`iq4_ks_groups`])
    IQ4KS,
    /// 64 values in four 16-value sub-blocks of E2M1 nibbles, each with a UE4M3 scale (llama.cpp's NVFP4 block);
    /// ModelOpt's tensor-wide scale is the weight's, applied to the output
    NVFP4,
    /// 256 two-bit values, a 4-bit scale and a 4-bit min per 16
    Q2K,
    /// 256 int8 values under an f32 scale, then their sums of 16
    Q8K,
    /// 256 values from a 256-entry grid of eight, with signs, a 4-bit scale per 32
    IQ2XXS,
    /// 256 values from a 512-entry grid of eight, with signs, a 4-bit scale per 16
    IQ2XS,
    /// 256 values from a 1024-entry grid of eight, with signs, a 4-bit scale per 16
    IQ2S,
    /// 256 values from a 256-entry grid of four, with signs, a 4-bit scale per 32
    IQ3XXS,
    /// 256 values from a 2048-entry grid of eight in {-1, 0, 1} plus a +-1/8 delta, a 3-bit scale per 32
    IQ1S,
    /// IQ1S's grid with a delta per 8 and a 3-bit scale per 16, the f16 scale spread over the scale words
    IQ1M,
    /// 256 values as indices into a 4-entry nonlinear table or its shift (a bit a 16), a 4-bit scale per 16
    IQ2K,
    /// IQ2K with 3-bit indices into an 8-entry table, a signed odd scale per 16
    IQ3K,
    /// 256 values as indices into IQ4NL's table or its +4 shift (a bit a 16), a 6-bit scale per 16
    IQ4K,
    /// IQ2K's indices under an f16 row scale, a 5-bit scale and a table bit per 32
    IQ2KS,
    /// IQ3K's indices under an f16 row scale, a 5-bit scale and a table bit per 32
    IQ3KS,
    /// IQ4KS's values in 15 bits a 4, the scale bits in each u16's low bit, under an f32 row scale
    IQ4KSS,
    /// 5-bit codes for pairs of values from a 32-entry table, a 6-bit scale per 32, under an f16 row scale
    IQ2KL,
    /// a trellis group of 8 values from a 13-bit index, a table-indexed scale per 32, under an f32 row scale
    IQ1KT,
    /// a trellis group of 8 values from a 16-bit index, a table-indexed scale per 32, under an f32 row scale
    IQ2KT,
    /// IQ2KT's groups as magnitudes with a sign a value, an unsigned 4-bit scale per 32
    IQ3KT,
    /// trellis groups of 4 values from 15-bit indices with a 7-bit signed scale per 32, under an f32 row scale
    IQ4KT,
    /// 256 5-bit nonlinear values with a 6-bit signed scale and table bit per 16
    IQ5K,
    /// 256 6-bit nonlinear values with an int8 scale and table bit per 16
    IQ6K,
    /// IQ5K's 5-bit nonlinear values under an f32 row scale, a 7-bit odd scale and table bit per 32
    IQ5KS,
    /// 256 ternary values, five base-3 digits a byte (the last 16 four), then an f16 scale
    TQ1_0,
    /// 256 ternary values of two bits, then an f16 scale
    TQ2_0,
    /// an f16 scale and 128 sign bits
    Q1_0,
    /// an f16 scale and 64 two-bit values offset by 1
    Q2_0,
    /// 128 ternary values packed as TQ1_0's are, then an f16 scale
    PTQ1_0,
}

// Q2_0's too
// PTQ1_0's too
const NVFP4_BLOCK_VALUES: usize = 64;
const Q1_0_BLOCK_VALUES: usize = 128;
const PTQ1_0_BLOCK_VALUES: usize = 128;

/// The rows of one group of an uploaded IQ4_KS matrix; its row count is padded to a multiple.
pub const IQ4_KS_GROUP_ROWS: usize = 16;
// an IQ4_KS file row: its f32 scale, then 136-byte blocks of 8 scale bytes and 128 nibble bytes
const IQ4_KS_ROW_SCALE_BYTES: usize = 4;
const IQ4_KS_FILE_BLOCK_BYTES: usize = 136;
const IQ4_KS_SCALES: usize = 8;
// a 32-value block's nibble bytes
const IQ4_KS_SUB_BYTES: usize = 16;

/// `experts` IQ4_KS matrices of `rows x cols` as a GGUF file stores them, in the layout the kernels read: per group of
/// [`IQ4_KS_GROUP_ROWS`] rows (the last padded with zero rows), the rows' f32 scales, then per 32-value block the rows'
/// scale bytes and the rows' 16 nibble bytes each.
pub fn iq4_ks_groups(file: &[u8], experts: usize, rows: usize, cols: usize) -> Vec<u8> {
    let supers = cols / BlockType::IQ4KS.block_values();
    let file_row = IQ4_KS_ROW_SCALE_BYTES + supers * IQ4_KS_FILE_BLOCK_BYTES;
    let mut out = Vec::with_capacity(experts * BlockType::IQ4KS.matrix_bytes(rows, cols));
    for matrix in file.chunks_exact(rows * file_row).take(experts) {
        for group in 0..rows.div_ceil(IQ4_KS_GROUP_ROWS) {
            let row_at = |r: usize| {
                let row = group * IQ4_KS_GROUP_ROWS + r;
                (row < rows).then(|| &matrix[row * file_row..][..file_row])
            };
            for r in 0..IQ4_KS_GROUP_ROWS {
                match row_at(r) {
                    Some(row) => out.extend_from_slice(&row[..IQ4_KS_ROW_SCALE_BYTES]),
                    None => out.extend_from_slice(&[0; IQ4_KS_ROW_SCALE_BYTES]),
                }
            }
            for b in 0..supers * IQ4_KS_SCALES {
                let block = |row: &[u8]| -> (u8, [u8; IQ4_KS_SUB_BYTES]) {
                    let at = IQ4_KS_ROW_SCALE_BYTES + b / IQ4_KS_SCALES * IQ4_KS_FILE_BLOCK_BYTES;
                    let nibbles = at + IQ4_KS_SCALES + b % IQ4_KS_SCALES * IQ4_KS_SUB_BYTES;
                    let mut q = [0; IQ4_KS_SUB_BYTES];
                    q.copy_from_slice(&row[nibbles..][..IQ4_KS_SUB_BYTES]);
                    (row[at + b % IQ4_KS_SCALES], q)
                };
                let blocks: Vec<_> = (0..IQ4_KS_GROUP_ROWS)
                    .map(|r| row_at(r).map_or((0, [0; IQ4_KS_SUB_BYTES]), block))
                    .collect();
                out.extend(blocks.iter().map(|&(scale, _)| scale));
                for (_, q) in &blocks {
                    out.extend_from_slice(q);
                }
            }
        }
    }
    out
}

/// The bytes a product reads and writes for the profile's planner: `matrices` weights of the type (each read once) and
/// `x_rows` f32 rows in and out.
pub(crate) fn product_bytes(
    ty: BlockType,
    matrices: usize,
    rows: usize,
    cols: usize,
    x_rows: usize,
) -> usize {
    matrices * ty.matrix_bytes(rows, cols) + x_rows * (cols + rows) * 4
}

impl BlockType {
    /// The bytes a `rows x cols` matrix of the type takes as uploaded.
    pub fn matrix_bytes(self, rows: usize, cols: usize) -> usize {
        match self {
            Self::IQ4KS => {
                let supers = cols / self.block_values();
                rows.div_ceil(IQ4_KS_GROUP_ROWS)
                    * IQ4_KS_GROUP_ROWS
                    * (IQ4_KS_ROW_SCALE_BYTES + supers * IQ4_KS_FILE_BLOCK_BYTES)
            }
            _ => rows * (self.row_scale_bytes() + cols / self.block_values() * self.block_bytes()),
        }
    }

    /// The bytes of the scale ahead of each row's blocks, as the file stores it (and the kernels read it, but IQ4_KS's
    /// in its groups' headers).
    pub fn row_scale_bytes(self) -> usize {
        match self {
            Self::IQ2KS | Self::IQ3KS | Self::IQ2KL => 2,
            Self::IQ4KS
            | Self::IQ4KSS
            | Self::IQ1KT
            | Self::IQ2KT
            | Self::IQ3KT
            | Self::IQ4KT
            | Self::IQ5KS => 4,
            _ => 0,
        }
    }

    /// The bytes of one stored block (without its row's scale: see [`BlockType::row_scale_bytes`]).
    pub fn block_bytes(self) -> usize {
        match self {
            Self::Q8_0 => 34,
            Self::Q5_0 => 22,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_1 => 24,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::IQ4XS => 136,
            Self::IQ3S => 110,
            Self::IQ2XXS => 66,
            Self::IQ2XS => 74,
            Self::IQ2S => 82,
            Self::IQ3XXS => 98,
            Self::IQ1S => 50,
            Self::IQ1M => 56,
            Self::IQ2K => 76,
            Self::IQ3K => 110,
            Self::IQ4K => 144,
            Self::IQ2KS => 70,
            Self::IQ3KS => 102,
            Self::IQ4KSS => 128,
            Self::IQ2KL => 86,
            Self::IQ1KT => 56,
            Self::IQ2KT => 68,
            Self::IQ3KT => 100,
            Self::IQ4KT => 128,
            Self::IQ5K => 176,
            Self::IQ6K => 212,
            Self::IQ5KS => 168,
            Self::TQ1_0 => 54,
            Self::TQ2_0 => 66,
            Self::Q1_0 | Self::Q2_0 => 18,
            Self::PTQ1_0 => 28,
            Self::Q3K => 110,
            Self::Q2K => 84,
            Self::Q8K => 292,
            Self::MXFP4 => 18,
            Self::IQ4NL => 18,
            Self::IQ4KS => 136,
            Self::NVFP4 => 36,
        }
    }

    /// The values one stored block holds; a row's length is a multiple of it.
    pub fn block_values(self) -> usize {
        match self {
            Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::IQ4XS
            | Self::IQ3S
            | Self::IQ2XXS
            | Self::IQ2XS
            | Self::IQ2S
            | Self::IQ3XXS
            | Self::IQ1S
            | Self::IQ1M
            | Self::IQ2K
            | Self::IQ3K
            | Self::IQ4K
            | Self::IQ2KS
            | Self::IQ3KS
            | Self::IQ4KSS
            | Self::IQ2KL
            | Self::IQ1KT
            | Self::IQ2KT
            | Self::IQ3KT
            | Self::IQ4KT
            | Self::IQ5K
            | Self::IQ6K
            | Self::IQ5KS
            | Self::TQ1_0
            | Self::TQ2_0
            | Self::Q3K
            | Self::Q2K
            | Self::Q8K
            | Self::IQ4KS => 256,
            Self::Q1_0 => Q1_0_BLOCK_VALUES,
            Self::PTQ1_0 => PTQ1_0_BLOCK_VALUES,
            Self::NVFP4 | Self::Q2_0 => NVFP4_BLOCK_VALUES,
            _ => BLOCK_VALUES,
        }
    }
}

/// `y[y_offset + m * rows..][..rows] = W x[x_offset + m * cols..][..cols]` for each of `x_rows` activation rows, for a
/// `rows x cols` weight of `ty` blocks held in `weights`: up to [`MATVEC_MAX_ROWS`] rows a matvec reading the weight
/// once, more a tiled matmul. The rows are quantized to int8 blocks (as the CPU's quantized matmuls do) into
/// `scratch`, of [`MatVec::scratch_bytes`].
pub struct MatVec<'a> {
    pub ty: BlockType,
    pub weights: &'a Arc<dyn Bound>,
    pub rows: usize,
    pub cols: usize,
    pub x: &'a Arc<Buffer>,
    pub x_offset: usize,
    pub y: &'a Arc<Buffer>,
    pub y_offset: usize,
    pub x_rows: usize,
    pub scratch: &'a Arc<Buffer>,
    /// Decode rows (up to [`MATVEC_MAX_ROWS`]) also as their residuals' int8 blocks, read beside their own.
    pub residual: bool,
    /// `x` holds 16-bit floats of this format, `x_offset` counting them.
    pub x_half: Option<Half>,
    /// `y` takes 16-bit floats of this format, `y_offset` counting them.
    pub y_half: Option<Half>,
}

impl MatVec<'_> {
    /// The scratch bytes `x_rows` rows of `cols` take, with their residuals' blocks where `residual`.
    pub fn scratch_bytes(x_rows: usize, cols: usize, residual: bool) -> usize {
        let copies = if residual && x_rows <= MATVEC_MAX_ROWS {
            2
        } else {
            1
        };
        let int8 = copies * x_rows * cols / BLOCK_VALUES * (Q8_WORD_BYTES + Q8_SCALE_BYTES);
        // a prompt on the matrix cores takes its tokens as f16, padded to whole tiles
        let f16 = if x_rows > MATVEC_MAX_ROWS {
            x_rows.next_multiple_of(MMC_PAD_M) * cols * 2
        } else if x_rows >= MVC_MIN_ROWS {
            // the verify matvec on matrix cores reads MVC_X_ROWS rows whatever the count
            MVC_X_ROWS * cols * 2
        } else {
            0
        };
        // the verify matvec on int8 matrix cores reads 8 rows' fragment order whatever the count
        let fragments = if (MVQ_TC_MIN_ROWS..=MATVEC_MAX_ROWS).contains(&x_rows) {
            cols / BLOCK_VALUES * TC_BLOCK_BYTES
        } else {
            0
        };
        int8.max(f16).max(fragments).next_multiple_of(4)
    }
}

/// A decode GLU: `y[m] = act(G x[m]) * (U x[m])` for `x_rows` (at most [`MATVEC_MAX_ROWS`]) activation rows, `G`
/// and `U` both `rows x cols` weights of `ty` blocks, in one matvec; `act` is a GLU's [`MapOp`](crate::MapOp).
pub struct GluMatVec<'a> {
    pub ty: BlockType,
    pub gate: &'a Arc<dyn Bound>,
    pub up: &'a Arc<dyn Bound>,
    pub act: crate::MapOp,
    /// Each weight's tensor-wide scale, applied to its sums before the activation (NVFP4's second level; else 1).
    pub scales: [f32; 2],
    pub rows: usize,
    pub cols: usize,
    pub x: &'a Arc<Buffer>,
    pub x_offset: usize,
    pub y: &'a Arc<Buffer>,
    pub x_rows: usize,
    pub scratch: &'a Arc<Buffer>,
    /// As [`MatVec::residual`].
    pub residual: bool,
    /// `x` and `y` hold 16-bit floats of this format.
    pub half: Option<Half>,
}

/// A GLU's weights unscaled, as their tensor-wide scales.
pub const GLU_UNSCALED: [f32; 2] = [1.0, 1.0];

// the GLU scales as push-constant words (f32 bits)
fn scale_words(scales: [f32; 2]) -> [usize; 2] {
    scales.map(|scale| scale.to_bits() as usize)
}

/// The rows of a `vocab x cols` matrix of `ty` blocks in `weights` at the u32 `ids` (`count` of them), dequantized to
/// `count x cols` floats in `y`.
pub struct Embed<'a> {
    pub ty: BlockType,
    pub weights: &'a Arc<dyn Bound>,
    pub vocab: usize,
    pub cols: usize,
    pub ids: (&'a Arc<Buffer>, usize),
    pub count: usize,
    pub y: &'a Arc<Buffer>,
}

fn push_words(values: &[usize]) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        let v = u32::try_from(v)
            .map_err(|_| Error::Invalid(format!("matvec constant {v} past u32")))?;
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok(bytes)
}

impl Recorder<'_> {
    #[cfg(test)]
    pub(crate) fn quantize_rows(
        &self,
        x: crate::At<'_>,
        rows: usize,
        cols: usize,
        scratch: &Arc<Buffer>,
        residual: bool,
    ) -> Result<usize> {
        self.quantize_rows_as(x, rows, cols, scratch, residual, None)
    }

    // `rows` f32 (or 16-bit, where `half`) rows of `cols` from `x` as int8 blocks in `scratch` (decode rows' residuals'
    // blocks after theirs where `residual`), giving where their scales start (in vec2s)
    pub(crate) fn quantize_rows_as(
        &self,
        x: crate::At<'_>,
        rows: usize,
        cols: usize,
        scratch: &Arc<Buffer>,
        residual: bool,
        half: Option<Half>,
    ) -> Result<usize> {
        let x_blocks = rows * cols / BLOCK_VALUES;
        let x_size = value_bytes(half);
        if scratch.len() < MatVec::scratch_bytes(rows, cols, residual)
            || x.0.len() / x_size < x.1 + rows * cols
        {
            return Err(Error::Invalid(format!(
                "{rows} rows of {cols} quantized into {} bytes",
                scratch.len()
            )));
        }
        let residual = if residual && rows <= MATVEC_MAX_ROWS {
            x_blocks
        } else {
            0
        };
        let s_off = (x_blocks + residual) * Q8_WORD_BYTES / Q8_SCALE_BYTES;
        let groups = x_blocks.div_ceil(QUANTIZE_BLOCKS_A_GROUP);
        let groups_x = crate::ops::grid_x(groups);
        let kernels = &self.context.kernels;
        let pipeline = match half {
            None => &kernels.quantize_q8_1,
            Some(Half::Bf16) => &kernels.quantize_q8_1_bf16,
            Some(Half::F16) => &kernels.quantize_q8_1_f16,
        };
        pipeline.dispatch(
            self,
            &[x.0.buffer, scratch.buffer, scratch.buffer],
            &push_words(&[x_blocks, x.1, s_off, residual])?,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        self.retain(x.0.clone());
        self.retain(scratch.clone());
        Ok(s_off)
    }

    /// A decode activation's int8 blocks (from 16-bit rows where `half`): the cached ones when nothing has written `x`
    /// or them since they were made, else quantized into `scratch` and cached. The buffer to bind for them, and where
    /// their scales start.
    pub(crate) fn quantized_as(
        &self,
        x: crate::At<'_>,
        rows: usize,
        cols: usize,
        scratch: &Arc<Buffer>,
        residual: bool,
        half: Option<Half>,
    ) -> Result<(Arc<Buffer>, usize)> {
        let residual = residual && rows <= MATVEC_MAX_ROWS;
        if let Some(hit) = self.context.find_quantized(x.0, x.1, rows * cols, residual) {
            self.retain(hit.0.clone());
            return Ok(hit);
        }
        let s_off = self.quantize_rows_as(x, rows, cols, scratch, residual, half)?;
        self.context
            .remember_quantized(x.0, x.1, rows * cols, scratch, s_off, residual);
        Ok((scratch.clone(), s_off))
    }

    pub fn embed(&self, op: &Embed<'_>) -> Result<()> {
        let blocks = op.cols / BLOCK_VALUES;
        let fits = op.vocab > 0
            && op.cols.is_multiple_of(op.ty.block_values())
            && op.weights.offset().is_multiple_of(2)
            && op.weights.bytes() >= op.ty.matrix_bytes(op.vocab, op.cols)
            && op.y.len() / 4 >= op.count * op.cols;
        if !fits {
            return Err(Error::Invalid(format!(
                "an embedding of {} ids from a {} x {} {:?} matrix",
                op.count, op.vocab, op.cols, op.ty
            )));
        }
        if op.count == 0 {
            return Ok(());
        }
        let kernels = &self.context.kernels;
        let pipeline = match op.ty {
            BlockType::Q8_0 => &kernels.embed_q8_0,
            BlockType::Q5_0 => &kernels.embed_q5_0,
            BlockType::Q4_0 => &kernels.embed_q4_0,
            BlockType::Q4_1 => &kernels.embed_q4_1,
            BlockType::Q5_1 => &kernels.embed_q5_1,
            BlockType::Q4K => &kernels.embed_q4_k,
            BlockType::Q5K => &kernels.embed_q5_k,
            BlockType::Q6K => &kernels.embed_q6_k,
            BlockType::IQ4XS => &kernels.embed_iq4_xs,
            BlockType::IQ4NL => &kernels.embed_iq4_nl,
            BlockType::NVFP4 => &kernels.embed_nvfp4,
            BlockType::IQ4KS => &kernels.embed_iq4_ks,
            BlockType::IQ3S => &kernels.embed_iq3_s,
            BlockType::IQ2XXS => &kernels.embed_iq2_xxs,
            BlockType::IQ2XS => &kernels.embed_iq2_xs,
            BlockType::IQ2S => &kernels.embed_iq2_s,
            BlockType::IQ3XXS => &kernels.embed_iq3_xxs,
            BlockType::IQ1S => &kernels.embed_iq1_s,
            BlockType::IQ1M => &kernels.embed_iq1_m,
            BlockType::IQ2K => &kernels.embed_iq2_k,
            BlockType::IQ3K => &kernels.embed_iq3_k,
            BlockType::IQ4K => &kernels.embed_iq4_k,
            BlockType::IQ2KS => &kernels.embed_iq2_ks,
            BlockType::IQ3KS => &kernels.embed_iq3_ks,
            BlockType::IQ4KSS => &kernels.embed_iq4_kss,
            BlockType::IQ2KL => &kernels.embed_iq2_kl,
            BlockType::IQ1KT => &kernels.embed_iq1_kt,
            BlockType::IQ2KT => &kernels.embed_iq2_kt,
            BlockType::IQ3KT => &kernels.embed_iq3_kt,
            BlockType::IQ4KT => &kernels.embed_iq4_kt,
            BlockType::IQ5K => &kernels.embed_iq5_k,
            BlockType::IQ6K => &kernels.embed_iq6_k,
            BlockType::IQ5KS => &kernels.embed_iq5_ks,
            BlockType::TQ1_0 => &kernels.embed_tq1_0,
            BlockType::TQ2_0 => &kernels.embed_tq2_0,
            BlockType::Q1_0 => &kernels.embed_q1_0,
            BlockType::Q2_0 => &kernels.embed_q2_0,
            BlockType::PTQ1_0 => &kernels.embed_ptq1_0,
            BlockType::Q3K => &kernels.embed_q3_k,
            BlockType::Q2K => &kernels.embed_q2_k,
            BlockType::Q8K => &kernels.embed_q8_k,
            BlockType::MXFP4 => &kernels.embed_mxfp4,
        };
        let bytes = push_words(&[
            op.vocab,
            blocks,
            op.weights.offset() as usize / 2,
            op.ids.1,
            op.count,
        ])?;
        pipeline.dispatch(
            self,
            &[op.weights.vk_buffer(), op.ids.0.buffer, op.y.buffer],
            &bytes,
            [(op.count * blocks).div_ceil(EMBED_THREADS) as u32, 1, 1],
        );
        self.retain(op.weights.clone() as crate::Retained);
        self.retain(op.ids.0.clone());
        self.retain(op.y.clone());
        Ok(())
    }

    /// `count` f16s at `src` as f32s into `dst` from its start.
    pub fn widen_f16(&self, src: crate::At<'_>, count: usize, dst: &Arc<Buffer>) -> Result<()> {
        if src.0.len() / 2 < src.1 + count || dst.len() / 4 < count {
            return Err(Error::Invalid(format!("a widening of {count} halves")));
        }
        if count == 0 {
            return Ok(());
        }
        let groups = count.div_ceil(CONVERT_THREADS);
        let groups_x = crate::ops::grid_x(groups);
        self.context.kernels.widen_f16.dispatch(
            self,
            &[src.0.buffer, dst.buffer],
            &push_words(&[count, src.1, 0])?,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        self.retain(src.0.clone());
        self.retain(dst.clone());
        Ok(())
    }

    /// `count` bytes at `src` (its offset in bytes) as f32s into `dst` from its start; `src`'s buffer whole words.
    pub fn widen_u8(&self, src: crate::At<'_>, count: usize, dst: &Arc<Buffer>) -> Result<()> {
        if src.0.len() < src.1 + count || !src.0.len().is_multiple_of(4) || dst.len() / 4 < count {
            return Err(Error::Invalid(format!("a widening of {count} bytes")));
        }
        self.convert_words(&self.context.kernels.widen_u8, src, count, dst)
    }

    /// `count` f32s at `src` as u32s into `dst` from its start, as Rust's `as` casts them (truncated, saturating).
    pub fn to_u32(&self, src: crate::At<'_>, count: usize, dst: &Arc<Buffer>) -> Result<()> {
        if src.0.len() / 4 < src.1 + count || dst.len() / 4 < count {
            return Err(Error::Invalid(format!("a u32 cast of {count} floats")));
        }
        self.convert_words(&self.context.kernels.to_u32, src, count, dst)
    }

    // a one-a-thread conversion of `count` elements, push constants (count, source offset, 0)
    fn convert_words(
        &self,
        kernel: &Pipeline,
        src: crate::At<'_>,
        count: usize,
        dst: &Arc<Buffer>,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let groups = count.div_ceil(CONVERT_THREADS);
        let groups_x = crate::ops::grid_x(groups);
        kernel.dispatch(
            self,
            &[src.0.buffer, dst.buffer],
            &push_words(&[count, src.1, 0])?,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        self.retain(src.0.clone());
        self.retain(dst.clone());
        Ok(())
    }

    /// `count` u32s at `src` as f32s, or with `to_i64` as i64s, into `dst` from its start (positions and cache slots
    /// converted on the device).
    pub fn widen_u32(
        &self,
        src: crate::At<'_>,
        count: usize,
        dst: &Arc<Buffer>,
        to_i64: bool,
    ) -> Result<()> {
        let out_bytes = if to_i64 { 8 } else { 4 };
        if src.0.len() / 4 < src.1 + count || dst.len() / out_bytes < count {
            return Err(Error::Invalid(format!("a widening of {count} u32s")));
        }
        if count == 0 {
            return Ok(());
        }
        let groups = count.div_ceil(CONVERT_THREADS);
        let groups_x = crate::ops::grid_x(groups);
        let kernel = if to_i64 {
            &self.context.kernels.widen_u32_i64
        } else {
            &self.context.kernels.widen_u32
        };
        kernel.dispatch(
            self,
            &[src.0.buffer, dst.buffer],
            &push_words(&[count, src.1, 0])?,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        self.retain(src.0.clone());
        self.retain(dst.clone());
        Ok(())
    }

    /// `count` values at `src` into `dst` from its start: f32s as 16-bit floats, or with `widen` 16-bit floats as f32s.
    pub fn convert_half(
        &self,
        src: crate::At<'_>,
        count: usize,
        dst: &Arc<Buffer>,
        widen: bool,
        half: crate::Half,
    ) -> Result<()> {
        let (src_size, dst_size) = if widen { (2, 4) } else { (4, 2) };
        if src.0.len() / src_size < src.1 + count || dst.len() / dst_size < count {
            return Err(Error::Invalid(format!(
                "a {half:?} conversion of {count} values"
            )));
        }
        if count == 0 {
            return Ok(());
        }
        let mode = if widen { CONVERT_WIDEN } else { CONVERT_NARROW };
        self.convert_dispatch(src, count, dst, half, mode, 0)
    }

    /// `count` 16-bit floats at `src` of the other kind as `to` into `dst` from its start, rounded as through f32.
    pub fn convert_other_half(
        &self,
        src: crate::At<'_>,
        count: usize,
        dst: &Arc<Buffer>,
        to: crate::Half,
    ) -> Result<()> {
        if src.0.len() / 2 < src.1 + count || dst.len() / 2 < count {
            return Err(Error::Invalid(format!(
                "a conversion of {count} values to {to:?}"
            )));
        }
        if count == 0 {
            return Ok(());
        }
        self.convert_dispatch(src, count, dst, to, CONVERT_FROM_OTHER, 0)
    }

    /// `count` f32s at `src` as E4M3 bytes into `dst` from its start, rounded as the CPU rounds (to nearest even, past
    /// the largest finite value saturating); `count` a multiple of [`E4M3_WORD`].
    pub fn to_e4m3(&self, src: crate::At<'_>, count: usize, dst: &Arc<Buffer>) -> Result<()> {
        if !count.is_multiple_of(E4M3_WORD) || src.0.len() / 4 < src.1 + count || dst.len() < count
        {
            return Err(Error::Invalid(format!(
                "an E4M3 narrowing of {count} floats"
            )));
        }
        if count == 0 {
            return Ok(());
        }
        self.convert_dispatch(
            src,
            count / E4M3_WORD,
            dst,
            crate::Half::Bf16,
            CONVERT_TO_E4M3,
            0,
        )
    }

    /// `count` E4M3 bytes at `src` (its offset in bytes, a whole word) as f32s into `dst` from its start; `count` a
    /// multiple of [`E4M3_WORD`].
    pub fn from_e4m3(&self, src: crate::At<'_>, count: usize, dst: &Arc<Buffer>) -> Result<()> {
        if !count.is_multiple_of(E4M3_WORD)
            || !src.1.is_multiple_of(E4M3_WORD)
            || src.0.len() < src.1 + count
            || dst.len() / 4 < count
        {
            return Err(Error::Invalid(format!(
                "an E4M3 widening of {count} values"
            )));
        }
        if count == 0 {
            return Ok(());
        }
        let words = (src.0, src.1 / E4M3_WORD);
        self.convert_dispatch(
            words,
            count / E4M3_WORD,
            dst,
            crate::Half::Bf16,
            CONVERT_FROM_E4M3,
            0,
        )
    }

    /// `count` f32s at `src` cast to bytes as Rust's `as u8` casts (truncated, saturating) into `dst` from its start;
    /// `dst` holds at least `count.next_multiple_of(E4M3_WORD)` bytes.
    pub fn to_u8(&self, src: crate::At<'_>, count: usize, dst: &Arc<Buffer>) -> Result<()> {
        if src.0.len() / 4 < src.1 + count || dst.len() < count.next_multiple_of(E4M3_WORD) {
            return Err(Error::Invalid(format!("a byte cast of {count} floats")));
        }
        if count == 0 {
            return Ok(());
        }
        self.convert_dispatch(
            src,
            count.div_ceil(E4M3_WORD),
            dst,
            crate::Half::Bf16,
            CONVERT_TO_U8,
            count,
        )
    }

    /// `count` values at `src` converted according to `op` into `dst` from its start.
    pub fn convert_i64(
        &self,
        src: crate::At<'_>,
        count: usize,
        dst: &Arc<Buffer>,
        op: I64Convert,
    ) -> Result<()> {
        let (src_size, dst_size) = match op {
            I64Convert::ToU32 | I64Convert::ToF32 => (8, 4),
            I64Convert::FromF32 => (4, 8),
        };
        if src.0.len() / src_size < src.1 + count || dst.len() / dst_size < count {
            return Err(Error::Invalid(format!("an i64 {op:?} of {count} values")));
        }
        if count == 0 {
            return Ok(());
        }
        let groups = count.div_ceil(CONVERT_THREADS);
        let groups_x = crate::ops::grid_x(groups);
        self.context.kernels.convert_i64.dispatch(
            self,
            &[src.0.buffer, dst.buffer],
            &push_words(&[count, src.1, 0, op as usize, 0])?,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        self.retain(src.0.clone());
        self.retain(dst.clone());
        Ok(())
    }

    /// `2 * count` f32s at `src` cast to bytes (as [`Self::to_u8`]) and packed a nibble each, byte i value i high and
    /// value `count + i` low, into `dst` from its start; `count` a multiple of [`E4M3_WORD`].
    pub fn to_nibbles(&self, src: crate::At<'_>, count: usize, dst: &Arc<Buffer>) -> Result<()> {
        if !count.is_multiple_of(E4M3_WORD)
            || src.0.len() / 4 < src.1 + 2 * count
            || dst.len() < count
        {
            return Err(Error::Invalid(format!(
                "a nibble packing of {count} float pairs"
            )));
        }
        if count == 0 {
            return Ok(());
        }
        self.convert_dispatch(
            src,
            count / E4M3_WORD,
            dst,
            crate::Half::Bf16,
            CONVERT_TO_NIBBLES,
            count,
        )
    }

    fn convert_dispatch(
        &self,
        src: crate::At<'_>,
        count: usize,
        dst: &Arc<Buffer>,
        half: crate::Half,
        mode: usize,
        aux: usize,
    ) -> Result<()> {
        let groups = count.div_ceil(CONVERT_THREADS);
        let groups_x = crate::ops::grid_x(groups);
        let pipeline = match half {
            crate::Half::Bf16 => &self.context.kernels.convert_bf16,
            crate::Half::F16 => &self.context.kernels.convert_half_f16,
        };
        pipeline.dispatch(
            self,
            &[src.0.buffer, dst.buffer],
            &push_words(&[count, src.1, 0, mode, aux])?,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        self.retain(src.0.clone());
        self.retain(dst.clone());
        Ok(())
    }

    /// `count` f32s at `src` as f16s into `dst` from its start, on a device whose matrix cores have the conversion
    /// kernel; whether it did.
    pub fn narrow_f16(&self, src: crate::At<'_>, count: usize, dst: &Arc<Buffer>) -> Result<bool> {
        let Some(coop) = self.context.coop.as_ref() else {
            return Ok(false);
        };
        // the kernel writes whole pairs
        if src.0.len() / 4 < src.1 + count || dst.len() < count.next_multiple_of(2) * 2 {
            return Err(Error::Invalid(format!("a narrowing of {count} floats")));
        }
        let pairs = count.div_ceil(2);
        let groups = pairs.div_ceil(CONVERT_THREADS);
        let groups_x = crate::ops::grid_x(groups);
        coop.convert_f16.dispatch(
            self,
            &[src.0.buffer, dst.buffer],
            &push_words(&[count, src.1, 0])?,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        self.retain(src.0.clone());
        self.retain(dst.clone());
        Ok(true)
    }

    // the verify matvec on matrix cores, where the device and type have it and the step's rows suit it: the activations
    // as f16 into the scratch, then the plain or GLU (`up` and its MapOp) build; false where it does not apply
    fn mat_vec_mvc(
        &self,
        op: &MatVec<'_>,
        glu: Option<(&Arc<dyn Bound>, crate::MapOp, [f32; 2])>,
    ) -> Result<bool> {
        let Some(coop) = self.context.matmul_coop() else {
            return Ok(false);
        };
        let Some(pipeline) = coop.mul_mvc(op.ty, glu.is_some()) else {
            return Ok(false);
        };
        if !(MVC_MIN_ROWS..=MATVEC_MAX_ROWS).contains(&op.x_rows)
            || op.rows * op.cols < MVC_MIN_VALUES
            || !op.cols.is_multiple_of(MVC_STEP_VALUES)
            || op.scratch.len() < MVC_X_ROWS * op.cols * 2
        {
            return Ok(false);
        }
        let count = op.x_rows * op.cols;
        let pairs = count.div_ceil(2).div_ceil(CONVERT_THREADS);
        let pairs_x = crate::ops::grid_x(pairs);
        coop.convert_f16_from(op.x_half).dispatch(
            self,
            &[op.x.buffer, op.scratch.buffer],
            &push_words(&[count, op.x_offset, 0])?,
            [pairs_x as u32, pairs.div_ceil(pairs_x) as u32, 1],
        );
        let mut words = vec![
            op.rows,
            op.cols,
            op.weights.offset() as usize / 2,
            0,
            op.y_offset,
            op.x_rows | half_bit(op.y_half, Y_BF16_ROWS, Y_F16_ROWS),
        ];
        let mut bound = vec![op.weights.vk_buffer(), op.scratch.buffer, op.y.buffer];
        let rows_a_group = match glu {
            Some((up, act, scales)) => {
                words.extend([up.offset() as usize / 2, act as usize]);
                words.extend(scale_words(scales));
                bound.push(up.vk_buffer());
                self.retain(up.clone() as crate::Retained);
                MVC_GLU_ROWS
            }
            None => MVC_ROWS,
        };
        let groups = op.rows.div_ceil(rows_a_group);
        let groups_x = crate::ops::grid_x(groups);
        let projections = if glu.is_some() { 2 } else { 1 };
        self.profile_shape(
            || format!("m={} n={} k={}", op.rows, op.x_rows, op.cols),
            projections * op.rows * op.cols * op.x_rows,
        );
        self.profile_bytes(product_bytes(
            op.ty,
            projections,
            op.rows,
            op.cols,
            op.x_rows,
        ));
        pipeline.dispatch(
            self,
            &bound,
            &push_words(&words)?,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        self.add_work((projections * op.rows * op.cols * op.x_rows) as u64);
        self.retain(op.weights.clone() as crate::Retained);
        self.retain(op.x.clone());
        self.retain(op.y.clone());
        self.retain(op.scratch.clone());
        Ok(true)
    }

    // the register-fed int8 matrix-core build for a verify step's rows, where it takes them: each weight block decoded
    // once for all of them; it pins NVIDIA's fragment layouts (the 32-deep int8 products only NVIDIA lists)
    fn verify_mat_vec(&self, op: &MatVec<'_>) -> Option<&Pipeline> {
        self.context
            .coop
            .as_ref()
            .filter(|_| {
                !op.residual
                    && (MVQ_TC_MIN_ROWS..=MATVEC_MAX_ROWS).contains(&op.x_rows)
                    && mvq_tc_takes(op.ty, op.cols, op.weights.offset())
            })
            .and_then(|coop| coop.mul_mvq_tc(op.ty))
    }

    fn quantize_for_narrow(
        &self,
        x: &Arc<Buffer>,
        x_offset: usize,
        x_rows: usize,
        cols: usize,
        x_half: Option<Half>,
        scratch: &Arc<Buffer>,
    ) -> Result<Arc<Buffer>> {
        let values = x_rows * cols;
        if let Some(hit) = self
            .context
            .find_quantized_fragments(x, x_offset, values, cols)
        {
            self.retain(hit.clone());
            return Ok(hit);
        }
        let x_blocks = values / BLOCK_VALUES;
        let groups = x_blocks.div_ceil(QUANTIZE_BLOCKS_A_GROUP);
        let groups_x = crate::ops::grid_x(groups);
        let kernels = &self.context.kernels;
        let quantize = match x_half {
            None => &kernels.quantize_fragments,
            Some(Half::Bf16) => &kernels.quantize_fragments_bf16,
            Some(Half::F16) => &kernels.quantize_fragments_f16,
        };
        quantize.dispatch(
            self,
            &[x.buffer, scratch.buffer, scratch.buffer],
            &push_words(&[x_blocks, x_offset, 0, cols / BLOCK_VALUES])?,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        self.retain(x.clone());
        self.context
            .remember_quantized_fragments(x, x_offset, values, cols, scratch);
        Ok(scratch.clone())
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_narrow(
        &self,
        ty: BlockType,
        weights: &Arc<dyn Bound>,
        rows: usize,
        cols: usize,
        x_rows: usize,
        y: &Arc<Buffer>,
        y_offset: usize,
        y_half: Option<Half>,
        fragments: &Arc<Buffer>,
        pipeline: &Pipeline,
    ) -> Result<()> {
        let tiles = rows.div_ceil(MVQ_TC_ROWS);
        let device = self.context.device();
        let slots = (device.compute_units().unwrap_or(0)
            * pipeline.workgroups_a_unit(device).unwrap_or(0)) as usize;
        let splits = mvq_tc_splits(tiles, cols, slots, mvq_tc_ksplit(ty));
        let count = rows * x_rows;
        let parts = (splits > 1)
            .then(|| Buffer::new(y.device(), splits * count * 4).map(Arc::new))
            .transpose()?;
        let (target, y_base, out_half) = match &parts {
            Some(parts) => (parts, 0, None),
            None => (y, y_offset, y_half),
        };
        let m = x_rows | half_bit(out_half, MMQ_Y_BF16, MMQ_Y_F16);
        let bytes = push_words(&[rows, cols, weights.offset() as usize / 2, y_base, m, 0])?;
        self.profile_shape(
            || format!("m={} n={} k={}", rows, x_rows, cols),
            rows * cols * x_rows,
        );
        self.profile_bytes(product_bytes(ty, 1, rows, cols, x_rows));
        pipeline.dispatch(
            self,
            &[
                weights.vk_buffer(),
                fragments.buffer,
                target.buffer,
                fragments.buffer,
            ],
            &bytes,
            [tiles as u32, splits as u32, 1],
        );
        if let Some(parts) = &parts {
            self.profile_shape(|| format!("splits={splits} n={count}"), count * splits);
            let groups = count.div_ceil(SPLIT_K_SUM_THREADS);
            let groups_x = crate::ops::grid_x(groups);
            let kernels = &self.context.kernels;
            let sum = match y_half {
                None => &kernels.split_k_sum,
                Some(Half::Bf16) => &kernels.split_k_sum_bf16,
                Some(Half::F16) => &kernels.split_k_sum_f16,
            };
            sum.dispatch(
                self,
                &[parts.buffer, y.buffer],
                &push_words(&[count, splits, count, y_offset])?,
                [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
            );
            self.retain(parts.clone());
        }
        self.add_work((rows * cols * x_rows) as u64);
        self.retain(fragments.clone());
        self.retain(weights.clone() as crate::Retained);
        self.retain(y.clone());
        Ok(())
    }

    // a verify step's rows through mul_mvq_tc, from their own fragment-order blocks
    fn narrow_mat_vec(&self, op: &MatVec, pipeline: &Pipeline) -> Result<()> {
        let fragments =
            self.quantize_for_narrow(op.x, op.x_offset, op.x_rows, op.cols, op.x_half, op.scratch)?;
        self.dispatch_narrow(
            op.ty,
            op.weights,
            op.rows,
            op.cols,
            op.x_rows,
            op.y,
            op.y_offset,
            op.y_half,
            &fragments,
            pipeline,
        )
    }

    // a verify step's gate and up through mul_mvq_tc sharing one activation quantize, then the GLU map in f32
    fn narrow_glu_mat_vec(&self, op: &GluMatVec<'_>, pipeline: &Pipeline) -> Result<()> {
        let fragments =
            self.quantize_for_narrow(op.x, op.x_offset, op.x_rows, op.cols, op.half, op.scratch)?;
        let count = op.x_rows * op.rows;
        let gate_buf = match op.half {
            None => op.y.clone(),
            Some(_) => Arc::new(Buffer::new(op.y.device(), count * 4)?),
        };
        let up_buf = Arc::new(Buffer::new(op.y.device(), count * 4)?);
        self.dispatch_narrow(
            op.ty, op.gate, op.rows, op.cols, op.x_rows, &gate_buf, 0, None, &fragments, pipeline,
        )?;
        self.dispatch_narrow(
            op.ty, op.up, op.rows, op.cols, op.x_rows, &up_buf, 0, None, &fragments, pipeline,
        )?;
        let dims = [count];
        let strides = [1];
        let map = crate::Map {
            op: op.act,
            dims: &dims,
            a: crate::Operand {
                buffer: &gate_buf,
                offset: 0,
                strides: &strides,
            },
            b: Some(crate::Operand {
                buffer: &up_buf,
                offset: 0,
                strides: &strides,
            }),
            out: crate::Operand {
                buffer: &gate_buf,
                offset: 0,
                strides: &strides,
            },
            params: [0.0, 0.0],
        };
        self.map_f32(&map)?;
        if let Some(half) = op.half {
            let groups = count.div_ceil(CONVERT_THREADS);
            let groups_x = crate::ops::grid_x(groups);
            let kernels = &self.context.kernels;
            let convert = match half {
                Half::F16 => &kernels.convert_half_f16,
                Half::Bf16 => &kernels.convert_bf16,
            };
            convert.dispatch(
                self,
                &[gate_buf.buffer, op.y.buffer],
                &push_words(&[count, 0, 0, 0, 0])?,
                [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
            );
            self.retain(gate_buf);
            self.retain(op.y.clone());
        }
        Ok(())
    }

    pub fn mat_vec(&self, op: &MatVec<'_>) -> Result<()> {
        self.mat_vec_routed(op, true)
    }

    // `mat_vec`, the verify matvec on matrix cores left out where `matrix_cores` is false (benches compare on it)
    // an f32 build's output for a 16-bit y, narrowed into it by `narrow_staged`
    fn staged_y(&self, op: &MatVec<'_>) -> Result<Arc<Buffer>> {
        Ok(Arc::new(Buffer::new(
            op.y.device(),
            op.x_rows * op.rows * 4,
        )?))
    }

    fn narrow_staged(&self, op: &MatVec<'_>, staged: Arc<Buffer>) -> Result<()> {
        let count = op.x_rows * op.rows;
        let groups = count.div_ceil(CONVERT_THREADS);
        let groups_x = crate::ops::grid_x(groups);
        let kernels = &self.context.kernels;
        let pipeline = match op.y_half {
            Some(Half::F16) => &kernels.convert_half_f16,
            _ => &kernels.convert_bf16,
        };
        pipeline.dispatch(
            self,
            &[staged.buffer, op.y.buffer],
            &push_words(&[count, 0, op.y_offset, 0, 0])?,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        self.retain(staged);
        self.retain(op.y.clone());
        Ok(())
    }

    pub(crate) fn mat_vec_routed(&self, op: &MatVec<'_>, matrix_cores: bool) -> Result<()> {
        let fits = op.cols.is_multiple_of(op.ty.block_values())
            && op.weights.offset().is_multiple_of(2)
            && op.weights.bytes() >= op.ty.matrix_bytes(op.rows, op.cols)
            && op.x.len() / value_bytes(op.x_half) >= op.x_offset + op.x_rows * op.cols
            && op.y.len() / value_bytes(op.y_half) >= op.y_offset + op.x_rows * op.rows
            && op.x_rows > 0;
        if !fits {
            return Err(Error::Invalid(format!(
                "a {}x{} {:?} matvec over {} weight bytes at offset {}",
                op.rows,
                op.cols,
                op.ty,
                op.weights.bytes(),
                op.weights.offset()
            )));
        }
        let scratch = op.scratch;
        if scratch.len() < MatVec::scratch_bytes(op.x_rows, op.cols, op.residual) {
            return Err(Error::Invalid(format!(
                "a {}-row matvec's scratch of {} bytes",
                op.x_rows,
                scratch.len()
            )));
        }
        if matrix_cores && self.mat_vec_mvc(op, None)? {
            return Ok(());
        }
        let kernels = &self.context.kernels;
        let int8 = self
            .context
            .coop
            .as_ref()
            // the int8 build reads no residual blocks, so a model keeping its activations' rounding takes cm2's f16
            .filter(|_| {
                !op.residual
                    && op.x_rows >= MMQ_CM_TILE
                    && mmq_cm_takes(op.ty, op.cols, op.weights.offset())
            })
            .and_then(|coop| coop.mul_mmq_cm(op.ty));
        if op.x_rows > MATVEC_MAX_ROWS
            && int8.is_none()
            && let Some(coop) = self.context.matmul_coop()
        {
            // the tokens as f16 into the scratch, padded to whole tiles with zeros: a tile's last matrices read past
            // its live tokens (outputs dropped), and past a row's end into the next row (against zero weights)
            let count = op.x_rows * op.cols;
            let padded = (op.x_rows.next_multiple_of(MMC_PAD_M) * op.cols * 2) as u64;
            self.fill(scratch.buffer, padded.next_multiple_of(4), 0);
            let pairs = count.div_ceil(2).div_ceil(CONVERT_THREADS);
            let pairs_x = crate::ops::grid_x(pairs);
            coop.convert_f16_from(op.x_half).dispatch(
                self,
                &[op.x.buffer, scratch.buffer],
                &push_words(&[count, op.x_offset, 0])?,
                [pairs_x as u32, pairs.div_ceil(pairs_x) as u32, 1],
            );
            self.profile_shape(
                || format!("m={} n={} k={}", op.rows, op.x_rows, op.cols),
                op.rows * op.cols * op.x_rows,
            );
            self.profile_bytes(product_bytes(op.ty, 1, op.rows, op.cols, op.x_rows));
            if let Some(cm2) = coop.mul_mm_cm2[op.ty as usize].as_ref()
                && op.cols.is_multiple_of(CM2_K_STEP)
            {
                let tiles = [op.rows.div_ceil(CM2_TILE), op.x_rows.div_ceil(CM2_TILE)];
                let device = self.context.device();
                // unknown residency: no split (more waves than the grid had only cost)
                let slots = device.compute_units().unwrap_or(0)
                    * cm2.workgroups_a_unit(device).unwrap_or(0);
                let (splits, k_split) = cm2_splits(tiles[0] * tiles[1], op.cols, slots as usize);
                let count = op.rows * op.x_rows;
                // each split's sums in a slice of their own, added in order after (no float atomics: the same
                // output every run)
                let parts = (splits > 1)
                    .then(|| Buffer::new(op.y.device(), splits * count * 4).map(Arc::new))
                    .transpose()?;
                // a bf16 y takes the split sums narrowed, or an unsplit build's staged
                let staged = (op.y_half.is_some() && parts.is_none())
                    .then(|| self.staged_y(op))
                    .transpose()?;
                let (y, y_base) = match (&parts, &staged) {
                    (Some(parts), _) => (parts, 0),
                    (None, Some(staged)) => (staged, 0),
                    (None, None) => (op.y, op.y_offset),
                };
                cm2.dispatch(
                    self,
                    &[
                        op.weights.vk_buffer(),
                        scratch.buffer,
                        y.buffer,
                        scratch.buffer,
                    ],
                    &push_words(&[
                        op.rows,
                        op.cols,
                        op.weights.offset() as usize / 2,
                        0,
                        y_base,
                        0,
                        op.x_rows,
                        op.x_rows.next_multiple_of(MMC_PAD_M),
                        if splits > 1 { k_split } else { 0 },
                        count,
                    ])?,
                    [tiles[0] as u32, tiles[1] as u32, splits as u32],
                );
                if let Some(parts) = &parts {
                    self.profile_shape(|| format!("splits={splits} n={count}"), count * splits);
                    let groups = count.div_ceil(SPLIT_K_SUM_THREADS);
                    let groups_x = crate::ops::grid_x(groups);
                    let kernels = &self.context.kernels;
                    let sum = match op.y_half {
                        None => &kernels.split_k_sum,
                        Some(Half::Bf16) => &kernels.split_k_sum_bf16,
                        Some(Half::F16) => &kernels.split_k_sum_f16,
                    };
                    sum.dispatch(
                        self,
                        &[parts.buffer, op.y.buffer],
                        &push_words(&[count, splits, count, op.y_offset])?,
                        [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
                    );
                    self.retain(parts.clone());
                }
                if let Some(staged) = staged {
                    self.narrow_staged(op, staged)?;
                }
                self.add_work((op.rows * op.cols * op.x_rows) as u64);
                self.retain(op.weights.clone() as crate::Retained);
                self.retain(op.x.clone());
                self.retain(op.y.clone());
                self.retain(scratch.clone());
                return Ok(());
            }
            let large = op.x_rows >= MMCL_TILE
                && op.rows >= MMCL_MIN_ROWS
                && op.cols.is_multiple_of(MMCL_ALIGN);
            let (pipeline, tile_n, tile_m) = if large {
                (coop.mul_mmcl(op.ty), MMCL_TILE, MMCL_TILE)
            } else {
                (coop.mul_mmc(op.ty), MMC_TILE_N, MMC_TILE_M)
            };
            if op.y_offset >= MMC_Y_F16 {
                return Err(Error::Invalid(format!(
                    "a prompt matmul's y offset {}",
                    op.y_offset
                )));
            }
            let bytes = push_words(&[
                op.rows,
                op.cols,
                op.weights.offset() as usize / 2,
                0,
                op.y_offset | half_bit(op.y_half, MMC_Y_BF16, MMC_Y_F16),
                op.x_rows,
            ])?;
            pipeline.dispatch(
                self,
                &[op.weights.vk_buffer(), scratch.buffer, op.y.buffer],
                &bytes,
                [
                    op.rows.div_ceil(tile_n) as u32,
                    op.x_rows.div_ceil(tile_m) as u32,
                    1,
                ],
            );
            self.add_work((op.rows * op.cols * op.x_rows) as u64);
            self.retain(op.weights.clone() as crate::Retained);
            self.retain(op.x.clone());
            self.retain(op.y.clone());
            self.retain(scratch.clone());
            return Ok(());
        }
        if let Some(pipeline) = self.verify_mat_vec(op) {
            return self.narrow_mat_vec(op, pipeline);
        }
        let (blocks, s_off) = if op.x_rows <= MATVEC_MAX_ROWS {
            self.quantized_as(
                (op.x, op.x_offset),
                op.x_rows,
                op.cols,
                scratch,
                op.residual,
                op.x_half,
            )?
        } else {
            let s_off = self.quantize_rows_as(
                (op.x, op.x_offset),
                op.x_rows,
                op.cols,
                scratch,
                false,
                op.x_half,
            )?;
            (scratch.clone(), s_off)
        };
        let scratch = &blocks;
        if op.x_rows > MATVEC_MAX_ROWS {
            let (pipeline, tile_n, tile_m) = match int8 {
                Some(pipeline) => (pipeline, MMQ_CM_TILE, MMQ_CM_TILE),
                None => (kernels.mul_mm(op.ty), MATMUL_Q_TILE_N, MATMUL_Q_TILE_M),
            };
            // both store 16-bit y themselves: the int8 matrix-core build by its row count's bits, the scalar tiles by
            // y_base's
            if int8.is_none() && op.y_offset >= MMC_Y_F16 {
                return Err(Error::Invalid(format!(
                    "a prompt matmul's y offset {}",
                    op.y_offset
                )));
            }
            let (y_base, m) = match int8 {
                Some(_) => (
                    op.y_offset,
                    op.x_rows | half_bit(op.y_half, MMQ_Y_BF16, MMQ_Y_F16),
                ),
                None => (
                    op.y_offset | half_bit(op.y_half, MMC_Y_BF16, MMC_Y_F16),
                    op.x_rows,
                ),
            };
            let bytes = push_words(&[
                op.rows,
                op.cols,
                op.weights.offset() as usize / 2,
                y_base,
                m,
                s_off,
            ])?;
            self.profile_shape(
                || format!("m={} n={} k={}", op.rows, op.x_rows, op.cols),
                op.rows * op.cols * op.x_rows,
            );
            self.profile_bytes(product_bytes(op.ty, 1, op.rows, op.cols, op.x_rows));
            pipeline.dispatch(
                self,
                &[
                    op.weights.vk_buffer(),
                    scratch.buffer,
                    op.y.buffer,
                    scratch.buffer,
                ],
                &bytes,
                [
                    op.rows.div_ceil(tile_n) as u32,
                    op.x_rows.div_ceil(tile_m) as u32,
                    1,
                ],
            );
            self.add_work((op.rows * op.cols * op.x_rows) as u64);
            self.retain(scratch.clone());
            self.retain(op.weights.clone() as crate::Retained);
            self.retain(op.y.clone());
            return Ok(());
        }
        let (pipeline, rows_a_group) =
            kernels.mat_vec_build(op.ty, op.rows, op.cols, op.x_rows, op.weights.offset());
        let groups = op.rows.div_ceil(rows_a_group);
        let groups_x = crate::ops::grid_x(groups);
        let bytes = push_words(&[
            op.rows,
            op.cols,
            op.weights.offset() as usize / 2,
            op.y_offset,
            groups_x,
            op.x_rows
                | if op.residual { RESIDUAL_ROWS } else { 0 }
                | half_bit(op.y_half, Y_BF16_ROWS, Y_F16_ROWS),
            s_off,
        ])?;
        self.profile_shape(
            || format!("m={} n={} k={}", op.rows, op.x_rows, op.cols),
            op.rows * op.cols * op.x_rows,
        );
        self.profile_bytes(product_bytes(op.ty, 1, op.rows, op.cols, op.x_rows));
        pipeline.dispatch(
            self,
            &[
                op.weights.vk_buffer(),
                scratch.buffer,
                op.y.buffer,
                scratch.buffer,
            ],
            &bytes,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        self.retain(scratch.clone());
        self.retain(op.weights.clone() as crate::Retained);
        self.retain(op.x.clone());
        self.retain(op.y.clone());
        Ok(())
    }
    pub fn glu_mat_vec(&self, op: &GluMatVec<'_>) -> Result<()> {
        self.glu_mat_vec_fused(op, true, true)
    }

    // `glu_mat_vec`, its int8 output tail left to the reader's quantize where `fuse` is false, and the verify matvec on
    // matrix cores left out where `matrix_cores` is (variants compare on both)
    pub(crate) fn glu_mat_vec_fused(
        &self,
        op: &GluMatVec<'_>,
        fuse: bool,
        matrix_cores: bool,
    ) -> Result<()> {
        let weight_fits = |w: &Arc<dyn Bound>| {
            w.offset().is_multiple_of(2) && w.bytes() >= op.ty.matrix_bytes(op.rows, op.cols)
        };
        let size = value_bytes(op.half);
        let fits = op.cols.is_multiple_of(op.ty.block_values())
            && weight_fits(op.gate)
            && weight_fits(op.up)
            && op.act.is_glu()
            && op.x.len() / size >= op.x_offset + op.x_rows * op.cols
            && op.y.len() / size >= op.x_rows * op.rows
            && (1..=MATVEC_MAX_ROWS).contains(&op.x_rows)
            && op.scratch.len() >= MatVec::scratch_bytes(op.x_rows, op.cols, op.residual);
        if !fits {
            return Err(Error::Invalid(format!(
                "a {}x{} {:?} GLU matvec over {} rows",
                op.rows, op.cols, op.ty, op.x_rows
            )));
        }
        let plain = MatVec {
            ty: op.ty,
            weights: op.gate,
            rows: op.rows,
            cols: op.cols,
            x: op.x,
            x_offset: op.x_offset,
            y: op.y,
            y_offset: 0,
            x_rows: op.x_rows,
            scratch: op.scratch,
            residual: op.residual,
            x_half: op.half,
            y_half: op.half,
        };
        if matrix_cores && self.mat_vec_mvc(&plain, Some((op.up, op.act, op.scales)))? {
            return Ok(());
        }
        if matrix_cores
            && op.scales == GLU_UNSCALED
            && mvq_tc_takes(op.ty, op.cols, op.up.offset())
            && let Some(pipeline) = self.verify_mat_vec(&plain)
        {
            return self.narrow_glu_mat_vec(op, pipeline);
        }
        let (blocks, s_off) = self.quantized_as(
            (op.x, op.x_offset),
            op.x_rows,
            op.cols,
            op.scratch,
            op.residual,
            op.half,
        )?;
        // its int8 blocks are of the f32 sums it reads back
        let q8_out = fuse && op.half.is_none() && glu_writes_q8(op);
        let multi = op.x_rows >= GLU_MATVEC_UNROLL_ROWS;
        let groups = op.rows.div_ceil(if q8_out { 1 } else { MATVEC_ROWS });
        let groups_x = crate::ops::grid_x(groups);
        let mut bytes = push_words(&[
            op.rows,
            op.cols,
            op.gate.offset() as usize / 2,
            0,
            groups_x,
            op.x_rows
                | if op.residual { RESIDUAL_ROWS } else { 0 }
                | half_bit(op.half, Y_BF16_ROWS, Y_F16_ROWS),
            s_off,
            op.up.offset() as usize / 2,
            op.act as usize,
            scale_words(op.scales)[0],
            scale_words(op.scales)[1],
        ])?;
        self.profile_shape(
            || format!("glu m={} n={} k={}", op.rows, op.x_rows, op.cols),
            2 * op.rows * op.cols * op.x_rows,
        );
        self.profile_bytes(product_bytes(op.ty, 2, op.rows, op.cols, op.x_rows));
        // a Q8_0 GLU of whole 32-row blocks writes its output's int8 blocks too, cached for the matvec that reads it
        let values = op.x_rows * op.rows;
        if q8_out && let Ok(counters) = self.block_counters() {
            let out = Arc::new(Buffer::new(
                op.y.device(),
                MatVec::scratch_bytes(op.x_rows, op.rows, false),
            )?);
            let out_s_off = values / BLOCK_VALUES * Q8_WORD_BYTES / Q8_SCALE_BYTES;
            bytes.extend(push_words(&[out_s_off])?);
            self.context
                .kernels
                .glu_mat_vec_build(op.ty, multi, true)
                .dispatch(
                    self,
                    &[
                        op.gate.vk_buffer(),
                        blocks.buffer,
                        op.y.buffer,
                        blocks.buffer,
                        op.up.vk_buffer(),
                        out.buffer,
                        out.buffer,
                        counters,
                    ],
                    &bytes,
                    [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
                );
            self.context
                .remember_quantized(op.y, 0, values, &out, out_s_off, false);
            self.retain(out);
        } else {
            self.context
                .kernels
                .glu_mat_vec_build(op.ty, multi, false)
                .dispatch(
                    self,
                    &[
                        op.gate.vk_buffer(),
                        blocks.buffer,
                        op.y.buffer,
                        blocks.buffer,
                        op.up.vk_buffer(),
                    ],
                    &bytes,
                    [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
                );
        }
        self.retain(blocks);
        self.retain(op.gate.clone() as crate::Retained);
        self.retain(op.up.clone() as crate::Retained);
        self.retain(op.x.clone());
        self.retain(op.y.clone());
        Ok(())
    }
}

// whether a GLU matvec writes its output's int8 blocks too (Q8_0 over whole 32-row blocks), for the matvec reading it;
// residual rows' blocks would carry no residuals
fn glu_writes_q8(op: &GluMatVec<'_>) -> bool {
    !op.residual
        && op.ty == BlockType::Q8_0
        && op.rows.is_multiple_of(BLOCK_VALUES)
        && op.x_rows * op.rows <= FUSED_Q8_MAX
        && !Arc::ptr_eq(op.x, op.y)
}

impl Kernels {
    /// The GLU matvec build for `ty`: unrolled where `multi`, writing its output's int8 blocks too where `q8_out`.
    pub(crate) fn glu_mat_vec_build(&self, ty: BlockType, multi: bool, q8_out: bool) -> &Pipeline {
        match (q8_out, multi) {
            (true, true) => &self.glu_mat_vecs_multi_q8_0_q8,
            (true, false) => &self.glu_mat_vecs_q8_0_q8,
            (false, _) => self.glu_mat_vecs(ty, multi),
        }
    }

    /// The decode matvec build for `x_rows` rows of a `rows x cols` matrix of `ty` at `weight_offset` bytes, and its
    /// weight rows a workgroup: the one place that picks it, for the op and for the test that runs every build.
    pub(crate) fn mat_vec_build(
        &self,
        ty: BlockType,
        rows: usize,
        cols: usize,
        x_rows: usize,
        weight_offset: u64,
    ) -> (&Pipeline, usize) {
        let kernels = self;
        let short = ty == BlockType::Q6K && cols <= MATVEC_SHORT_COLS;
        let long = cols >= MATVEC_LONG_COLS;
        let multi = x_rows >= MATVEC_UNROLL_ROWS;
        let long_build = long && matches!(ty, BlockType::Q8_0 | BlockType::Q4_0);
        // two Q4_0 blocks a lane read as 32-bit words: an even count a row, the matrix 4-aligned
        let pairs = long
            && ty == BlockType::Q4_0
            && (cols / BLOCK_VALUES).is_multiple_of(2)
            && weight_offset.is_multiple_of(4);
        let wide = multi && !long_build && rows >= MATVEC_WIDE_MIN_ROWS;
        let grid = !multi
            && matches!(
                ty,
                BlockType::IQ1S | BlockType::IQ1M | BlockType::IQ2S | BlockType::IQ3S
            );
        let rows_a_group = if short {
            MATVEC_SHORT_ROWS
        } else if grid {
            MATVEC_GRID_ROWS
        } else if wide {
            MATVEC_WIDE_ROWS
        } else {
            MATVEC_ROWS
        };
        let pipeline = match (ty, multi) {
            (BlockType::Q6K, _) if short => &kernels.mat_vecs_short_q6_k,
            (BlockType::Q8_0, false) if long => &kernels.mat_vecs_long_q8_0,
            (BlockType::Q4_0, false) if pairs => &kernels.mat_vecs_pair_q4_0,
            (BlockType::Q4_0, false) if long => &kernels.mat_vecs_long_q4_0,
            (BlockType::Q8_0, true) if long => &kernels.mat_vecs_multi_long_q8_0,
            (BlockType::Q4_0, true) if long => &kernels.mat_vecs_multi_long_q4_0,
            (BlockType::Q8_0, false) => &kernels.mat_vecs_q8_0,
            (BlockType::Q8_0, true) if wide => &kernels.mat_vecs_multi_wide_q8_0,
            (BlockType::Q8_0, true) => &kernels.mat_vecs_multi_q8_0,
            (BlockType::Q5_0, false) => &kernels.mat_vecs_q5_0,
            (BlockType::Q5_0, true) if wide => &kernels.mat_vecs_multi_wide_q5_0,
            (BlockType::Q5_0, true) => &kernels.mat_vecs_multi_q5_0,
            (BlockType::Q4_0, false) => &kernels.mat_vecs_q4_0,
            (BlockType::Q4_0, true) if wide => &kernels.mat_vecs_multi_wide_q4_0,
            (BlockType::Q4_0, true) => &kernels.mat_vecs_multi_q4_0,
            (BlockType::Q4_1, false) => &kernels.mat_vecs_q4_1,
            (BlockType::Q4_1, true) if wide => &kernels.mat_vecs_multi_wide_q4_1,
            (BlockType::Q4_1, true) => &kernels.mat_vecs_multi_q4_1,
            (BlockType::Q5_1, false) => &kernels.mat_vecs_q5_1,
            (BlockType::Q5_1, true) if wide => &kernels.mat_vecs_multi_wide_q5_1,
            (BlockType::Q5_1, true) => &kernels.mat_vecs_multi_q5_1,
            (BlockType::Q4K, false) => &kernels.mat_vecs_q4_k,
            (BlockType::Q4K, true) if wide => &kernels.mat_vecs_multi_wide_q4_k,
            (BlockType::Q4K, true) => &kernels.mat_vecs_multi_q4_k,
            (BlockType::Q5K, false) => &kernels.mat_vecs_q5_k,
            (BlockType::Q5K, true) if wide => &kernels.mat_vecs_multi_wide_q5_k,
            (BlockType::Q5K, true) => &kernels.mat_vecs_multi_q5_k,
            (BlockType::Q6K, false) => &kernels.mat_vecs_q6_k,
            (BlockType::Q6K, true) if wide => &kernels.mat_vecs_multi_wide_q6_k,
            (BlockType::Q6K, true) => &kernels.mat_vecs_multi_q6_k,
            (BlockType::IQ4XS, false) => &kernels.mat_vecs_iq4_xs,
            (BlockType::IQ4XS, true) if wide => &kernels.mat_vecs_multi_wide_iq4_xs,
            (BlockType::IQ4XS, true) => &kernels.mat_vecs_multi_iq4_xs,
            (BlockType::IQ4NL, false) => &kernels.mat_vecs_iq4_nl,
            (BlockType::NVFP4, false) => &kernels.mat_vecs_nvfp4,
            (BlockType::IQ4KS, false) => &kernels.mat_vecs_iq4_ks,
            (BlockType::IQ4NL, true) if wide => &kernels.mat_vecs_multi_wide_iq4_nl,
            (BlockType::NVFP4, true) if wide => &kernels.mat_vecs_multi_wide_nvfp4,
            (BlockType::IQ4NL, true) => &kernels.mat_vecs_multi_iq4_nl,
            (BlockType::NVFP4, true) => &kernels.mat_vecs_multi_nvfp4,
            (BlockType::IQ4KS, true) if wide => &kernels.mat_vecs_multi_wide_iq4_ks,
            (BlockType::IQ4KS, true) => &kernels.mat_vecs_multi_iq4_ks,
            (BlockType::IQ3S, false) => &kernels.mat_vecs_iq3_s,
            (BlockType::IQ2XXS, false) => &kernels.mat_vecs_iq2_xxs,
            (BlockType::IQ2XS, false) => &kernels.mat_vecs_iq2_xs,
            (BlockType::IQ2S, false) => &kernels.mat_vecs_iq2_s,
            (BlockType::IQ3XXS, false) => &kernels.mat_vecs_iq3_xxs,
            (BlockType::IQ1S, false) => &kernels.mat_vecs_iq1_s,
            (BlockType::IQ1M, false) => &kernels.mat_vecs_iq1_m,
            (BlockType::IQ2K, false) => &kernels.mat_vecs_iq2_k,
            (BlockType::IQ3K, false) => &kernels.mat_vecs_iq3_k,
            (BlockType::IQ4K, false) => &kernels.mat_vecs_iq4_k,
            (BlockType::IQ2KS, false) => &kernels.mat_vecs_iq2_ks,
            (BlockType::IQ3KS, false) => &kernels.mat_vecs_iq3_ks,
            (BlockType::IQ4KSS, false) => &kernels.mat_vecs_iq4_kss,
            (BlockType::IQ2KL, false) => &kernels.mat_vecs_iq2_kl,
            (BlockType::IQ1KT, false) => &kernels.mat_vecs_iq1_kt,
            (BlockType::IQ2KT, false) => &kernels.mat_vecs_iq2_kt,
            (BlockType::IQ3KT, false) => &kernels.mat_vecs_iq3_kt,
            (BlockType::IQ4KT, false) => &kernels.mat_vecs_iq4_kt,
            (BlockType::IQ5K, false) => &kernels.mat_vecs_iq5_k,
            (BlockType::IQ6K, false) => &kernels.mat_vecs_iq6_k,
            (BlockType::IQ5KS, false) => &kernels.mat_vecs_iq5_ks,
            (BlockType::TQ1_0, false) => &kernels.mat_vecs_tq1_0,
            (BlockType::TQ2_0, false) => &kernels.mat_vecs_tq2_0,
            (BlockType::Q1_0, false) => &kernels.mat_vecs_q1_0,
            (BlockType::Q2_0, false) => &kernels.mat_vecs_q2_0,
            (BlockType::PTQ1_0, false) => &kernels.mat_vecs_ptq1_0,
            (BlockType::IQ3S, true) if wide => &kernels.mat_vecs_multi_wide_iq3_s,
            (BlockType::IQ2XXS, true) if wide => &kernels.mat_vecs_multi_wide_iq2_xxs,
            (BlockType::IQ2XS, true) if wide => &kernels.mat_vecs_multi_wide_iq2_xs,
            (BlockType::IQ2S, true) if wide => &kernels.mat_vecs_multi_wide_iq2_s,
            (BlockType::IQ3XXS, true) if wide => &kernels.mat_vecs_multi_wide_iq3_xxs,
            (BlockType::IQ1S, true) if wide => &kernels.mat_vecs_multi_wide_iq1_s,
            (BlockType::IQ1M, true) if wide => &kernels.mat_vecs_multi_wide_iq1_m,
            (BlockType::IQ2K, true) if wide => &kernels.mat_vecs_multi_wide_iq2_k,
            (BlockType::IQ3K, true) if wide => &kernels.mat_vecs_multi_wide_iq3_k,
            (BlockType::IQ4K, true) if wide => &kernels.mat_vecs_multi_wide_iq4_k,
            (BlockType::IQ2KS, true) if wide => &kernels.mat_vecs_multi_wide_iq2_ks,
            (BlockType::IQ3KS, true) if wide => &kernels.mat_vecs_multi_wide_iq3_ks,
            (BlockType::IQ4KSS, true) if wide => &kernels.mat_vecs_multi_wide_iq4_kss,
            (BlockType::IQ2KL, true) if wide => &kernels.mat_vecs_multi_wide_iq2_kl,
            (BlockType::IQ1KT, true) if wide => &kernels.mat_vecs_multi_wide_iq1_kt,
            (BlockType::IQ2KT, true) if wide => &kernels.mat_vecs_multi_wide_iq2_kt,
            (BlockType::IQ3KT, true) if wide => &kernels.mat_vecs_multi_wide_iq3_kt,
            (BlockType::IQ4KT, true) if wide => &kernels.mat_vecs_multi_wide_iq4_kt,
            (BlockType::IQ5K, true) if wide => &kernels.mat_vecs_multi_wide_iq5_k,
            (BlockType::IQ6K, true) if wide => &kernels.mat_vecs_multi_wide_iq6_k,
            (BlockType::IQ5KS, true) if wide => &kernels.mat_vecs_multi_wide_iq5_ks,
            (BlockType::TQ1_0, true) if wide => &kernels.mat_vecs_multi_wide_tq1_0,
            (BlockType::TQ2_0, true) if wide => &kernels.mat_vecs_multi_wide_tq2_0,
            (BlockType::Q1_0, true) if wide => &kernels.mat_vecs_multi_wide_q1_0,
            (BlockType::Q2_0, true) if wide => &kernels.mat_vecs_multi_wide_q2_0,
            (BlockType::PTQ1_0, true) if wide => &kernels.mat_vecs_multi_wide_ptq1_0,
            (BlockType::IQ3S, true) => &kernels.mat_vecs_multi_iq3_s,
            (BlockType::IQ2XXS, true) => &kernels.mat_vecs_multi_iq2_xxs,
            (BlockType::IQ2XS, true) => &kernels.mat_vecs_multi_iq2_xs,
            (BlockType::IQ2S, true) => &kernels.mat_vecs_multi_iq2_s,
            (BlockType::IQ3XXS, true) => &kernels.mat_vecs_multi_iq3_xxs,
            (BlockType::IQ1S, true) => &kernels.mat_vecs_multi_iq1_s,
            (BlockType::IQ1M, true) => &kernels.mat_vecs_multi_iq1_m,
            (BlockType::IQ2K, true) => &kernels.mat_vecs_multi_iq2_k,
            (BlockType::IQ3K, true) => &kernels.mat_vecs_multi_iq3_k,
            (BlockType::IQ4K, true) => &kernels.mat_vecs_multi_iq4_k,
            (BlockType::IQ2KS, true) => &kernels.mat_vecs_multi_iq2_ks,
            (BlockType::IQ3KS, true) => &kernels.mat_vecs_multi_iq3_ks,
            (BlockType::IQ4KSS, true) => &kernels.mat_vecs_multi_iq4_kss,
            (BlockType::IQ2KL, true) => &kernels.mat_vecs_multi_iq2_kl,
            (BlockType::IQ1KT, true) => &kernels.mat_vecs_multi_iq1_kt,
            (BlockType::IQ2KT, true) => &kernels.mat_vecs_multi_iq2_kt,
            (BlockType::IQ3KT, true) => &kernels.mat_vecs_multi_iq3_kt,
            (BlockType::IQ4KT, true) => &kernels.mat_vecs_multi_iq4_kt,
            (BlockType::IQ5K, true) => &kernels.mat_vecs_multi_iq5_k,
            (BlockType::IQ6K, true) => &kernels.mat_vecs_multi_iq6_k,
            (BlockType::IQ5KS, true) => &kernels.mat_vecs_multi_iq5_ks,
            (BlockType::TQ1_0, true) => &kernels.mat_vecs_multi_tq1_0,
            (BlockType::TQ2_0, true) => &kernels.mat_vecs_multi_tq2_0,
            (BlockType::Q1_0, true) => &kernels.mat_vecs_multi_q1_0,
            (BlockType::Q2_0, true) => &kernels.mat_vecs_multi_q2_0,
            (BlockType::PTQ1_0, true) => &kernels.mat_vecs_multi_ptq1_0,
            (BlockType::Q3K, false) => &kernels.mat_vecs_q3_k,
            (BlockType::Q2K, false) => &kernels.mat_vecs_q2_k,
            (BlockType::Q8K, false) => &kernels.mat_vecs_q8_k,
            (BlockType::Q3K, true) if wide => &kernels.mat_vecs_multi_wide_q3_k,
            (BlockType::Q2K, true) if wide => &kernels.mat_vecs_multi_wide_q2_k,
            (BlockType::Q8K, true) if wide => &kernels.mat_vecs_multi_wide_q8_k,
            (BlockType::Q3K, true) => &kernels.mat_vecs_multi_q3_k,
            (BlockType::Q2K, true) => &kernels.mat_vecs_multi_q2_k,
            (BlockType::Q8K, true) => &kernels.mat_vecs_multi_q8_k,
            (BlockType::MXFP4, false) => &kernels.mat_vecs_mxfp4,
            (BlockType::MXFP4, true) if wide => &kernels.mat_vecs_multi_wide_mxfp4,
            (BlockType::MXFP4, true) => &kernels.mat_vecs_multi_mxfp4,
        };
        (pipeline, rows_a_group)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Context, ImportedMemory, f32_bytes};
    use std::alloc::{Layout, alloc_zeroed, dealloc};

    const PAGE: usize = 4096;
    const TOLERANCE: f64 = 1e-4;

    // page-aligned host memory, so an import of it covers no one else's pages
    struct Pages {
        ptr: *mut u8,
        layout: Layout,
    }

    impl Pages {
        fn new(len: usize) -> Self {
            let layout = Layout::from_size_align(len.next_multiple_of(PAGE), PAGE).unwrap();
            // SAFETY: the layout is nonzero and page aligned
            let ptr = unsafe { alloc_zeroed(layout) };
            assert!(!ptr.is_null());
            Self { ptr, layout }
        }

        fn bytes(&mut self) -> &mut [u8] {
            // SAFETY: the allocation is `layout.size()` bytes and owned by `self`
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
        }
    }

    impl Drop for Pages {
        fn drop(&mut self) {
            // SAFETY: allocated in `new` with this layout
            unsafe { dealloc(self.ptr, self.layout) };
        }
    }

    // none only without a device: a device that opens while its context fails (a kernel's build) fails the test
    fn context() -> Option<Arc<Context>> {
        match Context::new() {
            Ok(context) => Some(context),
            Err(err) if crate::devices().is_ok_and(|devices| !devices.is_empty()) => {
                panic!("a Vulkan device opens but its context does not: {err}")
            }
            Err(err) => {
                eprintln!("skipping: {err}");
                None
            }
        }
    }

    // the devices listed are those that open, discrete ones first, and an ordinal past them names none
    #[test]
    fn devices_list_in_vulkan_n_order_and_open_by_ordinal() -> Result<()> {
        let Ok(devices) = crate::devices() else {
            return Ok(());
        };
        if devices.is_empty() {
            return Ok(());
        }
        let rank = |kind: &str| {
            ["discrete", "integrated", "virtual", "cpu"]
                .iter()
                .position(|k| *k == kind)
        };
        assert!(
            devices
                .windows(2)
                .all(|pair| rank(pair[0].kind) <= rank(pair[1].kind))
        );
        assert!(
            devices
                .iter()
                .enumerate()
                .all(|(i, d)| d.ordinal == i && !d.name.is_empty())
        );
        let context = Context::open(0, crate::MatrixCores::Default)?;
        assert_eq!(context.device_name(), devices[0].name);
        drop(context);
        assert!(Context::open(devices.len(), crate::MatrixCores::Default).is_err());
        Ok(())
    }

    fn len(ty: BlockType, rows: usize, cols: usize) -> usize {
        ty.matrix_bytes(rows, cols)
    }

    // every row scale of an uploaded IQ4_KS matrix (its groups' headers) set to `d`
    fn iq4_ks_row_scales(bytes: &mut [u8], rows: usize, cols: usize, d: f32) {
        let group = BlockType::IQ4KS.matrix_bytes(IQ4_KS_GROUP_ROWS, cols);
        for header in bytes[..BlockType::IQ4KS.matrix_bytes(rows, cols)].chunks_exact_mut(group) {
            for scale in header[..4 * IQ4_KS_GROUP_ROWS].as_chunks_mut::<4>().0 {
                *scale = d.to_le_bytes();
            }
        }
    }

    // random blocks of `ty` with small finite scales
    fn weights(ty: BlockType, bytes: &mut [u8], rows: usize, cols: usize) {
        let mut state = 0x2545_f491u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let size = ty.block_bytes();
        for block in bytes[..len(ty, rows, cols)].chunks_exact_mut(size) {
            let d = half::f16::from_f32(0.001 + (next() % 100) as f32 * 1e-5);
            block[..2].copy_from_slice(&d.to_le_bytes());
            block[2..].iter_mut().for_each(|q| *q = next() as u8);
        }
        // the scale leading each row of ik's row-scaled types (IQ4_KS's sit in its groups' headers)
        if ty != BlockType::IQ4KS && ty.row_scale_bytes() > 0 {
            let row = len(ty, rows, cols) / rows;
            for row in bytes[..len(ty, rows, cols)].chunks_exact_mut(row) {
                let d = 0.001 + (next() % 100) as f32 * 1e-5;
                match ty.row_scale_bytes() {
                    2 => row[..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes()),
                    _ => row[..4].copy_from_slice(&d.to_le_bytes()),
                }
            }
        }
    }

    // where an IQ1_M block's scale u16s start
    // where an IQ2_K block's scale u16s start
    // where an IQ3_K block's scale u16s start
    // where an IQ4_K block's scale u16s start
    // where an IQ2_KS block's scale u16s start
    // where an IQ3_KS block's scale u16s start
    // where an IQ4_KSS block's scale u16s start
    // where an IQ2_KL block's scale u16s start
    // where an IQ1_KT block's scale u16s start
    // where an IQ2_KT block's scale u16s start
    // where an IQ3_KT block's scale u16s start
    const IQ1_M_SCALES: usize = 48;

    // `weights`, with the scales the int8 matvecs read finite: Q4_K's dmin, Q6_K's trailing d, IQ4_KS's f32 row scale
    fn matvec_weights(ty: BlockType, bytes: &mut [u8], rows: usize, cols: usize) {
        weights(ty, bytes, rows, cols);
        if ty == BlockType::IQ4KS {
            iq4_ks_row_scales(bytes, rows, cols, 0.001);
            return;
        }
        for block in bytes[..len(ty, rows, cols)].chunks_exact_mut(ty.block_bytes()) {
            let d = 0.001 + f32::from(block[4] % 100) * 1e-5;
            match ty {
                BlockType::Q4K => {
                    block[2..4].copy_from_slice(&half::f16::from_f32(d).to_le_bytes())
                }
                BlockType::Q6K | BlockType::TQ1_0 | BlockType::TQ2_0 | BlockType::PTQ1_0 => {
                    let at = block.len() - 2;
                    block[at..].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
                }
                // d spread over the four scale u16s' top nibbles
                BlockType::IQ1M => {
                    let bits = half::f16::from_f32(d).to_bits();
                    for k in 0..4 {
                        let at = IQ1_M_SCALES + 2 * k + 1;
                        block[at] = (block[at] & 0x0f) | (((bits >> (4 * k)) as u8 & 0x0f) << 4);
                    }
                }
                _ => {}
            }
        }
    }

    // value `j` of a block, as ggml's dequantize_row reads it
    fn value(ty: BlockType, block: &[u8], j: usize) -> f64 {
        match ty {
            BlockType::Q8_0 => f64::from(block[2 + j] as i8),
            BlockType::Q4_0 => {
                let byte = block[2 + j % 16];
                f64::from(if j < 16 { byte & 0xf } else { byte >> 4 }) - 8.0
            }
            BlockType::Q5_0 => {
                let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
                let byte = block[6 + j % 16];
                let nibble = if j < 16 { byte & 0xf } else { byte >> 4 };
                f64::from(i32::from(nibble) | (((qh >> j) & 1) as i32) << 4) - 16.0
            }
            other => unreachable!(
                "{other:?} is checked against the CPU's dequantization in inference-tensor"
            ),
        }
    }

    fn reference(ty: BlockType, bytes: &[u8], rows: usize, cols: usize, x: &[f32]) -> Vec<f64> {
        let (blocks, size) = (cols / BLOCK_VALUES, ty.block_bytes());
        (0..rows)
            .map(|r| {
                (0..blocks)
                    .map(|b| {
                        let block = &bytes[(r * blocks + b) * size..][..size];
                        let d = f64::from(half::f16::from_le_bytes([block[0], block[1]]).to_f32());
                        let dot: f64 = (0..BLOCK_VALUES)
                            .map(|j| value(ty, block, j) * f64::from(x[b * BLOCK_VALUES + j]))
                            .sum();
                        d * dot
                    })
                    .sum()
            })
            .collect()
    }

    // matvecs (and past 8 rows the tiled matmul) take int8 activations: each output within the rounding bound of its
    // quantize_q8_1 against quantizing on the CPU (a value off by one and scales off in their last bits, as GPU division
    // and FMA round): a decode row with its residual blocks, a few prompt rows, and a grid past one row of workgroups
    #[test]
    fn quantized_blocks_match_the_cpu() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        // a residual block's scales come of a cancelling subtraction, FMA'd or not: looser
        const SCALE_REL: [f32; 2] = [1e-5, 1e-4];
        // the int8 values a block may round differently, each moving d * sum q by d
        const OFF_BY_ONES: f32 = 2.0;
        let device = context.device();
        let past_grid_x = (ops::MAX_GROUPS_X + 1) * QUANTIZE_BLOCKS_A_GROUP * BLOCK_VALUES;
        let quantize = |x: &[f32]| -> (Vec<u32>, (f32, f32), Vec<f32>) {
            let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            let rcp = if d > 0.0 { 1.0 / d } else { 0.0 };
            let q: Vec<i32> = x.iter().map(|v| (v * rcp).round() as i32).collect();
            let words = q
                .chunks(4)
                .map(|c| {
                    c.iter()
                        .enumerate()
                        .fold(0u32, |w, (k, &v)| w | ((v as u32 & 0xff) << (8 * k)))
                })
                .collect();
            let rest = x.iter().zip(&q).map(|(v, &q)| v - q as f32 * d).collect();
            (words, (d, d * q.iter().sum::<i32>() as f32), rest)
        };
        for (rows, cols, residual) in [
            (1usize, 3840usize, true),
            (3, 2048, false),
            (1, past_grid_x, false),
        ] {
            let x: Vec<f32> = (0..rows * cols)
                .map(|i| (i as f32 * 0.37).sin() * (1.0 + (i % 13) as f32))
                .collect();
            let xs = Arc::new(Buffer::with_f32(device, &x)?);
            let scratch = Arc::new(Buffer::new(
                device,
                MatVec::scratch_bytes(rows, cols, residual),
            )?);
            let s_off =
                context.submit(|r| r.quantize_rows((&xs, 0), rows, cols, &scratch, residual))?;
            let bytes = scratch.read()?;
            let word =
                |i: usize| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().expect("4 bytes"));
            let float =
                |i: usize| f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().expect("4 bytes"));
            let blocks = rows * cols / BLOCK_VALUES;
            let mut off = 0;
            for (b, chunk) in x.chunks(BLOCK_VALUES).enumerate() {
                let (words, ds, rest) = quantize(chunk);
                let mut want = vec![(words, ds)];
                if residual {
                    let (words, ds, _) = quantize(&rest);
                    want.push((words, ds));
                }
                for (k, (words, ds)) in want.into_iter().enumerate() {
                    let block = b + k * blocks;
                    let got: Vec<u32> = (0..8).map(|w| word(block * 8 + w)).collect();
                    let scale = 2 * (s_off + block);
                    let near = |a: f32, b: f32| (a - b).abs() <= SCALE_REL[k] * b.abs();
                    let int8s = |w: &[u32]| -> Vec<i32> {
                        w.iter()
                            .flat_map(|w| w.to_le_bytes().map(|b| b as i8 as i32))
                            .collect()
                    };
                    let values_near = int8s(&got)
                        .iter()
                        .zip(int8s(&words))
                        .all(|(a, b)| (a - b).abs() <= 1);
                    if !values_near
                        || !near(float(scale), ds.0)
                        || (float(scale + 1) - ds.1).abs()
                            > SCALE_REL[k] * ds.1.abs() + ds.0 * OFF_BY_ONES
                    {
                        off += 1;
                    }
                }
            }
            assert_eq!(
                off, 0,
                "{rows} rows of {cols}, residual {residual}: {off} blocks off the CPU's"
            );
        }
        Ok(())
    }

    // the SPIR-V scan's writable bindings: quantize writes its blocks and scales, a matvec its output alone
    #[test]
    fn pipelines_know_which_bindings_they_write() {
        let Some(context) = context() else {
            return;
        };
        assert_eq!(context.kernels.quantize_q8_1.writes(), 0b110);
        assert_eq!(context.kernels.mat_vecs_q8_0.writes(), 0b100);
    }

    // a decode row's RMS norm writes its int8 blocks for the next matvec: that matvec matches one over the same values
    // quantized apart (copied to a buffer of their own)
    #[test]
    fn a_norms_blocks_match_quantizing_its_output() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const ROWS: usize = 96;
        // a decode row in one pass, and rows of two passes with a partial second
        for (x_rows, cols) in [(1usize, 2688usize), (3, 4128)] {
            let ty = BlockType::Q8_0;
            let len = len(ty, ROWS, cols);
            let mut pages = Pages::new(len);
            weights(ty, pages.bytes(), ROWS, cols);
            let weights: Arc<dyn Bound> =
                Arc::new(Buffer::with_bytes(context.device(), &pages.bytes()[..len])?);
            let x: Vec<f32> = (0..x_rows * cols)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / (9.0 + (i / cols) as f32))
                .collect();
            let alpha: Vec<f32> = (0..cols).map(|i| 0.5 + (i % 11) as f32 / 10.0).collect();
            let (xs, alphas) = (
                Arc::new(Buffer::with_f32(context.device(), &x)?),
                Arc::new(Buffer::with_f32(context.device(), &alpha)?),
            );
            let normed = Arc::new(Buffer::new(context.device(), x_rows * cols * 4)?);
            let (cached_y, apart_y) = (
                Arc::new(Buffer::new(context.device(), x_rows * ROWS * 4)?),
                Arc::new(Buffer::new(context.device(), x_rows * ROWS * 4)?),
            );
            let scratch = Arc::new(Buffer::new(
                context.device(),
                MatVec::scratch_bytes(x_rows, cols, false),
            )?);
            let op = |x, y| MatVec {
                ty,
                weights: &weights,
                rows: ROWS,
                cols,
                x,
                x_offset: 0,
                y,
                y_offset: 0,
                x_rows,
                scratch: &scratch,
                residual: false,
                x_half: None,
                y_half: None,
            };
            context.submit(|r| {
                r.rows_f32(&crate::Rows {
                    op: crate::RowOp::RmsNorm,
                    rows: x_rows,
                    cols,
                    eps: 1e-5,
                    x: &xs,
                    x_offset: 0,
                    alpha: Some((&alphas, 0)),
                    beta: None,
                    out: &normed,
                    out_offset: 0,
                })?;
                r.mat_vec(&op(&normed, &cached_y))
            })?;
            let values = normed.read_f32()?;
            for (r, row) in x.chunks(cols).enumerate() {
                let rms = (row.iter().map(|v| v * v).sum::<f32>() / cols as f32 + 1e-5).sqrt();
                for (c, (&v, &a)) in row.iter().zip(&alpha).enumerate() {
                    let want = v / rms * a;
                    let got = values[r * cols + c];
                    assert!(
                        (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                        "{r},{c}: {got} vs {want}"
                    );
                }
            }
            let apart = Arc::new(Buffer::with_f32(context.device(), &values)?);
            context.submit(|r| r.mat_vec(&op(&apart, &apart_y)))?;
            assert_eq!(
                cached_y.read_f32()?,
                apart_y.read_f32()?,
                "{x_rows} x {cols}"
            );
        }
        Ok(())
    }

    // the same over bf16 rows: the norm's blocks match quantizing the bf16 row it wrote
    #[test]
    fn a_bf16_norms_blocks_match_quantizing_its_output() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const ROWS: usize = 96;
        let bf16_bytes = |values: &[f32]| -> Vec<u8> {
            values
                .iter()
                .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
                .collect()
        };
        let read_bf16 = |buffer: &Buffer, count: usize| -> Result<Vec<f32>> {
            let mut bytes = vec![0u8; count * 2];
            buffer.read_into(&mut bytes)?;
            Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| half::bf16::from_le_bytes(*b).to_f32())
                .collect())
        };
        for (x_rows, cols) in [(1usize, 2688usize), (3, 4128)] {
            let ty = BlockType::Q8_0;
            let len = len(ty, ROWS, cols);
            let mut pages = Pages::new(len);
            weights(ty, pages.bytes(), ROWS, cols);
            let weights: Arc<dyn Bound> =
                Arc::new(Buffer::with_bytes(context.device(), &pages.bytes()[..len])?);
            let x: Vec<f32> = (0..x_rows * cols)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / (9.0 + (i / cols) as f32))
                .collect();
            let alpha: Vec<f32> = (0..cols).map(|i| 0.5 + (i % 11) as f32 / 10.0).collect();
            let (xs, alphas) = (
                Arc::new(Buffer::with_bytes(context.device(), &bf16_bytes(&x))?),
                Arc::new(Buffer::with_bytes(context.device(), &bf16_bytes(&alpha))?),
            );
            let normed = Arc::new(Buffer::new(context.device(), x_rows * cols * 2)?);
            let (cached_y, apart_y) = (
                Arc::new(Buffer::new(context.device(), x_rows * ROWS * 2)?),
                Arc::new(Buffer::new(context.device(), x_rows * ROWS * 2)?),
            );
            let scratch = Arc::new(Buffer::new(
                context.device(),
                MatVec::scratch_bytes(x_rows, cols, false),
            )?);
            let op = |x, y| MatVec {
                ty,
                weights: &weights,
                rows: ROWS,
                cols,
                x,
                x_offset: 0,
                y,
                y_offset: 0,
                x_rows,
                scratch: &scratch,
                residual: false,
                x_half: Some(Half::Bf16),
                y_half: Some(Half::Bf16),
            };
            context.submit(|r| {
                r.rows_half(
                    &crate::Rows {
                        op: crate::RowOp::RmsNorm,
                        rows: x_rows,
                        cols,
                        eps: 1e-5,
                        x: &xs,
                        x_offset: 0,
                        alpha: Some((&alphas, 0)),
                        beta: None,
                        out: &normed,
                        out_offset: 0,
                    },
                    crate::Half::Bf16,
                )?;
                r.mat_vec(&op(&normed, &cached_y))
            })?;
            let values = read_bf16(&normed, x_rows * cols)?;
            for (r, row) in x.chunks(cols).enumerate() {
                let row: Vec<f32> = row
                    .iter()
                    .map(|v| half::bf16::from_f32(*v).to_f32())
                    .collect();
                let rms = (row.iter().map(|v| v * v).sum::<f32>() / cols as f32 + 1e-5).sqrt();
                for (c, (&v, &a)) in row.iter().zip(&alpha).enumerate() {
                    let want = v / rms * half::bf16::from_f32(a).to_f32();
                    let got = values[r * cols + c];
                    assert!(
                        (got - want).abs() <= 8e-3 * want.abs().max(1.0),
                        "{r},{c}: {got} vs {want}"
                    );
                }
            }
            let apart = Arc::new(Buffer::with_bytes(context.device(), &bf16_bytes(&values))?);
            context.submit(|r| r.mat_vec(&op(&apart, &apart_y)))?;
            assert_eq!(
                read_bf16(&cached_y, x_rows * ROWS)?,
                read_bf16(&apart_y, x_rows * ROWS)?,
                "{x_rows} x {cols}"
            );
        }
        Ok(())
    }

    // a value rounded to a 16-bit format: its bits, and what it widens back to
    fn to_half(v: f32, half: Half) -> (u16, f32) {
        match half {
            Half::Bf16 => {
                let h = half::bf16::from_f32(v);
                (h.to_bits(), h.to_f32())
            }
            Half::F16 => {
                let h = half::f16::from_f32(v);
                (h.to_bits(), h.to_f32())
            }
        }
    }

    // `count` test activations in a 16-bit format: the f32 values they hold, and their bytes
    fn half_rows(count: usize, half: Half) -> (Vec<f32>, Vec<u8>) {
        (0..count)
            .map(|i| to_half(((i * 37 % 101) as f32 - 50.0) / 17.0, half))
            .map(|(bits, wide)| (wide, bits.to_le_bytes()))
            .fold((Vec::new(), Vec::new()), |(mut w, mut b), (wide, bytes)| {
                w.push(wide);
                b.extend(bytes);
                (w, b)
            })
    }

    // a 16-bit y against the f32 one's values rounded to its format, bit for bit, from `skip`
    fn assert_rounded(got: &[u8], want: &[f32], half: Half, skip: usize, what: &str) {
        for (i, (pair, w)) in got
            .as_chunks::<2>()
            .0
            .iter()
            .zip(want)
            .enumerate()
            .skip(skip)
        {
            assert_eq!(
                u16::from_le_bytes(*pair),
                to_half(*w, half).0,
                "{what}, value {i}: f32 {w}"
            );
        }
    }

    // a matvec over 16-bit activations stores the f32 one's sums over the same values, rounded to its format: decode
    // rows, verify rows (staged on a matrix-core device) and prompt rows (the tiled builds), at offsets into x and y
    #[test]
    fn half_matvecs_store_the_f32_sums_rounded() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const ROWS: usize = 256;
        const COLS: usize = 4096;
        const X_OFFSET: usize = 64;
        const Y_OFFSET: usize = 32;
        for ty in [BlockType::Q8_0, BlockType::Q4K] {
            let len = len(ty, ROWS, COLS);
            let mut pages = Pages::new(len);
            matvec_weights(ty, pages.bytes(), ROWS, COLS);
            let weights: Arc<dyn Bound> =
                Arc::new(Buffer::with_bytes(context.device(), &pages.bytes()[..len])?);
            for (x_rows, half) in [1usize, 4, 7, 40, 160]
                .into_iter()
                .flat_map(|m| [(m, Half::Bf16), (m, Half::F16)])
            {
                let (wide, narrow) = half_rows(X_OFFSET + x_rows * COLS, half);
                let (x32, x16) = (
                    Arc::new(Buffer::with_f32(context.device(), &wide)?),
                    Arc::new(Buffer::with_bytes(context.device(), &narrow)?),
                );
                let out = Y_OFFSET + x_rows * ROWS;
                let (y32, y16) = (
                    Arc::new(Buffer::new(context.device(), out * 4)?),
                    Arc::new(Buffer::new(context.device(), out * 2)?),
                );
                let scratch = Arc::new(Buffer::new(
                    context.device(),
                    MatVec::scratch_bytes(x_rows, COLS, false),
                )?);
                let op = |x, y, half| MatVec {
                    ty,
                    weights: &weights,
                    rows: ROWS,
                    cols: COLS,
                    x,
                    x_offset: X_OFFSET,
                    y,
                    y_offset: Y_OFFSET,
                    x_rows,
                    scratch: &scratch,
                    residual: false,
                    x_half: half,
                    y_half: half,
                };
                context.submit(|r| r.mat_vec(&op(&x32, &y32, None)))?;
                context.submit(|r| r.mat_vec(&op(&x16, &y16, Some(half))))?;
                let want = y32.read_f32()?;
                let mut got = vec![0u8; out * 2];
                y16.read_into(&mut got)?;
                assert_rounded(
                    &got,
                    &want,
                    half,
                    Y_OFFSET,
                    &format!("{ty:?} {half:?} {x_rows} rows"),
                );
            }
        }
        Ok(())
    }

    // a combine of f32 or 16-bit route outputs into a 16-bit layer stores the f32 combine's sums over the same values,
    // rounded to its format, from offsets into both inputs
    #[test]
    fn half_combines_store_the_f32_sums_rounded() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const ROWS: usize = 7;
        const K: usize = 3;
        const HIDDEN: usize = 333;
        const YS_OFFSET: usize = 10;
        const W_OFFSET: usize = 5;
        let weights: Vec<f32> = (0..W_OFFSET + ROWS * K)
            .map(|i| ((i * 13 % 29) as f32 - 14.0) / 9.0)
            .collect();
        let w = Arc::new(Buffer::with_f32(context.device(), &weights)?);
        let count = ROWS * HIDDEN;
        for half in [Half::Bf16, Half::F16] {
            let (wide, narrow) = half_rows(YS_OFFSET + count * K, half);
            let (ys32, ys16) = (
                Arc::new(Buffer::with_f32(context.device(), &wide)?),
                Arc::new(Buffer::with_bytes(context.device(), &narrow)?),
            );
            let (y32, y16) = (
                Arc::new(Buffer::new(context.device(), count * 4)?),
                Arc::new(Buffer::new(context.device(), count * 2)?),
            );
            let op = |ys, ys_half, y, y_half| crate::MoeCombine {
                rows: ROWS,
                k: K,
                hidden: HIDDEN,
                ys: (ys, YS_OFFSET),
                weights: (&w, W_OFFSET),
                y,
                ys_half,
                y_half,
            };
            context.submit(|r| r.moe_combine(&op(&ys32, None, &y32, None)))?;
            let want = y32.read_f32()?;
            for ys_half in [None, Some(half)] {
                let ys = if ys_half.is_some() { &ys16 } else { &ys32 };
                context.submit(|r| r.moe_combine(&op(ys, ys_half, &y16, Some(half))))?;
                let mut got = vec![0u8; count * 2];
                y16.read_into(&mut got)?;
                assert_rounded(&got, &want, half, 0, &format!("{ys_half:?} into {half:?}"));
            }
        }
        Ok(())
    }

    // the GLU matvec over 16-bit activations stores the f32 one's outputs over the same values, rounded to its format
    #[test]
    fn half_glu_mat_vecs_store_the_f32_outputs_rounded() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const ROWS: usize = 256;
        const COLS: usize = 2048;
        const X_OFFSET: usize = 64;
        for ty in [BlockType::Q8_0, BlockType::Q4K] {
            let len = len(ty, ROWS, COLS);
            let upload = |seed: u32| -> Result<Arc<dyn Bound>> {
                let mut pages = Pages::new(len);
                matvec_weights(ty, pages.bytes(), ROWS, COLS);
                pages.bytes()[..len]
                    .iter_mut()
                    .step_by(7)
                    .for_each(|b| *b ^= seed as u8);
                Ok(Arc::new(Buffer::with_bytes(
                    context.device(),
                    &pages.bytes()[..len],
                )?))
            };
            let (gate, up) = (upload(0)?, upload(0x5a)?);
            for (x_rows, half) in [1usize, 4, 7]
                .into_iter()
                .flat_map(|m| [(m, Half::Bf16), (m, Half::F16)])
            {
                let (wide, narrow) = half_rows(X_OFFSET + x_rows * COLS, half);
                let (x32, x16) = (
                    Arc::new(Buffer::with_f32(context.device(), &wide)?),
                    Arc::new(Buffer::with_bytes(context.device(), &narrow)?),
                );
                let out = x_rows * ROWS;
                let (y32, y16) = (
                    Arc::new(Buffer::new(context.device(), out * 4)?),
                    Arc::new(Buffer::new(context.device(), out * 2)?),
                );
                let scratch = Arc::new(Buffer::new(
                    context.device(),
                    MatVec::scratch_bytes(x_rows, COLS, false),
                )?);
                let op = |x, y, half| GluMatVec {
                    ty,
                    gate: &gate,
                    up: &up,
                    act: crate::map::MapOp::SiluMul,
                    scales: GLU_UNSCALED,
                    rows: ROWS,
                    cols: COLS,
                    x,
                    x_offset: X_OFFSET,
                    y,
                    x_rows,
                    scratch: &scratch,
                    residual: false,
                    half,
                };
                // unfused, as the 16-bit run: Q8_0's fused f32 build sums its rows in another order
                context.submit(|r| r.glu_mat_vec_fused(&op(&x32, &y32, None), false, true))?;
                context.submit(|r| r.glu_mat_vec(&op(&x16, &y16, Some(half))))?;
                let want = y32.read_f32()?;
                let mut got = vec![0u8; out * 2];
                y16.read_into(&mut got)?;
                assert_rounded(
                    &got,
                    &want,
                    half,
                    0,
                    &format!("{ty:?} {half:?} {x_rows} rows"),
                );
            }
        }
        Ok(())
    }

    // the same for Mamba-2's gated RMS norm (a row of 8 groups of 512, Lightning's), and for its bf16 build
    #[test]
    fn a_gated_norms_blocks_match_quantizing_its_output() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const ROWS: usize = 96;
        const GROUPS: usize = 8;
        const GROUP: usize = 512;
        const COLS: usize = GROUPS * GROUP;
        let ty = BlockType::Q8_0;
        let len = len(ty, ROWS, COLS);
        let mut pages = Pages::new(len);
        weights(ty, pages.bytes(), ROWS, COLS);
        let weights: Arc<dyn Bound> =
            Arc::new(Buffer::with_bytes(context.device(), &pages.bytes()[..len])?);
        let wave = |k: usize| -> Vec<f32> {
            (0..COLS)
                .map(|i| ((i * k % 101) as f32 - 50.0) / 13.0)
                .collect()
        };
        for bf16 in [false, true] {
            let size = if bf16 { 2 } else { 4 };
            let upload = |values: &[f32]| -> Result<Arc<Buffer>> {
                let bytes: Vec<u8> = if bf16 {
                    values
                        .iter()
                        .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
                        .collect()
                } else {
                    values.iter().flat_map(|v| v.to_le_bytes()).collect()
                };
                Ok(Arc::new(Buffer::with_bytes(context.device(), &bytes)?))
            };
            let (xs, gate, scale) = (upload(&wave(37))?, upload(&wave(53))?, upload(&wave(7))?);
            let normed = Arc::new(Buffer::new(context.device(), COLS * size)?);
            let (cached_y, apart_y) = (
                Arc::new(Buffer::new(context.device(), ROWS * size)?),
                Arc::new(Buffer::new(context.device(), ROWS * size)?),
            );
            let scratch = Arc::new(Buffer::new(
                context.device(),
                MatVec::scratch_bytes(1, COLS, false),
            )?);
            let op = |x, y| MatVec {
                ty,
                weights: &weights,
                rows: ROWS,
                cols: COLS,
                x,
                x_offset: 0,
                y,
                y_offset: 0,
                x_rows: 1,
                scratch: &scratch,
                residual: false,
                x_half: bf16.then_some(Half::Bf16),
                y_half: bf16.then_some(Half::Bf16),
            };
            context.submit(|r| {
                r.gated_rmsnorm(&crate::GatedRmsNorm {
                    rows: 1,
                    groups: GROUPS,
                    group_size: GROUP,
                    eps: 1e-5,
                    norm_first: false,
                    sigmoid: false,
                    x: (&xs, 0),
                    gate: (&gate, 0),
                    weight: (&scale, 0),
                    out: &normed,
                    bf16,
                })?;
                r.mat_vec(&op(&normed, &cached_y))
            })?;
            let read = |buffer: &Buffer, count: usize| -> Result<Vec<u8>> {
                let mut bytes = vec![0u8; count * size];
                buffer.read_into(&mut bytes)?;
                Ok(bytes)
            };
            let apart = Arc::new(Buffer::with_bytes(context.device(), &read(&normed, COLS)?)?);
            context.submit(|r| r.mat_vec(&op(&apart, &apart_y)))?;
            assert_eq!(read(&cached_y, ROWS)?, read(&apart_y, ROWS)?, "bf16 {bf16}");
        }
        Ok(())
    }

    // a Q8_0 GLU's int8 blocks, written by the last of each block's workgroups, serve the down projection as quantizing
    // its output would; over repeated dispatches, so the counters come back to zero each time
    #[test]
    fn a_glus_blocks_match_quantizing_its_output() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const ROWS: usize = 96;
        const COLS: usize = 1856;
        const DOWN_ROWS: usize = 64;
        let ty = BlockType::Q8_0;
        let bound = |rows: usize, cols: usize| -> Result<Arc<dyn Bound>> {
            let len = len(ty, rows, cols);
            let mut pages = Pages::new(len);
            weights(ty, pages.bytes(), rows, cols);
            Ok(Arc::new(Buffer::with_bytes(
                context.device(),
                &pages.bytes()[..len],
            )?))
        };
        let (gate, up, down) = (
            bound(ROWS, COLS)?,
            bound(ROWS, COLS)?,
            bound(DOWN_ROWS, ROWS)?,
        );
        for x_rows in [1, 3, 1] {
            let x: Vec<f32> = (0..x_rows * COLS)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / (17.0 + x_rows as f32))
                .collect();
            let xs = Arc::new(Buffer::with_f32(context.device(), &x)?);
            let mid = Arc::new(Buffer::new(context.device(), x_rows * ROWS * 4)?);
            let scratch = Arc::new(Buffer::new(
                context.device(),
                MatVec::scratch_bytes(x_rows, COLS, false),
            )?);
            let down_scratch = Arc::new(Buffer::new(
                context.device(),
                MatVec::scratch_bytes(x_rows, ROWS, false),
            )?);
            let (cached_y, apart_y) = (
                Arc::new(Buffer::new(context.device(), x_rows * DOWN_ROWS * 4)?),
                Arc::new(Buffer::new(context.device(), x_rows * DOWN_ROWS * 4)?),
            );
            context.submit(|r| {
                r.glu_mat_vec(&GluMatVec {
                    ty,
                    gate: &gate,
                    up: &up,
                    act: crate::map::MapOp::SiluMul,
                    scales: GLU_UNSCALED,
                    rows: ROWS,
                    cols: COLS,
                    x: &xs,
                    x_offset: 0,
                    y: &mid,
                    x_rows,
                    scratch: &scratch,
                    residual: false,
                    half: None,
                })?;
                r.mat_vec(&MatVec {
                    ty,
                    weights: &down,
                    rows: DOWN_ROWS,
                    cols: ROWS,
                    x: &mid,
                    x_offset: 0,
                    y: &cached_y,
                    y_offset: 0,
                    x_rows,
                    scratch: &down_scratch,
                    residual: false,
                    x_half: None,
                    y_half: None,
                })
            })?;
            // the GLU's own blocks, not ones the down projection quantized into its scratch
            let (blocks, _) = context
                .find_quantized(&mid, 0, x_rows * ROWS, false)
                .expect("the GLU's blocks are cached");
            assert!(!Arc::ptr_eq(&blocks, &down_scratch), "{x_rows} rows");
            let apart = Arc::new(Buffer::with_f32(context.device(), &mid.read_f32()?)?);
            context.submit(|r| {
                r.mat_vec(&MatVec {
                    ty,
                    weights: &down,
                    rows: DOWN_ROWS,
                    cols: ROWS,
                    x: &apart,
                    x_offset: 0,
                    y: &apart_y,
                    y_offset: 0,
                    x_rows,
                    scratch: &down_scratch,
                    residual: false,
                    x_half: None,
                    y_half: None,
                })
            })?;
            assert_eq!(cached_y.read_f32()?, apart_y.read_f32()?, "{x_rows} rows");
        }
        Ok(())
    }

    // the same for maps into a few rows (a decode step's routed experts' down-projection input): relu^2, and a GLU
    // over the strided halves of one buffer, its signed values through the int8 blocks
    #[test]
    fn a_maps_blocks_match_quantizing_its_output() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const ROWS: usize = 96;
        const X_ROWS: usize = 6;
        const COLS: usize = 1856;
        let ty = BlockType::Q8_0;
        let len = len(ty, ROWS, COLS);
        let mut pages = Pages::new(len);
        weights(ty, pages.bytes(), ROWS, COLS);
        let weights: Arc<dyn Bound> =
            Arc::new(Buffer::with_bytes(context.device(), &pages.bytes()[..len])?);
        let a: Vec<f32> = (0..X_ROWS * 2 * COLS)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 17.0)
            .collect();
        let xs = Arc::new(Buffer::with_f32(context.device(), &a)?);
        let scratch = Arc::new(Buffer::new(
            context.device(),
            MatVec::scratch_bytes(X_ROWS, COLS, false),
        )?);
        fn op<'a>(
            weights: &'a Arc<dyn Bound>,
            scratch: &'a Arc<Buffer>,
            x: &'a Arc<Buffer>,
            y: &'a Arc<Buffer>,
        ) -> MatVec<'a> {
            MatVec {
                ty: BlockType::Q8_0,
                weights,
                rows: ROWS,
                cols: COLS,
                x,
                x_offset: 0,
                y,
                y_offset: 0,
                x_rows: X_ROWS,
                scratch,
                residual: false,
                x_half: None,
                y_half: None,
            }
        }
        let silu = |v: f32| v / (1.0 + (-v).exp());
        let halves = [2 * COLS, 1];
        let dense = [COLS, 1];
        let cases: [(crate::map::MapOp, &[usize], Vec<f32>); 2] = [
            (
                crate::map::MapOp::Relu2,
                &dense,
                a[..X_ROWS * COLS]
                    .iter()
                    .map(|v| v.max(0.0) * v.max(0.0))
                    .collect(),
            ),
            (
                crate::map::MapOp::SiluMul,
                &halves,
                (0..X_ROWS * COLS)
                    .map(|i| {
                        let (r, c) = (i / COLS, i % COLS);
                        silu(a[r * 2 * COLS + c]) * a[r * 2 * COLS + COLS + c]
                    })
                    .collect(),
            ),
        ];
        for (map_op, strides, want) in cases {
            let out = Arc::new(Buffer::new(context.device(), X_ROWS * COLS * 4)?);
            let (cached_y, apart_y) = (
                Arc::new(Buffer::new(context.device(), X_ROWS * ROWS * 4)?),
                Arc::new(Buffer::new(context.device(), X_ROWS * ROWS * 4)?),
            );
            context.submit(|r| {
                r.map_f32(&crate::map::Map {
                    op: map_op,
                    dims: &[X_ROWS, COLS],
                    a: crate::map::Operand {
                        buffer: &xs,
                        offset: 0,
                        strides,
                    },
                    b: Some(crate::map::Operand {
                        buffer: &xs,
                        offset: COLS,
                        strides,
                    }),
                    out: crate::map::Operand {
                        buffer: &out,
                        offset: 0,
                        strides: &dense,
                    },
                    params: [0.0; 2],
                })?;
                r.mat_vec(&op(&weights, &scratch, &out, &cached_y))
            })?;
            let values = out.read_f32()?;
            for (got, want) in values.iter().zip(&want) {
                assert!(
                    (got - want).abs() <= 1e-5 * want.abs().max(1.0),
                    "{map_op:?}: {got} vs {want}"
                );
            }
            let apart = Arc::new(Buffer::with_f32(context.device(), &values)?);
            context.submit(|r| r.mat_vec(&op(&weights, &scratch, &apart, &apart_y)))?;
            assert_eq!(cached_y.read_f32()?, apart_y.read_f32()?, "{map_op:?}");
        }
        // a hyper-connection's mix over two streams, its blocks the same way
        let out = Arc::new(Buffer::new(context.device(), X_ROWS * COLS * 4)?);
        let (cached_y, apart_y) = (
            Arc::new(Buffer::new(context.device(), X_ROWS * ROWS * 4)?),
            Arc::new(Buffer::new(context.device(), X_ROWS * ROWS * 4)?),
        );
        context.submit(|r| {
            r.hyper(&crate::Hyper {
                op: crate::HyperOp::Mix {
                    streams: 2,
                    hidden: COLS,
                },
                rows: X_ROWS,
                a: (&xs, 0),
                b: (&xs, 0),
                c: (&xs, 0),
                out: &out,
                bf16: false,
            })?;
            r.mat_vec(&op(&weights, &scratch, &out, &cached_y))
        })?;
        let apart = Arc::new(Buffer::with_f32(context.device(), &out.read_f32()?)?);
        context.submit(|r| r.mat_vec(&op(&weights, &scratch, &apart, &apart_y)))?;
        assert_eq!(cached_y.read_f32()?, apart_y.read_f32()?, "Mix");
        // and in bf16, its blocks quantizing the values as stored
        let bf16_bytes: Vec<u8> = a
            .iter()
            .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
            .collect();
        let xs16 = Arc::new(Buffer::with_bytes(context.device(), &bf16_bytes)?);
        let out = Arc::new(Buffer::new(context.device(), X_ROWS * COLS * 2)?);
        let (cached_y, apart_y) = (
            Arc::new(Buffer::new(context.device(), X_ROWS * ROWS * 2)?),
            Arc::new(Buffer::new(context.device(), X_ROWS * ROWS * 2)?),
        );
        let op16 = |x, y| MatVec {
            x_half: Some(Half::Bf16),
            y_half: Some(Half::Bf16),
            ..op(&weights, &scratch, x, y)
        };
        context.submit(|r| {
            r.hyper(&crate::Hyper {
                op: crate::HyperOp::Mix {
                    streams: 2,
                    hidden: COLS,
                },
                rows: X_ROWS,
                a: (&xs16, 0),
                b: (&xs16, 0),
                c: (&xs16, 0),
                out: &out,
                bf16: true,
            })?;
            r.mat_vec(&op16(&out, &cached_y))
        })?;
        let read = |buffer: &Buffer, count: usize| -> Result<Vec<u8>> {
            let mut bytes = vec![0u8; count * 2];
            buffer.read_into(&mut bytes)?;
            Ok(bytes)
        };
        let apart = Arc::new(Buffer::with_bytes(
            context.device(),
            &read(&out, X_ROWS * COLS)?,
        )?);
        context.submit(|r| r.mat_vec(&op16(&apart, &apart_y)))?;
        assert_eq!(
            read(&cached_y, X_ROWS * ROWS)?,
            read(&apart_y, X_ROWS * ROWS)?,
            "bf16 Mix"
        );
        Ok(())
    }

    // a decode activation's cached blocks serve a second matvec of it, and a write to it drops them: a fill of the
    // activations between two matvecs in one submit shows in the second's output
    #[test]
    fn quantized_activations_are_dropped_when_written() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const ROWS: usize = 64;
        const COLS: usize = 256;
        const ONE: u32 = 0x3f80_0000;
        let ty = BlockType::Q8_0;
        let len = len(ty, ROWS, COLS);
        let mut pages = Pages::new(len);
        weights(ty, pages.bytes(), ROWS, COLS);
        let weights: Arc<dyn Bound> =
            Arc::new(Buffer::with_bytes(context.device(), &pages.bytes()[..len])?);
        let x: Vec<f32> = (0..COLS).map(|i| (i % 7) as f32 - 3.0).collect();
        let xs = Arc::new(Buffer::with_f32(context.device(), &x)?);
        let ys: Vec<_> = (0..3)
            .map(|_| Buffer::new(context.device(), ROWS * 4).map(Arc::new))
            .collect::<Result<_>>()?;
        let scratches: Vec<_> = (0..3)
            .map(|_| {
                Buffer::new(context.device(), MatVec::scratch_bytes(1, COLS, false)).map(Arc::new)
            })
            .collect::<Result<_>>()?;
        let op = |y, scratch| MatVec {
            ty,
            weights: &weights,
            rows: ROWS,
            cols: COLS,
            x: &xs,
            x_offset: 0,
            y,
            y_offset: 0,
            x_rows: 1,
            scratch,
            residual: false,
            x_half: None,
            y_half: None,
        };
        context.submit(|r| {
            r.mat_vec(&op(&ys[0], &scratches[0]))?;
            r.mat_vec(&op(&ys[1], &scratches[1]))?;
            r.fill(xs.buffer, (COLS * 4) as u64, ONE);
            r.mat_vec(&op(&ys[2], &scratches[2]))
        })?;
        let (first, again, after) = (ys[0].read_f32()?, ys[1].read_f32()?, ys[2].read_f32()?);
        assert_eq!(first, again);
        // against an all-ones row: each output the row's weight sum
        let ones = Arc::new(Buffer::with_f32(context.device(), &vec![1.0; COLS])?);
        let want = Arc::new(Buffer::new(context.device(), ROWS * 4)?);
        let fresh = Arc::new(Buffer::new(
            context.device(),
            MatVec::scratch_bytes(1, COLS, false),
        )?);
        context.submit(|r| {
            r.mat_vec(&MatVec {
                x: &ones,
                ..op(&want, &fresh)
            })
        })?;
        assert_eq!(after, want.read_f32()?);
        assert_ne!(after, first);
        Ok(())
    }

    // blocks (|w| times half a block's step, summed) of the f32 product, over weight rows and tokens past a
    // workgroup's and activation rows unaligned in their buffer
    #[test]
    fn matvecs_round_only_their_activations() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const ROWS: usize = 333;
        const COLS: usize = 2688;
        // past MATVEC_LONG_COLS, so its long builds: an even block count (Q4_0's pair build), and an odd one
        const LONG_COLS: usize = 4160;
        const ODD_LONG_COLS: usize = 4128;
        const X_AT: usize = 3;
        for (ty, x_rows, cols) in [
            (BlockType::Q8_0, 1, COLS),
            (BlockType::Q8_0, 3, COLS),
            (BlockType::Q8_0, 70, COLS),
            (BlockType::Q5_0, 1, COLS),
            (BlockType::Q5_0, 3, COLS),
            (BlockType::Q5_0, 70, COLS),
            (BlockType::Q8_0, 1, LONG_COLS),
            (BlockType::Q8_0, 3, LONG_COLS),
            (BlockType::Q4_0, 1, LONG_COLS),
            (BlockType::Q4_0, 3, LONG_COLS),
            (BlockType::Q4_0, 1, ODD_LONG_COLS),
        ] {
            let len = len(ty, ROWS, cols);
            let mut pages = Pages::new(len);
            weights(ty, pages.bytes(), ROWS, cols);
            let x: Vec<f32> = (0..x_rows * cols)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / (25.0 + (i / cols) as f32))
                .collect();
            let size = ty.block_bytes();
            let blocks = cols / BLOCK_VALUES;
            let weights: Arc<dyn Bound> =
                Arc::new(Buffer::with_bytes(context.device(), &pages.bytes()[..len])?);
            let mut xs = Buffer::new(context.device(), (X_AT + x_rows * cols) * 4)?;
            xs.write(X_AT * 4, f32_bytes(&x))?;
            let (xs, ys) = (
                Arc::new(xs),
                Arc::new(Buffer::new(context.device(), x_rows * ROWS * 4)?),
            );
            let scratch = Arc::new(Buffer::new(
                context.device(),
                MatVec::scratch_bytes(x_rows, cols, false),
            )?);
            context.submit(|r| {
                r.mat_vec(&MatVec {
                    ty,
                    weights: &weights,
                    rows: ROWS,
                    cols,
                    x: &xs,
                    x_offset: X_AT,
                    y: &ys,
                    y_offset: 0,
                    x_rows,
                    scratch: &scratch,
                    residual: false,
                    x_half: None,
                    y_half: None,
                })
            })?;
            let got = ys.read_f32()?;
            for m in 0..x_rows {
                let xm = &x[m * cols..][..cols];
                let want = reference(ty, pages.bytes(), ROWS, cols, xm);
                for (row, &want) in want.iter().enumerate() {
                    let bound: f64 = (0..blocks)
                        .map(|b| {
                            let block = &pages.bytes()[(row * blocks + b) * size..][..size];
                            let d =
                                f64::from(half::f16::from_le_bytes([block[0], block[1]]).to_f32());
                            let xb = &xm[b * BLOCK_VALUES..][..BLOCK_VALUES];
                            let step =
                                f64::from(xb.iter().fold(0f32, |a, v| a.max(v.abs()))) / 127.0;
                            let w: f64 = (0..BLOCK_VALUES)
                                .map(|j| (d * value(ty, block, j)).abs())
                                .sum();
                            w * step / 2.0
                        })
                        .sum();
                    let got = f64::from(got[m * ROWS + row]);
                    assert!(
                        (got - want).abs() <= bound * 1.01 + 1e-5,
                        "{ty:?} x row {m} row {row}: {got} vs {want} (bound {bound})"
                    );
                }
            }
        }
        Ok(())
    }

    // Large activations (one q8_1 block alone is ~1e-3 off): with their residuals' blocks the matvecs (plain, unrolled
    // and long-row builds, and the GLU) land near the float products
    #[test]
    fn residual_matvecs_match_their_float_products() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const ROWS: usize = 96;
        const COLS: usize = 2688;
        const LONG_COLS: usize = 4160;
        const RESIDUAL_TOLERANCE: f64 = 1e-4;
        // the residual must beat one block alone by at least this much
        const GAIN: f64 = 8.0;
        let mut off = Vec::new();
        for (ty, x_rows, cols, glu) in [
            (BlockType::Q8_0, 1, COLS, false),
            (BlockType::Q8_0, 5, COLS, false),
            (BlockType::Q4_0, 1, LONG_COLS, false),
            (BlockType::Q4_0, 3, COLS, false),
            (BlockType::Q5_0, 3, COLS, false),
            (BlockType::Q4_0, 3, COLS, true),
        ] {
            let len = len(ty, ROWS, cols);
            let mut pages = Pages::new(len);
            weights(ty, pages.bytes(), ROWS, cols);
            let weights: Arc<dyn Bound> =
                Arc::new(Buffer::with_bytes(context.device(), &pages.bytes()[..len])?);
            // centered for the GLU, whose gate products would all saturate the activation with the offset
            let offset = if glu { 0.0 } else { 600.0 };
            let x: Vec<f32> = (0..x_rows * cols)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) * 8.0 + offset)
                .collect();
            let want: Vec<f64> = (0..x_rows)
                .flat_map(|m| {
                    let rows = reference(ty, pages.bytes(), ROWS, cols, &x[m * cols..][..cols]);
                    // the same weight as gate and up: silu(g) * g
                    rows.into_iter()
                        .map(move |g| if glu { g / (1.0 + (-g).exp()) * g } else { g })
                })
                .collect();
            let scale = want.iter().fold(0f64, |a, v| a.max(v.abs()));
            let mut errors = [0f64; 2];
            for (error, residual) in errors.iter_mut().zip([false, true]) {
                let xs = Arc::new(Buffer::with_f32(context.device(), &x)?);
                let ys = Arc::new(Buffer::new(context.device(), x_rows * ROWS * 4)?);
                let scratch = Arc::new(Buffer::new(
                    context.device(),
                    MatVec::scratch_bytes(x_rows, cols, residual),
                )?);
                context.submit(|r| {
                    if glu {
                        r.glu_mat_vec(&GluMatVec {
                            ty,
                            gate: &weights,
                            up: &weights,
                            act: crate::map::MapOp::SiluMul,
                            scales: GLU_UNSCALED,
                            rows: ROWS,
                            cols,
                            x: &xs,
                            x_offset: 0,
                            y: &ys,
                            x_rows,
                            scratch: &scratch,
                            residual,
                            half: None,
                        })
                    } else {
                        r.mat_vec(&MatVec {
                            ty,
                            weights: &weights,
                            rows: ROWS,
                            cols,
                            x: &xs,
                            x_offset: 0,
                            y: &ys,
                            y_offset: 0,
                            x_rows,
                            scratch: &scratch,
                            residual,
                            x_half: None,
                            y_half: None,
                        })
                    }
                })?;
                let got = ys.read_f32()?;
                *error = got
                    .iter()
                    .zip(&want)
                    .fold(0f64, |a, (&g, &w)| a.max((f64::from(g) - w).abs()))
                    / scale;
            }
            let [alone, with] = errors;
            if with > RESIDUAL_TOLERANCE || with * GAIN > alone {
                off.push(format!(
                    "{ty:?} {x_rows} rows of {cols}{}: {with} (alone {alone})",
                    if glu { " GLU" } else { "" }
                ));
            }
        }
        assert!(
            off.is_empty(),
            "residual matvecs off their products: {off:?}"
        );
        Ok(())
    }

    // In the residual setting the producers that quantize as they write (the add + RMS norm, a GLU map) leave residual
    // blocks the matvec takes from the cache, matching what quantize_q8_1 makes of the same values
    #[test]
    fn fused_residual_blocks_match_quantized_ones() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const ROWS: usize = 96;
        const COLS: usize = 2688;
        const X_ROWS: usize = 2;
        const TOLERANCE: f64 = 1e-6;
        let ty = BlockType::Q8_0;
        let len = len(ty, ROWS, COLS);
        let mut pages = Pages::new(len);
        weights(ty, pages.bytes(), ROWS, COLS);
        let weights: Arc<dyn Bound> =
            Arc::new(Buffer::with_bytes(context.device(), &pages.bytes()[..len])?);
        let n = X_ROWS * COLS;
        let values = |seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| ((i * seed % 101) as f32 - 50.0) * 8.0 + 3.0)
                .collect()
        };
        let device = context.device();
        let (a, b) = (
            Arc::new(Buffer::with_f32(device, &values(37))?),
            Arc::new(Buffer::with_f32(device, &values(53))?),
        );
        let alpha = Arc::new(Buffer::with_f32(device, &vec![300.0; COLS])?);
        let mut off = Vec::new();
        for (name, x_rows, glu) in [("add + RMS norm", X_ROWS, false), ("GLU map", 1, true)] {
            let n = x_rows * COLS;
            let out = Arc::new(Buffer::new(device, n * 4)?);
            let sum = Arc::new(Buffer::new(device, n * 4)?);
            let matvec = |r: &Recorder<'_>, x: &Arc<Buffer>, y: &Arc<Buffer>| -> Result<()> {
                let scratch = Arc::new(Buffer::new(
                    device,
                    MatVec::scratch_bytes(x_rows, COLS, true),
                )?);
                r.mat_vec(&MatVec {
                    ty,
                    weights: &weights,
                    rows: ROWS,
                    cols: COLS,
                    x,
                    x_offset: 0,
                    y,
                    y_offset: 0,
                    x_rows,
                    scratch: &scratch,
                    residual: true,
                    x_half: None,
                    y_half: None,
                })
            };
            let fused = Arc::new(Buffer::new(device, x_rows * ROWS * 4)?);
            let cached = {
                let _residual = crate::residual::enter(true);
                context.submit(|r| {
                    if glu {
                        let strides = [1];
                        r.map_f32(&crate::Map {
                            op: crate::MapOp::SiluMul,
                            dims: &[n],
                            a: crate::Operand {
                                buffer: &a,
                                offset: 0,
                                strides: &strides,
                            },
                            b: Some(crate::Operand {
                                buffer: &b,
                                offset: 0,
                                strides: &strides,
                            }),
                            out: crate::Operand {
                                buffer: &out,
                                offset: 0,
                                strides: &strides,
                            },
                            params: [0.0; 2],
                        })?;
                    } else {
                        r.add_rms_norm(&crate::AddRmsNorm {
                            rows: x_rows,
                            cols: COLS,
                            eps: 1e-6,
                            x: (&a, 0),
                            residual: (&b, 0),
                            alpha: (&alpha, 0),
                            pre: None,
                            scale: None,
                            sum: &sum,
                            out: &out,
                            bf16: false,
                        })?;
                    }
                    let cached = context.find_quantized(&out, 0, n, true).is_some();
                    matvec(r, &out, &fused)?;
                    Ok(cached)
                })?
            };
            let copy = Arc::new(Buffer::with_f32(device, &out.read_f32()?)?);
            let fresh = Arc::new(Buffer::new(device, x_rows * ROWS * 4)?);
            context.submit(|r| matvec(r, &copy, &fresh))?;
            let (got, want) = (fused.read_f32()?, fresh.read_f32()?);
            let scale = want.iter().fold(0f64, |m, &v| m.max(f64::from(v).abs()));
            let error = got
                .iter()
                .zip(&want)
                .fold(0f64, |m, (&g, &w)| m.max(f64::from(g - w).abs()))
                / scale;
            if !cached || error > TOLERANCE {
                off.push(format!("{name}: cached {cached}, off by {error}"));
            }
        }
        assert!(off.is_empty(), "fused residual blocks: {off:?}");
        Ok(())
    }

    // the matrix-core prompt matmuls (64 x 64 and 128 x 128 tiles, both with partial tiles of rows and tokens) against
    // an f64 product on sampled rows, within the f16 rounding of the weights and the activations
    #[test]
    fn matrix_core_prompt_matmuls_match_their_reference() -> Result<()> {
        // an iGPU's matrix cores too, which the default context leaves off
        let Ok(context) = Context::with_matrix_cores(crate::MatrixCores::Any) else {
            return Ok(());
        };
        if context.coop.is_none() {
            return Ok(());
        }
        const ROW_STEP: usize = 41;
        // two halves of f16 rounding (the weight's and the activation's) on each product
        const F16_STEP: f64 = 1.0 / 1024.0;
        // Q5_K's 72 blocks end on a short round of its min product's 16; a residual op (a model asking for its
        // activations' rounding back) must not reach the int8 build, which takes no residual
        for (ty, rows, cols, x_rows, residual) in [
            (BlockType::Q8_0, 333usize, 2688usize, 70usize, false),
            (BlockType::Q8_0, 4100, 2688, 200, false),
            (BlockType::Q8_0, 4100, 2688, 200, true),
            (BlockType::Q5_0, 4096, 2688, 130, false),
            (BlockType::Q5K, 4096, 2304, 130, false),
            (BlockType::Q5K, 4096, 2304, 130, true),
        ] {
            let len = len(ty, rows, cols);
            let mut host = vec![0u8; len];
            finite_weights(ty, &mut host, rows, cols);
            let x = biased_rows(x_rows, cols);
            let buffer = Arc::new(Buffer::with_bytes(context.device(), &host)?);
            let dense = dequantized(&context, ty, &buffer, rows, cols)?;
            let weights: Arc<dyn Bound> = buffer;
            let xs = Arc::new(Buffer::with_f32(context.device(), &x)?);
            let ys = Arc::new(Buffer::new(context.device(), x_rows * rows * 4)?);
            let scratch = Arc::new(Buffer::new(
                context.device(),
                MatVec::scratch_bytes(x_rows, cols, residual),
            )?);
            // where the device has an int8 build for the type, prompt rows past its tile must reach it
            let int8 = context
                .coop
                .as_ref()
                .and_then(|coop| coop.mul_mmq_cm(ty))
                .filter(|_| x_rows >= MMQ_CM_TILE)
                .map(Pipeline::name);
            let count = crate::kit::count_dispatches();
            context.submit(|r| {
                r.mat_vec(&MatVec {
                    ty,
                    weights: &weights,
                    rows,
                    cols,
                    x: &xs,
                    x_offset: 0,
                    y: &ys,
                    y_offset: 0,
                    x_rows,
                    scratch: &scratch,
                    residual,
                    x_half: None,
                    y_half: None,
                })
            })?;
            match int8 {
                Some(name) if residual => {
                    assert_eq!(count.of(name), 0, "{ty:?}: a residual op ran {name}")
                }
                Some(name) => count.assert_ran(name),
                None => {}
            }
            let got = ys.read_f32()?;
            let sampled = (0..rows).step_by(ROW_STEP).chain([rows - 1]);
            for row in sampled {
                for m in [0, x_rows / 2, x_rows - 1] {
                    let xm = &x[m * cols..][..cols];
                    let wr = &dense[row * cols..][..cols];
                    let (mut want, mut mass) = (0f64, 0f64);
                    for (w, x) in wr.iter().zip(xm) {
                        let p = f64::from(*w) * f64::from(*x);
                        want += p;
                        mass += p.abs();
                    }
                    let got = f64::from(got[m * rows + row]);
                    assert!(
                        (got - want).abs() <= mass * F16_STEP + 1e-4,
                        "{ty:?} {rows} x {x_rows}: token {m} row {row}: {got} vs {want}"
                    );
                }
            }
        }
        Ok(())
    }

    // more dispatches than one batch takes, with the caller's handles to the inputs dropped before the GPU finishes
    #[test]
    fn recorded_work_keeps_its_buffers_alive_across_batches() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const ROWS: usize = 64;
        const COLS: usize = 256;
        const DISPATCHES: usize = 3 * crate::kit::DISPATCHES_PER_SUBMIT / 2;
        let ty = BlockType::Q8_0;
        let len = len(ty, ROWS, COLS);
        let mut pages = Pages::new(len);
        weights(ty, pages.bytes(), ROWS, COLS);
        // -1, 0 and 1, which the int8 activations hold exactly
        let x: Vec<f32> = (0..COLS).map(|i| (i % 3) as f32 - 1.0).collect();
        let want = reference(ty, pages.bytes(), ROWS, COLS, &x);
        let ys = Arc::new(Buffer::new(context.device(), DISPATCHES * ROWS * 4)?);
        let scratch = Arc::new(Buffer::new(
            context.device(),
            MatVec::scratch_bytes(1, COLS, false),
        )?);
        {
            // SAFETY: `pages` outlives every submit, which `synchronize` below waits for
            let weights: Arc<dyn Bound> =
                Arc::new(unsafe { ImportedMemory::new(context.device(), &pages.bytes()[..len])? });
            let xs = Arc::new(Buffer::with_f32(context.device(), &x)?);
            for d in 0..DISPATCHES {
                context.record(|r| {
                    r.mat_vec(&MatVec {
                        ty,
                        weights: &weights,
                        rows: ROWS,
                        cols: COLS,
                        x: &xs,
                        x_offset: 0,
                        y: &ys,
                        y_offset: d * ROWS,
                        x_rows: 1,
                        scratch: &scratch,
                        residual: false,
                        x_half: None,
                        y_half: None,
                    })
                })?;
            }
        }
        context.synchronize()?;
        for (i, &got) in ys.read_f32()?.iter().enumerate() {
            let want = want[i % ROWS];
            assert!(
                (f64::from(got) - want).abs() <= TOLERANCE * want.abs().max(1.0),
                "{i}: {got} vs {want}"
            );
        }
        Ok(())
    }

    // an lm_head-sized weight (131072 x 2688) read twenty times a submit, per block type and activation rows
    #[test]
    #[ignore = "benchmark"]
    fn matvec_bandwidth() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const ROWS: usize = 131_072;
        const COLS: usize = 2688;
        const REPEATS: usize = 20;
        const SUBMITS: usize = 5;
        for ty in [BlockType::Q8_0, BlockType::Q5_0] {
            let len = len(ty, ROWS, COLS);
            let mut pages = Pages::new(len);
            weights(ty, pages.bytes(), ROWS, COLS);
            let weights: Arc<dyn Bound> =
                Arc::new(Buffer::with_bytes(context.device(), &pages.bytes()[..len])?);
            for x_rows in [1usize, 2, 3, 4, 8, 64, 512] {
                let mut xs = Buffer::new(context.device(), x_rows * COLS * 4)?;
                xs.fill(0.5f32.to_bits())?;
                let (xs, ys) = (
                    Arc::new(xs),
                    Arc::new(Buffer::new(context.device(), x_rows * ROWS * 4)?),
                );
                let scratch = Arc::new(Buffer::new(
                    context.device(),
                    MatVec::scratch_bytes(x_rows, COLS, false),
                )?);
                let op = MatVec {
                    ty,
                    weights: &weights,
                    rows: ROWS,
                    cols: COLS,
                    x: &xs,
                    x_offset: 0,
                    y: &ys,
                    y_offset: 0,
                    x_rows,
                    scratch: &scratch,
                    residual: false,
                    x_half: None,
                    y_half: None,
                };
                // a record a call, as the backend's ops do, so heavy calls split across submits
                let run = || -> Result<()> {
                    for _ in 0..REPEATS {
                        context.record(|r| r.mat_vec(&op))?;
                    }
                    context.synchronize()
                };
                run()?;
                let start = std::time::Instant::now();
                for _ in 0..SUBMITS {
                    run()?;
                }
                let secs = start.elapsed().as_secs_f64();
                let calls = (SUBMITS * REPEATS) as f64;
                println!(
                    "{ty:?} x {x_rows} rows: {:.1} GB/s, {:.2} TOPS, {:.0} us each",
                    calls * len as f64 / secs / 1e9,
                    calls * (2 * x_rows * ROWS * COLS) as f64 / secs / 1e12,
                    secs / calls * 1e6
                );
            }
        }
        Ok(())
    }

    // Run 67 of the Qwen4 speed log through the kit: the exact Q8_0 matvec's lanes a block (8 as first merged, 4 as
    // shipped, 2, 1), each a build of its shader with LANES_PER_BLOCK set, at Qwen4's two hyper-connection shapes,
    // checked against the CPU with a shifted-activation probe; weights rotated past L2
    #[test]
    #[ignore = "benchmark"]
    fn replay_exact_matvec_lanes_a_block() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const ROTATED_BYTES: usize = 64 << 20;
        const TOLERANCE: f64 = 1e-5;
        let ty = BlockType::Q8_0;
        let bench = crate::kit::Bench::new(context.device())?;
        let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("shaders/mat_vec_exact_q8_0.comp");
        let mut builds = Vec::new();
        for lanes in [8usize, 4, 2, 1] {
            let spirv = crate::kit::compile(&source, &[("LANES_PER_BLOCK", &lanes.to_string())])?;
            let name = format!("mat_vec_exact_q8_0, {lanes} lanes");
            let pipeline = bench.pipeline(
                spirv,
                crate::ops::EXACT_BINDINGS,
                crate::ops::EXACT_PUSH_BYTES,
                name,
            )?;
            builds.push((lanes, pipeline));
        }
        for (rows, cols) in [(8192, 256), (260, 8192)] {
            let len = len(ty, rows, cols);
            let copies = ROTATED_BYTES.div_ceil(len).clamp(1, 16);
            let mut pages = Pages::new(len);
            weights(ty, pages.bytes(), rows, cols);
            let weights = (0..copies)
                .map(|_| Buffer::with_bytes(context.device(), &pages.bytes()[..len]).map(Arc::new))
                .collect::<Result<Vec<_>>>()?;
            let x: Vec<f32> = (0..=cols)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
                .collect();
            let expected = reference(ty, &pages.bytes()[..len], rows, cols, &x[..cols]);
            let scale = expected.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let xs = Arc::new(Buffer::with_f32(context.device(), &x)?);
            let outs = (0..=builds.len() + 1)
                .map(|_| Buffer::new(context.device(), rows * 4).map(Arc::new))
                .collect::<Result<Vec<_>>>()?;
            let error = |y: &Arc<Buffer>| -> Result<f64> {
                Ok(y.read_f32()?
                    .iter()
                    .zip(&expected)
                    .map(|(&g, &e)| (f64::from(g) - e).abs() / scale)
                    .fold(0.0, f64::max))
            };
            let context = &context;
            let run = |r: &Recorder<'_>,
                       build: Option<&(usize, Arc<crate::kit::Pipeline>)>,
                       i: usize,
                       x_at: usize,
                       y: &Arc<Buffer>|
             -> Result<()> {
                let op = crate::MatVecExact {
                    rows,
                    cols,
                    x_rows: 1,
                    weights: (&weights[i % copies], 0),
                    x: (&xs, x_at),
                    y,
                    second: None,
                    bf16: false,
                };
                match build {
                    Some((lanes, pipeline)) => r.mat_vec_exact_on(pipeline, *lanes, &op),
                    None => r.mat_vec_exact(&op),
                }
            };
            let (run, error) = (&run, &error);
            let mut variants: Vec<crate::kit::Variant<'_>> = builds
                .iter()
                .zip(&outs)
                .map(|(build, y)| {
                    crate::kit::Variant::new(build.1.name(), move |raw, i| {
                        run(&context.wrap(raw), Some(build), i, 0, y)
                    })
                    .checked(move || error(y))
                })
                .collect();
            let shipped = &outs[builds.len()];
            variants.push(
                crate::kit::Variant::new("as shipped", move |raw, i| {
                    run(&context.wrap(raw), None, i, 0, shipped)
                })
                .checked(move || error(shipped)),
            );
            let shifted = &outs[builds.len() + 1];
            variants.push(
                crate::kit::Variant::new("as shipped, activations shifted", move |raw, i| {
                    run(&context.wrap(raw), None, i, 1, shifted)
                })
                .checked(move || error(shifted))
                .mutant(),
            );
            let comparison = bench.compare(
                &mut variants,
                &crate::kit::Compare {
                    tolerance: TOLERANCE,
                    ..Default::default()
                },
            )?;
            println!("Q8_0 exact {rows} x {cols} ({copies} copies):\n{comparison}");
        }
        Ok(())
    }

    // the verify matvec on matrix cores (mul_mvc) against the int8 matvec it replaces, by activation rows, at the 27B's
    // IQ4_KS projection shapes, the weights rotated past L2; each checked against the int8 matvec's output
    #[test]
    #[ignore = "benchmark"]
    fn matrix_core_verify_matvec() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const ROTATED_BYTES: usize = 256 << 20;
        // f16 activations against int8 ones, over the largest output
        const TOLERANCE: f64 = 2e-2;
        let ty = BlockType::IQ4KS;
        let bench = crate::kit::Bench::new(context.device())?;
        // the GLU (gate and up each 17408 x 5120), then plain projections
        for (rows, cols, glu) in [
            (17408, 5120, true),
            (17408, 5120, false),
            (5120, 17408, false),
            (6144, 5120, false),
        ] {
            let len = ty.matrix_bytes(rows, cols);
            let copies = ROTATED_BYTES.div_ceil(len).clamp(2, 8);
            let mut bytes = vec![0u8; len];
            let mut state = 0x2545_f491u32;
            bytes.iter_mut().for_each(|b| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                *b = (state >> 8) as u8;
            });
            iq4_ks_row_scales(&mut bytes, rows, cols, 0.001);
            let weights: Vec<Arc<dyn Bound>> = (0..copies)
                .map(|_| {
                    Buffer::with_bytes(context.device(), &bytes)
                        .map(|b| Arc::new(b) as Arc<dyn Bound>)
                })
                .collect::<Result<_>>()?;
            for x_rows in [MVC_MIN_ROWS - 1, MVC_MIN_ROWS, MATVEC_MAX_ROWS] {
                let xf: Vec<f32> = (0..x_rows * cols)
                    .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
                    .collect();
                let x = Arc::new(Buffer::with_f32(context.device(), &xf)?);
                let x_bytes: Vec<u8> = xf.iter().flat_map(|v| v.to_le_bytes()).collect();
                let outs = (0..2)
                    .map(|_| Buffer::new(context.device(), x_rows * rows * 4).map(Arc::new))
                    .collect::<Result<Vec<_>>>()?;
                let scratch = Arc::new(Buffer::new(
                    context.device(),
                    MatVec::scratch_bytes(x_rows, cols, false),
                )?);
                let run = |r: &Recorder<'_>, i: usize, matrix_cores: bool| {
                    // a fresh activation each repetition, so neither reuses a cached quantization
                    r.update(x.buffer, 0, &x_bytes);
                    r.retain(x.clone());
                    if glu {
                        return r.glu_mat_vec_fused(
                            &GluMatVec {
                                ty,
                                gate: &weights[i % copies],
                                up: &weights[(i + 1) % copies],
                                act: crate::map::MapOp::SiluMul,
                                scales: GLU_UNSCALED,
                                rows,
                                cols,
                                x: &x,
                                x_offset: 0,
                                y: &outs[usize::from(matrix_cores)],
                                x_rows,
                                scratch: &scratch,
                                residual: false,
                                half: None,
                            },
                            true,
                            matrix_cores,
                        );
                    }
                    r.mat_vec_routed(
                        &MatVec {
                            ty,
                            weights: &weights[i % copies],
                            rows,
                            cols,
                            x: &x,
                            x_offset: 0,
                            y: &outs[usize::from(matrix_cores)],
                            y_offset: 0,
                            x_rows,
                            scratch: &scratch,
                            residual: false,
                            x_half: None,
                            y_half: None,
                        },
                        matrix_cores,
                    )
                };
                context.submit(|r| run(r, 0, false))?;
                let expected = outs[0].read_f32()?;
                let scale = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let error = || -> Result<f64> {
                    Ok(outs[1]
                        .read_f32()?
                        .iter()
                        .zip(&expected)
                        .map(|(&g, &e)| f64::from((g - e).abs() / scale))
                        .fold(0.0, f64::max))
                };
                let (run, error, context) = (&run, &error, &context);
                let mut variants = vec![
                    crate::kit::Variant::new("int8 matvec", move |raw, i| {
                        run(&context.wrap(raw), i, false)
                    }),
                    crate::kit::Variant::new("matrix cores", move |raw, i| {
                        run(&context.wrap(raw), i, true)
                    })
                    .checked(error),
                ];
                let comparison = bench.compare(
                    &mut variants,
                    &crate::kit::Compare {
                        tolerance: TOLERANCE,
                        ..Default::default()
                    },
                )?;
                let kind = if glu { "GLU" } else { "plain" };
                println!("IQ4_KS {kind} {rows} x {cols}, {x_rows} rows:\n{comparison}");
            }
        }
        Ok(())
    }

    // the matrix-core verify matvec's limiter: the kit's access probes and its own (decode to shared, the products)
    #[test]
    #[ignore = "benchmark"]
    fn matrix_core_verify_matvec_limiter() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const ROTATED_BYTES: usize = 256 << 20;
        const X_ROWS: usize = 8;
        const MVC_ROWS: usize = 16;
        const WORK_PROBES: [(&str, &str); 2] = [
            ("decode", "PROBE_NO_DEQUANT"),
            ("products", "PROBE_NO_PRODUCTS"),
        ];
        let ty = BlockType::IQ4KS;
        let source =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders/mul_mvc_iq4_ks.comp");
        let bench = crate::kit::Bench::new(context.device())?;
        for (rows, cols) in [(17408, 5120), (5120, 17408)] {
            let len = ty.matrix_bytes(rows, cols);
            let copies = ROTATED_BYTES.div_ceil(len).clamp(2, 8);
            let mut bytes = vec![0u8; len];
            for (i, b) in bytes.iter_mut().enumerate() {
                *b = (i * 131 % 251) as u8;
            }
            iq4_ks_row_scales(&mut bytes, rows, cols, 0.001);
            let weights: Vec<Arc<Buffer>> = (0..copies)
                .map(|_| Buffer::with_bytes(context.device(), &bytes).map(Arc::new))
                .collect::<Result<_>>()?;
            let x16 = Arc::new(Buffer::with_bytes(
                context.device(),
                &vec![0x3cu8; 2 * X_ROWS * cols],
            )?);
            let y = Arc::new(Buffer::new(context.device(), X_ROWS * rows * 4)?);
            let groups = rows.div_ceil(MVC_ROWS);
            let groups_x = crate::ops::grid_x(groups);
            let grid = [groups_x as u32, groups.div_ceil(groups_x) as u32, 1];
            let push = push_words(&[rows, cols, 0, 0, 0, X_ROWS])?;
            for blocks in [2, 4] {
                let blocks_define = blocks.to_string();
                let subject = crate::kit::Subject {
                    source: &source,
                    target: crate::kit::Target::default(),
                    subgroup: None,
                    constants: &[],
                    defines: &[
                        ("BLOCKS", &blocks_define),
                        ("A_TILES", "1"),
                        ("SUBGROUPS", "4"),
                    ],
                    bindings: MMC_BINDINGS,
                    push_bytes: MMC_PUSH_BYTES,
                    bytes: len + 2 * X_ROWS * cols + 4 * X_ROWS * rows,
                    traffic: 0,
                    macs: X_ROWS * rows * cols,
                    warmup: 20,
                    reps: 100,
                    work_probes: &WORK_PROBES,
                };
                let diagnosis = bench.diagnose(&subject, |raw, pipeline, i| {
                    let w = &weights[i % copies];
                    pipeline.dispatch(raw, &[w.buffer, x16.buffer, y.buffer], &push, grid);
                    raw.retain(w.clone());
                    raw.retain(x16.clone());
                    raw.retain(y.clone());
                    Ok(())
                })?;
                println!("mvc {rows} x {cols}, {blocks} blocks a step:\n{diagnosis}");
            }
        }
        Ok(())
    }

    // prompt-matmul subjects: inputs in the 512 MB the weights rotate through, so a repetition reads them from VRAM
    const PROMPT_ROTATED_BYTES: usize = 256 << 20;
    // a check compares every this-many rows and tokens (and the last of each) with the f64 product
    const PROMPT_CHECK_STEP: usize = 37;
    // largest error a build may show against the f64 product, as a share of the output's absolute mass: measured
    // up to 7e-5 (f16 activations) and 1.4e-3 (int8 activations, the unrolled NVFP4 matvec) on the 3090, a break
    // probe 0.05+
    const CM2_PROMPT_TOLERANCE: f64 = 2e-4;
    const INT8_PROMPT_TOLERANCE: f64 = 2e-3;
    // the cm2 expert builds sum in f16 (as llama.cpp's MUL_MAT_ID; KLD level with f32 sums when chosen): up to 6e-4
    const F16_SUM_TOLERANCE: f64 = 2e-3;
    // an MXFP4 block's E8M0 scale byte: 2^-7, small and finite as `weights`' f16 scales are
    const MXFP4_SCALE: u8 = 120;

    // which prompt-matmul kernels, each with its activations prepared as the op prepares them: f16 for the
    // cooperative-matrix-2 build (mul_mm_cm2) and the KHR matrix-core tiles (mul_mmc 64, mul_mmcl 128), int8 for the
    // int8 matrix-core build (mul_mmq_cm) and the scalar tiles (mul_mm)
    #[derive(Clone, Copy, PartialEq, Debug)]
    enum PromptFamily {
        Cm2,
        Int8,
        Khr64,
        Khr128,
        Tiles,
    }

    impl PromptFamily {
        const ALL: [Self; 5] = [
            Self::Cm2,
            Self::Int8,
            Self::Khr64,
            Self::Khr128,
            Self::Tiles,
        ];

        fn int8_activations(self) -> bool {
            matches!(self, Self::Int8 | Self::Tiles)
        }

        // the build the context holds for `ty`, where it holds one
        fn shipped(self, context: &Context, ty: BlockType) -> Option<&Pipeline> {
            let coop = context.coop.as_deref();
            match self {
                Self::Cm2 => coop?.mul_mm_cm2[ty as usize].as_ref(),
                Self::Int8 => coop?.mul_mmq_cm(ty),
                Self::Khr64 => Some(coop?.mul_mmc(ty)),
                Self::Khr128 => Some(coop?.mul_mmcl(ty)),
                Self::Tiles => Some(context.kernels.mul_mm(ty)),
            }
        }
    }

    // prompt activation rows, each its own scale, about a mean, so a block's sum (a type's min term) is not near zero
    fn biased_rows(x_rows: usize, cols: usize) -> Vec<f32> {
        (0..x_rows * cols)
            .map(|i| ((i * 37 % 101) as f32 - 30.0) / (25.0 + (i / cols) as f32))
            .collect()
    }

    // `matvec_weights`, with every block type's scales finite and small: Q4_1/Q5_1/Q5K's second f16, Q3K's trailing d,
    // MXFP4's exponent byte
    fn finite_weights(ty: BlockType, bytes: &mut [u8], rows: usize, cols: usize) {
        matvec_weights(ty, bytes, rows, cols);
        for block in bytes[..len(ty, rows, cols)].chunks_exact_mut(ty.block_bytes()) {
            let d = half::f16::from_f32(0.001 + f32::from(block[5] % 100) * 1e-5).to_le_bytes();
            match ty {
                BlockType::Q4_1 | BlockType::Q5_1 | BlockType::Q5K => {
                    block[2..4].copy_from_slice(&d)
                }
                BlockType::Q3K => {
                    let at = block.len() - 2;
                    block[at..].copy_from_slice(&d);
                }
                BlockType::Q8K => {
                    let d = (0.001 + f32::from(block[5] % 100) * 1e-5).to_le_bytes();
                    block[..4].copy_from_slice(&d);
                }
                // d and dmin
                BlockType::Q2K => {
                    let at = block.len() - 4;
                    block[at..at + 2].copy_from_slice(&d);
                    block[at + 2..].copy_from_slice(&d);
                }
                BlockType::MXFP4 => block[0] = MXFP4_SCALE,
                _ => {}
            }
        }
    }

    // One prompt matmul as a kit subject: a family, a type and a shape with inputs ready (weights rotated past L2, the
    // activations converted or quantized), any build of the family dispatched as the op dispatches it (no K split), and
    // its output checked against an f64 product over the weights the device's embedding gather dequantizes (checked
    // against the CPU's in inference-tensor), so `diagnose` and `compare` take the family
    // a matrix's weights as the device's embedding gather dequantizes them (checked against the CPU's in inference-tensor)
    fn dequantized(
        context: &Arc<Context>,
        ty: BlockType,
        weights: &Arc<Buffer>,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>> {
        let ids: Vec<u32> = (0..rows as u32).collect();
        let ids = Arc::new(Buffer::with_bytes(
            context.device(),
            &ids.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<_>>(),
        )?);
        let out = Arc::new(Buffer::new(context.device(), rows * cols * 4)?);
        let w: Arc<dyn Bound> = weights.clone();
        context.submit(|r| {
            r.embed(&Embed {
                ty,
                weights: &w,
                vocab: rows,
                cols,
                ids: (&ids, 0),
                count: rows,
                y: &out,
            })
        })?;
        let dense = out.read_f32()?;
        if let Some(bad) = dense.iter().find(|v| !v.is_finite()) {
            return Err(Error::Invalid(format!(
                "{ty:?} test weights dequantize to {bad}"
            )));
        }
        Ok(dense)
    }

    struct PromptMatmul {
        context: Arc<Context>,
        family: PromptFamily,
        ty: BlockType,
        rows: usize,
        cols: usize,
        tokens: usize,
        host: Vec<u8>,
        dense: Vec<f32>,
        weights: Vec<Arc<Buffer>>,
        x: Vec<f32>,
        scratch: Arc<Buffer>,
        s_off: usize,
        y: Arc<Buffer>,
    }

    impl PromptMatmul {
        fn new(
            context: &Arc<Context>,
            family: PromptFamily,
            ty: BlockType,
            (rows, cols, tokens): (usize, usize, usize),
        ) -> Result<Self> {
            let len = len(ty, rows, cols);
            let mut host = vec![0u8; len];
            finite_weights(ty, &mut host, rows, cols);
            let copies = PROMPT_ROTATED_BYTES.div_ceil(len).clamp(2, 8);
            let weights = (0..copies)
                .map(|_| Buffer::with_bytes(context.device(), &host).map(Arc::new))
                .collect::<Result<Vec<_>>>()?;
            let x = biased_rows(tokens, cols);
            let xs = Arc::new(Buffer::with_f32(context.device(), &x)?);
            let scratch = Arc::new(Buffer::new(
                context.device(),
                MatVec::scratch_bytes(tokens, cols, false),
            )?);
            let y = Arc::new(Buffer::new(context.device(), tokens * rows * 4)?);
            let dense = dequantized(context, ty, &weights[0], rows, cols)?;
            let mut s_off = 0;
            context.submit(|r| {
                if family.int8_activations() {
                    s_off = r.quantize_rows((&xs, 0), tokens, cols, &scratch, false)?;
                } else {
                    let coop = r.context.coop.as_deref().ok_or_else(|| {
                        Error::Invalid("f16 prompt matmuls need matrix cores".into())
                    })?;
                    let padded = tokens.next_multiple_of(MMC_PAD_M) * cols * 2;
                    r.fill(scratch.buffer, padded.next_multiple_of(4) as u64, 0);
                    let pairs = (tokens * cols).div_ceil(2).div_ceil(CONVERT_THREADS);
                    let pairs_x = crate::ops::grid_x(pairs);
                    coop.convert_f16.dispatch(
                        r,
                        &[xs.buffer, scratch.buffer],
                        &push_words(&[tokens * cols, 0, 0])?,
                        [pairs_x as u32, pairs.div_ceil(pairs_x) as u32, 1],
                    );
                }
                Ok(())
            })?;
            Ok(Self {
                context: context.clone(),
                family,
                ty,
                rows,
                cols,
                tokens,
                host,
                dense,
                weights,
                x,
                scratch,
                s_off,
                y,
            })
        }

        // the shipped build's source
        fn source(&self) -> std::path::PathBuf {
            let ty = match self.ty {
                BlockType::Q8_0 => "q8_0",
                BlockType::Q5_0 => "q5_0",
                BlockType::Q4_0 => "q4_0",
                BlockType::Q4_1 => "q4_1",
                BlockType::Q5_1 => "q5_1",
                BlockType::Q4K => "q4_k",
                BlockType::Q5K => "q5_k",
                BlockType::Q6K => "q6_k",
                BlockType::IQ4XS => "iq4_xs",
                BlockType::IQ3S => "iq3_s",
                BlockType::IQ2XXS => "iq2_xxs",
                BlockType::IQ2XS => "iq2_xs",
                BlockType::IQ2S => "iq2_s",
                BlockType::IQ3XXS => "iq3_xxs",
                BlockType::IQ1S => "iq1_s",
                BlockType::IQ1M => "iq1_m",
                BlockType::IQ2K => "iq2_k",
                BlockType::IQ3K => "iq3_k",
                BlockType::IQ4K => "iq4_k",
                BlockType::IQ2KS => "iq2_ks",
                BlockType::IQ3KS => "iq3_ks",
                BlockType::IQ4KSS => "iq4_kss",
                BlockType::IQ2KL => "iq2_kl",
                BlockType::IQ1KT => "iq1_kt",
                BlockType::IQ2KT => "iq2_kt",
                BlockType::IQ3KT => "iq3_kt",
                BlockType::IQ4KT => "iq4_kt",
                BlockType::IQ5K => "iq5_k",
                BlockType::IQ6K => "iq6_k",
                BlockType::IQ5KS => "iq5_ks",
                BlockType::TQ1_0 => "tq1_0",
                BlockType::TQ2_0 => "tq2_0",
                BlockType::Q1_0 => "q1_0",
                BlockType::Q2_0 => "q2_0",
                BlockType::PTQ1_0 => "ptq1_0",
                BlockType::Q3K => "q3_k",
                BlockType::Q2K => "q2_k",
                BlockType::Q8K => "q8_k",
                BlockType::MXFP4 => "mxfp4",
                BlockType::IQ4NL => "iq4_nl",
                BlockType::IQ4KS => "iq4_ks",
                BlockType::NVFP4 => "nvfp4",
            };
            let stem = match self.family {
                PromptFamily::Cm2 => "mul_mm_cm2",
                PromptFamily::Int8 => "mul_mmq_cm",
                PromptFamily::Khr64 => "mul_mmc",
                PromptFamily::Khr128 => "mul_mmcl",
                PromptFamily::Tiles => "mul_mm",
            };
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join(format!("shaders/{stem}_{ty}.comp"))
        }

        // the family's specialization constants as the context builds them: the int8 build's matrix depth
        fn constants(&self) -> Vec<u32> {
            match self.family {
                PromptFamily::Int8 => vec![self.context.device().features().int8_matrix_depth],
                _ => Vec::new(),
            }
        }

        fn tolerance(&self) -> f64 {
            if self.family.int8_activations() {
                INT8_PROMPT_TOLERANCE
            } else {
                CM2_PROMPT_TOLERANCE
            }
        }

        // `defines` over the shipped source, built as the context builds it; `constants` from `Self::constants`
        fn subject<'a>(
            &self,
            source: &'a std::path::Path,
            defines: &'a [(&'a str, &'a str)],
            constants: &'a [u32],
        ) -> crate::kit::Subject<'a> {
            let features = self.context.device().features();
            let (target, push_bytes, bindings) = match self.family {
                PromptFamily::Cm2 => (
                    crate::kit::Target::Vulkan13,
                    MUL_CM2_PUSH_BYTES,
                    MATVECS_BINDINGS,
                ),
                PromptFamily::Int8 | PromptFamily::Tiles => (
                    crate::kit::Target::default(),
                    MATMUL_Q_PUSH_BYTES,
                    MATVECS_BINDINGS,
                ),
                PromptFamily::Khr64 | PromptFamily::Khr128 => {
                    (crate::kit::Target::default(), MMC_PUSH_BYTES, MMC_BINDINGS)
                }
            };
            let activation_bytes = if self.family.int8_activations() { 1 } else { 2 };
            let pinned = self.family != PromptFamily::Tiles && features.subgroup_pinned;
            crate::kit::Subject {
                source,
                defines,
                target,
                subgroup: pinned.then_some(features.matrix_subgroup).flatten(),
                constants,
                bindings,
                push_bytes,
                bytes: self.host.len()
                    + self.tokens * self.cols * activation_bytes
                    + self.tokens * self.rows * 4,
                traffic: 0,
                macs: self.rows * self.cols * self.tokens,
                warmup: 10,
                reps: 40,
                work_probes: &[],
            }
        }

        // `pipeline` (a build of this family) over repetition `i`'s weights; `cols` is the K it is told (a break probe
        // passes less)
        fn dispatch(
            &self,
            raw: &crate::kit::Recorder<'_>,
            pipeline: &crate::kit::Pipeline,
            i: usize,
            cols: usize,
        ) -> Result<()> {
            self.dispatch_on(&self.context.wrap(raw), pipeline, i, cols, None)
        }

        // `Self::dispatch` on the context's recorder
        // `y16`, for the KHR builds alone: y stored there as bf16
        fn dispatch_on(
            &self,
            r: &Recorder<'_>,
            pipeline: &Pipeline,
            i: usize,
            cols: usize,
            y16: Option<&Arc<Buffer>>,
        ) -> Result<()> {
            let (rows, tokens) = (self.rows, self.tokens);
            let y_base = if y16.is_some() { MMC_Y_BF16 } else { 0 };
            let (push, [tile_n, tile_m]) = match self.family {
                PromptFamily::Cm2 => (
                    push_words(&[
                        rows,
                        cols,
                        0,
                        0,
                        0,
                        0,
                        tokens,
                        tokens.next_multiple_of(MMC_PAD_M),
                        0,
                        rows * tokens,
                    ])?,
                    [CM2_TILE; 2],
                ),
                PromptFamily::Int8 => (
                    push_words(&[rows, cols, 0, 0, tokens, self.s_off])?,
                    [MMQ_CM_TILE; 2],
                ),
                PromptFamily::Tiles => (
                    push_words(&[rows, cols, 0, 0, tokens, self.s_off])?,
                    [MATMUL_Q_TILE_N, MATMUL_Q_TILE_M],
                ),
                PromptFamily::Khr64 => (
                    push_words(&[rows, cols, 0, 0, y_base, tokens])?,
                    [MMC_TILE_N, MMC_TILE_M],
                ),
                PromptFamily::Khr128 => (
                    push_words(&[rows, cols, 0, 0, y_base, tokens])?,
                    [MMCL_TILE; 2],
                ),
            };
            let w = &self.weights[i % self.weights.len()];
            let (scratch, y) = (self.scratch.buffer, y16.unwrap_or(&self.y).buffer);
            let bindings: &[_] = match self.family {
                PromptFamily::Khr64 | PromptFamily::Khr128 => &[w.buffer, scratch, y],
                _ => &[w.buffer, scratch, y, scratch],
            };
            pipeline.dispatch(
                r,
                bindings,
                &push,
                [
                    rows.div_ceil(tile_n) as u32,
                    tokens.div_ceil(tile_m) as u32,
                    1,
                ],
            );
            r.retain(w.clone());
            r.retain(self.scratch.clone());
            r.retain(self.y.clone());
            Ok(())
        }

        // the worst sampled output's error against the f64 product, as a share of its absolute mass
        fn check(&self) -> Result<f64> {
            let got = self.y.read_f32()?;
            let mut worst = 0f64;
            for row in (0..self.rows)
                .step_by(PROMPT_CHECK_STEP)
                .chain([self.rows - 1])
            {
                for m in (0..self.tokens)
                    .step_by(PROMPT_CHECK_STEP)
                    .chain([self.tokens - 1])
                {
                    let xm = &self.x[m * self.cols..][..self.cols];
                    let wr = &self.dense[row * self.cols..][..self.cols];
                    let (mut want, mut mass) = (0f64, 0f64);
                    for (w, x) in wr.iter().zip(xm) {
                        let p = f64::from(*w) * f64::from(*x);
                        want += p;
                        mass += p.abs();
                    }
                    let error = (f64::from(got[m * self.rows + row]) - want).abs()
                        / mass.max(f64::MIN_POSITIVE);
                    worst = worst.max(error);
                }
            }
            Ok(worst)
        }

        // the shipped build, built for the bench
        fn shipped(&self, bench: &crate::kit::Bench) -> Result<Arc<crate::kit::Pipeline>> {
            let source = self.source();
            let subject = self.subject(&source, &[], &[]);
            let spirv = crate::kit::compile_for(subject.source, &[], subject.target)?;
            bench.specialized_pipeline(
                spirv,
                subject.bindings,
                subject.push_bytes,
                format!(
                    "{:?} {:?} {}x{} x {}",
                    self.family, self.ty, self.rows, self.cols, self.tokens
                ),
                subject.subgroup,
                &self.constants(),
            )
        }

        // this family's matrix units on this device
        fn available(context: &Context, family: PromptFamily) -> bool {
            match family {
                PromptFamily::Cm2 => {
                    context.matmul_coop().is_some()
                        && context.device().features().cooperative_matrix2
                }
                PromptFamily::Int8 => context.device().features().int8_matrix_depth != 0,
                PromptFamily::Khr64 | PromptFamily::Khr128 => context.coop.is_some(),
                PromptFamily::Tiles => true,
            }
        }
    }

    // each family's shipped build checks against the f64 product through the subject, and a break probe (rows read at
    // half their length) fails its check, so a `compare` or `diagnose` over the family stands on a working check
    #[test]
    fn prompt_matmul_subjects_check_their_builds() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        let bench = crate::kit::Bench::new(context.device())?;
        let mut ran = 0;
        for family in [PromptFamily::Cm2, PromptFamily::Int8] {
            if !PromptMatmul::available(&context, family) {
                continue;
            }
            for ty in [BlockType::Q8_0, BlockType::Q4_0] {
                let subject = PromptMatmul::new(&context, family, ty, (384, 2048, 256))?;
                let shipped = subject.shipped(&bench)?;
                let mut variants = [
                    crate::kit::Variant::new("shipped", |r, i| {
                        subject.dispatch(r, &shipped, i, subject.cols)
                    })
                    .checked(|| subject.check()),
                    crate::kit::Variant::new("half rows", |r, i| {
                        subject.dispatch(r, &shipped, i, subject.cols / 2)
                    })
                    .checked(|| subject.check())
                    .mutant(),
                ];
                let comparison = bench.compare(
                    &mut variants,
                    &crate::kit::Compare {
                        rounds: 1,
                        warmup: 1,
                        reps: 2,
                        tolerance: subject.tolerance(),
                        serial: false,
                    },
                )?;
                let real: Vec<_> = comparison
                    .problems
                    .iter()
                    .filter(|p| p.contains("check") || p.contains("mutant"))
                    .collect();
                assert!(real.is_empty(), "{family:?} {ty:?}: {comparison}");
                ran += 1;
            }
        }
        if ran == 0 {
            eprintln!("skipping: no prompt-matmul matrix units");
        }
        Ok(())
    }

    use crate::kit::every_build;

    // every block type, in declaration order
    const EVERY_BLOCK_TYPE: [BlockType; BLOCK_TYPES] = [
        BlockType::Q8_0,
        BlockType::Q5_0,
        BlockType::Q4_0,
        BlockType::Q4_1,
        BlockType::Q5_1,
        BlockType::Q4K,
        BlockType::Q5K,
        BlockType::Q6K,
        BlockType::IQ4XS,
        BlockType::IQ3S,
        BlockType::Q3K,
        BlockType::Q2K,
        BlockType::Q8K,
        BlockType::MXFP4,
        BlockType::IQ4NL,
        BlockType::IQ4KS,
        BlockType::NVFP4,
        BlockType::IQ2XXS,
        BlockType::IQ2XS,
        BlockType::IQ2S,
        BlockType::IQ3XXS,
        BlockType::IQ1S,
        BlockType::IQ1M,
        BlockType::IQ2K,
        BlockType::IQ3K,
        BlockType::IQ4K,
        BlockType::IQ2KS,
        BlockType::IQ3KS,
        BlockType::IQ4KSS,
        BlockType::IQ2KL,
        BlockType::IQ1KT,
        BlockType::IQ2KT,
        BlockType::IQ3KT,
        BlockType::IQ4KT,
        BlockType::IQ5K,
        BlockType::IQ6K,
        BlockType::IQ5KS,
        BlockType::TQ1_0,
        BlockType::TQ2_0,
        BlockType::Q1_0,
        BlockType::Q2_0,
        BlockType::PTQ1_0,
    ];

    // every dense prompt-matmul build the context holds (each family, each block type), dispatched directly rather than
    // where the op sends a shape, against the f64 product: partial tiles of rows (320) and tokens (200)
    #[test]
    fn every_prompt_matmul_build_matches_its_reference() -> Result<()> {
        // an iGPU's matrix cores too, which the default context leaves off
        let Ok(context) = Context::with_matrix_cores(crate::MatrixCores::Any) else {
            return Ok(());
        };
        const SHAPE: (usize, usize, usize) = (320, 2048, 200);
        let mut total = 0;
        let mut differing = Vec::new();
        for family in PromptFamily::ALL {
            if !PromptMatmul::available(&context, family) {
                continue;
            }
            for ty in EVERY_BLOCK_TYPE {
                let Some(pipeline) = family.shipped(&context, ty) else {
                    continue;
                };
                let subject = PromptMatmul::new(&context, family, ty, SHAPE)?;
                let (ran, off) = every_build(
                    [(format!("{family:?} {ty:?} ({})", pipeline.name()), pipeline)],
                    subject.tolerance(),
                    |pipeline| {
                        context
                            .submit(|r| subject.dispatch_on(r, pipeline, 0, subject.cols, None))?;
                        subject.check()
                    },
                );
                total += ran;
                differing.extend(off);
                // a KHR build's bf16 y is its f32 sums rounded to nearest even, bit for bit
                if matches!(family, PromptFamily::Khr64 | PromptFamily::Khr128) {
                    let (rows, tokens) = (SHAPE.0, SHAPE.2);
                    let y16 = Arc::new(Buffer::new(context.device(), rows * tokens * 2)?);
                    context.submit(|r| {
                        subject.dispatch_on(r, pipeline, 0, subject.cols, Some(&y16))
                    })?;
                    let want: Vec<u16> = subject
                        .y
                        .read_f32()?
                        .iter()
                        .map(|&v| half::bf16::from_f32(v).to_bits())
                        .collect();
                    let got: Vec<u16> = y16
                        .read()?
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&b| u16::from_le_bytes(b))
                        .collect();
                    assert_eq!(got, want[..rows * tokens], "{family:?} {ty:?}: bf16 y");
                }
            }
        }
        eprintln!("{total} prompt-matmul builds checked");
        assert!(
            differing.is_empty(),
            "builds off their reference: {differing:#?}"
        );
        Ok(())
    }

    // an expert stack's routes, each expert's count: the cm2 sort cuts them into tiles of every width it builds (128 and
    // 72 of 200, 100, 50, 25, then four of 16 or fewer)
    const EXPERT_ROUTES: [usize; 8] = [200, 100, 50, 25, 12, 8, 4, 1];
    // a route's output left unwritten reads as this (NaN): which build wrote which routes
    const UNWRITTEN: u32 = 0x7fc0_0000;

    // which expert prompt-matmul kernels, each with its routes sorted and activations prepared as the op does: f16 rows
    // gathered in expert order for the cooperative-matrix-2 builds (moe_mm_cm2, a build a tile width) and the KHR tile
    // (moe_mmc), int8 rows for the int8 matrix-core build (moe_mmq_cm) and the scalar tiles (moe_mm)
    #[derive(Clone, Copy, PartialEq, Debug)]
    enum ExpertFamily {
        Cm2,
        Khr,
        Int8,
        Tiles,
    }

    impl ExpertFamily {
        const ALL: [Self; 4] = [Self::Cm2, Self::Khr, Self::Int8, Self::Tiles];

        fn int8_activations(self) -> bool {
            matches!(self, Self::Int8 | Self::Tiles)
        }

        // the builds the context holds for `ty`, each named: cm2's four tile widths, one for the rest
        fn shipped(self, context: &Context, ty: BlockType) -> Vec<(String, &Pipeline)> {
            let coop = context.coop.as_deref();
            match self {
                Self::Cm2 => coop
                    .and_then(|c| c.moe_mm_cm2(ty))
                    .map(|builds| builds.iter().map(|p| (p.name().to_owned(), p)).collect())
                    .unwrap_or_default(),
                Self::Khr => named(coop.map(|c| c.moe_mmc(ty))),
                Self::Int8 => named(coop.and_then(|c| c.moe_mmq_cm(ty))),
                Self::Tiles => named(Some(context.kernels.moe_mm(ty))),
            }
        }

        fn tolerance(self) -> f64 {
            match self {
                Self::Int8 | Self::Tiles => INT8_PROMPT_TOLERANCE,
                Self::Cm2 => F16_SUM_TOLERANCE,
                Self::Khr => CM2_PROMPT_TOLERANCE,
            }
        }
    }

    // a build named, where there is one
    fn named(pipeline: Option<&Pipeline>) -> Vec<(String, &Pipeline)> {
        pipeline
            .map(|p| vec![(p.name().to_owned(), p)])
            .unwrap_or_default()
    }

    // One expert stack's prompt routes, sorted and prepared for a family, with an f64 reference over the stack the
    // embedding gather dequantizes: any build of the family dispatched as the op dispatches it
    struct ExpertMatmul {
        context: Arc<Context>,
        family: ExpertFamily,
        ty: BlockType,
        rows: usize,
        cols: usize,
        experts: usize,
        slots: usize,
        // the checked rows, and each expert's of them as the embedding gather dequantizes them
        checked: Vec<usize>,
        dense: Vec<f32>,
        x: Vec<f32>,
        ids: Vec<u32>,
        weights: Arc<Buffer>,
        routing: Arc<Buffer>,
        scratch: Arc<Buffer>,
        y: Arc<Buffer>,
        s_off: usize,
    }

    impl ExpertMatmul {
        fn new(
            context: &Arc<Context>,
            family: ExpertFamily,
            ty: BlockType,
            (rows, cols): (usize, usize),
            routes: &[usize],
        ) -> Result<Self> {
            let experts = routes.len();
            let slots: usize = routes.iter().sum();
            let mut host = vec![0u8; len(ty, experts * rows, cols)];
            finite_weights(ty, &mut host, experts * rows, cols);
            let weights = Arc::new(Buffer::with_bytes(context.device(), &host)?);
            let mut checked: Vec<usize> = (0..rows).step_by(PROMPT_CHECK_STEP).collect();
            if checked.last() != Some(&(rows - 1)) {
                checked.push(rows - 1);
            }
            let dense = {
                let all: Vec<u32> = (0..experts)
                    .flat_map(|e| checked.iter().map(move |&row| (e * rows + row) as u32))
                    .collect();
                let count = all.len();
                let all = Arc::new(Buffer::with_bytes(
                    context.device(),
                    &all.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<_>>(),
                )?);
                let out = Arc::new(Buffer::new(context.device(), count * cols * 4)?);
                let w: Arc<dyn Bound> = weights.clone();
                context.submit(|r| {
                    r.embed(&Embed {
                        ty,
                        weights: &w,
                        vocab: experts * rows,
                        cols,
                        ids: (&all, 0),
                        count,
                        y: &out,
                    })
                })?;
                out.read_f32()?
            };
            if let Some(bad) = dense.iter().find(|v| !v.is_finite()) {
                return Err(Error::Invalid(format!(
                    "{ty:?} test experts dequantize to {bad}"
                )));
            }
            // routes in a scattered order, so the sort has work to do
            let mut ids: Vec<u32> = routes
                .iter()
                .enumerate()
                .flat_map(|(e, &n)| std::iter::repeat_n(e as u32, n))
                .collect();
            let mut order: Vec<usize> = (0..slots).collect();
            order.sort_by_key(|&i| i * 7919 % slots);
            ids = order.iter().map(|&i| ids[i]).collect();
            let x: Vec<f32> = (0..slots * cols)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / (25.0 + (i / cols) as f32))
                .collect();
            let xs = Arc::new(Buffer::with_f32(context.device(), &x)?);
            let id_buffer = Arc::new(Buffer::with_bytes(
                context.device(),
                &ids.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<_>>(),
            )?);
            let routing = Arc::new(Buffer::new(
                context.device(),
                crate::MoeMatVec::routing_bytes(slots, experts),
            )?);
            let scratch = Arc::new(Buffer::new(
                context.device(),
                crate::MoeMatVec::scratch_bytes(context, slots, 1, cols)
                    .max((slots + crate::ops::MOE_GATHER_PAD) * cols * 2),
            )?);
            let y = Arc::new(Buffer::new(context.device(), slots * rows * 4)?);
            let tile = match family {
                ExpertFamily::Cm2 => crate::ops::MOE_CM2_TILE_M,
                ExpertFamily::Khr => MMC_TILE_M,
                ExpertFamily::Int8 | ExpertFamily::Tiles => crate::ops::MOE_TILE,
            };
            let mut s_off = 0;
            context.submit(|r| {
                r.context.kernels.moe_sort.dispatch(
                    r,
                    &[id_buffer.buffer, routing.buffer],
                    &push_words(&[slots, experts, 0, slots, tile])?,
                    [1, 1, 1],
                );
                if family.int8_activations() {
                    s_off = r.quantize_rows((&xs, 0), slots, cols, &scratch, false)?;
                    return Ok(());
                }
                let coop =
                    r.context.coop.as_deref().ok_or_else(|| {
                        Error::Invalid("f16 expert matmuls need matrix cores".into())
                    })?;
                let pad = crate::ops::MOE_GATHER_PAD * cols * 2;
                r.fill_range(scratch.buffer, (slots * cols * 2) as u64, pad as u64, 0);
                let pairs = (slots * cols / 2).div_ceil(CONVERT_THREADS);
                let pairs_x = crate::ops::grid_x(pairs);
                coop.moe_gather_f16.dispatch(
                    r,
                    &[xs.buffer, routing.buffer, scratch.buffer],
                    &push_words(&[slots, cols, 1, 0])?,
                    [pairs_x as u32, pairs.div_ceil(pairs_x) as u32, 1],
                );
                r.retain(id_buffer.clone());
                r.retain(xs.clone());
                Ok(())
            })?;
            Ok(Self {
                context: context.clone(),
                family,
                ty,
                rows,
                cols,
                experts,
                slots,
                checked,
                dense,
                x,
                ids,
                weights,
                routing,
                scratch,
                y,
                s_off,
            })
        }

        // `pipeline` (a build of this family) over every route, its output's routes first marked unwritten with `mark`
        fn dispatch(&self, r: &Recorder<'_>, pipeline: &Pipeline, mark: bool) -> Result<()> {
            let (rows, cols, slots, experts) = (self.rows, self.cols, self.slots, self.experts);
            let expert_half_words = self.ty.matrix_bytes(rows, cols) / 2;
            let tiles = crate::MoeMatVec::max_tiles(slots, experts) as u32;
            if mark {
                r.fill(self.y.buffer, (slots * rows * 4) as u64, UNWRITTEN);
            }
            let (w, x, y, routing) = (
                self.weights.buffer,
                self.scratch.buffer,
                self.y.buffer,
                self.routing.buffer,
            );
            match self.family {
                ExpertFamily::Cm2 => pipeline.dispatch(
                    r,
                    &[w, x, y, routing],
                    &push_words(&[
                        rows,
                        cols,
                        0,
                        0,
                        0,
                        expert_half_words,
                        slots,
                        slots + crate::ops::MOE_GATHER_PAD,
                    ])?,
                    [rows.div_ceil(crate::ops::MOE_CM2_TILE_N) as u32, tiles, 1],
                ),
                ExpertFamily::Khr => pipeline.dispatch(
                    r,
                    &[w, x, y, routing],
                    &push_words(&[rows, cols, 0, 0, 0, expert_half_words, slots])?,
                    [rows.div_ceil(crate::ops::MMC_TILE_N) as u32, tiles, 1],
                ),
                ExpertFamily::Int8 | ExpertFamily::Tiles => {
                    let tile_n = if self.family == ExpertFamily::Int8 {
                        MMQ_CM_TILE
                    } else {
                        crate::ops::MOE_TILE_N
                    };
                    pipeline.dispatch(
                        r,
                        &[w, x, y, x, routing],
                        &push_words(&[rows, cols, 0, 0, 1, expert_half_words, self.s_off, slots])?,
                        [rows.div_ceil(tile_n) as u32, tiles, 1],
                    );
                }
            }
            r.retain(self.weights.clone());
            r.retain(self.scratch.clone());
            r.retain(self.y.clone());
            r.retain(self.routing.clone());
            Ok(())
        }

        // `Self::dispatch` on a bench's recorder, unmarked
        fn dispatch_raw(&self, raw: &crate::kit::Recorder<'_>, pipeline: &Pipeline) -> Result<()> {
            self.dispatch(&self.context.wrap(raw), pipeline, false)
        }

        // `pipeline` as a `diagnose` subject, its work the routes it writes (cm2's builds each take a band of sizes);
        // none where the build's source is unknown
        fn subject<'p>(&self, pipeline: &'p Pipeline) -> Result<Option<crate::kit::Subject<'p>>> {
            self.context.submit(|r| self.dispatch(r, pipeline, true))?;
            let written = self.check()?.0;
            let routes = written.iter().filter(|&&w| w).count();
            let mut experts: Vec<u32> = (0..self.slots)
                .filter(|&s| written[s])
                .map(|s| self.ids[s])
                .collect();
            experts.sort_unstable();
            experts.dedup();
            let activation_bytes = if self.family.int8_activations() { 1 } else { 2 };
            Ok(
                crate::kit::Subject::shipped(pipeline).map(|subject| crate::kit::Subject {
                    bytes: self.ty.matrix_bytes(experts.len() * self.rows, self.cols)
                        + routes * self.cols * activation_bytes
                        + routes * self.rows * 4,
                    macs: routes * self.rows * self.cols,
                    ..subject
                }),
            )
        }

        // the routes written (in slot order), and the worst sampled output's error among them against the f64 product
        // over the route's expert, as a share of its absolute mass
        fn check(&self) -> Result<(Vec<bool>, f64)> {
            let got = self.y.read_f32()?;
            let (rows, cols) = (self.rows, self.cols);
            let mut written = vec![false; self.slots];
            let mut worst = 0f64;
            for (slot, done) in written.iter_mut().enumerate() {
                let out = &got[slot * rows..][..rows];
                *done = !out[0].is_nan();
                if !*done {
                    continue;
                }
                let xs = &self.x[slot * cols..][..cols];
                let expert = self.ids[slot] as usize;
                for (k, &row) in self.checked.iter().enumerate() {
                    let w = &self.dense[(expert * self.checked.len() + k) * cols..][..cols];
                    let (mut want, mut mass) = (0f64, 0f64);
                    for (w, x) in w.iter().zip(xs) {
                        let p = f64::from(*w) * f64::from(*x);
                        want += p;
                        mass += p.abs();
                    }
                    worst =
                        worst.max((f64::from(out[row]) - want).abs() / mass.max(f64::MIN_POSITIVE));
                }
            }
            Ok((written, worst))
        }
    }

    // a 35B-A3B MoE's 2K-token prompt: 256 experts of 512 x 2048 (gate, up) and 2048 x 512 (down), eight routes a
    // token, skewed across experts as a router's are
    const MOE_PROMPT_SHAPES: [(usize, usize); 2] = [(512, 2048), (2048, 512)];
    const MOE_PROMPT_EXPERTS: usize = 256;

    fn moe_prompt_routes() -> Vec<usize> {
        (0..MOE_PROMPT_EXPERTS).map(|e| 16 + e * 37 % 97).collect()
    }

    // the expert prompt-matmul builds through `diagnose` at a MoE's 2K-prompt shapes, each family's shipped builds
    // (cm2's each over the band of routes it takes): a limiter read before editing one
    #[test]
    #[ignore = "benchmark"]
    fn diagnose_expert_matmuls() -> Result<()> {
        let Ok(context) = Context::with_matrix_cores(crate::MatrixCores::Any) else {
            return Ok(());
        };
        let bench = crate::kit::Bench::new(context.device())?;
        let ty = BlockType::IQ4XS;
        for family in ExpertFamily::ALL {
            for shape in MOE_PROMPT_SHAPES {
                let subject = ExpertMatmul::new(&context, family, ty, shape, &moe_prompt_routes())?;
                for (name, pipeline) in family.shipped(&context, ty) {
                    let Some(diagnosed) = subject.subject(pipeline)? else {
                        eprintln!("{name}: no source known");
                        continue;
                    };
                    let diagnosis = bench.diagnose(&diagnosed, |r, pipeline, _| {
                        subject.dispatch_raw(r, pipeline)
                    })?;
                    println!("{name} {shape:?} (rows, cols):\n{diagnosis}");
                }
            }
        }
        Ok(())
    }

    // the expert families against each other at a MoE's 2K-prompt shapes, each running every build it ships (as the
    // op does), alternated and checked against the f64 product
    #[test]
    #[ignore = "benchmark"]
    fn compare_expert_matmul_families() -> Result<()> {
        let Ok(context) = Context::with_matrix_cores(crate::MatrixCores::Any) else {
            return Ok(());
        };
        let bench = crate::kit::Bench::new(context.device())?;
        let ty = BlockType::IQ4XS;
        for shape in MOE_PROMPT_SHAPES {
            let subjects = ExpertFamily::ALL
                .into_iter()
                .filter(|family| !family.shipped(&context, ty).is_empty())
                .map(|family| ExpertMatmul::new(&context, family, ty, shape, &moe_prompt_routes()))
                .collect::<Result<Vec<_>>>()?;
            let mut variants: Vec<_> = subjects
                .iter()
                .map(|subject| {
                    let builds = subject.family.shipped(&context, ty);
                    crate::kit::Variant::new(format!("{:?}", subject.family), move |r, _| {
                        for (_, pipeline) in &builds {
                            subject.dispatch_raw(r, pipeline)?;
                        }
                        Ok(())
                    })
                    .checked(|| subject.check().map(|(_, error)| error))
                })
                .collect();
            let comparison = bench.compare(
                &mut variants,
                &crate::kit::Compare {
                    tolerance: F16_SUM_TOLERANCE,
                    ..Default::default()
                },
            )?;
            println!(
                "{ty:?} {shape:?} (rows, cols), {} routes:\n{comparison}",
                subjects[0].slots
            );
        }
        Ok(())
    }

    // every expert prompt-matmul build the context holds (each family, each block type, each of cm2's tile widths
    // alone), against the f64 product over the route's expert: each route written by exactly one of a family's builds
    #[test]
    fn every_expert_matmul_build_matches_its_reference() -> Result<()> {
        let Ok(context) = Context::with_matrix_cores(crate::MatrixCores::Any) else {
            return Ok(());
        };
        let mut total = 0;
        let mut differing = Vec::new();
        for family in ExpertFamily::ALL {
            for ty in EVERY_BLOCK_TYPE {
                let builds = family.shipped(&context, ty);
                if builds.is_empty() {
                    continue;
                }
                let subject = ExpertMatmul::new(&context, family, ty, (320, 2048), &EXPERT_ROUTES)?;
                let mut covered = vec![0usize; subject.slots];
                let (ran, off) = every_build(
                    builds
                        .into_iter()
                        .map(|(name, p)| (format!("{family:?} {ty:?} ({name})"), p)),
                    family.tolerance(),
                    |pipeline| {
                        context.submit(|r| subject.dispatch(r, pipeline, true))?;
                        let (written, error) = subject.check()?;
                        for (count, w) in covered.iter_mut().zip(&written) {
                            *count += usize::from(*w);
                        }
                        if !written.contains(&true) {
                            return Err(Error::Invalid("it wrote no route".into()));
                        }
                        Ok(error)
                    },
                );
                total += ran;
                differing.extend(off);
                let wrong: Vec<usize> = (0..subject.slots).filter(|&s| covered[s] != 1).collect();
                if !wrong.is_empty() {
                    differing.push(format!(
                        "{family:?} {ty:?}: {} routes written by other than one build (first: slot {}, {} times)",
                        wrong.len(),
                        wrong[0],
                        covered[wrong[0]]
                    ));
                }
            }
        }
        eprintln!("{total} expert-matmul builds checked");
        assert!(
            differing.is_empty(),
            "builds off their reference: {differing:#?}"
        );
        Ok(())
    }

    // `N` matrices of `ty` (distinct weights), each as a bound buffer and as the embedding gather dequantizes it
    fn test_matrices<const N: usize>(
        context: &Arc<Context>,
        ty: BlockType,
        rows: usize,
        cols: usize,
    ) -> Result<[(Arc<Buffer>, Vec<f32>); N]> {
        let mut host = vec![0u8; len(ty, N * rows, cols)];
        finite_weights(ty, &mut host, N * rows, cols);
        let buffer = Arc::new(Buffer::with_bytes(context.device(), &host)?);
        let dense = dequantized(context, ty, &buffer, N * rows, cols)?;
        let bytes = len(ty, rows, cols);
        let mut matrices = Vec::with_capacity(N);
        for i in 0..N {
            let weights = Arc::new(Buffer::with_bytes(
                context.device(),
                &host[i * bytes..][..bytes],
            )?);
            matrices.push((weights, dense[i * rows * cols..][..rows * cols].to_vec()));
        }
        Ok(matrices.try_into().unwrap_or_else(|_| unreachable!()))
    }

    // u32s as the bytes a buffer holds them in
    fn u32_bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    // `x_rows` activation rows of `cols`, each row its own scale
    fn test_rows(x_rows: usize, cols: usize) -> Vec<f32> {
        (0..x_rows * cols)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / (25.0 + (i / cols) as f32))
            .collect()
    }

    // a row's product with `x`, and its absolute mass
    fn dot(w: &[f32], x: &[f32]) -> (f64, f64) {
        w.iter().zip(x).fold((0.0, 0.0), |(sum, mass), (w, x)| {
            let p = f64::from(*w) * f64::from(*x);
            (sum + p, mass + p.abs())
        })
    }

    // the worst error of `got` (x rows by weight rows) against the f64 product, as a share of each output's absolute
    // mass, over every `step`th weight row and the last
    fn product_error(
        dense: &[f32],
        x: &[f32],
        got: &[f32],
        (rows, cols): (usize, usize),
        step: usize,
    ) -> f64 {
        let mut worst = 0f64;
        for m in 0..x.len() / cols {
            for row in (0..rows).step_by(step).chain([rows - 1]) {
                let (want, mass) = dot(&dense[row * cols..][..cols], &x[m * cols..][..cols]);
                let error =
                    (f64::from(got[m * rows + row]) - want).abs() / mass.max(f64::MIN_POSITIVE);
                worst = worst.max(error);
            }
        }
        worst
    }

    // the worst error of a SiluMul GLU's `got` against its f64 halves, as a share of what each half's mass moves it by
    fn glu_error(
        gate: &[f32],
        up: &[f32],
        x: &[f32],
        got: &[f32],
        (rows, cols): (usize, usize),
        step: usize,
    ) -> f64 {
        let silu = |v: f64| v / (1.0 + (-v).exp());
        let mut worst = 0f64;
        for m in 0..x.len() / cols {
            let xm = &x[m * cols..][..cols];
            for row in (0..rows).step_by(step).chain([rows - 1]) {
                let (g, g_mass) = dot(&gate[row * cols..][..cols], xm);
                let (u, u_mass) = dot(&up[row * cols..][..cols], xm);
                // silu's slope stays under 1.1
                let moved = 1.1 * g_mass * u.abs() + silu(g).abs() * u_mass;
                let error = (f64::from(got[m * rows + row]) - silu(g) * u).abs()
                    / moved.max(f64::MIN_POSITIVE);
                worst = worst.max(error);
            }
        }
        worst
    }

    // the names of every build of a family (`prefix`) no run picked
    fn unpicked(prefix: &str, picked: &std::collections::BTreeSet<&str>) -> Vec<&'static str> {
        Kernels::NAMES
            .iter()
            .copied()
            .filter(|name| name.starts_with(prefix) && !picked.contains(name))
            .collect()
    }

    // a decode matvec's shapes, (rows, cols, x_rows), that make the op pick each build for `ty`: plain, unrolled (3+ rows)
    // and wide (4096+ rows unrolled), the long Q8_0/Q4_0 builds (4096+ cols; Q4_0's in pairs at an even block count),
    // and Q6_K's short one (512 cols or fewer)
    fn matvec_shapes(ty: BlockType) -> Vec<(usize, usize, usize)> {
        let mut shapes = vec![(320, 2048, 1), (320, 2048, 4), (4096, 2048, 4)];
        match ty {
            BlockType::Q8_0 => shapes.extend([(320, 4096, 1), (320, 4096, 4)]),
            BlockType::Q4_0 => shapes.extend([(320, 4096, 1), (320, 4128, 1), (320, 4096, 4)]),
            BlockType::Q6K => shapes.extend([(320, 512, 1), (320, 512, 4)]),
            _ => {}
        }
        shapes
    }

    // every decode matvec build (mat_vecs_*), each reached through the op at a shape that picks it, its residual rows on
    // and off, against the f64 product of the dequantized weights; the matrix-core verify matvec is left out
    #[test]
    fn every_decode_matvec_build_matches_its_reference() -> Result<()> {
        let Ok(context) = Context::new() else {
            return Ok(());
        };
        let mut picked = std::collections::BTreeSet::new();
        let mut total = 0;
        let mut differing = Vec::new();
        for ty in EVERY_BLOCK_TYPE {
            for (rows, cols, x_rows) in matvec_shapes(ty) {
                let [(weights, dense)] = test_matrices(&context, ty, rows, cols)?;
                let weights: Arc<dyn Bound> = weights;
                let build = context
                    .kernels
                    .mat_vec_build(ty, rows, cols, x_rows, 0)
                    .0
                    .name();
                picked.insert(build);
                let x = test_rows(x_rows, cols);
                for residual in [false, true] {
                    let xs = Arc::new(Buffer::with_f32(context.device(), &x)?);
                    let scratch = Arc::new(Buffer::new(
                        context.device(),
                        MatVec::scratch_bytes(x_rows, cols, residual),
                    )?);
                    let y = Arc::new(Buffer::new(context.device(), x_rows * rows * 4)?);
                    let op = MatVec {
                        ty,
                        weights: &weights,
                        rows,
                        cols,
                        x: &xs,
                        x_offset: 0,
                        y: &y,
                        y_offset: 0,
                        x_rows,
                        scratch: &scratch,
                        residual,
                        x_half: None,
                        y_half: None,
                    };
                    let name =
                        format!("{build} ({rows}x{cols}, {x_rows} rows, residual {residual})");
                    let (ran, off) = every_build([(name, ())], INT8_PROMPT_TOLERANCE, |_| {
                        context.submit(|r| r.mat_vec_routed(&op, false))?;
                        Ok(product_error(&dense, &x, &y.read_f32()?, (rows, cols), 1))
                    });
                    total += ran;
                    differing.extend(off);
                }
            }
        }
        let missed = unpicked("mat_vecs_", &picked);
        eprintln!("{} decode matvec builds over {total} runs", picked.len());
        assert!(missed.is_empty(), "builds no shape picked: {missed:?}");
        assert!(
            differing.is_empty(),
            "builds off their reference: {differing:#?}"
        );
        Ok(())
    }

    // GLU decode matvecs of each block type through the op at FFN shapes from narrow to wide (hidden 2048 to 5120),
    // for a variant search under the kit's recorder: run with VULKAN_KIT_RECORD set, then search the records
    #[test]
    #[ignore = "benchmark"]
    fn record_glu_matvec_shapes() -> Result<()> {
        const SHAPES: [(usize, usize); 4] =
            [(6144, 2048), (9728, 2560), (15360, 3840), (13824, 5120)];
        const TYPES: [BlockType; 3] = [BlockType::Q4_0, BlockType::Q4K, BlockType::IQ4XS];
        const DISPATCHES: usize = 64;
        let Ok(context) = Context::new() else {
            return Ok(());
        };
        for ty in TYPES {
            for (rows, cols) in SHAPES {
                let mut host = vec![0u8; len(ty, 2 * rows, cols)];
                finite_weights(ty, &mut host, 2 * rows, cols);
                let half = len(ty, rows, cols);
                let gate: Arc<dyn Bound> =
                    Arc::new(Buffer::with_bytes(context.device(), &host[..half])?);
                let up: Arc<dyn Bound> =
                    Arc::new(Buffer::with_bytes(context.device(), &host[half..])?);
                let xs = Arc::new(Buffer::with_f32(context.device(), &test_rows(1, cols))?);
                let scratch = Arc::new(Buffer::new(
                    context.device(),
                    MatVec::scratch_bytes(1, cols, false),
                )?);
                let y = Arc::new(Buffer::new(context.device(), rows * 4)?);
                let op = GluMatVec {
                    ty,
                    gate: &gate,
                    up: &up,
                    act: crate::MapOp::SiluMul,
                    scales: GLU_UNSCALED,
                    rows,
                    cols,
                    x: &xs,
                    x_offset: 0,
                    y: &y,
                    x_rows: 1,
                    scratch: &scratch,
                    residual: false,
                    half: None,
                };
                context.submit(|r| {
                    for _ in 0..DISPATCHES {
                        r.glu_mat_vec(&op)?;
                    }
                    Ok(())
                })?;
            }
        }
        context.device().synchronize()?;
        crate::kit::flush_recording();
        Ok(())
    }

    // every GLU decode matvec build (glu_mat_vecs_*), through the op: plain and unrolled (2+ rows), residual rows on and
    // off; Q8_0's int8-output builds (no residuals) also by the Q8_0 matvec that reads their blocks next, which must
    // give what it gives over the output quantized afresh, bit for bit
    #[test]
    fn every_glu_matvec_build_matches_its_reference() -> Result<()> {
        let Ok(context) = Context::new() else {
            return Ok(());
        };
        const SHAPE: (usize, usize) = (320, 2048);
        const NEXT_ROWS: usize = 64;
        let (rows, cols) = SHAPE;
        let mut picked = std::collections::BTreeSet::new();
        let mut total = 0;
        let mut differing = Vec::new();
        for ty in EVERY_BLOCK_TYPE {
            let [(gate, gate_dense), (up, up_dense)] = test_matrices(&context, ty, rows, cols)?;
            let [(next, _)] = test_matrices(&context, BlockType::Q8_0, NEXT_ROWS, rows)?;
            let [gate, up, next]: [Arc<dyn Bound>; 3] = [gate, up, next];
            for x_rows in [1, 4] {
                let x = test_rows(x_rows, cols);
                for residual in [false, true] {
                    let xs = Arc::new(Buffer::with_f32(context.device(), &x)?);
                    let scratch = Arc::new(Buffer::new(
                        context.device(),
                        MatVec::scratch_bytes(x_rows, cols, residual),
                    )?);
                    let y = Arc::new(Buffer::new(context.device(), x_rows * rows * 4)?);
                    let op = GluMatVec {
                        ty,
                        gate: &gate,
                        up: &up,
                        act: crate::MapOp::SiluMul,
                        scales: GLU_UNSCALED,
                        rows,
                        cols,
                        x: &xs,
                        x_offset: 0,
                        y: &y,
                        x_rows,
                        scratch: &scratch,
                        residual,
                        half: None,
                    };
                    let q8_out = glu_writes_q8(&op);
                    let build = context
                        .kernels
                        .glu_mat_vec_build(ty, x_rows >= GLU_MATVEC_UNROLL_ROWS, q8_out)
                        .name();
                    picked.insert(build);
                    let next_scratch = Arc::new(Buffer::new(
                        context.device(),
                        MatVec::scratch_bytes(x_rows, rows, false),
                    )?);
                    let next_y = Arc::new(Buffer::new(context.device(), x_rows * NEXT_ROWS * 4)?);
                    let name = format!("{build} ({x_rows} rows, residual {residual})");
                    let (ran, off) = every_build([(name, ())], INT8_PROMPT_TOLERANCE, |_| {
                        context.submit(|r| {
                            r.glu_mat_vec(&op)?;
                            if q8_out {
                                r.mat_vec_routed(
                                    &MatVec {
                                        ty: BlockType::Q8_0,
                                        weights: &next,
                                        rows: NEXT_ROWS,
                                        cols: rows,
                                        x: &y,
                                        x_offset: 0,
                                        y: &next_y,
                                        y_offset: 0,
                                        x_rows,
                                        scratch: &next_scratch,
                                        residual: false,
                                        x_half: None,
                                        y_half: None,
                                    },
                                    false,
                                )?;
                            }
                            Ok(())
                        })?;
                        let got = y.read_f32()?;
                        if q8_out {
                            let fresh = Arc::new(Buffer::with_f32(context.device(), &got)?);
                            let fresh_y =
                                Arc::new(Buffer::new(context.device(), x_rows * NEXT_ROWS * 4)?);
                            context.submit(|r| {
                                r.mat_vec_routed(
                                    &MatVec {
                                        ty: BlockType::Q8_0,
                                        weights: &next,
                                        rows: NEXT_ROWS,
                                        cols: rows,
                                        x: &fresh,
                                        x_offset: 0,
                                        y: &fresh_y,
                                        y_offset: 0,
                                        x_rows,
                                        scratch: &next_scratch,
                                        residual: false,
                                        x_half: None,
                                        y_half: None,
                                    },
                                    false,
                                )
                            })?;
                            if next_y.read()? != fresh_y.read()? {
                                return Err(Error::Invalid(
                                    "the next matvec reads other int8 blocks than the output's"
                                        .into(),
                                ));
                            }
                        }
                        Ok(glu_error(&gate_dense, &up_dense, &x, &got, SHAPE, 1))
                    });
                    total += ran;
                    differing.extend(off);
                }
            }
        }
        let missed = unpicked("glu_mat_vecs_", &picked);
        eprintln!("{} GLU matvec builds over {total} runs", picked.len());
        assert!(missed.is_empty(), "builds no run picked: {missed:?}");
        assert!(
            differing.is_empty(),
            "builds off their reference: {differing:#?}"
        );
        Ok(())
    }

    // mul_mvq_tc (register-fed int8 matrix cores) across split-K (uneven superblocks), unsplit, GLU, and fragment cache
    #[test]
    fn narrow_tc_split_k_and_glu_match_reference() -> Result<()> {
        assert_eq!(mvq_tc_splits(16, 6656, 328, MVQ_TC_KSPLIT), 2);
        assert_eq!(mvq_tc_splits(256, 4096, 492, MVQ_TC_KSPLIT), 1);
        assert_eq!(mvq_tc_splits(256, 4096, 492, MVQ_TC_KSPLIT_Q6K), 1);
        assert_eq!(mvq_tc_splits(16, 19968, 328, MVQ_TC_KSPLIT), 5);
        assert_eq!(mvq_tc_splits(128, 19968, 328, MVQ_TC_KSPLIT), 2);
        assert_eq!(mvq_tc_splits(328, 6656, 328, MVQ_TC_KSPLIT), 1);

        let Ok(context) = Context::new() else {
            return Ok(());
        };
        let Some(coop) = context.coop.as_ref() else {
            return Ok(());
        };
        const CHECK_STEP: usize = 7;
        let mut differing = Vec::new();
        for ty in EVERY_BLOCK_TYPE {
            if coop.mul_mvq_tc(ty).is_none() {
                continue;
            }
            // cols = 6656 (26 superblocks) exercises uneven superblock distribution across split-K subgroups
            for (rows, cols) in [(256usize, 6656usize), (256, 1024)] {
                let [(gate, gate_dense), (up, up_dense)] = test_matrices(&context, ty, rows, cols)?;
                let (gate, up): (Arc<dyn Bound>, Arc<dyn Bound>) = (gate, up);
                for x_rows in [MVQ_TC_MIN_ROWS, MATVEC_MAX_ROWS] {
                    let x = test_rows(x_rows, cols);
                    let xs = Arc::new(Buffer::with_f32(context.device(), &x)?);
                    let scratch = Arc::new(Buffer::new(
                        context.device(),
                        MatVec::scratch_bytes(x_rows, cols, false),
                    )?);
                    let y_plain = Arc::new(Buffer::new(context.device(), x_rows * rows * 4)?);
                    let y_glu = Arc::new(Buffer::new(context.device(), x_rows * rows * 4)?);
                    context.submit(|r| {
                        r.mat_vec(&MatVec {
                            ty,
                            weights: &gate,
                            rows,
                            cols,
                            x: &xs,
                            x_offset: 0,
                            y: &y_plain,
                            y_offset: 0,
                            x_rows,
                            scratch: &scratch,
                            residual: false,
                            x_half: None,
                            y_half: None,
                        })?;
                        // second call reuses cached fragment-order quantized activations of `xs`
                        r.glu_mat_vec(&GluMatVec {
                            ty,
                            gate: &gate,
                            up: &up,
                            act: crate::MapOp::SiluMul,
                            scales: GLU_UNSCALED,
                            rows,
                            cols,
                            x: &xs,
                            x_offset: 0,
                            y: &y_glu,
                            x_rows,
                            scratch: &scratch,
                            residual: false,
                            half: None,
                        })
                    })?;
                    let got_plain = y_plain.read_f32()?;
                    let err_plain =
                        product_error(&gate_dense, &x, &got_plain, (rows, cols), CHECK_STEP);
                    if err_plain > INT8_PROMPT_TOLERANCE {
                        differing
                            .push((format!("{ty:?} plain {rows}x{cols} n={x_rows}"), err_plain));
                    }
                    let got_glu = y_glu.read_f32()?;
                    let err_glu = glu_error(
                        &gate_dense,
                        &up_dense,
                        &x,
                        &got_glu,
                        (rows, cols),
                        CHECK_STEP,
                    );
                    if err_glu > INT8_PROMPT_TOLERANCE {
                        differing.push((format!("{ty:?} glu {rows}x{cols} n={x_rows}"), err_glu));
                    }
                }
            }
        }
        assert!(
            differing.is_empty(),
            "narrow tc builds off their reference: {differing:#?}"
        );
        Ok(())
    }

    // every matrix-core verify matvec build (mul_mvc, plain and fused GLU) the device holds, at the smallest matrix
    // that takes it (40M values) and its fewest and most rows, every 97th weight row checked
    #[test]
    fn every_verify_matvec_build_matches_its_reference() -> Result<()> {
        let Ok(context) = Context::new() else {
            return Ok(());
        };
        let Some(coop) = context.matmul_coop() else {
            return Ok(());
        };
        const SHAPE: (usize, usize) = (10240, 4096);
        const CHECK_STEP: usize = 97;
        let (rows, cols) = SHAPE;
        let mut total = 0;
        let mut differing = Vec::new();
        for ty in EVERY_BLOCK_TYPE {
            let (Some(plain), Some(fused)) = (coop.mul_mvc(ty, false), coop.mul_mvc(ty, true))
            else {
                continue;
            };
            let [(gate, gate_dense), (up, up_dense)] = test_matrices(&context, ty, rows, cols)?;
            let (gate, up): (Arc<dyn Bound>, Arc<dyn Bound>) = (gate, up);
            for x_rows in [MVC_MIN_ROWS, MATVEC_MAX_ROWS] {
                let x = test_rows(x_rows, cols);
                let xs = Arc::new(Buffer::with_f32(context.device(), &x)?);
                let scratch = Arc::new(Buffer::new(
                    context.device(),
                    MatVec::scratch_bytes(x_rows, cols, false).max(MVC_X_ROWS * cols * 2),
                )?);
                let y = Arc::new(Buffer::new(context.device(), x_rows * rows * 4)?);
                let op = MatVec {
                    ty,
                    weights: &gate,
                    rows,
                    cols,
                    x: &xs,
                    x_offset: 0,
                    y: &y,
                    y_offset: 0,
                    x_rows,
                    scratch: &scratch,
                    residual: false,
                    x_half: None,
                    y_half: None,
                };
                let builds = [
                    (format!("{} ({x_rows} rows)", plain.name()), false),
                    (format!("{} glu ({x_rows} rows)", fused.name()), true),
                ];
                let (ran, off) = every_build(builds, CM2_PROMPT_TOLERANCE, |&glu| {
                    let mut taken = false;
                    context.submit(|r| {
                        let glu = glu.then_some((&up, crate::MapOp::SiluMul, GLU_UNSCALED));
                        taken = r.mat_vec_mvc(&op, glu)?;
                        Ok(())
                    })?;
                    if !taken {
                        return Err(Error::Invalid("the op passed the shape over".into()));
                    }
                    let got = y.read_f32()?;
                    Ok(if glu {
                        glu_error(&gate_dense, &up_dense, &x, &got, SHAPE, CHECK_STEP)
                    } else {
                        product_error(&gate_dense, &x, &got, SHAPE, CHECK_STEP)
                    })
                });
                total += ran;
                differing.extend(off);
                // a bf16 y is the f32 sums rounded to nearest even, bit for bit
                let y16 = Arc::new(Buffer::new(context.device(), x_rows * rows * 2)?);
                for glu in [false, true] {
                    let glu = glu.then_some((&up, crate::MapOp::SiluMul, GLU_UNSCALED));
                    let narrow = MatVec {
                        y: &y16,
                        y_half: Some(Half::Bf16),
                        ..op
                    };
                    context.submit(|r| {
                        r.mat_vec_mvc(&op, glu)?;
                        r.mat_vec_mvc(&narrow, glu)?;
                        Ok(())
                    })?;
                    let want: Vec<u16> = y
                        .read_f32()?
                        .iter()
                        .map(|&v| half::bf16::from_f32(v).to_bits())
                        .collect();
                    let got: Vec<u16> = y16
                        .read()?
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&b| u16::from_le_bytes(b))
                        .collect();
                    assert_eq!(
                        got,
                        want,
                        "{ty:?} {x_rows} rows glu {}: bf16 y",
                        glu.is_some()
                    );
                }
            }
        }
        eprintln!("{total} verify matvec runs");
        assert!(
            differing.is_empty(),
            "builds off their reference: {differing:#?}"
        );
        Ok(())
    }

    // every expert decode matvec build (moe_mat_vecs_*, cache-only and split over a host stack), through the op: a
    // token's routes over one activation row (a skipped one zeroed) and a row a route; the split one copies the host
    // experts it reads into the cache slots its `dst` names
    #[test]
    fn every_expert_matvec_build_matches_its_reference() -> Result<()> {
        use crate::ops::{MOE_SKIP_ROUTE, MoeHostStack, MoeMatVec};
        let Ok(context) = Context::new() else {
            return Ok(());
        };
        const SHAPE: (usize, usize) = (320, 2048);
        const CACHED: usize = 6;
        const HOSTED: usize = 4;
        const SKIP: u32 = MOE_SKIP_ROUTE;
        let (rows, cols) = SHAPE;
        let base = CACHED as u32;
        // (ids, x_div, dst: each route's cache slot to copy its host expert into, for the split build)
        let cases: [(Vec<u32>, usize, Option<Vec<u32>>); 3] = [
            (vec![3, 0, 5, 1, SKIP, 2, 4, 3], 8, None),
            (vec![2, 2, 5, 0], 1, None),
            (
                vec![1, base + 2, 4, base, base + 3, SKIP, 0, base + 1],
                8,
                Some(vec![SKIP, 3, SKIP, SKIP, 5, SKIP, SKIP, SKIP]),
            ),
        ];
        let mut picked = std::collections::BTreeSet::new();
        let mut total = 0;
        let mut differing = Vec::new();
        for ty in EVERY_BLOCK_TYPE {
            let expert_bytes = len(ty, rows, cols);
            let [(cache, cache_dense)] = test_matrices(&context, ty, CACHED * rows, cols)?;
            let [(host, host_dense)] = test_matrices(&context, ty, HOSTED * rows, cols)?;
            let hosted = host.read()?;
            let host: Arc<dyn Bound> = host;
            for (ids, x_div, dst) in &cases {
                let slots = ids.len();
                let x_rows = slots.div_ceil(*x_div);
                let x = test_rows(x_rows, cols);
                let xs = Arc::new(Buffer::with_f32(context.device(), &x)?);
                let id_buffer = Arc::new(Buffer::with_bytes(context.device(), &u32_bytes(ids))?);
                let scratch = Arc::new(Buffer::new(
                    context.device(),
                    MatVec::scratch_bytes(x_rows, cols, false),
                )?);
                let routing = Arc::new(Buffer::new(
                    context.device(),
                    MoeMatVec::routing_bytes(slots, CACHED),
                )?);
                let y = Arc::new(Buffer::new(context.device(), slots * rows * 4)?);
                // the cache as a copy, so a split run's copies leave the next case's experts as they were
                let cache_copy = Arc::new(Buffer::with_bytes(context.device(), &cache.read()?)?);
                let cache_bound: Arc<dyn Bound> = cache_copy.clone();
                let dst_buffer = dst
                    .as_ref()
                    .map(|dst| Buffer::with_bytes(context.device(), &u32_bytes(dst)).map(Arc::new))
                    .transpose()?;
                let op = MoeMatVec {
                    ty,
                    weights: &cache_bound,
                    experts: CACHED,
                    rows,
                    cols,
                    slots,
                    x_div: *x_div,
                    x: (&xs, 0),
                    ids: (&id_buffer, 0),
                    y: &y,
                    scratch: &scratch,
                    routing: &routing,
                    skips: true,
                    keep: false,
                    host: dst_buffer.as_ref().map(|dst| MoeHostStack {
                        weights: &host,
                        experts: HOSTED,
                        base: CACHED,
                        dst,
                    }),
                    x_half: None,
                };
                let build = match op.host {
                    Some(_) => context.kernels.moe_mat_vecs_split(ty),
                    None => context.kernels.moe_mat_vecs(ty),
                }
                .name();
                picked.insert(build);
                let name = format!("{build} ({slots} routes, {x_div} a row)");
                let (ran, off) = every_build([(name, ())], INT8_PROMPT_TOLERANCE, |_| {
                    context.submit(|r| r.moe_mat_vec(&op))?;
                    let got = y.read_f32()?;
                    let mut worst = 0f64;
                    for (route, &id) in ids.iter().enumerate() {
                        let out = &got[route * rows..][..rows];
                        let xm = &x[route / x_div * cols..][..cols];
                        let expert = match id {
                            SKIP => {
                                if out.iter().any(|&v| v != 0.0) {
                                    return Err(Error::Invalid(format!(
                                        "skipped route {route} written"
                                    )));
                                }
                                continue;
                            }
                            id if id < base => &cache_dense[id as usize * rows * cols..],
                            id => &host_dense[(id - base) as usize * rows * cols..],
                        };
                        worst = worst.max(product_error(expert, xm, out, SHAPE, 1));
                    }
                    if let Some(dst) = dst {
                        let cached = cache_copy.read()?;
                        for (route, &slot) in dst.iter().enumerate().filter(|(_, s)| **s != SKIP) {
                            let expert = (ids[route] - base) as usize;
                            if cached[slot as usize * expert_bytes..][..expert_bytes]
                                != hosted[expert * expert_bytes..][..expert_bytes]
                            {
                                return Err(Error::Invalid(format!(
                                    "host expert {expert} not copied into slot {slot}"
                                )));
                            }
                        }
                    }
                    Ok(worst)
                });
                total += ran;
                differing.extend(off);
            }
        }
        let missed = unpicked("moe_mat_vecs_", &picked);
        eprintln!("{} expert matvec builds over {total} runs", picked.len());
        assert!(missed.is_empty(), "builds no run picked: {missed:?}");
        assert!(
            differing.is_empty(),
            "builds off their reference: {differing:#?}"
        );
        Ok(())
    }

    // an E4M3 byte's value (sign bit clear)
    fn e4m3(byte: u8) -> f32 {
        let (e, m) = (i32::from(byte >> 3 & 0xf), f32::from(byte & 7));
        if e == 0 {
            m / 8.0 * 2f32.powi(-6)
        } else {
            (1.0 + m / 8.0) * 2f32.powi(e - 7)
        }
    }

    // a quantized cache row's values as stored (the op attends in the rotated space; its caller rotates the query in and
    // the output out), from kv_quant's format: 2..8 bits a value on a midpoint grid of each 32-value group's f16
    // scale, or NVFP4 (E2M1 codes, an E4M3 scale a 16)
    fn quant_row_values(row: &[u8], head: usize, bits: u32) -> Vec<f32> {
        if bits == ops::NVFP4_BITS {
            const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
            return (0..head)
                .map(|i| {
                    let code = row[i / 2] >> (4 * (i % 2)) & 0xf;
                    let v = E2M1[usize::from(code & 7)] * e4m3(row[head / 2 + i / 16]);
                    if code & 8 != 0 { -v } else { v }
                })
                .collect();
        }
        let bits = bits as usize;
        let mid = (1u32 << (bits - 1)) as f32;
        let data = head * bits / 8;
        let mut values = Vec::with_capacity(head);
        for g in 0..head / 32 {
            let scale =
                half::f16::from_le_bytes([row[data + 2 * g], row[data + 2 * g + 1]]).to_f32();
            values.extend((0..32).map(|i| {
                let at = g * 32 * bits + i * bits;
                let code = (at..at + bits)
                    .map(|b| u32::from(row[b / 8] >> (b % 8) & 1) << (b - at))
                    .sum::<u32>() as f32;
                (code + 0.5 - mid) / mid * scale
            }));
        }
        values
    }

    // a paged cache of `blocks` blocks filled on the host in the layout its shape reads, and the values its every
    // (block, kv head, position) row holds: vLLM's f32 and f16 layouts (keys x-interleaved), or quantized rows
    fn test_cache(
        context: &Arc<Context>,
        shape: &ops::CacheShape,
        blocks: usize,
        bits: Option<u32>,
        keys: bool,
    ) -> Result<(Arc<Buffer>, Vec<f32>)> {
        let (kv, head, block) = (shape.kv_heads, shape.head_size, shape.block_size);
        let rows = blocks * kv * block;
        let mut state = if keys {
            0x9e37_79b9_7f4a_7c15u64
        } else {
            0x2545_f491_4f6c_dd1d
        };
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let Some(bits) = bits else {
            let values: Vec<f32> = (0..rows * head)
                .map(|_| {
                    let v = (next() % 2001) as f32 / 1000.0 - 1.0;
                    if shape.f16 {
                        half::f16::from_f32(v).to_f32()
                    } else {
                        v
                    }
                })
                .collect();
            let x = shape.x;
            let mut cache = vec![0f32; rows * head];
            for (r, row) in values.chunks(head).enumerate() {
                let (bk, pos) = (r / block, r % block);
                for (d, &v) in row.iter().enumerate() {
                    // keys (blocks, kv, head / x, block, x), values (blocks, kv, head, block)
                    let at = if keys {
                        ((bk * head / x + d / x) * block + pos) * x + d % x
                    } else {
                        (bk * head + d) * block + pos
                    };
                    cache[at] = v;
                }
            }
            let bytes: Vec<u8> = if shape.f16 {
                cache
                    .iter()
                    .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                    .collect()
            } else {
                cache.iter().flat_map(|v| v.to_le_bytes()).collect()
            };
            return Ok((
                Arc::new(Buffer::with_bytes(context.device(), &bytes)?),
                values,
            ));
        };
        let nvfp4 = bits == ops::NVFP4_BITS;
        let row_bytes = if nvfp4 {
            head / 2 + head / 16
        } else {
            head * bits as usize / 8 + head / 16
        };
        let mut bytes = vec![0u8; rows * row_bytes];
        let mut values = Vec::with_capacity(rows * head);
        for row in bytes.chunks_mut(row_bytes) {
            row.iter_mut().for_each(|b| *b = next() as u8);
            if nvfp4 {
                // scales of 2^-5 to 2^-2, values within 1.5 as the other caches' are
                row[head / 2..]
                    .iter_mut()
                    .for_each(|b| *b = (2 + (*b % 4)) << 3 | (*b >> 5));
            } else {
                let data = head * bits as usize / 8;
                for g in 0..head / 32 {
                    let scale = half::f16::from_f32(0.25 + (next() % 1000) as f32 / 1000.0);
                    row[data + 2 * g..][..2].copy_from_slice(&scale.to_le_bytes());
                }
            }
            values.extend(quant_row_values(row, head, bits));
        }
        Ok((
            Arc::new(Buffer::with_bytes(context.device(), &bytes)?),
            values,
        ))
    }

    // a softcap that bends the test caches' scaled scores (within ~0.5) by a tenth: Gemma's 50 would leave them be
    const TEST_SOFTCAP: f32 = 0.5;

    // the worst error of an attention row's `got` against its f64 softmax over `rows` (key, value), each scaled score
    // capped by `softcap` where given, as a share of the weighted absolute values it sums (NaN as infinite)
    fn attention_error(
        q: &[f32],
        scale: f32,
        softcap: Option<f32>,
        rows: &[(&[f32], &[f32])],
        got: &[f32],
    ) -> f64 {
        let cap = |s: f64| softcap.map_or(s, |c| f64::from(c) * (s / f64::from(c)).tanh());
        let scores: Vec<f64> = rows
            .iter()
            .map(|(k, _)| cap(f64::from(scale) * dot(k, q).0))
            .collect();
        let top = scores.iter().copied().fold(f64::MIN, f64::max);
        let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
        let sum: f64 = weights.iter().sum();
        let mut worst = 0f64;
        for (d, &g) in got.iter().enumerate() {
            let (want, mass) =
                weights
                    .iter()
                    .zip(rows)
                    .fold((0f64, 0f64), |(acc, m), (w, (_, v))| {
                        let x = w / sum * f64::from(v[d]);
                        (acc + x, m + x.abs())
                    });
            let error = (f64::from(g) - want).abs() / mass.max(1e-3);
            worst = if error.is_nan() {
                f64::INFINITY
            } else {
                worst.max(error)
            };
        }
        worst
    }

    // every paged decode build the op picks (paged_decode_*), over caches written on the host (f32, f16, 2..8-bit
    // rotated and NVFP4 rows) and an f64 reference of their values: head sizes 64 to 512, one to 16 query heads a kv
    // head, the stream and quant_rows builds at each positions-a-workgroup, whole contexts and windows
    #[test]
    fn every_decode_attention_build_matches_its_reference() -> Result<()> {
        let Ok(context) = Context::new() else {
            return Ok(());
        };
        const BLOCK: usize = 32;
        const KV_HEADS: usize = 2;
        const LENS: [usize; 2] = [300, 37];
        // up to 3e-6 on the 3090, a 512-wide build (query and tiles staged as f16 to fit its shared memory) 2e-4; a break
        // probe (twice the scale) 0.13+
        const TOLERANCE: f64 = 1e-4;
        const F16_STAGED_TOLERANCE: f64 = 5e-4;
        let max_context = LENS[0];
        let max_blocks = max_context.div_ceil(BLOCK);
        let blocks = LENS.len() * max_blocks;
        // each sequence's blocks scattered: sequence s's block b at (b * 7 + s) % blocks
        let table: Vec<u32> = (0..LENS.len())
            .flat_map(|s| (0..max_blocks).map(move |b| ((b * 7 + s) % blocks) as u32))
            .collect();
        let tables = Arc::new(Buffer::with_bytes(context.device(), &u32_bytes(&table))?);
        let lens: Vec<u32> = LENS.iter().map(|&l| l as u32).collect();
        let lens = Arc::new(Buffer::with_bytes(context.device(), &u32_bytes(&lens))?);
        let caches: [(bool, Option<(u32, u32)>); 6] = [
            (false, None),
            (true, None),
            (true, Some((8, 8))),
            (true, Some((4, 4))),
            (true, Some((3, 5))),
            (true, Some((ops::NVFP4_BITS, ops::NVFP4_BITS))),
        ];
        let mut picked = std::collections::BTreeSet::new();
        let mut total = 0;
        let mut differing = Vec::new();
        for (f16, quant) in caches {
            for head in [64, 80, 128, 192, 256, 512] {
                let scale = 1.0 / (head as f32).sqrt();
                let shape = ops::CacheShape {
                    kv_heads: KV_HEADS,
                    head_size: head,
                    block_size: BLOCK,
                    x: if f16 { 8 } else { 4 },
                    f16,
                    quant,
                };
                let (kc, keys) = test_cache(&context, &shape, blocks, quant.map(|q| q.0), true)?;
                let (vc, values) = test_cache(&context, &shape, blocks, quant.map(|q| q.1), false)?;
                for group in [1, 4, 8, 9, 16] {
                    let heads = group * KV_HEADS;
                    let qv: Vec<f32> = (0..LENS.len() * heads * head)
                        .map(|i| ((i * 13 % 97) as f32 - 48.0) / 48.0)
                        .collect();
                    let q = Arc::new(Buffer::with_f32(context.device(), &qv)?);
                    let partials = Arc::new(Buffer::new(
                        context.device(),
                        crate::PagedDecode::partials_bytes(
                            &context,
                            LENS.len(),
                            heads,
                            head,
                            max_context,
                        ),
                    )?);
                    let out = Arc::new(Buffer::new(
                        context.device(),
                        LENS.len() * heads * head * 4,
                    )?);
                    for (window, softcap) in
                        [(None, None), (Some(100), None), (None, Some(TEST_SOFTCAP))]
                    {
                        for chunk in [None, Some(16), Some(32), Some(64), Some(128)] {
                            let op = crate::PagedDecode {
                                sinks: None,
                                shape,
                                window,
                                seqs: LENS.len(),
                                heads,
                                max_blocks,
                                max_context,
                                scale,
                                q: (&q, 0),
                                key_cache: &kc,
                                value_cache: &vc,
                                block_tables: (&tables, 0),
                                context_lens: (&lens, 0),
                                partials: &partials,
                                out: &out,
                                half: None,
                                softcap,
                            };
                            let mut build = "";
                            let run = context.submit(|r| {
                                build = r.decode_plan(&op, chunk).pipeline.map_or("", |p| p.name());
                                r.paged_decode_at(&op, chunk, None)
                            });
                            // what no build of the shape takes: an override, another cache than the f16 one a load
                            // keeps, or query heads that split unevenly
                            if let Err(err) = run {
                                if chunk.is_none() && f16 && quant.is_none() && group != 9 {
                                    return Err(err);
                                }
                                continue;
                            }
                            picked.insert(build);
                            total += 1;
                            let got = out.read_f32()?;
                            let mut worst = 0f64;
                            for (seq, &len) in LENS.iter().enumerate() {
                                let first = window.map_or(0, |w| len.saturating_sub(w));
                                for h in 0..heads {
                                    let kvh = h / group;
                                    let qh = &qv[(seq * heads + h) * head..][..head];
                                    let at = |p: usize| {
                                        let bk = table[seq * max_blocks + p / BLOCK] as usize;
                                        ((bk * KV_HEADS + kvh) * BLOCK + p % BLOCK) * head
                                    };
                                    let rows: Vec<_> = (first..len)
                                        .map(|p| (&keys[at(p)..][..head], &values[at(p)..][..head]))
                                        .collect();
                                    let got = &got[(seq * heads + h) * head..][..head];
                                    worst =
                                        worst.max(attention_error(qh, scale, softcap, &rows, got));
                                }
                            }
                            let tolerance = if head == 512 {
                                F16_STAGED_TOLERANCE
                            } else {
                                TOLERANCE
                            };
                            if worst > tolerance {
                                differing.push(format!(
                                    "{build} (f16 {f16}, quant {quant:?}, head {head}, group {group}, window \
                                     {window:?}, softcap {softcap:?}, chunk {chunk:?}): error {worst:.3e}"
                                ));
                            }
                        }
                    }
                }
            }
        }
        // not a decode build: it combines every decode's chunks
        picked.insert(context.kernels.paged_decode_reduce.name());
        let missed = unpicked("paged_decode_", &picked);
        eprintln!(
            "{} decode attention builds over {total} runs",
            picked.len() - 1
        );
        assert!(missed.is_empty(), "builds no shape picked: {missed:?}");
        assert!(
            differing.is_empty(),
            "builds off their reference: {differing:#?}"
        );
        Ok(())
    }

    // every paged prompt attention build (the cm2, KHR matrix-core and scalar families), under the default context and
    // one with matrix cores off: 72 causal (or bidirectional) rows ending a 300-position context over caches written on
    // the host (f32, f16, 2..8-bit rotated and NVFP4 rows), head sizes 64 to 512, one to 16 query heads a kv head,
    // windows; each run again over the same queries as bf16 or f16 (alternating), its output the f32 one's rounded, bit
    // for bit
    #[test]
    fn every_prompt_attention_build_matches_its_reference() -> Result<()> {
        const BLOCK: usize = 32;
        const KV_HEADS: usize = 2;
        const ROWS: usize = 72;
        const CONTEXT: usize = 300;
        // every 9th row and the last checked: each workgroup's rows meet one
        const CHECK_STEP: usize = 9;
        // up to 2e-4 on the 3090 (the matrix-core builds' f16 tiles), a break probe (twice the scale) 0.078+
        const TOLERANCE: f64 = 5e-4;
        let max_blocks = CONTEXT.div_ceil(BLOCK);
        let table: Vec<u32> = (0..max_blocks)
            .map(|b| ((b * 7 + 3) % max_blocks) as u32)
            .collect();
        let caches: [(bool, Option<(u32, u32)>); 6] = [
            (false, None),
            (true, None),
            (true, Some((8, 8))),
            (true, Some((4, 4))),
            (true, Some((3, 5))),
            (true, Some((ops::NVFP4_BITS, ops::NVFP4_BITS))),
        ];
        let mut builds = std::collections::BTreeSet::new();
        let mut picked = std::collections::BTreeSet::new();
        let mut total = 0;
        let mut differing = Vec::new();
        for mode in [crate::MatrixCores::Default, crate::MatrixCores::Off] {
            let Ok(context) = Context::with_matrix_cores(mode) else {
                return Ok(());
            };
            builds.extend(
                Kernels::NAMES
                    .iter()
                    .copied()
                    .filter(|n| n.starts_with("paged_prefill")),
            );
            if let Some(coop) = context.coop.as_deref() {
                builds.extend(coop.paged_prefill.iter().map(Pipeline::name));
                // the cm2 set's third and fourth builds are QSA's gathered rows
                if let Some(cm2) = &coop.paged_prefill_cm2 {
                    builds.extend(
                        cm2.iter()
                            .enumerate()
                            .filter(|(i, _)| ![2, 3].contains(i))
                            .map(|(_, p)| p.name()),
                    );
                }
            }
            let tables = Arc::new(Buffer::with_bytes(context.device(), &u32_bytes(&table))?);
            for (f16, quant) in caches {
                for head in [64, 128, 256, 512] {
                    let scale = 1.0 / (head as f32).sqrt();
                    let shape = ops::CacheShape {
                        kv_heads: KV_HEADS,
                        head_size: head,
                        block_size: BLOCK,
                        x: if f16 { 8 } else { 4 },
                        f16,
                        quant,
                    };
                    let (kc, keys) =
                        test_cache(&context, &shape, max_blocks, quant.map(|q| q.0), true)?;
                    let (vc, values) =
                        test_cache(&context, &shape, max_blocks, quant.map(|q| q.1), false)?;
                    for group in [1, 4, 8, 16] {
                        let heads = group * KV_HEADS;
                        // multiples of 1/64 within 0.75: exact in bf16 and f16 alike
                        let qv: Vec<f32> = (0..ROWS * heads * head)
                            .map(|i| ((i * 13 % 97) as f32 - 48.0) / 64.0)
                            .collect();
                        let q = Arc::new(Buffer::with_f32(context.device(), &qv)?);
                        let q16: [Arc<Buffer>; 2] = [Half::Bf16, Half::F16]
                            .map(|half| {
                                let bytes: Vec<u8> = qv
                                    .iter()
                                    .flat_map(|&v| to_half(v, half).0.to_le_bytes())
                                    .collect();
                                Buffer::with_bytes(context.device(), &bytes).map(Arc::new)
                            })
                            .into_iter()
                            .collect::<Result<Vec<_>>>()?
                            .try_into()
                            .ok()
                            .expect("two queries");
                        let partials = Arc::new(Buffer::new(
                            context.device(),
                            crate::PagedPrefill::partials_bytes(ROWS, heads, head, CONTEXT),
                        )?);
                        let count = ROWS * heads * head;
                        let out = Arc::new(Buffer::new(context.device(), count * 4)?);
                        let out16 = Arc::new(Buffer::new(context.device(), count * 2)?);
                        for (window, softcap, bidirectional) in [
                            (None, None, false),
                            (Some(100), None, false),
                            (None, Some(TEST_SOFTCAP), false),
                            (None, None, true),
                        ] {
                            let op = crate::PagedPrefill {
                                shape,
                                window,
                                rows: ROWS,
                                heads,
                                context: CONTEXT,
                                scale,
                                q: (&q, 0),
                                key_cache: &kc,
                                value_cache: &vc,
                                block_table: (&tables, 0),
                                partials: &partials,
                                out: (&out, 0),
                                keep: None,
                                half: None,
                                sinks: None,
                                softcap,
                                bidirectional,
                                head_major: false,
                            };
                            // the op's build, then a KHR matrix-core one in place of a cm2 one (other GPUs take it)
                            let khr = context.submit(|r| {
                                let cm2 = context
                                    .coop
                                    .as_deref()
                                    .and_then(|coop| coop.paged_prefill_cm2(shape, false));
                                Ok(cm2
                                    .and(r.prefill_cm(shape, group, softcap.is_some()))
                                    .map(|(p, rows)| (p.name(), rows)))
                            })?;
                            // the recorder's borrow ends with the submit: the build again by name
                            let khr = khr.and_then(|(name, rows)| {
                                let coop = context.coop.as_deref()?;
                                let build = coop.paged_prefill.iter().find(|p| p.name() == name)?;
                                Some((build, rows))
                            });
                            for variant in [None].into_iter().chain(khr.map(Some)) {
                                let mut build = "";
                                let run = context.submit(|r| {
                                    build = r
                                        .prefill_build(shape, group, variant, softcap.is_some())
                                        .0
                                        .name();
                                    r.paged_prefill_on(&op, variant)
                                });
                                // a shape no build of this context takes
                                if run.is_err() {
                                    continue;
                                }
                                picked.insert(build);
                                total += 1;
                                let got = out.read_f32()?;
                                let mut worst = 0f64;
                                for r in (0..ROWS).step_by(CHECK_STEP).chain([ROWS - 1]) {
                                    let len = if bidirectional {
                                        CONTEXT
                                    } else {
                                        CONTEXT - ROWS + r + 1
                                    };
                                    let first = window.map_or(0, |w| len.saturating_sub(w));
                                    for h in 0..heads {
                                        let kvh = h / group;
                                        let at = |p: usize| {
                                            let bk = table[p / BLOCK] as usize;
                                            ((bk * KV_HEADS + kvh) * BLOCK + p % BLOCK) * head
                                        };
                                        let rows: Vec<_> = (first..len)
                                            .map(|p| {
                                                (&keys[at(p)..][..head], &values[at(p)..][..head])
                                            })
                                            .collect();
                                        let at = (r * heads + h) * head;
                                        worst = worst.max(attention_error(
                                            &qv[at..][..head],
                                            scale,
                                            softcap,
                                            &rows,
                                            &got[at..][..head],
                                        ));
                                    }
                                }
                                if worst > TOLERANCE {
                                    differing.push(format!(
                                    "{build} (f16 {f16}, quant {quant:?}, head {head}, group {group}, window \
                                     {window:?}, softcap {softcap:?}, bidirectional {bidirectional}): error {worst:.3e}"
                                ));
                                }
                                let (half, q16) = if total % 2 == 0 {
                                    (Half::Bf16, &q16[0])
                                } else {
                                    (Half::F16, &q16[1])
                                };
                                let op16 = crate::PagedPrefill {
                                    q: (q16, 0),
                                    out: (&out16, 0),
                                    half: Some(half),
                                    ..op
                                };
                                context.submit(|r| r.paged_prefill_on(&op16, variant))?;
                                let mut narrow = vec![0u8; count * 2];
                                out16.read_into(&mut narrow)?;
                                if let Some(i) =
                                    narrow.as_chunks::<2>().0.iter().zip(&got).position(
                                        |(h, &w)| u16::from_le_bytes(*h) != to_half(w, half).0,
                                    )
                                {
                                    differing.push(format!(
                                        "{build} {half:?} (f16 {f16}, quant {quant:?}, head {head}, group {group}, \
                                         window {window:?}, softcap {softcap:?}, bidirectional {bidirectional}): value {i} not \
                                         the f32 output rounded"
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
        let missed: Vec<_> = builds.difference(&picked).collect();
        eprintln!("{} prompt attention builds over {total} runs", picked.len());
        assert!(missed.is_empty(), "builds no shape picked: {missed:?}");
        assert!(
            differing.is_empty(),
            "builds off their reference: {differing:#?}"
        );
        Ok(())
    }

    // Qwen4's 2K-prompt expert matmuls (256 experts, 16384 routes, uneven) on the cm2 builds: their f16 sums as shipped
    // against the same sources summing in f32 (`F32_ACC`, as the dense builds do), the four tile widths a repetition,
    // alternated and checked
    #[test]
    #[ignore = "benchmark"]
    fn compare_expert_cm2_sums() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        let bench = crate::kit::Bench::new(context.device())?;
        let routes: Vec<usize> = (0..256).map(|e| 16 + e * 37 % 97).collect();
        for (ty, stem, shape) in [
            (BlockType::Q4K, "q4_k", (512, 2048)),
            (BlockType::Q6K, "q6_k", (2048, 512)),
        ] {
            let Some(shipped) = context.coop.as_deref().and_then(|c| c.moe_mm_cm2(ty)) else {
                eprintln!("skipping: no cm2 expert builds");
                return Ok(());
            };
            let f32_sums = ["n16", "n32", "n64", "n128"]
                .iter()
                .map(|width| {
                    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                        .join(format!("shaders/moe_mm_cm2_{stem}_{width}.comp"));
                    let spirv = crate::kit::compile_for(
                        &source,
                        &[("F32_ACC", "")],
                        crate::kit::Target::Vulkan13,
                    )?;
                    bench.pipeline(
                        spirv,
                        MOE_CM2_BINDINGS,
                        MOE_CM2_PUSH_BYTES,
                        format!("{stem} {width} f32 sums"),
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let subject = ExpertMatmul::new(&context, ExpertFamily::Cm2, ty, shape, &routes)?;
            let run = |raw: &crate::kit::Recorder<'_>, builds: &[&Pipeline]| {
                let r = context.wrap(raw);
                builds
                    .iter()
                    .try_for_each(|p| subject.dispatch(&r, p, false))
            };
            let check = || subject.check().map(|(_, error)| error);
            let f16: Vec<&Pipeline> = shipped.iter().collect();
            let f32: Vec<&Pipeline> = f32_sums.iter().map(|p| &**p).collect();
            let mut variants = [
                crate::kit::Variant::new("f16 sums (shipped)", |r, _| run(r, &f16)).checked(check),
                crate::kit::Variant::new("f32 sums", |r, _| run(r, &f32)).checked(check),
            ];
            let comparison = bench.compare(
                &mut variants,
                &crate::kit::Compare {
                    tolerance: F16_SUM_TOLERANCE,
                    ..Default::default()
                },
            )?;
            println!(
                "{ty:?} {shape:?} (rows, cols), {} routes:\n{comparison}",
                subject.slots
            );
        }
        Ok(())
    }

    // Qwen4's dense prompt matmuls (2K prompt) through `diagnose`, each family's shipped build: Q8_0 attention and
    // shared-expert shapes, run by hand to read a limiter before editing a build
    #[test]
    #[ignore = "benchmark"]
    fn diagnose_prompt_matmuls() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        let bench = crate::kit::Bench::new(context.device())?;
        for family in [PromptFamily::Int8, PromptFamily::Cm2] {
            if !PromptMatmul::available(&context, family) {
                continue;
            }
            for shape in [(2048, 4096, 2048), (8192, 2048, 2048), (512, 2048, 2048)] {
                let subject = PromptMatmul::new(&context, family, BlockType::Q8_0, shape)?;
                let source = subject.source();
                let constants = subject.constants();
                let diagnosis = bench.diagnose(
                    &subject.subject(&source, &[], &constants),
                    |r, pipeline, i| subject.dispatch(r, pipeline, i, subject.cols),
                )?;
                println!(
                    "{family:?} Q8_0 {shape:?} (rows, cols, tokens):\n{diagnosis}\n  check {:.2e}",
                    subject.check()?
                );
            }
        }
        Ok(())
    }

    // the int8 and cm2 families against each other at Qwen4's 2K-prompt Q8_0 and Q5_K shapes, alternated and checked: the
    // question #1261 answered by hand, one call
    #[test]
    #[ignore = "benchmark"]
    fn compare_prompt_matmul_families() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        if ![PromptFamily::Cm2, PromptFamily::Int8]
            .iter()
            .all(|&f| PromptMatmul::available(&context, f))
        {
            eprintln!("skipping: needs both families");
            return Ok(());
        }
        let bench = crate::kit::Bench::new(context.device())?;
        for (ty, shape) in [
            (BlockType::Q8_0, (2048, 4096, 2048)),
            (BlockType::Q8_0, (8192, 2048, 2048)),
            (BlockType::Q8_0, (512, 2048, 2048)),
            (BlockType::Q5K, (8192, 2048, 2048)),
            (BlockType::Q5K, (4096, 2048, 2048)),
        ] {
            let int8 = PromptMatmul::new(&context, PromptFamily::Int8, ty, shape)?;
            let cm2 = PromptMatmul::new(&context, PromptFamily::Cm2, ty, shape)?;
            let (int8_build, cm2_build) = (int8.shipped(&bench)?, cm2.shipped(&bench)?);
            let mut variants = [
                crate::kit::Variant::new("int8", |r, i| {
                    int8.dispatch(r, &int8_build, i, int8.cols)
                })
                .checked(|| int8.check()),
                crate::kit::Variant::new("cm2", |r, i| cm2.dispatch(r, &cm2_build, i, cm2.cols))
                    .checked(|| cm2.check()),
            ];
            let comparison = bench.compare(
                &mut variants,
                &crate::kit::Compare {
                    tolerance: INT8_PROMPT_TOLERANCE,
                    ..Default::default()
                },
            )?;
            println!("{ty:?} {shape:?} (rows, cols, tokens):\n{comparison}");
        }
        Ok(())
    }

    // every built shader within the device's shared memory, not only those a test or model creates; past the reported
    // limit only by name, up to RDNA3's 64 KB (NVIDIA's driver runs a workgroup up to the SM's ~99 KB)
    #[test]
    fn every_shader_fits_the_device_shared_memory() -> Result<()> {
        const RDNA3_SHARED: u64 = 64 << 10;
        // int8 matmuls: Q8_0's separate raw-word tile (faster than sharing it), the dense offset types' min tiles (9 KB)
        const PAST_REPORTED: &[&str] = &[
            "mul_mmq_cm_q8_0",
            "moe_mmq_cm_q8_0",
            "mul_mmq_cm_q4_0",
            "mul_mmq_cm_q4_1",
            "mul_mmq_cm_q4_k",
            "mul_mmq_cm_q5_0",
            "mul_mmq_cm_q5_1",
            "mul_mmq_cm_q5_k",
        ];
        let Some(context) = context() else {
            return Ok(());
        };
        let mut over = Vec::new();
        for &(spirv, path) in crate::shaders::SOURCES {
            if spirv.is_empty() {
                continue;
            }
            let name = std::path::Path::new(path)
                .file_stem()
                .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
            let (bytes, limit) = context.device().shared_memory(spirv, &[])?;
            let Some(bytes) = bytes else {
                over.push(format!(
                    "{name}: shared memory sized by a specialization expression"
                ));
                continue;
            };
            let cap = if PAST_REPORTED.contains(&name.as_str()) {
                RDNA3_SHARED
            } else {
                u64::from(limit)
            };
            if bytes > cap {
                over.push(format!(
                    "{name}: {bytes} bytes of shared memory, past {cap}"
                ));
            }
        }
        assert!(over.is_empty(), "{}", over.join("\n"));
        Ok(())
    }

    // the dense cm2 matmul (weights decoded in the load) as a verify matmul: 8 tokens through narrow builds of
    // mul_mm_cm2_iq4_xs (WIDTH tokens, TILE_ROWS weight rows a workgroup)
    #[test]
    #[ignore = "benchmark"]
    fn cm2_verify_matmul_widths() -> Result<()> {
        cm2_builds_at(
            8,
            &[
                (8, 64, 256, true),
                (8, 32, 256, true),
                (8, 128, 256, true),
                (16, 64, 256, true),
                (16, 32, 256, true),
            ],
        )
    }

    // the prompt matmul's cm2 build (128 tokens, 128 rows a tile) by K step: 64 is what it ships with
    #[test]
    #[ignore = "benchmark"]
    fn cm2_prompt_matmul_k_steps() -> Result<()> {
        cm2_builds_at(
            512,
            &[
                (128, 128, 64, true),
                (128, 128, 128, true),
                (128, 128, 256, true),
            ],
        )
    }

    // `tokens` through builds of mul_mm_cm2_iq4_xs (width, tile rows, K step, f32 sums) at the 27B's projection shapes,
    // weights rotated past L2, alternated rounds
    fn cm2_builds_at(tokens: usize, configs: &[(usize, usize, usize, bool)]) -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        if !context.device().features().cooperative_matrix2 {
            eprintln!("skipping: no NV_cooperative_matrix2");
            return Ok(());
        }
        const ROTATED_BYTES: usize = 256 << 20;
        const ROUNDS: usize = 5;
        let ty = BlockType::IQ4XS;
        let source =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders/mul_mm_cm2_iq4_xs.comp");
        let bench = crate::kit::Bench::new(context.device())?;
        let builds: Vec<(String, Arc<crate::kit::Pipeline>, usize, usize)> = configs
            .iter()
            .map(|&(width, tile_rows, k_step, f32_acc)| {
                let (w, t, k) = (width.to_string(), tile_rows.to_string(), k_step.to_string());
                let spirv = crate::kit::compile_for(
                    &source,
                    &[
                        ("WIDTH", &w),
                        ("TILE_ROWS", &t),
                        ("K_STEP", &k),
                        (if f32_acc { "F32_ACC" } else { "F16_ACC" }, ""),
                    ],
                    crate::kit::Target::Vulkan13,
                )?;
                let name = format!(
                    "cm2 width {width}, {tile_rows} rows, K step {k_step}, f32 sums {f32_acc}"
                );
                let pipeline =
                    bench.pipeline(spirv, MOE_CM2_BINDINGS, MOE_CM2_PUSH_BYTES, name.clone())?;
                Ok((name, pipeline, width, tile_rows))
            })
            .collect::<Result<_>>()?;
        for (rows, cols) in [(17408, 5120), (5120, 17408), (10240, 5120)] {
            let len = ty.matrix_bytes(rows, cols);
            let copies = ROTATED_BYTES.div_ceil(len).clamp(2, 8);
            let mut bytes = vec![0u8; len];
            for (i, b) in bytes.iter_mut().enumerate() {
                *b = (i * 131 % 251) as u8;
            }
            if ty == BlockType::IQ4KS {
                iq4_ks_row_scales(&mut bytes, rows, cols, 0.001);
            } else {
                for block in bytes.chunks_exact_mut(ty.block_bytes()) {
                    block[..2].copy_from_slice(&half::f16::from_f32(0.001).to_le_bytes());
                }
            }
            let weights: Vec<Arc<Buffer>> = (0..copies)
                .map(|_| Buffer::with_bytes(context.device(), &bytes).map(Arc::new))
                .collect::<Result<_>>()?;
            let h_rows = tokens.next_multiple_of(MMC_PAD_M);
            let mut h = vec![0u8; 2 * h_rows * cols];
            h[..2 * tokens * cols].fill(0x3c);
            let h = Arc::new(Buffer::with_bytes(context.device(), &h)?);
            let y = Arc::new(Buffer::new(context.device(), tokens * rows * 4)?);
            let push = push_words(&[rows, cols, 0, 0, 0, 0, tokens, h_rows])?;
            let mut times = vec![Vec::new(); builds.len()];
            for round in 0..ROUNDS {
                let mut order: Vec<usize> = (0..builds.len()).collect();
                if round % 2 == 1 {
                    order.reverse();
                }
                for b in order {
                    let (_, pipeline, width, tile_rows) = &builds[b];
                    let grid = [
                        rows.div_ceil(*tile_rows) as u32,
                        tokens.div_ceil(*width) as u32,
                        1,
                    ];
                    times[b].push(bench.time(20, 100, |raw, i| {
                        let w = &weights[i % copies];
                        pipeline.dispatch(
                            raw,
                            &[w.buffer, h.buffer, y.buffer, h.buffer],
                            &push,
                            grid,
                        );
                        raw.retain(w.clone());
                        raw.retain(h.clone());
                        raw.retain(y.clone());
                        Ok(())
                    })?);
                }
            }
            for ((name, ..), t) in builds.iter().zip(&mut times) {
                t.sort_by(f64::total_cmp);
                let ns = t[t.len() / 2];
                println!(
                    "{rows} x {cols}, {tokens} tokens, {name}: {:.1} us ({:.0} GB/s, {:.1} TFLOPS), range {:.1}-{:.1}",
                    ns / 1e3,
                    len as f64 / ns,
                    2.0 * (rows * cols * tokens) as f64 / ns / 1e3,
                    t[0] / 1e3,
                    t[t.len() - 1] / 1e3
                );
            }
        }
        Ok(())
    }

    // a verify step's rows through the matvec (up to MATVEC_MAX_ROWS) against the matrix-core matmul a row more takes,
    // at the 27B's projection shapes, the weights rotated past L2
    #[test]
    #[ignore = "benchmark"]
    fn verify_rows_matvec_against_matmul() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const ROTATED_BYTES: usize = 256 << 20;
        let bench = crate::kit::Bench::new(context.device())?;
        for ty in [BlockType::IQ4KS, BlockType::Q8_0] {
            for (rows, cols) in [(17408, 5120), (5120, 17408), (10240, 5120)] {
                let len = ty.matrix_bytes(rows, cols);
                let copies = ROTATED_BYTES.div_ceil(len).clamp(2, 8);
                let mut bytes = vec![0u8; len];
                let mut state = 0x2545_f491u32;
                bytes.iter_mut().for_each(|b| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    *b = (state & 0x3f) as u8;
                });
                let weights: Vec<Arc<dyn Bound>> = (0..copies)
                    .map(|_| {
                        Buffer::with_bytes(context.device(), &bytes)
                            .map(|b| Arc::new(b) as Arc<dyn Bound>)
                    })
                    .collect::<Result<_>>()?;
                let max_rows = MATVEC_MAX_ROWS + 1;
                let x = Arc::new(Buffer::with_f32(
                    context.device(),
                    &(0..max_rows * cols)
                        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
                        .collect::<Vec<_>>(),
                )?);
                let y = Arc::new(Buffer::new(context.device(), max_rows * rows * 4)?);
                let scratch = Arc::new(Buffer::new(
                    context.device(),
                    2 * MatVec::scratch_bytes(max_rows, cols, false),
                )?);
                let x_bytes: Vec<u8> = x.read_f32()?.iter().flat_map(|v| v.to_le_bytes()).collect();
                let run = |r: &Recorder<'_>, i: usize, x_rows: usize| {
                    // a fresh activation each repetition, so no variant reuses a cached quantization
                    r.update(x.buffer, 0, &x_bytes[..4 * x_rows * cols]);
                    r.retain(x.clone());
                    r.mat_vec(&MatVec {
                        ty,
                        weights: &weights[i % copies],
                        rows,
                        cols,
                        x: &x,
                        x_offset: 0,
                        y: &y,
                        y_offset: 0,
                        x_rows,
                        scratch: &scratch,
                        residual: false,
                        x_half: None,
                        y_half: None,
                    })
                };
                let run = &run;
                let context = &context;
                let mut variants: Vec<crate::kit::Variant<'_>> = [1, 4, MATVEC_MAX_ROWS, max_rows]
                    .into_iter()
                    .map(|x_rows| {
                        crate::kit::Variant::new(format!("{x_rows} rows"), move |raw, i| {
                            run(&context.wrap(raw), i, x_rows)
                        })
                    })
                    .collect();
                let comparison = bench.compare(&mut variants, &crate::kit::Compare::default())?;
                println!(
                    "{ty:?} {rows} x {cols} ({:.1} MB, {copies} copies):\n{comparison}",
                    len as f64 / 1e6
                );
            }
        }
        Ok(())
    }

    // the int8 matvecs as shipped against their UNROLL_M build (the activation-row loops unrolled in the source, which
    // NVIDIA's compiler leaves rolled from a hint), plain and GLU, activations quantized once outside the timing
    #[test]
    #[ignore = "benchmark"]
    fn unrolled_mat_vecs_compare() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const ROTATED_BYTES: usize = 64 << 20;
        // the int8 activations' rounding, relative to the largest output
        const TOLERANCE: f64 = 2e-2;
        let shaders = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
        let bench = crate::kit::Bench::new(context.device())?;
        let silu = |g: f64| g / (1.0 + (-g).exp());
        for ty in [
            BlockType::Q8_0,
            BlockType::Q4_0,
            BlockType::Q4K,
            BlockType::Q6K,
        ] {
            for glu in [false, true] {
                for (rows, cols, x_rows) in [
                    (2048, 2048, 1),
                    (512, 2048, 1),
                    (2048, 2048, 4),
                    (2048, 8192, 1),
                ] {
                    let long = !glu
                        && cols >= MATVEC_LONG_COLS
                        && matches!(ty, BlockType::Q8_0 | BlockType::Q4_0);
                    let threads = if long { "64" } else { "32" };
                    let name = match ty {
                        BlockType::Q8_0 => "q8_0",
                        BlockType::Q4_0 => "q4_0",
                        BlockType::Q4K => "q4_k",
                        _ => "q6_k",
                    };
                    let stub = format!(
                        "mul_mat_vecs_{}{}{name}.comp",
                        if glu { "glu_" } else { "" },
                        if long { "long_" } else { "" }
                    );
                    let (bindings, push_bytes) = if glu {
                        (GLU_MATVECS_BINDINGS, GLU_MATVECS_PUSH_BYTES)
                    } else {
                        (MATVECS_BINDINGS, MATVECS_PUSH_BYTES)
                    };
                    let spirv = crate::kit::compile(
                        &shaders.join(stub),
                        &[("UNROLL_M", ""), ("MATVEC_ROWS", "2")],
                    )?;
                    let unrolled = bench.pipeline(spirv, bindings, push_bytes, "unrolled")?;
                    let kernels = &context.kernels;
                    let glsl = match (ty, glu, long) {
                        (_, true, _) => kernels.glu_mat_vecs(ty, false),
                        (BlockType::Q8_0, false, true) => &kernels.mat_vecs_long_q8_0,
                        (BlockType::Q8_0, false, false) => &kernels.mat_vecs_q8_0,
                        (BlockType::Q4_0, false, true) => &kernels.mat_vecs_pair_q4_0,
                        (BlockType::Q4_0, false, false) => &kernels.mat_vecs_q4_0,
                        (BlockType::Q4K, false, _) => &kernels.mat_vecs_q4_k,
                        _ => &kernels.mat_vecs_q6_k,
                    };
                    let len = len(ty, rows, cols);
                    let copies = ROTATED_BYTES.div_ceil(2 * len).clamp(1, 16);
                    let mut gate = Pages::new(len);
                    weights(ty, gate.bytes(), rows, cols);
                    // the K-quants' second scale (Q4_K's dmin) and Q6_K's trailing d, finite like the first
                    for block in gate.bytes()[..len].chunks_exact_mut(ty.block_bytes()) {
                        let at = match ty {
                            BlockType::Q4K => 2,
                            BlockType::Q6K => block.len() - 2,
                            _ => continue,
                        };
                        let d = half::f16::from_f32(0.001 + f32::from(block[4] % 100) * 1e-5);
                        block[at..at + 2].copy_from_slice(&d.to_le_bytes());
                    }
                    // the up weight is the gate's blocks in reverse order, so the two differ
                    let up_bytes: Vec<u8> = gate.bytes()[..len]
                        .chunks(ty.block_bytes())
                        .rev()
                        .flatten()
                        .copied()
                        .collect();
                    let upload = |bytes: &[u8]| -> Result<Vec<Arc<Buffer>>> {
                        (0..copies)
                            .map(|_| Buffer::with_bytes(context.device(), bytes).map(Arc::new))
                            .collect()
                    };
                    let (ws, w2s) = (upload(&gate.bytes()[..len])?, upload(&up_bytes)?);
                    let x: Vec<f32> = (0..x_rows * cols)
                        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
                        .collect();
                    // the CPU dequantizes Q8_0 and Q4_0 here; the K-quants check against the shipped build's output
                    let cpu = matches!(ty, BlockType::Q8_0 | BlockType::Q4_0);
                    let mut expected = Vec::new();
                    for m in (0..x_rows).filter(|_| cpu) {
                        let xm = &x[m * cols..][..cols];
                        let g = reference(ty, &gate.bytes()[..len], rows, cols, xm);
                        if glu {
                            let u = reference(ty, &up_bytes, rows, cols, xm);
                            expected.extend(g.iter().zip(&u).map(|(&g, &u)| silu(g) * u));
                        } else {
                            expected.extend(g);
                        }
                    }
                    let xs = Arc::new(Buffer::with_f32(context.device(), &x)?);
                    let scratch = Arc::new(Buffer::new(
                        context.device(),
                        MatVec::scratch_bytes(x_rows, cols, false),
                    )?);
                    let mut s_off = 0;
                    context.submit(|r| {
                        s_off = r.quantize_rows((&xs, 0), x_rows, cols, &scratch, false)?;
                        Ok(())
                    })?;
                    let outs = (0..2)
                        .map(|_| Buffer::new(context.device(), x_rows * rows * 4).map(Arc::new))
                        .collect::<Result<Vec<_>>>()?;
                    let groups = rows.div_ceil(MATVEC_ROWS);
                    let groups_x = crate::ops::grid_x(groups);
                    let mut words = vec![rows, cols, 0, 0, groups_x, x_rows, s_off];
                    if glu {
                        words.extend([0, crate::MapOp::SiluMul as usize]);
                        words.extend(scale_words(GLU_UNSCALED));
                    }
                    let push = push_words(&words)?;
                    let grid = [groups_x as u32, groups.div_ceil(groups_x) as u32, 1];
                    let run = |r: &Recorder<'_>,
                               pipeline: &Pipeline,
                               push: &[u8],
                               i: usize,
                               y: &Arc<Buffer>| {
                        let (w, w2) = (&ws[i % copies], &w2s[i % copies]);
                        let mut bound = vec![w.buffer, scratch.buffer, y.buffer, scratch.buffer];
                        if glu {
                            bound.push(w2.buffer);
                        }
                        pipeline.dispatch(r, &bound, push, grid);
                        r.retain(w.clone());
                        r.retain(w2.clone());
                        r.retain(y.clone());
                        r.retain(scratch.clone());
                        Ok(())
                    };
                    if !cpu {
                        context.submit(|r| run(r, glsl, &push, 0, &outs[0]))?;
                        expected = outs[0].read_f32()?.into_iter().map(f64::from).collect();
                    }
                    let scale = expected.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                    let error = |y: &Arc<Buffer>| -> Result<f64> {
                        Ok(y.read_f32()?
                            .iter()
                            .zip(&expected)
                            .map(|(&g, &e)| (f64::from(g) - e).abs() / scale)
                            .fold(0.0, f64::max))
                    };
                    let (run, error) = (&run, &error);
                    let (push, unrolled, context, outs) = (&push, &unrolled, &context, &outs);
                    let mut variants = vec![
                        crate::kit::Variant::new("shipped", move |raw, i| {
                            run(&context.wrap(raw), glsl, push, i, &outs[0])
                        })
                        .checked(move || error(&outs[0])),
                        crate::kit::Variant::new("unrolled", move |raw, i| {
                            run(&context.wrap(raw), unrolled, push, i, &outs[1])
                        })
                        .checked(move || error(&outs[1])),
                    ];
                    let comparison = bench.compare(
                        &mut variants,
                        &crate::kit::Compare {
                            tolerance: TOLERANCE,
                            ..Default::default()
                        },
                    )?;
                    let kind = if glu { "GLU" } else { "plain" };
                    println!(
                        "{ty:?} {kind} {rows} x {cols}, {x_rows} rows ({threads} threads):\n{comparison}"
                    );
                }
            }
        }
        Ok(())
    }

    // the multi-row int8 matvecs by weight rows a workgroup, 2 against 4, at recipe A + DFlash 2's verify shapes: at 2
    // rows a workgroup re-reads the activations' int8 blocks for every 2 weight rows, but fewer, larger workgroups
    // leave a small matrix's device part idle
    #[test]
    #[ignore = "benchmark"]
    fn multi_mat_vec_rows_compare() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const TOLERANCE: f64 = 1e-6;
        let shaders = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
        let bench = crate::kit::Bench::new(context.device())?;
        let cases: [(BlockType, &str, usize, usize, usize); 10] = [
            (BlockType::Q6K, "q6_k", 248_320, 5120, 8),
            (BlockType::IQ4KS, "iq4_ks", 1024, 5120, 8),
            (BlockType::IQ4KS, "iq4_ks", 6144, 5120, 8),
            (BlockType::IQ4KS, "iq4_ks", 5120, 6144, 8),
            (BlockType::IQ4KS, "iq4_ks", 17_408, 5120, 4),
            (BlockType::Q8_0, "long_q8_0", 34_816, 5120, 8),
            (BlockType::Q8_0, "long_q8_0", 5120, 17_408, 8),
            (BlockType::Q8_0, "long_q8_0", 6144, 5120, 8),
            (BlockType::Q8_0, "long_q8_0", 10_240, 5120, 4),
            (BlockType::Q4K, "q4_k", 17_408, 5120, 5),
        ];
        for (ty, name, rows, cols, x_rows) in cases {
            let len = len(ty, rows, cols);
            let mut pages = Pages::new(len);
            matvec_weights(ty, pages.bytes(), rows, cols);
            let w = Arc::new(Buffer::with_bytes(context.device(), &pages.bytes()[..len])?);
            let source = shaders.join(format!("mul_mat_vecs_multi_{name}.comp"));
            let mut builds = vec![];
            for weight_rows in [2usize, 4] {
                let define = weight_rows.to_string();
                let spirv = crate::kit::compile(&source, &[("MATVEC_ROWS", &define)])?;
                let label = format!("{weight_rows} rows");
                builds.push((
                    label.clone(),
                    bench.pipeline(spirv, MATVECS_BINDINGS, MATVECS_PUSH_BYTES, &label)?,
                    weight_rows,
                ));
            }
            let x: Vec<f32> = (0..x_rows * cols)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
                .collect();
            let xs = Arc::new(Buffer::with_f32(context.device(), &x)?);
            let scratch = Arc::new(Buffer::new(
                context.device(),
                MatVec::scratch_bytes(x_rows, cols, false),
            )?);
            let mut s_off = 0;
            context.submit(|r| {
                s_off = r.quantize_rows((&xs, 0), x_rows, cols, &scratch, false)?;
                Ok(())
            })?;
            let outs = (0..builds.len())
                .map(|_| Buffer::new(context.device(), x_rows * rows * 4).map(Arc::new))
                .collect::<Result<Vec<_>>>()?;
            let run = |r: &Recorder<'_>,
                       pipeline: &Pipeline,
                       weight_rows: usize,
                       y: &Arc<Buffer>|
             -> Result<()> {
                let groups = rows.div_ceil(weight_rows);
                let groups_x = crate::ops::grid_x(groups);
                let push = push_words(&[rows, cols, 0, 0, groups_x, x_rows, s_off])?;
                let grid = [groups_x as u32, groups.div_ceil(groups_x) as u32, 1];
                pipeline.dispatch(
                    r,
                    &[w.buffer, scratch.buffer, y.buffer, scratch.buffer],
                    &push,
                    grid,
                );
                r.retain(w.clone());
                r.retain(y.clone());
                r.retain(scratch.clone());
                Ok(())
            };
            context.submit(|r| run(r, &builds[0].1, builds[0].2, &outs[0]))?;
            let expected: Vec<f64> = outs[0].read_f32()?.into_iter().map(f64::from).collect();
            let scale = expected.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let error = |y: &Arc<Buffer>| -> Result<f64> {
                Ok(y.read_f32()?
                    .iter()
                    .zip(&expected)
                    .map(|(&g, &e)| (f64::from(g) - e).abs() / scale)
                    .fold(0.0, f64::max))
            };
            let (run, error, context) = (&run, &error, &context);
            let mut variants: Vec<_> = builds
                .iter()
                .zip(&outs)
                .map(|((label, pipeline, weight_rows), y)| {
                    let weight_rows = *weight_rows;
                    crate::kit::Variant::new(label, move |raw, _| {
                        run(&context.wrap(raw), pipeline, weight_rows, y)
                    })
                    .checked(move || error(y))
                })
                .collect();
            let comparison = bench.compare(
                &mut variants,
                &crate::kit::Compare {
                    tolerance: TOLERANCE,
                    ..Default::default()
                },
            )?;
            println!("{ty:?} {name} {rows} x {cols}, {x_rows} rows:\n{comparison}");
        }
        Ok(())
    }

    // a verify step's 8 rows over a 4096 x 4096 Q4_K, the multi-row matvec against the register-fed int8 matrix-core
    // build (each from the activations it reads): their limiters, and with VULKAN_KIT_COUNTERS their stall reasons
    #[test]
    #[ignore = "benchmark"]
    fn diagnose_verify_mat_vecs() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        let shaders = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
        let bench = crate::kit::Bench::new(context.device())?;
        let (ty, rows, cols, x_rows) = (BlockType::Q4K, 4096, 4096, 8);
        let len = len(ty, rows, cols);
        let mut pages = Pages::new(len);
        matvec_weights(ty, pages.bytes(), rows, cols);
        let w = Arc::new(Buffer::with_bytes(context.device(), &pages.bytes()[..len])?);
        let x: Vec<f32> = (0..x_rows * cols)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
            .collect();
        let xs = Arc::new(Buffer::with_f32(context.device(), &x)?);
        let scratch = Arc::new(Buffer::new(
            context.device(),
            MatVec::scratch_bytes(x_rows, cols, false),
        )?);
        let fragments = Arc::new(Buffer::new(
            context.device(),
            cols / BLOCK_VALUES * TC_BLOCK_BYTES,
        )?);
        let mut s_off = 0;
        context.submit(|r| {
            s_off = r.quantize_rows((&xs, 0), x_rows, cols, &scratch, false)?;
            let groups = (x_rows * cols / BLOCK_VALUES).div_ceil(QUANTIZE_BLOCKS_A_GROUP);
            context.kernels.quantize_fragments.dispatch(
                r,
                &[xs.buffer, fragments.buffer, fragments.buffer],
                &push_words(&[x_rows * cols / BLOCK_VALUES, 0, 0, cols / BLOCK_VALUES])?,
                [groups as u32, 1, 1],
            );
            r.retain(fragments.clone());
            Ok(())
        })?;
        let y = Arc::new(Buffer::new(context.device(), x_rows * rows * 4)?);
        let features = context.device().features();
        let rows_define = MATVEC_WIDE_ROWS.to_string();
        let builds = [
            ("mul_mat_vecs_multi_q4_k.comp", true),
            ("mul_mvq_tc_q4_k.comp", false),
        ];
        for (file, multi) in builds {
            let source = shaders.join(file);
            let defines: &[(&str, &str)] = if multi {
                &[("MATVEC_ROWS", &rows_define)]
            } else {
                &[]
            };
            let subject = crate::kit::Subject {
                source: &source,
                target: crate::kit::Target::default(),
                subgroup: if multi {
                    None
                } else {
                    features
                        .subgroup_pinned
                        .then_some(features.matrix_subgroup)
                        .flatten()
                },
                constants: &[],
                defines,
                bindings: MATVECS_BINDINGS,
                push_bytes: if multi {
                    MATVECS_PUSH_BYTES
                } else {
                    MATMUL_Q_PUSH_BYTES
                },
                bytes: len + MatVec::scratch_bytes(x_rows, cols, false) + x_rows * rows * 4,
                traffic: 0,
                macs: x_rows * rows * cols,
                warmup: 5,
                reps: 20,
                work_probes: &[],
            };
            let (push, grid, x) = if multi {
                let groups = rows.div_ceil(MATVEC_WIDE_ROWS);
                let groups_x = crate::ops::grid_x(groups);
                (
                    push_words(&[rows, cols, 0, 0, groups_x, x_rows, s_off])?,
                    [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
                    &scratch,
                )
            } else {
                (
                    push_words(&[rows, cols, 0, 0, x_rows, 0])?,
                    [(rows / MVQ_TC_ROWS) as u32, 1, 1],
                    &fragments,
                )
            };
            let diagnosis = bench.diagnose(&subject, |raw, pipeline, _| {
                let r = context.wrap(raw);
                pipeline.dispatch(&r, &[w.buffer, x.buffer, y.buffer, x.buffer], &push, grid);
                r.retain(w.clone());
                r.retain(y.clone());
                r.retain(x.clone());
                Ok(())
            })?;
            println!("{file} {rows} x {cols}, {x_rows} rows:\n{diagnosis}");
        }
        Ok(())
    }

    // the kit's limiter verdicts on the multi-row int8 matvec at recipe A + DFlash 2's verify shapes (4 weight rows a
    // workgroup, as shipped from MATVEC_WIDE_MIN_ROWS): what its weights, activations and writes each cost
    #[test]
    #[ignore = "benchmark"]
    fn diagnose_multi_mat_vec() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        let shaders = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
        let bench = crate::kit::Bench::new(context.device())?;
        let rows_define = MATVEC_WIDE_ROWS.to_string();
        for (ty, name, rows, cols, x_rows) in [
            (BlockType::Q6K, "q6_k", 248_320, 5120, 8),
            (BlockType::IQ4KS, "iq4_ks", 5120, 6144, 8),
        ] {
            let len = len(ty, rows, cols);
            let mut pages = Pages::new(len);
            matvec_weights(ty, pages.bytes(), rows, cols);
            let w = Arc::new(Buffer::with_bytes(context.device(), &pages.bytes()[..len])?);
            let x: Vec<f32> = (0..x_rows * cols)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
                .collect();
            let xs = Arc::new(Buffer::with_f32(context.device(), &x)?);
            let scratch = Arc::new(Buffer::new(
                context.device(),
                MatVec::scratch_bytes(x_rows, cols, false),
            )?);
            let mut s_off = 0;
            context.submit(|r| {
                s_off = r.quantize_rows((&xs, 0), x_rows, cols, &scratch, false)?;
                Ok(())
            })?;
            let y = Arc::new(Buffer::new(context.device(), x_rows * rows * 4)?);
            let source = shaders.join(format!("mul_mat_vecs_multi_{name}.comp"));
            let subject = crate::kit::Subject {
                source: &source,
                target: crate::kit::Target::default(),
                subgroup: None,
                constants: &[],
                defines: &[("MATVEC_ROWS", &rows_define)],
                bindings: MATVECS_BINDINGS,
                push_bytes: MATVECS_PUSH_BYTES,
                bytes: len + MatVec::scratch_bytes(x_rows, cols, false) + x_rows * rows * 4,
                traffic: 0,
                macs: x_rows * rows * cols,
                warmup: 5,
                reps: 20,
                work_probes: &[],
            };
            let groups = rows.div_ceil(MATVEC_WIDE_ROWS);
            let groups_x = crate::ops::grid_x(groups);
            let push = push_words(&[rows, cols, 0, 0, groups_x, x_rows, s_off])?;
            let grid = [groups_x as u32, groups.div_ceil(groups_x) as u32, 1];
            let diagnosis = bench.diagnose(&subject, |raw, pipeline, _| {
                let r = context.wrap(raw);
                pipeline.dispatch(
                    &r,
                    &[w.buffer, scratch.buffer, y.buffer, scratch.buffer],
                    &push,
                    grid,
                );
                r.retain(w.clone());
                r.retain(y.clone());
                r.retain(scratch.clone());
                Ok(())
            })?;
            println!("{ty:?} multi {rows} x {cols}, {x_rows} rows:\n{diagnosis}");
        }
        Ok(())
    }

    // the kit's limiter verdicts on the exact matvec, against what Run 67 of the Qwen4 speed log found by hand: a lane a
    // block reads its activations uncoalesced (stubbing them saved ~40%), 4 lanes a block as shipped; and a large shape
    #[test]
    #[ignore = "benchmark"]
    fn diagnose_exact_matvec() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const ROTATED_BYTES: usize = 64 << 20;
        let ty = BlockType::Q8_0;
        let bench = crate::kit::Bench::new(context.device())?;
        let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("shaders/mat_vec_exact_q8_0.comp");
        for (rows, cols, lanes) in [
            (8192, 256, 1),
            (8192, 256, 8),
            (8192, 256, 4),
            (260, 8192, 4),
            (16384, 8192, 4),
        ] {
            let len = len(ty, rows, cols);
            let copies = ROTATED_BYTES.div_ceil(len).clamp(1, 16);
            let mut pages = Pages::new(len);
            weights(ty, pages.bytes(), rows, cols);
            let weights = (0..copies)
                .map(|_| Buffer::with_bytes(context.device(), &pages.bytes()[..len]).map(Arc::new))
                .collect::<Result<Vec<_>>>()?;
            let xs = Arc::new(Buffer::with_f32(context.device(), &vec![0.5; cols])?);
            let y = Arc::new(Buffer::new(context.device(), rows * 4)?);
            let lanes_define = lanes.to_string();
            let subject = crate::kit::Subject {
                source: &source,
                target: crate::kit::Target::default(),
                subgroup: None,
                constants: &[],
                defines: &[("LANES_PER_BLOCK", &lanes_define)],
                bindings: crate::ops::EXACT_BINDINGS,
                push_bytes: crate::ops::EXACT_PUSH_BYTES,
                bytes: len + cols * 4 + rows * 4,
                traffic: 0,
                macs: rows * cols,
                warmup: 20,
                reps: 100,
                work_probes: &[],
            };
            let diagnosis = bench.diagnose(&subject, |raw, pipeline, i| {
                context.wrap(raw).mat_vec_exact_on(
                    pipeline,
                    lanes,
                    &crate::MatVecExact {
                        rows,
                        cols,
                        x_rows: 1,
                        weights: (&weights[i % copies], 0),
                        x: (&xs, 0),
                        y: &y,
                        second: None,
                        bf16: false,
                    },
                )
            })?;
            println!("exact {rows} x {cols}, {lanes} lanes a block:\n{diagnosis}");
        }
        Ok(())
    }

    // Run 68 of the Qwen4 speed log through the kit: the shared expert's Q8_0 GLU (2 x 512 x 2048) and its down
    // projection (2048 x 512), the GLU writing its output's int8 blocks (fused) against the down projection quantizing
    // it (a dispatch and a barrier more), each repetition waiting for the last, checked against the unfused pair with a
    // gate-for-up probe
    #[test]
    #[ignore = "benchmark"]
    fn replay_glu_int8_tail() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const ROWS: usize = 512;
        const COLS: usize = 2048;
        const COPIES: usize = 8;
        let ty = BlockType::Q8_0;
        let bench = crate::kit::Bench::new(context.device())?;
        // `salted` reverses each block's values, so gate and up differ (`weights` draws the same blocks each call)
        let bound = |rows: usize, cols: usize, salted: bool| -> Result<Vec<Arc<dyn Bound>>> {
            let len = len(ty, rows, cols);
            let mut pages = Pages::new(len);
            weights(ty, pages.bytes(), rows, cols);
            if salted {
                for block in pages.bytes()[..len].chunks_exact_mut(ty.block_bytes()) {
                    block[2..].reverse();
                }
            }
            (0..COPIES)
                .map(|_| {
                    Buffer::with_bytes(context.device(), &pages.bytes()[..len])
                        .map(|b| Arc::new(b) as Arc<dyn Bound>)
                })
                .collect()
        };
        let (gate, up, down) = (
            bound(ROWS, COLS, false)?,
            bound(ROWS, COLS, true)?,
            bound(COLS, ROWS, false)?,
        );
        let x: Vec<f32> = (0..COLS)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
            .collect();
        let xs = Arc::new(Buffer::with_f32(context.device(), &x)?);
        let buffer = |bytes: usize| Buffer::new(context.device(), bytes).map(Arc::new);
        let scratch = buffer(MatVec::scratch_bytes(1, COLS, false))?;
        let down_scratch = buffer(MatVec::scratch_bytes(1, ROWS, false))?;
        let mids = (0..4)
            .map(|_| buffer(ROWS * 4))
            .collect::<Result<Vec<_>>>()?;
        let outs = (0..4)
            .map(|_| buffer(COLS * 4))
            .collect::<Result<Vec<_>>>()?;
        let pair =
            |r: &Recorder<'_>, i: usize, k: usize, fuse: bool, swapped: bool| -> Result<()> {
                let (g, u) = if swapped {
                    (&up[i % COPIES], &gate[i % COPIES])
                } else {
                    (&gate[i % COPIES], &up[i % COPIES])
                };
                r.glu_mat_vec_fused(
                    &GluMatVec {
                        ty,
                        gate: g,
                        up: u,
                        act: crate::map::MapOp::SiluMul,
                        scales: GLU_UNSCALED,
                        rows: ROWS,
                        cols: COLS,
                        x: &xs,
                        x_offset: 0,
                        y: &mids[k],
                        x_rows: 1,
                        scratch: &scratch,
                        residual: false,
                        half: None,
                    },
                    fuse,
                    true,
                )?;
                r.mat_vec(&MatVec {
                    ty,
                    weights: &down[i % COPIES],
                    rows: COLS,
                    cols: ROWS,
                    x: &mids[k],
                    x_offset: 0,
                    y: &outs[k],
                    y_offset: 0,
                    x_rows: 1,
                    scratch: &down_scratch,
                    residual: false,
                    x_half: None,
                    y_half: None,
                })
            };
        context.submit(|r| pair(r, 0, 3, false, false))?;
        let expected = outs[3].read_f32()?;
        let scale = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let error = |k: usize| -> Result<f64> {
            Ok(outs[k]
                .read_f32()?
                .iter()
                .zip(&expected)
                .map(|(g, e)| f64::from((g - e).abs() / scale))
                .fold(0.0, f64::max))
        };
        let mut variants = vec![
            crate::kit::Variant::new("GLU, int8 tail fused", |raw, i| {
                pair(&context.wrap(raw), i, 0, true, false)
            })
            .checked(|| error(0)),
            crate::kit::Variant::new("GLU, then quantize_q8_1", |raw, i| {
                pair(&context.wrap(raw), i, 1, false, false)
            })
            .checked(|| error(1)),
            crate::kit::Variant::new("fused, gate and up swapped", |raw, i| {
                pair(&context.wrap(raw), i, 2, true, true)
            })
            .checked(|| error(2))
            .mutant(),
        ];
        // serial: a decode step's next layer waits for this down projection
        let comparison = bench.compare(
            &mut variants,
            &crate::kit::Compare {
                serial: true,
                ..Default::default()
            },
        )?;
        println!(
            "shared expert, Q8_0 GLU 2 x {ROWS} x {COLS} then down {COLS} x {ROWS}:\n{comparison}"
        );
        Ok(())
    }

    // Qwen4's decode matvecs over its 2048-wide hidden state: the exact Q8_0 matvec (f32 activations) against the
    // int8-activation one, each checked against the CPU, with a break probe (activations one float off) the check
    // must catch; weights rotated past L2, activations rewritten each repetition as a decode step does (so the int8
    // one quantizes them each time)
    #[test]
    #[ignore = "benchmark"]
    fn exact_and_int8_matvecs_compare_at_qwen4_shapes() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        // weight copies rotated through, past any device's L2
        const ROTATED_BYTES: usize = 64 << 20;
        // the int8 activations' rounding, relative to the largest output
        const TOLERANCE: f64 = 2e-2;
        let ty = BlockType::Q8_0;
        let bench = crate::kit::Bench::new(context.device())?;
        for (rows, cols) in [(2048, 2048), (4096, 2048), (2048, 4096), (512, 2048)] {
            let len = len(ty, rows, cols);
            let copies = ROTATED_BYTES.div_ceil(len).clamp(1, 16);
            let mut pages = Pages::new(len);
            weights(ty, pages.bytes(), rows, cols);
            let weights = (0..copies)
                .map(|_| Buffer::with_bytes(context.device(), &pages.bytes()[..len]).map(Arc::new))
                .collect::<Result<Vec<_>>>()?;
            // one float past the row, for the probe's shifted read
            let x: Vec<f32> = (0..=cols)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
                .collect();
            let expected = reference(ty, &pages.bytes()[..len], rows, cols, &x[..cols]);
            let scale = expected.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let xs = Arc::new(Buffer::with_f32(context.device(), &x)?);
            let x_bytes: Vec<u8> = x[..cols].iter().flat_map(|v| v.to_le_bytes()).collect();
            let rewrite = |r: &Recorder<'_>| {
                r.update(xs.buffer, 0, &x_bytes);
                r.retain(xs.clone());
            };
            let outs = (0..3)
                .map(|_| Buffer::new(context.device(), rows * 4).map(Arc::new))
                .collect::<Result<Vec<_>>>()?;
            let scratch = Arc::new(Buffer::new(
                context.device(),
                MatVec::scratch_bytes(1, cols, false),
            )?);
            let error = |y: &Arc<Buffer>| -> Result<f64> {
                let got = y.read_f32()?;
                Ok(got
                    .iter()
                    .zip(&expected)
                    .map(|(&g, &e)| (f64::from(g) - e).abs() / scale)
                    .fold(0.0, f64::max))
            };
            let exact = |r: &Recorder<'_>, i: usize, x_at: usize, y: &Arc<Buffer>| {
                rewrite(r);
                r.mat_vec_exact(&crate::MatVecExact {
                    rows,
                    cols,
                    x_rows: 1,
                    weights: (&weights[i % copies], 0),
                    x: (&xs, x_at),
                    y,
                    second: None,
                    bf16: false,
                })
            };
            let as_bound: Vec<Arc<dyn Bound>> = weights
                .iter()
                .map(|w| w.clone() as Arc<dyn Bound>)
                .collect();
            let mut variants = vec![
                crate::kit::Variant::new("exact (f32 activations)", |raw, i| {
                    exact(&context.wrap(raw), i, 0, &outs[0])
                })
                .checked(|| error(&outs[0])),
                crate::kit::Variant::new("int8 activations", |raw, i| {
                    let r = context.wrap(raw);
                    rewrite(&r);
                    r.mat_vec(&MatVec {
                        ty,
                        weights: &as_bound[i % copies],
                        rows,
                        cols,
                        x: &xs,
                        x_offset: 0,
                        y: &outs[1],
                        y_offset: 0,
                        x_rows: 1,
                        scratch: &scratch,
                        residual: false,
                        x_half: None,
                        y_half: None,
                    })
                })
                .checked(|| error(&outs[1])),
                crate::kit::Variant::new("exact, activations shifted", |raw, i| {
                    exact(&context.wrap(raw), i, 1, &outs[2])
                })
                .checked(|| error(&outs[2]))
                .mutant(),
            ];
            let comparison = bench.compare(
                &mut variants,
                &crate::kit::Compare {
                    tolerance: TOLERANCE,
                    ..Default::default()
                },
            )?;
            println!(
                "Q8_0 {rows} x {cols} ({:.1} MB, {copies} copies):\n{comparison}",
                len as f64 / 1e6
            );
        }
        Ok(())
    }

    // one token through a hybrid MoE's dense weights (Nemotron Lightning's: Mamba in and out, attention q and k, the
    // shared expert's up) and Gemma 4 12B's (q, k/v, o, the GLU's gate and up, down), timed in one command buffer with
    // the weights rotated past L2, against the read roofline
    #[test]
    #[ignore = "benchmark"]
    fn matvec_bandwidth_at_decode_shapes() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const REPS: usize = 200;
        const WARMUP: usize = 50;
        // weight copies rotated through, past any device's L2
        const ROTATED_BYTES: usize = 64 << 20;
        const MAX_COPIES: usize = 16;
        let shapes = [
            (BlockType::Q8_0, 10_304, 2688),
            (BlockType::Q8_0, 2688, 4096),
            (BlockType::Q8_0, 4096, 2688),
            (BlockType::Q8_0, 256, 2688),
            (BlockType::Q5_0, 3712, 2688),
            (BlockType::Q5_0, 2688, 3712),
            (BlockType::Q4_0, 4096, 2816),
            (BlockType::Q4_0, 2816, 4096),
            (BlockType::Q4_0, 8192, 2816),
            (BlockType::Q4_0, 2816, 8192),
            (BlockType::Q4_0, 2048, 2816),
            (BlockType::Q4_0, 2816, 2112),
            (BlockType::Q4_0, 1024, 2816),
            (BlockType::Q6K, 262_144, 2816),
            (BlockType::Q8_0, 262_144, 2816),
        ]
        .map(|(ty, rows, cols)| (ty, rows, cols, false, false))
        .into_iter()
        // Gemma 4 runs with residual activation blocks
        .chain([
            (BlockType::Q4_0, 4096, 3840, false, true),
            (BlockType::Q4_0, 2048, 3840, false, true),
            (BlockType::Q4_0, 3840, 4096, false, true),
            (BlockType::Q4_0, 15_360, 3840, true, true),
            (BlockType::Q4_0, 3840, 15_360, false, true),
        ]);
        let bench = crate::kit::Bench::new(context.device())?;
        let roofline = bench.roofline()?;
        let floor = bench.floor(REPS)?;
        println!(
            "{}: read {:.0} GB/s, a chained dispatch's floor {:.2} us",
            context.device_name(),
            roofline.read_gbps,
            floor / 1e3
        );
        for (ty, rows, cols, glu, residual) in shapes {
            let len = len(ty, rows, cols);
            let copies = ROTATED_BYTES.div_ceil(len).clamp(2, MAX_COPIES);
            let mut pages = Pages::new(len);
            weights(ty, pages.bytes(), rows, cols);
            let weights = (0..copies)
                .map(|_| {
                    Buffer::with_bytes(context.device(), &pages.bytes()[..len])
                        .map(|b| Arc::new(b) as Arc<dyn Bound>)
                })
                .collect::<Result<Vec<_>>>()?;
            let mut xs = Buffer::new(context.device(), cols * 4)?;
            xs.fill(0.5f32.to_bits())?;
            let (xs, ys) = (
                Arc::new(xs),
                Arc::new(Buffer::new(context.device(), rows * 4)?),
            );
            let scratch = Arc::new(Buffer::new(
                context.device(),
                MatVec::scratch_bytes(1, cols, residual),
            )?);
            let ns = bench.time(WARMUP, REPS, |raw, i| {
                let r = context.wrap(raw);
                if glu {
                    r.glu_mat_vec(&GluMatVec {
                        ty,
                        gate: &weights[i % copies],
                        up: &weights[(i + 1) % copies],
                        act: crate::map::MapOp::SiluMul,
                        scales: GLU_UNSCALED,
                        rows,
                        cols,
                        x: &xs,
                        x_offset: 0,
                        y: &ys,
                        x_rows: 1,
                        scratch: &scratch,
                        residual,
                        half: None,
                    })
                } else {
                    r.mat_vec(&MatVec {
                        ty,
                        weights: &weights[i % copies],
                        rows,
                        cols,
                        x: &xs,
                        x_offset: 0,
                        y: &ys,
                        y_offset: 0,
                        x_rows: 1,
                        scratch: &scratch,
                        residual,
                        x_half: None,
                        y_half: None,
                    })
                }
            })?;
            let gbps = if glu { 2 * len } else { len } as f64 / ns;
            println!(
                "{ty:?} {rows} x {cols}{}{}: {:.2} us, {gbps:.0} GB/s, {:.0}% of read ({copies} copies)",
                if glu { " GLU" } else { "" },
                if residual { " residual" } else { "" },
                ns / 1e3,
                100.0 * gbps / roofline.read_gbps
            );
        }
        Ok(())
    }

    // every paged_decode_stream build (its 512-thread ones for heads of 256 and 512, down to 16 positions a workgroup,
    // and the 128-thread ones for 128) against its 128-position build over the same patterned f16 cache: whole
    // contexts and windows, chunk-aligned or not, one to eight query heads a kv head
    #[test]
    fn stream_decode_builds_match_at_every_chunk() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const BLOCK: usize = 32;
        const HEADS: usize = 8;
        const MAX_CONTEXT: usize = 640;
        const TOLERANCE: f32 = 1e-4;
        let device = context.device();
        let mut off = Vec::new();
        for (kv_heads, head) in [(4usize, 256usize), (1, 512), (8, 128)] {
            let blocks = MAX_CONTEXT / BLOCK;
            let halves = blocks * kv_heads * head * BLOCK;
            let cache = |seed: usize| -> Result<Arc<Buffer>> {
                let bytes: Vec<u8> = (0..halves)
                    .flat_map(|i| {
                        let v = ((i * seed % 211) as f32 - 105.0) / 64.0;
                        half::f16::from_f32(v).to_le_bytes()
                    })
                    .collect();
                Ok(Arc::new(Buffer::with_bytes(device, &bytes)?))
            };
            let (kc, vc) = (cache(29)?, cache(43)?);
            // blocks in reverse, so a chunk's two blocks are not neighbours
            let table: Vec<u8> = (0..blocks as u32)
                .rev()
                .flat_map(u32::to_le_bytes)
                .collect();
            let tables = Arc::new(Buffer::with_bytes(device, &table)?);
            let qv: Vec<f32> = (0..HEADS * head)
                .map(|i| ((i * 13 % 97) as f32 - 48.0) / 96.0)
                .collect();
            let q = Arc::new(Buffer::with_f32(device, &qv)?);
            for (len, window) in [
                (37usize, None),
                (64, None),
                (300, None),
                (640, None),
                (300, Some(100)),
                (640, Some(256)),
            ] {
                let lens = Arc::new(Buffer::with_bytes(device, &(len as u32).to_le_bytes())?);
                let mut outs = Vec::new();
                // 16-position chunks only while they fit one wave, as the decode plan takes them
                let wide = head.is_multiple_of(ops::PAGED_STREAM_WIDE_HEAD)
                    && len.div_ceil(ops::PAGED_STREAM_WIDE_MIN_CHUNK) <= context.stream_wave;
                let chunks: &[usize] = if wide {
                    &[128, 64, 32, ops::PAGED_STREAM_WIDE_MIN_CHUNK]
                } else {
                    &[128, 64, 32]
                };
                for &chunk in chunks {
                    let chunk = Some(chunk);
                    let partials = Arc::new(Buffer::new(
                        device,
                        crate::PagedDecode::partials_bytes(&context, 1, HEADS, head, len),
                    )?);
                    let out = Arc::new(Buffer::new(device, HEADS * head * 4)?);
                    let op = crate::PagedDecode {
                        sinks: None,
                        shape: ops::CacheShape {
                            kv_heads,
                            head_size: head,
                            block_size: BLOCK,
                            x: 8,
                            f16: true,
                            quant: None,
                        },
                        window,
                        seqs: 1,
                        heads: HEADS,
                        max_blocks: blocks,
                        max_context: len,
                        scale: 0.125,
                        q: (&q, 0),
                        key_cache: &kc,
                        value_cache: &vc,
                        block_tables: (&tables, 0),
                        context_lens: (&lens, 0),
                        partials: &partials,
                        out: &out,
                        half: None,
                        softcap: None,
                    };
                    context.submit(|r| r.paged_decode_at(&op, chunk, None))?;
                    outs.push(out.read_f32()?);
                }
                for (out, chunk) in outs[1..].iter().zip(&chunks[1..]) {
                    let error = outs[0]
                        .iter()
                        .zip(out)
                        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                    // max drops NaN, so a NaN output is checked on its own
                    if error > TOLERANCE || out.iter().any(|v| v.is_nan()) {
                        off.push(format!(
                            "{kv_heads} kv heads of {head}, chunk {chunk}, {len} positions, window {window:?}: {error}"
                        ));
                    }
                }
            }
        }
        assert!(
            off.is_empty(),
            "stream decode builds off their 128-position build: {off:?}"
        );
        Ok(())
    }

    // a decode row's fused norms on one workgroup (Gemma 4 12B's 3840: ~5.8 us a call in the model, 98% of it one
    // workgroup's chain): add + RMS norm and the plain norm, each writing its int8 blocks, and quantize_q8_1 on the
    // row; GPU time a call, and the hardware counters with VULKAN_KIT_COUNTERS set
    #[test]
    #[ignore = "benchmark"]
    fn decode_norm_latency() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const REPS: usize = 200;
        let device = context.device();
        let bench = crate::kit::Bench::new(device)?;
        for cols in [3840usize, 2560, 5120] {
            let x: Vec<f32> = (0..cols)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 9.0)
                .collect();
            let alpha: Vec<f32> = (0..cols).map(|i| 0.5 + (i % 11) as f32 / 10.0).collect();
            let xs = Arc::new(Buffer::with_f32(device, &x)?);
            let residual = Arc::new(Buffer::with_f32(device, &x)?);
            let alphas = Arc::new(Buffer::with_f32(device, &alpha)?);
            let sum = Arc::new(Buffer::new(device, cols * 4)?);
            let out = Arc::new(Buffer::new(device, cols * 4)?);
            for add in [true, false] {
                let mut rep = |raw: &crate::kit::Recorder<'_>, _: usize| {
                    let r = context.wrap(raw);
                    if add {
                        r.add_rms_norm(&crate::AddRmsNorm {
                            rows: 1,
                            cols,
                            eps: 1e-6,
                            x: (&xs, 0),
                            residual: (&residual, 0),
                            alpha: (&alphas, 0),
                            pre: None,
                            scale: None,
                            sum: &sum,
                            out: &out,
                            bf16: false,
                        })
                    } else {
                        r.rows_f32(&crate::Rows {
                            op: crate::RowOp::RmsNorm,
                            rows: 1,
                            cols,
                            eps: 1e-6,
                            x: &xs,
                            x_offset: 0,
                            alpha: Some((&alphas, 0)),
                            beta: None,
                            out: &out,
                            out_offset: 0,
                        })
                    }
                };
                let ns = bench.time(10, REPS, &mut rep)?;
                println!("cols {cols}, add {add}: {:.2} us", ns / 1e3);
                // the quantize a matvec runs on an input no fused producer wrote
                let residual = !add;
                let scratch = Arc::new(Buffer::new(
                    device,
                    MatVec::scratch_bytes(1, cols, residual),
                )?);
                let quantize_ns = bench.time(10, REPS, |raw, _| {
                    context
                        .wrap(raw)
                        .quantize_rows((&xs, 0), 1, cols, &scratch, residual)
                        .map(|_| ())
                })?;
                println!(
                    "cols {cols}, quantize, residual {residual}: {:.2} us",
                    quantize_ns / 1e3
                );
                if std::env::var_os(crate::kit::COUNTERS_ENV).is_some() {
                    match bench.counters(10, REPS, &mut rep)? {
                        Ok(counters) => println!("{counters}"),
                        Err(why) => println!("  counters: none ({why})"),
                    }
                }
            }
        }
        Ok(())
    }

    // the kit's grid probe on paged_decode_stream at 2 kv heads of 512, 1024 positions, 32 a workgroup: the 128-thread
    // build (21 us, its 64 workgroups' chains the limit, Run 102 of the backend log) and the 512-thread one that
    // replaced it; the step's reduce rides along, cut with it
    #[test]
    #[ignore = "benchmark"]
    fn diagnose_stream_decode_grid() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const BLOCK: usize = 32;
        const HEADS: usize = 16;
        const KV_HEADS: usize = 2;
        const HEAD: usize = 512;
        const LEN: usize = 1024;
        const CHUNK: usize = 32;
        let device = context.device();
        let bench = crate::kit::Bench::new(device)?;
        let blocks = LEN / BLOCK;
        let cache_bytes = blocks * KV_HEADS * HEAD * BLOCK * 2;
        let kc = Arc::new(Buffer::with_bytes(device, &vec![0x3c; cache_bytes])?);
        let vc = Arc::new(Buffer::with_bytes(device, &vec![0x3c; cache_bytes])?);
        let table: Vec<u8> = (0..blocks as u32).flat_map(u32::to_le_bytes).collect();
        let tables = Arc::new(Buffer::with_bytes(device, &table)?);
        let q = Arc::new(Buffer::with_f32(device, &vec![0.01; HEADS * HEAD])?);
        let out = Arc::new(Buffer::new(device, HEADS * HEAD * 4)?);
        let lens = Arc::new(Buffer::with_bytes(device, &(LEN as u32).to_le_bytes())?);
        let partials = Arc::new(Buffer::new(
            device,
            crate::PagedDecode::partials_bytes(&context, 1, HEADS, HEAD, LEN),
        )?);
        let op = crate::PagedDecode {
            sinks: None,
            shape: ops::CacheShape {
                kv_heads: KV_HEADS,
                head_size: HEAD,
                block_size: BLOCK,
                x: 8,
                f16: true,
                quant: None,
            },
            window: None,
            seqs: 1,
            heads: HEADS,
            max_blocks: blocks,
            max_context: LEN,
            scale: 1.0,
            q: (&q, 0),
            key_cache: &kc,
            value_cache: &vc,
            block_tables: (&tables, 0),
            context_lens: (&lens, 0),
            partials: &partials,
            out: &out,
            half: None,
            softcap: None,
        };
        for build in [
            &context.kernels.paged_decode_stream_c32_f16,
            &context.kernels.paged_decode_stream_wide_c32_f16,
        ] {
            let subject = crate::kit::Subject {
                bytes: 2 * cache_bytes,
                warmup: 10,
                reps: 50,
                ..crate::kit::Subject::shipped(build)
                    .ok_or_else(|| Error::Invalid(format!("{} has no source", build.name())))?
            };
            let diagnosis = bench.diagnose(&subject, |raw, pipeline, _| {
                context
                    .wrap(raw)
                    .paged_decode_at(&op, Some(CHUNK), Some(pipeline))
            })?;
            println!("{}:\n{diagnosis}", build.name());
        }
        Ok(())
    }

    // one decode step's attention over Gemma 4 26B-A4B's f16 caches (sliding: 8 kv heads at 256, a 1024 window;
    // global: 2 kv heads at 512; 12B's 1 at 512, its 16 query heads split over two workgroups) and Qwen4 35B-A3B's (2 kv heads at 256), 16 query heads, at each of paged_decode_stream's chunk sizes and the one it picks;
    // GPU time from the profiler's timestamps (run with VULKAN_KIT_PROFILE set)
    #[test]
    #[ignore = "benchmark"]
    fn decode_attention_at_each_chunk() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        if std::env::var_os(crate::kit::PROFILE_ENV).is_none() {
            eprintln!("skipping: {} unset", crate::kit::PROFILE_ENV);
            return Ok(());
        }
        println!("16-position chunks to {} workgroups", context.stream_wave);
        const REPEATS: usize = 200;
        const BLOCK: usize = 32;
        const HEADS: usize = 16;
        const MAX_CONTEXT: usize = 8192;
        // with VULKAN_KIT_COUNTERS set, each line gets the hardware counters of its step (decode and reduce together)
        let bench = std::env::var_os(crate::kit::COUNTERS_ENV)
            .map(|_| crate::kit::Bench::new(context.device()))
            .transpose()?;
        for (kv_heads, head, window) in [
            (8usize, 256usize, Some(1024usize)),
            (2, 512, None),
            (1, 512, None),
            (2, 256, None),
        ] {
            let blocks = MAX_CONTEXT / BLOCK;
            let cache_bytes = blocks * kv_heads * head * BLOCK * 2;
            let kc = Arc::new(Buffer::with_bytes(
                context.device(),
                &vec![0x3c; cache_bytes],
            )?);
            let vc = Arc::new(Buffer::with_bytes(
                context.device(),
                &vec![0x3c; cache_bytes],
            )?);
            let table: Vec<u8> = (0..blocks as u32).flat_map(u32::to_le_bytes).collect();
            let tables = Arc::new(Buffer::with_bytes(context.device(), &table)?);
            let q = Arc::new(Buffer::with_f32(
                context.device(),
                &vec![0.01; HEADS * head],
            )?);
            let out = Arc::new(Buffer::new(context.device(), HEADS * head * 4)?);
            for len in [128usize, 260, 384, 512, 640, 768, 1024, 4096] {
                let lens = Arc::new(Buffer::with_bytes(
                    context.device(),
                    &(len as u32).to_le_bytes(),
                )?);
                let partials = Arc::new(Buffer::new(
                    context.device(),
                    crate::PagedDecode::partials_bytes(&context, 1, HEADS, head, len),
                )?);
                let op = crate::PagedDecode {
                    sinks: None,
                    shape: ops::CacheShape {
                        kv_heads,
                        head_size: head,
                        block_size: BLOCK,
                        x: 8,
                        f16: true,
                        quant: None,
                    },
                    window,
                    seqs: 1,
                    heads: HEADS,
                    max_blocks: blocks,
                    max_context: len,
                    scale: 1.0,
                    q: (&q, 0),
                    key_cache: &kc,
                    value_cache: &vc,
                    block_tables: (&tables, 0),
                    context_lens: (&lens, 0),
                    partials: &partials,
                    out: &out,
                    half: None,
                    softcap: None,
                };
                for chunk in [
                    Some(128),
                    Some(64),
                    Some(32),
                    Some(ops::PAGED_STREAM_WIDE_MIN_CHUNK),
                    None,
                ] {
                    // the partials hold 16-position chunks only to a wave of them
                    if chunk == Some(ops::PAGED_STREAM_WIDE_MIN_CHUNK)
                        && len.div_ceil(ops::PAGED_STREAM_WIDE_MIN_CHUNK) > context.stream_wave
                    {
                        continue;
                    }
                    let run = || -> Result<()> {
                        for _ in 0..REPEATS {
                            context.record(|r| r.paged_decode_at(&op, chunk, None))?;
                        }
                        context.synchronize()
                    };
                    // the clocks ramp on the first runs
                    run()?;
                    run()?;
                    context.take_profile()?;
                    run()?;
                    let mut kernels = context.take_profile()?;
                    kernels.sort_by_key(|k| k.0);
                    let each: Vec<String> = kernels
                        .iter()
                        .map(|(name, count, ns)| {
                            format!("{name} {:.1} us", ns / 1e3 / *count as f64)
                        })
                        .collect();
                    println!(
                        "head {head}, {kv_heads} kv heads, {len} positions, chunk {chunk:?}: {}",
                        each.join(", ")
                    );
                    if let Some(bench) = &bench {
                        match bench.counters(2, REPEATS, &mut |raw, _| {
                            context.wrap(raw).paged_decode_at(&op, chunk, None)
                        })? {
                            Ok(counters) => println!("{counters}"),
                            Err(why) => println!("  counters: none ({why})"),
                        }
                    }
                }
            }
        }
        Ok(())
    }

    // a decode step over quantized caches (Qwen4's 16 query heads over 2, head 256): paged_decode_quant_rows as chosen
    // and at each of its chunks, against the per-value reads it replaced
    #[test]
    #[ignore = "benchmark"]
    fn quantized_decode_attention_compare() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const BLOCK: usize = 32;
        const HEADS: usize = 16;
        const KV_HEADS: usize = 2;
        const HEAD: usize = 256;
        const MAX_CONTEXT: usize = 16_384;
        let bench = crate::kit::Bench::new(context.device())?;
        let blocks = MAX_CONTEXT / BLOCK;
        let table: Vec<u8> = (0..blocks as u32).flat_map(u32::to_le_bytes).collect();
        let tables = Arc::new(Buffer::with_bytes(context.device(), &table)?);
        let q = Arc::new(Buffer::with_f32(
            context.device(),
            &vec![0.01; HEADS * HEAD],
        )?);
        let out = Arc::new(Buffer::new(context.device(), HEADS * HEAD * 4)?);
        for bits in [3u32, 8] {
            let row = HEAD * bits as usize / 8 + HEAD / 16;
            // 0x3c bytes: every code mid-range, every scale an f16 near 1
            let cache = || {
                Buffer::with_bytes(
                    context.device(),
                    &vec![0x3c; blocks * KV_HEADS * BLOCK * row],
                )
            };
            let (kc, vc) = (Arc::new(cache()?), Arc::new(cache()?));
            for len in [1024usize, 4096, 16_384] {
                let lens = Arc::new(Buffer::with_bytes(
                    context.device(),
                    &(len as u32).to_le_bytes(),
                )?);
                let partials = Arc::new(Buffer::new(
                    context.device(),
                    crate::PagedDecode::partials_bytes(&context, 1, HEADS, HEAD, len),
                )?);
                let op = crate::PagedDecode {
                    sinks: None,
                    shape: ops::CacheShape {
                        kv_heads: KV_HEADS,
                        head_size: HEAD,
                        block_size: BLOCK,
                        x: 8,
                        f16: true,
                        quant: Some((bits, bits)),
                    },
                    window: None,
                    seqs: 1,
                    heads: HEADS,
                    max_blocks: blocks,
                    max_context: len,
                    scale: 1.0,
                    q: (&q, 0),
                    key_cache: &kc,
                    value_cache: &vc,
                    block_tables: (&tables, 0),
                    context_lens: (&lens, 0),
                    partials: &partials,
                    out: &out,
                    half: None,
                    softcap: None,
                };
                let (op, context) = (&op, &context);
                let mut variants = vec![
                    crate::kit::Variant::new("quant rows", move |raw, _| {
                        context.wrap(raw).paged_decode_at(op, None, None)
                    }),
                    crate::kit::Variant::new("per-value reads", move |raw, _| {
                        let old = &context.kernels.paged_decode_h256_quant;
                        context
                            .wrap(raw)
                            .paged_decode_at(op, Some(ops::PAGED_CHUNK), Some(old))
                    }),
                ];
                for chunk in [ops::QUANT_ROWS_SHORT_CHUNK, ops::PAGED_CHUNK] {
                    variants.push(crate::kit::Variant::new(
                        format!("chunk {chunk}"),
                        move |raw, _| context.wrap(raw).paged_decode_at(op, Some(chunk), None),
                    ));
                }
                let comparison = bench.compare(&mut variants, &crate::kit::Compare::default())?;
                println!("q{bits} cache, {len} positions:\n{comparison}");
            }
        }
        Ok(())
    }

    // attention at model shapes, a 512-row prompt chunk and a decode step at short to long contexts over f16 caches,
    // each timed by the kit and read against its bound at this device's peaks: the useful multiply-adds (scores and
    // values within each row's causal window) on the fastest unit its pipelines ran on, and the cache bytes it reads
    #[test]
    #[ignore = "benchmark"]
    fn attention_against_its_bounds() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const ROWS: usize = 512;
        const CONTEXTS: [usize; 3] = [4096, 16384, 32768];
        const WARMUP: usize = 3;
        const REPS: usize = 10;
        // name, query heads, kv heads, head size, block, sliding window
        type Shape = (&'static str, usize, usize, usize, usize, Option<usize>);
        const SHAPES: [Shape; 6] = [
            ("Gemma 4 full", 16, 1, 512, 32, None),
            ("Gemma 4 sliding", 16, 8, 256, 32, Some(1024)),
            ("Qwen4 full", 16, 2, 256, 16, None),
            ("GQA head 128", 32, 8, 128, 16, None),
            ("gpt-oss full", 64, 8, 64, 32, None),
            ("gpt-oss sliding", 64, 8, 64, 32, Some(128)),
        ];
        let bench = crate::kit::Bench::new(context.device())?;
        let roofline = bench.roofline()?;
        println!("{roofline}");
        let device = context.device();
        for (name, heads, kv_heads, head, block, window) in SHAPES {
            let max_context = CONTEXTS[CONTEXTS.len() - 1];
            let blocks = max_context / block;
            let shape = ops::CacheShape {
                kv_heads,
                head_size: head,
                block_size: block,
                x: 8,
                f16: true,
                quant: None,
            };
            // 0x3c bytes decode to a finite f16
            let cache_bytes = blocks * kv_heads * head * block * 2;
            let kc = Arc::new(Buffer::with_bytes(device, &vec![0x3c; cache_bytes])?);
            let vc = Arc::new(Buffer::with_bytes(device, &vec![0x3c; cache_bytes])?);
            let table: Vec<u8> = (0..blocks as u32).flat_map(u32::to_le_bytes).collect();
            let tables = Arc::new(Buffer::with_bytes(device, &table)?);
            let q = Arc::new(Buffer::with_f32(device, &vec![0.01; ROWS * heads * head])?);
            let out = Arc::new(Buffer::new(device, ROWS * heads * head * 4)?);
            let scale = 1.0 / (head as f32).sqrt();
            for ctx in CONTEXTS {
                let partials = Arc::new(Buffer::new(
                    device,
                    crate::PagedPrefill::partials_bytes(ROWS, heads, head, ctx),
                )?);
                let op = crate::PagedPrefill {
                    shape,
                    window,
                    rows: ROWS,
                    heads,
                    context: ctx,
                    scale,
                    q: (&q, 0),
                    key_cache: &kc,
                    value_cache: &vc,
                    block_table: (&tables, 0),
                    partials: &partials,
                    out: (&out, 0),
                    keep: None,
                    half: None,
                    sinks: None,
                    softcap: None,
                    bidirectional: false,
                    head_major: false,
                };
                let sample = bench.sample(WARMUP, REPS, &mut |raw, _| {
                    context.wrap(raw).paged_prefill(&op)
                });
                let sample = match sample {
                    Ok(sample) => sample,
                    Err(err) => {
                        println!("{name}: {ROWS} rows over {ctx}: not run ({err})");
                        continue;
                    }
                };
                let pairs = ops::causal_pairs(ROWS, ctx, window);
                let macs = (pairs * heads * head * 2) as f64;
                let read = window.map_or(ctx, |w| (w + ROWS - 1).min(ctx));
                let bytes = (read * kv_heads * shape.position_bytes()) as f64;
                let bound = roofline.bound(&sample.units, macs, bytes);
                let kernels: Vec<&str> = sample.units.iter().map(|u| u.0).collect();
                println!(
                    "{name}: {ROWS} rows over {ctx}: {:.2} ms, {:.1} TFLOPS useful, {} [{}]",
                    sample.ns / 1e6,
                    2.0 * macs / sample.ns / 1e3,
                    bound.share(sample.ns),
                    kernels.join(", ")
                );
            }
            for ctx in CONTEXTS {
                let lens = Arc::new(Buffer::with_bytes(device, &(ctx as u32).to_le_bytes())?);
                let partials = Arc::new(Buffer::new(
                    device,
                    crate::PagedDecode::partials_bytes(&context, 1, heads, head, ctx),
                )?);
                let op = crate::PagedDecode {
                    sinks: None,
                    shape,
                    window,
                    seqs: 1,
                    heads,
                    max_blocks: blocks,
                    max_context: ctx,
                    scale,
                    q: (&q, 0),
                    key_cache: &kc,
                    value_cache: &vc,
                    block_tables: (&tables, 0),
                    context_lens: (&lens, 0),
                    partials: &partials,
                    out: &out,
                    half: None,
                    softcap: None,
                };
                let sample = bench.sample(WARMUP, REPS, &mut |raw, _| {
                    context.wrap(raw).paged_decode(&op)
                })?;
                let span = window.map_or(ctx, |w| w.min(ctx));
                let macs = (span * heads * head * 2) as f64;
                let bytes = (span * kv_heads * shape.position_bytes()) as f64;
                let bound = roofline.bound(&sample.units, macs, bytes);
                let kernels: Vec<&str> = sample.units.iter().map(|u| u.0).collect();
                println!(
                    "{name}: decode over {ctx}: {:.1} us, {:.0} GB/s of cache, {} [{}]",
                    sample.ns / 1e3,
                    bytes / sample.ns,
                    bound.share(sample.ns),
                    kernels.join(", ")
                );
            }
        }
        Ok(())
    }

    // the 512-wide cm2 prompt attention against variants of it (`.comp` files, comma-separated, in the env var below,
    // each with `@pairs` where a workgroup takes other than the shipped (row, head) pairs),
    // at Gemma 4's full-attention shape over random f16 caches: a comparison with each variant checked against the
    // shipped kernel's output, then each variant's limiter by its probes (PROBE_NO_K / PROBE_NO_V, where it has them)
    #[test]
    #[ignore = "benchmark"]
    fn prompt_attention_variants_compare() -> Result<()> {
        const VARIANTS_ENV: &str = "INFERENCE_VULKAN_PREFILL_VARIANTS";
        const ROWS: usize = 512;
        const HEADS: usize = 16;
        const KV_HEADS: usize = 1;
        const HEAD: usize = 512;
        const BLOCK: usize = 32;
        const CONTEXTS: [usize; 2] = [4096, 16384];
        // f16 accumulation of scores and values over random inputs, relative to the largest output
        const TOLERANCE: f64 = 1e-2;
        let Some(context) = context() else {
            return Ok(());
        };
        let Ok(list) = std::env::var(VARIANTS_ENV) else {
            eprintln!("skipping: {VARIANTS_ENV} unset");
            return Ok(());
        };
        let device = context.device();
        let bench = crate::kit::Bench::new(device)?;
        let roofline = bench.roofline()?;
        let blocks = CONTEXTS[CONTEXTS.len() - 1] / BLOCK;
        let shape = ops::CacheShape {
            kv_heads: KV_HEADS,
            head_size: HEAD,
            block_size: BLOCK,
            x: 8,
            f16: true,
            quant: None,
        };
        let random_f16 = |n: usize, seed: u64| -> Vec<u8> {
            let mut state = seed;
            (0..n)
                .flat_map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let v = ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
                    half::f16::from_f32(v).to_le_bytes()
                })
                .collect()
        };
        let cache_values = blocks * KV_HEADS * HEAD * BLOCK;
        let kc = Arc::new(Buffer::with_bytes(device, &random_f16(cache_values, 1))?);
        let vc = Arc::new(Buffer::with_bytes(device, &random_f16(cache_values, 2))?);
        // a shuffled block table, as a real cache's
        let table: Vec<u8> = (0..blocks as u32)
            .flat_map(|b| ((b * 7 + 3) % blocks as u32).to_le_bytes())
            .collect();
        let tables = Arc::new(Buffer::with_bytes(device, &table)?);
        let q: Vec<f32> = (0..ROWS * HEADS * HEAD)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
            .collect();
        let q = Arc::new(Buffer::with_f32(device, &q)?);
        let out = Arc::new(Buffer::new(device, ROWS * HEADS * HEAD * 4)?);
        type Build = (String, std::path::PathBuf, Arc<crate::kit::Pipeline>, usize);
        let mut builds: Vec<Build> = Vec::new();
        for entry in list.split(',') {
            let (path, pairs) = match entry.split_once('@') {
                Some((path, pairs)) => (path, pairs.parse().unwrap_or(ops::PREFILL_CM2_WIDE_ROWS)),
                None => (entry, ops::PREFILL_CM2_WIDE_ROWS),
            };
            let path = std::path::PathBuf::from(path);
            let spirv = crate::kit::compile_for(&path, &[], crate::kit::Target::Vulkan13)?;
            let name = path
                .file_stem()
                .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
            let pipeline = bench.pipeline(
                spirv,
                ops::PAGED_PREFILL_BINDINGS,
                ops::PAGED_PREFILL_PUSH_BYTES,
                name.clone(),
            )?;
            if let Some(executable) = pipeline.statistics().and_then(|e| e.first()) {
                println!("{name}: {}", executable.summary());
            }
            builds.push((name, path, pipeline, pairs));
        }
        // the first variant with its K reads stubbed out: a break probe its check must catch
        let mutant = match builds.first() {
            Some((name, path, _, pairs)) => {
                let spirv = crate::kit::compile_for(
                    path,
                    &[("PROBE_NO_K", "")],
                    crate::kit::Target::Vulkan13,
                )?;
                let pipeline = bench.pipeline(
                    spirv,
                    ops::PAGED_PREFILL_BINDINGS,
                    ops::PAGED_PREFILL_PUSH_BYTES,
                    format!("{name}, no k loads"),
                )?;
                Some((pipeline, *pairs))
            }
            None => None,
        };
        for ctx in CONTEXTS {
            let partials = Arc::new(Buffer::new(
                device,
                crate::PagedPrefill::partials_bytes(ROWS, HEADS, HEAD, ctx),
            )?);
            let op = crate::PagedPrefill {
                shape,
                window: None,
                rows: ROWS,
                heads: HEADS,
                context: ctx,
                scale: 1.0 / (HEAD as f32).sqrt(),
                q: (&q, 0),
                key_cache: &kc,
                value_cache: &vc,
                block_table: (&tables, 0),
                partials: &partials,
                out: (&out, 0),
                keep: None,
                half: None,
                sinks: None,
                softcap: None,
                bidirectional: false,
                head_major: false,
            };
            context.record(|r| r.paged_prefill(&op))?;
            context.synchronize()?;
            let want = out.read_f32()?;
            let largest = want.iter().fold(0f32, |m, v| m.max(v.abs())) as f64;
            let check = || -> Result<f64> {
                let got = out.read_f32()?;
                Ok(got
                    .iter()
                    .zip(&want)
                    .map(|(g, w)| (g - w).abs() as f64)
                    .fold(0.0, f64::max)
                    / largest)
            };
            let mut variants = vec![
                crate::kit::Variant::new("shipped", |raw, _| context.wrap(raw).paged_prefill(&op))
                    .checked(check),
            ];
            for (name, _, pipeline, pairs) in &builds {
                variants.push(
                    crate::kit::Variant::new(name.clone(), |raw, _| {
                        context
                            .wrap(raw)
                            .paged_prefill_on(&op, Some((pipeline, *pairs)))
                    })
                    .checked(check),
                );
            }
            if let Some((pipeline, pairs)) = &mutant {
                variants.push(
                    crate::kit::Variant::new("no k loads (break probe)", |raw, _| {
                        context
                            .wrap(raw)
                            .paged_prefill_on(&op, Some((pipeline, *pairs)))
                    })
                    .checked(check)
                    .mutant(),
                );
            }
            let opts = crate::kit::Compare {
                rounds: 3,
                warmup: 2,
                reps: 5,
                tolerance: TOLERANCE,
                serial: true,
            };
            let comparison = bench.compare(&mut variants, &opts)?;
            let pairs = ops::causal_pairs(ROWS, ctx, None);
            let macs = (pairs * HEADS * HEAD * 2) as f64;
            let bytes = (ctx * KV_HEADS * shape.position_bytes()) as f64;
            println!("{ROWS} rows over {ctx}:\n{comparison}");
            for outcome in comparison.outcomes.iter().filter(|o| !o.mutant) {
                let bound = roofline.bound(&outcome.units, macs, bytes);
                println!("  {}: {}", outcome.name, bound.share(outcome.median()));
            }
            // a diagnosis at the shortest context: its probes cost a build and rounds each
            if ctx != CONTEXTS[0] {
                continue;
            }
            for (name, path, _, pairs) in &builds {
                let subject = crate::kit::Subject {
                    source: path,
                    defines: &[],
                    target: crate::kit::Target::Vulkan13,
                    subgroup: None,
                    constants: &[],
                    bindings: ops::PAGED_PREFILL_BINDINGS,
                    push_bytes: ops::PAGED_PREFILL_PUSH_BYTES,
                    bytes: bytes as usize,
                    traffic: op.traffic(
                        pairs / (HEADS / KV_HEADS),
                        crate::PagedPrefill::splits(ROWS, HEADS, HEAD, ctx).0,
                    ),
                    macs: macs as usize,
                    warmup: 2,
                    reps: 5,
                    work_probes: &[("k loads", "PROBE_NO_K"), ("v loads", "PROBE_NO_V")],
                };
                match bench.diagnose(&subject, |raw, pipeline, _| {
                    context
                        .wrap(raw)
                        .paged_prefill_on(&op, Some((pipeline, *pairs)))
                }) {
                    Ok(diagnosis) => println!("{name} over {ctx}:\n{diagnosis}"),
                    Err(err) => println!("{name} over {ctx}: no diagnosis ({err})"),
                }
            }
        }
        Ok(())
    }

    // a 512-token prompt through Gemma 4 26B-A4B's dense Q4_0 projections and Qwen3.6 35B-A3B's Q5_K and Q6_K ones,
    // then a 2048-token chunk through Qwen4 35B-A3B UD-IQ4_XS's Q8_0 and Q5_K ones, a record each as a prompt makes them
    #[test]
    #[ignore = "benchmark"]
    fn prompt_matmul_throughput() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const REPEATS: usize = 40;
        for (ty, rows, cols, tokens) in [
            (BlockType::Q4_0, 2112usize, 2816usize, 512usize),
            (BlockType::Q4_0, 4096, 2816, 512),
            (BlockType::Q4_0, 2816, 4096, 512),
            (BlockType::Q4_0, 8192, 2816, 512),
            (BlockType::Q5K, 8192, 2048, 512),
            (BlockType::Q6K, 8192, 256, 512),
            (BlockType::Q8_0, 2048, 4096, 2048),
            (BlockType::Q8_0, 8192, 2048, 2048),
            (BlockType::Q8_0, 512, 2048, 2048),
            (BlockType::Q5K, 8192, 2048, 2048),
            (BlockType::Q5K, 4096, 2048, 2048),
        ] {
            let len = len(ty, rows, cols);
            let mut pages = Pages::new(len);
            weights(ty, pages.bytes(), rows, cols);
            let weights: Arc<dyn Bound> =
                Arc::new(Buffer::with_bytes(context.device(), &pages.bytes()[..len])?);
            let x: Vec<f32> = (0..tokens * cols).map(|i| (i % 13) as f32 - 6.0).collect();
            let xs = Arc::new(Buffer::with_f32(context.device(), &x)?);
            let ys = Arc::new(Buffer::new(context.device(), tokens * rows * 4)?);
            let scratch = Arc::new(Buffer::new(
                context.device(),
                MatVec::scratch_bytes(tokens, cols, false),
            )?);
            let op = MatVec {
                ty,
                weights: &weights,
                rows,
                cols,
                x: &xs,
                x_offset: 0,
                y: &ys,
                y_offset: 0,
                x_rows: tokens,
                scratch: &scratch,
                residual: false,
                x_half: None,
                y_half: None,
            };
            let run = || -> Result<()> {
                for _ in 0..REPEATS {
                    context.record(|r| r.mat_vec(&op))?;
                }
                context.synchronize()
            };
            run()?;
            let start = std::time::Instant::now();
            run()?;
            let secs = start.elapsed().as_secs_f64() / REPEATS as f64;
            println!(
                "{ty:?} {rows} x {cols} x {tokens}: {:.0} us, {:.2} int8 TOPS",
                secs * 1e6,
                (2 * tokens * rows * cols) as f64 / secs / 1e12
            );
        }
        Ok(())
    }

    // one token's routes through a stack of 128 Q4_0 experts, as decode runs them: up (one activation row for the six
    // routes) and down (a row a route)
    #[test]
    #[ignore = "benchmark"]
    fn expert_matvec_bandwidth_at_decode() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const EXPERTS: usize = 128;
        const REPEATS: usize = 200;
        let ty = BlockType::Q4_0;
        // Nemotron Lightning's up and down (6 routes), then Gemma 4 26B-A4B's fused gate/up and down (8 routes)
        let shapes = [
            (1856usize, 2688usize, 6usize, 6usize),
            (2688, 1856, 6, 1),
            (1408, 2816, 8, 8),
            (2816, 704, 8, 1),
        ];
        for (rows, cols, k, x_div) in shapes {
            let len = EXPERTS * len(ty, rows, cols);
            let mut pages = Pages::new(len);
            weights(ty, pages.bytes(), EXPERTS * rows, cols);
            let weights: Arc<dyn Bound> =
                Arc::new(Buffer::with_bytes(context.device(), &pages.bytes()[..len])?);
            let id_bytes: Vec<u8> = (0..k as u32)
                .flat_map(|j| (j * 21 + 5).to_le_bytes())
                .collect();
            let ids = Arc::new(Buffer::with_bytes(context.device(), &id_bytes)?);
            let x: Vec<f32> = (0..k.div_ceil(x_div) * cols)
                .map(|i| (i % 13) as f32 - 6.0)
                .collect();
            let xs = Arc::new(Buffer::with_f32(context.device(), &x)?);
            let ys = Arc::new(Buffer::new(context.device(), k * rows * 4)?);
            let scratch = Arc::new(Buffer::new(
                context.device(),
                crate::MoeMatVec::scratch_bytes(&context, k, x_div, cols),
            )?);
            let routing = Arc::new(Buffer::new(
                context.device(),
                crate::MoeMatVec::routing_bytes(k, EXPERTS),
            )?);
            let op = crate::MoeMatVec {
                host: None,
                ty,
                weights: &weights,
                experts: EXPERTS,
                rows,
                cols,
                slots: k,
                x_div,
                x: (&xs, 0),
                ids: (&ids, 0),
                y: &ys,
                scratch: &scratch,
                routing: &routing,
                skips: false,
                keep: false,
                x_half: None,
            };
            let run = || -> Result<()> {
                for _ in 0..REPEATS {
                    context.record(|r| r.moe_mat_vec(&op))?;
                }
                context.synchronize()
            };
            run()?;
            let start = std::time::Instant::now();
            run()?;
            let secs = start.elapsed().as_secs_f64() / REPEATS as f64;
            let bytes = k * len / EXPERTS;
            println!(
                "Q4_0 experts {rows} x {cols}, {k} routes: {:.1} us, {:.0} GB/s",
                secs * 1e6,
                bytes as f64 / secs / 1e9
            );
        }
        Ok(())
    }

    // a prompt step's experts: 512 tokens routed to 6 of 128 experts (1856 x 2688, Q5_0), each pass timed on its own
    #[test]
    #[ignore = "benchmark"]
    fn expert_matmul_throughput() -> Result<()> {
        // one shape of the list alone (its index), and routes drawn uniformly (llama.cpp's test-backend-ops perf)
        // where the default is one real prompt layer's
        const BENCH_SHAPE_ENV: &str = "INFERENCE_VULKAN_BENCH_SHAPE";
        const BENCH_EVEN_ENV: &str = "INFERENCE_VULKAN_BENCH_EVEN";
        let Some(context) = context() else {
            return Ok(());
        };
        // the Gemma-sized layers' expert count and prompt; Qwen's run its 256 experts over a 4,096-token chunk
        const EXPERTS: usize = 128;
        const TOKENS: usize = 512;
        const QWEN_EXPERTS: usize = 256;
        const QWEN_TOKENS: usize = 4096;
        const PROMPT_K: usize = 6;
        const REPEATS: usize = 20;
        const BATCH: usize = 40;
        // one 512-token prompt layer's routes an expert, busiest first (18 experts unrouted)
        const PROMPT_ROUTES: [usize; 110] = [
            264, 213, 198, 181, 171, 98, 96, 95, 91, 85, 75, 59, 56, 51, 47, 47, 47, 47, 46, 41,
            40, 39, 36, 35, 35, 32, 31, 30, 30, 29, 28, 27, 27, 26, 25, 23, 22, 22, 22, 21, 21, 20,
            19, 18, 18, 18, 17, 17, 16, 16, 16, 16, 14, 14, 13, 13, 11, 10, 10, 9, 9, 9, 8, 8, 7,
            7, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2,
            2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        ];
        // a hybrid MoE's up (one activation row a token's routes) and down (a row a route) projections, then Gemma 4
        // 26B-A4B's fused gate/up and down over 8 routes (drawn uniformly: PROMPT_ROUTES is a 6-route layer's), then
        // Qwen3.6 35B-A3B's (IQ4_XS gate/up, Q4_K down)
        for (ty, rows, cols, k, x_div, experts, tokens) in [
            (
                BlockType::Q5_0,
                1856usize,
                2688usize,
                PROMPT_K,
                PROMPT_K,
                EXPERTS,
                TOKENS,
            ),
            (
                BlockType::Q4_0,
                1856,
                2688,
                PROMPT_K,
                PROMPT_K,
                EXPERTS,
                TOKENS,
            ),
            (BlockType::Q4_0, 2688, 1856, PROMPT_K, 1, EXPERTS, TOKENS),
            (BlockType::Q4_0, 1408, 2816, 8, 8, EXPERTS, TOKENS),
            (BlockType::Q4_0, 2816, 704, 8, 1, EXPERTS, TOKENS),
            (
                BlockType::IQ4XS,
                1024,
                2048,
                8,
                8,
                QWEN_EXPERTS,
                QWEN_TOKENS,
            ),
            (BlockType::Q4K, 2048, 512, 8, 1, QWEN_EXPERTS, QWEN_TOKENS),
        ]
        .into_iter()
        .enumerate()
        .filter(|(i, _)| std::env::var(BENCH_SHAPE_ENV).map_or(true, |v| v == i.to_string()))
        .map(|(_, shape)| shape)
        {
            let len = experts * len(ty, rows, cols);
            let mut pages = Pages::new(len);
            weights(ty, pages.bytes(), experts * rows, cols);
            let weights: Arc<dyn Bound> =
                Arc::new(Buffer::with_bytes(context.device(), &pages.bytes()[..len])?);
            let slots = tokens * k;
            let mut id_bytes = vec![0u8; slots * 4];
            if std::env::var_os(BENCH_EVEN_ENV).is_some() || k != PROMPT_K {
                let mut state = 0x9e37_79b9u32;
                for t in 0..tokens {
                    let mut picked = Vec::new();
                    while picked.len() < k {
                        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        let e = (state >> 8) as usize % experts;
                        if !picked.contains(&e) {
                            picked.push(e);
                        }
                    }
                    for (j, e) in picked.into_iter().enumerate() {
                        let slot = t * k + j;
                        id_bytes[slot * 4..slot * 4 + 4].copy_from_slice(&(e as u32).to_le_bytes());
                    }
                }
            } else {
                // route i to token i % tokens: an expert's (at most tokens) routes land on distinct tokens
                let mut i = 0;
                for (e, &count) in PROMPT_ROUTES.iter().enumerate() {
                    for _ in 0..count {
                        let slot = (i % tokens) * k + i / tokens;
                        id_bytes[slot * 4..slot * 4 + 4].copy_from_slice(&(e as u32).to_le_bytes());
                        i += 1;
                    }
                }
            }
            let ids = Arc::new(Buffer::with_bytes(context.device(), &id_bytes)?);
            let x: Vec<f32> = (0..slots / x_div * cols)
                .map(|i| (i % 13) as f32 - 6.0)
                .collect();
            let xs = Arc::new(Buffer::with_f32(context.device(), &x)?);
            let ys = Arc::new(Buffer::new(context.device(), slots * rows * 4)?);
            let scratch = Arc::new(Buffer::new(
                context.device(),
                crate::MoeMatVec::scratch_bytes(&context, slots, x_div, cols),
            )?);
            let routing = Arc::new(Buffer::new(
                context.device(),
                crate::MoeMatVec::routing_bytes(slots, experts),
            )?);
            let op = crate::MoeMatVec {
                host: None,
                ty,
                weights: &weights,
                experts,
                rows,
                cols,
                slots,
                x_div,
                x: (&xs, 0),
                ids: (&ids, 0),
                y: &ys,
                scratch: &scratch,
                routing: &routing,
                skips: false,
                keep: false,
                x_half: None,
            };
            // a submit of BATCH back to back, as a prompt records its layers, so its wall time is the GPU's
            let batch = |r: &crate::Recorder<'_>| {
                for _ in 0..BATCH {
                    r.moe_mat_vec(&op)?;
                }
                Ok(())
            };
            context.submit(batch)?;
            let start = std::time::Instant::now();
            for _ in 0..REPEATS {
                context.submit(batch)?;
            }
            let secs = start.elapsed().as_secs_f64() / (REPEATS * BATCH) as f64;
            println!(
                "experts {ty:?} {rows} x {cols}: {:.2} ms a pass, {:.2} int8 TOPS",
                secs * 1e3,
                (2 * slots * rows * cols) as f64 / secs / 1e12
            );
        }
        Ok(())
    }

    // exact f32 products at an MoE router's shape (tokens x hidden against experts x hidden) and two larger ones: the
    // shipped split build against the 32 x 32 and 64 x 64 tiled builds, checked against an f64 product
    #[test]
    #[ignore = "benchmark"]
    fn exact_f32_router_compare() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const TOLERANCE: f64 = 1e-5;
        let bench = crate::kit::Bench::new(context.device())?;
        let device = context.device();
        let slots = device
            .compute_units()
            .zip(context.kernels.matmul_f32_split.workgroups_a_unit(device));
        println!("split build: compute units and workgroups a unit {slots:?}");
        for (tokens, experts, hidden) in [
            (32, 256, 2048),
            (128, 256, 2048),
            (512, 256, 2048),
            (2048, 256, 2048),
            (2048, 128, 2048),
            (8192, 256, 2048),
            (2048, 2048, 2048),
        ] {
            let x: Vec<f32> = (0..tokens * hidden)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
                .collect();
            let w: Vec<f32> = (0..experts * hidden)
                .map(|i| ((i * 53 % 97) as f32 - 48.0) / 480.0)
                .collect();
            let expected: Vec<f64> = (0..tokens * experts)
                .map(|o| {
                    let (t, e) = (o / experts, o % experts);
                    (0..hidden)
                        .map(|h| f64::from(x[t * hidden + h]) * f64::from(w[e * hidden + h]))
                        .sum()
                })
                .collect();
            let scale = expected.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let xs = Arc::new(Buffer::with_f32(device, &x)?);
            let ws = Arc::new(Buffer::with_f32(device, &w)?);
            let outs = (0..3)
                .map(|_| Buffer::new(device, tokens * experts * 4).map(Arc::new))
                .collect::<Result<Vec<_>>>()?;
            let push = push_words(&[1, tokens, experts, hidden, 0, 0, hidden, 1, 0, 0, 1, hidden])?;
            let error = |y: &Arc<Buffer>| -> Result<f64> {
                Ok(y.read_f32()?
                    .iter()
                    .zip(&expected)
                    .map(|(&g, &e)| (f64::from(g) - e).abs() / scale)
                    .fold(0.0, f64::max))
            };
            let (error, context, outs, push, xs, ws) = (&error, &context, &outs, &push, &xs, &ws);
            let tiled = move |raw: &crate::kit::Recorder<'_>,
                              pipeline: &Pipeline,
                              tile: usize,
                              y: &Arc<Buffer>| {
                let r = context.wrap(raw);
                pipeline.dispatch(
                    &r,
                    &[xs.buffer, ws.buffer, y.buffer],
                    push,
                    [
                        experts.div_ceil(tile) as u32,
                        tokens.div_ceil(tile) as u32,
                        1,
                    ],
                );
                r.retain(xs.clone());
                r.retain(ws.clone());
                r.retain(y.clone());
                Ok(())
            };
            let tiled = &tiled;
            let mut variants = vec![
                crate::kit::Variant::new("shipped", move |raw, _| {
                    context.wrap(raw).matmul_f32_exact(&crate::ops::MatMul {
                        batch: 1,
                        m: tokens,
                        n: experts,
                        k: hidden,
                        a: crate::ops::MatOperand {
                            buffer: xs,
                            offset: 0,
                            batch_stride: 0,
                            row_stride: hidden,
                            col_stride: 1,
                        },
                        b: crate::ops::MatOperand {
                            buffer: ws,
                            offset: 0,
                            batch_stride: 0,
                            row_stride: 1,
                            col_stride: hidden,
                        },
                        out: &outs[0],
                    })
                })
                .checked(move || error(&outs[0])),
                crate::kit::Variant::new("tiled 32x32", move |raw, _| {
                    tiled(raw, &context.kernels.matmul_f32_tiled32, 32, &outs[1])
                })
                .checked(move || error(&outs[1])),
                crate::kit::Variant::new("tiled 64x64", move |raw, _| {
                    tiled(raw, &context.kernels.matmul_f32_tiled, 64, &outs[2])
                })
                .checked(move || error(&outs[2])),
            ];
            let comparison = bench.compare(
                &mut variants,
                &crate::kit::Compare {
                    tolerance: TOLERANCE,
                    ..Default::default()
                },
            )?;
            println!("router {tokens} tokens x {experts} experts x {hidden}:\n{comparison}");
        }
        Ok(())
    }

    // A decode's f32 products by matmul_f32_dot's scalar and four-float builds, against the f64 product
    #[test]
    #[ignore = "benchmark"]
    fn f32_dot_compare() -> Result<()> {
        let Some(context) = context() else {
            return Ok(());
        };
        const TOLERANCE: f64 = 1e-5;
        const ROWS: usize = 8;
        let bench = crate::kit::Bench::new(context.device())?;
        for (m, n, k) in [
            (1, 257, 2048),
            (1, 512, 2048),
            (1, 8192, 2048),
            (8, 257, 2048),
        ] {
            let x: Vec<f32> = (0..m * k)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
                .collect();
            let w: Vec<f32> = (0..n * k)
                .map(|i| ((i * 53 % 97) as f32 - 48.0) / 480.0)
                .collect();
            let expected: Vec<f64> = (0..m * n)
                .map(|o| {
                    let (r, c) = (o / n, o % n);
                    (0..k)
                        .map(|h| f64::from(x[r * k + h]) * f64::from(w[c * k + h]))
                        .sum()
                })
                .collect();
            let scale = expected.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
            let xs = Arc::new(Buffer::with_f32(context.device(), &x)?);
            let ws = Arc::new(Buffer::with_f32(context.device(), &w)?);
            let outs = (0..2)
                .map(|_| Buffer::new(context.device(), m * n * 4).map(Arc::new))
                .collect::<Result<Vec<_>>>()?;
            let push = push_words(&[1, m, n, k, 0, 0, k, 1, 0, 0, 1, k])?;
            let error = |y: &Arc<Buffer>| -> Result<f64> {
                Ok(y.read_f32()?
                    .iter()
                    .zip(&expected)
                    .map(|(&g, &e)| (f64::from(g) - e).abs() / scale)
                    .fold(0.0, f64::max))
            };
            let run = |r: &Recorder<'_>,
                       pipeline: &Pipeline,
                       cols: usize,
                       y: &Arc<Buffer>|
             -> Result<()> {
                let groups = m.div_ceil(ROWS) * n.div_ceil(cols);
                let groups_x = crate::ops::grid_x(groups);
                pipeline.dispatch(
                    r,
                    &[xs.buffer, ws.buffer, y.buffer],
                    &push,
                    [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
                );
                r.retain(xs.clone());
                r.retain(ws.clone());
                r.retain(y.clone());
                Ok(())
            };
            let (run, error, context, outs) = (&run, &error, &context, &outs);
            let mut variants = vec![
                crate::kit::Variant::new("scalar", move |raw, _| {
                    run(
                        &context.wrap(raw),
                        &context.kernels.matmul_f32_dot,
                        1,
                        &outs[0],
                    )
                })
                .checked(move || error(&outs[0])),
                crate::kit::Variant::new("vec4", move |raw, _| {
                    run(
                        &context.wrap(raw),
                        &context.kernels.matmul_f32_dot_vec4,
                        1,
                        &outs[1],
                    )
                })
                .checked(move || error(&outs[1])),
            ];
            let comparison = bench.compare(
                &mut variants,
                &crate::kit::Compare {
                    tolerance: TOLERANCE,
                    ..Default::default()
                },
            )?;
            println!("f32 dot m={m} n={n} k={k}:\n{comparison}");
        }
        Ok(())
    }
}
