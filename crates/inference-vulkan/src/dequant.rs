//! bitsandbytes weights (NF4, FP4, and the int8 codes a nested absmax is kept in), HQQ's 4- and 8-bit codes and AFQ's
//! 2-8-bit codes dequantized on the device for the matmul a linear takes.

use std::sync::Arc;

use crate::kit::Buffer;
use crate::{Error, Recorder, Result};

pub(crate) const BNB_DEQUANT_BINDINGS: usize = 4;
pub(crate) const BNB_DEQUANT_PUSH_BYTES: u32 = 7 * 4;
pub(crate) const HQQ_DEQUANT_BINDINGS: usize = 4;
pub(crate) const HQQ_DEQUANT_PUSH_BYTES: u32 = 7 * 4;
pub(crate) const AFQ_DEQUANT_BINDINGS: usize = 4;
pub(crate) const AFQ_DEQUANT_PUSH_BYTES: u32 = 10 * 4;
// afq_dequant.comp's values a thread, and its type codes' width in its `types` word
const AFQ_VALUES: usize = 4;
const AFQ_TYPE_BITS: usize = 2;
const AFQ_BITS: [usize; 5] = [2, 3, 4, 6, 8];
// bnb_dequant's threads a workgroup, each a word of the weight
const DEQUANT_THREADS: usize = 256;
const WORD_BYTES: usize = 4;

/// A bitsandbytes weight's encoding: int8 codes into a 256-entry map, or 4-bit NF4/FP4 nibbles (high nibble first).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BnbKind {
    Int8,
    Fp4,
    Nf4,
}

impl BnbKind {
    /// The values a byte holds.
    pub fn per_byte(self) -> usize {
        match self {
            Self::Int8 => 1,
            Self::Fp4 | Self::Nf4 => 2,
        }
    }

    fn code(self) -> usize {
        match self {
            Self::Int8 => 0,
            Self::Fp4 => 1,
            Self::Nf4 => 2,
        }
    }
}

/// `n` values of a bitsandbytes weight (from byte `w_offset`, whole words) times their f32 absmax (one a `blocksize`
/// values, from `a_offset` floats), int8 codes looked up in `code` (256 floats from `c_offset`), into `out` from
/// element `out_offset` as f32 or `half`.
pub struct BnbDequant<'a> {
    pub kind: BnbKind,
    pub w: &'a Arc<Buffer>,
    pub w_offset: usize,
    pub absmax: &'a Arc<Buffer>,
    pub a_offset: usize,
    pub code: &'a Arc<Buffer>,
    pub c_offset: usize,
    pub n: usize,
    pub blocksize: usize,
    pub out: &'a Arc<Buffer>,
    pub out_offset: usize,
    pub half: Option<crate::Half>,
}

impl BnbDequant<'_> {
    /// Whether the kernel takes `n` values in blocks of `blocksize`: whole words, a word's values in one block.
    pub fn fits(kind: BnbKind, n: usize, blocksize: usize) -> bool {
        let per_word = WORD_BYTES * kind.per_byte();
        n.is_multiple_of(per_word) && blocksize > 0 && blocksize.is_multiple_of(per_word)
    }
}

impl Recorder<'_> {
    /// Records [`BnbDequant`].
    pub fn bnb_dequant(&self, op: &BnbDequant<'_>) -> Result<()> {
        let width = if op.half.is_some() { 2 } else { 4 };
        let bytes = op.n / op.kind.per_byte();
        let blocks = op.n.div_ceil(op.blocksize.max(1));
        let fits = BnbDequant::fits(op.kind, op.n, op.blocksize)
            && op.w_offset.is_multiple_of(WORD_BYTES)
            && op.w.len() >= op.w_offset + bytes
            && op.absmax.len() / 4 >= op.a_offset + blocks
            && (op.kind != BnbKind::Int8 || op.code.len() / 4 >= op.c_offset + 256)
            && op.out.len() >= (op.out_offset + op.n) * width
            && (op.half.is_none() || op.out_offset.is_multiple_of(2));
        if !fits {
            return Err(Error::Invalid(format!(
                "a {:?} dequantization of {} values in blocks of {}",
                op.kind, op.n, op.blocksize
            )));
        }
        if op.n == 0 {
            return Ok(());
        }
        let push = crate::fp8::push(&[
            op.n,
            op.blocksize,
            op.kind.code(),
            op.w_offset / WORD_BYTES,
            op.a_offset,
            op.c_offset,
            op.out_offset,
        ])?;
        self.profile_shape(|| format!("{} {:?} to {}", op.n, op.kind, width * 8), 0);
        self.profile_bytes(bytes + op.n * width);
        let kernels = &self.context.kernels;
        let pipeline = match op.half {
            None => &kernels.bnb_dequant,
            Some(crate::Half::Bf16) => &kernels.bnb_dequant_bf16,
            Some(crate::Half::F16) => &kernels.bnb_dequant_f16,
        };
        let groups = (bytes / WORD_BYTES).div_ceil(DEQUANT_THREADS);
        let groups_x = crate::ops::grid_x(groups);
        pipeline.dispatch(
            self,
            &[op.w.buffer, op.absmax.buffer, op.code.buffer, op.out.buffer],
            &push,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        for buffer in [op.w, op.absmax, op.code, op.out] {
            self.retain(buffer.clone());
        }
        Ok(())
    }
}

/// An HQQ weight's codes (`h` x `w` bytes from byte `w_offset`, 8-bit or 4-bit with row r's low nibbles row `h + r`)
/// as `(code - zero) * scale`, a zero and scale a column (`w` each, from `s_offset` and `z_offset` elements, f32 or
/// `half`), into `out` from element `out_offset` in the scales' dtype.
pub struct HqqDequant<'a> {
    pub bits: usize,
    pub w: &'a Arc<Buffer>,
    pub w_offset: usize,
    pub rows: usize,
    pub cols: usize,
    pub scales: &'a Arc<Buffer>,
    pub s_offset: usize,
    pub zeros: &'a Arc<Buffer>,
    pub z_offset: usize,
    pub out: &'a Arc<Buffer>,
    pub out_offset: usize,
    pub half: Option<crate::Half>,
}

impl HqqDequant<'_> {
    /// Whether the kernel takes `bits`-bit codes `cols` wide: 4 or 8 bits, whole words a row.
    pub fn fits(bits: usize, cols: usize) -> bool {
        matches!(bits, 4 | 8) && cols.is_multiple_of(WORD_BYTES)
    }
}

impl Recorder<'_> {
    /// Records [`HqqDequant`].
    pub fn hqq_dequant(&self, op: &HqqDequant<'_>) -> Result<()> {
        let width = if op.half.is_some() { 2 } else { 4 };
        let codes = op.rows * op.cols;
        let values = codes * (8 / op.bits.max(1));
        let fits = HqqDequant::fits(op.bits, op.cols)
            && op.w_offset.is_multiple_of(WORD_BYTES)
            && op.w.len() >= op.w_offset + codes
            && op.scales.len() / width >= op.s_offset + op.cols
            && op.zeros.len() / width >= op.z_offset + op.cols
            && op.out.len() >= (op.out_offset + values) * width
            && (op.half.is_none() || op.out_offset.is_multiple_of(2));
        if !fits {
            return Err(Error::Invalid(format!(
                "an HQQ {}-bit dequantization of {}x{} codes",
                op.bits, op.rows, op.cols
            )));
        }
        if codes == 0 {
            return Ok(());
        }
        let push = crate::fp8::push(&[
            op.rows,
            op.cols,
            op.bits,
            op.w_offset / WORD_BYTES,
            op.s_offset,
            op.z_offset,
            op.out_offset,
        ])?;
        self.profile_shape(
            || format!("{}x{} hqq{} to {}", op.rows, op.cols, op.bits, width * 8),
            0,
        );
        self.profile_bytes(codes + values * width);
        let kernels = &self.context.kernels;
        let pipeline = match op.half {
            None => &kernels.hqq_dequant,
            Some(crate::Half::Bf16) => &kernels.hqq_dequant_bf16,
            Some(crate::Half::F16) => &kernels.hqq_dequant_f16,
        };
        let groups = (codes / WORD_BYTES).div_ceil(DEQUANT_THREADS);
        let groups_x = crate::ops::grid_x(groups);
        pipeline.dispatch(
            self,
            &[
                op.w.buffer,
                op.scales.buffer,
                op.zeros.buffer,
                op.out.buffer,
            ],
            &push,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        for buffer in [op.w, op.scales, op.zeros, op.out] {
            self.retain(buffer.clone());
        }
        Ok(())
    }
}

/// An AFQ weight's `rows` of `inner` codes (`bits` each, little-endian in u32 words, a row `inner * bits / 32` words
/// from word `w_offset`) as `bias + code * scale`, a scale and bias a `group` codes (`rows * inner / group` each from
/// `s_offset` and `b_offset` elements, f32 or `params`), into `out` from element `out_offset` as f32 or `half`.
pub struct AfqDequant<'a> {
    pub bits: usize,
    pub group: usize,
    pub rows: usize,
    pub inner: usize,
    pub w: &'a Arc<Buffer>,
    pub w_offset: usize,
    pub scales: &'a Arc<Buffer>,
    pub s_offset: usize,
    pub biases: &'a Arc<Buffer>,
    pub b_offset: usize,
    pub params: Option<crate::Half>,
    pub out: &'a Arc<Buffer>,
    pub out_offset: usize,
    pub half: Option<crate::Half>,
}

impl AfqDequant<'_> {
    /// Whether the kernel takes `bits`-bit codes in rows of `inner` and groups of `group`: whole words a row, a
    /// thread's four values in one group.
    pub fn fits(bits: usize, inner: usize, group: usize) -> bool {
        AFQ_BITS.contains(&bits)
            && group.is_multiple_of(AFQ_VALUES)
            && group > 0
            && inner.is_multiple_of(group)
            && (inner * bits).is_multiple_of(32)
    }
}

fn type_code(half: Option<crate::Half>) -> usize {
    match half {
        None => 0,
        Some(crate::Half::Bf16) => 1,
        Some(crate::Half::F16) => 2,
    }
}

impl Recorder<'_> {
    /// Records [`AfqDequant`].
    pub fn afq_dequant(&self, op: &AfqDequant<'_>) -> Result<()> {
        let width = |half: Option<crate::Half>| if half.is_some() { 2 } else { 4 };
        let n = op.rows * op.inner;
        let words = n * op.bits / 32;
        let groups = n / op.group.max(1);
        let fits = AfqDequant::fits(op.bits, op.inner, op.group)
            && op.w.len() / WORD_BYTES >= op.w_offset + words
            && op.scales.len() / width(op.params) >= op.s_offset + groups
            && op.biases.len() / width(op.params) >= op.b_offset + groups
            && op.out.len() >= (op.out_offset + n) * width(op.half)
            && (op.half.is_none() || op.out_offset.is_multiple_of(2));
        if !fits {
            return Err(Error::Invalid(format!(
                "an AFQ dequantization of {} rows of {} {}-bit codes in groups of {}",
                op.rows, op.inner, op.bits, op.group
            )));
        }
        if n == 0 {
            return Ok(());
        }
        let push = crate::fp8::push(&[
            n,
            op.inner,
            op.inner * op.bits / 32,
            op.group,
            op.bits,
            op.w_offset,
            op.s_offset,
            op.b_offset,
            op.out_offset,
            type_code(op.half) | (type_code(op.params) << AFQ_TYPE_BITS),
        ])?;
        self.profile_shape(
            || format!("{n} afq{} to {}", op.bits, width(op.half) * 8),
            0,
        );
        self.profile_bytes(words * WORD_BYTES + n * width(op.half));
        let threads = n / AFQ_VALUES;
        let groups = threads.div_ceil(DEQUANT_THREADS);
        let groups_x = crate::ops::grid_x(groups);
        self.context.kernels.afq_dequant.dispatch(
            self,
            &[
                op.w.buffer,
                op.scales.buffer,
                op.biases.buffer,
                op.out.buffer,
            ],
            &push,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        for buffer in [op.w, op.scales, op.biases, op.out] {
            self.retain(buffer.clone());
        }
        Ok(())
    }
}
