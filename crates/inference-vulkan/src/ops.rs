//! Row ops (RMS norm, softmax, reductions), row selection (index_select, gather) and a strided batched f32 matmul.

use std::sync::Arc;

use crate::Buffer;
use crate::{Error, Half, Recorder, Result};

pub(crate) const BINDINGS: usize = 3;
pub(crate) const ROWS_BINDINGS: usize = 4;
pub(crate) const ROWS_PUSH_BYTES: u32 = 9 * 4;
pub(crate) const ROWS_U32_BINDINGS: usize = 2;
pub(crate) const ROWS_U32_PUSH_BYTES: u32 = 5 * 4;
pub(crate) const NONZERO_COUNT_BINDINGS: usize = 2;
pub(crate) const NONZERO_COUNT_PUSH_BYTES: u32 = 4 * 4;
pub(crate) const NONZERO_WRITE_BINDINGS: usize = 3;
pub(crate) const NONZERO_WRITE_PUSH_BYTES: u32 = ((5 + crate::MAX_DIMS) * 4) as u32;
pub const NONZERO_THREADS: usize = 256;
pub const NONZERO_MAX_GROUPS: usize = 4096;

/// Element format for [`Recorder::nonzero_count`] and [`Recorder::nonzero_write`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum NonZeroMode {
    U8 = 0,
    U32 = 1,
    I64 = 2,
    I16 = 3,
    F16 = 4,
    F32 = 5,
    F64 = 6,
}

/// `(groups, per_wg)` for the two-pass nonzero compaction of `n` elements.
pub fn nonzero_dispatch_shape(n: usize) -> (usize, usize) {
    if n == 0 {
        return (0, NONZERO_THREADS);
    }
    let per_wg = n
        .div_ceil(NONZERO_MAX_GROUPS)
        .next_multiple_of(NONZERO_THREADS)
        .max(NONZERO_THREADS);
    (n.div_ceil(per_wg), per_wg)
}
pub(crate) const ROWS_SPLIT_BINDINGS: usize = 4;
pub(crate) const ROWS_SPLIT_PUSH_BYTES: u32 = 8 * 4;
pub(crate) const SOFTMAX_SPLIT_BINDINGS: usize = 3;
pub(crate) const SOFTMAX_SPLIT_PUSH_BYTES: u32 = 5 * 4;
// a softmax row past this many columns splits into chunks of it across workgroups
const SOFTMAX_SPAN: usize = 4096;
// a reduction of at most this many rows, each this long or longer, splits a row over workgroups of this many values (a
// greedy step's argmax over a 248K vocabulary on one workgroup took ~290 us on a 3090)
const SPLIT_MAX_ROWS: usize = 8;
const SPLIT_MIN_COLS: usize = 32 * 1024;
const SPLIT_SPAN: usize = 4096;
// a reduction over rows this short runs a thread a row, 256 rows a workgroup, rather than a workgroup a row (the
// hyper-connections' sum over 4 streams of a 4096-token chunk: 8M rows, 25 ms a workgroup a row)
const ROWS_PER_THREAD_MAX_COLS: usize = 32;
const ROWS_THREADS: usize = 256;
pub(crate) const INDEX_PUSH_BYTES: u32 = 8 * 4;
pub(crate) const MATMUL_PUSH_BYTES: u32 = 12 * 4;
pub(crate) const CONV2D_PUSH_BYTES: u32 = 20 * 4;
pub(crate) const IM2COL_BINDINGS: usize = 2;
// a dense convolution's window (c_in * k_h * k_w) from which it runs as a matmul over its unfolded input
const UNFOLD_MIN_K: usize = 64;
// the most scratch an f32 convolution run as a matmul takes: a large image's unfolded input runs to gigabytes
pub(crate) const UNFOLD_MAX_BYTES: usize = 512 << 20;
// conv2d_f32's outputs a workgroup
const CONV2D_THREADS: usize = 256;
pub(crate) const MAX_GROUPS_X: usize = 65_535;

// a grid's first dimension for `groups` workgroups, balanced so the last grid row launches almost none past them
pub(crate) fn grid_x(groups: usize) -> usize {
    groups.div_ceil(groups.div_ceil(MAX_GROUPS_X).max(1))
}
const INDEX_THREADS: usize = 256;
const MATMUL_THREADS: usize = 64;
// the inner length from which an output element gets a workgroup of its own, its threads splitting the dot product,
// and from which it does however many outputs there are: below it, more outputs than products keep a thread an output
// (a looped model's 64-wide controllers into 2304 outputs: 34 -> 16 us)
const DOT_MIN_K: usize = 64;
const DOT_ANY_OUTPUTS_K: usize = 128;
// matmul_f32_dot_main.glsl's rows a workgroup
const DOT_ROWS: usize = 8;
// the tiled kernel's output tile, its smallest worthwhile rows and columns, and the batches its grid's z takes
const TILE_M: usize = 64;
const TILE_N: usize = 64;
pub(crate) const TILED_MIN: usize = 16;
// matmul_f32_tiled32's tile, taken below this many 64 x 64 tiles
const SMALL_TILE: usize = 32;
// matmul_f32_split's tile, its rows and columns
const SPLIT_TILE_M: usize = 128;
const SPLIT_TILE_N: usize = 64;
// matmul_f32_cm's tile
const CM_TILE: usize = 128;
// the shortest inner dimension an f32 product takes to the matrix cores: one 16-wide step. A rank-1 product (a RoPE
// table's positions times its frequencies) gains nothing there, and f16 holds integers only to 2048, so its positions
// past that would round (Gemma 4's 262144-row tables, its text parting from llama.cpp's past ~2K tokens)
const CM_MIN_K: usize = 16;
const CM_SMALL_TILE: usize = 64;
// a discrete GPU's matrix-core product with fewer 128 x 128 tiles than this takes 64 x 64 ones (the 3090's 82 SMs ran
// Sortformer's 684 x 512 x 2048 in 24 workgroups, 10 TFLOPS)
const CM_SMALL_BELOW: usize = 160;
const SMALL_TILE_BELOW: usize = 256;
pub(crate) const MAX_GROUPS_Z: usize = 65_535;
const MAX_GROUPS: usize = 4096;

/// A per-row op, numbered as `rows_f32.comp`'s constants.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(u32)]
pub enum RowOp {
    /// `x / sqrt(mean(x^2) + eps) * alpha`
    RmsNorm = 0,
    Softmax = 1,
    Sum = 2,
    Max = 3,
    Min = 4,
    /// the index of the row's largest element (the first of equals), its bits in the f32 output
    ArgMax = 5,
    ArgMin = 6,
    /// `(x - mean(x)) / sqrt(var(x) + eps) * alpha + beta`
    LayerNorm = 7,
}

impl RowOp {
    /// Whether the op writes one value a row rather than a row.
    pub fn reduces(self) -> bool {
        !matches!(self, RowOp::RmsNorm | RowOp::Softmax | RowOp::LayerNorm)
    }
}

/// A direct 2D convolution: `x` `(batch, groups * c_in, i_h, i_w)` at `x_strides`, `w` contiguous `(groups * c_out,
/// c_in, k_h, k_w)`, into a contiguous `(batch, groups * c_out, o_h, o_w)` `out`; zero padding.
pub struct Conv2d<'a> {
    pub batch: usize,
    pub c_in: usize,
    pub c_out: usize,
    pub groups: usize,
    pub i_h: usize,
    pub i_w: usize,
    pub k_h: usize,
    pub k_w: usize,
    pub o_h: usize,
    pub o_w: usize,
    /// along h and w
    pub padding: (usize, usize),
    pub stride: usize,
    pub dilation: usize,
    pub x: At<'a>,
    pub x_strides: [usize; 4],
    pub w: At<'a>,
    pub out: &'a Arc<Buffer>,
}

/// `rows` contiguous rows of `cols` from `x_offset`; `alpha` and `beta` (`cols` from their offsets) are read by the norms
/// alone, `beta` by `LayerNorm`.
pub struct Rows<'a> {
    pub op: RowOp,
    pub rows: usize,
    pub cols: usize,
    pub eps: f32,
    pub x: &'a Arc<Buffer>,
    pub x_offset: usize,
    pub alpha: Option<(&'a Arc<Buffer>, usize)>,
    pub beta: Option<(&'a Arc<Buffer>, usize)>,
    pub out: &'a Arc<Buffer>,
    pub out_offset: usize,
}

impl Rows<'_> {
    /// The words of scratch (a partial value, then a partial index, a slice) a reduction of `rows` rows of `cols`
    /// takes through [`Recorder::rows_split`]; `None` when it runs a row a workgroup.
    pub fn split_scratch_words(op: RowOp, rows: usize, cols: usize) -> Option<usize> {
        (op.reduces() && rows <= SPLIT_MAX_ROWS && cols >= SPLIT_MIN_COLS)
            .then(|| rows * cols.div_ceil(SPLIT_SPAN))
    }

    /// The f32 words of scratch (a max and a sum a chunk) a softmax of `rows` rows of `cols` takes through
    /// [`Recorder::softmax_split`]; `None` when it runs a row a workgroup.
    pub fn softmax_split_words(rows: usize, cols: usize) -> Option<usize> {
        (cols > SOFTMAX_SPAN && rows <= MAX_GROUPS_Z)
            .then(|| rows * cols.div_ceil(SOFTMAX_SPAN) * 2)
    }
}

/// A residual add and the RMS norm of its sum, for a decode's few rows: `sum = x + residual`, `out` its norm times
/// `alpha`, both `rows x cols` from offset 0; see [`AddRmsNorm::fits`]. With `pre` (a weight of `cols` and its eps),
/// x is RMS-normed times it before the add; with `scale` (one value), the sum is times it.
pub struct AddRmsNorm<'a> {
    pub rows: usize,
    pub cols: usize,
    pub eps: f32,
    pub x: At<'a>,
    pub residual: At<'a>,
    pub alpha: At<'a>,
    pub pre: Option<(At<'a>, f32)>,
    pub scale: Option<At<'a>>,
    pub sum: &'a Arc<Buffer>,
    pub out: &'a Arc<Buffer>,
    /// Every buffer holds bf16.
    pub bf16: bool,
}

impl AddRmsNorm<'_> {
    /// Whether the fused kernel takes `rows` rows of `cols`.
    pub fn fits(rows: usize, cols: usize) -> bool {
        rows > 0
            && rows <= crate::kernels::MATVEC_MAX_ROWS
            && cols.is_multiple_of(crate::kernels::BLOCK_VALUES)
            && cols <= RMS_Q8_MAX_COLS
    }
}

// one rms_norm_q8 dispatch (of AddRmsNorm::fits), with the residual and where the sum goes for an add
struct RmsQ8<'a> {
    rows: usize,
    cols: usize,
    eps: f32,
    x: At<'a>,
    alpha: At<'a>,
    out: At<'a>,
    add: Option<(At<'a>, At<'a>)>,
    pre: Option<(At<'a>, f32)>,
    scale: Option<At<'a>>,
    // every float buffer bf16
    bf16: bool,
}

/// Row selection over 32-bit words of `src`, contiguous as `(left, src_dim, right)`, into a contiguous `out`.
/// QSA's kept cells copied from a paged cache into a compact one of the same layout (`qsa_gather.comp`): the cache read
/// as 16-bit units, row-major `(pages, heads, a, block_size, b)`, `rows` rows of `width` cells each through their
/// `table_width`-page table rows, into `blocks_per_row` compact pages a row. Offsets are in the buffers' own units.
pub struct QsaGather<'a> {
    pub heads: usize,
    pub a: usize,
    pub block_size: usize,
    pub b: usize,
    pub rows: usize,
    pub blocks_per_row: usize,
    pub width: usize,
    pub table_width: usize,
    pub cache: At<'a>,
    pub table: At<'a>,
    pub cells: At<'a>,
    pub out: &'a Arc<Buffer>,
}

/// One phase of a host K/V layer's kept-block cache plan (`qsa_cache.comp`): the step clock's advance, the lookup of
/// `rows` rows' groups of four kept cells (`width` a row, `kept` of them real) through their `table_width`-page table
/// rows, the misses' assignment to ways, or every slot emptied. Only the lookup reads `table`, `cells` and `kept`.
pub struct QsaCachePlan<'a> {
    pub phase: QsaCachePhase,
    pub rows: usize,
    pub width: usize,
    pub table_width: usize,
    pub block_size: usize,
    pub sets: usize,
    pub table: At<'a>,
    pub cells: At<'a>,
    pub kept: At<'a>,
    pub owner: &'a Arc<Buffer>,
    pub stamp: &'a Arc<Buffer>,
    pub clock: &'a Arc<Buffer>,
    pub slot_of: &'a Arc<Buffer>,
    pub block_of: &'a Arc<Buffer>,
    pub set_count: &'a Arc<Buffer>,
    pub set_items: &'a Arc<Buffer>,
}

/// [`QsaCachePlan`]'s phases, in the order a step runs the first three.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QsaCachePhase {
    Advance = 0,
    Lookup = 1,
    Assign = 2,
    Clear = 3,
}

/// [`QsaGather`] through a kept-block cache's plan (`qsa_gather_cached.comp`): `slot_of` a group of four cells, and the
/// slots `(slots, heads, a, 4, b)` that hits read and filling misses write.
pub struct QsaGatherCached<'a> {
    pub gather: QsaGather<'a>,
    pub slot_of: &'a Arc<Buffer>,
    pub cached: &'a Arc<Buffer>,
}

/// The cached blocks holding the cells written at `n` i64 `slots` dropped from a kept-block cache's `owner`
/// (`qsa_cache_invalidate.comp`).
pub struct QsaCacheInvalidate<'a> {
    pub n: usize,
    pub sets: usize,
    pub slots: At<'a>,
    pub owner: &'a Arc<Buffer>,
}

pub(crate) const QSA_CACHE_BINDINGS: usize = 10;
pub(crate) const QSA_CACHE_PUSH_BYTES: u32 = 9 * 4;
pub(crate) const QSA_GATHER_CACHED_BINDINGS: usize = 6;
pub(crate) const QSA_INVALIDATE_BINDINGS: usize = 2;
pub(crate) const QSA_INVALIDATE_PUSH_BYTES: u32 = 3 * 4;

/// Rows written into a head-major paged cache `(pages, heads, block_size, row)` (`paged_rows_write.comp`), as 16-bit
/// units: token `t`'s head `h` from `src` `(tokens, heads, row)` to the cell its i64 slot names, a negative one skipped.
/// `slots` is offset in i64s, `src` in 16-bit units; or with `from_f32`, `src` is f32 (offset in floats) rounded to
/// that 16-bit float as it is written.
pub struct PagedRowsWrite<'a> {
    pub tokens: usize,
    pub heads: usize,
    pub block_size: usize,
    pub row: usize,
    pub src: At<'a>,
    pub from_f32: Option<crate::Half>,
    pub slots: At<'a>,
    pub cache: &'a Arc<Buffer>,
}

pub(crate) const ROWS_WRITE_BINDINGS: usize = 3;
pub(crate) const ROWS_WRITE_PUSH_BYTES: u32 = 6 * 4;

/// QSA's kept cells for each of `rows` query rows (`qsa_select_cells.comp`): the `k` complete blocks of `ratio` cells
/// with the highest f32 `scores` `(rows, n_pool)` visible at the row's u32 position, then the tail, as u32 positions in
/// `width` slots a row. With `segments` (above 1, its two `rows * segments * k` scratch buffers), a first pass keeps
/// each segment's top `k` as the row's candidates, so a long row's selection is not one workgroup's work.
pub struct QsaSelectCells<'a> {
    pub rows: usize,
    pub n_pool: usize,
    pub width: usize,
    pub k: usize,
    pub ratio: usize,
    pub scores: At<'a>,
    pub positions: At<'a>,
    pub cells: &'a Arc<Buffer>,
    pub segments: Option<QsaSelectSegments<'a>>,
}

/// [`QsaSelectCells`]'s first pass: `count` segments a row, each one's top `k` scores and blocks.
pub struct QsaSelectSegments<'a> {
    pub count: usize,
    pub candidates: &'a Arc<Buffer>,
    pub blocks: &'a Arc<Buffer>,
}

/// QSA's indexer scores (`qsa_scores.comp`): for each of `rows` f32 query rows `(heads, d)` and each of its sequence's
/// `pools` u32 cells, scale times the sum over heads of relu(q_h . key), the key's 16-bit halves read in place.
pub struct QsaScores<'a> {
    pub rows: usize,
    pub rows_per_seq: usize,
    pub heads: usize,
    pub d: usize,
    pub split: usize,
    pub pools: usize,
    pub scale: f32,
    pub f16: bool,
    pub q: At<'a>,
    pub keys: At<'a>,
    pub keys_hi: At<'a>,
    pub cells: At<'a>,
    pub scores: &'a Arc<Buffer>,
}

impl QsaScores<'_> {
    pub const MAX_HEADS: usize = 16;
    pub const MAX_D: usize = 256;
}

/// QSA's kept cells (`(rows, width)` u32 positions, [`QsaSelectCells`]) as each row's bits, `words` u32 a row of
/// `bits` (zeroed first): what a masked prompt attention reads (`PagedPrefill::keep`).
pub struct QsaKeepBits<'a> {
    pub rows: usize,
    pub width: usize,
    pub words: usize,
    pub cells: At<'a>,
    pub bits: &'a Arc<Buffer>,
}

pub(crate) const QSA_KEEP_BITS_BINDINGS: usize = 2;
pub(crate) const QSA_KEEP_BITS_PUSH_BYTES: u32 = 4 * 4;

/// Rows of `row_words` units from `src` into the rows of `dst` that `indices` names, one an index.
pub struct CopyRows<'a> {
    pub rows: usize,
    /// A row's units: 32-bit words, or 16-bit halves where `halves`.
    pub row_words: usize,
    pub halves: bool,
    pub src: At<'a>,
    pub dst: At<'a>,
    pub indices: At<'a>,
}

pub(crate) const COPY_ROWS_BINDINGS: usize = 3;
pub(crate) const COPY_ROWS_PUSH_BYTES: u32 = 5 * 4;
const COPY_ROWS_THREADS: usize = 256;

/// A QSA decode step's plan: per row, `ratio + 2 + pools` u32s (see `qsa_decode_plan.comp`) from its block table row
/// and context length.
pub struct QsaDecodePlan<'a> {
    pub rows: usize,
    pub table_width: usize,
    pub block_size: usize,
    pub ratio: usize,
    pub k: usize,
    pub pools: usize,
    pub table: At<'a>,
    pub context_lens: At<'a>,
    pub plan: &'a Arc<Buffer>,
}

pub(crate) const QSA_PLAN_BINDINGS: usize = 3;
pub(crate) const QSA_PLAN_PUSH_BYTES: u32 = 8 * 4;
const QSA_PLAN_THREADS: usize = 256;

pub(crate) const QSA_SELECT_BINDINGS: usize = 5;
pub(crate) const QSA_SELECT_PUSH_BYTES: u32 = 10 * 4;
// qsa_select_cells.comp's passes
const QSA_SELECT_DIRECT: usize = 0;
const QSA_SELECT_SEGMENTS: usize = 1;
const QSA_SELECT_CANDIDATES: usize = 2;
pub(crate) const QSA_SCORES_BINDINGS: usize = 5;
pub(crate) const QSA_SCORES_PUSH_BYTES: u32 = 11 * 4;

/// A hyper-connection op over f32 (`hyper.comp`), as CUDA's fused ones.
#[derive(Clone, Copy, Debug)]
pub enum HyperOp {
    /// each `group`-wide slice of `width`-wide rows of `a` RMS-normed (`eps`), times `b` (the `width` scales)
    GroupNorm {
        group: usize,
        width: usize,
        eps: f32,
    },
    /// the mean over `streams` of sigmoid(`a`) * `b`, both `(rows, streams * hidden)`, into `(rows, hidden)`
    Mix { streams: usize, hidden: usize },
    /// silu(`a` * scale)
    ScaledSilu { scale: f32 },
    /// 2 sigmoid(`a` * scale)
    InjectWeights { scale: f32 },
    /// `a` + `b`[row, h] * `c`[row, s] for `a` `(rows, streams * hidden)`, `b` `(rows, hidden)`, `c` `(rows, streams)`
    InjectAdd { streams: usize, hidden: usize },
    /// `a` + sigmoid(`c`[row]) * `b` for `a` and `b` `(rows, hidden)`, `c` `(rows)`
    GatedAdd { hidden: usize },
}

/// [`HyperOp`] over `rows` rows (elements, for the elementwise ops); inputs it does not read may be any buffer.
/// A block's hyper-connection write-back fused with the next block's read norm (`hyper_inject_norm.comp`):
/// `streams_out = streams + output[row, h] * inject[row, s]`, `(rows, streams * hidden)`, and `normed`, each `hidden`
/// slice of it RMS-normed times `scale` `(streams * hidden)`. `hidden` at most [`HYPER_INJECT_NORM_MAX_HIDDEN`].
pub struct HyperInjectNorm<'a> {
    pub rows: usize,
    pub streams: usize,
    pub hidden: usize,
    pub eps: f32,
    pub streams_in: At<'a>,
    pub output: At<'a>,
    pub inject: At<'a>,
    pub scale: At<'a>,
    pub streams_out: &'a Arc<Buffer>,
    pub normed: &'a Arc<Buffer>,
    /// every operand bf16
    pub bf16: bool,
}

/// A MoE layer's route outputs summed by their weights: `y[row]` = sum over `j < k` of `weights[row, j] ys[row k + j]`,
/// `ys` `(rows k, hidden)` f32 or the 16-bit `ys_half` (then `y` the same), `weights` f32 `(rows, k)`, `y`
/// `(rows, hidden)` f32 or the 16-bit `y_half`.
pub struct MoeCombine<'a> {
    pub rows: usize,
    pub k: usize,
    pub hidden: usize,
    pub ys: At<'a>,
    pub weights: At<'a>,
    pub y: &'a Arc<Buffer>,
    pub ys_half: Option<Half>,
    pub y_half: Option<Half>,
}

/// The signed block Hadamard rotation of `rows` rows of `width` values, or with `unfold` its way back.
pub struct HadamardBlocks<'a> {
    pub x: At<'a>,
    pub signs: Option<At<'a>>,
    pub out: &'a Arc<Buffer>,
    pub rows: usize,
    pub width: usize,
    /// a power of two of at most 4096
    pub block: usize,
    /// key heads and the value heads of each, that a folded row groups by key head; (1, 1) for none
    pub heads: (usize, usize),
    pub unfold: bool,
    /// the 16-bit type of `x` and `out`, `None` for f32
    pub half: Option<Half>,
}

/// Which side of [`Recorder::hadamard_32`] holds a 16-bit float.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HadamardHalves {
    None,
    From(Half),
    To(Half),
}

pub struct Hyper<'a> {
    pub op: HyperOp,
    pub rows: usize,
    pub a: At<'a>,
    pub b: At<'a>,
    pub c: At<'a>,
    pub out: &'a Arc<Buffer>,
    /// every operand bf16
    pub bf16: bool,
}

/// `y[m] = W x[m]` for up to [`MatVecExact::MAX_ROWS`] f32 activation rows against a Q8_0 `rows x cols` weight, the
/// activations unquantized (`mat_vec_exact_q8_0.comp`): `y` `(x_rows, rows)` f32. The weight's offset is in u16s, the
/// activations' in vec4s.
pub struct MatVecExact<'a> {
    pub rows: usize,
    pub cols: usize,
    pub x_rows: usize,
    pub weights: At<'a>,
    pub x: At<'a>,
    pub y: &'a Arc<Buffer>,
    /// A second weight over the same activations, its rows and its own output, in the same dispatch.
    pub second: Option<ExactSecond<'a>>,
    /// x and both outputs bf16
    pub bf16: bool,
}

pub struct ExactSecond<'a> {
    pub rows: usize,
    pub weights: At<'a>,
    pub y: &'a Arc<Buffer>,
    /// Written as `2 sigmoid(y * scale)` (a hyper-connection's inject weights) where given.
    pub inject_scale: Option<f32>,
}

impl MatVecExact<'_> {
    pub const MAX_ROWS: usize = 8;
}

pub(crate) const EXACT_BINDINGS: usize = 5;
pub(crate) const EXACT_PUSH_BYTES: u32 = 10 * 4;
// mat_vec_exact_q8_0.comp's workgroup and the threads a Q8_0 block takes
const EXACT_THREADS: usize = 256;
const EXACT_LANES_PER_BLOCK: usize = 4;
// the fewest threads a row takes: one an activation row, which writes its sum
const EXACT_MIN_ROW_THREADS: usize = MatVecExact::MAX_ROWS;
const EXACT_MAX_GROUP_ROWS: usize = EXACT_THREADS / EXACT_MIN_ROW_THREADS;

pub(crate) const HYPER_BINDINGS: usize = 4;
pub(crate) const MOE_COMBINE_PUSH_BYTES: u32 = 5 * 4;
pub(crate) const HYPER_PUSH_BYTES: u32 = 10 * 4;
pub(crate) const HYPER_INJECT_NORM_BINDINGS: usize = 6;
pub(crate) const HYPER_INJECT_NORM_PUSH_BYTES: u32 = 7 * 4;
// hyper_inject_norm.comp's workgroup holds a stream's values in registers: 256 threads of 16
pub const HYPER_INJECT_NORM_MAX_HIDDEN: usize = 1024 * 4;
pub(crate) const HYPER_Q8_BINDINGS: usize = 6;
pub(crate) const HYPER_Q8_PUSH_BYTES: u32 = 12 * 4;

pub(crate) const QSA_GATHER_BINDINGS: usize = 4;
pub(crate) const QSA_GATHER_PUSH_BYTES: u32 = 11 * 4;

pub struct Select<'a> {
    pub left: usize,
    pub src_dim: usize,
    pub right: usize,
    /// ids a (left, right) position selects among
    pub n: usize,
    /// `ids` laid out as the output (gather) rather than `n` ids shared by every position (index_select)
    pub gather: bool,
    pub src: (&'a Arc<Buffer>, usize),
    pub ids: (&'a Arc<Buffer>, usize),
    pub out: &'a Arc<Buffer>,
}

/// One operand of [`MatMul`]: its buffer, first element, and strides between batches, rows and columns.
#[derive(Clone, Copy)]
pub struct MatOperand<'a> {
    pub buffer: &'a Arc<Buffer>,
    pub offset: usize,
    pub batch_stride: usize,
    pub row_stride: usize,
    pub col_stride: usize,
}

/// `out[b] = a[b] (m x k) times b[b] (k x n)`, `out` contiguous.
pub struct MatMul<'a> {
    pub batch: usize,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub a: MatOperand<'a>,
    pub b: MatOperand<'a>,
    pub out: &'a Arc<Buffer>,
}

// a convolution's push constants, as conv2d_push.glsl reads them
fn conv2d_words(op: &Conv2d<'_>) -> Result<Vec<u8>> {
    let [sb, sc, sh, sw] = op.x_strides;
    words(&[
        op.batch,
        op.c_in,
        op.c_out,
        op.groups,
        op.i_h,
        op.i_w,
        op.k_h,
        op.k_w,
        op.o_h,
        op.o_w,
        op.padding.0,
        op.padding.1,
        op.stride,
        op.dilation,
        op.x.1,
        sb,
        sc,
        sh,
        sw,
        op.w.1,
    ])
}

pub(crate) fn words(values: &[usize]) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        let w = u32::try_from(v)
            .map_err(|_| Error::Invalid(format!("kernel constant {v} past u32")))?;
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    Ok(bytes)
}

// both operands run along k from four-value boundaries: the builds that load four at a time apply
fn contiguous_k(op: &MatMul<'_>) -> bool {
    let (a, b) = (op.a, op.b);
    a.col_stride == 1
        && b.row_stride == 1
        && [
            a.offset,
            a.row_stride,
            a.batch_stride,
            b.offset,
            b.col_stride,
            b.batch_stride,
            op.k,
        ]
        .iter()
        .all(|v| v.is_multiple_of(4))
}

impl Recorder<'_> {
    /// A reduction of few long f32 rows over many workgroups ([`Rows::split_scratch_words`]), partials in `values`
    /// and `indices`, then a workgroup a row.
    pub fn rows_split(
        &self,
        op: &Rows<'_>,
        values: &Arc<Buffer>,
        indices: &Arc<Buffer>,
    ) -> Result<()> {
        let Some(words_needed) = Rows::split_scratch_words(op.op, op.rows, op.cols) else {
            return Err(Error::Invalid(format!(
                "a split {:?} of {} rows",
                op.op, op.rows
            )));
        };
        if values.len() < words_needed * 4 || indices.len() < words_needed * 4 {
            return Err(Error::Invalid(
                "a split reduction's scratch is short".into(),
            ));
        }
        let groups = op.cols.div_ceil(SPLIT_SPAN);
        self.profile_shape(
            || format!("{:?} rows={} cols={} split", op.op, op.rows, op.cols),
            op.rows * op.cols,
        );
        for (stage, grid) in [
            (0usize, [groups as u32, op.rows as u32, 1]),
            (1, [op.rows as u32, 1, 1]),
        ] {
            let bytes = words(&[
                op.rows,
                op.cols,
                op.op as usize,
                groups,
                SPLIT_SPAN,
                op.x_offset,
                op.out_offset,
                stage,
            ])?;
            self.context.kernels.rows_split.dispatch(
                self,
                &[op.x.buffer, values.buffer, indices.buffer, op.out.buffer],
                &bytes,
                grid,
            );
        }
        for buffer in [op.x, values, indices, op.out] {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    /// A softmax of long rows over many workgroups ([`Rows::softmax_split_words`]): each chunk's max and sum into
    /// `stats`, then each chunk combines its row's and writes. `half` as [`Self::rows_half`]'s.
    pub fn softmax_split(
        &self,
        op: &Rows<'_>,
        half: Option<Half>,
        stats: &Arc<Buffer>,
    ) -> Result<()> {
        let Some(words_needed) = Rows::softmax_split_words(op.rows, op.cols) else {
            return Err(Error::Invalid(format!(
                "a split softmax of {} rows of {}",
                op.rows, op.cols
            )));
        };
        if op.op != RowOp::Softmax || stats.len() < words_needed * 4 {
            return Err(Error::Invalid(
                "a split softmax takes a softmax and its stats".into(),
            ));
        }
        let groups = op.cols.div_ceil(SOFTMAX_SPAN);
        self.profile_shape(
            || format!("Softmax rows={} cols={} split", op.rows, op.cols),
            op.rows * op.cols,
        );
        let kernels = &self.context.kernels;
        let pipeline = match half {
            None => &kernels.softmax_split_f32,
            Some(Half::Bf16) => &kernels.softmax_split_bf16,
            Some(Half::F16) => &kernels.softmax_split_f16,
        };
        for stage in [0usize, 1] {
            let bytes = words(&[op.cols, SOFTMAX_SPAN, op.x_offset, op.out_offset, stage])?;
            pipeline.dispatch(
                self,
                &[op.x.buffer, stats.buffer, op.out.buffer],
                &bytes,
                [groups as u32, op.rows as u32, 1],
            );
        }
        for buffer in [op.x, stats, op.out] {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn rows_f32(&self, op: &Rows<'_>) -> Result<()> {
        self.rows(op, None)
    }

    /// [`Self::rows_f32`] over 16-bit float rows, `alpha` and `beta`, computed in f32 (an arg reduction's out still
    /// u32s).
    pub fn rows_half(&self, op: &Rows<'_>, half: Half) -> Result<()> {
        self.rows(op, Some(half))
    }

    fn rows(&self, op: &Rows<'_>, half: Option<Half>) -> Result<()> {
        if op.rows == 0 {
            return Ok(());
        }
        let (alpha, alpha_offset) = op.alpha.unwrap_or((op.x, 0));
        if op.op == RowOp::RmsNorm && op.alpha.is_none() {
            return Err(Error::Invalid("an RMS norm takes its alpha".into()));
        }
        if op.op == RowOp::LayerNorm && (op.alpha.is_none() || op.beta.is_none()) {
            return Err(Error::Invalid(
                "a layer norm takes its alpha and beta".into(),
            ));
        }
        let (beta, beta_offset) = op.beta.unwrap_or((op.x, 0));
        // a decode row's norm writes its int8 blocks too, cached for the matvecs that read it
        if matches!(half, None | Some(Half::Bf16))
            && op.op == RowOp::RmsNorm
            && AddRmsNorm::fits(op.rows, op.cols)
            && !Arc::ptr_eq(op.x, op.out)
        {
            return self.rms_norm_q8(&RmsQ8 {
                rows: op.rows,
                cols: op.cols,
                eps: op.eps,
                x: (op.x, op.x_offset),
                alpha: (alpha, alpha_offset),
                out: (op.out, op.out_offset),
                add: None,
                pre: None,
                scale: None,
                bf16: half.is_some(),
            });
        }
        let mut bytes = words(&[op.rows, op.cols, op.op as usize])?;
        bytes.extend_from_slice(&op.eps.to_bits().to_le_bytes());
        let per_thread = op.op.reduces() && op.cols <= ROWS_PER_THREAD_MAX_COLS;
        bytes.extend(words(&[
            op.x_offset,
            alpha_offset,
            op.out_offset,
            beta_offset,
            usize::from(per_thread),
        ])?);
        let groups = if per_thread {
            op.rows.div_ceil(ROWS_THREADS)
        } else {
            op.rows
        };
        let groups_x = grid_x(groups);
        self.profile_shape(
            || format!("{:?} rows={} cols={}", op.op, op.rows, op.cols),
            op.rows * op.cols,
        );
        let kernels = &self.context.kernels;
        let pipeline = match half {
            None => &kernels.rows_f32,
            Some(Half::Bf16) => &kernels.rows_bf16,
            Some(Half::F16) => &kernels.rows_f16,
        };
        pipeline.dispatch(
            self,
            &[op.x.buffer, alpha.buffer, op.out.buffer, beta.buffer],
            &bytes,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        for buffer in [op.x, alpha, op.out, beta] {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn add_rms_norm(&self, op: &AddRmsNorm<'_>) -> Result<()> {
        let len = op.rows * op.cols;
        let size = if op.bf16 { 2 } else { 4 };
        let fits = AddRmsNorm::fits(op.rows, op.cols)
            && op.x.0.len() / size >= op.x.1 + len
            && op.residual.0.len() / size >= op.residual.1 + len
            && op.alpha.0.len() / size >= op.alpha.1 + op.cols
            && op
                .pre
                .is_none_or(|(w, _)| w.0.len() / size >= w.1 + op.cols)
            && op.scale.is_none_or(|s| s.0.len() / size > s.1)
            && op.sum.len() / size >= len
            && op.out.len() / size >= len
            && !Arc::ptr_eq(op.x.0, op.out)
            && !Arc::ptr_eq(op.residual.0, op.out);
        if !fits {
            return Err(Error::Invalid(format!(
                "an add and RMS norm of {} rows of {}",
                op.rows, op.cols
            )));
        }
        self.rms_norm_q8(&RmsQ8 {
            rows: op.rows,
            cols: op.cols,
            eps: op.eps,
            x: op.x,
            alpha: op.alpha,
            out: (op.out, 0),
            add: Some((op.residual, (op.sum, 0))),
            pre: op.pre,
            scale: op.scale,
            bf16: op.bf16,
        })
    }

    // its int8 blocks cached for the matvecs reading `out`
    fn rms_norm_q8(&self, op: &RmsQ8<'_>) -> Result<()> {
        let RmsQ8 {
            rows,
            cols,
            eps,
            x,
            alpha,
            out,
            add,
            pre,
            scale,
            bf16,
        } = *op;
        let q8 = crate::residual::FusedQ8::new(rows, cols);
        let blocks = Arc::new(Buffer::new(out.0.device(), q8.bytes)?);
        // without an add, x stands in for the residual and the sum, neither read nor written; so does alpha for an
        // unused first weight or scale
        let (r, sum) = add.unwrap_or((x, x));
        let (w1, pre_eps) = pre.unwrap_or((alpha, 0.0));
        let factor = scale.unwrap_or(alpha);
        let mut bytes = words(&[rows, cols])?;
        bytes.extend_from_slice(&eps.to_bits().to_le_bytes());
        bytes.extend(words(&[
            x.1,
            alpha.1,
            out.1,
            q8.s_off,
            usize::from(add.is_some()),
            r.1,
            sum.1,
            q8.shift,
            usize::from(pre.is_some()),
        ])?);
        bytes.extend_from_slice(&pre_eps.to_bits().to_le_bytes());
        bytes.extend(words(&[w1.1, usize::from(scale.is_some()), factor.1])?);
        let kernels = &self.context.kernels;
        let pipeline = if bf16 {
            &kernels.rms_norm_q8_bf16
        } else {
            &kernels.rms_norm_q8
        };
        pipeline.dispatch(
            self,
            &[
                x.0.buffer,
                alpha.0.buffer,
                out.0.buffer,
                blocks.buffer,
                blocks.buffer,
                r.0.buffer,
                sum.0.buffer,
                w1.0.buffer,
                factor.0.buffer,
            ],
            &bytes,
            [rows as u32, 1, 1],
        );
        self.context.remember_quantized(
            out.0,
            out.1,
            rows * cols,
            &blocks,
            q8.s_off,
            q8.residual(),
        );
        for buffer in [x.0, alpha.0, out.0, &blocks, r.0, sum.0, w1.0, factor.0] {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn paged_rows_write(&self, op: &PagedRowsWrite<'_>) -> Result<()> {
        let count = op.tokens * op.heads * op.row;
        if count == 0 {
            return Ok(());
        }
        let bytes = words(&[
            op.tokens,
            op.heads,
            op.block_size,
            op.row,
            op.src.1,
            2 * op.slots.1,
        ])?;
        let groups = count.div_ceil(INDEX_THREADS).min(MAX_GROUPS) as u32;
        let kernels = &self.context.kernels;
        let pipeline = match op.from_f32 {
            None => &kernels.paged_rows_write,
            Some(crate::Half::Bf16) => &kernels.paged_rows_write_bf16,
            Some(crate::Half::F16) => &kernels.paged_rows_write_f16,
        };
        pipeline.dispatch(
            self,
            &[op.src.0.buffer, op.slots.0.buffer, op.cache.buffer],
            &bytes,
            [groups, 1, 1],
        );
        for buffer in [op.src.0, op.slots.0, op.cache] {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn copy_rows(&self, op: &CopyRows<'_>) -> Result<()> {
        let count = op.rows * op.row_words;
        if count == 0 {
            return Ok(());
        }
        let unit = if op.halves { 2 } else { 4 };
        if op.src.0.len() / unit < op.src.1 + count
            || op.indices.0.len() / 4 < op.indices.1 + op.rows
        {
            return Err(Error::Invalid(format!(
                "a copy of {} rows of {} words",
                op.rows, op.row_words
            )));
        }
        let bytes = words(&[op.rows, op.row_words, op.src.1, op.dst.1, op.indices.1])?;
        let groups = count.div_ceil(COPY_ROWS_THREADS);
        let groups_x = grid_x(groups);
        let kernels = &self.context.kernels;
        let pipeline = if op.halves {
            &kernels.copy_rows_halves
        } else {
            &kernels.copy_rows
        };
        pipeline.dispatch(
            self,
            &[op.src.0.buffer, op.dst.0.buffer, op.indices.0.buffer],
            &bytes,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        for buffer in [op.src.0, op.dst.0, op.indices.0] {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn qsa_decode_plan(&self, op: &QsaDecodePlan<'_>) -> Result<()> {
        let count = op.rows * (op.ratio + 2 + op.pools);
        if count == 0 {
            return Ok(());
        }
        if op.ratio == 0 || !op.block_size.is_multiple_of(op.ratio) {
            return Err(Error::Invalid(format!(
                "a QSA decode plan of {}-cell blocks over {}-cell pages",
                op.ratio, op.block_size
            )));
        }
        let bytes = words(&[
            op.rows,
            op.table_width,
            op.block_size,
            op.ratio,
            op.k,
            op.pools,
            op.table.1,
            op.context_lens.1,
        ])?;
        let groups = count.div_ceil(QSA_PLAN_THREADS);
        let groups_x = grid_x(groups);
        self.context.kernels.qsa_decode_plan.dispatch(
            self,
            &[op.table.0.buffer, op.context_lens.0.buffer, op.plan.buffer],
            &bytes,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        for buffer in [op.table.0, op.context_lens.0, op.plan] {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn qsa_select_cells(&self, op: &QsaSelectCells<'_>) -> Result<()> {
        if op.rows == 0 {
            return Ok(());
        }
        if op.k == 0 || op.ratio == 0 || op.width < op.k * op.ratio + op.ratio - 1 {
            return Err(Error::Invalid(format!(
                "a QSA selection of {} blocks of {} into {} slots",
                op.k, op.ratio, op.width
            )));
        }
        let push = |mode: usize, segment: usize, n_candidates: usize| {
            words(&[
                op.n_pool,
                op.width,
                op.k,
                op.ratio,
                op.scores.1,
                op.positions.1,
                0,
                mode,
                segment,
                n_candidates,
            ])
        };
        let kernel = &self.context.kernels.qsa_select_cells;
        match &op.segments {
            Some(seg) if seg.count > 1 => {
                let buffers = [
                    op.scores.0.buffer,
                    op.positions.0.buffer,
                    op.cells.buffer,
                    seg.candidates.buffer,
                    seg.blocks.buffer,
                ];
                let n_candidates = seg.count * op.k;
                let segment = op.n_pool.div_ceil(seg.count);
                let bytes = push(QSA_SELECT_SEGMENTS, segment, n_candidates)?;
                kernel.dispatch(
                    self,
                    &buffers,
                    &bytes,
                    [seg.count as u32, op.rows as u32, 1],
                );
                let bytes = push(QSA_SELECT_CANDIDATES, segment, n_candidates)?;
                kernel.dispatch(self, &buffers, &bytes, [op.rows as u32, 1, 1]);
                for buffer in [seg.candidates, seg.blocks] {
                    self.retain(buffer.clone());
                }
            }
            _ => {
                let bytes = push(QSA_SELECT_DIRECT, 0, 0)?;
                let cells = op.cells.buffer;
                kernel.dispatch(
                    self,
                    &[
                        op.scores.0.buffer,
                        op.positions.0.buffer,
                        cells,
                        cells,
                        cells,
                    ],
                    &bytes,
                    [op.rows as u32, 1, 1],
                );
            }
        }
        for buffer in [op.scores.0, op.positions.0, op.cells] {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn qsa_scores(&self, op: &QsaScores<'_>) -> Result<()> {
        if op.rows == 0 || op.pools == 0 {
            return Ok(());
        }
        let aligned = [op.d, op.split, op.keys.1, op.keys_hi.1]
            .iter()
            .all(|v| v % 4 == 0);
        if op.heads > QsaScores::MAX_HEADS || op.d > QsaScores::MAX_D || op.split > op.d || !aligned
        {
            return Err(Error::Invalid(format!(
                "QSA scores over {} heads of {} split at {} (key offsets {}, {})",
                op.heads, op.d, op.split, op.keys.1, op.keys_hi.1
            )));
        }
        let bytes = words(&[
            op.rows_per_seq,
            op.heads,
            op.d,
            op.split,
            op.pools,
            op.scale.to_bits() as usize,
            op.q.1,
            op.keys.1 / 4,
            op.keys_hi.1 / 4,
            op.cells.1,
            0,
        ])?;
        let kernel = if op.f16 {
            &self.context.kernels.qsa_scores_f16
        } else {
            &self.context.kernels.qsa_scores_bf16
        };
        kernel.dispatch(
            self,
            &[
                op.q.0.buffer,
                op.keys.0.buffer,
                op.keys_hi.0.buffer,
                op.cells.0.buffer,
                op.scores.buffer,
            ],
            &bytes,
            [op.pools.div_ceil(256) as u32, op.rows as u32, 1],
        );
        for buffer in [op.q.0, op.keys.0, op.keys_hi.0, op.cells.0, op.scores] {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn mat_vec_exact(&self, op: &MatVecExact<'_>) -> Result<()> {
        let kernels = &self.context.kernels;
        let pipeline = if op.bf16 {
            &kernels.mat_vec_exact_q8_0_bf16
        } else {
            &kernels.mat_vec_exact_q8_0
        };
        self.mat_vec_exact_on(pipeline, EXACT_LANES_PER_BLOCK, op)
    }

    // `mat_vec_exact` on `pipeline`, a build of its shader taking a block in `lanes` threads (variants compare on it)
    pub(crate) fn mat_vec_exact_on(
        &self,
        pipeline: &crate::kit::Pipeline,
        lanes: usize,
        op: &MatVecExact<'_>,
    ) -> Result<()> {
        if op.x_rows == 0 || op.x_rows > MatVecExact::MAX_ROWS || !op.cols.is_multiple_of(32) {
            return Err(Error::Invalid(format!(
                "an exact Q8_0 matvec of {} rows of {} columns",
                op.x_rows, op.cols
            )));
        }
        // an absent second weight binds the first's buffers and takes no rows
        let (rows2, w2, y2, scale) = match &op.second {
            Some(second) => (second.rows, second.weights, second.y, second.inject_scale),
            None => (0, op.weights, op.y, None),
        };
        let mut bytes = words(&[
            op.rows,
            op.cols,
            op.x_rows,
            op.weights.1,
            op.x.1,
            0,
            rows2,
            w2.1,
        ])?;
        bytes.extend_from_slice(&scale.unwrap_or(0.0).to_bits().to_le_bytes());
        // short rows share a workgroup: as many as leave each the threads its blocks take, whole subgroups of any device
        let row_threads = (op.cols / 32 * lanes).next_power_of_two();
        let group_rows =
            (EXACT_THREADS / row_threads.max(EXACT_MIN_ROW_THREADS)).clamp(1, EXACT_MAX_GROUP_ROWS);
        bytes.extend(words(&[group_rows])?);
        let all = op.rows + rows2;
        let groups = all.div_ceil(group_rows);
        let groups_x = grid_x(groups);
        self.profile_shape(
            || format!("m={}+{rows2} n={} k={}", op.rows, op.x_rows, op.cols),
            all * op.cols * op.x_rows,
        );
        pipeline.dispatch(
            self,
            &[
                op.weights.0.buffer,
                op.x.0.buffer,
                op.y.buffer,
                w2.0.buffer,
                y2.buffer,
            ],
            &bytes,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        for buffer in [op.weights.0, op.x.0, op.y, w2.0, y2] {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn hyper_inject_norm(&self, op: &HyperInjectNorm<'_>) -> Result<()> {
        if op.hidden > HYPER_INJECT_NORM_MAX_HIDDEN {
            return Err(Error::Invalid(format!(
                "a fused hyper write-back over {} values a stream",
                op.hidden
            )));
        }
        if op.rows == 0 {
            return Ok(());
        }
        let mut bytes = words(&[op.streams, op.hidden])?;
        bytes.extend_from_slice(&op.eps.to_bits().to_le_bytes());
        bytes.extend(words(&[
            op.streams_in.1,
            op.output.1,
            op.inject.1,
            op.scale.1,
        ])?);
        let buffers = [
            op.streams_in.0,
            op.output.0,
            op.inject.0,
            op.scale.0,
            op.streams_out,
            op.normed,
        ];
        let kernels = &self.context.kernels;
        let pipeline = if op.bf16 {
            &kernels.hyper_inject_norm_bf16
        } else {
            &kernels.hyper_inject_norm
        };
        pipeline.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [op.streams as u32, op.rows as u32, 1],
        );
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn moe_combine(&self, op: &MoeCombine<'_>) -> Result<()> {
        let count = op.rows * op.hidden;
        let y_size = if op.y_half.is_some() { 2 } else { 4 };
        let ys_size = if op.ys_half.is_some() { 2 } else { 4 };
        if op.ys.0.len() / ys_size < op.ys.1 + count * op.k
            || op.weights.0.len() / 4 < op.weights.1 + op.rows * op.k
            || op.y.len() / y_size < count
        {
            return Err(Error::Invalid(format!(
                "a combine of {} rows' {} routes of {}",
                op.rows, op.k, op.hidden
            )));
        }
        if count == 0 {
            return Ok(());
        }
        self.profile_shape(
            || format!("rows={} k={} hidden={}", op.rows, op.k, op.hidden),
            count * op.k,
        );
        let groups = count.div_ceil(INDEX_THREADS);
        let groups_x = grid_x(groups);
        let kernels = &self.context.kernels;
        let pipeline = match (op.ys_half, op.y_half) {
            (None, None) => &kernels.moe_combine,
            (None, Some(Half::Bf16)) => &kernels.moe_combine_bf16,
            (None, Some(Half::F16)) => &kernels.moe_combine_f16,
            (Some(Half::Bf16), Some(Half::Bf16)) => &kernels.moe_combine_bf16_bf16,
            (Some(Half::F16), Some(Half::F16)) => &kernels.moe_combine_f16_f16,
            (ys, y) => {
                return Err(Error::Invalid(format!(
                    "a combine of {ys:?} route outputs into {y:?}"
                )));
            }
        };
        let buffers = [op.ys.0, op.weights.0, op.y];
        pipeline.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &words(&[op.rows, op.k, op.hidden, op.ys.1, op.weights.1])?,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn hyper(&self, op: &Hyper<'_>) -> Result<()> {
        let (mode, n, streams, hidden, group, width, scale) = match op.op {
            HyperOp::GroupNorm { group, width, eps } => (0, 0, 0, 0, group, width, eps),
            HyperOp::Mix { streams, hidden } => (1, op.rows * hidden, streams, hidden, 0, 0, 0.0),
            HyperOp::ScaledSilu { scale } => (2, op.rows, 0, 0, 0, 0, scale),
            HyperOp::InjectWeights { scale } => (3, op.rows, 0, 0, 0, 0, scale),
            HyperOp::InjectAdd { streams, hidden } => {
                (4, op.rows * streams * hidden, streams, hidden, 0, 0, 0.0)
            }
            HyperOp::GatedAdd { hidden } => (5, op.rows * hidden, 0, hidden, 0, 0, 0.0),
        };
        if op.rows == 0 {
            return Ok(());
        }
        self.profile_shape(|| format!("{:?} rows={}", op.op, op.rows), 0);
        let mut bytes = words(&[mode, n, streams, hidden, group, width])?;
        bytes.extend_from_slice(&f32::to_bits(scale).to_le_bytes());
        bytes.extend(words(&[op.a.1, op.b.1, op.c.1])?);
        let grid = if mode == 0 {
            if group == 0 || !width.is_multiple_of(group) {
                return Err(Error::Invalid(format!(
                    "a group norm of {group} over {width}"
                )));
            }
            [(width / group) as u32, op.rows as u32, 1]
        } else {
            let groups = n.div_ceil(INDEX_THREADS);
            let groups_x = grid_x(groups);
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1]
        };
        // a decode-size mix or its scaled SiLU feeds a matvec, so writes its int8 blocks too, cached for it
        if matches!(op.op, HyperOp::Mix { .. } | HyperOp::ScaledSilu { .. })
            && n.is_multiple_of(crate::kernels::BLOCK_VALUES)
            && n <= crate::kernels::FUSED_Q8_MAX
            && ![op.a.0, op.b.0, op.c.0]
                .into_iter()
                .any(|b| Arc::ptr_eq(b, op.out))
        {
            let q8 = crate::residual::FusedQ8::new(1, n);
            let blocks = Arc::new(Buffer::new(op.out.device(), q8.bytes)?);
            bytes.extend(words(&[q8.s_off, q8.shift])?);
            let buffers = [op.a.0, op.b.0, op.c.0, op.out, &blocks, &blocks];
            let threads = n;
            let kernels = &self.context.kernels;
            let pipeline = if op.bf16 {
                &kernels.hyper_q8_bf16
            } else {
                &kernels.hyper_q8
            };
            pipeline.dispatch(
                self,
                &buffers.map(|b| b.buffer),
                &bytes,
                [threads.div_ceil(INDEX_THREADS) as u32, 1, 1],
            );
            self.context
                .remember_quantized(op.out, 0, n, &blocks, q8.s_off, q8.residual());
            for buffer in buffers {
                self.retain(buffer.clone());
            }
            return Ok(());
        }
        let kernels = &self.context.kernels;
        let pipeline = if op.bf16 {
            &kernels.hyper_bf16
        } else {
            &kernels.hyper
        };
        pipeline.dispatch(
            self,
            &[op.a.0.buffer, op.b.0.buffer, op.c.0.buffer, op.out.buffer],
            &bytes,
            grid,
        );
        for buffer in [op.a.0, op.b.0, op.c.0, op.out] {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn qsa_keep_bits(&self, op: &QsaKeepBits<'_>) -> Result<()> {
        let n = op.rows * op.width;
        let bytes = (op.rows * op.words * 4) as u64;
        if op.bits.len() < bytes as usize {
            return Err(Error::Invalid(format!(
                "{} rows of {} keep words in {} bytes",
                op.rows,
                op.words,
                op.bits.len()
            )));
        }
        self.fill(op.bits.buffer, bytes, 0);
        if n == 0 {
            return Ok(());
        }
        let groups = n.div_ceil(INDEX_THREADS);
        let groups_x = grid_x(groups);
        self.context.kernels.qsa_keep_bits.dispatch(
            self,
            &[op.cells.0.buffer, op.bits.buffer],
            &words(&[op.rows, op.width, op.words, op.cells.1])?,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        self.retain(op.cells.0.clone());
        self.retain(op.bits.clone());
        Ok(())
    }

    pub fn qsa_gather(&self, op: &QsaGather<'_>) -> Result<()> {
        let count = op.rows * op.blocks_per_row * op.heads * op.a * op.block_size * op.b;
        if count == 0 {
            return Ok(());
        }
        let bytes = words(&[
            op.heads,
            op.a,
            op.block_size,
            op.b,
            op.rows,
            op.blocks_per_row,
            op.width,
            op.table_width,
            op.cache.1,
            op.table.1,
            op.cells.1,
        ])?;
        let groups = count.div_ceil(INDEX_THREADS).min(MAX_GROUPS) as u32;
        self.context.kernels.qsa_gather.dispatch(
            self,
            &[
                op.cache.0.buffer,
                op.table.0.buffer,
                op.cells.0.buffer,
                op.out.buffer,
            ],
            &bytes,
            [groups, 1, 1],
        );
        for buffer in [op.cache.0, op.table.0, op.cells.0, op.out] {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn qsa_cache_plan(&self, op: &QsaCachePlan<'_>) -> Result<()> {
        let threads = match op.phase {
            QsaCachePhase::Advance | QsaCachePhase::Assign => op.sets,
            QsaCachePhase::Lookup => op.rows * op.width.div_ceil(4),
            QsaCachePhase::Clear => op.sets * 16,
        };
        if threads == 0 {
            return Ok(());
        }
        let bytes = words(&[
            op.phase as usize,
            op.rows,
            op.width,
            op.table_width,
            op.block_size,
            op.sets,
            op.table.1,
            op.cells.1,
            op.kept.1,
        ])?;
        let groups = threads.div_ceil(INDEX_THREADS);
        let groups_x = grid_x(groups);
        let buffers = [
            op.table.0,
            op.cells.0,
            op.kept.0,
            op.owner,
            op.stamp,
            op.clock,
            op.slot_of,
            op.block_of,
            op.set_count,
            op.set_items,
        ];
        self.context.kernels.qsa_cache.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn qsa_gather_cached(&self, op: &QsaGatherCached<'_>) -> Result<()> {
        let g = &op.gather;
        let count = g.rows * g.blocks_per_row * g.heads * g.a * g.block_size * g.b;
        if count == 0 {
            return Ok(());
        }
        let bytes = words(&[
            g.heads,
            g.a,
            g.block_size,
            g.b,
            g.rows,
            g.blocks_per_row,
            g.width,
            g.table_width,
            g.cache.1,
            g.table.1,
            g.cells.1,
        ])?;
        let groups = count.div_ceil(INDEX_THREADS).min(MAX_GROUPS) as u32;
        let buffers = [
            g.cache.0, g.table.0, g.cells.0, op.slot_of, op.cached, g.out,
        ];
        self.context.kernels.qsa_gather_cached.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [groups, 1, 1],
        );
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn qsa_cache_invalidate(&self, op: &QsaCacheInvalidate<'_>) -> Result<()> {
        if op.n == 0 {
            return Ok(());
        }
        let bytes = words(&[op.n, op.sets, op.slots.1])?;
        let groups = op.n.div_ceil(INDEX_THREADS);
        let groups_x = grid_x(groups);
        self.context.kernels.qsa_cache_invalidate.dispatch(
            self,
            &[op.slots.0.buffer, op.owner.buffer],
            &bytes,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        self.retain(op.slots.0.clone());
        self.retain(op.owner.clone());
        Ok(())
    }

    pub fn select_b32(&self, op: &Select<'_>) -> Result<()> {
        self.select(op, &self.context.kernels.index_b32)
    }

    /// [`Self::select_b32`] over 2-byte elements, `right` and the offsets counted in them.
    pub fn select_b16(&self, op: &Select<'_>) -> Result<()> {
        self.select(op, &self.context.kernels.index_b16)
    }

    /// [`Self::select_b32`] over 8-byte elements, `right` and the offsets counted in them.
    pub fn select_b64(&self, op: &Select<'_>) -> Result<()> {
        self.select(op, &self.context.kernels.index_b64)
    }

    /// Row reductions (`Sum`, `Max`, `Min`, `ArgMax`, `ArgMin`) over contiguous u32 rows.
    pub fn rows_u32(
        &self,
        rows: usize,
        cols: usize,
        op: RowOp,
        x: At<'_>,
        out: (&Arc<Buffer>, usize),
    ) -> Result<()> {
        if !op.reduces() {
            return Err(Error::Invalid(format!("rows_u32 does not run {op:?}")));
        }
        if rows == 0 {
            return Ok(());
        }
        let bytes = words(&[rows, cols, op as usize, x.1, out.1])?;
        let groups_x = grid_x(rows);
        self.profile_shape(
            || format!("{op:?} u32 rows={rows} cols={cols}"),
            rows * cols,
        );
        self.context.kernels.rows_u32.dispatch(
            self,
            &[x.0.buffer, out.0.buffer],
            &bytes,
            [groups_x as u32, rows.div_ceil(groups_x) as u32, 1],
        );
        self.retain(x.0.clone());
        self.retain(out.0.clone());
        Ok(())
    }

    /// Pass 1 of nonzero compaction: writes per-workgroup counts into `counts[0..groups]`, returning `groups`.
    pub fn nonzero_count(
        &self,
        n: usize,
        x: At<'_>,
        mode: NonZeroMode,
        counts: &Arc<Buffer>,
    ) -> Result<usize> {
        let (groups, per_wg) = nonzero_dispatch_shape(n);
        if groups == 0 {
            return Ok(0);
        }
        if counts.len() / 4 < groups {
            return Err(Error::Invalid(format!(
                "nonzero_count needs {groups} count words"
            )));
        }
        let bytes = words(&[n, x.1, per_wg, mode as usize])?;
        self.context.kernels.nonzero_count.dispatch(
            self,
            &[x.0.buffer, counts.buffer],
            &bytes,
            [groups as u32, 1, 1],
        );
        self.retain(x.0.clone());
        self.retain(counts.clone());
        Ok(groups)
    }

    /// Pass 2 of nonzero compaction: writes `rank` coordinates per nonzero element into `out` starting at `offsets[wg]`.
    pub fn nonzero_write(
        &self,
        dims: &[usize],
        x: At<'_>,
        mode: NonZeroMode,
        offsets: &Arc<Buffer>,
        out: &Arc<Buffer>,
    ) -> Result<()> {
        if dims.len() > crate::MAX_DIMS {
            return Err(Error::Invalid(format!(
                "nonzero_write rank {} past {}",
                dims.len(),
                crate::MAX_DIMS
            )));
        }
        let n: usize = dims.iter().product();
        let (groups, per_wg) = nonzero_dispatch_shape(n);
        if groups == 0 {
            return Ok(());
        }
        let mut push = vec![n, x.1, per_wg, mode as usize, dims.len()];
        for i in 0..crate::MAX_DIMS {
            push.push(dims.get(i).copied().unwrap_or(0));
        }
        let bytes = words(&push)?;
        self.context.kernels.nonzero_write.dispatch(
            self,
            &[x.0.buffer, offsets.buffer, out.buffer],
            &bytes,
            [groups as u32, 1, 1],
        );
        self.retain(x.0.clone());
        self.retain(offsets.clone());
        self.retain(out.clone());
        Ok(())
    }

    fn select(&self, op: &Select<'_>, pipeline: &crate::kit::Pipeline) -> Result<()> {
        let count = op.left * op.n * op.right;
        if count == 0 {
            return Ok(());
        }
        let bytes = words(&[
            op.left,
            op.src_dim,
            op.right,
            op.n,
            usize::from(op.gather),
            op.src.1,
            op.ids.1,
            0,
        ])?;
        let groups = count.div_ceil(INDEX_THREADS).min(MAX_GROUPS) as u32;
        pipeline.dispatch(
            self,
            &[op.src.0.buffer, op.ids.0.buffer, op.out.buffer],
            &bytes,
            [groups, 1, 1],
        );
        for buffer in [op.src.0, op.ids.0, op.out] {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn conv2d_f32(&self, op: &Conv2d<'_>) -> Result<()> {
        self.conv2d(op, None)
    }

    /// [`Self::conv2d_f32`] over 16-bit float operands, summed in f32.
    pub fn conv2d_half(&self, op: &Conv2d<'_>, half: Half) -> Result<()> {
        self.conv2d(op, Some(half))
    }

    fn conv2d(&self, op: &Conv2d<'_>, half: Option<Half>) -> Result<()> {
        let count = op.batch * op.groups * op.c_out * op.o_h * op.o_w;
        if count == 0 {
            return Ok(());
        }
        if self.conv2d_unfolded(op, half)? {
            return Ok(());
        }
        let bytes = conv2d_words(op)?;
        let groups = count.div_ceil(CONV2D_THREADS);
        let groups_x = grid_x(groups);
        let buffers = [op.x.0, op.w.0, op.out];
        let work = count * op.c_in * op.k_h * op.k_w;
        self.profile_shape(
            || {
                format!(
                    "b={} c={}x{}/{} {}x{} k={}x{} s={}",
                    op.batch,
                    op.c_in,
                    op.c_out,
                    op.groups,
                    op.i_h,
                    op.i_w,
                    op.k_h,
                    op.k_w,
                    op.stride
                )
            },
            work,
        );
        let kernels = &self.context.kernels;
        let pipeline = match half {
            None => &kernels.conv2d_f32,
            Some(Half::Bf16) => &kernels.conv2d_bf16,
            Some(Half::F16) => &kernels.conv2d_f16,
        };
        pipeline.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        self.add_work(work as u64);
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    // a dense convolution as a matmul over its unfolded input, 16-bit ones on matrix cores; whether it took it (a thread
    // an output, the direct kernel ran Sortformer's 192 -> 1536 conv1d at 0.2 TFLOPS)
    fn conv2d_unfolded(&self, op: &Conv2d<'_>, half: Option<Half>) -> Result<bool> {
        let k = op.c_in * op.k_h * op.k_w;
        let n = op.o_h * op.o_w;
        let [sb, sc, sh, sw] = op.x_strides;
        // an f32 kernel of one step reads the input as it lies
        let pointwise = half.is_none()
            && k == op.c_in
            && op.stride == 1
            && op.padding == (0, 0)
            && (op.i_h == 1 || sh == op.i_w * sw);
        if op.groups != 1
            || k < if pointwise { TILED_MIN } else { UNFOLD_MIN_K }
            || op.c_out < TILED_MIN
            || n < TILED_MIN
            || op.batch > MAX_GROUPS_Z
            || half.is_some() && self.context.matmul_coop().is_none()
        {
            return Ok(false);
        }
        let weight = MatOperand {
            buffer: op.w.0,
            offset: op.w.1,
            batch_stride: 0,
            row_stride: k,
            col_stride: 1,
        };
        let product = |b| MatMul {
            batch: op.batch,
            m: op.c_out,
            n,
            k,
            a: weight,
            b,
            out: op.out,
        };
        if pointwise {
            self.matmul_f32_exact(&product(MatOperand {
                buffer: op.x.0,
                offset: op.x.1,
                batch_stride: sb,
                row_stride: sc,
                col_stride: sw,
            }))?;
            return Ok(true);
        }
        let count = op.batch * k * n;
        let bytes = count * if half.is_some() { 2 } else { 4 };
        if half.is_none() && bytes > UNFOLD_MAX_BYTES {
            return Ok(false);
        }
        let cols = Arc::new(Buffer::new(op.out.device(), bytes)?);
        let groups = count.div_ceil(CONV2D_THREADS);
        let groups_x = grid_x(groups);
        let kernels = &self.context.kernels;
        let unfold = match half {
            Some(_) => &kernels.im2col_bf16,
            None => &kernels.im2col_b32,
        };
        unfold.dispatch(
            self,
            &[op.x.0.buffer, cols.buffer],
            &conv2d_words(op)?,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        self.retain(op.x.0.clone());
        self.retain(cols.clone());
        let unfolded = MatOperand {
            buffer: &cols,
            offset: 0,
            batch_stride: k * n,
            row_stride: n,
            col_stride: 1,
        };
        match half {
            Some(half) => self.matmul_half(&product(unfolded), half),
            None => self.matmul_f32_exact(&product(unfolded)).map(|()| true),
        }
    }

    /// [`Self::matmul_f32`] with `op.b` stored as f16 (a weight kept in f16), on matrix cores; `false` (nothing recorded)
    /// where the device has none or the product is too small for their tiles.
    pub fn matmul_f32_half_b(&self, op: &MatMul<'_>) -> Result<bool> {
        let Some(coop) = self.context.coop.as_ref() else {
            return Ok(false);
        };
        self.matmul_cm(op, [&coop.matmul_f32_bh, &coop.matmul_cm64[1]], "half b")
    }

    /// `op` over f32 `a` and `out` and a `half` `b` (a weight kept 16-bit under f32 activations), the sums f32, for the
    /// few-row products the dot kernels take; false for one they don't (widen `b` then).
    pub fn matmul_f32_half_b_dot(&self, op: &MatMul<'_>, half: Half) -> Result<bool> {
        if op.k < DOT_MIN_K || op.m > DOT_ROWS {
            return Ok(false);
        }
        let count = op.batch * op.m * op.n;
        if count == 0 {
            return Ok(true);
        }
        let (a, b) = (op.a, op.b);
        let bytes = words(&[
            op.batch,
            op.m,
            op.n,
            op.k,
            a.offset,
            a.batch_stride,
            a.row_stride,
            a.col_stride,
            b.offset,
            b.batch_stride,
            b.row_stride,
            b.col_stride,
        ])?;
        self.add_work((count as u64).saturating_mul(op.k as u64));
        let kernels = &self.context.kernels;
        let dot = match (half, contiguous_k(op)) {
            (Half::Bf16, false) => &kernels.matmul_f32_bf16_b_dot,
            (Half::Bf16, true) => &kernels.matmul_f32_bf16_b_dot_vec4,
            (Half::F16, false) => &kernels.matmul_f32_f16_b_dot,
            (Half::F16, true) => &kernels.matmul_f32_f16_b_dot_vec4,
        };
        let groups = dot_groups(op);
        let groups_x = grid_x(groups);
        dot.dispatch(
            self,
            &[a.buffer.buffer, b.buffer.buffer, op.out.buffer],
            &bytes,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        for buffer in [a.buffer, b.buffer, op.out] {
            self.retain(buffer.clone());
        }
        Ok(true)
    }

    /// [`Self::matmul_f32`] over 16-bit float operands into an `out` of the same: on matrix cores (the inputs rounded
    /// to f16 as the f32 product's are), and a product too small for their tiles in f32 sums; `false` (nothing
    /// recorded) for a tiled product on a device without them.
    pub fn matmul_half(&self, op: &MatMul<'_>, half: Half) -> Result<bool> {
        let tiled = op.m >= TILED_MIN && op.n >= TILED_MIN && op.batch <= MAX_GROUPS_Z;
        if tiled {
            return match self.context.coop.as_ref() {
                Some(coop) => match half {
                    Half::Bf16 => {
                        self.matmul_cm(op, [&coop.matmul_bf16_cm, &coop.matmul_cm64[2]], "bf16")
                    }
                    Half::F16 => {
                        self.matmul_cm(op, [&coop.matmul_f16_cm, &coop.matmul_cm64[3]], "f16")
                    }
                },
                None => Ok(false),
            };
        }
        let count = op.batch * op.m * op.n;
        if count == 0 {
            return Ok(true);
        }
        let (a, b) = (op.a, op.b);
        let bytes = words(&[
            op.batch,
            op.m,
            op.n,
            op.k,
            a.offset,
            a.batch_stride,
            a.row_stride,
            a.col_stride,
            b.offset,
            b.batch_stride,
            b.row_stride,
            b.col_stride,
        ])?;
        let buffers = [a.buffer.buffer, b.buffer.buffer, op.out.buffer];
        let work = (count as u64).saturating_mul(op.k as u64);
        self.add_work(work);
        let kernels = &self.context.kernels;
        let vec4 = contiguous_k(op);
        let (dot, simple) = match (half, vec4) {
            (Half::Bf16, false) => (&kernels.matmul_bf16_dot, &kernels.matmul_bf16),
            (Half::Bf16, true) => (&kernels.matmul_bf16_dot_vec4, &kernels.matmul_bf16),
            (Half::F16, false) => (&kernels.matmul_f16_dot, &kernels.matmul_f16),
            (Half::F16, true) => (&kernels.matmul_f16_dot_vec4, &kernels.matmul_f16),
        };
        if op.k >= DOT_MIN_K {
            let groups = dot_groups(op);
            let groups_x = grid_x(groups);
            dot.dispatch(
                self,
                &buffers,
                &bytes,
                [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
            );
        } else {
            let groups = count.div_ceil(MATMUL_THREADS).min(MAX_GROUPS) as u32;
            simple.dispatch(self, &buffers, &bytes, [groups, 1, 1]);
        }
        for buffer in [a.buffer, b.buffer, op.out] {
            self.retain(buffer.clone());
        }
        Ok(true)
    }

    // `builds`: the 128 x 128 tile's, then the 64 x 64 one's
    fn matmul_cm(
        &self,
        op: &MatMul<'_>,
        builds: [&crate::kit::Pipeline; 2],
        kind: &str,
    ) -> Result<bool> {
        if op.m < TILED_MIN || op.n < TILED_MIN || op.batch > MAX_GROUPS_Z {
            return Ok(false);
        }
        let (a, b) = (op.a, op.b);
        let bytes = words(&[
            op.batch,
            op.m,
            op.n,
            op.k,
            a.offset,
            a.batch_stride,
            a.row_stride,
            a.col_stride,
            b.offset,
            b.batch_stride,
            b.row_stride,
            b.col_stride,
        ])?;
        let count = op.batch * op.m * op.n;
        self.add_work((count as u64).saturating_mul(op.k as u64));
        self.profile_shape(
            || format!("b={} m={} n={} k={} {kind}", op.batch, op.m, op.n, op.k),
            count * op.k,
        );
        let (pipeline, tile) = self.cm_build(op, builds);
        pipeline.dispatch(
            self,
            &[a.buffer.buffer, b.buffer.buffer, op.out.buffer],
            &bytes,
            [
                op.n.div_ceil(tile) as u32,
                op.m.div_ceil(tile) as u32,
                op.batch as u32,
            ],
        );
        for buffer in [a.buffer, b.buffer, op.out] {
            self.retain(buffer.clone());
        }
        Ok(true)
    }

    // the matrix-core build a product takes, and its tile; 64 x 64 on a discrete GPU alone, the iGPU's unmeasured
    fn cm_build<'p>(
        &self,
        op: &MatMul<'_>,
        [large, small]: [&'p crate::kit::Pipeline; 2],
    ) -> (&'p crate::kit::Pipeline, usize) {
        let tiles = op.n.div_ceil(CM_TILE) * op.m.div_ceil(CM_TILE) * op.batch;
        if !self.context.is_unified() && tiles < CM_SMALL_BELOW {
            (small, CM_SMALL_TILE)
        } else {
            (large, CM_TILE)
        }
    }

    pub fn matmul_f32(&self, op: &MatMul<'_>) -> Result<()> {
        self.matmul_f32_on(op, true)
    }

    /// [`Self::matmul_f32`] off the matrix cores, whose f16 inputs would round an MoE router's logits enough to move
    /// its choice of experts.
    pub fn matmul_f32_exact(&self, op: &MatMul<'_>) -> Result<()> {
        self.matmul_f32_on(op, false)
    }

    fn matmul_f32_on(&self, op: &MatMul<'_>, matrix_cores: bool) -> Result<()> {
        let count = op.batch * op.m * op.n;
        if count == 0 {
            return Ok(());
        }
        let (a, b) = (op.a, op.b);
        let bytes = words(&[
            op.batch,
            op.m,
            op.n,
            op.k,
            a.offset,
            a.batch_stride,
            a.row_stride,
            a.col_stride,
            b.offset,
            b.batch_stride,
            b.row_stride,
            b.col_stride,
        ])?;
        let buffers = [a.buffer.buffer, b.buffer.buffer, op.out.buffer];
        let work = (count as u64).saturating_mul(op.k as u64);
        self.add_work(work);
        self.profile_shape(
            || format!("b={} m={} n={} k={}", op.batch, op.m, op.n, op.k),
            count * op.k,
        );
        // an operand with no batch stride is one matrix the whole batch reads
        let reads = |stride: usize, values: usize| {
            if stride == 0 {
                values
            } else {
                op.batch * values
            }
        };
        self.profile_bytes(
            4 * (reads(a.batch_stride, op.m * op.k) + reads(b.batch_stride, op.n * op.k) + count),
        );
        let tiled = op.m >= TILED_MIN && op.n >= TILED_MIN && op.batch <= MAX_GROUPS_Z;
        let contiguous_k = contiguous_k(op);
        // on an iGPU too, unlike the quantized matmuls: f32 has no int8 dot product to lose to (a 780M's Parakeet
        // encoder products ran ~1 TFLOPS tiled, 1.5-2.4 here)
        if tiled
            && matrix_cores
            && op.k >= CM_MIN_K
            && let Some(coop) = self.context.coop.as_ref()
        {
            let (pipeline, tile) = self.cm_build(op, [&coop.matmul_f32, &coop.matmul_cm64[0]]);
            pipeline.dispatch(
                self,
                &buffers,
                &bytes,
                [
                    op.n.div_ceil(tile) as u32,
                    op.m.div_ceil(tile) as u32,
                    op.batch as u32,
                ],
            );
        } else if tiled && let Some(splits) = self.f32_splits(op) {
            let kernels = &self.context.kernels;
            let pipeline = if contiguous_k {
                &kernels.matmul_f32_split_vec4
            } else {
                &kernels.matmul_f32_split
            };
            let count = op.batch * op.m * op.n;
            // each split's sums in a slice of their own, added in order after: the same output every run
            let parts = (splits > 1)
                .then(|| Buffer::new(op.out.device(), splits * count * 4).map(Arc::new))
                .transpose()?;
            let target = parts.as_ref().map_or(op.out.buffer, |p| p.buffer);
            pipeline.dispatch(
                self,
                &[a.buffer.buffer, b.buffer.buffer, target],
                &bytes,
                [
                    op.n.div_ceil(SPLIT_TILE_N) as u32,
                    op.m.div_ceil(SPLIT_TILE_M) as u32,
                    (op.batch * splits) as u32,
                ],
            );
            if let Some(parts) = parts {
                let groups = count.div_ceil(crate::kernels::SPLIT_K_SUM_THREADS);
                let groups_x = grid_x(groups);
                kernels.split_k_sum.dispatch(
                    self,
                    &[parts.buffer, op.out.buffer],
                    &words(&[count, splits, count, 0])?,
                    [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
                );
                self.retain(parts);
            }
        } else if tiled {
            // a product whose 64 x 64 tiles leave most of the device idle (a router's 128 experts) takes 32 x 32
            let tiles = op.n.div_ceil(TILE_N) * op.m.div_ceil(TILE_M) * op.batch;
            let (pipeline, tile_m, tile_n) = if tiles < SMALL_TILE_BELOW {
                (
                    &self.context.kernels.matmul_f32_tiled32,
                    SMALL_TILE,
                    SMALL_TILE,
                )
            } else {
                (&self.context.kernels.matmul_f32_tiled, TILE_M, TILE_N)
            };
            pipeline.dispatch(
                self,
                &buffers,
                &bytes,
                [
                    op.n.div_ceil(tile_n) as u32,
                    op.m.div_ceil(tile_m) as u32,
                    op.batch as u32,
                ],
            );
        } else if op.k >= DOT_MIN_K && (op.k >= DOT_ANY_OUTPUTS_K || count <= op.k) {
            let groups = dot_groups(op);
            let groups_x = grid_x(groups);
            let kernels = &self.context.kernels;
            let pipeline = if contiguous_k {
                &kernels.matmul_f32_dot_vec4
            } else {
                &kernels.matmul_f32_dot
            };
            pipeline.dispatch(
                self,
                &buffers,
                &bytes,
                [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
            );
        } else {
            let groups = count.div_ceil(MATMUL_THREADS).min(MAX_GROUPS) as u32;
            self.context
                .kernels
                .matmul_f32
                .dispatch(self, &buffers, &bytes, [groups, 1, 1]);
        }
        for buffer in [a.buffer, b.buffer, op.out] {
            self.retain(buffer.clone());
        }
        Ok(())
    }
}

impl Recorder<'_> {
    // the splits of k an f32 product's split build takes, or None where the device's residency is unknown
    fn f32_splits(&self, op: &MatMul<'_>) -> Option<usize> {
        let device = self.context.device();
        let pipeline = &self.context.kernels.matmul_f32_split;
        let slots = device.compute_units()? * pipeline.workgroups_a_unit(device)?;
        let tiles = op.m.div_ceil(SPLIT_TILE_M) * op.n.div_ceil(SPLIT_TILE_N) * op.batch;
        let (splits, _) = crate::kernels::cm2_splits(tiles, op.k, slots as usize);
        (op.batch * splits <= MAX_GROUPS_Z).then_some(splits)
    }
}

fn dot_groups(op: &MatMul<'_>) -> usize {
    op.batch * op.m.div_ceil(DOT_ROWS) * op.n
}

/// A buffer and the element an operand starts at.
pub type At<'a> = (&'a Arc<Buffer>, usize);

pub(crate) const CONV_STEP_BINDINGS: usize = 6;
pub(crate) const CONV_STEP_PUSH_BYTES: u32 = 10 * 4;
// ssm_conv_prompt.comp: prompts of this many tokens or more, kernels this wide or narrower, CH channels a workgroup
const CONV_PROMPT_MIN_SEQ: usize = 2;
const CONV_PROMPT_MAX_KERNEL: usize = 8;
const CONV_PROMPT_CHANNELS: usize = 64;
const CONV_PROMPT_TOKENS: usize = 64;
pub(crate) const SHORT_CONV_STEP_PUSH_BYTES: u32 = 12 * 4;
pub(crate) const ROW_NORM_BINDINGS: usize = 3;
pub(crate) const ROW_NORM_PUSH_BYTES: u32 = 8 * 4;
pub(crate) const DEPTH_MIX_BINDINGS: usize = 4;
pub(crate) const DEPTH_MIX_PUSH_BYTES: u32 = 8 * 4;
// depth_mix.comp's states (the blocks and the current one) and queries at most
const DEPTH_MIX_MAX_STATES: usize = 8;
const DEPTH_MIX_MAX_QUERIES: usize = 4;
// short_conv_step.comp's widest window
const SHORT_CONV_MAX_WIDTH: usize = 8;
pub(crate) const SCAN_STEP_BINDINGS: usize = 10;
pub(crate) const SCAN_STEP_PUSH_BYTES: u32 = 15 * 4;
pub(crate) const ROPE_BINDINGS: usize = 5;
pub(crate) const ROPE_PUSH_BYTES: u32 = 11 * 4;
const ROPE_THREADS: usize = 256;
pub(crate) const QKV_NORM_ROPE_BINDINGS: usize = 12;
pub(crate) const QKV_NORM_ROPE_PUSH_BYTES: u32 = 20 * 4;
const QKV_NORM_ROPE_MAX_HEAD: usize = 512;
pub(crate) const GDN_BINDINGS: usize = 8;
pub(crate) const KDA_BINDINGS: usize = 12;
pub(crate) const KDA_PUSH_BYTES: u32 = 15 * 4;
// kda.comp's threads, a value column each
const KDA_MAX_HEAD: usize = 128;
pub(crate) const RWKV_BINDINGS: usize = 15;
pub(crate) const RWKV_PUSH_BYTES: u32 = 15 * 4;
// the RWKV time-mix kernels' activation and vector slots (rwkv_time_mix.glsl's)
const RWKV_INPUTS: usize = 8;
const RWKV_VECTORS: usize = 5;
// the slots every kernel reads, past which they're optional (QRWKV6 reads no vectors)
const RWKV_REQUIRED_INPUTS: usize = 5;
const RWKV_REQUIRED_VECTORS: usize = 3;
// rwkv7_time_mix.comp's and rwkv6_time_mix.comp's head (their threads), and qrwkv6_time_mix.comp's widest
const RWKV_HEAD: usize = 64;
const QRWKV6_MAX_HEAD: usize = 128;
// rwkv7_time_mix.comp's flags
const RWKV7_HAS_GATE: usize = 1;
const RWKV7_HAS_V_MIX: usize = 2;
const RWKV7_HAS_NORM: usize = 4;
pub(crate) const GDN_PUSH_BYTES: u32 = 14 * 4;
// gdn_recurrence.comp's threads, a value column each, and the key rows a thread's registers hold
const GDN_MAX_HEAD: usize = 128;
// the chunked recurrence (gdn_chunk_*.comp): its head width, tokens a chunk, a chunk's workspace floats, the value
// columns a scan workgroup takes, and the shortest prompt it takes (shorter ones step in order)
const GDN_CHUNKED_HEAD: usize = 128;
const GDN_CHUNK: usize = 64;
const GDN_CHUNK_WS: usize = GDN_CHUNK * GDN_CHUNKED_HEAD * 3 + GDN_CHUNK * GDN_CHUNK + GDN_CHUNK;
const GDN_SCAN_VTILE: usize = 16;
const GDN_CHUNKED_MIN_SEQ: usize = 64;
pub(crate) const GDN_INPUTS_BINDINGS: usize = 10;
pub(crate) const GDN_INPUTS_PUSH_BYTES: u32 = 10 * 4;
pub(crate) const GDN_PREPARE_BINDINGS: usize = 6;
pub(crate) const GDN_PREPARE_PUSH_BYTES: u32 = 2 * 4;
pub(crate) const GDN_SCAN_BINDINGS: usize = 6;
pub(crate) const GDN_SCAN_PUSH_BYTES: u32 = 5 * 4;
// value columns a GDN recurrence workgroup takes (gdn_recurrence.comp's COLS)
const GDN_COLS: usize = 8;
// the scan step's lanes a state row and most states a lane, and the rows a 256-thread workgroup takes
const SCAN_LANES: usize = 32;
const SCAN_MAX_VEC: usize = 8;
/// The most states a scan step's rows take.
pub const SCAN_MAX_STATE: usize = SCAN_LANES * SCAN_MAX_VEC;
/// The states the chunked prompt scan (ssd_head.glsl's STATE) takes.
pub const SCAN_CHUNKED_STATE: usize = 128;
const SCAN_ROWS_PER_GROUP: usize = 256 / SCAN_LANES;
pub(crate) const SSD_BINDINGS: usize = 11;
// the chunked scan's positions a chunk, threads a state-pass workgroup and widest head (ssd_head.glsl's)
const SSD_CHUNK: usize = 32;
const SSD_THREADS: usize = 256;
const SSD_MAX_HEAD_DIM: usize = 128;
/// The shortest sequence a scan with scratch runs chunked; shorter ones step in order.
pub const SSD_MIN_SEQ: usize = 4 * SSD_CHUNK;

/// `seq` steps of Mamba's causal conv on a conv-state pool (`(rows, channels, kernel)` f32, in place), each batch
/// row's state the pool row `slots` names; `x` and `out` are `(batch, seq, channels)`.
pub struct ConvStep<'a> {
    pub batch: usize,
    pub seq: usize,
    pub channels: usize,
    pub kernel: usize,
    pub x: At<'a>,
    pub weight: At<'a>,
    pub bias: Option<At<'a>>,
    pub pool: At<'a>,
    pub slots: At<'a>,
    pub out: &'a Arc<Buffer>,
    /// x, the weight and bias, the pool and out hold bf16.
    pub bf16: bool,
}

/// One decode step of a short causal conv with a residual on a conv-state pool, in place: `x` and `out` are `(batch,
/// channels)`; the pool `(rows, pool_channels, hist)` f32 holds each row's last `hist` inputs, the conv's channels from
/// `channel_off`; `weight` is `(channels, hist + 1)`, the last column the current input's; `taps` (with `heads`) adds
/// `(batch, heads, hist + 1)` weights by lag, each shared by a head's channels. `out` is the sum times `scale`.
pub struct ShortConvStep<'a> {
    pub batch: usize,
    pub channels: usize,
    pub hist: usize,
    pub pool_channels: usize,
    pub channel_off: usize,
    pub heads: usize,
    pub scale: f32,
    pub x: At<'a>,
    pub weight: At<'a>,
    pub taps: Option<At<'a>>,
    pub pool: At<'a>,
    pub slots: At<'a>,
    pub out: &'a Arc<Buffer>,
}

/// Attention over depth: each row's `n` states of `blocks` `(rows, n, width)` then `cur` `(rows, width)`, unit-RMS
/// normed, scored against each of `queries` `(queries, width)` at `1 / sqrt(width)`, softmaxed over the states; their
/// weighted sum into `out` `(rows, queries, width)`. All f32.
pub struct DepthMix<'a> {
    pub rows: usize,
    pub width: usize,
    pub n: usize,
    pub queries: usize,
    pub eps: f32,
    pub blocks: Option<At<'a>>,
    pub cur: At<'a>,
    pub query: At<'a>,
    pub out: &'a Arc<Buffer>,
}

impl DepthMix<'_> {
    /// Whether the kernel takes this many states and queries.
    pub fn supports(n: usize, queries: usize) -> bool {
        n < DEPTH_MIX_MAX_STATES && (1..=DEPTH_MIX_MAX_QUERIES).contains(&queries)
    }
}

/// How [`RowNorm`] rescales a row by its norm.
#[derive(Clone, Copy, Debug)]
pub enum RowNormMode {
    /// down to an L2 norm of at most `threshold` (unchanged below it), `eps` guarding a zero norm
    Clip { threshold: f32, eps: f32 },
    /// to a unit RMS
    Rms { eps: f32 },
}

/// `rows` contiguous f32 rows of `width`, each after an optional scale (row r takes row `r % scale_rows` of a
/// `(scale_rows, width)` table) rescaled by its norm as `mode` says, into `out`.
pub struct RowNorm<'a> {
    pub rows: usize,
    pub width: usize,
    pub mode: RowNormMode,
    pub x: At<'a>,
    pub scale: Option<(At<'a>, usize)>,
    pub out: &'a Arc<Buffer>,
}

/// Mamba-2's gated RMSNorm: `rows` rows of `x` and `gate` (`groups * group_size` f32 each), each value gated by
/// silu(gate), each group normalized by its RMS, and all scaled by `weight` (`groups * group_size`).
pub struct GatedRmsNorm<'a> {
    pub rows: usize,
    pub groups: usize,
    pub group_size: usize,
    pub eps: f32,
    /// Gated DeltaNet's order, the norm of x then the gate, rather than Mamba-2's norm of the gated x
    pub norm_first: bool,
    /// a sigmoid gate rather than SiLU
    pub sigmoid: bool,
    pub x: At<'a>,
    pub gate: At<'a>,
    pub weight: At<'a>,
    pub out: &'a Arc<Buffer>,
    /// x, gate, weight and out hold bf16.
    pub bf16: bool,
}

/// `seq` steps of Mamba's selective scan on a state pool (`(rows, heads, head_dim, state)` f32, in place); `d` and
/// `dt_bias` are `(heads,)` and `a` is `(heads,)` (Mamba-2) or `(heads, state)` when `a_per_state` is set (Mamba-1)
/// from their buffers' first element; `out` is `(batch, seq, heads, head_dim)`.
pub struct ScanStep<'a> {
    pub batch: usize,
    pub seq: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub groups: usize,
    pub state: usize,
    pub a_per_state: bool,
    pub dt_range: [f32; 2],
    pub x: At<'a>,
    pub dt: At<'a>,
    pub a: &'a Arc<Buffer>,
    pub b: At<'a>,
    pub c: At<'a>,
    pub d: &'a Arc<Buffer>,
    pub dt_bias: &'a Arc<Buffer>,
    pub pool: At<'a>,
    pub slots: At<'a>,
    pub out: &'a Arc<Buffer>,
    /// Scratch of [`Self::chunked_scratch_bytes`], with which a sequence of [`SSD_MIN_SEQ`] or more runs as chunked
    /// SSD (each chunk's scan as dot products, only the state carried between chunks in order).
    pub scratch: Option<&'a Arc<Buffer>>,
}

/// Gated DeltaNet's recurrence over `seq` tokens of `batch` sequences from the convolved rows `mixed` (a token's
/// `conv_dim` f32s: q and k `key_dim` each, then v), the gate inputs `b` and `a` `(tokens, v_heads)`, `a_log` and
/// `dt_bias` `(v_heads,)` from their buffers' start; reads `state_in` `(batch, v_heads, head_k, head_v)` key-major, writes
/// the advanced state to `state_out` and `(tokens, v_heads, head_v)` to `out`.
pub struct GdnRecurrence<'a> {
    pub batch: usize,
    pub seq: usize,
    pub k_heads: usize,
    pub v_heads: usize,
    pub head_k: usize,
    pub head_v: usize,
    pub conv_dim: usize,
    pub key_dim: usize,
    pub tiled: bool,
    pub eps: f32,
    pub mixed: At<'a>,
    pub b: At<'a>,
    pub a: At<'a>,
    pub a_log: &'a Arc<Buffer>,
    pub dt_bias: &'a Arc<Buffer>,
    pub state_in: At<'a>,
    /// the advanced state: `state_in`'s own rows (in place) or a fresh buffer's
    pub state_out: At<'a>,
    pub out: &'a Arc<Buffer>,
    /// mixed, b, a and out hold bf16.
    pub bf16: bool,
}

/// Kimi Delta Attention's recurrence and output norm over `batch` sequences of `seq` tokens (kda.comp): q, k, v, f,
/// gate `(batch, seq, heads * head)` and b `(batch, seq, heads)` in the activations' type, dt_bias `(heads * head)`,
/// a_log `(heads)` and norm_w `(head)` f32 from their buffers' start, the state f32 `(rows, heads, head, head)`
/// advanced in place, each sequence's row from `slots` (u32s) or its own index; `head` 64 or 128.
pub struct Kda<'a> {
    pub batch: usize,
    pub seq: usize,
    pub heads: usize,
    pub head: usize,
    /// q, k, v, f, gate and b
    pub inputs: [At<'a>; 6],
    pub dt_bias: &'a Arc<Buffer>,
    pub a_log: &'a Arc<Buffer>,
    pub norm_w: &'a Arc<Buffer>,
    pub slots: Option<At<'a>>,
    pub state: At<'a>,
    pub out: &'a Arc<Buffer>,
    /// the activations' 16-bit float type, f32 without one
    pub half: Option<Half>,
    pub norm_eps: f32,
    /// When set, swaps decay to `lb * sigmoid(exp(a_log) * (f + dt_bias))`.
    pub gate_lower_bound: Option<f32>,
}

impl Kda<'_> {
    /// Whether kda.comp takes heads `head` wide.
    pub fn supports(head: usize) -> bool {
        matches!(head, 64 | KDA_MAX_HEAD)
    }
}

/// Which RWKV time-mix kernel runs, and what [`RwkvTimeMix`]'s slots hold for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RwkvMix {
    /// RWKV-7: r, w, k, v, a, then the gate, the first layer's v and the value mix's LoRA output where present; k_k,
    /// k_a, r_k, then the group norm's weight and bias where present
    Rwkv7,
    /// RWKV-6: r, k, v, the decay before its exps and the gate before its SiLU; time_first and the group norm's weight
    /// and bias
    Rwkv6,
    /// QRWKV6: r, k, v, the decay before its exps and the gate before its sigmoid, k and v `kv_heads` wide; no vectors
    Qrwkv6,
}

/// An RWKV time-mix between its projections and the output projection over `batch` sequences of `seq` tokens
/// (rwkv7_time_mix.comp, rwkv6_time_mix.comp, qrwkv6_time_mix.comp): the activations `(batch, seq, heads * head)` in
/// their type, the vectors `(heads * head)` f32 from their buffers' start, the state f32 `(batch, heads, head, head)`
/// advanced in place.
pub struct RwkvTimeMix<'a> {
    pub mix: RwkvMix,
    pub batch: usize,
    pub seq: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head: usize,
    pub inputs: [Option<At<'a>>; RWKV_INPUTS],
    pub vectors: [Option<&'a Arc<Buffer>>; RWKV_VECTORS],
    pub state: At<'a>,
    pub out: &'a Arc<Buffer>,
    /// the activations' 16-bit float type, f32 without one
    pub half: Option<Half>,
    pub norm_eps: f32,
}

impl RwkvTimeMix<'_> {
    /// Whether `mix`'s kernel takes heads `head` wide.
    pub fn supports(mix: RwkvMix, head: usize) -> bool {
        match mix {
            RwkvMix::Qrwkv6 => matches!(head, RWKV_HEAD | QRWKV6_MAX_HEAD),
            RwkvMix::Rwkv7 | RwkvMix::Rwkv6 => head == RWKV_HEAD,
        }
    }
}

/// Where a RoPE row's cos/sin come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeRows {
    /// The u32 position a token: `positions[b * seq + t]`.
    Positions,
    /// The token's own row (`batch * seq` rows).
    Tokens,
    /// The token's sequence index (`seq` rows).
    Sequence,
}

/// RoPE over `x` `(batch, heads, seq, head_dim)` f32 with `rot`-wide cos/sin rows, into `out` (x's shape).
pub struct Rope<'a> {
    pub batch: usize,
    pub heads: usize,
    pub seq: usize,
    pub head_dim: usize,
    pub rot: usize,
    pub rows: RopeRows,
    pub neox: bool,
    pub x: At<'a>,
    pub cos: At<'a>,
    pub sin: At<'a>,
    pub positions: At<'a>,
    pub out: &'a Arc<Buffer>,
    /// x, the tables and out hold bf16
    pub bf16: bool,
}

/// Per-head RMS norms of q, k and v `(batch, heads, seq, head_dim)` f32 (k and v the same heads), q and k then rotated
/// with `rot`-wide cos/sin rows at each token's position: [`Rope`] after three norms, in one dispatch.
pub struct QkvNormRope<'a> {
    pub batch: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub seq: usize,
    pub head_dim: usize,
    pub rot: usize,
    pub neox: bool,
    pub q: (At<'a>, At<'a>, f32),
    pub k: (At<'a>, At<'a>, f32),
    pub v: (At<'a>, At<'a>, f32),
    pub cos: At<'a>,
    pub sin: At<'a>,
    pub positions: At<'a>,
    pub out: [&'a Arc<Buffer>; 3],
}

impl QkvNormRope<'_> {
    /// Whether the kernel takes this many head rows (q's and k's and v's), this wide, with this many rotated pairs.
    pub fn fits(head_rows: usize, head_dim: usize, rot: usize) -> bool {
        head_rows <= MAX_GROUPS_X
            && (1..=QKV_NORM_ROPE_MAX_HEAD).contains(&head_dim)
            && rot > 0
            && 2 * rot <= head_dim
    }
}

impl GdnRecurrence<'_> {
    /// Whether the kernel takes heads of these widths.
    pub fn supports(head_k: usize, head_v: usize) -> bool {
        (1..=GDN_MAX_HEAD).contains(&head_k) && (1..=GDN_MAX_HEAD).contains(&head_v)
    }
}

impl ScanStep<'_> {
    /// The scratch a chunked scan of this shape takes, or `None` where it steps in order.
    pub fn chunked_scratch_bytes(
        batch: usize,
        seq: usize,
        heads: usize,
        head_dim: usize,
    ) -> Option<usize> {
        if seq < SSD_MIN_SEQ || head_dim > SSD_MAX_HEAD_DIM {
            return None;
        }
        let chunks = seq.div_ceil(SSD_CHUNK);
        let bytes = batch * chunks * heads * (SSD_CHUNK + head_dim * SCAN_CHUNKED_STATE) * 4;
        (bytes as u64 <= crate::kit::MAX_BINDING_BYTES).then_some(bytes)
    }
}

/// A route id an expert matvec whose [`MoeMatVec::skips`] is set gives zeros for, reading no weights.
pub const MOE_SKIP_ROUTE: u32 = u32::MAX;

impl MoeMatVec<'_> {
    // the tiles moe_sort cuts `slots` routes over `experts` into, at most
    pub(crate) fn max_tiles(slots: usize, experts: usize) -> usize {
        slots.div_ceil(MOE_TILE) + experts
    }

    /// The activation scratch `slots` routes over rows of `cols` take on `context`, `x_div` routes a row: its rows as
    /// int8 blocks, and where the routes may run on matrix cores, their rows as f16 in expert order, padded a tile.
    pub fn scratch_bytes(
        context: &crate::Context,
        slots: usize,
        x_div: usize,
        cols: usize,
    ) -> usize {
        let int8 = crate::MatVec::scratch_bytes(slots.div_ceil(x_div), cols, false);
        if context.matmul_coop().is_none() {
            return int8;
        }
        // the f16 rows in expert order with a tile of zeros past them (the matrix-core paths quantize nothing)
        int8.max((slots + MOE_GATHER_PAD) * cols * 2)
    }

    /// The routing scratch `slots` routes over `experts` take: their order, the tile count and the tiles.
    pub fn routing_bytes(slots: usize, experts: usize) -> usize {
        (slots + 1 + 3 * Self::max_tiles(slots, experts)) * 4
    }
}

impl Recorder<'_> {
    pub fn ssm_conv_step(&self, op: &ConvStep<'_>) -> Result<()> {
        let (bias, bias_off) = op.bias.unwrap_or(op.x);
        let bytes = words(&[
            op.batch,
            op.channels,
            op.kernel,
            usize::from(op.bias.is_some()),
            op.x.1,
            op.weight.1,
            bias_off,
            op.pool.1,
            op.slots.1,
            op.seq,
        ])?;
        let buffers = [op.x.0, op.weight.0, bias, op.pool.0, op.slots.0, op.out];
        if op.seq >= CONV_PROMPT_MIN_SEQ && op.kernel <= CONV_PROMPT_MAX_KERNEL {
            let groups = [
                op.channels.div_ceil(CONV_PROMPT_CHANNELS) as u32,
                op.seq.div_ceil(CONV_PROMPT_TOKENS) as u32,
                op.batch as u32,
            ];
            let kernels = &self.context.kernels;
            let pipeline = if op.bf16 {
                &kernels.ssm_conv_prompt_bf16
            } else {
                &kernels.ssm_conv_prompt
            };
            pipeline.dispatch(self, &buffers.map(|b| b.buffer), &bytes, groups);
        } else {
            let groups = (op.batch * op.channels)
                .div_ceil(INDEX_THREADS)
                .min(MAX_GROUPS) as u32;
            let kernels = &self.context.kernels;
            let pipeline = if op.bf16 {
                &kernels.ssm_conv_step_bf16
            } else {
                &kernels.ssm_conv_step
            };
            pipeline.dispatch(
                self,
                &buffers.map(|b| b.buffer),
                &bytes,
                [groups.max(1), 1, 1],
            );
        }
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn depth_mix(&self, op: &DepthMix<'_>) -> Result<()> {
        if !DepthMix::supports(op.n, op.queries) || (op.n > 0) != op.blocks.is_some() {
            return Err(Error::Invalid(format!(
                "depth mix of {} blocks by {} queries",
                op.n, op.queries
            )));
        }
        if op.rows == 0 {
            return Ok(());
        }
        let (blocks, blocks_off) = op.blocks.unwrap_or(op.cur);
        let mut bytes = words(&[op.rows, op.width, op.n, op.queries])?;
        bytes.extend_from_slice(&op.eps.to_bits().to_le_bytes());
        bytes.extend(words(&[blocks_off, op.cur.1, op.query.1])?);
        let buffers = [blocks, op.cur.0, op.query.0, op.out];
        let x_groups = op.rows.min(MAX_DISPATCH_GROUPS);
        self.context.kernels.depth_mix.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [x_groups as u32, op.rows.div_ceil(x_groups) as u32, 1],
        );
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn row_norm(&self, op: &RowNorm<'_>) -> Result<()> {
        if op.rows == 0 || op.width == 0 {
            return Ok(());
        }
        let ((scale, scale_off), scale_rows) = op.scale.unwrap_or((op.x, 0));
        let (mode, p0, p1) = match op.mode {
            RowNormMode::Clip { threshold, eps } => (0, threshold, eps),
            RowNormMode::Rms { eps } => (1, 0.0, eps),
        };
        let mut bytes = words(&[op.rows, op.width, scale_rows, mode])?;
        bytes.extend_from_slice(&p0.to_bits().to_le_bytes());
        bytes.extend_from_slice(&p1.to_bits().to_le_bytes());
        bytes.extend(words(&[op.x.1, scale_off])?);
        let buffers = [op.x.0, scale, op.out];
        let x_groups = op.rows.min(MAX_DISPATCH_GROUPS);
        self.context.kernels.row_norm.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [x_groups as u32, op.rows.div_ceil(x_groups) as u32, 1],
        );
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn short_conv_step(&self, op: &ShortConvStep<'_>) -> Result<()> {
        let heads = op.taps.map_or(0, |_| op.heads);
        if op.hist + 1 > SHORT_CONV_MAX_WIDTH
            || op.channel_off + op.channels > op.pool_channels
            || (heads != 0 && !op.channels.is_multiple_of(heads))
        {
            return Err(Error::Invalid(format!(
                "short conv step of {} channels from {} of {}, window {}, {heads} tap heads",
                op.channels,
                op.channel_off,
                op.pool_channels,
                op.hist + 1
            )));
        }
        let (taps, taps_off) = op.taps.unwrap_or(op.x);
        let mut bytes = words(&[
            op.batch,
            op.channels,
            op.hist,
            op.pool_channels,
            op.channel_off,
            heads,
        ])?;
        bytes.extend_from_slice(&op.scale.to_bits().to_le_bytes());
        bytes.extend(words(&[
            op.x.1,
            op.weight.1,
            taps_off,
            op.pool.1,
            op.slots.1,
        ])?);
        let buffers = [op.x.0, op.weight.0, taps, op.pool.0, op.slots.0, op.out];
        let groups = (op.batch * op.channels)
            .div_ceil(INDEX_THREADS)
            .min(MAX_GROUPS) as u32;
        self.context.kernels.short_conv_step.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [groups.max(1), 1, 1],
        );
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn gated_rmsnorm(&self, op: &GatedRmsNorm<'_>) -> Result<()> {
        // groups across x, rows down y and on through z
        let rows_y = op.rows.min(MAX_DISPATCH_GROUPS);
        let grid = [
            op.groups as u32,
            rows_y as u32,
            op.rows.div_ceil(rows_y.max(1)) as u32,
        ];
        if op.rows == 0
            || op.groups == 0
            || op.group_size == 0
            || op.groups > MAX_DISPATCH_GROUPS
            || op.rows.div_ceil(rows_y) > MAX_DISPATCH_GROUPS
        {
            return Err(Error::Invalid(format!(
                "gated RMSNorm of {} rows of {} groups of {}",
                op.rows, op.groups, op.group_size
            )));
        }
        let mut bytes = words(&[op.group_size, op.groups])?;
        bytes.extend_from_slice(&op.eps.to_bits().to_le_bytes());
        bytes.extend(words(&[op.x.1, op.gate.1, op.weight.1])?);
        // gated_rmsnorm*.comp's NORM_FIRST and SIGMOID_GATE bits
        let mode = usize::from(op.norm_first) | (usize::from(op.sigmoid) << 1);
        let cols = op.groups * op.group_size;
        // a decode row's norm writes its int8 blocks too, cached for the matvec that reads it
        if op.rows * cols <= crate::kernels::FUSED_Q8_MAX
            && op.group_size.is_multiple_of(crate::kernels::BLOCK_VALUES)
            && ![op.x.0, op.gate.0, op.weight.0]
                .into_iter()
                .any(|b| Arc::ptr_eq(b, op.out))
        {
            let q8 = crate::residual::FusedQ8::new(op.rows, cols);
            let blocks = Arc::new(Buffer::new(op.out.device(), q8.bytes)?);
            bytes.extend(words(&[q8.s_off, mode, op.rows, q8.shift])?);
            let buffers = [op.x.0, op.gate.0, op.weight.0, op.out, &blocks, &blocks];
            let kernels = &self.context.kernels;
            let pipeline = if op.bf16 {
                &kernels.gated_rmsnorm_q8_bf16
            } else {
                &kernels.gated_rmsnorm_q8
            };
            pipeline.dispatch(self, &buffers.map(|b| b.buffer), &bytes, grid);
            self.context.remember_quantized(
                op.out,
                0,
                op.rows * cols,
                &blocks,
                q8.s_off,
                q8.residual(),
            );
            for buffer in buffers {
                self.retain(buffer.clone());
            }
            return Ok(());
        }
        bytes.extend(words(&[mode, op.rows])?);
        let buffers = [op.x.0, op.gate.0, op.weight.0, op.out];
        let kernels = &self.context.kernels;
        let pipeline = if op.bf16 {
            &kernels.gated_rmsnorm_bf16
        } else {
            &kernels.gated_rmsnorm
        };
        pipeline.dispatch(self, &buffers.map(|b| b.buffer), &bytes, grid);
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn rope(&self, op: &Rope<'_>) -> Result<()> {
        if op.rot == 0 || 2 * op.rot > op.head_dim {
            return Err(Error::Invalid(format!(
                "RoPE of {} rotated columns in a head of {}",
                2 * op.rot,
                op.head_dim
            )));
        }
        let rows = op.batch * op.heads * op.seq;
        if rows == 0 {
            return Ok(());
        }
        let mode = match op.rows {
            RopeRows::Positions => 0,
            RopeRows::Tokens => 1,
            RopeRows::Sequence => 2,
        };
        let bytes = words(&[
            op.batch,
            op.heads,
            op.seq,
            op.head_dim,
            op.rot,
            mode,
            usize::from(op.neox),
            op.x.1,
            op.cos.1,
            op.sin.1,
            op.positions.1,
        ])?;
        let buffers = [op.x.0, op.cos.0, op.sin.0, op.positions.0, op.out];
        let items = rows * (op.head_dim - op.rot);
        let groups = items.div_ceil(ROPE_THREADS).clamp(1, MAX_GROUPS_X);
        let kernels = &self.context.kernels;
        let pipeline = if op.bf16 {
            &kernels.rope_bf16
        } else {
            &kernels.rope
        };
        pipeline.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [groups as u32, 1, 1],
        );
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn qkv_norm_rope(&self, op: &QkvNormRope<'_>) -> Result<()> {
        let q_rows = op.batch * op.q_heads * op.seq;
        let kv_rows = op.batch * op.kv_heads * op.seq;
        let groups = q_rows + 2 * kv_rows;
        if !QkvNormRope::fits(groups, op.head_dim, op.rot) {
            return Err(Error::Invalid(format!(
                "q/k/v norms and RoPE over {groups} head rows of {} with {} rotated columns",
                op.head_dim,
                2 * op.rot
            )));
        }
        if groups == 0 {
            return Ok(());
        }
        let (q, k, v) = (&op.q, &op.k, &op.v);
        let mut bytes = words(&[
            op.seq,
            op.q_heads,
            op.kv_heads,
            op.head_dim,
            op.rot,
            usize::from(op.neox),
            q_rows,
            kv_rows,
        ])?;
        for eps in [q.2, k.2, v.2] {
            bytes.extend_from_slice(&eps.to_bits().to_le_bytes());
        }
        bytes.extend(words(&[
            q.0.1,
            k.0.1,
            v.0.1,
            q.1.1,
            k.1.1,
            v.1.1,
            op.cos.1,
            op.sin.1,
            op.positions.1,
        ])?);
        let buffers = [
            q.0.0,
            k.0.0,
            v.0.0,
            q.1.0,
            k.1.0,
            v.1.0,
            op.cos.0,
            op.sin.0,
            op.positions.0,
            op.out[0],
            op.out[1],
            op.out[2],
        ];
        self.context.kernels.qkv_norm_rope.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [groups as u32, 1, 1],
        );
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn gdn_recurrence(&self, op: &GdnRecurrence<'_>) -> Result<()> {
        if !GdnRecurrence::supports(op.head_k, op.head_v)
            || op.k_heads == 0
            || !op.v_heads.is_multiple_of(op.k_heads)
        {
            return Err(Error::Invalid(format!(
                "a GDN recurrence of {} value heads over {} key heads, widths {} and {}",
                op.v_heads, op.k_heads, op.head_k, op.head_v
            )));
        }
        if op.batch == 0 || op.seq == 0 {
            return Ok(());
        }
        if op.seq >= GDN_CHUNKED_MIN_SEQ
            && op.head_k == GDN_CHUNKED_HEAD
            && op.head_v == GDN_CHUNKED_HEAD
        {
            return self.gdn_chunked(op);
        }
        let mut bytes = words(&[
            op.seq,
            op.k_heads,
            op.v_heads,
            op.head_k,
            op.head_v,
            op.conv_dim,
            op.key_dim,
            usize::from(op.tiled),
            op.mixed.1,
            op.b.1,
            op.a.1,
            op.state_in.1,
        ])?;
        bytes.extend_from_slice(&op.eps.to_bits().to_le_bytes());
        bytes.extend(words(&[op.state_out.1])?);
        let buffers = [
            op.mixed.0,
            op.b.0,
            op.a.0,
            op.a_log,
            op.dt_bias,
            op.state_in.0,
            op.state_out.0,
            op.out,
        ];
        let kernels = &self.context.kernels;
        let pipeline = if op.bf16 {
            &kernels.gdn_recurrence_bf16
        } else {
            &kernels.gdn_recurrence
        };
        pipeline.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [
                (op.v_heads * op.head_v.div_ceil(GDN_COLS)) as u32,
                op.batch as u32,
                1,
            ],
        );
        self.add_work((4 * op.batch * op.seq * op.v_heads * op.head_k * op.head_v) as u64);
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    // a prompt's recurrence in chunks of GDN_CHUNK tokens: the normed inputs, each chunk's W, Q, U, M and G at once,
    // then a scan of each row's chunks in order (gdn_chunk_prepare.comp)
    fn gdn_chunked(&self, op: &GdnRecurrence<'_>) -> Result<()> {
        const D: usize = GDN_CHUNKED_HEAD;
        let rows = op.batch * op.v_heads;
        let chunks = op.seq.div_ceil(GDN_CHUNK);
        let context = op.out.device();
        let floats =
            |n: usize| -> Result<Arc<Buffer>> { Ok(Arc::new(Buffer::new(context, n * 4)?)) };
        let (qn, kn, vn) = (
            floats(rows * op.seq * D)?,
            floats(rows * op.seq * D)?,
            floats(rows * op.seq * D)?,
        );
        let (g, beta) = (floats(rows * op.seq)?, floats(rows * op.seq)?);
        let ws = floats(rows * chunks * GDN_CHUNK_WS)?;
        let mut bytes = words(&[
            op.seq,
            op.k_heads,
            op.v_heads,
            op.conv_dim,
            op.key_dim,
            usize::from(op.tiled),
            op.mixed.1,
            op.b.1,
            op.a.1,
        ])?;
        bytes.extend_from_slice(&op.eps.to_bits().to_le_bytes());
        let kernels = &self.context.kernels;
        let (inputs, scan) = if op.bf16 {
            (&kernels.gdn_chunk_inputs_bf16, &kernels.gdn_chunk_scan_bf16)
        } else {
            (&kernels.gdn_chunk_inputs, &kernels.gdn_chunk_scan)
        };
        inputs.dispatch(
            self,
            &[
                op.mixed.0.buffer,
                op.b.0.buffer,
                op.a.0.buffer,
                op.a_log.buffer,
                op.dt_bias.buffer,
                qn.buffer,
                kn.buffer,
                vn.buffer,
                g.buffer,
                beta.buffer,
            ],
            &bytes,
            [op.seq as u32, op.v_heads as u32, op.batch as u32],
        );
        self.context.kernels.gdn_chunk_prepare.dispatch(
            self,
            &[
                qn.buffer,
                kn.buffer,
                vn.buffer,
                g.buffer,
                beta.buffer,
                ws.buffer,
            ],
            &words(&[op.seq, chunks])?,
            [chunks as u32, rows as u32, 1],
        );
        scan.dispatch(
            self,
            &[
                kn.buffer,
                ws.buffer,
                ws.buffer,
                op.state_in.0.buffer,
                op.state_out.0.buffer,
                op.out.buffer,
            ],
            &words(&[op.seq, chunks, op.v_heads, op.state_in.1, op.state_out.1])?,
            [(D / GDN_SCAN_VTILE) as u32, rows as u32, 1],
        );
        self.add_work((4 * op.batch * op.seq * op.v_heads * op.head_k * op.head_v) as u64);
        for buffer in [
            op.mixed.0,
            op.b.0,
            op.a.0,
            op.a_log,
            op.dt_bias,
            op.state_in.0,
            op.state_out.0,
            op.out,
        ] {
            self.retain(buffer.clone());
        }
        for buffer in [qn, kn, vn, g, beta, ws] {
            self.retain(buffer);
        }
        Ok(())
    }

    pub fn kda(&self, op: &Kda<'_>) -> Result<()> {
        if !Kda::supports(op.head) {
            return Err(Error::Invalid(format!(
                "a KDA recurrence over heads of {}",
                op.head
            )));
        }
        if op.batch == 0 || op.seq == 0 {
            return Ok(());
        }
        let [q, k, v, f, gate, b] = op.inputs;
        let slots = op.slots.unwrap_or(op.state);
        let mut bytes = words(&[
            op.seq,
            op.heads,
            op.head,
            q.1,
            k.1,
            v.1,
            f.1,
            gate.1,
            b.1,
            op.state.1,
            slots.1,
            usize::from(op.slots.is_some()),
        ])?;
        bytes.extend_from_slice(&op.norm_eps.to_bits().to_le_bytes());
        bytes.extend_from_slice(&op.gate_lower_bound.unwrap_or(0.0).to_bits().to_le_bytes());
        bytes.extend_from_slice(&u32::from(op.gate_lower_bound.is_some()).to_le_bytes());
        let buffers = [
            q.0, k.0, v.0, f.0, gate.0, b.0, op.dt_bias, op.a_log, op.norm_w, slots.0, op.state.0,
            op.out,
        ];
        let kernels = &self.context.kernels;
        let pipeline = match op.half {
            None => &kernels.kda,
            Some(Half::Bf16) => &kernels.kda_bf16,
            Some(Half::F16) => &kernels.kda_f16,
        };
        pipeline.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [(op.batch * op.heads) as u32, 1, 1],
        );
        self.add_work((4 * op.batch * op.seq * op.heads * op.head * op.head) as u64);
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn rwkv_time_mix(&self, op: &RwkvTimeMix<'_>) -> Result<()> {
        let vectors = match op.mix {
            RwkvMix::Rwkv7 | RwkvMix::Rwkv6 => RWKV_REQUIRED_VECTORS,
            RwkvMix::Qrwkv6 => 0,
        };
        if !RwkvTimeMix::supports(op.mix, op.head)
            || op.kv_heads == 0
            || !op.heads.is_multiple_of(op.kv_heads)
            || op.inputs[..RWKV_REQUIRED_INPUTS]
                .iter()
                .any(Option::is_none)
            || op.vectors[..vectors].iter().any(Option::is_none)
        {
            return Err(Error::Invalid(format!(
                "an {:?} time-mix over {} heads ({} key/value) of {}, or without its inputs",
                op.mix, op.heads, op.kv_heads, op.head
            )));
        }
        if op.batch == 0 || op.seq == 0 {
            return Ok(());
        }
        let Some(first) = op.inputs[0] else {
            unreachable!("r is required");
        };
        let flags = match op.mix {
            RwkvMix::Rwkv7 => {
                let has = |i: usize| op.inputs[i].is_some();
                let mut flags = 0;
                if has(5) {
                    flags |= RWKV7_HAS_GATE;
                }
                if has(6) && has(7) {
                    flags |= RWKV7_HAS_V_MIX;
                }
                if op.vectors[3].is_some() && op.vectors[4].is_some() {
                    flags |= RWKV7_HAS_NORM;
                }
                flags
            }
            RwkvMix::Rwkv6 | RwkvMix::Qrwkv6 => 0,
        };
        let inputs = op.inputs.map(|i| i.unwrap_or(first));
        let mut values = vec![op.seq, op.heads, op.kv_heads, op.head];
        values.extend(inputs.map(|i| i.1));
        values.extend([op.state.1, flags]);
        let mut bytes = words(&values)?;
        bytes.extend_from_slice(&op.norm_eps.to_bits().to_le_bytes());
        let vectors = op.vectors.map(|v| v.unwrap_or(first.0));
        let mut buffers: Vec<&Arc<Buffer>> = inputs.iter().map(|i| i.0).collect();
        buffers.extend(vectors);
        buffers.extend([op.state.0, op.out]);
        let buffers: [&Arc<Buffer>; RWKV_BINDINGS] = buffers
            .try_into()
            .unwrap_or_else(|_| unreachable!("inputs, vectors, the state and the output"));
        let kernels = &self.context.kernels;
        let pipeline = match (op.mix, op.half) {
            (RwkvMix::Rwkv7, None) => &kernels.rwkv7_time_mix,
            (RwkvMix::Rwkv7, Some(Half::Bf16)) => &kernels.rwkv7_time_mix_bf16,
            (RwkvMix::Rwkv7, Some(Half::F16)) => &kernels.rwkv7_time_mix_f16,
            (RwkvMix::Rwkv6, None) => &kernels.rwkv6_time_mix,
            (RwkvMix::Rwkv6, Some(Half::Bf16)) => &kernels.rwkv6_time_mix_bf16,
            (RwkvMix::Rwkv6, Some(Half::F16)) => &kernels.rwkv6_time_mix_f16,
            (RwkvMix::Qrwkv6, None) => &kernels.qrwkv6_time_mix,
            (RwkvMix::Qrwkv6, Some(Half::Bf16)) => &kernels.qrwkv6_time_mix_bf16,
            (RwkvMix::Qrwkv6, Some(Half::F16)) => &kernels.qrwkv6_time_mix_f16,
        };
        pipeline.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [(op.batch * op.heads) as u32, 1, 1],
        );
        self.add_work((3 * op.batch * op.seq * op.heads * op.head * op.head) as u64);
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn ssm_scan_step(&self, op: &ScanStep<'_>) -> Result<()> {
        if op.groups == 0
            || !op.heads.is_multiple_of(op.groups)
            || op.state == 0
            || op.state > SCAN_MAX_STATE
        {
            return Err(Error::Invalid(format!(
                "{} heads over {} groups of {} states",
                op.heads, op.groups, op.state
            )));
        }
        let mut bytes = words(&[op.batch, op.heads, op.head_dim, op.groups, op.state])?;
        for v in op.dt_range {
            bytes.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        bytes.extend(words(&[
            op.pool.1,
            op.slots.1,
            op.x.1,
            op.dt.1,
            op.b.1,
            op.c.1,
            op.seq,
            usize::from(op.a_per_state),
        ])?);
        let buffers = [
            op.x.0, op.dt.0, op.a, op.b.0, op.c.0, op.d, op.dt_bias, op.pool.0, op.slots.0, op.out,
        ];
        let chunked = (!op.a_per_state)
            .then(|| ScanStep::chunked_scratch_bytes(op.batch, op.seq, op.heads, op.head_dim))
            .flatten();
        if let (Some(scratch), Some(bytes_needed)) = (
            op.scratch.filter(|_| op.state == SCAN_CHUNKED_STATE),
            chunked,
        ) {
            if scratch.len() < bytes_needed {
                return Err(Error::Invalid(format!(
                    "a chunked scan's {bytes_needed} bytes of scratch in {}",
                    scratch.len()
                )));
            }
            let mut bound = buffers.map(|b| b.buffer).to_vec();
            bound.push(scratch.buffer);
            let tiles = [
                op.seq.div_ceil(SSD_CHUNK) as u32,
                op.heads as u32,
                op.batch as u32,
            ];
            let kernels = &self.context.kernels;
            kernels
                .ssd_chunk_state
                .dispatch(self, &bound, &bytes, tiles);
            let items = (op.batch * op.heads * op.head_dim * op.state).div_ceil(SSD_THREADS);
            let items_x = grid_x(items).max(1);
            kernels.ssd_state_pass.dispatch(
                self,
                &bound,
                &bytes,
                [items_x as u32, items.div_ceil(items_x).max(1) as u32, 1],
            );
            kernels.ssd_chunk_out.dispatch(self, &bound, &bytes, tiles);
            self.retain(scratch.clone());
            for buffer in buffers {
                self.retain(buffer.clone());
            }
            return Ok(());
        }
        let groups = (op.batch * op.heads * op.head_dim).div_ceil(SCAN_ROWS_PER_GROUP);
        let groups_x = grid_x(groups).max(1);
        let kernels = &self.context.kernels;
        let pipeline = match op.state.div_ceil(SCAN_LANES) {
            1 => &kernels.ssm_scan_step_1,
            2 => &kernels.ssm_scan_step_2,
            3 | 4 => &kernels.ssm_scan_step_4,
            _ => &kernels.ssm_scan_step_8,
        };
        pipeline.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [groups_x as u32, groups.div_ceil(groups_x).max(1) as u32, 1],
        );
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }
}

pub(crate) const MOE_MATVEC_BINDINGS: usize = 5;
pub(crate) const MOE_MATVEC_PUSH_BYTES: u32 = 10 * 4;
pub(crate) const MOE_SPLIT_BINDINGS: usize = 8;
pub(crate) const OFFLOAD_ROUTE_BINDINGS: usize = 9;
pub(crate) const OFFLOAD_ROUTE_PUSH_BYTES: u32 = 4 * 4;
// moe_offload_route's workgroup (a route a thread), and the most victims its admission record has room for
const OFFLOAD_ROUTE_MAX_ROUTES: usize = 64;
pub const OFFLOAD_MAX_VICTIMS: usize = 8;
pub(crate) const MOE_SPLIT_PUSH_BYTES: u32 = 12 * 4;
pub(crate) const MOE_SORT_BINDINGS: usize = 2;
pub(crate) const RMS_Q8_BINDINGS: usize = 9;
// rms_norm_q8's widest row: its 512 threads hold 4 values a pass, 8 passes (fewer threads wait less on one another
// at a decode row: 3840 wide 5.1 -> 3.7 us with its add, the dead passes skipped)
const RMS_Q8_MAX_COLS: usize = 16384;
pub(crate) const GATED_Q8_BINDINGS: usize = 6;
pub(crate) const GATED_Q8_PUSH_BYTES: u32 = 10 * 4;
pub(crate) const RMS_Q8_PUSH_BYTES: u32 = 16 * 4;
pub(crate) const MOE_SORT_PUSH_BYTES: u32 = 5 * 4;
pub(crate) const MOE_MM_BINDINGS: usize = 5;
pub(crate) const MOE_MM_PUSH_BYTES: u32 = 8 * 4;
// past this many routes a step's experts take the tiled matmul over routes grouped by expert (moe_sort's tiles of
// MOE_TILE), its weight rows a tile, and the sort's expert limit
pub const MOE_TILED_MIN_SLOTS: usize = 64;
pub(crate) const MOE_TILE: usize = 64;
pub(crate) const MOE_TILE_N: usize = 256;
// moe_mm_cm2's weight rows and routes a tile, and the gathered rows' zero padding past the last route (a tile's
// reach, the larger of the matrix-core kernels')
pub(crate) const MOE_CM2_TILE_N: usize = 128;
pub(crate) const MOE_CM2_TILE_M: usize = 128;
pub(crate) const MOE_GATHER_PAD: usize = 128;
// the matrix-core expert kernel's weight rows a workgroup, and the routes an expert averages before it beats
// streaming the rows (its 64-token tiles mostly empty below: 3090, 128 experts, 24 a expert 2.37 against 1.97 ms,
// 96 a expert 5.16 against 5.55 ms)
pub(crate) const MMC_TILE_N: usize = 64;
const MMC_MIN_ROUTES_PER_EXPERT: usize = 48;
const MAX_SORT_EXPERTS: usize = 1024;
pub(crate) const ROUTER_BINDINGS: usize = 4;
pub(crate) const ROUTER_PUSH_BYTES: u32 = 13 * 4;
// the expert matvec's rows a workgroup, and the router shader's limits
const MATVEC_ROWS: usize = 8;
const MAX_ROUTER_EXPERTS: usize = 1024;
// moe_router_256.comp's cap, below which a thread's experts stay in registers
const REGISTER_ROUTER_EXPERTS: usize = 256;
const MAX_ROUTER_TOP_K: usize = 32;

/// `y[slot] = W[ids[slot]] x[slot / x_div]` over a stack of Q5_0 experts (each `rows x cols`) in `weights`, each
/// expert read once for every slot routed to it and `x`'s rows quantized to int8 blocks into `scratch` (of
/// [`crate::MatVec::scratch_bytes`] for `slots / x_div` rows); `y` is `(slots, rows)`.
pub struct MoeMatVec<'a> {
    pub ty: crate::BlockType,
    pub weights: &'a Arc<dyn crate::Bound>,
    pub experts: usize,
    pub rows: usize,
    pub cols: usize,
    pub slots: usize,
    /// slots a row of `x` serves: the routes of one token, or 1 for a row a route
    pub x_div: usize,
    pub x: At<'a>,
    pub ids: At<'a>,
    pub y: &'a Arc<Buffer>,
    pub scratch: &'a Arc<Buffer>,
    /// past MOE_TILED_MIN_SLOTS routes, the routes grouped by expert: [`MoeMatVec::routing_bytes`]
    pub routing: &'a Arc<Buffer>,
    /// whether `ids` may hold [`MOE_SKIP_ROUTE`]
    pub skips: bool,
    /// with `skips`, the skipped routes' rows of `y` left as they are (another stack's routes, written before) instead
    /// of zeroed; past MOE_TILED_MIN_SLOTS routes only, whose tiles write just their own routes
    pub keep: bool,
    /// a second stack routes at or past its `base` read (a decode's few routes only)
    pub host: Option<MoeHostStack<'a>>,
    /// x holds 16-bit floats of this format (y stays f32)
    pub x_half: Option<Half>,
}

/// An offloaded layer's host experts beside its cache: route `base + e` reads expert `e` of `weights`.
pub struct MoeHostStack<'a> {
    pub weights: &'a Arc<dyn crate::Bound>,
    pub experts: usize,
    pub base: usize,
    /// u32 a route from the buffer's start: the cached slot its host expert is copied into as it is read, or
    /// [`MOE_SKIP_ROUTE`] ([`OffloadRoute`]'s `dst`)
    pub dst: &'a Arc<Buffer>,
}

/// An offloaded layer's decode routes over its tables, `routes` u32 ids from `ids.1`: `routed` (cached slot or
/// `host_base + expert`) and `dst` for the split matvec, up to `victims`' slots admitting missed experts on the device
/// (`table`, `cache_table`, `host_table` and the slots' `owners` rewritten, used `victims` cleared, `admitted` written
/// as (slot, expert) pairs ending at a [`MOE_SKIP_ROUTE`] slot).
pub struct OffloadRoute<'a> {
    pub routes: usize,
    pub ids: (&'a Arc<Buffer>, usize),
    pub host_base: usize,
    pub victims: usize,
    pub table: &'a Arc<Buffer>,
    pub cache_table: &'a Arc<Buffer>,
    pub host_table: &'a Arc<Buffer>,
    pub owners: &'a Arc<Buffer>,
    pub victim_slots: &'a Arc<Buffer>,
    pub routed: &'a Arc<Buffer>,
    pub dst: &'a Arc<Buffer>,
    pub admitted: &'a Arc<Buffer>,
}

/// How a router turns logits into scores or weights.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(u32)]
pub enum RouterFn {
    Raw = 0,
    Softmax = 1,
    Sigmoid = 2,
}

/// Top-k routing of `tokens` rows of `experts` logits into `values` (f32) and `indices` (u32), each `(tokens, top_k)`.
pub struct Router<'a> {
    pub tokens: usize,
    pub experts: usize,
    pub top_k: usize,
    pub score_fn: RouterFn,
    pub weight_fn: RouterFn,
    pub renormalize: bool,
    pub norm_min: f32,
    pub output_scale: f32,
    pub clip: Option<(f32, f32)>,
    pub logits: At<'a>,
    pub bias: Option<&'a Arc<Buffer>>,
    pub values: &'a Arc<Buffer>,
    pub indices: &'a Arc<Buffer>,
    /// the logits bf16 (the values come out f32)
    pub logits_bf16: bool,
}

impl Recorder<'_> {
    pub fn moe_mat_vec(&self, op: &MoeMatVec<'_>) -> Result<()> {
        let expert_bytes = op.ty.matrix_bytes(op.rows, op.cols);
        if !op.cols.is_multiple_of(op.ty.block_values())
            || op.x_div == 0
            || op.weights.bytes() < op.experts * expert_bytes
            || !op.weights.offset().is_multiple_of(2)
            || op.experts > MAX_SORT_EXPERTS
            || op.routing.len() < MoeMatVec::routing_bytes(op.slots, op.experts)
            || op.host.as_ref().is_some_and(|host| {
                op.slots > MOE_TILED_MIN_SLOTS
                    || host.base < op.experts
                    || host.weights.bytes() < host.experts * expert_bytes
                    || !host.weights.offset().is_multiple_of(2)
            })
        {
            return Err(Error::Invalid(format!(
                "a {} x {}x{} {:?} expert matvec over {} slots",
                op.experts, op.rows, op.cols, op.ty, op.slots
            )));
        }
        if op.slots == 0 {
            return Ok(());
        }
        if op.keep && (!op.skips || op.slots <= MOE_TILED_MIN_SLOTS) {
            return Err(Error::Invalid(format!(
                "an expert matvec keeping the skipped routes' rows takes skips past {MOE_TILED_MIN_SLOTS} routes, not {}",
                op.slots
            )));
        }
        if op.skips && op.slots > MOE_TILED_MIN_SLOTS && !op.keep {
            // the tiles leave a skipped route's rows unwritten
            self.fill(op.y.buffer, (op.slots * op.rows * 4) as u64, 0);
        }
        if op.slots > MOE_TILED_MIN_SLOTS
            && let Some(coop) = self.context.matmul_coop()
        {
            // NVIDIA's cooperative matrix 2 takes every prompt's experts, the KHR matrix cores only busy ones
            if let Some(cm2) = coop.moe_mm_cm2(op.ty)
                && op.cols.is_multiple_of(crate::kernels::CM2_K_STEP)
            {
                return self.moe_mmc(op, coop, Some(cm2), expert_bytes);
            }
            if op.slots >= op.experts * MMC_MIN_ROUTES_PER_EXPERT {
                return self.moe_mmc(op, coop, None, expert_bytes);
            }
        }
        if op.slots > MOE_TILED_MIN_SLOTS {
            let s_off = self.quantize_rows_as(
                op.x,
                op.slots.div_ceil(op.x_div),
                op.cols,
                op.scratch,
                false,
                op.x_half,
            )?;
            return self.moe_mm(op, s_off, expert_bytes);
        }
        let (blocks, s_off) = self.quantized_as(
            op.x,
            op.slots.div_ceil(op.x_div),
            op.cols,
            op.scratch,
            false,
            op.x_half,
        )?;
        if op.slots > MAX_GROUPS_X {
            return Err(Error::Invalid(format!("{} expert routes", op.slots)));
        }
        let groups = op.rows.div_ceil(MATVEC_ROWS);
        let groups_x = grid_x(groups);
        let mut bytes = words(&[
            op.rows,
            op.cols,
            op.weights.offset() as usize / 2,
            0,
            groups_x,
            op.x_div,
            op.ids.1,
            expert_bytes / 2,
            op.slots,
            s_off,
        ])?;
        let mut buffers = vec![
            op.weights.vk_buffer(),
            blocks.buffer,
            op.y.buffer,
            op.ids.0.buffer,
            blocks.buffer,
        ];
        let pipeline = match &op.host {
            Some(host) => {
                let split = self.context.kernels.moe_mat_vecs_split(op.ty);
                bytes.extend(words(&[host.base, host.weights.offset() as usize / 2])?);
                buffers.push(host.weights.vk_buffer());
                self.retain(host.weights.clone() as crate::Retained);
                if host.dst.len() < op.slots * 4 {
                    return Err(Error::Invalid(format!(
                        "a split matvec's copy slots for {} routes",
                        op.slots
                    )));
                }
                buffers.push(host.dst.buffer);
                buffers.push(op.weights.vk_buffer());
                self.retain(host.dst.clone());
                split
            }
            None => self.context.kernels.moe_mat_vecs(op.ty),
        };
        self.profile_shape(
            || {
                format!(
                    "m={} n={} k={} e={}",
                    op.rows, op.slots, op.cols, op.experts
                )
            },
            op.rows * op.cols * op.slots,
        );
        // each expert a route names read once: at most the routes', at most the stack's
        self.profile_bytes(crate::kernels::product_bytes(
            op.ty,
            op.slots.min(op.experts),
            op.rows,
            op.cols,
            op.slots,
        ));
        pipeline.dispatch(
            self,
            &buffers,
            &bytes,
            [
                groups_x as u32,
                groups.div_ceil(groups_x) as u32,
                op.slots as u32,
            ],
        );
        self.retain(op.weights.clone() as crate::Retained);
        for buffer in [op.ids.0, op.y] {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    // a prompt's routes on matrix cores: sorted by expert, their activations gathered in that order as f16, then the
    // tiles; on NVIDIA's cooperative matrix 2 a build a tile width (16 to 128 routes) side by side, else the KHR tile
    fn moe_mmc(
        &self,
        op: &MoeMatVec<'_>,
        coop: &crate::kernels::CoopKernels,
        cm2: Option<&[crate::kit::Pipeline; 4]>,
        expert_bytes: usize,
    ) -> Result<()> {
        if op.scratch.len() < MoeMatVec::scratch_bytes(self.context, op.slots, op.x_div, op.cols) {
            return Err(Error::Invalid(format!(
                "{} routes' scratch of {} bytes",
                op.slots,
                op.scratch.len()
            )));
        }
        let tiles_off = op.slots;
        let tile = if cm2.is_some() {
            MOE_CM2_TILE_M
        } else {
            crate::kernels::MMC_TILE_M
        };
        self.context.kernels.moe_sort.dispatch(
            self,
            &[op.ids.0.buffer, op.routing.buffer],
            &words(&[op.slots, op.experts, op.ids.1, tiles_off, tile])?,
            [1, 1, 1],
        );
        // a tile's last matrices read rows past its routes: the next tile's, or past the last route these zeros
        let pad_at = (op.slots * op.cols * 2) as u64;
        let pad = (MOE_GATHER_PAD * op.cols * 2) as u64;
        self.fill_range(op.scratch.buffer, pad_at, pad, 0);
        let pairs = (op.slots * op.cols / 2).div_ceil(crate::kernels::CONVERT_THREADS);
        let pairs_x = grid_x(pairs);
        coop.moe_gather_from(op.x_half).dispatch(
            self,
            &[op.x.0.buffer, op.routing.buffer, op.scratch.buffer],
            &words(&[op.slots, op.cols, op.x_div, op.x.1])?,
            [pairs_x as u32, pairs.div_ceil(pairs_x) as u32, 1],
        );
        self.profile_shape(
            || {
                format!(
                    "m={} n={} k={} e={}",
                    op.rows, op.slots, op.cols, op.experts
                )
            },
            op.rows * op.cols * op.slots,
        );
        // each expert a route names read once: at most the routes', at most the stack's
        self.profile_bytes(crate::kernels::product_bytes(
            op.ty,
            op.slots.min(op.experts),
            op.rows,
            op.cols,
            op.slots,
        ));
        let buffers = [
            op.weights.vk_buffer(),
            op.scratch.buffer,
            op.y.buffer,
            op.routing.buffer,
        ];
        if let Some(builds) = cm2 {
            let push = words(&[
                op.rows,
                op.cols,
                op.weights.offset() as usize / 2,
                0,
                0,
                expert_bytes / 2,
                tiles_off,
                op.slots + MOE_GATHER_PAD,
            ])?;
            let groups = [
                op.rows.div_ceil(MOE_CM2_TILE_N) as u32,
                MoeMatVec::max_tiles(op.slots, op.experts) as u32,
                1,
            ];
            // the widths' tiles are disjoint, so the builds may run side by side
            let (last, rest) = builds.split_last().expect("four builds");
            for pipeline in rest {
                pipeline.dispatch_beside_next(self, &buffers, &push, groups);
            }
            last.dispatch(self, &buffers, &push, groups);
        } else {
            coop.moe_mmc(op.ty).dispatch(
                self,
                &buffers,
                &words(&[
                    op.rows,
                    op.cols,
                    op.weights.offset() as usize / 2,
                    0,
                    0,
                    expert_bytes / 2,
                    tiles_off,
                ])?,
                [
                    op.rows.div_ceil(MMC_TILE_N) as u32,
                    MoeMatVec::max_tiles(op.slots, op.experts) as u32,
                    1,
                ],
            );
        }
        self.add_work((op.slots * op.rows * op.cols) as u64);
        self.retain(op.weights.clone() as crate::Retained);
        for buffer in [op.x.0, op.ids.0, op.y, op.routing, op.scratch] {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    fn moe_mm(&self, op: &MoeMatVec<'_>, s_off: usize, expert_bytes: usize) -> Result<()> {
        let tiles_off = op.slots;
        self.context.kernels.moe_sort.dispatch(
            self,
            &[op.ids.0.buffer, op.routing.buffer],
            &words(&[op.slots, op.experts, op.ids.1, tiles_off, MOE_TILE])?,
            [1, 1, 1],
        );
        let bytes = words(&[
            op.rows,
            op.cols,
            op.weights.offset() as usize / 2,
            0,
            op.x_div,
            expert_bytes / 2,
            s_off,
            tiles_off,
        ])?;
        self.profile_shape(
            || {
                format!(
                    "m={} n={} k={} e={}",
                    op.rows, op.slots, op.cols, op.experts
                )
            },
            op.rows * op.cols * op.slots,
        );
        // each expert a route names read once: at most the routes', at most the stack's
        self.profile_bytes(crate::kernels::product_bytes(
            op.ty,
            op.slots.min(op.experts),
            op.rows,
            op.cols,
            op.slots,
        ));
        // a tile of weight rows: mul_mmq_cm_main.glsl's BM on the int8 matrix cores, else a row a thread
        let int8 = self
            .context
            .coop
            .as_ref()
            .filter(|_| crate::kernels::mmq_cm_takes(op.ty, op.cols, op.weights.offset()))
            .and_then(|coop| coop.moe_mmq_cm(op.ty));
        let (pipeline, tile_n) = match int8 {
            Some(pipeline) => (pipeline, crate::kernels::MMQ_CM_TILE),
            None => (self.context.kernels.moe_mm(op.ty), MOE_TILE_N),
        };
        pipeline.dispatch(
            self,
            &[
                op.weights.vk_buffer(),
                op.scratch.buffer,
                op.y.buffer,
                op.scratch.buffer,
                op.routing.buffer,
            ],
            &bytes,
            [
                op.rows.div_ceil(tile_n) as u32,
                MoeMatVec::max_tiles(op.slots, op.experts) as u32,
                1,
            ],
        );
        self.add_work((op.slots * op.rows * op.cols) as u64);
        self.retain(op.weights.clone() as crate::Retained);
        for buffer in [op.ids.0, op.y, op.routing, op.scratch] {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn moe_offload_route(&self, op: &OffloadRoute<'_>) -> Result<()> {
        if op.routes > OFFLOAD_ROUTE_MAX_ROUTES
            || op.victims > OFFLOAD_MAX_VICTIMS
            || op.victim_slots.len() < op.victims * 4
            || op.admitted.len() < op.victims * 8
            || op.routed.len() < op.routes * 4
            || op.dst.len() < op.routes * 4
        {
            return Err(Error::Invalid(format!(
                "offloaded routing of {} routes over {} victims",
                op.routes, op.victims
            )));
        }
        if op.routes == 0 {
            return Ok(());
        }
        let bytes = words(&[op.routes, op.ids.1, op.host_base, op.victims])?;
        let buffers = [
            op.ids.0,
            op.table,
            op.cache_table,
            op.host_table,
            op.owners,
            op.victim_slots,
            op.routed,
            op.dst,
            op.admitted,
        ];
        self.context.kernels.moe_offload_route.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [1, 1, 1],
        );
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn moe_router(&self, op: &Router<'_>) -> Result<()> {
        if op.experts > MAX_ROUTER_EXPERTS || op.top_k > MAX_ROUTER_TOP_K || op.top_k > op.experts {
            return Err(Error::Invalid(format!(
                "top {} of {} experts",
                op.top_k, op.experts
            )));
        }
        if op.tokens == 0 {
            return Ok(());
        }
        let (clip_min, clip_max) = op.clip.unwrap_or((0.0, 0.0));
        let mut bytes = words(&[
            op.tokens,
            op.experts,
            op.top_k,
            op.score_fn as usize,
            op.weight_fn as usize,
            usize::from(op.renormalize),
            usize::from(op.bias.is_some()),
            usize::from(op.clip.is_some()),
        ])?;
        for v in [clip_min, clip_max, op.norm_min, op.output_scale] {
            bytes.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        bytes.extend(words(&[op.logits.1])?);
        let bias = op.bias.unwrap_or(op.logits.0);
        let buffers = [op.logits.0, bias, op.values, op.indices];
        let kernels = &self.context.kernels;
        let pipeline = match (op.experts <= REGISTER_ROUTER_EXPERTS, op.logits_bf16) {
            (true, false) => &kernels.moe_router_256,
            (true, true) => &kernels.moe_router_256_bf16,
            (false, false) => &kernels.moe_router,
            (false, true) => &kernels.moe_router_bf16,
        };
        pipeline.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [op.tokens as u32, 1, 1],
        );
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }
}

pub(crate) const PAGED_WRITE_BINDINGS: usize = 5;
pub(crate) const PAGED_WRITE_PUSH_BYTES: u32 = 8 * 4;
pub(crate) const PAGED_WRITE_QUANT_PUSH_BYTES: u32 = 9 * 4;
pub(crate) const PAGED_DECODE_BINDINGS: usize = 6;
pub(crate) const PAGED_DECODE_PUSH_BYTES: u32 = 16 * 4;
pub(crate) const GATED_RMSNORM_BINDINGS: usize = 4;
pub(crate) const GATED_RMSNORM_PUSH_BYTES: u32 = 8 * 4;
pub(crate) const PAGED_PREFILL_BINDINGS: usize = 7;
pub(crate) const PAGED_PREFILL_PUSH_BYTES: u32 = 24 * 4;
pub(crate) const KV_DEQUANT_BINDINGS: usize = 5;
pub(crate) const KV_DEQUANT_PUSH_BYTES: u32 = 7 * 4;
pub(crate) const KV_GATHER_BINDINGS: usize = 4;
pub(crate) const KV_GATHER_PUSH_BYTES: u32 = 9 * 4;
pub(crate) const QSA_ROWS_BINDINGS: usize = 7;
pub(crate) const QSA_ROWS_PUSH_BYTES: u32 = 17 * 4;
// a QSA row's query heads a kv head: one matrix's rows (qsa_rows_cm2.comp's BR)
const QSA_ROWS_MAX_GROUP: usize = 16;
pub(crate) const HADAMARD_BINDINGS: usize = 2;
pub(crate) const HADAMARD_PUSH_BYTES: u32 = 3 * 4;
pub(crate) const HADAMARD_BLOCKS_BINDINGS: usize = 3;
pub(crate) const HADAMARD_BLOCKS_PUSH_BYTES: u32 = 8 * 4;
const HADAMARD_BLOCKS_SIGNS: usize = 1;
const HADAMARD_BLOCKS_UNFOLD: usize = 2;
// hadamard_blocks.comp's MAX_BLOCK: its f32 values fill the shared memory every device has
const HADAMARD_MAX_BLOCK: usize = 4096;
// the quantizing write's and the Hadamard op's threads a workgroup; the values a rotation (and a scale) covers
const QUANT_THREADS: usize = 64;
const QUANT_GROUP: usize = 32;
// a quantized row's head size is a multiple of this, so a row is whole words with whole pairs of f16 scales
const QUANT_HEAD_MULTIPLE: usize = 64;
const QUANT_BITS: std::ops::RangeInclusive<u32> = 2..=8;
/// The `bits` of an NVFP4 cache's rows (inference_paged_attn's `kv_quant::NVFP4_BITS`): every 16 values E2M1 codes and
/// one E4M3 scale, unrotated.
pub const NVFP4_BITS: u32 = 16;
// values an NVFP4 scale covers
const NVFP4_GROUP: usize = 16;
const MAX_DISPATCH_GROUPS: usize = 65535;
// the prefill shader's rows a workgroup and its tile; a split covers at least PREFILL_MIN_SPAN positions, at most
// MAX_PREFILL_SPLITS of them, their partials within PREFILL_PARTIALS_BYTES (a prompt chunk's rows already fill the GPU,
// and every layer's partials stay live until its batch completes)
const PREFILL_ROWS: usize = 8;
// threads a (row, head) in paged_prefill_main.glsl's narrow and wide builds
const PREFILL_LANES: usize = 2;
const PREFILL_WIDE_LANES: usize = 4;
// paged_prefill_cm's query rows (positions x heads) a workgroup, and the heads it tiles
const PREFILL_CM_ROWS: usize = 64;
const PREFILL_CM_HEAD_STEP: usize = 16;
const PREFILL_CM_MAX_HEAD: usize = 128;
// paged_prefill_cm_wide's heads past PREFILL_CM_MAX_HEAD, and its query rows a workgroup; then its 512-wide build's
// (on a 780M, Gemma 4's 2048-token prompt ran 25 % faster at 128 and 64 rows than at 32 and 16)
const PREFILL_CM_WIDE_MAX_HEAD: usize = 256;
const PREFILL_CM_WIDE_ROWS: usize = 128;
const PREFILL_CM_H512_ROWS: usize = 64;
const PREFILL_MIN_SPAN: usize = 1024;
const MAX_PREFILL_SPLITS: usize = 32;
const PREFILL_PARTIALS_BYTES: usize = 32 << 20;
pub(crate) const PAGED_REDUCE_BINDINGS: usize = 3;
pub(crate) const PAGED_REDUCE_PUSH_BYTES: u32 = 8 * 4;
// paged_decode_reduce.comp's workgroup: the dimensions a workgroup combines
const PAGED_REDUCE_THREADS: usize = 128;
// the decode shader's geometry: the positions a workgroup takes, a tile of whole blocks, its threads, the query heads
// a kv head serves and those a value thread sums, and the cache's vec4 rows (x)
pub(crate) const PAGED_CHUNK: usize = 64;
// paged_decode_stream's positions a workgroup (its threads, halved down to the narrowest build while fewer workgroups
// than the fill would cover the context), and the query heads a kv head and head it takes. A workgroup's chain of loads
// bounds a call (a chunk's cost is near flat in the context), so narrower chunks pay until the GPU fills: on a 780M past
// 16 workgroups they cost more; a 3090 at Qwen4's 2 kv heads of 256 runs a chunk of 128 in ~35 us, 64 in ~19, 32 in
// ~11, best at 32 to 2K positions and at 64 by 4K, where the reduce over many chunks catches up
const PAGED_STREAM_CHUNK: usize = 128;
const PAGED_STREAM_MIN_CHUNK: usize = 32;
const PAGED_STREAM_FILL: usize = 16;
const PAGED_STREAM_FILL_DISCRETE: usize = 128;
const PAGED_STREAM_GROUP: usize = 8;
const PAGED_STREAM_MAX_HEAD: usize = 512;
// heads of a multiple of this take paged_decode_stream's 512-thread builds, which go down to 16 positions a workgroup
// to one workgroup a compute unit on a discrete GPU (3090, Gemma 4's 2 kv heads of 512: 9.4 us a step at 128 positions
// on 16, 12.3 on 32; 15.9 against 14.5 at 1024, where 16's 128 workgroups pass the 3090's 82 units)
pub(crate) const PAGED_STREAM_WIDE_HEAD: usize = 256;
pub(crate) const PAGED_STREAM_WIDE_MIN_CHUNK: usize = 16;
// where the device doesn't say its compute units
const PAGED_STREAM_WAVE_UNKNOWN: usize = 64;

// the most 16-position workgroups the wide build takes: one a compute unit. Past it the reduce's extra chunks cost more
// than they save, though two fit a unit (3090, 82 SMs, 512-wide heads: 12.1 against 13.3 us at 80 workgroups, 14.6
// against 13.7 at 96)
pub(crate) fn stream_wave(device: &crate::kit::Device) -> usize {
    device
        .compute_units()
        .map_or(PAGED_STREAM_WAVE_UNKNOWN, |units| units as usize)
}
// the shared tiles' head size, sized for occupancy; decode and prefill have wide builds to 256 (Qwen3.5's)
pub(crate) const MAX_PAGED_NARROW_HEAD: usize = 128;
pub(crate) const MAX_PAGED_WIDE_HEAD: usize = 256;
// paged_decode_h512's head (two dimensions a value thread) and its query heads a kv head
const PAGED_HEAD_512: usize = 512;
// query heads a kv head a head-512 workgroup takes (its shared memory's bound); a larger group splits over several
const PAGED_HEAD_512_GROUP: usize = 8;
// the partials one piece of a call holds; many queries (an MTP head reading a whole prompt) run in pieces
const PAGED_PARTIALS_BYTES: usize = 256 << 20;
const PAGED_TILE: usize = 32;
// the cm2 prompt attention's head width, and the (row, head) pairs a workgroup (paged_prefill_cm2.comp's HS and BR)
pub(crate) const PREFILL_CM2_HEAD: usize = 256;
pub(crate) const PREFILL_CM2_NARROW_HEAD: usize = 128;
pub(crate) const PREFILL_CM2_NARROWEST_HEAD: usize = 64;
pub(crate) const PREFILL_CM2_ROWS: usize = 64;
// its 512-wide build's (paged_prefill_cm2_h512.comp)
pub(crate) const PREFILL_CM2_WIDE_HEAD: usize = 512;
pub(crate) const PREFILL_CM2_WIDE_ROWS: usize = 32;
const PAGED_THREADS: usize = 256;
const MAX_PAGED_GROUP: usize = 16;
// paged_decode_quant_rows.comp's query heads a kv head and its threads, a multiple of the head sizes it takes
const QUANT_ROWS_MAX_GROUP: usize = 8;
const QUANT_ROWS_THREADS: usize = 256;
// paged_decode_quant_rows_c32.comp's positions a workgroup, for contexts too short to fill the device at PAGED_CHUNK
pub(crate) const QUANT_ROWS_SHORT_CHUNK: usize = 32;
const PAGED_VALUE_HEADS: usize = 8;
const PAGED_X: usize = 4;
// an f16 cache's key rows hold 8 dimensions a position (16 bytes, as vLLM's layout has it)
const PAGED_X_F16: usize = 8;

/// The geometry of a pair of caches: vLLM's layout, keys `[blocks, kv_heads, head_size / x, block_size, x]` and
/// values `[blocks, kv_heads, head_size, block_size]`, f32 or (`f16`) f16; or with `quant` (K and V bits) rows of
/// bytes `[blocks, kv_heads, block_size, row]` in inference-paged-attn's kv_quant format, `x` unused.
#[derive(Clone, Copy, Debug)]
pub struct CacheShape {
    pub kv_heads: usize,
    pub head_size: usize,
    pub block_size: usize,
    pub x: usize,
    pub f16: bool,
    pub quant: Option<(u32, u32)>,
}

impl CacheShape {
    /// The bits a quantized row of `row_bytes` holds a value of `head_size`, if it is one.
    pub fn quant_bits(row_bytes: usize, head_size: usize) -> Option<u32> {
        if head_size == 0 || !head_size.is_multiple_of(QUANT_HEAD_MULTIPLE) {
            return None;
        }
        let data = row_bytes.checked_sub(head_size / 16)?;
        let bits = u32::try_from(data * 8 / head_size).ok()?;
        (QUANT_BITS.contains(&bits) && data * 8 == head_size * bits as usize).then_some(bits)
    }

    /// Whether an NVFP4 row of `row_bytes` holds `head_size` values.
    pub fn nvfp4_row(row_bytes: usize, head_size: usize) -> bool {
        head_size.is_multiple_of(QUANT_HEAD_MULTIPLE)
            && row_bytes == head_size / 2 + head_size / NVFP4_GROUP
    }

    /// Whether the cache's rows are rotated (Q goes into their space, the output back out): all but NVFP4's.
    pub fn rotated(&self) -> bool {
        self.quant
            .is_some_and(|(k, v)| k != NVFP4_BITS || v != NVFP4_BITS)
    }

    // the vec4 row layout the float kernels read, or a quantized cache's head size
    fn readable(&self) -> bool {
        let bits = |b: u32| QUANT_BITS.contains(&b) || b == NVFP4_BITS;
        match self.quant {
            Some((k, v)) => {
                self.head_size.is_multiple_of(QUANT_HEAD_MULTIPLE) && bits(k) && bits(v)
            }
            None => self.x == if self.f16 { PAGED_X_F16 } else { PAGED_X },
        }
    }

    fn bits(&self) -> [usize; 2] {
        self.quant.map_or([0, 0], |(k, v)| [k as usize, v as usize])
    }

    // the bytes a position's key and value rows take in one kv head (a quantized row's data and scales)
    pub(crate) fn position_bytes(&self) -> usize {
        let h = self.head_size;
        let row = |b: u32| {
            if b == NVFP4_BITS {
                h / 2 + h / NVFP4_GROUP
            } else {
                h * b as usize / 8 + h / 16
            }
        };
        match self.quant {
            Some((k, v)) => row(k) + row(v),
            None => 2 * h * if self.f16 { 2 } else { 4 },
        }
    }
}

// (query row, key position) pairs a causal prompt of `rows` over `context` positions scores a head, each row's keys
// capped at `window`
pub(crate) fn causal_pairs(rows: usize, context: usize, window: Option<usize>) -> usize {
    let base = context - rows;
    (1..=rows)
        .map(|i| window.map_or(base + i, |w| (base + i).min(w)))
        .sum()
}

/// A quantized cache's first `positions` positions through `block_table` as an f16 cache in vLLM's layout, its blocks
/// in order (`key_out` and `value_out`, [`KvDequantF16::bytes`] each), values still rotated as stored.
pub struct KvDequantF16<'a> {
    pub shape: CacheShape,
    pub positions: usize,
    pub key_cache: &'a Arc<Buffer>,
    pub value_cache: &'a Arc<Buffer>,
    pub block_table: At<'a>,
    pub key_out: &'a Arc<Buffer>,
    pub value_out: &'a Arc<Buffer>,
}

impl KvDequantF16<'_> {
    /// One of the f16 caches' bytes: whole blocks over `positions`.
    pub fn bytes(shape: &CacheShape, positions: usize) -> usize {
        positions.div_ceil(shape.block_size)
            * shape.block_size
            * shape.kv_heads
            * shape.head_size
            * 2
    }
}

/// The rows `sequences` hold in a quantized cache as f32, rotated back, into `key_out` and `value_out` `(tokens,
/// kv_heads, head_size)`: sequence s's are tokens `starts[s]` to `starts[s + 1]`, read through `block_tables`' row s
/// of `table_width` (both u32).
pub struct KvGather<'a> {
    pub shape: CacheShape,
    pub sequences: usize,
    pub tokens: usize,
    pub key_cache: &'a Arc<Buffer>,
    pub value_cache: &'a Arc<Buffer>,
    pub block_tables: At<'a>,
    pub table_width: usize,
    pub starts: At<'a>,
    pub key_out: &'a Arc<Buffer>,
    pub value_out: &'a Arc<Buffer>,
}

/// Writes `tokens` key and value rows `(tokens, kv_heads, head_size)` into the caches at the i64 `slots`.
pub struct PagedWrite<'a> {
    pub shape: CacheShape,
    pub tokens: usize,
    pub key: At<'a>,
    pub value: At<'a>,
    pub key_cache: &'a Arc<Buffer>,
    pub value_cache: &'a Arc<Buffer>,
    pub slots: At<'a>,
    /// The key and value rows as this 16-bit float (into an f16 or quantized cache only), or f32.
    pub half: Option<Half>,
}

/// One sequence's `rows` prompt queries `(rows, heads, head_size)` over its `context` cached positions (the rows'
/// own included, last), row r causal over the first `context - rows + r + 1`, through its block table row (u32);
/// `out` is laid out as the queries, and `partials` holds [`PagedPrefill::partials_bytes`].
pub struct PagedPrefill<'a> {
    pub shape: CacheShape,
    /// A sliding window: each row attends to its last `window` positions.
    pub window: Option<usize>,
    pub rows: usize,
    pub heads: usize,
    pub context: usize,
    pub scale: f32,
    pub q: At<'a>,
    pub key_cache: &'a Arc<Buffer>,
    pub value_cache: &'a Arc<Buffer>,
    pub block_table: At<'a>,
    pub partials: &'a Arc<Buffer>,
    pub out: At<'a>,
    /// Each row's kept positions as bits (QSA's selection), `(rows, words)` u32 from the given element, and the
    /// words a row: a row attends only to the positions it keeps (within its causal and window bounds).
    pub keep: Option<(At<'a>, usize)>,
    /// `q` and `out` as this 16-bit float, or f32.
    pub half: Option<Half>,
    pub sinks: Option<Sinks<'a>>,
    /// softcap.glsl's cap on each scaled score
    pub softcap: Option<f32>,
    /// Every row sees all `context` positions (an encoder's attention), not just those through its own.
    pub bidirectional: bool,
    /// `q` and `out` are head-major `(heads, rows, head_size)` instead of `(rows, heads, head_size)` (cm2 builds).
    pub head_major: bool,
}

/// Contiguous-KV prompt attention on NV_cooperative_matrix2 (`flash_prompt_cm2*.comp`): `q` is `(heads, rows,
/// head_size)` (head stride `q_head_stride` elements), `k` and `v` are `(kv_heads, keys, head_size)` (head strides
/// `k_head_stride` and `v_head_stride` elements, all 8-element aligned), and `out` is contiguous `(heads, rows,
/// head_size)`. Single-split prompts write `out` directly without `partials`.
pub struct FlashPromptCm2<'a> {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_size: usize,
    pub rows: usize,
    pub keys: usize,
    pub window: Option<usize>,
    pub scale: f32,
    pub q: At<'a>,
    pub q_head_stride: usize,
    pub q_half: Option<Half>,
    pub k: At<'a>,
    pub k_head_stride: usize,
    pub k_half: Option<Half>,
    pub v: At<'a>,
    pub v_head_stride: usize,
    pub v_half: Option<Half>,
    pub partials: Option<&'a Arc<Buffer>>,
    pub out: At<'a>,
    pub out_half: Option<Half>,
    pub sinks: Option<Sinks<'a>>,
    pub softcap: Option<f32>,
    pub bidirectional: bool,
}

/// A sink score a query head (f32, or this 16-bit float): one more score each head's softmax takes, with a zero value.
#[derive(Clone, Copy)]
pub struct Sinks<'a> {
    pub scores: At<'a>,
    pub half: Option<Half>,
}

// softcap.glsl's push word: the cap, 0 for none
fn cap_bytes(softcap: Option<f32>) -> [u8; 4] {
    softcap.unwrap_or(0.0).to_bits().to_le_bytes()
}

// paged_decode_reduce's sink binding and its `sinks` and `sink_off` words (`fallback` bound where there are none)
fn sink_words<'b>(
    sinks: Option<Sinks<'b>>,
    fallback: &'b Arc<Buffer>,
) -> (&'b Arc<Buffer>, [usize; 2]) {
    match sinks {
        Some(s) => (s.scores.0, [half_type(s.half) + 1, s.scores.1]),
        None => (fallback, [0, 0]),
    }
}

impl PagedPrefill<'_> {
    // the bytes a dispatch moves with `workgroup_rows` prompt rows a workgroup over `splits` splits: each row group's
    // visible keys and values for each kv head (a split reads its part of them), each split's queries, its partials
    pub(crate) fn traffic(&self, workgroup_rows: usize, splits: usize) -> usize {
        let s = self.shape;
        let start = self.context - self.rows;
        let keys: usize = (0..self.rows.div_ceil(workgroup_rows))
            .map(|g| {
                let first = start + g * workgroup_rows;
                let last = start + ((g + 1) * workgroup_rows).min(self.rows) - 1;
                let low = self.window.map_or(0, |w| (first + 1).saturating_sub(w));
                last + 1 - low
            })
            .sum();
        let rows = self.rows * self.heads;
        keys * s.kv_heads * s.position_bytes()
            + splits * rows * (s.head_size * 4 + (s.head_size + 2) * 4)
    }

    // the context's splits and the positions each covers (whole tiles)
    pub(crate) fn splits(
        rows: usize,
        heads: usize,
        head_size: usize,
        context: usize,
    ) -> (usize, usize) {
        let per_split = (rows * heads * (head_size + 2) * 4).max(1);
        let splits = context
            .div_ceil(PREFILL_MIN_SPAN)
            .clamp(1, MAX_PREFILL_SPLITS)
            .min((PREFILL_PARTIALS_BYTES / per_split).max(1));
        let span = context.div_ceil(splits).next_multiple_of(PAGED_TILE);
        (context.div_ceil(span).max(1), span)
    }

    pub fn partials_bytes(rows: usize, heads: usize, head_size: usize, context: usize) -> usize {
        let (splits, _) = Self::splits(rows, heads, head_size, context);
        rows * heads * splits * (head_size + 2) * 4
    }
}

impl FlashPromptCm2<'_> {
    /// Bytes `partials` needs, or `None` when the prompt runs as one split and writes `out` directly.
    pub fn partials_bytes(
        rows: usize,
        heads: usize,
        head_size: usize,
        keys: usize,
    ) -> Option<usize> {
        let (splits, _) = PagedPrefill::splits(rows, heads, head_size, keys);
        (splits > 1).then(|| rows * heads * splits * (head_size + 2) * 4)
    }
}

/// QSA's gathered rows on the matrix cores (`qsa_rows_cm2.comp`): each of `rows` queries `(rows, heads, head_size)`
/// attends to the first `kept[r]` of its `width` cells (cache positions), read in place through its own block-table
/// row (`block_table`, `table_width` u32 a row). `partials` holds [`QsaRowsAttention::partials_bytes`].
pub struct QsaRowsAttention<'a> {
    pub shape: CacheShape,
    pub rows: usize,
    pub heads: usize,
    pub width: usize,
    pub table_width: usize,
    pub scale: f32,
    pub q: At<'a>,
    pub key_cache: &'a Arc<Buffer>,
    pub value_cache: &'a Arc<Buffer>,
    pub block_table: At<'a>,
    pub cells: At<'a>,
    pub kept: At<'a>,
    pub partials: &'a Arc<Buffer>,
    pub out: At<'a>,
}

impl QsaRowsAttention<'_> {
    pub fn partials_bytes(rows: usize, heads: usize, head_size: usize, width: usize) -> usize {
        PagedPrefill::partials_bytes(rows, heads, head_size, width)
    }
}

/// One query `(seqs, heads, head_size)` a sequence over its `context_lens` cached positions through `block_tables`
/// (`(seqs, max_blocks)` u32); `out` is laid out as the queries, and `partials` holds
/// [`PagedDecode::partials_bytes`] of each context chunk's sums.
pub struct PagedDecode<'a> {
    pub shape: CacheShape,
    /// A sliding window: each sequence attends to its last `window` positions.
    pub window: Option<usize>,
    pub seqs: usize,
    pub heads: usize,
    pub max_blocks: usize,
    pub max_context: usize,
    pub scale: f32,
    pub q: At<'a>,
    pub key_cache: &'a Arc<Buffer>,
    pub value_cache: &'a Arc<Buffer>,
    pub block_tables: At<'a>,
    pub context_lens: At<'a>,
    pub partials: &'a Arc<Buffer>,
    pub out: &'a Arc<Buffer>,
    /// `q` and `out` as this 16-bit float (over an f16 or NVFP4 cache), or f32.
    pub half: Option<Half>,
    pub sinks: Option<Sinks<'a>>,
    /// softcap.glsl's cap on each scaled score
    pub softcap: Option<f32>,
}

/// A paged decode's build and geometry ([`Recorder::decode_plan`]).
pub(crate) struct DecodePlan<'k> {
    // none where no build takes the shape
    pub(crate) pipeline: Option<&'k crate::kit::Pipeline>,
    chunk_fits: bool,
    group: usize,
    chunks: usize,
    head_512: bool,
    head_splits: usize,
    // why the stream build was passed over, where a fallback took the decode
    stream_rejection: Option<String>,
}

impl PagedDecode<'_> {
    pub fn partials_bytes(
        context: &crate::Context,
        seqs: usize,
        heads: usize,
        head_size: usize,
        max_context: usize,
    ) -> usize {
        let wave = context.stream_wave;
        seqs.min(Self::piece_seqs(wave, heads, head_size, max_context))
            * Self::row_bytes(wave, heads, head_size, max_context)
    }

    // a sequence's partials, and the sequences one piece of the call takes within PAGED_PARTIALS_BYTES
    fn row_bytes(wave: usize, heads: usize, head_size: usize, max_context: usize) -> usize {
        heads * Self::row_chunks(wave, max_context) * (head_size + 2) * 4
    }

    // the most chunks a sequence's context splits into: 16-position chunks are taken only while they fit one wave
    fn row_chunks(wave: usize, max_context: usize) -> usize {
        let narrowest = max_context.div_ceil(PAGED_STREAM_MIN_CHUNK.min(PAGED_CHUNK));
        let wide = max_context.div_ceil(PAGED_STREAM_WIDE_MIN_CHUNK).min(wave);
        narrowest.max(wide).max(1)
    }

    fn piece_seqs(wave: usize, heads: usize, head_size: usize, max_context: usize) -> usize {
        (PAGED_PARTIALS_BYTES / Self::row_bytes(wave, heads, head_size, max_context)).max(1)
    }
}

impl Recorder<'_> {
    pub fn paged_cache_write(&self, op: &PagedWrite<'_>) -> Result<()> {
        let s = op.shape;
        if op.tokens == 0 {
            return Ok(());
        }
        if op.half.is_some() && !s.f16 && s.quant.is_none() {
            return Err(Error::Invalid(
                "16-bit rows are written only into an f16 or quantized cache".into(),
            ));
        }
        if let Some((k_bits, v_bits)) = s.quant {
            return self.paged_cache_write_quant(op, k_bits, v_bits);
        }
        let bytes = words(&[
            op.tokens,
            s.kv_heads,
            s.head_size,
            s.block_size,
            s.x,
            op.key.1,
            op.value.1,
            op.slots.1 * 2,
        ])?;
        let buffers = [
            op.key.0,
            op.value.0,
            op.key_cache,
            op.value_cache,
            op.slots.0,
        ];
        let groups = (op.tokens * s.kv_heads * s.head_size)
            .div_ceil(INDEX_THREADS)
            .min(MAX_GROUPS) as u32;
        self.context
            .kernels
            .paged_cache_write(op.shape, op.half)
            .dispatch(self, &buffers.map(|b| b.buffer), &bytes, [groups, 1, 1]);
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    fn paged_cache_write_quant(&self, op: &PagedWrite<'_>, k_bits: u32, v_bits: u32) -> Result<()> {
        let s = op.shape;
        // a thread a pair of 32-value groups of a row: their scales share a word
        let threads = op.tokens * s.kv_heads * 2 * (s.head_size / 64);
        if !s.readable() || threads.div_ceil(QUANT_THREADS) > MAX_DISPATCH_GROUPS {
            return Err(Error::Invalid(format!(
                "quantized paged write of {} tokens, {} kv heads, head size {}",
                op.tokens, s.kv_heads, s.head_size
            )));
        }
        let bytes = words(&[
            op.tokens,
            s.kv_heads,
            s.head_size,
            s.block_size,
            k_bits as usize,
            op.key.1,
            op.value.1,
            op.slots.1 * 2,
            v_bits as usize,
        ])?;
        let buffers = [
            op.key.0,
            op.value.0,
            op.key_cache,
            op.value_cache,
            op.slots.0,
        ];
        let kernels = &self.context.kernels;
        let pipeline = match op.half {
            Some(Half::Bf16) => &kernels.paged_cache_write_quant_bf16,
            Some(Half::F16) => &kernels.paged_cache_write_quant_f16,
            None => &kernels.paged_cache_write_quant,
        };
        pipeline.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [threads.div_ceil(QUANT_THREADS) as u32, 1, 1],
        );
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    /// Records [`HadamardBlocks`].
    pub fn hadamard_blocks(&self, op: &HadamardBlocks<'_>) -> Result<()> {
        let (keys, per_key) = op.heads;
        if !op.block.is_power_of_two()
            || op.block > HADAMARD_MAX_BLOCK
            || !op.width.is_multiple_of(op.block)
            || keys * per_key == 0
            || !op.width.is_multiple_of(keys * per_key)
        {
            return Err(Error::Invalid(format!(
                "a rotation of {} columns in blocks of {} for {keys} by {per_key} heads",
                op.width, op.block
            )));
        }
        let blocks = op.rows * op.width / op.block;
        if blocks == 0 {
            return Ok(());
        }
        let kernels = &self.context.kernels;
        let pipeline = match op.half {
            None => &kernels.hadamard_blocks,
            Some(Half::Bf16) => &kernels.hadamard_blocks_bf16,
            Some(Half::F16) => &kernels.hadamard_blocks_f16,
        };
        let mut flags = 0;
        if op.signs.is_some() {
            flags |= HADAMARD_BLOCKS_SIGNS;
        }
        if op.unfold {
            flags |= HADAMARD_BLOCKS_UNFOLD;
        }
        // the shader reads no signs without their flag, but the binding wants a buffer
        let signs = op.signs.unwrap_or(op.x);
        let groups_x = grid_x(blocks);
        pipeline.dispatch(
            self,
            &[op.x.0.buffer, signs.0.buffer, op.out.buffer],
            &words(&[
                blocks, op.width, op.block, keys, per_key, flags, op.x.1, signs.1,
            ])?,
            [groups_x as u32, blocks.div_ceil(groups_x) as u32, 1],
        );
        for buffer in [op.x.0, signs.0, op.out] {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    /// `out` = `x` with each of `values / 32` consecutive groups through the normalized 32-wide Hadamard transform
    /// (its own inverse: a query into a quantized cache's space, attention's output back out); in place when both
    /// name the same place. f32 both, or a 16-bit `x` or (not both) `out` per `halves`.
    pub fn hadamard_32(
        &self,
        x: At<'_>,
        out: At<'_>,
        values: usize,
        halves: HadamardHalves,
    ) -> Result<()> {
        if !values.is_multiple_of(QUANT_GROUP) {
            return Err(Error::Invalid(format!("hadamard of {values} values")));
        }
        let groups = values / QUANT_GROUP;
        if groups == 0 {
            return Ok(());
        }
        let wide = groups.div_ceil(QUANT_THREADS);
        let x_groups = wide.min(MAX_DISPATCH_GROUPS);
        let kernels = &self.context.kernels;
        let pipeline = match halves {
            HadamardHalves::None => &kernels.hadamard_32,
            HadamardHalves::From(Half::Bf16) => &kernels.hadamard_32_from_bf16,
            HadamardHalves::From(Half::F16) => &kernels.hadamard_32_from_f16,
            HadamardHalves::To(Half::Bf16) => &kernels.hadamard_32_to_bf16,
            HadamardHalves::To(Half::F16) => &kernels.hadamard_32_to_f16,
        };
        pipeline.dispatch(
            self,
            &[x.0.buffer, out.0.buffer],
            &words(&[groups, x.1, out.1])?,
            [x_groups as u32, wide.div_ceil(x_groups) as u32, 1],
        );
        self.retain(x.0.clone());
        self.retain(out.0.clone());
        Ok(())
    }

    // an attention's useful work for the profile's planner: `pairs` (query row, key position) a head, `positions` of each
    // kv head read once, `rows` f32 query and output rows
    fn profile_attention(
        &self,
        s: CacheShape,
        (heads, window): (usize, Option<usize>),
        (pairs, positions, rows): (usize, usize, usize),
        key_cache: &Buffer,
        traffic: usize,
    ) {
        self.profile_shape(
            || {
                let window = window.map_or(String::new(), |w| format!(" window={w}"));
                format!("heads={heads}/{} head={}{window}", s.kv_heads, s.head_size)
            },
            pairs * heads * 2 * s.head_size,
        );
        let kv = positions * s.kv_heads * s.position_bytes();
        let rows_bytes = 2 * rows * heads * s.head_size * 4;
        // a cache in host memory (`--pa-kv-on-host`) is read over the bus
        if key_cache.in_host_memory() && !key_cache.device().is_unified() {
            self.profile_bytes(rows_bytes);
            self.profile_host_bytes(kv);
        } else {
            self.profile_bytes(kv + rows_bytes);
            self.profile_traffic(traffic);
        }
    }

    pub fn paged_prefill(&self, op: &PagedPrefill<'_>) -> Result<()> {
        self.paged_prefill_on(op, None)
    }

    /// [`Self::paged_prefill`] with `variant` in place of its matrix-core (cm2) kernel, where it would take one: a
    /// kernel variant built from the same source with other defines, and the (row, head) pairs a workgroup of it
    /// takes, for a bench.
    pub fn paged_prefill_on(
        &self,
        op: &PagedPrefill<'_>,
        variant: Option<(&crate::kit::Pipeline, usize)>,
    ) -> Result<()> {
        let s = op.shape;
        let group = op.heads / s.kv_heads.max(1);
        if !self.context.takes_paged_prefill(s, op.heads)
            || !op.q.1.is_multiple_of(PAGED_X)
            || op.rows > op.context
            || op.partials.len()
                < PagedPrefill::partials_bytes(op.rows, op.heads, s.head_size, op.context)
        {
            return Err(Error::Invalid(format!(
                "paged prefill of {} rows, {} heads over {} kv heads, head size {}, context {}",
                op.rows, op.heads, s.kv_heads, s.head_size, op.context
            )));
        }
        if op.rows == 0 {
            return Ok(());
        }
        let (splits, span) = PagedPrefill::splits(op.rows, op.heads, s.head_size, op.context);
        let mut bytes = words(&[op.heads, s.kv_heads, s.head_size, s.block_size])?;
        bytes.extend_from_slice(&op.scale.to_bits().to_le_bytes());
        bytes.extend(words(&[
            typed_off(op.q.1 / PAGED_X, op.half)?,
            op.block_table.1,
            op.context,
            op.rows,
            splits,
            span,
        ])?);
        bytes.extend(words(&s.bits())?);
        let (keep, keep_off, keep_words) = match op.keep {
            Some(((buffer, off), words)) => (buffer, off, words),
            // unread: the partials stand in for the binding
            None => (op.partials, 0, 0),
        };
        bytes.extend(words(&[op.window.unwrap_or(0), keep_words, keep_off])?);
        bytes.extend(cap_bytes(op.softcap));
        let diag = if op.bidirectional {
            op.context
        } else {
            op.context - op.rows + 1
        };
        bytes.extend(words(&[diag])?);
        let (pipeline, workgroup_rows) =
            self.prefill_build(s, group, variant, op.softcap.is_some());
        // one split on a cm2 build: the kernel normalizes and writes the output itself, with no reduce after it
        let direct = splits == 1
            && self
                .context
                .coop
                .as_ref()
                .is_some_and(|coop| coop.is_paged_prefill_cm2(pipeline));
        let (sink_buffer, [sink_type, sink_off]) = sink_words(op.sinks, op.partials);
        bytes.extend(words(&[
            usize::from(direct),
            op.out.1,
            half_type(op.half),
            sink_type,
            sink_off,
            usize::from(op.head_major),
        ])?);
        let buffers = [
            op.q.0,
            op.key_cache,
            op.value_cache,
            op.block_table.0,
            if direct { op.out.0 } else { op.partials },
            keep,
            sink_buffer,
        ];
        let bound = buffers.map(|b| b.buffer);
        let read = op
            .window
            .map_or(op.context, |w| (w + op.rows - 1).min(op.context));
        let cm2 = self
            .context
            .coop
            .as_ref()
            .and_then(|coop| coop.paged_prefill_cm2(s, false))
            .map(|shipped| variant.unwrap_or(shipped));
        // the kernel and the prompt rows a workgroup takes
        if let Some(coop) = self.context.coop.as_ref() {
            let cm2_builds = coop.has_paged_prefill_cm2();
            if cm2.is_none() && cm2_builds {
                self.profile_fallback(|| match (s.head_size, s.f16, s.quant) {
                    (
                        PREFILL_CM2_NARROWEST_HEAD
                        | PREFILL_CM2_NARROW_HEAD
                        | PREFILL_CM2_HEAD
                        | PREFILL_CM2_WIDE_HEAD,
                        false,
                        None,
                    ) => "cm2 prompt attention reads f16 or quantized caches, not f32".to_string(),
                    (head, ..) => format!("cm2 prompt attention has no build for head {head}"),
                });
            } else if cm2.is_none() && self.prefill_cm(s, group, false).is_none() {
                self.profile_fallback(|| {
                    format!(
                        "cm prompt attention has no build for head {} at group {group}",
                        s.head_size
                    )
                });
            }
        }
        self.profile_attention(
            s,
            (op.heads, op.window),
            (
                if op.bidirectional {
                    op.rows * op.context
                } else {
                    causal_pairs(op.rows, op.context, op.window)
                },
                read,
                op.rows,
            ),
            op.key_cache,
            op.traffic(workgroup_rows, splits),
        );
        pipeline.dispatch(
            self,
            &bound,
            &bytes,
            [
                splits as u32,
                s.kv_heads as u32,
                op.rows.div_ceil(workgroup_rows) as u32,
            ],
        );
        if direct {
            self.add_work((op.rows * op.context * op.heads * s.head_size) as u64);
            for buffer in buffers {
                self.retain(buffer.clone());
            }
            return Ok(());
        }
        self.profile_reduce(op.rows * op.heads, splits, s.head_size);
        self.context.kernels.paged_decode_reduce.dispatch(
            self,
            &[op.partials.buffer, op.out.0.buffer, sink_buffer.buffer],
            &words(&[
                s.head_size,
                splits,
                op.out.1,
                half_type(op.half),
                op.heads,
                sink_type,
                sink_off,
                if op.head_major { op.rows } else { 0 },
            ])?,
            [
                (op.rows * op.heads) as u32,
                s.head_size.div_ceil(PAGED_REDUCE_THREADS) as u32,
                1,
            ],
        );
        self.add_work((op.rows * op.context * op.heads * s.head_size) as u64);
        for buffer in buffers.iter().copied().chain([op.out.0, sink_buffer]) {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn flash_prompt_cm2(&self, op: &FlashPromptCm2<'_>) -> Result<()> {
        if op.k_half != op.v_half {
            return Err(Error::Invalid(
                "flash_prompt_cm2 expects K and V in the same dtype".into(),
            ));
        }
        let Some((pipeline, cm2_rows)) =
            self.context.coop.as_ref().and_then(|coop| {
                coop.flash_prompt_cm2(op.head_size, op.softcap.is_some(), op.k_half)
            })
        else {
            return Err(Error::Invalid(format!(
                "no contiguous-KV cm2 prompt build for head {}",
                op.head_size
            )));
        };
        if op.kv_heads == 0
            || !op.heads.is_multiple_of(op.kv_heads)
            || op.rows > op.keys
            || !op.q.1.is_multiple_of(PAGED_X)
            || !op.q_head_stride.is_multiple_of(PAGED_X)
            || !op.k.1.is_multiple_of(PAGED_X_F16)
            || !op.k_head_stride.is_multiple_of(PAGED_X_F16)
            || !op.v.1.is_multiple_of(PAGED_X_F16)
            || !op.v_head_stride.is_multiple_of(PAGED_X_F16)
        {
            return Err(Error::Invalid(format!(
                "flash_prompt_cm2 invalid geometry: rows={} keys={} heads={}/{} head={}",
                op.rows, op.keys, op.heads, op.kv_heads, op.head_size
            )));
        }
        if op.rows == 0 {
            return Ok(());
        }
        let (splits, span) = PagedPrefill::splits(op.rows, op.heads, op.head_size, op.keys);
        let direct = splits == 1;
        let partials = if direct {
            op.out.0
        } else {
            let p = op.partials.ok_or_else(|| {
                Error::Invalid("multi-split flash_prompt_cm2 needs a partials buffer".into())
            })?;
            if p.len() < PagedPrefill::partials_bytes(op.rows, op.heads, op.head_size, op.keys) {
                return Err(Error::Invalid("flash_prompt_cm2 partials too small".into()));
            }
            p
        };
        let (sink_buffer, [sink_type, sink_off]) = sink_words(op.sinks, partials);
        let diag = if op.bidirectional {
            op.keys
        } else {
            op.keys - op.rows + 1
        };
        // Push fields reused by CM2_CONTIG_KV: table_off -> k_off, k_bits -> v_off, v_bits -> k_head_stride (vec4s),
        // keep_words -> q_head_stride (vec4s), keep_off -> v_head_stride (vec4s).
        let mut bytes = words(&[op.heads, op.kv_heads, op.head_size, 0])?;
        bytes.extend_from_slice(&op.scale.to_bits().to_le_bytes());
        bytes.extend(words(&[
            typed_off(op.q.1 / PAGED_X, op.q_half)?,
            typed_off(op.k.1 / PAGED_X, op.k_half)?,
            op.keys,
            op.rows,
            splits,
            span,
            typed_off(op.v.1 / PAGED_X, op.v_half)?,
            op.k_head_stride / PAGED_X,
            op.window.unwrap_or(0),
            op.q_head_stride / PAGED_X,
            op.v_head_stride / PAGED_X,
        ])?);
        bytes.extend(cap_bytes(op.softcap));
        bytes.extend(words(&[
            diag,
            usize::from(direct),
            op.out.1,
            half_type(op.out_half),
            sink_type,
            sink_off,
            1,
        ])?);
        let buffers = [
            op.q.0,
            op.k.0,
            op.v.0,
            op.out.0,
            if direct { op.out.0 } else { partials },
            op.out.0,
            sink_buffer,
        ];
        let group = op.heads / op.kv_heads;
        let read = op
            .window
            .map_or(op.keys, |w| (w + op.rows - 1).min(op.keys));
        let pairs = if op.bidirectional {
            op.rows * op.keys
        } else {
            causal_pairs(op.rows, op.keys, op.window)
        };
        let elem_bytes = if op.k_half.is_some() { 2 } else { 4 };
        let kv_bytes = read * op.kv_heads * 2 * op.head_size * elem_bytes;
        let qo_bytes =
            2 * op.rows * op.heads * op.head_size * if op.q_half.is_some() { 2 } else { 4 };
        self.profile_shape(
            || {
                let window = op.window.map_or(String::new(), |w| format!(" window={w}"));
                format!(
                    "heads={}/{} head={}{window}",
                    op.heads, op.kv_heads, op.head_size
                )
            },
            pairs * op.heads * 2 * op.head_size,
        );
        self.profile_bytes(kv_bytes + qo_bytes);
        pipeline.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [
                splits as u32,
                op.kv_heads as u32,
                (op.rows * group).div_ceil(cm2_rows) as u32,
            ],
        );
        if !direct {
            self.profile_reduce(op.rows * op.heads, splits, op.head_size);
            self.context.kernels.paged_decode_reduce.dispatch(
                self,
                &[partials.buffer, op.out.0.buffer, sink_buffer.buffer],
                &words(&[
                    op.head_size,
                    splits,
                    op.out.1,
                    half_type(op.out_half),
                    op.heads,
                    sink_type,
                    sink_off,
                    op.rows,
                ])?,
                [
                    (op.rows * op.heads) as u32,
                    op.head_size.div_ceil(PAGED_REDUCE_THREADS) as u32,
                    1,
                ],
            );
        }
        self.add_work((op.rows * op.keys * op.heads * op.head_size) as u64);
        for buffer in [op.q.0, op.k.0, op.v.0, op.out.0, partials, sink_buffer] {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn kv_dequant_f16(&self, op: &KvDequantF16<'_>) -> Result<()> {
        let s = op.shape;
        if s.quant.is_none() || !s.head_size.is_multiple_of(PAGED_X_F16) || !s.readable() {
            return Err(Error::Invalid(format!("an f16 copy of a {s:?} cache")));
        }
        let bytes = KvDequantF16::bytes(&s, op.positions);
        if op.key_out.len() < bytes || op.value_out.len() < bytes {
            return Err(Error::Invalid(format!(
                "{bytes}-byte f16 caches for {} positions",
                op.positions
            )));
        }
        let threads = op.positions * s.kv_heads * (s.head_size / PAGED_X_F16);
        if threads == 0 {
            return Ok(());
        }
        let [k_bits, v_bits] = s.bits();
        let push = words(&[
            op.positions,
            s.kv_heads,
            s.head_size,
            s.block_size,
            k_bits,
            v_bits,
            op.block_table.1,
        ])?;
        let groups = threads.div_ceil(INDEX_THREADS);
        let groups_x = grid_x(groups);
        let buffers = [
            op.key_cache,
            op.value_cache,
            op.block_table.0,
            op.key_out,
            op.value_out,
        ];
        self.context.kernels.kv_dequant_f16.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &push,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    pub fn kv_gather(&self, op: &KvGather<'_>) -> Result<()> {
        let s = op.shape;
        if s.quant.is_none() || !s.readable() {
            return Err(Error::Invalid(format!("quantized rows of a {s:?} cache")));
        }
        let values = op.tokens * s.kv_heads * s.head_size;
        if op.key_out.len() < values * 4 || op.value_out.len() < values * 4 {
            return Err(Error::Invalid(format!("{values} gathered f32 values")));
        }
        if values == 0 {
            return Ok(());
        }
        let groups = (values / QUANT_GROUP).div_ceil(QUANT_THREADS);
        let groups_x = grid_x(groups);
        let [k_bits, v_bits] = s.bits();
        for (cache, bits, out) in [
            (op.key_cache, k_bits, op.key_out),
            (op.value_cache, v_bits, op.value_out),
        ] {
            let push = words(&[
                op.tokens,
                s.kv_heads,
                s.head_size,
                s.block_size,
                bits,
                op.sequences,
                op.table_width,
                op.block_tables.1,
                op.starts.1,
            ])?;
            let buffers = [cache, op.block_tables.0, op.starts.0, out];
            self.context.kernels.kv_gather.dispatch(
                self,
                &buffers.map(|b| b.buffer),
                &push,
                [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
            );
            for buffer in buffers {
                self.retain(buffer.clone());
            }
        }
        Ok(())
    }

    /// [`QsaRowsAttention`], where the device has the cm2 kernels (`Ok(false)` otherwise, nothing recorded).
    pub fn qsa_rows_attention(&self, op: &QsaRowsAttention<'_>) -> Result<bool> {
        let s = op.shape;
        let Some(pipeline) = self
            .context
            .coop
            .as_ref()
            .and_then(|coop| coop.qsa_rows_cm2(s))
        else {
            return Ok(false);
        };
        let group = op.heads / s.kv_heads.max(1);
        if s.kv_heads == 0
            || !op.heads.is_multiple_of(s.kv_heads)
            || group > QSA_ROWS_MAX_GROUP
            || !s.readable()
            || !s.block_size.is_multiple_of(PAGED_X)
            || !op.q.1.is_multiple_of(PAGED_X)
            || op.partials.len()
                < QsaRowsAttention::partials_bytes(op.rows, op.heads, s.head_size, op.width)
        {
            return Err(Error::Invalid(format!(
                "QSA rows attention of {} rows, {} heads over {} kv heads, head size {}, {} cells",
                op.rows, op.heads, s.kv_heads, s.head_size, op.width
            )));
        }
        if op.rows == 0 {
            return Ok(true);
        }
        let (splits, span) = PagedPrefill::splits(op.rows, op.heads, s.head_size, op.width);
        let mut bytes = words(&[op.heads, s.kv_heads, s.head_size, s.block_size])?;
        bytes.extend_from_slice(&op.scale.to_bits().to_le_bytes());
        bytes.extend(words(&[
            op.q.1 / PAGED_X,
            op.block_table.1,
            op.table_width,
            op.rows,
            splits,
            span,
        ])?);
        bytes.extend(words(&s.bits())?);
        bytes.extend(words(&[op.cells.1, op.width, op.kept.1])?);
        bytes.extend(cap_bytes(None));
        let buffers = [
            op.q.0,
            op.key_cache,
            op.value_cache,
            op.block_table.0,
            op.partials,
            op.cells.0,
            op.kept.0,
        ];
        // each row's kept cells are on the device: the bound is every cell of its width
        let cells = op.rows * op.width;
        self.profile_attention(
            s,
            (op.heads, None),
            (cells, cells, op.rows),
            op.key_cache,
            0,
        );
        pipeline.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [splits as u32, s.kv_heads as u32, op.rows as u32],
        );
        self.profile_reduce(op.rows * op.heads, splits, s.head_size);
        self.context.kernels.paged_decode_reduce.dispatch(
            self,
            &[op.partials.buffer, op.out.0.buffer, op.partials.buffer],
            &words(&[s.head_size, splits, op.out.1, 0, op.heads, 0, 0, 0])?,
            [
                (op.rows * op.heads) as u32,
                s.head_size.div_ceil(PAGED_REDUCE_THREADS) as u32,
                1,
            ],
        );
        self.add_work((op.rows * op.width * op.heads * s.head_size) as u64);
        for buffer in buffers.iter().copied().chain([op.out.0]) {
            self.retain(buffer.clone());
        }
        Ok(true)
    }

    // the matrix-core prompt attention and its query rows a workgroup, for heads it tiles (multiples of 16 to 128, to
    // 256 at half the rows, or 512 at a quarter) and groups within those rows
    // the prompt attention's build for `s` at `group` query heads a kv head (`variant` in place of a cm2 one, its
    // softcap twin where `capped`), and the prompt rows a workgroup takes: the one place that picks it, for the op and
    // the test running every build
    pub(crate) fn prefill_build<'p>(
        &'p self,
        s: CacheShape,
        group: usize,
        variant: Option<(&'p crate::kit::Pipeline, usize)>,
        capped: bool,
    ) -> (&'p crate::kit::Pipeline, usize) {
        let cm2 = self
            .context
            .coop
            .as_ref()
            .and_then(|coop| coop.paged_prefill_cm2(s, capped))
            .map(|shipped| variant.unwrap_or(shipped));
        match cm2 {
            Some((pipeline, cm2_rows)) => (pipeline, (cm2_rows / group).max(1)),
            None => match self.prefill_cm(s, group, capped) {
                Some((pipeline, rows)) => (pipeline, (rows / group).max(1)),
                // the wide build holds a (row, head) in four threads, half the narrow one's rows a workgroup
                None if s.head_size > MAX_PAGED_NARROW_HEAD => (
                    self.context.kernels.paged_prefill(s, capped),
                    PREFILL_ROWS / 2,
                ),
                None => (self.context.kernels.paged_prefill(s, capped), PREFILL_ROWS),
            },
        }
    }

    pub(crate) fn prefill_cm(
        &self,
        s: CacheShape,
        group: usize,
        capped: bool,
    ) -> Option<(&crate::kit::Pipeline, usize)> {
        self.context.prefill_cm(s, group, capped)
    }
}

impl crate::Context {
    /// Whether prompt attention ([`Recorder::paged_prefill`]) runs over caches of `s` for `heads` query heads.
    pub fn takes_paged_prefill(&self, s: CacheShape, heads: usize) -> bool {
        let group = heads / s.kv_heads.max(1);
        // the wide build holds a (row, head) in four threads
        let lanes = if s.head_size > MAX_PAGED_NARROW_HEAD {
            PREFILL_WIDE_LANES
        } else {
            PREFILL_LANES
        };
        // past the scalar kernels' widest heads only the matrix cores' 512-wide build takes a prompt
        let past_scalar = s.head_size > MAX_PAGED_WIDE_HEAD;
        s.head_size != 0
            && !(past_scalar
                && (s.head_size != PAGED_HEAD_512 || self.prefill_cm(s, group, false).is_none()))
            && s.head_size.is_multiple_of(lanes * PAGED_X)
            && s.readable()
            && s.kv_heads != 0
            && heads.is_multiple_of(s.kv_heads)
            && group <= MAX_PAGED_GROUP
            && PAGED_TILE.is_multiple_of(s.block_size)
            && s.block_size.is_multiple_of(PAGED_X)
    }

    pub(crate) fn prefill_cm(
        &self,
        s: CacheShape,
        group: usize,
        capped: bool,
    ) -> Option<(&crate::kit::Pipeline, usize)> {
        use crate::kernels::PrefillWidth as W;
        let (width, rows) = match s.head_size {
            h if h <= PREFILL_CM_MAX_HEAD => (W::Narrow, PREFILL_CM_ROWS),
            h if h <= PREFILL_CM_WIDE_MAX_HEAD => (W::Wide, PREFILL_CM_WIDE_ROWS),
            PAGED_HEAD_512 => (W::H512, PREFILL_CM_H512_ROWS),
            _ => return None,
        };
        if !s.head_size.is_multiple_of(PREFILL_CM_HEAD_STEP) || group > rows {
            return None;
        }
        Some((self.coop.as_ref()?.paged_prefill(s, width, capped), rows))
    }
}

impl Recorder<'_> {
    // paged_decode_reduce's label: decode and prompt calls combine very different numbers of rows and chunks
    fn profile_reduce(&self, rows: usize, chunks: usize, head_size: usize) {
        self.profile_shape(
            || format!("rows={rows} chunks={chunks} head={head_size}"),
            0,
        );
    }

    pub fn paged_decode(&self, op: &PagedDecode<'_>) -> Result<()> {
        self.paged_decode_at(op, None, None)
    }

    // `stream_chunk` overrides paged_decode_stream's positions a workgroup (a bench's sweep), and `variant` the build
    // chosen, one of the same geometry (a bench's diagnosis or comparison)
    // the decode's build and its geometry: positions a workgroup (`stream_chunk` overrides the stream and quant_rows
    // builds'), chunks and head splits; the one place that picks a build, for the op and the test running every build
    pub(crate) fn decode_plan(
        &self,
        op: &PagedDecode<'_>,
        stream_chunk: Option<usize>,
    ) -> DecodePlan<'_> {
        let s = op.shape;
        let group = op.heads / s.kv_heads.max(1);
        // an f16 cache's query heads read their keys in place (paged_decode_stream_f16), a larger group split evenly
        // over workgroups of up to PAGED_STREAM_GROUP heads, each reading the kv head's keys and values
        let stream_splits = group.div_ceil(PAGED_STREAM_GROUP).max(1);
        let stream_rejection = if s.quant.is_some() {
            Some("stream reads f16 caches, not quantized ones".to_string())
        } else if !s.f16 {
            Some("stream reads f16 caches, not f32".to_string())
        } else if !group.is_multiple_of(stream_splits) {
            Some(format!(
                "stream: group {group} splits unevenly into workgroups of {PAGED_STREAM_GROUP}"
            ))
        } else if s.head_size > PAGED_STREAM_MAX_HEAD
            || !s
                .head_size
                .is_multiple_of(PAGED_X_F16 * PAGED_STREAM_CHUNK / PAGED_STREAM_MIN_CHUNK)
        {
            Some(format!("stream has no build for head {}", s.head_size))
        } else {
            None
        };
        let stream = stream_rejection.is_none();
        let wide = stream && s.head_size.is_multiple_of(PAGED_STREAM_WIDE_HEAD);
        // a quantized cache of 2..8 bits reads its rows whole (paged_decode_quant_rows)
        let quant_rows = !stream
            && s.head_size != PAGED_HEAD_512
            && group <= QUANT_ROWS_MAX_GROUP
            && QUANT_ROWS_THREADS.is_multiple_of(s.head_size)
            && s.quant
                .is_some_and(|(k, v)| QUANT_BITS.contains(&k) && QUANT_BITS.contains(&v));
        let chunk = if quant_rows {
            stream_chunk.unwrap_or_else(|| {
                let fill = if self.context.is_unified() {
                    PAGED_STREAM_FILL
                } else {
                    PAGED_STREAM_FILL_DISCRETE
                };
                let span = op.window.map_or(op.max_context, |w| w.min(op.max_context));
                if span.div_ceil(PAGED_CHUNK) * s.kv_heads * op.seqs < fill {
                    QUANT_ROWS_SHORT_CHUNK
                } else {
                    PAGED_CHUNK
                }
            })
        } else if stream {
            stream_chunk.unwrap_or_else(|| {
                let span = op.window.map_or(op.max_context, |w| w.min(op.max_context));
                let unified = self.context.is_unified();
                let fill = if unified {
                    PAGED_STREAM_FILL
                } else {
                    PAGED_STREAM_FILL_DISCRETE
                };
                let workgroups =
                    |chunk: usize| span.div_ceil(chunk) * s.kv_heads * stream_splits * op.seqs;
                let mut chunk = PAGED_STREAM_CHUNK;
                while chunk > PAGED_STREAM_MIN_CHUNK && workgroups(chunk) < fill {
                    chunk /= 2;
                }
                // a wide build's 16 positions pay while their workgroups fit one wave; past it, the reduce's chunks cost more
                if wide
                    && !unified
                    && chunk == PAGED_STREAM_MIN_CHUNK
                    && workgroups(PAGED_STREAM_WIDE_MIN_CHUNK) <= self.context.stream_wave
                {
                    chunk = PAGED_STREAM_WIDE_MIN_CHUNK;
                }
                chunk
            })
        } else {
            PAGED_CHUNK
        };
        let mut chunks = op.max_context.div_ceil(chunk).max(1);
        if let (true, Some(window)) = (stream, op.window) {
            // a window's positions straddle one more chunk than they fill
            chunks = chunks.min(window.div_ceil(chunk) + 1);
        }
        let head_512 = s.head_size == PAGED_HEAD_512;
        let head_splits = if stream {
            stream_splits
        } else {
            // the query heads the value threads sum over a head of this size
            let fits = if head_512 {
                PAGED_HEAD_512_GROUP
            } else {
                PAGED_VALUE_HEADS * (PAGED_THREADS / s.head_size.max(1)).max(1)
            };
            group.div_ceil(fits).max(1)
        };
        let kernels = &self.context.kernels;
        let pipeline = if stream {
            Some(kernels.paged_decode_stream(chunk, wide))
        } else if quant_rows && chunk == QUANT_ROWS_SHORT_CHUNK {
            Some(&kernels.paged_decode_quant_rows_c32)
        } else if quant_rows {
            Some(&kernels.paged_decode_quant_rows)
        } else {
            kernels.paged_decode(s)
        };
        DecodePlan {
            pipeline,
            // the quant_rows builds take 32 or 64 positions a workgroup, an override past them leaving positions unread
            chunk_fits: !quant_rows || [QUANT_ROWS_SHORT_CHUNK, PAGED_CHUNK].contains(&chunk),
            group,
            chunks,
            head_512,
            head_splits,
            stream_rejection: stream_rejection.filter(|_| !quant_rows),
        }
    }

    pub(crate) fn paged_decode_at(
        &self,
        op: &PagedDecode<'_>,
        stream_chunk: Option<usize>,
        variant: Option<&crate::kit::Pipeline>,
    ) -> Result<()> {
        let s = op.shape;
        let DecodePlan {
            pipeline,
            chunk_fits,
            group,
            chunks,
            head_512,
            head_splits,
            stream_rejection,
        } = self.decode_plan(op, stream_chunk);
        let pipeline = variant.or(pipeline);
        let Some(pipeline) = pipeline.filter(|_| chunk_fits) else {
            return Err(Error::Invalid(format!(
                "no paged decode build for head size {} over this cache (positions a workgroup fitting it)",
                s.head_size
            )));
        };
        if s.head_size == 0
            || (s.head_size > MAX_PAGED_WIDE_HEAD && !head_512)
            // a rotated cache's query is rotated into f32 first
            || op.half.is_some() && s.rotated()
            || !s.head_size.is_multiple_of(PAGED_X)
            || !s.readable()
            || s.kv_heads == 0
            || !op.heads.is_multiple_of(s.kv_heads)
            || group > MAX_PAGED_GROUP
            || !group.is_multiple_of(head_splits)
            || !PAGED_TILE.is_multiple_of(s.block_size)
            || !s.block_size.is_multiple_of(PAGED_X)
            || !op.q.1.is_multiple_of(PAGED_X)
            || op.partials.len()
                < PagedDecode::partials_bytes(
                    self.context,
                    op.seqs,
                    op.heads,
                    s.head_size,
                    op.max_context,
                )
            || chunks > PagedDecode::row_chunks(self.context.stream_wave, op.max_context)
        {
            return Err(Error::Invalid(format!(
                "paged decode of {} heads over {} kv heads, head size {}, context {} ({chunks} chunks)",
                op.heads, s.kv_heads, s.head_size, op.max_context
            )));
        }
        if op.seqs == 0 {
            return Ok(());
        }
        let piece = PagedDecode::piece_seqs(
            self.context.stream_wave,
            op.heads,
            s.head_size,
            op.max_context,
        );
        let buffers = [
            op.q.0,
            op.key_cache,
            op.value_cache,
            op.block_tables.0,
            op.context_lens.0,
            op.partials,
        ];
        for first in (0..op.seqs).step_by(piece) {
            let seqs = piece.min(op.seqs - first);
            let mut bytes = words(&[
                op.heads,
                s.kv_heads,
                s.head_size,
                s.block_size,
                op.max_blocks,
            ])?;
            bytes.extend_from_slice(&op.scale.to_bits().to_le_bytes());
            bytes.extend(words(&[
                (op.q.1 + first * op.heads * s.head_size) / PAGED_X,
                op.block_tables.1 + first * op.max_blocks,
                op.context_lens.1 + first,
                chunks,
            ])?);
            bytes.extend(words(&s.bits())?);
            bytes.extend(words(&[
                op.window.unwrap_or(0),
                head_splits,
                half_type(op.half),
            ])?);
            bytes.extend(cap_bytes(op.softcap));
            if let Some(reason) = &stream_rejection {
                self.profile_fallback(|| reason.clone());
            }
            // context lengths are on the device: the bound is the longest
            let span = op.window.map_or(op.max_context, |w| w.min(op.max_context));
            // each head split reads the kv head's keys and values; each chunk its queries, and writes its partials
            let rows_bytes = op.heads * s.head_size * 4;
            let partials = op.heads * (s.head_size + 2) * 4;
            let traffic = seqs
                * (span * s.kv_heads * s.position_bytes() * head_splits
                    + chunks * (rows_bytes + partials));
            self.profile_attention(
                s,
                (op.heads, op.window),
                (seqs * span, seqs * span, seqs),
                op.key_cache,
                traffic,
            );
            pipeline.dispatch(
                self,
                &buffers.map(|b| b.buffer),
                &bytes,
                [
                    chunks as u32,
                    (s.kv_heads * head_splits) as u32,
                    seqs as u32,
                ],
            );
            self.profile_reduce(seqs * op.heads, chunks, s.head_size);
            let (sink_buffer, [sink_type, sink_off]) = sink_words(op.sinks, op.partials);
            self.context.kernels.paged_decode_reduce.dispatch(
                self,
                &[op.partials.buffer, op.out.buffer, sink_buffer.buffer],
                &words(&[
                    s.head_size,
                    chunks,
                    first * op.heads * s.head_size,
                    half_type(op.half),
                    op.heads,
                    sink_type,
                    sink_off,
                    0,
                ])?,
                [
                    (seqs * op.heads) as u32,
                    s.head_size.div_ceil(PAGED_REDUCE_THREADS) as u32,
                    1,
                ],
            );
        }
        for buffer in buffers.iter().copied().chain([op.out]) {
            self.retain(buffer.clone());
        }
        if let Some(sinks) = op.sinks {
            self.retain(sinks.scores.0.clone());
        }
        Ok(())
    }
}

pub(crate) const FLASH_BINDINGS: usize = 5;
pub(crate) const FLASH_PUSH_BYTES: u32 = 17 * 4;
pub(crate) const FLASH_SPLIT_PUSH_BYTES: u32 = 16 * 4;
// flash_decode_split: the query vec4s and heads a workgroup holds, the workgroups a call aims for (its chunks sized to
// fill them), and the step a chunk's keys are counted in
const FLASH_SPLIT_Q4: usize = 512;
const FLASH_SPLIT_MAX_SLICE: usize = 32;
const FLASH_SPLIT_WORKGROUPS: usize = 1024;
const FLASH_SPLIT_KEY_STEP: usize = 32;
const FLASH_DECODE_MAX_HEAD: usize = 512;
pub(crate) const BIASED_DECODE_PUSH_BYTES: u32 = 13 * 4;
// flash_attn.comp's rows a workgroup, widest head and vec4 width
const FLASH_ROWS: usize = 128;
const FLASH_MAX_HEAD: usize = 128;
const FLASH_VEC: usize = 4;
// half4.glsl's OFF_TYPE_SHIFT: an operand's type (0 f32, 1 bf16, 2 f16) in its offset word's top bits
const OFF_TYPE_SHIFT: u32 = 30;

// a value's type code as the kernels read it (half4.glsl, y_half.glsl, paged_decode_reduce.comp's o_type)
pub(crate) fn half_type(half: Option<Half>) -> usize {
    match half {
        None => 0,
        Some(Half::Bf16) => 1,
        Some(Half::F16) => 2,
    }
}

// an offset word (in vec4s) carrying its operand's type in the top bits
fn typed_off(off: usize, half: Option<Half>) -> Result<usize> {
    if off >> OFF_TYPE_SHIFT != 0 {
        return Err(Error::Invalid(format!("an operand offset of {off} vec4s")));
    }
    Ok(off | (half_type(half) << OFF_TYPE_SHIFT))
}

/// Fused prompt attention over contiguous f32 `q` `(batch, heads, positions, head_size)` and `k`, `v`
/// `(batch, kv_heads, keys, head_size)` into `out` laid out as `q`, for positions `first..first + count` (a call's
/// piece: [`FlashAttn::piece_positions`] bounds one submit's work). `mask` is an additive `(positions, keys)` matrix
/// every batch and head shares; `causal` skips keys past each position's diagonal, which the mask must hide too.
pub struct FlashAttn<'a> {
    pub batch: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub positions: usize,
    pub keys: usize,
    pub head_size: usize,
    pub scale: f32,
    pub causal: bool,
    pub first: usize,
    pub count: usize,
    pub q: At<'a>,
    pub k: At<'a>,
    pub v: At<'a>,
    pub mask: Option<At<'a>>,
    /// `mask` as this 16-bit float, or f32
    pub mask_half: Option<crate::Half>,
    pub out: &'a Arc<Buffer>,
    /// `q`, `k`, `v` and `out` as this 16-bit float, or f32 (a prompt's only on the matrix-core kernel:
    /// [`FlashAttn::supports_half_prompt`]).
    pub half: Option<crate::Half>,
    /// a decode's only (its split's reduce takes them)
    pub sinks: Option<Sinks<'a>>,
    /// softcap.glsl's cap on each scaled score
    pub softcap: Option<f32>,
    /// The rows a kv head's keys and values span in `k` and `v`, `keys` or more (a decode's only; a prompt's are `keys`).
    pub key_stride: usize,
}

impl FlashAttn<'_> {
    /// Whether the kernel takes this shape.
    pub fn supports(heads: usize, kv_heads: usize, head_size: usize) -> bool {
        head_size <= FLASH_MAX_HEAD && Self::supports_decode(heads, kv_heads, head_size)
    }

    fn shape_supported(&self) -> bool {
        if self.positions == 1 {
            Self::supports_decode(self.heads, self.kv_heads, self.head_size)
        } else {
            Self::supports(self.heads, self.kv_heads, self.head_size)
        }
    }

    /// Whether the prompt kernel takes this shape with 16-bit operands: the matrix-core one only.
    pub fn supports_half_prompt(
        context: &crate::Context,
        heads: usize,
        kv_heads: usize,
        head_size: usize,
    ) -> bool {
        context.has_matrix_cores()
            && Self::supports(heads, kv_heads, head_size)
            && cm_prompt_shape(heads / kv_heads, head_size)
    }

    /// Whether the kernel takes this shape at one position (decode), which reads wider heads.
    pub fn supports_decode(heads: usize, kv_heads: usize, head_size: usize) -> bool {
        kv_heads > 0
            && heads.is_multiple_of(kv_heads)
            && head_size > 0
            && head_size <= FLASH_DECODE_MAX_HEAD
            && head_size.is_multiple_of(FLASH_VEC)
    }

    /// Positions a piece of a call takes so its multiply-adds stay within one submit's work.
    pub fn piece_positions(heads: usize, keys: usize, head_size: usize) -> usize {
        let per_position = (2 * heads * keys.max(1) * head_size) as u64;
        let positions = (crate::kit::WORK_PER_SUBMIT / per_position) as usize;
        positions.max(FLASH_ROWS).next_multiple_of(FLASH_ROWS)
    }

    // the query heads a workgroup's rows take (a divisor of the group), and its positions
    fn rows(&self) -> (usize, usize) {
        let group = self.heads / self.kv_heads;
        let row_heads = (1..=group.min(FLASH_ROWS))
            .rev()
            .find(|h| group.is_multiple_of(*h))
            .unwrap_or(1);
        (row_heads, FLASH_ROWS / row_heads)
    }
}

/// The attention of a cache's last position, a workgroup a query head, over f32 `k` and `v` read in place: a kv head's
/// keys are `head_size`-wide rows from `kv_head_stride` floats past the last head's, a batch `kv_batch_stride` past the
/// last. `bias` holds `extent + 1` floats a (batch, head): the additive bias at distances `0..extent` (none past them),
/// then the head's sink logit (with a zero value); keys `window` or more back are hidden (`0` for none). `q` and `out`
/// are contiguous `(batch, heads, head_size)`.
pub struct BiasedDecode<'a> {
    pub batch: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub keys: usize,
    pub head_size: usize,
    pub kv_head_stride: usize,
    pub kv_batch_stride: usize,
    pub extent: usize,
    pub window: usize,
    pub scale: f32,
    pub q: At<'a>,
    pub k: At<'a>,
    pub v: At<'a>,
    pub bias: At<'a>,
    pub out: &'a Arc<Buffer>,
}

impl Recorder<'_> {
    // one position a head over chunks of the keys, then paged_decode_reduce's combine
    fn flash_decode_split(&self, op: &FlashAttn<'_>) -> Result<()> {
        let group = op.heads / op.kv_heads;
        let head4 = op.head_size / FLASH_VEC;
        // the most query heads of a kv head a workgroup holds: a divisor of the group
        let slice = (1..=group.min(FLASH_SPLIT_MAX_SLICE))
            .rev()
            .find(|s| group.is_multiple_of(*s) && s * head4 <= FLASH_SPLIT_Q4)
            .unwrap_or(1);
        let columns = op.kv_heads * (group / slice);
        let chunk = (op.keys * columns * op.batch)
            .div_ceil(FLASH_SPLIT_WORKGROUPS)
            .next_multiple_of(FLASH_SPLIT_KEY_STEP);
        let chunks = op.keys.div_ceil(chunk).max(1);
        let rows = op.batch * op.heads;
        let partials = Arc::new(Buffer::new(
            self.context.device(),
            rows * chunks * (op.head_size + 2) * 4,
        )?);
        let mut bytes = words(&[op.keys, op.heads, op.kv_heads, head4])?;
        bytes.extend_from_slice(&op.scale.to_bits().to_le_bytes());
        bytes.extend(words(&[
            op.q.1 / FLASH_VEC,
            op.k.1 / FLASH_VEC,
            op.v.1 / FLASH_VEC,
            op.mask.map_or(0, |m| m.1),
            op.mask.map_or(0, |_| 1 + half_type(op.mask_half)),
            chunks,
            chunk,
            slice,
            group / slice,
        ])?);
        bytes.extend(cap_bytes(op.softcap));
        bytes.extend(words(&[op.key_stride])?);
        // without a mask the queries stand in for its binding, never read
        let mask = op.mask.map_or(op.q.0, |m| m.0);
        let kernels = &self.context.kernels;
        let pipeline = match op.half {
            None => &kernels.flash_decode_split,
            Some(crate::Half::Bf16) => &kernels.flash_decode_split_bf16,
            Some(crate::Half::F16) => &kernels.flash_decode_split_f16,
        };
        pipeline.dispatch(
            self,
            &[
                op.q.0.buffer,
                op.k.0.buffer,
                op.v.0.buffer,
                mask.buffer,
                partials.buffer,
            ],
            &bytes,
            [columns as u32, chunks as u32, op.batch as u32],
        );
        let (sink_buffer, [sink_type, sink_off]) = sink_words(op.sinks, &partials);
        kernels.paged_decode_reduce.dispatch(
            self,
            &[partials.buffer, op.out.buffer, sink_buffer.buffer],
            &words(&[
                op.head_size,
                chunks,
                0,
                half_type(op.half),
                op.heads,
                sink_type,
                sink_off,
                0,
            ])?,
            [
                rows as u32,
                op.head_size.div_ceil(PAGED_REDUCE_THREADS) as u32,
                1,
            ],
        );
        self.add_work((2 * rows * op.keys * op.head_size) as u64);
        for buffer in [op.q.0, op.k.0, op.v.0, mask, op.out, sink_buffer] {
            self.retain(buffer.clone());
        }
        self.retain(partials);
        Ok(())
    }

    pub fn biased_decode(&self, op: &BiasedDecode<'_>) -> Result<()> {
        let vec4 = |at: usize| at.is_multiple_of(FLASH_VEC);
        if !FlashAttn::supports(op.heads, op.kv_heads, op.head_size)
            || ![
                op.q.1,
                op.k.1,
                op.v.1,
                op.kv_head_stride,
                op.kv_batch_stride,
            ]
            .into_iter()
            .all(vec4)
        {
            return Err(Error::Invalid(format!(
                "biased decode of {} heads over {} kv heads, head size {}",
                op.heads, op.kv_heads, op.head_size
            )));
        }
        if op.batch == 0 {
            return Ok(());
        }
        let mut bytes = words(&[op.keys, op.heads, op.kv_heads, op.head_size / FLASH_VEC])?;
        bytes.extend_from_slice(&op.scale.to_bits().to_le_bytes());
        bytes.extend(words(&[
            op.q.1 / FLASH_VEC,
            op.k.1 / FLASH_VEC,
            op.v.1 / FLASH_VEC,
            op.bias.1,
            op.kv_head_stride / FLASH_VEC,
            op.kv_batch_stride / FLASH_VEC,
            op.extent,
            op.window,
        ])?);
        let buffers = [op.q.0, op.k.0, op.v.0, op.bias.0, op.out];
        self.context.kernels.biased_decode.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [op.heads as u32, 1, op.batch as u32],
        );
        self.add_work((2 * op.batch * op.heads * op.keys * op.head_size) as u64);
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }
}

impl Recorder<'_> {
    pub fn flash_attn(&self, op: &FlashAttn<'_>) -> Result<()> {
        let vec4 = |at: usize| at.is_multiple_of(FLASH_VEC);
        if !op.shape_supported()
            || (op.causal && op.keys < op.positions)
            || op.first + op.count > op.positions
            || (op.half.is_some() && op.positions != 1 && self.flash_attn_cm(op).is_none())
            || (op.sinks.is_some() && op.positions != 1)
            || ![op.q.1, op.k.1, op.v.1].into_iter().all(vec4)
        {
            return Err(Error::Invalid(format!(
                "fused attention of {} heads over {} kv heads, head size {}, {} positions over {} keys",
                op.heads, op.kv_heads, op.head_size, op.positions, op.keys
            )));
        }
        if op.count == 0 || op.batch == 0 {
            return Ok(());
        }
        if op.positions == 1 {
            return self.flash_decode_split(op);
        }
        let (row_heads, row_positions) = op.rows();
        let chunks = op.heads / op.kv_heads / row_heads;
        let mut bytes = words(&[
            op.positions,
            op.keys,
            op.heads,
            op.kv_heads,
            op.head_size / FLASH_VEC,
        ])?;
        bytes.extend_from_slice(&op.scale.to_bits().to_le_bytes());
        bytes.extend(words(&[
            typed_off(op.q.1 / FLASH_VEC, op.half)?,
            op.k.1 / FLASH_VEC,
            op.v.1 / FLASH_VEC,
            op.mask.map_or(0, |m| m.1),
            0,
            op.mask.map_or(0, |_| 1 + half_type(op.mask_half)),
            usize::from(op.causal),
            row_heads,
            row_positions,
            op.first,
        ])?);
        bytes.extend(cap_bytes(op.softcap));
        // without a mask the queries stand in for its binding, never read
        let mask = op.mask.map_or(op.q.0, |m| m.0);
        let buffers = [op.q.0, op.k.0, op.v.0, mask, op.out];
        if let Some(pipeline) = self.flash_attn_cm(op) {
            let group = op.heads / op.kv_heads;
            pipeline.dispatch(
                self,
                &buffers.map(|b| b.buffer),
                &bytes,
                [
                    op.count.div_ceil(PREFILL_CM_ROWS / group) as u32,
                    op.kv_heads as u32,
                    op.batch as u32,
                ],
            );
        } else {
            self.context.kernels.flash_attn.dispatch(
                self,
                &buffers.map(|b| b.buffer),
                &bytes,
                [
                    op.count.div_ceil(row_positions) as u32,
                    (op.kv_heads * chunks) as u32,
                    op.batch as u32,
                ],
            );
        }
        let keys = if op.causal { op.keys / 2 + 1 } else { op.keys };
        self.add_work((2 * op.batch * op.heads * op.count * keys * op.head_size) as u64);
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }
}

impl Recorder<'_> {
    // the matrix-core prompt attention, for the heads and groups paged_prefill_cm tiles
    fn flash_attn_cm(&self, op: &FlashAttn<'_>) -> Option<&crate::kit::Pipeline> {
        if !cm_prompt_shape(op.heads / op.kv_heads, op.head_size) {
            return None;
        }
        Some(&self.context.coop.as_ref()?.flash_attn)
    }
}

// the heads and groups paged_prefill_cm's tiling (and flash_attn_cm's) takes
fn cm_prompt_shape(group: usize, head_size: usize) -> bool {
    head_size.is_multiple_of(PREFILL_CM_HEAD_STEP)
        && head_size <= PREFILL_CM_MAX_HEAD
        && group <= PREFILL_CM_ROWS
}

pub(crate) const RANKED_DRAW_BINDINGS: usize = 5;
pub(crate) const RANKED_DRAW_PUSH_BYTES: u32 = 3 * 4;

/// A token drawn from each of `rows` packed [`RankedTopK`] rows under its sampler's filters, with the support it was
/// drawn from: `params` holds [`RankedDraw::PARAM_WORDS`] words a row (inverse temperature, top-k or 0, top-p and
/// min-p as f32 bits, a uniform in `[0, 1)`); `ids` and `probs` take [`RankedTopK::K`] entries a row (u32, f32),
/// `tokens` one u32 a row.
pub struct RankedDraw<'a> {
    pub rows: usize,
    pub packed: At<'a>,
    pub params: At<'a>,
    pub ids: &'a Arc<Buffer>,
    pub probs: &'a Arc<Buffer>,
    pub tokens: &'a Arc<Buffer>,
}

impl RankedDraw<'_> {
    pub const PARAM_WORDS: usize = 5;
}

impl Recorder<'_> {
    pub fn ranked_draw(&self, op: &RankedDraw<'_>) -> Result<()> {
        let k = RankedTopK::K;
        if op.ids.len() < op.rows * k * 4
            || op.probs.len() < op.rows * k * 4
            || op.tokens.len() < op.rows * 4
            || op.rows > MAX_DISPATCH_GROUPS
        {
            return Err(Error::Invalid(format!("ranked draw of {} rows", op.rows)));
        }
        if op.rows == 0 {
            return Ok(());
        }
        let buffers = [op.packed.0, op.params.0, op.ids, op.probs, op.tokens];
        self.context.kernels.ranked_draw.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &words(&[op.rows, op.packed.1, op.params.1])?,
            [op.rows as u32, 1, 1],
        );
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }
}

pub(crate) const RELPOS_BINDINGS: usize = 6;
pub(crate) const RELPOS_PUSH_BYTES: u32 = 10 * 4;
// flash_attn_relpos_cm's padding rows before its tables' first head (FRONT) and after their last (a span runs up to
// 33 past, a key tile 31)
const RELPOS_FRONT: usize = 64;
const RELPOS_BACK: usize = 64;
// its query rows a workgroup
const RELPOS_ROWS: usize = 64;
// f32s a convert_f16 thread takes
const CONVERT_VALUES: usize = 2;

/// Attention with a relative-position term (Transformer-XL's, as the FastConformer's), a query head a key head:
/// score(i, j) = qc_i . k_j + qp_i . p[pos_base - i + j], both query sets scaled beforehand, softmax over the keys.
/// `qc`, `qp`, `out` are contiguous f32 `(batch, heads, positions, head_size)`; `k`, `v` and `p` the f16 tables
/// [`Recorder::relpos_table`] wrote from `(batch, heads, keys, head_size)` keys and values and `(batch, heads, p_rows,
/// head_size)` positions; the call takes positions `first..first + count`.
pub struct RelPosAttn<'a> {
    pub batch: usize,
    pub heads: usize,
    pub positions: usize,
    pub keys: usize,
    pub head_size: usize,
    pub p_rows: usize,
    pub pos_base: usize,
    pub first: usize,
    pub count: usize,
    pub qc: At<'a>,
    pub qp: At<'a>,
    pub k: &'a Arc<Buffer>,
    pub v: &'a Arc<Buffer>,
    pub p: &'a Arc<Buffer>,
    pub out: &'a Arc<Buffer>,
}

impl RelPosAttn<'_> {
    /// Whether the kernel takes this head size.
    pub fn supports(head_size: usize) -> bool {
        head_size > 0
            && head_size.is_multiple_of(PREFILL_CM_HEAD_STEP)
            && head_size <= PREFILL_CM_MAX_HEAD
    }

    /// An f16 table's bytes over `rows` a head, padded before its first head and after its last.
    pub fn table_bytes(batch: usize, heads: usize, rows: usize, head_size: usize) -> usize {
        (RELPOS_FRONT + batch * heads * rows + RELPOS_BACK) * head_size * 2
    }

    /// Positions a piece of a call takes so its multiply-adds stay within one submit's work: the content, position
    /// (a tile's span, ~1.5 its keys) and value products.
    pub fn piece_positions(heads: usize, keys: usize, head_size: usize) -> usize {
        let per_position = (7 * heads * keys.max(1) * head_size) as u64;
        let positions = (crate::kit::WORK_PER_SUBMIT / per_position) as usize;
        positions.max(RELPOS_ROWS).next_multiple_of(RELPOS_ROWS)
    }
}

impl Recorder<'_> {
    /// `x` (`count` f32s of `(batch, heads, rows, head_size)`) as one of [`RelPosAttn`]'s f16 tables into `table`
    /// ([`RelPosAttn::table_bytes`]), its padding zeros.
    pub fn relpos_table(
        &self,
        x: At<'_>,
        count: usize,
        head_size: usize,
        table: &Arc<Buffer>,
    ) -> Result<()> {
        let coop = self.context.coop.as_ref().ok_or_else(|| {
            Error::Invalid("relative-position attention runs on matrix cores".into())
        })?;
        let bytes = (count + (RELPOS_FRONT + RELPOS_BACK) * head_size) * 2;
        self.fill(table.buffer, bytes.next_multiple_of(4) as u64, 0);
        let pairs = count.div_ceil(CONVERT_VALUES);
        let groups = pairs.div_ceil(crate::kernels::CONVERT_THREADS);
        let groups_x = grid_x(groups);
        coop.convert_f16.dispatch(
            self,
            &[x.0.buffer, table.buffer],
            &words(&[count, x.1, RELPOS_FRONT * head_size / CONVERT_VALUES])?,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        self.retain(x.0.clone());
        self.retain(table.clone());
        Ok(())
    }

    pub fn relpos_attn(&self, op: &RelPosAttn<'_>) -> Result<()> {
        let vec4 = |at: usize| at.is_multiple_of(FLASH_VEC);
        let coop = self.context.coop.as_ref();
        if !RelPosAttn::supports(op.head_size)
            || op.first + op.count > op.positions
            || op.pos_base + 1 < op.positions
            || op.pos_base + op.keys > op.p_rows
            || ![op.qc.1, op.qp.1].into_iter().all(vec4)
            || coop.is_none()
        {
            return Err(Error::Invalid(format!(
                "relative-position attention of {} heads, head size {}, {} positions over {} keys and {} position rows",
                op.heads, op.head_size, op.positions, op.keys, op.p_rows
            )));
        }
        if op.count == 0 || op.batch == 0 {
            return Ok(());
        }
        let bytes = words(&[
            op.positions,
            op.keys,
            op.heads,
            op.head_size / FLASH_VEC,
            op.p_rows,
            op.pos_base,
            op.qc.1 / FLASH_VEC,
            op.qp.1 / FLASH_VEC,
            0,
            op.first,
        ])?;
        let buffers = [op.qc.0, op.qp.0, op.k, op.v, op.p, op.out];
        coop.expect("checked above").flash_attn_relpos.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [
                op.count.div_ceil(RELPOS_ROWS) as u32,
                op.heads as u32,
                op.batch as u32,
            ],
        );
        self.add_work((7 * op.batch * op.heads * op.count * op.keys * op.head_size) as u64);
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }
}

pub(crate) const RANKED_BINDINGS: usize = 2;
pub(crate) const RANKED_PUSH_BYTES: u32 = 2 * 4;
pub(crate) const RANKED_PART_PUSH_BYTES: u32 = 4 * 4;
// logits a ranked_topk_part workgroup takes (the last of a row takes the remainder)
const RANKED_CHUNK: usize = 4096;

/// Each of `rows` logits rows of `vocab` (from `logits`, f32 or `half` 16-bit float): its [`RankedTopK::K`] largest
/// values sorted descending (ties to the lower index), their indices as floats, the softmax normalizer at
/// `inv_temperature` and the scaled max, [`RankedTopK::row_floats`] a row into `out`.
pub struct RankedTopK<'a> {
    pub rows: usize,
    pub vocab: usize,
    pub inv_temperature: f32,
    pub logits: At<'a>,
    pub half: Option<Half>,
    /// each row's chunks' candidates: [`RankedTopK::scratch_bytes`]
    pub scratch: &'a Arc<Buffer>,
    pub out: &'a Arc<Buffer>,
}

impl RankedTopK<'_> {
    pub const K: usize = 128;

    pub fn row_floats() -> usize {
        2 * Self::K + 2
    }

    fn chunks(vocab: usize) -> usize {
        (vocab / RANKED_CHUNK).max(1)
    }

    pub fn scratch_bytes(rows: usize, vocab: usize) -> usize {
        rows * Self::chunks(vocab) * Self::row_floats() * 4
    }
}

impl Recorder<'_> {
    pub fn ranked_top_k(&self, op: &RankedTopK<'_>) -> Result<()> {
        let temperature_ok = op.inv_temperature.is_finite() && op.inv_temperature > 0.0;
        if op.vocab < RankedTopK::K
            || !temperature_ok
            || op.out.len() < op.rows * RankedTopK::row_floats() * 4
            || op.scratch.len() < RankedTopK::scratch_bytes(op.rows, op.vocab)
            || op.rows > MAX_DISPATCH_GROUPS
        {
            return Err(Error::Invalid(format!(
                "ranked top-{} of {} rows of {} at inverse temperature {}",
                RankedTopK::K,
                op.rows,
                op.vocab,
                op.inv_temperature
            )));
        }
        if op.rows == 0 {
            return Ok(());
        }
        // each chunk's candidates over many workgroups, then a workgroup a row picks from them
        let chunks = RankedTopK::chunks(op.vocab);
        let mut bytes = words(&[op.vocab, op.logits.1])?;
        bytes.extend_from_slice(&op.inv_temperature.to_bits().to_le_bytes());
        bytes.extend(words(&[chunks])?);
        let part = match op.half {
            None => &self.context.kernels.ranked_topk_part,
            Some(Half::Bf16) => &self.context.kernels.ranked_topk_part_bf16,
            Some(Half::F16) => &self.context.kernels.ranked_topk_part_f16,
        };
        part.dispatch(
            self,
            &[op.logits.0.buffer, op.scratch.buffer],
            &bytes,
            [chunks as u32, op.rows as u32, 1],
        );
        let mut bytes = words(&[chunks])?;
        bytes.extend_from_slice(&op.inv_temperature.to_bits().to_le_bytes());
        self.context.kernels.ranked_topk.dispatch(
            self,
            &[op.scratch.buffer, op.out.buffer],
            &bytes,
            [op.rows as u32, 1, 1],
        );
        for buffer in [op.logits.0, op.scratch, op.out] {
            self.retain(buffer.clone());
        }
        Ok(())
    }
}

pub(crate) const PENALIZE_BINDINGS: usize = 2;
pub(crate) const PENALIZE_PUSH_BYTES: u32 = 6 * 4;
const PENALIZE_THREADS: usize = 64;

/// The sampler's frequency, presence and repetition penalties and logit bias on rows of `vocab` f32 `logits`, in
/// place, through `count` u32 4-word entries (`row << 1 | seen`, token, generated count, bias bits), one a distinct
/// token of a row.
pub struct Penalize<'a> {
    pub vocab: usize,
    pub count: usize,
    pub logits: At<'a>,
    pub entries: At<'a>,
    pub frequency: f32,
    pub presence: f32,
    pub repetition: f32,
}

impl Recorder<'_> {
    pub fn penalize(&self, op: &Penalize<'_>) -> Result<()> {
        if op.entries.0.len() < (op.entries.1 + 4 * op.count) * 4 || !op.entries.1.is_multiple_of(4)
        {
            return Err(Error::Invalid(format!("{} penalty entries", op.count)));
        }
        if op.count == 0 {
            return Ok(());
        }
        let mut bytes = words(&[op.vocab, op.count, op.logits.1])?;
        for value in [op.frequency, op.presence, op.repetition] {
            bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        let buffers = [op.logits.0, op.entries.0];
        self.context.kernels.penalize.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [op.count.div_ceil(PENALIZE_THREADS) as u32, 1, 1],
        );
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }
}

pub(crate) const MS_DEFORM_ATTN_BINDINGS: usize = 4;
pub(crate) const MS_DEFORM_ATTN_PUSH_BYTES: u32 = 22 * 4;
const MS_DEFORM_ATTN_THREADS: usize = 256;

/// Multi-scale deformable attention (bilinear, zero-padded) over up to 4 spatial levels: `v (b, s, h, d)`,
/// `loc (b, q, h, l, p, 2)`, `attn (b, q, h, l, p)` -> `out (b, q, h * d)` in f32 or `half` 16-bit float.
pub struct MsDeformAttn<'a> {
    pub b: usize,
    pub s: usize,
    pub q: usize,
    pub h: usize,
    pub d: usize,
    pub p: usize,
    pub levels: &'a [(usize, usize)],
    pub v: At<'a>,
    pub loc: At<'a>,
    pub attn: At<'a>,
    pub half: Option<Half>,
    pub out: &'a Arc<Buffer>,
}

impl MsDeformAttn<'_> {
    pub const MAX_LEVELS: usize = 4;
}

impl Recorder<'_> {
    pub fn ms_deform_attn(&self, op: &MsDeformAttn<'_>) -> Result<()> {
        let l = op.levels.len();
        if l == 0 || l > MsDeformAttn::MAX_LEVELS {
            return Err(Error::Invalid(format!(
                "ms_deform_attn takes 1..={} levels, got {l}",
                MsDeformAttn::MAX_LEVELS
            )));
        }
        let n = op.b * op.q * op.h * op.d;
        let elem_bytes = if op.half.is_some() { 2 } else { 4 };
        if op.out.len() < n * elem_bytes {
            return Err(Error::Invalid(format!(
                "ms_deform_attn output of {n} elems"
            )));
        }
        if n == 0 {
            return Ok(());
        }
        let mut lh = [0usize; MsDeformAttn::MAX_LEVELS];
        let mut lw = [0usize; MsDeformAttn::MAX_LEVELS];
        let mut ls = [0usize; MsDeformAttn::MAX_LEVELS];
        let mut acc = 0usize;
        for (i, &(h, w)) in op.levels.iter().enumerate() {
            lh[i] = h;
            lw[i] = w;
            ls[i] = acc;
            acc += h * w;
        }
        if acc != op.s {
            return Err(Error::Invalid(format!(
                "ms_deform_attn level shapes cover {acc} tokens, expected {}",
                op.s
            )));
        }
        let mut all = Vec::with_capacity(22);
        all.extend_from_slice(&[
            n, op.s, op.q, op.h, op.d, l, op.p, op.v.1, op.loc.1, op.attn.1,
        ]);
        all.extend_from_slice(&lh);
        all.extend_from_slice(&lw);
        all.extend_from_slice(&ls);
        let bytes = words(&all)?;
        let kernel = match op.half {
            None => &self.context.kernels.ms_deform_attn,
            Some(Half::Bf16) => &self.context.kernels.ms_deform_attn_bf16,
            Some(Half::F16) => &self.context.kernels.ms_deform_attn_f16,
        };
        let groups = n.div_ceil(MS_DEFORM_ATTN_THREADS).min(MAX_DISPATCH_GROUPS) as u32;
        let buffers = [op.v.0, op.loc.0, op.attn.0, op.out];
        kernel.dispatch(self, &buffers.map(|b| b.buffer), &bytes, [groups, 1, 1]);
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }
}

pub(crate) const MASK_TO_BOX_BINDINGS: usize = 2;
pub(crate) const MASK_TO_BOX_PUSH_BYTES: u32 = 3 * 4;

/// Normalized cxcywh bounding box of each `(rows, h * w)` f32 mask row's `> 0` pixels (zeros when empty),
/// written as `(rows, 4)` f32 into `out`.
pub struct MaskToBox<'a> {
    pub rows: usize,
    pub h: usize,
    pub w: usize,
    pub masks: At<'a>,
    pub out: &'a Arc<Buffer>,
}

impl Recorder<'_> {
    pub fn mask_to_box(&self, op: &MaskToBox<'_>) -> Result<()> {
        if op.h == 0 || op.w == 0 || op.rows > MAX_DISPATCH_GROUPS || op.out.len() < op.rows * 4 * 4
        {
            return Err(Error::Invalid(format!(
                "mask_to_box of {} rows of {}x{}",
                op.rows, op.h, op.w
            )));
        }
        if op.rows == 0 {
            return Ok(());
        }
        let bytes = words(&[op.masks.1, op.h, op.w])?;
        let buffers = [op.masks.0, op.out];
        self.context.kernels.mask_to_box.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [op.rows as u32, 1, 1],
        );
        for buffer in buffers {
            self.retain(buffer.clone());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_pairs_count_each_rows_keys_within_its_window() {
        // rows at positions 7..10 of 10: 8 + 9 + 10 keys
        assert_eq!(causal_pairs(3, 10, None), 27);
        // the same rows capped at 9 keys
        assert_eq!(causal_pairs(3, 10, Some(9)), 26);
        assert_eq!(causal_pairs(4, 4, None), 10);
    }

    #[test]
    fn a_positions_bytes_are_its_key_and_value_rows() {
        let shape = |f16, quant| CacheShape {
            kv_heads: 1,
            head_size: 128,
            block_size: 32,
            x: if f16 { PAGED_X_F16 } else { PAGED_X },
            f16,
            quant,
        };
        assert_eq!(shape(true, None).position_bytes(), 2 * 128 * 2);
        assert_eq!(shape(false, None).position_bytes(), 2 * 128 * 4);
        // 4-bit keys, 8-bit values, a scale byte each 16 values
        assert_eq!(shape(true, Some((4, 8))).position_bytes(), 64 + 8 + 128 + 8);
        assert_eq!(
            shape(true, Some((NVFP4_BITS, NVFP4_BITS))).position_bytes(),
            2 * (64 + 128 / NVFP4_GROUP)
        );
    }
}
