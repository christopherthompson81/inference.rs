//! An expert FFN (a GLU, or one activation over `up` alone) run on the CPU straight from GGUF blocks in host memory:
//! the routes a GPU expert cache misses, or a whole layer's experts on the CPU.

use inference_tensor::quantized::GgmlType;
use inference_tensor::quantized::k_quants::{BlockQ8K, QK_K};
use inference_tensor::{Result, bail};

use super::cpu_dot;

// Tokens one expert row is dotted against per pass, decoding its blocks once for all of them
const DOT_TOKENS: usize = 4;
// Rows a 32-value register tile covers (a lane each) beside its `DOT_TOKENS` tokens, and the fewest rows an item takes
const TILE_ROWS: usize = 8;
// Weights one work item decodes into its i16 tile; its row count is a power of two from 2 to QK_K, so it divides
// every projection's rows
const TILE_ELEMS: usize = 8 * 1024;
// An expert's routed tokens from which decoding its rows once into a tile beats the per-quad kernels
const TILE_MIN_TOKENS: usize = 8;
// Most routes one work item runs; past it an expert's routes split, decoding its tiles once per span
const SPAN_TOKENS: usize = 32;
// Grabs of the pool's chunked loop that each drain the item cursor; at least the pool's thread count
const DRAINERS: usize = 256;
// Consecutive items (an expert's neighbouring row tiles) one grab takes, keeping its output stores off other cores' lines
const GRAB_ITEMS: usize = 16;
// Q8_K blocks from which quantizing activations is split over the pool, and the blocks one item quantizes
const PARALLEL_QUANT_BLOCKS: usize = 256;
const QUANT_ITEM_BLOCKS: usize = 64;
// Tokens one item of the final weighted sum adds up
const SUM_ITEM_TOKENS: usize = 8;

use super::cpu_dot::{Q8Block32, QK32, TileRow};
use super::hadamard::HadamardRotation;
use super::kernel::GgufType;
use crate::MoeGlu;

/// A weight's GGUF blocks in host memory, with its logical dims (outermost first).
pub struct CpuGgufBlocks<'a> {
    pub ty: GgufType,
    pub dims: &'a [usize],
    pub bytes: std::borrow::Cow<'a, [u8]>,
    /// As [`CpuExpertProjection::scales`].
    pub scales: Option<Vec<f32>>,
}

impl CpuGgufBlocks<'_> {
    /// The blocks as every expert's matrix, when the dims are `[experts, rows, cols]`.
    pub fn expert_projection(&self) -> Option<CpuExpertProjection<'_>> {
        let [_, rows, cols] = *self.dims else {
            return None;
        };
        Some(CpuExpertProjection {
            ty: self.ty,
            bytes: &self.bytes,
            rows,
            cols,
            scales: self.scales.as_deref(),
        })
    }
}

/// Whether the CPU expert path runs this type at this width.
pub fn supports(ty: GgufType, cols: usize) -> bool {
    (cpu_dot::supports(ty) && cols.is_multiple_of(QK_K))
        || (cpu_dot::supports_32(ty) && cols.is_multiple_of(ty.block_size()))
}

/// Whether weights of this type that live on the CPU skip these kernels. They round activations to int8, which changes
/// what DeepSeek V4's sparse attention selects; experts offloaded from a GPU take them, as its kernels round too.
pub(super) fn resident_stays_exact(ty: GgufType) -> bool {
    ty == GgufType::Mxfp4 || inference_tensor::quantized::cpu_exact()
}

/// [`supports`] for experts that live on the CPU rather than being offloaded from a GPU.
pub fn supports_resident(ty: GgufType, cols: usize) -> bool {
    !resident_stays_exact(ty) && supports(ty, cols)
}

/// One projection of every expert: `experts` matrices of `rows x cols`, expert-major, as GGUF stores `*_exps`.
#[derive(Clone, Copy)]
pub struct CpuExpertProjection<'a> {
    pub ty: GgufType,
    pub bytes: &'a [u8],
    pub rows: usize,
    pub cols: usize,
    /// What the outputs are multiplied by, before an activation: one an expert, or one a row of each expert.
    pub scales: Option<&'a [f32]>,
}

impl CpuExpertProjection<'_> {
    #[inline]
    fn row_bytes(&self) -> usize {
        self.ty.row_scale_bytes() + self.cols / self.ty.block_size() * self.ty.type_size()
    }

    // a 32-wide type, whose activations are Q8 blocks of 32 rather than Q8_K
    fn is_32(&self) -> bool {
        cpu_dot::supports_32(self.ty)
    }

    #[inline]
    fn row(&self, expert: usize, row: usize) -> &[u8] {
        let row_bytes = self.row_bytes();
        &self.bytes[(expert * self.rows + row) * row_bytes..][..row_bytes]
    }

    fn experts(&self) -> usize {
        self.bytes.len() / (self.rows * self.row_bytes())
    }

    #[inline]
    fn scale(&self, expert: usize, row: usize) -> f32 {
        match self.scales {
            None => 1.0,
            Some(scales) if scales.len() == self.experts() => scales[expert],
            Some(scales) => scales[expert * self.rows + row],
        }
    }

    fn check(&self, name: &str) -> Result<()> {
        if !supports(self.ty, self.cols) {
            bail!(
                "{name}: {:?} rows of {} cannot run on the CPU expert path",
                self.ty,
                self.cols
            );
        }
        if !self
            .bytes
            .len()
            .is_multiple_of(self.rows * self.row_bytes())
        {
            bail!("{name}: {} bytes are not whole experts", self.bytes.len());
        }
        if let Some(scales) = self.scales
            && scales.len() != self.experts()
            && scales.len() != self.experts() * self.rows
        {
            bail!(
                "{name}: {} scales for {} experts",
                scales.len(),
                self.experts()
            );
        }
        Ok(())
    }
}

/// How an expert's hidden rows come from `up`: gated, as [`MoeGlu`] says, or `relu(up)^2` (Nemotron-H's experts), `up`
/// first softly capped as `cap tanh(up / cap)` where there is a cap (NemoChonk's).
#[derive(Clone, Copy)]
pub enum CpuExpertGate<'a> {
    Glu {
        gate: CpuExpertProjection<'a>,
        act: MoeGlu,
    },
    SquaredRelu {
        cap: Option<f32>,
    },
}

fn capped_relu_sqr(up: f32, cap: Option<f32>) -> f32 {
    let up = up.max(0.0);
    let up = cap.map_or(up, |cap| cap * (up / cap).tanh());
    up * up
}

/// gate, up and down of one MoE layer's experts.
#[derive(Clone, Copy)]
pub struct CpuExperts<'a> {
    pub gate: CpuExpertGate<'a>,
    pub up: CpuExpertProjection<'a>,
    pub down: CpuExpertProjection<'a>,
    /// What the hidden rows of a folded down take before it.
    pub down_rotation: Option<&'a HadamardRotation>,
}

/// One routed pick: token row `token` sends to `expert` with routing weight `weight`.
#[derive(Clone, Copy, Debug)]
pub struct CpuExpertRoute {
    pub token: usize,
    pub expert: usize,
    pub weight: f32,
}

// Q8_K blocks of `xs`, and their values widened to i16 when `wide`, split over the pool once the rows are many
pub(super) fn quantize_rows(xs: &[f32], wide: bool) -> (Vec<BlockQ8K>, Vec<i16>) {
    let n = xs.len() / QK_K;
    let mut ys = vec![BlockQ8K::zeros(); n];
    let mut qs = vec![0i16; if wide { xs.len() } else { 0 }];
    let run = |blocks: std::ops::Range<usize>, ys: &mut [BlockQ8K], qs: &mut [i16]| {
        BlockQ8K::from_float(&xs[blocks.start * QK_K..blocks.end * QK_K], ys);
        if wide {
            cpu_dot::widen_into(ys, qs);
        }
    };
    if n < PARALLEL_QUANT_BLOCKS {
        run(0..n, &mut ys, &mut qs);
        return (ys, qs);
    }
    let (ys_out, qs_out) = (Disjoint(ys.as_mut_ptr()), Disjoint(qs.as_mut_ptr()));
    let wide_len = if wide { QK_K } else { 0 };
    let items = n.div_ceil(QUANT_ITEM_BLOCKS);
    for_each_parallel(items, |item| {
        let blocks = item * QUANT_ITEM_BLOCKS..n.min((item + 1) * QUANT_ITEM_BLOCKS);
        // SAFETY: each item's blocks (and their values) belong to it alone
        let (ys, qs) = unsafe {
            (
                ys_out.slice(blocks.start, blocks.len()),
                qs_out.slice(blocks.start * wide_len, blocks.len() * wide_len),
            )
        };
        run(blocks, ys, qs);
    });
    (ys, qs)
}

// Q8 blocks of 32 of `xs`, for the projections of a 32-wide type
pub(super) fn quantize_rows_32(xs: &[f32]) -> Vec<Q8Block32> {
    let n = xs.len() / QK32;
    let mut ys = vec![Q8Block32::ZERO; n];
    let out = Disjoint(ys.as_mut_ptr());
    let item_blocks = QUANT_ITEM_BLOCKS * QK_K / QK32;
    for_each_parallel(n.div_ceil(item_blocks), |item| {
        let blocks = item * item_blocks..n.min((item + 1) * item_blocks);
        // SAFETY: each item's blocks belong to it alone
        let ys = unsafe { out.slice(blocks.start, blocks.len()) };
        Q8Block32::quantize(&xs[blocks.start * QK32..blocks.end * QK32], ys);
    });
    ys
}

// The quantized matmuls' barrier pool spins between calls, so a second pool here would fight it for the cores.
// Items cost what their span's length makes them, so each worker drains one shared cursor a few items at a time.
pub(super) fn for_each_parallel(n_items: usize, f: impl Fn(usize) + Sync) {
    if n_items == 1 {
        return f(0);
    }
    let cursor = std::sync::atomic::AtomicUsize::new(0);
    inference_tensor::utils::barrier_pool().execute_chunked(DRAINERS, |_| {
        loop {
            let start = cursor.fetch_add(GRAB_ITEMS, std::sync::atomic::Ordering::Relaxed);
            if start >= n_items {
                break;
            }
            (start..n_items.min(start + GRAB_ITEMS)).for_each(&f);
        }
    });
}

/// A shared output each parallel item writes its own disjoint elements of.
pub(super) struct Disjoint<T>(pub(super) *mut T);

// SAFETY: every writer stores to indices no other item touches, and the buffer outlives the parallel call
unsafe impl<T> Sync for Disjoint<T> {}

impl<T> Disjoint<T> {
    // SAFETY: `i` is in bounds and written by this item alone
    pub(super) unsafe fn set(&self, i: usize, value: T) {
        unsafe { *self.0.add(i) = value };
    }

    // SAFETY: `start..start + len` is in bounds and touched by this item alone
    #[allow(clippy::mut_from_ref)]
    unsafe fn slice(&self, start: usize, len: usize) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(start), len) }
    }
}

/// A worker's decoded weights and the two projections' results of its current item.
#[derive(Default)]
struct Tile {
    w: Vec<i16>,
    d: Vec<f32>,
    out: [Vec<f32>; 2],
}

impl Tile {
    // rows `row0..row0 + rows_per_item(p.rows, p.cols)` of `expert` against `tokens`, into `self.out[slot]` as `[row][token]`
    fn project(
        &mut self,
        slot: usize,
        p: &CpuExpertProjection,
        expert: usize,
        row0: usize,
        tokens: &[TileRow],
    ) {
        let row_bytes = p.row_bytes();
        let rows = rows_per_item(p.rows, p.cols);
        self.w.resize(rows * p.cols, 0);
        self.d.resize(rows * p.cols / QK_K, 0.0);
        self.out[slot].resize(rows * tokens.len(), 0.0);
        let bytes = &p.bytes[(expert * p.rows + row0) * row_bytes..][..rows * row_bytes];
        cpu_dot::decode_tile(p.ty, bytes, p.cols, &mut self.w, &mut self.d);
        cpu_dot::tile_dot(&self.w, &self.d, tokens, &mut self.out[slot]);
    }
}

thread_local! {
    static TILE: std::cell::RefCell<Tile> = std::cell::RefCell::default();
    // the gated and routed rows, reused so a prompt's tens of MB are not faulted in again for every layer
    static SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<f32>)> = std::cell::RefCell::default();
}

// each tiled group's activation rows, in the group's route order
fn tile_rows<'a>(
    groups: &[&[usize]],
    tiled: bool,
    row: impl Fn(usize) -> TileRow<'a>,
) -> Vec<Option<Vec<TileRow<'a>>>> {
    groups
        .iter()
        .map(|g| (tiled && g.len() >= TILE_MIN_TOKENS).then(|| g.iter().map(|&r| row(r)).collect()))
        .collect()
}

// a group's route quads, then its last partial quad padded with its final route: (routes, how many are real)
fn padded_quads<'a>(
    quads: &'a [[usize; DOT_TOKENS]],
    rest: &'a [usize],
) -> impl Iterator<Item = ([usize; DOT_TOKENS], usize)> + 'a {
    let tail = rest.last().map(|&last| {
        (
            std::array::from_fn(|i| rest.get(i).copied().unwrap_or(last)),
            rest.len(),
        )
    });
    quads.iter().map(|q| (*q, DOT_TOKENS)).chain(tail)
}

// the rows one item of a projection with `cols` columns covers: a power of two dividing `rows`, so the items cover
// every row of a small expert too
fn rows_per_item(rows: usize, cols: usize) -> usize {
    (1 << (TILE_ELEMS / cols).clamp(TILE_ROWS, QK_K).ilog2()).min(1 << rows.trailing_zeros())
}

impl CpuExperts<'_> {
    /// Adds each route's weighted expert output into `out` (`tokens x hidden`, as `xs`).
    pub fn forward(&self, xs: &[f32], routes: &[CpuExpertRoute], out: &mut [f32]) -> Result<()> {
        self.forward_inner(xs, routes, out, None)
    }

    /// [`Self::forward`], also copying each route's hidden row (the down projection's input, `routes x inter`) into
    /// `hidden_rows`, as calibration records it.
    pub fn forward_recording(
        &self,
        xs: &[f32],
        routes: &[CpuExpertRoute],
        out: &mut [f32],
        hidden_rows: &mut Vec<f32>,
    ) -> Result<()> {
        self.forward_inner(xs, routes, out, Some(hidden_rows))
    }

    fn glu(&self) -> Option<&CpuExpertProjection<'_>> {
        match &self.gate {
            CpuExpertGate::Glu { gate, .. } => Some(gate),
            CpuExpertGate::SquaredRelu { .. } => None,
        }
    }

    fn forward_inner(
        &self,
        xs: &[f32],
        routes: &[CpuExpertRoute],
        out: &mut [f32],
        hidden_rows: Option<&mut Vec<f32>>,
    ) -> Result<()> {
        if let Some(gate) = self.glu() {
            gate.check("gate")?;
            if (gate.rows, gate.cols) != (self.up.rows, self.up.cols) {
                bail!("CPU experts: gate and up shapes disagree");
            }
        }
        self.up.check("up")?;
        self.down.check("down")?;
        let (hidden, inter) = (self.up.cols, self.up.rows);
        if self.down.cols != inter
            || self.down.rows != hidden
            || !xs.len().is_multiple_of(hidden)
            || out.len() != xs.len()
        {
            bail!("CPU experts: projection or activation shapes disagree");
        }
        if routes.is_empty() {
            return Ok(());
        }
        let blocks = hidden / QK_K;
        // routes grouped by expert, so each weight row is read once for every token sent to it
        let mut order = (0..routes.len()).collect::<Vec<_>>();
        order.sort_by_key(|&r| routes[r].expert);
        // and a busy expert's routes split into even spans, so no one work item dwarfs the rest
        let groups = order
            .chunk_by(|&a, &b| routes[a].expert == routes[b].expert)
            .flat_map(|g| g.chunks(g.len().div_ceil(g.len().div_ceil(SPAN_TOKENS))))
            .collect::<Vec<_>>();
        let tiled = |p: &CpuExpertProjection| {
            cpu_dot::tile_supports(p.ty) && groups.iter().any(|g| g.len() >= TILE_MIN_TOKENS)
        };
        let tiled_gate_up = self.glu().is_none_or(tiled) && tiled(&self.up);
        let tiled_down = tiled(&self.down);

        let gate_32 = self.glu().is_none_or(CpuExpertProjection::is_32);
        let gate_up_32 = self.glu().is_some_and(CpuExpertProjection::is_32) || self.up.is_32();
        let (q8, q16) = if gate_32 && self.up.is_32() {
            (Vec::new(), Vec::new())
        } else {
            quantize_rows(xs, tiled_gate_up)
        };
        let q32 = if gate_up_32 {
            quantize_rows_32(xs)
        } else {
            Vec::new()
        };
        let hidden_32 = hidden / QK32;
        let gate_up_rows = tile_rows(&groups, tiled_gate_up, |r| TileRow {
            qs: &q16[routes[r].token * hidden..][..hidden],
            blocks: &q8[routes[r].token * blocks..][..blocks],
        });
        // every element of both is written before it is read
        let (mut gated_rows, mut routed) = SCRATCH.take();
        gated_rows.resize(routes.len() * inter, 0.0);
        let gated_out = Disjoint(gated_rows.as_mut_ptr());
        let item_rows = rows_per_item(inter, hidden);
        let chunks = inter / item_rows;
        for_each_parallel(groups.len() * chunks, |item| {
            let (g, row0) = (item / chunks, item % chunks * item_rows);
            let group = groups[g];
            let expert = routes[group[0]].expert;
            let gate_scale = |row| self.glu().map_or(1.0, |gate| gate.scale(expert, row));
            let store = |r: usize, row: usize, gate: f32, up: f32| {
                let (gate, up) = (gate * gate_scale(row), up * self.up.scale(expert, row));
                let value = match self.gate {
                    CpuExpertGate::Glu { act, .. } => act.apply_cpu(gate, up),
                    CpuExpertGate::SquaredRelu { cap } => capped_relu_sqr(up, cap),
                };
                // SAFETY: route r's row `row` belongs to this item alone
                unsafe { gated_out.set(r * inter + row, value) };
            };
            if let Some(tokens) = &gate_up_rows[g] {
                TILE.with_borrow_mut(|tile| {
                    let n = tokens.len();
                    if let Some(gate) = self.glu() {
                        tile.project(0, gate, expert, row0, tokens);
                    }
                    tile.project(1, &self.up, expert, row0, tokens);
                    let gated = self.glu().is_some();
                    for k in 0..item_rows {
                        for (t, &r) in group.iter().enumerate() {
                            let gate = if gated { tile.out[0][k * n + t] } else { 0.0 };
                            store(r, row0 + k, gate, tile.out[1][k * n + t]);
                        }
                    }
                });
                return;
            }
            let x = |r: usize| &q8[routes[r].token * blocks..][..blocks];
            if gate_up_32 {
                let x32 = |r: usize| &q32[routes[r].token * hidden_32..][..hidden_32];
                let dot = |p: &CpuExpertProjection, w: &[u8], r: usize| {
                    if p.is_32() {
                        cpu_dot::vec_dot_32(p.ty, w, x32(r))
                    } else {
                        cpu_dot::vec_dot(p.ty, w, x(r))
                    }
                };
                // four routes per pass decode each weight block once for all four
                let dot4 = |p: &CpuExpertProjection, w: &[u8], quad: &[usize; DOT_TOKENS]| {
                    if p.is_32() {
                        cpu_dot::vec_dot_32_x4(p.ty, w, quad.map(x32))
                    } else {
                        cpu_dot::vec_dot_x4(p.ty, w, quad.map(x))
                    }
                };
                // eight rows by four routes per pass, `[route][row]`: each block decoded once per route quad, each
                // route's activations loaded once per eight rows
                let tile = |p: &CpuExpertProjection,
                            row: usize,
                            quad: &[usize; DOT_TOKENS],
                            len: usize| {
                    let rows: [&[u8]; TILE_ROWS] = std::array::from_fn(|i| p.row(expert, row + i));
                    if p.is_32() && len == 1 {
                        // a lone route (a decode step's) reads a row at a time: the eight rows' interleaved streams
                        // cost a fifth of DRAM bandwidth, which the quads' shared decoding makes back and one route does not
                        let mut out = [[0f32; TILE_ROWS]; DOT_TOKENS];
                        out[0] = rows.map(|w| cpu_dot::vec_dot_32(p.ty, w, x32(quad[0])));
                        out
                    } else if p.is_32() {
                        cpu_dot::vec_dot_32_8x4(p.ty, rows, quad.map(x32))
                    } else {
                        let by_row = rows.map(|w| cpu_dot::vec_dot_x4(p.ty, w, quad.map(x)));
                        std::array::from_fn(|k| by_row.map(|row| row[k]))
                    }
                };
                let (quads, rest) = group.as_chunks::<DOT_TOKENS>();
                if item_rows.is_multiple_of(TILE_ROWS) {
                    for row in (row0..row0 + item_rows).step_by(TILE_ROWS) {
                        for (quad, len) in padded_quads(quads, rest) {
                            let up = tile(&self.up, row, &quad, len);
                            let gate = self.glu().map(|gate| tile(gate, row, &quad, len));
                            for (k, &r) in quad[..len].iter().enumerate() {
                                for i in 0..TILE_ROWS {
                                    store(r, row + i, gate.map_or(0.0, |g| g[k][i]), up[k][i]);
                                }
                            }
                        }
                    }
                    return;
                } else {
                    for row in row0..row0 + item_rows {
                        let up_row = self.up.row(expert, row);
                        let gate_row = self.glu().map(|gate| (gate, gate.row(expert, row)));
                        for quad in quads {
                            let gate =
                                gate_row.map_or([0.0; DOT_TOKENS], |(gate, w)| dot4(gate, w, quad));
                            let up = dot4(&self.up, up_row, quad);
                            for (k, &r) in quad.iter().enumerate() {
                                store(r, row, gate[k], up[k]);
                            }
                        }
                    }
                }
                for row in row0..row0 + item_rows {
                    let up_row = self.up.row(expert, row);
                    let gate_row = self.glu().map(|gate| (gate, gate.row(expert, row)));
                    for &r in rest {
                        let gate = gate_row.map_or(0.0, |(gate, w)| dot(gate, w, r));
                        store(r, row, gate, dot(&self.up, up_row, r));
                    }
                }
                return;
            }
            for row in row0..row0 + item_rows {
                let up_row = self.up.row(expert, row);
                let gate_row = self.glu().map(|gate| (gate.ty, gate.row(expert, row)));
                let (quads, rest) = group.as_chunks::<DOT_TOKENS>();
                for quad in quads {
                    let xs = quad.map(x);
                    let gate = gate_row
                        .map_or([0.0; DOT_TOKENS], |(ty, w)| cpu_dot::vec_dot_x4(ty, w, xs));
                    let up = cpu_dot::vec_dot_x4(self.up.ty, up_row, xs);
                    for (k, &r) in quad.iter().enumerate() {
                        store(r, row, gate[k], up[k]);
                    }
                }
                for &r in rest {
                    let gate = gate_row.map_or(0.0, |(ty, w)| cpu_dot::vec_dot(ty, w, x(r)));
                    store(r, row, gate, cpu_dot::vec_dot(self.up.ty, up_row, x(r)));
                }
            }
        });

        if let Some(hidden_rows) = hidden_rows {
            hidden_rows.clear();
            hidden_rows.extend_from_slice(&gated_rows);
        }
        if let Some(rotation) = self.down_rotation {
            for_each_parallel(routes.len(), |r| {
                // SAFETY: each item's row belongs to it alone
                rotation.rotate_row(unsafe { gated_out.slice(r * inter, inter) });
            });
        }
        let (gated, gated16) = if self.down.is_32() {
            (Vec::new(), Vec::new())
        } else {
            quantize_rows(&gated_rows, tiled_down)
        };
        let gated32 = if self.down.is_32() {
            quantize_rows_32(&gated_rows)
        } else {
            Vec::new()
        };
        let (inter_blocks, inter_32) = (inter / QK_K, inter / QK32);
        let down_rows = tile_rows(&groups, tiled_down, |r| TileRow {
            qs: &gated16[r * inter..][..inter],
            blocks: &gated[r * inter_blocks..][..inter_blocks],
        });
        routed.resize(routes.len() * hidden, 0.0);
        let routed_out = Disjoint(routed.as_mut_ptr());
        let item_rows = rows_per_item(hidden, inter);
        let chunks = hidden / item_rows;
        for_each_parallel(groups.len() * chunks, |item| {
            let (g, row0) = (item / chunks, item % chunks * item_rows);
            let group = groups[g];
            let expert = routes[group[0]].expert;
            // SAFETY: as above, for the down projection's rows
            let store = |r: usize, row: usize, value: f32| unsafe {
                routed_out.set(r * hidden + row, value * self.down.scale(expert, row))
            };
            if let Some(tokens) = &down_rows[g] {
                TILE.with_borrow_mut(|tile| {
                    let n = tokens.len();
                    tile.project(0, &self.down, expert, row0, tokens);
                    for k in 0..item_rows {
                        for (t, &r) in group.iter().enumerate() {
                            store(r, row0 + k, tile.out[0][k * n + t]);
                        }
                    }
                });
                return;
            }
            if self.down.is_32() {
                let h = |r: usize| &gated32[r * inter_32..][..inter_32];
                let (quads, rest) = group.as_chunks::<DOT_TOKENS>();
                if item_rows.is_multiple_of(TILE_ROWS) {
                    for row in (row0..row0 + item_rows).step_by(TILE_ROWS) {
                        let rows: [&[u8]; TILE_ROWS] =
                            std::array::from_fn(|i| self.down.row(expert, row + i));
                        for (quad, len) in padded_quads(quads, rest) {
                            let ys = if len == 1 {
                                let mut out = [[0f32; TILE_ROWS]; DOT_TOKENS];
                                out[0] =
                                    rows.map(|w| cpu_dot::vec_dot_32(self.down.ty, w, h(quad[0])));
                                out
                            } else {
                                cpu_dot::vec_dot_32_8x4(self.down.ty, rows, quad.map(h))
                            };
                            for (ys, &r) in ys.iter().zip(&quad[..len]) {
                                for (i, &y) in ys.iter().enumerate() {
                                    store(r, row + i, y);
                                }
                            }
                        }
                    }
                    return;
                } else {
                    for row in row0..row0 + item_rows {
                        let down_row = self.down.row(expert, row);
                        for quad in quads {
                            let ys = cpu_dot::vec_dot_32_x4(self.down.ty, down_row, quad.map(h));
                            for (k, &r) in quad.iter().enumerate() {
                                store(r, row, ys[k]);
                            }
                        }
                    }
                }
                for row in row0..row0 + item_rows {
                    let down_row = self.down.row(expert, row);
                    for &r in rest {
                        store(r, row, cpu_dot::vec_dot_32(self.down.ty, down_row, h(r)));
                    }
                }
                return;
            }
            let h = |r: usize| &gated[r * inter_blocks..][..inter_blocks];
            for row in row0..row0 + item_rows {
                let down_row = self.down.row(expert, row);
                let (quads, rest) = group.as_chunks::<DOT_TOKENS>();
                for quad in quads {
                    let ys = cpu_dot::vec_dot_x4(self.down.ty, down_row, quad.map(h));
                    for (k, &r) in quad.iter().enumerate() {
                        store(r, row, ys[k]);
                    }
                }
                for &r in rest {
                    store(r, row, cpu_dot::vec_dot(self.down.ty, down_row, h(r)));
                }
            }
        });

        // each token's routes, so the weighted sum splits over tokens
        let tokens = xs.len() / hidden;
        let mut starts = vec![0usize; tokens + 1];
        for route in routes {
            starts[route.token + 1] += 1;
        }
        for t in 0..tokens {
            starts[t + 1] += starts[t];
        }
        let mut by_token = vec![0usize; routes.len()];
        let mut next = starts.clone();
        for (r, route) in routes.iter().enumerate() {
            by_token[next[route.token]] = r;
            next[route.token] += 1;
        }
        let sum_out = Disjoint(out.as_mut_ptr());
        for_each_parallel(tokens.div_ceil(SUM_ITEM_TOKENS), |item| {
            for t in item * SUM_ITEM_TOKENS..tokens.min((item + 1) * SUM_ITEM_TOKENS) {
                // SAFETY: token t's output row belongs to this item alone
                let out = unsafe { sum_out.slice(t * hidden, hidden) };
                for &r in &by_token[starts[t]..starts[t + 1]] {
                    for (o, v) in out.iter_mut().zip(&routed[r * hidden..][..hidden]) {
                        *o += routes[r].weight * v;
                    }
                }
            }
        });
        SCRATCH.set((gated_rows, routed));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GluActivationType;

    const EXPERTS: usize = 4;
    const HIDDEN: usize = 512;
    const INTER: usize = 256;
    const BENCH_EXPERTS: usize = 256;
    const PICKS: usize = 8;
    // a UE4M3 byte of exponent 1, mantissa 0
    const NVFP4_TEST_SCALE: u8 = 0x08;
    const MXFP4_TEST_SCALE: u8 = 120;

    fn random_bytes(len: usize, seed: u32) -> Vec<u8> {
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(7);
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u8
            })
            .collect()
    }

    // random blocks whose leading f16 scale (and min, for the types with one), or the row's f32 scale, is small and
    // finite
    fn projection_bytes(ty: GgufType, rows: usize, cols: usize, seed: u32) -> Vec<u8> {
        let size = ty.type_size();
        let meta = ty.row_scale_bytes();
        let row_bytes = meta + cols / ty.block_size() * size;
        let mut bytes = random_bytes(EXPERTS * rows * row_bytes, seed);
        for (r, row) in bytes.chunks_exact_mut(row_bytes).enumerate() {
            let d = 0.002 + 0.0001 * (r % 7) as f32;
            if meta > 0 {
                row[..meta].copy_from_slice(&(d / 64.0).to_le_bytes());
                continue;
            }
            for block in row.chunks_exact_mut(size) {
                if ty == GgufType::Nvfp4 {
                    // UE4M3 bytes of exponent 1: 0.008 to 0.013 against the doubled E2M1 values
                    block[..4].fill(NVFP4_TEST_SCALE + (r % 7) as u8);
                    continue;
                }
                if ty == GgufType::Mxfp4 {
                    // E8M0 bytes: 2^-7 and 2^-6
                    block[0] = MXFP4_TEST_SCALE + (r % 2) as u8;
                    continue;
                }
                // the ternary types' scale ends the block
                let at = if ty.scale_ends_block() { size - 2 } else { 0 };
                block[at..at + 2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
                if matches!(ty, GgufType::Q4_1 | GgufType::Q5_1) {
                    block[2..4].copy_from_slice(&half::f16::from_f32(-8.0 * d).to_le_bytes());
                }
            }
        }
        bytes
    }

    fn dense(projection: &CpuExpertProjection, expert: usize) -> Vec<f32> {
        let expert_bytes = projection.rows * projection.row_bytes();
        let bytes = &projection.bytes[expert * expert_bytes..][..expert_bytes];
        if let Some(dtype) = projection.ty.candle() {
            // Candle holds these, so the raw dequantizer does not
            return inference_tensor::quantized::ggml_file::qtensor_from_ggml(
                dtype,
                bytes,
                vec![projection.rows, projection.cols],
                &inference_tensor::Device::Cpu,
            )
            .and_then(|q| q.dequantize(&inference_tensor::Device::Cpu))
            .and_then(|t| t.flatten_all()?.to_vec1::<f32>())
            .unwrap();
        }
        super::super::raw::dequantize_rows(projection.ty, projection.cols, bytes).unwrap()
    }

    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    fn matvec(w: &[f32], x: &[f32]) -> Vec<f32> {
        w.chunks_exact(x.len())
            .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    }

    // a down projection's width that fills no Q8_K super-block, as Qwen3.8-Flash-Next's 640
    const INTER_32: usize = 640;

    // the expert types each test runs, with the experts' width: Unsloth's 35B-A3B mix, IQ4_KSS and IQ4_KS throughout
    // (their rows carry a scale), and Unsloth's Flash-Next mixes (IQ4_NL or Q8_0 down over 640)
    const TYPE_SETS: [([GgufType; 2], usize); 13] = [
        ([GgufType::Iq3S, GgufType::Iq4Xs], INTER),
        ([GgufType::Iq4Kss, GgufType::Iq4Kss], INTER),
        ([GgufType::Iq4Ks, GgufType::Iq4Ks], INTER),
        ([GgufType::Iq3S, GgufType::Iq4Nl], INTER_32),
        ([GgufType::Iq4Xs, GgufType::Q8_0], INTER_32),
        // Nemotron 3.5 Transcribe's: 32-value blocks on both sides
        ([GgufType::Iq4Nl, GgufType::Q5_0], INTER_32),
        // the 32-value types with a min
        ([GgufType::Q4_1, GgufType::Q5_1], INTER_32),
        // ik types dotted through their dequantized rows
        ([GgufType::Iq5Ks, GgufType::Iq6K], INTER),
        // ModelOpt NVFP4 checkpoints' experts, as llama.cpp's blocks
        ([GgufType::Nvfp4, GgufType::Nvfp4], INTER_32),
        ([GgufType::Mxfp4, GgufType::Mxfp4], INTER_32),
        // the symmetric 1- and 2-bit types
        ([GgufType::Q1_0, GgufType::Q2_0], INTER_32),
        ([GgufType::Tq1_0, GgufType::Tq2_0], INTER),
        ([GgufType::Ptq1_0, GgufType::Ptq1_0], INTER_32),
    ];

    fn check_against_dense(tokens: usize, routes: &[CpuExpertRoute]) -> Result<()> {
        for (types, inter) in TYPE_SETS {
            for act in ACTS {
                check_types_against_dense_dims(types, HIDDEN, inter, tokens, routes, act)?;
            }
        }
        Ok(())
    }

    // SiLU-gated experts, or ungated ones under a squared ReLU
    #[derive(Clone, Copy)]
    enum Act {
        Silu,
        SquaredRelu { cap: Option<f32> },
    }

    // the cap is within the test's hidden values, so it bends them
    const ACTS: [Act; 3] = [
        Act::Silu,
        Act::SquaredRelu { cap: None },
        Act::SquaredRelu { cap: Some(4.0) },
    ];

    fn check_types_against_dense_dims(
        types: [GgufType; 2],
        hidden: usize,
        inter: usize,
        tokens: usize,
        routes: &[CpuExpertRoute],
        act: Act,
    ) -> Result<()> {
        check_scaled_against_dense(types, [hidden, inter], tokens, routes, act, [None; 3])
    }

    // as above, the gate's, up's and down's outputs under scales
    fn check_scaled_against_dense(
        [gate_up_ty, down_ty]: [GgufType; 2],
        [hidden, inter]: [usize; 2],
        tokens: usize,
        routes: &[CpuExpertRoute],
        act: Act,
        [gate_scales, up_scales, down_scales]: [Option<&[f32]>; 3],
    ) -> Result<()> {
        let gate = projection_bytes(gate_up_ty, inter, hidden, 1);
        let up = projection_bytes(gate_up_ty, inter, hidden, 2);
        let down = projection_bytes(down_ty, hidden, inter, 3);
        let gate_proj = CpuExpertProjection {
            ty: gate_up_ty,
            bytes: &gate,
            rows: inter,
            cols: hidden,
            scales: gate_scales,
        };
        let experts = CpuExperts {
            gate: match act {
                Act::Silu => CpuExpertGate::Glu {
                    gate: gate_proj,
                    act: MoeGlu::Act(GluActivationType::Silu),
                },
                Act::SquaredRelu { cap } => CpuExpertGate::SquaredRelu { cap },
            },
            up: CpuExpertProjection {
                ty: gate_up_ty,
                bytes: &up,
                rows: inter,
                cols: hidden,
                scales: up_scales,
            },
            down: CpuExpertProjection {
                ty: down_ty,
                bytes: &down,
                rows: hidden,
                cols: inter,
                scales: down_scales,
            },
            down_rotation: None,
        };
        let xs = (0..tokens * hidden)
            .map(|i| ((i * 29 % 97) as f32 - 48.0) / 24.0)
            .collect::<Vec<_>>();
        let mut out = vec![0f32; xs.len()];
        let mut hidden_rows = Vec::new();
        experts.forward_inner(&xs, routes, &mut out, Some(&mut hidden_rows))?;
        let project = |p: &CpuExpertProjection, expert: usize, x: &[f32]| {
            let rows = matvec(&dense(p, expert), x);
            let scale = |row: usize| match p.scales {
                None => 1.0,
                Some(scales) if scales.len() == EXPERTS => scales[expert],
                Some(scales) => scales[expert * p.rows + row],
            };
            rows.iter()
                .enumerate()
                .map(|(row, y)| y * scale(row))
                .collect::<Vec<_>>()
        };

        let mut expected = vec![0f32; xs.len()];
        for (r, route) in routes.iter().enumerate() {
            let x = &xs[route.token * hidden..][..hidden];
            let u = project(&experts.up, route.expert, x);
            let h = match act {
                Act::Silu => project(&gate_proj, route.expert, x)
                    .iter()
                    .zip(&u)
                    .map(|(g, u)| silu(*g) * u)
                    .collect::<Vec<_>>(),
                Act::SquaredRelu { cap: None } => u.iter().map(|u| u.max(0.0).powi(2)).collect(),
                Act::SquaredRelu { cap: Some(cap) } => u
                    .iter()
                    .map(|u| (cap * (u / cap).tanh()).max(0.0).powi(2))
                    .collect(),
            };
            let recorded = &hidden_rows[r * inter..][..inter];
            let norm = h.iter().map(|v| v * v).sum::<f32>().sqrt();
            let err = recorded
                .iter()
                .zip(&h)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                .sqrt();
            assert!(
                err < 0.02 * norm.max(f32::MIN_POSITIVE),
                "route {r}: hidden row error {}",
                err / norm
            );
            let y = project(&experts.down, route.expert, &h);
            for (e, v) in expected[route.token * hidden..][..hidden].iter_mut().zip(y) {
                *e += route.weight * v;
            }
        }
        for (t, (out, expected)) in out
            .chunks_exact(hidden)
            .zip(expected.chunks_exact(hidden))
            .enumerate()
        {
            let norm = expected.iter().map(|v| v * v).sum::<f32>().sqrt();
            let err = out
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                .sqrt();
            // both activations are quantized to Q8_K on this path; squaring `up` doubles its share of that error
            // the untiled path (without AVX2) reaches ~0.022 on IQ4_KS's random scale codes
            let tolerance = match act {
                Act::Silu => 0.025,
                Act::SquaredRelu { .. } => 0.03,
            };
            assert!(
                err < tolerance * norm,
                "{gate_up_ty:?} / {down_ty:?} token {t}: relative error {}",
                err / norm
            );
        }
        Ok(())
    }

    // NVFP4 experts' second-level scales: one an expert, as checkpoints have them, and one a row
    #[test]
    fn scaled_forward_matches_dense_experts() -> Result<()> {
        let route = |token, expert, weight| CpuExpertRoute {
            token,
            expert,
            weight,
        };
        let routes = [route(0, 3, 0.7), route(0, 1, 0.3), route(1, 2, 1.0)];
        let gate = [0.5, 1.5, 3.0, 0.25];
        let up = [2.0, 0.75, 1.25, 4.0];
        let down = [0.2, 4.0, 1.0, 0.6];
        let rows = |rows: usize, step: usize| {
            (0..EXPERTS * rows)
                .map(|i| 0.25 + 0.125 * (i * step % 13) as f32)
                .collect::<Vec<_>>()
        };
        let by_row = [rows(INTER_32, 3), rows(INTER_32, 5), rows(HIDDEN, 7)];
        for scales in [
            [&gate[..], &up, &down].map(Some),
            by_row.each_ref().map(|scales| Some(&scales[..])),
        ] {
            check_scaled_against_dense(
                [GgufType::Nvfp4, GgufType::Nvfp4],
                [HIDDEN, INTER_32],
                2,
                &routes,
                Act::Silu,
                scales,
            )?;
        }
        Ok(())
    }

    #[test]
    fn routed_forward_matches_dense_experts() -> Result<()> {
        let route = |token, expert, weight| CpuExpertRoute {
            token,
            expert,
            weight,
        };
        check_against_dense(2, &[route(0, 3, 0.7), route(0, 1, 0.3), route(1, 3, 1.0)])
    }

    // experts smaller than one work item's rows (a tiny test model's), and a row count no larger power of two divides
    #[test]
    fn small_experts_match_dense_experts() -> Result<()> {
        let route = |token, expert, weight| CpuExpertRoute {
            token,
            expert,
            weight,
        };
        let routes = [route(0, 3, 0.7), route(0, 1, 0.3), route(1, 3, 1.0)];
        for types in [
            [GgufType::Q8_0, GgufType::Q8_0],
            [GgufType::Iq4Nl, GgufType::Iq4Nl],
            [GgufType::Iq4Nl, GgufType::Q5_0],
            [GgufType::Q4_0, GgufType::Q5_0],
        ] {
            for (hidden, inter) in [(64, 32), (64, 64), (96, 64), (32 * 7, 32 * 3)] {
                for act in ACTS {
                    check_types_against_dense_dims(types, hidden, inter, 2, &routes, act)?;
                }
            }
        }
        Ok(())
    }

    // expert 2 gets enough tokens to run from a decoded tile, with an odd count so the last quad is short
    #[test]
    fn tiled_forward_matches_dense_experts() -> Result<()> {
        const TOKENS: usize = 2 * TILE_MIN_TOKENS + 1;
        let mut routes = (0..TOKENS)
            .map(|token| CpuExpertRoute {
                token,
                expert: 2,
                weight: 0.6,
            })
            .collect::<Vec<_>>();
        routes.extend((0..3).map(|token| CpuExpertRoute {
            token: 2 * token,
            expert: 0,
            weight: 0.4,
        }));
        check_against_dense(TOKENS, &routes)
    }

    // a 35B-A3B layer's experts (2048 x 512, IQ3_S gate/up, IQ4_XS down), all 256 of them so the weights come from RAM
    fn bench_layer(run: impl Fn(&CpuExperts, usize) -> (usize, usize)) -> Result<()> {
        let (hidden, inter) = (2048, 512);
        let bytes = |ty: GgufType, rows: usize, cols: usize, seed| {
            random_bytes(BENCH_EXPERTS * rows * cols / QK_K * ty.type_size(), seed)
        };
        let (gate, up, down) = (
            bytes(GgufType::Iq3S, inter, hidden, 1),
            bytes(GgufType::Iq3S, inter, hidden, 2),
            bytes(GgufType::Iq4Xs, hidden, inter, 3),
        );
        let experts = CpuExperts {
            gate: CpuExpertGate::Glu {
                gate: CpuExpertProjection {
                    ty: GgufType::Iq3S,
                    bytes: &gate,
                    rows: inter,
                    cols: hidden,
                    scales: None,
                },
                act: MoeGlu::Act(GluActivationType::Silu),
            },
            up: CpuExpertProjection {
                ty: GgufType::Iq3S,
                bytes: &up,
                rows: inter,
                cols: hidden,
                scales: None,
            },
            down: CpuExpertProjection {
                ty: GgufType::Iq4Xs,
                bytes: &down,
                rows: hidden,
                cols: inter,
                scales: None,
            },
            down_rotation: None,
        };
        let start = std::time::Instant::now();
        let (iters, routes) = run(&experts, hidden);
        let secs = start.elapsed().as_secs_f64();
        let per_expert = (gate.len() + up.len() + down.len()) / BENCH_EXPERTS;
        println!(
            "{:.1} us a layer, {:.1} GB/s of expert rows, {:.0} GOPS",
            secs / iters as f64 * 1e6,
            (iters * routes * per_expert) as f64 / secs / 1e9,
            (iters * routes * 6 * hidden * inter) as f64 / secs / 1e9
        );
        Ok(())
    }

    #[test]
    #[ignore = "benchmark"]
    fn decode_layer_bandwidth() -> Result<()> {
        const ITERS: usize = 400;
        bench_layer(|experts, hidden| {
            let xs = vec![0.01f32; hidden];
            let mut out = vec![0f32; hidden];
            for iter in 0..ITERS {
                let routes = (0..PICKS)
                    .map(|k| CpuExpertRoute {
                        token: 0,
                        expert: (iter * 37 + k * 31) % BENCH_EXPERTS,
                        weight: 0.1,
                    })
                    .collect::<Vec<_>>();
                experts.forward(&xs, &routes, &mut out).unwrap();
            }
            (ITERS, PICKS)
        })
    }

    fn bench_prefill(expert: impl Fn(usize) -> usize) -> Result<()> {
        const ITERS: usize = 5;
        const TOKENS: usize = 512;
        bench_layer(|experts, hidden| {
            let xs = (0..TOKENS * hidden)
                .map(|i| ((i * 29 % 97) as f32 - 48.0) / 240.0)
                .collect::<Vec<_>>();
            let mut out = vec![0f32; xs.len()];
            let routes = (0..TOKENS * PICKS)
                .map(|i| CpuExpertRoute {
                    token: i / PICKS,
                    expert: expert(i),
                    weight: 0.1,
                })
                .collect::<Vec<_>>();
            for _ in 0..ITERS {
                experts.forward(&xs, &routes, &mut out).unwrap();
            }
            (ITERS, routes.len())
        })
    }

    // a 512-token prompt, 8 picks a token spread evenly over the experts
    #[test]
    #[ignore = "benchmark"]
    fn prefill_layer_rate() -> Result<()> {
        bench_prefill(|i| (i * 37 + i / PICKS * 11) % BENCH_EXPERTS)
    }

    // the same with the picks piled onto a few experts (one gets about 16% of them)
    #[test]
    #[ignore = "benchmark"]
    fn prefill_skewed_layer_rate() -> Result<()> {
        bench_prefill(|i| {
            let u = ((i * 2_654_435_761) % 65_536) as f64 / 65_536.0;
            (BENCH_EXPERTS as f64 * u * u * u) as usize
        })
    }

    // process CPU seconds, to tell how many threads a run kept busy
    fn cpu_seconds() -> f64 {
        let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
        let fields = stat
            .rsplit(')')
            .next()
            .unwrap_or("")
            .split_whitespace()
            .collect::<Vec<_>>();
        let ticks = |i: usize| {
            fields
                .get(i)
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(0.)
        };
        (ticks(11) + ticks(12)) / 100.
    }

    fn timed(label: &str, iters: usize, mut run: impl FnMut()) {
        let (wall, cpu) = (std::time::Instant::now(), cpu_seconds());
        for _ in 0..iters {
            run();
        }
        let secs = wall.elapsed().as_secs_f64();
        println!(
            "{label:<44} {:>10.2} ms   {:>5.1} cores",
            secs / iters as f64 * 1e3,
            (cpu_seconds() - cpu) / secs
        );
    }

    // one decode step's misses from `n_experts` experts of `gate_up` gate/up and `down` down rows: the time and
    // bandwidth per missed expert, by how many a layer misses
    fn bench_offload_misses(
        gate_up: GgufType,
        down: GgufType,
        hidden: usize,
        inter: usize,
        n_experts: usize,
    ) -> Result<()> {
        const ITERS: usize = 200;
        let bytes = |ty: GgufType, rows: usize, cols: usize, seed| {
            let mut b = random_bytes(
                n_experts * rows * cols / ty.block_size() * ty.type_size(),
                seed,
            );
            for block in b.chunks_exact_mut(ty.type_size()) {
                block[..2].copy_from_slice(&half::f16::from_f32(0.002).to_le_bytes());
            }
            b
        };
        let (gate, up, down_bytes) = (
            bytes(gate_up, inter, hidden, 1),
            bytes(gate_up, inter, hidden, 2),
            bytes(down, hidden, inter, 3),
        );
        let projection = |ty, bytes, rows, cols| CpuExpertProjection {
            ty,
            bytes,
            rows,
            cols,
            scales: None,
        };
        let experts = CpuExperts {
            gate: CpuExpertGate::Glu {
                gate: projection(gate_up, &gate, inter, hidden),
                act: MoeGlu::Act(GluActivationType::Silu),
            },
            up: projection(gate_up, &up, inter, hidden),
            down: projection(down, &down_bytes, hidden, inter),
            down_rotation: None,
        };
        let per_expert = (gate.len() + up.len() + down_bytes.len()) / n_experts;
        let xs = vec![0.01f32; hidden];
        let mut out = vec![0f32; hidden];
        for misses in [1, 3, 10] {
            let (wall, cpu) = (std::time::Instant::now(), cpu_seconds());
            for step in 0..ITERS {
                let routes = (0..misses)
                    .map(|k| CpuExpertRoute {
                        token: 0,
                        expert: (step * 37 + k * 131) % n_experts,
                        weight: 0.1,
                    })
                    .collect::<Vec<_>>();
                experts.forward(&xs, &routes, &mut out)?;
            }
            let secs = wall.elapsed().as_secs_f64();
            println!(
                "{misses:>2} misses: {:>7.1} us a step, {:>6.1} us an expert, {:>5.1} GB/s, {:>4.1} cores",
                secs / ITERS as f64 * 1e6,
                secs / (ITERS * misses) as f64 * 1e6,
                (ITERS * misses * per_expert) as f64 / secs / 1e9,
                (cpu_seconds() - cpu) / secs
            );
        }
        Ok(())
    }

    // Qwen3.8-Flash-Next as the UD-IQ4_XS GGUF stores it (IQ3_S gate/up, IQ4_NL down, 512 experts of 640 x 2560)
    #[test]
    #[ignore = "benchmark"]
    fn flash_next_offload_misses() -> Result<()> {
        bench_offload_misses(GgufType::Iq3S, GgufType::Iq4Nl, 2560, INTER_32, 512)
    }

    // Qwen3.6-35B-A3B as its UD-IQ4_XS GGUF stores most layers (IQ3_S gate/up, IQ4_XS down, 256 experts of 512 x 2048)
    #[test]
    #[ignore = "benchmark"]
    fn qwen36_offload_misses() -> Result<()> {
        bench_offload_misses(GgufType::Iq3S, GgufType::Iq4Xs, 2048, 512, 256)
    }

    // one Qwen3.8-Flash-Next layer whose down experts are Q8_0 (IQ3_S gate/up, 512 experts over 640 x 2560): the
    // block kernels against the gather fallback a resident CPU layer of these types takes
    #[test]
    #[ignore = "benchmark"]
    fn flash_next_q8_0_down_layer() -> Result<()> {
        use crate::QuantMethod;
        use inference_tensor::{DType, Device, Tensor};
        const N_EXPERTS: usize = 512;
        const TOP_K: usize = 10;
        let (hidden, inter) = (2560, INTER_32);
        let bytes = |ty: GgufType, rows: usize, cols: usize, seed| {
            let mut b = random_bytes(
                N_EXPERTS * rows * cols / ty.block_size() * ty.type_size(),
                seed,
            );
            for block in b.chunks_exact_mut(ty.type_size()) {
                block[..2].copy_from_slice(&half::f16::from_f32(0.002).to_le_bytes());
            }
            b
        };
        let (gate, up, down) = (
            bytes(GgufType::Iq3S, inter, hidden, 1),
            bytes(GgufType::Iq3S, inter, hidden, 2),
            bytes(GgufType::Q8_0, hidden, inter, 3),
        );
        fn projection(
            ty: GgufType,
            bytes: &[u8],
            rows: usize,
            cols: usize,
        ) -> CpuExpertProjection<'_> {
            CpuExpertProjection {
                ty,
                bytes,
                rows,
                cols,
                scales: None,
            }
        }
        let experts = CpuExperts {
            gate: CpuExpertGate::Glu {
                gate: projection(GgufType::Iq3S, &gate, inter, hidden),
                act: MoeGlu::Act(GluActivationType::Silu),
            },
            up: projection(GgufType::Iq3S, &up, inter, hidden),
            down: projection(GgufType::Q8_0, &down, hidden, inter),
            down_rotation: None,
        };
        let raw_gate = super::super::raw::GgufRawMatMul::new(
            super::super::raw::RawGgufTensor::new(
                GgufType::Iq3S,
                &[N_EXPERTS, inter, hidden],
                gate.clone(),
                &Device::Cpu,
            )?,
            None,
        );
        let q8_down = super::super::GgufMatMul::from_qtensor(
            super::super::archive::qtensor_from_gguf_data(
                inference_tensor::quantized::GgmlDType::Q8_0,
                &down,
                vec![N_EXPERTS, hidden, inter],
                &Device::Cpu,
            )?,
            None,
        )?;
        for tokens in [1, 32] {
            let routes = (0..tokens * TOP_K)
                .map(|i| CpuExpertRoute {
                    token: i / TOP_K,
                    expert: (i * 37 + i / TOP_K * 11) % N_EXPERTS,
                    weight: 0.1,
                })
                .collect::<Vec<_>>();
            let xs = vec![0.01f32; tokens * hidden];
            let mut out = vec![0f32; xs.len()];
            let iters = if tokens == 1 { 50 } else { 5 };
            timed(
                &format!("{tokens} tok: block kernels, whole layer"),
                iters,
                || {
                    experts.forward(&xs, &routes, &mut out).unwrap();
                },
            );
            let ids = Tensor::from_vec(
                routes.iter().map(|r| r.expert as u32).collect::<Vec<_>>(),
                (tokens, TOP_K),
                &Device::Cpu,
            )?;
            for dtype in [DType::BF16, DType::F32] {
                let x =
                    Tensor::full(0.01f32, (tokens, 1, hidden), &Device::Cpu)?.to_dtype(dtype)?;
                let h =
                    Tensor::full(0.01f32, (tokens, TOP_K, inter), &Device::Cpu)?.to_dtype(dtype)?;
                timed(
                    &format!("{tokens} tok: fallback IQ3_S gate gather, {dtype:?}"),
                    2,
                    || {
                        raw_gate.gather_forward(&x, &ids).unwrap();
                    },
                );
                timed(
                    &format!("{tokens} tok: fallback Q8_0 down gather, {dtype:?}"),
                    2,
                    || {
                        q8_down.gather_forward(&h, &ids).unwrap();
                    },
                );
            }
        }
        Ok(())
    }
}
