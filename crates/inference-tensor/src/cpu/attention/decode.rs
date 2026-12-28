//! A decode step's attention: one query a head over that head's cached rows, wherever a cache keeps them.

use std::ops::Range;

use half::{bf16, f16};

use super::{ElemOps, fast_exp, prefetch::prefetch, simd_max_f32, simd_softmax_row_f32};

// Aim for a couple of units per thread so no worker idles and the tail chunk stays short.
const UNITS_PER_THREAD: usize = 2;
// Below this many kv positions per unit the partial-merge overhead outweighs the balance win.
const MIN_KV_SPAN: usize = 256;
// The same where a unit takes several heads, each position being that much more work.
const MIN_ALL_HEADS_SPAN: usize = 128;
// Cap on q rows streamed per K/V pass; bounds the per-unit accumulator footprint.
const MAX_GQA_GROUP: usize = 8;
// positions scored per pass, so the softmax correction runs once a tile rather than once a position
const TILE: usize = super::KV_BLOCK;

/// Evenly spaced rows of one head: where the first one's key and value start, and how many positions follow on.
pub struct RowRun {
    pub k: usize,
    pub v: usize,
    pub len: usize,
}

/// What a layer adds to its scaled scores, per head: a tanh cap, an ALiBi slope, a sink's score.
#[derive(Clone, Copy, Default)]
pub struct ScoreTerms<'a> {
    pub softcap: Option<f32>,
    pub slopes: Option<&'a [f32]>,
    pub sinks: Option<&'a [f32]>,
}

/// The packed query rows and the K and V storage, all of one type.
pub enum Operands<'a> {
    F32([&'a [f32]; 3]),
    F16([&'a [f16]; 3]),
    BF16([&'a [bf16]; 3]),
}

pub struct DecodeAttention<'a> {
    /// Query heads, and how many consecutive ones share a K/V head.
    pub heads: usize,
    pub heads_per_kv: usize,
    pub d: usize,
    pub dv: usize,
    pub scale: f32,
    /// The positions each sequence attends to.
    pub lens: &'a [usize],
    /// Elements between two positions of a run.
    pub k_stride: usize,
    pub v_stride: usize,
    /// The run at a sequence's query head from a position on.
    pub run_at: &'a (dyn Fn(usize, usize, usize) -> RowRun + Sync),
    pub terms: ScoreTerms<'a>,
}

impl DecodeAttention<'_> {
    /// `[sequences, heads, dv]`, packed.
    pub fn attend(&self, operands: Operands<'_>) -> Vec<f32> {
        match operands {
            Operands::F32([q, k, v]) => self.run(q, k, v),
            Operands::F16([q, k, v]) => self.run(q, k, v),
            Operands::BF16([q, k, v]) => self.run(q, k, v),
        }
    }

    fn run<T: ElemOps + Send + Sync>(&self, q: &[T], k: &[T], v: &[T]) -> Vec<f32> {
        let dv = self.dv;
        let total_rows = self.lens.len() * self.heads;
        let pool = crate::utils::barrier_pool();

        // Rows sharing a kv head stream K/V together so the cache traffic is paid once per group;
        // group must divide heads_per_kv so a group never straddles kv heads.
        let group = (1..=self.heads_per_kv.min(MAX_GQA_GROUP))
            .rfind(|&g| self.heads_per_kv.is_multiple_of(g))
            .unwrap_or(1);
        let seqs = self.lens.len();
        let seq_groups = self.heads / group;
        let target_units = UNITS_PER_THREAD * (pool.n_workers() + 1);
        let longest = self.lens.iter().copied().max().unwrap_or(0);
        let max_chunks = |span: usize| longest.div_ceil(span).max(1);
        // Whole heads in one run stream best a head at a time. Shorter runs follow on from one head to the next, so
        // threads split the positions first and take each run's heads in order.
        let whole_heads = longest == 0 || (self.run_at)(0, 0, 0).len >= longest;
        let (band_groups, n_kv_chunks) = if whole_heads {
            let chunks = target_units.div_ceil(seqs.max(1) * seq_groups);
            (1, chunks.clamp(1, max_chunks(MIN_KV_SPAN)))
        } else {
            let seq_units = target_units.div_ceil(seqs);
            let chunks = seq_units.clamp(1, max_chunks(MIN_ALL_HEADS_SPAN));
            let bands = seq_units.div_ceil(chunks).min(seq_groups);
            (seq_groups / bands, chunks)
        };
        let n_bands = seq_groups.div_ceil(band_groups);

        // Online-softmax partial per (kv chunk, row): the value accumulator then running (max, sum).
        let stride = dv + 2;
        let mut partials = vec![0f32; total_rows * n_kv_chunks * stride];
        let p_ptr = partials.as_mut_ptr() as usize;
        pool.execute_chunked(seqs * n_bands * n_kv_chunks, |range| {
            let p_ptr = p_ptr as *mut f32;
            for unit in range {
                let (band, chunk) = (unit / n_kv_chunks, unit % n_kv_chunks);
                let (seq, band) = (band / n_bands, band % n_bands);
                let first = (band * band_groups).min(seq_groups) * group;
                let heads = first..((band + 1) * band_groups).min(seq_groups) * group;
                let len = self.lens[seq];
                let span = len.div_ceil(n_kv_chunks).max(1);
                let positions = (chunk * span).min(len)..((chunk + 1) * span).min(len);
                // SAFETY: each unit's rows of partials are its own
                let rows = unsafe {
                    let base = p_ptr.add((chunk * total_rows + seq * self.heads + first) * stride);
                    std::slice::from_raw_parts_mut(base, heads.len() * stride)
                };
                self.band_range([q, k, v], seq, heads, group, positions, rows);
            }
        });

        let mut out = vec![0f32; total_rows * dv];
        for (row, out) in out.chunks_exact_mut(dv).enumerate() {
            let partial = |c: usize| &partials[(c * total_rows + row) * stride..][..stride];
            let max = (0..n_kv_chunks)
                .map(|c| partial(c)[dv])
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f32;
            for c in 0..n_kv_chunks {
                let (acc, m, s) = (&partial(c)[..dv], partial(c)[dv], partial(c)[dv + 1]);
                if s == 0.0 || m == f32::NEG_INFINITY {
                    continue;
                }
                let w = (m - max).exp();
                sum += s * w;
                for (o, a) in out.iter_mut().zip(acc) {
                    *o += a * w;
                }
            }
            f32::scale_acc(out, 1.0 / sum);
        }
        out
    }

    // `rows` holds each head's value accumulator in [..dv], then its running max and sum.
    fn band_range<T: ElemOps>(
        &self,
        operands: [&[T]; 3],
        seq: usize,
        heads: Range<usize>,
        group: usize,
        positions: Range<usize>,
        rows: &mut [f32],
    ) {
        let stride = self.dv + 2;
        for (head, row) in heads.clone().zip(rows.chunks_exact_mut(stride)) {
            // the sink joins the first chunk's softmax, so the merge counts it once
            let sink = self.terms.sinks.filter(|_| positions.start == 0);
            row[self.dv] = sink.map_or(f32::NEG_INFINITY, |sinks| sinks[head]);
            row[self.dv + 1] = if sink.is_some() { 1.0 } else { 0.0 };
        }
        let mut start = positions.start;
        while start < positions.end {
            let mut end = positions.end;
            for (head0, rows) in
                (heads.clone().step_by(group)).zip(rows.chunks_exact_mut(group * stride))
            {
                let run = (self.run_at)(seq, head0, start);
                end = positions.end.min(start + run.len);
                self.group_run(operands, (seq, head0), group, &run, start..end, rows);
            }
            start = end;
        }
    }

    // One run of K/V for `group` consecutive q rows sharing the same kv head.
    fn group_run<T: ElemOps>(
        &self,
        [q, k, v]: [&[T]; 3],
        (seq, head0): (usize, usize),
        group: usize,
        run: &RowRun,
        positions: Range<usize>,
        rows: &mut [f32],
    ) {
        let (d, dv, stride) = (self.d, self.dv, self.dv + 2);
        let run_start = positions.start;
        let k_row = |pos: usize| &k[run.k + (pos - run_start) * self.k_stride..][..d];
        let v_row_of = |pos: usize| run.v + (pos - run_start) * self.v_stride;
        let mut s_tile = [0f32; MAX_GQA_GROUP * TILE];
        let mut bs = positions.start;
        while bs < positions.end {
            let be = positions.end.min(bs + TILE);
            for j in 0..group {
                let q_row = &q[(seq * self.heads + head0 + j) * d..][..d];
                let tile = &mut s_tile[j * TILE..][..be - bs];
                score_tile(q_row, &k_row, bs, self.scale, tile);
                self.add_terms(tile, head0 + j, bs, self.lens[seq]);

                let (vkq, state) = rows[j * stride..][..stride].split_at_mut(dv);
                let bmax = simd_max_f32(tile);
                if bmax > state[0] {
                    if state[0] != f32::NEG_INFINITY {
                        let corr = fast_exp(state[0] - bmax);
                        f32::scale_acc(vkq, corr);
                        state[1] *= corr;
                    }
                    state[0] = bmax;
                }
                state[1] += simd_softmax_row_f32(tile, state[0]);
            }

            let handled = T::pv_tile(rows, stride, group, dv, v, &v_row_of, bs, be, &s_tile, TILE);
            if !handled {
                for pos in bs..be {
                    if pos + 2 < be {
                        prefetch(v[v_row_of(pos + 2)..].as_ptr().cast());
                    }
                    let v_row = &v[v_row_of(pos)..][..dv];
                    for j in 0..group {
                        let p = s_tile[j * TILE + (pos - bs)];
                        T::mad(&mut rows[j * stride..][..dv], v_row, p);
                    }
                }
            }
            bs = be;
        }
    }

    fn add_terms(&self, tile: &mut [f32], head: usize, start: usize, len: usize) {
        if let Some(cap) = self.terms.softcap {
            for score in tile.iter_mut() {
                *score = (*score / cap).tanh() * cap;
            }
        }
        if let Some(slopes) = self.terms.slopes {
            for (i, score) in tile.iter_mut().enumerate() {
                *score += slopes[head] * ((start + i) as f32 - len as f32 + 1.0);
            }
        }
    }
}

#[inline(always)]
fn score_tile<'a, T: ElemOps + 'a>(
    q: &[T],
    k_row: &impl Fn(usize) -> &'a [T],
    start: usize,
    scale: f32,
    tile: &mut [f32],
) {
    let end = start + tile.len();
    let mut pos = start;
    while pos + 4 <= end {
        if pos + 8 <= end {
            prefetch(k_row(pos + 4).as_ptr().cast());
            prefetch(k_row(pos + 6).as_ptr().cast());
        }
        let [k0, k1, k2, k3] = [k_row(pos), k_row(pos + 1), k_row(pos + 2), k_row(pos + 3)];
        for (o, dot) in T::dot4(q, k0, k1, k2, k3).iter().enumerate() {
            tile[pos + o - start] = dot * scale;
        }
        pos += 4;
    }
    while pos < end {
        tile[pos - start] = T::dot(q, k_row(pos)) * scale;
        pos += 1;
    }
}
