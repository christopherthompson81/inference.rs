# fattn: verify rows against single-row decode (#1364)

A speculative verify block's rows should equal, bit for bit, each row decoded alone at short context: tiny drafter
tests compare drafted and plain greedy traces, and a near tie parts them otherwise (Run 22 of
`backend_coverage_sweep_investigation.md` found GQA 4 at head 64 off by ~1e-3).

## Run 1 - 2026-12-18 16:06

**Question:** which shapes differ, and why?

**Command:** new case `paged::verify_rows_match_their_decode_rows` (inference-fattn `paged::cuda_cases`): three sequences
(100, 333, 37 keys), block 32, 8 query heads over 1/2/4/8 kv heads, heads 64/128/256, BF16 and F16, implicit causal and
explicit mask. A 3-row causal block against each row run alone (lengths shortened to that row), compared bitwise.

**Raw finding:** GQA 1 and 2 bitwise everywhere. GQA 4 and 8: 66 of 72 (head, ratio, dtype, mask, row) cases differ,
BF16 up to 3.9e-3, F16 up to 4.9e-4, head 256 down to 6e-8.

Cause, from the tile choice (`fattn.cu` `switch_ncols1`) and the Ampere config table (`fattn-mma-f16.cuh`): one row at
GQA g runs the `8/g`-column Q tile (8 columns), 3 rows the `16/g` one once 3 > 8/g (GQA 4 and 8). The 8-column configs
read KV in batches twice the other widths' (`nbatch_fa` 128 vs 64 at heads 64-128, 64 vs 32 at 192/256), so the online
softmax rescales at other points past the smaller batch. At GQA 1 and 2, one and three rows share the 8-column tile.

**Baseline** (ncu `gpu__time_duration.sum`, base clocks, `bench::paged_vs_dense` paged half, BF16, attention + fixup
kernels, us per call; 8/2 heads d256 and 32/8 d128, both GQA 4, so the 8-column tile):

| shape | b1 kv128 | b1 2048 | b1 4096 | b1 16384 | b8 4096 | b8 16384 |
|---|---|---|---|---|---|---|
| 8/2 d256 | 24.53 | 27.99 | 36.63 | 74.28 | 114.67 | 383.10 |
| 32/8 d128 | 21.13 | 32.45 | 48.43 | 111.49 | 225.41 | 728.58 |

**Implies:** try the 8-column configs at the wider tiles' `nbatch_fa` and measure the decode cost.

## Run 2 - 2026-12-18 16:18

**Question:** with the 8-column tile at the wider tiles' KV batch, are verify rows bitwise, and what does decode pay?

**Change:** Ampere 8-column configs at `nbatch_fa` 64 (heads 64-128, was 128) and 32 (192 and 256, was 64). Head 256's
8-column tile ran 4 warps, and `np*16` keys a warp step need 64 or more (static assert "bad loop size", zero-sized
`KQ_C`), so that tile went to 64 threads at occupancy 4, as head 192's already was.

**Raw finding, bitwise case:** GQA 4 bitwise except F16 rows at head 64 (7.6e-6, row 1) and head 256 (1.5-3.1e-5, rows
1-2). GQA 8 still off at heads 64 and 128 (BF16 2-3.9e-3, F16 4.9e-4) and head 256 F16 row 2 (6.1e-5). At GQA 8 one row
is one 8-column Q tile but 3 rows take the 16-column tile as 2 Q tiles (`ncols1` 2), and stream-k splits the KV
range by the number of Q tiles: the KV batch alone cannot match them.

**Speed** (ncu, as Run 1, us per call; change in brackets):

| shape | b1 kv128 | b1 2048 | b1 4096 | b1 16384 | b8 4096 | b8 16384 |
|---|---|---|---|---|---|---|
| 8/2 d256 | 26.01 (+6%) | 33.77 (+21%) | 49.46 (+35%) | 80.49 (+8%) | 109.78 (-4%) | 356.10 (-7%) |
| 32/8 d128 | 20.55 (-3%) | 34.86 (+7%) | 46.79 (-3%) | 104.99 (-6%) | 188.55 (-16%) | 691.35 (-5%) |

**Implies:** head 256's 64-thread tile costs single-sequence decode too much. Head 128's smaller batch is about level for
one sequence and faster for eight. GQA 8 needs the Q tiling matched too (verify rows on 8-column tiles), not the batch.

## Run 3 - 2026-12-18 16:49

**Decision:** record, don't fix. The Ampere config table stays as it was; #1364 closes on this record.

**What stays:** `paged::verify_rows_match_their_decode_rows` pins today's behaviour: bitwise at GQA 1 and 2, within 8e-3
(BF16) / 1e-3 (F16) at GQA 4 and 8 (Run 1's largest differences, doubled). Passes on master's kernels; with the bitwise
limit raised to GQA 4 (break probe) it fails on 30 GQA-4 rows. Drafter tests that compare greedy traces bitwise need GQA
1 or 2 shapes on CUDA.

**Open unknowns**, for whoever reopens this:
- GQA 4 F16 rows at heads 64 (7.6e-6) and 256 (1.5-3.1e-5) still differed with the KV batches matched: something besides
  `nbatch_fa` orders those sums (not found).
- Run 2's speed changes at head 128 (8 sequences 5-16% faster, one sequence -6% to +7%) are single ncu passes; repeat
  them before taking the smaller 8-column batch for speed alone.
- GQA 8 needs the Q tiling matched (3 rows run as 2 Q tiles of the 16-column config, 1 row as one 8-column tile); stream-k
  splits the KV range by the number of Q tiles, so short verify blocks would have to run on 8-column tiles, and even
  then the split follows the batch's sequence count.
- Bitwise only holds for one batch shape in any case: a verify step and a decode step batch different sequences, and
  stream-k's partition follows the total Q tiles. Tests that compare across batch shapes can't count on it.
