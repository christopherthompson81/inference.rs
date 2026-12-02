# Qwen3.8 27B: decode throughput with several requests at once

Question: how does recipe A (IQ4_KS bulk) with and without the DFlash 2 drafter scale from 1 to 16 concurrent
requests on the 3090, and what limits it?

Harness (session scratchpad): `cb.sh LABEL LOAD Ns...` starts `inference serve` on :18083, loads a manager config
(recipe A, 32K paged context, q8 KV; drafter q8_0 at 7 drafts, auto or fixed depth; or no drafter), warms, runs
`cbench.py URL N MAX_TOKENS` (N streaming requests over distinct coding/prose tasks, temperature 0.7, ignore_eos,
thinking off) and stops. Aggregate = all streamed tokens over first-to-last token. `acc.sh` reads acceptance from
/metrics; `profc.sh` captures one run under nsys.

## Run 1 - 2026-12-01 13:35

400 tokens a request. Manager loads default to `max_num_seqs=4`, so N=8/16 queue behind 4 (log: never more than
"4 running").

| mode | N=1 | N=2 | N=4 | N=8 | N=16 |
|---|---|---|---|---|---|
| DFlash 2, auto depth | 148 | 230 | 311 | 306 | 332 |
| DFlash 2, fixed 7 | 179 | 236 | 299 | 316 | 311 |
| no drafter | 47 | 60 | 120 | 114 | 123 |

No drafter: 2 sequences cost each 36% of its speed. A memory-bound 14 GB decode should cost about the same at 1-4 rows.

## Run 2 - 2026-12-01 13:45

Cause of the no-drafter cliff: IQ4_KS weights take the tile-ordered layout (tensor-core matvec, one weight read for
up to 16 rows) only when a drafter is attached (`multi_row_decode: self.mtp_config.is_some()` in
`inference_rs/config.rs`); without one, 2+ rows run dp4a MMVQ (IQ4_KS rows cost ~5.8x each) or MMQ. Set it always:

| no drafter | N=1 | N=2 | N=4 |
|---|---|---|---|
| before | 46.8 | 60.4 | 120.2 |
| tiled always | 45.9 | 88.1 | 167.4 |

N=1 within noise (the tiled matvec costs 0.98-1.04x the row-major one at 1 row in the kernel bench below).

## Run 3 - 2026-12-01 13:55

1000 tokens a request, with drafter:

| mode | N=1 | N=2 | N=4 |
|---|---|---|---|
| fixed 3 | 131 | 212 | 276 |
| fixed 7 | 208 | 259 | 254 |
| auto | 170 | 220 | 254 |

Acceptance (accepted drafts per verify, 600 tokens): the four tasks alone in turn 2.66; the same four at once 2.97.
Batching does not hurt acceptance; per-request spread is task mix (code ~4.7, prose lower). Four at once give 252 tok/s
against 126 for the same four in turn.

nsys at N=4, fixed 7: 47% of GPU time in `mul_mat_q<IQ4_KS, 32>` (82 us avg) + 2.9% its stream-k fixup: a 4-sequence
verify is 32 rows, past the tiled matvec's 16, so it fell to MMQ.

## Run 4 - 2026-12-01 14:10

The tiled kernel (`mmvq_tc.cuh`) is generic in its 8-row input halves; it now launches 3 and 4 halves (17-32 rows) with
their own four tuned shapes, and `tune_tiled` times 8/16/24/32 rows. Row-major Q4_K/Q6_K stay at 16
(`tensor_core_max_rows`). Kernel bench (`small_batch_mmvq_vs_mmq`, recipe A tensors, us):

| tensor | 16 tiled | 24 mmq / tiled | 32 mmq / tiled |
|---|---|---|---|
| ffn_up 17408x5120 | 71.7 | 111.6 / 83.8 | 123.4 / 110.5 |
| ffn_down 5120x17408 | 73.3 | 114.7 / 87.1 | 125.7 / 121.9 |
| attn_qkv 10240x5120 | 41.5 | 65.4 / 52.8 | 73.6 / 67.4 |
| ssm_out 5120x6144 | 28.5 | 49.1 / 33.2 | 58.8 / 43.0 |

Rel err 4e-3 throughout (same as 16 rows). End to end (1000 tokens): fixed 7 N=4 254 -> 263; auto N=4 254 -> 298, N=2
220 -> 267 (single runs, ~5% noise). nsys at N=4 fixed 7: the 4-half kernel is 46% of GPU time at 82 us a call (MMQ
was ~88 with fixup); the tiled matvec overall 64%.

Finding: at 32 rows the kernel is bound by its per-block float work (each mma's int32 result scaled and accumulated
per half), which grows with the half count, not by the weight read. A large further gain needs that work moved off the
per-mma path (e.g. weights dequantized to f16 once and an f16 mma accumulating across blocks), a kernel rewrite.

Stopped here at the user's request: the runs held most of the card, which also drives the desktop.

## Run 5 - 2026-12-01 16:30

Question: for a classification workload (~1.2K-token prompt, thinking with a 2048-token budget, a json_schema answer;
~1.5-1.8K completion tokens a request), where does total throughput stop rising with concurrency? `wbench.py URL N`
sends 2N requests at concurrency N (temperature 0.6); manager loads with `max_seqs: 16`, 64K paged context, q8 KV.
`gen` = Unsloth's IQ4_XS (row-major, no tiled matvec), A = recipe A (IQ4_KS, tiled); drafter = DFlash 2 q8_0, 7,
auto depth. Build: master 0e23987bc (#1105) plus the packed multimodal prefix fix.

| total tok/s | N=1 | 2 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|
| gen + drafter | 103 | 190 | 159 | 159 | 148 | 154 | 159 |
| gen, no drafter | 41 | 62 | 88 | 124 | 142 | 188 | 224 |
| A, no drafter | 42 | 43 | 98 | 148 | 190 | 209 | 287 |
| A + drafter (48K) | 110 | 108 | 106 | 109 | 105 | - | - |

The drafter peaks at 2 sequences and loses past it (verify rows of IQ4_XS go to MMQ, and acceptance on thinking text
is lower than on code). Without it throughput still rises at 16 on both quants; A's tiled matvec gives 28% more than
IQ4_XS there. A + drafter is a memory limit, not batching: with the vision projector loaded beside the desktop's ~0.8 GB
the recurrent state fit one slot (`fitted_seqs=1` in the log), so it served one request at a time. Peak VRAM ~22.3 GB.

Bug found on the way: recipe A loads as multimodal (its folder holds the projector), and two prompts with a prefix
hit packed together failed with "Qwen packed multimodal prefill requires the complete prompt" (HTTP 500). Fixed on
branch fix/qwen-vl-packed-prefix with a tiny-model test that fails without it.

## Run 6 - 2026-12-02 (log reading, no run)

Question: why does the drafter stop scaling past 2 sequences in Run 5? Read the Run 5 server logs (`wb_gen_auto.log`,
`wb_A_auto.log`, `wb_gen_plain.log`).

Correction to Run 5: the drafter loads never batched more than 2. `gen + drafter` logged `fitted_seqs=2` (scheduler
`max_num_seqs=2`, never more than "2 running"); A + drafter fitted 1. The N=4..16 drafter columns measure 2 (or 1)
sequences plus queueing, not the drafter at that batch. The MMQ explanation for the drop past 2 is unproven.

Where the memory went (gen + drafter, 64K q8 KV, max_seqs 16):

| item | drafter load | plain load |
|---|---|---|
| post-load reservation | 4496 MB | 0 |
| paged KV | 2176 MB | 2176 MB |
| recurrent pool | capacity 4, 8 transition lanes | capacity 17 |

The 4496 MB is the drafter (1806 MiB q8_0 UQFF) plus its windowed KV sized in `speculative/config.rs` from the
requested `serving_capacity` (16 + pad live windows, 16 retained prefixes, 66 pages each). The recurrent fit then runs
beside that reservation and cuts sequences to 2, and DFlash builds its pool for `live_sequence_capacity=3`,
`retained_prefixes=2`: roughly 2 GB of the reservation is never used.

Next: size the drafter's window pool together with the recurrent fit (or re-fit it after), then rerun the sweep with
the drafter at 1-16. The autotuner already times each (batch, depth) and can choose depth 0, so once more sequences fit
it should fall back toward plain decode where verify rows stop paying.

## Run 7 - 2026-12-02 04:30

Change (branch fix/drafter-window-fit): the drafter's windows are no longer reserved for every requested sequence up
front. One sequence's windows stay in the base reservation; the recurrent fit holds back the rest per candidate
capacity (`DrafterWindows` on the paged config), and the KV planner reserves them for the sequences that fit. Recipe A
text-only + DFlash 2 q8_0 (7, auto), 64K q8, `max_seqs: 16`, `wbench.py` as Run 5. Desktop ~1.2 GB.

Load: post-load reservation 4496 -> 3877 MB, `fitted_seqs` 1 -> 10, DFlash windows for 11 live. VRAM after load 22.8 GB.

| A + drafter, total tok/s | N=1 | 2 | 4 | 6 |
|---|---|---|---|---|
| Run 5 (fitted 1) | 110 | 108 | 106 | 109 |
| max_seqs 16 (fitted 10) | 138 | 210 / OOM | - | - |
| max_seqs 6 | 133 | 169 | 248 | 239 |
| A plain (Run 5) | 42 | 43 | 98 | 148 |

With the drafter batching, A + drafter at 4 sequences gives 248 tok/s against 98 plain (and 190 at N=8 plain).

Problem: with the fit binding at 10, the first N=2 run failed a step with CUDA_ERROR_OUT_OF_MEMORY (a rerun at N=2
passed at 23.56 GB on the card). The old over-reservation (~2 GB of windows never built) had been the headroom for
what the fit does not count. VRAM over the max_seqs 6 sweep: 21.63 GB after load, 22.37 (N=1), 22.38 (N=2), 22.92
(N=4), 23.65 (N=6): the runtime grows ~2 GB with the step batch. Qwen3.5's prompt activation estimate is ~398 KB a
token (66 KiB + 19 x 17408), so a 4096-token batched prompt step is ~1.6 GB, which the recurrent fit never holds back
(its future reservation carries 48 MB of predicted activations).

Next: hold back a batched prompt step's activations in the recurrent fit (or cap the batched prompt tokens), then
sweep again.

## Run 8 - 2026-12-02 10:45

Change: the recurrent fit also holds back a batched prompt step's activations on the primary device, the model's
per-token estimate times each served sequence's prompt chunk (512) up to the scheduler's 4096 batched tokens (~398 KB
a token on Qwen3.8 27B, so up to ~1.6 GB). Same harness as Run 7, `max_seqs: 16`.

| total tok/s | N=1 | 2 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|
| A + drafter (fitted 5) | 147 | 185 | 221 | 215 | 220 | 249 | 248 |
| A + drafter, Run 5 (fitted 1) | 110 | 108 | 106 | 109 | 105 | - | - |
| A plain, Run 5 | 42 | 43 | 98 | 148 | 190 | 209 | 287 |

A + drafter: 21.3 GB after load, peak 23.1 GB, no out-of-memory step. IQ4_XS + drafter fits 3 (was 2; 106 tok/s at
N=1); its sweep was dropped, since `gen` runs recipe A and the fix does not depend on the quant. Plain A keeps all 16
sequences under the hold-back (pool capacity 18): 308 tok/s at N=16, peak 21.5 GB.

Finding: with the drafter, recipe A beats plain decode up to about 8 concurrent requests (221 vs 98 at 4, 220 vs 190
at 8); past that the 5 fitted sequences cap it near 250 while plain keeps rising to ~300 at 16. For a workload that
keeps 16 requests in flight plain decode stays the better load; for interactive use with a few requests the drafter
now batches.
