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
