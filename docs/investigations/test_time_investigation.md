# Test time investigation

`scripts/local_ci.sh --lint --tests --cuda --bindings --size --sweep` takes about 10 minutes. Where does it go, what
grew, and what can bring it down?

## Run 1 - 2026-10-28 16:38

Question: which phases make up the 10 minutes, and which tests grew since 2026-10-26?

Command: nextest's per-test `PASS [ n s]` lines and the summaries of 17 saved `local_ci.sh` logs (2026-10-26 to
2026-10-28), comparing the oldest (`ci55`) and the newest (`ci_gs`); then three of the grown kernel tests alone:
`cargo nextest run --profile cuda --features cuda -p inference-quant -E '...' -j 1`.

Finding:
- Phases in the newest log, which run one after another apart from the overlaps the script sets up:
  - lint builds: 35 s + 1 min 26 s
  - CUDA test build: 26 s + 1 min 55 s
  - CUDA suite: 209 s, with the CPU suite (106 s), the bindings and the slim/docs checks running beside it
  - `--size` bundle build: 2 min 08 s
- The CPU suite holds at 95-120 s. The CUDA suite grew from 143-168 s (2026-10-26) to 168-234 s (2026-10-27/28),
  noisy from run to run; its summed per-test time grew from 2102 s to 2703 s for 129 more tests.
- Most of the growth is in old tests running slower, not in new tests: `marlin_matches_dequantized_q4k` 4.6 -> 12 s,
  `indexed_mmvq_matches_the_dequantized_experts` 3.1 -> 11.9 s, `marlin_matches_dequantized_all_affine_formats`
  6.3 -> 15.3 s, `image_edit_route::the_form_and_the_json_body_edit_alike` 14.5 -> 36.4 s. A few grew from real
  work: `qwen4exp_text_tiny::flash_next_isq_load...` 0.5 -> 20.8 s, `qwen3_5_text_tiny::an_isq_load...` 1.6 -> 16.5 s.
- Alone, the three kernel tests take 0.80, 0.75 and 0.74 s: 15-20x less than in the suite. The suite is contention
  bound. It runs 16 test processes (nextest's default, one per hardware thread) on one RTX 3090, while the CPU suite
  runs another 16 on the same 16 threads.

Implication: measure the CUDA suite alone, at the default parallelism and at fewer threads, to see whether GPU
contention or CPU oversubscription costs the wall time.

## Run 2 - 2026-10-28 16:45

Question: alone, how long does the CUDA suite take, and does fewer threads help it?

Command: `cargo nextest run --no-fail-fast --profile cuda --features cuda --workspace --lib --bins --tests
-E 'not (<the script's ALONE filter>)' -j N` under `/usr/bin/time`, N = 16 then 8, with nothing else running.

Finding:
- j16: summary 92.6 s (wall 112 s, the rest nextest listing the binaries); j8: summary 87.9 s (wall 88.6 s).
- In the full `local_ci.sh` run the same suite took 209 s: overlapping it with the CPU suite (106 s), the bindings
  and the slim/docs checks more than doubles it. Run back to back, the two suites would take about 194 s, so the
  overlap saves nothing.
- The CPU suite's wall time is its longest test: `hidream_o1_tiny::hidream_o1_dev_samples_its_fixed_schedule_only`
  at 102 s, with three more HiDream tests and two Kokoro ones at 63-94 s each.

Implication: two levers. Split the 16 threads between the overlapped suites instead of giving each all of them;
and shorten the CPU long poles (the HiDream and Kokoro tiny tests), which bound the CPU suite whatever its threads.

## Run 3 - 2026-10-28 16:55

Question: does splitting the threads between the overlapped suites help, and what bounds them when overlapped?

Command: the CUDA suite (`--profile cuda --features cuda`) in the background and the CPU suite in the foreground,
started together, at `-j 16` / `-j 16` and then `-j 8` / `-j 8`; per-test times compared with Run 2's lone `-j 8`.

Finding:
- 16 + 16: wall 168 s (CUDA 164.8 s, CPU 109.9 s). 8 + 8: wall 165 s (CUDA 161.6 s, CPU 115.9 s). The split changes
  nothing; and without the bindings and slim/docs checks the full script adds, the overlap is 168 s against
  ~198 s back to back, so it does save ~30 s.
- The CUDA suite is CPU bound: its summed test time is 590 s alone (`-j 8`) and 1756 s overlapped. Its slowest tests
  under overlap are host-heavy ones: `kokoro_tiny::kokoro_reads_english_text` 5.0 -> 52.2 s, `kokoro_speaks_phonemes`
  3.5 -> 37.6 s, `parakeet_tiny::each_head_repeats...` 13.1 -> 25.4 s, `hidream_o1_tiny::...dev_samples...` 7.3 ->
  24.6 s, `local_attention_tiny::llama4_decodes_alike_on_cpu_and_gpu` 3.4 -> 22.0 s.
- So the phase costs about the work of both suites over 16 threads (~1244 + 590 core-seconds, ~115 s ideal) plus
  the long poles' tail. The thread split cannot reduce the work.
- A flaky test under load: in the 8 + 8 run `qwen4exp_text_tiny::flash_next_autotuned_mtp_varies_its_depth_and_keeps_
  greedy_output` failed with "every step drafted one depth: 90 draft tokens over 45 verified sequences". The
  autotuner picks its depth from timings, which contention flattens.

Implication: cut the work, starting with the CPU suite's heaviest tests (HiDream ~380 core-seconds over five tests,
Kokoro ~190 over three); check what each spends it on. Make the autotuned-MTP test independent of timing.

## Run 4 - 2026-10-28 17:10

Question: is per-process thread-pool oversubscription the cost? Each test process sizes its compute pools to the
physical cores (8 here), so 16-32 concurrent test processes run ~256 compute threads on 16 hardware threads, and
the barrier pool's completion waits stall on any worker the scheduler took off its core.

Command: Run 3's overlapped suites with `RAYON_NUM_THREADS=2`, then `=1` (the barrier pool follows it), alone first:
`cargo nextest run -p inference -E 'test(/^hidream_o1_tiny::/) | test(/^kokoro_tiny::/)' -j 1`.

Finding:
- Alone, with full pools: `kokoro_reads_english_text` 3.5 s (63 s in the suite), HiDream dev 31.1 s (102 s), HiDream
  edit 22.8 s (80 s); the ten tests 95.7 s in all.
- Overlapped, 2 threads a process: wall 144 s (CUDA 135.5 s, CPU 106.8 s), against 168 s with full pools.
- 1 thread a process: wall 164 s (CUDA 162.9 s, CPU 143.2 s): the long poles (the HiDream tests, alone 7-31 s
  with 8 threads) then run single threaded and set the wall.
- Oversubscription costs ~25 s of the phase, but no fixed per-process size wins both ways: small pools starve the
  long poles once the short tests are done, large ones oversubscribe while they run.

Implication: size each op's parallelism from what the machine has free, not per process. Plan (the user's
direction): a machine-wide lease of worker slots that every process's pools take from per parallel op, growing
again on later ops when slots come back.

## Run 5 - 2026-10-28 17:15

Question: which pools would a machine-wide lease have to govern, and can rayon's take part?

Command: a survey of `ThreadPoolBuilder`, `BarrierPool`, `par_iter` / `rayon::scope` and `gemm::Parallelism` uses in
inference-tensor, inference-nn and inference-quant; rayon-core 1.13's builder API.

Finding:
- A process starts four compute pools, each sized to the physical cores (8 here): rayon's global pool
  (`init_global_threadpool`), `candle_pool` (a second rayon pool, `with_threadpool`), the `BarrierPool` (7 workers,
  spinning 25k iterations before parking) and the CPU attention backend's rayon pool. That is ~31 compute threads
  a process before anything leases.
- gemm takes its parallelism per call (`Parallelism::Rayon(n)`, n from `get_num_threads()`), and so do the barrier
  pool and the chunked CPU kernels: those can size each op from a lease.
- rayon-core 1.13 has only `start_handler` / `exit_handler`; the acquire/release hooks once meant for a jobserver
  are gone, so a rayon pool cannot lease per wake-up. Its `par_iter` sites (spread over many crates, mostly cold
  paths) run at the pool's fixed width.

Implication: lease at the op for everything that takes an explicit thread count, and fold the extra rayon pools
into fewer, narrower ones for the rest. Open choices for the user before building it (slot mechanism, lease
granularity, how far to retire rayon).

## Run 6 - 2026-10-28 17:24

Question: with the machine-wide lease (user's choices: lock-file slots, held and refreshed, the hot paths leased),
how long do the overlapped suites take, and does anything change its results?

Command: `cpu_lease` in inference-tensor (one `flock`ed file per slot under `/dev/shm/inference-rs-cpu-slots-<uid>`,
physical cores less one slots; a short process tries for more every 2 ms, an idle one gives its slots back after 20 ms,
a holder gives them back once every 50 ms), the barrier pool running each op on the caller plus the leased workers,
and first gemm's thread count leased too; Run 3's overlapped suites; the Kokoro and HiDream tests alone.

Finding:
- First version (barrier pool and gemm leased, chunks sized by the leased count): wall 123 s (CUDA 115.6 s, CPU
  97.6 s), but four Kokoro tests failed in each suite, and one even alone: they compare two generations' bytes, which
  now differed late in the audio.
- Two causes. The barrier pool's chunks followed the leased count, so a kernel that reduces per range summed in
  another order when the lease changed between calls; and gemm's own result follows its thread count (with gemm back
  on the fixed width and the lease on, the five Kokoro tests pass; with `INFERENCE_CPU_SLOTS=0` they pass too).
- Fixed: the chunk boundaries follow the pool's width and only the number of threads pulling them follows the lease
  (a unit test checks the ranges at every worker count); gemm and the layout conv through it keep the fixed width.
- Then: wall 121 s (CUDA 118.4 s, CPU 96.1 s), every test passing, against 168 s with per-process pools (Run 3)
  and 144 s with a fixed cap of 2 (Run 4). The Kokoro and HiDream tests together: 57.7 s.

Implication: the barrier pool alone recovers the overlap's cost; gemm's rayon pools stay unleased (making them
lease would need gemm's split to stop following its thread count). Next: the full `local_ci.sh` time, then the
remaining long poles (the HiDream tiny tests run 4.2 MP images).

## Run 7 - 2026-10-28 17:35

Question: what does the whole `local_ci.sh` run take with the lease?

Command: `/usr/bin/time scripts/local_ci.sh --lint --tests --cuda --bindings --size --sweep` (after an edit to
inference-tensor, so the lint, test and bundle builds all rebuild from it).

Finding:
- Wall 442.6 s (7 min 23 s), every check passing, against about 10 minutes before (Run 1).
- CUDA suite 125.7 s (209.4 s in Run 1's log), CPU suite 94.5 s (106.4 s); lint builds 37.8 s + 11.2 s and
  33.6 s + 15.0 s; CUDA test build 33.4 s; the `--size` bundle build 2 min 25 s, now the largest single step.

Implication: the suites are no longer the bulk. Left: the bundle build (`--size`, needed only for kernel or
dependency changes), and the long-pole tests (the HiDream tiny tests make 4.2 MP images).

## Run 8 - 2026-10-28 17:56

Question: does the `--size` bundle build (2 min 25 s, last and alone in Run 7) fit beside the suites?

Command: `local_ci.sh` starting `cargo build --profile bundle -p inference-ffi --features cuda` in the background once
the CPU test binaries are built (its own `target/bundle` lock, so no cargo lock is shared), and checking the size at
the end; the same flags as Run 7, after touching `crates/inference-tensor/src/utils.rs`.

Finding:
- Wall 369.4 s (6 min 9 s), every check passing, against 442.6 s.
- The bundle build took 3 min 31 s beside the suites (its crate compiles share the cores before the single-core fat
  LTO), and slowed them: CPU suite 140.5 s (94.5 s), CUDA suite 179.6 s (125.7 s). The run still saves 73 s.

Implication: keep it. Left: the HiDream tiny tests, the slowest of the CPU suite (31 s, 23 s alone), which make
4.2 MP images: 3600-4000 patch tokens through quadratic attention at every step.

## Run 9 - 2026-10-28 18:11

Question: can the HiDream tiny tests (the CPU suite's long poles, 41-96 s each beside the CUDA suite in Run 6) stop
making 4.2 MP images, without changing what a real checkpoint does?

Command: an `image_edge` config field (default the trained 2048, which every real checkpoint keeps, since none sets
it) that the size table and the matched-reference size scale from, rounded up to whole 32 px patches; the tiny
fixture sets 256. `cargo nextest run -p inference -p inference-server-core -E 'test(/^hidream_o1_tiny::/) |
test(/^image_edit_route::/)'`.

Finding:
- Why they were slow: at 2560x1440 a tiny model (hidden 128, 2 layers) still sees 80 x 45 = 3600 patch tokens through
  quadratic attention at every step (Dev's fixed 28, twice); an edit at 2336x1760 about 4000 plus the reference.
- At edge 256: generation snaps to 320x192 and a 640x480 reference matches at 288x192. The seven tests take
  0.06-0.64 s each (7-31 s alone before), all passing. At the trained edge the scaled table is the table itself (a
  unit test checks each entry), so real-checkpoint sizes and the parity script are unchanged.

Implication: the CPU suite's long poles are gone; measure the whole run again.

## Run 10 - 2026-10-28 18:16

Question: what does the whole `local_ci.sh` run take now, with the lease, the overlapped bundle build and the small
HiDream images?

Command: `/usr/bin/time scripts/local_ci.sh --lint --tests --cuda --bindings --size --sweep`, the same flags as
Runs 7 and 8.

Finding:
- Wall 284.4 s (4 min 44 s), every check passing: against about 10 minutes (Run 1), 442.6 s (Run 7) and 369.4 s
  (Run 8).
- CPU suite 24.2 s (140.5 s in Run 8, 94.5 s in Run 7); CUDA suite 101.6 s (179.6 s, 125.7 s); the bundle build
  2 min 09 s beside them.

Implication: the CPU suite no longer sets the pace; what remains is the builds (lint, test and bundle, after an edit
low in the stack) and the CUDA suite, whose slowest tests are now Parakeet and Kokoro on the GPU.

## Run 11 - 2026-10-29 10:44

Question: where does the full local CI stand after the Granite and OLMo ports? The OLMo PR's run had the CUDA suite at
140.2 s against Run 10's 101.6 s.

Command: `/usr/bin/time scripts/local_ci.sh --lint --tests --cuda --bindings --size --sweep`, the same flags as
Run 10, then `scripts/housekeeping.sh --slow-tests` on the log (and on the OLMo PR's log).

Finding:
- Wall 312.0 s (Run 10: 284.4 s), every check passing. CPU suite 22.8 s (OLMo run 20.2 s, Run 10 24.2 s); CUDA suite
  126.8 s (OLMo run 140.2 s, Run 10 101.6 s). Two runs of the same tree differ by 13 s on the CUDA suite, so part of
  the growth is noise; the rest is ~25 s more than Run 10.
- CPU: Kokoro tiny is 67.2 s of test time in 5 tests (repeats-exactly 22.4 s, reads-English 18.9 s, phonemes 14.4 s,
  GGUF 7.4 s), then Kokoro's g2p unit tests 15.4 s (21), Parakeet tiny 13.1 s (11).
- CUDA, slowest tests: Parakeet each-head-repeats 25.7 s, qwen4exp DFlash / MTP / autotuned MTP / sparse prefix 9.4-12.2
  s each, llama4 CPU vs GPU 10.4 s, GDN speculative commit 10.1 s, doclayout batched 9.3 s, Qwen2-VL prefix cache and
  Qwen3.5 (MoE) MTP 8.7-8.9 s.
- CUDA, slowest modules by summed time: inference-nn `ops` 146.7 s (40 tests), `cuda::gdn` 127.9 s (26),
  `qwen3_5_text_tiny` 112.9 s (26), `qwen_vl_tiny` 96.2 s (14), paged attention `fattn_tests` 86.3 s (17),
  quant `gguf::packed_affine` 74.5 s (18), `qwen4exp_text_tiny` 71.9 s (10), fattn parity 68.7 s (17).

Implication: the CUDA suite's wall is set by its long single tests (Parakeet at 25.7 s alone is a fifth of it) more
than by its sum; Parakeet's repeat test, Kokoro's three long CPU tests and the qwen4exp speculative tests are the
first to look at. Run 10 kept no per-test times, so the ~25 s is not attributed to specific tests; this run's lists
are the baseline for the next round.

## Run 12 - 2026-10-29 20:38

Question: where does test time stand against Run 11, across the five full local CI runs of the #702-#708 PRs?

Command: `scripts/housekeeping.sh --slow-tests` on each run's `scripts/local_ci.sh --lint --tests --cuda --bindings
--size --sweep` log (no `/usr/bin/time` wall for these).

Finding:
- CUDA suite wall / summed test time per run: Responses 101.9 s / 1452 s, devices 97.9 / 1391, jobs 98.4 / 1380,
  media 98.5 / 1383, decision formats 137.2 / 1956 (Run 11: 126.8 s). The last run is 40% slower in every test alike
  (Parakeet repeat 28.0 s against 21.9-23.1, `qwen3_5_text_tiny` 163 s against 100-134), so it was load on the machine,
  not the change; the steady CUDA wall is ~98-102 s.
- CPU suite: 21.0 s for 3005 tests (Run 11 22.8 s). Kokoro tiny 61.2 s in 5 tests (repeats-exactly 20.7, reads-English
  16.3, phonemes 13.1, GGUF 7.2), Kokoro g2p unit tests 15.8 s (21), Parakeet tiny 13.2 s (11).
- CUDA, steady runs: Parakeet each-head-repeats 21.9-23.1 s alone (a quarter of the wall), llama4 CPU vs GPU 8.3-13.5
  s, the qwen4exp speculative tests ~10 s each; modules `qwen3_5_text_tiny` 100-134 s (26), inference-nn `ops` and
  `cuda::gdn` ~140-160 s each.

Implication: the CUDA wall is set by Parakeet's repeat test: cutting its repeats or its checkpoint size is the first
test-time item, then Kokoro's three long CPU tests. A run on a loaded machine is not comparable; recheck a slow
outlier against the neighbouring runs before attributing it.

## Run 13 - 2026-10-29 22:12

Question: Run 12's first test-time items: Parakeet's long repeat test (22-28 s of the CUDA suite) and Kokoro's CPU
tests (13-21 s each in the CPU suite). What do they spend, and what can be cut without losing a check?

Commands: `cargo nextest run --profile cuda --features cuda -p inference -E 'test(/parakeet_tiny::each_head_repeats/) |
test(/kokoro_tiny::/)'` (alone); the same on CPU; per-head timing printed from the Parakeet test (reverted); `perf
record -g` of `kokoro_is_detected_from_its_config`; the CPU suite (`cargo nextest run --workspace --lib --bins
--tests`) under `CANDLE_BARRIER_POOL_SPIN_LIMIT` default / 0 / 2000, and with a nextest `priority` override.

Finding:
- Alone, the Parakeet repeat test takes 11.0 s on CUDA and 3.0 s on CPU; in CI 22-28 s is contention. Per head on
  CUDA (load, then two 45 s transcriptions): TDT 0.74 s, RNN-T 2.51 s, CTC 0.31 s, streaming 2.53 s, prompted streaming
  3.22 s; on CPU 0.34 / 0.50 / 0.33 / 0.53 / 1.22 s. The three heads that decode with an RNN-T greedy loop take ~1.2 s
  a transcription on the GPU against ~0.25 s on the CPU: each step reads the argmax back to the host (`to_scalar`),
  ~1.5 ms a step over ~800 steps. A product cost too (an hour of audio is ~45k frames); left as a follow-up.
- The test becomes one test per head (a const assert keeps the five in step with `HEADS`), so they run side by side:
  alone on CPU the longest is 1.8 s (prompted streaming).
- Kokoro alone on CPU: is-detected 1.8 s, GGUF 2.9, phonemes 3.8, English text 5.6, repeats 7.2. Profile of the
  shortest: 24% idle pool workers spinning (`BarrierPool`), ~18% elementwise Mul/Sqr/Div (instance norms and the sine
  source over 24 kHz samples; weight norm is already folded at load), 8.7% gemm, 7% `regress` regex compilation
  (vernacula's data load, which Kokoro's loader warms once per process on purpose), ~7% the fixture's random weights.
  The inputs were larger than their checks need: the 30-word phoneme string split into ~7 chunks of the tiny 64-token
  context, and the long English text was 20 copies of a 44-phoneme sentence (880) to pass the 508-phoneme chunk limit.
  Now 10 words (2-3 chunks) and 14 copies (616). Alone: 1.7 / 2.7 / 2.7 / 4.1 / 3.4 s, sum 21.2 -> 14.7 s, longest
  7.2 -> 4.1 s.
- The Kokoro g2p unit tests (21) finish in 1.0 s wall alone; each pays the phonemizer's data load in its own process
  (0.4-1.0 s), which is their 15.8 s summed in CI. Not changed: the load is vernacula's.
- Spin limit (negative): CPU suite wall 10.1 / 9.2 s at the default, 9.7 / 9.1 s at 0, 9.0 s at 2000; noise.
- Priority (negative): starting the speech tests first gave 9.2-9.3 s; the Kokoro tests take ~8 s inside the suite
  wherever they start. Reverted.
- The CUDA suite is throughput-bound, not tail-bound: its last tests to finish are 1-1.5 s tensor tests, and the long
  ones (llama4 CPU vs GPU 20.6 s, qwen4exp 5-8 s) finish within the first 160 of 3448. So splitting Parakeet shortens
  that test, not the suite's wall, which follows summed test time (1,380-1,950 s); the CPU suite runs beside it.

- Full local CI with the change (`/usr/bin/time scripts/local_ci.sh --lint --tests --cuda --bindings --size --sweep`, a
  warm build): wall 190.9 s. CPU suite 15.8 s (Run 12: 18-23 s), Kokoro tiny 46.4 s summed in 5 tests (Run 12: 61-67 s),
  longest 15.4 s (20.7 s); CUDA suite 96.2 s, its longest Parakeet test 11.4 s (one test of 22-28 s before).

Implication: done for these tests. The suite-level levers are summed CUDA test time (inference-nn `ops` and
`cuda::gdn`, `qwen3_5_text_tiny`) and the RNN-T greedy loop's per-step host sync.

## Run 14 - 2026-10-30 06:17

Question: Run 13 put the RNN-T greedy loop's GPU cost on the per-step argmax readback (`to_scalar`, ~1.5 ms a step
over ~800 steps). Is that right, and what does a step cost?

Command: timers around the joint, the readback and the predictor advance in `Transducer::greedy_from` (reverted),
`cargo nextest run --profile cuda --features cuda -p inference -E 'test(/parakeet_tiny::(rnnt|tdt)_repeats/)'
--no-capture`.

Finding:
- Run 13's diagnosis was wrong. A 45 s transcription with the tiny random RNN-T head takes 5,630 steps, not ~800: its
  random weights emit a token at almost every step, up to `max_symbols_per_step` a frame, so each step also advances
  the predictor. Per transcription: total 1.14 s, joint 0.19 s (33 us a step), readback 0.04 s (7 us), predictor
  0.90 s (160 us an advance). TDT: 282 steps, 0.06 s. The sync is cheap; the predictor's launches are the cost.
- Two bit-exact cuts in the advance: a single token reads its embedding row as a view (`narrow`) instead of uploading
  the id and gathering, and one sigmoid over all four gates replaces three over their slices. Predictor 0.90 -> 0.72 s
  (128 us an advance), RNN-T test 3.0 -> 2.6 s alone. All 27 Parakeet tests pass on CUDA and CPU (pins unchanged).
- Then the gate matmuls: one matmul of `[x, h, 1]` against `[w_ih; w_hh; b_ih + b_hh]` (transposed, stacked at load)
  replaces two matmuls, their add and the bias add. Not bit-exact (one sum over the stacked row), so checked on real
  checkpoints: `scripts/parakeet_parity.sh` on CUDA, F32, against transformers.
  - parakeet-tdt-0.6b-v3 on the 8 clips of the #414 sweep (3 LibriSpeech, the 97.6 s demo, two AMI and two
    VoxConverse 300 s; the kept reference): emissions 15/15, 16/16, 17/17, 619/619, 1207/1207, 714/714, 1160/1160,
    1676/1676, WER 0.000% over 2928 words.
  - nemotron-speech-streaming-en-0.6b (RNN-T), first 4 clips, fresh reference: 18/18, 16/16, 21/21, 639/639.
  - nemotron-3.5-asr-streaming-0.6b (RNN-T, prompted), same clips: 28/28, 23/23, 27/27, 774/774.
  - All 27 Parakeet tests pass on CUDA and CPU; no tiny pin moved.
  Predictor 0.72 -> 0.64 s on CUDA (113 us an advance); on CPU an advance is ~10 us, launch-free.

Implication: the RNN-T loop is launch-bound on token-dense output, not sync-bound. Real checkpoints emit far fewer
tokens than frames, so the product cost there is the per-token advance; what is left is ~9 launches per layer (the
`[x, h, 1]` concat, the matmul, sigmoid, tanh and the five-op cell update) and the projector. A fused LSTM cell kernel
is the remaining lever if speech decode ever shows up in a profile.

## Run 15 - 2026-10-30 07:06

Question: Run 13 left the CUDA suite's summed test time (inference-nn `ops` 95.6 s over 40 tests, `cuda::gdn` 87.9 s
over 26, `qwen3_5_text_tiny` 94.8 s over 26) as the suite-level lever. What does a GPU test spend?

Commands: `scripts/housekeeping.sh --slow-tests` on the last full CI log; the `ops` and `gdn` CUDA tests alone; `nsys
profile -t cuda,osrt` and `/usr/bin/time` of one test binary run (`ops::tests::cuda_add_rms_norm_matches_separate_ops`);
1, 4, 8 and 16 concurrent copies of it; a 10-line C program (`cuInit`, primary context, one `cuMemAlloc`) the same
way; that program under an MPS daemon; the CUDA suite alone under `/usr/bin/time`.

Finding:
- In CI the `ops` CUDA tests take 2.7-3.4 s each, all started together (positions 2120-2135). Alone, one takes 0.35 s;
  run as a group of 69 (`ops` + `gdn`), most take ~3 s. The tests' own CUDA API time is ~25 ms (module loads 4.4 ms,
  allocations 9.4 ms); the binary starts in under 10 ms (`--list` 0.00 s). The rest is CUDA context creation.
- Context creation is serialized in the driver. Ours: 1 / 4 / 8 / 16 concurrent copies in 0.36 / 0.65 / 1.19 / 2.42 s
  (~0.15 s a process). The bare C program: 0.14 s alone (cuInit 0.036 s, context and first allocation 0.09-0.14 s),
  16 in 1.97 s (~0.12 s a process). So ~0.12 s a GPU process is the driver's (RTX 3090, persistence mode on), and our
  startup adds ~0.03 s of serialized time.
- The CUDA suite alone: nextest 75.9 s, `/usr/bin/time` user 285 s, sys 285 s, so ~7.5 of 16 cores busy and half of
  it kernel time (driver ioctls). 645 of its 3452 tests take >= 0.15 s (the rest are CPU tests or skips under 0.15 s);
  645 x 0.12 s = 77 s. The suite's wall is the serialized context creation of its GPU processes; summed test time is
  that queue, counted once in each waiting test.
- MPS (negative): `nvidia-cuda-mps-control -d` with user pipe and log directories fails to start ("Failed to
  initialize MPS control daemon"); it would also be a machine setup change. Dropped.

Implication: the CUDA suite's wall falls only with fewer GPU processes, ~0.12 s each. Speeding a test's body does not
move it, and splitting a GPU test (Run 13's Parakeet split) adds a process. GPU processes (>= 0.15 s) by package:
inference-nn 153, inference-quant 95, server-core 38, inference-fattn 36, inference-ffi 21, then model crates. The
candidates are the families of small kernel tests, counted as GPU processes: inference-nn `ops` (34), `cuda::gdn`
(26), paged attention layers (19), `speculative_rejection` (11), `moe::experts` (10); inference-quant `utils::ops`
(17), `packed_affine` (15), `raw` (9); inference-fattn `parity` (17), `paged` (9), `fp8` (5), `varlen` (5). Merging
each family into one process that runs every case and reports every failing one would cut ~165 processes, ~20 s.

Follow-up, the merge: `inference_tensor::gpu_cases!(cuda_cases, [...])` turns a module's GPU tests into cases of one
test, which runs each (a panic fails only its case) and fails naming every failing one; `INFERENCE_TEST_CASE` narrows
it to matching cases. The 12 families above: 173 cases in 13 processes (`gguf::raw` keeps its device-generic pair
apart from its CUDA-gated cases). An injected panic in one `ops` case reported that case and ran the rest.
- CUDA suite alone: 3452 -> 3292 tests, nextest 75.9 -> 51.7 / 51.8 s, user + sys 570 -> 455 s.
- Full local CI (`--lint --tests --cuda --bindings --size --sweep`): the first run after the change rebuilt every
  crate above inference-tensor (wall 401 s, CUDA suite 103.8 s beside the builds); warm, wall 107.5 s with the CUDA
  suite at 62.0 s and the CPU suite at 11.6 s (Run 13: 190.9 s, 96.2 s, 15.8 s).

## Run 16 - 2026-10-30 10:25

Question: after Run 15 (merged kernel families, CUDA suite 51.7 s alone), which test processes really open the GPU,
what do they cost alone, and what does the suite leave idle? The user noted VRAM sits mostly unused.

Commands: the CUDA suite through a cargo target runner (`CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER`) that runs each
test under `strace -f --seccomp-bpf -e trace=openat` and records whether it opened `/dev/nvidiactl` or
`/dev/nvidia0` / `nvidia-uvm`; the suite again with `--test-threads 1` for solo times; the suite a third time with
`nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw -lms 200` sampling.

Finding:
- 480 of the 3,294 test processes open the GPU device; none initializes the driver without opening it (so no CPU test
  pays for a needless probe).
- Serially the suite takes 185.7 s: the 480 GPU tests 148.5 s, the CPU tests 37.0 s. In parallel it takes 52.7-62.7 s,
  ~3x on 16 threads.
- Solo, the GPU tests split cleanly: 245 take >= 0.15 s (sum 138.1 s; a real context, ~0.55 s mean), 235 take under
  0.1 s (median 0.02-0.06 s; they open the device without the context cost). By module (count, solo sum):
  `qwen3_5_text_tiny` 26 / 14.5 s, `llama_tiny` 15 / 6.8 s, `qwen_vl_tiny` 14 / 7.6 s, `routed_lora_cuda_tests`
  11 / 5.0 s, `qwen4exp_text_tiny` 10 / 6.5 s, `cuda_graph::tests` 10 / 1.9 s, `gemma3_tiny` 8 / 4.0 s,
  `parakeet_tiny` 5 / 9.9 s; the cheap ones `engine_abi` 21 / 2.2 s, `chat_route` 18 / 1.0 s,
  `bert_embedding_tiny` 17 / 1.3 s.
- During the parallel suite (53.6 s): GPU utilization mean 25% (>= 90% in 9% of samples), VRAM mean 3.9 GB of 24 GB
  (idle 1.7 GB; peak 20.1 GB, the card-filling eviction test, which already runs alone), power mean 163 W. With the CPU
  at ~7.5 of 16 cores (Run 15), every resource is under half used while all 16 slots stay occupied: each GPU test
  spends most of its ~5x-solo time queued behind the others' context creation. 245 real contexts x ~0.12 s = ~29 s
  of the wall.

Implication: more processes in parallel cannot help (the queue is in the driver), and `gpu_cases!` serializes its
cases, which is right for millisecond kernel tests but would lengthen the model modules (seconds each). The lever is
the user's: run a module's tests concurrently inside one process, sharing its context, with a VRAM budget gating how
many run at once. Kernel tests that hold `CUDA_TEST_LOCK` (process-global pools and graph scopes) stay serial, and
tests that read the device's free memory keep running alone.

## Run 17 - 2026-10-30 10:32

Question: Run 16's plan, piloted on `qwen3_5_text_tiny`: can a module's model tests run as concurrent cases of one
process under a VRAM budget?

Commands: per-test peak VRAM, the module run serially through a target runner logging each test's pid beside
`nvidia-smi --query-compute-apps=pid,used_memory -lms 50`; a `concurrent_cases!` test (tokio multi-thread runtime,
each case a spawned task claiming its measured MiB from a 4096 MiB semaphore) over the module's 20 tests that touch no
process-global state (the graph-replay rounds, the verify-graph and drafter tests that install a metrics recorder, and
the one that sets an environment variable stay separate processes); then the same with
`INFERENCE_RS_CUDA_GRAPHS=0`.

Finding:
- Peak VRAM per test process, alone: 348-620 MiB on the GPU, 0 for the five CPU-only tests. That includes the
  context, kernel modules and library workspaces, which cases sharing a process pay once.
- Concurrent, graphs on: 9 of the 20 cases fail, either at load (`DriverError(CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED,
  "operation not permitted when stream is capturing")`) or with "Internal server error" mid-request. Engines capture
  in `CU_STREAM_CAPTURE_MODE_RELAXED` on `per_thread_stream()`, a per-thread default stream, which still orders
  against the legacy default stream: a synchronous copy or free on another thread (another engine loading) touches
  the capturing stream.
- Concurrent, graphs off: all 20 pass, the whole test in 1.60 s (the cases alone, serially, as separate processes:
  14.5 s).

Implication: running cases side by side works and pays well, and it found what the one-test-per-process layout hid:
two engines in one process (the server's model manager hosts several, loading them on request) break each other
while one captures a CUDA graph. That is a product question before a test one.

## Run 18 - 2026-10-30 11:01

Question: Run 17's failure with graphs on: which work on one engine's thread breaks another engine's capture in the
same process, and what fix holds?

Commands: backtraces at every CUDA error carrying a capture code (temporary prints in inference-tensor's error
conversions); a two-thread probe in `graph_capture`'s tests (thread A holds a relaxed capture open, thread B runs one
step: device creation, allocation, copy, own-stream sync, cuBLAS matmul, a first-use kernel, flash attention, a
device drop, a pinned free, a cuBLAS-only device drop, a graph destroy); a log of captures begun without the shared
scope (temporary, in cudarc's `begin_capture`); the pilot's concurrent test five times after each step.

Finding:
- First errors: a load's footprint measurement (`device_used_bytes`: context synchronize, pool trim) and its memory
  pool retention (pool attribute change) fail with `STREAM_CAPTURE_UNSUPPORTED` during another engine's capture,
  and invalidate it.
- The probe: allocation, copies, own-stream sync, cuBLAS, a kernel's first use, flash attention and freeing pinned
  memory on B leave A's capture intact. Dropping a device with loaded kernel modules (`cuModuleUnload`) and dropping
  a cuBLAS-only device (`cublasDestroy`, whose synchronizing free succeeds) invalidate it silently: cudarc records
  the unload's error in the context, and the destroy reports success. An invalidated capture left open then fails
  every later context-wide call in the process, so one silent invalidation cascades.
- Fix: a process-wide lock in the vendored cudarc (`driver::safe::capture_lock`): captures hold it shared (the three
  production sites: core's decode graph, Qwen3.5's MTP graph, DFlash's), context-wide calls exclusively (context
  synchronize in core and `MemoryUsage`, pool trim and high-water reset, pool attribute changes in the graph pool
  guards and retention, `cuDeviceGraphMemTrim`, peer access setup), and cudarc's `CudaModule`, cuBLAS, cuBLASLt,
  cuRAND and cuDNN drops take it too. A thread inside its own capture takes no exclusive lock (it would deadlock;
  CUDA reports the call's error as before), and a nested capture on one thread takes no second shared lock.
- No capture began without the shared scope. The pilot's 20 concurrent cases, graphs on: 20/20 in each of 5 runs,
  1.58-1.88 s. A regression test (`context_wide_work_on_another_thread_waits_for_an_open_capture`) passes with the
  lock and fails without it (`STREAM_CAPTURE_UNSUPPORTED`).

Implication: several engines in one process (the server's model manager) no longer break each other's graph captures;
model test modules can run their cases concurrently in one process with graphs on.

## Run 19 - 2026-10-30 11:28

Question: with Run 18's fix, how far do concurrent cases go across the model test modules, and what do they save?

Commands: per-test peak VRAM for 14 modules, serially (the target-runner pid log beside `nvidia-smi
--query-compute-apps`); each module's tests that touch no process-global state, carry no `cfg`/`ignore`
attribute and ran under CUDA moved into its `concurrent_cases!`; the shared tests on CUDA (3 runs, then 6) and CPU;
the CUDA suite alone twice and the CPU suite.

Finding:
- Peaks: the card-filling eviction test 22,218 MiB (kept apart, as are the memory-report test, the graph-replay
  rounds and the recorder tests), every shared test 610 MiB or less.
- 14 modules share 133 tests in 14 processes: `qwen3_5_text_tiny` 20, `bert_embedding_tiny` 17, `parakeet_tiny`
  14, `qwen_vl_tiny` 14, `gguf_embedding_tiny` 13, `llama_tiny` 12, `rope_encoder_embedding_tiny` 10,
  `qwen4exp_text_tiny` 6, `gemma3_tiny` 5, `paddleocr_vl_tiny` 5, `hidream_o1_tiny` 5, `embedding_tiny` 4,
  `decision_tiny` 4, `granite_tiny` 3. Left as they were: `qwen3_sliding_window_tiny` (its futures are not
  `Send`, so they cannot be spawned) and one gemma3 test gated on `cfg(cuda|metal)`.
- First runs: 1 of 3 aborted in `fattn-common.cuh:1310`, `GGML_ASSERT(max_blocks_per_sm > 0)` (the occupancy
  query found the kernel's shared memory over its limit). The mma f16 path raises each kernel's limit through a
  per-instantiation `static size_t` that two threads read and write unsynchronized; a smaller request landing after
  a larger one lowers the attribute under the larger launch. The quant decode path had the same raise and an occupancy
  cache whose count and size another thread could pair wrongly. Now one serialized, never-lowering
  `ggml_cuda_raise_shared_memory_limit` for the four f16 sites and the quant one, and the occupancy cache under a
  mutex. Then 6 of 6 runs pass, 8.6-9.2 s for all 14 shared tests together (`parakeet_tiny` the longest).
- CUDA suite alone: 3292 -> 3177 tests, 51.7 -> 45.2 / 43.7 s. CPU suite 2899 tests, 10.2 s (Run 15: 11.6 s).

Implication: ~7 s off the CUDA suite, less than Run 16's ~29 s of context queue would allow: many shared tests were
the cheap kind that never paid for a context. The two bugs found are product bugs for any process running several
engines (the server's model manager). Next lever if wanted: the server-core route tests (`chat_route` 18, `keyed`
10) and the C ABI's `engine_abi` 21, each a model per test.

## Run 20 - 2026-10-30 11:54

Question: the full local CI after Run 19 failed once: `jobs::a_device_job_evicts_the_idle_model_and_holds_the_device`
passed and its process died with SIGSEGV at exit. Did this branch's drop-time locks (cudarc's module, cuBLAS,
cuBLASLt, cuRAND and cuDNN drops now waiting out open captures) cause it?

Commands: the test alone 6 times; `--stress-count 20` of it, then of every `jobs::` test, with 16 busy-loop shells
(the suite's CPU load); the binary under `gdb` in a loop with that load (40 iterations); then an A/B, 5 x 20
iterations of the five jobs tests under the same load, A the branch, B with only the drop-time locks removed.

Finding:
- Alone: 6/6 pass (2.2 s). Under load: the one test 20/20; all five, 1 SIGSEGV in 9 iterations. Under gdb: none in
  40 (gdb's timing hides it, as in job_scheduler Run 6).
- A/B: A 3 crashes in 100 iterations (500 test processes), B 2 in 100. All five at exit after a pass:
  `a_sized_job_runs_beside_the_resident_model` 4, `a_job_that_may_not_displace_waits_for_the_device_to_empty` 1.

Implication: not this branch; an existing exit-time race in the jobs tests, the class job_scheduler Run 6 fixed for
`unload_model` (an engine thread still tearing down while the process exits), apparently still open on a job path.

## Run 21 - 2026-10-30 12:23

Question: after Runs 19-20, which GPU test processes still pay a real context, and what does merging them save?

Commands: Run 16's traced and serial logs, minus the modules converted since; the families left merged into
`gpu_cases!` with the merge script (each case's `#[test]` dropped, one invocation per `cfg` group); the merged tests on
CUDA; the CUDA suite alone twice.

Finding:
- 169 processes still paid a context (solo >= 0.15 s, ~20 s of queue). The server-core route tests and the C ABI's
  engine tests the plan named are the cheap kind (`chat_route` 18 in 1.0 s solo, `keyed` 10 in 0.7 s,
  `engine_abi` 2 of 21 over 0.15 s), so the target became the kernel families: `routed_lora_cuda_tests` 11,
  `fast_mmq` 6, `hqq` 6, core `cuda_graph` 5, `attention` 5, `blockwise_fp8::ops` 5 (two `cfg` groups),
  `qsa` 4, `conv` 4, `cutlass_moe_tests` 4, `indexed_moe_lora_cuda_tests` 4, `layout::layers` 3,
  `gguf` 3, `unquantized` 3: 59 cases.
- Kept separate: tests that measure process-global state (the allocator-baseline tests in core and nn, the graph pool
  threshold and retention tests) and `cuda::preload` (module loading itself); `graph_capture` had one left, not
  worth a merge.
- The merged tests: 27 pass, 236 cases ok. CUDA suite alone: 3177 -> 3128 tests, 44.5 -> 36.5 / 36.2 s.

Implication: since Run 15 (75.9 s), 36 s. The rest of the queue is spread thin (families of 1-3).

## Run 22 - 2026-12-21 15:19

Question: where do full local CI wall time and the slowest tests stand after the December housekeeping round
(PRs #1517, #1518, #1519, #1520)?

Command: `/usr/bin/time -f "wall %e s" scripts/local_ci.sh --lint --tests --cuda --bindings --size --sweep 2>&1 |
tee LOG`, then `scripts/housekeeping.sh --slow-tests LOG`, at baseline `c6cd0c9ed` and combined post-round
`8c830a7d6`. Note: `target/debug/incremental` (72 GiB) was cleared before the `8c830a7d6` run to reclaim disk space
(139G -> 78G `target/debug`, 61 GiB free on `/`), so its Rust build portion ran with cold incremental caches while
CUDA/Vulkan fatbins stayed warm.

Finding:
- Wall time: `557.10 s` (`c6cd0c9ed`, warm incremental) -> `664.82 s` (`8c830a7d6`, cold incremental; default
  `test --no-run` alone took `3m 36s` vs `2m 02s`, `+94 s`).
- `default` suite: `3,765` tests, wall `118.400 s` / test time `958.1 s` -> `3,765` tests, wall `298.451 s` / test
  time `1,987.6 s` (all 3,765 passed; overlapped with cold CUDA test and bundle rebuilds).
- `cuda` suite: `4,035` tests, wall `283.915 s` / test time `2,938.1 s` -> `4,035` tests, wall `310.059 s` / test
  time `3,886.3 s` (4,034 passed, 10 slow, 147 skipped; `cpu_extras_matrix_matches_its_gap_list` flaked on
  `granite_moe f16 off` at `2.7e-3` under load and passed standalone in `13.245 s`; `slow_tests.py` lists `4036`
  because that failed test appears twice in the log).
- `alone` suite: `4` tests, wall `3.953 s` / test time `4.0 s` -> `4` tests, wall `4.072 s` / test time `4.1 s`
  (all 4 passed).
- Slowest tests (baseline `c6cd0c9ed` -> `8c830a7d6`, s):
  - default: `model_matrix::speech::cpu_speech_matrix` `84.76 -> 270.28`, `op_matrix::cpu_quantized_op_matrix`
    `79.12 -> 209.22`, `whisper_tiny::decoding_options_decode_and_repeat` `52.43 -> 173.86`,
    `model_matrix::extras::cpu_extras_matrix` `54.41 -> 103.55`, `glm4v_tiny::..._match_transformers`
    `54.42 -> 87.27`, `model_matrix::multimodal::cpu_multimodal_matrix` `42.96 -> 76.93`.
  - cuda: `model_matrix::speech::cpu_speech_matrix` `206.69 -> 230.71`, `cuda_speech_matrix` `199.21 -> 229.19`,
    `op_matrix::cpu_quantized_op_matrix` `168.40 -> 156.10`, `cuda_quantized_op_matrix` `124.84 -> 134.96`,
    `whisper_tiny::decoding_options_decode_and_repeat` `97.90 -> 129.88`, `model_matrix::extras::cuda_extras_matrix`
    `102.85 -> 92.22`, `glm4v_tiny::..._match_transformers` `59.37 -> 89.97`,
    `model_matrix::multimodal::cuda_multimodal_matrix` `66.67 -> 74.56`,
    `glm5_next_vl_tiny::..._image_and_video` `< 25.17 -> 43.22` (outside baseline top 15),
    `minimax_m3_vl_tiny::..._image_and_video` `25.17 -> 37.08`.
- Slowest CUDA modules (sum, tests, `8c830a7d6`): `model_matrix::speech` `459.90` (2), `op_matrix` `291.06` (2),
  `model_matrix::extras` `247.66` (3, includes failure retry line), `whisper_tiny` `194.20` (5), `inkling2_tiny`
  `193.05` (28), `model_matrix::multimodal` `146.67` (2), `gguf::iq_quantize` `112.12` (7), `glm4v_tiny` `102.58`
  (3), `kokoro_tiny` `102.37` (6), `model_matrix` `100.10` (2).
- Flake fix: #1520 seeded `decision_tiny.rs` (`0xD3C1_5101`), removing the intermittent `laya_decision bf16 off`
  failure in `cuda_embedding_matrix_matches_its_gap_list` (passed 2/2 targeted reruns and in the full CUDA suite).

Implication: since Run 21 (36 s CUDA suite alone), growth in the full CI suite is dominated by the matrix sweeps
(`model_matrix::speech`, `op_matrix`, `model_matrix::extras`, `model_matrix::multimodal`), `whisper_tiny`, and
Python `transformers` parity tests (`glm4v_tiny`, `glm5_next_vl_tiny`, `minimax_m3_vl_tiny`). Seeding `granite_moe`
in `cpu_extras_matrix` and splitting or batching the matrix sweeps and Python reference calls are the next
test-time levers.

## Run 23 - 2026-12-21 18:00

Question: how much do the four test-time optimization PRs (#1522 transformers golden fixtures, #1523 `model_matrix`
deduplication and `granite_tiny` seeding, #1524 `op_matrix` caching and IQ/KT table builders, and this PR's
`whisper_tiny` decode budget, `inkling2_tiny`/`nemotron_h_tiny` `concurrent_cases!`, and overlapped `--tests --cuda`
CPU-only skip) cut full local CI wall time and test time?

Command: warm `scripts/local_ci.sh --lint --tests --cuda --bindings --sweep`, then
`scripts/housekeeping.sh --slow-tests LOG`, plus solo (`NEXTEST_TEST_THREADS=1`) before/after checks per PR.

Finding:
- Full warm `scripts/local_ci.sh --lint --tests --cuda --bindings --sweep`: wall `148 s` (exit 0; 3,732 CPU tests,
  3,981 CUDA tests, 4 alone tests, doctests, 53 binding tests, 30 script tests, all passed).
- `default` suite vs Run 22 warm baseline `c6cd0c9ed`: wall `118.400 s -> 78.869 s` (`1.50x`), cumulative test time
  `958.1 s -> 501.5 s` (`1.91x`, -48%).
- `cuda` suite vs Run 22 warm baseline `c6cd0c9ed`: wall `283.915 s -> 87.485 s` (`3.25x`), cumulative test time
  `2,938.1 s -> 1,384.0 s` (`2.12x`, -53%), zero slow tests.
- `alone` suite: `4` tests, wall `3.894 s` / test time `3.9 s`.
- Per-PR solo (`-j 1`) wins:
  - #1522: 7 live Python `transformers` parity tests -> committed JSON goldens (`glm4v_tiny` `23.210 -> 0.023 s`,
    `glm5_next_vl_tiny` `9.337 -> 0.030 s`, `minimax_m3_vl_tiny` `9.336 -> 0.025 s`, all 7 total `0.220 s`).
  - #1523: 8 `model_matrix::*` suites CPU `77.189 -> 25.084 s` (`3.08x`), CUDA `89.979 -> 45.291 s` (`1.99x`),
    plus deterministic seeding of `granite_tiny.rs`.
  - #1524: `gguf::iq_quantize::tests` (7 -> 1 merged + bit-exact table builders) `17.950 -> 0.479 s` (`37.5x`);
    `inference-nn::op_matrix` CPU `40.745 -> 20.433 s` (`1.99x`), CUDA `30.163 -> 11.139 s` (`2.71x`).
  - PR 4: `whisper_tiny` CPU `25.401 -> 6.484 s` (`3.92x`), CUDA `25.792 -> 6.602 s` (`3.91x`); `model_matrix::speech`
    CPU `12.162 -> 7.227 s`, Vulkan `19.462 -> 10.348 s`; `inkling2_tiny` CUDA `15.473 -> 8.538 s` (`1.81x`, 28 -> 14
    tests); `nemotron_h_tiny` CUDA `6.257 -> 3.549 s` (`1.76x`, 24 -> 11 tests).
- Slowest tests in full warm CI now (vs `c6cd0c9ed`, s):
  - default: `op_matrix::cpu_quantized_op_matrix` `79.12 -> 53.32`, `model_matrix::speech::cpu_speech_matrix`
    `84.76 -> 37.19`, `kokoro_tiny::kokoro_reads_english_text` `18.87`, `whisper_tiny::decoding_options_decode_and_repeat`
    `52.43 -> 18.23`, `model_matrix::extras::cpu_extras_matrix` `54.41 -> 17.73`.
  - cuda: `model_matrix::extras::cuda_extras_matrix` `102.85 -> 34.43`, `model_matrix::speech::cuda_speech_matrix`
    `199.21 -> 29.81`, `model_matrix::multimodal::cuda_multimodal_matrix` `66.67 -> 28.16`,
    `model_matrix::cuda_model_matrix` `28.00`, `inkling2_tiny::concurrent_cases` `24.81`,
    `op_matrix::cuda_quantized_op_matrix` `124.84 -> 22.78`.

Implication: the CUDA suite is back under 90 s (down 3.25x from 284 s) with every single test under 35 s and zero
coverage dropped. Remaining CPU time is led by `op_matrix::cpu_quantized_op_matrix` (53 s), `kokoro_tiny` (62 s across
6 tests), and `model_matrix::speech` (37 s).

## Run 24 - 2026-12-26 17:15

Question: a quiet machine ran the CPU tests in 128 s and the CUDA tests in 251 s, against 79 s and 87 s at Run 23. What
takes the time, and is it the tests or the code under them?

Command: warm `cargo nextest run` of each suite alone, with 16 and with 8 test threads; six slow modules again under
`RAYON_NUM_THREADS=1` and `2`; a SIGPROF sampler preloaded into four slow tests (the kernel refuses `perf` here); a
throwaway attention benchmark over 1024 to 4096 positions, built without debug assertions.

Finding:
- More tests (4,404 CPU, 4,715 CUDA) and slower ones. Oversubscription is not the cause: `RAYON_NUM_THREADS=1` cut the
  peak of runnable threads from 85 to 24 and left the six modules at 64 to 69 s. Capping nextest at 8 threads cost
  10 to 15%.
- Two pieces of production code led the profiles:
  - CPU attention over f32 scored each query and key pair with its own dot product on AVX2:
    `compute_tiled_qblock::<f32>` and `dot_f32_avx2` were 88% of `embedding_gemma2_tiny::items_embed_as_the_reference`
    and 82% of `small_vlm_tiny::step3p7_answers_as_published`.
  - The inverse STFT behind LFM2-Audio, Kokoro, Chatterbox and WavTokenizer summed a naive DFT per frame: 67% of
    `lfm2_audio_reply_tiny::a_reply_read_again_keeps_its_frames`.
- The STFT and its inverse now run through `rustfft`. In a run of the affected modules beside each other the two LFM2
  reply tests went `27.3 -> 11.2 s` and `19.1 -> 6.6 s`.
- Attention on AVX2 now scores and mixes blocks of 4 queries by 16 lanes, f32 and f16. The first version was twice as
  slow as the old code at 64-wide heads (`1081 -> 2254 ms`), though faster on tiny ones: a dev build left the `Zip` calls
  of its iterator loops in the innermost loop (37% of samples). With index loops, best of 5, ms:

  | positions, heads, head size | f32 old | f32 new | f16 old | f16 new |
  | --- | --- | --- | --- | --- |
  | 1024, 16, 64 | 61.1 | 27.2 | 64.1 | 24.0 |
  | 4096, 16, 64 | 1081.4 | 488.3 | 1106.1 | 379.4 |
  | 4096, 2, 8 | 64.7 | 14.3 | 70.0 | 12.7 |
  | 4096, 2, 4 | 70.7 | 29.0 | 100.4 | 31.7 |
  | 512, 32, 128 | 44.9 | 23.9 | 56.0 | 24.2 |

- In the full suite after it: CPU tests 102 s, CUDA tests 307 s (not a quiet run, so not comparable with 251 s). The
  matrices hold a GPU to twice the CPU's own error for a dtype, and the CPU's F16 error on `deepseek_ocr` fell, so CUDA
  (2.7e-3) and Vulkan (3.0e-3), whose kernels did not change, joined the gap lists there.

Implication: time a kernel at the sizes real models use before trusting a gain on tiny checkpoints. Still open: the
sweeps over every tiny model (`image_sizes_tiny`, `chunks_tiny`, `kept_prefix_tiny`) load each model up to 12 times, and
keep 2 to 3 cores busy on CUDA.

## Run 25 - 2026-12-26 20:12

Question: where does the rest of the suites' time go, does the tiny models' GPU memory limit them, and would processes
shared between tests help Vulkan as they did CUDA?

Command: `local_ci.sh`'s CUDA, CPU and Vulkan suites alone at 8 test threads, sampling each process's GPU memory; a
SIGPROF sampler in the prefix sweep, the chunk sweep and the paged prefill test; the Vulkan suite again at 8 threads
after the changes; then the full set of modes at 16.

Finding:
- Baselines at 8 threads: CUDA 250 s, CPU 118 s, Vulkan 163 s.
- GPU memory is not the limit: a median process holds 386 MiB on CUDA and 234 MiB on Vulkan, and a suite 5 to 7 GB in
  all. The one outlier of the model tests was Gemma 3n's audio test, 3.6 GB on CUDA and 3.9 GB on Vulkan, for a
  full-size vision tower of zeros. The model now loads without a tower its checkpoint lacks: 2.5 and 2.4 GB.
- 349 s of the CUDA suite's 1,849 s of test time went to tests that never reach the GPU and that the CPU suite runs too.
  Beside `--tests`, the CUDA suite now leaves them out; alone, it still runs them.
- The picture prefix sweeps computed each expected answer once a mode. They now load a reference once a paged setting
  (12 loads a model to 9, 114 requests to 81) and compare as much.
- Each `CudaDevice` loaded its own copy of the kernel modules and uploaded a kernel's shapes at every launch. Devices of
  one GPU now share the modules, and a device keeps the shapes it has uploaded.
- The CPU's paged attention summed each product in turn. With 16 sums side by side and halves widened a block at a time,
  the matrix-core prefill test went from 24.1 s to 10.0 s in the suite.
- 80 small Vulkan tests now run as cases of 3 processes. They, the two changes above and an earlier start for the longest
  test took the Vulkan suite from 163 s to 120 s at 8 threads (1,085 s of test time to 821 s).
- The full set of modes went from 508 s to 435 s without Vulkan, whose suite took 115 s at 16 threads. The CUDA suite was
  not timed alone after the changes.

Did not help:
- Borrowing cache rows in `every_prompt_attention_build_matches_its_reference`: 27.5 s before, 36.5 s after. Starting it
  first is what stopped it from running on alone at the end.
- Starting the Vulkan pipeline cache over at 64 MiB instead of 128: the first process then took 69 s to build a full set
  again, more than the smaller file saves. Put back.

Implication: beside the CPU suite the sweeps over every tiny model still set the CUDA suite's wall (the chunk sweep takes
155 s there and 18 s beside two others). Most of a sweep is launching many tiny ops; fused kernels, `sinkhorn_knopp`
first (16% of the prefix sweep), are the next lever.

## Run 26 - 2026-12-26 21:04

Question: what do the longest tests spend processor time on, and can any more of it go?

Command: `local_ci.sh --tests --cuda` under a cargo runner that records each test process's processor time; a SIGPROF
sampler in seven of the longest tests; then the same 102 to 111 tiny model tests of both builds, 8 processes a build at
once as in the suites, under other settings, each comparison beginning and ending with the defaults.

Finding:
- The two suites use about 3,135 of the 3,970 processor-seconds their wall allows, so only removing work shortens them.
- `dots3_note_answers_as_transformers` spent 17-25% in the Whisper log-mel, which summed every filter over all bins,
  though a filter weighs only a few. The Whisper, Kaldi, vocoder and language identification front ends now sum the
  bins a filter weighs (NeMo's did already). Alone, with the worker setting below: 25 to 10 s of user time, 11 to 3.7 s.
- `qwen2_5_omni_answers_as_transformers` spent 13% on the vision mask, which copied the whole mask once a window. It is
  now built in one step.
- 16-40% of the profiled tests' samples were idle pool workers spinning before they park. `local_ci.sh` now parks them
  after 1,000 spins instead of 25,000: 173 to 163 s (CPU build) and 289 to 267 s (CUDA build) of processor time, 35.6 to
  34.1 s of wall. No spin at all did the same. Applications keep the default.

Did not help:
- Keeping freed memory in the process (glibc's mmap and trim thresholds): a third of the page faults on the CPU, but
  29.3 s of wall for 29.8.
- 4 or 2 rayon threads a process: 28.9 and 28.8 s of wall, between defaults of 29.8 and 31.3 s, so within the noise.
- Fewer loads in the picture prefix sweep: loading is 3% of its samples.
- A first comparison run without nextest's variable, so without the shared worker slots, reached a load of 170 and did
  not finish one setting in 3 minutes: the slots are what keeps the suites usable.

The full set of modes afterwards: CPU suite 124 s, CUDA suite 250 s, Vulkan 111 s. Before, with `--tests --cuda` alone and
so without the slim and binding checks beside them, the first two took 123 and 249 s: the savings do not show in a
suite's wall.

Implication: what the sweeps over every tiny model have left is spread over many models and ops, with no hot spot on the
CPU. The next levers are the type matrix (a third of its time quantizes weights, one type after another) and fused CUDA
kernels for ops made of many small ones, `sinkhorn_knopp` first.

## Run 27 - 2026-12-26 21:30

Question: does one fused kernel for `sinkhorn_knopp`, 117 small launches a call at 20 iterations, shorten the sweeps?

Command: the CUDA build's chunk sweep, text prefix sweep and DeepSeek-V4 and GLM-5 tests, alone, with the tensor ops and
with the kernel (a temporary switch; one run each for the sweeps, the best of two for the others); then 122 calls in a
row, a DeepSeek-V4 token's worth (61 layers, two each), on a 3090.

Finding:
- Tests of these models that use the GPU: 9-26% less wall (`dspark_drafts` 1.63 to 1.20 s).
- The sweeps hardly move: chunks 8.84 to 8.50 s, text prefixes 3.73 to 3.68 s. A few of their models normalize so.
- 122 calls at 1 token: 58 ms by tensor ops, 5.2 ms with a kernel taking any stream count, whose matrix sits in local
  memory, 0.54 ms with one compiled for 4 streams, whose matrix stays in registers. At 2,048 tokens: 58, 5.3 and 1.2 ms.
- The same loop on the CPU changed no test's time, so the CPU keeps the tensor ops.

Implication: the kernel is worth having for the models, not for the suite. No single op's launches hold the sweeps up, so
fusing more of them for the suite's sake is not worth it. The chunk sweep takes 9 s alone and took 155 s in the suite:
what is left there is contention.

## Run 28 - 2026-12-31 10:20

Question: how have full local CI times moved since Run 26, and which new slow tests sit in the tail?

Command: `/usr/bin/time -f "wall %e s" scripts/local_ci.sh --lint --tests --cuda --bindings --size --sweep` at
`3807d03b1`, then `scripts/housekeeping.sh --slow-tests ci.log`.

Finding:
- Full combined run wall: `841.09 s` (CPU, CUDA, and the `3m 59s` `--size` bundle build ran concurrently).
- CPU suite (`default`): `4,714` tests, wall `301.66 s`, test time `2,357.9 s`. Slowest:
  `batches_tiny::a_request_is_answered_beside_others_as_alone` (`135.7 s`),
  `op_matrix::cpu_quantized_op_matrix_matches_its_gap_list` (`109.8 s`),
  `op_matrix::exact_cpu_quantized_op_matrix_matches_its_gap_list` (`98.0 s`),
  `fish_s2_tiny::it_is_detected_and_speaks_through_the_engine` (`62.6 s`),
  `image_sizes_tiny` (`204.3 s` across 9 tests).
- CUDA suite (`cuda`): `4,514` tests, wall `530.34 s`, test time `4,231.7 s`. Slowest:
  `batches_tiny::a_request_is_answered_beside_others_as_alone_on_cuda` (`204.6 s`),
  `lfm2_audio_reply_tiny::a_reply_read_again_keeps_its_frames` (`187.6 s`),
  `chunks_tiny` (`127.4 s` + `122.9 s`),
  `fish_s2_tiny::each_part_and_the_whole_match_llama_cpp` (`94.6 s`),
  `image_sizes_tiny` (`334.1 s` across 4 tests), `published_tiny` (`387.0 s` across 117 tests).

Change (PR #1991, merged at `8a32caa8d`):
- Sharded `batches_tiny` into 2 shards each for CPU (`6.38 s` / `6.33 s` alone) and CUDA (`80.70 s` / `78.74 s` alone)
  using `assert_no_new_faults_shard`, matching `chunks_tiny`, and updated `scripts/local_ci.sh` `CPU_ONLY` to skip the
  sharded CPU tests and CPU-only `fish_s2_tiny::it_is_detected_and_speaks_through_the_engine` in the CUDA suite.
- Added `lfm2_audio_reply_tiny`, `lfm2_audio_mimi_tiny`, `fish_s2_tiny`, `chatterbox_tiny`, and `model_matrix::speech`
  to `priority = 50` in `.config/nextest.toml` (`default` and `cuda` profiles).
- Capped `MemoryGpuConfig::ContextSize(toks)` KV blocks to `toks.div_ceil(block_size) + 1` in
  `inference-nn/src/paged_attention/mod.rs` (instead of rounding up to 1 MiB of blocks), letting
  `lfm2_audio_reply_tiny::a_reply_read_again_keeps_its_frames` trigger preemption with `CROWD = 4` (`CROWD_SEEDS = 2`)
  instead of `26` (`128.3 s -> 25.4 s` alone on CUDA), and batched `place_frames` embeddings in `lfm2_audio`.
- Fixed `scripts/local_ci.sh` `--size` toolkit detection to honor `NVCC`/`CUDA_HOME` from `~/.cargo/config.toml`
  `[env]` before falling back to `PATH` (which had CUDA 12.8 while cargo built with CUDA 13.5).

Post-round full CI (`--lint --tests --cuda --bindings --size --sweep`, including a full `--size` bundle rebuild):
- Total wall: `841.09 s -> 645.72 s` (`-195.37 s`, `-23.2%`).
- Longest single CUDA test: `228.1 s -> 140.7 s` (`chunks_tiny_0`). `lfm2_audio_reply_tiny::a_reply_read_again_keeps_its_frames`
  dropped out of the top-15 slowest tests in both CPU and CUDA suites.

## Run 29 - 2026-12-31 14:15

Question: how much further do sharding `chunks_tiny`, splitting CPU `op_matrix` / speech `assert_replies`, and
reorganizing `published_tiny` + `small_vlm_tiny` into family `concurrent_cases` modules reduce full local CI wall?

Changes (PRs #1995, #1996, and VRAM-budget tuning):
- 4-sharded `chunks_tiny` on CUDA (`140.7 s -> 68.6 s` longest shard under full-suite load), split CPU and exact-CPU
  `op_matrix` into `plain` vs `paged + loaders`, split `lfm2_audio_reply_tiny`/`lfm2_audio_mimi_tiny`/`lfm3_speech_tiny`
  `assert_replies` into CPU vs `_on_cuda` with `CPU_ONLY` skips, and trimmed redundant repeats in `fish_s2_tiny` and
  `chatterbox_tiny` (PR #1995).
- Split `small_vlm_tiny.rs` (56 tests) and `published_tiny.rs` (122 tests) into family submodules under
  `small_vlm_tiny/` and `published_tiny/` using `concurrent_cases` (`167 -> 14` CUDA processes; solo CUDA sum
  `681.6 s -> 376.0 s`, `-44.8%`) (PR #1996).
- Raised per-case VRAM budgets in `small_vlm_tiny/` (`768` MiB standard, `1024` MiB drafting/MTP) and `published_tiny/`
  (`512`/`768` MiB standard, `1024` MiB drafting/MTP) so each process runs 4-8 concurrent tasks instead of 10-16,
  eliminating a transient CUDA OOM in `small_vlm_tiny::qwen::concurrent_cases` (`dots3_note_drafts_change_no_answer`)
  and reducing host thread contention under full-suite overlap (`625.91 s -> 572.87 s`).

Command: `/usr/bin/time -f "wall %e s" scripts/local_ci.sh --lint --tests --cuda --bindings --size --sweep` (including
a full `2m 46s` `--size` bundle rebuild), then `scripts/housekeeping.sh --slow-tests`.

Finding:
- Full combined run wall: **`572.87 s`** (`-268.22 s`, `-31.9%` from Run 28's `841.09 s` baseline; `-72.85 s` from
  Run 28's `645.72 s` mid-round run).
- CPU suite (`default`): `4,564` tests, wall `308.6 s`, test time `2,409.9 s`, longest test `89.0 s`
  (`op_matrix::cpu_quantized_op_matrix_matches_its_gap_list`, down from `135.7 s`).
- CUDA suite (`cuda`): `4,363` tests, wall `497.1 s` (down from `530.3 s`), test time `3,964.5 s` (down from
  `4,231.7 s`), longest test `112.4 s` (`fish_s2_tiny::each_part_and_the_whole_match_llama_cpp`, down from `204.6 s`).
- Neither `published_tiny` nor `small_vlm_tiny` appears in the top-15 slowest CUDA modules anymore.
- Bundle size (`--size`): `159.74 MiB` (`-0.42 MiB` vs baseline, `.text -0.43 MiB`).

## Run 30 - 2026-12-31 15:40

Question: on a dual-GPU host (RTX 5080 `sm_120` + RTX 3090 `sm_86`, both built via `CUDA_COMPUTE_CAP=86,120`),
how much does hash-partitioning the CUDA suite across both cards save?

Change (`scripts/local_ci.sh`):
- When more than one CUDA GPU is visible (via `CUDA_VISIBLE_DEVICES` or `nvidia-smi`), launch one nextest process per
  GPU with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<id> --partition hash:<i>/<N>` and `half_cpus / N`
  threads each, instead of running the entire CUDA suite on GPU 0.
- Added `tensor_parallel_tiny::` and `eagle3_tiny::a_drafter_drafts_for_a_target_split_across_two_gpus` to `ALONE` so
  multi-GPU tests still run with all GPUs visible after the partitioned passes finish.

Command: `/usr/bin/time -f "wall %e s" scripts/local_ci.sh --lint --tests --cuda --bindings --size --sweep`.

Finding:
- Full combined run wall: **`464.65 s`** (`7m 45s`) — `-108.22 s` (`-18.9%`) vs Run 29's `572.87 s` single-GPU run,
  and `-376.44 s` (`-44.8%`) vs Run 28's `841.09 s` baseline.
- CUDA suite wall: `497.15 s -> 314.56 s` (`-182.59 s`, `-36.7%`). GPU 0 (`314.56 s`, `2,129` tests) and GPU 1
  (`312.92 s`, `2,233` tests) balanced within `1.6 s`.
- CPU suite wall: `308.61 s -> 282.99 s` (`4,563` tests, `-25.62 s`). Alone suite: `8.19 s` (`5` tests).


