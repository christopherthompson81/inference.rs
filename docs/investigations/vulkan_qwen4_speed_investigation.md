# Vulkan Qwen4 decode speed

Each run is dated by the commit that recorded it (the times first written were estimates, many later than the
commit itself); runs a commit recorded together share its time.

Issue #1139: Qwen4-35B-A3B (unsloth UD-IQ4_XS, resident) on Vulkan decodes at ~65 tok/s on the 3090, CUDA at
114-124. Earlier work and the per-kernel comparison: `vulkan_expert_offload_investigation.md` Runs 8-15.

## Run 1 - 2026-12-06 23:07 (committed)

Question: on today's master, where does a Vulkan decode token go, host or GPU?

Setup: `scratchpad/vk/serve.sh` (`--vulkan`, `--pa-context-len 8192`, port 9931), `dec_long.py` (greedy completion,
`ignore_eos`). Dev build (`scripts/build_cli.sh cuda,vulkan`, master 34833c649).
```
decode: 64 tokens 52.0, 400 tokens 65.9 / 67.0, 1500 tokens 67.3 tok/s
```

Host, flat `perf` profile (`cpu-clock:u`; call stacks are refused at `perf_event_paranoid` 2, and attaching to a
running process at `ptrace_scope` 1, so the server runs under perf with sampling switched on through a control FIFO),
5 s of decode started ~6 s after the server was ready:
```
thread 772352 (recording)  3,233 samples (65% busy): our code 1,576, libnvidia-glcore 1,376, libc 253
thread 772133 (main)       4,882 samples (all busy): libnvidia-gpucomp 4,424 (the shader compiler), glvkspirv 235
[vkrt] Analysis            2,686 samples: libc 1,181, vdso 1,085, glcore 420
```
The main thread compiling was a post-load effect: per-thread CPU from /proc over a 600-token decode started 10 s
after an idle wait shows no compiler: recording 6.36 s, `[vkrt] Analysis` 4.78 s, main 0.53 s (10.2 s decode).
So the driver compiles for a while after the server is ready, and decodes started at once overlap it: an A/B must
idle first.

GPU, Nsight Systems (`--trace=vulkan --vulkan-gpu-workload=individual`, 4 s of decode 40 s in; 59 tok/s traced):
```
GPU busy 2.484 s of 3.828 s (64.9%): ~11 ms a token
idle gaps 57,612 (~240 a token), median 14.7 us, p90 48.3 us; over 5 us: 1,311 ms
vkQueueSubmit 41,528 (~173 a token, 5.5 us each), vkBeginCommandBuffer 41,527, vkWaitForFences 4,790 (312 ms)
```
Host-bound: the GPU drains each batch before the next is submitted. ~173 submits a token against ~36 at 64
dispatches a batch: most go out at `DISPATCHES_WHEN_IDLE` (8), the GPU having nothing queued. GPU work itself is
~11 ms a token (CUDA's whole token 7.9 ms), so both halves matter: the host alone holds the token at ~15 ms where the
GPU could do ~11 (~90 tok/s).

The dev build keeps debug assertions and overflow checks (CUDA decode replays a graph, so it barely pays them;
Vulkan records every token). A release-profile build would need another target dir.

Next: the submit policy (fewer, larger batches cost the host less per dispatch), then the host's own cost.

## Run 2 - 2026-12-06 23:07 (committed)

Question: does the submit policy move decode? Temporary env overrides of `DISPATCHES_PER_SUBMIT` and
`DISPATCHES_WHEN_IDLE`, fresh server each, 30 s idle, 64-token warm-up, two 400-token decodes, two rounds alternated:
```
per 64 idle 8 (master):  68.6 72.4 | 58.9 66.8
per 64 idle 4:           65.2 70.5 | 58.7 67.5
per 64 idle 16:          62.0 68.6 | 60.4 65.8
per 64 idle 32:          59.1 67.3 | 59.1 68.7
per 128 idle 16:         60.7 67.5 | 62.3 67.4
```
No setting beats master; the spread is run-to-run noise. Not a lever. Each pair's first decode reads lower than its
second: warm-up is longer than 30 s + 64 tokens, so later A/Bs warm up longer.

## Run 3 - 2026-12-06 23:07 (committed)

Question: how much of the host's time is the dev build's checks? `[profile.dev.package.*]` with `debug-assertions`
and `overflow-checks` off for `inference-vulkan` and `inference-tensor` (temporary, same target dir), against master;
fresh server each, 30 s idle, 400-token warm-up, two 400-token decodes, three rounds alternated:
```
master:            65.7 63.2 | 64.8 65.7 | 66.5 66.3   mean 65.4 tok/s
checks off:        67.7 63.1 | 70.8 62.5 | 66.9 62.4   mean 65.6 tok/s
```
No difference: the checks are not where the host's time goes, and dev-build Vulkan numbers stand against CUDA's.
With submit policy (Run 2) and the checks out, the host's ~10 ms a token is the per-op work itself (our tensor ops
and recording, ~5 ms; the driver's recording, ~4.5 ms over ~2,300 dispatches), which only replaying a recorded
decode step removes.

## Run 4 - 2026-12-06 23:07 (committed)

Question: what does a captured decode step trip over? Capture and replay landed in `inference-vulkan` (a stream keeps
its batches unsubmitted; a GPU wait, another stream's unfinished work or a host upload fails the capture;
`INFERENCE_VULKAN_CAPTURE_TRACE` prints each with its backtrace). A temporary probe captured each one-token decode step
of Qwen4 and replayed it at once.

The capture failed on host round trips that eager decode pays every token too. A temporary count of `synchronize`
calls over 300 tokens: 3,600, 12 a token, each draining the GPU:
```
~10 a token  QSA's pooling: `cells.to_dtype(I64)`, no Vulkan u32 -> i64 cast, so a CPU round trip each QSA layer
~1           `qsa_decode_plan`: a custom op with no Vulkan kernel, run on the CPU over read-back tables
1            GDN's `scatter_conv_state`: the slot indices read back (`to_vec1`)
1            the sampled token (needed)
+ the RoPE positions' u32 -> f32 cast in `compute_text_cos_sin`, on the CPU
```
Fixed with kernels: `widen_u32` (u32 to f32 or i64), `qsa_decode_plan.comp` (the CPU's plan exactly), `copy_rows`
(state rows to device-named slots, which the hybrid cache's scatters now take on Vulkan, host indices or not).
Syncs: 300 over 300 tokens. Greedy text unchanged. Alternated, fresh server, 30 s idle, 400-token warm-up, three
rounds:
```
master:       63.9 57.6 | 66.5 60.4 | 61.4 60.2   mean 61.7 tok/s
syncs fixed:  76.7 75.5 | 78.6 80.0 | 76.4 79.3   mean 77.8 tok/s   (+26%)
```
Still uploaded inside a step (capture-blocking, cheap in eager): the RoPE positions (`text_positions_tensor`, which
`metadata.rope_positions` replaces as on CUDA), a 0..batch index tensor built in GDN's `causal_conv1d`, the scalar of a `clamp` in the
hyper-connection mix (`binary_op_scalar`), and the PLE rows looked up on the host (8 KB a step; CUDA gathers them in a
host function inside its graph, which Vulkan lacks).

## Run 5 - 2026-12-07 06:23 (committed)

Question: after the syncs (Run 4), how much does the host still hold the token? Same Nsight trace as Run 1 (4 s of
decode 40 s in), with the identity slots memoized, scalar clamps as map ops and PLE's all-ones decode mask skipped:
```
71.8 tok/s traced (~13.9 ms a token)
GPU busy 2.621 s of 3.803 s (68.9%): ~9.6 ms a token (Run 1: ~11 ms)
gaps 27,729 (~100 a token, was ~240), median 35.1 us, p90 63.4 us; vkQueueSubmit 24,022
```
The GPU's own work fell with the drains; the host still leaves it idle ~4 ms a token. A replayed step would bring the
token toward the GPU's ~9.6 ms (~100 tok/s). Replay it is.

## Run 6 - 2026-12-07 06:23 (committed)

Question: does a replayed decode step reach the GPU's ~9.6 ms (Run 5)? Replay driver on `perf/vulkan-decode-replay`,
opt-in (`INFERENCE_VULKAN_REPLAY=1`): the step's inputs (token ids, every metadata tensor, RoPE positions, the hybrid
cache's state slots, PLE's n-gram rows staged on the host) are copied into a capture's buffers, then its command
buffers are submitted again. Paged decode is sized by the block tables' bucketed width, so one capture serves a bucket.

Correctness, greedy 600 tokens against eager from the same binary:
```
Gemma 3 4B Q4_K_M: identical, 1 capture (786 dispatches)
Qwen4-35B-A3B UD-IQ4_XS: identical, 1 capture (2,178 dispatches), no uploads under INFERENCE_VULKAN_CAPTURE_TRACE
```
First Gemma 3 replay degenerated after a few tokens: an i64 `slice_set` (the slot mappings) had no device copy, so it
went through the host and swapped the tensor's storage instead of writing the captured buffer; every replay wrote K/V
to the capture's slot. 8-byte copies now run as two words (`vulkan_copies_i64_in_place` replays a capture to check).
Eager Qwen4 text differs from Run 5's reference from byte 135: the table-width sizing changes paged decode's chunking.

Speed, `ab.sh` (alternated servers, 30 s idle, 400 tokens twice):
```
round 1 eager: 77.0 75.9   replay: 72.6 69.9
round 2 eager: 70.9 71.3   replay: 59.1 64.0
round 3 eager: 76.1 76.2   replay: 60.7 56.3
```
Replay is slower. Gemma 3 too gains nothing (eager 110-120, replay 101-118): a replay costs the host ~0.8 ms of a
~9.5 ms step there, so the step is the GPU's.

Nsight on the replayed Qwen4 decode (same window as Run 5; replays show as whole command buffers, not dispatches):
GPU busy 3.377 s of 3.836 s (88.0%), ~12.7 ms of GPU a token at 69.4 tok/s. The eager decode's own count, from the
Vulkan profiler (`INFERENCE_VULKAN_PROFILE=1`, timestamps around every dispatch), 5 s of decode:
```
2,198 dispatches a token (Nsight's individual workloads in Run 5 listed ~1,850), 13.25 ms of GPU a token
  mat_vec_exact_q8_0      165/tok 1.403 ms    hyper            455/tok 1.146 ms   (2.5 us each)
  mat_vecs_q5_k            61/tok 1.229 ms    quantize_q8_1    287/tok 0.737 ms   (2.6 us each)
  moe_mat_vecs_iq4_xs      41/tok 1.016 ms    copy_b32         211/tok 0.374 ms   (1.8 us each)
  mat_vecs_q8_0           133/tok 0.886 ms    map_f32          126/tok 0.233 ms   (1.9 us each)
  moe_mat_vecs_q4_k        41/tok 0.866 ms    gdn_recurrence    31/tok 0.609 ms
  mat_vecs_short_q6_k      82/tok 0.851 ms    paged_decode_stream_f16 10/tok 0.491 ms
```
Run 5's 68.9% busy undercounted: its trace missed ~350 dispatches a token and the stalls between dispatches inside a
command buffer. Eager decode is close to GPU-bound already (~13 ms of GPU in a ~13.3 ms token), so replay has nothing
to recover on the 3090, and it serializes the host's input copies ahead of the GPU, where eager overlapped recording
with execution.

Next: the GPU's work. ~1,080 of the 2,198 dispatches are tiny (hyper-connection ops, activation quantizes, copies,
elementwise maps; ~2.5 ms a token), each paying a barrier; fusing them is the lever. Replay stays opt-in for later
kernels and hosts where recording is the cost (an iGPU's CPU).

## Run 7 - 2026-12-07 09:29 (committed)

Question: how much of a token do the barriers cost? Every command was followed by a full memory barrier. A throwaway
build skipping the compute-to-compute ones (output wrong, decode length fixed by `ignore_eos`), `ab.sh 2`:
```
round 1 base: 78.5 78.0   no barriers: 101.5 116.6
round 2 base: 77.2 78.2   no barriers: 126.8 131.3
```
The barriers hold ~40% of the token. Dispatches now take one only where they depend on the work since the last
(`Hazards`: reading or writing a buffer written since, or writing one read since, from each pipeline's SPIR-V
write mask). Greedy 600 tokens identical on Gemma 3 4B and Qwen4. `ab.sh 3`:
```
round 1 master: 74.8 73.4   hazards: 82.8 81.9
round 2 master: 77.7 74.2   hazards: 79.3 82.8
round 3 master: 73.7 73.8   hazards: 75.5 78.9
```
~+7%. Counted (temporary counters, 5 s of decode): 1,752 barriers a token of 2,198 dispatches, and of those 98% are
read-after-write (the dispatch reads what the one before wrote), 2% write-after-read. The step is one long chain;
what removes its barriers is fewer links: fused kernels.

## Run 8 - 2026-12-07 09:40 (committed)

Question: what do the activation quantizes cost as their own links? One decode step's kernel sequence (labels, one
token) has 281 `quantize_q8_1` dispatches; what each follows:
```
hyper 111 (Mix 80, ScaledSilu 30)   map_f32 50 (MoE SiLU*mul 40, attention sigmoid gate 10)
moe_router 40   glu_mat_vecs_q8_0 40   gated_rmsnorm 30   paged_rows_write 10
```
The quantize after `moe_router` re-quantizes the MoE input, the hyper Mix's output. The fused GDN `gated_rmsnorm_q8`
existed but was gated on rows <= 8 (a matvec's row limit), and Qwen4's norm counts each of its 32 heads as a row.
Change: a Q8 build of the map shader (any GLU and relu^2, replacing `relu2_q8`) and of the hyper shader (Mix and
ScaledSilu) writes the output's int8 blocks beside it and caches them for the matvec; the gated norm takes its fused
build up to 64K values.

A first check compared against a `cuda,vulkan` build with a `vulkan`-only one: Qwen4's text moved at byte 139, with
every fusion switched off as well. Building both with `cuda,vulkan` (the earlier runs' features), greedy 600 tokens are
identical on Gemma 3 4B and Qwen4. Dispatches a captured step: 2,178 -> 1,937. `ab.sh 3`:
```
round 1 hazards: 81.2 83.3   fused: 81.4 83.8
round 2 hazards: 78.5 81.3   fused: 80.9 85.2
round 3 hazards: 79.2 81.1   fused: 79.4 82.7
```
~+1.8% for 241 fewer dispatches, under the ~2.7 us a link Run 7 implied. The fused kernels take 4 values a thread, so a
2,048-wide Mix runs 2 workgroups where it ran 8.

Follow-up: a thread a value instead (the block's max and sum over 32 threads). Through 32-lane subgroup clusters (3090
only, as a probe), text identical, `ab.sh 3` against the 4-value build: 79.3 vs 83.3 average (+5%). The kept version
reduces through shared memory, so any subgroup width runs it (`q8_lanes.glsl`); identical text on both models,
`ab.sh 3`:
```
round 1 hazards: 67.5 70.0   shared: 79.4 79.5   subgroup: 77.9 75.5
round 2 hazards: 79.7 82.0   shared: 83.2 84.6   subgroup: 78.6 79.2
round 3 hazards: 78.3 79.0   shared: 79.5 82.5   subgroup: 79.5 81.4
```
Shared memory is no slower than the subgroup probe. Against the barrier change: +2% leaving out the low first round
(79.8 vs 81.5), +7% with it; the bench drifts several tok/s between runs (the subgroup build's 83.3 above is 78.7 here).
Left on the quantize list: the shared expert's GLU matvec output (40 a token, the int8 blocks would need a block of 32
outputs within one workgroup) and the indexer's row writes (10).


## Run 9 - 2026-12-07 10:54 (committed)

Question: what quantizes are left after Run 8, and does the last one fold? The kernel sequence of a decode step
(temporary per-dispatch trace) now has 40 `quantize_q8_1`, all after `glu_mat_vecs_q8_0` (the shared expert, read by
its down projection). The 10 after the full-attention layers' row writes are gone: their matvecs read the hyper Mix's
output, which Run 8's fusion now caches.

The GLU's outputs come 4 rows a workgroup and a block is 32, so no one workgroup holds a block. In a Q8_0 GLU build
(`Q8_OUT` in `mat_vec_main.glsl`) each workgroup bumps its block's counter after writing its rows, and the 8th to
arrive quantizes the block with `quantize_q8_1`'s arithmetic and resets the counter (one counter buffer a stream,
zeroed when made, so captures replay). Greedy 600 tokens identical on Gemma 3 4B and Qwen4; a captured step 1,937 ->
1,897 dispatches. `ab.sh 3`:
```
round 1 master: 76.0 81.8   fused GLU: 82.5 80.3
round 2 master: 78.2 81.1   fused GLU: 79.5 80.2
round 3 master: 80.3 82.3   fused GLU: 79.8 77.1
```
79.9 vs 80.0: the expected ~1% (40 links) is under the bench's resolution. No separate quantize is left in the step.

## Run 10 - 2026-12-07 11:06 (committed)

Question: what makes a full-attention (QSA) layer ~52 dispatches where a GDN layer runs ~35? A per-dispatch trace with
each dispatch's calling source line (temporary, a backtrace a dispatch), one decode step, one QSA layer:
```
qsa.rs:206  rotation rows (cos | sin | 0), the same for every layer       3 copies
write_kv_cache: force_contiguous of K and V (already contiguous: 1 token, 1 head) 2 copies a write, 3 writes
paged_rows_write a cache: f32 -> f16 convert, then the row write            2 a cache, 6 caches
pool: rope_prefix as tensor ops (cat cos, cat sin, neg, cat, 3 maps, cat)   12
```
Pooling runs every decode step (120 rope_prefix dispatches a token, 30 rotation copies). Changes:
- `rope_prefix` is one `rope` dispatch on Vulkan (the kernel passes the columns past the rotated ones through);
- the rotation rows are made by the step's first QSA layer and shared (`QsaStep::rotation`, kept per device and dtype);
- `write_kv_cache` takes `contiguous()` rather than `force_contiguous()`, copying only a strided input;
- `paged_rows_write` reads f32 rows into a f16/bf16 cache, rounding with `f32_to_half` as `convert_f16` does.

Greedy 600 tokens identical on Gemma 3 4B and Qwen4 (the fused rope too). A captured step 1,937 -> 1,701 dispatches.
`ab.sh 3` against master (#1144):
```
round 1 master: 78.5 81.7   qsa: 84.3 85.5
round 2 master: 79.0 80.4   qsa: 80.6 87.3
round 3 master: 78.8 82.2   qsa: 81.1 82.4
```
~+4% (83.5 vs 80.1), ahead in every round.

## Run 11 - 2026-12-07 16:31 (committed)

Question: where does a decode token's GPU time go after #1147? `INFERENCE_VULKAN_PROFILE` on master (f1bc7a96b),
~386 tokens in 5 s, 4,291 ms of GPU (11.1 ms a token against an 11.9 ms token: GPU-bound). Per token:
```
mat_vecs_short_q6_k 8192x256 (hyper mix-up)        80 calls  1.00 ms  12.6 us each (1.7 MB: ~135 GB/s)
moe_mat_vecs_iq4_xs gate+up                        40        1.00
hyper (fused ops)                                 285        0.87     3.0 us each
mat_vecs_q5_k 8192x2048                            30        0.79
moe_mat_vecs_q4_k down                             40        0.75
mat_vecs_long_q8_0 2048x4096                       40        0.64
mat_vec_exact_q8_0 m=4 k=8192 (hyper inject)       80        0.61     7.6 us each
mat_vec_exact_q8_0 m=256 k=8192 (hyper mix-down)   81        0.56     7.0 us each
mat_vecs_q6_k 248320x2048 (lm head)                 1        0.48     880 GB/s
paged_decode_stream_f16                            10        0.42
```
The hyper-connection reads' three matvecs take 2.2 ms a token at 3-6x their bytes; the generic matvecs run at
800+ GB/s. The exact kernel takes a workgroup a weight row, so the inject's 4 rows are 4 workgroups on 82 SMs.

## Run 12 - 2026-12-07 16:31 (committed)

Change: the inject (4 rows) and the mix-down (256 rows) read the same normed streams, so they go in one exact Q8_0
dispatch: workgroups past the first weight's rows read a second weight binding and write a second output
(`MatVecExact::second`, `BlockWeight::mat_vec_exact_pair`, `inference_quant::unquantized_activation_pair`). No weight
is copied, so none of the ~180 MB the issue estimated for stacking.

Greedy 600 tokens identical to master; a captured step 1,701 -> 1,581 dispatches. `ab.sh 3`:
```
round 1 master: 80.1 83.8   pair: 88.8 90.0
round 2 master: 80.3 78.4   pair: 83.4 90.0
round 3 master: 80.0 83.7   pair: 83.8 86.7
```
81.1 -> 87.1 tok/s (+7.5%), ahead in every round.

## Run 13 - 2026-12-07 16:31 (committed)

Change: the short-row Q6_K matvec (the mix-up, 8192 rows of one 256-value block) gave each of 64 lanes a (row,
sub-block) pair but kept every row's sums in every lane (`ROWS x MAX_M` = 64 accumulators), then reduced 8 x m sums by
subgroup, through shared memory and a barrier, with thread 0 summing serially. Now 8 lanes a row, each over every 8th
32-value block of it, summed by `subgroupClusteredAdd(.., 8)` and written by the row's first lane: 8 accumulators a
lane, no shared memory or barrier.

Greedy 600 tokens identical to the paired build. `ab.sh 3`:
```
round 1 pair: 82.1 90.9   short: 92.4 93.5
round 2 pair: 82.5 87.4   short: 88.3 90.5
round 3 pair: 82.6 88.6   short: 84.3 88.3
```
85.7 -> 89.6 tok/s (+4.5%). Together with Run 12: ~81 -> ~90 tok/s on the 3090 (CUDA 114-124).

## Run 14 - 2026-12-07 17:20 (committed)

Change: the inject weights (`2 sigmoid(inject / streams)`, a `hyper` dispatch over 4 values after each read) fold
into the paired exact matvec's epilogue for its second weight (`ExactSecond::inject_scale`, written as
hyper_main.glsl's INJECT_WEIGHTS so the values match it). The pair now puts the mix-down first and the inject second.

Greedy 600 tokens identical to #1153's build; a captured step 1,581 -> 1,501 dispatches. `ab.sh 3`:
```
round 1 #1153: 86.4 91.9   inject: 95.0 96.4
round 2 #1153: 83.6 89.1   inject: 90.9 93.4
round 3 #1153: 82.4 89.8   inject: 93.6 90.5
```
87.2 -> 93.3 tok/s (+7%), ahead in every round: more than 80 dispatches at ~3 us explain, so the link it removes from
the step's dependency chain cost more than its kernel.

## Run 15 - 2026-12-07 17:20 (committed)

Change (dropped): the mix-up's scaled SiLU (a `hyper_q8` dispatch before it, 80 a token) folded into the short-row
Q6_K matvec, each workgroup making silu(x * scale)'s int8 blocks in shared memory (`mul_mat_vecs_short_q6_k_silu`,
hyper_q8's arithmetic, greedy 600 tokens identical, a step 1,501 -> 1,421 dispatches). With a block a thread (32
serial `exp`s on 8 of 64 threads): 93.85 vs 93.8 tok/s. With 8 lanes a block (clustered max and sum): 93.7 vs 94.4,
within the bench's noise. The 1,024 workgroups each redo the SiLU, which lengthens the matvec about as much as the
removed link saved. Not kept.

## Run 16 - 2026-12-07 17:20 (committed)

Question: the GPU shows idle headroom during decode; is the host's recording the bound again now that a step's GPU
time has shrunk? `ab.sh 3` of the same build eager against `INFERENCE_VULKAN_REPLAY=1` (#1142, no recording a step):
```
round 1 replay: 89.7 87.6
round 2 eager:  92.2 92.9   replay: 87.4 88.4
round 3 eager:  91.7 93.3   replay: 91.7 90.2
```
Replay is slower (~89 vs ~92.5), so recording is not the bound. The idle time is the dependency chain: ~1,400
barrier-separated dispatches, many too small to fill the GPU while they start and drain. What pays is removing links
without lengthening the kernels left (Run 14's +7% for 80 links whose kernel cost little).

## Run 17 - 2026-12-07 18:13 (committed)

Change (dropped): the attention block's write-back (InjectAdd) and the FFN read's group norm in one dispatch
(`hyper_add_norm.comp`, a workgroup a (stream, row)): 40 fewer dispatches a token (1,501 -> 1,461).
- 256 threads, GroupNorm's tree sum: bit-exact with the two dispatches, greedy 600 tokens identical; `ab.sh 3` 92.4
  (#1154) vs 92.3.
- 1,024 threads, a subgroup sum first: the text differs from byte 139 (sum order); 90.6 vs 89.1 in a drifting session.
Not kept. A decode's (stream, row) grid is 4 workgroups, so the fused kernel moves InjectAdd's 32-workgroup work onto
4 and lengthens the chain's link by what it saved. With Run 15, folding small ops pays only where the fused kernel does
not get longer (Run 14's epilogue on an already-wide dispatch).

Next: the routed MoE matvecs run far under the bus. Per token from this session's profile:
```
moe_mat_vecs_iq4_xs  8 x 1024x2048 (gate+up)  40 calls  24.9 us  ~8.9 MB  ~360 GB/s
moe_mat_vecs_q4_k    8 x 2048x512 (down)      40        18.6 us  ~4.7 MB  ~250 GB/s
mat_vecs_q5_k        8192x2048                30        24.8 us  ~11.5 MB ~465 GB/s
```
(~2.5 ms of a ~10.7 ms token; the 3090 reads ~900 GB/s.)

## Run 18 - 2026-12-07 18:13 (committed)

Change: the expert matvec (`moe_mat_vec_main.glsl`, every routed type) had the short-row kernel's old shape: a
32-lane workgroup over 4 rows, lanes striding over (row, block) pairs, so each lane kept all 4 rows x 8 slots of sums
(32 accumulators, 4 conditional adds a dot) and the workgroup reduced them through shared memory, a barrier and thread
0. Now 8 lanes a row, each over every 8th block of it, summed by `subgroupClusteredAdd(.., 8)`: 8 accumulators, one
add a dot, no shared memory or barrier.

The sum order changes, so greedy text differs from #1154's from byte 139 (a near-tie: "As a storm approaches" for "As
a fierce storm approaches"), coherent throughout; the Vulkan suite (decode against prefill and the CPU on the tiny
models) passes. `ab.sh 3`:
```
round 1 #1154: 82.5 92.7   moe: 96.8 100.2
round 2 #1154: 85.0 90.7   moe: 90.6  95.6
round 3 #1154: 87.7 90.4   moe: 88.3  95.6
```
88.2 -> 94.5 tok/s (+7%), ahead in every round; first decodes past 95 tok/s.

## Run 19 - 2026-12-07 18:51 (committed)

Tooling: `vulkan_decode_matvec_bandwidth` (inference-tensor, ignored; `cargo nextest run -p inference-tensor --features
vulkan --run-ignored only --no-capture vulkan_decode_matvec_bandwidth`) times each decode matvec alone at Qwen4's
shapes (expert stacks of random block bytes, 8 experts a call rotated past L2), the best of 5 trials of 400 calls, as GB/s
of weight bytes. On master (#1155):
```
moe iq4_xs 1024x2048 (gate+up)   21.0-23.0 us  ~400 GB/s
moe q4_k 2048x512 (down)         13.0-15.0 us  ~340 GB/s
q5_k 8192x2048                   23.0 us       ~500 GB/s
q5_k 4096x2048                   12.6 us       ~460 GB/s
q8_0 2048x4096 (long, 64 thr)    14.0 us       ~640 GB/s
q8_0 2048x512                     4.5 us       ~245 GB/s
```
Question: is occupancy the limit? The matvecs take 32-thread workgroups, and Ampere keeps 16 workgroups an SM: 16 of
48 warps. Expert matvec shapes (threads x rows, 8 lanes a row unless noted), alternated in one session:
```
32 x 4 (master)   21.0 / 22.2 us   13.0 / 14.2 us
64 x 8            18.3 / 18.4      12.2 / 12.0
128 x 16          18.4 / 18.5      12.0 / 12.0
256 x 32          20.4             12.5
64 x 16 (4 lanes) 24.9             12.0
```
The dense matvecs at 64 threads: q5_k 8192x2048 24.3 vs 23.0 us, the rest level or worse; they stay at 32.

Change: the expert matvec at 64 x 8. Greedy 600 tokens identical (rows a workgroup do not change a row's sum).
`ab.sh 3`, with the dense matvecs at 64 threads as a third build:
```
round 1 #1155: 91.4 97.7   expert 64x8: 99.6  99.9   + dense 64: 100.7  97.8
round 2 #1155: 88.2 97.2   expert 64x8: 96.0 101.3   + dense 64:  96.8 101.6
round 3 #1155: 86.5 94.8   expert 64x8: 95.8 100.3   + dense 64: 101.9  99.9
```
92.6 -> 98.8 tok/s (+6.7%) for the expert change; the dense one adds ~1% (noise) and changes the text, not kept. The
end-to-end gain is larger than the kernel's own (~0.2 ms a token): more resident warps let it overlap its neighbours.

## Run 20 - 2026-12-07 19:13 (committed)

The bench (Run 19) with the smaller decode kernels added, on master (#1156), and a 4-value `hyper` op as the floor:
```
exact q8_0 256+4 x 8192 (pair)          7.6 us   ~300 GB/s
glu q8_0 2 x 512x2048 (shared expert)  10.2 us   ~220 GB/s
router 256 top 8                        9.9 us
hyper 4 values (floor)                  2.5 us
```
Change: the generic matvecs (dense, GLU; not the short-row or expert kernels) take 2 rows a workgroup, not 4: twice the
workgroups for the small matrices. Alternated in the bench (rows 2 / 4 / 1 / 2 / 4):
```
q5_k 8192x2048        21.5 / 23.1 / 23.8 / 22.9 / 22.9 us
q5_k 4096x2048        10.8 / 12.5 / 12.3 / 11.8 / 12.5
q8_0 2048x4096 long   12.4 / 13.8 / 14.6 / 12.8 / 13.9
q8_0 2048x512          3.8 /  4.5 /  4.5 /  3.9 /  4.5
glu q8_0 2 x 512x2048  8.0 / 10.3 /  7.8 /  8.6 / 10.1
```
A row's lanes take its blocks in the same order whatever the rows a workgroup, so greedy 600 tokens are identical.
`ab.sh 3` against #1156: 99.5 -> 101.3 tok/s (+1.8%; ahead in 5 of 6).

Router (not changed): its experts in registers rather than shared memory measured the same (10.2-10.4 us). With one
pick instead of 8 it takes 5.2 us, so a pick costs ~0.7 us: the latency of its two dependent subgroup reductions (max,
then min of the tied indices) behind the last pick. Shortening that needs another selection (one 64-bit (value, index)
reduction a pick, or a threshold select); at most ~0.2 ms a token.

## Run 21 - 2026-12-07 20:55 (committed)

Changes tried and dropped, all measured in the decode bench (Run 19) or end to end against #1157:
- The exact Q8_0 matvec (the hyper reads' pair, ~7.6 us) at other shapes: 4 rows a workgroup sharing their activation
  reads 12.6 us, 2 rows 9.7; 1 row at 512 / 1,024 / 128 / 64 threads 9.0 / 11.2 / ~10 / 16.1. The shipped 1 row x
  256 threads is the fastest; its activation reads were cache hits, and fewer workgroups cost more than they saved.
- The routed experts' weighted sum folded into the gated shared-expert add (`moe_gated_combine.comp`, one thread a
  value, `MoEExperts::vulkan_routed_parts`): greedy 600 tokens identical, a step 1,501 -> 1,461 dispatches, `ab.sh 3`
  100.0 -> 100.6 tok/s (noise).

The inferred "a dependent dispatch costs ~2.5 us of idle GPU" stopped predicting results (Runs 15, 17, this one), so
measured where the time goes instead:
```
nsys --trace=vulkan,osrt, 5 s of decode       GPU busy   submits   gaps (median / p90)   decode under the trace
eager                                         66.3%      55,533    16.3 / 47.4 us        90.5 tok/s
INFERENCE_VULKAN_REPLAY=1                     84.9%      12,062     4.9 / 81.7 us        95.5 tok/s
```
But untraced the order flips (`ab.sh 3`: eager ~102, replay ~97 tok/s): the trace's API interception slows eager
recording, so its busy fraction understates eager. `nvidia-smi dmon -s u` during an untraced 1,500-token decode:
```
eager   103.4 tok/s   SM 90-95% (~94)   memory controller ~42%
replay   97.5 tok/s   SM 83-89% (~87)   memory controller ~39%
```
Finding: eager decode keeps the GPU busy ~94% of the time; what is left is the kernels' efficiency (the memory
controller ~42% busy while they run), not host recording or the count of dispatches. Removing dispatches pays only
where it shortens the GPU's own work. Replay still submits ~25 times a step (not one capture), worth a look only if
the host becomes the bound again (iGPU).

Also seen: `inference-vulkan memory::tests::two_streams_record_at_once` hung once for 12+ minutes inside a full
`--vulkan` run (killed); alone it passes in 0.4 s three times out of three. A pre-existing intermittent deadlock.

## Run 22 - 2026-12-07 20:55 (committed)

Question: why do the matvecs read at ~400-500 GB/s? The block decodes read their weights as 16-bit loads
(`uint16_t w[]`, a 32-bit word as two of them), so a lane's 32 values of IQ4_XS cost 8 loads for 16 bytes of
nibbles, Q4_K 16 for 32 bytes, Q5_K 32 for 64 (nibbles and fifth bits): load instructions, not bytes, bound them.
Those bytes sit aligned in their blocks (136-byte IQ4_XS: 8-byte; 144-byte Q4_K and 176-byte Q5_K: 16-byte).

Change: `wide_words.glsl` aliases the weights' binding as 16- and 8-byte words; `words4(at)` reads four words in one
16-byte load or two 8-byte ones as `at` allows (u16s otherwise, and in the GLU kernels that pick between two
weights). IQ4_XS takes `words4_8`, always the two 8-byte loads: its sub-blocks alternate in 16-byte alignment
between neighbouring lanes, and the branch split the warp (17.9 us with `words4` against 16.6 with `words4_8`).
The bench, master (#1157) -> wide:
```
moe iq4_xs 1024x2048 (gate+up)   18.4 -> 16.6-16.8 us   ~485 -> ~535 GB/s
moe q4_k 2048x512 (down)         12.1 -> 9.9-10.1        ~390 -> ~470
q5_k 8192x2048                   23.0 -> 19.7-20.1       ~500 -> ~580
q5_k 4096x2048                   ~11.3 -> 9.6-10.0       ~470 -> ~590
```
The same bytes reach the same arithmetic, so greedy 600 tokens are identical. `ab.sh 3` against #1157:
```
round 1 master:  95.8 101.5   wide: 103.7 104.0
round 2 master:  99.2 100.5   wide: 103.2 107.7
round 3 master: 104.1 103.9   wide: 104.3  99.1
```
100.8 -> 103.7 tok/s (+2.9%), the kernels' own ~0.28 ms a token. Q8_0 (34-byte blocks) and Q6_K (210) are not
4-byte aligned in their blocks and keep the u16 reads.

## Run 23 - 2026-12-07 21:01 (committed)

Q8_0 (dropped): its 34-byte blocks put the values at byte 34b + 2, 4-byte aligned only for odd b, so a lane read the
block's 9 aligned words and shifted an even block's values into place by select (9 loads where it took 33, no
branch). Bench: long Q8_0 2048x4096 13.2 us against master's 12.4-12.8, 2048x512 3.7 against 3.8-3.9: Q8_0's decode
is not load-bound (one disturbed run read 22.5 us). Not kept.

The shared expert's GLU (2 x 512x2048 Q8_0, 40 a token) also writes its output's int8 blocks for the down matvec:
each workgroup bumps its block's counter and the last of a block's 16 quantizes it (Run 9). Without that epilogue the
GLU takes 5.4 us against 8.4: the epilogue cost more than the quantize dispatch it saves, as the last workgroup's
thread 0 quantized its block alone, reading the 32 values twice from global memory. Change: where the workgroup is
one subgroup of a block's width (32 lanes, NVIDIA and AMD), a value a lane: a subgroup max, the rounding, a subgroup
sum, and a clustered OR packing each word (same arithmetic, max and integer sum order-free; narrower subgroups keep
the thread-a-block loop). 8.4 -> 7.2 us. Greedy 600 tokens identical; `ab.sh 3` 102.8 vs 102.9 tok/s (~0.05 ms a
token, under the bench's resolution). The rest of the gap to 5.4 us is the counter's atomic and barriers.

## Run 24 - 2026-12-07 21:31 (committed)

Prefill. A 12K-token prompt (`prefill.py`, three distinct ~12K chunks of wiki_b, `max_tokens 1`): #1157 ~1,330 tok/s,
#1158 (wide loads) ~1,410, against CUDA's ~3,600 (#1139). `INFERENCE_VULKAN_PROFILE` over a 5 s window of it:
```
qsa_gather                2,156 dispatches   1,520 ms   ~33%
gdn_recurrence               51             611 ms   ~13%   (~12 ms a call)
paged_decode_stream_f16   1,078             440 ms   ~10%   (attention over the gathered cells)
MoE and dense matmuls                     ~1,000 ms   ~22%
```
Vulkan had no masked QSA prompt attention (`qsa.rs`: "Vulkan has no masked path"), so past QSA's dense length (2,051)
every prompt chunk gathered each row's kept cells into a compact cache, 64 rows a slice. CUDA does that only past 16
budgets (32K keys); within them it attends over the cache in place through a per-row mask.

Change: the paged prefill kernels (scalar, matrix-core and wide mains, so every build) take each row's kept positions
as bits (binding 5, `keep_words` and `keep_off`; 0 words for none). `qsa_keep_bits` turns `qsa_select_cells`' cells
into those bits (a fill, then an `atomicOr` a slot). On Vulkan a prompt chunk within 16 budgets takes them, a slice of
`QSA_QUERY_SLICE` rows at a time, each sequence's real rows through `paged_prefill` with its context cut at the
slice's last row; past 16 budgets it still gathers, as on CUDA.

Checks: `vulkan_masked_paged_prefill_scores_each_row_over_its_kept_positions` and its matrix-core twin (head 256, 16
heads over 2, a third of the positions kept, against a CPU softmax over each row's kept positions);
`flash_next_vulkan_masked_and_gathered_prefill_score_as_decode` (tiny QSA model on Vulkan: a 100-token prompt takes
the masked path, a 300-token one the gathered, each scoring its greedy decode's tokens within 0.02; a temporary panic
confirmed it reaches the masked branch). On Qwen4, the `perplexity` example on Vulkan, `--llama-cpp-ctx 12288` (the
second 6,144 tokens each given all before): gathered (master) PPL 7.3477, masked 7.3410. A greedy 64-token
continuation of a 12K prompt parts from master's after a few words (f16 Q, K and P on the matrix cores against the
gathered decode kernel's f32), both coherent.

Prefill, alternated builds: master 1,362 / 1,368 / 1,376 and 1,414 / 1,408 / 1,400 tok/s; masked 1,760 / 1,791 /
1,642 and 1,751 / 1,790 / 1,641: ~1,390 -> ~1,730 tok/s (+24%). Next: `gdn_recurrence` (~12 ms a call).

## Run 25 - 2026-12-07 22:11 (committed)

With the masked prefill (Run 24) the 12K prefill's profile has the masked attention on top
(`paged_prefill_cm_wide_f16` ~1.5 s of a 5 s window: each row's tiles span the whole context under its mask) and
`gdn_recurrence` next (~0.5-0.6 s). The recurrence walked a chunk's tokens in one 128-thread workgroup a value head,
a thread a state column holding all 128 of its rows: each token two 128-term dot products in sequence, three
workgroup barriers, and its q, k, v and gates loaded from memory only when the token began. 32 workgroups, so most
SMs idle; the token chain's latency is the cost.

Change: 4 lanes a column, each holding 32 of its rows (the dot products a quarter as long, summed by a 4-lane
clustered add), 8 columns a 32-thread workgroup (16x the workgroups; each norms the token's q and k itself), the
normed q and k double-buffered in shared memory (one barrier a token), and the next token's loads issued while this
one computes. The bench (`vulkan_decode_matvec_bandwidth`, Qwen4's 16 key heads over 32 value heads of 128),
alternated with the old kernel:
```
                    old        lanes + prefetch    8 lanes a column (dropped)
4,096-token chunk   9.94 ms    6.88 ms (-31%)      7.26-7.30
1 token (decode)    7.6-7.9    6.1-6.3 (-20%)      7.7
```
(4 lanes without the prefetch measured ~16% in the profile, too noisy a window to pin.) The sums take another order,
so greedy text differs from master; `vulkan_gdn_recurrence_matches_the_cpu` and the pool-row test pass.
12K prefill, three alternated rounds (each round's first prompt, slower after a load, left out): master ~1,640,
GDN ~1,820 tok/s (+11%). Decode `ab.sh 2`: 99.9 -> 102.7 tok/s. One master round's prompt returned HTTP 500 and its
log was overwritten by the next round; three more rounds with a log each showed none.

## Run 26 - 2026-12-07 23:05 (committed)

Tile skipping in the masked prefill (dropped before building): a temporary count over a real 12K prefill's
selections (1,230 slices past 8K keys) found a workgroup's 16 consecutive rows touching a median 93% of 32-position
tiles (min 70%, max 100%): their selections spread over the whole context, so the masked attention costs what dense
attention does, as CUDA's does.

Contrast with CUDA, same build (#1162) and model (UD-IQ4_XS), CUDA by nsys (`--cuda-graph-trace=node`), Vulkan by its
profiler (its per-dispatch times include queue gaps, so small kernels read high). Rates: decode CUDA 130.1-130.4,
Vulkan ~102 tok/s (78%); 12K prefill CUDA ~3,710, Vulkan ~1,800 tok/s (49%).
```
decode, ms a token                         CUDA   Vulkan
matmul-class (quantize, experts, dense,    5.55   5.44
  lm head, exact hyper reads)
attention + QSA + cache writes             0.27   0.79
hyper-connection ops                       0.56   1.05
router                                     0.25   0.65
GDN                                        0.35   0.47
other                                      0.70   0.48
total kernel time                          7.67   8.87     (wall: CUDA ~7.7, Vulkan ~9.8)

prefill, ms per 1K tokens                  CUDA   Vulkan
all matmuls (experts, dense, quantize)    140.6  182.1
attention (flash_attn_ext / masked         28.3  191.6     (paged_prefill_cm_wide_f16 186.6 vs flash_attn_ext 24.7)
  paged_prefill_cm_wide_f16)
GDN                                        28.3   76.0     (CUDA: chunked scan; Vulkan: serial recurrence)
hyper-connection ops                       17.0   22.0
router                                      3.7    7.8
other                                      38.4   11.7
total kernel time                         256.4  491.3
```
Decode's matmuls are at parity; its gap is small kernels (~1.2 ms) and idle GPU time (~0.9 ms; CUDA replays a
graph). Prefill's gap (235 ms per 1K tokens) is ~70% the attention kernel, 7.6x CUDA's flash attention on the same
masked dense work, ~20% GDN (no chunked scan), ~18% matmuls. Next: the prefill attention kernel.

## Run 27 - 2026-12-07 23:05 (committed)

Prompt attention on NV_cooperative_matrix2 (`paged_prefill_cm2.comp`, f16 caches and 256-wide heads; the KHR builds
stay for the rest and for devices without cm2). The KHR kernel's structure was the cost: 16x16 subgroup tiles, so
a 256-wide head split across two subgroups summed through shared memory, row max and sum by shuffles, accumulators
rescaled through shared memory, and 16-position key tiles (shared memory full). Bounding it by removing parts was
confounded (without the rescale, f16 P overflowed and inf/NaN arithmetic made it 2.5x slower); staging alone was ~8%.

The cm2 kernel: a workgroup's (row, head) pairs of one kv head in workgroup-scope matrices: Q (scaled, f16) loaded
once, then per 32-position tile S = Q K^T, causal/window/kept-bit masking a per-element op, the row max by
`coopMatReduceNV`, P = exp(S - M) (masked entries zeroed), the row sum as P times ones, O rescaled by the smeared
exp(M_old - M) and O += P V, all in registers; K and V stage through shared memory (the paged layout), Q through the
same memory first. It writes the same partials (max, sum, unnormalized output) as the KHR kernels, so the dispatch,
splits and `paged_decode_reduce` are shared. Attention bench (256 rows x 12,288 positions, 16 heads over 2):
```
KHR wide kernel (master)                         8.27-8.29 ms   6.2 TFLOPS
cm2, 32 pairs a workgroup, scalar staging        4.52           11.3
cm2, 64 pairs                                    3.21           15.9
cm2, 64 pairs, 256 threads (dropped)             3.42           14.9
cm2, 64 pairs, f16vec4 staging stores            2.95           17.3
shared-memory padding K+0 (dropped)              3.21           15.9    (+8 for K and V kept; +16 no better)
```
12K prefill, two alternated rounds (first prompt of each left out): master ~1,770 -> cm2 ~2,270 tok/s (+28%; CUDA
~3,710, now 61%). Tests: the prefill suite (matrix-core and masked cases, head 256 f16 included, windows too) and
the tiny QSA model test pass. Perplexity over a 12,288-token window (`--llama-cpp-ctx 12288`): CUDA 7.2998, Vulkan
master 7.3410, cm2 7.3537 (+0.17% from master; CUDA's flash attention also takes f16 Q, scaled first, and f16 P).
The backends' ~0.6% difference before this change is its own question.

## Run 28 - 2026-12-08 07:36 (committed)

GDN prefill in chunks, a port of CUDA's `gdn_chunked.cu` (the WY form: within a 64-token chunk A_tj = beta_t
exp(G_t - G_j) k_t.k_j, T = (I + A)^-1, W = T (beta exp(G) k), U = T (beta v), Delta = U - W S0, y = exp(G) (q S0) +
M Delta, S = exp(G_L) S0 + (exp(G_L - G_t) k_t)^T Delta), for calls of 64+ tokens with 128-wide heads
(`GDN_CHUNKED_MIN_SEQ`; decode and verify keep the token scan):
- `gdn_chunk_inputs.comp`: gdn_recurrence.comp's prologue for every token at once (L2-normed q, scaled, and k; v; the
  log decay g and beta), as (row, token, 128);
- `gdn_chunk_prepare.comp`: each chunk's W^T, Q^T, U, M^T and G, a workgroup a (chunk, row). CUDA's needs 52 KB of
  shared memory; Vulkan's limit is 48, so K and Q stage a quarter of the head at a time (34 KB);
- `gdn_chunk_scan.comp`: a (value tile, row) workgroup walks the row's chunks in order, the state tile in shared
  memory, in gdn_recurrence.comp's key-major state and (sequence, token, v_heads, head_v) output layouts.
`vulkan_gdn_recurrence_matches_the_cpu` takes 150 tokens too (two chunks and a part, both head layouts): within 1e-4.

Bench (Qwen4's shape, a 4,096-token call): token scan 6.88 ms -> chunked 3.91 -> 3.42 with the scan's state and
Delta tiles as float arrays (vec4 tiles read a component by index). Profile split of the first version: scan 3.2 ms,
prepare 1.18, inputs 0.66 a call (CUDA: 0.85, 0.41, 0.31); the scan is still ~3x CUDA's, a later look.
12K prefill against master (#1163), two alternated rounds: ~2,212 -> ~2,319 tok/s (+5%; one master prompt at 1,918
left out). (A first round compared against a stale local master without #1163: rebuilt against the merged one.)

## Run 29 - 2026-12-08 08:34 (committed)

The "scan ~3x CUDA" of Run 28 was a misread: CUDA's 12K prefill (`cu_pf.sqlite`) calls GDN on 2,048 tokens (prepare's
grid 32 chunks), the Vulkan bench on 4,096. Per 64-token chunk: scan 26.7 us CUDA vs ~28 Vulkan, prepare 14 vs ~16,
inputs 191 vs 116 us a 1K tokens. GDN's chunked kernels are at parity; nothing left there.

New bench `vulkan_gdn_prompt_speed` (inference-nn, ignored; 6 s so INFERENCE_VULKAN_PROFILE prints its split): best
3.41-3.48 ms a 4,096-token call; scan 1.85, prepare 1.02, inputs 0.47 ms. New diagnostic `print_pipeline_statistics`
(inference-vulkan, ignored; INFERENCE_VULKAN_STATS_SHADER=<shader stem>) prints the driver's
VK_KHR_pipeline_executable_properties statistics: the scan 119 registers, 29,184 B shared (CUDA's build: 155, 29,184:
same occupancy). NVIDIA's driver exposes no internal representations (no SASS). Scan probes, all dropped:
- vec2 state/Delta tiles and accumulators, unrolled K loops: 1.87 ms (no change);
- shared loads batched 8 ahead of their FMAs: 2.13 (worse);
- the 12-slice loop unrolled: 1.80 (127 registers, 114 KB binary; not worth it);
- every chunk reading chunk 0's operands: 1.84 (not bound by memory);
- no FMA loops: 0.15 (the arithmetic is the time);
- 256 / 128 / 64 workgroups (32 / 16 / 8 heads): 1.87 / 1.07 / 0.75 ms (one workgroup an SM takes 0.75).

The prefill profile of Run 28's build, normalized by GDN calls (177 scan dispatches = two 12K prefills at 4,096 a call;
per-dispatch times inflated by overlap, so shares, not totals), against CUDA's per prefill (ms):
```
                      Vulkan/prefill   CUDA
attention (cm2)            783          292  (flash_attn_ext + fixup)
quant matmuls             1906         1290  (mul_mat_q + quantize + fixup)
  MoE iq4_xs / q4_k     612 / 303            (moe_mmc: 21-29 TFLOPS)
  dense q5_k / q6_k     414 / 158            (mul_mmcl: ~43 / ~25 TFLOPS)
  dense q8_0 (cm2)        334                (60-64 TFLOPS)
f32 matmuls                411          265  (cm64/cm 24-40 TFLOPS: parity in rate)
hyper                      292          190  (hc_*)
ssm_conv_step              204           16  (causal_conv1d)
GDN chunked                377          294
```
`ssm_conv_step` walked each channel's tokens in one thread (8,192 threads, 32 workgroups, the pool in global memory
every step). New `ssm_conv_prompt.comp` for 2+ tokens: a workgroup 64 channels of a row by 4 token lanes, each output
from the old window (pool) and x; lane 0 writes the row's last `kernel` entries after a barrier.
`vulkan_gdn_conv_matches_the_cpu` gains a 2-token prompt (shorter than the kernel: old pool entries carry over).

12K prefill A/B against master (e78f61462), two alternated rounds, three prompts each (tok/s):
```
master: 2358 2008 2423 | 2349 1942 2405
conv:   2461 2472 2452 | 2439 2460 2447
```
+4% / +25% / +1.5%: the 11,454-token prompt was slow on master every time (the step conv at its chunk lengths);
greedy continuation identical. Next: cm2 decoders for Q4_K / Q5_K / Q6_K / IQ4_XS (the quant matmuls' ~600 ms gap
sits in the types cm2 does not take yet).

## Run 30 - 2026-12-08 09:07 (committed)

cm2 decoders for the superblock types (`cm2_q4_k.glsl`, `cm2_q5_k.glsl`, `cm2_q6_k.glsl`, `cm2_iq4_xs.glsl`; QK 256
under `SUPERBLOCK` in moe_mm_cm2_head.glsl), dense and expert builds of each. Every value decodes its scale from the
block (no shared-memory scale cache, which llama.cpp's mul_mm_cm2 keeps for Q4_K/Q5_K). Checks: the dense test's
200-row case and the expert test (Q4_K, Q5_K added) reach them; zeroing the decoders fails all three tests.

12K prefill against Run 29's conv build, two alternated rounds (tok/s):
```
conv: 2456 2479 2477 | 2463 2473 2463
kq:   2507 2519 2522 | 2497 2515 2515
```
+2%. Greedy continuation diverges after ~20 words (both fluent). PPL (12,288 window): conv 7.3635, kq 7.3681 (+0.06%).
(CUDA 7.2998; Run 27's cm2 build was 7.3537, so GDN chunks / the prompt conv moved Vulkan +0.13%: open.)
Profile per prefill against Run 28's (ms): MoE q4_k 303 -> 206, dense q6_k 158 -> 137, MoE iq4_xs 612 -> 603, dense
q5_k 414 -> 421. Kernel benches (now with Qwen3.6's shapes; INFERENCE_VULKAN_NO_CM2 for the old path), int8 TOPS:
```
                         cm2    old
experts IQ4XS 1024x2048  18.4   18.2
experts Q4K 2048x512     16.8   17.1
dense Q5K 8192x2048      39.2   38.5
dense Q6K 8192x256       25.0   22.1
dense Q4_0 8192x2816     52.8          (the legacy decode, for reference)
```
The decode is the limit, not the matrix path. The IQ4_NL table as packed constants picked by compares (an indexed
const array risks local memory) changed nothing measurable. Next lever: llama.cpp's per-tile scale cache in shared
memory for Q4_K/Q5_K (and IQ4_XS's scales), est. +5% prefill.

## Run 31 - 2026-12-08 09:07 (committed)

Per-tile scales for the cm2 superblock decoders (llama.cpp's shAscales): `TILE_SCALES_FN` in moe_mm_cm2_main.glsl runs
as the K loop enters a superblock, between barriers, each of the 128 threads decoding one tile row's scales into shared
memory; the decode functions read them by `block_coords[0] % BM`. Q4_K/Q5_K (`cm2_k4_scales.glsl`, eight (d sc, dmin m)
pairs a row) and IQ4_XS (eight d (ls - 32) a row, plus the IQ4_NL table in shared memory, written with the first
superblock's scales). Kernel benches against Run 30's decoders (int8 TOPS):
```
experts IQ4XS 1024x2048   18.3 -> 20.6 (scales) -> 24.1 (shared IQ4_NL table)
experts Q4K 2048x512      16.8 -> 24.7-25.3
dense Q5K 8192x2048       39.2 -> 44.7-48.3
dense Q6K 8192x256        25.0 -> 23.3 with its 16 scales a row cached (k = 256: one superblock, nothing to reuse;
                          left per-value)
```
12K prefill against Run 30's build, two alternated rounds (tok/s):
```
kq: 2486 2466 2511 | 2474 2497 2498
sc: 2749 2790 2787 | 2745 2776 2776
```
+11%; greedy continuation identical; PPL 7.3681 (unchanged). Vulkan Qwen4 12K prefill now ~2,770 against CUDA's
~3,710 (75%).

## Run 32 - 2026-12-08 09:40 (committed)

The attention gap, per 12K prefill (Run 31's build): Vulkan `paged_prefill_cm2` 960 dispatches x ~890 us = 855 ms;
CUDA `flash_attn_ext_f16` 740 x 369 us = 273 ms (~12 TFLOP of masked causal work over 10 layers: ~45 TFLOPS CUDA,
~14.5 Vulkan). The masked QSA path dispatches 128 query rows at a time (QSA_QUERY_SLICE): 32 slices a 4,096-token
call, each a dispatch of a few dozen workgroups before splits plus a `paged_decode_reduce`.

Vulkan slice of up to 1,024 rows (`QSA_QUERY_SLICE_VULKAN`), bounded so a slice's indexer scores (per head, then
summed) and kept bits fit 128 MB (`QSA_SLICE_BYTES`; Qwen4's 4 indexer heads over 12K: ~2,000 rows, so 1,024; long
contexts fall back to 128). 12K prefill, two alternated rounds (tok/s):
```
128 rows:  2765 2785 2753 | 2747 2703 2769
1024:      2909 2910 2903 | 2897 2913 2911     (+5%, greedy continuation identical)
4096:      2894 2903 2928 | 2897 2910 2923     (vs 1024 in its own pair: +~1%; not worth the memory)
```
PPL (12,288 window): 128 7.3681, 1024 7.3519, 4096 7.3680. Not monotonic in the slice: the splits and their summation
order move a single window's PPL by ~0.2%, so the Vulkan/CUDA PPL gap (~0.7-0.9%) is within reach of that kind of noise.

Wider key tiles, dropped: BC 64 with K and V staged one after the other in the same shared memory (both at once pass
48 KB), the tile's end masked (spans are whole 32-position tiles): attention bench (256 x 12,288, h256) 2.96 -> 3.49 ms
(17.2 -> 14.6 TFLOPS).

## Run 33 - 2026-12-08 11:39 (committed)

Where `paged_prefill_cm2`'s time goes, by removing one part at a time (attention bench 256 x 12,288, h256, in
`vulkan_decode_matvec_bandwidth`; results wrong, timing only):
```
base                                        3.00 ms  17.0 TFLOPS
no kept-bit / causal mask callback          2.68     19.0
no O rescale (o * em_wide)                  2.87     17.8
no K/V global loads (tiles staged as 0)     1.19     42.9
no P V product                              3.02     16.9
no row max / smear reductions               3.40     15.0   (slower: inf/NaN arithmetic, as Run 27 saw)
no row sum (P x ones)                       3.13     16.3
```
The K/V loads are the time. Attempts, all dropped:
- K lanes over consecutive positions of one 8-dims group (the paged layout's contiguous run) instead of over dims:
  2.92 ms (~3%, within drift);
- all of a tile's loads into registers before any store: 3.58 (worse);
- 16-byte K and V loads (uvec4, half the load instructions): 3.07.
Driver stats (Run 29's tool): 255 registers, 48 KB shared (the cm2 matrices take shared memory of their own beyond the
37 KB of staging), so two workgroups an SM and no registers to prefetch the next tile. Each 64-pair workgroup reads the
whole context's K and V (~12.6 MB at 12K); more reuse needs more rows a workgroup, and the 64 x 256 f32 O accumulator
already fills the register budget. Next for attention is a different shape (f16 O as llama.cpp's cm2 flash attention
keeps it, freeing registers for 128 pairs or a prefetch), not more staging tweaks.

## Run 34 - 2026-12-08 11:39 (committed)

Restructuring `paged_prefill_cm2` after Run 33 (attention bench 256 x 12,288, h256; it drifts +-10% run to run, and an
idle LAN server sharing the GPU made several first readings 1.5-2x slow: all below were rerun with the GPU free):
```
base (64 pairs, 128 threads, K and V staged)          2.73-3.15 ms
f16 O accumulator (237 registers, 39 KB shared)       2.75
  + 128 pairs, 256 threads, Q through a decode load   2.86, and the masked test fails (8 subgroups: Run 27's driver
                                                       trouble with workgroup matrices)
32 pairs, 128 threads                                 4.53
32 pairs, 64 threads                                  8.84
block table read once a tile (bs a multiple of BC)    2.93-3.01 (no change; with unrolled staging loops 4.6, spills)
V loaded straight from its cache block (coopMatLoad,
  column-major, the block is the tile)                2.99-3.17 (no change)
K too, through an 8-dims decode tensor load           6.2-6.3
```
12K prefill with the f16 O accumulator, against master's build (#1167), two alternated rounds: 2,836 vs 2,822 tok/s
(+0.5%, noise); greedy continuation identical. Not worth f16 O's overflow risk. (A first round against an older
binary of the same code read master at 2,212-2,821 tok/s on two of its prompts, unexplained; the fresh master build
did not repeat it.)

The kernel sits at a local optimum of this shape: workgroup-scope cm2 matrices at 64 pairs, two workgroups an SM, tile
loads that cannot overlap compute (no registers or shared memory to stage the next tile). CUDA's fattn gets there with
warp-level MMA and multi-stage cp.async pipelines; the Vulkan counterpart would be a subgroup-scope (KHR) kernel with
its own staging pipeline, a rewrite with an uncertain payoff (Run 27's KHR kernel was 6 TFLOPS).

## Run 35 - 2026-12-08 12:25 (committed)

Contrast against CUDA's 12K prefill (`cu_pf.sqlite`), from the cm2 build's clean profile (F16 cache, every expert
resident; Run 30) adjusted for Runs 31-32 by their own measurements (ms a prefill; per-dispatch times include overlap):
```
category                      Vulkan   CUDA   excess
MoE + dense quant matmuls     ~1,800   1,334   ~+460  (expert IQ4_XS cm2 ~24 TOPS vs dense Q4_0 ~53; moe_gather_f16 71,
                                                        moe_sort 18: CUDA's mmq reads routes in place)
attention                       ~700     321   ~+380  (Runs 33-34)
f32 matmuls + hyper ops          877     520    +357  (the hyper-connection mixes: matmul_f32_cm64 / _dot, `hyper`)
GDN                              475     320    +155  (ssm_conv_prompt 122 vs causal_conv1d 16)
norms + router                    66       4     +62
copies/casts/elementwise         183     376    -193
```
A fresh profile of master failed to measure the same thing: the desktop's VRAM (now ~1.65 GB, Chrome's GPU process
~580 MB) tips the loader into a q3 cache with 252 of 256 experts a layer cached (`MoE experts leave the GPU`), even at
a 9-13K context some of the time, and that swaps in the quantized attention kernel and the host expert stack. Benches
must check the log's `KV cache type` (the scripts now wait for the LAN server's memory to free, not a fixed 8 s).

`ssm_conv_prompt.comp` tiled: a workgroup 64 channels x 64 tokens (grid channels x tiles x rows; a 4,096-token call
8,192 workgroups, was 128), each lane 16 consecutive tokens with the window in registers (weights and window
right-aligned in 8 registers, all indices constant), so x is read once. Only the first tile reads the pool, so it
writes the new window after its barrier. `vulkan_gdn_conv_matches_the_cpu` gains 150 tokens (three tiles, the last
partial). ~8K prefill (`prefill.py 34000`, 9,216 context), F16 rounds only (tok/s):
```
master:     3023 2834 2312
tiled conv: 3079 2972 2846
```
+2% / +5% / +23%: the third prompt (7,344 tokens) was slow on master again, as 11,454 was at 12K (the old kernel's
length-dependent slowness; Run 34's unexplained slow master rounds were likely this, not the bench).

Expert matmuls at Qwen's real shape: `expert_matmul_throughput`'s Qwen rows now route a 4,096-token chunk over 256
experts (~128 routes an expert; the Gemma rows keep 512 tokens over 128, ~32 an expert, which is what read ~24 TOPS in
Run 31). Gather, sort and matmul together: IQ4_XS gate/up 1024 x 2048 2.89 ms a call, 47.6 int8 TOPS; Q4_K down
2048 x 512 1.80 ms, 38.3 TOPS (dense Q4_0 on cm2: ~53). ~420 ms a 12K prefill (90 calls each): not the structural gap
the profile's overlap-inflated ~700 suggested. The rest of the matmul gap is f16 cm2 (~50 TOPS) against CUDA's int8
mmq; an int8 matrix-core path on NVIDIA (KHR cooperative matrix s8, today enabled only on RDNA3) is the lever there,
a large one.

## Run 36 - 2026-12-08 12:43 (committed)

The hyper-connection ops split by op (labels added to `hyper` dispatches in the profiler), ~8K prefill, F16, every
expert resident: GroupNorm 147 ms (404 calls, 364 us, ~740 GB/s), InjectAdd 122 (319 us, ~940 GB/s), Mix 115
(~1 TB/s), GatedAdd 17, ScaledSilu 3. Each reads and writes a (4,096, 8,192) f32 stream tensor at about the 3090's
bandwidth: the only levers are less traffic (fusion) or fewer bytes (16-bit streams; CUDA runs bf16).

`hyper_inject_norm.comp`: a block's write-back (streams + output * inject) and the next block's group norm in one pass,
a workgroup a (stream, row), the new values kept in registers between the sum of squares and the scaling. ~435 MB a
block instead of ~568. First within a layer (the attention block's write-back into the MLP block's read): 515 us a
call against 683 for the two (~845 GB/s: still at bandwidth, no new bottleneck), the hyper ops 404 -> 361 ms, ~+1%.
Then across layers: on Vulkan a layer leaves its MLP write-back pending (`DecoderLayerOutput::pending`: the streams
before it, the block's read and output); the loop hands it to the next layer's attention read
(`GatedResidual::read_written`, `PreparedLayerInput::Hyper`), and `add()` resolves it everywhere else (the final
mixer, deepstack, a layer with n-gram embeddings, which join its input before the read). CUDA keeps its path.
`vulkan_hyper_inject_norm_matches_its_ops` checks the fused op against the two (96 and 2,500 values a stream); the tiny
Qwen4 model test fails when the deferred output is doubled in the fused read (so it reaches the path).

~8K prefill, three alternated rounds; the first three fell into the q3/host-expert load (the desktop's VRAM), so F16
rounds only (tok/s):
```
master:          2969 2836 (2329, the old conv's slow length)   earlier F16 rounds 3025-3049 2917-2927
fused, both:     3060 2941 2866 | 3098 2994 2925
```
~+2% (as both halves predicted). In the q3 rounds the fused build was ahead too (2083/2049 vs 1939-1967/1932-2180).

## Run 37 - 2026-12-08 15:36 (committed)

Prompt attention over quantized caches (q2-q8, NVFP4) took the KHR kernel (`paged_prefill_cm_wide_quant`): ~1.8 s of
a 12K prefill against cm2's ~0.8 (Run 35's q3 profile), and the loader's `auto` cache picks q3 whenever VRAM is tight.
`paged_prefill_cm2.comp` is now `paged_prefill_cm2_main.glsl` with an f16 build and a quantized one
(`paged_prefill_cm2_quant.comp`, CACHE_QUANT): a thread decodes one 32-value group of a cached HND row (`bits` wide
against its f16 scale, or NVFP4) into the same shared-memory tiles, K as (position, dims), V as (dims, position); the
query is rotated and the output rotated back by the backend as for the other quantized kernels. `CoopKernels`
takes it for any quantized cache at head 256, and now destroys both cm2 prefill pipelines (the one before was never
destroyed). `vulkan_quantized_cache_scores_as_its_dequantized_rows` runs at heads 128 and 256 (zeroing the decoded V
fails it).

~8K prefill against master, two alternated rounds each (tok/s):
```
             master                     cm2 quantized
NVFP4   2567 2528 2531 | 2597 2499 2501   3325 3172 3129 | 3203 3111 3120   (+25%; F16's 3165-3181)
q4      2489 2474 2444 | 2521 2462 2478   3204 3058 2981 | 3182 3037 2975   (+24%)
```
PPL (12,288 window): NVFP4 7.3515 -> 7.3551, q4 7.3369 -> 7.3789; on the new kernel q8 7.3321, q3 7.3459 (F16 7.3519).
Not ordered by bits: one window's noise is ~+-0.4% here; correctness rests on the dequantized-reference test above.
Greedy continuations differ from master's after a few words, both fluent.

## Run 38 - 2026-12-08 16:06 (committed)

Decode again (master c4b799c15, eager: replay stays opt-in, Run 16). Profile of an 800-token decode, its middle 5 s
window (~453 tokens at 90.6 tok/s under the profiler): ~9.3 ms of GPU a token in 1,339 dispatches, 1,088 of them under
10 us. Per token: matmuls 6.05 ms (CUDA 5.55 in Run 26), hyper ops 1.12 (0.56), attention/QSA/cache 0.72 (0.27),
GDN 0.48, router 0.39, norms and the rest 0.56. The many tiny dispatches (hyper_q8 155 a token at 2.4 us, map_q8 48,
copies 39, cache row writes 38, rope 29) are each a barrier-separated link of the step's chain, which Run 16 found is
the bound; Run 14 showed a link can cost more than its kernel.

The MoE block's tail a layer: router logits (exact f32 dot, 256 x 2048), the shared-expert gate (another exact dot,
1 x 2048, over the same input), top-k, the experts, the combine with the gated shared expert (`GatedAdd`). Change: on
Vulkan the router's and the gate's rows are one weight (`SparseMoeBlock::router_and_gate`; `gate` and
`shared_expert_gate` are views of it, so nothing is duplicated); a one-token step takes both from one product, the
router reading the first 256 values in place and `GatedAdd` the 257th (the dot kernel's per-output reduction is the
same, so the results are too). A dispatch and a barrier fewer a layer; multi-token steps (prompt, verify) keep the
two products.

Decode A/B against master's build, four alternated rounds of 800 tokens (tok/s):
```
master: 98.8 95.9 97.8 96.7     joined: 105.6 100.0 101.4 101.6
```
~97.3 -> ~102.2 (+5%), ahead every round; greedy continuation identical. Next links of the same kind (no work added to
the kernel left): rope with the cache row writes, the copies.

## Run 39 - 2026-12-08 18:13 (committed)

Question: which of a decode step's 1,300 dispatches are links of its dependency chain? The hazard tracker
(`Hazards::conflicts`) puts a barrier in only where a dispatch reads or writes what one since the last barrier wrote, so
dispatches are not barriers. Change: the profiler marks each dispatch that waited on a barrier (`Profiled::waited`) and
prints the counts per kernel and per window. Master 77b78b52a, 800-token decode, middle window: 1,313 dispatches and
1,077 chain steps a token. The QSA indexer's K and V row writes (38 a token) share a step already, so writing them in one
dispatch (Run 38's next candidate) would remove nothing. The longest per-kernel chains: hyper_q8 156 a token,
mat_vec_exact_q8_0 79, mat_vecs_short_q6_k 77, hyper_inject_norm 75, matmul_f32_dot 49, map_q8 48, hyper 46.

Tried (dropped): the hyper read's SiLU folded into the exact Q8_0 pair (mix-down, inject) as a first-output epilogue,
and the 256-wide mix-up through a new exact Q6_K matvec over f32 activations, which removes the SiLU-and-quantize link
(`hyper_q8`, 77 a token). Chain steps 1,077 -> 998 (-7%). The new kernel, on the decode shape alone (8192 x 256, one
row) against the int8 one at 3.7 us: lanes over scattered quarters 8.8 us; unrolled n/g/m loops 5.4 us; 16 lanes a row
in one cluster 4.3 us only because the dispatch covered half the rows (the test caught it; fixed, a 16-lane row is
undefined on 8-wide subgroups anyway); two 8-lane halves summed through shared memory 8.9 us. With the 5.4 us kernel,
decode A/B (tok/s):
```
master (#1175): -- 98.2 99.9 97.9     exact Q6_K + SiLU fold: 98.1 100.6 97.1 100.2
```
Level (first master round lost from the log). Removed 77 x 2.4 us, added 77 x 1.7 us: ~-54 us of ~10 ms, within noise.
So a barrier costs nothing past the timestamp delta the profiler already charges the dispatch after it: removing links
pays exactly what their kernels' rows in the profile say, and Run 14's +7% was its kernels' time. Greedy continuation
differs (the mix-up's activations no longer 8-bit). Patch kept outside the tree. Run 15's SiLU fold, retested here in
this form once a link went with it, is level too.

What the windows do show: 9.28 ms of GPU a token against 10.96 ms wall at 91.2 tok/s under the profiler, so the GPU idles
~1.7 ms a token (15%). Next: where that idle sits (recording ahead of the first submit, the logits read and sampling,
submit boundaries).

## Run 40 - 2026-12-08 18:13 (committed)

Question: where is decode's GPU idle (Run 39: ~1.7 ms a token), and why is replay slower than eager?

Profiler additions: GPU gaps between batches by size, host time before each dispatch, host time blocked on the GPU,
query pools reset from the host where the device allows it (the GPU-side reset of 8,192 queries sat inside each gap), a
batches-only mode (`INFERENCE_VULKAN_PROFILE=batches`: a start and an end timestamp a batch, near-unperturbed), and
timestamps inside replayed captures.

Eager, batches-only, ~503 tokens: GPU busy 8.9 ms a token, idle ~1.05 ms, of which ~0.75 ms is ~22 us gaps at batch
boundaries where the GPU finished before the host submitted the next batch. Host sensitivity, a spin of N us added to
every recorded dispatch (tok/s, two passes):
```
base ~102.6   +2 us ~79 (+2.9 ms a token for 2.6 ms added)   +4 us ~66 (+5.4 ms for 5.2 ms)
```
Every host us a dispatch costs a full us of decode, so recording paces eager decode (Run 16's "recording is not the
bound" was wrong: replay lost for the reason below, not because the GPU was the bound). Host cost ~5.5 us a dispatch,
spread over allocation, the buffer pool, hazard tracking and tensor bookkeeping; no hot spot (DWARF stacks mostly
unresolved in the dev build). Submit thresholds (8,64 / 8,256 / 64,64 / 32,256): no difference outside the noise.

The driver's `libnvidia-gpucomp` thread compiles for ~22 s after a server's first request (none while idle after
load), then stops. Decode rounds during it held their rate, but a server's first 800-token request runs ~97-98 tok/s
against ~106-109 for the next ones, every time; likely the post-load warm-up seen in the web UI. Not pursued here.

Replay: one capture served all 800 tokens, yet its step took 9.8 ms of submit-to-done against eager's 9.75 ms whole
token. Profiled inside the replay, its kernels summed less than eager's (8.3 vs 9.7 ms a token), but a step ran ~170
command buffers: during a capture nothing is in flight, so the "submit after 8 dispatches while the GPU idles" rule split
it every 8 dispatches, and each captured command buffer boundary idles the GPU ~17 us per replay. Fix: a capture records
into one batch. Replayed step 9.8 -> 8.77 ms; greedy continuation identical to eager. Three alternated passes, three
800-token requests a server (tok/s):
```
replay before: 94.2 92.3 91.9 | 81.7 89.5 86.1 | 83.4 86.2 91.3     (~88.5)
replay after:  97.7 102.6 99.8 | 98.4 100.2 99.0 | 96.6 100.1 98.5  (~99.2, +12%)
eager:         97.9 109.0 108.7 | 98.1 108.8 107.9 | 96.9 105.9 106.5
```
GPU load sampled every 200 ms over the decode: replay 84% (min 74), eager 93% (min 61), both at 1,943 MHz and ~300 W.

Decode step phases (ms, scratch timers): eager inputs 0.15, forward 7.0 (recording, the GPU running alongside), GPU wait
1.65, sampling 0.11; replay inputs 0.39, forward 0.73 (input copies, submit), GPU wait 8.4, sampling 0.25, between steps
0.12-0.18. Replay's GPU step (~8.4 ms) beats eager's (~8.9), but ~1.5 ms of host work a step runs with the GPU idle:
the next step needs the token this one samples. CUDA breaks that with sampling on the device and one-token lookahead
(`StepLookahead::OneToken`, the completion worker); Vulkan has neither. With them, replay would run at its GPU time,
~8.4 ms a step (~119 tok/s steady).

## Run 41 - 2026-12-08 19:29 (committed)

Question: does one-token decode lookahead (CUDA's `StepLookahead::OneToken`) close replay's serial host turnaround on
Vulkan? Prototype first: 200 replays chained on the device (argmax into the capture's token input, no host round trip,
metadata held still): 8.55 ms a step (~117 tok/s), against eager's ~9.0 ms and replay's ~9.9 ms. A ~5% ceiling over
eager on this CPU.

Port (branch perf/device-decode-lookahead): CUDA's lease, decode tail, completion worker and token submission moved
behind a `device_decode` cfg (CUDA or Vulkan) over a backend `DecodeLaunch`/`DeviceSync`/`TokenBatchSubmission`;
the next step's rows from a shared `DecodePagedRows::advance_one_token`; Vulkan's sampler an argmax into the capture's
token input with an asynchronous token read (`read_u32_later`); replay with the token input left resident.

Found on the way:
- A capture at long context failed and turned replay off for the server's life: QSA's decode plan uploaded an identity
  compact table each step ("a captured step cannot replay: it uploads host data"). Every earlier replay measurement
  was at short context, and Run 40's long-prompt "replay matches eager" compared eager with eager. Fix: Vulkan's QSA
  takes the cached identity (`identity_u32`), and a capture lets through uploads marked constant
  (`constant_uploads`), the identity made inside a capture staying the capture's own.
- `Context::replay` waited for the capture's previous replay to finish (one fence a capture, buffers not
  simultaneous-use), which serializes any lookahead. Now captured buffers are SIMULTANEOUS_USE and each replay submit
  takes its own fence.
- Keeping logits on the device for a lookahead that then had no launch cost ~8% (host sampling from device logits);
  Vulkan now keeps them there only when the step replayed.

Results (tok/s, 800 tokens unless noted; greedy continuations identical to eager on both models):
```
Qwen4-35B-A3B   eager 97.3 / 107.6    replay + lookahead 98.9 / 103.4   GPU busy 84% with lookahead
Qwen3-8B Q4_K_M eager 97.4 / 102.9    replay + lookahead 96.9 / 101.7   (400 tokens) GPU busy 95% eager, 92% lookahead
```
Neither gains. Qwen4 never chains: its per-layer n-gram embeddings read a token window, and the n-gram table (tens of
GB, mapped from the GGUF) is gathered on the host from the last tokens, so the next step's inputs need this step's
token on the host. CUDA's continuation refuses token windows for the same reason, so CUDA's 130 tok/s on Qwen4 is not
lookahead either. Qwen3-8B chains (lease engaged, ~1,000 tail steps), but its eager decode already keeps the GPU 95%
busy: no host gap to hide on this CPU. Lookahead would pay on a host-bound machine (a slower CPU) with a model without
a token window; on this one, Qwen4 decode's remaining gap to CUDA is GPU time (Run 38) and its host cost per dispatch.

## Run 42 - 2026-12-08 20:03 (committed)

Profile inside replayed steps (one command buffer, so no host-driven gaps in the per-dispatch times), Qwen4 decode,
8.80 ms of GPU a token: attention (`paged_decode_stream_f16`) 41.7 us a layer, 0.42 ms a token, at ~400 positions;
`hyper_inject_norm` 7.6 us x 78 (0.59 ms); `moe_router` 10.1 us x 40 (0.40 ms); the router-and-gate dot (257 x
2048 f32) 5.5 us. CUDA's whole attention + QSA + cache is 0.27 ms (Run 26).

`decode_attention_at_each_chunk` with Qwen4's shape (2 kv heads at 256, 16 query heads; stream + reduce, us):
```
positions   chunk 128   chunk 64   chunk 32   picked (fill 16)
128-768       ~37         ~22       ~14-17     32 to 384, then 64
1024          37.7        23.7       18.8      128
4096          50.9        40.5       44.6      128
```
A chunk's cost is near flat in the context: a workgroup walks its positions serially (~0.27 us each), so narrower
chunks pay until the GPU fills, and the reduce over many chunks catches up by 4K. The fill (16 workgroups) was set on
the 780M; a discrete GPU now fills to 128, which picks the best chunk at every measured length for Qwen4 and for Gemma
4's global layers (2 kv heads at 512), and 64 rather than the best 32 (28.0 vs 24.8 us) for Gemma 4's sliding layers
past 1K (was 128, ~40 us). Decode A/B against master 44ab8a8fa (tok/s):
```
master: -- 102.5 96.6 102.2     fill 128: 108.2 108.3 103.8 101.2
```
~100.4 -> ~105.4 (+5%). The greedy continuation differs from byte 237 (attention's partials combine in another order),
both fluent. Next: hyper_inject_norm, the router.

## Run 43 - 2026-12-08 20:03 (committed)

Two more of Run 42's slow small kernels, by the replay profile (GPU time a call, Qwen4 decode):
- `hyper_inject_norm`: a decode step is 4 workgroups (its streams) of 256 threads summing 2,048 values through an
  8-level shared-memory tree. Now 1,024 threads a workgroup, 4 values a thread, summed by subgroup then across the
  subgroups in one shared pass: 7.6 -> 3.7 us (78 a token, ~-0.3 ms).
- `moe_router`: each of the 8 picks rescanned a thread's experts in shared memory. Now a thread's selection values
  sit in registers and a bitmask marks its picks (selection unchanged: ties to the lower expert): 10.1 -> 8.9 us. The
  rest is the picks' chain of subgroup reductions and thread 0's tail; left there.

Decode A/Bs (tok/s, four alternated rounds, the first master round lost to the log's tail):
```
fill (Run 42) vs + inject-norm:   fill -- 101.0 98.7 101.3     inject-norm 114.3 104.1 104.0 104.4
master 44ab8a8fa vs all three:    master -- 98.2 103.2 98.0    all three 111.3 103.5 103.2 105.8
```
~99.8 -> ~106.0 for the three (+6%), ahead in every pair; this machine's spread is a few percent run to run.

## Run 44 - 2026-12-08 21:48 (committed)

Where decode's remaining gap to CUDA sits (master c9a57b0bb). Steady rates (streamed 1,500-token decode, tokens 100 on,
alternated, a server a round): eager 113.9 / 114.4 / 115.7 tok/s, replay 104.8-106.9 (GPU ~84% busy under replay).
The whole-request rates used before (~105 each) understate eager: prefill and the first token weigh on them.

GPU time: the replayed step's kernels sum to 7.23 ms a token (prompt shapes left out), CUDA's 7.67 ms (Run 26), by
category Vulkan / CUDA: matmuls 4.75 / 5.55, attention + QSA + cache 0.63 / 0.27, hyper 0.80 / 0.56, router 0.36 /
0.25, GDN 0.42 / 0.35, other 0.26 / 0.70. Eager under the batches-only profile: 8.1 ms busy and ~1.5 ms idle a token
(~70 batches a token, most gaps ~22 us, the GPU outrunning the host). The gap is host time.

Host phases (`INFERENCE_VULKAN_HOST_PHASES`, us a dispatch, its own switch since the GPU profile's per-batch query
pools slow recording): vkCmdDispatch ~1.0, bind 0.14, push descriptors 0.13, push constants 0.03, hazards (most of it
the barrier command) ~0.4, submit 0.3-0.5, open ~0.3, retain ~0.27, alloc ~0.22, close ~0.2, prepare 0.14, free 0.14;
~4 us in the Vulkan layer, ~1.2 above it. Trimmed: the pool's classes hashed by a multiply (not SipHash), the idle
check every 4 dispatches (a fence status call), the released-buffer lock skipped while empty: ~0.1 us a dispatch, within
the bench's noise. About 1.7 us a dispatch is the driver's own calls.

CUDA's count, nsys over a 1,200-token decode (`--cuda-graph-trace=node`), 436 tokens in the window: 947,525
kernels, ~2,170 a token (Vulkan records ~1,300-1,380), 7.66 ms of kernels a token, 119 tok/s under the tracer. CUDA
runs more, smaller kernels (hyper ops unfused, an activation quantize before each matvec, GDN state flushes) and wins
by replaying them as a graph: no host cost a kernel, no idle mid-step. On Vulkan the per-dispatch host cost is what
eager pays; replay removes it but adds ~1 ms of serial host work a step (input copies 0.21, input processing 0.28,
n-gram staging 0.10, sampling's full-logits readback 0.13) and sizes attention for its capture's bucket. Next: those.

## Run 45 - 2026-12-08 21:48 (committed)

Replay's serial host work (Run 44's ~1 ms a step), by scratch timers over a steady 1,500-token decode (ms a step):
input processing 0.44-0.59, of it 0.52 building the decode metadata as device tensors (an upload each); the replay
call 0.43-0.53, mostly ~20 copies of those tensors into the capture's inputs; n-gram staging 0.15-0.21; sampling
0.22-0.26 (the full logits read back); outside the step 0.12-0.16; GPU wait 7.8.

Changes:
- `DecodePagedRows::build` stages on the host under Vulkan replay as under CUDA graphs (the eager fallback already
  materializes host-staged metadata). A replay builds its step's metadata on the CPU and writes every host input
  into the capture at once (`vulkan::write_from_host`: one staging buffer, the copies between one barrier pair,
  `Recorder::copies`); only a capture builds device metadata. Input processing 0.55 -> 0.05-0.09 ms, the replay call
  0.5 -> 0.11-0.22. Host and device keys match (no recaptures); greedy output identical to eager on the same build.
- Greedy rows on Vulkan sample by a device argmax (`try_sample_batch_vulkan`), the logits kept on the device for
  them, a lone sequence's too: 4 bytes back, not the vocabulary's logits. Output identical.
- Pipelined decode for token-window models: the lease (Run 41) now chains Qwen4. The continuation writes the next
  step's metadata behind the running step, then waits for the running step's token (the one input the next step needs
  from the host: its n-gram rows), advances the window by it (`TokenWindow::advanced`), stages the rows and submits;
  the engine's bookkeeping for the token runs while the GPU works (`ReplayState::replay_after`).

Per-kernel GPU time, steady state, eager vs replay (both profiled): 7.75 vs 7.83 ms a token, no kernel more than ~20
us apart; attention sized for the capture's bucket costs nothing measurable. Thermals per round (new A/B column):
58-60 C and 1,908-1,955 MHz in both modes, so the spread is not thermal.
```
master eager vs replay (host writes + device argmax, not pipelined):
  rt 112.6 114.6 113.7 (90-92% busy)    replay 111.5 111.0 111.8 (86% busy)
master eager vs pipelined replay:
  rt 115.6 117.4 114.8 (91-92% busy)    pipelined 121.3 120.3 120.5 (91-93% busy)
```
~115.9 -> ~120.7 tok/s (+4%) over eager; a single run reached 123.8 at 95% busy. Long-prompt greedy continuation
identical to eager. Left in the serial path: the token wait, n-gram gather and staging (~0.15 ms), the submit.

## Run 46 - 2026-12-08 22:49 (committed)

Prefill, three distinct ~12K-token prompts (35,779 tokens), both backends on master adb21cf12. Vulkan ~2,740 tok/s,
CUDA ~3,650 (75%). GPU time per 1K tokens (Vulkan profiler; CUDA nsys): Vulkan 305 ms, CUDA 254. Attention 68.1 vs
29.6 (`paged_prefill_cm2` 65 vs `flash_attn_ext` 25.9), matmuls 138 vs 116, f32 matmuls 38 vs 29, hyper 20 vs 17, GDN
26 vs 28, other 11 vs 35. Wall minus GPU time: Vulkan ~61 ms per 1K tokens (17% idle), CUDA ~20 (8%).

`prompt_attention_throughput` (new bench: 2,048 rows over 2K/6K/12K positions, Qwen4's 16 heads over 2 kv heads of
256): the cm2 kernel ran 16.0 / 17.8 / 18.2 TFLOPS. Scores summed in f16: +4%; output in f16 too: +9% in all (not kept,
numerics). K staged positions-first (a subgroup's loads contiguous in the cache; they were 256 bytes apart): 21.2 /
18.8 / 19.1 TFLOPS. Left: ~2 workgroups an SM by registers (the 64 x 256 f32 output) and shared memory, no prefetch, 8
query positions a K/V tile.

Prefill idle, traced (scratch, not kept): the host is mostly ahead (blocked on the GPU 3.9 s of 5), so recording is not
the bound; the GPU waits in long gaps. Full synchronizes: `write_prefix_through` (recurrent prefix snapshots), ~2.5% of
the time. Gaps by the kernel that ended them and host time between records: the n-gram rows of the one PLE layer (a
chunk's 4,096 tokens: gather 18-26 ms on the host, upload 2.3-5.5 ms, ~2% of prefill), the causal mask (~83 ms at each
prompt's start), and ~1,000 16-byte uploads a 5 s window. On a discrete GPU each upload allocated a staging buffer (none
idle while batches are in flight, so a fresh host allocation) and flushed the stream after its copy. Now a write of up
to 1 KB goes into the command buffer (`vkCmdUpdateBuffer`): no staging, no submit of its own. Up to 4-6.5 KB (quantized
weights' blocks) lost the device on this driver (620.70), hence the 1 KB bound. Vulkan suites pass.

Three-way prefill A/B with GPU stats per round (prefill heats the card: 62-63 C, ~1.81-1.85 GHz, power cap active):
```
master   -- / 2,536 tok/s (89% busy)
K staged 2,593 / 2,580   (87-88% busy)
+ inline uploads 2,793 / 2,676 (92-93% busy)
```
K staging is worth ~2% end to end here, not the +11% the earlier A/B (no thermal logging) suggested; inline uploads add
~6%. Next: the n-gram gather (parallel or ahead of its layer), the prompt-start causal mask, the prefix snapshots.

## Run 47 - 2026-12-08 23:07 (committed)

The PLE layer's n-gram gather (Qwen4: one PLE layer, layer 2; its table read from a mapped GGUF, rows faulted in from
tens of GB) ran in that layer's forward on the host, the GPU idle meanwhile. Now the forward starts a prompt chunk's
gather on a thread when it begins (`PleLayer::gather_prompt_ahead`, chunks past 64 tokens), and the layer joins it,
keyed on the chunk's window and length; the reads overlap layers 0-1 on the device. Host-side, so CUDA's prompt chunks
take it too (CUDA's decode-step gather stays as it was). CPU, CUDA and Vulkan suites pass.

Prefill A/B, three ~12K prompts a round, with GPU stats:
```
inline uploads (master fedf5ff58): 2,591 / 2,593 tok/s (88-89% busy)
+ gather ahead:                    2,977 / 2,955 tok/s (94% busy)
```
+14%, more than the ~25 ms a chunk the scratch timer gave the gather (its timing missed what the main thread lost to it).
Vulkan prefill ~2,965 tok/s against CUDA's ~3,650 (81%; 75% at Run 46). Left: the causal mask built at each prompt's
start (~83 ms), the recurrent prefix snapshots' synchronizes (~2.5%), the attention kernel (68 vs 30 ms per 1K tokens).

## Run 48 - 2026-12-08 23:27 (committed)

A prompt's first chunk built its dense causal mask on the host (`CausalMasker::make_causal_mask`: a 4,096-token chunk's
64 MB of f32, then uploaded), ~83 ms with the GPU idle. Qwen4's QSA layers read it only as a layout flag, and Vulkan's
prompt attention is causal in its kernels; `Sdpa::run_attention`'s eager path builds a mask from `CausalFlash` where it
runs. Vulkan now gets `AttentionMask::CausalFlash` as CUDA under flash does. Greedy continuations identical (12K and
short prompts); Vulkan suites (823) and the CPU suite pass.
```
gather ahead (master 11dfc6fa4): 2,804 / 2,828 tok/s (93-95% busy)
+ causal marker:                 3,050 / 3,035 tok/s (94-95% busy)
```
+8%. Vulkan prefill ~3,042 tok/s, ~83% of CUDA's ~3,650.

## Run 49 - 2026-12-09 06:40 (committed)

What bounds the cm2 prompt attention (`prompt_attention_throughput`, Qwen4's shape, f16 cache; master ~21 / 19 / 19
TFLOPS at 2K / 6K / 12K positions)? Scratch cuts, not kept:
```
no K/V staging at all:                  41.6 / 52.8 / 58.2
staging's shared stores, no cache reads: 39.9 / 51.9 / 53.4
```
So two thirds of the time is the cache reads, the shared stores and barriers cheap.

- Two 64-row blocks a workgroup sharing each staged tile (halving the reads), outputs summed in f16 to make room:
  9.0 / 10.0 / 10.1, 4x slower. The driver's statistics (`print_pipeline_statistics`): every variant at 255 registers;
  spills 144 B a thread (master), 1,792 B (two blocks). At 256 threads still 1,040 B: workgroup-scope A operands (Q)
  replicate across the subgroups, so more rows a workgroup do not fit on this card, f16 outputs or not.
- Row blocks fastest in the grid (workgroups resident together read the same split's tiles, for L2 reuse): 17.7 / 18.4 /
  18.5, no gain: the reads already hit L2.
- Load latency, then: each staging pass looked up its position's block (a dependent load) before the cache load, in a loop
  the compiler did not unroll. A thread's position is the same every pass (THREADS a multiple of BC), so the block is
  looked up once and the passes unrolled: **29.5 / 36.4 / 38.8 TFLOPS** (2x at 12K), spills 128 B. Same arithmetic,
  same order: greedy continuations identical (12K and short prompts); Vulkan suites pass.
- The bench now also runs 8- and 3-bit caches (`paged_prefill_cm2_quant`): ~21 / 24 / 24.5 TFLOPS. The same hoist and
  unroll there: no change (20.5 / 24.0 / 24.0 for q8), reverted; its staging is bound by the decoding or the scattered
  f16 stores into V's tile, not latency.

Prefill A/B (f16 cache, three ~12K prompts a round): master cf5e23b7c 3,012 / 2,918 tok/s, unrolled staging 3,183 /
3,180 (+7%). Vulkan prefill ~3,180 tok/s, ~87% of CUDA's ~3,650.

## Run 50 - 2026-12-09 06:44 (committed)

The host prefix store (8 GiB in memory, open by default) takes each recurrent prefix snapshot's new K/V blocks and
recurrent state: `write_prefix_through` read them to the host one tensor at a time, K and V of each of Qwen4's 10
attention layers and the conv and recurrent state of its 30 GDN layers, ~80 synchronous reads a snapshot, each a full
drain on Vulkan. Now the gathers run on the device, `inference_tensor::vulkan::read_to_host_later` records every copy and
submits them once (`Buffer::copy_later`), and a thread waits for them and hands the store its write; the device goes
on with the prompt. Other devices read at once, as before. CPU and Vulkan suites pass.

Prefill, four alternating passes (three ~12K prompts each; the card warmer than in Runs 46-49, so all lower):
```
sync snapshot reads (master + Run 49's kernel): 2,686 / 2,984 / 2,933 / 2,921  mean 2,881
reads later, store on a thread:                 3,265 / 3,045 / 3,027 / 3,063  mean 3,100
no host store (--prefix-cache-ram-gib 0):       3,048 / 3,058 / 3,050 / 3,069  mean 3,056
```
The store's cost is gone (+5-7%; a two-pass run before this read it at +4.5%, another at nothing: noise at this size).

Side finding, not changed here: a prompt restored from the host store is not reused on Qwen4. Prompt A (~6K tokens), a
12K prompt B evicting it from a 16K device cache, then A again: "Restored a prefix from the disk store blocks=200
uploaded=50", then "reused=0 reason=checkpoint_unavailable cause=snapshot_beyond_match" (matched 3,200 tokens); A
prefilled again in full. Same on the build before this change, same continuations.

## Run 51 - 2026-12-09 06:57 (committed)

Question: why Run 50's restored prompt is not reused. Same A, B, A run (`restore.py`, 16K context, store on), debug
logging for the scheduler, prefix cacher and store.

The cache's block size is 32, not 16: the restore's 200 blocks are all of A (6,400 tokens), but the scheduler matched
3,200 (100 blocks), and the snapshot the restore registered sits at 200 blocks, so the validator finds none at or below
the match (`snapshot_beyond_match`). The hole: a finished request frees its blocks tail first, so B evicted A's last 50
(`uploaded=50`). `allocate_imported_blocks` then took 50 fresh blocks from the free queue's head, which were A's next
oldest, blocks 100-149: the restore evicted half of the prefix it was restoring.

Fix: the import holds the prefix's still-cached blocks (`touch`) before taking fresh ones, and releases all of them
tail first. Unit test `an_import_keeps_the_prefix_blocks_still_cached` (8 blocks, tail 2 evicted) matches 4 of 8
without the hold, 8 with it. Same run on the fix: no "reused less" line, A again 0.81 s (2.52 s before), same
continuation.

## Run 52 - 2026-12-09 07:47 (committed)

Question: what is left between Vulkan and CUDA prefill after #1184-#1186. Master 07c45b7a8, three ~12K prompts
(35,779 tokens), plain rounds alternated: Vulkan 3,347 / 3,301 tok/s, CUDA 3,727 / 3,743 (89%). GPU time per 1K
tokens (Vulkan profiler, CUDA nsys):
```
                          Vulkan   CUDA
quant matmuls (dense+MoE)  127.1   ~115   (Vulkan incl. convert_f16 6.7, moe_gather 5.8; CUDA mul_mat_q 102)
attention                   37.0    29.5   (paged_prefill_cm2 33.9 vs flash_attn_ext 25.8)
f32 matmuls                 38.6    28.6
hyper-connections           19.7    16.7
GDN                         24.4    28.0
other                       11.2    34.9   (CUDA bf16 casts 23.5)
total                      261.3   253.5
wall (1e6 / tok/s)          ~301    ~268
```
The kernels are within ~8 ms of each other; ~26 of the 33 ms gap is the GPU idle (Vulkan ~13% of wall, CUDA ~5%).

Where the idle is (scratch instrumentation, not kept): full synchronizes 13-38 per 5 s window, 3-8 ms; no allocator
waits for room; raising the in-flight bounds (1-2 GB, 6 batches) or halving the submit size was slower (2,708-3,139
against 3,058-3,289). The batches after the gaps start with an f32 matmul over the hyper-connection streams (k 8,192):
starved (nothing in flight at submit), their recording 1.4-3.9 ms for 3-13 dispatches. The host's own CPU time (blocked
time taken out) before `matmul_f32_cm64 m=4096 n=256 k=8192` and its kin: 1.6-3.3 ms each, ~2 a layer.

Cause: the hyper-connection reads keep their activations f32 (#620, #1133), so a prompt multiplies a dequantized f32
copy of the Q8_0 weight, and `QTensor::dequantize` for a Vulkan weight decoded the blocks on the host and uploaded the
floats (8 MB for the 8,192 x 256 mix-down) every call. CUDA dequantizes on the device (`dequantize_block_q8_0_f32`,
0.7 ms per 1K tokens). Fix: a Vulkan weight of a type the kernels take dequantizes on the device, every row gathered
by the embedding kernel from its device copy (the one decode's matvec reads), the row ids made once a weight.

A/B, three alternated passes: master 3,014 / 3,045 / 3,012 tok/s (93-94% busy), device dequantize 3,651 / 3,581 /
3,618 (97-98% busy), +20%; greedy continuations identical (2K and 12K prompts). Vulkan prefill ~3,620 tok/s, ~97% of
CUDA's ~3,735.

Next: the hyper-connection reads could skip the f32 copy altogether through `mul_mm_cm2_q8_0`, which decodes Q8_0
tiles on the fly but takes f16 activations; f16 sits well above #620's q8_1 read, but it needs a KLD check against its
f32 read (0.0329) before it replaces it.

## Run 53 - 2026-12-09 14:35 (committed)

Question: can the hyper-connection reads' prompt batches skip the f32 copy (Run 52) and read the Q8_0 blocks directly
through `mul_mm_cm2_q8_0`, which decodes tiles on the fly but takes f16 activations (`convert_f16`), f32 sums?

Scratch switch (not kept): `unquantized_activation_forward` declined prompt batches on Vulkan, so they took the plain
Q8_0 forward. KLD against a base written by master 4f28c6e3e's f32 read (perplexity example, `--kld-base-write`,
wikitext-2 test, 40 chunks of 512, Qwen4 UD-IQ4_XS on Vulkan):
```
f32 read, rescored     KLD mean 0.00000  median 0.00000  p99 0.00004  same top-1 100.00%
Q8_0 cm2, f16 acts     KLD mean 0.01354  median 0.00317  p99 0.15218  same top-1 95.61%
```
As costly as the 8-bit read #620 measured and rejected (~0.010 over the f32 read). Prefill too, two alternated passes:
f32 read 3,640 / 3,578 tok/s, f16 read 3,304 / 3,273 (-9%: a convert pass and the cm2 kernel at these shapes, k
8,192 into 256, against the coopmat f32 matmul). Dropped: the reads keep the device-dequantized f32 copy.

## Run 54 - 2026-12-09 18:27 (committed)

Question: where does master (0586899fa, after #1187-#1193) stand against CUDA on the same build and card?

Command: `base3.sh` (scratch): Vulkan eager, Vulkan replay (`INFERENCE_VULKAN_REPLAY=1`) and CUDA alternated twice, a
fresh server a round (16K context, f16 cache): a streamed 1,500-token decode's steady rate, then three ~12K prompts.
```
                 steady decode     prefill          GPU busy (decode)
Vulkan eager     117.0 / 116.2     3,636 / 3,550    91-92%
Vulkan replay    126.1 / 125.5     3,599 / 3,560    94-96%
CUDA             129.8 / 130.8     3,689 / 3,692    97%
```
Short-context decode is ~90% of CUDA by default and ~97% under replay (still opt-in); prefill ~97-98%. All rounds at
62-65 C, ~1.9 GHz. Next: the 1M window over a host K/V (`vulkan_host_kv_investigation.md`), CUDA's reference being
988.5 s prefill and 81.8 tok/s decode for a 983K prompt (qwen4exp Run 107).

## Run 55 - 2026-12-09 18:27 (committed)

Question: why does Vulkan prefill fall from 97% of CUDA at 12K (f16 cache) to 80-88% from 30K up (q8 cache, host K/V
or not)? `vulkan_host_kv_investigation.md` Run 7 has the per-length table.

Command: `pf64.sh` (scratch): one 63,966-token prompt, q8 K/V in VRAM (70K context), master 0586899fa, Vulkan under
`INFERENCE_VULKAN_PROFILE` then CUDA under nsys; `pf_cats.py` / `cu_cats.py`. Profiled rates 1,788 / 3,024 tok/s.
```
ms per 1K tokens                        Vulkan    CUDA
attention                                246.3    86.7
  gathered rows' attention               108.7    24.5   (paged_decode_h256_quant / flash_attn_quant_decode)
  kept-cell gather                        59.5    21.1   (qsa_gather / qsa_gather_cells_kernel, CUDA shared)
  masked prompt attention                 65.2    33.3   (paged_prefill_cm2_quant / flash_attn_ext_f16)
  selection                                5.8     4.2
dense + MoE quant matmuls                161.8   114.7
f32/bf16 matmuls                          49.7    32.1
GDN                                       27.1    28.2
hyper-connections                         20.3    16.7
other + norms + router                    36.1    50.4
total                                    541.3   328.9
```
Attention is 160 of the 212 ms gap. Past 16 budgets (n_kv > 32,768) QSA's prefill takes the gathered path: each
64-row slice copies every row's ~2,051 kept cells into a compact cache, then `paged_decode` runs each row as a
one-token sequence over it. That kernel is scalar (a workgroup a (chunk, kv head, row), the kv head shared by its 8
query heads): ~34 MFLOP a row a layer (16 heads x 2,051 cells x 256 dims, scores and values), ~3.2 TFLOPS here
against CUDA's ~14 on the same rows. The gather copies each row's cells separately where CUDA copies a slice's
distinct kept blocks once (`gather_cells_shared`, qwen4exp Run 107). The masked cm2 kernel applies keep bits per
element and skips no tile, so taking it past 32K would read every position.

Next: a matrix-core kernel for gathered rows (a row's 8 query heads a kv head against its compact cache, as the cm2
prefill kernel tiles), measured bottom-up on the gathered shape first; then the shared gather.

## Run 56 - 2026-12-09 18:27 (committed)

Change (branch `perf/vulkan-qwen4-1m`): QSA's gathered prompt rows on the matrix cores. `paged_prefill_cm2_main.glsl`
under `QSA_ROWS` (`qsa_rows_cm2.comp`, `qsa_rows_cm2_quant.comp`): a workgroup takes one prompt row's query heads of a
kv head (16-row matrices, 8 heads and padding) and walks that row's kept cells in 32-position tiles, each cell read in
place through the row's block-table row (one row shared by a lone sequence's slice, so no upload a slice); masked past
the row's kept count. No compact cache, so a slice is bounded by its scores (`QSA_SLICE_BYTES`, 64-1,024 rows) rather
than 64. Qwen's gathered prefill takes it where `takes_qsa_rows` (cm2 kernels, 256-wide heads, no sinks or softcap,
compress ratio a multiple of 4); elsewhere (no cm2: the iGPU) the gather and `paged_decode` stay.

Found on the way:
- Workgroup-scope 16-row matrices over 4 subgroups came out wrong on the 3090's driver (max diff ~0.7 against the
  reference); 32 and 64 rows were right. Two subgroups (64 threads) with 16 rows are right: fewer than 8 rows a
  subgroup break, as 8 subgroups broke the cm2 matmuls.
- With 256-wide heads (Qwen4's), the tiny model's masked path (prompts within 16 budgets, the cm2 kernel with kept
  bits) scores apart from decode, on master too (step 1: decode -1.836, prefill -3.028). The masked kernel alone matches
  the CPU reference over the same cells (f16 and q8, groups of 8 and 2), so the cause is outside it; a CPU model at
  that shape loads with an 11-token context, so no model-level reference yet. Open.

Tests: `vulkan_qsa_rows_attend_their_kept_cells` (paged-attn: a prompt chunk's last rows, each its own kept cells,
gathered and masked against a CPU reference, f16 and q8 caches); `flash_next_vulkan_masked_and_gathered_prefill_
score_as_decode` now also runs 256-wide heads (gathered only, per the above). Vulkan suites pass.

A/B, alternated twice (`rows_ab.sh`; tok/s prefill / decode, 200 tokens):
```
                                   master 0586899fa     matrix-core rows
64K prompt, q8 K/V in VRAM         1,842 / 96.2         2,444 / 97.0
                                   1,876 / 92.5         2,446 / 95.9      (+31%; CUDA 3,072)
130K prompt, host K/V (262K load)  1,631 / 98.3         1,989 / 98.0
                                   1,646 / 98.3         1,965 / 110.1     (+21%; CUDA host 1,870)
```
Next: the 64K prompt's remaining gap to CUDA (~80%): the masked prompt attention (65 vs 33 ms per 1K tokens, Run 55)
and the quantized matmuls.

## Run 57 - 2026-12-09 19:37 (committed)

Question (#1194): with 256-wide heads, which side of the tiny model's masked-prompt mismatch (Run 56) is wrong?

Command: a scratch probe test (not kept) on the same checkpoint (`tiny_flash_next_shaped(SPARSE_BUDGET, false, 256)`,
`long_prompt()`, 12 greedy tokens), Vulkan in f32 and CUDA in BF16 (CUDA's tiny tests run BF16), each scoring the
tokens it decoded with one prefill:
```
step                     0      1      2      3      4      5      6      7      8      9      10     11
Vulkan decode          -1.33  -1.84  -2.09  -2.18  -1.47  -1.50  -1.45  -1.95  -2.66  -1.50  -1.70  -0.91
Vulkan prefill         -1.33  -3.03  -2.09  -2.17  -1.46  -1.50  -1.47  -1.96  -2.65  -1.49  -1.70  -0.91
CUDA decode            -1.42  -1.90  -1.97  -2.08  -1.59  -1.49  -1.46  -2.14  -2.71  -1.48  -1.69  -0.93
CUDA prefill           -1.42  -1.95  -2.01  -2.07  -1.58  -1.49  -1.50  -2.14  -2.75  -2.88  -1.61  -0.95
```
The same 12 tokens on both backends; Vulkan's prefill and decode each track CUDA's within BF16's noise, but for one
step each, and each backend's odd step is a different one (Vulkan 1, CUDA 9). Scoring decode by the prompt's GEMM
instead of the fused kernel on Vulkan left every number as it was, so the score kernel is not what differs.

Not a Vulkan fault: one position a backend jumping by ~1.2 at a step its own arithmetic picks is a near tie in this
random checkpoint's QSA (which block a row keeps), which a tiny model swings hard on. The 64-wide-head checkpoint
happens to hit none. Run 58 reworks the tiny test around this.

## Run 58 - 2026-12-09 19:37 (committed)

Question: can the tiny Qwen4 test still tell a broken kernel from a working one at Qwen4's shape (its purpose), given
Run 57's ties?

Break probes (scratch shader edits, each reverted) against the test as #1195 left it:
- The gathered rows' 16-row matrices over 4 subgroups (the driver bug of Run 56): caught, all 12 steps apart.
- The masked cm2 kernel ignoring kept bits, then masking every score: both passed. A trace of the QSA branches showed
  why: the masked prompt's scored rows (the generated tokens) land in the prompt's last chunk of 16 or fewer rows, which
  decode's gather serves, and the tiny model's one QSA layer is its last, so the masked rows' attention reaches only
  their own (unscored) logits. Decode prefills the same prompt with the same kernel, so a wrong masked kernel is wrong
  on both sides alike. The masked path was never checked end to end.
- A second model scoring with `with_max_prefill_chunk_tokens(16)` as a reference: identical to the last bit with
  the masked kernel broken, so prompt scoring does not take that cap; dropped.

Rework (`qwen4exp_text_tiny.rs`):
- `TinyShape`: the tiny default (4 heads over 2 of 64, indexer 2 of 16) and `QWEN4_SHAPE` (16 heads over 2 of 256,
  indexer 4 of 128, M-RoPE [11, 11, 10]: Qwen4 35B-A3B's), the latter with layers linear, linear, full, full, so a QSA
  layer's prompt rows reach the scored rows through the next. The GPU tests that check attention paths take it:
  CUDA's gathered prefill and host K/V, Vulkan's host K/V, and Vulkan's masked and gathered prefill (at both shapes).
- The masked case decodes 100 tokens from a 4-token prompt (within the dense length), so decode never runs the prompt
  kernels and the one prefill of the whole sequence runs the masked kernel over most rows.
- `prefill_tracks_decode`: within tolerance but for one isolated step, one more each 50, and the median within it.
  A healthy 100-step run at 256 puts two steps past 0.1 (0.125, and a 1.43 tie); f16 cache error over the long decode
  sets 0.1 there (0.02 still for the 12-step gathered case). CUDA's BF16 steps reach 0.185 at Qwen4's heads (a 1.14
  tie besides; median 0.063), so its tolerance is 0.25.
- Moved cases' peak VRAM re-measured alone: 430 and 495 MiB.

The same probes against the rework:
```
probe                                      case       steps apart    median gap
gathered rows, 4 subgroups                 gathered   12 of 12       5.04
masked kernel ignores kept bits            masked     88 of 100      1.86
masked kernel masks every score            masked     97 of 100      4.30
healthy                                    both pass
```

Also: `inference-vulkan`'s build script compiled its 298 shaders one `glslc` at a time (~2 min a shader edit, one core);
now a thread a job (`NUM_JOBS`): 7.7 s, 1,252% CPU.

## Run 59 - 2026-12-09 20:34 (committed)

Question: with gathered rows on the matrix cores (Run 56), should prompts switch from the masked path to the gathered
one sooner than 16 budgets (32K positions)? The masked kernel scans every position up to the context for each 8-row
tile; the gathered one reads each row's ~2,051 kept cells whatever the context.

Command: `gt_sweep.sh` (scratch), a temporary `PROBE_GATHER_BUDGETS` override of `QSA_GATHERED_PREFILL_BUDGETS`, q8
K/V in VRAM (70K context), master 9bd35b3df, one fresh server a threshold:
```
budgets   12K prompt     30K prompt     64K prompt     (prefill tok/s)
16        3,377          2,734          2,700
8         3,346          2,817          2,676
4         3,216          2,707          2,708
2         3,003          2,672          2,662
1         2,828          2,489          2,574
```
No gain: 16 is best or within noise everywhere, lower thresholds cost the shorter prompts most. Kept. Against CUDA
(q8, Runs 4 and 55): ~92% at 12K, ~83% at 30K, ~88% at 64K. Next: profile both backends at 30K to rank what is left.

## Run 60 - 2026-12-09 20:34 (committed)

Question: what is left between Vulkan and CUDA in a 30K prefill (the masked range), and does the q8 prompt attention's
per-workgroup decoding of the cache account for it?

Command: `pf30.sh` (scratch, as Run 55's `pf64.sh`): a 32,177-token prompt, q8 K/V in VRAM, master 9bd35b3df, Vulkan
profiled then CUDA under nsys (2,740 / 3,367 tok/s while profiled). ms per 1K tokens:
```
                          Vulkan                              CUDA
attention                 126.1 (paged_prefill_cm2_quant 120.8)  69.0 (flash_attn_ext_f16 63.7)
dense + MoE quant mm      122.0                               114.5
f32 matmuls                38.4                                29.4
GDN                        24.5                                28.1
hyper-connections          19.8                                16.7
total                     353.6                               297.5
```
At 30K the gap is the masked prompt attention. The q8 kernel decodes K and V in each workgroup, which covers 8 rows,
so a 2,048-row chunk decodes the context ~256 times; CUDA converts the q8 cache to f16 once and runs its f16 kernel.

Changes (branch `perf/vulkan-qsa-gather-threshold`):
- `kv_dequant_f16.comp`: a quantized cache's first `context` positions as an f16 cache in vLLM's layout, blocks in
  order, values still rotated as stored (a thread a position, kv head and 8 dimensions). `paged_prefill` takes it from
  64 rows (`DEQUANT_PREFILL_MIN_ROWS`) while the copy stays under 1 GiB, where the device has the f16 cm2 kernel; the
  query is still rotated and the output unrotated by the quantized shape. Every model with a quantized cache gains.
- The cm2 prompt kernel reads a tile's kept bits once (a word a row: a tile is 32 positions from a multiple of 32)
  into shared memory, not once an element from global memory, and skips a tile none of its rows keeps.

Precision: with the copy off, the tiny Qwen4 test's q8 case gives the same numbers to the last digit, as both kernels
round each value to f16 before the same matrix arithmetic. (That q8 case fails the tie allowance either way: a near
tie at one step changes the first QSA layer's output there, so the second QSA layer's K/V for that position differs
and later rows keeping it differ too, 5 steps in all; it is not added to the test. The kernel test now runs the
quantized cases at 72 rows, past the copy's threshold.)

Profile with the copy, 30K: attention 106.4 (`paged_prefill_cm2` 100.8, `kv_dequant_f16` ~1), so decoding was a small
part; the f16 kernel's own rate (Run 49) is what is left. Prefill A/Bs (tok/s, q8 in VRAM, 12K / 30K / 64K):
```
master 9bd35b3df    3,367 / 2,728 / 2,699    2,813 / 2,698 / 2,543
f16 copy            3,463 / 2,837 / 2,751    3,459 / 2,837 / 2,731     (+3-5%)
f16 copy            3,471 / 2,830 / 2,655    3,360 / 2,579 / 2,654
+ tile skipping     3,395 / 2,870 / 2,758    3,387 / 2,827 / 2,636     (~+1%: a workgroup's 8 rows keep most tiles)
```
Next: the decode-side fixes held against the prompt path. Scoring with 16+ rows still gathers every pooled key,
concatenates the halves, widens f16 to f32 and runs an f32 GEMM (`scores_gemm`): part of the f32 matmuls' 38 vs 29.

## Run 61 - 2026-12-09 20:34 (committed)

Question: is Run 60's tile skipping right? Its model A/B gained ~1%, too little for what the skipping should save.

Command: `prompt_attention_throughput` (f16 and quantized caches, no kept bits), run against master's shader and the
skipping one:
```
f16 cm2, 2,048 rows over   2K       6K       12K     TFLOPS
master 9bd35b3df           29.5     36.0     38.9
Run 60's skip              18.2     19.2     19.3
kept words staged, no skip 28.7     36.4     37.7
```
Run 60's skip (a `continue` at the top of the tile loop) halved the kernel's rate even with no kept bits, so every model's
prompt attention would have lost half; staging the kept words alone costs nothing. That the masked QSA rows still gained
~1% at half the rate a tile means they skip about half their tiles.

Change: the tile loop walks a list. A workgroup first flags each tile of a batch of 256 (one kept word a row, OR-ed over
its rows; every tile without kept bits), one thread compacts the flags in order into a shared list (`list_tiles`), and
the loop runs over the list: uniform control flow, no skip inside it, the tiles in the same order every run. Bench back
to 29.0 / 34.9 / 37.6 (f16) and 20.2 / 23.3 / 23.4 (q8, which the f16 copy now bypasses). Tests pass (kernel tests,
masked and gathered, f16 and quantized; the tiny Qwen4 prefill checks).

Model A/B, alternated twice (tok/s, q8 in VRAM, 12K / 30K / 64K):
```
f16 copy (Run 60)   3,395 / 2,665 / 2,606    3,462 / 2,569 / 2,583
+ tile list         3,536 / 3,168 / 2,912    3,505 / 3,144 / 2,914    (+20% at 30K, +12% at 64K)
CUDA (q8)           ~3,690 / ~3,340 / 3,072
```
Vulkan q8 prefill is now ~95% of CUDA's from 12K to 64K.

## Run 62 - 2026-12-09 20:50 (committed)

Question: can Vulkan decode replay (opt-in since #1142, ~+8% on Qwen4 in Runs 45 and 54) be on by default for Qwen4?

The whole Vulkan suite under `INFERENCE_VULKAN_REPLAY=1`: 103 of 104, the failure `flash_next_vulkan_kv_on_host_
decodes_as_in_vram` (Qwen4's shape, a host K/V): decoding matched, but the host model's next prompt scored wrong from
row 1 (99 of 100 rows, up to 4 nats), the VRAM model right. Narrowed by probes: not the prefix cache (off: same), not
the kept-block cache (off: same); a fresh identity table in `stage_vulkan_host_pages` instead of the cached
`identity_u32` one: passes. The cached identity's memory was being overwritten: a capture's temporaries, dropped by the
code once recorded, went back to the pool while the capture held them, and the pool hands a buffer used by one stream
alone back out at once (stream-ordered reuse); a later `identity_u32` took one, and every replay wrote it again.

Changes (branch `perf/vulkan-replay-default`):
- `Held` gets a `captured` flag, set by `end_capture` on every allocation a capture retains; the pool's early,
  same-stream reuse skips a captured allocation (idle, once the capture drops it, it is reused as before). Test
  `a_capture_keeps_its_buffers_from_the_pool` fails with the old rule ("a live capture's buffer was handed out again").
  The bug could corrupt any buffer reused so, on any model under replay.
- Replay is chosen per model: `replays_vulkan_decode` (model traits, false by default; Qwen's text model where it has
  QSA, i.e. Qwen4 and Flash-Next, the models measured under replay), through the pipeline (`chains_decode_steps` and
  the decoder's replay take it). `INFERENCE_VULKAN_REPLAY=1` / `0` still turns it on / off for every model; decode
  metadata stages on the host once a replaying model has asked.

Vulkan suite with the default (the tiny Qwen4 models now replay): 105 of 105. Real Qwen4 (UD-IQ4_XS, q8 K/V), one binary,
`INFERENCE_VULKAN_REPLAY=0` against the default, alternated twice (`rp_check.sh`):
```
                                    eager                      replay (default)
short prompt, 300 tokens            a6b717913e2f               a6b717913e2f      (sha1 of the greedy text, both rounds)
12K prompt, 200 tokens              17b122d865fe               17b122d865fe
30K prompt, host K/V                3d3bafe4105a               3d3bafe4105a
second 30K prompt, same server      85d0b51c3092               85d0b51c3092
steady decode (1,500 tokens)        111.5 / 106.5 tok/s        121.5 / 117.4     (+9.5%)
```

## Run 63 - 2026-12-09 21:39 (committed)

Question: where does Vulkan stand against CUDA on master 0cb52bc96 (#1197, #1198 in), 0 to 262K and with expert offload?

Command: `final.sh` (scratch), one master binary, Vulkan then CUDA, Qwen4-35B-A3B: (A) UD-IQ4_XS, q8 K/V in VRAM, 70K
context, prompts from wikitext-2 train, 200 tokens greedy, and a steady 1,500-token decode; (B) the same over a host
K/V, 262K load; (C) UD-Q5_K_S on the default plan (experts offloaded: 200 / 208 cached a layer, q3 K/V, 32K).
```
                                  Vulkan (prefill / decode)   CUDA                 Vulkan / CUDA
A  2K prompt                      3,413 / 124.3               3,915 / 127.4        87% / 98%
A  12K                            3,771 / 123.8               3,964 / 120.3        95% / 103%
A  30K                            3,316 / 122.9               3,401 / 120.2        97% / 102%
A  64K                            2,885 / 115.3               3,085 / 120.2        94% / 96%
A  steady decode                  121.4                       127.2                95%
B  130K, host K/V                 2,404 / 110.6               1,930 / 113.6        125% / 97%
B  254K, host K/V                 1,532 / 99.5                1,598 / 106.4        96% / 94%
C  12K, experts offloaded         1,852 / 23.5                2,881 / 103.4        64% / 23%
C  30K                            2,109 / 73.2                2,861 / 109.2        74% / 67%
C  steady decode                  23.4                        117.0                20%
```
(C) regressed with #1198: Qwen4 now replays, and replayed offload decode ran 19.6 / 20.2 tok/s against 82.7 / 82.3
with `INFERENCE_VULKAN_REPLAY=0` and 83.7 / 86.8 on the morning's master; its greedy text also differed from eager.

Why: an offloaded layer's forward first admits (on the host) the routes earlier forwards logged, recording copies of
up to 4 missed experts into the least recently used slots and rewriting its routing tables, then records a copy of
its own routes to host memory. A capture froze both: every replay repeated the capture-time step's fills
(`index_b32`, 2.8 s of each 5 s profile window) and table writes, the host never ran admission again nor read the
routes, so the cache stopped adapting and more routes took the slow host stack (99-120 us a matvec against ~10 from
the cache). CUDA's offload captures cleanly because a step never waits on nor is written by the host: its routing table
is in mapped host memory, a doorbell thread runs the misses on the CPU, a fill worker copies on its own stream.

Change (branch `feat/vulkan-replay-offload`): a captured forward of offloaded experts admits nothing and keeps its
routes tensor, keyed by the capture's serial (`capture_serial`, bumped by `begin_capture`); around each replay the
pipeline calls the model's hooks (`before_vulkan_replay`: each offloaded layer admits the landed routes, the fills and
table writes ordered before the replay; `after_vulkan_replay(serial)`: each copies that capture's routes out, ordered
before the next replay rewrites them). Test `replayed_steps_admit_their_routes` (a captured forward replayed with new
routes matches the resident experts each step, and an expert every replay routes to, uncached at first, is admitted;
without the hooks: "never admitted").

UD-Q5_K_S offloaded on Vulkan, greedy text sha1 and steady decode:
```
eager (INFERENCE_VULKAN_REPLAY=0)   bafe5bef5b9f / 099a1094b887    86.2 / 86.1 tok/s
replay with the hooks               bafe5bef5b9f / 099a1094b887    91.8 / 93.0 tok/s   (+7%, master: ~20)
```
Left: with experts offloaded Vulkan decodes at ~79% of CUDA's 117 and prefills at 64-74%; with them resident every
row is within 87-103% (the 2K prefill lowest).

## Run 64 - 2026-12-09 22:38 (committed)

Question: with experts offloaded (UD-Q5_K_S, default plan), where does Vulkan decode lose to CUDA (~92 against 117
tok/s after #1199)?

Command: `off_prof.sh` (scratch): Vulkan under `INFERENCE_VULKAN_PROFILE` (replay), CUDA under nsys, steady decode;
Vulkan's pure-decode windows summed by kernel and shape. GPU per token: Vulkan ~10.8 ms, CUDA 7.8 (both GPU-bound).
```
us a token                                   Vulkan                 CUDA
MoE: misses (Vulkan: GPU over PCIe)          443                    (CPU, beside the GPU)
MoE: cached experts                          1,227                  ~1,180 (all MoE matvecs)
MoE: fills                                   254 (decode stream)    (own copy stream)
doorbell add                                 -                      252
dense Q8_0 matvecs                           ~5,200                 ~3,500
  of them the exact (hyper read) matvec      2,354                  903 (q8_0_exact_rows, both shapes)
     m=8192 k=256, 81 a token                1,690 (20.9 us, ~107 GB/s)
     m=256+4 k=8192, 80 a token              663 (8.3 us, ~270 GB/s)
```
Ruled out first (the user asked how CUDA lays memory out): both plans hold q3 K/V (160 MB of it on the host), 32K,
200 / 204 cached experts a layer; a probe counting `Buffer::exact` weights placed in host memory found none; fewer
cache slots made decode slower (200: 89.7, 180: 87.0, 160: 82.6 tok/s), so no weight spills. The architectural
differences (CUDA runs misses on the CPU, fills on its own stream, admits the current step's misses with GPU-stamped
recency; Vulkan reads misses over PCIe, fills on the decode stream, admits from route logs a step or more late) cost
~0.5 ms here; the larger part is the exact Q8_0 matvec, a resident model's kernel too.

`mat_vec_exact_q8_0.comp` gave every weight row a 256-thread workgroup, 8 threads a 32-value block: a 256-column row
(8 blocks) kept 64 threads busy and paid a whole workgroup's reduction, 8,192 workgroups a call. Change (branch
`perf/vulkan-exact-q8-rows`): `group_rows` rows a workgroup, each at least 64 threads (a whole subgroup on any device),
4 for 256 columns, 1 for long rows; each row's subgroups reduce on their own, and threads past the last row only reach
the barrier. Test `vulkan_exact_q8_0_matvec_keeps_f32_activations` also runs 256 columns at 7 and 259 rows (last
workgroup part empty) and the paired weights across a workgroup; a reduction ignoring a thread's row fails it.

Steady decode A/B, alternated twice (tok/s):
```
                         before (master + #1199)   packed rows
UD-Q5_K_S offloaded      89.7 / 89.4               98.7 / 98.3     (+10%; CUDA 117)
UD-IQ4_XS resident       117.0 / 120.0             121.5 / 121.1   (+2.4%; CUDA 127)
```
Next: the offload path itself, against CUDA's: miss rates on the same prompt (admission lag), fills off the decode
stream.

## Run 65 - 2026-12-10 08:56 (committed)

Question: after #1200, what is left of offloaded decode's gap (98.5 against CUDA's 117 tok/s), and is it the
expert cache's hit rate (the user: CUDA swaps hot experts back to the GPU so few miss)?

Miss rates (probe binary, cumulative misses printed each second, the same greedy 1000-token decode, UD-Q5_K_S,
default plan): Vulkan 1,679 misses (1.7 a token, 0.5% of routes), CUDA 1,457 (1.5, 0.5%). Admission from late route
logs costs Vulkan almost nothing in hits.

Upper bound on the host-stack pass: a throwaway build dropping it (wrong output) decoded 101.2 / 106.2 against
98.8 / 98.8 tok/s: +2-7%. The pass runs every layer every token although ~0.04 routes a layer miss.

Resident against offloaded, profiled with replay off (the profiler does not see replayed steps; a replayed
`INFERENCE_VULKAN_PROFILE` run caught 31 decode tokens in 7.8 s): K/V type does not matter (IQ4_XS resident at q3 115.3,
q8 114.2 tok/s profiled). UD-IQ4_XS and UD-Q5_K_S differ in their dense types (IQ4_XS has Q5_K/Q6_K dense projections,
Q5_K_S Q8_0), so the diff splits into offload bookkeeping, ~0.85 ms a token (`index_b32` table lookups +331 us, host
passes ~280 us, their conversions and sums ~260 us), and dense Q8_0 matvecs, ~4.6 ms a token against CUDA's ~3.5:
```
Vulkan, offloaded, replay off       calls   us each   GB/s
glu_mat_vecs_q8_0_q8 m=512 k=2048   40      12.2      91    (CUDA fused GLU ~3.9 us)
exact m=8192 k=256                  81      9.9       224
exact m=256+4 k=8192                80      8.6       262   (CUDA q8_0_exact_rows: 5.6 us a call on average)
mat_vecs_q8_0 m=2048 k=512          40      4.3       262
```
`vulkan_decode_matvec_bandwidth` now rotates 8 copies of the exact and GLU weights (one 2.2 MB weight stayed in L2:
the GLU took 6.2 us GPU time alone against 12.2 in the model) and times the single 8192 x 256 exact read too. GPU time
(`INFERENCE_VULKAN_PROFILE` on the bench), from memory:
```
                         before   after
glu q8_0 2 x 512x2048    7.1      6.2    one row a workgroup (512 workgroups, not 256) where the output is quantized
exact 8192 x 256         10.9     9.6    accumulator loops unrolled to constant bounds (a push-constant bound
exact 256+4 x 8192       9.1      8.3    indexed the f32 array dynamically)
```
Dead end: 32 threads a short row (CUDA's warp a row) instead of 64 changed nothing (9.6 / 8.3).

Steady decode, alternated twice (tok/s): UD-IQ4_XS resident 121.8 / 121.2 -> 123.5 / 123.5 (+1.6%), UD-Q5_K_S
offloaded 98.4 / 98.6 -> 98.9 / 99.3 (+0.6%).

Side finding: the bench with the extra weights aborts about 3 runs in 4 after it passes ("corrupted double-linked list",
"double free or corruption"), with or without the profiler. gdb: the abort is in a driver thread (`start_thread` ->
libnvidia-glcore -> `_nv002nvvm` -> libnvidia-gpucomp -> free) compiling while the process exits; our pipeline builds are
scoped threads, all joined. The driver recompiling a hot pipeline in the background, racing exit, is the likely cause;
not chased.

Next: the offload bookkeeping (one pass over cache and host stack, not two), then the exact matvec's remaining 2x.

## Run 66 - 2026-12-10 08:56 (committed)

Question: does one pass over the cache and the host stack (instead of a pass each, summed) take back the offload
bookkeeping Run 65 measured (~0.85 ms a token, upper bound +2-7%)?

Change: `moe_mat_vecs_split_*` (the expert matvec with SPLIT): a route id at or past `host_base` reads a second binding
(the host stack) at that id less `host_base`; the pick is uniform across a workgroup, so the wide loads stay
(`wide_words.glsl` reads the second binding as wide too). The offloaded layer keeps a third table, expert -> cached slot
or `slots + expert`, written beside the other two on each fill, and a step of at most `SPLIT_MAX_ROUTES` (64, the
matvec's reach: decode and verify steps) takes one pass and one lookup; a prompt keeps the two passes. No MXFP4 variant:
a host stack never holds MXFP4 (its blocks are widened on the copy).

Tests: `vulkan_split_expert_matvecs_read_both_stacks` (every type a host stack holds, random blocks, the host stack in
host memory, 8 and 64 routes and one expert's 8, both x layouts, against one stack of both); a kernel ignoring
`host_base` fails it and `offloaded_experts_match_resident_ones`.

Steady decode, alternated twice (tok/s):
```
                         before (Run 65)   one pass
UD-Q5_K_S offloaded      100.7 / 99.4      103.8 / 105.2   (+4.9%; CUDA 117)
UD-IQ4_XS resident       124.2 / 123.2     124.2 / 123.5   (unchanged, as expected)
```
Offloaded decode stands at ~89% of CUDA (79% before #1199's follow-ups began). Left: the dense Q8_0 matvecs (exact
reads ~2x CUDA's, Run 65), then offloaded prefill (77% of CUDA at 12K).

## Run 67 - 2026-12-10 08:56 (committed)

Question: why is the exact Q8_0 matvec (the hyper-connection reads) ~2x CUDA's time, and what layout closes it?

Probes on `vulkan_decode_matvec_bandwidth` (`INFERENCE_VULKAN_PROFILE=1`, GPU us a dispatch; a tiny dispatch such as
`quantize_q8_1` reads 3.8 here, so ~3.5 of each figure is the profiler's per-dispatch floor). Results wrong in the
probes, timing only:
```
                                                         8192 x 256   256+4 x 8192
8 lanes a block (as merged, #1200)                       9.6          8.3
  activations not read (a constant)                      8.7          6.4
1 lane a whole block, rows within a subgroup by shuffles 9.2          9.8
  int8 -> float conversions dropped                      8.7          8.9
  activations not read                                   5.4          5.8
  restrict on W and X                                    9.2          9.4
  activations staged in shared memory (16 KB)            10.8         20.3   (occupancy: the long rows' 260 groups)
2 lanes a block                                          6.9          7.3
4 lanes a block                                          6.6          6.5
```
Read: not ALU (dropping the conversions ~0.5) and not `restrict`. A whole block a lane frees the weight side (8.7 ->
5.4 without activations: more loads in flight a thread, no barrier for short rows) but strides each lane's activation
reads 128 bytes apart, uncoalesced (+3.8). Four lanes a block, 8 values each, keeps most of both. Shared-memory staging
costs the long shape its occupancy, which it needs (latency bound: one row a workgroup).

Change: `mat_vec_exact_q8_0.comp` takes a block in 4 lanes of 8 values; a row within one subgroup (short rows: 8 blocks
-> 32 threads, 8 rows a workgroup) sums by `subgroupShuffleXor`, no shared memory or barrier, lane m writing activation
row m's sum (so a row takes at least `MAX_ROWS` threads); longer rows keep the shared-memory sum. Test
`vulkan_exact_q8_0_matvec_keeps_f32_activations` adds a one-block row (32 columns, 8 threads a row, 32 rows a group);
a shuffle reduction stopping one step short fails it.

Steady decode, alternated twice (tok/s):
```
                         one pass (Run 66)   exact 4 lanes a block
UD-Q5_K_S offloaded      105.1 / 103.2       107.5 / 106.9   (+2.9%; CUDA 117: 92%)
UD-IQ4_XS resident       123.7 / 119.1       124.6 / 125.4   (+2.6%, the first pair's 119.1 noisy; CUDA 127: 98%)
```
Next: the shared expert's Q8_0 GLU (6.2 us against CUDA's ~3.9, the same u16 reads of 34-byte blocks), then offloaded
prefill (77% of CUDA at 12K).

## Run 68 - 2026-12-10 09:59 (committed)

Question: what holds the shared expert's Q8_0 GLU (int8 output, 2 x 512 x 2048) at 6.2 us?

Probes on `vulkan_decode_matvec_bandwidth` (GPU us a dispatch, results wrong in the probes):
```
GLU q8_0 int8-out (shared expert, 512x2048 x2), bench GPU us: base 6.2-6.3 (wall 7.6); MATVEC_THREADS 64: 7.6 (slow per-thread
quantize tail, THREADS != QK); Q8_OUT undefined (probe, no int8 output): 3.1 GPU / 4.5 wall but only 510 of 2040 dispatches
after a barrier (base 2040): the done counter chains consecutive calls, so the probe's figure is overlapped, not comparable.
Fair probe (context.rs hazard check forced true: a barrier before every dispatch): base GLU 6.6 GPU / 7.9 wall, no int8 tail 5.5 / 6.7.
The fused int8 tail costs ~1.1 us, against 3.4 for a separate quantize_q8_1: fused stays. Profiler floor: quantize_q8_1 (tiny)
reads 3.4 us, mat_vecs_q8_0 2048x512 3.8, so the per-dispatch GPU figures carry ~3 us that nsys kernel durations on CUDA do not;
"2x CUDA" per kernel overstates; the end-to-end ratio (92% offloaded, 98% resident) is the honest measure.
```
Kept as is. The per-kernel GPU figures carry the profiler's ~3 us floor, so the end-to-end ratios are the measure.

## Run 69 - 2026-12-10 09:59 (committed)

Question: where does offloaded prefill (UD-Q5_K_S, default plan: 200 of 256 experts cached a layer) lose to CUDA?

Profile of three ~12K prompts (`INFERENCE_VULKAN_PROFILE=1`, GPU ~92% busy, 391 ms of GPU work per 1K tokens): MoE
matmuls 191 ms of it. By pass, the host stack's down projection (`moe_mm_cm2_q6_k_n16 m=2048 n=32768 k=512 e=256`)
takes 3.7-7.0 ms a dispatch against 0.26 ms for the cache's (`e=200`): a 4,096-token chunk routes each of the ~56
uncached experts ~128 times, and the tiled kernel reads an expert over the bus once per 16-route tile.

Upper bound, a throwaway build without the prompt's host pass (wrong output), alternated twice (tok/s, 3 prompts):
```
master          1,976 / 2,262 / 2,558     1,970 / 2,264 / 2,567   (rises as the cache adapts across prompts)
no host pass    3,414 / 3,309 / 3,329     3,417 / 3,301 / 3,335   (CUDA 12K: 2,881)
```
The host pass is the whole gap.

Try 1, staging (branch `perf/vulkan-offload-prefill`): a prompt of at least 4,096 routes copies the layer's uncached
experts into device memory shared by all layers (`BlockWeight::uninit`/`view`), a table points their routes there,
and the second pass reads the copy. Greedy 64-token continuation of a fresh 12K prompt identical to master's.
```
staged, a copy an expert          2,364 / 2,307 / 2,370     2,369 / 2,278 / 2,367
staged, one copy a projection     2,184 / 2,128 / 2,248     2,288 / 2,237 / 2,300   (master that round: 1,818 /
                                                                                     2,129 / 2,455; a slower round)
```
Flat across prompts, behind master by the third. The link is PCIe gen 3 x16 (`nvidia-smi`): ~130 MB of uncached
experts a layer at ~12 GB/s is ~11 ms, 3 chunks x 40 layers a 12K prompt, ~1.3 s, serial with the compute. Batching
the copies changed nothing: bandwidth bound. Copying everything uncached costs as much as the tiled re-reads once the
cache has adapted; it wins only on a cold cache.

Ways on: (a) overlap the copies with compute (the next layer's staged on another stream while this one computes:
~30 ms of compute a layer-chunk hides ~11 ms of copy; double-buffered, ~260 MB of VRAM), (b) larger prompt chunks for
offloaded layers (the copy amortized over more tokens), (c) CUDA's route: the misses computed on the CPU.

Larger prompt chunks (`--max-prefill-chunk-tokens`, one round, tok/s): master 8,192 1,893 / 1,945 / 2,261, 12,288
1,869 / 1,673 / 1,867; staged 8,192 2,191 / 2,081 / 2,142, 12,288 2,127 / 1,804 / 1,833. Both slower than at 4,096:
(b) is out. Greedy continuations differ between runs of master itself (d290... in one round, 6766... in the next): the
cache's contents depend on when route logs land, and the two passes' split changes the order routes are summed in, so
text comparisons between offloaded runs are not exact.

## Run 70 - 2026-12-10 09:59 (committed)

Question: does staging the next layer's uncached experts while this one computes (the user: the memory comes back once
decode resumes) take back the prompt's host pass?

Try 2, overlapped: each offloaded layer links the next built on its device (`next`); a long prompt's layer, after its
passes, admits the next layer's misses and stages its uncached experts into fresh pool buffers on another stream,
submitted at once; the next layer reads them if its uncached set is unchanged (else stages in place), and a decode step
or a replay drops them (pool memory again). Layer 0 stages in place each chunk.

On a second compute queue (`stream_scope`): 1,927 / 1,893 / 1,930 and 1,932 / 1,865 / 1,908 tok/s, worse than staging in
place. Profile: the compute stream's kernels all slowed (`moe_sort` 13.4 -> 38.5 ms per 1K tokens, `mul_mm_cm2_q8_0`
53.5 -> 69.1, `convert_f16` 6.4 -> 14.5): a copy on a compute queue shares the SMs with the kernels.

On a transfer queue: `Context` now takes a transfer-only family's queue where a discrete device has one (the copy
engines) as one more lane, which model streams never get (`transfer_scope`; barriers there name transfer stages alone);
buffers are shared by both families (`VK_SHARING_MODE_CONCURRENT`), so no ownership transfers. 12K prompts, tok/s:
```
master                 1,793 / 2,139 / 2,430     1,825 / 2,138 / 2,361
staged on transfer     2,824 / 2,814 / 2,796     2,904 / 2,851 / 2,900     (CUDA 12K: 2,881)
```
Greedy 64-token continuation of a fresh 12K prompt identical to master's. Test `staged_prompts_match_resident_experts`
(two layers built in turn, a 1,024-token prompt through each: the first stages in place and prefetches the second's,
which reads the prefetch; a decode step after drops it): a staged table one expert off fails it.

Decode and a ~30K offloaded prompt, alternated twice (tok/s; the card ran slower all evening, master's IQ4_XS decode
116-117 against 124 this afternoon):
```
                         master            staged on transfer
UD-IQ4_XS resident       116.1 / 116.8     116.6 / 117.1     (unchanged)
UD-Q5_K_S offloaded      102.1 / 104.2     102.7 / 103.6     (unchanged)
UD-Q5_K_S 28K prompt     2,026 / 1,914     2,605 / 2,605     (+33%; CUDA 30K: 2,861)
```
Offloaded prefill: 12K level with CUDA, 30K at ~91%. The staging buffers live only while a prompt runs (pool memory),
inside the activation reserve the plan already keeps; the expert cache keeps its slots.

## Run 71 - 2026-12-10 12:17 (committed)

Question: what is left of offloaded decode's gap to CUDA at the same offload, and how much of it is misses vs fills?

The default plan now caches 184-192 of 256 experts a layer (desktop apps hold ~1.8 GB of the 3090; Runs 64-65 had
200-204), so CUDA's 117 tok/s was not a like-for-like target. Same binary, same desktop, UD-Q5_K_S, steady 1000-token
greedy decode (scratch `q5_dec.sh`, `--moe-expert-cache` pinned where given):
```
default plan       CUDA 113.7 / 111.1 (192 slots)     Vulkan 105.9 (188 slots)
176 slots          CUDA 112.7 / 113.3                 Vulkan 102.5 / 103.7      (gap ~9.5%)
```
CUDA barely moves from 192 to 176 slots; Vulkan loses ~2.5 tok/s for about one more miss a token.

Counting probe (temporary statics in `admit`), 176 slots, per token over 40 layers: 4.4 misses (1.4% of routes),
3.6 fills, `admit` 0.15 ms of host time (0.08 ms of it recording fills: ~20 us a fill, serial before each replay).
At ~2.16 MB a Q5_K expert, misses + fills move ~17 MB a token over the PCIe gen 3 link (~1.4 ms at 12 GB/s).

Bounds at 176 slots, alternated twice (tok/s; wrong output except base):
```
base (fills on the decode stream)          104.6 / 103.8
fills' copies skipped (tables as usual)    107.2 / 109.0     (+3.7%)
missed routes skipped                      107.7 / 107.4     (+3.2%)
both                                       110.2 / 110.8     (+6%; CUDA 113: the ~2% resident kernel gap is the rest)
```
Fill caps (`MAX_FILLS_PER_FORWARD` 4 -> 2 / 1): 101.9-103.1, no change (fills -15%, misses +15%: bus bytes about
equal).

Fills on the transfer queue (`fill_async`: the slot evicted at once, its copy on the copy engines after a mark of the
work recorded so far, opened by a later admit once landed; at most 4 pending), alternated twice:
```
master fills, misses skipped           105.9 / 106.2
transfer fills, misses skipped         107.9 / 110.3     (level with skipping both)
transfer fills, misses real            103.3 / 103.6     (no gain, as in the first try)
```
Off the decode stream the fills are free, but only once the misses stop reading over the bus inside the kernels: the
two contend for the link. The lever is the misses' bus reads (CUDA runs them on the CPU) or the fills' (a miss already
reads its expert over the bus; the kernel could write it into a victim slot as it reads, a fill at no bus cost).

## Run 72 - 2026-12-10 12:17 (committed)

Question: does admitting decode misses on the device (the matvec that reads a missed expert over the bus copies it into
a slot as it reads, so a fill costs no second bus read and no host recording) take back Run 71's fill cost?

Change (branch `perf/vulkan-offload-decode-misses`): `moe_offload_route` replaces the decode's table gather. One
workgroup looks each route up in `table`, then gives up to 4 misses a victim slot the host offered (`victims`; a
victim is skipped while a route of the step reads its slot), rewrites `table`, `cache_table`, `host_table` and the
slots' `owners` on the device, and writes the admissions (slot, expert) and each route's `dst`. The split matvecs take
`dst` and a write-only alias of the cache stack: a workgroup of an admitted route copies its rows raw from host memory
into the slot, then reads them back from there after a barrier. The host follows the admissions through a copy of
them (never dropped), offers the used victims' entries again once they land, keeps offered slots out of its own
fills, and waits for every admission before a long prompt's staging reads its view of the slots.

Steps (176 slots, steady 1000-token decode, tok/s):
```
first try: copy loop reads host memory, compute reads it again     master 103.1 / 104.1    device 106.1 / 104.7
  copy writes zeros instead (wrong output, no second read)          dev 104.6 / 106.6       zero-copy 108.5 / 109.7
  -> host memory is not cached on the GPU: the second read crossed the bus again
copy, barrier, compute from the slot (3 rounds)                    master 103.8 / 103.9 / 104.0    device 106.8 / 106.0 / 106.0
copy batched (16 / 4 loads a thread before storing)                 16: 104.8 / 103.9 against 106.8 / 106.5 (registers); 4: level
copy in u32s                                                        106.1 / 106.9 / 106.7 against 106.9 / 107.5 / 106.6: level
```
Kept: the plain u16 copy, barrier, compute from the slot: +2.3-3% at 176 slots (CUDA ~112.5; gap ~9.5% -> ~6%).
Default plan, alternated twice: decode 105.0 / 106.5 -> 107.9 / 107.3, three ~12K prompts level (2,530-2,920 against
2,730-2,950), decode after the prompts level (108); greedy text coherent (offloaded runs differ between themselves).

Tests: `staged_prompt_follows_device_admissions` (decode steps admit on the device, a staged prompt follows with
nothing read back in between) fails with the host's wait for the admissions removed (prompt off by 11,546 of 16,620);
the decode tests fail with the copy writing zeros.

Left: the misses' own bus reads (Run 71's ~3%; CUDA runs them on the CPU) and the ~2% kernel gap a resident model
shows.

## Run 73 - 2026-12-13 12:54

Question (#1205): where does the 2K resident prompt stand after #1245-#1255, and what is left of the 87%?

Command: `inference bench [--vulkan] --format gguf -m Qwen4-35B-A3B-GGUF/UD-IQ4_XS -f "<shard 1>;<shard 2>"
--prompt-len 2048 --gen-len 16 --iterations 5`, master b590e2b73 built `cuda,vulkan`, CUDA and Vulkan alternated twice.

With the default plan CUDA fails every prompt of 1024 tokens or more with `CUDA_ERROR_OUT_OF_MEMORY` (512 runs). The
KV cache fills free VRAM (3469 MB, 172K tokens) behind a 32 MB predicted activation reserve; the LAN server's Dec 10
binary (87e4a741a) fails the same way, so it predates this week. Free VRAM ~23.7 GB before load. GPU memory sampled
every 50 ms at a 32K cap: a 512 prompt peaks ~290 MB over the loaded plateau, 1K ~420 MB, 4K/8K plateau 700 MB higher
(the pool keeps it). The reserve is the loader's `max_batch * heads * min(seq, ATTENTION_CHUNK_SIZE)^2`, which says
nothing about the MoE or GDN chunk transients. Vulkan sizes its cache smaller (64 MB reserve, 1124 MB KV) and runs.

So both backends at `--pa-context-len 32768` (tok/s, TTFT row = prompt throughput):
```
          CUDA          Vulkan
round 1   4486.7 +- 7   4136.7 +- 163
round 2   4499.5 +- 7   4101.6 +- 225
decode    124.0 / 126.4 126.5 / 125.3
```
2K prompt: Vulkan ~92% of CUDA (the issue's 87% measured 3,413 / 3,915 on Dec 10, before #1251's split-K and the kit
rounds). Vulkan's per-iteration spread is 20-30x CUDA's. Next: per-kernel time of one 2K prompt on both.

## Run 74 - 2026-12-13 13:30

Question: is CUDA's out-of-memory on the default plan (Run 73) a regression? It shows Qwen4 failing a 1K prompt where
it ran 1M-token contexts last week.

CUDA, master b590e2b73, UD-IQ4_XS, 2K prompt, `bench --prompt-len 2048 --gen-len 16 --iterations 3`:
```
load                                     VRAM K/V             host K/V              2K prompt
--pa-cache-type q8 --pa-context-len 70000  770 MB, 70,048 tok   342 MB              4,508 tok/s
--pa-kv-on-host                          3,041 MB             25,600 MB, 1,048,576  4,431 tok/s
--pa-cache-type q8                       3,361 MB, 305,888    1,493 MB              CUDA_ERROR_OUT_OF_MEMORY
(default)                                3,361 MB, 166,816    814 MB                CUDA_ERROR_OUT_OF_MEMORY
```
#1115's own build (d25e4952e, the 1M commit), default plan: the same 32 MB reserve, 3,352 MB for 166,368 tokens, the
same OOM. Not a regression in that range: the 1M runs used `--pa-kv-on-host`, Run 63 a 70K q8 cache. A plan that sizes
the VRAM cache to free memory has never left room for the prompt's transients (~420 MB at 1K, ~700 MB from 4K, Run
73), and the CUDA prompt preflight does not save it. Next: why the preflight misses, then a reserve that covers it.

The router kernel (Run 73's lead, branch `vulkan/qwen4-short-prompt` 2307b1847): exact f32 products now take
`matmul_f32_split[_vec4]`, 128 x 64 tiles of 8 x 8 a thread, BK 32, four-float loads where both operands run along k,
k split across grid z by #1251's residency rule (82 units x 2 workgroups: 5 splits at 2048 x 256) and summed in order
by `split_k_sum` (moved to the base kernels). `exact_f32_router_compare`, against the f64 product (all within 1e-5):
```
tokens x experts x k   shipped (split)   tiled 32x32   tiled 64x64
32 x 256 x 2048        31.9 us           108.9         208.5
128 x 256              34.8              107.6         199.0
512 x 256              50.6              194.0         238.1
2048 x 256             183.2             598.1         378.8
2048 x 128             99.2              357.3         250.2
8192 x 256             753.5             2123.9        1278.4
2048 x 2048 x 2048     1340.9            4276.6        2352.9
```
Sweep before settling (2048 x 256): 32x32 2x2 (shipped) 592; 4x4 a thread at 32/64 tiles 359-385; 64x64 8x8 BK32 275;
+ split 2-8 205-225; + vec4 184-198. Unsplit 128x64 lost at small grids (2.4x slower at 32 tokens), hence the split.
`vulkan_exact_matmuls_match_the_cpu` (new) fails with each split's last BK dropped and with the vec4 lanes reversed.

## Run 75 - 2026-12-13 13:34

Question: does Qwen4 on CUDA at its 1M window carry the web UI's Code-tab demo (the stockroom package: eight planted
bugs and a missing `undo`, 14 of 19 tests failing) to the end?

Command: `inference serve -p 9940 --pa-kv-on-host --format gguf -m Qwen4-35B-A3B-GGUF/UD-IQ4_XS -f "<shards>"`
(branch build 2307b1847, CUDA side as master): `Layers 0-39: cuda[0]`, host K/V 25,600 MB for 1,048,576 tokens.
Driver `scratch/code_demo.py`: `POST /ui/api/code/demo`, then `send` with the demo prompt in `auto` mode, events to
`demo1_events.jsonl`, the project's tests run after.

Finding: done in 21.8 s, 7 rounds, 14 tool calls (find, five reads, three test reads, four edits, one test run), no
retries or errors; the project's suite then `Ran 19 tests ... OK`. Decode per round 100.6-126.6 tok/s (2,229 tokens),
prompts 3.1K tok/s cold, 8-82K tok/s with the prefix cache. Nothing to debug on this load; the open fault is the default
plan's OOM (Run 74).

## Run 76 - 2026-12-13 16:31

Question: does Run 74's router kernel move the 2K resident prompt end to end, and does it change output?

Command: master b590e2b73 and the branch (2307b1847) built `cuda,vulkan`, `inference bench --vulkan --format gguf -m
Qwen4-35B-A3B-GGUF/UD-IQ4_XS -f "<shards>" --pa-context-len 32768 --prompt-len 2048 --gen-len 16 --iterations 5`,
alternated twice; then each once under `VULKAN_KIT_PROFILE=1` at `--iterations 10`.

Kernel time (the deciding signal), per 2048 x 256 x 2048 router product:
```
master  matmul_f32_tiled32       617.6 us each (303 dispatches)
branch  matmul_f32_split_vec4    195.3 us each + split_k_sum 5.7 us (324 dispatches)
```
~16.6 ms of GPU time saved a prompt over 40 layers. The split dispatch costs 40.4 us of host time each against 11.5 (its
parts buffer), behind the GPU at this size.

End to end (tok/s, TTFT row):
```
          master          branch
round 1   4147.4 +- 323   4452.7 +- 4.5
round 2   4155.4 +- 281   4460.3 +- 4.5
decode    127.9 / 127.9   128.1 / 128.6
```
+7.3%, and the per-iteration spread collapses (Run 73: Vulkan's was 20-30x CUDA's). Against CUDA's 4,487-4,500 (Run
73) the 2K prompt is now ~99%.

Output: greedy (`temperature 0`, 300 tokens, `serve --vulkan`), each build twice. Each build repeats itself exactly;
the two differ: a 1,666-token prompt at character 150 (~30 tokens), a 33-token prompt at character 56 (~12 tokens),
both continuations fluent. `exact_f32_router_compare`'s largest error against the f64 product, relative to the largest
output: branch 0.85-1.51e-6, old tiles 1.26e-6 at every shape. Same accuracy, different summation order (k in slices),
and a near-tie in the router or the logits tips greedy. CUDA runs this product in bf16.

## Run 77 - 2026-12-13 17:18 (backfilled from the 16:40-17:07 runs)

Question: after #1257, what is left of #1205: the offloaded long prompt, and where does decode lose to CUDA?

Offloaded 28K prompt (UD-Q5_K_S, `--moe-expert-cache 176`, `bench --prompt-len 28672`): Vulkan 3,069-3,093 tok/s vs
CUDA 3,001-3,006. Vulkan is ahead; that item is done.

Decode: `bench`'s decode at depth 4 misleads (CUDA ~130 there, 143 through `serve`). Real-text greedy decode through
`serve` (`temperature 0`, 1000 tokens, a story prompt and a compiler prompt, tok/s as the server reports it):
```
                   CUDA          Vulkan
IQ4_XS resident    142.8-143.0   124.8-125.6   (~88%)
IQ4_XS 176 slots   119.9-126.5   107.9-120.9
Q5_K_S 176 slots   115.5-119.6    99.1-107.8
```
The main gap is resident decode, not offload. Decode lookahead runs on both: a temporary probe in `step.rs` counted
2002 lookahead steps through `paged_step` on CUDA; on Vulkan 65 went there and the rest through the decode-lease
continuation. Neither run used MTP.

Host side: GPU idle after read-backs (~700 us each, ~2 a token) shows in resident and offloaded Vulkan profiles alike,
so it is engine overhead, not offload. Offload hooks, split into two spans for this run: "before" 89-171 us (on the
critical path: it processes landed route logs and admissions), "after" 227-335 us (in the GPU's shadow).

Kernels, resident IQ4_XS, per token: CUDA graph kernels (nsys) 7.75 ms, Vulkan kit busy 7.90 ms. Most categories are
level or better on Vulkan; the gaps:
```
                                       Vulkan                        CUDA
f32 dot n=257 k=2048 (router + gate)   9.1 us x 40, 257 groups      gemv_kernel_batched 2.6 us
f32 dot n=512 / 8192 / 2048            14.0 / 114.4 / 28.8 us
f32 dot total                          0.657 ms                     0.267 ms
moe_router (one workgroup)             8.8 us x 40 = 0.35 ms        moe_router_topk_kernel 4.5 us = 0.18 ms
```
Together ~0.56 ms of the ~1 ms/token gap. Offloaded only: `paged_decode_h256_quant` (the offload plan quantizes the
KV cache) runs the fallback at ~40 us each, 0.40 ms/token, vs CUDA `flash_attn_quant_decode` 0.24 ms.

Next: the small-n f32 dot first, then the router.

## Run 78 - 2026-12-13 17:18

Question: do four-float loads along k close the f32 dot gap, and is the router's time in its per-pick scan?

Change: `matmul_f32_dot_vec4.comp`, the dot build with `VEC4` (both operands contiguous along k at four-float
boundaries, the condition the split build already checked, now shared): each thread loads two vec4s of the column a
pass, so k = 2048 is one pass of 256 threads.

`f32_dot_compare` (kit, 3090), m=1, k=2048:
```
n       scalar      vec4       2 cols/4 loads  4 cols/4 loads  8 cols/8 loads  8 cols/16 loads
257     7.25 us     4.73 us    4.79            5.18            5.89            5.04
512    12.07        6.63       6.37            6.44            7.30            5.92
8192  125.06       76.98      80.27           79.27           81.18           85.40
m=8 n=257  8.41     7.94       8.61           10.14           13.79           10.51
```
Errors against f64 2.1-4.0e-7 for all. Several columns a workgroup (CUDA's gemv shape) wins only at n=512 and loses at
n=8192 and m=8, so the shipped build stays one column a workgroup; the bench keeps scalar vs vec4.

In the model (kit profile, `bench --gen-len 512`): n=257 9.1 -> 6.5 us, n=512 14.0 -> 8.6, n=8192 114.4 -> 76.5, ~0.2
ms a token. Real-text decode, IQ4_XS resident, alternated:
```
master  125.1 / 125.3, 124.7 / 124.8
vec4    128.3 / 131.3, 137.2 / 135.5
```
Part of the spread is the greedy text diverging with the new summation order.

Negative: a router build for <= 256 experts (each thread scans 8 selection values a pick instead of 32) moved
`moe_router` 8.8 -> 8.4 us. The scan isn't where its time goes; reverted. The router's remaining cost is its serial
chain (max, softmax sum, eight `best` reductions, thread 0's tail) on one workgroup.

## Run 79 - 2026-12-13 17:36

Question: does CUDA's router design (a thread's logits, scores and selection values in registers, each pick's owner
handing its values to thread 0) beat our shared-memory `moe_router` on Vulkan?

Kit profile, resident IQ4_XS decode (`bench --gen-len 512`), `moe_router` per dispatch (Qwen4: 256 experts, top 8):
```
shared-memory kernel (1024 cap)     8.8 us
register design, 1024 cap          10.9 us
register design, 256 cap            6.9 us
```
Under the 1024 cap the three 32-wide register arrays cost more than shared memory saves; at 256 they are 8 wide. Shipped
as `moe_router_256.comp` for routers of up to 256 experts; wider ones (QFN's 512) keep the shared-memory kernel, now
covered by a 320-expert case in `the_vulkan_router_routes_as_the_cpu_does`. A break probe (pick score swapped for the
logit in the 256 build) fails that test. The host-timed router row in `vulkan_decode_matvec_bandwidth` couldn't tell
them apart: its 4-value floor moved 6.2 -> 9.0 us between runs.

Real-text decode (`dec_text.sh`, IQ4_XS resident), same sitting, wall seconds for 1000 tokens and the server's figure:
```
master Vulkan        8.74-9.19 s   124.8-125.2 tok/s
vec4 dot (Run 78)    8.11-8.50 s   131.5-140.4
vec4 dot + router    8.06-8.46 s   129.8-141.9
CUDA                 7.87-7.91 s   142.9-143.0
```
The server's decode figure swings 130-142 within one Vulkan build (not on CUDA or master), so wall time is the steadier
read: Vulkan ~4% faster than master, ~93-94% of CUDA (from ~89%). An hour earlier the vec4 build read 128-137, so the
3090 drifted between sittings; the kernel times above decide, the end-to-end rows only confirm.

Left of the decode gap: GPU idle after read-backs (~2 a token, ~700 us each, both backends' engine path), the swinging
Vulkan decode figure, and the offload plan's quantized-KV attention fallback (0.40 vs 0.24 ms a token).

## Run 80 - 2026-12-13 18:17

Question: Runs 77-79 called the decode rows "resident", but what does `serve` actually run, and what is left?

`serve` at `--pa-context-len 40960` with no other flags logs "MoE experts leave the GPU; quantizing the KV cache":
the default plan offloads some experts and keeps the KV cache at q3 (q8 for the first cached layer), on CUDA and Vulkan
alike. So every default `serve` decode on Vulkan ran attention through `paged_decode_h256_quant`, the fallback that
reads each value on its own (`stream reads f16 caches, not quantized ones`): 41-42 us a dispatch, 0.40 ms a token,
4.8% of GPU time. `bench` keeps an f16 cache, which is why its profiles (Run 77) showed the stream kernel instead.

Change: `paged_decode_quant_rows` for 2..8-bit caches (NVFP4 keeps the fallback), heads up to 256, up to 8 query heads
a kv head; same partials and reduce. Kit times (`quantized_decode_attention_compare`, 16 heads over 2, head 256), each
step from the previous one:
```
                                        q3 1K     q3 4K     q3 16K
old per-value reads                     42.5 us   53.9      219
rows whole, a value a thread a position 37.6      48.6      144
  + block lookups shared, loads issued
    together (branch-free)              33.4      47.9      152
  + values four dimensions a thread     18.9      29.6      107
  + query read as vec4s                 18.0      26.1       97
  + 32-position chunks where 64 leaves
    the device underfilled (shipped)    14.0      26.1       92-99
```
Phase probes on the first version (scores or values removed) put ~10 us in scores and ~22 us in values at 1K
positions, with only 5.5 us fixed. Issuing loads together did little; cutting the value phase's load count (192 a
thread to ~48, four dimensions from one or two words) halved it. Load count bounds this kernel, not bytes: a 16K q3
pass reads ~7 MB, ~8 us of bandwidth. q8 is within a few percent of q3 throughout.

Correctness: `vulkan_quantized_cache_scores_as_its_dequantized_rows` (q8/q8, q4/q4, q3/q5, NVFP4; heads 128 and 256)
passes and gains a lone-sequence decode, which takes the 32-position build. Break probes: zeroed keys fail it (max
diff 0.026); a 0.25 code shift on keys does not (1,500 random positions keep softmax near uniform); zeroed values in
the 32 build alone fail it.

`serve` decode (IQ4_XS default plan): the kernel 41-42 -> 10.2-12.0 us a dispatch (32-position build at these
contexts), no fallback left. Real text, wall seconds for 1000 tokens, alternated:
```
master (#1258)   8.44-8.75 s
this             7.76-8.48 s
CUDA             7.87-7.88 s
```

## Run 81 - 2026-12-13 18:35

Question: what is the GPU idle after read-backs in Vulkan `serve` decode (Runs 77, 80), and does lookahead run?

Profile (kit, IQ4_XS default plan, after #1259): the GPU busy 92.5% of a decode window; ~1.9 read-backs a token, each
followed by ~263 us idle (~0.5 ms a token; CUDA's gaps total ~0.1 ms). `VULKAN_KIT_HOST_PHASES=1` per replayed
token: replay inputs 74 us, replay submit 166 us (open batch flush 31, `vkQueueSubmit` 130), logits copy 50 us.

Temporary probes (removed): `submit_decode_tail` launched the one-token lookahead in 1,498 of 1,499 steps. In
`continue_decode_batch` per token: submit 7.4-7.7 ms, await 84-152 us, finish 8-33 us. The submit blocks for a whole
GPU step. The kit's per-op host column showed why: the `copies` transfer at 3,865 us "host each", ~2 a token. That
column is the host time since the previous dispatch on the thread, waits included, so it pointed at what ran before the
copy: `replay_vulkan_decode_one_token`'s `before_submit` reads token N back synchronously
(`resident_input.to_vec1`) to advance the PLE token window and gather the n-gram rows on the host
(`stage_ple_rows` -> `write_from_host`, the `copies`). Token N exists only once replay N ends, so replay N+1 is
recorded and submitted after it: the GPU waits through the token's wake, the gather, the flush and `vkQueueSubmit`.

CUDA's graph does the same gather in a host function on the stream (`ple.rs`: "a CUDA decode step gathers in a host
function, so it never waits on the host"): the replay is queued ahead and only the gather itself sits between steps.
Vulkan command buffers can't call the host. The equivalent: submit replay N+1 at once, its staged PLE rows' copy
waiting on a timeline value the host signals; a host thread waits for token N (the copy already read back), gathers
into mapped memory and signals. The flush and submit (~166 us) leave the critical path; the token's wake and the
gather stay. Captures are one command buffer already (never split), so the submit cost is not a buffer count.

The profile's per-op host column now reads "us of host time since the dispatch before", which is what it measures.

## Run 82 - 2026-12-13 18:58

Question: does submitting replay N+1 before token N exists, with the PLE rows copied in behind a wait for the host,
close Run 81's per-token idle?

First try, a one-thread shader polling a mapped host word (`coherent volatile`, then `#pragma
use_vulkan_memory_model` atomic loads with device-scope acquire + make-visible): neither ever saw the host's write. A
gate test that rings after 20 ms spun to its bound (2^28 plain reads ~11 s, then device lost; 2^24 atomic loads
3.7 s, ~220 ns each). The 3090 caches the host page; Vulkan makes host writes visible only at a submit or through a
host-stage dependency. An early "pass" at 2^21 reads was the bound running out (~20 ms) just as the host rang.

What works: `vkCmdWaitEvents` on an event the host sets (`vkSetEvent`), source stage HOST with a HOST_WRITE ->
TRANSFER_READ barrier, then the copy, then `vkCmdResetEvent` after it. The kit's `HostEvent` +
`Recorder::wait_host_then_copy`; inference-tensor's `HostGate` (payload in a mapped host buffer); the Qwen PLE
`DecodeGather` thread reads token N back (its own `read_u32_later`, a submit ahead of the waiting batch), advances the
window it keeps, gathers every PLE layer's rows into the payload and sets the event. The decode launch carries
`LaunchWindow::Gathered` once the thread holds the window. The device waits without a bound, so the thread rings even
when the gather fails or panics, and the next staging reports it.

`dec_text2.sh` (UD-IQ4_XS default serve plan, 2 x 1000 greedy tokens, md5 of each reply), alternating:

| build | wall (s) | server decode tok/s | replies |
|---|---|---|---|
| #1259 (`inference.qr3`) | 8.10 / 8.42, 8.11 / 8.45 | 134.4 / 135.6, 133.6 / 134.1 | 17cfaa17 0b3fd5ed |
| gated (`inference.gate`) | 7.69 / 8.06, 7.69 / 8.04 | 143.0 / 143.0, 142.9 / 143.0 | 17cfaa17 0b3fd5ed |
| CUDA, same build | 7.79 / 7.84 | 143.0 / 143.0 | (own) |

Same replies, -0.4 s per 1000 tokens, server decode level with CUDA. Under `VULKAN_KIT_PROFILE` the gate's wait sits
inside a batch (busy, not idle), and the profiler's own cost (122 tok/s) swamps it: unprofiled pairs decide this one.

Break probe: no existing tiny test reached the gated path. `complete` asks for logprobs, which keeps sampling on the host
and the lookahead off (rows shifted by +0.5 in the gather passed every Vulkan test, with no gather run). New
`flash_next_vulkan_lookahead_decode_matches_host_steps`: 100 greedy tokens without logprobs (95 gated gathers) against
the same with logprobs. Shifted rows fail it; the real gather passes.

## Run 83 - 2026-12-13 19:16

Question (#1205): where do the two prompt figures stand on master a02f0c166 (#1257-#1260 since they were measured)?

Command (scratch `prompt_bench.sh`, CUDA and Vulkan alternated twice, one `cuda,vulkan` build):
`inference bench [--vulkan] --format gguf -m Qwen4-35B-A3B-GGUF/<quant> -f "<shards>"`, then for 2K resident UD-IQ4_XS
`--pa-context-len 32768 --prompt-len 2048 --gen-len 16 --iterations 5`, for 28K offloaded UD-Q5_K_S
`--pa-context-len 40960 --moe-expert-cache 176 --prompt-len 28672 --gen-len 16 --iterations 2`.

Prompt throughput (TTFT row, tok/s):
```
                         CUDA            Vulkan              Vulkan / CUDA
2K IQ4_XS  round 1       4579.2 +- 11    4414.1 +- 6         96%
           round 2       4543.3 +- 7     3978.9 +- 491       88% (one or more slow iterations)
28K Q5_K_S round 1       2981.4 +- 2     3139.5 +- 7         105%
176 slots  round 2       2962.8 +- 12    3070.1 +- 3         104%
```
The offloaded long prompt is now ahead of CUDA (Run 70: ~91%). The 2K resident prompt reaches 96% when its iterations
are steady, but Vulkan's spread is still 50-70x CUDA's in some rounds (Run 73 saw 20-30x): a slow iteration costs more
than the kernels' remaining ~4%. Next: what makes one 2K iteration slow (per-iteration times, the host phases of a
slow one against a fast one).

## Run 84 - 2026-12-13 19:22

Question: what makes some of Vulkan's 2K iterations slow (Run 83's +-491)?

Per-iteration wall from the bench's `Iteration i/N` log stamps (prompt + 16 decode tokens), Vulkan, 12 iterations:
```
607 602 603 800 663 611 607 608 606 608 613
608 603 770 685 609 1121 613 607 613 616 620
608 616 861 628 1026 655 604 603 618 635 614
```
Steady ~605 ms; one to three slow ones, at iterations 3-6 but not the same ones run to run (each iteration's tokens are
fixed: a cyclic shift of the same 2048, so not routing). Not allocation: with `VULKAN_KIT_HOST_PHASES`, new device
memory cost ~63 ms over the 5 s window that held a 1,087 ms iteration. Not idle: `nvidia-smi` at 20 ms through a run
with a 1,255 ms iteration shows utilization >= 50% in every sample, SM 1785-1950 MHz and the power cap (0x4) in fast
and slow iterations alike. The kit already runs on the compute-only family. So the GPU works longer, early on only.

With `--warmup 8` (~5.8 s of warmup) every iteration is steady (604-648 ms, 4,292 +- 60 tok/s, two runs). Then,
alternated, both with `--warmup 8 --iterations 12`:
```
          CUDA            Vulkan            Vulkan / CUDA
round 1   4549.0 +- 24    4230.3 +- 124     93%
round 2   4541.4 +- 11    4285.8 +- 48      94%
```
The 2K resident prompt is at 93-94% steady. Two separate things are left: a Vulkan-only transient in the first ~5 s
after load (CUDA's spread is tight without warmup), and ~6% of steady prompt time. Next: per-kernel time of one 2K
prompt on both backends (Run 73's next step), then what the GPU does in the early slow iterations.

## Run 85 - 2026-12-13 19:27

Question: where are the 2K resident prompt's remaining ~6% (Run 84), kernel by kernel?

Command: `bench --format gguf -m UD-IQ4_XS ... --pa-context-len 32768 --prompt-len 2048 --gen-len 1 --warmup 8
--iterations 20`, Vulkan under `VULKAN_KIT_PROFILE` (windows printed after iteration 3, ~10.5 prompts by the MoE and
GDN dispatch counts over 40 and 30 layers), CUDA under `nsys -t cuda` (30 prompts: 28 plus two at load). Scratch
`vk_kernels.py`, `cats.py`. Profiled TTFT 4,178 / 4,447 tok/s.
```
ms of GPU time per 2K prompt          Vulkan    CUDA     gap
MoE matmuls                            104.7     ~120    (CUDA's mul_mat_q IQ4_XS gate/up 55.2 + Q4_K down 57.3 + 7.9)
dense quant matmuls                    135.6     ~92     (CUDA mul_mat_q Q5_K 32.4, Q8_0 31.9, Q6_K 12.5 + q8_1 quantize 11.3 + fixup 4.4)
other (embed_q8_0 6.1, fill 4.0, ...)   16.5      1.0
f32/bf16 matmuls                        56.5     44.9
hyper-connections                       40.7     32.1
GDN                                     62.3     54.0
attention                               18.4     11.4
casts/copies/elementwise                25.7     62.1    (CUDA's cast_bf16_f32 42.6)
total                                  460.3    420.9    39.3
```
(The category script put CUDA's MoE `mul_mat_q` under dense; split here by template type: 12 Q4_K, 23 IQ4_XS, 13 Q5_K,
8 Q8_0, 14 Q6_K.)

The dense quantized matmuls are the gap: Vulkan's `mul_mm_cm2_{q5_k,q8_0,q6_k}` 135 ms against CUDA's ~92, +43 ms of a
39 ms total (MoE and casts come out ahead on Vulkan; the small categories add ~+50). The architectures differ: CUDA's
`mmq` quantizes the activations to q8_1 and runs int8 MMA, which the kit's planner rates at 290 TOPS on the 3090;
Vulkan dequantizes weights to f16 and runs f16 x f16 -> f32 matrices (79 TFLOPS on GA102), at 62-72% of that bound
already. Vulkan has an int8 matrix-core matmul (`mul_mmq_cm_*`, `moe_mmq_cm_*`), enabled only on AMD: it scales the
int32 products in RDNA3's accumulator layout. On NVIDIA, KHR fragments are opaque. NVIDIA's driver lists int8 only at
K = 32 (16x8x32, 16x16x32; vulkan_kernel_kit Run 19). Q8_0 and Q5_K blocks are 32 wide, so a K = 32 int8 product a
block lines up. Its per-row and per-token scales can go through cm2's per-element callback, as
vulkan_backend Run 74 noted. Q6_K's 16-value scales don't fit that (CUDA uses K = 16, which this driver computes as
zeros).

Next: an int8 cm2 dense prompt matmul for 32-wide blocks (Q8_0 first, then Q5_K), measured bottom-up on Qwen4's
shapes (m=2048 n=2048 k=4096; m=8192 n=2048 k=2048) against `mul_mm_cm2` with the kit's compare bench.

## Run 86 - 2026-12-13 19:33

Question: can the int8 matrix-core prompt matmul (`mul_mmq_cm_*`, AMD only so far) beat `mul_mm_cm2` on the 3090 at
Qwen4's dense shapes? Changes: the kit reports the int8 depth (`int8_matrix_depth`: 16 RDNA3, 32 NVIDIA, as listed),
the shader takes it as a specialization constant (CK) and reads its accumulator layout at the start from a loaded
position matrix instead of assuming RDNA3's. `prompt_matmul_throughput` gained Qwen4's 2048-token shapes (rows x
cols x tokens). `matrix_core_prompt_matmuls_match_their_reference` passes on the 3090 with int8 on.

```
us per matmul, 3090                 cm2 f16   int8 BK2   int8 BK4   BK4 unscaled   BK4 unscaled,    CUDA mmq
                                                                                    no weight reads  (nsys, Run 85)
Q8_0 2048 x 4096 x 2048               681      1030        905         669            415
Q8_0 8192 x 2048 x 2048              1221      1730       1565        1040            625              720
Q8_0  512 x 2048 x 2048               145       158        143         105             77
Q5_K 8192 x 2048 x 2048              1275      1480       1472         848            618              770
Q5_K 4096 x 2048 x 2048               708       787        770         462            351
```
("unscaled" drops the per-block scaling of the int32 products, so it is wrong but bounds that cost; "no weight reads"
also skips the weight blocks' global loads.) CUDA's figures are the grid-1024 `mul_mat_q` launches of Run 85's
profile, which match those shapes' tile counts.

Three costs, each about the size of the products themselves at Q8_0 8192: the products ~625 us, the weight reads +415,
the scaling +525. Steps on the scaling and reads:
- cm2's per-element callback for the scaling (`mul_mmq_cm2_{q8_0,q5_k}`, NV_SCALES; float coopmat sums, stored
  through a per-element callback): no better than the probe layout (Q8_0 8192 1650 at BK2).
- with NO_OFFSET types skipping the offset term, at BK 4: Q8_0 750 / 1302 / 123.
- Q8_0 blocks read as 9 aligned 32-bit words instead of 17 u16s: Q8_0 689 / 1214 / 111. That is level with cm2 f16
  (681 / 1221 / 145), still far from CUDA's 720.

The products alone (625) already run 1.15x faster than CUDA's whole kernel, so the int8 path's ceiling is above CUDA.
What's left is a per-thread strided block read (each lane a 34-byte block, so each load instruction spans ~1 KB) and
a per-element scale (LDS of both scales, convert, multiply, FMA, on 8 of 16x16 elements a lane per block).

Next: coalesced weight loads (a tile row's BK blocks are contiguous: lanes read consecutive words, unpacked from
shared), then fewer per-element instructions in the scaling (the scales' product a row and column a block, the int to
float conversion folded through llama.cpp's magic bias).

## Run 87 - 2026-12-13 19:55

Continuing Run 86's next steps, bench `prompt_matmul_throughput` (us; Q8_0 2048x4096 / 8192x2048 / 512x2048, then Q5_K
8192x2048 at 2048 tokens):
- Coalesced Q8_0 weight loads (a tile row's BK blocks read as consecutive words into shared, then unpacked to the
  int8 tile): 651 / 1107 / 111. Q8_0 now beats cm2 f16 (681 / 1221 / 145) by 5-23%; Q5_K 1435 stays behind (1275).
  (First try showed no change: the `#if` tested `const uint`s, which the preprocessor reads as 0.)
- Magic-bias scaling (the int32 tile starts at 1.5 * 2^23's bits, one FMA converts and scales) in the probe path: Q8_0
  8192 1158, Q5_K 1384. Within noise of the cm2 per-element callback path (1107 / 1435).
- Each 16x16 tile scaled right after its product (one int32 tile live instead of eight): no change.
- BK 2 vs 4 on either path: within 1110-1230.

Driver statistics (`print_pipeline_statistics`): `mul_mmq_cm_q8_0` 255 registers, 62-63 KiB shared, so one 256-thread
workgroup an SM. `mul_mm_cm2_q8_0` is 255 registers too, but 29 KiB shared.

NvPerf periodic sampler (scratch `tools/sampler/sampler_ext.c`: SAMPLE_EXTERNAL samples the GPU while the bench, a
single shape for ~35 s, runs in another process; it must run from its own directory for `stream.spv`), Q8_0 8192:
```
                                        int8 mmq   cm2 f16
warps active, % of peak                    17.7      18.2
issue active, % of peak                    34.8      18.1
instructions issued (per 20 us sample)    3.58M     1.90M
dram throughput, % of peak                 29.3      19.1
stalls per issue: long scoreboard l1tex    1.12      3.26
                  wait (fixed latency)     1.07      2.19
                  math pipe throttle       0.80      3.89
                  barrier                  0.46      0.36
                  short scoreboard         0.28      0.36
                  dispatch                 0.24      0.04
```
Both run ~2 warps an SM sub-partition. cm2 f16 waits mostly on the matrix pipe (math throttle), so it sits near its
f16 ceiling. The int8 kernel issues 1.9x as many instructions, so it is bound by instruction issue at low occupancy:
the scaling, unpack and address arithmetic around the products, not the products. CUDA's `mul_mat_q` also runs one
block an SM, so its edge is a leaner instruction stream (per-thread scales in registers by its known mma layout).

Next options: fewer instructions an element (load each lane's 2 distinct rows' and 4 distinct columns' scales once a
block, which needs the accumulator layout known at compile time: an NVIDIA build with mma.m16n8's layout pinned and
checked against the probe at start), or two workgroups an SM (128 registers, <= 48 KiB shared: a 64-token tile).

## Run 88 - 2026-12-13 20:18

Run 87's first option: the accumulator layout pinned at NVIDIA's depth, so the compiler sees each lane's rows and
columns and loads its scales once a block. The probe stays: its layout dumped on the 3090 is lane l rows l / 4
(+ 8), columns 2 (l % 4) (+ 1, + 8), the column step before the row step (`e`: bit 0 column + 1, bit 1 column + 8,
bit 2 row + 8; my first guess had bits 1 and 2 swapped and failed the reference test). The shader checks the probe
against the pinned layout and writes NaNs on a mismatch; a break probe (pinned rows wrong) fails
`matrix_core_prompt_matmuls_match_their_reference`, and the check costs nothing measurable. The pin is a
specialization constant (CK == 32), so every int8 type gets it; the cm2 per-element callback path (NV_SCALES) is gone.

```
us, 3090                         cm2 f16    int8 (pinned layout)
Q4_0 2112 x 2816 x 512              143        121
Q4_0 4096 x 2816 x 512              222        239
Q4_0 2816 x 4096 x 512              329        342
Q4_0 8192 x 2816 x 512              439        517
Q5_K 8192 x 2048 x 512              354        386
Q6_K (no int8 build)                 84         87
Q8_0 2048 x 4096 x 2048             678        566
Q8_0 8192 x 2048 x 2048            1231        958     (CUDA mul_mat_q 720)
Q8_0  512 x 2048 x 2048             144         99
Q5_K 8192 x 2048 x 2048            1279       1325
Q5_K 4096 x 2048 x 2048             712        685
```
Only Q8_0 wins (it alone has the coalesced word loads), so beside cm2 on NVIDIA the int8 kernels build for the dense
Q8_0 prompt matmul only; the expert matmuls stay on cm2 (MoE was already ahead of CUDA, Run 85).

Local CI caught a tiny-model failure (`a_long_quantized_prompt_on_vulkan_matrix_cores_scores_near_its_decode`,
Q8_0): the word-wise tile rows assume each row's step starts on a word, which an odd block count or a 2-byte matrix
offset breaks. Handling either parity in the shader cost 975 -> 1211 us even behind a uniform branch, so instead
`mmq_cm_takes` sends those matrices (columns not a multiple of 128, offsets not 4-byte) to the other kernels.

End to end, Qwen4 UD-IQ4_XS 2K resident prompt, `--warmup 8`, alternated:
```
master (a02f0c166) Vulkan   4348.8 / 4326.6 tok/s
int8 Q8_0 Vulkan            4486.7 / 4500.5 tok/s   (+3.5 %)
CUDA                        4532.6 tok/s
```
Vulkan's 2K prompt is at 99 % of CUDA's (Run 84: 93-94 %). A greedy summary of a 2,903-token document stays coherent
on all three (their wording differs from the first sentence's end, as CUDA's and master Vulkan's also do).

Left from Run 87: Q5_K (the int8 products already beat cm2, 618 us unscaled; its unpack is the cost) and two
workgroups an SM.

## Run 89 - 2026-12-13 20:33

Question: where does #1205's last figure, offloaded decode (95-96% of CUDA at #1203), stand on master f60d711b1, with
the slots pinned as the issue asks? Scratch `dec_text2.sh` with `SLOTS=176` (UD-Q5_K_S, `--moe-expert-cache 176`,
two 1000-token greedy replies), CUDA and Vulkan alternated twice in one session.
```
                 story (md5, server decode)            compiler (md5, server decode)
round 1 CUDA     b689e1e2  119.7 tok/s  9.18 s         06fb7255  115.3 tok/s   9.56 s
round 1 Vulkan   a7b5b890  117.5 tok/s  9.62 s         f69c1010  109.8 tok/s  10.74 s
round 2 CUDA     b689e1e2  119.4 tok/s  9.15 s         06fb7255  116.7 tok/s   9.43 s
round 2 Vulkan   14e4abb7  117.1 tok/s  9.64 s         5a6161f8  109.7 tok/s  10.75 s
```
Server decode, Vulkan / CUDA: story 98.1%, compiler 94.6%, ~96% overall. That is where #1203 left it: #1260's gated
lookahead closed the resident gap but not the offloaded one, which is the missed experts' PCIe reads (CUDA computes
them on the CPU).

Unexpected: Vulkan's offloaded greedy replies differ between the two rounds (story a7b5b890 vs 14e4abb7, compiler
f69c1010 vs 5a6161f8) while CUDA's repeat exactly; #1260's resident runs repeated on Vulkan too. Some offloaded
Vulkan step is not deterministic run to run.

## Run 90 - 2026-12-13 20:58

#1262: why Vulkan's offloaded greedy decode doesn't repeat. Narrowing (scratch `rep.sh`, the same greedy prompt three
times a server, UD-Q5_K_S at 176 slots):
- 300 and 1000 tokens, story first: e43e1b17 / 9ad23a86 on every request and every server start. Resident too.
- With `dec_text2.sh`'s 8-token "Say hi." first: two back-to-back Vulkan-only runs gave a7b5b890 and 01f1340c. Two
  more `rep.sh` runs with the warmup gave a7b5b890 three times each, so it is intermittent, not per-harness.

Cause: the expert cache's admissions come from route logs read with `try_read` once they have landed, so which experts
a prompt finds cached depends on timing. That is fine if the output doesn't depend on it, but a prompt (past
SPLIT_MAX_ROUTES routes) ran one pass over the cache and one over the host or staged stack, each summing a token's
top-k routes by weight (zeros for the other stack's), then added the two sums. The order of that sum moves with which
routes were cached. `vulkan_offload` tests with their differences printed: decode bit-exact (one split pass), prompt
1.2e-4 of 4e4, staged prompt 2e-3 of 5e4.

Fix: each pass gives its route outputs before the weighting (`VulkanExperts::route_outputs`), and one weighted sum
follows (`combine`). First as an add of the two stacks' route outputs (exact, one side zero): bit-exact, but the
28K offloaded prompt fell to 2,285 / 2,190 tok/s from 2,855 / 3,220. Per dispatch the add was ~2 ms a layer an 8K
chunk; the rest was the two 512 MB route tensors and their sum alive together in a VRAM-tight plan. Then the second
pass writes its routes into the first pass's output (`BlockWeight::expert_mat_vec_skipping_into`; the tiled kernel's
zero fill skipped, `MoeMatVec::keep`), so one buffer holds every route and no add runs.

The offload tests now compare bit for bit (they'd have failed before: the prompt differences above). Results:
```
28K UD-Q5_K_S prompt, 176 slots, alternated   master f60d711b1      fix
round 1                                        3,079 +-162 tok/s     3,328 +-29
round 2                                        3,110 +-168           3,366 +-11
dec_text2.sh, Vulkan, 176 slots, starts 1-7:   8cdd30ee | c35493a3 every time; decode 111-119 tok/s as before
```
One weighted sum where there were two, and no zero fill for the second pass: the prompt is ~8% faster and steadier.

## Run 91 - 2026-12-14 17:39

Question (#1263): can a decode step hand its missed experts to a host thread and wait for the answer inside one
submission, as CUDA's doorbell does, and what does a round trip cost? The kit gains the device-to-host half:
`Recorder::copy_then_signal` (a copy into mapped memory, a TRANSFER -> HOST barrier, `vkCmdSetEvent`) with
`HostEvent::is_set` / `reset` for the host, and `Recorder::wait_host_then_copy_held` (the wait without the device's own
unset). Test `a_batch_round_trips_through_the_host`: one batch of 400 trips, each copying a word out, the host adding one
and the device copying the answer back before the next trip.

Finding, in order of the attempts:
- One event each way, the device unsetting its wait's event after the copy (as #1260's gate): words after trip 0 all 2.
  The host saw the trips (no hang), but the device's copies got stale answers.
- Two wait events by trip parity, never unset by the device, the host resetting the one the device last passed: the
  same. Three trips with a 5 ms host delay each: [1, 2, 3, 0], the first reused event's trip wrong.
- An event per trip each way (no reuse at all), answers 4 bytes apart in one host buffer: 399 of 400 words wrong, mostly
  0, the answer slots' contents before the host wrote them.
- The same with each trip's answer on its own 4 KiB page: all 400 right, host and device. So the waits hold; the device
  reads host memory through a cache the wait's HOST_WRITE -> TRANSFER_READ barrier does not invalidate (Run 82's
  polling shader saw the same). Uncached (write-combined, type 3) host memory instead of the kit's HOST_CACHED type 4:
  right only on separate pages too.
- Cost: 400 trips 2.6-3.2 ms against 0.40-0.52 ms for the same copies without the host, 5.5-7.1 us a round trip (5.8 on
  write-combined memory), the host spinning on `vkGetEventStatus`.
- Offloaded decode under `VULKAN_KIT_PROFILE=1` (`dec_text2.sh`, UD-Q5_K_S, 176 slots, 94.9 / 91.2 tok/s profiled): a
  token's expert matvecs (8 routes, both stacks in one pass) take 17-20 us for gate or up and 25-30 us for down. A
  route's Q5_K gate is ~0.7 MB: ~0.75 us from VRAM, ~30 us over the bus, so a dispatch with a miss runs at the bus's
  pace.

Reading: the round trip itself (~6 us a layer, ~40 layers a step) is affordable if the GPU has the cached experts to run
meanwhile. Making it safe in a captured, replayed step is the cost: every replay reuses its recorded events and payload
pages, so a step needs its own events and pages for each layer, rotated across replays (several captures, or events and
payloads written fresh before each replay), and anything not rotated reads stale. The shipped PLE gate (#1260) reuses one
event, unset by the device, and one payload page every step; the waits it relies on hold a step apart in its test and
in use, but nothing in Vulkan or this driver guarantees that.

Correction (found after this run): event reuse is not the hazard. Test `a_batch_round_trips_through_the_host`, made
parametric (trips a batch, batches, event pairs, answer pages), 400 trips each:

| plan | device wrong | host wrong | us a trip |
|---|---|---|---|
| fresh events, fresh pages | 0 | 0 | 10.0 |
| one event pair, fresh pages | 0 | 0 | 9.3 |
| fresh events, one page | 399 | 398 | 7.8 |
| 40 a batch x 10, events and pages reused per batch | 0 | 0 | 9.1 |
| 40 a batch x 10, one event pair, pages reused | 0 | 0 | 8.5 |

One event pair reused 400 times, unset by the device each time, is right. The only failure is a host page the device
reads twice in one submission: the second read sees the first's bytes past the wait's barrier. A page read once a
submission, reused across submissions, is right. The earlier attempts above all read one page many times in one batch.
So the rule is one read of a host page per submission, and the test now asserts the safe plans (the one-page plan is
printed as the rule's evidence). #1260's PLE gate keeps it: each step's `stage` starts with `read_u32_later`, whose
`read_later` flushes the stream, so the previous step's gate wait is submitted before the next one is recorded, and each
replay is its own submission. The kit's `wait_host_then_copy` stays as it was (device unset); `copy_then_signal`,
`HostEvent::is_set`/`reset` stay.

## Run 92 - 2026-12-14 18:13

#1263: CPU misses on Vulkan offloaded decode, first version. `vulkan_misses.rs`: a decode step (routes <=
SPLIT_MAX_ROUTES) copies ids, the cache table's slots for them and its rows out (`HostExchange::signal`), runs the cached
routes, then copies in each route's output from the host once rung; one host thread for every layer runs the missed
routes with `CpuExperts::forward` from the host stacks in place. Admission: the host thread's notes of each step read by
the recording thread 2 steps later, fills closed on the stream, copied on the transfer queue untracked
(`copy_experts_unordered`) after the closing batch, opened 2 admissions later (waiting for the copy). Two exchanges a
layer in turn, flushed when one's answer was read in the batch recording (the page rule). Tests: CPU misses near resident
(2e-2 of the largest output: the CPU kernels quantize their rows), a replay version, and two fresh layers agreeing bit for
bit (`cpu_misses_repeat`). Break probes: zeroed answers fail both match tests; opening fills when their copies land (not
at the fixed lag) does not fail the repeat test, since in the tiny test every copy lands before the next admission.

`ab_cpu.sh` (`dec_text2.sh` alternated, UD-Q5_K_S, 176 slots, 2 x 1000 greedy tokens, dev build), tok/s:
```
            story          compiler
vk CPU      73.1 / 73.5    66.2 / 66.7
vk bus      115.4 / 113.6  109.8 / 108.4
CUDA        115.6 / 117.4  110.0 / 112.3
```
Hashes equal across rounds in each mode (CPU mode's differ from bus mode's: other rounding on the missed routes). The
bus path is now level with CUDA (Run 89 had Vulkan at ~96%).

Host-thread timing (temporary counters): 0.15 misses a layer step, yet 158 us a job; of a job with no misses, 121 us
was turning the 64 KB answer into bytes element by element. Fix: answers are written as f32 rows in place, only the
rows that change (last answer's zeroed, this one's written). Then: vk CPU 100.0 / 99.3 story, 76.0 / 89.2 compiler.
A job with no misses now turns around in 1.1 us; a job with misses (1.3 a job) runs 272 us in the CPU kernels, ~210 us
a missed Q5_K expert (dev build, debug assertions on), against ~86 us to read one over PCIe 4.0. Lags of 1 instead of 2:
99.0 / 102.0 story, 89.8 / 92.0 compiler, +1-2%.

Next: the admission lags, which CUDA doesn't have.

## Run 93 - 2026-12-14 18:44

#1263, second version (user's call): the host thread keeps the cache, as CUDA's split does. It sees every step's ids, so
it stamps the slots read and closes victims for the step's misses as it answers; its answer carries the layer's cache
and host tables, which the device copies in after the outputs (one wait, several copies:
`Recorder::wait_host_then_copies`), so table changes land in stream order and prompts see them consistently. A closed
slot's copy starts at the host thread's next signal (the device has then run past the answer that closed it), on the
transfer queue, untracked; the layer's next step opens it, waiting for the copy if late. Prompts drain the host thread
first. Device-side stamps (CUDA's) are not needed: CUDA stamps on the GPU because it skips the host on steps without
misses; Vulkan's host sees every step. Same tests pass; a probe shipping tables pointed one slot off fails both match
tests.

```
            story          compiler
vk CPU      99.1 / 101.3   92.5 / 94.8
vk bus      116.9 / 117.8  112.3 / 112.5
CUDA        118.3 / 118.1  114.4 / 112.7
```
Repeatable (equal hashes). Misses over the run: Vulkan 11,379 in 8,984 jobs (was ~12,200); CUDA (counters in `split`)
9,572 in 7,400 doorbell jobs, its CPU kernels 438 us a job. So CUDA pays ~3.2 s of CPU misses over a ~17 s run with the
GPU spinning on them, about what Vulkan's CPU mode pays; Vulkan's bus path costs the same as CUDA's doorbell. The
doorbell is not what makes CUDA fast here, and CUDA may gain from reading misses over the bus as Vulkan does (not
measured).

Decision: CPU misses on Vulkan stay opt-in (`INFERENCE_VULKAN_CPU_MISSES=1`), the bus path the default.

## Run 94 - 2026-12-14 19:07

Question (user's): does CUDA gain by reading misses over the bus, as Vulkan does? Experiment (`ab_bus.sh`, reverted
after): behind `INFERENCE_CUDA_BUS_MISSES=1`, the doorbell still rings and the GPU still waits (the host closes slots
while it is parked, so fills stay safe), but the host only admits; a second indexed matvec reads the missed picks from
the host stacks (pinned or registered with DEVICEMAP) with a skip id in `mmvq_moe_impl` (zeros for the cached picks),
added to the cached pass. Offload tests passed in that mode; a probe dropping the bus pass failed
`offloaded_experts_match_resident_ones` (relative error 0.73), so they ran it.

Alternated, 176 slots, tok/s (story / compiler):
```
CUDA doorbell (CPU misses)   120.2 / 115.8   120.2 / 115.9
CUDA bus misses              104.6 / 96.3    104.8 / 96.5
Vulkan bus misses            117.5 / 111.7   118.0 / 112.4
```
Probes (wrong output, timing only), CUDA in bus mode:
- every host pick skipped (passes run, nothing read over the bus): 111.3 / 111.2, 112.7 / 110.8
- no bus pass at all, the host answering without CPU kernels (misses free): 125.0 / 125.0 twice

So on CUDA the CPU misses cost ~4% (story) to ~7% (compiler) against the 125 floor: most of the doorbell job's 438 us
of CPU overlaps the GPU (the ring comes before the cached pass and the `overlap` closure, the shared expert, runs before
the wait). Bus reads through the matvec cost ~0.6 ms a token on their own (112 -> 104.7, ~130 us a miss), twice the
CPU's ~0.3 ms, before the extra passes' ~0.9 ms. CUDA keeps the doorbell; Run 93's "CUDA pays ~3.2 s of CPU" was
wrong, it overlaps.

## Run 95 - 2026-12-14 19:15

The same floor on Vulkan: CPU-miss mode with the CPU kernels skipped (zeros), host thread, waits and table copies kept:
109.2 / 107.0, 109.7 / 107.8 tok/s, against 117.5 / 112 on the bus path and 99-101 / 92-95 with the CPU kernels. The
per-layer host wait itself costs ~0.6 ms a token (~15 us a layer: the signal's barrier and event, the wait, three
copies, the zeros and the add), and the CPU kernels another ~0.9 ms, three times CUDA's ~0.3, since only the cached
pass runs between signal and wait (CUDA also runs the shared expert there). Even with CUDA's overlap and no fixed cost,
the CPU path would land near the bus path, not above it. Each backend's default is its faster one; Vulkan's CPU misses
stay opt-in.

## Run 96 - 2026-12-14 19:28

CPU mode, two changes after Run 95: the signal carries only the routes' experts and rows (the host reads its own view
of the cache for the misses; no device-side `index_select`), the signal's and answer's copies go out as one transfer
each (`Recorder::copy_many`), the answer lands in an uninitialized tensor (no zero fill), and the caller's overlap (the
shared expert) runs inside the window, between signal and wait, as CUDA's does (`forward_overlapping` now reaches the
Vulkan offload). Alternated, 176 slots, tok/s (story / compiler):
```
committed CPU mode   100.1 / 94.1   101.6 / 95.1
overlapped           104.5 / 99.0   105.1 / 98.4
bus                  118.3 / 112.2  118.0 / 113.3
```
+4 tok/s; bus still ahead.

## Run 97 - 2026-12-14 19:32

Floor of the overlapped CPU mode (CPU kernels skipped, wrong output, timing only): 111.6 / 110.4, 111.2 / 110.2 tok/s.
Against the bus numbers' implied no-miss floor (~125, ~8.0 ms a token) the exchange's fixed cost is ~1.0 ms a token
(~25 us a layer x 40), the CPU kernels ~0.5 (story) to ~1.0 (compiler) on top. Only ~4.5 of a token's 40 layer steps
miss at all, so most of the fixed cost is round trips with nothing to compute.

## Run 98 - 2026-12-14 19:32-20:02 (between the logged runs)

Question: can Vulkan do CUDA's conditional doorbell (a shader rings only on a miss, a shader spins on host memory only
if it rang), so a layer without misses never involves the host? Probe (removed after): `doorbell_ring.comp` writes a
payload and a sequence word into a host buffer, `doorbell_wait.comp` spins (one thread) on the host's answer word, then
copies its payload; 400 chained rounds in one submission, each answer feeding the next ring, logs of both device sides.
- Device to host works: every ring the host saw carried the right payload once the chain was right.
- Host to device does not: spinning `coherent volatile` loads (also atomics, also the Vulkan memory model, which glslc
  rejects with `coherent`/`volatile` and needs device scope) see the host's word late or never. At 2^20 polls a cap,
  waits fail at random after the first ~10-100 rounds (0-180K polls on the good ones); at 2^28 the device is lost
  after 6 s (SIGSEGV), which on the desktop's GPU is a risk in itself. Host memory without HOST_CACHED: same, 332 of 400
  failed.
So a running Vulkan shader cannot rely on seeing host writes on this driver (nothing in the spec promises it; CUDA has
`.sys` scope loads for this). Events stay; the fixed cost has to come down another way.

## Run 99 - 2026-12-14 20:02

Where the ~25 us a layer goes. Profiled floor build (`VULKAN_KIT_PROFILE=1`, the transfers named apart): `host signal`
3.3 us each, `host answer` 25.4 us each (it carries the wait). Host thread phases, timed per job on the unprofiled CPU
mode (20:06, mean of 20,000 jobs, us): before the CPU kernels 3-6 (beginning the last answers' fills, the cache lookup),
CPU kernels 22-51 (all jobs, most run none), rows 0.7, admission 2.7, ring 0.4. Signals arrive ~213 us after the thread
starts looking, just past the 200 us spin, so many looks are in the yield phase.

Found reading the fill path: a fill closed at step k began copying at signal k+1 and opened in the same job, and
opening waits for the copy, so the job that opened a fill blocked the ring on a multi-MB PCIe copy.

## Run 100 - 2026-12-14 20:15

Changes: spin 2 ms (a whole step) before yielding; fills begun after the ring, a layer's own fills from the answer just
written held for its next signal (`start_copies(before)`), and a fill opens only once its copy has begun (one step
later than before, never blocking on it). Offload tests pass (`cpu_misses_match_resident_experts` now checks that a
CPU-only expert is admitted at some step: with 5 slots a fill opened a step later is evicted before the end).

A/B not valid: `ovl` read 95.1 / 84.9 and 92.2 / 79.2 against Run 96's 104.5 / 99.0, the new build 83.9 / 72.7 and
88.7 / 77.7. Three `te4-server` processes from other work held ~1.9 cores (load average 11.5), and the CPU path depends
on free cores. To rerun on a quiet machine.

## Run 101 - 2026-12-14 20:21

Quiet machine (load 1.9). Run 100's A/B again, then the crossover question: the CPU path's fixed cost stays put while
the bus's grows with the misses, so does fewer slots favour the CPU? Alternated, tok/s (story / compiler):
```
176 slots   overlapped CPU   103.7 / 98.2   102.7 / 97.8
            + host changes   102.7 / 96.8   102.5 / 96.8
            bus              116.9 / 111.6  117.3 / 112.0
128 slots   CPU               95.5 / 81.4    97.4 / 82.6
            bus              106.0 / 92.8   106.9 / 94.0
 96 slots   CPU               83.6 / 69.7    84.2 / 74.2
            bus               96.9 / 77.6    96.9 / 79.1
```
Run 100's host changes are neutral: the thread's spin phase and the fill blocking were not the 25 us. Bus wins at every
slot count, by ~10-13 tok/s on the story and ~5-12 on the compiler; there is no crossover in reach. Each Vulkan miss on
the CPU costs more than its read over the bus, and the per-layer event round trip comes on top.

Conclusion: the backends keep different miss paths. CUDA's CPU misses beat any bus read because its doorbell skips the
host on layers without misses and overlaps the rest (Run 94); Vulkan cannot skip (Run 98), so the bus path stays its
default and its CPU mode helps nowhere measured.

## Run 102 - 2026-12-14 20:51

#1264, first item: the offload planner did not count a long prompt's staging on Vulkan (each layer stages the next
one's uncached experts, two layers' worth live at once). `ExpertCachePlan::vulkan_offload_bytes` now adds
`VULKAN_STAGED_LAYERS` (2) x the largest layer's uncached experts' bytes beside the page tables. Default plans, UD-Q5_K_S,
3090: `serve --pa-context-len 40960` 192 -> 188 slots; `bench` (28K prompt) 196 -> 192.

Did the old plan overcommit? 28K offloaded prompt (`bench --prompt-len 28672 --iterations 2`), VRAM sampled every 100
ms (`nvidia-smi`, includes the desktop's ~1 GB):
```
                         slots   peak MiB   free MiB   prompt tok/s
Vulkan, staging ignored    196     23,591        985        3,129
Vulkan, staging counted    192     23,417      1,159        3,157
CUDA default plan          208     22,658      1,918        3,013
```
No: the reserves around it absorbed the staging, so the fix is correctness, not a failure seen. But the CUDA row says
Vulkan spends ~2 GB more than CUDA outside the expert cache: 12 fewer slots a layer (~1 GB less cache) and still ~930
MiB higher at the peak. CUDA at a pinned 196 is not comparable (a pinned cache sizes the paged KV differently: 22,712
MiB).

## Run 103 - 2026-12-15 09:19

Question (#1265): is the post-load transient still there after the arena (#1296) replaced per-buffer allocations with
512 MiB blocks? Master b6f5f82db, scratch `iters.sh` (Run 84's 2K resident UD-IQ4_XS bench on Vulkan, 12 iterations, no
warmup, per-iteration wall from the `Iteration i/N` stamps), three runs:
```
584 596 911 662 675 585 585 583 584 583 583     4306.8 +- 555.9 tok/s
580 585 604 896 646 577 577 575 576 575 577     4342.2 +- 535.4
584 591 596 996 593 580 579 576 578 577 578     4348.4 +- 601.4
```
Still there: one iteration of 896-996 ms at iteration 3 or 4 in every run, sometimes one or two at ~650 after it,
then steady at ~578 ms (Run 84: ~605). The arena did not remove it. Next: per-iteration kernel times to compare a slow
iteration with a steady one, which the profile's 5 s window cannot give (#1305: step marks and a profile diff).

## Run 104 - 2026-12-15 09:39

Question (#1265): in which step, and in which kernels, does a slow iteration spend its time? New kit step marks
(branch `vulkan-kit-step-marks`): the engine marks each step (`profile_step` in `submit_step`) and
`VULKAN_KIT_PROFILE_STEPS=<file>` writes each step's batches and kernels as JSON lines
(`scripts/vulkan_profile_steps.py` lists and diffs them). The batch-only profile now carries steps too.

Every profile mode reproduces the transient; the first five profiled runs happened not to (chance: 15 alternated runs,
plain / `VULKAN_KIT_HOST_PHASES` / `VULKAN_KIT_PROFILE=batches`, show slow iterations in all three modes).
Batch-only steps of two runs with one slow iteration each:
```
step  busy ms  batches  label
  11   475.05      465  prompt seqs=1 tokens=2048
  14   948.88      465  prompt seqs=1 tokens=2048     <- slow iteration (run 3)
  17   465.49      465  prompt seqs=1 tokens=2048
  14   448.62      465  prompt seqs=1 tokens=2048
  17  1021.03      477  prompt seqs=1 tokens=2048     <- slow iteration (run 5)
  20   477.40      465  prompt seqs=1 tokens=2048
```
The 2,048-token prompt step's GPU time (first to last timestamp of each batch, summed) doubles, with the same batches;
the decode steps (~113 ms) and the 4-token step (~13 ms) do not move. So the GPU runs the same prompt work twice as
long inside its batches: not host gaps, not allocation.

Found on the way: profiled runs abort at exit about half the time (`corrupted double-linked list`, 4 of 9 with the
per-dispatch profile on the step-marks build; 0 of 4 on master's binary, a small sample). The core's crashing thread is
NVIDIA's shader compiler (`libnvidia-gpucomp` under `libnvidia-glvkspirv` `_nv002nvvm`, a driver thread) calling
`malloc` while the process exits. A probe logging each `vkCreateComputePipelines` shows all 417 pipelines created in
the first 0.38 s of load (5.4 s of compile across threads, up to 50 ms each) and none during the iterations, so the
driver is compiling something after our creates return, still at exit. That is a candidate for #1218's exit abort and
for this transient both (a background recompile swapping a prompt kernel's code early on).

Next: which kernels double (per-dispatch steps diff of a slow step against a steady one; three such runs are on disk),
and whether the driver's background compile lines up with the slow step (`__GL_SHADER_DISK_CACHE=0`, its thread's
activity over time).

## Run 105 - 2026-12-15 09:39

Which kernels slow down: per-dispatch step files of three runs that caught slow prompt steps, each slow step diffed
against steady prompt steps of its run (`vulkan_profile_steps.py <file> --diff <slow> <steady...> --label "prompt seqs=1
tokens=2048"`), the largest changes (us a step; slow against steady):
```
run 1 step 14 (944 ms)  mul_mmq_cm_q8_0 m=2048 n=2048 k=4096     209,181 vs 23,555   x8.9
                        mul_mmq_cm_q8_0 m=8192 n=2048 k=2048      98,790 vs 10,108   x9.8
                        moe_mm_cm2_iq4_xs_n16                     85,896 vs 13,937   x6.2
                        matmul_f32_split_vec4 m=2048 n=256        32,240 vs  7,925   x4.1
                        mul_mm_cm2_q5_k m=8192 n=2048 k=2048      38,271 vs 39,131   unchanged
run 1 step 17 (1074)    moe_mm_cm2_iq4_xs_n128                   451,540 vs 32,136   x14
                        matmul_f32_cm64 m=2048 n=256 k=8192      206,345 vs 28,200   x7.3
                        mul_mmq_cm_q8_0 m=32                       7,350 vs  6,733   steady again
run 3 step 17 (727)     mul_mmq_cm_q8_0 (all shapes)                  x5-x8
run 3 step 20 (694)     matmul_f32_cm64 m=2048 n=256 k=8192      258,956 vs 28,370   x9.1; mul_mmq_cm_q8_0 steady
run 5 step 14 (999)     mul_mmq_cm_q8_0 x8.8, matmul_f32_split_vec4 x11, moe_mm_cm2_iq4_xs_n16 x6.2
```
Not the GPU as a whole (clocks, memory, power): in a slow step most kernels keep their time, and a few pipelines run
5-15x slower for that one step only. Which pipelines varies, and two slow steps in a row slow different sets (run 1:
the q8_0 int8 matmuls, then the IQ4_XS n128 expert tiles and `matmul_f32_cm64`). It looks per-pipeline: each
affected pipeline is slow for one step some hundreds of uses after load, then steady. That matches a driver swapping
pipeline binaries in the background after `vkCreateComputePipelines` returned, which Run 104's core also shows (its
compiler thread still running at exit).

Not tried yet: the driver's knobs (`__GL_SHADER_DISK_CACHE=0`, its pipeline-cache paths), and whether a pipeline that
runs its first few hundred dispatches at load (a fuller warmup of each matmul family) is then steady. The root disk was
full during these runs (998 MB free), which the driver's shader cache writes may also feel.

## Run 106 - 2026-12-15 09:58

Question: does the driver's shader disk cache cause the slow steps? Master's binary, `iters.sh`, alternated: plain;
`__GL_SHADER_DISK_CACHE=0`; `__GL_SHADER_DISK_CACHE_PATH` set to an empty private directory (filled by the first run);
`__GL_SHADER_DISK_CACHE_SKIP_CLEANUP=1`. Eight rounds of plain/off (two sessions), four of the others:
```
disk cache on (default)        8 of 8 runs with slow iterations (726-1,181 ms)
disk cache off                 0 of 8 (worst iteration 593 ms; steady ~585, as with the cache)
private dir, empty at first    steady, steady, then slow, slow (once it held 16 MB)
skip cleanup                   4 of 4 slow
```
Load to warmup 6.4-6.7 s either way: the kit's own `VkPipelineCache` carries load, the driver's disk cache adds
nothing to it. So the transient comes from pipelines the driver serves from its disk cache: those run slowly
(Run 105: 5-15x on some prompt kernels) for one step some seconds in, then steady, which looks like the driver
swapping in a binary it compiles in the background.

#1218 is separate: with the cache off, 1 of 8 runs still aborted at exit, plain master too (2 of 8 plain). Both cores:
the crashing thread is the driver's compiler thread (`libnvidia-gpucomp`, started inside `libnvidia-glcore`) in
`malloc`, while the main thread is in the driver's `free` called from `inference_vulkan::kernels::Kernels::destroy`
(the device teardown hook destroying our pipelines). A race inside the driver between destroying pipelines and a
compile it still runs for them.

Next: turn the driver's disk cache off for the process from the kit (unless the user set the variable), and measure
the post-load iterations with it; then #1218 on its own.

## Run 107 - 2026-12-15 10:03

The kit now sets `__GL_SHADER_DISK_CACHE=0` before the Vulkan loader opens, unless the variable is already set
(`configure_driver_caches` in `device.rs`). Master against the fix, no environment, alternated four rounds:
```
master  603 592 668 608 900 666 ...     615 619 689 882 ...     613 613 1107 ...      586 593 587 594 597 957 862 ...
fix     592 602 602 598 600 602 ...     585 585 582 585 ...     616 620 623 618 ...   585 591 586 588 587 586 ...
```
Master 4 of 4 runs with slow iterations, the fix 0 of 4 (the third round's ~620-645 drift is in both: the card warm).
Prompt TTFT spread over the 12 iterations: master +-454 to +-677 tok/s, fix +-29 to +-83 (one +-240).

What the driver runs in the background (per-thread CPU from `/proc` every 200 ms, the fixed binary): a thread named
`[vkrt]_Analysis` (NVIDIA's Vulkan runtime) takes 3.4 s of CPU between 5 s and exit, ~40% of a core over the first
iterations and a whole core in the last second before teardown. It runs with the disk cache off as well. It is the
thread whose `malloc` aborts in #1218's cores. The driver's switches: `__GL_SINGLE_THREADED=1` removes it but the
process segfaults during load; `__GL_THREADED_OPTIMIZATIONS=0` leaves it. The kit reads pipeline statistics only at
load, so this is the driver's own work during the run.

## Run 108 - 2026-12-15 10:07

#1218 with the fix: does a delay before teardown stop the exit abort? Probe (removed): an optional sleep in the
device teardown hook before `Kernels::destroy`; six alternated pairs under the per-dispatch profile (where Run 104's
build aborted in 4 of 9). Neither aborted: control 0 of 6, 3 s delay 0 of 6. With the driver's disk cache off the
abort has turned rare: 0 of 22 runs of the fixed build (plain, profiled and sampled). Before it: master plain 2 of
12 with the cache on and 2 of 12 with `__GL_SHADER_DISK_CACHE=0` set by hand (so not clearly the cache), the
step-marks build profiled 5 of 9. Too rare now to test a mitigation; #1218 keeps
the diagnosis (the driver's `[vkrt]_Analysis` thread against our pipeline destroys) for when it shows again.

## Run 109 - 2026-12-15 12:01

#1266: the int8 matrix-core Q5_K prompt matmul on NVIDIA. Its build now exists beside cm2 while it is worked on (the
NVIDIA filter takes Q5_K too), and `compare_prompt_matmul_families` (alternated, checked) takes Q5_K's Qwen4 shapes.
Baseline, today's Q5_K kernel (per-lane unpack from global memory), `cargo test -p inference-vulkan --features
vulkan,vulkan-kernel-kit/device-tests --lib -- --ignored --nocapture compare_prompt_matmul_families` (nextest's
120 s limit stops it before Q5_K):
```
us                         int8      cm2       cm2 / int8
Q8_0 2048 x 4096 x 2048    563.6     623.8     1.107 (1.091-1.120)
Q8_0 8192 x 2048 x 2048   1044.0    1259.9     1.207 (1.096-1.270)
Q8_0  512 x 2048 x 2048     71.2     141.0     1.980
Q5_K 8192 x 2048 x 2048   1347.5    1319.4     0.979 (0.951-1.029)
Q5_K 4096 x 2048 x 2048    674.7     694.8     1.030 (1.013-1.038)
```
As Run 88. First change: Q5_K's tile rows read coalesced into shared memory, as Q8_0's are (a step of 4 sub-blocks is
half a super-block: its header and fifth bits, 12 words, and that half's nibbles, 16 words, a row).

## Run 110 - 2026-12-15 12:18

Q5_K's tile rows read coalesced into shared memory (`RAW_TILE_ROWS` in `q5_k_int8.glsl`, the dense build only; the
main's raw path generalized to a type's own word places, `UNPACK_RAW_ROW`), then unpacked a block a lane. Correct
(`every_prompt_matmul_build_matches_its_reference`, `matrix_core_prompt_matmuls_match_their_reference`), not faster:
```
us                         int8      cm2       cm2 / int8
Q5_K 8192 x 2048 x 2048   1397.5    1330.9     0.952 (0.932-0.989)
Q5_K 4096 x 2048 x 2048    727.2     744.4     1.024 (1.012-1.051)
```
The sub-block's scale read indexed a uvec3 by a lane's runtime sub-block; rewritten branch-free over three bytes:
1372.5 / 700.1 against cm2 1308.4 / 701.9. No change either.

## Run 111 - 2026-12-15 12:18

Probes (not kept): `NO_OFFSET` (drops the min term `-dmin * m * d_x * sum q_x`, wrong output) on each path.
```
us                                   Q5_K 8192 x 2048    Q5_K 4096 x 2048    cm2 alongside
per-lane unpack, min term (Run 109)       1347.5              674.7          1319 / 695
per-lane unpack, no min term              1262.5              620.9          1350 / 712
raw rows, min term (Run 110)              1372.5              701.0          1308 / 702
raw rows, no min term                     1045.7              550.6          1383 / 735
Q8_0 8192 x 2048 (no min term by type)    1073.0
```
Unpacking is not the cost once the rows come coalesced: without the min term, Q5_K runs at Q8_0's speed (1.32x cm2).
The min term costs 330 us on the raw path (85 us on the per-lane one): its third FMA a product, and wc.y, xd.y kept,
past 255 registers (most likely spill; the raw path also keeps 14 prefetch words a lane). Next: take the min term
off the per-element loop. It is a rank-K product of its own, O (rows x blocks, -dmin * m) times Y (blocks x tokens,
d_x * sum q_x): one f16 matrix-core product a 16 blocks (4 steps) into an f32 accumulator, added to the sums, in
place of 16 FMAs an element. CUDA keeps both as half2 too (x_dm, y ds).

## Run 112 - 2026-12-15 12:30

The min term as a product of its own on NVIDIA's layout (`mul_mmq_cm_main.glsl`, `#ifndef NO_OFFSET` and
`NV_LAYOUT`): each step writes its blocks' offsets (`-dmin * m`, rows) and `d * sum q` (tokens) as f16 into a 16-block
round in shared memory; after every 16 blocks (or the last step, the round's stale slots zeroed) each subgroup runs
one 16 x 16 x 16 f16 product a tile into a zeroed f32 accumulator and adds it to its sums. The f32 accumulator's
layout is checked against the pinned int32 one at the start, as the int32 one is. RDNA keeps the per-element FMA.
```
us                         int8      cm2       cm2 / int8
Q8_0 8192 x 2048 x 2048   1071.0    1299.8     1.214 (1.140-1.284)
Q5_K 8192 x 2048 x 2048   1147.9    1363.2     1.188 (1.175-1.284)
Q5_K 4096 x 2048 x 2048    593.4     721.4     1.216 (1.179-1.236)
```
From 0.95-1.03x cm2 to 1.19-1.22x; error the same (4.549e-4 relative, against 4.548e-4 per element in f32), as
CUDA's half2 ds would have it. 100 us short of the no-min-term probe (1046): the round's shared writes and products.

Break probes (each restored): skipping the short round's zero fill, and adding `0.0 * mins`, both passed the two
prompt matmul tests. Their activations were symmetric about zero, so a block's `d * sum q` (what the min term scales)
was near zero, and Q5_K was not among the routing test's cases (its 2688 columns are not whole super-blocks). Now:
activations about a mean (`biased_rows`, both tests), and the routing test takes per-case columns, Q5_K at 2304
(72 blocks: a short last round), against `dequantized`'s weights instead of a simple-block reference. The probes
then fail: no zero fill, `Q5K 4096 x 130: token 0 row 0: 1415.32 vs 1422.17`; no min product, the same test plus
`Int8 Q5K (mul_mmq_cm_q5_k): error 5.843e-2 past 2.0e-3`. `--lint --vulkan`: 188/188, lint clean.

## Run 113 - 2026-12-15 12:33

End to end, Qwen4 UD-IQ4_XS 2K prompt resident (`iters.sh`), 4 alternated pairs: the #1306 build against this one.
```
           prompt tok/s                       TTFT ms
base       4533  4514  4506  4516  (4517)     451.8  453.8  454.6  453.5  (453.4)
int8 Q5_K  4636  4605  4589  4568  (4599)     441.7  444.8  446.4  448.5  (445.3)
```
+1.8% prompt, -8 ms TTFT, every pair the same way. `VULKAN_KIT_PROFILE_STEPS`: each 2K step runs `mul_mmq_cm_q5_k`
30 times at each shape, 1093 us (8192 x 2048) and 593 us (4096 x 2048), 50.6 ms against cm2's ~61 ms. Run 88 put
CUDA's mmq at 770 us for the larger shape, so ~10 ms more would be there.

## Run 114 - 2026-12-15 12:47

Numerics. `quantize kld --resident` takes one GGUF file, so the UD-IQ4_XS shards were merged with llama.cpp's
`llama-gguf-split --merge` (deleted after). Our GGUF loader refused the result, `GGUF split.count must be positive`:
the merge writes `split.count = 0` on the whole file (gguf-split.cpp), and llama.cpp's loader reads a count of 0 or
1 as no split. Fixed to match (`declared_split_count`), with a test (break-probed: failing on the old rule).

Base: Vulkan F32 with no int8 builds (`INFERENCE_VULKAN_NO_INT8_CM=1`, cm2's f16 activations everywhere), wikitext-2
test, 12 chunks of 2,048. Master's int8 set is a build with this branch's filter reverted to Q8_0 alone.
```
scored as                         mean KLD   median    p99      same top   PPL (base 6.1598)
int8 Q8_0 (master)                0.01555    0.00425   0.1849   95.19%     6.1748
int8 Q8_0 + Q5_K (this)           0.01590    0.00436   0.1800   95.10%     6.1796
CUDA BF16 (F32 refused: its recurrence kernels take f16/bf16)
                                  0.02706    0.00874   0.2764   93.63%     6.1511
```
Q5_K's int8 build adds 0.0004 to master's, within one run's noise; the int8 activations as a whole sit nearer the
cm2 base than CUDA does. That master's Q8_0 int8 alone moves Qwen4 by 0.0156 against cm2 is worth its own look
(q8_1 activations a block against f16): not this change's.

## Run 115 - 2026-12-15 14:06

Run 114's 0.0156 (master's Q8_0 int8 against a cm2 base) measured int8 against f16 activations, not against the model.
Earlier work this repeats in part: q8_1 activations cost Qwen3.8 27B ~0.0001-0.0009 (tqllm Run 15, exl3 Run 58);
Qwen4's hyper-connection reads lost ~0.04 to q8_1 and 0.0135 to f16 (#620, Run 53), which is why they read f32 (no
int8 path); Gemma 4's q8_1 floor (~0.1) is why `residual_activations` exists (sliding-window Runs 23-27), and kit
Run 41 left Qwen4 with the residual unmeasured (`quantize kld` didn't take it). Found on the way: the int8 prompt gate
ignored `op.residual`, so a residual model (Gemma 4) with Q8_0 (now Q5_K) tensors took plain q8_1 prompts on NVIDIA
since Run 88; the gate now declines them to cm2 (test case per type, break-probed), and `quantize kld` takes
`--residual-activations`.

Against llama.cpp's BF16 base (`llama-bf16-wikib-c512-ch40.kld`, 40 x 512), Qwen4 UD-IQ4_XS (shards `;`-joined),
`kld_res.sh`:
```
                                        mean KLD   median    p99      same top   PPL (base 7.5550)
Vulkan, int8 off (NO_INT8_CM)           0.05841    0.02074   0.6671   90.71%     7.6321
Vulkan, master (Q8_0 int8)              0.05904    0.02063   0.6858   90.57%     7.5890
Vulkan, this branch (Q8_0 + Q5_K int8)  0.05843    0.02065   0.6278   90.47%     7.6035
Vulkan, residual on (prompts to cm2)    0.05841    0.02074   0.6671   90.71%     7.6321
CUDA default                            0.06357    0.02231   0.6848   90.18%     7.5808
Vulkan decode steps                     0.05953    0.02122   0.6807   90.29%     7.5780
Vulkan decode steps, residual on        0.05941    0.02079   0.7021   90.62%     7.6194
CUDA decode steps                       0.06260    0.02257   0.6886   90.30%     7.6052
CUDA, residual on (prompt or decode)    fails: residual resolves CUDA's dtype to f32, whose GDN recurrence kernels
                                        (`prepare_recurrence_inputs_cuda`) take f16/bf16 only
```
- Against the model the int8 sets are level with f16 (within 0.0006 mean, medians 0.0206-0.0207): Run 114's 0.0156
  was a sideways move between two roundings, both ~0.058 from BF16. Nothing to remedy; the int8 Q5_K build stays.
- Qwen4's decode is 0.001 above its prompt pass on Vulkan here (kit Run 41 saw ~0.017 on UD-Q5_K_S), and the residual
  doesn't move it: no case for `residual_activations` on Qwen4.
- Lesson: score a numerics change against the model's own reference; a base from another rounding mixes in its own.

## Run 116 - 2026-12-15 14:06

#1218 again: the int8-off run above aborted at exit (glibc: `corrupted double-linked list`,
from `unlink_chunk` in `_int_malloc`). `coredumpctl dump`, gdb over every thread (core deleted after): thread 1 (the abort) in
`libnvidia-gpucomp.so.620.70.10` -> `malloc`; the main thread in `vkDestroyDevice` <- `ash destroy_device` <-
`vulkan-kernel-kit device.rs:1815 destroy` <- `shut_down` <- `inference-tensor shut_down_at_exit` <-
`__run_exit_handlers`. Same window as Run 108's sample (`Kernels::destroy`): our teardown frees driver state while the
driver's compiler thread works. 1 abort in this session's ~11 model runs since #1306.
Vulkan offers no query for that thread (pipeline creation feedback and executable properties end at creation;
deferred host operations cover ray tracing only; `VK_NV_disk_cache_utils` is listed but not in the 1.4.341 registry).
Options: wait at teardown until `[vkrt]_Analysis`'s CPU time (`/proc/self/task/*/stat`) stops moving; skip device
teardown at process exit; or pipeline binaries (`VK_KHR_pipeline_binary`, untested whether they leave the driver
anything to analyze).

## Run 117 - 2026-12-16 09:07

Question (#1218): why the exit-time heap corruption still happens with #1349's wait for the driver's analysis threads.

Setup: full `scripts/local_ci.sh --vulkan`, now with glibc's checking malloc preloaded for the suite
(`LD_PRELOAD=libc_malloc_debug.so.0 MALLOC_CHECK_=3`). Plain, it aborted `flash_next_vulkan_kv_on_host_decodes_as_in_vram`
in 2 of 2 runs (once without the checker, once with). With `INFERENCE_VULKAN_NO_INT8_CM=1 INFERENCE_VULKAN_NO_CM2=1`
every run aborts at exit, in that test and `vulkan_matrix_core_paged_prefill_matches_each_row_scored_alone`; alone
(3 tries each) neither does: it takes the suite's contention, which keeps the driver compiling at exit.

Cores:
- With the wait: the abort lands inside it (main thread sleeping in `wait_for_driver_analysis`, nothing destroyed
  yet), on `[vkrt]_Analysis` in `libnvidia-gpucomp` (`corrupted double-linked list`). glibc's exit-handler lists in
  the core (pointers demangled with the TCB guard): ~9,000 handlers in 293 lists, nearly all the driver's; three
  `libnvidia-gpucomp` handlers were registered after ours (`stop_work_for_exit`) and had already run. The
  compiler's lazily registered destructors run before our handler, then the wait keeps the process alive while the
  analysis thread compiles against freed state.
- Without the wait: the main thread in our `destroy_pipeline_layout` beside the analysis thread
  (`free(): invalid pointer`), the original race.
- With no teardown at exit: the main thread in `libGLX_nvidia`'s own destructor (from `_dl_fini`) closing the device,
  the analysis thread aborting beside it. The driver tears itself down under its own thread.

Validation layer (`VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`, the test alone, builds made serial): no threading
errors. Four pipelines declare more shared memory than allowed (`mul_mmq_cm_q5_k` 72704, `mul_mmq_cm_q8_0` 63488,
`paged_prefill_cm2_h512` and `_quant` 43140 against 40960 after the cooperative-matrix reserve). Not the cause:
turning their paths off made the abort more frequent (above), and the first sighting predates all four.

A/B, 3 full runs each with int8 CM and cm2 off (runs aborting, flash_next / paged prefill):

| variant | flash_next | paged prefill |
|---|---|---|
| master (wait at exit) | 3 | 3 |
| wait for the analysis threads after load, before registering the exit handler (~50 ms, idle) | 1 | 3 |
| no wait at exit | 2 | 0 |
| no teardown at exit | 1 | 0 |
| exit handler registered again whenever the engine goes idle | 0 | 2 |

Reading: the analysis thread is idle after load and busy again by the end (the driver's own background work; every
pipeline is built at load). Whatever tears down under it (our destroys, the compiler's late-registered destructors,
the driver's library destructors) corrupts the heap. Waiting helps only when our handler runs before the driver's;
when it runs after (no engine to re-register it), the wait only lengthens the exposure.

## Run 118 - 2026-12-16 09:28

Question (#1218): does shutting the device down from a main-thread TLS destructor, which glibc runs at `exit()` before
any exit handler, keep the driver's late-registered handlers from running first?

Change: a `thread_local!` guard on the main thread, touched by an `.init_array` constructor, whose drop runs the
Vulkan shutdown (wait for the analysis threads, then destroy); the `atexit` handler stays as the fallback for an exit
from another thread, both behind one `Once`.

Result, full `scripts/local_ci.sh --vulkan` runs (runs with an abort at exit):
- int8 CM and cm2 off, with the checking malloc: 0 of 3 at exit (master: 3 of 3, both tests each time). One run lost
  `vulkan_gdn_recurrence_advances_a_pool_row_in_place` at 0.5 s, mid-test, to `double free or corruption (out)` in
  `libGLX_nvidia`'s constructor during `dlopen` (`call_init`): the driver's `free` there reached libc's
  `__libc_free` directly, not the preloaded checker's, an artifact of the preload. So the checker does not go into
  `local_ci.sh`.
- int8 CM and cm2 off, no preload: 0 of 3.
- defaults: 0 of 2 (192 of 192 passed).

For the next occurrence, `local_ci.sh` now saves every thread's stack (gdb over the core, ~2 s) of each core this
checkout's test binaries dumped during the run, to `target/nextest/cores/`, while the binary still matches it.
systemd's own trace (`coredumpctl info`) stops after two threads, unsymbolized, and a rebuilt binary turns every
frame of an older core into `??`.

## Run 119 - 2026-12-16 10:04

Question: can the four kernels the validation layer flagged (Run 117) fit their shared-memory limit without losing
speed? Kit timings on the 3090, paired alternating reps.

- `paged_prefill_cm2_h512` (and `_quant`): V pad 4 gives error inf, since the cooperative-matrix loads need 16-byte
  strides. V pad 0 (unpadded) is the same speed or faster than pad 8. Shipped with pad 0, against pad 8 as a variant:
  x1.075 slower for pad 8 at both 4096 and 16384 keys, error 0. 35460 B, under the 40960 left after the 8 KB
  workgroup-matrix reserve. The bench's break probe had always reported error 0: `PROBE_NO_K` was defined nowhere,
  so it compiled the shipped kernel. Now stubbed in the cm2 kernel (`PROBE_NO_K` / `PROBE_NO_V`): error 0.36-0.40.
- `mul_mmq_cm` raw words (`a_raw`) sharing the token tile (`b_q`), one more barrier a step. Two runs at Qwen4's
  2K-prompt shapes:
  - Q8_0: x1.016 / x1.017 / x1.016 (63488 -> 46080 B).
  - Q5_K: x0.983 / x0.984 / x0.982 (72704 -> 58368 B, still past 49152: `a_min`/`b_min` hold another 12 KB).
- The MoE Q8_0/Q5_K variants (BN 64) were over too, by the same arithmetic (52224 B, 58368 B). No test creates them,
  so the validation layer never saw them.
- A check at pipeline creation (SPIR-V workgroup variables against `maxComputeSharedMemorySize`, less the cm2
  reserve for workgroup-scope matrices) made `Context::new` fail on Q5_K. The kernel tests' `context()` treats any
  open error as "no device" and skips, so the guard test passed both with and without the fixes.

Open: whether NVIDIA-tolerated oversize (the driver runs it to the SM's ~99 KB) is worth the spec limit at a speed
cost. Q8_0 at 63488 B also fits RDNA3's 65536; Q5_K's 72704 does not, so the int8 Q5_K matmul is past an AMD limit
too.

## Run 120 - 2026-12-16 10:23

Decision (user): keep shared-memory fixes that cost no speed; tolerate NVIDIA-run oversize where fitting would be
slower, as long as the kernel fits the limits a real device enforces (RDNA3's 64 KB).

- Kept: h512 cm2 prompt attention unpadded (Run 119, x0.93); Q5_K's raw words sharing the token tile, dense and MoE.
  MoE Q5_K with cm2 off (its int8 build only exists without cm2): x0.988 at (512, 2048), x1.001 at (2048, 512),
  49152 B. Q8_0 back to separate tiles.
- The check left pipeline creation (a refused kernel must not stop a load) for a device test over every built shader,
  `every_shader_fits_the_device_shared_memory`: within the device's limit (less the cm2 reserve for workgroup-scope
  matrices), or, for named int8 matmuls, within 64 KB. Specialization-constant lengths (the multi-row matvecs: IMul,
  UDiv, IEqual, LogicalNot, UGreaterThan, Select) are evaluated at their defaults, not the values a build passes.
- It found five more dense int8 matmuls past 48 KB (Q4_0, Q4_1, Q4_K, Q5_0, Q5_1: 58368 B, the offset types' min
  tiles), built on NVIDIA only with cm2 off; named in the test's list beside Q8_0 (dense, MoE) and dense Q5_K.
- Break probe: h512 back at pad 8 fails it with "43140 bytes of shared memory, past 40960", the validation layer's
  figures.
- The kernel tests' `context()` now fails where a device opens and the context does not, instead of skipping.

`scripts/local_ci.sh --lint --tests --cuda --vulkan`: Vulkan 193/193, CPU 3565/3565, CUDA 3812/3812.
