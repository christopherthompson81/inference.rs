# Vulkan Qwen4 decode speed

Issue #1139: Qwen4-35B-A3B (unsloth UD-IQ4_XS, resident) on Vulkan decodes at ~65 tok/s on the 3090, CUDA at
114-124. Earlier work and the per-kernel comparison: `vulkan_expert_offload_investigation.md` Runs 8-15.

## Run 1 - 2026-12-07 04:00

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

## Run 2 - 2026-12-07 05:00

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

## Run 3 - 2026-12-07 05:40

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

## Run 4 - 2026-12-07 08:00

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

## Run 5 - 2026-12-07 10:30

Question: after the syncs (Run 4), how much does the host still hold the token? Same Nsight trace as Run 1 (4 s of
decode 40 s in), with the identity slots memoized, scalar clamps as map ops and PLE's all-ones decode mask skipped:
```
71.8 tok/s traced (~13.9 ms a token)
GPU busy 2.621 s of 3.803 s (68.9%): ~9.6 ms a token (Run 1: ~11 ms)
gaps 27,729 (~100 a token, was ~240), median 35.1 us, p90 63.4 us; vkQueueSubmit 24,022
```
The GPU's own work fell with the drains; the host still leaves it idle ~4 ms a token. A replayed step would bring the
token toward the GPU's ~9.6 ms (~100 tok/s). Replay it is.
