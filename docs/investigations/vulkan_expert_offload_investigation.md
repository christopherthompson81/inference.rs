# MoE expert offload on Vulkan

A MoE GGUF larger than a Vulkan card fails to load: on CUDA its routed experts stay in host memory behind a per-layer
VRAM cache (`moe/experts/offload.rs`), on Vulkan every weight goes on the device. Goal: the same offload on Vulkan, so
a discrete AMD/Intel/NVIDIA card runs a quant that does not fit, at a decode speed near CUDA's offload.

## Run 1 - 2026-12-07 04:00

Question: can the CUDA offload be ported, and what does a host round trip per MoE layer cost on Vulkan?

Starting point (qwen4exp Run 118): unsloth Qwen4-35B-A3B UD-Q5_K_S (38.4 GiB) on `--vulkan` (3090): no room for the KV
cache, the whole file placed on the device. UD-IQ4_XS (fits): 55.7 tok/s on Vulkan, 109.5 on CUDA.

The CUDA offload does not port: a decode step never waits on the host (it runs inside a CUDA graph; the GPU looks
slots up in a table in mapped host memory, rings a doorbell a host thread polls, and spins until the CPU has run the
misses). Vulkan has no graphs and a shader spinning on host memory risks the driver's job timeout.

Probe (scratch example, removed): a Vulkan matmul chain on the 3090 with one device-to-host read of 8 values and one
small upload per link.
```
1 layers: with a round trip each 0.133 ms, without 0.111 ms, per round trip 22.4 us
40 layers: with a round trip each 4.558 ms, without 3.281 ms, per round trip 31.9 us
```
~32 us a layer, ~1.3 ms a token over Qwen4's 40 MoE layers: affordable beside a ~10-18 ms token.

The other design, the GPU reading misses straight from host memory over PCIe (no host round trip), is out as the
portable one: `ImportedMemory`'s pages are validated every submit (~0.8 us a MB on RADV, ~20 ms a submit for 25 GB
of experts), and AMD cards are Vulkan's main users. Possible later as an NVIDIA-only path.

Design (A): per MoE layer on a decode step, read the routes (and the activations) to the host; the host maps each
route to a cached slot or the zeroed slot 0 (as CUDA's MISS_SLOT); the GPU runs every route over the cache stack
(misses read zeros, so give zero) while the CPU runs the misses on the existing `CpuExperts` kernels over the GGUF
mapping; the two outputs are added. Fills: missed experts copied into the least recently used slots, ordered on the
stream after the step that read the victim. Prompt chunks: later (staging the routed experts, as CUDA does).
Planner: `offloadable_experts` and its slot sizing take a single Vulkan device as they take a single CUDA one.

Next: phase 1 = planner + loader + decode path with fills on the compute stream, then measure the Q5_K_S on the 3090.

## Run 2 - 2026-12-07 05:30

Question: does phase 1 (planner + `VulkanOffloadedExperts`: routes read back each forward, all routes over the cache
with misses on the zeroed slot, CPU misses from the GGUF mapping, one fill a forward on the compute stream) load and run
unsloth's UD-Q5_K_S on `--vulkan`?

Planned (no cache size given): `slots=204 experts=256 context=32768`, then the load failed: "PagedAttention KV cache
requires 520 MB but only 475 MB is safely available": the planner's sizing of a Vulkan load is ~45 MB short.
The planned context ignores QSA's Vulkan cap (2,051 tokens), so 32K of KV is reserved that the model cannot use.

`--moe-expert-cache 180`: loads, 21.4 GB used, 1,489 MB KV; greedy text matches CUDA's.
```
rep 0: 26.8 tok/s   rep 1: 35.9   rep 2: 34.9     (64 tokens, short prompt; CUDA offload 104.8, IQ4_XS resident Vulkan 55.7)
```
Next: where a token's time goes (round trip, CPU misses, fills, GPU idle while the CPU runs misses), then the sizing.

## Run 3 - 2026-12-07 07:00

Question: where does phase 1's token go, and does removing the per-layer round trip pay?

Temporary timers in the forward (removed), UD-Q5_K_S, 180 slots, 256-token story decode:
```
PROBE per token: miss 0.7% read 2.32 ms cpu 0.77 ms fill 0.49 ms      (token ~28 ms)
```
Misses are rare and cheap; the round trips are not. Same file both ways (UD-IQ4_XS): resident 60.8 tok/s, offloaded
with 255 of 256 cached (no misses) 40.9: ~8 ms a token from 40 waits, each one leaving the GPU idle while the host
records the next layer, not just the 3 ms of reads.

Design B, no waits: the device reads misses from host memory over the bus. Probe (scratch example, removed): a Q5_K
expert stack, 256 x 512 x 2048, matvec over routes to distinct experts:
```
1 routes vram: 11.8 us   host: 13.1 us      (one expert again and again: L2-resident, not a bus rate)
8 routes vram: 18.1 us (318.8 GB/s)   host: 266.8 us (21.6 GB/s, the PCIe 4.0 x16 rate)
```
A miss costs ~0.1 ms (three projections) over the bus. Host buffers come from the driver (`Buffer::exact_host`), not an
import, so RADV's per-submit page validation of imports does not apply.

`VulkanOffloadedExperts` rewritten: device tables map expert -> slot and expert -> host index; every route runs over
both stacks and the two are added; routes are copied to host memory each forward (`HostCopy`) and read by a later
forward once landed (never waited on); misses fill the LRU slots with device copies host -> slot, tables written after,
all ordered on the stream. The CPU expert path is not used.

First try mapped the routes a stack does not serve to a zeroed expert: 35.8 tok/s, no better. Each layer's zeroed host
expert is its own memory, so every layer streamed ~2.2 MB of zeros over the bus (~86 MB a token). Fix: the matvec
shader skips a route id of `MOE_SKIP_ROUTE` (writes zeros, reads no weights); decode uses skipping tables, a prompt
(tiled kernels, no skip) the zeroed ones.
```
UD-Q5_K_S, 180 slots:      41.8 / 48.9 tok/s (phase 1: 35.9)
UD-IQ4_XS resident:        57.6 / 60.8
UD-IQ4_XS, 255 slots:      49.6 / 55.1
UD-IQ4_XS, 180 slots:      44.7 / 55.0
```
The offload now costs ~10% over resident (two passes, two gathers, the add, the route copy), and 180 vs 255 slots
does not show at this prompt's miss rate.
Next: prompt speed (zeroed tables, tiled kernels), the planner's ~45 MB short sizing, tests.

## Run 4 - 2026-12-07 09:30

Question: can prompts skip as decode does, and why did the default plan come up short?

Skips everywhere: `moe_sort` leaves a skipped route out of the tiles and places it after every expert's routes (the
f16 gather reads an order entry per route); the op zeroes `y` first when `skips` is set and the tiled kernels run
(they leave a skipped route's rows unwritten). With skips on every path the zeroed tables, the host stack's zero expert
and the reserved slot 0 go: one table pair, a cache of exactly `slots`.
```
UD-IQ4_XS, 180 slots:  prompt (1,729 tokens) 563 / 482 / 621 tok/s (zeroed tables: 493 / 571 / 600); decode 52.9
UD-IQ4_XS resident:    prompt 878 / 894 / 891; decode 60.8
```
The zero-expert reads were not the prompt cost: a prompt's misses are; every 64-route tile of an uncached expert reads
it over the bus. Prefetching the next layer's routed experts during this one (CUDA's staging) is the next step there.

Default plan: `slots=204`, then "requires 520 MB but only 504/505 MB is safely available". Temporary prints:
```
PLANPROBE avail=23392 cap=22880 model=20282 act=64 cache=1978 mapping=22 spare=Some(534)
POSTPROBE avail=3065 total=24576 future_reserved=2048
```
The model estimate is right (23,392 - 20,282 - 22 = 3,088 predicted free, 3,065 found). The post-load sizing raises a
Vulkan device's reservation to `VULKAN_ACTIVATION_RESERVE_BYTES` (2 GiB), which the planner did not; now both call
`paged_attention::device_reservation_bytes`. Page tables for host memory, probed (scratch example, removed):
```
1.7 GiB in host memory: VRAM +0 MiB   3.4: +0   5.2: +1   6.9: +5
```
~0.7 MiB a GiB; the plan counts 1 MiB a GiB of host experts on Vulkan (`VULKAN_HOST_MAPPING_BYTES_PER_GIB`).
```
UD-Q5_K_S, default plan: slots=196, KV 520 MB (32,736 tokens), 21.2 GB used
  decode 45.2 / 52.4 tok/s; prompt 758 / 799 tok/s
```
The commenter's command (`--vulkan --pa-kv-on-host --pa-cache-type q8`, unsloth UD-Q5_K_S) now loads and runs.
Left: the plan sizes KV for 32K although QSA caps Vulkan at 2,051 tokens (~500 MB of slots); prompt prefetch.

Tests: `vulkan_expert_matvecs_skip_routes` (matvec, tiled and matrix-core paths), `offloaded_experts_match_resident_ones`
(decode steps with fills between them, then a prompt; outputs as resident experts give them).

## Run 5 - 2026-12-07 11:00

Question (step 4 of the plan): what does QSA (Qwen4's sparse attention) need on Vulkan, where the context is capped at
2,051 tokens without it?

Pieces of a QSA layer (`qwen3_5/qsa.rs`) and where they run today:
```
indexer projection, write_rows into the auxiliary paged layers    generic
pooling (index_select, mean, rms_norm, rope)                      generic
scores: qsa_scores (fused) | scores_gemm (>= QSA_GEMM_SCORE_ROWS)  CUDA kernel + cpu_fwd | generic
qsa_select_cells / qsa_select_mask, qsa_decode_plan               CUDA kernels + cpu_fwd (a Vulkan input runs cpu_fwd
                                                                  on a copy: a sync)
selected_table (a row per sequence, kv length)                    CUDA-gated (fattn's varlen padding)
attend_gathered (gather kept cells to a compact cache, paged fattn) CUDA only
attend_selected (masked paged fattn)                              CUDA only
```
Vulkan's paged decode kernel takes a block table and a length per sequence, as fattn's paged kernel does in
`attend_gathered`: gathering each row's kept cells into a compact cache and running each row as its own sequence over
it serves decode and prompts alike, so Vulkan needs no masked path. The one new kernel is the cell gather, over the
three cache layouts (float K `[blocks, heads, d/x, bs, x]`, float V `[blocks, heads, d, bs]`, quantized rows
`[blocks, heads, bs, row]`), all an offset `page, head, a, cell, b` with per-layout strides.
Plan: gather kernel + `attend_gathered` on Vulkan; scores through `scores_gemm`; selection on the CPU at first (one sync
a QSA layer), a kernel after; QSA on for Vulkan in the loader. Branch feat/vulkan-qsa.

## Run 6 - 2026-12-07 13:00

Question: does QSA run on Vulkan with the gathered path alone, and match CUDA?

Built: `qsa_gather.comp` (any of Vulkan's three cache layouts read as 16-bit units `(pages, heads, a, block_size, b)`),
`attend_gathered` on Vulkan (gathered K/V, then the paged decode kernel a row a sequence), `selected_table` off CUDA,
scores through `scores_gemm` off CUDA, `prefill_kept` always on Vulkan (no masked path), QSA on for Vulkan. The
indexer's auxiliary layers are float, which Vulkan laid out vLLM's way, while QSA reads them a row a cell: on Vulkan they
stay head-major, written by a new `paged_rows_write.comp`. Pooling norms in f32 off CUDA (Vulkan's RMS norm takes no f16).

UD-IQ4_XS on the 3090, `--pa-cache-type q8 --pa-context-len 32768`, a 12,857-token prompt (cap was 2,051):
```
needle at the start:  Vulkan 'MARIGOLD-7' (36.0 s)   CUDA 'MARIGOLD-7' (3.7 s)
96-token greedy answer: identical text on both
selection on the CPU (cpu_fwd on a copy):  prompt 357 tok/s, decode 39.5 tok/s   (CUDA 3,595 / 114.3)
```
Profile over the prompt: 456 ms of GPU work in a 5 s window: host-bound, a sync per 64-row slice per QSA layer.

## Run 7 - 2026-12-07 14:00

Selection on the GPU (`qsa_select_cells.comp`: radix select of the row's top k visible blocks, NaN lowest, ties to the
earlier block, then an in-order walk; CUDA's segment pre-pass left out). Matches the CPU exactly
(`vulkan_selects_and_gathers_as_the_cpu`, with ties, NaNs, padding and short rows; the gather too).
```
prompt 682 tok/s, decode 51.4 tok/s, generation identical to CUDA
```
Profile: now GPU-bound (4.7 s of 5 s); `rows_f32` 44% of it. Summing the indexer heads by a ones matvec instead of
`sum(1)`: 705 tok/s, decode 45.9, text changed: not it, reverted. Labelled the row ops in the profile:
```
rows_f32  Sum rows=8388608 cols=4   76 dispatches  1915.2 ms  25200.5 us each
```
The hyper-connections' sum over 4 streams at every token x hidden of a 4,096-token chunk, a 256-thread workgroup a
row. Not QSA's: every Vulkan prompt on this architecture paid it. Reductions of rows up to 32 long now run a thread a
row (`per_thread`):
```
12.8K prompt: 1,085 tok/s (was 682); 1,729-token prompt: 1,523 tok/s (was ~890); decode 51.9 / 52.0
```
The greedy text now differs from CUDA's at one formatting choice (a list vs a table, same content): the sequential
sum rounds differently from the tree. UD-Q5_K_S with expert offload and QSA, default plan (192 slots, 32K):
```
29,786-token prompt: 946 tok/s; decode 39.6 tok/s; needle 'MARIGOLD-7'
```
Seen once in a Vulkan test batch, not again in two reruns: `a_vulkan_weight_holds_its_blocks_once` failed (a weight
placed in host memory when the device was near full, so mapped).
Left: CUDA's segment pre-pass for very long rows (selection reads every pool a row at 1M); a planner that sizes the
cache for the context the device can use.

## Run 8 - 2026-12-07 15:30

Question (step 5): where does a Vulkan decode token go?

UD-IQ4_XS resident, 256-700-token decodes, `INFERENCE_VULKAN_PROFILE`:
```
44.7 tok/s; 3,103 dispatches a token; GPU busy 14.8 ms of ~22 ms a token
per token: quantize_q8_1 364, map_f32 Mul n=8192 255, Affine n=4 162, Add n=8192 85, Copy n=8192 82, Sigmoid n=8192
81, Silu n=256 81, Sigmoid n=4 81, Sum cols=4 81, ...
```
~80 of each a token: the hyper-connection reads and writes (40 layers, two each), about 15-20 small dispatches each,
which CUDA fuses into five kernels (hyper.cu). `hyper.comp` ports them (group norm, mix, scaled silu, inject weights,
inject-add; f32), `vulkan_hyper_ops_match_their_formulas` checks them against the tensor ops they stand for.
```
decode 55.2 / 58.4 tok/s (was 44.7); 2,367 dispatches a token; GPU 13.6 ms a token
prompt 1,729 tokens 1,782 tok/s (was 1,523); 12.8K 1,182 tok/s (was 1,085)
```
(A first cold run read 974 tok/s on the short prompt; reruns 1,762-1,820.) Run-to-run decode varies 51-59 tok/s.
Host profile (perf, no call graphs at paranoid 2, whole process): the NVIDIA driver's `[vkrt] Analysis` thread ~43% of
samples (libc, vdso clock_gettime), driver rwlocks and memmove in the recording thread: per-dispatch cost is largely
the driver's, so fewer dispatches is the lever. Left: 363 activation quantizations a token (distinct inputs, cached
already), the hyper-connection projections (inject m=4 and mix-down m=256 read the same normed input: one matvec).

## Run 9 - 2026-12-07 16:00

Question: how does Vulkan decode hold up with context (QSA's selection reads every pool of the row)?
UD-IQ4_XS, `--pa-context-len 131072`, q8 cache, after Run 8's kernels:
```
short prompt: 55-58 tok/s   29,786 tokens: 47.4 tok/s   103,547 tokens: 41.7 tok/s
```
(The 103K prompt reused the 30K one's cached prefix, so its prompt rate, 1,525 tok/s, is not a cold one.) A 30% slide
over 100K: the segment pre-pass CUDA uses for long rows would recover part of it; not urgent.

## Run 10 - 2026-12-07 18:30

Question: does Vulkan's Qwen4 match CUDA's distributions? `unquantized_activation_forward` (the hyper-connection
reads' Q8_0 projections, kept at f32 activations on CUDA: 8-bit activations there cost ~0.04 KLD, qwen4exp Run 33)
returned `None` off CUDA, so Vulkan ran them at 8 bits.

Measure (no KLD scorer on Vulkan): 8 chat prompts, 128 greedy tokens, top-20 logprobs on each backend; KL(CUDA ||
Vulkan) over CUDA's top 20 at each position before the texts diverge (same context there). UD-IQ4_XS, q8 cache, the
LAN server stopped (a first try beside it placed Vulkan's layers 1-39 on the CPU: discarded).
```
8-bit activations (before):   141 positions  KL mean 0.0457  median 0.0002  p90 0.1597  max 0.9969
exact Q8_0 matvec on Vulkan:  172 positions  KL mean 0.0315  median 0.0001  p90 0.0648  max 1.0636
```
`mat_vec_exact_q8_0.comp`: Q8_0 weight times f32 activations, a workgroup a row. Three layouts timed on decode's two
shapes (m=256 k=8192 and m=4 k=8192; the 8-bit kernel 9.6 / 9.3 us):
```
256 threads, a block each, 8-row shared reduction:  29.2 / 10.0 us   (decode 41 tok/s)
64 threads, a block each in turn, subgroup sums:    22.2 / 9.9 us
a value a thread:                                   67.3 / 68.1 us   (35 tok/s)
8 threads a block, 4 values each (vec4 x):           8.7 / 7.3 us    decode 59.2 / 63.0 tok/s, prompt 1,834 tok/s
```
Faster than the 8-bit path, which also quantized the input first. A prompt's many rows go through the dequantized
weight in f32. The rest of the gap to CUDA (mean 0.03) is not traced yet: attention, GDN and the MoE kernels differ by
backend; a near-tie or two dominate the mean (max 1.06, median 0.0001).

## Run 11 - 2026-12-07 19:30

Question: is Vulkan's remaining 0.03 gap to CUDA a bug, or backend noise? A floor from two valid CUDA configurations:
the same UD-IQ4_XS with `--moe-expert-cache 128` (half the experts' misses run on the CPU's kernels), same measure.
```
CUDA vs CUDA, half the experts on the CPU:  239 positions  KL mean 0.0181  median 0.0001  p90 0.0490  max 0.8323
CUDA vs Vulkan (after Run 10):              172 positions  KL mean 0.0315  median 0.0001  p90 0.0648  max 1.0636
```
The same order, on 8 prompts: noise between kernels, not a missing exact path. Not chased further.

## Run 12 - 2026-12-07 20:30

Dispatch cuts. The MoE's gated shared expert ran as a one-output matvec, a sigmoid, a multiply and the add into the
experts' sum, 40 times a token: `hyper.comp` takes a `GATED_ADD` mode (`a + sigmoid(c[row]) * b`), and Qwen3.5's sparse
block hands its gate logits to it on Vulkan.
```
dispatches a token: 2,367 -> 2,206; decode 51.4 / 56.7 tok/s on a hot card (every kernel ~10-60% slower than Run 10's
run, e.g. mat_vecs_q6_k 16.3 us against 10.1: thermal drift, kernel-ab-timing), so no tok/s claim
```
Not done: stacking the hyper-connection reads' mix-down (256 rows) and inject (4 rows) into one exact matvec, since both
read the same input. A prompt's rows still need the separate weights, so the stack would duplicate ~180 MB of VRAM (two
cached experts a layer under offload) for ~0.6 ms of GPU a token.

## Run 13 - 2026-12-07 21:30

Question: with decode at ~60 tok/s on Vulkan and ~120 on CUDA (UD-IQ4_XS, 3090), where does Vulkan's token go now?

Host: per-thread CPU over a 600-token decode (/proc task stat): the recording thread 9.9 ms a 16.4 ms token (60%),
blocked the rest; NVIDIA's `[vkrt] Analysis` driver thread another 10.1 ms. Not CPU-bound: the GPU's kernel time sets
the token, plus the lag while a token's first dispatches are recorded after the previous one's sample.

GPU: Vulkan's profiler (a cool run) against nsys over CUDA decode (`--cuda-graph-trace=node`, 928 steps):
```
                      Vulkan                    CUDA
kernels a token       2,291                     2,234
GPU a token           14.8 ms                   7.9 ms
```
Same kernel count; Vulkan's are slower. Matched by function, us a token (Vulkan vs CUDA):
```
hyper-conn mix-up Q6_K 8192x256      1,280 (16.0 x 80)     409 (5.1 x 80, a short-k kernel)
MoE gate+up (iq4_xs)                 1,130 (14.1 x 80)     525 (13.1 x 40, gate and up in one launch)
hyper-conn reads' exact Q8_0         1,333 (8.7, 7.9 x 80) 631 (3.9 x 162)
hyper fused ops                      1,077 (2.6 x 407)     564 (1.0-1.9 x ~400)
Q5_K 8192/4096 x 2048 (attn, GDN)    1,188                 777
quantize activations                   716 (2.5 x 281)     454 (1.2 x 370)
router                                 452 (11.3 x 40)     178 (4.4 x 40)
KV write (quantized)                   352 (35.1 x 10)     small
attention decode                       403 (40.3 x 10)     276 (27.6 x 10)
argmax over the vocabulary             292 (one workgroup) in the sampler, small
```
About 4.3 ms of the 6.9 ms gap sits in these rows. In rough order of payoff over effort: the argmax (one workgroup over
248K logits), the quantized KV write (35 us for one token), gate and up of the experts in one matvec (the GGUF stacks
can be laid out as `ffn_gate_up_exps` at load), a short-k Q6_K matvec, the exact Q8_0 kernel's latency, the router.
The small fused ops' floor (2-2.6 us against CUDA's 1-1.2) is per-dispatch cost on the queue, not the ops.

## Run 14 - 2026-12-07 23:00

Run 13's first four items:
- argmax (and sum, max, min) of few long rows splits a row over workgroups (`rows_split.comp`, two stages); ties to the
  lowest index across slices (`vulkan_long_row_reductions_match_the_cpu`)
- the quantized KV write runs a thread a pair of 32-value groups (their scales share a word) instead of a thread a
  row: 4x the threads at head size 256
- a MoE layer's separate gate and up stacks are laid out at load as one `ffn_gate_up_exps`-style stack (each expert's
  gate rows then its up rows), one matvec for both
- Q6_K rows of at most 512 columns take `mul_mat_vecs_short_q6_k` (8 rows, 64 lanes over (row, block) pairs)

Profiler (one run): mix-up Q6_K 16.0 -> 12.7 us; gate+up 2 x 14.1 -> 25.2 us; argmax and the KV write gone from the top;
but the router and GDN read 1.6-2x slower than Run 13's run, and GPU busy only half the window: single runs on this
card mislead. Old and new binaries alternated (fresh load, 64-token warm-up, two 400-token decodes each, three rounds):
```
master:     63.0 57.8 63.8 60.8 63.0 65.2   mean 62.3 tok/s
items 1-4:  63.7 68.8 65.9 67.8 64.2 61.2   mean 65.3 tok/s   (+5%; SM 1950-1965 MHz, 60-63 C throughout)
```
~1-1.5 ms of kernel time a token saved, ~0.7 ms of wall: with the GPU near 13 ms a token and the recording thread
near 10 ms of CPU (Run 13), the two overlap imperfectly and both now bound the token. Beyond kernel work, the
lever is the host: fewer, cheaper recordings, or recording a decode step once and resubmitting it.

## Run 15 - 2026-12-08 00:00

The router (`moe_router.comp`): 8 picks of 256 experts as 8 workgroup-wide argmaxes over 128 threads, ~24 barriers a
token a layer. Now 32 threads, each owning the experts `e % 32 == t` (its flags, its scores), so only the reductions
cross threads: by subgroup ops alone where the workgroup is one subgroup, through shared memory where it spans several
(subgroups narrower than 32). `the_vulkan_router_routes_as_the_cpu_does` passes. Alternated, three rounds:
```
items 1-4:            62.8 64.1 59.3 60.5 61.6 63.2   mean 61.9 tok/s
items 1-4 + router:   65.7 69.4 63.5 69.2 62.2 64.2   mean 65.7 tok/s   (+6%)
```
The same items-1-4 binary read 65.3 in Run 14's session: sessions drift by ~5%, so only alternated runs compare.
The profiler, run after, still shows the router at 18.2 us and GDN, Q5_K at ~2x Run 13: a dispatch's timestamp
interval includes the barrier and queue gaps before it, so its per-kernel times overstate small kernels. Use it to
rank, not to measure a change.
