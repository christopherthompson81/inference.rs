# A Vulkan backend for UMA iGPUs

Target: the Radeon 780M (RDNA3, gfx1103, Mesa RADV) beside a Ryzen 7 7840U, sharing dual-channel DDR5-5600. Goal:
decode and prefill on the iGPU for models the CPU path runs today, starting with Nemotron 3.5 Lightning
(`nemotron_lightning_cpu_investigation.md`, Runs 13-14).

## Why

- The CPU's reads cap at 58-59 GB/s (its fabric link); the iGPU reads 73-79 GB/s from a model-sized buffer.
- llama.cpp's Vulkan backend runs Lightning recipe A at 22.2 tok/s decode and 411 tok/s prefill, against our CPU
  path's 17.8 plain / 20.4 with MTP and ~106 prefill.

## Decisions

- **Its own crate, `inference-vulkan`**, on `ash` (the loader opened at runtime, so a build needs no Vulkan SDK to
  link), with no dependency on `inference-tensor`, so the tensor crate can take it as its backend later. Everything
  is behind its `vulkan` feature; without it the crate is empty, so `--workspace` builds need neither `glslc` nor a
  driver.
- **Shaders compile ahead of time**: `build.rs` runs `glslc` over `shaders/*.comp` and embeds the SPIR-V.
- **Zero-copy weights**: the iGPU reads host memory at near carve-out speed, so weights the CPU path already holds are
  imported (`VK_EXT_external_memory_host`) rather than copied: 73 GB/s imported against 79 GB/s for GTT allocations,
  for no second copy of the model. GTT must be raised from the 4 GiB default (`amdgpu.gttsize`, `ttm.pages_limit`).
- **Bindings stay under 4 GiB** (a storage binding past it reads zeros), and one submission stays well under the
  GPU's job timeout (~2 s of work loses the device).

## Phases

1. Device, memory (import, GTT allocations), pipelines from embedded SPIR-V, and one kernel: a Q8_0 matrix-vector
   product, checked against a CPU reference and measured at full bandwidth on an `lm_head`-sized weight.
2. The rest of a decode step's kernels (Q5_0 / IQ4_NL matvec, routed experts, RMSNorm and elementwise ops, the
   Mamba conv and scan, attention over the KV cache, the router), each against the CPU path.
3. Whole layers recorded into one command buffer per decode step, so a token costs one submit; the model's forward
   on the iGPU, then MTP and prefill.

## Runs

### Run 1 - 2026-11-03 ~16:00

**Change:** `inference-vulkan`: a context (the integrated GPU first; push descriptors, host-memory import, 16-bit
storage), host-visible buffers (cached), zero-copy imports rounded out to the import alignment, pipelines from the
embedded SPIR-V, and `mul_mat_vec_q8_0` (two rows a 64-thread workgroup, the threads striding over a row's blocks,
a shared-memory reduction; f32 activations, u16 loads of the blocks).

**Tests:** `a_q8_0_matvec_matches_the_cpu` (333 x 2688, a weight starting mid-page, offset activations and
outputs, against an f64 dequantized reference); `scripts/local_ci.sh --vulkan`.

**Result:** an `lm_head`-sized weight (131072 x 2688 Q8_0, 374 MB) imported from host memory, twenty matvecs a
submit: 76.1 GB/s, 4.9 ms each (the raw-read test's imported ceiling was 73-79 GB/s).

### Run 2 - 2026-11-03 ~20:50

**Change:** `inference-vulkan` records into a stream: dispatches append to an open command buffer, submitted without
waiting every 64 dispatches, each followed by a barrier, with the resources a batch uses kept alive until its fence
signals. `Device::Vulkan` / `Storage::Vulkan` / `QStorage::Vulkan` in `inference-tensor` (a stub without the
feature): storage in host-visible buffers; every op, custom op and in-place op runs the CPU backend's kernel on a
copy and uploads the result; quantized weights keep CPU blocks. Model code that branches by device sends Vulkan
down the CPU's branch (Mamba's scan / conv / pool step, the MoE experts from their blocks, the mapped-CPU expert
backend), and CPU kernels' outputs follow their input's device. `--vulkan` / `vulkan:0` select it; F32 activations.

**Measured:** a submit-and-wait costs ~57 us on the 780M and a batched dispatch ~10-15 us, so the design submits only
when the CPU reads.

**Tests:** the backend's ops against the CPU's (`vulkan_backend::tests`); `nemotron_h_tiny::
a_long_prompt_scores_on_vulkan_as_on_the_cpu` (plain and Q8_0 experts, with the CPU's KV cache in f32: its f16 default
was the only difference, which the quantized checkpoint amplified to 0.015).

**Result (Lightning recipe A, 64-token prompt, 32 decoded):** prefill 23.3 tok/s, decode 3.0 tok/s (332 ms a token):
~0.5 ms an op of fallback (a synchronize, two copies, a fresh Vulkan allocation), the baseline the kernels replace.

### Run 3 - 2026-11-03 ~21:10

**Change:** host buffers pool by capacity (powers of two from 256 B to 256 MiB, up to 2 GiB idle): a dropped buffer
returns to its class, which the stream's retention makes safe, and a new one reuses it rather than allocating.

**Result (as Run 2):** prefill 23.3 -> 61.2 tok/s, decode 3.0 -> 8.1 tok/s (124 ms a token).

### Run 4 - 2026-11-03 ~21:40

**Change:** `map_f32` (unary, binary with broadcasting, affine, powf, elu, fill over strided f32 operands of up to 6
dims, by op code) and `copy_b32` (copies and fills of any 4-byte element bit for bit); `VulkanStorage` runs its unary,
binary, affine, powf, elu, strided and 2-D copies, same-dtype `to_dtype`, `try_clone` and `const_set` on them.

**Count first:** a decode step had ~285 fallback calls a token: binary ops, strided copies (`copy2d`), unary ops,
gathers, affine, f32 matmuls (router, attention), reductions, then the custom ops and in-place pool updates.

**Result (as Run 2):** prefill 61.2 -> 80.9 tok/s; decode 8.1 -> 6.6 tok/s. A native op leaves work in flight that
the next fallback op waits for (~60 us a submit-and-wait), so decode pays for every boundary until a layer's ops are
all on the GPU.

### Run 5 - 2026-11-03 ~23:00

**Change:** `mul_mat_vec_q5_0` beside Q8_0's; `CustomOp1::vulkan_fwd` (an op's Vulkan kernel, or `None` for the CPU's
on a copy); `QStorage::Vulkan` weights run decode and verify rows (up to 8) on the GPU from a driver-allocated copy of
their blocks, made on first use.

**Finding: imports cost every submit.** Weights first ran from zero-copy imports: decode fell to 3.4 tok/s, with a
submit of one small dispatch taking 1.3 ms. A tiny dispatch's submit with imports alive: 60 us with none, 181 us with
150 MB, 1547 us with 1.8 GB (~0.8 us a MB: RADV validates userptr pages each submit). With driver allocations alive:
36 us at 1.8 GB and 35 us at 6 GB. Imports suit one buffer streamed in long submits, not a model's weights; the GPU
clock (forced `high`) and the CPU's spinning workers were ruled out first.

**Kernels at Nemotron's shapes (synced / batched):** Q8_0 8448x2688 410 / 343 us (70 GB/s), Q5_0 3712x2688 157 / 100
us (69 GB/s), Q8_0 2688x4096 222 / 156 us (75 GB/s).

**Result (as Run 2):** decode 6.6 -> 7.1 tok/s (a weight copy each: +1.9 GB for recipe A's dense layers). Prefill
fell to 45.6 tok/s with the Vulkan quantized storage alone (the CPU path's tiles are a likely cause, to look at with
GPU prefill).

### Run 6 - 2026-11-04 ~00:00

**Change:** `rows_f32` (a workgroup a row: RMS norm, softmax, sum / max / min / argmax), `index_b32` (index_select and
gather over 32-bit words), `matmul_f32` (batched, every operand strided) and a sigmoid map op;
`CustomOp2::vulkan_fwd`, and the RMS norm, softmax and sigmoid ops' Vulkan kernels.

**Result (as Run 2):** prefill 45.6 -> 82.5 tok/s, decode 7.1 -> 6.8 tok/s: what still syncs a decode step are the
model's CPU branches (the experts, the router's sort, Mamba's conv and scan), which read their inputs back each layer.

### Run 7 - 2026-11-04 ~00:40

**Change:** `ssm_conv_step` and `ssm_scan_step` kernels update Mamba's conv and state pools in place at the batch's
slot rows, which stay on the GPU (the CPU kernels read them back to the host); granite takes them for a decode step on
Vulkan. `nemotron_h_tiny::a_vulkan_decode_scores_as_one_prefill` checks a Vulkan decode against the model's own
prefill, plain (1e-3) and with Q8_0 weights (0.05: the prompt's last row reaches `lm_head` alone, through Vulkan's
f32-activation matvec, where a whole-prompt score runs the CPU's int8-activation kernel).

**Result (as Run 2):** decode 6.8 -> 8.9 tok/s (112 ms a token), prefill 81 tok/s.

### Run 8 - 2026-11-04 ~01:20

**Change:** `moe_router` (a token a workgroup: scores, the selection bias, a stable top-k, the weights renormalized
and scaled, as the CPU router) and `moe_mat_vec_q5_0` (a Q5_0 expert stack's rows for each route, the route's
expert id read on the GPU); the ungated experts run a decode step's routes (up to 64) as up, relu^2, down and the
k-way weighted sum (a batched matmul) on Vulkan, and `moe_router_topk` routes on it.

**Tests:** `the_vulkan_router_routes_as_the_cpu_does` (every score and weight function, bias and clip);
`a_vulkan_decode_scores_as_one_prefill` with Q5_0 weights too.

**Result (as Run 2):** decode 8.9 -> 16.8 tok/s (59.5 ms a token); prefill 71 tok/s. Recipe A's expert stacks are
copied once into driver memory (~14 GB of GTT) on first use.

### Run 9 - 2026-11-04 ~02:10

**Change:** `INFERENCE_VULKAN_PROFILE` times every dispatch with GPU timestamps and prints each kernel's share every
5 s. It showed the weight reads at bandwidth (Q8_0 matvecs ~79 GB/s, the Q5_0 experts ~78 GB/s) and three kernels
far off it: the scan step (a thread a 512-byte state row, uncoalesced: 275 us), the router (its top-k on one thread:
171 us) and the f32 matmuls (a thread an output over a strided row: ~6.9 ms a token). The scan now gives a state row
32 lanes of 4 states summed by a clustered subgroup add (57 us), the router's scores and each pick's argmax run over
the workgroup (12.5 us), and a matmul with a k of 64 or more gives each output a workgroup splitting its dot product.

**Result (as Run 2):** decode 16.8 -> 22.8 tok/s (43.8 ms a token; llama.cpp's Vulkan backend: 22.2), prefill 79 tok/s.
Per token now: Q8_0 matvecs ~20 ms, Q5_0 experts ~14 ms, the shared expert ~5 ms, everything else ~5 ms.

### Run 10 - 2026-11-04 ~02:50

**Change:** `paged_cache_write` (reshape_and_cache over f32 vLLM-layout caches, the i64 slots read on the GPU) and
`paged_decode` (a workgroup a (sequence, head): scores into shared memory, softmax, then a value dimension a thread);
the CPU-only build's paged-attention ops take them on Vulkan, the prompt's gather runs the CPU's on host copies, and
`--paged-attn on` enables paged attention on Vulkan, so the MTP head attaches.

**Tests:** `vulkan_paged_attention_matches_the_cpu` (cache bytes equal, decode within 1e-4);
`an_mtp_head_drafts_on_vulkan_without_changing_greedy_output`.

**Result (`--pa-context-len 8192`):** paged decode 22.8 tok/s, as non-paged; MTP 2 15.5 and MTP 3 15.4 tok/s. The
GPU is busy 67 % of an MTP step: Mamba's multi-token path (verify and replay) still runs on the CPU, and each verify row
is its own matvec dispatch, reading the weights once a row. Without `--pa-context-len` the cache is fitted to free memory
and one layer's buffer passes the 4 GiB binding limit.

### Run 11 - 2026-11-04 ~04:00

**Change:** multi-row Q8_0/Q5_0 matvecs (`mul_mat_vecs_*`, up to 8 rows, each weight block decoded once for all rows;
one row keeps the single-row kernels, 76 vs 61 GB/s). The scan and conv step kernels take a sequence (`seq` steps a
dispatch, the state held across them), so granite's multi-token path (prompt chunks, MTP verify and replay) runs them
on a copy of the gathered state. Three host round trips went: the pool's slot clamp (a u32 `minimum` the backend runs
on the CPU; the row select clamps its ids instead), the replay's scatter indices (stashed from the step's host
indices), and the sampler's full-vocabulary filter and `WeightedIndex` for top-1 (it takes the argmax). A batch is
submitted after 8 dispatches when nothing is in flight, so the GPU starts soon after a synchronize.

**Tests:** the scan test runs 3 steps and checks the advanced state; the tiny Nemotron-H takes 128 states, so its
Vulkan tests run the scan kernels; `top_1_sampling_at_a_temperature_takes_the_argmax`.

**Result (`--pa-context-len 8192`):** MTP 2 15.5 -> 25.7 tok/s, MTP 3 15.4 -> 25.2, plain decode 22.8 -> 23.7, prefill
79 -> 103 tok/s (llama.cpp's Vulkan backend: 22.2 decode). The GPU is busy ~62 % of an MTP step before the sampler
change; prefill's matmuls and experts past 8 rows still run on the CPU.

**KLD (recipe A on Vulkan, `perplexity --device vulkan:0 --kld-base` over Run 3's BF16 base, 40 chunks of 512):** mean
0.00885 (median 0.00355, p99 0.078), top-1 96.22 %, PPL 6.5454 against the base's 6.5329; the CPU scored 0.0090.

### Run 12 - 2026-11-04 ~05:00

**Change:** a verify step's experts: 77 % of its 3 x 6 routes are distinct experts, so `moe_mat_vecs_q5_0` has the
first slot of each expert's run compute every slot routed to it (up to 8), the others leaving (766 -> 697 us a
dispatch). Paged decode splits the context into 128-position chunks, a workgroup a (chunk, kv head, sequence) scoring
all 16 of the kv head's query heads from vec4 key tiles in shared memory and summing values straight from the cache
(a value vec4 serving 8 heads), and `paged_decode_reduce` combines the chunks: before, each query head re-read its kv
head's cache, 345 -> 1038 us a call over a 512-token run, now 60 -> 110 us, with no context limit. f32 matmuls of 16 or
more rows and columns take a 64 x 64 tiled kernel (a long prompt's attention had launched a workgroup an output), and a
batch submits once its matmuls pass 4e9 multiply-adds: a 4096-token prompt had tripped amdgpu's job timeout.

**Tests:** `vulkan_expert_matvecs_match_the_dequantized_experts` (one token, shared experts, an expert past 8 slots);
`vulkan_paged_attention_splits_long_contexts` (32 over 2 heads, head 128, 700 and 257 positions, shuffled blocks);
`vulkan_tiled_matmuls_match_the_cpu`.

**Result (Run 6's four prompts, greedy, 256 tokens, `serve --vulkan --pa-context-len 8192 --paged-attn on`):**

| config | code | list | prose | counting | mean |
|---|---|---|---|---|---|
| plain | 24.47 | 24.47 | 24.42 | 24.40 | 24.44 |
| MTP 2, Q5_0 draft head | 25.33 | 25.04 | 22.21 | 28.91 | 25.37 |
| MTP 3, Q5_0 draft head | 25.43 | 23.99 | 19.44 | 30.77 | 24.91 |

MTP's text is byte-identical to plain's on all four. A verify step costs ~2.4 plain tokens (its experts ~2.3x, the
draft head's Q5_0 lm_head 3.3 ms a draft), so MTP gains 4 % on real text against the bench's synthetic prompt (26.5).
`bench --depth 4096`: plain 22.6 tok/s.

### Run 13 - 2026-11-04 ~05:40

**Change:** greedy sampling with no logprobs, penalties or bias asked takes the argmax on the Vulkan device and reads
back the token alone, as CUDA's top-1 does, instead of the vocabulary's logits and their softmax (the MTP draft rows
and plain decode take it; the verifier's target rows still score on the CPU).

**Result (Run 12's prompts):** plain 24.44 -> 25.05 tok/s, MTP 2 25.37 -> 26.52, text unchanged. Plain decode now
reads ~3.3 GB a token at ~82 GB/s, the iGPU's measured peak: only drafting gets past it.

### Run 14 - 2026-11-04 ~07:00

**Question:** the verifier's lesson from the DFlash 2 runs (a wide verify step should read its weights at the 1-row
kernel's bandwidth): how far off are the multi-row matvecs, and what closes the gap?

**Finding (`matvec_bandwidth`, a 131072 x 2688 weight, GB/s):** the f32 kernels were compute-bound past one row, each
block's 32 scalar activation loads per row and the decoded block in registers dominating.

| rows | Q8_0 f32 | Q8_0 int8 | Q5_0 f32 | Q5_0 int8 |
|---|---|---|---|---|
| 1 | 77.3 (1-row kernel) | 80.4 | 75.7 (1-row kernel) | 82.2 |
| 2 | 59.3 | 81.0 | 40.0 | 80.6 |
| 3 | 52.8 | 80.7 | 33.1 | 77.9 |
| 4 | 47.1 | 79.1 | 27.1 | 73.6 |
| 8 | 31.2 | 66.6 | 16.6 | 60.0 |

(vec4 f32 loads and 4 weight rows a workgroup first took 3 rows to 68.5 / 52.2; staging the activations in shared
memory dropped occupancy and fell to 21 / 13.)

**Change:** activations are quantized to int8 blocks (`quantize_q8_1`: d = max |x| / 127, the CPU's Q8_0 rounding,
with an f32 scale and the block's d * sum q), and every matvec packs a weight block's values to int8 once and takes
`dotPacked4x8EXT` against each row's (`VK_KHR_shader_integer_dot_product`, now required; RDNA3's `v_dot4`). Q5_0's
values go in as 0..31, the 16 offset taken off through the sum. The expert matvec does the same, one kernel for decode
and verify. The f32 matvec kernels are gone. `matvecs_round_only_their_activations` holds each output to its blocks'
int8 rounding bound.

**Result (Run 12's prompts):**

| config | code | list | prose | counting | mean |
|---|---|---|---|---|---|
| plain | 25.55 | 25.38 | 25.55 | 25.74 | 25.55 |
| MTP 2 | 33.17 | 33.92 | 28.40 | 38.74 | 33.56 |
| MTP 3 | 35.17 | 31.73 | 26.12 | 43.50 | 34.13 |

MTP's text is byte-identical to plain's. (With int8 dense matvecs but f32 experts, MTP 2 measured 28.74 and two texts
split at near-ties of 0.142 and 0.162 nats.)

### Run 15 - 2026-11-04 ~08:30

**Question:** after Run 14, does MTP pay at long context, and how deep should it draft?

**Depth (Run 12's prompts):** MTP 4 32.30 and MTP 5 31.39 tok/s (accept 2.6-2.9), auto-depth up to 5 31.54: MTP 3
stays best. At `bench --depth 4096` MTP 3 led plain by 26.2 to 23.0, its 4-row verify attention ~4 ms a call.

**Change:** paged decode's chunks are 64 positions (twice the workgroups) and its values are staged a tile at a time
in shared memory with coalesced vec4 loads (the cache's (dimension, position) rows had been read a dimension a
thread, 128 bytes apart); the shared tiles take heads up to 128. GPU time at 4100 positions: 1 query 337 -> 279 us,
4 queries 1120 -> 760 us: still latency-bound (~30 GB/s; each tile waits on a block-table read, then its K/V). An MTP
head reading a whole prompt calls it with a query a prompt row: those run in pieces whose partials stay within 256 MiB
(64-position chunks put a 4096-token prompt's at 4.4 GB, past the 4 GiB binding limit).

**Result:** `bench --depth 4096` MTP 3 26.7 tok/s, plain 23.4; Run 12's prompts plain 25.97, MTP 3 34.41 (text as
plain's from the same build; against Run 14's plain, two texts split at near-ties under the new summation order).

### Run 16 - 2026-11-04 ~22:00

**Question:** prefill: a prompt's matmuls (more than 8 rows) and experts (more than 64 routes) ran the CPU's kernels,
~100 tok/s against llama.cpp's 411 on Vulkan.

**Change:**
- `mul_mm_q8_0/q5_0`: a tiled int8 matmul over `quantize_q8_1`'s blocks (64 weight rows x 64 tokens a workgroup, 4
  blocks a step through shared memory, 4 x 4 outputs a thread, `dotPacked4x8EXT`): 4.4 int8 TOPS from 64 to 512
  tokens.
- Experts: `moe_sort` groups a step's routes by expert into a tile list, and `moe_mm_q5_0` takes it. The tiled
  kernel's weight side tops out near 26 GB/s (load, unpack, shared store, barrier), flat from 24 to 64 tokens, and an
  expert sees ~24 tokens of a 512-token step: 17-20 ms a call, whatever the tile shape (64 x 32, 128 x 32, 8 blocks a
  step, coalesced weight reads, a register prefetch that cost occupancy, wave32: all within 15-23 ms). Removing the
  weight reads took it to 11 ms. So `mat_mul_q_rows.glsl` streams the weights as a matvec does, a thread a weight row
  unpacking each block once into registers, while the step's token blocks (up to 64) sit in shared memory and every
  thread reads them at once; it stops at the tile's real tokens. The isolated benchmark (`expert_matmul_throughput`:
  3072 routes over 128 experts of 1856 x 2688) went 17.1 -> 13.8 ms, 11.4 ms a call in the model. Dense prompt matmuls
  stay tiled (row streaming wins at 24-32 rows, 65 GB/s, and loses at 64 to 3.2 TOPS).
- The type includes split loading a block (`read_raw`) from unpacking it (`unpack_raw`).

**Tests:** `matvecs_round_only_their_activations` takes 70 rows (two token tiles); the expert test a 150-route prompt
(an expert past a tile); `a_long_quantized_prompt_on_vulkan_scores_as_its_decode` (Q8_0 and Q5_0: Vulkan's tiled
prefill against its own decode, 0.0000 apart). Against the CPU an ISQ checkpoint's long prompt is 0.01 apart on average
(int8 activations rounded with an f32 scale here, f16 there), its Mamba state carrying a few positions to 0.37, so
that comparison checks the mean.

**Result:** `bench` TTFT for 512 tokens: 1.69 s (302 tok/s) with the tiled experts, 1.29 s (397 tok/s) streamed.
Prefill kernels per 512 tokens: experts 53 %, dense matmuls 28 %, elementwise 9 %, the scan 6 %. Decode unchanged
(Run 12's prompts: plain 24.7, MTP 3 34.1, with a browser running). A ~30-token chat turn prefills at ~110 tok/s: its
routes touch nearly every expert, so a step reads most of the 20 GB of expert weights.

### Run 17 - 2026-11-03 ~21:00 (desktop: RTX 3090, NVIDIA 615.71, no iGPU)

**Question:** the backend's buffers are host-visible memory, which a discrete GPU reads over PCIe (this 3090 has a
256 MiB BAR). Can a discrete GPU be a target as well, with weights and activations in its own memory?

**Change:** `HostBuffer` became `Buffer`. On a unified device (the iGPU, or a CPU device such as llvmpipe) it stays
mapped host RAM. On a discrete one it is device-local memory, which the host writes and reads through 64 MiB staging
copies recorded on the stream; fills use `cmd_fill_buffer`. The pool keeps the two placements apart. The backend's
uploads, readbacks and zero fills now go through `write` / `read` / `fill` rather than the mapping.

**Build note:** Ubuntu 24.04's `glslc` (shaderc 2023.8) has no `GL_EXT_integer_dot_product`. `GLSLC` in
`~/.cargo/config.toml` points at the LunarG SDK's (1.4.363.1, shaderc 2026.4) instead.

**Tests:** `scripts/local_ci.sh --vulkan` passes on the 3090 (18 tests). `buffers_take_writes_fills_and_reads_wherever_
they_live` covers both placements, past one staging buffer.

**Measured on the 3090:**
- Device-to-device bandwidth: the copy engine 740 GB/s (`copy_bandwidth`), a shader copy 828 GB/s
  (`copy_b32_bandwidth`).
- A fresh allocation costs more than on the iGPU:

| size | device | host |
|---|---|---|
| 4 KiB | 78 us | 57 us |
| 1 MiB | 92 us | 115 us |
| 16 MiB | 277 us | 907 us |
| 128 MiB | 1.5 ms | 15 ms |

A run of unsynchronized ops that cannot reuse pooled buffers (they return to the pool only once their batch's fence
signals) pays these costs; with a synchronize between runs, the pool serves them.

### Run 18 - 2026-11-03 ~21:20

**Question:** the prompt's Mamba scan (`ssm_scan_step` over `seq` steps) is one serial loop a state row. What does a
Lightning layer's scan cost on the 3090?

**Bench:** `prompt_scan_time` (`#[ignore]`): one batch row, 64 heads x 64 x 128 states, 8 groups, synchronized runs.
Serial: 128 tokens 0.297 ms, 512 tokens 1.051 ms, 2048 tokens 4.108 ms (~2 us a token a layer, about 24 ms a 512-token
prompt over 23 layers).

### Run 19 - 2026-11-03 ~21:40

**Change:** chunked SSD for prompts, in three passes over 32-position chunks (`ssd_head.glsl`):
1. `ssd_chunk_state`: each chunk's inclusive dt * a sums, and its own state from zero, in register tiles (an n quad
   by up to 16 p rows a thread).
2. `ssd_state_pass`: a thread per state item carries the state across chunks, eight chunks' loads at a time. It
   leaves in place the state each chunk starts from and advances the pool row.
3. `ssd_chunk_out`: the carried state's output (start-state columns staged 16 at a time), the decayed causal C.B
   times x, and D x, in 4 x 4 tiles.

`ScanStep` takes optional scratch; the backend gives it scratch for 128 tokens or more, and shorter scans step in
order.

**Dead ends:**
- The first version (scalar, two shared loads a multiply-add) took 1.38 ms at 512 tokens, slower than the serial
  kernel.
- Register tiles took that to 1.86 ms. Bisecting the chunk-state pass pinned it: the prefix sums alone 0.045 ms, the
  loads and stores 0.27 ms, the multiply-adds the remaining 0.9 ms. The store loop ran to a runtime row count, which
  indexes the accumulator array dynamically, so the driver kept the array in local memory. Looping to the constant
  bound and breaking fixed it.
- Earlier per-pass timings, from unsynchronized runs and from seds that missed rustfmt's line splits, were
  allocation-bound and misleading.

**Result (synchronized):**

| tokens | serial | chunked | chunk state | state pass | chunk out |
|---|---|---|---|---|---|
| 128 | 0.297 ms | 0.296 ms | 0.158 | 0.079 | 0.117 |
| 512 | 1.051 ms | 0.762 ms | 0.371 | 0.144 | 0.324 |
| 2048 | 4.108 ms | 2.644 ms | 1.178 | 0.430 | 1.089 |

`a_chunked_vulkan_scan_matches_its_steps` checks a 150-token scan (head 80, a partial last chunk, a padded row)
against the same scan in serial pieces, outputs and pool (2e-4). The chunk-state pass is still well off bandwidth
(57 MB in 0.37 ms). Whether it is worth more depends on its share of a real prefill, still to be measured.

### Run 20 - 2026-11-03 ~22:00 (laptop: Radeon 780M)

**Question:** a Vulkan weight was held twice: its blocks in host memory for the CPU's kernels, and a driver-allocated
copy for the GPU's, the copy in a pool size class rounded up to a power of two.

**Change:** a Q8_0 or Q5_0 weight on Vulkan keeps its blocks only in a driver buffer allocated to size and never
pooled (`Buffer::exact`), copied there when the storage is made; its CPU-side `QuantizedType` is `MappedBlocks`,
the same `QuantizedType` methods as a `Vec` of blocks (one macro now writes both) over the mapped pages, so the CPU's
fallback kernels, embedding lookups and quantizing read or write the very memory the GPU reads. Other types keep host
blocks and their lazy GPU copy, now also exact. A device whose buffers are not mapped (a discrete GPU) keeps host
blocks for every type.

**Test:** `a_vulkan_weight_holds_its_blocks_once` (the blocks and the GPU buffer share a pointer; bytes and
dequantization as the CPU's).

**Result (recipe A served, after one request):** system memory in use 47 -> 27 GB, the process's RSS 29 -> 20 GiB
(mostly the shared mapped pages), GTT 21 -> 22 GiB. Prefill 395 tok/s and decode 24.4 tok/s as before.

### Run 21 - 2026-11-04 ~03:30 (desktop: RTX 3090)

**Question:** which GGUF types beyond Q8_0 / Q5_0 can the int8 kernels take without a main per type?

**Change:** a type now unpacks one 32-value sub-block of its stored block (32 or 256 values) to int8 halves (values
0..15 and 16..31) and (s_lo, s_hi, o_lo, o_hi), with w = s q + o over each half. `block_at.glsl` finds a sub-block
inside a superblock for every main (the matvec, the tiled and row-streaming prompt matmuls, the expert matvec).
`quantize_q8_1` writes (d, d * sum_lo, d * sum_hi, 0) for each activation block, so the offsets need no per-type
code. New matvec and prompt-matmul kernels: Q4_0, Q4_1, Q5_1, Q4_K, Q5_K, Q6_K (Q6_K is the one type whose halves
take their own scales).

**Tests:** `vulkan_quantized_matmuls_match_the_dequantized_weight` covers all eight types at 1, 3, 8 and 70 rows
(97 x 2816), against the CPU's dequantized weight. A deliberately broken Q4_K decoder fails it (132.5 vs 1.51).

**Dead ends:**
- The first A/B showed the expert prompt matmul 5.6x slower (11.4 against 2.0 ms). It was the GPU at idle clocks:
  the expert bench is ~20 ms of work, and it ran first. Run warm, a bench's second run is the one to read.
- Warm, the general form still cost the tiled matmul 16 % (26.3 against 31.7 TOPS at 512 tokens), from vec4
  coefficients and scales in its shared tiles where master kept a float and a vec2.

**Fix:** a type declares what it needs: `SPLIT_HALVES` (vec4s), a free offset (vec2s), `OFFSET_RATIO` (Q5_0's -16,
Q4_0's -8: s alone), or `NO_OFFSET` (Q8_0: s, and d alone for the tokens). The dot is one 8-term `dotPacked4x8EXT`
sum, as before.

**Result (`matvec_bandwidth`, `expert_matmul_throughput`, warm; master 6460fe532 -> branch):**

| kernel | master | branch |
|---|---|---|
| Q8_0 x 1 / 3 / 4 / 8 rows | 876 / 723 / 584 / 416 GB/s | 874 / 651 / 573 / 412 GB/s |
| Q5_0 x 1 / 3 / 4 / 8 rows | 860 / 693 / 625 / 402 GB/s | 861 / 697 / 613 / 397 GB/s |
| Q8_0 / Q5_0 x 512 rows | 31.7 / 34.4 TOPS | 31.6 / 33.8 TOPS |
| experts, 512 tokens x 6 of 128 | 1.90 ms | 1.84 ms |

Q8_0 at 3 rows stays 10 % behind, with the same unpack and dot: left for the 780M A/B to judge.

**Model (Nemotron Nano 9B v2 Q4_K_M, `bench --vulkan`, 512-token prompt, 64 decoded):** prefill 26.8 -> 1275 tok/s,
decode 20.7 -> 59.8 tok/s. Its Q4_K and Q6_K weights had run through the CPU fallback before.

### Run 22 - 2026-11-04 ~04:30

**Question:** the 780M A/B of Run 21 (laptop): KLD 0.00891 against master's 0.00897, but 512-token prefill 388 -> 366
tok/s (-5.7 %), `mul_mm` at 512 rows -3.7 %, the 8-row Q5_0 matvec -7 %. Greedy text also moved at near-ties: the
offset as d * sum_lo + d * sum_hi rounds differently from master's d * sum q.

**Change:** the activation scales are master's (d, d * sum q) again, 8 bytes a block. Only Q6_K needs the half-sums,
and it takes them from the activation's int8 words (a packed dot with 0x01010101). Q8_0 and Q5_0 now compute exactly
master's expressions.

**Result (3090, warm; master -> this):** Q8_0 x 3 rows 723 -> 725 GB/s, x 8 rows 416 -> 415; Q5_0 x 3 rows 693 -> 696,
x 8 rows 402 -> 399; prompt matmuls at 512 rows 31.7 / 34.4 -> 31.9 / 34.3 TOPS; experts 1.90 -> 1.85 ms.

### Run 23 - 2026-11-04 ~04:30 (desktop: RTX 3090)

**Question:** Lightning recipe A (21.7 GiB) on a 24 GiB card that also drives the display. What runs, and how fast?

**First finding:** the prompt step failed with `ERROR_OUT_OF_DEVICE_MEMORY` on a 64 MiB buffer while the pool held
723 MB idle. The weight copies (made on first use) had filled the card.

**Changes, in order:**
1. A device allocation that fails frees the pool's idle device buffers and retries, then falls back to host memory.
   Result: it ran, 512-token prefill 1882 tok/s and decode 106 +- 18 tok/s; the noise was hot activations landing in
   host memory.
2. Exact (weight) buffers stay in device memory while they leave `EXACT_RESERVE_BYTES` (2 GiB) of the device's free
   memory at startup (`VK_EXT_memory_budget`: 23218 MiB here), then go to host memory. Result: 2070 tok/s, decode
   83.9 +- 0.2.
3. Pool classes past 1 MiB are eighths of a power of two, and buffers up to 1 GiB are pooled. A 2048-token prompt
   had made 190 fresh 256 MiB allocations, since a 132 MB activation took a 256 MiB class. Result: 512 tokens 2280,
   2048 tokens 1477 tok/s, still spilling.
4. Logging the live buffers at 512 tokens showed nothing large, only about 1.5 GB of 32-64 MiB temporaries. The CPU
   records a whole forward ahead of the GPU, and a dropped temporary returns to the pool only once its batch's fence
   signals.
   - Synchronizing on out-of-memory, before draining the pool, ended the spill, but stalled the overlap: 512 tokens
     1676 tok/s.
   - Instead, a pool miss on a discrete GPU now waits for the oldest submitted batch and tries the pool again before
     allocating. That gives 512 tokens 2628 tok/s and decode 108 tok/s, with nothing spilled.

**Dead ends:**
- Paged attention with 512-token prompt chunks did not help long prompts: 2048 tokens 1489 +- 540, 4096 tokens
  934 tok/s.
- A tiled-main expert kernel for discrete GPUs: 2.56 ms against the row-streaming 1.85 ms at 512 tokens, and
  5.31 against 5.46 ms at 2048. Not kept.

**Profile (2048-token prefill, a steady 5 s window):**

| kernel | dispatches | GPU time | each |
|---|---|---|---|
| `moe_mm_q5_0` | 155 | 1529 ms | 9.9 ms |
| `mul_mm_q8_0` | 234 | 822 ms | 3.5 ms |
| `ssd_chunk_state` | 77 | 348 ms | 4.5 ms |
| `matmul_f32_tiled` | 158 | 193 ms | 1.2 ms |
| `mul_mm_q5_0` | 154 | 171 ms | 1.1 ms |

The int8 dp4a kernels run at about 15-33 TOPS on the 3090, a fraction of its int8 tensor cores.
`VK_KHR_cooperative_matrix` and `VK_NV_cooperative_matrix2` are both offered: the next lever for prompts on this
card.

### Run 24 - 2026-11-04 ~05:30 (desktop: RTX 3090)

**Question:** after Run 23, a 2048-token prompt on recipe A swung from about 1 s to 19 s an iteration. What makes long
prompts erratic, and how close is llama.cpp?

**References (llama.cpp 970b51ce7 on recipe A, this 3090):**

| backend | pp512 | pp2048 | tg64 |
|---|---|---|---|
| CUDA | 4157 | 4278 | 200 |
| Vulkan, NV coopmat2 | 3845 | 3856 | 161 |
| Vulkan, KHR coopmat | 2840 | 2826 | |
| Vulkan, no matrix cores | 1506 | 1490 | |

**Findings:**
- Master runs Nemotron Nano 9B v2 Q4_K_M (6.5 GB) out of device memory at 2048 tokens. The CPU records a whole
  forward ahead of the GPU, and the batches' temporaries take more than 17 GB.
- On Run 23's branch the 9B took about 28 GB of fresh device allocations per 2048-token prompt. The idle pool's
  2 GiB cap evicted buffers of 40, 128 and 320 MiB that the next layer wanted again, and each fresh allocation is
  zeroed by the driver (system time 1.35 s at 512 tokens, 6.7 s at 2048).
- With the cap lifted, recipe A hit out-of-memory 14 times an iteration. Each one synchronized and drained the whole
  pool, and there were about 425 oldest-batch waits too. No buffer spilled, yet iterations still took 6.5, 12.5 and
  19 s at times: allocating up to the edge of the card's memory stalls the driver.
- A large CPU fallback was ruled out: the only one at 1 MiB or more was a 10 MiB `where_cond`, four times.

**Changes:**
- A discrete GPU's stream lets at most 3 submitted batches run unfinished. A submit past that waits for the oldest,
  so the CPU no longer records a whole forward ahead. The pool-miss wait of Run 23 is gone.
- The context counts every device-local byte, live or pooled. Before a fresh device allocation, idle device buffers
  are freed, largest first, until the total leaves `ROOM_MARGIN_BYTES` (512 MiB) of the startup budget, with one
  synchronize when the pool runs dry. Only then come the out-of-memory retry and the host spill.
- Idle device memory is not capped (a 4 GiB cap measured worse: recipe A median 1.26 against 1.02 s an
  iteration). Idle host memory keeps its 2 GiB cap, which is all an iGPU uses.

**Result (median seconds an iteration of a 2048-token prompt plus 4 decoded, 6 after warmup):**

| model | Run 23 | now |
|---|---|---|
| recipe A | 1.05 typical, 6.5 / 12.5 / 19.3 outliers | 1.02 (1.01-1.71) |
| Nano 9B Q4_K_M | 1.45 typical, 4.2 outlier | 1.50 (1.45-4.19, the first measured run) |

`bench`, recipe A: 512 tokens 2554 tok/s with decode 125 tok/s (Run 23: 2628 / 108). At 4096 tokens it still
spills (737 tok/s): a single 4096-token pass's working set passes the 2 GiB the weights leave. The 9B decodes at
88 tok/s after a 512-token prompt. The next gap to llama.cpp is the matrix cores (coopmat2 3845 against our 2554 at
512 tokens).

### Run 25 - 2026-11-04 ~08:00 (desktop: RTX 3090)

**Question:** do the 3090's matrix cores through portable `VK_KHR_cooperative_matrix` beat the int8 dp4a prompt
matmuls, and what do they do to accuracy? (llama.cpp on recipe A, Run 24: KHR coopmat 2840 against no matrix cores
1506 tok/s at 512 tokens.)

**Driver's shapes (`get_physical_device_cooperative_matrix_properties`):** 16 x 16 x 16 and 16 x 8 x 16 f16 (f16
or f32 accumulate), bf16 16 x 16 x 16 into f32, int8 / uint8 16 x 16 x 32 and 16 x 8 x 32 into int32, all
subgroup scope.
- Int8 at K = 32 fits a GGUF block, but each block's int32 product needs its own row-by-column rescale. KHR exposes
  no element's row or column, so that rescale goes through shared memory.
- So the kernels take f16 instead: weights dequantized through the type's `unpack_sub` into shared memory, f16
  activations, f32 accumulators across all of K. That is llama.cpp's KHR path.

**Change:**
- `mul_mmc_*`: a 64 x 64 tile, 4 subgroups each 32 x 32 (2 x 2 accumulators), 4 blocks a step.
- `convert_f16` puts the tokens into the f16 scratch, padded to whole tiles with zeros: a tile's last matrices read
  past its tokens and past a row's end, against zero weights, and an Inf there would make NaN.
- `moe_mmc_q5_0` with `moe_gather_f16` does the experts on the same main through tile hooks (`begin_tile`,
  `y_row`). The routed activations are gathered as f16 in `moe_sort`'s order.
- The pipelines are built only where the device has the shape. They are picked only off unified devices, from 9
  rows for the dense matmuls and from 48 routes an expert for the experts. `INFERENCE_VULKAN_NO_COOPMAT` (the
  tensor crate's `NO_MATRIX_CORES_ENV`) turns them off.
- The expert scratch grows for the gathered rows only where coopmat may run.

**Dead end:** the first version staged both operands in shared memory a 16-bit scalar at a time, two blocks a step:
13 TFLOPS against dp4a's 32-34 TOPS. Loading the f16 activations straight from memory and stepping four blocks gave
36-40 TFLOPS.

**Result (warm):**

| case | dp4a | KHR coopmat |
|---|---|---|
| Q8_0 / Q5_0 dense, 512 rows | 31.8 / 34.4 TOPS | 36.0 / 39.8 TFLOPS |
| experts, 512 tokens x 6 of 128 (24 routes an expert) | 1.97 ms | 2.37 ms |
| experts, 2048 tokens (96 routes an expert) | 5.55 ms | 5.16 ms |
| Lightning recipe A, 512-token prompt (median iteration) | 0.24 s | 0.23 s |
| Lightning recipe A, 2048-token prompt (median iteration) | 1.03 s | 1.00 s |
| Nano 9B Q4_K_M, 512 tokens (`bench`) | 1525 tok/s | 1538 tok/s |

The coopmat expert kernel loses where its 64-token tiles are mostly empty, hence the 48-routes threshold.

**KLD (recipe A against the BF16 base, 40 chunks of 512; the base made here with llama-perplexity, PPL 6.5503):**

| path | KLD mean | median | p99 | same top-1 | PPL |
|---|---|---|---|---|---|
| KHR coopmat | 0.00846 | 0.00325 | 0.0811 | 96.26 % | 6.5454 |
| dp4a | 0.00924 | 0.00363 | 0.0846 | 96.03 % | 6.5402 |

**Tests:**
- The tiny Nemotron-H's int8 parity tests (Vulkan against the CPU, Vulkan's prefill against its decode) now set
  `NO_MATRIX_CORES_ENV`, so their int8 tolerances stay as tight as before.
- `a_long_quantized_prompt_on_vulkan_matrix_cores_scores_near_its_decode` covers the f16 prompt path at 0.2 a
  step. It measured 0.113 at one Q5_0 step.

**Next:** NV coopmat2 (`VK_NV_cooperative_matrix2`), where llama.cpp reaches 3845 tok/s.

### Run 26 - 2026-11-04 ~09:00 (laptop: Radeon 780M)

**Question:** where recipe A's time goes on the 780M at master 5fda98d97 (`INFERENCE_VULKAN_PROFILE`).

**Decode (24.3 tok/s, the GPU busy 93 %):** 38 ms of GPU time a token. Q8_0 matvecs read ~1.49 GB a token (`ssm_in`
677 MB, `output` 374 MB, `ssm_out` 269 MB, attention 174 MB) in 18 ms, and the Q5_0 experts and shared expert ~1.32 GB
in 15.7 ms: both ~83 GB/s, the bandwidth ceiling. The rest is the scan 1.3 ms, ~350 elementwise dispatches 0.9 ms and
small kernels; ~3 ms a token the GPU waits.

**Prefill (512 tokens, 367 tok/s):** experts 41 %, dense matmuls 26 %, chunked SSD 12 % (182 ms), elementwise 8 %.
The serial scan was 6 % in Run 16, and prefill had slipped from 397 to ~367 tok/s since chunked SSD (Run 19).

**Finding (`prompt_scan_time`, a Lightning layer, now timing both paths):**

| tokens | serial | chunked |
|---|---|---|
| 512 | 4.4 ms | 7.3 ms |
| 1024 | 7.1 ms | 13.6 ms |
| 2048 | 19.2 ms | 28.7 ms |
| 3072 | 38.1 ms | 43.3 ms |
| 4096 | 60.9 ms | 57.4 ms |

On the iGPU chunked SSD grows linearly at ~14 ms a 1k tokens, while the serial scan grows faster than that and
crosses it near 3.5k tokens.

**Change:** a unified device scans serially below 3584 tokens (`UNIFIED_CHUNKED_SCAN_MIN_SEQ`); a discrete one
keeps chunked SSD from 128. `a_chunked_vulkan_scan_matches_its_steps` forces the chunked path, so it still runs here.

**Result (`bench`, recipe A):** 512 tokens 366.6 -> 403.6 tok/s (417 in one run), 2048 tokens 345.3 -> 380.3,
4096 tokens 311.6 -> 307.7 (chunked both, within noise). Decode unchanged.

**Next:** at 4096 tokens prompt attention's unfused scores (`matmul_f32_tiled`, `map_f32`, `rows_f32` over seq x seq)
take ~4 s of a 13.3 s prompt; a fused attention kernel is the long-prompt lever.

### Run 27 - 2026-11-04 ~10:30 (laptop: Radeon 780M)

**Question:** Run 26's long-prompt lever: prompt attention ran unfused (`run_attention_noflash`: the q k^T matmul,
scale and mask maps, softmax rows, the v matmul), its (positions x keys) scores written and read a pass each, ~4 s of
a 4096-token prompt.

**Change:** `flash_attn.comp`, prompt attention fused with an online softmax over 32-key tiles staged in shared
memory. A workgroup's 128 rows are every query head of a kv head's group times a few positions (Lightning: 16 heads x
8 positions), so a tile serves the whole group. A row is 4 threads, each holding a quarter of the head in registers
and summing its scores with a clustered subgroup add. It applies the caller's additive (positions, keys) mask as it
is, and, when the caller says the mask is causal, skips the tiles past each position's diagonal. Calls run in pieces
of positions within one submit's work. `run_attention_noflash` takes it on Vulkan for f32 heads up to 128 whose mask is
shared by every batch and head, and falls back to the unfused path otherwise.

**Tests:** `fused_vulkan_attention_matches_its_definition` (GQA 16, a cached prefix, partial tiles, head sizes 64, 80
and 128, masked and not; 1e-4 against the CPU's definition).

**Result (`bench`, recipe A, against Run 26):** 512 tokens 403.6 -> 421.8 tok/s, 2048 tokens 380.3 -> 410.8, 4096
tokens 307.7 -> 369.6. At 4096 tokens the attention costs ~1.1 s a prompt, where the unfused path cost ~4 s; it runs
at ~0.85 TFLOPS (64-row workgroups 361.5 tok/s, 128 rows 369.6). KLD 0.00898 (Run 26: 0.00897), top-1 96.41 %. MTP 3
text matches plain's on all four prompts. Against master's, two split at near-ties.

### Run 28 - 2026-11-04 ~08:30 (desktop: RTX 3090)

**Question:** NVIDIA's `VK_NV_cooperative_matrix2` (llama.cpp's fastest path here: 3845 tok/s at 512 tokens against
2840 for KHR). Does it take the prompt matmuls past the KHR kernels?

**Setup:**
- ash 0.38 (Vulkan 1.3.281) predates the extension, so its name and features struct are declared from the registry
  (structure type 1000593000, extension 594).
- The instance asks for Vulkan 1.3. The `*_cm2` shaders build for SPIR-V 1.6. The device enables workgroup scope,
  flexible dimensions, per-element operations, tensor addressing, block loads and buffer device addresses, which
  the decode functions' buffer references need.

**Kernel (`mul_mm_cm2_main.glsl`, Q8_0 and Q5_0):**
- A 128 x 128 workgroup-scope tile (weight rows x tokens), 32 values a step.
- W loads through a per-element decode on its block structs; the f16 tokens load transposed.
- Clamped tensor layouts give zeros and drop writes past every edge, so it needs no padding.

**Result (512 rows, warm):**

| kernel | Q8_0 | Q5_0 |
|---|---|---|
| KHR coopmat, f32 accumulation (Run 25) | 36.0 | 39.8 |
| cm2, f32 accumulation | 20.5 | 31.4 |
| cm2, BK 64 | 26.3 | 18.3 |
| cm2, f16 accumulation over all of K | ~48 | ~42 |
| cm2, f16 over 256-value spans folded into f32 | 40.3 | 31.0 |

(TFLOPS. At 64 rows the cm2 kernels were 10-20, half of a 128-token tile empty.)

**Finding:**
- Recipe A end to end is unchanged by cm2: 0.23 s an iteration at 512 tokens and about 1.0 s at 2048, as with KHR
  coopmat and nearly as with dp4a (0.24 / 1.03 s).
- llama.cpp's 3845 tok/s is about 0.13 s a 512-token prompt; our prefill is about 0.20 s of the 0.23. The dense
  matmuls are not what holds the 3090 back.
- f16 accumulation over the whole K would need a KLD check before use.

**Next:** a GPU breakdown of a whole 512-token prompt that adds up to its wall time. The per-dispatch profiler has
over-reported on NVIDIA, so the experts, the Mamba conv and scan, the f32 attention matmuls, the elementwise ops and
CPU-side gaps have to be measured before more kernel work.

### Run 29 - 2026-11-04 ~09:00 (desktop: RTX 3090)

**Question:** Run 28's next step. Where does a 512-token prompt's GPU time go on recipe A?

**Profile (`INFERENCE_VULKAN_PROFILE`, 512 tokens; a window's GPU time agrees with wall time here):**
- `moe_mm_q5_0` took 59 % of the GPU time, at 6.4 ms a call against 1.7 ms in Run 23.
- `mat_vecs_q8_0` at the last token took 44 ms a call.
- Everything else was small: `moe_sort` 2.3 %, the Mamba conv and scan about 7 %, the f32 attention matmuls about
  3 %, elementwise ops about 2 %.

**Finding:** some weights live in host memory.
- Logging the exact buffers that miss the budget: the startup budget was 21396 MiB (other processes held about
  1.8 GiB more than in Runs 23-24), the weights held 19.7 GB, and five 418 MiB expert stacks went to host memory.
- A prompt reads every expert stack, so about 1.6 GB of it crosses PCIe on each prompt.
- Weight copies are placed in first-use order, so whatever comes last (the last layers' experts, `lm_head`) is
  what misses.
- On this card the prompt's main cost is VRAM, not a kernel: llama.cpp keeps all 21.7 GiB on it.

**Dead end:** `EXACT_RESERVE_BYTES` at 1 GiB, with 2.7 GiB held by other processes: 512 tokens 1.39 s, 2048 tokens
8.1 s, 4096 tokens 48.8 s an iteration (median). The activations spilled instead. Kept at 2 GiB.

**Environment:** another process (1.7 GB of VRAM) then started on the GPU. With it, 2 GiB gives 0.78 s at 512 tokens
and 8-23 s at 2048. Measurements here need the card to themselves.

**Next:**
- Place weights by how often they are read, so that host memory gets only rarely read experts, never `lm_head` or
  the dense layers.
- When VRAM is short, take the routed experts' host share through a streaming path (as the CUDA offload does)
  rather than reading host memory in the matmul.

### Run 30 - 2026-11-04 ~10:00 (desktop: RTX 3090)

**Question:** recipe A (21.7 GiB) cannot fit the 3090 beside the desktop and a long context. Which recipe does, at
what KLD? (The Qwen recipes for this card keep 14-18 GiB of weights at a KLD of 0.017-0.022.)

**Candidates (routed and shared experts changed, the rest Q8_0 as recipe A; bartowski's imatrix; KLD against BF16,
40 chunks of 512, llama.cpp CUDA):**

| file | size | KLD mean | median | p99 | PPL vs BF16 |
|---|---|---|---|---|---|
| recipe A (experts Q5_0) | 21.7 GiB | 0.0093 | 0.0036 | 0.088 | -0.06 % |
| experts IQ4_NL | 18.2 GiB | 0.0172 | 0.0067 | 0.158 | +0.92 % |
| experts Q4_0 | 18.2 GiB | 0.0192 | 0.0073 | 0.180 | +0.91 % |

The k-quants do not apply: the experts' rows are 2688 and 1856 wide, neither a multiple of 256. IQ4_NL has no Vulkan
kernel yet, so Q4_0.

**Finding:** the Q4_0 file first ran 3 s a 512-token prompt and decoded at 21 tok/s. The expert kernels were Q5_0
only, so Q4_0 experts ran on the CPU.

**Change:** the expert kernels (`moe_mat_vecs_*`, `moe_mm_*`, `moe_mmc_*`) take all eight block types over the
shared type interface, and `MoeMatVec` carries its `BlockType`.

**Result (Q4_0 experts, no paged cache, median iteration):** 512 tokens 0.23 s, 2048 tokens 0.70 s (recipe A: 0.24 /
1.57 s, spilling), decode 111 tok/s (recipe A 24.7).

### Run 31 - 2026-11-04 ~11:00 (desktop: RTX 3090)

**Question:** a context of 256K tokens resident on the 3090 with the Q4_0 recipe, nothing spilled.

**Findings, in order:**
- A paged prompt chunk after the first gathered the whole K/V cache to the host every chunk and layer, about 3.7 GB
  over PCIe a 512-token chunk at a 131K cache, then scored the chunk against the full context. A 16K-token prompt
  stalled for 15+ minutes.
- `paged_prefill` (new) reads the paged cache in place:
  - A workgroup takes (context split, kv head, 8 rows) of one sequence, each (row, query head) in a pair of threads.
    32-position key and value tiles are staged in shared memory for every row.
  - Flash-style running sums over the split; each row is causal over its own length; `paged_decode_reduce` combines
    the splits.
  - Two bugs on the way. Writing single components of shared vec4s raced, so the value tile is floats now. And -inf
    masked scores leaked weight through exp on NVIDIA (all-ones values came out 0.72), so masked scores are a finite
    -1e30. The same bug makes master's `flash_attn.comp` score 0.023 off the CPU on this card; the laptop is landing
    its fix separately.
- Vulkan prompts were never chunked: the pipeline step chunked on CUDA only. A 49K-token prompt asked for a 9.8 GB
  mask. Vulkan now chunks as CUDA does.
- Weights were still being placed against a free-memory figure read once at startup:
  - The figure missed the paged cache allocated before the weights, so activations spilled at 15K tokens.
  - A server started while another was releasing its VRAM saw 1147 MiB free and placed almost everything in host
    memory.
  - Placement and room-making now ask the driver for free memory at each decision (`VK_EXT_memory_budget`: other
    processes and our own allocations both counted).
- An unquantized paged cache on Vulkan is now f16, half f32's memory. Its key rows hold 8 dimensions a position
  (16 bytes, as vLLM's layout has it), which the decode and prefill loaders map.

**Result (Q4_0 experts, `serve --paged-attn on`, completions over wiki text):**

| setup | 3.5K tokens | 15K | 50K | 112K |
|---|---|---|---|---|
| 131K f32 cache, before | 1.2 s | 49 s | 9.8 GB request, failed | |
| 131K f32 cache, chunked and in place | 1.2 s | 7.7 s | 39.5 s | |
| 262K f16 cache | 2.1 s | | 48.2 s | 146 s |

At 262K the server loads at 21.5 GB and peaks at 23.5 GB; one buffer spilled during the 112K prompt. A quantized
cache (the engine's q8/q4 format) would free 0.9-1.3 GB more: next.

### Run 32 - 2026-11-04 ~12:30 (laptop: Radeon 780M)

**Question:** with the model's default sampling (temperature 1.0, top_p 0.95, what the web UI sends), MTP 3 decoded
at ~12.6 tok/s against ~27 greedy. Where does a speculative step go?

**Finding:** the GPU sat idle ~95 ms of a step. Each step drains the GPU ~14 times, and ~10 of those read a full
131072-token logits row and run the CPU filter, whose top-p with no top-k sorts the whole vocabulary. Those rows are
the verify rows, the draft candidate rows in the verifier, and the draft samples. The other drains are the draft
embedding's ids and the causal mask's `where_cond`, which round-trips through the host.

**Change:** `ranked_topk.comp`, a workgroup a row, takes each row's 128 largest logits by radix select on
order-preserving keys (ties to the lower index), sorts them, and sums the softmax normalizer. It writes CUDA's packed
top-k layout. The sampler reads that back (1 KB a row, not 512 KB) and applies the CPU's top-k, top-p and min-p
rules over the 128, in `sample` (decode and drafts) and `speculative_probs` (the verifier's target and candidate
rows). Where a nucleus or min-p cut would keep a token past the 128, it takes the full CPU path. Penalties, bias,
processors, DRY and logprob requests keep the CPU path too.

**Tests:** `ranked_top_k_matches_a_sort` (131072 and 1000 tokens with ties and masked tokens: the same values and
indices as a sort, the normalizer within 1e-4); `a_ranked_row_filters_as_the_cpu_does` (top-k, top-p, min-p and
mixes give the CPU's filtered, normalized distribution within 1e-5; a nucleus wider than 128 is refused).

**Result (a served MTP 3 chat turn, 256 tokens, three seeds):**

| sampling | before | after |
|---|---|---|
| temperature 1.0, top_p 0.95 | 12.2 / 12.9 / 12.9 tok/s | 25.9 / 23.7 / 23.8 |
| greedy | 27.4 / 27.2 / 27.2 | 27.9 / 27.9 / 27.9 |
| top_k 1 | 24.6 / 23.8 / 23.8 | 24.8 / 24.7 / 24.7 |

**Next:** a step still drains the GPU at each draft (its token, then its embedding's ids) and at the causal mask.

### Run 33 - 2026-11-04 ~14:30 (laptop: Radeon 780M)

**Question:** after Run 32, a chat-sampled MTP 3 step still drained the GPU ~17 times. What can go?

**Changes:**
- The quantized embedding gathers its rows on the device (`embed_<type>.comp`, a thread a 32-value block through
  each type's `unpack`). It used to read the ids back and gather on the CPU. That was 4 drains a step (3 drafts and
  the verify forward).
- A Vulkan causal mask is built as the additive f32 matrix on the host and uploaded. `masked_fill`'s `where_cond` has
  no Vulkan kernel, so it round-tripped through the host: 3 a step.
- The stochastic verifier ranks every verify row in one dispatch and one readback
  (`Sampler::ranked_speculative_rows`). A Vulkan draft's logits become the verifier's sparse proposal rows the same
  way, so `probability_row` no longer touches the device. That took ~5.5 drains a step to 2.

**Tests:** `a_vulkan_embedding_gathers_as_the_cpu_does` (all eight kernel types against the CPU's gather) and
`ranked_speculative_rows_match_the_cpu`. Greedy text is identical to master's on Run 12's prompts, and MTP 3's
matches plain's.

**Result (a served MTP 3 chat turn at temperature 1.0, top_p 0.95, three seeds):** 25.0 / 22.9 / 22.9 ->
27.3 / 24.7 / 25.1 tok/s. The GPU is 89 % busy (Run 32: ~82 %).

**Left:** each draft's sample is read back (3 a step). Chaining drafts on the device needs the pick there, with its
uniform from the host (as CUDA's draft sampler does). The Mamba state copies take ~420 small dispatches, ~7 ms a
step. `ranked_topk` runs a workgroup a row, ~0.4 ms each.

### Run 34 - 2026-11-04 ~11:30 (desktop: RTX 3090)

**Question:** does the engine's quantized KV cache, ported to Vulkan, let Lightning (Q4_0 experts) hold 256K of
context on the 3090 without spilling?

**Port:**
- The row format is CUDA's (`kv_quant`): HND rows of bytes. Each 32-value group is rotated by a 32-wide Hadamard,
  quantized on a midpoint grid against its absmax, and given an f16 scale.
- `paged_cache_write_quant` uses one thread per (token, kv head, K or V) row.
- `paged_decode` and `paged_prefill` get `CACHE_QUANT` builds whose tile loaders dequantize into the same shared
  tiles the float builds fill.
- `hadamard_32` rotates the query into the cache's space and the output back out. The backend wrappers do both, so
  callers pass U8 caches as they are.
- The cache engine allocates HND quant rows on Vulkan and `validate_quant` admits Vulkan layers.
- Test `vulkan_quantized_cache_scores_as_its_dequantized_rows` checks q8/q8, q4/q4 and q3/q5 against a host
  fake-quantizer through CPU attention: max diff within 1e-3, prefill and decode. Giving the reference one more K bit
  fails it (0.0019).

**Run:**
```
srv.sh start --vulkan --paged-attn on --pa-context-len 262144 --pa-cache-type q8 --format gguf \
  -m /mnt/data/models/nemotron-lightning-gguf -f Lightning-exps-q4_0.gguf
longprompt.py 18765 <words>   # wiki text completions, nvidia-smi sampled each second
```

| prompt | time | peak VRAM |
|---|---|---|
| 3.0K tokens | 2.2 s | 23.3 GB |
| 45.9K | 45.7 s | 23.6 GB |
| 104.7K | 134.6 s | 24.1 GB |
| 244.5K | 669.6 s | 24.1 GB |

- The cache is 816 MB at q8, against about 1.6 GB at f16, and the server loads at 20.8 GB (f16: 21.5 GB).
- Speed matches f16 (50K: 48.2 s before) and 244K tokens completes.
- It still spilled: "device memory is full" printed during a prompt of 112K tokens or less. That message prints only
  after the idle pool is drained and an allocation still fails, so live buffers, not pooled ones, filled the card.
  The saved cache memory went to whatever grows with the context.

**Next:** find what live memory grows with context. The first suspect is `paged_prefill`'s partials: up to 256 MiB a
call, retained per layer across up to 3 batches in flight.

### Run 35 - 2026-11-04 ~12:38 (desktop: RTX 3090)

**Question:** what filled the card in Run 34, given that the idle pool was already drained?

**Finding:**
- The spill message now reports what was asked, held and free: `1600 MiB asked, 20949 MiB held, 1472 MiB free`, at
  a 105K-token prompt.
- A backtrace at the spill (a temporary env hook, since removed) pointed at `CausalMasker::make_causal_mask`, called
  from Granite's `forward_embeds`. The mask covered chunk rows x the whole context, rebuilt for every chunk.
- Granite then discarded it for every chunk but the first, since later chunks attend through the paged cache.
  Qwen3-Next, Qwen3.5 text, Voxtral and Hunyuan MoE did the same; Qwen3.5's multimodal entry already skipped it.
- All five now build the mask for the first chunk only.
- `paged_prefill`'s partials budget is now its own 32 MiB, down from the shared 256 MiB. A prompt chunk's rows
  already fill the GPU, and each layer's partials stay live until its batch completes.

**Run** (same server as Run 34, q8 cache at 262K):

| prompt | time | peak VRAM | spilled |
|---|---|---|---|
| 46K, after a 3K prompt | 36.7 s (Run 34: 45.7) | 23.6 GB | no |
| 105K, after the 46K one | 112.5 s (Run 34: 134.6) | 23.6 GB | no |
| 244K, fresh server | 715.3 s | 23.6 GB | no |
| 105K, fresh server, 32 MiB partials | 149.6 s | 23.6 GB | no |
| 105K, fresh server, 256 MiB partials | 151.1 s | 23.6 GB | no |

- Each longer prompt starts with the shorter one's text, so a run after a shorter prompt reuses its cached prefix.
  The ladder rows compare against Run 34's ladder; fresh-server rows compare only with each other.
- Run 34's 244K-token figure (669.6 s) came after its 105K prompt, so it isn't comparable with 715.3 s either.
- An exact repeat took 0.4 s.
- The partials cap is speed-neutral (149.6 against 151.1 s), so it stays at 32 MiB.

**Result:** Lightning Q4_0 with a 262K q8 cache holds 244K tokens of context on the 3090 without spilling, peaking at
23.6 GB.

### Run 36 - 2026-11-04 ~16:00 (laptop: Radeon 780M)

**Question:** the web UI's chats decoded slower than the benches, the GPU ~80 % busy. The UI's sampling defaults are
temperature 0.7, top_p 0.9, top_k 40 and a repetition penalty of 1.1. Any penalty or logit bias kept Run 32's device
top-K off, so each row went back to the full-vocabulary readback and CPU filter.

**Change:** `penalize.comp` applies the CPU sampler's frequency, presence and repetition penalties and logit bias to
a copy of the logits on the device, through a sparse list of (row, token, generated count, bias) entries, one a
distinct context or biased token of a row. Frequency and presence count generated tokens, repetition every context
token, then the bias, as `apply_freq_pres_rep_penalty` and `apply_logits_bias` do. The ranked top-K then reads the
penalized rows. A verify step's row `i` is penalized over the context plus the drafts before it, as the CPU's
verifier sees it once those are accepted, and a draft row the same way.

**Test:** `device_penalties_rank_as_the_cpu_does` (repetition, frequency and presence penalties and a bias, over a
context and drafts: each row's filtered distribution as the CPU's within 1e-5).

**Result (a served MTP 3 chat turn, 256 tokens, three seeds):** the UI's defaults went 22.8 / 20.3 / 22.5 ->
27.1 / 26.7 / 26.7 tok/s. Temperature 1.0 with top_p 0.95 is unchanged: 28.5 / 26.2 / 27.4 -> 28.6 / 26.3 / 27.2.

### Run 37 - 2026-11-04 ~17:45 (desktop: RTX 3090)

**Question:** Lightning on CUDA (Nemotron-H CUDA Runs 18-19) puts a 245K-token prompt at 116 s (bf16 cache) to 141 s
(q8), where Vulkan's took 715 s, almost all of it prompt attention over the paged cache at ~4.7 TFLOPS. Can the
3090's matrix cores take it?

**Change:** `paged_prefill_cm_main.glsl`, prompt attention on `VK_KHR_cooperative_matrix` (f16 16 x 16 x 16 into f32)
with `paged_prefill`'s bindings, push constants and partials, so `paged_decode_reduce` and the three cache types
(f32, f16, quantized) are unchanged around it:
- A workgroup (4 subgroups of 32) takes 64 query rows (positions x the kv head's query heads), Q in f16 A matrices.
- It stages 32 positions of K and V as f16, through the scalar kernel's index math (f32 and f16 caches). A quantized
  tile goes a thread a 32-value group: the row, its scale and its words read once.
- Each subgroup's 16 x 32 scores go through shared memory, a pair of lanes a row for the softmax. P V adds into
  accumulators that stay in matrix registers; a row's reference max moves only when a tile passes it by 8 nats (P
  stays below e^8 in f16), the one time its accumulators round-trip shared memory to be rescaled.
- ~32 KB of shared memory. Built only for 32-lane subgroups (`CoopKernels::paged_prefill`); heads a multiple of 16
  up to 128, groups up to 64.

**Tests:** `vulkan_paged_prefill_matches_each_row_scored_alone` now pins the f32 kernel (`NO_MATRIX_CORES_ENV`) at
1e-4; `vulkan_matrix_core_paged_prefill_matches_each_row_scored_alone` runs the matrix cores at 1e-3 relative
(1.0e-4 seen: f16 Q, K, V and P). `vulkan_quantized_cache_scores_as_its_dequantized_rows` passes at its 1e-3.

**Result (`inference bench --vulkan`, Q4_0 experts, one fresh prompt each):**

| prompt | cache | scalar | matrix cores, per-value quant loads | matrix cores |
|---|---|---|---|---|
| 32768 | q8 | 24.3 s | 18.0 s | 12.5 s |
| 32768 | f16 | 20.7 s | | 13.1 s |
| 131072 | q8 | | 154.0 s | 77.4 s |
| 245760 | q8 | 715.3 s (Run 35, 244K) | | 240.8 s |

(The 32K scalar rows ran with `INFERENCE_VULKAN_NO_COOPMAT`, which also takes the matmuls off the matrix cores; Run
25 measured those at 0.23 against 0.24 s a 512-token prompt.) Decode after the prompt 127-132 tok/s.

**Finding:** at 32K the f16 cache's attention is down to ~2 s of 13 (~29 TFLOPS); the per-value quantized loads had
cost the q8 cache ~5.5 s more, now gone (q8 reads half f16's bytes and is the faster cache). At 245K, against ~85 s
of per-token work, attention is ~156 s (~19 TFLOPS); CUDA's q8 is 141 s in all.

**Next:** item (3) of Nemotron-H CUDA Run 18: short prompts and decode at half CUDA's rate.

### Run 38 - 2026-11-04 ~19:30 (laptop: Radeon 780M)

**Question:** do the matrix-core kernels (`mul_mmc_*`, `moe_mmc_*`, `paged_prefill_cm*`) speed up the 780M's prompts?
They are laid out for 4 subgroups of 32, and RADV runs the 780M's compute at 64 by default (`subgroupSize` 64,
`minSubgroupSize` 32, `subgroupSizeControl` with compute in `requiredSubgroupSizeStages`).

**Finding:** at RADV's default width the matrix-core prompt path fails (the tiny Nemotron-H's matrix-core test errs).
So any wave64-default device had broken matmuls there since Run 25, not only the 780M.

**Change:**
- The matrix-core kernels are built only where compute subgroups are 32 wide or can be made so
  (`VK_EXT_subgroup_size_control`). Every one of them is created with `requiredSubgroupSize` 32 where needed
  (`Pipeline::with_subgroup`).
- `MatrixCores` (`Off`, `Discrete`, `Any`) replaces the bool; `IGPU_MATRIX_CORES_ENV` (`INFERENCE_VULKAN_IGPU_COOPMAT`)
  picks `Any`, and the two matrix-core tests set it, so an iGPU with matrix cores runs them.

**Result (Lightning recipe A, `bench --vulkan --paged-attn on --pa-context-len 8192`, interleaved, 2 rounds):**

| prompt | dp4a, scalar attention | matrix cores |
|---|---|---|
| 512 | 413-419 tok/s | 396-397 tok/s |
| 2048 | 403-404 tok/s | 372-374 tok/s |

So an iGPU keeps the matrix cores off by default.

**Trap:** `--paged-attn on` without `--pa-context-len` sizes the cache from free memory (12 GB, 2M tokens of
Lightning's ~7 KB a token here) and the device map moves 5 layers to the CPU: 250 tok/s at 512.

### Run 39 - 2026-11-04 ~18:30 (desktop: RTX 3090)

**Question:** item (3) of Nemotron-H CUDA Run 18. Vulkan decodes Lightning (Q4_0 experts) at 115-130 tok/s where CUDA
does 209. Where does a decode step go?

**Commands:** `INFERENCE_VULKAN_PROFILE=1 inference bench --vulkan --prompt-len 16 --gen-len 1024`; perf and
`/proc/<pid>/task/*/stat` over 5-8 s of steady decode; `nvidia-smi dmon -s pu`; a probe timing 1000 back-to-back
`map_f32` dispatches (2688 floats) with and without the per-dispatch barrier; llama.cpp `970b51ce7` Vulkan
`llama-bench -p 512 -n 128 -fa 1` on the same file.

**Findings:**
- The timestamp profile counts ~375 dispatches a token: ~146 `map_f32`, ~68 `quantize_q8_1`, ~32 `rows_f32`, ~29
  `mat_vecs_q8_0`, 19 each of the Q4_0 experts and Q5_0 matvecs, ~10 each of router, scan, conv and the f32 matmuls.
  It summed only ~3.2 ms of GPU a ~10 ms token, a dead end: `nvidia-smi` shows the SMs 98-99 % busy at ~280 W with
  memory at 32-45 %. Decode is GPU-bound, and the per-dispatch timestamps undercount on NVIDIA (as Run 29 found).
- The main thread is on the CPU 26 % of a step (1.31 s user in 5 s); the driver's `[vkrt] Analysis` thread spins
  ~1.8 s of 5 in the kernel by itself, unrelated to our recording.
- The probe: 7.1-9.2 us a dispatch with the barrier each dispatch records, 1.3 us without. Each barrier drains the
  GPU, ~7 us of busy-but-idle SMs; at ~375 a token, ~2.6 ms of the step.
- llama.cpp's Vulkan backend on the same card and file: pp512 4074 tok/s, tg128 176 tok/s (ours ~2200 and 115-130).

**Next:** fewer drains a token. Two levers: fuse the elementwise maps and the activation quantizes into their
neighbours (fewer dispatches), and record a barrier only where a dispatch reads or overwrites what an earlier,
unbarriered one wrote (which needs each pipeline's written bindings).

### Run 40 - 2026-11-04 ~20:30 (desktop: RTX 3090)

**Question:** Run 39's decode step, with the card to itself: what moves it?

**Note:** a Godot editor had been holding 1.7 GB of VRAM and ~37 % of the GPU during Run 39's later checks; it was
closed for these. Decode still swings ~+-15 tok/s within a 2-iteration bench, so A/Bs here alternate runs.

**Changes and results (Lightning Q4_0 experts, `--paged-attn on --pa-cache-type q8 --pa-context-len 32768`):**
- `gated_rmsnorm.comp`: Mamba-2's gated RMSNorm (silu gate, per-group RMS, weight) in one dispatch, where the
  composite took nine a Mamba layer (`a_fused_gated_rmsnorm_matches_its_composite`). Alternating six pairs, fused
  won all six: 114-121 against 109-115 tok/s (~4 %). The maps it removes were ~0.4 ms of ~8 a token by timestamps.
- Decode profile (paged, steady window, ~563 tokens): Q8_0 dense matvecs 2.51 ms a token (71 calls, ~530 GB/s),
  Q4_0 expert matvecs 1.80 ms (46), Q5_0 shared experts 0.79 ms (46), router 0.48 ms, `quantize_q8_1` 0.47 ms (163),
  `ranked_topk` 0.29 ms (one workgroup for the one row: one SM of 82), paged attention ~0.35 ms.
- `matvec_bandwidth_at_decode_shapes` and `expert_matvec_bandwidth_at_decode` (new benches): the lm_head shape
  reads at 871 GB/s, but decode's shapes fall off: Mamba in 713, Mamba out 579, attention q 553, attention k 98, the
  shared expert 465-534, the routed experts 479-502. Skipping the activation quantize saves 2.5-3 us a call.
- Experts at 8 rows a workgroup: spills (down 296 us). At 32 threads a workgroup (one subgroup, 4 rows): up 35.2 ->
  32.4 us, down 33.6 -> 29.6; 2 rows: up 31.1, down 32.8. Dense at 32 threads: decode shapes 1-13 % faster, lm_head
  unchanged, 8 activation rows Q8_0 410 -> 472 GB/s but Q5_0 393 -> 362.
- Both at 32 threads, 4 rows: decode 116.7 -> 129-133 tok/s; prompts unchanged (512 tokens 226 ms, 2048 724 ms).

**Next:** the fixed cost a dispatch (~3 us beyond its work, ~600 a token) and the remaining matvec gap to the card's
~870 GB/s; `ranked_topk` over more of the GPU for a single row.

### Run 41 - 2026-11-04 ~21:30 (desktop: RTX 3090)

**Question:** after Run 40 (~131 tok/s), the sampler's top-128 and the matvecs' occupancy.

**Changes and results (as Run 40's setup):**
- `ranked_topk` ran a workgroup a row: decode's one row of 131072 logits, read eight times, on one SM (286 us a
  token). Now `ranked_topk_part` takes 4096-logit chunks over the GPU (each chunk's sorted top-128, max and partial
  sum; the last chunk takes a row's remainder, so each holds 128 or more), and `ranked_topk` selects again from a
  row's chunks' candidates in chunk order, so ties still go to the lower index. 29.6 + 28.1 us a token; decode
  ~131 -> 147-150 tok/s. `ranked_top_k_matches_a_sort` adds a 151936-logit row (a remainder chunk).
- Dense matvecs at 2 rows a workgroup (more warps a SM for decode's small matrices) and at 1: no better at any
  decode shape (2688 x 4096: 19.8 us at 4 rows, 21.6 at 2, 20.6 at 1), and lm_head falls from 869 GB/s to 660 / 736.
  Occupancy is not the matvecs' limit; back to 4 rows.

**Where a token goes now (~6.7 ms wall, CUDA 4.8):** matvecs ~4.5 ms (decode shapes 540-750 GB/s against lm_head's
870), ~600 dispatches at ~3 us of fixed cost each, the router 0.48 ms, the activation quantizes 0.47 ms.

**Next:** the matvecs' loads (34- and 22-byte blocks read as u16s) against llama.cpp's Vulkan mul_mat_vec, which
decodes this file at 176 tok/s.

### Run 42 - 2026-11-04 ~22:30 (desktop: RTX 3090)

**Question:** two more matvec ideas, and barriers only where a dispatch needs one (llama.cpp's Vulkan backend
records a barrier only when a node overlaps an unsynchronized one's memory).

**Dead ends:**
- A Q8_0 matvec a quarter block (8 values) a thread, so a subgroup's loads cover 8 adjacent blocks (llama.cpp's
  `K_PER_ITER = 8`) instead of 32 blocks 34 bytes apart: slower everywhere (lm_head 869 -> 749 GB/s, 2688 x 4096
  19.8 -> 21.1 us). The L1 already absorbs the whole-block strides.
- Barrier elision: each binding's writability read off the SPIR-V (NonWritable), and a barrier before a dispatch
  only when it reads a buffer written, or writes one touched, since the last barrier. Decode recorded 905568
  barriers in 1000000 dispatches (9.5 % elided): a decode step is a dependency chain. Alternating A/B: 133.8 / 135.7
  / 138.4 tok/s elided against 140.3 / 133.8 / 132.8 always; no gain, so not kept.

**Where the gap to CUDA is:** ~700 dependent dispatches a token, each drained, ~3 us of fixed cost each on Vulkan
here against ~1 us for CUDA's stream; ~1.4 ms of the ~1.9 ms gap. The lever is fewer dispatches: the 163 activation
quantizes, the 167 elementwise maps (residual adds, relu^2, scales) and the 53 row ops folded into their neighbours.

### Run 43 - 2026-11-04 ~20:30 (desktop: RTX 3090)

**Question:** Run 42's plan, fewer dispatches; first relu^2 (a Relu then a Sqr on the shared and routed experts, ~46
dispatches a token) as one map op.

**Note:** KDE's `baloo_file_extractor` was crash-looping (SIGABRT several times a second), systemd-coredump
parsing each dump at 100 % of a core; decode read 130-141 tok/s in both arms until it was suspended.

**Change:** `MapOp::Relu2` and `inference_tensor::nn::ops::relu_sqr` (the map on Vulkan, relu then sqr elsewhere),
used by both activations' `Relu2` and the Vulkan routed experts. `a_fused_relu_sqr_matches_relu_then_sqr`: bit-exact
over a strided view.

**Result (alternating, 512 tokens, 3 iterations):** fused 142.1 / 143.4 / 142.3 tok/s, unfused 143.3 / 142.5 /
140.2; no measurable gain. A drain after a kernel this small is cheap, so Run 42's ~3 us a dispatch overstates what
folding the tiny maps recovers; the residual adds and the other small maps would buy as little.

### Run 44 - 2026-11-04 ~21:30 (desktop: RTX 3090)

**Question:** prompt speed (item 3's other half): where does a 512-token prompt go, against llama.cpp Vulkan's 4074
tok/s and CUDA's 4285 (ours ~2260)?

**Profile (`INFERENCE_VULKAN_PROFILE`, 40 prompts of 512, steady window, ~22 prompts):** the GPU is busy the whole
prompt (~220 ms). A prompt: `moe_mm_q4_0` (the routed experts' dp4a row-streaming kernel) ~112 ms, about half;
`mul_mmc_q8_0` + `_q5_0` (dense on matrix cores) ~54 ms (~28 TFLOPS); `matmul_f32_tiled` ~11 ms; the Mamba conv and
SSD scans ~16 ms; `moe_sort` ~6 ms; prompt attention ~6 ms. 512 tokens x 6 routes over 128 experts is ~24 routes
an expert, under the matrix-core experts' 48.

**Dead ends:**
- The matrix-core experts (64-token tiles) at 16 routes an expert: 512 tokens 226 -> 245 ms.
- `moe_mmc32`, 32-token tiles of 128 weight rows (`mul_mmc_main.glsl` taking its tile as defines, `moe_sort` its
  tile as a push constant): `expert_matmul_throughput` 2.81 ms a pass against dp4a's 1.97 (64-token tiles 2.37).
  Dequantizing a weight tile to f16 is a fixed cost a tile, which fewer tokens a tile pay more of.
- The dp4a kernel with each step's 256-row weight slab staged in shared memory by coalesced u16 pairs (its rows
  streamed a thread each make a subgroup's loads span 32 rows): 11.87 ms a pass. The staging's per-element index
  math and barriers cost far more than the strided loads, which the L1 serves across a row's successive blocks.

**Implication:** the experts' kernel is ~5x off its ALU bound (~20 ms a prompt by instruction count) for reasons
timestamps cannot show; counters (Nsight Graphics' GPU Trace, the one Vulkan profiler with SM and memory metrics on
this driver, which exposes no VK_KHR_performance_query) would.

### Run 45 - 2026-11-04 ~21:30 (desktop: RTX 3090)

**Question:** Run 44's expert kernel through hardware counters (Nsight Graphics 2026.4, GPU Trace).

**Getting a trace:** `ngfx --activity "GPU Trace Profiler"` headless needs `QT_QPA_PLATFORM=offscreen` and no
`--platform` (Qt reads it as its own `-platform`), and `--no-timeout` (the launch times out before a process makes
its Vulkan device). Under it the full `inference bench` never loaded the model (0 % GPU, 2.7 GB of VRAM after 8
minutes, both processes spinning a core). The `expert_matmul_throughput` test binary traces cleanly
(`--start-after-submits 3 --max-duration-ms 200 --auto-export`); the CLI exports whole-trace aggregates only
(`GPUTRACE_FRAME.xls`), which the expert passes dominate.

**Counters (512 tokens x 6 routes over 128 Q5_0 experts, 1856 x 2688):** graphics engine active 96 %, SM throughput
19.6 % (0.78 of 4 instructions a cycle), compute warps active 29 % of peak, registers allocated 41 %, L1 31 %, L2
7.9 %, DRAM 12 %. Latency-bound at low occupancy, nowhere near any bandwidth or issue limit.

**Dead end:** half the accumulators (32-token tiles, `TM` 4 -> 2, `moe_sort`'s tile a push constant): 1.95 -> 3.40 ms
a pass. Each tile streams its expert's whole rows, so halving the tile doubles the weight reads a token, which costs
more than the occupancy buys.

**Next:** the per-dispatch view (warp stall reasons, the kernel's registers) is in the trace file
(`*.ngfx-gputrace`, opened in `ngfx-ui`), not the CLI export.

### Run 46 - 2026-11-04 ~22:00 (desktop: RTX 3090)

**Question:** counters a kernel, where Run 45's export gave only whole-trace totals.

**Change:** `INFERENCE_VULKAN_LABELS` wraps each dispatch in a `VK_EXT_debug_utils` label named for its kernel; GPU
Trace then exports a row a range (`GPUTRACE_REGIMES.xls`, times in `D3DPERF_EVENTS.xls`). `scripts/vulkan_gputrace.py`
runs a binary under `ngfx` headless with the labels on (or reads an export) and prints a table a kernel, its
counters weighted by each dispatch's time.

**Results:**

| kernel (bench) | us each | sm% | warps% | regs% | L1/LSU% | shared% | DRAM% |
|---|---|---|---|---|---|---|---|
| moe_mm_q5_0 (`expert_matmul_throughput`) | 2009 | 44.8 | 30.9 | 81.1 | 71.7 | 36.9 | 26.3 |
| moe_sort (same) | 213 | 0.2 | 0.2 | 0.2 | 0.1 | 0.0 | 0.0 |
| mat_vecs_q8_0 (`matvec_bandwidth_at_decode_shapes`) | 20.2 | 16.2 | 19.8 | 52.0 | 41.6 | 1.4 | 67.4 |
| mat_vecs_q5_0 (same) | 12.3 | 28.7 | 13.2 | 34.8 | 24.6 | 1.8 | 40.8 |
| quantize_q8_1 (same) | 4.0 | 1.5 | 1.3 | 3.3 | 1.9 | 0.1 | 4.7 |

**Implication:** the expert matmul is register-bound (81 % allocated, 31 % of warps) and load-store-bound (72 %:
its weights read as u16s, 11 a Q5_0 block, and every token block read from shared memory a dot); `moe_sort` is one
workgroup's serial tile list, 9.5 % of the experts' time (~6 ms a 512-token prompt), and the cheapest fix.

### Run 47 - 2026-11-04 ~22:30 (desktop: RTX 3090)

**Question:** Run 46's cheapest items, measured with `scripts/vulkan_gputrace.py`.

**Changes:**
- `moe_sort`: a thread an expert scanned every slot to list its routes in slot order; each slot now takes its
  expert's next place by an atomic cursor (the order within an expert is free: each route's output is its own).
  212.6 -> 22.8 us a call; `expert_matmul_throughput` 1.95 -> 1.82 ms a pass.
- The matrix-core matmuls' weight tile as `f16vec4`s, a block's dequantized values in 8 stores rather than 32.
  512 rows: Q8_0 35.2 -> 36.4 TOPS, Q5_0 39.2 -> 40.2.

**Finding:** `mul_mmc_q8_0` (lm_head, 512 rows) runs its load-store pipe at 91-92 % with the SMs at 22-23 %, before
and after: the tile stores were not its load. The rest is global: a thread reads its weight blocks as u16s (17 a
Q8_0 block), neighbouring threads' blocks 34 bytes apart, and each subgroup loads its activation tiles from global
memory every step. `moe_mm` has the same shape of limit (Run 46).

**Next:** whole-word loads of each step's weight rows (compile-time index math; Run 44's staging spent its time on a
runtime division a u16).

### Run 48 - 2026-11-04 ~23:00 (desktop: RTX 3090)

**Question:** Run 47's next step: the matrix-core matmuls' weight rows staged as whole words.

**Change tried:** `mmc_stage.glsl` for the 32-value block types: each step's 64 rows copied raw into shared memory a
u32 a thread along the rows (compile-time index math, a row's slab a word wider for an odd start), then each block
unpacked from there through a `W16` hook in `int8_dot.glsl`.

**Result:** 512-row Q8_0 36.4 -> 16.5 TOPS, Q5_0 40.2 -> 20.6 (both repeated); reverted. A first run read 11 ms for
`expert_matmul_throughput`, which the change does not touch, right after a trace session; re-runs gave 2.1-2.2 ms and
1.8-2.0 on the baseline, so the card's state drifts after GPU Trace and benches want a re-run before a verdict.

**Finding:** unpacking a block from shared memory takes as many 16-bit reads as from global memory (17 for Q8_0),
so staging adds the copy and saves nothing: the load-store pipe's limit is its instruction count, not coalescing.
Fewer, wider loads need blocks aligned to their loads (34-, 22- and 18-byte blocks are 2-byte aligned): a Vulkan
weight layout repacked at load (scales apart from 16-byte quant runs), which every int8 and matrix-core kernel reads.

### Run 49 - 2026-11-04 ~23:30 (desktop: RTX 3090)

**Question:** Run 48's conclusion, a row-split weight layout (each row's blocks' quantized values back to back, then
their scales: the same bytes, so no memory cost), prototyped before wiring it through every kernel.

**Prototypes (`block_at.glsl` under `ROW_SPLIT`, a type's `unpack_row`, test-only benches repacking the same random
weights; every pair of outputs bit-identical):**

| kernel, shape | blocks | row-split |
|---|---|---|
| Q8_0 matvec 10304 x 2688 / 2688 x 4096 / 4096 x 2688 / 256 x 2688 | 40.7 / 20.9 / 21.1 / 8.8 us | 40.0 / 20.1 / 19.5 / 8.0 |
| Q8_0 matvec lm_head 131072 x 2688 | 421.5 us | 423.2 |
| Q8_0 matrix-core, 512 tokens: 10304 x 2688 / 2688 x 4096 / lm_head | 34.4 / 25.6 / 37.1 TOPS | 39.7 / 29.9 / 42.0 |
| Q4_0 experts, `expert_matmul_throughput` (512 x 6 of 128) | 1.66 ms | 2.93-3.05 |

**Finding:** fewer, wider loads help the tiled kernels (matrix-core 13-17 %, matvecs 2-8 %) and hurt the experts'
row-streaming kernel 1.8x: a thread streams its own row, and with the scales at the row's end each block's scale is
another stream's line where the block layout kept it beside the values. The experts are half a prompt, and Q8_0 (the
only type this model uses densely) would buy ~2 % of a prompt and of a decode step through a new block type in every
kernel family. Not taken.

**Where a 512-token prompt stands:** 216 ms (2375 tok/s; CUDA ~120 ms, llama.cpp Vulkan ~126 ms).

### Run 51 - 2026-11-05 ~00:30 (desktop: RTX 3090)

**Question:** what llama.cpp's Vulkan backend does differently on the same prompt. GPU Trace under it hangs as ours
does (the model load crawls under injection, even at `-ngl 6`); its own `GGML_VK_PERF_LOGGER=1` times each op by
shape with no injection.

**llama.cpp, a 512-token prompt (~122 ms of GPU):** routed experts `MUL_MAT_ID q4_0` 1.30 ms up / 1.14 ms down a
layer (int8 MMQ: Q4_0 kept packed in shared memory, 32 outputs a thread); Mamba in `q8_0 10304 x 2688` 532 us
(53 TFLOPS); Mamba out 215 us; the router `f32 128 x 2688` 36 us; the scan 623 us.

**Change 1:** `INFERENCE_VULKAN_PROFILE` keys its lines by kernel and the op's shape, with us each and TFLOPS (the
matvec, matrix-core, expert and f32 matmul ops declare them).

**Finding:** our 512-token prompt ran as two forwards, 480 tokens then 32 (every kernel at both shapes; the 32-token
one's experts at 3-4 TFLOPS, its router 304 us for 32 rows): the pipeline's own chunk plan (`step.rs`) cut a hybrid
model's prompt at its last full block whether or not anything kept that recurrent checkpoint, where the scheduler's
plan does so only with prefix caching on. That was the 71 expert dispatches a prompt against llama.cpp's 46.

**Change 2:** the pipeline's plan block-aligns a hybrid prompt only where the prefix cacher accepts paged recurrent
checkpoints (`accepts_paged_recurrent_prefix`), as the scheduler's does.

**Result (Lightning Q4_0, q8 paged cache):**

| prompt | Vulkan before | after | CUDA before | after |
|---|---|---|---|---|
| 512 | 216 ms | 176 ms (2904 tok/s) | 4285 tok/s | 4338 |
| 2048 | 690 ms | 638 ms | 4247 tok/s | 4340 |

**Remaining against llama.cpp (us a call):** router f32 matmul 317 against 36; Mamba in 777 against 532 and Mamba out
469 against 215 (our matrix-core matmul loads its activation tiles from global memory each step); routed experts
1532 / 1355 against 1301 / 1138.

### Run 52 - 2026-11-05 ~01:00 (desktop: RTX 3090)

**Question:** Run 51's two next items: the router's f32 matmul, and the dense matrix-core matmul's activation loads.

**Router:** `matmul_f32_tiled`'s 64 x 64 tiles made 16 workgroups for 512 tokens x 128 experts; `matmul_f32_tiled32`
(32 x 32 tiles, taken below 256 tiles of 64) makes 64: 317 -> 180 us a call, a 512-token prompt 176 -> 171.5 ms.
llama.cpp's is 36 us; 64 workgroups still leave the card part idle, so the rest needs a split K.

**Dead end:** the dense matrix-core matmul with each step's activation tile staged in shared memory (`f16vec4` loads
along the tokens' rows, `coopMatLoad` from there, the step 2 blocks so the three tiles fit in 34 KB): 512-row Q8_0
36.4 -> 17.5 TOPS, through an aliased `f16vec4` view or the scalar one alike, where the 2-block step alone gives 33.2.
GPU Trace exported no counters for the slow variant (nan, as for Run 48's), so the cause is unseen; reverted.

### Run 53 - 2026-11-05 ~02:00 (desktop: RTX 3090)

**Question:** why Run 52's staged activations halved the dense matrix-core matmul when llama.cpp's matrix-core matmul
stages both operands.

**Finding (llama.cpp's `mul_mm.comp`, COOPMAT):** its loop is ours staged: load A and B to shared memory, barrier,
products, barrier; no double buffer, no prefetch. Its large tile is 128 x 128 a workgroup and 64 x 64 a warp (16
accumulators) where ours was 64 x 64 and 32 x 32 (4): four times the products a staged byte and a barrier serve.

**Change:** `mul_mmcl_main.glsl`, 128 x 128 tiles: 4 subgroups each a 64 x 64 quarter as 4 x 4 accumulators, the
weights dequantized and the tokens' f16 rows copied (8 halves a load) into shared memory a 2-block step (~37 KB),
each 16 x 16 result written through a subgroup's 1 KB stage along the weight rows. The scratch pads tokens to 128.

**Results (512 tokens, us a call, against 64 x 64 tiles):** Q8_0 10304 x 2688 777 -> 695 (40.8 TFLOPS), 4096 x 2688
440 -> 324, but 2688 x 4096 469 -> 526, Q5_0 2688 x 3712 297 -> 370 and 3712 x 2688 256 -> 313; with scalar token
loads (4 halves a thread a load) the 512-row Q8_0 bench read 28.6 TOPS, with 8-half loads 35.3 (64 x 64: 36.4). So
the large tile takes matrices of 4096 rows or more, 128 tokens or more: a 512-token prompt 171.5 -> 166.5 ms, 2048
tokens 634-654 ms (638 before). `matrix_core_prompt_matmuls_match_their_reference` covers both tiles (a sabotaged
large tile fails it).

**Still behind llama.cpp:** 2688 x 4096 at 469 us against its 215, and the routed experts.

### Run 54 - 2026-11-05 ~03:00 (desktop: RTX 3090)

**Question:** the routed experts' prompt kernel after llama.cpp's MMQ: Q4_0 kept packed in shared memory (its halves'
nibbles a byte, split again in registers) in the register-blocked tile, 8 weight rows x 2 routes a thread, 32-route
tiles (`moe_sort`'s tile a push constant, a per-type tile in `moe_mm`).

**Results:**
- `expert_matmul_throughput` (routes spread evenly, now over Lightning's Q4_0 up and down; Run 50's bench change):
  up 1.67 -> 1.38 ms, down 1.56 -> 1.41 at 8 x 2; 4 x 2 1.47 / 1.52; 16 x 2 1.52 / 1.51; 8 x 4 (64-route tiles)
  2.72 / 2.74. Runs drift upward by ~10-15 % between repeats on this card (the untouched Q5_0 1.82 -> 2.12).
- In the model (`INFERENCE_VULKAN_PROFILE`, 512 tokens): up 1603 -> 1486 us, down 1427 -> 1463; the prompt 166.5 ->
  168.7-169.4 ms. Real routing is skewed: an expert past 32 routes takes another tile and streams its rows again,
  which the 64-route row-streaming tile does not.

**Not taken.** llama.cpp's experts run 1301 / 1138 us on the same prompt.

### Run 55 - 2026-11-05 00:12 (desktop: RTX 3090)

**Question:** whether the routed experts' parts that each lost alone (Runs 50-54) win together: one prompt path
past 64 routes where the experts of many routes take the matrix cores and the long tail of few takes an int8
kernel beside them, on a bench with real routing.

**Changes (WIP, branch `vulkan-moe-mmq`):**
- `expert_matmul_throughput` routes as one 512-token Lightning prompt layer did (110 of 128 experts routed: 264,
  213, 198, ... down to 13 experts of one route); `INFERENCE_VULKAN_BENCH_SHAPE` picks one shape.
- `moe_sort` cuts an expert of at most `small` routes into the small list's tiles of `small_tile`, so the cutoff is
  free of the tail kernel's tile.
- The matrix-core path (`moe_mmc`) is the hybrid: int8 rows then f16 rows in one scratch (`moe_gather_f16` takes
  `h_base`), `moe_mmc` over the main list and a tail kernel over the small list. Knobs: `INFERENCE_VULKAN_MOE_SMALL`
  (cutoff; >= 1000 is master's all-row-streaming path), `INFERENCE_VULKAN_MOE_TAIL` (`rows` = moe_mm, `mvt`,
  `packed` = Run 54's moe_mm_q4_0p).
- `moe_mvt_*`: `moe_mat_vecs` over the small list (lanes across K, coalesced; 4 rows x 8 routes a pass). The eight
  `moe_mat_vecs_*` copies now share `moe_mat_vecs_head.glsl` / `moe_mat_vecs_main.glsl`.
- `Pipeline::dispatch_beside_next`: a dispatch without its trailing barrier, the tail kernel beside `moe_mmc`.

**Results** (`INFERENCE_VULKAN_PROFILE`, GPU us a pass summed over the op's kernels, serial unless noted; the expert
tests pass at every tail and cutoff tried):

| config | Q4_0 up 1856x2688 | Q4_0 down 2688x1856 |
|---|---|---|
| master (all moe_mm rows) | 1664, 1672 | 1572 |
| all moe_mmc (cutoff 0) | 2152 | |
| rows <= 32 + mmc | 1771 (rows 893, mmc 782) | 1694 |
| mvt <= 16 + mmc | 1796 (mvt 564, mmc 1136) | 1946 |
| packed <= 16 + mmc | 1859 | 1906 |
| packed <= 32 + mmc | 1580, 1782 (packed 781-875, mmc 704-808) | 1847 |
| packed <= 47 / 64 / 100 + mmc | 1782 / 1766 / 1806 | 1825 (47) |
| packed, all experts | 1806 | |

- The tail kernels cost what their experts' weights cost, nearly whatever the routes: rows over the <= 32 list
  (85 experts, 879 routes) 1046 us against 1839 for all 110 experts; mvt grows with routes instead (565 / 1250 /
  1800 us at <= 16 / 32 / 47), its weights reread a pass of 8 routes.
- `moe_mmc` over partial tiles of the busy experts runs 28-45 TFLOPS (45 tiles at <= 32: ~16 us a tile), against
  ~62-66 on near-full ones.
- Overlap (`dispatch_beside_next`), wall time: packed <= 32 2.18 / 2.35 ms against 1.88 / 1.89 serial; rows <= 32
  1.90 / 1.90 against 1.94 / 1.94. Two shared-memory tiles resident together lose; the rows tail is neutral.
- Repeats drift ~12 % even in GPU time (packed <= 32 up 1580 then 1782), so nothing here clears noise against
  master; the bench's wall time adds ~0.25 ms of submits a pass.

**Implication:** splitting the experts between kernels does not close the gap (llama.cpp 1301 / 1138 us): each half
stays below what it reaches on full work, and they do not overlap well. The win has to come from one kernel that
is fast at 64-route tiles and degrades gracefully on few routes. Clocks need pinning (or many alternating repeats)
before 5 % calls.

### Run 56 - 2026-11-05 08:06 (desktop: RTX 3090)

**Question:** whether one int8 kernel in llama.cpp's MMQ tile closes the expert gap: `mat_mul_q_mmq.glsl`, 128
threads a 64 x 64 tile (weight rows x routes) in 2 x 2 subgroups of 32 x 32, each thread 4 rows x 8 routes with its
rows' blocks in registers (Q4_0 still packed) and the routes' blocks streamed past them, 2 blocks a step
(`moe_mmq_*`, `INFERENCE_VULKAN_MOE_MMQ=1` on master's path; the expert tests pass).

**Result** (GPU us a pass, real routing): Q5_0 up 2208 against moe_mm 1837; Q4_0 up 1891 against 1630; Q4_0 down
2188 against 1757. Slower everywhere.

**Finding (corrects Run 51):** llama.cpp does not run these experts as int8 MMQ on this card. Its device line is
`int dot: 1 | matrix cores: NV_coopmat2v`, and with `device->coopmat2` its pipeline setup takes the coopmat2 branch,
where MUL_MAT_ID is `matmul_id_subgroup_quant_f16` / `matmul_id_subgroup_q4_k_f16` (`*_cm2`): NV_cooperative_matrix2
f16 tiles that decode the quantized weights inside the matmul. The int8 MMQ-ID pipelines exist only in the branch
for devices without matrix cores. Its 1301 / 1138 us experts (and likely its dense prompt matmuls) are coopmat2,
which this driver exposes (`VK_NV_cooperative_matrix2`, `VK_NV_cooperative_matrix_decode_vector`); ours use
KHR_cooperative_matrix (coopmat1) or dp4a.

**Implication:** the int8 expert kernels are near what they can do here; parity with llama.cpp on NVIDIA means a
coopmat2 path (NVIDIA-only; the 780M laptop keeps coopmat1/dp4a).

### Run 57 - 2026-11-05 08:48 (desktop: RTX 3090)

**Question:** whether a coopmat2 expert kernel (llama.cpp's MUL_MAT_ID path on this card, Run 56; Run 26 tried coopmat2
on the dense matmuls, with no end-to-end change) brings the routed experts to llama.cpp's 1301 / 1138 us.

**Setup:**
- `VK_NV_cooperative_matrix2` and `VK_NV_cooperative_matrix_decode_vector` are declared by hand (ash 0.38 predates
  them; structure types 1000593000 and 1000689000) and enabled with buffer device addresses. The instance asks for
  Vulkan 1.3.
- `*_cm2*` shaders build for SPIR-V 1.6. `build.rs` probes glslc once: a glslc without the extension leaves them
  empty (the device then keeps coopmat1), and with it a failing one fails the build. An empty module had hidden a
  real compile error.
- `INFERENCE_VULKAN_NO_CM2` keeps coopmat2 off for A/B runs.
- `moe_mm_cm2_q4_0_n{16,32,64,128}` are workgroup-scope 128-row tiles. Each build takes the sorted list's tiles of
  its width (`moe_sort` now takes the main list's tile size, 128 here). W is decoded in the tensor load (scalar and
  4-wide decode functions), the gathered f16 rows load transposed, and a per-element callback scatters the sums.
  The builds are dispatched side by side.

**Bench fix:** `expert_matmul_throughput` now records 40 ops a submit and reads wall time. Per submit, or by the
profiler's timestamps, the numbers had moved 10-15 % between repeats and disagreed with the model. Batched they
repeat within ~2 % and agree with it.

**End-to-end share:** `INFERENCE_VULKAN_SKIP_EXPERTS` (a WIP probe) drops the prompt's routed experts. A 512-token
prompt goes from 167.6 to 92.0 ms, so the experts cost ~75 ms a prompt, ~1.7 ms a projection.

**Results** (batched wall time, ms a pass, Lightning's Q4_0 up 1856 x 2688 / down 2688 x 1856, real routing):

| kernel | up | down |
|---|---|---|
| master's int8 row kernel | 1.70-1.71 | 1.61-1.62 |
| cm2, 256 threads, 64-route tiles, scalar decode, clamped A (first build; profiler) | ~3.3-3.6 | |
| + unclamped A inside the matrix (profiler) | ~2.9 | |
| + 4-wide decode, BK 64 (profiler) | ~2.2 | |
| + 128-route tiles, 32 / 64 wide matrices, a 128-thread build for experts of <= 16 routes, f16 sums | 1.73-1.77 | 1.45-1.54 |
| the same with the <= 16 experts in the main 256-thread build | 2.65-2.84 | 2.23-2.52 |
| a 128-thread build a width (16 / 32 / 64 / 128), side by side, f16 sums | 1.80 | 1.55 |
| the same, serial | 2.37 | 1.71 |
| the same, 64-route tiles | 1.85 | 1.51 |
| the same, BK 128 / BK 32 | 2.37 / 2.62 | 1.93 / 2.21 |
| the same, f32 sums | 1.99-2.01 | 1.64 |

- End to end (512 tokens) with the first fast build: 168.5 / 167.5 ms against 166.5 / 166.8 on master's path.
- A 128 x 16 workgroup matrix in a 256-thread workgroup gives wrong sums, whole routes of a tile (unchanged by the
  scalar decode, a 32-value K step or a store through shared memory). At 128 threads it is right. llama.cpp never
  goes below 32 wide (its 128-wide tile over 4).
- f16 sums put one element of the new uneven-routing case just past the int8 tolerance. The committed builds sum
  in f32 (tests pass) and are slower than master.
- New test case: one expert of 10 routes beside busy ones. Skipping the narrow tiles' dispatch fails it (697 bad).

**Implication:** coopmat2 as built ties the int8 row kernel: down 5-10 % faster, up a few % slower, both well short
of llama.cpp's 1.30 / 1.14. Running the builds side by side matters far more than any one kernel change (serial
2.37 against 1.80), which points at small grids leaving the card idle rather than at the inner loop. Next: compare
our dispatch shape (the grid, the tile order across experts, which tiles share a wave) with llama.cpp's.

### Run 58 - 2026-11-05 09:11 (desktop: RTX 3090)

**Question:** where Run 57's coopmat2 kernel differs from llama.cpp's MUL_MAT_ID on the same card.

**llama.cpp's dispatch** (`ggml_vk_mul_mat_id_q_f16`): on a coopmat2 device at 512 tokens the tile selector takes the
large MUL_MAT_ID config: 256 threads, 128 rows x 128 routes, BK 64, `enable_smaller_matrices` (64- and 32-wide
matrices for tiles of few routes), f16 sums (`ggml_vk_get_mul_mat_mat_f16acc`: quantized weights on coopmat2), one
dispatch over `count_experts`' tiles, grid (rows / 128, tiles). That is Run 57's "<= 16 experts in the main build"
row, which ran 2.65-2.84 ms here. So the structure is the same, and the difference is inside the kernel.

**Like-for-like timing:** llama.cpp's `test-backend-ops perf -o MUL_MAT_ID` with our two shapes added (a local edit,
reverted) and, behind a local env, the same skewed routes as `expert_matmul_throughput` (route i to token i % 512).
Ours gained `INFERENCE_VULKAN_BENCH_EVEN` for test-backend-ops' uniform routing. Interleaved, 3 rounds, card at
1710-1725 MHz and 62-66 C (only the power-cap reason set). ms a pass, Q4_0:

| | up 1856 x 2688 | down 2688 x 1856 |
|---|---|---|
| llama.cpp, uniform routing (cool / warm) | 1.50 / 1.82 | 1.45 / 1.76 |
| ours, row kernel, uniform | 1.65 | 1.54 |
| llama.cpp, real routing | 1.26-1.33 | 1.14-1.96 (noisy) |
| ours, row kernel, real routing | 1.71-1.74 | 1.62-1.66 |
| ours, cm2 (Run 57, f32 sums), real routing | 2.03-2.13 | 1.66-1.74 |

Skew makes llama.cpp ~15 % faster (fewer experts, full 128-route tiles). It leaves ours flat or slower.

**Change:** B (the gathered f16 route rows) loads as llama.cpp's does: a block size of (1, BK) on its layout and
decode functions (one value, and four through `GL_NV_cooperative_matrix_decode_vector`) that read `h` directly,
where it had been a plain transposed tensor load.

**Result** (real routing, batched wall ms a pass):

| | up | down |
|---|---|---|
| row kernel (master's path) | 1.76 | 1.66-1.67 |
| cm2, decoded B, f32 sums | 1.80 | 1.38 |
| cm2, decoded B, f16 sums | 1.50 | 1.21-1.22 |

- The expert tests pass with f16 sums (Run 57's one element past tolerance came with the transposed load).
- End to end (`inference bench --vulkan`, Lightning Q4_0 experts, interleaved): 512 tokens 152.3 / 155.8 ms
  against 172.6 / 171.4 on master's path (warmer card today than Run 53's 166.5); 2048 tokens 583.7 against 661.2 ms.
- KLD against the BF16 base (perplexity example, `--device vulkan:0`, wiki c512, 40 chunks): cm2 with f16 sums mean
  0.01857, median 0.00698, p99 0.179, top-1 94.52 %, PPL 6.5919. Master's path: 0.01849, 0.00704, 0.176, 94.53 %,
  6.6025. f16 sums cost nothing measurable.

**Next:** the up projection's 1.50 against llama.cpp's ~1.3. Then the other expert types on cm2 (Q5_0, Q8_0, K-quants
through their own decode functions) and the dense prompt matmuls on the same B load (Run 26's cm2 dense kernel used
the plain transposed load too).

### Run 59 - 2026-11-05 09:21 (desktop: RTX 3090)

**Question:** the up projection's 1.50 against llama.cpp's ~1.3 ms, then the other 32-value types on coopmat2.

**Finding (row count):** the up shape at 1792 / 1856 / 1920 rows ran 1.23 / 1.53 / 1.31 ms. 1856 rows is 14.5
blocks of 128, and the half-empty last block's clamped weight load cost ~0.25 ms a pass.

**Change 1:** the weight layout's rows round up to whole 128-row blocks, so a last block past the matrix reads the next
expert's rows without clamping (its sums are never stored). Only a block that would run past the weight buffer
(`w.length()`, the last expert's last block) still clamps. Q4_0 up 1.50 -> 1.28-1.29 ms (llama.cpp 1.26-1.33), down
1.20-1.21. The test's 71-row matrices take this path for every expert but the last. End to end (512 tokens)
151.8-155.7 ms against 170.4 on master's path, within noise of Run 58; 2048 tokens 575.5 ms.

**Change 2:** the type-specific part moved to `cm2_<type>.glsl` (block struct, `BLOCK_U16`, scalar and 4-wide decode
functions written from the GGML block formats), between `moe_mm_cm2_head.glsl` and `moe_mm_cm2_main.glsl`.
Q8_0, Q5_0, Q4_0, Q4_1 and Q5_1 each get four width builds. The expert test now covers Q5_1 too. Breaking Q5_0's
fifth-bit placement fails it (0: -1.40 vs -16.54).

**Result:** Q5_0 1856 x 2688 experts 1.96-1.99 -> 1.42 ms a pass (real routing, batched).

**Left on the int8 path:** the K-quants (256-value super blocks with packed sub-block scales).

**Where the prompt stands:** the experts now cost about what llama.cpp's do (~55 ms of a 512-token prompt), and the
prompt is ~152 ms against llama.cpp's ~122-126. Skipping the experts (Run 57) left 92 ms of everything else,
against llama.cpp's ~66. So the dense prompt matmuls and the Mamba scan hold most of the remaining gap (Run 51:
`ssm_out` 469 us against 215, `ssm_in` 695 against 532).

### Run 60 - 2026-11-05 09:32 (desktop: RTX 3090)

**Question:** the dense prompt matmuls (Run 59's ~26 ms outside the experts) on the same coopmat2 tile.

**Change:** `mul_mm_cm2_<type>.comp` (Q8_0, Q5_0, Q4_0, Q4_1, Q5_1) is the expert body with `DENSE`: one matrix, 128
tokens a tile from the grid (the token count in the tiles_off word), outputs to the tokens' rows. It takes the matrix
core path's convert_f16 rows (padded to 128). Both coopmat2 paths now need K a multiple of 64 (the B layout's block,
`CM2_K_STEP`), and other shapes keep the old kernels. `matrix_core_prompt_matmuls_match_their_reference` covers it
(Q8_0 333 x 70, 4100 x 200, Q5_0 4096 x 130); shifting its output row by one fails it.

**Result** (`inference bench --vulkan`, Lightning Q4_0 experts):

| | 512 tokens | 2048 tokens | KLD mean / median / p99 | top-1 |
|---|---|---|---|---|
| master's path (int8, coopmat1) | 166.8 ms | | 0.01849 / 0.00704 / 0.176 | 94.53 % |
| cm2 experts (Run 59) | 151.8-155.7 | 575.5 | 0.01857 / 0.00698 / 0.179 | 94.52 % |
| + cm2 dense, f32 sums | 141.8-147.3 | 519.1 | 0.01857 / 0.00698 / 0.179 | 94.52 % |
| + cm2 dense, f16 sums | 138.4-140.3 | 476.9 | 0.01911 / 0.00740 / 0.176 | 94.41 % |
| llama.cpp Vulkan (`llama-perplexity --kl-divergence -ngl 99 -c 512`) | ~122-126 | | 0.018941 +- 0.000421 / 0.007374 / 0.180 | 94.48 % |

f16 sums in the dense matmuls land inside llama.cpp's own KLD error band, the same choice its coopmat2 path makes,
so they stay.

**Where it stands:** 512 tokens 138-140 ms against llama.cpp's ~122-126 and CUDA's ~118.

### Run 61 - 2026-11-05 09:39 (desktop: RTX 3090)

**Question:** where Vulkan (this branch, coopmat2) stands against CUDA in tokens a second.

**Command:** one dev build with `cuda vulkan`, `inference bench [--vulkan] --format gguf -m nemotron-lightning-gguf -f
Lightning-exps-q4_0.gguf --prompt-len {512,2048} --gen-len 128 --iterations 3 --warmup 1`, backends alternating,
2 rounds.

| | CUDA | Vulkan | Vulkan / CUDA |
|---|---|---|---|
| prefill 512 (tok/s) | 4253-4354 (117.6-120.4 ms) | 3590-3696 (138.7-142.8 ms) | ~0.85 |
| prefill 2048 (tok/s) | 4203-4291 (477-487 ms) | 4192-4227 (485-489 ms) | ~0.99 |
| decode, 128 tokens (tok/s) | 207-214 | 134-144 (+- 7-14 within a run) | ~0.67 |

Prefill at 2048 tokens is level with CUDA. The 512-token gap (~20 ms) is fixed per prompt, not per token. Decode is
the larger gap now, and below #815's ~148 with a wide spread within each run. Both binaries are dev builds, whose
debug assertions slow host-side work, so decode may read low on both.

### Run 62 - 2026-11-05 11:35 (desktop: RTX 3090)

**Question:** what of Runs 54-61 stays.

**f16 sums in the dense builds:** `vulkan_quantized_matmuls_match_the_dequantized_weight` failed 3 of 30 runs with
them. Its 70-row case runs `mul_mm_cm2`, and one output landed 1.77 off at an RMS of 53, against the int8 tolerance
of 3 %. The int8 path fails 0 of 30. f16 spans folded into f32 every 1 / 2 / 4 steps ran 690 / 701 / 561 ms at 2048
tokens (f32 sums 519, f16 477), still failing 1 of 30 at 4 steps. The dense builds sum in f32 (0 of 30). The expert
builds keep f16 sums (their test passes).

**Removed:** the hybrid busy/tail expert split (Run 55) with its matvec, packed (Run 54) and MMQ-tile (Run 56) kernels
and `moe_sort`'s small list; the tuning knobs and probes of Runs 55-61 (`INFERENCE_VULKAN_MOE_SMALL`, `_MOE_TAIL`,
`_MOE_MMQ`, `_NO_OVERLAP`, `_SKIP_EXPERTS`, `_BENCH_ROWS`). Without coopmat2 the experts take Run 53's paths.
`moe_sort` takes its tile size (128 routes for cm2, 64 otherwise). `INFERENCE_VULKAN_NO_CM2` stays.

**Result** (one dev build with `cuda vulkan`): 512 tokens ~142-147 ms, 2048 ~519 ms (Run 61's 138-142 / 485-489 were
with f16 dense sums).

### Run 63 - 2026-11-05 10:15 (desktop: RTX 3090)

**Question:** decode, now the larger gap to CUDA (Run 61: ~67 %).

**Regression check:** coopmat2 on and off (`INFERENCE_VULKAN_NO_CM2`, alternating, 3 rounds) both read ~131 tok/s at
256 tokens, with one 145. Each run swings +-11-13 inside itself. Chrome and the compositor share the card, and
CUDA's graphs (+-0.5) shrug that off where our per-step recording does not.

**Finding 1 (profile, ~1500-token decode):** `flash_attn` took 1749 of 4735 GPU ms, 632 us a call, 6 a token (~3.8 ms a
token at that context). At one position the prompt kernel's grid is a workgroup a kv head (2 for Lightning), each
walking every key.

**Change 1:** `flash_decode.comp` for one position: a workgroup a query head, its subgroups splitting the keys, each
with an online softmax merged in shared memory at the end; any subgroup width (a lane's vec4s strided by it).
`fused_vulkan_attention_matches_its_definition` gains decode cases (Lightning's 32/2 heads at 128 over 1037 keys,
5 keys, head 64 unmasked). Dropping the merge's rescale fails it. 256 threads: 1024-token decode 115-118 -> 153 tok/s,
flat in context. 512 threads: 73 -> 36 us a call.

**Change 2:** `moe_router`'s picks reduce by `subgroupMax` and then `subgroupMin` over the tied indices, and one pass
over the subgroups' bests: two barriers a pick, where it took eight. 17.2 -> 9.5 us. Its test gains 160 experts
(ties across the 128-thread stride); taking the highest tied index fails it. A 32-thread router (one subgroup) ran
15.4 us; reverted.

**Finding 2 (idle probe, removed):** the GPU waits ~80 us after each synchronize, once a token (1.1-1.3 % of decode).
The main thread is busy 18 % of the time and `[vkrt] Analysis` 7 %. So the GPU is ~98 % busy, and the gap is kernel
time, not host gaps.

**Against llama.cpp Vulkan** (`GGML_VK_PERF_LOGGER=1 llama-bench -p 0 -n 64`, 697 dispatches and 5.63 ms of GPU a
token, wall 5.68 ms unprofiled), ms a token:

| | ours | llama.cpp |
|---|---|---|
| dense q8_0 matvecs | 2.15 | 2.01 |
| q5_0 shared expert | 0.66 | 0.76 (its down fused with two adds) |
| routed experts | 1.41 | 1.28 |
| activation quantize (163 a token) | 0.48 | (none separate) |
| router logits, top-k, combine | 0.45 | 0.20 |
| norms | 0.44 | 0.30 |
| elementwise | 0.35 | 0.83 |

Per-op matvec times are near each other (Mamba in 40.4 / 38.6 us, out 20.5 / 18.6). Where the gap sits: the quantize,
the router, then the experts and norms.

**Dead end:** a Q8_0 decode matvec on the f32 activations themselves (no quantize; the block's int8 values as floats
against the rows) ran 10304 x 2688 40.2 -> 53.4 us and 2688 x 4096 20.6 -> 28.7. The extra activation reads cost more
than the 2.9 us quantize. Removed.

**Where it stands:** ~152-157 tok/s (CUDA 207-214, llama.cpp Vulkan 176).

**Next:** fold the quantize into what writes the activations (the RMS norm before a layer's matvecs; one quantize for
the shared and routed experts' common input, and for q/k/v). Fuse the router's logits and top-k. Bring the experts'
matvec to llama.cpp's 25 / 29 us.

### Run 64 - 2026-11-05 11:07 (desktop: RTX 3090)

**Question:** Run 63's largest decode item, 163 activation quantizes a token (0.48 ms).

**Probe (removed):** 22 % of quantizes re-quantized one of the last eight inputs (~36 a token: the shared and routed
experts' common input, attention's q/k/v).

**Changes:**
- A cache on the context of decode activations' int8 blocks (up to 8 rows), keyed by buffer, offset and value count.
  It holds both buffers, so the pool can't hand either out, and drops an entry when anything writes either one.
  Writes are: a dispatch binding the buffer writably (each pipeline reads its writable bindings off its SPIR-V's
  NonWritable decorations at creation), a fill, a copy, a host write. `INFERENCE_VULKAN_NO_QCACHE` turns it off.
  163 -> 128 quantizes a token.
- `rms_norm_q8`: a decode row's RMS norm (now a subgroup reduction) also writes its output's blocks, each block 8
  lanes of 4 values with clustered max and sum, and caches them. A first version (a thread a block, a 32-value loop)
  ran 10.0 us against the 6.9 + 3.0 it replaced; this one runs 7.2. 128 -> 75 a token.
- `gated_rmsnorm_q8` (Mamba's out-projection input, 3.9 us) and `relu2_q8` (the experts' down-projection inputs,
  2.2 us, contiguous decode-size runs) the same. 75 -> 6 a token (attention's output projection left).
- Tests: the scan's bits; a fill between two matvecs of one activation (removing the fill's invalidation fails
  it); each fused kernel's matvec bitwise against the same values quantized apart (a changed scale fails each).
  The tiny Nemotron-H engine tests pass on Vulkan (decode against one prefill, MTP greedy output).

**Result:** decode at 1024 tokens ~155 -> 165.6-168.9 tok/s (llama.cpp Vulkan 176, CUDA 207-214).

### Run 65 - 2026-11-05 11:13 (desktop: RTX 3090)

**Question:** Run 63's router (0.45 against llama.cpp's 0.20 ms a token) and expert matvecs (32 / 29 against 25 / 29 us).

- `matmul_f32_dot` (the router's logits, 128 x 2688 f32) at 256 threads with a subgroup reduction, where it had 64
  threads and a shared-memory tree: 7.1 -> 4.9-5.1 us. The tensor and router tests pass. Decode 165.8-169.2 tok/s,
  within noise of Run 64.
- `moe_router` reads 13.4-15.0 us in these profiles against Run 63's 9.5 with no change to it. The per-dispatch
  timestamps carry the launch and drain around each one, which shift with the neighbours, so small kernels are judged
  by decode wall time.
- Expert decode matvecs at 64 threads a workgroup (from 32): `matvec_bandwidth_at_decode` up 29.9-30.4 -> 32.0-32.2
  us, down 31.1-32.1 -> 33.3 (one run 291 us). Reverted.

**Where decode stands:** 5.92 ms a token (~168 tok/s) against llama.cpp Vulkan's 5.68 (176) and CUDA's ~4.7 (207-214),
from ~7.6 ms (131 tok/s) at Run 61. The rest of the gap to llama.cpp is spread a few us an op. CUDA's lead is its
graphs and fused kernels over a ~700-dispatch token.

### Run 66 - 2026-11-07 (laptop: Radeon 780M)

**Question:** speech on the iGPU. Parakeet TDT 0.6B v3 and Nemotron-3 Diarization, served together (`from-config`
with `vulkan = true`), over the first 10 minutes of a three-speaker meeting: Vulkan took as long as the CPU (ASR 71 s
against 70, diarization 31 against 19), the GPU ~40 % busy and the CPU under one core.

**Finding:** the CPU fallbacks, not the GPU. `perf` put 91 % of the CPU in `Buffer::read_into`: Parakeet's two
depthwise convs (256 groups) split a group a call, each of the 515 calls reading the whole 1.2 GB input back (~600 GB,
36 s of 75), the conv itself 2.6 s. The diarizer's `gelu_erf` had no kernel and round-tripped too (591 calls, ~10 s).
With both fixed the GPU's time is ~75 % f32 matmuls at ~1 TFLOPS (`matmul_f32_tiled`).

**Change:**
- A depthwise conv on Vulkan stays one call, as on the CPU whose kernel runs it; `gelu_erf` is a map op (an erfc
  polynomial, as GLSL has no erf, within 1.5e-7).
- `matmul_f32_cm`: the tiled product on matrix cores wherever the device has them (iGPUs too, as f32 has no int8 path
  to lose to), its inputs rounded to f16 into f32 accumulators: 128 x 128 tiles over 8 subgroups, 64-deep k steps
  loaded as vec4s where aligned and prefetched into registers during the products, b's shared tile following its unit
  stride, eight row tiles sweeping the columns together. At 7500 x {4096 x 1024, 1024 x 4096, 1024 x 1024}
  (`f32_matmul_throughput`): 0.99 / 1.11 / 0.93 -> 1.7-1.8 / 2.3-2.5 / 1.5-1.7 TFLOPS. The first cut (64 x 64 tiles,
  scalar loads) ran 0.5; grouping the row tiles took the large weight from 1.2 to 1.8.

**Tests:** `vulkan_tiled_matmuls_match_the_cpu` against the CPU over the same f16-rounded inputs, where the device
multiplies on matrix cores (a transposed weight and an n-contiguous b, unaligned and strided operands, whole tiles and
their edges); the f32 kernel fails it there, as does a prefetch that stops a step early. `gelu_erf` from -10 to 10.

**Result (10 minutes of audio):**

| | CPU | Vulkan before | depthwise + gelu_erf | + matrix cores |
|---|---|---|---|---|
| ASR | 68 s | 71 s | 38 s | 28.8 s |
| diarization | 19.6 s | 31 s | 21 s | 15.7 s |
| both, one request | 81 s | 77 s | 46 s | 34.4 s |

The transcript and every word's speaker match the CPU's f32 run. Lightning recipe A (KLD against BF16, 40 chunks of
512): 0.00894 with the kernel, 0.00886 without, top-1 96.26 / 96.16 %.

### Run 67 - 2026-11-07 (laptop: Radeon 780M)

**Question:** after Run 66, where do Parakeet's 28.8 s and the diarizer's go?

**Finding:** the encoder took 17.7 s of a 21 s transcription, the decode 2.7 s, the mel 0.2 s; the GPU sat idle ~7 s.
- Attention materialised its scores: a 512-query block's content and position scores (8 x 512 x 7500 and x 8011), a
  rel-shift, their sum and its softmax, ~0.7 GB of traffic a block over 360 blocks: `map_f32`, `rows_f32` and
  `copy_b32` ~7 s, their matmuls ~3.4 s.
- The subsampling convs still ran on the CPU through readbacks (~3 s idle), and `LayerNorm` had no Vulkan path (a
  CustomOp3, which had no Vulkan hook).
- The LSTM's gate weights were `(k, n)`: `matmul_f32_dot` read them 2560 floats apart, 733 us a step at ~18 GB/s.
- The diarizer's mel ran one frame at a time on one core, over every power bin of every filter.

**Change:**
- `flash_attn_relpos_cm`: full relative-position attention fused on matrix cores, one call a layer: each subgroup's
  16 rows score a 32-key tile and multiply their position queries against the 48 position rows the tile's pairs read
  (a contiguous span), taking each pair's diagonal entry; keys, values and positions load as matrices from padded f16
  tables (`convert_f16` with an output offset), so the subgroups run without workgroup barriers. The encoder takes it
  for unmasked full attention on Vulkan; chunked (streaming) attention keeps its blocks.
- `conv2d_f32`, a direct conv2d (any groups, stride, padding, dilation; Vulkan no longer splits grouped convs), and a
  pointwise conv as a matmul (its direct form re-read every channel: 450 ms a call against the matmul's ~25).
- `LayerNorm` as a row op (`E[x^2] - mean^2`, as the CPU's), through a new `CustomOp3::vulkan_fwd`.
- The LSTM keeps `[w_ih, w_hh, b]` a gate a row and multiplies by its transpose (733 -> 178 us a step); a step's
  token and duration argmaxes read back together.
- The mel: frames across threads, each filter over its nonzero span (the terms left out are exact zeros).

**Tests:** relative-position attention against its definition over f16-rounded inputs (a shifted diagonal or a
missing content term fails it); conv2d against the CPU, strided, padded, depthwise, grouped, dilated and over a
strided view (ignoring dilation fails it), the pointwise case against f16-rounded inputs; the Vulkan layer norm (one
without beta fails it).

**Result (10 minutes):**

| | Run 66 | now |
|---|---|---|
| ASR | 28.8 s | 14.9 s |
| diarization | 15.7 s | 4.1-4.9 s |
| both, one request | 34.4 s | 18.7 s |

The transcript and every word's speaker and start match the CPU's f32 run; 9 of the diarizer's 284 segments move a
10 ms frame at the 0.5 threshold. Lightning recipe A: KLD 0.00894, top-1 96.26 % (unchanged); 4096-token prefill
459.6 tok/s, decode 25.7. What is left of ASR: attention 5.4 s (~1.6 TFLOPS), the encoder's matmuls ~3.8 s, the
decode's 7000 sequential steps 2.7 s.

### Run 68 - 2026-11-08 (laptop: Radeon 780M)

**Question:** after Run 67's speed, the memory. Both models loaded hold 2.9 GB of GTT; over 10 minutes of audio a
transcription peaked at 11.8 GB (14.4 on a second run), transcription with diarization at 14.7, and 9.1 GB stayed
held after the requests.

**Finding (GTT sampled at 20 ms; the working set with the pool's idle cap set to 512 MB for the measurement):**
- The iGPU's stream had no bound on batches in flight (`max_in_flight` was set for discrete GPUs only), so the CPU
  recorded the encoder ahead of the GPU and every batch's temporaries stayed alive: +4.5 GB within 0.25 s of a
  request, before the GPU could have run it.
- The subsampling over 60,000 frames at once: its first conv's output alone is 2 GB.
- Chunked, the subsampling still held 4 GB (4096 frames) or 2.9 GB (1024): batches closed by dispatch count and
  multiply-adds, and a chunk's kernels are small on both, so a batch held several chunks' temporaries.
- Between requests the pool kept its idle buffers up to its 6 GiB cap: with Parakeet's and the diarizer's sizes
  both pooled, ~4.5 GB of host RAM held by an idle server.

**Change:**
- The in-flight bound (3 batches) on every device.
- A batch also submits once the buffers allocated since the last submit reach 256 MB (`BYTES_PER_SUBMIT`), so the
  bound covers bytes as well as work.
- The offline subsampling runs in 1024-frame chunks with an 8-frame halo each side (an output reads inputs within 7
  of eight times its index), its frames as the whole pass gives them.
- An idle engine frees an iGPU's pooled buffers (`Context::release_idle`), where CUDA reclaims its graph memory.

**Tests:** the chunked subsampling against the whole pass (without the halo it fails); the idle release empties a
unified pool (a release that keeps the buffers fails it).

**Result (10 minutes, transcription with diarization in one server):**

| | before | now |
|---|---|---|
| ASR peak (first / second run) | 11.8 / 14.4 GB | 6.0 / 5.9 GB |
| diarization peak | 10.2 GB | 4.5 GB |
| both, peak | 14.7 GB | 7.0 GB |
| held after the requests | 9.1 GB | 2.9 GB (the weights) |
| ASR / both | 14.0 / 18.1 s | 14.9-15.2 / 18.8 s |

The transcript and every word's speaker match the CPU's f32 run. Lightning recipe A at 4096 tokens: prefill
442-455 tok/s and decode 24.7-25.7 with the changes on or off (the spread of one setting across runs), its peak GTT
31.7 -> 28.6 GB.

### Run 69 - 2026-12-08 (desktop: RTX 3090)

**Question:** what the Khronos validation layer (1.4.313, GPU-assisted validation) finds in a Qwen4-35B-A3B prompt run
with a q4 cache (chasing #1172's heap corruption at exit).

**Runs:** the perplexity example with `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
VK_KHRONOS_VALIDATION_GPUAV_ENABLE=true` (`VALIDATE_CORE=false` for speed), `INFERENCE_VULKAN_LABELS=1` for the
dispatch's debug region, and shaders built with debug info (`GLSLC` pointed at a `glslc -g` wrapper) for the source
line.

**Findings:**
- Three pipelines declared more shared memory than the device allows: `paged_prefill_cm_h512` and its f16 and quantized
  builds, 57,856 bytes against the 3090's 49,152 (NVIDIA built them anyway). Fixed: the head-512 builds
  (`WIDE_ALIAS_KV`) stage V into K's memory once the scores are taken (41,216 bytes), one more barrier a tile.
  `print_pipeline_statistics` with `INFERENCE_VULKAN_STATS_SHADER=all` now lists every shader past the limit (none
  left) or failing to build.
- "Out of bounds" write in `hyper` (`hyper_main.glsl:121`, `o[i] = elem(i)`): a false report. Logging every hyper
  dispatch's output against the flagged VkBuffer: allocations of 32,768 bytes, writes of at most 8,192 floats; the
  layer's "8,192 bytes bound" is the size in floats (it resolves our `WHOLE_SIZE` push descriptors in elements).
- "Out of bounds" 2-byte reads by buffer device address in `cm2_q6_k.glsl:20` (`bl.block.d`): also not a real overrun.
  The Q6_K weights (8,192 rows of one 210-byte block) end exactly at their buffer, every tile's rows inside it, and the
  flagged thread's tile is mid-matrix; the buffers carry no device-address usage, so the layer cannot place the
  addresses NVIDIA's cm2 tensor loads compute (the first cm2 dispatch is the one reported, the duplicate limit hiding
  the rest).
- `vkDestroyDevice` with buffers alive: by design (`Context::shut_down` at exit, buffers leak when they drop after).

#1172 itself: the heap corruption shows only with a q4 cache (about 1 run in 3; 0 in 11 F16 runs) in the perplexity
example (glibc's allocator; the CLI uses mimalloc), at exit, in a driver compiler thread's malloc. That thread works
through every perplexity run (perf: ~16 s of CPU in libnvidia-gpucomp over a 30 s run) though the example creates its
278 pipelines at startup and none after, and a server never does (idle or serving). Delaying `shut_down` 5 s at exit
made it crash during the delay (the heap was already corrupt). glibc's debug allocator (MALLOC_CHECK_=3) hid it.

### Run 70 - 2026-12-10 22:01 (desktop: RTX 3090)

**Change:** IQ4_KS (ik_llama.cpp's row-scaled 4-bit type, the bulk of the 27B's recipe A) on Vulkan, in every family
IQ4_NL has (matvecs plain, GLU and their unrolled multi-row builds, the scalar, matrix-core and int8 matrix-core
prompt matmuls, the expert matvecs and matmuls, embedding). The file's rows lead with an f32 scale; at upload each
136-byte block takes a copy of it (140 bytes, 3% over the file), so every kernel's block addressing stands. The 32
table values are kvalues_iq4nl and the same plus 4 (no value carries out of its byte), so the unpack reads IQ4_NL's
shared pairs and adds 0x04040404 where the sub-block's scale byte has its low bit; its scale is d ((s & 254) - 127).
Expert stacks on the host (offload) are not taken yet.

**Tests:** `vulkan_raw_gguf_matmuls_match_the_dequantized_weight` (new; IQ4_KS, IQ4_XS, IQ4_NL at 1-33 tokens against
the CPU's dequantization with the activations rounded as the kernels take them: within 1e-6 of int8-rounded for the
matvecs, 2.5e-4 of f16-rounded for the prompt matmul); IQ4_KS added to the expert-stack and GLU-matvec tests. Break
probes: the +4 table half dropped reads 3.5e-2, a scale's low bit kept in it 9.8e-3, both failing (the first draft of
the test, by cosine, caught the first only at 0.99921 against 0.9995 and passed the second).

**Measured:** recipe A + DFlash 2 (q4k, 7 drafts), steady greedy 600 tokens, 8192 context: Vulkan 33.6 tok/s at a
22.2 GB peak (accept len ~3.1), CUDA 87.4 at 20.0 GB (len ~2.8), same binary. Greedy text leaves CUDA's after 80
characters; Qwen3-8B Q4_K_M, long supported on both, leaves it after 66, so that is the backends' rounding.

The unrolled multi-row matvecs (#1214) end to end, the same binary built with them off, alternated twice: on
34.6 / 33.3, off 33.9 / 33.8 tok/s, greedy text identical. Level: the 7-10% they save on 8-row matvecs is not where
this decode's time goes. The 2.6x gap to CUDA is the next question (a `VULKAN_KIT_PROFILE` run of a verify step).

### Run 71 - 2026-12-10 22:13 (desktop: RTX 3090)

**Question:** where recipe A's Vulkan DFlash decode (33 tok/s; CUDA 87) spends a step. `VULKAN_KIT_PROFILE=batches` and
`=1`, `scratchpad/vk/recipe_a.sh`, 600-token greedy decode, three 5 s windows each (both modes agree).

**Found:** in 5 s, the GPU is busy 3.7-3.8 s and idle 1.2 s; of the idle, ~1.0 s is ~63 gaps over 1 ms, about one per
verify step (~53 steps in 5 s at accept len 3.1), so ~17 ms of each ~94 ms step the GPU waits on the host. The busy
~72 ms a step alone is over twice CUDA's whole step (~32 ms at 87 tok/s, len 2.8). Top kernels (8-row verify):
```
glu_mat_vecs_multi_iq4_ks  m=17408 n=8 k=5120   264 us  (97.5 MB of gate+up: 369 GB/s, 40% of the 912 GB/s roofline)
mat_vecs_multi_iq4_ks      m=5120 n=8 k=17408   171 us  (48.7 MB: 285 GB/s)
mat_vecs_multi_iq4_ks      m=10240 n=8 k=5120   115 us  (28.7 MB: 249 GB/s)
mat_vecs_multi_q6_k        m=248320 n=8 k=5120  2.67 ms (lm_head, 1.04 GB: 390 GB/s)
matmul_f32_dot             b=1 m=8 n=1280 k=5120 234 us (an f32 weight, 26 MB: 112 GB/s)
```
The 8-row matvecs run at 30-40% of the read roofline (8-10 int8 TFLOPS): at 8 activation rows they are bound by
their arithmetic, not by the weights; the matvecs alone are ~2.7 s of the 3.8 busy.

**Next:** whether 8-row verifies go faster on the matrix-core int8 matmul (`mmq_cm`) than the matvec; what the host
does in the ~17 ms gap a step; the f32 `matmul_f32_dot` (the drafter's?).

### Run 72 - 2026-12-10 22:17 (desktop: RTX 3090)

**Question:** do a verify step's rows go faster through the prompt matmul than the multi-row matvec? Bench
`verify_rows_matvec_against_matmul` (ignored): the 27B's projection shapes, weights rotated past L2, 1/4/8 rows
through the matvec and 9 (the first the matmul takes).

**Found:** no. IQ4_KS 17408 x 5120: 1 row 90 us, 4 rows 143, 8 rows 216, 9 rows (`mul_mmc`) 434; 5120 x 17408: 96 /
176 / 278 / 678; 10240 x 5120: 59 / 94 / 144 / 245. Q8_0 the same way (9 rows on `mul_mm_cm2`: 421, 1283, 381 us
against 217, 281, 139 at 8). One row reads the weight at 59% of the 912 GB/s roofline (541 GB/s), 8 rows cost 2.4-2.9x
one. So the matmul is no way out; the question becomes why 8 rows cost 2.4x one row when the weight is read once.

**Next:** CUDA's time for the same verify kernels (nsys on the CUDA serve run) for a per-kernel gap.

### Run 73 - 2026-12-10 22:22 (desktop: RTX 3090)

**Question:** what CUDA's verify step runs for the same projections. `nsys profile -t cuda --cuda-graph-trace=node`,
20 s of the recipe A + DFlash 2 decode (87-88 tok/s under the trace), kernels grouped by name and grid.

**Found:** 19.4 s of kernels in the 20 s span (the GPU never waits on the host; Vulkan waits ~17 ms a step). The
verify projections run `mmvq_tc_iq4_ks_kernel`, our tensor-core matvec: weights regrouped at load into the
`mma.m16n8k32` A fragment's order, 16 weight rows by 8 activation rows a mma, int8. Per projection, 8 rows:
```
CUDA  mmvq_tc_iq4_ks grid 1088 (gate or up, 17408 x 5120)   73 us  (48.7 MB: 667 GB/s)
Vulkan glu_mat_vecs_multi_iq4_ks (gate and up together)     264 us  (97.5 MB: 369 GB/s) -> 1.8x per byte
CUDA  mmvq_tc_iq4_ks grid 160 (5120-row outputs)             46 us
Vulkan mat_vecs_multi_iq4_ks m=5120 k=17408                 171 us
CUDA  mmvq_tc_k (lm_head Q6_K)                             1.37 ms  vs Vulkan 2.67 ms
```
The kit's new `Device::cooperative_matrix_shapes` lists what Vulkan offers here: int8 16x8x32 (s8 x s8 + s32) is
there, the same shape as the CUDA mma, beside 16x16x32 int8 and f16 16x8x16 / 16x16x16.

**Implication:** the verify gap is the matvec's arithmetic, which CUDA moves onto the tensor cores. A Vulkan
tensor-core matvec is possible with KHR cooperative matrices, but unlike CUDA's mma the KHR fragments have no
element layout, so the per-row sub-block scales (one per 32 values) cannot be applied in registers after each k=32
int8 product: either through shared memory every step, or NV coopmat2's per-element functions (NVIDIA only), or f16
operands with the scales folded into the dequantized weight (16x8x16, f32 accumulate, half rate on GeForce).

### Run 74 - 2026-12-10 22:34 (desktop: RTX 3090)

**Change:** `mul_mvc_iq4_ks` (prototype, not wired): the verify matvec on matrix cores. A workgroup takes 16 weight
rows (A_TILES 16-row tiles a subgroup); its four subgroups split the row's blocks, each dequantizing BLOCKS blocks a
step to f16 in its own shared tile (scales folded in), then 16 x 8 x 16 f16 products into f32 against the 8
activation rows (f16), no workgroup barrier until the four sums are added. PREFETCH unpacks the next step's blocks
before the current step's products. Benches `matrix_core_verify_matvec` (against the int8 matvec at 8 rows, each
build checked against its output) and `matrix_core_verify_matvec_limiter` (the kit's diagnose with the kernel's
own work probes: `PROBE_NO_DEQUANT`, `PROBE_NO_PRODUCTS`).

**Found:** (us, 8 rows; int8 matvec / best mvc build; CUDA's mmvq_tc from Run 73 for the first two)
```
17408 x 5120   187 / 135 (2 blocks, 2 tiles)   CUDA 73
5120 x 17408   170 / 143 (2 blocks, 1 tile)    CUDA 46
10240 x 5120   109 /  74 (2 blocks, 2 tiles)
6144 x 5120     75 /  52 (2 blocks, 1 tile)
```
Outputs within 4-5e-3 of the int8 matvec's (relative to the largest; f16 activations against int8). Prefetching one
step ahead: within noise. 4 tiles, or 4 blocks with 2+, slower everywhere. Limiter (2 and 4 blocks, 1 tile): at
36-37% of the read roofline; no weights -46..-56%, no activations -23..-28%, no decode -5..-12%, no products -15..-30%.
The activations cost a quarter because every 16-row workgroup reloads all eight activation rows from L2 (1088
workgroups: as many bytes as the weight); sharing one load over 2 tiles helps the tall shapes and loses on the short
ones, where fewer and larger workgroups leave the SMs short of warps.

**Implication:** 20-30% off the verify matvecs, still ~1.9x (gate/up) to 3x (down) CUDA's. The KHR path pays for
staging through shared memory (A from the dequantized tile, B from L2 each step) what CUDA's register fragments
avoid. Candidates: activations staged once a workgroup in shared memory, the step's weights loaded by the whole
workgroup with one barrier a step (fewer, wider loads), or NV coopmat2's decode-in-load (NVIDIA only).

### Run 75 - 2026-12-10 22:52 (desktop: RTX 3090)

**Change:** `mul_mvc_*` wired for IQ4_KS: plain and GLU builds (the GLU's two tiles a subgroup are the same 16 output
rows' gate and up, read through the type's code by `wsel`, so one activation load feeds both), defaults 2 blocks a
step, 2 tiles, 8 subgroups, the next step's blocks in registers. `mat_vec` and the GLU matvec take it from
`MVC_MIN_ROWS` (6) to 8 activation rows; the activations go to f16 in the scratch (sized for 8 rows), rows past the
count read but their outputs dropped. `vulkan_raw_gguf_matmuls_match_the_dequantized_weight` holds each batch to the
bar of the kernel it takes (int8 1e-5, f16 1e-3). Break probes: one 16-value slice of the products skipped fails the
raw test (0.60); both GLU tiles read from the gate fails the GLU test (59828 of 31925). The GLU test alone passed
the first (it compares against projections running the same kernel).

**Measured:** kernels under `VULKAN_KIT_PROFILE`, us, int8 multi-row matvec / mvc:
```
rows        5            6            7            8
17408x5120  148 / 134    156 / 130    166 / 128    179 / 127
5120x17408  130 / 136    144 / 134    153 / 131    167 / 132
```
The mvc's time barely moves with the rows: bound by its weight staging, not its products. Through the whole route
(upload, conversion or quantize, kernel): GLU 17408 x 5120 at 8 rows 295 -> 278 us (-6%: the int8 GLU already shares
its activation reads between gate and up); 6144 x 5120 at 8 rows 127 -> 142 (+12%: 192 workgroups of 32 rows).
End to end, recipe A + DFlash 2, alternated twice: mvc 33.6 / 34.0, before 33.0 / 32.6 tok/s (+3%); mean accept
len 2.76 / 2.98 over the logger's windows (greedy text now leaves the int8 build's after 80 characters, and opens as
CUDA's did in Run 70).

**Implication:** the KHR f16 path tops out near 130 us for a 48.7 MB projection (375 GB/s), against CUDA's 73
(mma fragments from registers, no staging). Worth ~4 ms of a ~94 ms step. The host gap (~17 ms a step, Run 71) is
larger and vendor-neutral; NV coopmat2 (decode in the load) is the remaining NVIDIA-side route for these kernels.

Shipped gated to the shapes it won: 6-8 rows and weights of at least `MVC_MIN_VALUES` (40 Mi values; 10240 x 5120 won,
6144 x 5120 lost). The tests' small weights no longer reach it, so the raw test gained an 8193 x 5120 IQ4_KS case
(5, 6, 8 rows) and `vulkan_matrix_core_glu_matvec_matches_its_projections` covers the GLU build at that size; the two
break probes above, rerun, fail exactly those tests.

### Run 76 - 2026-12-10 23:07 (desktop: RTX 3090)

**Question:** what the host does in the ~17 ms a step the GPU waits (Run 71). `perf record -F 999 -p <server>` for 15 s
of the recipe A + DFlash 2 decode on Vulkan, by thread, library and symbol.

**Found:** samples by thread and library: our thread 21.8% in our code, 23.6% in `libnvidia-gpucomp` (the driver's
shader compiler), 4.5% `libnvidia-glcore`; the driver's `[vkrt] Analysis` thread 46% (libc, vdso, glcore). Our
code's top symbol, 14.5% of all samples: `select_nth_unstable_by` in `inference_drafters::dflash::topk_rows`.
On Vulkan it read each draft row's whole vocabulary (248K floats) to the host and partially sorted it (CUDA has a
device top-k there). The Vulkan backend's `ranked_top_k` (the device's sorted top-128, CUDA's packed layout) now
serves it: `vulkan_topk_rows_match_the_cpu` (break probe: ids read a slot off fails), `inference-drafters` gains a
`vulkan` feature and joins `--vulkan`'s packages.

**Measured:** alternated twice: 46.5 / 45.8 against 32.5 / 32.2 tok/s (+42%), mean accept len 3.04 / 2.77.

Greedy text: plain decode is identical across these builds; speculative decode left it after 80 characters before
the verify matvec (Run 75), matched it for all 893 with it, and leaves it after 348 with the device top-k (its
sorted candidates draft differently). No Vulkan build keeps speculative greedy equal to plain greedy: which kernels
a verify's rows take moves with the drafts. Open, separately.

**Next:** profile again; the driver's compiler time on our thread (23.6%) during steady decode is the next lead.

### Run 77 - 2026-12-10 23:58 (desktop: RTX 3090)

**Question:** why `vulkan_raw_gguf_matmuls_match_the_dequantized_weight` failed in two of six full `--vulkan` runs
(IQ4_NL batch 1, then batch 8), passing alone.

**Found:** four copies at a time reproduce it: 1 of 24 on this branch, 5 of 48 at #1215's merge (d885af021). The
test came in with #1215, so it predates today's kernels. It fails IQ4_NL, IQ4_XS and IQ4_KS alike, at batches 1 to 8,
always with errors near 5e-4 against the int8-rounded product and 5e-3 against the f16 one.

Printing the bad outputs showed one activation row's outputs, all or most of them, off by about 1e-4 of their value
(57 of 504 = row 4 of 63; 60 of 315; about 5000 of 8193 on the large shape): one activation value rounding to the
other int8 neighbour. `quantize_q8_1` rounds `x * (1 / d)`; the test rounded `x / d` from unseeded `randn`.

Dead ends:
- Sync validation (the system Khronos layer, older than our extensions) reported no hazard on a failing run.
- Filling the IQ4 table in the short-row matvec (`SHORT_ROWS` skips `type_shared_init`) changed nothing: only
  Q6_K takes that path.
- Matching the reference to `x * (1 / d)` still failed 16 of 120: NVIDIA's `1.0 / d` is an approximate
  reciprocal, so the last bit near a half cannot be mirrored on the host.

**Fix (the test):** activations are whole multiples of a power-of-two block scale with a +-127 in every block, so
int8 blocks and f16 both hold them exactly and one exact product is the reference. The per-kernel bars stay: int8 1e-5,
f16 1e-3. Results: 0 failures in 120 four-way runs; a break probe (one IQ4_NL table entry 53 -> 54) fails at once
(4e-3).

Run 75's "batch 2 at 2.5e-4 after wiring mvc" was most likely this flake, not the kernel route: batch 2 never takes
the matrix-core matvec, and its bar did not change.

**Open:** one full run aborted with `malloc(): unsorted double linked list corrupted` in
`qwen4exp_text_tiny::flash_next_vulkan_kv_on_host_decodes_as_in_vram`. Since then:
- 88 isolated runs did not reproduce it, 64 of them eight at a time with `MALLOC_CHECK_=3 MALLOC_PERTURB_=165`.
- Six more full runs did not reproduce it either.

That is 1 of 12 full runs today. Still unexplained: the host-K/V path has had use-after-frees before (#1190, #1192).

### Run 78 - 2026-12-11 00:04 (desktop: RTX 3090)

**Question:** whether NV_cooperative_matrix2's decode-in-load (the dense prompt matmul `mul_mm_cm2_iq4_xs`, built
narrow) beats the f16 verify matvec (Run 75) at 8 tokens. IQ4_XS has IQ4_KS's 4.25 bits per weight, so its
decoder stood in for one that does not exist yet.

**Ran:** `cargo test -p inference-vulkan --features vulkan --lib -- --ignored kernels::tests::cm2_verify_matmul_widths`
(weights rotated past L2, 5 alternated rounds). New defines `WIDTH`, `TILE_ROWS` and `K_STEP` (default 128/128/64),
built through the kit's new `compile_for(.., Target::Vulkan13)`; cm2 needs SPIR-V 1.6, and the kit compiled only for
Vulkan 1.2.

**Found:** as built (K step 64), at width 16 / 8 with 128 rows a group:
- 17408 x 5120: 203 / 178 us.
- 5120 x 17408: 521 / 421 us.
- 10240 x 5120: 165 / 138 us.

Smaller row tiles barely moved it. The K step is the limiter: each superblock's scales cost two barriers, and a 64-value
step loads one superblock in four.

Width 8, 32-64 rows, K step 256 against the verify matvec (and CUDA):

| shape | cm2 | verify matvec | CUDA |
|---|---|---|---|
| 17408 x 5120 | 137 us | 127 us | 73 us |
| 5120 x 17408 | 160 us | 132 us | 46 us |
| 10240 x 5120 | 76 us | 87 us | - |

f16 sums change nothing. A K step past 256 would need a superblock's scales per step.

**Implies:** not a verify route. It wins only the third shape (about 0.6% end to end). Both Vulkan routes top out
near 350-375 GB/s, against CUDA's 650 with int8 mma fed from registers, which KHR coopmat's opaque fragments rule out
and cm2's decode does not reach.

Lead: the prompt matmul runs this same kernel at a K step of 64, the limiter here. Prefill at K 256 is worth timing.

### Run 79 - 2026-12-11 00:21 (desktop: RTX 3090)

**Question:** Run 78's lead: whether the cm2 prompt matmul gains from a longer K step, as the verify builds did.

**Ran:** `kernels::tests::cm2_prompt_matmul_k_steps` (512 tokens; width 128, 128 rows a tile; K step 64 / 128 / 256).
The bench is shared with the verify widths as `cm2_builds_at`.

**Found:**

| shape | K 64 | K 128 | K 256 |
|---|---|---|---|
| 17408 x 5120 | 1579 us, 57.8 TFLOPS | 1827 us | 6204 us |
| 5120 x 17408 | 1301 us, 70.1 TFLOPS | 1847 us | 5832 us |
| 10240 x 5120 | 805 us, 66.7 TFLOPS | 1059 us | 3602 us |

At 128 tokens a tile the K step of 64 already runs near the card's f16 tensor rate with f32 sums (about 71 TFLOPS). A
longer step only adds register and shared memory pressure: 256 runs at 15 TFLOPS.

**Implies:** a dead end. The scale-load overhead that bound the narrow builds is hidden by a full tile's products.
Prefill keeps K 64.

### Run 80 - 2026-12-11 05:11 (desktop: RTX 3090)

**Question:** speculative greedy text leaves plain greedy text on Vulkan (Run 76). Is that a Vulkan defect, or does
CUDA do the same?

**Command:** same binary (#1216's build), recipe A at 8192 context, the lighthouse prompt, 400 greedy tokens; plain
`serve`, then `--mtp-model` DFlash 2 (q4k, 7 drafts), on each backend. Then plain `serve` with `logprobs: 2` over 120
tokens, reading the top-2 gap at the first differing character.

**Found:** first differing character of the texts:

| pair | differs at |
|---|---|
| CUDA plain / CUDA speculative | 230 |
| Vulkan plain / Vulkan speculative | 348 |
| CUDA plain / Vulkan plain | 375 |

Both speculative divergences sit on near-ties of the plain logits:
- CUDA, token 49: " perhaps" -1.2191 against " the" -1.2296, gap 0.0105 (the second smallest of 120 tokens).
- Vulkan, token 72: " a" -0.8697 against " protagonist" -0.8707, gap 0.0010 (the smallest of 120).

**Implies:** not a Vulkan defect. Neither backend keeps speculative greedy equal to plain greedy on a real model:
verify rows run batched kernels (CUDA's batched MMQ, Vulkan's verify matvec) whose sums round differently from the
one-row decode kernels, and the first near-tie flips. Vulkan's verify rows drift less than CUDA's here: they held
through a 0.0105 tie and broke on a 0.0010 one. Keeping the two equal means batch-invariant kernels, which gives up the
batched kernels that speculation is for. The tiny-model tests keep their short-context rows bitwise equal, and that
stays the contract. No kit batch-consistency check is needed for this: the verify kernels are already tested against
the CPU, row by row.

### Run 81 - 2026-12-11 05:29 (desktop: RTX 3090)

**Question:** `matmul_f32_dot` at m=8 n=1280 k=5120 (an f32 weight, 26 MB) took 234 us a verify step at 112 GB/s
(Run 76's profile). Is it the weight read?

**Found in the code:** a workgroup an output element, ordered column first, so each of a column's 8 rows read the
column's 20 KB again from far-apart workgroups: ~210 MB of reads for 26 MB of weight.

**Change:** a workgroup takes up to 8 rows of one column (`DOT_ROWS`), reading each weight element once; each row
sums in the order a one-row product does, so results are bitwise unchanged. The same main serves the bf16 and f16
builds. `vulkan_dot_matmul_rows_match_their_one_row_products` checks every row bitwise against its one-row product
(and the CPU) across a block's edge, batched, for each dtype; break probe: rows past the first summing their subgroup
sums in reverse fails it (F32 2x3x5x700 row 1).

**Measured:** `VULKAN_KIT_PROFILE=1`, recipe A + DFlash 2: 234.2 -> 60.5 us each (436 GB/s). Steady 600 tokens,
alternated: before 45.9 / 45.7, after 49.5 / 48.2 tok/s (+6%). Greedy text identical to the build before.

Profile oddity left for later: `m=8 n=96 k=5120` reads 0.1-0.2 us each (was 4.7), 39-77 "TFLOPS"; it never waits, so
its time stamps probably overlap its neighbours'.

### Run 82 - 2026-12-11 05:52 (desktop: RTX 3090)

**Question:** the Q6_K output layer (248320 x 5120, 1.04 GB) takes 2750 us at the verify's 8 rows and 2520 us at the
drafter's 7, where one row reads it in 1194 us (872 GB/s). CUDA's tensor-core `mmvq_tc_k_kernel` takes 1372 us at
8 rows (Run 76's trace). Can Vulkan close it?

**Try 1, the matrix-core verify matvec (`mul_mvc`, Run 75) for Q6_K:** a stub over `q6_k_int8.glsl` (its unpack's
split halves are mvc's `dequantize` coefficients as they are), checked by Q6_K cases in
`vulkan_raw_gguf_matmuls_match_the_dequantized_weight` (break probe: `PROBE_NO_W` fails it). Measured: 3040-3060 us
at 7 and 8 rows, slower than the int8 kernel; e2e 43.0 / 43.5 against 48.9 / 48.4 tok/s. Staging Q6_K's 6-bit values
as f16 tiles costs more than IQ4_KS's 4-bit ones. Not kept.

**Try 2, more weight rows a workgroup in the int8 multi-row matvec:** it took 2 weight rows a 32-thread workgroup, so
each workgroup read all 8 activation rows' int8 blocks (~51 KB at k=5120) for 2 weight rows: ~6 GB of cache reads
for 1 GB of weight at the vocab. New ignored bench `multi_mat_vec_rows_compare`, 2 against 4 rows (outputs bitwise
equal), at recipe A + DFlash 2's verify shapes:

| shape (type, x rows) | 2 rows | 4 rows |
|---|---|---|
| 248320 x 5120 (Q6_K, 8) | 2755 us | 2072 us |
| 5120 x 6144 (IQ4_KS, 8) | 73.4 | 53.8 |
| 17408 x 5120 (IQ4_KS, 4) | 137.9 | 123.3 |
| 6144 x 5120 (IQ4_KS, 8) | 86.0 | 83.2 |
| 1024 x 5120 (IQ4_KS, 8) | 18.0 | 25.6 |
| 17408 x 5120 (Q4_K, 5) | 119.8 | 115.3 |
| 34816 x 5120 (Q8_0 long build, 8) | 359.7 | 374.9 |
| 5120 x 17408 (Q8_0 long build, 8) | 165.3 | 171.7 |

(Earlier at 17408 x 5120: Q6_K 3/5/8 rows -1/-12/-19%, IQ4_XS -8/-14/-18%; 8 rows a workgroup loses past the
vocab.) A small matrix's 4-row workgroups leave the device part idle; the 64-thread long builds gain nothing.

**Change:** the plain multi-row builds take their weight rows as a specialization constant (one SPIR-V module, a 2-
and a 4-row pipeline each); 4 rows from 4096 weight rows (`MATVEC_WIDE_MIN_ROWS`), 2 below and in the GLU and long
builds. The raw GGUF test's 8193 x 5120 Q6_K at 5-8 rows runs the wide path; break probe: the wide Q6_K pipeline
built at 2 rows (its grid still for 4) fails it.

**Measured (recipe A + DFlash 2, steady 600 tokens):** profile, vocab 2750 -> 2040 us (8 rows), 2520 -> 1906 (7);
IQ4_KS 1024 rows stays at ~4.5 us. Alternated four pairs: 51.0 / 48.4 / 50.1 / 48.4 against 48.7 / 48.4 / 48.4 /
47.7 tok/s (means 49.5 / 48.3, +2.5%); greedy text identical. A first all-4-rows build profiled 1024 x 5120 at 12 us
(from 4) and 6144 x 5120 at 68.5 (from 62): the threshold keeps those at 2.

**Next:** the vocab at 8 rows is still 1.5x CUDA's 1372 us, now about 500 GB/s.

### Run 83 - 2026-12-11 06:41 (desktop: RTX 3090)

**Question:** would an int8 tensor-core kernel close the 8-row Q6_K vocab gap (2040 us against CUDA's 1372)?

**Before building it:** the 3090's int8 cooperative-matrix shapes are 16x8x32 and 16x16x32 only (kit
`cooperative_matrix_shapes`), while Q6_K's scale changes every 16 values; and each 16-value step's 16 x 8 int32 tile
needs a per-row, per-token scale, which KHR's opaque fragments only take through shared memory (cm2 through a
per-element callback). At 8 tokens that scaling is about as much work as the dp4a dots it replaces; CUDA's kernel has
int8 MMA at k=16 and scales its accumulator registers directly. So first: where does the int8 kernel's time go?

**Change:** the multi-row int8 matvec honours the kit's probes (`PROBE_NO_W` through `W16`, `PROBE_NO_X` through
`XQ`/`XS`, `PROBE_NO_Y` on the write); new ignored bench `diagnose_multi_mat_vec` at 4 weight rows a workgroup.

**Found (GPU to itself):**

| shape, 8 rows | time | read share | no weights | no activations | no writes |
|---|---|---|---|---|---|
| Q6_K 248320 x 5120 | 1992 us | 58% | -46% | -32% | +1% |
| IQ4_KS 5120 x 6144 | 50.0 us | 38% | -17% | -20% | -1% |

Verdicts: the vocab is latency-bound on weight reads, the IQ4_KS shape on activation reads. Q6_K's unpack reads 32
values as 35 16-bit loads (its 210-byte blocks are 2-byte aligned), and every block's high-bit bytes are read by 4
threads and its low nibbles by 2.

**Implies:** a tensor-core kernel attacks only the activation third, and pays its scaling against it: not built.
The larger lever is the Q6_K weight reads: wider loads need 4-byte-aligned blocks (212 bytes, padded at upload as
IQ4_KS's are transformed), which every Q6_K kernel's addressing would follow.

## Run 84 - 2026-12-11 07:33

**Question:** Run 83 found the 8-row Q6_K vocab matvec (248320 x 5120, 2040 us against CUDA's 1372) bound on its
weight reads, 35 16-bit loads per 32 values. Do 32-bit word reads, or more warps resident, close the gap? And does
an int8 tensor-core path at Ampere's native K = 16 exist on this driver (kit Run 19)?

**Tried** (`multi_mat_vec_rows_compare` with extra builds, RTX 3090, VULKAN_KIT_STATISTICS=1):
- `WIDE_LOADS`: the Q6_K unpack reads ql and qh as nine aligned 32-bit words, shifted by the block's half-word
  offset (a select, no divergence), in place of 16 16-bit loads each.
- `ROW_SUBGROUPS`: 2, 4 or 8 independent subgroups a workgroup, each on 4 rows of its own and writing its sums
  straight out (no shared reduction), so the SM's workgroup cap stops limiting resident warps.

| build | Q6_K 248320 x 5120, 8 rows | registers |
|---|---|---|
| 2 rows | 2765 us | 92 |
| 4 rows (shipped) | 2078 us | 126 |
| 4 rows, wide loads | 2135 us | 124 |
| 4 rows x 2 subgroups | 2463 us | |
| 4 rows x 4 subgroups | 2467 us | |
| 4 rows x 8 subgroups | 2517 us | |

Subgroups a workgroup also lost on IQ4_KS (1024 x 5120: 28.6 -> 30.2-32.8 us; 5120 x 6144: 50.5 -> 52.2 us),
Q4_K and the 64-thread Q8_0 build (which they also break: error 1.5e-7, so they don't fit that build as written).

Kit Run 19: int8 cooperative matrices at K = 16 (16x8x16, 16x16x16) build on driver 620.70.10 but compute zeros;
cooperative matrix 2's flexible sizes keep int8 at K = 32.

**Implies:** the wide reads cost as much as the 16-bit ones did. The load count was not the bound: the 16-bit loads
coalesce across lanes into the same transactions, and the extra shift work offsets the fewer instructions. More resident
warps per SM did not help either, so the kernel is not starved of warps. What separates it from CUDA's
`mmvq_tc_k_kernel` is the arithmetic per byte (one MMA covers 16 rows x 8 columns, where we do dp4a per row per
column), and the K = 16 int8 MMA that does it is out of reach on this driver. A K = 32 cooperative-matrix version
would need two Q6_K sub-blocks (each with its own scale) per MMA, so the scales cannot be applied after the multiply.
Code reverted (patch kept outside the repo). The Q6_K vocab stays at the shipped 4-row build.

## Run 85 - 2026-12-11 08:41

**Question:** the IQ4_KS verify matvecs (`mul_mvc_*`, 8 rows) are 65% of recipe A's GPU time on Vulkan and run near
375 GB/s, against CUDA's `mmvq_tc_iq4_ks_kernel` at 73 us per 17408 x 5120 projection (gate and up separately;
~65 us for the down projection, from the Run 73 nsys trace: grid 1088 is 17408 rows at 1 group a block, grid 160 is
5120 rows at 2 groups, shared between ffn_down, ssm_out and attn_output). What bounds ours?

**Probes** (`matrix_core_verify_matvec_limiter`, 1 tile, 4 subgroups; us at 2 blocks a step, 17408 x 5120 /
5120 x 17408). A probe that runs the same code with one change, so each line is that change's effect:
```
as shipped                                    146 / 147
weights from their indices (no loads)          67 /  64   (-55%)
loads two steps ahead (AHEAD2)                148 / 156   (no change)
the table lookups skipped (PROBE_NO_TABLE)    129 / 129   (-12%)
byte -> f16 pair table, K permuted to match   142 / 142   (-3..-6%)
superblocks in [superblock][row] order        128 / 127   (-13%)
16-row tiles, a lane's 16 bytes in one load    98 /  98   (-33..-35%)
```
Deeper prefetch did nothing and the decode savings were small; the load pattern was the bound. Each lane read its own
row (2.7 KB apart), a 140-byte uploaded superblock left every other one's nibbles 8-byte aligned (four 4-byte or
eight 2-byte loads for 16 bytes), so a warp's load touched ~16 cache lines and the L1 handled it a line at a time.
The probe patches are kept outside the repo (scratchpad `mvc_probes_pairs_ahead.patch`).

**Change:** IQ4_KS uploads in 16-row groups (`iq4_ks_groups`, rows padded to 16): the group's 16 f32 row scales, then
per 32-value block the 16 rows' scale bytes and their 16 nibble bytes each. Same bytes as the file (the upload no
longer copies the row scale into every 256-value block: 140 -> 136 bytes per block, -2.9%). Every IQ4_KS kernel reads
through one `unpack` (TYPE_UNPACK in `block_at.glsl`), now a 16-byte load per block. `BlockType::matrix_bytes`
replaces `rows * cols / block_values * block_bytes` where weights are sized (MoE expert strides included).

That cost the single-row GLU matvec (gate and up, 2 rows a workgroup) 138 -> 213 us: it read through `W16_SELECT`'s
2-byte loads, now eight a block on lines 272 bytes apart. The GLU matvec now takes `W2_WIDE` (16-byte reads of either
weight, as the MoE and verify kernels already did): 148 us, and `W16_SELECT` is gone. Its other types gain the same
wide reads. Wide reads honour the kit's `PROBE_NO_W`.

**Measured** (RTX 3090; recipe A builds both `cuda,vulkan`, alternated, steady greedy decode):

| | before | after |
|---|---|---|
| recipe A + DFlash 2 (7 drafts) | 48.8 / 48.3 tok/s | 59.5 / 59.4 tok/s (+22%) |
| recipe A plain | 36.4 / 36.1 | 36.1 / 35.9 (level) |
| Qwen3-8B Q4_K_M plain (GLU wide reads) | 104.9 / 108.5 | 111.5 / 111.7 (+4.6%) |
| recipe A peak VRAM | 22.14 GB | 21.80 GB |

Greedy text identical in all three; recipe A's 200-token logprobs bitwise identical. Kernels (us each):

| | before | after | CUDA |
|---|---|---|---|
| mvc GLU 17408 x 5120, 8 rows | 265 | 198 | 146 (gate + up) |
| mvc 5120 x 17408, 8 rows | 150 | 100 | ~65 |
| mvc 10240 x 5120, 8 rows | 90 | 64 | |
| mvc 12288 x 5120, 8 rows | 125 | 84 | |
| GLU 17408 x 5120, 1 row | 138 | 148 | |
| 5120 x 17408, 1 row | 88 | 85 | |
| 6144 x 5120, 1 row | 34.6 | 28.9 | |

Break probes: each row's scale read from the next row in its group fails the raw GGUF matmul and MoE block tests; the
GLU's second weight read wide from the first fails the three GLU/split-stack tests.

**Found along the way:** a `vulkan`-only CLI build decodes recipe A differently from a `cuda,vulkan` one (logprobs
apart from the first decode token, ~0.03): with `cuda` compiled in, `using_flash_attn()` is true and the Vulkan path
takes a different attention route. Same kernels otherwise; A/B builds must share features.

Qwen4-35B R4 (IQ4_KS gate/up experts) still does not load on Vulkan with experts offloaded ("an expert stack of Iq4Ks
... cannot be written an expert at a time"), before and after. With the grouped layout an expert is a whole number
of groups, so writing one at a time is now a copy: next.

## Run 86 - 2026-12-11 09:04

**Question:** with IQ4_KS in 16-row groups (Run 85), an expert is a whole number of groups. Can IQ4_KS (and MXFP4,
the other type converted on upload) expert stacks now live in host memory with a VRAM cache, so Qwen4-35B R4
(IQ4_KS gate/up experts) loads on Vulkan?

**Change:** host stacks take the same conversion as VRAM uploads (`uploaded_blocks`: MXFP4 widened, IQ4_KS grouped),
and an expert's bytes are `BlockType::matrix_bytes` for every type, so `expert_block_bytes` no longer refuses
MXFP4 and IQ4_KS. MXFP4 gains its split expert matvec (`moe_mat_vecs_split_mxfp4`), so `moe_mat_vecs_split` covers
every type. `vulkan_split_expert_matvecs_read_both_stacks` now takes file-layout bytes for every kind and includes
MXFP4 and IQ4_KS (their scales set near 1, where random bytes made them vanish).

**Measured:** Qwen4-35B R4 on Vulkan (RTX 3090, 8K context, the default plan: 240 of 256 experts a layer cached, q3
KV) loads and decodes plain greedy at 109.0 tok/s, text coherent; before, it failed at load ("an expert stack of Iq4Ks
rows of 2048 cannot be written an expert at a time"). CUDA fits all its experts resident at the same context (127.2
tok/s), so the two are not like for like.

## Run 87 - 2026-12-11 10:40

**Question:** can Vulkan run NVFP4 weights, as llama.cpp's 36-byte blocks (four UE4M3 sub-block scales and 32
nibble bytes per 64 values), the form `nvfp4::gguf_blocks` already converts ModelOpt checkpoints to for sm < 100 CUDA?

**Kernels:** `nvfp4_int8.glsl` reads a 32-value block as two 16-value sub-blocks with their own scales
(`SPLIT_HALVES`, as Q6_K), values through the FP4 table now shared with MXFP4 (`fp4_table.glsl`). Builds: the
IQ4_NL set minus the int8 matrix-core prompt matmuls, which take one scale a block. Registering it found
`BLOCK_TYPES` pinned to IQ4_KS as the last variant: the flat pipeline list shifted by one and a dispatch bound
`convert_f16`'s two buffers to a three-binding pipeline. It now names NVFP4, and the three per-type arrays it sizes are
typed by it, so a missing entry fails to compile.

**Tests:** NVFP4 joins `vulkan_raw_gguf_matmuls_match_the_dequantized_weight` (1-8 token matvecs, 33-token matrix-core
matmul; scales now reach E4M3 subnormals), `vulkan_gguf_block_weights_match_their_dequantized_rows` (expert matvec and
prompt matmul) and `vulkan_raw_gguf_iq_weights_match_the_cpu` (rows at ids), and the split expert stack test. Break
probes: swapped sub-block scales fail all three, swapped nibble halves all three, subnormals read as normals only the
ops test (the expert tests' scales are all normal).

**End to end (Qwen3.8-27B-NVFP4-QAD, ModelOpt MIXED_PRECISION: NVFP4 MLPs and lm_head, FP8 attention):**
- auto dtype is F32 on Vulkan, so the bf16 embedding loads as f32: 5.09 GB, past the 4 GB buffer limit ("a buffer of
  5085593600 bytes"). `--dtype bf16` loads it.
- requests failed with "NVFP4 accelerator inference requires CUDA 13.3 and the cutile feature": gate/up load through
  `load_packed_weights`, which merges them into a ModelOpt `Nvfp4Layer` that only cutile runs. The same path refuses the
  checkpoint at load on this 3090's CUDA build ("NVFP4 CUDA inference requires the cuda and cutile features"). Now
  packing is skipped wherever NVFP4 reads as GGUF blocks, and each projection loads through `linear_b`; Vulkan refuses
  an unconverted ModelOpt layer at load, as Metal does.
- the automatic map put 12-13 of 64 layers on the CPU (ModelOpt's pack factor is 1), where NVFP4 takes the reference
  path: both CUDA and Vulkan runs timed out at 30 minutes. With `-n 0:64` Vulkan held 22.5 GB of a 18.5 GiB checkpoint
  and had no room for the KV cache: without cutile, a per-tensor FP8 layer keeps only its weight dequantized to bf16,
  doubling the 2.9 GiB of FP8 attention. On Vulkan an FP8 checkpoint linear is now requantized once to Q8_0 blocks.
- with Q8_0 attention it loads at `-n 0:64` but leaves no room for a 512 MB KV cache: the vision tower (0.86 GiB bf16)
  is held as f32, and `--dtype bf16` is no way around it (Vulkan's attention takes f32 activations: "a Vulkan kernel
  takes contiguous F32, got BF16"; nor does its KV cache take BF16). The embedding now loads as f16 on Vulkan when its
  f32 table would pass 1 GiB (two tiny-model "scores as on the CPU" tests moved by 2e-3 when every table went f16;
  no var builder reports a tensor's stored dtype to gate on bf16 storage instead).
- text-only (`-a qwen3_5`, no vision tower), all 64 layers on the 3090, plain greedy: **Vulkan 32.4 tok/s, CUDA 39.4
  tok/s** (82%), both coherent; CUDA loads the checkpoint now that packing is skipped (before: refused at load).
- `vulkan_fp8_checkpoint_linears_run_as_q8_0`: an FP8 checkpoint linear on Vulkan is `gguf-raw` and matches the FP8
  layer on the CPU within 0.2% of the peak output (tolerance 1%); a 5% scale slip in the requantization fails it.
- `--vulkan` 125/125, `--lint` clean, `--cuda` filtered to nvfp4/packed/modelopt/fp8 223/223.

Left: the automatic map still sizes ModelOpt checkpoints at a pack factor of 1 (needs `-n`); the multimodal load's
f32 vision tower; gate/up run as two scaled matvecs (the fused GLU kernels refuse scaled weights); NVFP4 expert
stacks (ModelOpt `load_stacked`) stay CUDA-only.

## Run 88 - 2026-12-11 13:20

**Question:** why does the automatic map put layers of the ModelOpt NVFP4 27B on the CPU (Run 87 needed `-n 0:64`)?

Not the pack factor: the map sizes this checkpoint from its tensor inventory (`checkpoint_device_map_sizes`). Its
debug line (`RUST_LOG=inference_core=debug`, `-a qwen3_5`, 8192 context) read 25,748 MiB on CUDA (layers 60-63 on the
CPU) and 35,212 MiB on Vulkan (layers 31-63 on the CPU). A breakdown of the safetensors by tensor kind
(`vk/st_breakdown.py`) reproduces both totals to the MiB from four miscounts:
```
                                stored    counted CUDA/Vulkan    loaded CUDA/Vulkan
NVFP4 values (U8)               10,862    10,862 / 10,862        10,862 / 10,862
NVFP4 E4M3 block scales          1,357     5,428 / 5,428          1,357 / 1,357    counted as f32 (`weight_scale`)
FP8 attention (per tensor)       2,700     5,400 / 10,800         5,400 / 2,869    Vulkan keeps Q8_0
token table (bf16)               2,425     2,425 / 4,850          2,425 / 2,425    Vulkan reads > 1 GiB tables as f16
MTP head + vision tower          1,589     1,589 / 3,178              0 / 0        never loaded by the text loader
```
(MiB.) Fixes: E4M3 `weight_scale` tensors count as stored; on Vulkan (the primary device's backend, a new
`vulkan` sizing input) an E4M3 matrix counts as Q8_0 (`vulkan_fp8_q8_0_bytes`, the rule `checkpoint_linear_b` loads
by) and an `embed_tokens` table as f16 where `vulkan_embedding_reads_f16` (the rule `embedding()` loads by); the
Qwen3.5 loaders report skipped tensors as 0 bytes (`checkpoint_tensor_bytes`: MTP unless requested from this
checkpoint, the vision tower for the text loader).

After: 20,088 MiB on CUDA and 17,607 MiB on Vulkan, every layer on the GPU on both. With no `-n` (`vk/plain_st.sh`):
Vulkan 32.5 tok/s, peak 20.7 GB; CUDA 39.0 tok/s, peak 21.6 GB; both coherent. Same speeds as Run 87's mapped runs.

Test: `block_scales_stay_bytes_and_vulkan_keeps_fp8_as_q8_0` (one NVFP4 MLP and one FP8 attention linear, sized for
CUDA bf16 and Vulkan f32).

## Run 89 - 2026-12-11 13:50

**Question:** does the 27B's MLP get the fused GLU matvec on Vulkan once scaled weights may take it?

The GLU builds (`mat_vec_head.glsl`, `mul_mvc_head.glsl`) gain `gate_scale` and `up_scale` push constants, applied to
each sum before the activation (`GluMatVec::scales`, 1 for unscaled weights); `GgufRawMatMul::vulkan_block_weight` no
longer refuses a tensor-wide scale and reports it through a new `QuantMethod::vulkan_output_scale`. Tests: the GLU
matvec test gains a scaled NVFP4 pair (gate 3, up 0.25) and the matrix-core one a scaled IQ4_KS pair; swapping the
scales in both shaders fails both (`scaled Nvfp4 Silu, 1 rows: 1.64 of 2.01`, `Silu, 6 rows: 865 of 1.1e6`).

First A/B: no change (32.4 against 32.5 tok/s). The profile (`VULKAN_KIT_PROFILE=1`) showed why: gate/up
(`mat_vecs_nvfp4 m=17408 k=5120`) ran 19,310 times against down's 9,655, still apart. A trace of the refusal printed the
gate as `ColumnParallelLayer { weight: GgufRawMatMul { .. } }`: the column-parallel wrapper every safetensors MLP
loads through forwarded neither Vulkan hook, so no checkpoint model (FP8 as Q8_0, NVFP4, any other raw-block weight)
has had the fused GLU on Vulkan; only GGUF models, whose layers are not wrapped. `ColumnParallelLayer` now forwards both
(the block weight only without a bias of its own). Test: `vulkan_column_parallel_checkpoint_linears_fuse_their_glu`
(FP8 gate and up loaded through `ColumnParallelLayer::new`); with the forwarding removed it fails.

A/B, alternating (`vk/plain_st.sh`, 400 tokens): fused 33.5 tok/s against 32.1 and 32.3, about +4%; greedy text
identical.

One of the two fused runs segfaulted during load (before the server was up): the core's only frame is
`hashbrown::RawTable<(String, u32)>::clone` (a string-keyed table copied at load, such as a tokenizer's vocabulary),
heap corruption rather than a fault in this change's code. A soak of alternating loads, each generating 20 tokens
(`vk/load_soak.sh`): 12 of 12 clean, 6 per build. One crash in about 14 loads of the fused build so far (counting the
traced builds' loads), none in the old build's ~10: too rare to call new or to tie to #1218's corruption, which hit a
decode test, not a load. Core: `coredumpctl info 2346191` (truncated: one frame).

## Run 90 - 2026-12-11 14:38

**Question:** can the ModelOpt NVFP4 27B load with its vision tower on Vulkan (Run 87 needed `-a qwen3_5`)?

With Run 88's sizing the multimodal load maps every layer to the GPU (19,364 MiB) and then fails: `PagedAttention KV
cache requires 512 MB but only 0 MB is safely available`. VRAM sampled through each load (`nvidia-smi`, 1 s): text-only
19.4 GB at the recurrent pool's reservation, multimodal peak 21.9 GB before the failure. The difference is the vision
tower in f32 (1.76 GB; 0.88 in the checkpoint's bf16) and the image activation reserve (1,024 MB: the encoder's
attention, 16 heads x 4,096^2 patches, at the f32 model dtype).

The Qwen3-VL tower (Qwen3-VL, Qwen3.5/3.6) now computes in bf16 on Vulkan when asked for f32
(`qwen3_vl::compute_dtype`) and hands its merged and deepstack outputs back in the dtype asked for. Peak 21.0 GB, but
`only 493 MB is safely available`: the reserve was still sized at f32. A loader method `non_mapped_act_dtype` (default
the model's dtype; the Qwen3-VL and Qwen3.5 loaders answer with the tower's rule) sizes the non-mapped activations;
the reserve becomes 512 MB.

After: the multimodal load comes up on Vulkan, peak 23.0 GB (with the desktop's ~1.2 GB) through an image request.
`table.png` (a test fixture: a small rendered table), "Transcribe the table in this image as markdown", greedy, thinking
off: Vulkan's answer is CUDA's word for word (a 3-column, 2-row table).

Test: `vulkan_tower_runs_bf16_and_answers_in_f32` (a 2-block tower on seeded weights, CPU f32 against Vulkan, asserting
the bf16 weights): merged output 0.80% and deepstack 0.85% of peak apart, tolerance 2%.

Left: the inventory still counts the tower at f32 on Vulkan (0.88 GB over), conservative.

## Run 91 - 2026-12-11 15:19

**Question:** do ModelOpt NVFP4 expert stacks run on Vulkan? Checkpoint: Qwen3.6-35B-A3B NVFP4 (ModelOpt
MIXED_PRECISION: W4A16 NVFP4 experts and shared experts, FP8 attention, BF16 embeddings; 21.8 GiB).

Before: each expert is its own tensors with its own `weight_scale_2`, so the Vulkan expert path (GGUF mapped stacks
only) never saw them. They loaded through `Nvfp4Layer::stack`, which needs Blackwell's cutile kernels: CUDA on the 3090
failed with `NVFP4 CUDA inference requires the cuda and cutile features`.

Change: on devices that read NVFP4 as GGUF blocks (Vulkan, CUDA below sm_100) the experts stack as llama.cpp NVFP4
blocks with each expert's second level as its expert scale (the GGUF `<weight>.scale` form). On Vulkan the stack runs
on the expert matvecs, the gate and up scales applied per route before the GLU and the down scale folded into the
routing weights. CUDA takes the GGUF expert kernels it already runs for scaled GGUF stacks.

Test: `checkpoint_nvfp4_experts_case` (4 experts, a different second level per expert and projection, 1/2/40 tokens)
against the CPU's stack: Vulkan 0.53-0.77 %, CUDA 0.54-1.08 % of peak. Break probes on Vulkan: dropping the down
scales gives 728 %, the gate scales 1048 %. Unseeded `randn` inputs once put CUDA at 3.05 %, so the inputs are seeded.

**End to end** (greedy, `--pa-context-len 8192`, the lighthouse prompt, all coherent):

| run | placement | decode | peak VRAM |
|---|---|---|---|
| Vulkan, multimodal | layers 0-38 GPU, 39 CPU, PA off | 6.1 tok/s | 22.96 GB |
| Vulkan, text (`-a qwen3_5moe`) | all GPU | fails: KV needs 160 MB, 0 MB safe | 22.5 GB |
| Vulkan, text, reserve 1 GiB (scratch build) | all GPU | 127.0 tok/s | 23.05 GB |
| CUDA, text | all GPU | 138.7 tok/s | 22.87 GB |

The text-only Vulkan failure: the weights leave about 2.0 GB, and Vulkan's post-load KV check keeps
`VULKAN_ACTIVATION_RESERVE_BYTES` (2 GiB, from Run 25's prefill spill) plus the 512 MB floor. The auto map planned
with the 64 MB predicted activations, so it put every layer on the GPU and then the check failed. The reserve stays (the
scratch build only measured decode, not a long prefill).

Left: the auto map does not count Vulkan's 2 GiB reserve (it either errors after the load, as here, or would push a
layer to the CPU and lose PagedAttention); checkpoint NVFP4 stacks have no Vulkan expert offload (host stacks + a
cache), which would fit this checkpoint at a small cost instead of one layer on the CPU.

## Run 92 - 2026-12-11 16:08

**Question:** can the planner fit Run 91's checkpoint on Vulkan with the stock 2 GiB activation reserve, by offloading
experts instead of failing after the load or moving a layer to the CPU?

Three gaps:
- The auto map placed layers against the predicted activations (64 MB) while the post-load KV check keeps
  `device_reservation_bytes` (at least 2 GiB on Vulkan). It now counts the same reserve whenever PagedAttention is on.
- The checkpoint inventory only counted EXL3 (trellis) experts as cacheable, and only CUDA planned an offload for a
  checkpoint. On Vulkan, NVFP4 checkpoint experts (a `weight_scale_2` or `weight_global_scale` apiece) now count; trellis
  experts stay CUDA's, and the host page tables size from the inventory.
- Vulkan's expert offload read only GGUF mappings. Checkpoint NVFP4 experts now build host stacks of GGUF NVFP4 blocks
  (`checkpoint_nvfp4_expert_stacks`), each expert's second level carried as its scale. The offload tables route an
  expert to a cache slot, a host index or a staged place, so the scales are looked up by the route's original expert.

The offload tests now give every expert and projection its own scale (resident against offloaded, decode, staged
prompt, replayed steps). Break probes: dropping the original ids from the split decode pass fails all four tests; from
the per-stack prompt passes, three (the replay test only decodes).

**Planning cost:** the slot search sizes many candidates, each reading the inventory (93k tensor headers): planning took
7 min 17 s against 1 min 39 s of weight loading. The last inventory is now kept per (files, config, dtype, device kind,
layers): planning 31 s.

**End to end** (stock reserve, `--pa-context-len 8192`, greedy, all coherent):

| run | plan | decode | peak VRAM |
|---|---|---|---|
| Vulkan, text | 248/256 experts cached, q3 KV | 114.6 tok/s | 22.5 GB |
| Vulkan, multimodal | 220/256 cached, q3 KV | 110.0 tok/s | 21.6 GB |
| (Run 91) Vulkan, multimodal | layer 39 on CPU, PA off | 6.1 tok/s | 22.96 GB |
| (Run 91) Vulkan, text, 1 GiB reserve | resident | 127.0 tok/s | 23.05 GB |

The multimodal server transcribes the test table image as CUDA does.

The CUDA offload path still refuses scaled stacks (`cpu_gguf_blocks` is None for them), so on CUDA these experts stay
resident; this checkpoint fits there without it (Run 91).

## Run 93 - 2026-12-11 16:36

**Question:** can the profile say which kernels are worth work, instead of listing GPU time? A small planner: each
row against its roofline bound (bytes / read bandwidth, flops / FMA rate, a dispatch floor), ranked by time lost, plus
runs of short neighbouring dispatches a fusion would merge.

**Change:** `Recorder::profile_bytes` next to `profile_shape` (matvecs, GLU matvecs, expert matvecs and f32 matmuls
declare the bytes they read and write); with `VULKAN_KIT_PROFILE` set the device measures the bench roofline and the
dispatch floor as it opens (its own dispatches dropped); each print gains a `planner` block. Labels: `bandwidth` /
`compute` from the larger bound, `latency: fuse or batch` where the work bound is under 4 floors (too few bytes to
reach the roofline), `dispatch: fuse` within 2 floors. `fuse` lines: runs of two or more consecutive waited dispatches
each within 2 floors, the saving being all but the longest member.

**Command:** `INFERENCE_VULKAN_REPLAY=0 VULKAN_KIT_PROFILE=1 inference serve --vulkan -a qwen3_5moe -m
Qwen3.6-35B-A3B-NVFP4 --pa-context-len 8192`, a 30-token prompt then 1500 tokens of steady decode. Replay has to be off:
replayed decode steps are not timed per dispatch, and the first try (replay on) showed one decode token in the window.

**Measured** (5 s steady window, ~500 tokens, 100.4 tok/s profiled; 4403 ms GPU, 1080 ms above the bounds, so ~2.1 of
~8.7 GPU ms a token; roofline read 904 GB/s, 34.1 TFLOPS, floor 1.2 us):

```
glu_mat_vecs_nvfp4     glu m=512 n=1 k=2048         237.3 ms, 11% of its latency bound, 210.7 ms lost (4.8%)
moe_mat_vecs_split_nvfp4 m=2048 n=8 k=512 e=248     260.9 ms, 41% of its bandwidth bound, 153.3 ms lost (3.5%)
matmul_f32_dot         b=1 m=1 n=257 k=2048         192.2 ms, 25% of its latency bound, 144.8 ms lost (3.3%)
mat_vecs_q8_0          m=8192 n=1 k=2048            542.4 ms, 74% of its bandwidth bound, 141.7 ms lost (3.2%)
mat_vecs_nvfp4         m=248320 n=1 k=2048          271.3 ms, 59% of its bandwidth bound, 110.3 ms lost (2.5%)
mat_vecs_long_q8_0     m=2048 n=1 k=4096            309.6 ms, 65% of its bandwidth bound, 109.2 ms lost (2.5%)
mat_vecs_nvfp4         m=2048 n=1 k=512             109.9 ms, 22% of its latency bound, 85.5 ms lost (1.9%)
fuse 14079x 101.4 ms, saves ~72.6 ms: map_f32 > index_b32 > map_f32 > map_q8
fuse 15571x  58.1 ms, saves ~26.3 ms: map_f32 > matmul_f32
fuse 12883x  50.0 ms, saves ~23.6 ms: map_f32 > hyper
```

**Reading:** the shared expert (GLU 512x2048, down 2048x512) and the router (257x2048 f32) are latency rows: 1-2 MB
reads each, 8-12 us a dispatch against 1-2 us of bandwidth. Together ~0.9 ms a token. The fix is structural, not a
faster kernel: run the shared expert as a ninth route of the expert matvecs (one dispatch reads 9 experts), and the
router beside them or folded into the preceding norm. The routed down projection (8 experts, 4.7 MB) sits at 41%.
The `map_f32 > index_b32 > map_f32 > map_q8` run is the NVFP4 expert scales (gather by id, multiply, SiluMul): ~0.15 ms a
token, foldable into the GLU's own scale words. The first iteration's labels were wrong in two ways, both fixed before
this run: a declared kernel whose bound fell under the floor read "dispatch: fuse" at 0% (now the floor only caps the
bound), and the router declared macs without bytes so it read as compute bound (f32 matmuls now declare bytes).

**Next:** shared expert as a route of the expert matvec is the largest single item (~0.6 ms lost of ~10 ms a token).

## Run 94 - 2026-12-11 16:52

**Question:** does CUDA's lack of offload for ModelOpt NVFP4 expert stacks (scaled stacks, all resident) cost the 35B
checkpoint context on the 3090, or does it reach 262K resident?

**Command:** `inference serve -a qwen3_5moe -m Qwen3.6-35B-A3B-NVFP4 --pa-context-len 262144` (CUDA), then with
`--pa-cache-type q3`.

**Measured:** `auto` KV: "PagedAttention KV cache requires 5120 MB but only 1149 MB is safely available after model
loading" (auto picks q3 only where it buys room for offloaded experts, and none can be offloaded). q3: "requires 1280 MB
but only 1150 MB"; the load also warned the recurrent state for every sequence slot does not fit (4 slots reserved).

**Reading:** resident tops out near 230K at q3 with fewer slots. Offloading a few experts (as Vulkan does since Run 92)
would buy 262K, so CUDA offload of scaled stacks is worth doing before the shared-expert fusion from Run 93.

## Run 95 — 2026-12-11 17:48

**Question:** CUDA now offloads ModelOpt NVFP4 expert stacks (checkpoint stacks into `OffloadedExperts::new_scaled`, CPU
NVFP4 miss kernels, per-slot gate/up scales, down scale folded into the routing weights). Why does the 35B still fail
262K, when the planner leaves 81 MB spare at 244 slots a layer?

**Commands:** `inference serve -a qwen3_5moe -m Qwen3.6-35B-A3B-NVFP4 --pa-context-len 262144` (offload, planner picks q3
and 236-244 slots), then resident at `--pa-context-len 32768 --pa-cache-type q3`, with temporary prints of the plan, the
device memory per layer (pool trimmed first), each FP8 linear's load, and the pool's reserved/used after the load.

**Finding:**
- offload 262K: "requires 1280 MB but only 1109 MB" (1070 on a rerun). Plan: model 19475, cache 1713, reserved 1296,
  spare 81. The load used ~290 MB more than model plus recurrent pool predicts.
- resident 32K: plan model 20110 (the 970 MB untied embedding correctly out: it lives in pinned host memory by default).
  Device use per layer 512 MB vs 499 MB inventory: attention 96 MB vs 64 MB, MLP 416 MB vs 434 MB. ~515 MB over 40 layers.
- per FP8 linear (layer 0): in_proj_qkv grows device use by 64 MB for a 32 MB bf16 result, in_proj_z by 0, out_proj by
  32. The FP8 weight is dropped after dequantization (`PerTensorFP8Linear::from_parts`), so the excess is pool slack
  from the conversion's transients, reused by the next loads.
- after the load: pool reserved 21344 MB, used 20564 MB. 780 MB sits free inside the pool after `cuMemPoolTrimTo(0)`
  (fragmented), and the driver's free memory, which the KV fit check reads, does not count it.

**Reading:** two separate gaps. (1) Live tensors exceed the inventory by a few hundred MB. (2) Load-time transients leave
~780 MB of unreleasable pool slack the checks can't see. No per-tensor rule predicts (2). Options: measure free memory
after the fixed weights load and size slots and KV from it; count the pool's cached bytes as available for pool
allocations; keep load transients out of the pool that serves the KV cache; or, longer term, a dry-run load on a
shape-only device so the planner stops re-deriving the loader's per-format decisions.

## Run 96 — 2026-12-11 18:19

**Question:** with per-tensor FP8 checkpoint linears run as Q8_0 on CUDA too (as Vulkan does), converted on the host so no
transients land in the device pool, and the inventory sizing FP8 from the same rule (`fp8_q8_0_bytes`), does the 35B load
262K on CUDA, how fast, and what does Q8_0 cost against the FP8 weights?

**Commands:** `run_fp8q8.sh` (serve `--pa-context-len 262144`, text, `dec_steady.py 600`, `prefill.py 20000`/`130000`,
peak VRAM); `inference quantize kld -m Qwen3.6-35B-A3B-NVFP4 --resident --text wiki_b.raw --kld-base fp8bf16.kld` with the
previous build (FP8 dequantized to bf16), then scoring the Q8_0 build and the previous build against that base.

**Finding:**
- 262K loads: planner picks q3 KV with offload, "available context length is 262112 tokens", peak 22472 MB (ceiling
  24064). Decode 166.4 tok/s steady; prefill ~5100-5200 tok/s at 5K tokens, 4475-5115 tok/s at 29K.
- KLD vs the bf16 base: Q8_0 build mean 0.00699, median 0.00319, p99 0.0653, same top 96.60%, PPL 6.8831 (base
  6.8999). Previous build vs its own base: mean -0.00001, same top 100.00% (scoring is deterministic: floor zero).

**Reading:** Q8_0 is not free here: 0.007 KLD, a large share of what a 4-bit expert quant costs. Vulkan already pays it.
Q8_0's matvec also quantizes activations to int8 blocks, so part of the cost may be the activations, not the weights.
An exact CUDA path exists: a per-tensor scale is a blockwise FP8 layer whose blocks share one scale, which CUDA's
native FP8 kernels run at 1 byte a value with 16-bit activations.

## Run 97 — 2026-12-11 19:27

**Question:** native FP8 on CUDA instead of Q8_0: every FP8 checkpoint linear keeps its E4M3 bytes (`Fp8Storage::Native`),
a new W8A16 GEMV (`fp8_w8a16_gemv`, up to 8 rows, scales at `(n / block_n, k / block_k)` for tensor, channel and block
layouts) for decode, a dequantized matmul for prompt passes. Speed and KLD against the bf16 base of Run 96.

**Commands:** `run_fp8q8.sh ../inference_fp8 ...` (as Run 96), `inference quantize kld ... --kld-base fp8bf16.kld` under
`perf record -e cpu-clock` (flat; call graphs are refused at perf_event_paranoid 2, as is attaching `-p`).

**Finding:**
- KLD vs the bf16 base: mean -0.00001, same top 100.00%, PPL 6.9014: identical to the bf16 build scoring itself (Q8_0 was
  0.00699, 96.60%).
- 262K first run: decode 171.0 tok/s, but prefill 1580-1715 tok/s at 5K, 2022-2347 at 29K (Q8_0 5121-5244, 4475-5115).
  Cause: `dequant_fp8_blockwise_kernel` launched one CUDA block per scale block, so a per-tensor scale dequantized a
  whole matrix on one block (a per-channel one left 31 of 32 thread rows idle). Rewritten grid-stride over elements:
  prefill 4501-4556 tok/s at 5K, 4082-4688 at 29K; decode 161.1 that run (decode untouched by the change: drift).
  Peak 22438 MB.
- The KLD command sat ~3.5 min on one thread after "DType selected" (serve: ~30 s). Flat profile: regex determinization
  and serde_json Value clones. `CheckpointTarget::matches` compiled its regex per call, and Qwen3.5's
  `checkpoint_tensor_bytes` parsed the whole config (vision tower included) once per tensor (~61K tensors). Patterns now
  compile at parse; the hook reads the config once a pass and returns a per-tensor closure: 3.5 min -> 0.24 s.
- Weight load 29 s, mostly the main thread repacking ModelOpt NVFP4 into GGUF blocks one nibble at a time, one expert
  after another, into a growing Vec. Repack per block in parallel, experts in parallel: 29 s -> 14 s. KLD run end to
  end ~5 min -> 25 s.

**Reading:** native FP8 is lossless and as fast at decode; prefill sits ~10% under Q8_0 (the dequantized matmul per
chunk). Vulkan keeps Q8_0 for now: it is behind, not unable (the E4M3 decode is integer ops and a half multiply), so a
native FP8 GEMV there is a follow-up.

## Run 98 — 2026-12-11 20:26

**Question:** where native FP8's prefill trails Q8_0 on Qwen3.6-35B-A3B-NVFP4 at 262K (Run 97: ~4,500 vs ~5,100 tok/s).

**Command:** `nsys_pf.sh BIN TAG` (scratchpad): `nsys launch` the server, warm with one prefill of other text, trace
three 20K-character prefills between `nsys start`/`stop`, export sqlite, sum CUPTI kernel time by name. Dead ends on
the way: the `/opt` nsys 2024.6 first on PATH records no CUDA activity on this driver, and with the toolkit's 2026.5
a trace ended by SIGINT to the server came out empty too (the session start/stop form flushes); the warm-up must read
other text or the measured prompts hit the prefix cache (78K tok/s); the pre-#1234 Q8_0 binary no longer starts
(its kernel libraries were rebuilt), so the comparison is by attribution, not a second trace.

**Finding:**
- 2,870 ms of kernels over the three prompts (~14K tokens). The FP8 linears (130 per forward, 1,220 MiB of E4M3) cost
  ~600 ms of bf16 GEMM (cuBLAS/CUTLASS 16816) plus 135 ms of `dequant_fp8_blockwise_kernel` (1,560 launches, 12
  forwards): 26% of the total. Q8_0 ran the same linears as int8 MMQ, twice the bf16 tensor rate on GA102.
- The dequant was issue-bound: a 64-bit divide and modulo, two int divides and a scale load per value, byte loads and
  2-byte stores. An 8-wide kernel (one 8-byte load, one scale, one 16-byte store, the GEMV's E4M3 decode, 32-bit
  index math) for contiguous rows whose width and scale-block width are multiples of 8: 135 -> 57 ms, ~770 GB/s for
  the 3 bytes a value moves (~82% of the 3090's peak). Prefill 4,480-4,507 -> 4,596-4,633 tok/s.
- GPU idle in the traced window: 263 ms of 3,038, 140 ms of it in gaps over 1 ms (between requests).

**Reading:** the dequant is now near its bandwidth floor; folding it into a W8A16 tensor-core GEMM would save at most
the remaining ~2%. The rest of the gap to Q8_0 is bf16 against int8 tensor throughput, the price of keeping the
weights exact (E4M3 has no lossless int8 form).

## Run 99 — 2026-12-12 18:13

**Question:** where Vulkan's Gemma 4 12B q4_0 decode (68 tok/s with residual activations, PR #1244) loses to CUDA's
(94), kernel by kernel at the same shapes.

**Command:** `INFERENCE_VULKAN_REPLAY=0 VULKAN_KIT_PROFILE=1 inference bench --vulkan --format gguf -m gemma-4-12b-qat
-f gemma-4-12b-it-qat-q4_0.gguf --prompt-len 64 --gen-len 1500`; CUDA the same under `nsys profile -t cuda
--cuda-graph-trace=node` (86.6 tok/s traced), CUPTI kernel time by name over 600 tokens.

**Finding** (ms a token, both with residual blocks):

| | Vulkan | CUDA |
|---|---|---|
| GLU 15360x3840 (48) | 4.42 (92 us, 79% of bandwidth) | 3.73 (78 us) |
| down + o (96) + 8 long rows | 3.10 | 2.87 |
| q/k/v | 1.10 (separate) | 0.98 (fused qkv) |
| lm head q6_k | 0.97 | 0.96 |
| norms + quantize + adds | 2.3 (rms_norm_q8 289 a token, quantize_q8_1 193, add 96) | 1.0 |
| attention (window 256-head + global 512-head + reduce) | 1.72 | 0.75 |

Under the residual the fused producers (add + RMS norm, GLU map, hyper, gated norm) wrote plain blocks only, so the
matvecs missed the cache and `quantize_q8_1` ran again for every one.

**Change:** those producers write residual blocks too in the residual setting (`inference_vulkan::residual`, a
thread-local that inference-tensor's residual scope sets), through a shared `q8_cluster` (clustered lanes) or a second
`store_q8` pass (shared memory). Test `fused_residual_blocks_match_quantized_ones`: the norm's and the GLU map's
cached blocks give the matvec of a fresh quantize (and fail with the shaders' residual writes skipped).

**Result:** quantize_q8_1 193 -> 96 dispatches a token (left: the down projection's input, whose GLU q8 output is off
under the residual, and the attention output); decode 68.1 -> 70.2 tok/s (4096 prompt, 128 tokens); KLD 0.00513,
unchanged.

**Next:** attention (~1 ms a token behind: the 256-head window decode at 24 us against fattn's 14 + 3 fixup, 37% of
bandwidth with part-full waves), then the GLU's 79%.

## Run 100 — 2026-12-12 18:33

**Question:** why the 256-head window decode (8 kv heads, 16 query heads, 1024 positions) takes 24 us on Vulkan
against CUDA fattn's 14 + 2.7 fixup, and what of fattn's structure carries over.

**CUDA's structure** (`fattn-mma-f16.cuh`, Ampere config for D 256, 8 columns: 2 heads x 4 tokens): 128 threads,
occupancy 2, 64-row KV tiles requested whole by 16-byte cp.async (32 KB in flight a block), two stages, tensor-core
QK and PV, stream-k over 80 blocks: ~8.7 us a tile at this shape.

**Command:** `VULKAN_KIT_PROFILE=1 cargo test -p inference-vulkan --features vulkan --lib -- --ignored
decode_attention_at_each_chunk` (block size now 32, the engine's), ablating the stream kernel's loops.

**Finding:**
- Stream kernel at chunk 64, 1024 positions: 23.4 us; no value loop 9.1, no key loop 13.3, neither 3.1. The phases run
  back to back (~6 us keys, ~10 values) where each is ~4.6 us of bytes at the 3090's read rate.
- Dead ends: unrolling the key loop to the widest head (no change); 4 value loads issued together (no change at 1024,
  worse at 128 positions).
- A tile kernel issuing the chunk's whole K and V slabs as 16-byte loads at once (K staged in shared memory, V in
  registers): 33 us at first, its register arrays indexed by the runtime head (local memory); with the head fixed at 256,
  24.0, level with the stream kernel, and 15.8 us with only 32 workgroups. So a workgroup is bound by its own
  instruction latency (one warp a scheduler running a ~2000-instruction chain), not by bytes in flight: 256 threads
  took 32 workgroups to 9.2 us, but at 1024 positions stayed at 24.0 (50 KB of shared memory, one workgroup an SM, two
  rounds).
- Keys read in place (the stream kernel's coalesced rows), values tile-loaded into registers up front, 256 threads:
  18.8 + 4.6 reduce at 1024 positions (stream chunk 64: 24.2 + 4.5; chunk 32: 17.8 + 7.3). At 2 kv heads (Qwen4) the
  stream kernel's chunk of 32 stays ahead below ~2K positions (11.6 against 14.5), so the tile kernel takes over only
  where the stream heuristic would pick chunks of 64 or more.

**Result:** `paged_decode_tile_f16` (head 256, block 32, f16 cache) with test `tiled_decode_matches_the_stream_kernel`
(whole contexts and windows, aligned or not, reversed block tables; fails with half the value sum dropped). Gemma 4 12B
decode 70.2 -> 70.8-71.9 tok/s.

**Reading:** the remaining gap to CUDA here is tensor-core PV/QK (few instructions a tile); a cooperative-matrix decode
over 8 columns is the next structural step if attention stays the gap. Next: the GLU matvec (4.42 ms a token against
3.73).

## Run 101 — 2026-12-12 18:49

**Question:** why Gemma 4 12B's 15360 x 3840 q4_0 GLU matvec runs at 79% of read bandwidth (92 us) against CUDA mmvq's
78 us, both at 7680 workgroups.

**Finding:** the Vulkan GLU workgroup is one 32-thread subgroup (2 rows); Ampere holds at most 16 workgroups an SM, so
16 warps of 48. CUDA's mmvq blocks are 128 threads splitting the row. `matvec_bandwidth_at_decode_shapes` now takes
Gemma's shapes with residual blocks as the model runs them (and the GLU): GLU 32 threads 94.2 us (77%), 64 threads
85.1 (85%); plain, 3.1% (84.7 -> 82.2). With the residual's second dot per block the 32-thread build is latency-bound.
Dead ends: the 64-thread long build from 1024 columns for the 4096 x 3840 q projection (17.9 -> 17.7 in the model);
the long build at 128 threads for the down projection (45.8 -> 45.2). CUDA under nsys with the residual: down 40.8,
o 15.2, fused qkv 24.5 us; Vulkan down 45.8, o 14.6, q 14.2 + overlapped k and v 7.9 each.

**Result:** GLU builds (not the Q8_OUT one) at 64 threads. Gemma 4 12B decode ~71.4 -> ~73.5 tok/s (runs noisy on
the shared desktop GPU: 73.3, 73.2, 69.4 +- 6.3). Vulkan suite 141/141.

**Next:** the 512-head global decode (52 us against CUDA's 24 + 4), the norm dispatches (289 a token), then
kit diagnostics (single-wave timing, shader-clock phases, pipeline executable statistics).

## Run 102 — 2026-12-12 20:43

**Question:** where Gemma 4 12B's attention loses to CUDA's (1.72 ms a token against 0.75, Run 99): the global
layers' 512-wide heads (`paged_decode_h512_f16`, 47 us at 64 workgroups) and the window layers' 256-wide ones
(`paged_decode_tile_f16`, 16-18 us).

**Commands:** `VULKAN_KIT_PROFILE=1 [VULKAN_KIT_COUNTERS=1] cargo test -p inference-vulkan --features vulkan --lib --
--ignored --nocapture decode_attention_at_each_chunk` (now with 12B's 1 kv head of 512 and 16-position chunks);
`inference bench --vulkan --format gguf -m gemma-4-12b-qat -f gemma-4-12b-it-qat-q4_0.gguf --prompt-len 4096
--gen-len 128`, master and this build alternated three times; the same under `INFERENCE_VULKAN_REPLAY=0
VULKAN_KIT_PROFILE=1` for kernel times.

**Finding:**
- The reduce ran a workgroup a (sequence, head) row: at 2 kv heads of 512, 1024 positions it took 10.9 us, as long as
  half the stream kernel. Split over 128-dimension slices with subgroup max/sum: 3.8 us (4096 positions 20.7 -> 5.6;
  head 256 at 128 positions 2.2 -> 2.3, level).
- The stream kernel's time is flat in the context: one workgroup's serial chain, issue-limited (kit counters, Run 28:
  8% warps active, DRAM 1%; on 512 threads 19% active, stalls long scoreboard 2.5, wait 2.1 a issue). More threads a
  workgroup shorten the chain: head 512 at 1024 positions, chunk 32, 21.2 us on 128 threads, 13.6 on 256, 10.5-10.9 on
  512; at 4096, chunk 64, 50.3 / 34.3 / 31.4. Head 256 (2 kv heads, chunk 32, 1024): 12.2 / 8.5 / 7.7.
- 16 positions a workgroup on 512 threads: head 512 at 128 positions 9.9 -> 6.9 us, but past one wave of workgroups
  the reduce over twice the chunks costs more than it saves (4096: reduce 6.4 -> 27.7 us). Taken only while its
  workgroups fit 64 on a discrete GPU.
- The window layers (8 kv heads of 256, window 1024) on the 512-thread chunk-64 build: 17.8 us in the bench against
  the tiled kernel's 18.8 at 1024 positions, and 10.3-11.5 us against 16.1-17.7 in the model (where the tiled kernel's
  part-full last waves idled up to 59%). The tiled kernel goes.
- 12B's global layers have 1 kv head and 16 query heads, past the stream kernel's 8, so they never reached it. Split
  over two workgroups of 8 (the `head_splits` the h512 kernel already pushes): 1 kv head of 512 at 4096 positions
  27.7 + 5.7 us reduce, 1024 positions 10.7 + 3.8; in the model 11.3 us a dispatch against 47.
- Dead ends: unrolling the value loop with clamped loads (no change); 512 threads for heads of 128 (the key loop needs
  the head a multiple of 8 x threads / chunk, so they keep the 128-thread builds).

**Change:** `paged_decode_reduce` over dimension slices; `paged_decode_stream_wide_c{128,64,32,16}_f16` on 512 threads
for heads of a multiple of 256; the stream kernel takes any group splitting evenly into workgroups of up to 8;
`paged_decode_tile_f16` removed; the partials sized for 16-position chunks to a wave. Tests:
`stream_decode_builds_match_at_every_chunk` (every build against its 128-position one, 1 kv head of 512 among them;
fails with one key part's rows dropped from the 16-position build only) and the CPU-reference
`vulkan_f16_paged_decode_matches_the_cache_at_every_chunk_size` with 1 kv head of 512 at 16 query heads (fails with
the split's head offset dropped).

**Result:** decode 68.5-69.3 -> 73.3-76.7 tok/s (pairs 69.2/73.3, 68.5/76.7, 69.3/76.2; CUDA 94). A 300-token greedy
answer over a 6000-character wikitext prompt is byte-identical to master's (`quantize kld` scores prompt passes, so
it does not see decode kernels). Vulkan suite 144/144, lint clean.

**Next:** the norm dispatches (289 a token), the tile-free stream kernel's remaining issue stalls (long scoreboard on
the key reads), then kit diagnostics.

## Run 103 - 2026-12-12 23:12

**Question:** the kit's replay (kit log Run 31) ranked Gemma 4 12B's decode `rms_norm_q8` at 5.8 us a call on ONE
workgroup (60847 calls, 354 ms a run, 98% one workgroup's chain) and `quantize_q8_1` at 2-8 workgroups ~4.5-5.8 us
(chain). How short can a one-row norm and quantize get?

**Command:** `[VULKAN_KIT_COUNTERS=1] cargo test -p inference-vulkan --features vulkan --lib -- --ignored --nocapture
decode_norm_latency` (new: add + norm and the plain norm at one row of 2560/3840/5120, and quantize_q8_1 on it).

**Finding** (3840 wide, add + norm / plain norm, us):
- master: 5.08 / 4.00. Counters: warps active 60%, issue 28%, DRAM 0%; stalls per issue: long scoreboard 4.1, short
  scoreboard 2.5, wait 2.5, barrier 1.2. A latency chain: nothing to stream.
- alpha loaded with x (before the reduction, not after): 4.44 / 3.94.
- probe, int8 blocks not written: 3.27 / 2.78; the blocks cost ~1.2 us of the chain.
- passes past the row's end skipped (a 3840 row ran 4 passes of 4096 on 1024 threads, the dead ones still doing the
  clustered max/sum): 3.98 / 3.42.
- partials summed by one subgroup behind a second barrier: 4.34 / 3.82 (worse; dropped).
- 512 threads (2 passes at 3840): 3.71 / 3.26; 256 threads: 5.96 / 5.32 (more passes cost more than the barrier saves).
  Kept 512 with the early stop; 5120 goes 5.21 -> 4.60.
- `quantize_q8_1` walked a block per thread three times over (max, quantize, and again for the residual): one row
  2.73 us, 4.42 with residual blocks. Rewritten on `q8_cluster.glsl` (the fused norms' 8 lanes a block): 1.48 / 1.83.
  The new `quantized_blocks_match_the_cpu` (a decode row with residual, prompt rows, a grid past 65535 workgroups)
  fails on a lane swap (120 blocks) and on dropping the grid's y (262144 blocks). It holds int8 values to +-1 and
  scales to 1e-5 (1e-4 for residual blocks): the old kernel misses an exact CPU reference the same way (GPU division
  and FMA round differently, and ties in the residual flip sign).

**Next:** decode A/B against master (Run 104).

## Run 104 - 2026-12-12 23:37

**Question:** what Run 103's norm and quantize kernels give a decode token.

**Command:** `inference bench --vulkan --format gguf -m gemma-4-12b-qat -f gemma-4-12b-it-qat-q4_0.gguf --prompt-len 1024
--gen-len 128`, master (d444ad590) and this build alternated three times, both `scripts/build_cli.sh cuda,vulkan`.

**Finding:**
- TPOT master 13.74 / 13.88 / 13.16 ms, this build 13.04 / 13.34 / 13.31 (means 13.59 -> 13.23, -2.6%; 73.6 -> 76.1
  tok/s). Prefill unchanged (2006 / 1993 / 1993 against 2003 / 1992 / 1984 tok/s).
- Dead end on the way: the first A/B used `build_cli.sh vulkan` builds and both ran 19 tok/s decode, 35 tok/s
  prefill, with layers 41-47 on the CPU. `using_flash_attn()` is CUDA's fattn alone, so a build without `cuda`
  reports no fused attention: the mapper sizes the full attention matrix, the sliding-window pool stays off (14077 MB
  of KV against 12707 + a 510 MB window pool), and seven layers spill. With `cuda` compiled in it is true on Vulkan
  runs too, the configuration every Vulkan run here used. A vulkan-only build (the laptop's, the C# app's) loses all
  of this.

**Next:** why a vulkan-only build maps differently (Run 105).

## Run 105 - 2026-12-12 23:48

**Question:** why a `build_cli.sh vulkan` build puts Gemma 4 12B's layers 41-47 on the CPU (Run 104's dead end) when
a `cuda,vulkan` build maps all 48 to the GPU.

**Finding:**
- Wrong first guess: `using_flash_attn()` made true with a Vulkan device. The load then logs "FlashAttention is
  enabled" and still maps 41-47 to the CPU (18.1 / 18.8 tok/s decode, 36 tok/s prefill), no window pool. Reverted.
- The cuda,vulkan build logs the mapper's parameters twice: `get_device_layers` maps once with the paged cache sized
  in, spills to the CPU, and maps again weights first, the cache taking what is left (12707 MB + the 510 MB window
  pool, against 14077 MB in the spilled map). It retries only when `paged_attn_supported_on(Cpu)` is false, which
  holds in CUDA and Metal builds alone; in a vulkan-only build the CPU serves paged attention, so the spill stood.
- Fix: retry whenever a GPU is among the mapped devices (CUDA and Metal builds already always did). Vulkan-only
  build: layers 0-47 on vulkan[0], window pool 510 MB, KV 12700 MB, prefill 2005 tok/s, decode 73.3 (the cuda,vulkan
  build's figures).

## Run 106 - 2026-12-13 00:37

**Question:** the kit's replay called Gemma 4 12B's prompt down projection (`mul_mm_cm2_q4_0` 3840 x 512 x 15360, 120
workgroups) chain-bound, one workgroup alone 83% of the grid's 1061 us. Does splitting K help, and how does CUDA do it?

**Commands:** `nsys profile -t cuda inference bench --format gguf -m gemma-4-12b-qat ... --prompt-len 1024 --gen-len 4`
(CUDA), kernels grouped by grid from the sqlite export; `VULKAN_KIT_PROFILE=1 [VULKAN_KIT_STATISTICS=1] inference bench
--vulkan ...` on each split rule.

**Finding:**
- CUDA prefill 2235 tok/s against Vulkan's 2006. Its MMQ runs the GLU (480 blocks) unsplit at 924 us (Vulkan's cm2:
  863), and every other prompt matmul stream-k on 82 blocks (one an SM) plus a 20 us fixup: 1.89 ms a layer-chunk
  over the shapes Vulkan spends ~2.17 ms on. Matching it is worth ~5-7% of prefill, not the ~20% the "chain" read
  suggested.
- Split-K added to the dense cm2 builds: grid z is the split, each over a whole number of 256 K values, its sums to a
  slice of their own and `split_k_sum` adding the slices in order (no float atomics, the same output every run). The
  IQ4_XS build's lookup table loaded only on the K loop's first superblock (`kb == 0`): a split past it read
  uninitialized shared memory (`vulkan_raw_gguf_matmuls_match_the_dequantized_weight` IQ4_XS error 0.74). Now loaded
  on the split's first.
- Rule 1, fill two workgroups a compute unit: the down projection at 2 splits 1061 -> 1170 us, 3840x4096 290 -> 332,
  4096x3840 275 -> 309, 2048x3840 (64 tiles, 3 splits) 246 -> 209 + 20, 512x3840 (16 tiles, 8 splits) 227 -> 49 + 10.
  Prefill 1983 tok/s (against 2006).
- The statistics say why: `mul_mm_cm2_q4_0` holds 2 workgroups a compute unit (by shared memory), 164 at once on the
  3090, so the down projection's 120 already run as one wave; 240 run as two half-length waves, no shorter, plus the
  partials. And it runs at 57 TFLOPS, ~80% of f16 x f16 -> f32 peak ("63% of its compute bound", up to 27% lost to the
  part-full wave). "One workgroup alone ~ the grid" here meant "the grid is under a wave", not a chain that more
  workgroups would shorten.
- Rule 2, minimize waves x work a split: chose 8-15 splits (120 tiles x 15 = 11 waves of 1/15), the sums alone 140-200
  us a dispatch. Worse.
- Rule 3, split only while the grid still fits one wave (splits = slots / tiles, at most 16, at least 2): Gemma's big
  shapes unsplit, 2048x3840 at 2, 512x3840 at 8 (10 by slots, rounded to whole 512-value splits). Qwen4's small-M cm2 matmuls (8-32 tiles) split 5-16.

## Run 107 - 2026-12-13 00:37

**Question:** what Run 106's rule 3 gives end to end.

**Command:** `scripts/ab_bench.py --a <master 0bc72d563> --b <rule 3> -- --vulkan --format gguf ... --prompt-len 1024
--gen-len 128` on Gemma 4 12B Q4_0 and Qwen4-35B-A3B UD-IQ4_XS, both `build_cli.sh cuda,vulkan`; load facts equal.

**Finding:**
- Gemma 4 12B prefill 1998 -> 2048 tok/s (+2.5%, 3 of 3 pairs); decode 75.7 -> 78.2 (noise: 2 of 3).
- Qwen4-35B-A3B prefill 3486 -> 3688 tok/s (+5.8%, 3 of 3 pairs); decode level (129.6 / 129.5).
- The slots were `compute_units() * 2` from a constant, this pipeline's residency on the 3090 read from the profile's
  statistics. Run 108 replaces it.
- Aside (#1218): one Qwen4 profile run segfaulted at exit after its table. The core: the main thread in
  `Pipeline::destroy` (`vkDestroyPipeline`) while a driver thread was still in its SPIR-V compiler (`_nv002nvvm`,
  libnvidia-gpucomp). Teardown destroys a pipeline the driver is still compiling in the background.

## Run 108 - 2026-12-13 00:51

**Question:** with the slots from the kit's runtime residency (`Pipeline::workgroups_a_unit`: the dense cm2 specs built
`.resident()`, so the driver's statistics are captured for them without VULKAN_KIT_STATISTICS, against the unit
limits the residency probe measures once a device and driver and caches), does split-k choose as with the constant?

**Command:** `VULKAN_KIT_PROFILE=1 inference bench --vulkan --format gguf -m gemma-4-12b-qat ... --prompt-len 1024
--gen-len 4`.

**Finding:** the same splits (`split_k_sum splits=2` 240 dispatches, `splits=8` 24) and prefill 2052 tok/s (Run 107's B:
2048): the kit reads 2 a unit for `mul_mm_cm2_q4_0` on the 3090. The probe costs ~0.4 s uncached
(`~/.cache/vulkan-kernel-kit/residency-<vendor>-<device>-<driver>.txt` after). Where the driver gives no statistics or
unit count, slots are 0 and nothing splits.

## Run 109 - 2026-12-13 01:39

**Question:** where Gemma 4 12B q4_0 decode's ~2.2 ms a token behind CUDA (12.9 ms against ~10.6) is now.

**Commands:** `INFERENCE_VULKAN_REPLAY=0 VULKAN_KIT_PROFILE=1|batches inference bench --vulkan --format gguf -m gemma-4-12b-qat
... --prompt-len 1024 --gen-len 600`; the kit's `replay_a_candidate` over Run 103's recording for the matvecs;
`matvec_bandwidth_at_decode_shapes` with GLU shapes of other types added (not kept); `scripts/ab_bench.py`.

**Finding:**
- The per-dispatch profile put the GLU at 98.6 us (CUDA 78), but its replay is 79.9 and a 128-thread build that
  profiled at 79.8 in the model gave the same token time (A/B 78.0 / 78.0 tok/s, 0 of 3 pairs). The in-model figure
  was attribution, not the kernel. The bandwidth bench (weights rotated past L2) has the 64- and 128-thread GLU level
  for q4_0 (84.6 / 83.3 us with residual blocks) and 128 threads 8-30% slower for Q4_K, Q6_K, IQ4_XS, IQ4_KS, Q5_K and
  small q4_0 rows: kept at 64. Replayed alone the matvecs sit at CUDA's (down 46.9 against 40.8, o 14.1 against 15.2,
  q with k and v beside it ahead of the fused qkv).
- Batch-only profile: GPU busy 11.95 ms a token, idle 0.59 (0.21 of it the host's turn after the sampled token's read-
  back). Replay forced on (`INFERENCE_VULKAN_REPLAY=1`; Gemma does not opt in) gave 78.9 against 77.8 tok/s.
- The dispatch count: 1134 a token, 23.6 a layer. Gemma's `forward_residual_then_rms_norm` (after attention) and
  `forward_residual_scaled_then_rms_norm` (after the MLP, times the layer scalar) were fused on CUDA and Metal only;
  on Vulkan they ran norm, add, norm and norm, add, mul, norm: 209 `rms_norm_q8` (4.7 us), 96 adds (2.7), 48 muls (2.4)
  a token.

**Change:** `rms_norm_q8` takes an optional first norm (its weight and eps) and an optional scalar ahead of its add,
the two reductions on separate shared arrays and the residual loaded with x; `inference_tensor::vulkan::
residual_then_rms_norm`; inference-nn's residual-then-norm takes it on Vulkan (not the rounded F32RmsNorm variant).
Test `vulkan_residual_then_rms_norm_matches_the_cpu` (fused and unfused rows, with and without the scalar); fails with
the first norm's scale dropped (sum off by 14.1) and with the scalar ignored (2.65).

**Result:** 112 norms a token at 6.2 us, no adds or muls; 904 dispatches a token. Decode 77.4 -> 81.1 tok/s (+4.8%, 3 of
3 pairs), prefill level. A 300-token greedy answer over the 6000-character wikitext prompt is byte-identical to the
previous build's. Vulkan suite 151/151.

**Next:** the rest of the small dispatches (q/k norm + rope + cache write, the attention output's quantize, the down
projection's input quantize under residual blocks), then replay for Gemma.

## Run 110 - 2026-12-13 04:25

**Question:** what fusing Gemma 4's per-head q/k/v norms and q/k RoPE into one Vulkan dispatch (CUDA's
`try_cuda_qkv_rms_norm_rope_positions` already does) is worth on 12B q4_0 decode.

**Before:** a sliding layer ran q's norm (`rows_f32`, 4.2 us, waited), k's and v's norms (`rms_norm_q8` without blocks,
overlapped), q's RoPE (2.6 us, waited), k's RoPE (overlapped), then the cache write.

**Change:** `qkv_norm_rope.comp`, a workgroup a head row (q's, then k's, then v's): the row into shared memory with its
sum of squares, the norm times the weight, then q and k rotated from shared at the token's position (v only normed);
heads up to 512 wide, any rotated width up to half the head. `inference_tensor::vulkan::qkv_norm_rope`; inference-nn's
`qkv_rms_norm_rope` takes it on Vulkan for contiguous f32. Test `vulkan_qkv_norm_rope_matches_the_cpu` (256 and 512
heads, adjacent pairs, a partial rotation, 1-3 tokens) fails with positions ignored and with v left unnormed.

**Result:** one `qkv_norm_rope` (5.5 us) a layer where four to five dispatches were. `scripts/ab_bench.py` 3 pairs:
decode 81.6 -> 82.5 tok/s (+1.1%, 3 of 3), prefill level (2033 / 2026). Greedy 300-token answer byte-identical.

**Next:** the cache write (2.8 us a layer, waited) could take k and v straight from this kernel; the kernel itself is
latency-bound at 5.5 us for 8 KB, so the gain is mostly the dispatch it saves.

## Run 111 - 2026-12-13 08:46

**Question:** with the norm fusions in (Runs 109-110), are decode replay for Gemma 4 and the o projection's input
quantize (fused into the attention reduce) still worth anything on 12B q4_0 decode?

**Replay:** `INFERENCE_VULKAN_REPLAY=0` against `=1` on the Run 110 build, `scripts/ab_bench.py` 3 pairs: decode 83.7 /
83.7 tok/s (B ahead in 1 of 3), prompt 2038 / 2009 (-1.4%, 0 of 3). The greedy 300-token answer under replay is
byte-identical to the one without. Run 109's +1.4% came from host time the fusions since removed; Gemma stays off
replay.

**Reduce with int8 blocks (not kept):** `paged_decode_reduce` given an optional q8 output: each workgroup's 128 values
staged in shared memory, 32 threads writing quantize_q8_1's blocks (and the residual blocks) with q8_cluster's
arithmetic, cached for the o projection. `fused_residual_blocks_match_quantized_ones` gained the decode as a producer
(passed; failed with the block index shifted and with the residual blocks skipped). In the profile the 16- and
32-workgroup `quantize_q8_1` dispatches went (2.2 us a layer) while the reduce rose 3.4 -> 4.0 us (256 heads) and 4.3
-> 5.1 (512). A/B 3 pairs: decode 82.9 / 82.5 (-0.5%, 2 of 3); 6 pairs: 82.7 / 82.8 (+0.2%, 3 of 6). No gain, reverted.

**Next:** the GLU's output quantize (2.5 us a layer) would take the q8 output path the Q8_0 GLU has, but that build is
32 threads, which the GLU's own comment measured 11 us slower on this shape; the small dispatches left are each worth
under 1% and the same overlap may eat them. The rest of the gap to CUDA is in the matvecs' in-model time (GLU 80 us,
CUDA 78; down 47, CUDA 41).

## Run 112 - 2026-12-13 08:52

**Question:** why replay gives Gemma 4 12B nothing (Run 111): is there idle time left for it to take, and what does
its own per-step host work cost? (Replay was built and checked on Qwen4 only.)

**Command:** `INFERENCE_VULKAN_REPLAY=0|1 VULKAN_KIT_PROFILE=batches inference bench --vulkan ... gemma-4-12b-it-qat-q4_0
--prompt-len 1024 --gen-len 600` on the Run 110 build.

**Finding:**
- Off: decode 83.0 tok/s; idle between batches 265-287 ms of each 5 s window (~0.66 ms a token, 5.5% of it), of
  which the host's turn after the sampled token's read-back is 142-149 ms (361-380 us each, ~0.35 ms a token).
- On: decode 83.1. The batch view cannot see inside a replayed capture (its "idle" is the whole window), but the host's
  turn after the read-back grows to 509-695 us each: replay's per-step host work (metadata staging and patching)
  costs about what the in-step gaps it removes did.

**Next:** time replay's per-step host path on Gemma (what it stages and patches each step: two block-table sets for the
sliding pool and the full cache, shared-KV layers) before opting any other model in; the ~0.35 ms a token host turn
after the read-back is there with or without replay and is the larger idle share.

## Run 113 - 2026-12-13 09:53

**Question:** replay removes Gemma 4 12B's in-step gaps but lengthens the host's turn after each read-back (Run 112):
does Gemma get the one-token lookahead that hides that turn on Qwen4?

**Commands:** throwaway builds printing each term of `step.rs`'s `decode_lookahead` and the lookahead paths, then
`INFERENCE_VULKAN_REPLAY=0|1 inference bench --vulkan ... gemma-4-12b-it-qat-q4_0 --prompt-len 1024 --gen-len 600`,
alternating; greedy chat output (`temperature 0`, 300 tokens) on Vulkan and CUDA against the Run 110 build.

**Finding:**
- No lookahead ever ran. `can_submit_token_batch_seqs` was false: Gemma's `generation_config.json` lists
  `suppress_tokens`, which become a logits bias, and every device sampling plan refused a biased row. Bench and chat
  requests both carry it.
- With the bias allowed (device samplers add a cached bias row first), the lookahead's forward launch fired but its
  replay of the next step did not: `DecodePagedRows::advance_one_token` refused rows with a sliding pool, which Gemma
  uses. `INFERENCE_RS_SLIDING_POOL=0` then gave 87.4 tok/s replayed against 81.5 plain.
- Advancing the sliding rows within their block (the next sliding slot is the current plus one; a block boundary still
  stops the chain, the manager picks the next block): default pool, replay off 81.7 / 83.8, replay on 87.3 / 87.2.
  Stopping once a block costs nothing visible (87.4 without the pool). Greedy output byte-identical replayed and not.
- CUDA's graph replay shares `advance_one_token`: Gemma there 93.1 / 92.9 before, 92.5 / 93.6 after, greedy output
  identical. CUDA hid the host turn already.
- Replayed decode now keeps the GPU busy 4985 of 5000 ms (kit Run 36): the rest of the gap to CUDA's 93 is kernels.

**Next:** opt Gemma 4 into replay (it is opt-in per model; Run 111 measured prefill -1.4% with replay forced on, worth
re-measuring with the lookahead), then back to kernel time.

## Run 114 - 2026-12-13 10:28

**Question:** with the lookahead running (Run 113), should dense Gemma 4 replay its Vulkan decode by default?

**Command:** `inference bench --vulkan ... gemma-4-12b-it-qat-q4_0 --prompt-len 1024 --gen-len 600`, the build with
Gemma 4 opted in against the same build under `INFERENCE_VULKAN_REPLAY=0`, 3 alternating pairs; greedy chat output
against the Run 110 reference.

**Finding:** decode 87.1 / 85.9 / 86.9 replayed against 81.7 / 82.0 / 82.0 (+6.3, +4.8, +6.0%, 3 of 3). Prefill
(TTFT) 1130 / 1020 / 759 against 1142 / 1209 / 739 tok/s, each run +-70-170 inside itself: noise, as replay captures
decode steps only. Greedy output byte-identical.

**Change:** Gemma 4 replays by default where it has the dense layout checked here (no MoE block, no per-layer inputs,
no shared K/V); the E-series and the MoE model stay opt-in until measured.

## Run 115 - 2026-12-13 11:47

**Question:** where Gemma 4 12B's last ~0.75 ms a token to CUDA sits (Vulkan replayed 87 tok/s, CUDA 93), by kernel
time rather than whole-run A/Bs (kit Run 38: those spread +-3% on the shared card).

**Commands:** `INFERENCE_VULKAN_REPLAY=0 VULKAN_KIT_PROFILE=1 inference bench --vulkan ... --prompt-len 64 --gen-len
800`; CUDA the same under `nsys profile -t cuda --cuda-graph-trace=node`, CUPTI kernel time over 1599 tokens; the
matvec variants through the kit's `diagnose` (probes) at 3840 x 15360 / 4096 / 8192 with residual blocks, repeated
and alternated.

**Finding** (ms a token, CUDA against Vulkan): m=3840 matvecs (down + o) 2.79 against 3.33; GLU 3.87 against 4.09;
q/k/v norm + rope 0.12 against 0.31; q/k/v 1.24 against 1.36; residual norms 0.61 against 0.70; lm head and attention
level. CUDA's durations split by shape: down ~40.5 us (Vulkan 50.2), o ~12.5 (15.5), global o ~23 (30.2). CUDA's
mmvq runs 256 threads (8 warps) a block, 2 rows, two lanes a q4_0 block.
- The diagnose verdict on the 64-thread long build: latency on weights (no weights -62%), more reads in flight a lane.
- Dead ends at kernel level: two lanes a block (CUDA's layout) at 64, 128 or 256 threads (down 49 -> 50-54, o worse);
  the plain long build at 128 threads (45.4-48.2 against 45.4-49.0, noise; Run 101's dead end again).
- Two neighbouring blocks a lane read as nine 32-bit words (36 bytes, 4-aligned) in place of eighteen 16-bit ones, 32
  threads: 5 alternated repeats, o 13.5-14.4 against 14.8-15.9 (5 of 5 apart), down median 46.4 against 49.1. In the
  model: down 50.2 -> 45.8 us, o 15.5 -> 14.0, global o 30.2 -> 26.9.
- `qkv_norm_rope` issued its reads as a serial chain (values, then weights after the barrier, then the position, then
  cos/sin): all issued before the reduction, 6.0-6.5 -> 4.8-6.3 us a dispatch (CUDA 2.5); kept, small.

**Change:** `mat_vecs_pair_q4_0` (mat_vec_main's PAIR_BLOCKS) for Q4_0 rows past MATVEC_LONG_COLS of an even block
count with the matrix 4-aligned, the 64-thread long build otherwise; `matvecs_round_only_their_activations` takes an
odd long row too. Break probe (the second block's scale from the wrong half-word) fails both matvec tests.

**Result:** decode (prompt 64, 600 tokens, replay on) 85.6-85.8 -> 87.3-87.4 tok/s, 3 of 3 pairs; greedy output
byte-identical. Left to CUDA: down 45.8 against 40.5, GLU 81 against 80.6, the small kernels (q/k/v norm, residual norms,
quantize) ~0.3 ms.

## Run 116 - 2026-12-14 17:15

**Question (#1235):** with FP8 checkpoint linears kept as E4M3 on Vulkan too (`Fp8Storage::Native` for both GPU
backends, Q8_0 gone): a W8A16 matvec (`fp8_mat_vec`, 1-8 rows) for decode, a dequantize (`fp8_dequant`, f32/bf16/f16)
feeding the f16 matrix-core matmul for prompt passes. KLD against the bf16 base of Run 96, and speed against master.

**Commands:** `inference quantize kld -m Qwen3.6-35B-A3B-NVFP4 --resident --device vulkan:0 --kld-base fp8bf16.kld` with
master and the branch; `inference bench --vulkan ... --prompt-len 2048 --gen-len 256 --iterations 2`, master and branch
alternated twice; `VULKAN_KIT_PROFILE=1` runs for per-kernel time.

**Finding:**
- KLD vs the bf16 base: master (Q8_0) mean 0.00687, median 0.00311, p99 0.0614, same top 95.87%, PPL 6.8790; native
  0.00611, 0.00266, 0.0531, 96.01%, PPL 6.8873. An experiment build scoring the prompt pass through f32 weights and
  exact f32 products gave 0.00613 / 96.11%: the FP8 linears no longer cost anything measurable, and Vulkan's remaining
  ~0.006 floor against the CUDA-made base sits elsewhere (Q8_0's share on Vulkan was ~0.0008, not CUDA's 0.007).
- First matvec (a 256-thread workgroup a W row, shared-memory sum): 23% of bandwidth, decode 116.5/114.1 -> 82.8/77.6
  tok/s. At k=2048 half the threads held no chunk. Ported CUDA's layout (32 lanes a row, 4 rows a workgroup, x as vec4,
  clustered subgroup add): 28.6 us vs Q8_0's 27.0 at 8192x2048, 14.7 vs 14.8 at 2048x4096, 7.9 vs 7.3 at 4096x2048.
- Decode A/B: master 110.9 / 113.1, branch 111.6 / 114.5 tok/s. Prefill at 2048: master 3593 / 3572, branch 3248 / 3234
  (-9.5%). Per kernel: `fp8_dequant_f16` 66 us at 8192x2048 (cheap); `matmul_f32_cm_bh` 1860 us vs `mul_mmq_cm_q8_0`
  889 us at the same shape (~37 TFLOPS f16 with f32 sums against int8 units at 4x the rate on GA102).
- Tests: every E4M3 byte (subnormals included) under a block grid dequantizes bit-exact to f32/bf16/f16, and the matvec
  is within 1e-5 at 1-8 rows; a scale break probe (256 -> 255) fails the layer test. The FP8 GLU fusion test is gone:
  gate/up no longer become Q8_0 blocks; the local NVFP4 checkpoints keep only attention/GDN linears in FP8.

**Reading:** lossless on the FP8 linears and level at decode; prefill pays ~10% for f16 matrix cores over int8, as CUDA's
native path does (Run 97). Closing it would take an E4M3-reading matmul at int8 rate, which has no exact form.

## Run 117 - 2026-12-25 23:27 to 23:40

**Question (#1688):** do Gemma 3n and Gemma 4 hear audio on Vulkan as on the CPU, end to end? No test covered their audio
towers on any device, and no real checkpoint of either is on this disk, so tiny random-weight ones only.

**Command:** `cargo nextest run -p inference --features cuda,vulkan --test integration -E 'test(/^gemma_audio_tiny::/)'`:
2.25 s of a 440 Hz and of an 1870 Hz tone through feature extraction, tower and decoder; 6 greedy tokens against the CPU.

**Finding:** yes, nothing to fix. The same tokens on Vulkan and on CUDA, log-probabilities within 1.5e-3 of the CPU's (Gemma
3n; Gemma 4 within the test's 2e-2); the two tones answer differently, by 0.3 and more, so the audio does reach the output. The first Gemma 4 run failed on
the CPU too: the fixture's `audio_seq_length` cut the clip's placeholders to 20 where the tower gives 57. Gemma 3n pads or
cuts to that count, Gemma 4 does not, and its published 750 is what the longest clip the extractor takes gives.

**Left:** a real checkpoint, and Metal and AMD devices.

## Run 118 - 2026-12-26 18:20 to 18:45

**Question:** why does Phonon speak no faster on a Radeon 780M than on the CPU beside it?

**Commands:** `inference serve --vulkan -m phonon-31m-en`, a 14.2 s speech request at one seed, three times a build, with
the frame loop and the codec timed apart; the same under `VULKAN_KIT_PROFILE=1`. Platform profile `balanced`.

**Finding:** the codec took three quarters of it, and in it the direct convolution kernels: a thread an output, each
channel read from a cache line of its own. `conv_transpose_f32` took 150-240 ms a call, `conv2d_f32` ran at 1-2% of its
compute bound. Bf16 convolutions already ran as matmuls over an unfolded input; f32 ones now do too, a one-step kernel
over the input as it lies, and a one-row transposed convolution as a matmul and an overlap-add (`conv_fold`).

| | request | codec | frame loop |
| --- | --- | --- | --- |
| CPU | 2.07-2.20 s | 1.47-1.54 s | 0.68-0.71 s |
| before | 2.31-2.39 s | 1.74-1.80 s | 0.52-0.57 s |
| as matmuls | 1.03-1.08 s | 0.44-0.47 s | 0.55-0.61 s |
| the fold's input in reading order, one-step kernels from 16 channels | 0.78-0.86 s | 0.28-0.33 s | 0.49-0.51 s |

- The products run off the matrix cores (`matmul_f32_exact`), which would round the audio's inputs to f16. After the first
  step the audio was within 5e-5 of its peak of the old kernels'.
- The fold first read its products a row a step (62 ms a call at 12.3M outputs); the product transposed puts them in order.
- The flow head's time embedding, the same every frame, is now computed once a chunk of text.

- PP-DocLayoutV3's tiny model then left its tolerance (boxes off by 0.12). The convolutions were not the cause: with
  every f32 product exact, both the old and the new kernels are within 3e-6 of the CPU, and without, the old ones jump as
  far on two of five inputs nudged by 1e-7 to 3e-6. Matrix cores round the products' inputs to f16, and a box is where its
  mask passes a threshold. The model now runs its products exact. At its published size (random weights, 800 x 800, 300
  queries) a page takes ~450 ms, from ~985 ms; without exact products it would take ~380 ms.

**Left:** 16-bit transposed convolutions, dilated ones, 2D ones, and unfolded f32 inputs past 512 MiB stay on the direct
kernels. The frame loop is single-row products now. Measured on this GPU alone.

## Run 119 - 2026-12-26 19:10 to 20:15

**Question:** which other models does the matrix cores' f16 rounding of f32 products tip over a cutoff, as it did
PP-DocLayoutV3 (Run 118)?

**Commands:** the `vulkan_*matrix_matches_its_gap_list` tests, F32 alone, under 21 draws of the tiny models' weights, with and
without every f32 product exact (temporary switches); 122 cases, on the Radeon 780M. Not every checkpoint takes its weights
from the seed switched (Inkling 2's does not).

**Finding:** one more, PP-DocLayoutV4. Its queries are the top scores, and in one draw of 21 rounding swapped the 31st for a
near-equal one, a box elsewhere on the page (0.43 off; ~6e-4 in most other draws). It now runs its products exact: within
2e-6 in every draw. At 800 x 800 with 300 queries (random weights) a page takes ~425 ms, from ~345 ms.

The others that jump, left as they are:

- MoE models (Qwen3-VL-MoE, ERNIE 4.5 MoE, OLMoE): 0.02-0.05 in a draw or two, with exact products as well. Probably an
  expert swapped by the rounding upstream of the exact router; not confirmed. Qwen3-VL's vision tower runs in bf16 on Vulkan by design.
- Nemotron-3's diarizer, 0.04: f16 weights on Vulkan and bf16 inputs on the CPU, both measured on real audio before.
- Qwen3.5, Flash-Next, Fish Realtime, Silero VAD, Inkling 2: up to 0.05; 2e-4 or less with exact products
  and an f32 CPU KV cache. No swapped choice was looked for in them.

**The matrices compared less than they said.** Decode scoring leaves the prompt's positions without a score; the tests read
those as NaN, the mean over them made the whole decode row NaN, and a row NaN on both sides passed. So no decode row has been
compared since #1268. And `flux_autoencoder` drew its posterior's noise on each device, ~1.3 off against a limit from the
CPU's own ~1.3. A NaN now fails its case, decode rows hold their scores, and the noise is too small to show (8e-4 off).

On AMD the decode rows add no F32 or F16 gap. In BF16 three entries are newly past twice the CPU's error (Jamba 0.060
against 0.021, OLMoE 0.26 against 0.12, IQ4_XS 0.17 against 0.065) and two no longer are (Inkling 2, NVFP4). Their prefill
rows are off too, by a third to two thirds as much, so nothing points at decode itself.

**Left:** the NVIDIA, CUDA and Metal lists under the repaired checks; real checkpoints of the models that jump.

## Run 120 - 2026-12-26 20:22 to 20:34

**Question:** under Run 119's repaired checks, the extras matrix on a 3090 has new decode entries, on Vulkan four of them
F32 (IQ4_XS, IQ4_KT, MXFP4, NVFP4) whose prefill is close. Is decode wrong?

**Commands:** the extras matrix on CUDA and on Vulkan with each row's error and scores printed (temporary); Vulkan again with
residual activations forced on; `vulkan_quantized_op_matrix_matches_its_gap_list` both ways, and the CPU's.

**Finding:** no, it is int8 activations' rounding, which a tiny random model magnifies.

| F32, off the CPU | prefill | decode | decode, residuals on |
| --- | --- | --- | --- |
| IQ4_XS | 1.8e-2 | 8.2e-2 | 2.0e-3 |
| IQ4_KT | 4.5e-3 | 4.4e-2 | 2.9e-3 |
| MXFP4 | 3.0e-3 | 1.0e-1 | 2.0e-3 |
| NVFP4 | 3.4e-3 | 1.7e-1 | 2.5e-1 |

- Vulkan's prefill takes float activations for these types and its decode int8 ones. One product is 3.6e-3 to 3.9e-3 off in
  every GGUF type, 2.1e-4 or less with residuals.
- NVFP4 stays off because the reference is rounded too: the CPU's NVFP4 kernel takes int8 activations up to at least 8 rows
  (3.6e-3 a product) and none at 70, so its decode is 0.26 off its own prefill. Vulkan with residuals is 5.6e-3 off its own.
- Jamba and OLMoE in BF16 are off in decode by what AMD showed (0.060, 0.25), on CUDA as well, with prefill off too.

Dead end: Vulkan's decode was expected to agree with CUDA's, both rounding. They are 4e-2 to 1.7e-1 apart, each rounding its own
way.

Both lists are rewritten. An F32 entry there for a GGUF type says "int8 activations", not "broken".

## Run 121 - 2026-12-26 20:05 to 20:45

**Question:** do the expert models that jumped in Run 119 swap experts, and does it matter in a real one?

**Commands:** routes dumped with `INFERENCE_ROUTE_DUMP`, in Run 119's tiny models at four weight draws each, then in
Qwen3.6-35B-A3B (IQ4_XS experts) with `quantize kld --resident` over 6 chunks of 512 WikiText-2 tokens, and Nemotron Lightning
30B-A3B (Q5 experts) over the 40 chunks of its BF16 original's base. Radeon 780M. "Exact" is every f32 product off the
matrix cores (a temporary switch); "residual" is `--residual-activations true`.

**Finding:** they do, and it does not. In the tiny models each large jump (OLMoE 0.017, Qwen3-VL-MoE 0.023 and 0.045) came
with a swap between near-equal experts; the draws without one stayed under 0.007. ERNIE 4.5 MoE did not jump or swap here.

Qwen3.6, against Vulkan f32 exact with the residual:

| | KLD | routings with a swap |
| --- | --- | --- |
| the same again | 0.0000 | 0 |
| f32 | 0.0053 | 17.2% |
| f32, the reference's routes and weights forced | 0.0005 | 6.7% (its own choices, unused) |
| f32 exact | 0.0055 | 16.9% |
| f32 residual | 0.0056 | 16.8% |
| bf16 | 0.0072 | 23.8% |
| CPU f32 | 0.0061 | 19.7% |

The routes carry nine tenths of the difference, but removing either rounding alone removes none of it: a small change of
any kind swaps about as many near-ties. That says the outputs differ, not that one is worse. Against its unquantized original,
Nemotron says:

| | KLD | over exact with the residual |
| --- | --- | --- |
| f32 | 0.00914 | 0.00030 +- 0.00017 |
| bf16 | 0.00905 | 0.00021 +- 0.00017 |
| f32 exact | 0.00898 | 0.00013 +- 0.00014 |
| f32 exact, residual | 0.00885 | |

So all of it costs at most ~3% of what the quantization does, within two standard errors of nothing. No change made.

**Found on the way:** an expert stack that the block kernels don't take falls to the gather path, which copies a matrix per
token and expert. Scoring Qwen3.6 a layer at a time (no `--resident`) asks Vulkan for 96 GiB at layer 35, the first with a
Q6_K down projection among IQ4_XS ones; resident it runs. On the CPU, exact mode and MXFP4 experts take that path: over 30 GB
for a call of 1024 or more tokens.

**Left:** that path's memory; other expert models against their originals.

## Run 122 - 2026-12-26 20:45 to 21:15

**Question:** why does an expert layer of mixed types take tens of GB (#1795), and can it run from its blocks?

**Commands:** `inference bench --device cpu` at 32, 512 and 1024 prompt tokens under a 36 GB memory cap, and `quantize kld
--resident` over 3 chunks of 512 WikiText-2 tokens against an `INFERENCE_CPU_EXACT=1` base; both on Qwen3.6-35B-A3B
MXFP4_MOE. Ryzen 7840U, Radeon 780M.

**Finding:** the file's gate and up experts are MXFP4 and its down experts Q5_K or Q6_K. The CPU's block kernels have both, but
resident MXFP4 was kept off them, and one such projection takes the whole layer to the gather path. That expanded the full
Q5_K stack to floats, then copied a matrix per token and route. MXFP4 now runs from its blocks there, dense projections too:

| prompt tokens | peak before | peak after | prompt T/s | decode T/s |
| --- | --- | --- | --- | --- |
| 32 | 36 GB | 15.7 GB | 0.6 to 9.7 | 0.1 to 8.5 |
| 512 | over the cap | 20.4 GB | 25.9 | 10.0 |
| 1024 | over the cap | 21.8 GB | 26.7 | 10.1 |

Rounding the activations to int8 costs what it does on Vulkan: KLD 0.0062 on the CPU and 0.0051 on Vulkan, over the
unrounded base.

The gather path is left for the exact mode and for types without block kernels. On the CPU it now expands one expert at a
time, and on Vulkan it runs a K-quant stack from its blocks: the streamed scoring that failed at layer 35 in Run 121 completes.

**Tradeoff:** DeepSeek V4's sparse attention is why MXFP4 was exact on the CPU: on its tiny random model, rounding moves the logits
by 0.08 (V4.1 by 1.8), as it changes which keys are picked. The parity tests with MXFP4 weights now set
`INFERENCE_CPU_EXACT=1`. A real V4 was not measured; it does not fit this machine.

**Left:** Metal's gather of a K-quant stack still expands all of it. CUDA's runs from the blocks already.

## Run 123 - 2026-12-26 22:09

**Question:** which of the 3090's MXFP4 gaps close now that the CPU rounds activations as the GPUs do (Run 122)?

**Command:** `cuda_extras_matrix_matches_its_gap_list` and `vulkan_extras_matrix_matches_its_gap_list` on an RTX 3090.

**Finding:** all three on CUDA (now 0.08 in f32 and f16, 0.14 in bf16). On Vulkan only the bf16 one (0.15); f32 (0.15) and f16
(0.18) are still past their limits, which the 780M's are not. No new gap on either.

**Implication:** the lists are rewritten. What stays on Vulkan is of the size of its NVFP4 gaps (0.17 and 0.19).
