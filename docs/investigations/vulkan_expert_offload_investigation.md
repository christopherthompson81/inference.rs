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
