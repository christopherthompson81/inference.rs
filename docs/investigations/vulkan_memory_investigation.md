# Vulkan device memory beside the offloaded expert cache (#1294)

Qwen4-35B-A3B UD-Q5_K_S, RTX 3090, offloaded experts. Question: where does Vulkan spend the ~2 GB more than CUDA that
#1294 reports, and how much of it can go back to cached experts?

Method: VRAM from `nvidia-smi` every 100 ms, the desktop's use before the run subtracted ("base"). Scratch scripts:
`peak.sh` (`bench`, 28K prompt), `serve_peak.sh` (`serve`, a ~40K-token prompt and 16 tokens; `SLOTS`/`CHUNK` pin
`--moe-expert-cache` and `--max-prefill-chunk-tokens`), `trace.py` (after-load plateau and peak).

## Run 1 - 2026-12-14 21:05

Confounds first. Default plans differ in slots (CUDA 208, Vulkan 192-196) and in the prompt chunk the planner hands the
spare memory to (CUDA 1,536, Vulkan 1,024 at default; pinned at 192 slots CUDA 8,192, Vulkan 2,048), and the desktop's
own use moved between runs (764-1,982 MiB). Pinning only the slots leaves the chunks unequal, so it compares nothing.

Equal settings, `serve_peak.sh` with `SLOTS=192 CHUNK=1024`, 40,208 prompt tokens, base 764 MiB:
```
          after load   peak        peak over load   prompt
CUDA      19,493 MiB   20,397 MiB     +904 MiB      15.2 s
Vulkan    20,431 MiB   22,691 MiB   +2,260 MiB      15.5 s
```
The gap is real: ~0.9 GiB already after load, ~1.35 GiB more during a long prompt. Of the latter, a long prompt's
staged experts (two layers x 64 uncached x ~2.1 MB, ~270 MB) are a part.

Allocation sites on Vulkan (probe, removed: every new device allocation of 4 MiB or more with its call site, `bench`
28K at 192 slots): expert cache 120 stacks, 15.74 GiB (2.1 MB an expert x 192 x 40); embedding and output head 2 x 515
MiB (Q8_0; CUDA keeps the embedding on the device too unless asked); per-layer tables 30 x 20 MiB; recurrent pool 240
MiB; paged KV 228 MiB. Churn over the run: engine forward temporaries 9.3 GiB in 148 new allocations, staging 4.0 GiB
in 99. The kit's live pool buffers (profiler) are ~1.6 GB during the prompt, 64 and 128 MiB temporaries the largest.

Next: what Vulkan holds after load that CUDA does not (warmup temporaries kept by the pool's `STALE_KEEP_BYTES` 1 GiB?
driver memory outside the kit?), then the prompt's extra (temporaries held to their batch's fence).

## Run 2 - 2026-12-14 21:15

Where Vulkan's extra sits (probes, removed; `serve_peak.sh SLOTS=192 CHUNK=1024`, `VULKAN_KIT_PROFILE=batches`):
- Outside the kit (driver, pipelines, descriptors): `nvidia-smi` minus the kit's held bytes, ~280 MiB after load, ~570
  at the prompt's peak.
- The pool's idle device bytes (its free lists, a probe mirroring `Pool::device_bytes`): 648 MB right after load
  (warmup temporaries), 1.5 GB at the prompt's window ends, up to 2.46 GB within them, while the same windows made
  ~2.3-3.0 GB of new allocations.
- The pool's keep limit is not it: `STALE_KEEP_BYTES = 0` gave the same after-load and peak to the MiB (`release_idle`
  does not run between load and the prompt).

The cause is the allocator's policy: a miss takes fresh device memory while `device_free()` exceeds the request plus
`ROOM_MARGIN_BYTES`, and waits on the oldest batch only below that. So Vulkan grows into whatever headroom the plan
leaves, and the planner keeps that headroom on purpose (`VULKAN_ACTIVATION_RESERVE_BYTES`, 2 GiB).

Without that reserve (probe build `VULKAN_ACTIVATION_RESERVE_BYTES = 0`; the stock planner shrinks a requested 208 or
216 back to 192), 208 slots, CHUNK 1024:
```
                        after load   peak        over load   40K prompt
Vulkan 192 (stock)      20,431 MiB   22,691 MiB  +2,260       15.0 s
Vulkan 208 (no floor)   21,747 MiB   22,837 MiB  +1,090       23.4 s (27.6 s profiled: 4,955 waits for room)
CUDA 192                19,493 MiB   20,397 MiB    +904       15.2 s
```
Decode (`dec_text2.sh`, alternated twice, tok/s story / compiler): 192 slots 120.6 / 117.9, 119.9 / 116.4; 208 slots
119.5 / 120.3, 120.4 / 120.0. So 16 more slots are worth ~+2.6% on the compiler prompt and nothing on the story, and
they fit, but a long prompt then runs 55% slower: its temporaries wait for room instead of reusing freed buffers, which
CUDA's stream-ordered frees allow at once. The memory to win back is the prompt's, and it has to come from reuse, not
from a smaller reserve alone.

Next: which allocations wait (size classes, streams: the staged experts are written on the transfer queue and read on
compute, so they are takeable only once idle).

## Run 3 - 2026-12-14 21:20

Which allocations wait for room (probe, removed; no activation floor, 208 slots, CHUNK 1024; 40K prompt 19.6 s in
this build). 1,484 waits: 160 MiB x448, 256 MiB x420, 128 MiB x264 on the compute stream, 40 MiB x106 on the transfer
stream (staging). At each wait the pool's idle device memory had a median of 880 MiB (max 1,621), of which ~743 MiB
(median) was in classes smaller than the request and none was a takeable class that fit (other-stream fitting: max
160 MiB, captured: 0).

So the memory is there but cut into the wrong sizes: the pool reuses whole buffers of one size class (or up to
`FIT_RATIO` larger), each its own `vkAllocateMemory`, and cannot join two idle 128 MiB buffers into a 256 MiB one.
CUDA's stream-ordered allocator splits and merges ranges of a few large blocks, so the same frees serve any size.

## Run 4 - 2026-12-14 21:28

Stopgaps, same settings (no floor, 208 slots, CHUNK 1024, 40K prompt; stock 192 slots with the floor is 15.0 s):
```
no floor, stock pool                     21.6 s   peak 22,730 MiB
free idle buffers before waiting         17.3 s   peak 22,966 MiB
ROOM_MARGIN_BYTES 512 -> 128 MiB         34.5 s   peak 23,154 MiB
```
Freeing idle buffers of other sizes first (instead of waiting on the oldest batch) recovers half the loss: a free and
a fresh `vkAllocateMemory` per miss still cost. A smaller margin is much worse: allocating near the edge stalls the
driver, as `ROOM_MARGIN_BYTES`'s comment says. Neither is the fix.

Next: suballocate. A few large device blocks allocated once; buffers bound at offsets with best-fit placement and freed
neighbours merged; reuse of a freed range keeps the pool's stream and fence rules. That removes the per-buffer
allocations and makes idle memory of any size reusable, which should let the 2 GiB activation floor shrink to what a
prompt's live temporaries need.

## Run 5 - 2026-12-14 21:34

Suballocation (`crates/vulkan-kernel-kit/src/arena.rs`): pooled device buffers (up to `MAX_POOLED_BYTES`) get their
own `vk::Buffer` bound at an offset of a 512 MiB block, best fit across blocks, neighbours merged as ranges come back.
A range comes back when its allocation drops (its batches finished); the pool's whole-buffer, stream-ordered reuse
stays in front. A pool miss carves a range; else frees the pool's idle buffers (now a `vkDestroyBuffer` and a merge
each) and carves again; else opens a block while the device has room past `ROOM_MARGIN_BYTES`; else waits on the
oldest batch. The barriers are global memory barriers, so a new buffer over an old buffer's range needs no new rule.

`serve_peak.sh`, CHUNK 1024, 40K prompt, base 869 MiB:
```
                                     after load   peak        over load   prompt
stock, 192 (2 GiB floor)             20,431       22,691      +2,260      15.0 s
stock pool, no floor, 208            21,419       22,730      +1,311      21.6 s
arena, 192 (2 GiB floor)             20,365       22,556      +2,191      14.7 s
arena, no floor, 208                 21,352       22,696      +1,344      14.8 s
CUDA 192 (Run 1, base 764)           19,493       20,397        +904      15.2 s
```
The arena makes the floor unnecessary for the prompt's speed: 16 more slots at the same peak as stock 192 and no
slower. The prompt's working set above load is still ~440 MiB more than CUDA's.

## Run 6 - 2026-12-14 21:58

The arena kept, the 2 GiB activation floor now for Vulkan iGPUs only (their buffers are mapped host RAM, outside the
arena). Two kit tests pinned per-buffer device bytes and the stale drain: the arena's miss path had skipped
`drain_stale`, so an earlier phase's idle buffers would have kept their ranges (fixed: it drains first); the device
bytes test now pins blocks (a range back to its block, the empty block freed). New device test: two idle quarter-block
buffers serve a half-block one without a second block; with merging broken on purpose it fails (a second block).

Suite: `--lint --vulkan` 177/178, the one failure an abort with `malloc(): unsorted double linked list corrupted` in
`flash_next_vulkan_kv_on_host_decodes_as_in_vram` (#1218's abort); that test passed 8/8 alone, and three more full runs
passed 178/178, so one abort in five full runs here against one in about three on master this session.

Default plans, `serve_peak.sh` with nothing pinned, 40K prompt, base 866 MiB:
```
            slots  chunk  after load  peak        over load  prompt
Vulkan       200   2048   21,023      22,798      +1,775     14.6 s   (stock: 192-196 slots, 1,024 chunk)
CUDA         208   2048   20,483      21,467        +984     15.1 s
```
Decode at 208 slots (no floor) against stock 192, alternated twice (`dec_text2.sh`, tok/s story / compiler): stock
119.7 / 117.4, 119.7 / 115.7; arena 122.1 / 120.7, 121.7 / 119.4, outputs identical.

Left: Vulkan still holds ~0.9 GiB more than CUDA right after load at equal slots (Run 1: driver objects ~280 MiB,
the staged experts ~235 MiB at 200 slots, and the warmup's temporaries, now in arena blocks), which is what keeps the
planner 8 slots short of CUDA; and the arena grows into the headroom while the device has room for a block, so its
peak sits ~1 GiB under the device's size whatever the plan.

## Run 7 - 2026-12-14 22:18

Why the default plan gives Vulkan 200 slots and CUDA 208 (probes, removed; `load_only.sh`, a server loaded and stopped
with no request; process memory from `nvidia-smi --query-compute-apps`).

Real memory after load at 200 slots, CHUNK 2048: CUDA 20,074 MiB, Vulkan 20,968 MiB (+894). Vulkan's live buffers (a
probe logging each device buffer's creation and drop) come to 20,184 MiB: expert stacks and layer weights 17,952,
embedding + output head 1,035 (Q8_0, as on CUDA), recurrent state 452 (61 buffers), per-layer small weights 470,
`load_serving_written` 253. Beside them: free arena ranges 584 MiB (the warmup's temporaries' holes, in blocks the
long-lived recurrent buffers also sit in; the next prompt's temporaries take them) and ~200 MiB of driver objects.
The F32 storage of the file's unquantized tensors (112 MiB at BF16) adds ~110 MiB.

The planner's terms at 208 slots (probe in `ExpertCachePlan::spare`):
```
          available  cap     model   reserved  cache  offloaded
CUDA      22,936     22,424  20,179  1,296     659    0
Vulkan    23,053     22,541  20,611  1,328     659    258
```
Vulkan sees more free memory; it loses on the model's estimated size (+432 MiB) and the staging charge. The model is
sized in the activation dtype, BF16 on CUDA and F32 on Vulkan (its kernels take F32 activations):
```
          total   non-mapped  layers
CUDA      19,521  1,110       18,411
Vulkan    19,953  1,433       18,519      (200 slots)
```
The layers come from the file's bytes (`layer_resident_bytes`), +108 MiB for F32: about what F32 storage costs. The
non-mapped part comes from the loader's formula, whose embedding and head terms are element counts over whole-number
pack factors: Q8_0 at BF16 floors to 1 (970 MiB each), at F32 to 3 (646 MiB each), against 515 MiB real. Later
adjustments then take CUDA's down to 1,110 and bring Vulkan's up to 1,433, against ~1,034 MiB real on both.

So the 8 slots are a sizing error, not memory Vulkan uses: the non-mapped estimate is off by +76 MiB on CUDA and +399
MiB on Vulkan. Fix to try: size a GGUF's language-model ends (and other non-layer tensors that live on the device) from
the file's bytes, as the layers already are.

## Run 8 - 2026-12-14 22:28

Fix: a GGUF source reports its token embedding's and output head's bytes beside the pack-factor estimate the loaders
charge them (`QuantizedWeightSource::language_model_end_bytes`), and weight-source sizing takes the difference off
the non-mapped size (`AutoDeviceMapSizes::with_source_ends`: not for an embedding already moved to the host, never
below the ends' own bytes, only where the layers are sized from the source too). The loaders' 30 call sites stay.

Default plans after the fix (`serve_peak.sh`, nothing pinned, 40K prompt, base 866 MiB):
```
            slots   chunk  after load  peak     prompt   free at peak
Vulkan     200->204 2048   21,353      22,633   14.7 s   ~1.1 GiB
CUDA       208->216 1024   21,155      22,171   15.0 s   ~1.5 GiB
```
Planner terms at the chosen plan (probe in `spare`):
```
          slots  model   non-mapped  layers  reserved  cache  offloaded  spare
CUDA      216    20,382     655      19,727  1,296     659      0          86
Vulkan    204    20,019   1,171      18,848  1,328     659    277         256    (208: does not fit)
```
CUDA's non-mapped is 655 MiB because serving puts an untied token embedding in pinned host memory by default (`serve`
passes `embeddings_on_host` unless `--no-embeddings-on-host`), which the loader honours on CUDA only; Vulkan keeps
the 515 MiB embedding in VRAM. With the head (515) and the rest (~140) both now match the file.

What still separates the backends' plans (~12 slots): the embedding in VRAM on Vulkan (515 MiB, ~6 slots), the staged
experts (277 MiB), F32 storage of unquantized layer tensors (~105 MiB). Next: an embedding read from host memory on
Vulkan, as CUDA does.

## Run 9 - 2026-12-14 22:46

An untied token embedding in host memory on a discrete Vulkan GPU too: `QTensor::to_mapped_host` moves a Vulkan
weight's blocks into one `exact_host` buffer, which the gather reads over the bus and the CPU side views in place
(`MappedBlocks`, now for every block type the kernels take, not only an iGPU's Q8_0/Q5_0), and the loader's gate
takes discrete Vulkan as it takes CUDA (`serve` asks for it unless `--no-embeddings-on-host`).

Default plan (`serve_peak.sh`, nothing pinned, 40K prompt, base 866 MiB): 204 -> 212 experts a layer, chunk 1,536,
after load 21,495 MiB, peak 23,015 (~0.7 GiB free), prompt 14.9 s. Decode at 204 slots, embedding in VRAM against
host memory, alternated twice (`dec_text2.sh`, tok/s story / compiler): VRAM 122.2 / 120.3, 122.0 / 120.3; host
122.3 / 120.4, 122.1 / 119.9; outputs identical. A step reads one row per token over the bus: nothing to measure.

Where the plans stand (default, same desktop): Vulkan 212, CUDA 216. Left between them: the staged experts (~280 MiB)
and F32 storage of unquantized layer tensors (~105 MiB). Free memory at the peak is lower on Vulkan (~0.7 against
~1.5 GiB): the arena grows into what the plan leaves while a block fits past `ROOM_MARGIN_BYTES`.

## Run 10 - 2026-12-14 23:19

Headroom: Vulkan's prompt peaks higher above load than CUDA's at equal settings (master f12c80e24, `serve_peak.sh`
CHUNK 1024, default slots, 40K prompt): Vulkan 212 slots, +1,520 MiB, 14.8 s; CUDA 216 slots, +1,048 MiB, 14.8 s.

Waiting for finished work before opening a block (probe, removed; up to N waits on the oldest batch, then grow): N =
0, 2, 8, 64 gave peaks of +1,282 to +1,518 MiB, which is the spread of one build's runs. Growth is not the cause.

Capping the arena (probe, removed): it holds 1.5 GiB after warmup and opens two more blocks (2.5 GiB) during the
prompt. Capped at 2,048 MiB the prompt takes 16.9 s, at 1,536 22.8 s, at 1,024 27.3 s (uncapped 14.7 s): the prompt
needs that memory to run at speed. Even capped at 1.5 GiB (no growth after load) VRAM still peaks ~1.3 GiB above load.

## Run 11 - 2026-12-14 23:28

What is live at the prompt's peak (probe logging each 32 MiB+ device buffer's creation, with frames, and its drop):
live buffers +1,217 MiB over load, the new ones being the GDN recurrence's outputs (4 x 112 MiB), the decoder step's
residual streams (4 x 96 MiB), a shared QKV/Z projection's (2 x 96 MiB) and the feed-forward's (3 x 40 MiB). Four at a
time is Qwen4's four hyper-connection streams; each is F32 on Vulkan (`gdn_recurrence` and the rest allocate `count *
4`), where CUDA holds them in BF16, half the size.

So what separates the backends now comes from Vulkan's F32 activations (its kernels take F32), not from the allocator:
- the prompt's working set, about twice CUDA's at the same chunk (~0.5 GiB here);
- F32 storage of the file's unquantized layer tensors (~105 MiB);
- and the staged experts (~280 MiB in the plan), which are the Vulkan offload's own design.
Plans now differ by 4 slots (212 against 216) and the prompt is as fast. Narrowing further means F16/BF16
activations on Vulkan: every kernel, a project of its own.

## Run 12 - 2026-12-26 07:08

Why the Vulkan test suite holds so much VRAM. Sampling each process through NVML while `scripts/local_ci.sh --vulkan`
ran at 16 threads (3090): the card peaks at 17,538 MiB, over 12 GB for 34 of 157 s, and nearly every process holds
~1,132 MiB whatever it computes. Two parts, on a test that needs almost nothing:
- the arena's first block: 1,133 MiB with it, 623 MiB with `VULKAN_KIT_ARENA_CAP_MB=0`;
- opening the kernels' `Context`: ~618 MiB, against 10 MiB for a bare kit device.

Turning off the matrix cores (586 MiB left), cm2 or the int8 matrix types does not explain the second part. Building
the pipelines one at a time and reading the free memory after each (probe, removed) does: 576 MiB go during the 686
plain pipelines, 538 of them at three weight encoders, `quantize_weight` 22, `quantize_k_weight` 170 and
`quantize_iq_k` 346. The encoders keep large private arrays in their shaders; the likely reading is that the driver
reserves scratch memory for every thread the GPU can hold as soon as such a pipeline exists. Every process paid it,
served models included, though only quantizing on the GPU runs those shaders.

So the weight encoders are built on first use, each on its own, and the arena's blocks grow: 32 MiB first, then as
much as the arena already holds, up to the 512 MiB every block had been. The suite again, same sampling: the card peaks
at 7,614 MiB, the median test at 234 MiB (1,132 before), and the tests take 147 s (152 before).

## Run 13 - 2026-12-26 08:56

Do small first blocks slow a large model? One binary with the first block and the growth set by environment (probe,
removed), `inference bench --vulkan`, 128 tokens decoded, each row's two runs a mirrored pair.

Qwen3.8 27B recipe A, 4K prompt: no difference (first token 5.60 and 5.56 s against 5.41 and 5.54 with 512 MiB blocks,
decode 35.6 and 35.6 tok/s against 35.7 and 35.3), peak 22,905 MiB against 23,033 and 23,016.

Qwen4 35B A3B UD-IQ4_XS, experts offloaded, 8K prompt, 32K context:

| Blocks | First token, s | Decode, tok/s | Card's peak, MiB |
| --- | --- | --- | --- |
| 512 MiB each | 5.17, 5.16 | 134.4, 132.7 | 24,371 |
| 32 MiB, then doubling the arena | 5.29, 5.52 | 134.0, 133.3 | 24,367 |
| 32 MiB, then 4 times the arena (32, 128, 512, ...) | 4.43, 4.41 | 132.7, 133.5 | 24,291, 24,323 |

An earlier set of the first two rows (2 iterations a run) had the same order: 5.39 and 5.18 s against 5.47 and 5.45.

So doubling costs the prompt a little and quadrupling makes it 15% faster than before, decode being level throughout.
Why was not traced. A likely reason: the card is full here and an arena that cannot take another 512 MiB waits on
finished work, so what the two smaller blocks add counts, while doubling leaves the arena in pieces too small for the
prompt's larger buffers. Blocks grow by 4. The test suite with that: the
card peaks at 8,559 MiB (17,538 with 512 MiB blocks and every encoder built), the median test at 234, and the tests take
155 s (152), level within a run's spread. What still stands out is the Gemma 3n audio test, 3.9 GiB alone.
