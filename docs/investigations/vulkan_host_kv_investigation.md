# Vulkan host K/V investigation

`--pa-kv-on-host` on a discrete Vulkan GPU: the model's own attention K/V in host memory the GPU reads over the bus,
as CUDA's (qwen4exp investigation Runs 98-118). Hardware: RTX 3090 (24 GB, PCIe 4.0 x16), 128 GB host RAM.

## Run 1 - 2026-12-09 08:15

Change (branch `feat/vulkan-kv-on-host`): the flag was CUDA's only (a warning elsewhere). Now a discrete Vulkan GPU
allocates the model's own K/V layers in driver-allocated host memory (`Buffer::exact_host`, as the offloaded experts:
no per-submit page validation as an import would have), every layout (Vulkan reads float caches in vLLM's layout, which
CUDA never put on the host); the indexer keys stay in VRAM. Sizing and planning take `maps_host_kv` (CUDA or a discrete
Vulkan GPU). Prompt attention that reads the cache in place re-reads it tile by tile (the dense cm2 prefill and QSA's
masked prefill), so those stage the sequence's used pages in VRAM first (`gather_pages`: `select_b32` over whole-word
pages, any dtype); the gathered paths (long prefill, decode) read their kept cells over the bus as they are.

Tiny-model test `flash_next_vulkan_kv_on_host_decodes_as_in_vram`: dense, masked and gathered prompts, f16 and q8
caches, greedy decode and prompt scoring identical to VRAM (a probe failing `gather_pages` fails it).

Qwen4-35B-A3B UD-IQ4_XS on Vulkan, q8 K/V, 70K context, prompts from wikitext-2 train, 200 tokens greedy:
```
                           VRAM K/V            host K/V
cache in VRAM              770 MB              43 MB
30K prompt                 2,811 tok/s prefill 2,830 tok/s
  decode                   100.3 tok/s         85.3 tok/s (-15%)
64K prompt                 2,019 tok/s         1,300 tok/s (-36%)
  decode                   87.0 tok/s          76.3 tok/s (-12%)
```
The decode cost is the kept cells' gather over the bus each step (CUDA's was +24% before its block cache, Run 99); the
64K prefill's is the gathered prefill (past 16 budgets) reading each row's kept cells over the bus, which CUDA's shared
gather (#1117) copies once a block.

Long context, `--pa-context-len 262144 --pa-kv-on-host`, q8: "Paged K/V in host memory: 4000 MB for 262112 tokens", 160
MB of VRAM for the cache (the indexer keys). A 130K-token prompt: 929 tok/s prefill (146 s with a 200-token decode),
61.3 tok/s decode. Next: the speed of the two gathered paths, CUDA's `qsa_cache` (decode's kept blocks cached in VRAM)
and shared gather (a prompt chunk's distinct kept blocks copied once).

## Run 2 - 2026-12-09 09:10

Question: can the gathered prefill (past 16 budgets) come near the VRAM rate without CUDA's union-hash shared gather?

Change: the staging of Run 1 generalized to a `(rows, pages)` table (`stage_vulkan_host_pages`, each sequence's used
pages copied once, an identity table into the copy), and taken by QSA's gathered prefill too, once a prompt chunk for
all its 64-row slices; past 1 GiB of pages (`MAX_STAGED_HOST_KV_BYTES`) attention reads the host in place. Its cost,
estimated: a chunk copies the context's K/V of each layer (q8 ~10.5 KB a token over 10 layers, ~21 GB/s), ~8 ms per 1K
tokens at 64K and ~2% of a 262K prompt's prefill, against ~274 ms per 1K the host reads cost at 64K.
```
host K/V, 262K load       before        staged
64K prompt prefill        1,300 tok/s   1,992 tok/s   (VRAM K/V 2,019)
130K prompt prefill       929           1,611 (+73%)
```
Decode unchanged (76.2 / 61.2 tok/s at 64K / 130K).

## Run 3 - 2026-12-09 09:40

Change: CUDA's kept-block cache ported (`vulkan_qsa_cache`, registered by the cache engine for host layers of models
whose QSA gathers kept cells): 4,096 slots of 4 cells a layer in 16-way sets, LRU by a device step clock, in the
16-bit-unit `(slots, heads, a, 4, b)` view of the cache Vulkan's gather reads, so float (vLLM layout) and quantized
(HND) caches both take it. Shaders: `qsa_cache.comp` (four phases a dispatch each: advance and clear the miss counts,
look up each aligned group of four kept cells, assign misses to the least recently kept ways, or clear every slot),
`qsa_gather_cached.comp` (hits from the slots, misses from the host into the compact cache and their slot),
`qsa_cache_invalidate.comp` (every K/V write drops the blocks holding its cells); a prefix import clears them all.
The tiny host-vs-VRAM test fails at decode step 3 when hits read zeros (probe, reverted), and passes as is.
```
decode, 200 tokens       VRAM K/V      host K/V      host K/V + block cache
30K                      100.3 tok/s   85.3          98.7 (-2% of VRAM)
64K                      87.0          76.3          84.0 (-3%)
130K                     -             61.2          68.0
```
Prefill unchanged (2,741 / 1,976 / 1,656 tok/s at 30K / 64K / 130K). Both gathered paths now sit within a few percent
of VRAM, as CUDA's do (Run 99: +4%).

## Run 4 - 2026-12-09 17:15

Question: how does Vulkan's host K/V compare with CUDA's on the same model and prompts?

Command: `hkv_cuda.sh` (scratch), the Run 1-3 build (`inference_hkv3`) without `--vulkan`, the same Qwen4-35B-A3B
UD-IQ4_XS, q8 K/V, wikitext-2 train prompts from the same offsets, 200 tokens greedy. Vulkan columns from Runs 1-3.
```
prefill / decode tok/s     CUDA VRAM      CUDA host      Vulkan VRAM    Vulkan host
70K load, 30K prompt       3,451 / 119.8  3,314 / 118.9  2,811 / 100.3  2,741 / 98.7
70K load, 64K prompt       3,072 / 119.5  2,307 / 113.6  2,019 / 87.0   1,976 / 84.0
262K load, 30K prompt      -              3,307 / 115.7  -              -
262K load, 64K prompt      -              2,307 / 111.5  -              1,976 / -
262K load, 130K prompt     -              1,870 / 111.7  -              1,656 / 68.0
```
Findings:
- Against its own VRAM cache, Vulkan's host K/V costs less than CUDA's: prefill -2% at 64K (pages staged once a
  chunk) where CUDA's loses 25% (its gathered prefill reads kept blocks over the bus through the shared gather);
  decode -3% on both.
- The gap to CUDA is not the offload: Vulkan with its cache in VRAM is already 35% behind on the 64K prefill and 27%
  on decode. CUDA's decode stays flat with context (119.8 at 30K, 111.7 at 130K on the host), Vulkan's falls with it
  (100.3, 87.0, 68.0): a per-step cost linear in context, which QSA's fixed kept-cell budget leaves only in the
  indexer's scoring of every key (CUDA's #1117 indexer kernels) and the decode's top-k over its scores.
- CUDA's long prefill could take Vulkan's staging: a 64K prompt's host prefill at 2,307 against 3,072 in VRAM.

Next: profile Vulkan decode at 30K vs 130K to confirm where the context-linear time goes (indexer score, top-k).

## Run 5 - 2026-12-09 18:00

Question: where does Vulkan decode's context-linear time (Run 4) go?

Command: `decprof_ctx.sh` (scratch): `INFERENCE_VULKAN_PROFILE=1`, 262K host K/V load, q8, 1,000 tokens greedy after a
30K and a 130K prompt; `dec_cats.py` sums the profile's pure-decode windows per token.
```
GPU per decode token              30K prompt    130K prompt
total                             10.0 ms       15.0 ms
matmul_f32_dot (indexer scores)   1.04          3.34
qsa_select_cells (top-k)          0.32          1.38
widen_f16 + copy_b16 + index_b32  small         0.93
```
A 130K window: 4.64 s of GPU in 5.0 s (idle between batches 0.36 s), so decode is GPU-bound; the wall's larger gap in
the first parse was the run's trailing idle window. The context-linear ~5 ms is the indexer: off CUDA,
`scores_gemm` gathers every pooled key (`index_select` of both halves, a `cat`, f16 widened to f32) and runs an f32
GEMV per layer (`m=4 n=32768 k=128`, 292 us each, ~57 GB/s), then the top-k over 32,768 scores (138 us a layer).
CUDA's `qsa_scores` reads the f16 keys in place (8 MB a layer at 130K, ~10 us at bandwidth).

Change (branch `perf/vulkan-qsa-scores`): `qsa_scores.comp`, a thread a pool cell, the query rows' heads in shared
memory, the key's two 16-bit halves (f16 or bf16) read in place; `inference_nn`'s `qsa_scores` takes it on Vulkan, and
QSA scores under 16 rows through it as on CUDA. Test `vulkan_qsa_scores_match_the_gathered_sums` (both key types, keys
viewed past their buffer's start, two rows a sequence).

Results, 262K host K/V load, q8 (`qs_ab.sh`, `qs_ab2.sh`; tok/s prefill / decode):
```
                                   Run 3 build       fused scores
30K prompt, 200 tokens             2,770 / 102.6     2,782 / 110.1  (+7% decode)
64K prompt, 200 tokens             1,971 / 86.6      1,950 / 98.9   (+14%)
130K prompt, 200 tokens            1,669 / 67.8      1,629 / 62.0   (outlier, below)
130K alone, 1000 tokens, round 1   1,644 / 69.1      1,539 / 83.1
130K alone, 1000 tokens, round 2   1,610 / 65.2      1,635 / 93.2   (mean +31%)
profiled, 1000 tokens              GPU 15.0 ms/tok   11.8 ms/tok
```
The 200-token 130K reading was the only one below the old build; the alternated 1000-token pairs and the profile
agree on +28-31%. `qsa_scores_f16` takes ~20 us a layer at 130K (was 292 us GEMV plus ~95 us of gather, cat and
widen). Prefill unchanged within noise (its 2048-row chunks keep the GEMM).

What is left context-linear: `qsa_select_cells` at 1.37 ms a token at 130K (138 us a layer over 32,768 scores): one
workgroup a query row, so a decode step's selection runs on one SM of 82. CUDA at 130K decodes at 111.7 tok/s; Vulkan
now ~88. Next: split the decode top-k across workgroups.

## Run 6 - 2026-12-09 20:30

Question: can the decode top-k (Run 5's last context-linear cost) leave its one workgroup a row?

Change: `qsa_select_cells.comp` takes CUDA's two passes past 8,192 pools (`QSA_SELECT_SEGMENT`): a workgroup a
(segment, row) keeps the segment's top `k` scores and blocks in block order (-inf past the visible ones), then a
workgroup a row selects over the `segments * k` candidates (the same blocks and order, as every block of the row's top
k is in its segment's). The radix histogram counts into eight copies, a warp's by its index (the scores share their
top bits, so one copy serialized the atomics). Only under 64 rows (`QSA_SELECT_SPLIT_ROWS`): a prompt chunk's rows
already fill the GPU, and the extra pass cost its 64K prefill ~4% (below). Test
`vulkan_cells_past_a_segment_match_the_reference` (CUDA's case, now shared: 20,000 pools, ties, a padding row).
```
262K host K/V, q8, 130K prompt alone,      fused scores      + split select
1000 tokens, alternated (`sel_ab.sh`)      89.2 / 80.5       104.7 / 103.2   (+22%)
profiled GPU per decode token, 30K / 130K  9.5 / 11.8 ms     9.6 / 10.2 ms
qsa_select_cells at 130K                   1.37 ms/tok       0.60 ms/tok
prefill, split ungated vs under 64 rows    64K: 1,900 / 1,880 vs 1,970 / 1,976; 130K: 1,663 / 1,652 vs 1,643 / 1,641
```
Series on the split build, one fresh server, 200 tokens (prefill / decode tok/s), against Run 4's CUDA host K/V:
```
            Vulkan, Run 3     Vulkan now        CUDA host K/V
30K         2,741 / 98.7      2,667 / 109.9     3,307 / 115.7
64K         1,976 / 84.0      1,970 / 99.9      2,307 / 111.5
130K        1,656 / 68.0      1,643 / 94-104    1,870 / 111.7
```
Decode now loses ~6% from 30K to 130K (CUDA ~4%); what is left of the gap to CUDA is the fixed per-token cost
(9.6 ms of GPU at 30K against CUDA's ~8.6 ms a token), not context. One suite run hung in
`inference-vulkan`'s `memory::tests::two_streams_record_at_once` (44 min, GPU idle) and failed
`vulkan_quantized_cache_scores_as_its_dequantized_rows` once; both pass alone and in a rerun of the whole suite.

## Run 7 - 2026-12-09 16:45

Question: does the full 1M window over a host K/V load and run on Vulkan, and where does 262K stand against CUDA?

Command: `m1_vk.sh` (scratch), master 0586899fa, q8 K/V on the host, prompts from wikitext-2 train, 200 tokens greedy;
`m1_status.sh` logged GPU state every 30 s.

- `--pa-context-len 1048576` fails to load: "PagedAttention KV cache requires 640 MB but only 632 MB is safely
  available after model loading". The 640 MB is the QSA indexer's pooled-key layers (VRAM even with a host K/V); a
  discrete Vulkan GPU's cache budget leaves at least `VULKAN_ACTIVATION_RESERVE_BYTES` (2 GiB) for activations, on
  top of the 512 MB margin. CUDA fits the same 640 MB. That reserve may be needed at 1M: a 2,048-row prompt chunk's
  scores over ~256K pools are ~2 GiB of f32 alone.
- At 1,032,192 it loads: "32256 GPU blocks: available context length is 1032160 tokens", 22.4 GB used after load,
  23.6 GB during the prompt (69-72 C).
- A 263,059-token prompt: 1,177 tok/s prefill (223.5 s), 93.8 tok/s decode. CUDA (qwen4exp Run 107): 179 s
  (~1,464 tok/s), 98 tok/s. Prefill 80%, decode 96%.

Stopped before the 983K prompt: parity over 0-262K comes first. From Runs 4-6 and this one (host K/V, q8; Vulkan vs
CUDA): prefill 81% at 30K, 85% at 64K, 88% at 130K, 80% at 262K (97% at 12K with an f16 cache, speed log Run 54);
decode 95%, 90%, ~89%, 96%. Next: profile the 64K prefill on both backends, the q8 prompt attention first suspect
(`paged_prefill_cm2_quant` ~21-24 TFLOPS against the f16 kernel's ~29-39, speed log Run 49).

## Run 8 - 2026-12-24 17:01

Question: does `--pa-kv-on-host` move an MLA model's latents on CUDA, and do the planner and the cache count alike?

Command: `cargo nextest run` over inference-nn, inference-core and inference with `cuda`, `-E 'test(a_host_cache) +
test(host_latents)'`, first with the old rule, then with one rule for all; the same model tests with `vulkan`.

- Old rule: no. The cache was mapped only in fattn's HND layout, so with the flag an MLA cache of 128 tokens kept 360,448
  bytes in VRAM where 65,536 (its auxiliary layer) were due. The planner counted 0 for every model.
- That 0 was also wrong for Qwen4 and Qwen3.8-Flash-Next: the indexer's keys and the block cache stay in VRAM (36 MiB for
  one sparse layer at 64K). The planner read the wrong flag for the block cache, which it meant to count.
- The automatic device map did the opposite and charged a host K/V to the GPU.
- Now `layer_kv_is_on_host` decides for the cache, the planner, the cache sizing and the device map, in every layout. The
  latent kernels only take pointers: DeepSeek V3.2 gives the same log-probabilities and tokens with its latents mapped
  as in VRAM, with an indexer that keeps every token and one that does not. K/V in vLLM's layout (V wider than K, on
  CUDA) is mapped too, which the allocation test checks; no model ran with it.
- Discrete Vulkan mapped every layout already, and its cache is unchanged: 15 of 15 host K/V, DeepSeek and GLM tests pass.

Left: K/V whose V is wider than its K is counted at twice the wider one, so more than it takes. An MLA model's decode speed
over the bus was not measured.
