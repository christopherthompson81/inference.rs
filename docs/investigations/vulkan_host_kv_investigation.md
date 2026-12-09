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
