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
