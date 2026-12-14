# Sliding-window KV storage

Issue #1127 (filed by another party): every paged layer gets the full `num_gpu_blocks`, sliding-window layers
included. Attention is windowed (a sliding layer's block table is the full table trimmed to its window), but the
allocation is not: Gemma-4-12B (40 sliding layers, window 1024, 8 KV heads x 256; 8 full layers, 1 KV head x 512)
needs ~6 GB of KV at 42K context where window-sized storage for the sliding layers needs ~0.5 GB.

## Run 1 - 2026-12-08 01:00

Question: what does a general fix (every sliding-window model, not one model's ring) take here?

How it works today:
- one `KVCacheManager` (`paged_attention/kv_cache_manager.rs`, a port of vLLM v1's manager) and one `BlockPool`; a
  sequence's block ids index every layer's cache tensor; one slot mapping writes every layer
- `CacheEngine::allocate_gpu_cache` gives every paged layer `num_gpu_blocks`
- the input metadata carries a global `sliding_window`: `block_tables` is the full table trimmed to the window
  (`DecodePagedRows::paged_block_tables`), `full_block_tables` the whole; the paged attention layer reads the trimmed
  one where its `sdpa_params.sliding_window` is set
- only the null block of vLLM's sliding-window manager was ported (`BlockPool::null_block_id`), none of its logic

The proper fix, as vLLM's hybrid manager: KV cache groups. The sliding layers form their own group with their own
block-id space, physical tensors and block tables; a sequence's sliding blocks that fall out of the window (by more
than a prompt chunk and a verify's depth) go back to the group's pool, their table entries replaced by the null
block. Points that need care:
- every attention backend indexes caches by block id: a group's layers need the group's tables and slot mapping
- a prompt chunk's first query attends a window back from the chunk's start: keep window + chunk + one block
- prefix caching: a sliding block outside the window is gone, so a prefix hit holds only where the group still has
  the last window's blocks cached (vLLM's rule); the prefix store persists both groups
- speculative verify rolls back a few positions: freeing lags by the verify depth
- memory: two pools with their own tensors (the groups' per-block bytes differ: Gemma 4's full layers are 1 x 512 a
  head, its sliding 8 x 256), the sliding pool sized for the planned sequences' windows, the rest to the full group

Phases (a PR each where they stand alone):
1. per-layer group from the model config (`layer_sliding_window`), the cache engine's per-group tensors and the
   planner's per-group sizing; the sliding group still as large as the full one (no behaviour change)
2. the scheduler's per-group managers and pools, per-group block tables and slot mappings in the metadata, the
   attention layer reading its group's; freeing out-of-window blocks; the sliding pool sized to the windows
3. prefix caching and the prefix store across groups
4. the planner's context for SWA models from the full group's cost (e.g. Gemma-4-12B at 42K on 12 GB)

## Run 2 - 2026-12-06 18:30

Question: with phases 1 and 2 wired for Gemma 4 (the sliding group's own pool, block map, sliding slot mappings and
tables, the layer writing and reading its group's), does Gemma-4-12B (QAT Q4_0 GGUF, the issue's model) give the same
output as before, and what does the cache take?

Setup: `scratchpad/swa/run.sh` serves the model and runs a prompt script; A/B is one build with the pool on and off
(an uncommitted env switch returning no group). Greedy, `--prefix-cache-n 0` both ways (the branch disables prefix
reuse with a sliding group; a baseline with hits chunks its prompts differently).

Findings, in order:
- Master's output on this checkpoint is poor either way ("The three smallest prime numbers are" -> "1111..."), the
  same with q8 KV and without CUDA graphs. Gemma-4-12B is `model_type: gemma4_unified_text` with one global KV head;
  separate from this issue. llama.cpp (59b716523) segfaults on load here, so no reference yet.
- First try: CUDA graph replay failed (`sliding_slot_mappings changed optional state`): the precapture fabricates
  rows without the sliding view. Fixed by passing `has_sliding_pool` in the precapture context.
- Then prompts of 5,201+ tokens diverged at the first token; to 3,663 bitwise identical. Cause: a plain decoder's
  prompt step is up to `max_num_batched_tokens` (4096) in one forward, while the pool keeps window + 512 a sequence.
  The second step reads a window back from its start, which the pool had already released (17 of its windowed
  blocks were null). A first forward never reads the cache (it attends its fresh K/V), so a whole prompt in one
  forward was fine. Also moved the window's growth from allocation to the metadata builders (a prompt allocated
  whole would otherwise release what its later chunks read) and admission: a request takes a window's worth of the
  pool when it first allocates, so growth never fails mid-step.
- Fix: the scheduler caps a sequence's prompt forward at the chunk the pool was sized with (512) when there is a
  sliding pool. Pool on (512 forwards) vs pool off at `--max-num-batched-tokens 512`: first-token logprobs bitwise
  identical at 511 ... 7,835 tokens; 200-token greedy generations (graphs on) identical at 8, 1.4K, 7K and 19.6K.
- Six concurrent requests (pool admits four windows): all complete; outputs diverge from serial the same way with
  the pool off (batched decode rounding).
- The device map charged every layer the budget's whole-context tokens, so with sliding layers out of the per-token
  cost it saw 146 GB and refused the default (fit to free memory) load. It now charges a group layer its pool.

Memory (24 GB 3090, BF16 KV):

| | pool off | pool on |
|---|---|---|
| `--pa-context-len 42000` | 13,782 MB | 657 MB + 2,010 MB pool |
| default fit to free memory | 44,512 tokens | 807,008 tokens (12.6 GB + pool) |

Needle (passphrase near the start, asked at the end; only the full layers see it): 42,830 tokens -> correct
("violet harbor 7342"), 43 s. ~110K tokens: CUDA OOM mid-prefill after 95 s, prefill at ~410 tok/s. Pool off cannot
hold that context at all; the OOM is an activation that grows with the context, now reachable.

Next: find the allocation behind the ~110K OOM (chunk-size test running), then phase 3 (prefix caching) and the
planner's context (phase 4), which should also bound the default fit by what activations allow.

## Run 3 - 2026-12-06 19:10

Question: is the ~110K OOM the pool's, and does the needle miss at 106K come from the pool?

- 106,583 tokens, pool on, `--max-prefill-chunk-tokens 128`, BF16 KV: no OOM, 560 s, needle missed.
- Same with q4 KV: pool on 576 MB + 439 MB pool, needle missed; pool off (12.3 GB of q4 KV at 131K) OOMs after 96 s
  even at 128-token forwards, so no reference at that length.
- 76,499 tokens, q4 KV, 128-token forwards, cache 90K: pool off and pool on give the same text, both missing the
  needle. The miss is this checkpoint at long context (or q4 KV), not the pool.
- 76,499 tokens, pool off, 512-token forwards: OOM. The OOM predates the pool: an attention step allocation growing
  with chunk x context (the full layers are head dim 512; the slow long-context prefill, ~410 tok/s at 512 and ~100
  at 128, fits a materialized-scores path). The pool only makes those contexts allocatable.

Next: the prefill attention path for head 512 at long context (its own issue), then phases 3 and 4.

## Run 4 - 2026-12-06 20:00

Question: phase 3 (prefix reuse with a sliding group) and phase 4 (the tuner's context for SWA models).

Phase 3 changes the translation: the global whole-context-block -> sliding-block map assumed a block belongs to one
sequence, which a shared prefix breaks (one sequence releasing its window entry while another still reads it). Each
request now has its own sliding table, index for index with its whole-context one; the builders translate through it.
The sliding pool caches its blocks under the same hashes, and a hit holds only as far back as the pool still caches
the window before its end (vLLM's rule); the scheduler applies that clamp with the media clamps until neither shortens
the hit, and skips reuse where a recurrent validator could shorten it further.

Gemma-4-12B, prefix cache on, pool on vs off (512-token forwards both):
- three prompts sharing 8.7K tokens: the second and third resume from 8,768 cached tokens both ways (prompt 3.3 s ->
  0.05 s), outputs and logprobs identical to pool off
- a three-turn chain off a shorter prefix of the same text: pool off resumes turn 0 from 3,328 cached tokens, pool on
  from none: the sliding pool had evicted that window (it holds 201 blocks; the earlier prompts' early windows went
  first). The different split rounds differently, so turn 0's text differs; turns 1 and 2 hit 3,360 and 3,424 both ways

Phase 4: `tune` priced every layer as the config-level head count x whole context. It now sums each paged layer's own
cache, and a sliding group costs its pool (four windows) once. Gemma-4-31B on the 3090: Q3K context room 23K (the old
formula: about 8K), Q2K 83K.

Left for later: the disk prefix store with a sliding group (import refused, write-through skipped), the long-context
prefill OOM (pre-existing, Run 3), Inkling 2's own window ring onto this group, other SWA families.

## Run 5 - 2026-12-06 21:30

Question: fix the long-context OOM (Run 3), and is the needle miss past ~43K ours?

- A temporary trace of the prefill plans on a 5K prompt: the sliding layers (head 256) take fattn over the paged cache;
  the full layers (head 512) took GatherSdpa: the whole context's K/V gathered and the scores materialized. The plan
  gate checked the dense head-dim list (to 256), while fattn's paged kernels take 512 when query heads share KV heads
  (Gemma 4's full layers: 16 over 1). The gate now asks fattn's paged shapes.
- The prompt preflight then refused 106K (9.86 GB of gather workspace): Gemma 4 reported no prefill features, so the
  preflight priced every layer as a gather. It reports them now.
- First-token KL over 24 prompts (1.4K-22K): gather vs fattn 0.081 (21/24 top-1); the gather path at 256- vs
  512-token chunks 0.110 (22/24). This checkpoint swings with rounding; the kernel adds nothing beyond it.
- 42,830 tokens: 20 s (was 43 s), correct. 106,583 tokens: 82 s at 512-token chunks (was OOM; 560 s at 128).
- llama.cpp 56354d960, same GGUF: "The three smallest prime numbers are" -> "111..." as ours (the checkpoint's).
  Needle: 43K and 76K correct, 106K misses with nearly the same text as ours. Ours at 76K with BF16 KV gives
  llama.cpp's answer word for word; the 76K miss in Run 3 was q4 KV. Past ~100K the checkpoint itself fails.

## Run 6 - 2026-12-06 22:30

Question: does vLLM agree, on the same QAT weights (`google/gemma-4-12B-it-qat-w4a16-ct`, vLLM 0.34.0)?

- The needle prompt of Runs 2-5 used Gemma 3's `<start_of_turn>` markers; Gemma 4's template uses `<|turn>`/`<turn|>`.
  On that off-template prompt vLLM answers garbage at 43K, 76K and 106K.
- Through each engine's chat endpoint with the model's template, thinking off: vLLM and ours give the same prompt
  lengths (42,816 / 76,485 / 106,569 tokens) and both answer "violet harbor 7342" at all three. Ours needs
  `enable_thinking: false` to match vLLM's default; with thinking on, the 40-token budget goes to the thinking channel.
- So Run 5's "past ~100K the checkpoint itself fails" is wrong: the off-template prompt fails there (in ours and
  llama.cpp alike), not the model.
- Prefill: ours 20 / 48 / 82 s, vLLM 26 / 35 / 43 s at 43K / 76K / 106K. Ours is slower past 43K: a lead for the
  head-512 fattn path at long context.

## Run 7 - 2026-12-07 00:30

Question: the rollout beyond Gemma 4. Which models slide, and does the pool keep their output?

Survey: 34 models can slide; only Gemma 4 reported per-layer windows. Most run the shared decoder, whose spec already
held `layer_windows` but handed the cache a `ModelConfigMetadata` with one window. `WindowedModelConfig` (that
metadata plus each layer's window) now comes from `CausalLm::model_config` and from the mixed-window loaders
(`DecoderLayerShape::windowed_model_config`), so the device map, `tune` and the cache see the same windows: Gemma 2/3,
MERaLiON-2, OLMo 3, EXAONE 4/4.5/MoE, Qwen2/Qwen2-MoE/Qwen2-VL/2.5-VL/MiniCPM-o/Qwen3/Qwen3-MoE (where their configs
turn sliding on), and gpt-oss (its own config). Multimodal wrappers forward `model_config` to their text model; the
drafter wrapper (`AuxiliaryPagedKvCacheConfig`) forwards the model's windows, which had dropped Gemma 4's pool when a
drafter attached. Qwen3-MoE's loader passed a window with `use_sliding_window` off; it follows the spec now.
`INFERENCE_RS_SLIDING_POOL=0` turns the pool off for comparing (replacing this log's earlier throwaway patch).

Not covered: models where every layer slides (Mistral, Mixtral, Phi-3, StarCoder2, GLM-4, ...): the group needs a
whole-context layer to keep the block bookkeeping; those need their own change. Gemma 3n, Granite SWA, MUSE Glimmer and
DeepSeek-OCR (whose window keeps the prompt) are left as they are; Llama 4's chunked attention is not a window.

Greedy, 200 tokens, pool on vs `INFERENCE_RS_SLIDING_POOL=0` at 512-token forwards, prefix cache off (3090):
- Gemma 3 4B (Q4_K_M GGUF): identical at 8, 1.4K, 7K and 19.6K tokens; KV at 32K 4,352 MB -> 640 MB + 728 MB pool
- gpt-oss 20B (MXFP4 GGUF): identical at 8, 1.3K, 6.3K and 17.3K tokens; KV at 32K 1,536 MB -> 768 MB + 66 MB pool
  (128-token windows). Raw text without gpt-oss's chat format reads as junk both ways: an equivalence check only.

## Run 8 - 2026-12-11 21:09

Question (#1138): why Gemma 4 long prefill trails vLLM past ~43K. Reproduce on master (dc99c838e).

Command: `scratchpad/swa/serve.sh BIN base --pa-cache-type none` (GGUF QAT q4_0, BF16 KV, default 512-token prompt
chunks), then `needle.py CHARS` (chat endpoint, thinking off, needle mid-prompt, filler wiki_b + rust_b).

- 39,306 tokens 17.8 s, 67,475 tokens 38.8 s, 95,840 tokens 67.8 s; all answer "violet harbor 7342". Per-token cost
  0.45 -> 0.58 -> 0.71 ms: superlinear as in the issue.

## Run 9 - 2026-12-11 21:30

Question: where the 67K prefill's time goes, ours against vLLM's, by trace.

Commands: `nsys_g4.sh BIN p67 300000 --pa-cache-type none` and `vllm_g4.sh p67 300000` (`nsys launch` the server,
warm with a 20K-character prompt, trace one 67,475-token needle prefill between `nsys start`/`stop`); vLLM 0.34.0 untimed
by nsys with `--no-enable-prefix-caching --max-num-seqs 1 --max-model-len 110000`.

- Ours, 38.9 s: head-512 fattn `<512,512,8,8>` 20.8 s (1,048 calls = 8 full layers x 131 chunks), Q4_0 MMQ 13.3 s,
  head-256 fattn (sliding) 2.0 s, the rest under 0.6 s each.
- The head-512 calls launch 128 blocks a chunk (512 tokens x 16 heads / 64 columns) at one block per SM on 82 SMs:
  1.56 waves. Per SM the tile runs ~434 GFLOPS, x82 = 35.6 TFLOPS, the 3090's dense f16 rate with f32 accumulation:
  compute-bound at peak, the loss is the half-empty second wave. Stream-k is off: the Ampere rule takes it only below
  75% wave fill (here 78%); only the last partial chunk (82 blocks) used it.
- vLLM, traced 50.3 s: TRITON_ATTN forced ("heterogeneous head dimensions ... FA4 not available"),
  `kernel_unified_attention` 28.2 s over all 48 layers, Marlin W4A16 20.9 s; 2,496-token chunks.
- vLLM untraced: 39,306 tokens 23.1 s, 67,475 50.6 s, 95,840 88.1 s (ours 17.8 / 38.8 / 67.8). Ours is faster at
  every length. Run 6's vLLM times (26 / 35 / 43 s) do not reproduce: those prompts share their filler opening and
  vLLM caches prefixes by default, so its longer prompts likely restored most of the shorter one's K/V while ours ran
  with no prefix cache. #1138's premise is that measurement.

## Run 10 - 2026-12-11 21:46

Question: does stream-k fill the head-512 tail wave, and at what cost elsewhere?

Change: fattn's launch takes stream-k on pre-Ada NVIDIA when a tile covers at least 64 KV tiles (2,048 keys at
`nbatch_fa` 32) and the waves are under 90% full (the old rule: under 75%, any length).

- Gemma 4, same needle runs: 39,306 tokens 17.2 s (17.8), 67,475 37.0 s (38.8), 95,840 63.6 s (67.8); all correct.
- Trace at 67K: head-512 fattn 20.8 -> 18.5 s plus 0.17 s of `stream_k_fixup_general`, 82 blocks a call; the chunk
  at ~60K context 36.4 -> 32.2 ms. Half of the ideal 22% (a full tail wave): with all 82 SMs streaming the same K/V at
  once each tile runs slower than the 46 of the old tail wave did, so the kernel is partly bandwidth-bound here.
- Qwen3.6-35B-A3B-NVFP4 (head-256 full layers), three ~29K prompts, alternating builds: 4,153-4,166 tok/s before,
  4,231-4,241 after (+1.9%).

Reading: ours was already ahead of vLLM (Run 9); this widens it to 26-28%. A wider tile (all 16 heads of the KV head,
128 columns) would halve the K/V traffic, but at head 512 its Q tile alone (128 KB) overflows Ampere's 99 KB of
shared memory, so that is not a config change.

## Run 11 - 2026-12-11 22:10

Question: does Gemma-4-12B run on Vulkan, and where does it trail CUDA? Short prompts first, then longer.

- master (7a9dfd5a5) on `serve --vulkan`: every request fails, "paged decode of 16 heads over 1 kv heads, head size
  512". `paged_decode_h512` (written for Gemma 4 26B-A4B's 8 query heads a kv head) caps the group at 8: its shared
  memory (f16 query stage, 37 KB key/value tile, scores) stays under 48 KB only to 8 heads. The 12B's full layers
  have 16 over 1. Now a larger group splits over workgroups (`head_splits` push constant: workgroup row y is kv head
  y / splits, query heads from (y % splits) x 8; each split reads the kv head's keys and values). Test case (32 heads
  over 2 at 512) added; dropping the split's head offset fails it ("head 512: 0 vs -0.45").
- Short prompts (`short.py`, greedy, thinking off): coherent on Vulkan; same as CUDA for the first lines, then small
  wording drift (f32 activations and f16 staging against CUDA's bf16).
- `dec.py` (512 tokens): Vulkan 69.1 / 68.8 tok/s, CUDA 97.7 / 97.9.
- `needle.py`: 978 tokens 0.6 s (CUDA 0.4), 5,212 tokens 3.2 s (1.6), 18,631 tokens 21.7 s (6.6); all correct. Vulkan's
  prefill grows superlinearly: 0.61 ms a token at 5K, 1.16 at 18.6K.

## Run 12 - 2026-12-11 22:58

Question: why is Vulkan's Gemma 4 prefill superlinear (Run 11), and how much of it is the head-512 attention kernel?

- `VULKAN_KIT_PROFILE=1` at 18.6K: `paged_prefill_cm_h512` (the cm1 wide build) 9.0 ms a dispatch, ~5 TFLOPS.
  llama.cpp runs cm2 at head 512 with 32x32 tiles. Added `paged_prefill_cm2_h512{,_quant}.comp`: the cm2 kernel
  parameterized by head size (`CM2_HS`) and rows (`CM2_BR` 32), with K and V staged into one aliased tile
  (`CM2_ALIAS_KV`: V restaged after the scores) to fit 48 KB of shared memory. 3.67 ms a dispatch. 16-heads-a-kv-head
  case added to the prefill tests; skipping the V restage fails `..._matches_each_row_scored_alone`.
- Needle with cm2 h512: 18,631 tokens 16.0 s (21.7), 39,306 81.7 s. The profile at 39K: GPU busy 33.2 s of 81.2 s
  wall; every 5 s window ~3 s idle in ~4,500 gaps of 0.1-1 ms. `VULKAN_KIT_HOST_PHASES=1`: `alloc` ~520 us a
  dispatch, everything else ~20 us. Split further (temporary timers in `Buffer::placed`): waiting on the oldest batch
  for room ~180 us, `make_room` freeing idle buffers ~150 us, fresh `vkAllocateMemory` ~165 us, a dispatch each.
  `perf`: half the host samples in libnvidia-glcore. So the pool was churning: no room beside the cache.
- Smaller cache, same binary: `--pa-memory-mb 10188` (1 GB under the default 11,188) or `--pa-context-len 65536`:
  39,306 tokens 34.1 s. 67,475 77.4 s, 95,840 136.5 s with a just-sufficient 131K cache too, peak 15.4 GB.
- The working set grew with context. Tracing large `zeros` found it: `preallocated_seq_cache` allocates each request
  a zeroed `(1, kv heads, context, head)` K and V for every `KvCache::Normal` layer (Gemma 4's 8 full layers: f32,
  37 MB each at 18.6K, ~1.6 GB at 96K). Only the default scheduler's prompt step loads it; under paged attention
  nothing reads it. Now skipped when the scheduler is paged (`block_size()` is Some).
- Default sizing after: 18,631 tokens 12.6 s, 39,306 33.9 s (81.7), 67,475 77.2 s, 95,840 136.4 s; peak 23.6 GB; all
  correct. CUDA unchanged (17.3 / 37.3 / 63.8 s at 39K / 67K / 96K): its pool absorbed the waste.
- Tried and dropped: stopping the pool's wait-for-oldest-batch once idle buffers would make room (80.6 -> 78.7 s at
  39K, the churn was the cause, not the policy).

Reading: Vulkan now trails CUDA ~2x at 39K-96K (33.9 vs 17.3, 136.4 vs 63.8), decode 69 vs 98 tok/s.

## Run 13 - 2026-12-11 23:09

Question: with the churn gone (Run 12), what holds Vulkan's long prompts at ~2x CUDA, and what holds decode?

- `VULKAN_KIT_PROFILE=1` at 67K: GPU busy ~99% now. `paged_prefill_cm2_h512` 3.5 s of every 5 s window; the q4_0
  matmuls run at 53-66 TFLOPS, so the attention is the gap. 722 head-512 dispatches a window: ~16 a layer a chunk.
  `paged_prefill_in_pieces` cuts a chunk to keep each submit under `PAGED_PREFILL_WORK_PER_SUBMIT` (sized for the
  780M's amdgpu job timeout): at 50K context, 40 rows a piece, 20 workgroups on the 3090's 82 SMs. Now only a unified
  (iGPU) device takes pieces; a discrete one takes the chunk whole.
- Needle after: 18,631 tokens 12.2 s, 39,306 32.7 s (33.9), 67,475 71.7 s (77.2), 95,840 124.0 s (136.4); all correct.
  CUDA 17.3 / 37.3 / 63.8 s.
- llama.cpp Vulkan (56354d960), same GGUF, `-fa 1 -ub 512`: pp512 2,964 t/s, 1,790 @ d16384, 1,207 @ d32768. Fitted
  ~0.337 ms + 15 ns a token of depth: ~25 s for 39K. At ~50K depth its whole chunk takes ~557 ms, ours ~870 (head-512
  attention ~600 of it). Same tiles as ours (cm2, Br 32, Bc 32 at 512), but it loads K and V with
  `coopMatLoadTensorNV` from global memory; ours stages each tile through shared memory, which at head 512 holds one
  4-subgroup workgroup an SM. Reading the paged cache that way is a kernel rewrite, not a tile change: next.
- Decode (`dec.py`): 68.0 / 69.6 tok/s (CUDA ~98). Profile (`INFERENCE_VULKAN_REPLAY=0`, 348 tokens a window): the
  q4_0 matvecs at 83-90% of their bandwidth bound, the q6_K lm_head at 95%. The rest: 1.05 MB of logits read back a
  token with a ~1.3 ms GPU gap behind it (~9% of the 14.7 ms token), and ~1,130 dispatches a token (290 `rms_norm_q8`
  at 3.4 us, 96 each of quantize, add and rope), ~3 ms that CUDA's graphs and fused norms mostly avoid.

## Run 14 - 2026-12-12 07:22

Question: does loading K and V straight from the paged cache into the matrices (as llama.cpp's cm2 flash attention
does with `coopMatLoadTensorNV`) close the head-512 prompt kernel's gap? And how big is that gap kernel to kernel?

- Build `paged_prefill_cm2_h512_direct` (32-position blocks only: a tile is one block, so no table lookup a load).
  K's vLLM layout (`[head/8, block, 8]`) is not affine, so K went through decode callbacks (4-wide,
  `GL_NV_cooperative_matrix_decode_vector`, on the driver and in the SDK glslc 2026.4); V too. The prefill test
  passed at 32-position blocks (it ran only 16-position ones before; the case now runs both), and a dropped `d % 8`
  in the K address failed it. Needle: 18,631 tokens 53.5 s (12.2 staged), 39,306 215.6 s (32.7). Callbacks: ~4x slower.
- V alone direct (`[head, block]` is affine: a strided tensor load, transposed view, constant clamp past the
  context), K staged as before: 16.7 s and 51.8 s. Still slower than staging both. Both variants dropped (patches
  kept in the scratchpad).
- Kernel to kernel: llama.cpp's `test-backend-ops perf` with a local case at Gemma's shape (head 512, 16 over 1,
  512 rows, f16 K/V, prec f32): 3.56 ms at 4K keys, 13.3 ms at 16K, 28.7 ms at 32K: 19-21 TFLOPS. Ours from the
  profile's declared work (Run 13 binary, whole chunks): 15.8-15.9 TFLOPS of useful (causal) work, 28.5 ms a
  dispatch at ~27K average keys, where llama.cpp's would be ~24 ms. The kernel gap is ~1.2x, not the ~1.6x Run 13
  read off whole chunks.
- The rest of Run 13's chunk gap is the matmuls: llama.cpp's q4_0 prompt matmul (m=4096 n=512 k=14336) runs 84-92
  TFLOPS through `_f16acc` cm2 pipelines, f16 accumulation (the 3090's tensor peak with f16 accumulate is twice f32's,
  ~142 vs ~71 dense). Ours accumulate in f32 at 53-66 TFLOPS, near that f32 ceiling. Closing it is a precision
  choice (f16 accumulation over k up to 15,360), to be measured by KLD before taking.

## Run 15 - 2026-12-12 10:12

Question: can the head-512 prompt kernel re-read K and V less (more rows a workgroup) or hide its V loads, and what
holds it back? Variants of `paged_prefill_cm2_main.glsl` (scratchpad, `h512_*.comp`) through
`prompt_attention_variants_compare` at Gemma's shape (512 rows, 16 heads over 1, f16 K/V), 4K and 16K keys. The bench
now prints each build's driver statistics, and a variant entry takes `@pairs` when its workgroup covers other than 32
(row, head) pairs (the declared traffic follows).

- Every cm2 prompt build sits at the 255-register cap with spills: shipped h512 704 B local, the head-256 and
  quantized builds too. The kernel holds Q (BR x 512 f16, 64 registers a thread) and O (BR x 512 f32, 128) as
  workgroup matrices across the loop.
- Row rescale through shared memory instead of a BR x HS smeared matrix: x1.003 / x1.014, same registers. Dropped.
- 64 pairs a workgroup (two 32-row halves sharing each staged K and V tile, 256 threads): x2.01 at 4K, 1344 B local.
  Halving the re-reads loses to spilling two O accumulators.
- Half the output dims a workgroup (every score computed twice, V staged and multiplied for one half): x1.38 / x1.34;
  with 64 pairs x2.34. Diagnose on the half-dims build reads "memory: 80% of the read roofline": the loads stop being
  the problem, the duplicated score work costs more than the halved V.
- Q reloaded from global memory each tile (parked in the workgroup's own partials rows) to free its 64 registers:
  x1.81, 1008 B local. The driver does not hand those registers to anything useful.
- O accumulated in f16 (the f16-accumulate matrix rate, twice f32's on this card): x0.556 at 4K, x0.517 at 16K, 176 B
  local, but error 9.4e-3 at 4K and 1.6e-2 at 16K (tolerance 1e-2, random inputs relative to the largest output),
  growing with context; the unnormalized sum can also pass f16's 65504 on long diffuse rows. llama.cpp's Gemma path
  runs prec f32 (f32 O) too.
- f16 runs folded into the f32 partials every N tiles: N=8 x1.35 (1.0e-3), N=16 x0.98 (1.7e-3), N=32 x0.77 (3.8e-3).
  The folds' global read-modify-write eats the gain.
- Each tile's P V in a fresh f16 accumulator, added into f32 O: x1.43 (3.6e-4). More live matrices, more spills.

Implication: registers bound this kernel, and every layout that adds live matrix state loses; the only win so far is
f16 O, which is a precision trade. Next: a normalized f16 O (a running mean, bounded by max |V|, so no overflow) and
f16 O with 64 pairs (two f16 accumulators cost what one f32 does), then real-model KLD before taking any of it.

Follow-ups (10:31):

- Normalized f16 O (the running mean, rescaled by l_old / l_new each tile, times l into the partials): x0.557 / x0.532,
  240 B local, error 9.1e-3 at 4K but 2.6e-2 at 16K. Safe from overflow, less accurate than the plain f16 sum.
- 64 pairs with f16 O: x1.37 / x1.33, 848 B local. Two f16 accumulators still spill; more rows a workgroup is out
  at head 512 on this register file whatever O's type.
- Where llama.cpp's 1.2x comes from at f32 (Run 14: 3.56 ms at 4K against our ~4.1): its K and V are row-major
  [position, dims] in memory, loaded straight into the matrices with no shared staging or barriers. Ours are vLLM's
  paged layouts (K `[head/8, block, 8]`, V `[head, block]`), which Run 14 showed the tensor loads handle badly.

Implication: at f32 the kernel's levers are used up short of a different cache layout on Vulkan. f16 O is 1.9x on
the kernel; whether to take it is a model-quality question the random-input tolerance can't answer. Measuring it
needs long-context KLD on Vulkan: the `quantize kld --resident` path has no Vulkan device option, and at Gemma's
262K vocabulary a 16K chunk's full logits are 17 GB, so it also needs the tail-only recording (`record_from`) the
engine already has.

## Run 16 - 2026-12-12 11:01

Question: what does f16 O cost the model at long context? `quantize kld --resident` gained `--device` (scored here on
`vulkan:0`), writes its base from records encoded where the head computes them (`record_from`: a 16K chunk's full
logits at Gemma's 262K vocabulary would be 17 GB), sizes its paged cache to the chunk, and loads in the engine's auto
dtype (BF16 forced a BF16 cache, which Vulkan does not take). Base: Gemma 4 12B QAT q4_0 on Vulkan with the shipped
f32 kernel, f16 cache, wikitext-2 test, 3 chunks of 16,384 tokens (scored rows at 8K-16K context: 24,573 positions,
12.9 GB). Writing took 77 s; each scoring ~7 min (the divergence on Vulkan is the slow part).

    target/debug/inference quantize kld --resident --device vulkan:0 --pa-cache-type auto \
      -m gemma-4-12b-it-qat-q4_0.gguf --kld-base base16k_f32.bin --text wiki.test.raw --ctx 16384 --chunks 3

| scored with | mean KLD | median | p99 | same top |
|---|---|---|---|---|
| shipped kernel (self) | 0.00000 | 0.00000 | 0.0000 | 100.00% |
| shipped kernel, q8 KV cache | 0.02552 | 0.00098 | 0.2942 | 96.74% |
| f16 O | 0.09030 | 0.00688 | 1.7276 | 91.87% |
| f16 O, normalized | 0.10580 | 0.00898 | 2.1311 | 90.71% |

- f16 O costs 3.5x what the q8 cache does: dropped, both forms. The f32 kernel's levers stay as Run 15 left them.
- Open: the q8 cache's mean (0.0255) is high for q8 with a small median, a tail; worth its own look. And the reported
  PPL disagrees with the base's (141.38 against 125.75) even at zero divergence: the scored and the reference
  log-probabilities of the target token are picked differently somewhere.

## Run 17 - 2026-12-12 11:34

Question: before moving Vulkan's f16 caches to position-major rows (`[blocks, kv_heads, block_size, head]`, the
`FlashInferHnd` layout Vulkan already gives its auxiliary layers and quantized caches), does the head-512 prompt
kernel gain from reading such rows straight into its matrices, as llama.cpp's does? Variants over the bench's random
cache (same bytes read as position-major rows, so timings hold and the error column does not; block size 32, so a
32-position tile is one block).

| variant | 4K | 16K | registers | local | shared |
|---|---|---|---|---|---|
| shipped (staged through shared memory) | 1.000 | 1.000 | 255 | 704 B | 48,784 B |
| `coopMatLoad` K (column-major) and V (row-major) from the cache | 1.123 | 1.111 | 255 | 864 B | 76,432 B |
| `coopMatLoadTensorNV` (2-D layout a tile, zeros past the context) | 2.678 | 2.601 | 255 | 1,200 B | 76,432 B |
| first row, Q loaded as an f32 matrix and converted, no shared array | 1.454 | 1.398 | 255 | 1,792 B | 68,240 B |
| second row, the same | 2.204 | 2.231 | 255 | 2,272 B | 68,240 B |

- Loading from memory into workgroup matrices takes the driver's own shared memory (~68 KB here), more than our
  staging array did, and spills more: residency and registers both get worse.
- So the layout alone buys this kernel nothing on this driver; llama.cpp's ~1.2x (Run 14) is not explained by its
  loads as written here. Whether its exact shader is faster in our harness is untested.

## Run 18 - 2026-12-12 11:44

Question: what does our CUDA kernel (fattn, `flash_attn_paged`) take at the Vulkan bench's shape? That is the target
the Vulkan kernel should be chasing, not llama.cpp's Vulkan one. `inference-fattn`'s `paged_vs_dense` bench gained a
Gemma 4 full-attention shape (16 heads over 1, head 512) and 512-row prefill rows; bf16 cache in fattn's paged
layout (`[blocks, kv_heads, 32, head]`, position-major), causal over the last 512 rows as the Vulkan bench.

    FATTN_BENCH_FILTER="q   512 kv" cargo nextest run --profile cuda --features cuda --workspace --lib --bins \
      --tests --run-ignored only -E 'package(inference-fattn) & test(/paged_vs_dense/)' --no-capture

| keys | CUDA paged | CUDA dense | Vulkan cm2 (ours) | llama.cpp Vulkan |
|---|---|---|---|---|
| 4K | 2.58 ms | 1.91 ms | 4.1 ms | 3.56 ms |
| 16K | 7.75 ms | 7.46 ms | 16.8 ms | 13.3 ms |

- CUDA is 1.6x ours at 4K and 2.2x at 16K, the gap widening with context: per 1K extra keys CUDA adds ~0.43 ms,
  ours ~1.06 ms. The hardware runs this shape far faster than any Vulkan variant so far.
- (The bench's head-512 decode row has no fattn kernel: "fattn has no kernel for q [1, 1, 16, 512]"; filtered out.)

Implication: port fattn's head-512 structure to Vulkan rather than tune the cm2 one. Next: read which fattn kernel
runs this shape and how it tiles, owns registers and pipelines its loads.

## Run 19 - 2026-12-12 11:46

Question: Run 18's fattn accumulates V·P in f16 (`T_C_VKQ` is `half2`; f32 value sums, `f32_values`, are opt-in and
compiled for head 128 only). So how far is CUDA itself from the Vulkan f32 base of Run 16?

- First try OOMed on CUDA: memory climbed ~2.5 GB/s through the prompt (8.9 -> 23.3 GB) and failed. Gemma 4 called
  `ctx.lm_head`, not `lm_head_scoring`, because its logits are softcapped after the head; so the row scorer never ran
  and every 512-row chunk's full logits (537 MB) were kept for scoring afterwards: 17 GB at 16K. (On Vulkan they went
  to host memory: the 37 GB RSS and slow scorings of Run 16.) `lm_head_scoring` now takes the model's final softcap
  and applies it to each slice before the scorer; Gemma 4 uses it. CUDA scoring after: 34 s for the 3 chunks, 16.6 GB
  peak RSS.

| scored against the Vulkan f32 base | mean KLD | median | p99 | same top |
|---|---|---|---|---|
| Vulkan, f16 O (Run 16) | 0.0903 | 0.00688 | 1.7276 | 91.87% |
| CUDA (fattn f16 V·P sums, bf16 activations and cache) | 0.0786 | 0.00618 | 1.6631 | 92.82% |

- CUDA is as far from Vulkan's f32 kernel as Vulkan's own f16 O is. Vulkan with f16 O differs from the base only in
  O's type, so f16 V·P sums alone cost ~0.09 at 8K-16K context; CUDA's distance is the same size and shape (median,
  p99, same-top), which points at the same cause rather than at bf16. Not yet proven: a CUDA run with f32 value sums
  at head 512 would settle it.
- So CUDA's 2x over our Vulkan kernel at this shape is in large part f16 accumulation, which Vulkan's f16 O matches
  (8.7 ms at 16K against CUDA's 7.75). The open question is a precision policy for both backends, not a Vulkan port.

## Run 20 - 2026-12-12 12:14

Decision (user): attention value sums accumulate in f32 on CUDA too ("when people offer unquantized weights to an
engine, they don't expect a KLD of 0.079 to come back out"). Question: what does f32 cost fattn at head 512, and how
much of CUDA's 0.0786 does it remove?

- The f32 gate (`fattn_mma_f32_values_built`, heads 64/128 without GQA) widened to head 512 at 16+ columns, GQA
  allowed, and kernel selection likewise (experiment, unreviewed). The fattn bench's paged rows take
  `FATTN_BENCH_F32_VALUES=1`:

| keys | fattn f16 sums | fattn f32 sums | Vulkan cm2 f32 (ours) |
|---|---|---|---|
| 4K | 2.13 ms | 11.89 ms | 4.1 ms |
| 16K | 7.79 ms | 47.83 ms | 16.8 ms |

- fattn's f32 sums at head 512 are 5.6-6.1x its f16 ones (the mma kernel's VKQ tile doubles a per-thread footprint
  already at the cap), and 2.8x slower than our Vulkan kernel. For f32 at this shape the Vulkan design is the better
  one; CUDA would want a port of it, not the reverse.
- KLD with the f32 sums at head 512 only (a temporary `TEMP_FATTN_F32_512` switch in `flash_attn_paged`):

| scored against the Vulkan f32 base | mean KLD | median | p99 | same top |
|---|---|---|---|---|
| CUDA, f16 sums (Run 19) | 0.0786 | 0.00618 | 1.6631 | 92.82% |
| CUDA, f32 sums at head 512 | 0.0660 | 0.00527 | 1.2495 | 93.84% |

- Only 0.0126 of CUDA's distance goes; Vulkan's own f16 O cost 0.090 against the same base. The rest of CUDA's is
  elsewhere: bf16 activations and cache (Vulkan runs f32 activations, f16 cache) or the sliding layers' f16 sums
  (head 256, 1024-key windows). Apportioning it needs a reference nearer the truth than either backend: KLDs against
  a base are not additive, and the Vulkan base is itself not exact (f16 cache).

## Run 21 - 2026-12-12 12:37

Question: apportion CUDA's distance (Run 20) against a reference nearer the truth than either backend.

Reference: Vulkan with an f32 cache (temporary `TEMP_VULKAN_F32_CACHE` in `cache_activation_dtype`), so f32
activations, cache and value sums; matmul inputs still f16 as every GGUF engine's are. Bases at 16K (3 chunks, as
before) and 1K (24 chunks of 1024, rows 512-1023). Temporary switches on CUDA: `TEMP_FATTN_F32_ALL` (f32 sums at
heads 256 and 512; gate widened to 256), `TEMP_KLD_F16` (load in f16, so f16 activations and cache).

| scored against the Vulkan f32-cache reference | 16K mean KLD | 16K same top | 1K mean KLD | 1K same top |
|---|---|---|---|---|
| Vulkan f16 cache (shipped) | 0.0046 | 99.01% | 0.0051 | 98.83% |
| CUDA (shipped) | 0.0804 | 92.76% | 0.1330 | 89.39% |
| CUDA, f32 sums at 512 | 0.0679 | 93.78% | | |
| CUDA, f32 sums at 256 and 512 | 0.0715 | 93.35% | | |
| CUDA, f16 activations and cache | 0.0702 | 93.34% | | |
| CUDA, f16 activations and cache, f32 sums | 0.0583 | 93.96% | 0.0927 | 90.79% |
| Vulkan, residual rounded to bf16 between layers | | | 0.0231 | 96.67% |

- CUDA is further off at 1K than at 16K: not a long-context or attention-sum problem. Attention sums and bf16 explain
  about a quarter of it.
- Independent judge: llama.cpp CUDA (56354d960, `-fa on`) wrote a 1K base (`--kl-divergence-base`, same format; its
  PPL 430.28, ours read 437.7 Vulkan / 422.9 CUDA). Against it: Vulkan 0.1043 (f32 cache 0.1032), CUDA 0.1364 (f16 +
  f32 sums 0.1048). All three implementations sit ~0.1 apart at 1K.
- Layer by layer (temporary `TEMP_DUMP_DIR`: each layer's output for the first 512-row chunk), CUDA bf16 against
  Vulkan: ~0.9% relative after layer 0 (bf16's rounding), flat to layer 22, then a few rows (261, 362, 370, 404) blow
  up: cosine 0.99 at layer 24, 0.59 at 32, 0.20 at 41. CUDA f16 against Vulkan diverges more (cos 0.14 at 30), and
  CUDA bf16 against CUDA f16 as much as either against Vulkan, at the same rows.
- Rounding only Vulkan's residual stream to bf16 between layers: 0.0231 against its own f32 run. Gemma 4 amplifies
  activation rounding at some positions; Vulkan's f32 activations are stable (its f16 cache costs 0.005).
- CUDA in f32 could not run: no f32 paged cache for fattn ("prompt KV gather requires 178257920 bytes ...
  workspace limit of 0"), and an f16 cache under f32 activations fails the cache write ("reshape_and_cache_flashinfer
  requires matching activation/cache dtypes").

Reading: CUDA's (and llama.cpp's) distance is mostly half-precision activations throughout the layer (bf16 or f16
alike: the model is sensitive at a few positions), with the attention sums a smaller part. Vulkan's f32 activations
are what keeps it near the reference. Not yet shown: that CUDA with f32 activations lands near Vulkan.

## Run 22 - 2026-12-12 13:23

Question: does CUDA with f32 activations over an f16 cache (Vulkan's precision) land near the f32-cache reference?

Temporary changes to run it: CUDA's cache write casts K/V to a half cache's dtype (`write_kv_cache`), fattn paged
prefill accepts an f32 query (`fattn_paged_prefill_supported`), `TEMP_KLD_F32` loads in f32, `TEMP_CUDA_F16_CACHE`
keeps an f16 cache under f32 activations. `TEMP_NO_MMQ` sends q4_0 prompt matmuls (plain, fused QKV, fused FFN) to the
dequantize-to-f32 matmul instead of MMQ, which quantizes activations to q8_1. All against `base1k_f32cache.bin`:

| CUDA configuration | mean KLD | median | p99 | same top |
|---|---|---|---|---|
| shipped: bf16 activations, MMQ, f16 sums | 0.1330 | | | 89.39% |
| f32 activations, MMQ, f32 sums | 0.0901 | 0.0120 | 1.739 | 90.80% |
| f32, MMQ except fused QKV/FFN, f32 sums | 0.0788 | 0.0084 | 1.561 | 91.89% |
| bf16, no MMQ anywhere, f16 sums | 0.0583 | 0.0045 | 0.938 | 93.26% |
| bf16, no MMQ anywhere, f32 sums | 0.0676 | 0.0046 | 1.145 | 92.98% |
| f32, no MMQ anywhere, f16 sums | 0.0066 | 0.00004 | 0.047 | 98.65% |
| f32, no MMQ anywhere, f32 sums | 0.0053 | 0.00003 | 0.048 | 98.79% |
| f32, Marlin packed affine (f16 inputs, weight copy) | 0.0082 | 0.0001 | 0.063 | 98.51% |
| (Vulkan shipped, for scale) | 0.0051 | | | 98.83% |

Layer dumps with no MMQ anywhere and f32 activations: layer 0 rel 0.0002 against Vulkan (was 0.008), layer 47 cos min
0.9998 (was 0.71). With MMQ the q/k/v projections alone differed by 0.5%: MMQ's q8_1 activations.

Speed (`inference bench`, 4096 prompt, 128 decode, dev build):

| CUDA configuration | prefill tok/s | decode tok/s |
|---|---|---|
| shipped bf16 + MMQ | 3274 | 99.2 |
| f32 + MMQ | 3128 | 97.6 |
| bf16, no MMQ | 721 | 94.9 |
| f32, no MMQ | 714 | 93.2 |
| f32, no MMQ, f32 sums | 671 | 93.1 |
| f32, Marlin f16 inputs | 2046 | 93.3 |

Reading: CUDA's distance is two equal causes, MMQ's q8_1 activations (~0.06) and bf16 activations (~0.05); with both
gone it matches Vulkan (0.0053 vs 0.0051), and f32 attention sums are then worth only 0.001. f32 activations cost ~4%
prefill, ~2% decode. The cost is all in the matmul: the dequantize fallback is 4.5x slower, Marlin (f16 inputs, f32
accumulate) is 0.62x but needs a second weight copy. Not measured: decode's MMVQ also quantizes activations to q8_1;
the KLD here scores prompt rows only.

## Run 23 - 2026-12-12 14:25

Question: a CUDA prompt matmul at Vulkan's accuracy that beats Marlin (2046 tok/s, KLD 0.0082) without a weight copy.

Same setup as Run 22 (f32 activations, f16 cache, f16 attention sums unless noted), against `base1k_f32cache.bin`;
speed from `inference bench`, 4096 prompt, 128 decode.

Correction to Run 22's plan: on the 3090 (GeForce) f16 mma with f32 accumulate runs at a quarter of the int8 rate,
not half, so an f16-input kernel tops out near Marlin. MMQ itself runs ~72 TOPS of the int8 peak: its per-mma float
epilogue (`sum += C*dA*dB`), not the mma, bounds it.

| CUDA prompt matmul | mean KLD | p99 | same top | prefill tok/s | decode tok/s |
|---|---|---|---|---|---|
| dequantize to f16 per call + cuBLAS (f16 in/out, f32 compute) | 0.0091 | 0.066 | 98.34% | 1628 | 93.7 |
| f32 matmul on f16-rounded activations (f32 out) | 0.0062 | 0.060 | 98.60% | | |
| MMQ twice in tensor ops: q8_1 + MMQ of the q8_1 residual | 0.0072 | 0.054 | 98.64% | 1186 | 92.3 |
| residual MMQ kernel, second pass per weight tile | 0.0079 | 0.058 | 98.65% | 1940 | 97.7 |
| same, residual only on attention projections | 0.0790 | 1.266 | 91.98% | | |
| same, residual only on the FFN | 0.0813 | 1.409 | 91.17% | | |
| residual MMQ, int-combined in the accumulator | 0.0076 | 0.052 | 98.61% | 2146 | 97.6 |
| + residual from the fused GLU quantizer (no GLU round trip) | 0.0076 | 0.052 | 98.61% | 2196 | 97.9 |

- f16 inputs cost ~0.001, an f16 output ~0.003: a kernel must write f32.
- The residual is needed on both attention and FFN projections; either alone stays near 0.08.
- The int-combined form: the activations' residual is stored in steps of the block's scale / 224 (`MMQ_RESIDUAL_SCALE`,
  under 127 even with DS4's half scales), so `C = mma(A, B_hi); C *= 224; C = mma(A, B_lo, C)` then MMQ's one float
  epilogue. Both activation tiles sit in shared memory at once (+18 KB at mmq_x 128). Implemented for the formats on
  `vec_dot_q8_0_q8_1_mma`: q4_0 (DS4 scales), q5_0, q8_0, q8_0 tiled (D4).

Reading: the residual MMQ beats Marlin by 7% at a lower KLD (0.0076 vs 0.0082) with no weight copy; against f32 MMQ
(3128 tok/s) it costs 30% of prefill; decode is unchanged (MMVQ). Still open: decode's MMVQ also quantizes activations
to q8_1 (unscored here); k-quants and i-quants have their own dot functions; the default stays undecided.

## Run 24 - 2026-12-12 15:05

Question: how precise is CUDA's decode? Decode runs every matmul through MMVQ (q8_1 activations); Run 23's KLD scored
prompt rows only.

Method: temporary `TEMP_ALL_MMVQ` routes every prompt matmul through `fast_mmvq::plain` in chunks of 8 rows (MMVQ's
batch limit), with `TEMP_NO_MMQ` so the fused QKV/FFN take it too. Teacher-forced decode computes each row and its
K/V the same way, so the prompt KLD measures decode precision. Against `base1k_f32cache.bin`, f32 activations:

| decode path | mean KLD | median | p99 | same top |
|---|---|---|---|---|
| MMVQ as shipped | 0.2273 | 0.0427 | 4.791 | 84.07% |
| (bf16 activations, MMVQ as shipped) | 0.2029 | 0.0403 | 3.821 | 84.63% |
| q4_0 dot without the half-precision sum | 0.1007 | 0.0120 | 1.828 | 90.58% |
| + residual columns | 0.0070 | 0.0001 | 0.052 | 98.67% |

Probe (temporary test, real layer-0 activations from the Vulkan dump, |x| up to 796; synthetic 2048x3840 weights;
relative error against the f32 dequantized matmul):

| format | MMQ | MMVQ (8 rows) | MMVQ after the fix |
|---|---|---|---|
| q4_0 | 0.0069 | 0.0135 | 0.0069 |
| q8_0 | 0.0069 | 0.0069 | |
| q4_K | 0.0139 | 0.0068 | |

- Bug: MMVQ's q4_0 dot applied the weights' -8 offset as `8 * s8`, the activation block's sum stored as a half. On
  activations this large a 32-value sum runs to thousands, where a half's step is 2-4. Fixed by an integer offset,
  `dp4a(0x08080808, u)` subtracted from the dot (MMQ already subtracts on the weights). `__vsubss4` on the nibbles
  works too but is not one instruction on sm_86. Same-session A/B, shipped bf16 decode: 98.0 before, 98.1 after.
- q4_K's MMQ is the worse of its two paths (one activation scale per 64 values, D2S6).
- Residual columns: the MMVQ quantizer writes each row's residual (own scale, zero sum: the main block's sum is the
  exact one, so q4_1-style min terms don't count it twice) after the rows; the plain, fused GLU and fused QKV kernels
  take a `residual` flag and add the second dot. Formats with dp4a matvecs only (q4_0, q5_0, q8_0); the row-major
  `mmvq_rows.cuh` launcher takes the flag and ignores it.

Speed, alternating pairs (512 prompt, 256 decode): shipped bf16 98.2/97.6, f32 + residual MMQ and MMVQ 93.7/93.3 tok/s:
the residual costs decode ~4.5%. Prefill with both residuals: 2153 tok/s at 4096.

Reading: CUDA decode on q4_0 was far worse than its prompt path (0.227); the half-sum fix halves it for every user of
q4_0 MMVQ, whatever the activation dtype, at no cost; with f32 activations and the residual, decode lands at 0.007,
level with Vulkan.

## Run 25 - 2026-12-12 15:47

Question: Vulkan's decode precision. Its prompt matmuls on the 3090 run f16 coopmat2 (no activation quantization,
hence 0.005); its decode matvec quantizes activations to q8_1 (`quantize_q8_1.comp`: f32 `d` and `d * sum q`, the
quantized values' own sum, so no half-sum bug).

Method as Run 24: temporary `TEMP_ALL_MATVEC` splits every Vulkan `GgufMatMul::forward_raw` past 8 rows into 8-row
calls, each the decode matvec. `vs_ref.sh base1k_f32cache.bin ... vulkan:0 TEMP_ALL_MATVEC=1`:

    mean 0.10783, median 0.01308, p99 2.2688, same top 90.20%

Reading: Vulkan's decode sits at the same q8_1 floor as CUDA's after the q4_0 fix (0.101); its 0.005 was the prompt
path only. Both backends need the residual (or f16/f32 activations) in decode for f32-level precision.

## Run 26 - 2026-12-12 16:20

Question: does Run 24's residual bring Vulkan's decode to f32 precision, and at what cost?

Change (temporary switch `TEMP_Q8_RES`): `quantize_q8_1.comp` takes a `residual` push word and writes each block's
residual (x less its int8 value) as a q8_1 block of its own, `residual` blocks on: the residuals sit where m more
activation rows would, so readers that don't know of them (MoE matvecs) see the same main blocks. The residual block
keeps its own `d * sum q`, so the offset types' `OFFSET_RATIO * xs.y` adds up over both blocks. `mat_vec_main.glsl`
reads the activation-row count's bit 16 (`RESIDUAL_ROWS`) and adds the residual block's dot (plain, multi, long, GLU,
short rows). The fused quantizers (rms_norm_q8, gated norm, map/hyper, the Q8_0 GLU's Q8_OUT) write no residual, so
with the switch on they are not cached and the matvec requantizes from floats.

KLD as Run 25 (`TEMP_ALL_MATVEC=1 TEMP_Q8_RES=1`, against `base1k_f32cache.bin`):

    mean 0.00558, median 0.00004, p99 0.0557, same top 98.58%   (0.108 without the residual)

Decode, alternating runs (512 prompt, 256 decode, 3090):

| | tok/s |
|---|---|
| plain | 75.5 / 75.6 |
| fused quantizers off (`TEMP_NO_FUSED_Q8`) | 74.4 / 73.4 |
| residual | 68.7 / 67.9 |

HEAD's `mat_vec_main.glsl` against the flagged one, flag off: 76.0 / 74.7 against 75.9 / 76.0, so the runtime bit costs
the default path nothing.

- The residual costs Vulkan decode ~10%: ~2% from losing the fused quantizers (recoverable by writing residuals there
  too), ~7% the second dot itself, against CUDA's ~4.5%.
- `local_ci.sh --vulkan`: 137 of 138; `vulkan_matrix_core_paged_prefill_matches_each_row_scored_alone` passed and then
  aborted at exit ("corrupted double-linked list") under the suite's concurrency; alone it passed 3 of 3. A teardown
  flake to chase separately, not this change (it runs no matvec).

Reading: both backends reach decode KLD ~0.006-0.007 with the residual, against ~0.10 with plain q8_1 activations,
for 4.5% (CUDA) or 7-10% (Vulkan) of decode speed.

## Run 27 - 2026-12-12 17:27

Question: with the residual as a per-model setting (user: "follow the model and its quantizations or configuration";
f32 auto for flagged models on CUDA; a CLI/SDK override), does Gemma 4 land where Runs 23-26 measured, by default?

Change: the temporary switches gave way to `inference_tensor::residual` (a thread-local scope like
`with_bf16_matmuls`), entered around `DecoderPipeline::forward_step` and each CUDA graph capture with
`GeneralMetadata::residual_activations`. That comes from the loader's `residual_activations` hook (Gemma 4: true), over
`--residual-activations <true|false>` / `ModelSpec.residual_activations`. `ResidualDType` resolves `Auto` to f32 on
CUDA for such a model; an f32 activation cache on CUDA is f16, as on Vulkan. Inside the scope, CUDA's MMQ (q4_0, q5_0,
q8_0, q8_0 tiled) and MMVQ (q4_0, q5_0, q8_0) take residual blocks on f32 inputs; Vulkan's int8 matvecs take them on
decode rows (op flag `residual`; the quantized-activation cache keys on it).

Found on the way: MMQ raised a kernel's shared-memory limit once, to its first launch's size, so a residual launch after
a plain one failed ("invalid argument", reported at the next checked launch); now raised to the device's opt-in limit.

KLD against `base1k_f32cache.bin`, no flags:

| | mean KLD | same top |
|---|---|---|
| CUDA default (now f32 + residual) | 0.00763 | 98.61% |
| Vulkan default | 0.00513 | 98.83% |

Speed (4096 prompt; decode 128, alternating pairs), default against `--residual-activations false`:

| | prefill tok/s | decode tok/s |
|---|---|---|
| CUDA default | 2231 | 94.3 / 94.0 |
| CUDA off (bf16) | 3212 | 98.5 / 98.5 |
| Vulkan default | 1854 | 67.9 / 68.3 |
| Vulkan off | 1854 | 76.1 / 75.3 |

Reading: as Runs 23-26: CUDA trades 31% of prefill and 4.5% of decode for 0.133 -> 0.0076; Vulkan 10% of decode
(prefill untouched: its prompt matmuls take f16 activations). The fattn f32-sums gate widening (Run 20) is reverted:
5.6-6x slower at head 512 for 0.013 of the distance; the f32 attention port of Vulkan's design is its own work.

## Run 28 - 2026-12-13 23:05

**Question:** why Gemma 4 12B q4_0's Vulkan prompt KLD against `base1k_f32cache.bin` reads 0.00873 on master
(1692bb470), against Run 27's 0.00513, while CUDA's reproduces Run 27's 0.00763 exactly.

**Bisect** (`git bisect run`, each step `build_cli.sh cuda,vulkan` and `quantize kld --resident --device vulkan:0
--pa-cache-type auto`, good below 0.0065): 0bc72d563 (#1249) and 2f3569137 (#1250) read 0.00513, 9105d6235 (#1251) and
37e9eddee (#1254) 0.00873. First bad: #1251, split K of small-grid dense cm2 prompt matmuls. Its notes measured speed
and determinism, no KLD. Master with the split forced off (temporary `TEMP_NO_SPLIT`): 0.00513 again.

**What splits:** only Gemma's K/V projections on 512-row prompt chunks, both Q4_0: 2048x3840 in 2 splits (K 2048) and
512x3840 in 8 (K 512). Temporary op-level probe at those shapes and 1024 tokens against an f64 product: mean relative
error 4.74e-6 split, 4.73e-6 unsplit; worst 1.97e-5 / 2.00e-5. The split is as precise as the single pass (f32 sums,
f32 partials added in order).

**Is 0.0087 noise?** Precision-neutral perturbations (temporary `TEMP_FORCE_K`), same base:

| change | mean KLD | median | p99 | same top |
|---|---|---|---|---|
| unsplit (Run 27's kernels) | 0.00513 | 0.00005 | 0.0466 | 98.83% |
| shipped #1251 (K/V at K 2048 and 512) | 0.00873 | 0.00006 | 0.1014 | 98.34% |
| every dense matmul split, K 1920 / 1280 / 768 / 256 | 0.0066 / 0.0058 / 0.0053 / 0.0060 | 0.00005-6 | 0.048-0.058 | 98.57-98.75% |
| K/V split only, K 2048 / 1024 / 1280 / 768 / 512 | 0.0048 / 0.0128 / 0.0057 / 0.0033 / 0.0062 | 0.00005 | 0.022-0.194 | 98.22-99.05% |
| K/V split only, K 1024 again / 1536 / 1792 / 256 | 0.0128 / 0.0070 / 0.0133 / 0.0058 | 0.00004-5 | 0.052-0.219 | 98.14-98.69% |
| K/V through the split path, one split (K 3840, control) | 0.00513 | 0.00005 | 0.0466 | 98.83% |

K 1024 looked like the odd one out at first; checked before calling it noise. The probe again, every row and every
fifth token at 512 tokens: mean relative error 4.853e-6 (K 1024), 4.854e-6 (2048), 4.853e-6 (512), 4.857e-6 unsplit,
worst 2.6-2.9e-5 for all. K 1024 repeats exactly (deterministic), and K 1792 lands beside it (0.0133). Ten draws
spread 0.0033-0.0133 with no gap; the one-split control through the same path gives back 0.00513.

- K/V rounding moves the mean KLD from 0.0033 to 0.0133 (4x) and p99 10x with the median fixed at 5e-5: the mean is a
  handful of positions where Gemma amplifies rounding (Run 21's layer dumps: rows 261, 362, 370, 404 blowing up past
  layer 22). Shipped 0.0087 is one draw inside that spread, not a precision loss. Nothing to revert.
- The base was written by the unsplit kernels (f32 cache), so 0.00513 was one draw too, with no claim to be the floor.
- Consequence for Runs 22-27: single-run differences below ~2x in Gemma 4's mean KLD (Vulkan 0.0051 vs CUDA 0.0053,
  residual variants 0.0072-0.0079, Marlin 0.0082) are inside this noise. The large ones (0.06-0.23 down to ~0.007)
  stand.

**Next:** for Gemma 4, compare means across a few precision-neutral draws, or read the median and same-top (stable
here); a `quantize kld` option to report a trimmed mean or the top positions' share would make this visible per run.
