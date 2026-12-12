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
