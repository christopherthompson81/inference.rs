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
