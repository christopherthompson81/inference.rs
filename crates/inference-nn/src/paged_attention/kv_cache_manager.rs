//! KV Cache Manager for paged attention.
//!
//! This is a port of vLLM's v1 `KVCacheManager` + `FullAttentionManager`.
//! It manages block allocation, prefix cache lookups, and per-request block tracking.
//!
//! The manager owns a `BlockPool` and provides high-level operations:
//! - `get_computed_blocks`: Find the longest prefix cache hit for a request.
//! - `allocate_slots`: Allocate blocks for new tokens.
//! - `free`: Free blocks when a request completes or is preempted.
//! - `cache_blocks`: Cache newly-full blocks after computation.

use std::collections::{HashMap, HashSet};

use super::block_hash::BlockHash;

use super::block_pool::{BlockPool, PrefixBlockRetention};
use inference_tensor::Result;

/// An imported prefix's held blocks, in key order; `fill` the fresh ones to write, as `(key index, block id)`.
pub struct ImportedBlocks {
    pub fill: Vec<(usize, usize)>,
    blocks: Vec<usize>,
}

/// Result of `get_computed_blocks`: cached block IDs and how many tokens they cover.
#[derive(Debug)]
pub struct ComputedBlocks {
    /// Block IDs from the prefix cache, one per block position.
    /// For models with sliding window layers, early blocks may be `null_block_id`
    /// (placeholder for blocks outside the attention window).
    pub block_ids: Vec<usize>,
    /// Number of tokens covered by the cached blocks.
    /// Always a multiple of `block_size`.
    pub num_computed_tokens: usize,
}

/// A sliding group's side: a pool of its own and each request's blocks there, one a block of the request's sequence
/// as its whole-context blocks are; the blocks before its last `keep_blocks` go back to the pool, their entries the
/// pool's null block. The group's layers attend only a window, which those last blocks hold.
struct SlidingSide {
    pool: BlockPool,
    keep_blocks: usize,
    req_to_blocks: HashMap<usize, Vec<usize>>,
    // requests holding their due of the pool: admitting only as many as it fits keeps a window's growth from failing
    // mid-step
    admitted: HashSet<usize>,
    // the requests due more than `keep_blocks`, for an image or a clip longer than a prompt chunk
    reserved: HashMap<usize, usize>,
    // the group's layers' window in tokens: a prefix hit holds only while the pool still caches the window before it
    window: usize,
    // per request, its sliding blocks already registered under their hashes
    cached: HashMap<usize, usize>,
}

impl SlidingSide {
    // whether `request_id` holds, or can take, what it is due of the pool (the null block is the pool's too)
    fn can_admit(&self, request_id: usize) -> bool {
        self.admitted.contains(&request_id) || self.unclaimed_blocks() > self.due(request_id)
    }

    fn due(&self, request_id: usize) -> usize {
        self.reserved
            .get(&request_id)
            .copied()
            .unwrap_or(self.keep_blocks)
    }

    // the pool's blocks no admitted request is due; one of them is the null block
    fn unclaimed_blocks(&self) -> usize {
        let due = self.admitted.iter().map(|&id| self.due(id)).sum::<usize>();
        self.pool.num_gpu_blocks().saturating_sub(due)
    }

    // `request_id` (admitted) grown to `num_blocks` blocks, those from `first_kept` on its own: the ones before it go
    // back to the pool first, then the new ones are taken
    fn grow(&mut self, request_id: usize, num_blocks: usize, first_kept: usize) {
        let null = self.pool.null_block_id();
        let held = self.req_to_blocks.get(&request_id).map_or(0, Vec::len);
        let new = num_blocks.saturating_sub(held.max(first_kept));
        let blocks = self.req_to_blocks.entry(request_id).or_default();
        let mut released = Vec::new();
        for block in blocks.iter_mut().take(first_kept) {
            if *block != null {
                released.push(std::mem::replace(block, null));
            }
        }
        if !released.is_empty() {
            self.pool.free_blocks(&released);
        }
        while blocks.len() < first_kept {
            blocks.push(null);
        }
        if new > 0 {
            let fresh = self
                .pool
                .get_new_blocks(new)
                .expect("an admitted request's window fits the sliding pool");
            blocks.extend(fresh);
        }
    }

    // `request_id`'s blocks past its first `num_blocks` released (a speculative path's lookahead), or all of them
    fn trim(&mut self, request_id: usize, num_blocks: Option<usize>) {
        let null = self.pool.null_block_id();
        let removed = match num_blocks {
            Some(keep) => match self.req_to_blocks.get_mut(&request_id) {
                Some(blocks) if keep < blocks.len() => blocks.drain(keep..).collect(),
                _ => Vec::new(),
            },
            None => {
                self.admitted.remove(&request_id);
                self.reserved.remove(&request_id);
                self.cached.remove(&request_id);
                self.req_to_blocks.remove(&request_id).unwrap_or_default()
            }
        };
        if let (Some(keep), Some(cached)) = (num_blocks, self.cached.get_mut(&request_id)) {
            *cached = (*cached).min(keep);
        }
        let live = removed
            .into_iter()
            .rev()
            .filter(|&block| block != null)
            .collect::<Vec<_>>();
        if !live.is_empty() {
            self.pool.free_blocks(&live);
        }
    }
}

/// Per-request block allocation state.
struct RequestBlocks {
    /// Block IDs allocated for this request, in sequence order.
    block_ids: Vec<usize>,
    /// Number of blocks that are already cached (skip during `cache_blocks`).
    num_cached_blocks: usize,
    /// Logical tail capacity reserved for future physical allocation.
    reserved_blocks: usize,
}

/// KV Cache Manager, manages block allocation and prefix caching.
///
/// Each instance handles one "type" of KV cache layer (e.g., full attention).
/// For models with alternating sliding window layers (Gemma2, GPT-OSS),
/// separate instances manage the full-attention and sliding-window block tables,
/// sharing the same underlying `BlockPool`.
pub struct KVCacheManager {
    block_pool: BlockPool,
    block_size: usize,
    enable_caching: bool,
    /// KV cache group IDs used for prefix cache lookups.
    /// Most models have a single group `[0]`. Models with multiple attention
    /// types (e.g., full + sliding window) use different group IDs per manager.
    kv_cache_group_ids: Vec<u32>,
    /// Per-request block tracking.
    req_to_blocks: HashMap<usize, RequestBlocks>,
    total_reserved_blocks: usize,
    sliding: Option<SlidingSide>,
}

impl KVCacheManager {
    /// Create a new KV cache manager.
    ///
    /// - `num_gpu_blocks`: Total number of physical GPU blocks.
    /// - `block_size`: Tokens per block.
    /// - `enable_caching`: Whether prefix caching is enabled.
    /// - `kv_cache_group_ids`: Group IDs for prefix cache lookups.
    pub fn new(
        num_gpu_blocks: usize,
        block_size: usize,
        enable_caching: bool,
        kv_cache_group_ids: Vec<u32>,
    ) -> Self {
        let mut block_pool = BlockPool::new(num_gpu_blocks, enable_caching, block_size);
        block_pool.set_retention_group_ids(kv_cache_group_ids.clone());
        Self {
            block_pool,
            block_size,
            enable_caching,
            kv_cache_group_ids,
            req_to_blocks: HashMap::new(),
            total_reserved_blocks: 0,
            sliding: None,
        }
    }

    /// A manager whose sliding group, of layers attending `window` tokens, keeps its blocks in a pool of `blocks` of
    /// its own, each request keeping its last `keep_blocks` there ([`super::sliding_blocks_per_sequence`]). The pool
    /// caches its blocks under the same hashes as the whole-context ones, so a prefix hit restores the window too.
    pub fn with_sliding(mut self, blocks: usize, keep_blocks: usize, window: usize) -> Self {
        self.sliding = Some(SlidingSide {
            pool: BlockPool::new(blocks, self.enable_caching, self.block_size),
            keep_blocks,
            req_to_blocks: HashMap::new(),
            admitted: HashSet::new(),
            reserved: HashMap::new(),
            window,
            cached: HashMap::new(),
        });
        self
    }

    /// `request_id`'s sliding blocks, one a block of its whole-context table ([`Self::get_block_ids`]), a block outside
    /// its window (or not yet reached) as the pool's [`Self::sliding_null_block`]; `None` without a sliding group.
    pub fn sliding_table(&self, request_id: usize) -> Option<Vec<usize>> {
        let side = self.sliding.as_ref()?;
        let null = side.pool.null_block_id();
        let len = self.get_block_ids(request_id).map_or(0, <[usize]>::len);
        let held = side
            .req_to_blocks
            .get(&request_id)
            .map_or(&[][..], Vec::as_slice);
        Some(
            (0..len)
                .map(|i| held.get(i).copied().unwrap_or(null))
                .collect(),
        )
    }

    /// The sliding pool's null block: a [`Self::sliding_table`] entry outside the window, never written.
    pub fn sliding_null_block(&self) -> Option<usize> {
        self.sliding.as_ref().map(|side| side.pool.null_block_id())
    }

    // the first block a query at the end of `num_blocks` blocks reads in the window, block-aligned as the metadata is
    fn sliding_window_start(&self, side: &SlidingSide, num_blocks: usize) -> usize {
        (num_blocks * self.block_size).saturating_sub(side.window) / self.block_size
    }

    /// How many of the cached whole-context blocks `full` (a prefix hit, in order) a request can resume from: the most
    /// whose window the sliding pool still caches, as `full.len()` without a sliding group.
    pub fn sliding_prefix_blocks(&self, full: &[usize]) -> usize {
        let Some(side) = &self.sliding else {
            return full.len();
        };
        let cached = full
            .iter()
            .map(|&block| {
                self.block_pool.block_hash(block).is_some_and(|hash| {
                    side.pool
                        .get_common_cached_block(hash.block_hash, &self.kv_cache_group_ids)
                        .is_some()
                })
            })
            .collect::<Vec<_>>();
        (1..=full.len())
            .rev()
            .find(|&n| {
                cached[self.sliding_window_start(side, n)..n]
                    .iter()
                    .all(|&hit| hit)
            })
            .unwrap_or(0)
    }

    // a new request's sliding side for its prefix hit `computed` (checked by `sliding_prefix_blocks`): null before the
    // window, the pool's cached blocks for it
    fn attach_sliding_prefix(&mut self, request_id: usize, computed: &[usize]) {
        let Some(side) = &self.sliding else {
            return;
        };
        if computed.is_empty() {
            return;
        }
        let start = self.sliding_window_start(side, computed.len());
        let null = side.pool.null_block_id();
        let window = computed[start..]
            .iter()
            .map(|&block| {
                let hash = self
                    .block_pool
                    .block_hash(block)
                    .expect("a prefix hit's block is cached");
                side.pool
                    .get_common_cached_block(hash.block_hash, &self.kv_cache_group_ids)
                    .expect("a prefix hit's window is cached in the sliding pool")
            })
            .collect::<Vec<_>>();
        let side = self.sliding.as_mut().unwrap();
        side.pool.touch(&window);
        let mut blocks = vec![null; start];
        blocks.extend(window);
        side.req_to_blocks.insert(request_id, blocks);
        side.cached.insert(request_id, computed.len());
    }

    // whether `request_id` can take a window in the sliding pool (true without one), and it admitted when so
    fn admit_sliding(&mut self, request_id: usize) -> bool {
        match &mut self.sliding {
            Some(side) if side.can_admit(request_id) => {
                side.admitted.insert(request_id);
                true
            }
            Some(_) => false,
            None => true,
        }
    }

    /// `request_id`'s sliding window moved to end at `num_tokens` (its allocated blocks at most): blocks that fall
    /// before the window go back to the sliding pool, the window's new ones are taken and mapped. The metadata calls it
    /// for each step's or prompt chunk's end, so a prompt allocated whole keeps the blocks its later chunks read.
    pub fn advance_sliding(&mut self, request_id: usize, num_tokens: usize) {
        let Some(allocated) = self
            .req_to_blocks
            .get(&request_id)
            .map(|req| req.block_ids.len())
        else {
            return;
        };
        let Some(side) = &mut self.sliding else {
            return;
        };
        let held = side.req_to_blocks.get(&request_id).map_or(0, Vec::len);
        let num_blocks = num_tokens
            .div_ceil(self.block_size)
            .min(allocated)
            .max(held);
        if num_blocks == 0 {
            return;
        }
        debug_assert!(side.admitted.contains(&request_id));
        side.grow(
            request_id,
            num_blocks,
            num_blocks.saturating_sub(side.keep_blocks),
        );
    }

    /// As [`Self::advance_sliding`] for a prompt chunk of the tokens from `start` on, whose first rows read the window
    /// before them. An image or a clip goes in whole, however short the chunks are, so one can read more than a request
    /// is due: [`Self::reserve_sliding`] has it due that from its admission on, and what was not reserved comes from
    /// what no request is due, or fails. `reads_pool` tells whether a prompt's first chunk attends over the pool's rows,
    /// not its own.
    pub fn advance_sliding_over(
        &mut self,
        request_id: usize,
        start: usize,
        num_tokens: usize,
        reads_pool: bool,
    ) -> Result<()> {
        let Some(allocated) = self
            .req_to_blocks
            .get(&request_id)
            .map(|req| req.block_ids.len())
        else {
            return Ok(());
        };
        let block_size = self.block_size;
        let Some(side) = &mut self.sliding else {
            return Ok(());
        };
        let held = side.req_to_blocks.get(&request_id).map_or(0, Vec::len);
        let num_blocks = num_tokens.div_ceil(block_size).min(allocated).max(held);
        if num_blocks == 0 {
            return Ok(());
        }
        debug_assert!(side.admitted.contains(&request_id));
        let read = num_blocks.saturating_sub(start.saturating_sub(side.window) / block_size);
        let due = side.due(request_id);
        let spare = side.unclaimed_blocks().saturating_sub(1);
        let kept = if read <= due {
            read.max(side.keep_blocks)
        } else if start == 0 && !reads_pool {
            due
        } else if read - due <= spare {
            side.reserved.insert(request_id, read);
            read
        } else {
            inference_tensor::bail!(
                "a prompt chunk reads {} tokens of the sliding-window layers' cache and can have {}",
                read * block_size,
                (due + spare) * block_size
            );
        };
        side.grow(request_id, num_blocks, num_blocks.saturating_sub(kept));
        Ok(())
    }

    /// The blocks of the sliding pool that a prompt chunk of the tokens `start..end` reads and writes, and how many the
    /// pool has for one request; `None` without a sliding group.
    pub fn sliding_chunk_blocks(&self, start: usize, end: usize) -> Option<(usize, usize)> {
        let side = self.sliding.as_ref()?;
        let read =
            end.div_ceil(self.block_size) - start.saturating_sub(side.window) / self.block_size;
        Some((read, side.pool.num_gpu_blocks().saturating_sub(1)))
    }

    /// The window of the sliding group's layers in tokens.
    pub fn sliding_window(&self) -> Option<usize> {
        self.sliding.as_ref().map(|side| side.window)
    }

    /// Has `request_id`, not admitted yet, due `blocks` of the sliding pool where that is more than a window's worth:
    /// its admission then waits for them. 0 takes it back.
    pub fn reserve_sliding(&mut self, request_id: usize, blocks: usize) {
        let Some(side) = &mut self.sliding else {
            return;
        };
        if blocks > side.keep_blocks {
            side.reserved.insert(request_id, blocks);
        } else {
            side.reserved.remove(&request_id);
        }
    }

    /// `request_id`'s prompt is computed: what it was due past a window's worth goes back to the sliding pool.
    pub fn settle_sliding(&mut self, request_id: usize) {
        let reserved = (self.sliding.as_mut()).and_then(|side| side.reserved.remove(&request_id));
        if reserved.is_some() {
            self.advance_sliding(request_id, usize::MAX);
        }
    }

    /// Whether the model's sliding group keeps its blocks in a pool of its own.
    pub fn has_sliding(&self) -> bool {
        self.sliding.is_some()
    }

    /// A request's blocks in the sliding group's pool, one a block of its sequence as [`Self::get_block_ids`], those
    /// before its window the pool's null block.
    pub fn get_sliding_block_ids(&self, request_id: usize) -> Option<&[usize]> {
        self.sliding
            .as_ref()?
            .req_to_blocks
            .get(&request_id)
            .map(Vec::as_slice)
    }

    /// The sliding pool's free blocks and its size, for a model with one.
    pub fn sliding_usage(&self) -> Option<(usize, usize)> {
        self.sliding
            .as_ref()
            .map(|side| (side.pool.num_free_blocks(), side.pool.num_gpu_blocks()))
    }

    /// Get a reference to the block pool.
    pub fn block_pool(&self) -> &BlockPool {
        &self.block_pool
    }

    /// Get a mutable reference to the block pool.
    pub fn block_pool_mut(&mut self) -> &mut BlockPool {
        assert_eq!(
            self.total_reserved_blocks, 0,
            "cannot mutate the block pool while prompt reservations are active"
        );
        &mut self.block_pool
    }

    pub fn prefix_block_retention(&self) -> PrefixBlockRetention {
        self.block_pool.prefix_block_retention()
    }

    /// Get the null block ID (placeholder for skipped/unused slots).
    pub fn null_block_id(&self) -> usize {
        self.block_pool.null_block_id()
    }

    /// Get the block size (tokens per block).
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Get KV cache usage as a fraction [0.0, 1.0].
    pub fn usage(&self) -> f64 {
        self.block_pool.usage()
    }

    /// Get the number of free blocks available.
    pub fn num_free_blocks(&self) -> usize {
        self.block_pool.num_free_blocks()
    }

    /// Physical blocks not committed to a logical prompt tail reservation.
    pub fn num_unreserved_blocks(&self) -> usize {
        self.num_free_blocks()
            .checked_sub(self.total_reserved_blocks)
            .expect("KV reservations exceed physical free blocks")
    }

    pub fn num_reserved_blocks(&self) -> usize {
        self.total_reserved_blocks
    }

    /// Total allocatable GPU blocks (excluding the null block).
    pub fn num_usable_blocks(&self) -> usize {
        self.block_pool.num_gpu_blocks().saturating_sub(1)
    }

    pub fn num_gpu_blocks(&self) -> usize {
        self.block_pool.num_gpu_blocks()
    }

    /// Number of distinct physical blocks referenced by active requests.
    pub fn num_active_blocks(&self) -> usize {
        self.num_usable_blocks()
            .saturating_sub(self.num_free_blocks())
    }

    /// Number of distinct physical blocks retaining prefix-cache keys.
    pub fn num_prefix_cached_blocks(&self) -> usize {
        self.block_pool.num_prefix_cached_physical_blocks()
    }

    pub fn num_retained_prefix_blocks(&self) -> usize {
        self.block_pool.num_retained_physical_blocks()
    }

    /// Whether prefix caching is enabled.
    pub fn caching_enabled(&self) -> bool {
        self.enable_caching
    }

    fn debug_assert_reservation_invariant(&self) {
        debug_assert_eq!(
            self.total_reserved_blocks,
            self.req_to_blocks
                .values()
                .map(|request| request.reserved_blocks)
                .sum::<usize>()
        );
        debug_assert!(
            self.num_active_blocks() + self.total_reserved_blocks <= self.num_usable_blocks()
        );
    }

    /// Why the block with this hash left the cache, while the pool's log remembers it.
    pub fn eviction_cause(&self, hash: &BlockHash) -> Option<&'static str> {
        self.block_pool.eviction_cause(hash)
    }

    /// Find the longest prefix cache hit for a request.
    ///
    /// Walks the request's block hashes and checks for cached blocks.
    /// Returns cached block IDs and the number of computed tokens.
    ///
    /// **Important**: When all tokens hit the cache, we must recompute the
    /// last block to produce logits. So `max_length` should be
    /// `num_tokens - 1` (the caller is responsible for this).
    pub fn get_computed_blocks(
        &self,
        block_hashes: &[BlockHash],
        num_tokens: usize,
    ) -> ComputedBlocks {
        if !self.enable_caching || block_hashes.is_empty() {
            return ComputedBlocks {
                block_ids: Vec::new(),
                num_computed_tokens: 0,
            };
        }

        // Max cache hit: at most num_tokens - 1 (need to recompute last token for logits)
        let max_cache_hit_length = num_tokens.saturating_sub(1);
        let max_num_blocks = max_cache_hit_length / self.block_size;

        let mut cached_block_ids = Vec::new();

        for (i, &block_hash) in block_hashes.iter().enumerate() {
            if i >= max_num_blocks {
                break;
            }

            if let Some(block_id) = self
                .block_pool
                .get_common_cached_block(block_hash, &self.kv_cache_group_ids)
            {
                cached_block_ids.push(block_id);
            } else {
                break;
            }
        }

        cached_block_ids.truncate(self.sliding_prefix_blocks(&cached_block_ids));
        let num_computed_tokens = cached_block_ids.len() * self.block_size;

        ComputedBlocks {
            block_ids: cached_block_ids,
            num_computed_tokens,
        }
    }

    /// Pin a validated cached prefix and reserve the remaining full-prompt capacity.
    pub fn reserve_prompt(
        &mut self,
        request_id: usize,
        num_tokens: usize,
        computed_blocks: &[usize],
    ) -> Option<()> {
        if self.req_to_blocks.contains_key(&request_id) {
            return None;
        }

        let num_required_blocks = num_tokens.div_ceil(self.block_size);
        let num_reserved_blocks = num_required_blocks.checked_sub(computed_blocks.len())?;
        let num_evictable = if self.enable_caching {
            computed_blocks
                .iter()
                .filter(|&&id| self.block_pool.block_ref_cnt(id) == 0)
                .count()
        } else {
            0
        };
        if num_reserved_blocks + num_evictable > self.num_unreserved_blocks()
            || self.sliding_prefix_blocks(computed_blocks) < computed_blocks.len()
            || !self.admit_sliding(request_id)
        {
            return None;
        }

        if !computed_blocks.is_empty() && self.enable_caching {
            self.block_pool.touch(computed_blocks);
        }
        self.attach_sliding_prefix(request_id, computed_blocks);

        self.req_to_blocks.insert(
            request_id,
            RequestBlocks {
                block_ids: computed_blocks.to_vec(),
                num_cached_blocks: computed_blocks.len(),
                reserved_blocks: num_reserved_blocks,
            },
        );
        self.total_reserved_blocks = self
            .total_reserved_blocks
            .checked_add(num_reserved_blocks)
            .expect("KV reservation count overflow");
        self.debug_assert_reservation_invariant();
        Some(())
    }

    /// Allocate blocks for a request.
    ///
    /// This handles both new requests (with optional prefix cache hits) and
    /// running requests that need additional blocks.
    ///
    /// - `request_id`: The sequence ID.
    /// - `num_tokens`: Total number of tokens that need a slot (including
    ///   cached and new tokens).
    /// - `computed_blocks`: Block IDs from prefix cache (from `get_computed_blocks`).
    ///   Empty if no cache hit or if the request is already running.
    ///
    /// Returns `Some(new_block_ids)` on success, `None` if not enough free blocks.
    pub fn allocate_slots(
        &mut self,
        request_id: usize,
        num_tokens: usize,
        computed_blocks: &[usize],
    ) -> Option<Vec<usize>> {
        let num_required_blocks = num_tokens.div_ceil(self.block_size);

        if self
            .sliding
            .as_ref()
            .is_some_and(|side| !side.can_admit(request_id))
            || (!self.req_to_blocks.contains_key(&request_id)
                && self.sliding_prefix_blocks(computed_blocks) < computed_blocks.len())
        {
            return None;
        }
        if let Some(req) = self.req_to_blocks.get(&request_id) {
            let num_existing = req.block_ids.len();
            let num_new_blocks = num_required_blocks.saturating_sub(num_existing);

            if num_new_blocks == 0 {
                self.admit_sliding(request_id);
                return Some(Vec::new());
            }

            let num_reserved = num_new_blocks.min(req.reserved_blocks);
            let num_unreserved = num_new_blocks - num_reserved;
            if num_unreserved > self.num_unreserved_blocks() {
                return None;
            }

            let new_block_ids = self.block_pool.get_new_blocks(num_new_blocks)?;
            let req = self.req_to_blocks.get_mut(&request_id).unwrap();
            req.block_ids.extend_from_slice(&new_block_ids);
            req.reserved_blocks -= num_reserved;
            self.total_reserved_blocks -= num_reserved;
            self.debug_assert_reservation_invariant();
            self.admit_sliding(request_id);
            return Some(new_block_ids);
        }

        // New request, incorporate computed blocks + allocate new ones
        let num_computed = computed_blocks.len();
        let num_new_blocks = num_required_blocks.saturating_sub(num_computed);

        // Count evictable blocks among computed blocks (blocks with ref_cnt == 0
        // that are in the free list, touching them will remove them from the
        // free list, so we need to account for this in the capacity check).
        let num_evictable = if self.enable_caching {
            computed_blocks
                .iter()
                .filter(|&&id| self.block_pool.block_ref_cnt(id) == 0)
                .count()
        } else {
            0
        };

        let total_needed = num_new_blocks + num_evictable;
        if total_needed > self.num_unreserved_blocks() {
            return None;
        }

        // Touch the computed blocks (increment ref_cnt, remove from free list)
        if !computed_blocks.is_empty() && self.enable_caching {
            self.block_pool.touch(computed_blocks);
        }

        // Allocate new blocks
        let new_block_ids = if num_new_blocks > 0 {
            self.block_pool
                .get_new_blocks(num_new_blocks)
                .expect("Should have enough blocks after capacity check")
        } else {
            Vec::new()
        };

        // Build the full block list: computed + new
        let mut all_block_ids = Vec::with_capacity(num_required_blocks);
        all_block_ids.extend_from_slice(computed_blocks);
        all_block_ids.extend_from_slice(&new_block_ids);

        self.req_to_blocks.insert(
            request_id,
            RequestBlocks {
                block_ids: all_block_ids,
                num_cached_blocks: num_computed,
                reserved_blocks: 0,
            },
        );
        self.admit_sliding(request_id);
        self.attach_sliding_prefix(request_id, computed_blocks);

        self.debug_assert_reservation_invariant();
        Some(new_block_ids)
    }

    /// Free all blocks for a request.
    ///
    /// Blocks are freed in reverse order so that tail blocks (most specific)
    /// are evicted first when the free list is used for LRU eviction.
    pub fn free(&mut self, request_id: usize) {
        if let Some(side) = &mut self.sliding {
            side.trim(request_id, None);
        }
        if let Some(req) = self.req_to_blocks.remove(&request_id) {
            self.total_reserved_blocks -= req.reserved_blocks;
            // Free in reverse order for LRU eviction priority
            let reversed: Vec<usize> = req.block_ids.into_iter().rev().collect();
            self.block_pool.free_blocks(&reversed);
            self.debug_assert_reservation_invariant();
        }
    }

    /// Trim a running request's allocation to `num_tokens`.
    ///
    /// This is useful when a speculative path over-allocates temporary lookahead
    /// slots and then needs to release unneeded tail blocks.
    pub fn trim_request_to_num_tokens(&mut self, request_id: usize, num_tokens: usize) {
        let num_required_blocks = num_tokens.div_ceil(self.block_size);
        if let Some(side) = &mut self.sliding {
            side.trim(request_id, Some(num_required_blocks));
        }

        let (mut removed_blocks, restored_reservation) = {
            let Some(req) = self.req_to_blocks.get_mut(&request_id) else {
                return;
            };

            if num_required_blocks >= req.block_ids.len() {
                req.num_cached_blocks = req.num_cached_blocks.min(req.block_ids.len());
                return;
            }

            let removed = req
                .block_ids
                .drain(num_required_blocks..)
                .collect::<Vec<_>>();
            req.num_cached_blocks = req.num_cached_blocks.min(req.block_ids.len());
            let restored_reservation = if req.reserved_blocks != 0 {
                removed.len()
            } else {
                0
            };
            req.reserved_blocks = req
                .reserved_blocks
                .checked_add(restored_reservation)
                .expect("KV reservation count overflow");
            (removed, restored_reservation)
        };

        // Free in reverse order for LRU eviction priority.
        removed_blocks.reverse();
        self.block_pool.free_blocks(&removed_blocks);
        self.total_reserved_blocks = self
            .total_reserved_blocks
            .checked_add(restored_reservation)
            .expect("KV reservation count overflow");
        self.debug_assert_reservation_invariant();
    }

    /// Cache newly-full blocks after tokens are computed.
    ///
    /// Called after each step (prefill or decode) to register full blocks
    /// in the prefix cache hash map so future requests can reuse them.
    ///
    /// - `request_id`: The sequence ID.
    /// - `block_hashes`: The block hashes for the request's token sequence.
    /// - `num_computed_tokens`: Total number of tokens computed so far
    ///   (including cached tokens from prefix hits).
    pub fn cache_blocks(
        &mut self,
        request_id: usize,
        block_hashes: &[BlockHash],
        num_computed_tokens: usize,
    ) {
        if !self.enable_caching {
            return;
        }
        // the sliding blocks of the computed positions under the same hashes (those released before caching are null)
        if let Some(side) = &mut self.sliding
            && let Some(blocks) = side.req_to_blocks.get(&request_id)
        {
            let full = (num_computed_tokens / self.block_size).min(blocks.len());
            let cached = side.cached.entry(request_id).or_insert(0);
            if *cached < full {
                for &group_id in &self.kv_cache_group_ids {
                    side.pool
                        .cache_full_blocks(blocks, block_hashes, *cached, full, group_id);
                }
                *cached = full;
            }
        }

        let req = match self.req_to_blocks.get_mut(&request_id) {
            Some(r) => r,
            None => return,
        };

        // Clamp to allocated blocks: callers may pass token counts that run ahead of
        // allocation (e.g. block generation appends many tokens per step).
        let num_full_blocks = (num_computed_tokens / self.block_size).min(req.block_ids.len());
        if req.num_cached_blocks >= num_full_blocks {
            return;
        }

        // Cache each full block for each group ID
        for &group_id in &self.kv_cache_group_ids {
            self.block_pool.cache_full_blocks(
                &req.block_ids,
                block_hashes,
                req.num_cached_blocks,
                num_full_blocks,
                group_id,
            );
        }

        req.num_cached_blocks = num_full_blocks;
    }

    /// Holds an imported prefix's blocks: the ones it already caches, and fresh ones for the hashes it lacks; `None`
    /// when the unreserved free blocks cannot hold those. The import holds them until `release_imported_blocks`.
    pub fn allocate_imported_blocks(
        &mut self,
        block_hashes: &[BlockHash],
    ) -> Option<ImportedBlocks> {
        // a restored prefix holds no sliding group's windows
        if self.sliding.is_some() {
            return None;
        }
        let cached = block_hashes
            .iter()
            .map(|&hash| {
                self.block_pool
                    .get_common_cached_block(hash, &self.kv_cache_group_ids)
            })
            .collect::<Vec<_>>();
        // held first, so the fresh blocks' evictions cannot take the prefix's own cached blocks
        let held = cached.iter().flatten().copied().collect::<Vec<_>>();
        self.block_pool.touch(&held);
        let missing = (0..block_hashes.len())
            .filter(|&i| cached[i].is_none())
            .collect::<Vec<_>>();
        let ids = (missing.len() <= self.num_unreserved_blocks())
            .then(|| self.block_pool.get_new_blocks(missing.len()))
            .flatten();
        let Some(ids) = ids else {
            self.block_pool.free_blocks(&held);
            return None;
        };
        let fill = missing.into_iter().zip(ids).collect::<Vec<_>>();
        let mut blocks = cached;
        for &(i, id) in &fill {
            blocks[i] = Some(id);
        }
        Some(ImportedBlocks {
            fill,
            blocks: blocks.into_iter().flatten().collect(),
        })
    }

    /// Registers filled imported blocks under their hashes, so prefix matches find them.
    pub fn cache_imported_blocks(&mut self, imported: &ImportedBlocks, block_hashes: &[BlockHash]) {
        let ids = imported.fill.iter().map(|&(_, id)| id).collect::<Vec<_>>();
        let hashes = imported
            .fill
            .iter()
            .map(|&(i, _)| block_hashes[i])
            .collect::<Vec<_>>();
        for group in self.kv_cache_group_ids.clone() {
            self.block_pool
                .cache_full_blocks(&ids, &hashes, 0, ids.len(), group);
        }
    }

    /// Ends an import's hold on its blocks: a prefix retention lease keeps them, else they are cached free blocks.
    pub fn release_imported_blocks(&mut self, imported: &ImportedBlocks) {
        // tail first, as a finished request frees, so the prefix's head outlives it
        let ids = imported.blocks.iter().rev().copied().collect::<Vec<_>>();
        self.block_pool.free_blocks(&ids);
    }

    pub fn get_block_ids(&self, request_id: usize) -> Option<&[usize]> {
        self.req_to_blocks
            .get(&request_id)
            .map(|r| r.block_ids.as_slice())
    }

    /// Get the number of blocks allocated for a request.
    pub fn num_blocks_for_request(&self, request_id: usize) -> usize {
        self.req_to_blocks
            .get(&request_id)
            .map(|r| r.block_ids.len())
            .unwrap_or(0)
    }

    /// Check if a request has allocated blocks.
    pub fn has_request(&self, request_id: usize) -> bool {
        self.req_to_blocks.contains_key(&request_id)
    }

    /// Get the number of cached blocks for a request.
    pub fn num_cached_blocks(&self, request_id: usize) -> usize {
        self.req_to_blocks
            .get(&request_id)
            .map(|r| r.num_cached_blocks)
            .unwrap_or(0)
    }

    /// Reset the prefix cache. Only succeeds if all blocks are free.
    pub fn reset_prefix_cache(&mut self) -> bool {
        if !self.req_to_blocks.is_empty() {
            return false;
        }
        let reset = self.block_pool.reset_prefix_cache()
            && self
                .sliding
                .as_mut()
                .is_none_or(|side| side.pool.reset_prefix_cache());
        if reset {
            self.total_reserved_blocks = 0;
            self.debug_assert_reservation_invariant();
        }
        reset
    }

    /// Get the slot mapping for a request's tokens.
    ///
    /// Maps each token position to its physical slot in the KV cache:
    /// `slot = block_id * block_size + offset_within_block`
    ///
    /// - `start_token`: First token position to map (e.g., skip cached tokens).
    /// - `num_tokens`: Number of tokens to map.
    ///
    /// Returns a vector of slot indices, or `None` if the request doesn't exist.
    pub fn get_slot_mapping(
        &self,
        request_id: usize,
        start_token: usize,
        num_tokens: usize,
    ) -> Option<Vec<i64>> {
        let req = self.req_to_blocks.get(&request_id)?;
        let mut slots = Vec::with_capacity(num_tokens);

        for token_pos in start_token..start_token + num_tokens {
            let block_idx = token_pos / self.block_size;
            let offset = token_pos % self.block_size;

            if block_idx < req.block_ids.len() {
                let block_id = req.block_ids[block_idx];
                slots.push((block_id * self.block_size + offset) as i64);
            } else {
                // Should not happen if blocks are correctly allocated
                slots.push(super::_PAD_SLOT_ID);
            }
        }

        Some(slots)
    }

    /// Build the block table for a request (for the paged attention kernel).
    ///
    /// Returns the block IDs in sequence order, padded to `max_blocks` with 0.
    pub fn get_block_table(&self, request_id: usize, max_blocks: usize) -> Option<Vec<i32>> {
        let req = self.req_to_blocks.get(&request_id)?;
        let mut table = Vec::with_capacity(max_blocks);

        #[allow(clippy::cast_possible_truncation)]
        for &block_id in &req.block_ids {
            table.push(block_id as i32);
        }

        // Pad with zeros
        table.resize(max_blocks, 0);
        Some(table)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paged_attention::block_hash::compute_block_hashes;

    // a later request evicts a freed prefix's tail; restoring the tail must not evict the head it still caches
    #[test]
    fn an_import_keeps_the_prefix_blocks_still_cached() {
        const BLOCK: usize = 4;
        const BLOCKS: usize = 8;
        const EVICTED: usize = 2;
        let tokens: Vec<u32> = (1..).take(BLOCKS * BLOCK).collect();
        let hashes = compute_block_hashes(&tokens, BLOCK, &[], &[]);
        let mut mgr = KVCacheManager::new(16, BLOCK, true, vec![0]);
        let free = mgr.num_free_blocks();
        mgr.allocate_slots(1, BLOCKS * BLOCK, &[]).unwrap();
        mgr.cache_blocks(1, &hashes, BLOCKS * BLOCK);
        mgr.free(1);
        mgr.allocate_slots(2, (free - BLOCKS + EVICTED) * BLOCK, &[])
            .unwrap();
        mgr.free(2);
        let held = mgr.get_computed_blocks(&hashes, BLOCKS * BLOCK + 1);
        assert_eq!(held.block_ids.len(), BLOCKS - EVICTED);

        let imported = mgr.allocate_imported_blocks(&hashes).unwrap();
        assert_eq!(
            imported.fill.iter().map(|&(i, _)| i).collect::<Vec<_>>(),
            (BLOCKS - EVICTED..BLOCKS).collect::<Vec<_>>()
        );
        mgr.cache_imported_blocks(&imported, &hashes);
        mgr.release_imported_blocks(&imported);
        let restored = mgr.get_computed_blocks(&hashes, BLOCKS * BLOCK + 1);
        assert_eq!(restored.block_ids.len(), BLOCKS);
        assert_eq!(restored.block_ids[..BLOCKS - EVICTED], held.block_ids[..]);
        assert_eq!(mgr.num_free_blocks(), free);
    }

    // a request allocated whole keeps only its window's sliding blocks as the window advances; the pool admits only
    // the windows it fits; free and trim give the blocks back
    #[test]
    fn a_sliding_group_keeps_only_each_windows_blocks() {
        const BLOCK: usize = 16;
        const KEEP: usize = 4;
        const WINDOW: usize = 2 * BLOCK;
        let mut mgr =
            KVCacheManager::new(100, BLOCK, false, vec![0]).with_sliding(10, KEEP, WINDOW);
        let null = mgr.sliding_null_block().unwrap();
        let (free_at_start, _) = mgr.sliding_usage().unwrap();
        mgr.allocate_slots(1, 12 * BLOCK, &[]).unwrap();
        assert_eq!(mgr.sliding_usage().unwrap().0, free_at_start);
        for blocks in 1..=12 {
            mgr.advance_sliding(1, blocks * BLOCK);
            let table = mgr.sliding_table(1).unwrap();
            let first_kept = blocks.saturating_sub(KEEP);
            assert!(table[..first_kept].iter().all(|&b| b == null), "{table:?}");
            assert!(
                table[first_kept..blocks].iter().all(|&b| b != null),
                "{table:?}"
            );
        }
        let mut window = mgr.sliding_table(1).unwrap()[12 - KEEP..].to_vec();
        window.sort_unstable();
        window.dedup();
        assert_eq!(window.len(), KEEP);
        assert_eq!(mgr.sliding_usage().unwrap().0, free_at_start - KEEP);

        // 9 usable blocks fit two windows of 4: a third request waits
        let full_free = mgr.num_free_blocks();
        assert!(mgr.allocate_slots(2, 2 * KEEP * BLOCK, &[]).is_some());
        mgr.advance_sliding(2, 2 * KEEP * BLOCK);
        assert!(mgr.allocate_slots(3, BLOCK, &[]).is_none());
        assert!(mgr.reserve_prompt(3, BLOCK, &[]).is_none());
        assert!(!mgr.has_request(3));
        assert_eq!(mgr.num_free_blocks(), full_free - 2 * KEEP);

        mgr.trim_request_to_num_tokens(1, 10 * BLOCK);
        assert_eq!(mgr.sliding_table(1).unwrap().len(), 10);
        mgr.free(1);
        mgr.free(2);
        assert_eq!(mgr.sliding_usage().unwrap().0, free_at_start);
    }

    // a chunk longer than the pool is sized for (an image goes in whole) keeps the window its first row reads: on blocks
    // reserved at admission, which waits for them, or on unclaimed ones, and without enough it fails and changes nothing
    #[test]
    fn a_long_sliding_chunk_has_every_block_it_reads_or_fails() {
        const BLOCK: usize = 16;
        const KEEP: usize = 4;
        const WINDOW: usize = 2 * BLOCK;
        const POOL: usize = 14;
        let mut mgr =
            KVCacheManager::new(100, BLOCK, false, vec![0]).with_sliding(POOL, KEEP, WINDOW);
        let null = mgr.sliding_null_block().unwrap();
        let held = |mgr: &KVCacheManager, id| {
            let table = mgr.sliding_table(id).unwrap();
            table.iter().filter(|&&block| block != null).count()
        };
        let (start, end) = (4 * BLOCK, 12 * BLOCK);
        let (read, limit) = mgr.sliding_chunk_blocks(start, end).unwrap();
        assert_eq!((read, limit), (10, POOL - 1));

        mgr.reserve_sliding(1, read);
        mgr.allocate_slots(1, end, &[]).unwrap();
        mgr.advance_sliding_over(1, 0, start, false).unwrap();
        // 3 of 13 blocks are unclaimed before the long chunk takes any
        assert!(mgr.allocate_slots(2, end, &[]).is_none());
        mgr.advance_sliding_over(1, start, end, false).unwrap();
        let table = mgr.sliding_table(1).unwrap();
        assert!(table[..2].iter().all(|&block| block == null), "{table:?}");
        assert!(table[2..].iter().all(|&block| block != null), "{table:?}");
        mgr.settle_sliding(1);
        assert_eq!(held(&mgr, 1), KEEP);

        // nothing reserved: 5 blocks are unclaimed beside the two windows, and the chunk reads 6 past its own
        mgr.allocate_slots(2, end, &[]).unwrap();
        mgr.advance_sliding_over(2, 0, start, false).unwrap();
        let before = mgr.sliding_table(2).unwrap();
        assert!(mgr.advance_sliding_over(2, start, end, false).is_err());
        assert_eq!(mgr.sliding_table(2).unwrap(), before);
        mgr.free(1);
        mgr.advance_sliding_over(2, start, end, false).unwrap();
        assert_eq!(held(&mgr, 2), read);

        // a prompt's first chunk may attend over its own rows; one that reads the pool's needs them there
        mgr.free(2);
        mgr.allocate_slots(3, 20 * BLOCK, &[]).unwrap();
        assert!(mgr.advance_sliding_over(3, 0, 20 * BLOCK, true).is_err());
        mgr.advance_sliding_over(3, 0, 20 * BLOCK, false).unwrap();
        assert_eq!(held(&mgr, 3), KEEP);
        mgr.free(3);
        assert_eq!(mgr.sliding_usage().unwrap().0, POOL - 1);
    }

    // a finished request's prefix is reused only as far as the sliding pool still caches the window before the hit's
    // end, and the hit brings that window's blocks back into the new request's sliding table
    #[test]
    fn a_sliding_prefix_hit_needs_its_window_cached() {
        const BLOCK: usize = 4;
        const KEEP: usize = 5;
        const WINDOW: usize = 2 * BLOCK;
        let tokens: Vec<u32> = (1..=40).collect();
        let hashes = compute_block_hashes(&tokens, BLOCK, &[], &[]);
        let mut mgr = KVCacheManager::new(64, BLOCK, true, vec![0]).with_sliding(12, KEEP, WINDOW);
        mgr.allocate_slots(1, 40, &[]).unwrap();
        for blocks in 1..=10 {
            mgr.advance_sliding(1, blocks * BLOCK);
            mgr.cache_blocks(1, &hashes, blocks * BLOCK);
        }
        mgr.free(1);

        // every whole-context block is cached; the sliding pool kept the last ones (eviction takes the oldest first)
        let computed = mgr.get_computed_blocks(&hashes, 40);
        assert_eq!(
            computed.block_ids.len(),
            mgr.sliding_prefix_blocks(&computed.block_ids)
        );
        let hit = computed.block_ids.len();
        assert!(hit >= WINDOW / BLOCK, "hit {hit}");
        mgr.allocate_slots(2, 40, &computed.block_ids).unwrap();
        let null = mgr.sliding_null_block().unwrap();
        let table = mgr.sliding_table(2).unwrap();
        let start = (hit * BLOCK - WINDOW) / BLOCK;
        assert!(table[..start].iter().all(|&b| b == null), "{table:?}");
        assert!(table[start..hit].iter().all(|&b| b != null), "{table:?}");

        // with the window's blocks evicted from the sliding pool, the same prefix is no hit
        mgr.free(2);
        let mut fresh =
            KVCacheManager::new(64, BLOCK, true, vec![0]).with_sliding(12, KEEP, WINDOW);
        fresh.allocate_slots(1, 40, &[]).unwrap();
        fresh.cache_blocks(1, &hashes, 40);
        fresh.free(1);
        assert_eq!(fresh.get_computed_blocks(&hashes, 40).block_ids.len(), 0);
    }

    #[test]
    fn test_basic_allocation() {
        let mut mgr = KVCacheManager::new(16, 4, false, vec![0]);

        // Allocate for a request with 10 tokens (needs 3 blocks: ceil(10/4))
        let new_blocks = mgr.allocate_slots(1, 10, &[]).unwrap();
        assert_eq!(new_blocks.len(), 3);
        assert_eq!(mgr.num_blocks_for_request(1), 3);
    }

    #[test]
    fn test_running_request_extends() {
        let mut mgr = KVCacheManager::new(16, 4, false, vec![0]);

        // Initial allocation: 8 tokens = 2 blocks
        mgr.allocate_slots(1, 8, &[]).unwrap();
        assert_eq!(mgr.num_blocks_for_request(1), 2);

        // Request grows to 12 tokens = 3 blocks, needs 1 more
        let new_blocks = mgr.allocate_slots(1, 12, &[]).unwrap();
        assert_eq!(new_blocks.len(), 1);
        assert_eq!(mgr.num_blocks_for_request(1), 3);
    }

    #[test]
    fn prompt_reservation_materializes_without_overcommitting() {
        let mut mgr = KVCacheManager::new(8, 4, false, vec![0]);

        mgr.reserve_prompt(1, 20, &[]).unwrap();
        assert_eq!(mgr.num_blocks_for_request(1), 0);
        assert_eq!(mgr.num_reserved_blocks(), 5);
        assert_eq!(mgr.num_free_blocks(), 7);
        assert_eq!(mgr.num_unreserved_blocks(), 2);

        assert!(mgr.allocate_slots(2, 12, &[]).is_none());
        assert!(mgr.allocate_slots(2, 8, &[]).is_some());
        assert_eq!(mgr.num_active_blocks() + mgr.num_reserved_blocks(), 7);
        assert_eq!(mgr.num_unreserved_blocks(), 0);

        assert_eq!(mgr.allocate_slots(1, 8, &[]).unwrap().len(), 2);
        assert_eq!(mgr.num_blocks_for_request(1), 2);
        assert_eq!(mgr.num_reserved_blocks(), 3);
        assert_eq!(mgr.num_active_blocks() + mgr.num_reserved_blocks(), 7);

        assert_eq!(mgr.allocate_slots(1, 20, &[]).unwrap().len(), 3);
        assert_eq!(mgr.num_reserved_blocks(), 0);
        assert_eq!(mgr.num_free_blocks(), 0);
    }

    #[test]
    fn prompt_reservation_pins_cached_prefix_and_free_releases_tail() {
        let mut mgr = KVCacheManager::new(8, 4, true, vec![0]);
        let tokens = vec![1; 20];
        let hashes = compute_block_hashes(&tokens, 4, &[], &[]);

        mgr.allocate_slots(1, 8, &[]).unwrap();
        mgr.cache_blocks(1, &hashes, 8);
        mgr.free(1);
        let computed = mgr.get_computed_blocks(&hashes, tokens.len());
        assert_eq!(computed.num_computed_tokens, 8);

        mgr.reserve_prompt(2, tokens.len(), &computed.block_ids)
            .unwrap();
        assert_eq!(mgr.num_blocks_for_request(2), 2);
        assert_eq!(mgr.num_active_blocks(), 2);
        assert_eq!(mgr.num_reserved_blocks(), 3);

        mgr.allocate_slots(2, 12, &[]).unwrap();
        assert_eq!(mgr.num_blocks_for_request(2), 3);
        assert_eq!(mgr.num_reserved_blocks(), 2);

        mgr.free(2);
        assert_eq!(mgr.num_active_blocks(), 0);
        assert_eq!(mgr.num_reserved_blocks(), 0);
        assert_eq!(mgr.num_free_blocks(), 7);
    }

    #[test]
    fn prefix_cache_reset_refuses_active_prompt_reservation() {
        let mut mgr = KVCacheManager::new(8, 4, true, vec![0]);

        mgr.reserve_prompt(1, 20, &[]).unwrap();
        assert!(!mgr.reset_prefix_cache());
        assert_eq!(mgr.num_reserved_blocks(), 5);

        mgr.free(1);
        assert!(mgr.reset_prefix_cache());
        assert_eq!(mgr.num_reserved_blocks(), 0);
    }

    #[test]
    #[should_panic(expected = "cannot mutate the block pool while prompt reservations are active")]
    fn mutable_block_pool_refuses_active_prompt_reservation() {
        let mut mgr = KVCacheManager::new(8, 4, true, vec![0]);
        mgr.reserve_prompt(1, 20, &[]).unwrap();
        let _ = mgr.block_pool_mut();
    }

    #[test]
    fn trim_restores_live_prompt_reservation() {
        let mut mgr = KVCacheManager::new(8, 4, false, vec![0]);

        mgr.reserve_prompt(1, 20, &[]).unwrap();
        mgr.allocate_slots(1, 12, &[]).unwrap();
        mgr.trim_request_to_num_tokens(1, 4);

        assert_eq!(mgr.num_blocks_for_request(1), 1);
        assert_eq!(mgr.num_reserved_blocks(), 4);
        assert_eq!(mgr.num_active_blocks() + mgr.num_reserved_blocks(), 5);

        assert_eq!(mgr.allocate_slots(1, 20, &[]).unwrap().len(), 4);
        assert_eq!(mgr.num_reserved_blocks(), 0);
    }

    #[test]
    fn test_allocation_fails_when_full() {
        let mut mgr = KVCacheManager::new(4, 4, false, vec![0]);
        // 4 blocks total, 1 null = 3 free

        mgr.allocate_slots(1, 12, &[]).unwrap(); // takes all 3
        assert!(mgr.allocate_slots(2, 4, &[]).is_none());
    }

    #[test]
    fn test_free_returns_blocks() {
        let mut mgr = KVCacheManager::new(8, 4, false, vec![0]);

        mgr.allocate_slots(1, 12, &[]).unwrap();
        assert_eq!(mgr.num_free_blocks(), 4); // 8-1null-3alloc = 4

        mgr.free(1);
        assert_eq!(mgr.num_free_blocks(), 7); // 8-1null = 7
        assert!(!mgr.has_request(1));
    }

    #[test]
    fn test_prefix_cache_hit() {
        let mut mgr = KVCacheManager::new(16, 4, true, vec![0]);

        // Request 1: tokens [1,2,3,4,5,6,7,8] = 2 blocks
        let tokens: Vec<u32> = (1..=8).collect();
        let hashes = compute_block_hashes(&tokens, 4, &[], &[]);

        mgr.allocate_slots(1, 8, &[]).unwrap();
        mgr.cache_blocks(1, &hashes, 8);

        // Free request 1 (blocks stay in cache)
        mgr.free(1);

        // Request 2: same prefix -> should get cache hit
        let computed = mgr.get_computed_blocks(&hashes, 12);
        assert_eq!(computed.num_computed_tokens, 8);
        assert_eq!(computed.block_ids.len(), 2);

        // Allocate with cached blocks
        let new_blocks = mgr.allocate_slots(2, 12, &computed.block_ids).unwrap();
        assert_eq!(new_blocks.len(), 1); // only 1 new block needed
        assert_eq!(mgr.num_blocks_for_request(2), 3); // 2 cached + 1 new
    }

    #[test]
    fn test_prefix_cache_partial_hit() {
        let mut mgr = KVCacheManager::new(16, 4, true, vec![0]);

        // Cache 2 blocks
        let tokens: Vec<u32> = (1..=8).collect();
        let hashes = compute_block_hashes(&tokens, 4, &[], &[]);
        mgr.allocate_slots(1, 8, &[]).unwrap();
        mgr.cache_blocks(1, &hashes, 8);
        mgr.free(1);

        // Request with 3 blocks: first 2 should hit cache, 3rd is new
        let tokens_ext: Vec<u32> = (1..=12).collect();
        let hashes_ext = compute_block_hashes(&tokens_ext, 4, &[], &[]);
        let computed = mgr.get_computed_blocks(&hashes_ext, 12);
        assert_eq!(computed.num_computed_tokens, 8);
    }

    #[test]
    fn test_prefix_cache_hit_with_group_aliases() {
        let mut mgr = KVCacheManager::new(16, 4, true, vec![0, 1]);
        let tokens: Vec<u32> = (1..=8).collect();
        let hashes = compute_block_hashes(&tokens, 4, &[], &[]);

        mgr.allocate_slots(1, 8, &[]).unwrap();
        assert_eq!(mgr.num_active_blocks(), 2);
        mgr.cache_blocks(1, &hashes, 8);
        assert_eq!(mgr.block_pool().num_cached_blocks(), 4);
        assert_eq!(mgr.num_prefix_cached_blocks(), 2);
        mgr.free(1);
        assert_eq!(mgr.num_active_blocks(), 0);
        assert_eq!(mgr.num_prefix_cached_blocks(), 2);

        let computed = mgr.get_computed_blocks(&hashes, 12);
        assert_eq!(computed.num_computed_tokens, 8);
        assert_eq!(computed.block_ids.len(), 2);
    }

    #[test]
    fn test_prefix_cache_hit_with_duplicate_group_aliases() {
        let mut mgr = KVCacheManager::new(16, 4, true, vec![0, 1]);
        let tokens: Vec<u32> = (1..=8).collect();
        let hashes = compute_block_hashes(&tokens, 4, &[], &[]);

        for request_id in [1, 2] {
            mgr.allocate_slots(request_id, 8, &[]).unwrap();
            mgr.cache_blocks(request_id, &hashes, 8);
        }
        mgr.free(1);
        mgr.free(2);

        let computed = mgr.get_computed_blocks(&hashes, 12);
        assert_eq!(computed.num_computed_tokens, 8);
        assert_eq!(computed.block_ids.len(), 2);
    }

    #[test]
    fn test_cache_blocks_incremental() {
        let mut mgr = KVCacheManager::new(16, 4, true, vec![0]);

        let tokens: Vec<u32> = (1..=16).collect();
        let hashes = compute_block_hashes(&tokens, 4, &[], &[]);

        mgr.allocate_slots(1, 16, &[]).unwrap();

        // Cache first 2 blocks
        mgr.cache_blocks(1, &hashes, 8);
        assert_eq!(mgr.num_cached_blocks(1), 2);

        // Cache all 4 blocks
        mgr.cache_blocks(1, &hashes, 16);
        assert_eq!(mgr.num_cached_blocks(1), 4);
    }

    #[test]
    fn test_slot_mapping() {
        let mut mgr = KVCacheManager::new(16, 4, false, vec![0]);

        mgr.allocate_slots(1, 8, &[]).unwrap();
        let block_ids = mgr.get_block_ids(1).unwrap().to_vec();

        // Map tokens 0..8
        let slots = mgr.get_slot_mapping(1, 0, 8).unwrap();
        assert_eq!(slots.len(), 8);

        // First 4 tokens should be in block_ids[0]
        for (i, slot) in slots.iter().enumerate().take(4) {
            assert_eq!(*slot, (block_ids[0] * 4 + i) as i64);
        }
        // Next 4 in block_ids[1]
        for (i, slot) in slots[4..].iter().enumerate().take(4) {
            assert_eq!(*slot, (block_ids[1] * 4 + i) as i64);
        }
    }

    #[test]
    fn test_slot_mapping_skip_cached() {
        let mut mgr = KVCacheManager::new(16, 4, true, vec![0]);

        let tokens: Vec<u32> = (1..=8).collect();
        let hashes = compute_block_hashes(&tokens, 4, &[], &[]);
        mgr.allocate_slots(1, 8, &[]).unwrap();
        mgr.cache_blocks(1, &hashes, 8);
        mgr.free(1);

        // New request reuses cache
        let computed = mgr.get_computed_blocks(&hashes, 12);
        mgr.allocate_slots(2, 12, &computed.block_ids).unwrap();

        // Slot mapping for only new tokens (starting from token 8)
        let slots = mgr.get_slot_mapping(2, 8, 4).unwrap();
        assert_eq!(slots.len(), 4);
    }

    #[test]
    fn test_block_table() {
        let mut mgr = KVCacheManager::new(16, 4, false, vec![0]);
        mgr.allocate_slots(1, 8, &[]).unwrap();

        let table = mgr.get_block_table(1, 5).unwrap();
        assert_eq!(table.len(), 5);
        // Last entries should be 0 (padding)
        assert_eq!(table[2], 0);
        assert_eq!(table[3], 0);
        assert_eq!(table[4], 0);
    }

    #[test]
    fn test_trim_request_allocation() {
        let mut mgr = KVCacheManager::new(8, 4, false, vec![0]);
        mgr.allocate_slots(1, 12, &[]).unwrap();
        assert_eq!(mgr.num_blocks_for_request(1), 3);
        assert_eq!(mgr.num_free_blocks(), 4); // 8 - 1 null - 3 alloc

        mgr.trim_request_to_num_tokens(1, 8); // 2 blocks
        assert_eq!(mgr.num_blocks_for_request(1), 2);
        assert_eq!(mgr.num_free_blocks(), 5);
    }

    #[test]
    fn test_trim_clamps_cached_blocks() {
        let mut mgr = KVCacheManager::new(16, 4, true, vec![0]);
        let tokens: Vec<u32> = (1..=16).collect();
        let hashes = compute_block_hashes(&tokens, 4, &[], &[]);

        mgr.allocate_slots(1, 16, &[]).unwrap();
        mgr.cache_blocks(1, &hashes, 16);
        assert_eq!(mgr.num_cached_blocks(1), 4);

        mgr.trim_request_to_num_tokens(1, 8);
        assert_eq!(mgr.num_blocks_for_request(1), 2);
        assert_eq!(mgr.num_cached_blocks(1), 2);
    }

    #[test]
    fn test_get_computed_blocks_caps_at_prompt_minus_one() {
        let mut mgr = KVCacheManager::new(16, 4, true, vec![0]);

        // Cache exactly 2 blocks (8 tokens)
        let tokens: Vec<u32> = (1..=8).collect();
        let hashes = compute_block_hashes(&tokens, 4, &[], &[]);
        mgr.allocate_slots(1, 8, &[]).unwrap();
        mgr.cache_blocks(1, &hashes, 8);
        mgr.free(1);

        // If num_tokens == 8, max_cache_hit = 7, which is less than 8 (2 blocks)
        // So we can only use 1 block (4 tokens)
        let computed = mgr.get_computed_blocks(&hashes, 8);
        assert_eq!(computed.num_computed_tokens, 4);
        assert_eq!(computed.block_ids.len(), 1);
    }

    #[test]
    fn test_reset_prefix_cache() {
        let mut mgr = KVCacheManager::new(8, 4, true, vec![0]);

        let tokens: Vec<u32> = (1..=4).collect();
        let hashes = compute_block_hashes(&tokens, 4, &[], &[]);
        mgr.allocate_slots(1, 4, &[]).unwrap();
        mgr.cache_blocks(1, &hashes, 4);

        // Can't reset while blocks are in use
        assert!(!mgr.reset_prefix_cache());

        mgr.free(1);
        assert!(mgr.reset_prefix_cache());

        // Cache should be empty now
        let computed = mgr.get_computed_blocks(&hashes, 8);
        assert_eq!(computed.num_computed_tokens, 0);
    }
}
