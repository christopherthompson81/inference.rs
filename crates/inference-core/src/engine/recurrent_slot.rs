use std::sync::MutexGuard;

use crate::{
    kv_cache::{HybridCache, RecurrentSnapshotSlot},
    paged_attention::block_hash::BlockHash,
    pipeline::Pipeline,
    prefix_cacher::{PagedPrefixCheckpoint, PrefixCacheManagerV2},
};

pub(super) fn hybrid_cache(pipeline: &dyn Pipeline) -> Option<MutexGuard<'_, HybridCache>> {
    let cache = pipeline.cache();
    cache.is_hybrid().then(|| cache.hybrid())
}

/// The longest cached prefix whose state the pool still holds; entries that lost theirs to a running sequence are dropped.
pub(super) fn longest_held_prefix(
    hybrid: Option<&HybridCache>,
    prefix_cacher: &mut PrefixCacheManagerV2,
    block_hashes: &[BlockHash],
    max_blocks: usize,
) -> Option<(usize, PagedPrefixCheckpoint)> {
    loop {
        let (n_blocks, checkpoint) =
            prefix_cacher.peek_longest_paged_recurrent_prefix(block_hashes, max_blocks)?;
        if hybrid.is_none_or(|cache| cache.recurrent_snapshot_held(checkpoint.recurrent_snapshot)) {
            return Some((n_blocks, checkpoint));
        }
        prefix_cacher.drop_paged_recurrent_prefix(&block_hashes[..n_blocks]);
    }
}

/// An arriving request's recurrent slot. The snapshot it matched is renewed first, or this slot and the states of the
/// requests scheduled before it could reclaim that one.
pub(super) fn take_recurrent_slot(
    hybrid: &mut HybridCache,
    matched: Option<RecurrentSnapshotSlot>,
    sequence_id: usize,
    defer_initialization: bool,
) -> inference_tensor::Result<usize> {
    if let Some(snapshot) = matched {
        hybrid.touch_recurrent_snapshot(snapshot);
    }
    match defer_initialization {
        true => hybrid.reserve_seq_uninitialized(sequence_id),
        false => hybrid.allocate_seq(sequence_id),
    }
}

#[cfg(test)]
mod tests {
    use inference_tensor::{DType, Device, Result};

    use super::*;
    use crate::{
        kv_cache::{
            HOST_BACKED_GPU_PREFIXES, HybridCacheConfig, HybridLayerType, RecurrentLayerConfig,
            RecurrentStateSpec, recurrent_pool_capacity,
        },
        paged_attention::block_hash::compute_block_hashes,
    };

    const BLOCK: usize = 4;
    const BLOCKS: usize = 2;
    const SERVING: usize = 4;
    const RUNNING: usize = 0;

    struct Pool {
        hybrid: HybridCache,
        prefix_cacher: PrefixCacheManagerV2,
        running_slot: usize,
        stored: u32,
    }

    impl Pool {
        // one running sequence, every other slot a state it stored, each of another prompt
        fn full() -> Result<Self> {
            let capacity = recurrent_pool_capacity(SERVING, Some(HOST_BACKED_GPU_PREFIXES));
            let config = HybridCacheConfig {
                layer_types: vec![HybridLayerType::Recurrent],
                max_seq_len: 32,
                recurrent: RecurrentLayerConfig {
                    conv_dim: 2,
                    conv_width: 3,
                    state: RecurrentStateSpec::Opaque { dims: vec![2, 2] },
                    recurrent_dtype: None,
                },
                auxiliary: Vec::new(),
                initial_capacity: Some(capacity),
            };
            let mut hybrid = HybridCache::new(config, DType::F32, &[Device::Cpu])?;
            let running_slot = take_recurrent_slot(&mut hybrid, None, RUNNING, false)?;
            let mut pool = Self {
                hybrid,
                prefix_cacher: PrefixCacheManagerV2::new(2 * capacity, false, true),
                running_slot,
                stored: 0,
            };
            while pool.hybrid.recurrent_slots_used() < capacity {
                pool.store_next()?;
            }
            assert_eq!(pool.hybrid.recurrent_capacity(), capacity);
            Ok(pool)
        }

        fn store_next(&mut self) -> Result<()> {
            let hashes = prompt(self.stored);
            self.stored += 1;
            let snapshot = self
                .hybrid
                .store_recurrent_snapshot(RUNNING, self.running_slot, BLOCKS * BLOCK)?
                .expect("a snapshot gives way");
            let owner = hashes[BLOCKS - 1];
            self.prefix_cacher
                .add_paged_recurrent_prefix(owner, hashes, snapshot, None);
            Ok(())
        }

        fn matched(&mut self, prompt_id: u32) -> Option<RecurrentSnapshotSlot> {
            let hashes = prompt(prompt_id);
            longest_held_prefix(Some(&self.hybrid), &mut self.prefix_cacher, &hashes, BLOCKS)
                .map(|(_, checkpoint)| checkpoint.recurrent_snapshot)
        }

        fn arrive(&mut self, sequence_id: usize, prompt_id: u32) -> Result<usize> {
            let matched = self.matched(prompt_id);
            take_recurrent_slot(&mut self.hybrid, matched, sequence_id, false)
        }
    }

    fn prompt(id: u32) -> Vec<BlockHash> {
        compute_block_hashes(&[id; BLOCKS * BLOCK], BLOCK, &[], &[])
    }

    #[test]
    fn a_waiting_request_keeps_its_match_while_others_fill_the_pool() -> Result<()> {
        let mut pool = Pool::full()?;
        let (oldest, others) = (0, pool.stored - 1);
        let slot = pool.arrive(1, oldest)?;
        // requests that match nothing, then states of the running one, until every other prompt's state has gone
        let new_prompt = 1000;
        for sequence_id in 2..SERVING {
            pool.arrive(sequence_id, new_prompt)?;
        }
        let arrived = u32::try_from(SERVING - 1).expect("a few");
        for _ in arrived..others {
            pool.store_next()?;
        }
        for other in 1..=others {
            assert!(pool.matched(other).is_none(), "prompt {other}");
        }
        let matched = pool.matched(oldest).expect("the waiting request's state");
        assert!(pool.hybrid.restore_recurrent_snapshot(1, slot, matched)?);
        Ok(())
    }

    #[test]
    fn matched_snapshots_still_give_way_to_requests() -> Result<()> {
        let mut pool = Pool::full()?;
        let capacity = pool.hybrid.recurrent_capacity();
        for prompt_id in 0..pool.stored {
            let matched = pool.matched(prompt_id).expect("a full pool of states");
            pool.hybrid.touch_recurrent_snapshot(matched);
        }
        let mut slots = vec![pool.running_slot];
        for sequence_id in 1..capacity {
            let slot = pool.arrive(sequence_id, u32::try_from(sequence_id).expect("a few") - 1)?;
            assert!(!slots.contains(&slot));
            slots.push(slot);
        }
        // no request waited for a slot or made the pool grow, though each displaced a state that some request matched
        assert_eq!(pool.hybrid.recurrent_capacity(), capacity);
        Ok(())
    }
}
