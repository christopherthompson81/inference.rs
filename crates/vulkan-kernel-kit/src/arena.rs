//! Device memory blocks the pooled buffers are bound into at offsets, so freed ranges of any size merge and serve any
//! later size (as CUDA's stream-ordered allocator splits and joins its blocks), with no driver allocation per buffer.

use std::collections::BTreeMap;

use ash::vk;

// a new block is this many times what the arena holds, between these: a small model holds little, and a large prompt's
// working set still spans a few blocks
pub(crate) const BLOCK_GROWTH: u64 = 4;
pub(crate) const FIRST_BLOCK_BYTES: u64 = 32 << 20;
const MAX_BLOCK_BYTES: u64 = 512 << 20;
/// Ranges are placed at multiples of this, which covers every storage buffer's alignment.
pub(crate) const RANGE_ALIGN: u64 = 4 << 10;

struct Block {
    memory: vk::DeviceMemory,
    size: u64,
    // free ranges by offset, neighbours always merged
    free: BTreeMap<u64, u64>,
}

impl Block {
    fn free_bytes(&self) -> u64 {
        self.free.values().sum()
    }

    fn is_empty(&self) -> bool {
        self.free.get(&0) == Some(&self.size)
    }

    fn give_back(&mut self, offset: u64, len: u64) {
        let (mut start, mut end) = (offset, offset + len);
        if let Some((&before, &before_len)) = self.free.range(..offset).next_back()
            && before + before_len == start
        {
            self.free.remove(&before);
            start = before;
        }
        if let Some(after_len) = self.free.remove(&end) {
            end += after_len;
        }
        self.free.insert(start, end - start);
    }
}

/// Arena occupancy and fragmentation snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArenaStats {
    pub blocks: usize,
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub free_ranges: usize,
    pub largest_free: u64,
}

impl ArenaStats {
    /// Share of free bytes unavailable to a single contiguous allocation (`0.0` = unfragmented, `1.0` = fully split).
    pub fn fragmentation(&self) -> f64 {
        if self.free_bytes == 0 {
            0.0
        } else {
            1.0 - self.largest_free as f64 / self.free_bytes as f64
        }
    }
}

#[derive(Default)]
pub(crate) struct Arena {
    blocks: Vec<Block>,
    // the device-local memory type the blocks were allocated from
    memory_type: Option<u32>,
}

impl Arena {
    pub(crate) fn memory_type(&self) -> Option<u32> {
        self.memory_type
    }

    /// A range of `len` bytes (a multiple of [`RANGE_ALIGN`]) from the free range that fits it most closely.
    pub(crate) fn carve(&mut self, len: u64) -> Option<(vk::DeviceMemory, u64)> {
        let (block, offset, _) = self
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(b, block)| {
                block
                    .free
                    .iter()
                    .filter(|&(_, &free)| free >= len)
                    .map(move |(&offset, &free)| (b, offset, free))
            })
            .min_by_key(|&(_, offset, free)| (free, offset))?;
        let block = &mut self.blocks[block];
        let free = block.free.remove(&offset).expect("a listed range");
        if free > len {
            block.free.insert(offset + len, free - len);
        }
        Some((block.memory, offset))
    }

    /// The size of the next block, which a range of `len` bytes has to fit.
    pub(crate) fn next_block(&self, len: u64) -> u64 {
        (BLOCK_GROWTH * self.total_bytes())
            .clamp(FIRST_BLOCK_BYTES, MAX_BLOCK_BYTES)
            .max(len)
    }

    /// Adds a block of `size` bytes, all of it free.
    pub(crate) fn add(&mut self, memory: vk::DeviceMemory, size: u64, memory_type: u32) {
        self.memory_type = Some(memory_type);
        self.blocks.push(Block {
            memory,
            size,
            free: BTreeMap::from([(0, size)]),
        });
    }

    pub(crate) fn give_back(&mut self, memory: vk::DeviceMemory, offset: u64, len: u64) {
        self.blocks
            .iter_mut()
            .find(|block| block.memory == memory)
            .expect("a range of a live block")
            .give_back(offset, len);
    }

    /// The bytes free inside the blocks.
    pub(crate) fn free_bytes(&self) -> u64 {
        self.blocks.iter().map(Block::free_bytes).sum()
    }

    /// The total bytes held by all arena blocks.
    pub(crate) fn total_bytes(&self) -> u64 {
        self.blocks.iter().map(|block| block.size).sum()
    }

    /// Snapshot of arena blocks, free ranges, and largest contiguous free range.
    pub(crate) fn stats(&self) -> ArenaStats {
        let mut total_bytes = 0u64;
        let mut free_bytes = 0u64;
        let mut free_ranges = 0usize;
        let mut largest_free = 0u64;
        for block in &self.blocks {
            total_bytes += block.size;
            free_ranges += block.free.len();
            for &len in block.free.values() {
                free_bytes += len;
                largest_free = largest_free.max(len);
            }
        }
        ArenaStats {
            blocks: self.blocks.len(),
            total_bytes,
            free_bytes,
            free_ranges,
            largest_free,
        }
    }

    /// The blocks no range is carved from, out of the arena as `(memory, size)`, for the caller to free.
    pub(crate) fn take_empty(&mut self) -> Vec<(vk::DeviceMemory, u64)> {
        let (empty, kept) = std::mem::take(&mut self.blocks)
            .into_iter()
            .partition(Block::is_empty);
        self.blocks = kept;
        empty
            .into_iter()
            .map(|block: Block| (block.memory, block.size))
            .collect()
    }

    /// # Safety
    /// No buffer bound into a block may still be used.
    pub(crate) unsafe fn destroy(&mut self, device: &ash::Device) {
        for block in self.blocks.drain(..) {
            // SAFETY: the caller's contract
            unsafe { device.free_memory(block.memory, None) };
        }
    }
}

#[cfg(test)]
mod tests {
    use ash::vk::Handle;

    use super::*;

    const MIB: u64 = 1 << 20;

    fn arena(blocks: &[u64]) -> Arena {
        let mut arena = Arena::default();
        for (i, &size) in blocks.iter().enumerate() {
            arena.add(vk::DeviceMemory::from_raw(i as u64 + 1), size, 0);
        }
        arena
    }

    #[test]
    fn freed_neighbours_merge_into_one_larger_range() {
        let mut arena = arena(&[512 * MIB]);
        let a = arena.carve(128 * MIB).unwrap();
        let b = arena.carve(128 * MIB).unwrap();
        let c = arena.carve(256 * MIB).unwrap();
        assert!(arena.carve(MIB).is_none());
        arena.give_back(a.0, a.1, 128 * MIB);
        assert!(arena.carve(256 * MIB).is_none());
        arena.give_back(b.0, b.1, 128 * MIB);
        assert_eq!(arena.carve(256 * MIB), Some((a.0, 0)));
        arena.give_back(a.0, 0, 256 * MIB);
        arena.give_back(c.0, c.1, 256 * MIB);
        assert_eq!(arena.take_empty().len(), 1);
    }

    #[test]
    fn blocks_grow_with_the_arena_up_to_the_largest() {
        let mut arena = arena(&[]);
        let mut sizes = Vec::new();
        for _ in 0..4 {
            let size = arena.next_block(MIB);
            arena.add(vk::DeviceMemory::from_raw(1), size, 0);
            sizes.push(size / MIB);
        }
        assert_eq!(sizes, [32, 128, 512, 512]);
        assert_eq!(arena.next_block(700 * MIB), 700 * MIB);
    }

    #[test]
    fn carving_takes_the_closest_fit_across_blocks() {
        let mut arena = arena(&[512 * MIB, 512 * MIB]);
        let big = arena.carve(480 * MIB).unwrap();
        let small = arena.carve(32 * MIB).unwrap();
        // the 32 MiB tail of the first block, not the second block
        assert_eq!(small, (big.0, 480 * MIB));
        assert_eq!(arena.free_bytes(), 512 * MIB);
        let empty = arena.take_empty();
        assert_eq!(empty.len(), 1);
        assert_ne!(empty[0].0, big.0);
    }

    #[test]
    fn arena_stats_report_fragmentation_and_largest_free() {
        let mut arena = arena(&[512 * MIB]);
        let a = arena.carve(128 * MIB).unwrap();
        let _b = arena.carve(128 * MIB).unwrap();
        let c = arena.carve(128 * MIB).unwrap();
        let _d = arena.carve(128 * MIB).unwrap();
        arena.give_back(a.0, a.1, 128 * MIB);
        arena.give_back(c.0, c.1, 128 * MIB);
        let stats = arena.stats();
        assert_eq!(stats.blocks, 1);
        assert_eq!(stats.total_bytes, 512 * MIB);
        assert_eq!(stats.free_bytes, 256 * MIB);
        assert_eq!(stats.free_ranges, 2);
        assert_eq!(stats.largest_free, 128 * MIB);
        assert!((stats.fragmentation() - 0.5).abs() < 1e-9);
    }
}
