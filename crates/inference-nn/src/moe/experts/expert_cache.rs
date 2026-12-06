//! The host side of a per-layer device cache of routed experts: which expert each slot holds, which slot to give up
//! next, and which missed experts to admit first.

/// The slot a miss maps to: left zeroed, so the device's share of a host-served route is exactly 0 (a slot mid-copy
/// could hold non-finite scales).
#[cfg(feature = "cuda")]
pub(super) const MISS_SLOT: u32 = 0;

pub(super) struct CacheState {
    // expert -> slot whose copy has landed
    pub(super) slot_of: Vec<Option<usize>>,
    // slot -> expert it holds or is receiving
    pub(super) expert_in: Vec<Option<usize>>,
    pub(super) pending: Vec<bool>,
    // MISS_SLOT, for a cache whose misses read it
    reserved: Option<usize>,
}

impl CacheState {
    /// A cache whose misses read the zeroed [`MISS_SLOT`], which never takes an expert.
    #[cfg(feature = "cuda")]
    pub(super) fn with_miss_slot(experts: usize, slots: usize) -> Self {
        Self {
            reserved: Some(MISS_SLOT as usize),
            ..Self::new(experts, slots)
        }
    }

    pub(super) fn new(experts: usize, slots: usize) -> Self {
        Self {
            slot_of: vec![None; experts],
            expert_in: vec![None; slots],
            pending: vec![false; slots],
            reserved: None,
        }
    }

    // the least recently used slot (by the steps the GPU stamped) no in-flight copy targets and this forward does not
    // read
    pub(super) fn victim(&self, in_use: &[bool], stamps: &[u32]) -> Option<usize> {
        (0..self.expert_in.len())
            .filter(|&s| Some(s) != self.reserved && !in_use[s] && !self.pending[s])
            .min_by_key(|&s| (self.expert_in[s].is_some(), stamps[s]))
    }
}

/// The distinct `experts` a step missed, the ones most of its tokens missed first: the order fills admit them in.
pub(super) fn admission_order(mut experts: Vec<usize>) -> Vec<usize> {
    experts.sort_unstable();
    let mut runs = experts
        .chunk_by(|a, b| a == b)
        .map(|run| (run.len(), run[0]))
        .collect::<Vec<_>>();
    runs.sort_by_key(|&(n, _)| std::cmp::Reverse(n));
    runs.into_iter().map(|(_, expert)| expert).collect()
}
