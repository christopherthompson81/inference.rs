//! Dispatch counts by pipeline, for tests that must know the build they check actually ran: an op's gate can route
//! its call to another kernel, and a test of the wrong kernel passes whatever the intended one computes.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

// live counts: dispatches are tallied only while one exists
static COUNTING: AtomicUsize = AtomicUsize::new(0);
// each pipeline's dispatches recorded while any count was live, in any thread
static TALLY: Mutex<Option<HashMap<&'static str, u64>>> = Mutex::new(None);

fn tally() -> std::sync::MutexGuard<'static, Option<HashMap<&'static str, u64>>> {
    TALLY
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub(crate) fn note_dispatch(name: &'static str) {
    if COUNTING.load(Ordering::Relaxed) > 0 {
        *tally()
            .get_or_insert_with(HashMap::new)
            .entry(name)
            .or_default() += 1;
    }
}

/// The dispatches each pipeline recorded since [`count_dispatches`] made it, in any thread (captured replays, which
/// record nothing, are not counted).
pub struct DispatchCount {
    start: HashMap<&'static str, u64>,
}

/// Starts counting dispatches by pipeline name.
pub fn count_dispatches() -> DispatchCount {
    COUNTING.fetch_add(1, Ordering::Relaxed);
    let start = tally().clone().unwrap_or_default();
    DispatchCount { start }
}

impl DispatchCount {
    /// Every pipeline that dispatched since the count began, with its dispatches, by name.
    pub fn counts(&self) -> Vec<(&'static str, u64)> {
        let now = tally().clone().unwrap_or_default();
        let mut counts: Vec<_> = now
            .into_iter()
            .map(|(name, n)| (name, n - self.start.get(name).copied().unwrap_or(0)))
            .filter(|&(_, n)| n > 0)
            .collect();
        counts.sort_unstable();
        counts
    }

    /// The dispatches of the pipeline named `name` since the count began.
    pub fn of(&self, name: &str) -> u64 {
        self.counts()
            .into_iter()
            .find(|&(n, _)| n == name)
            .map_or(0, |(_, count)| count)
    }

    /// Panics, listing what did dispatch, unless the pipeline named `name` dispatched since the count began.
    #[track_caller]
    pub fn assert_ran(&self, name: &str) {
        let counts = self.counts();
        assert!(
            counts.iter().any(|&(n, _)| n == name),
            "{name} never dispatched; these did: {counts:?}"
        );
    }
}

impl Drop for DispatchCount {
    fn drop(&mut self) {
        COUNTING.fetch_sub(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::{count_dispatches, note_dispatch};

    // a count sees only what dispatched while it lived; nothing is tallied with none live
    #[test]
    fn a_count_sees_what_dispatched_while_it_lived() {
        note_dispatch("before");
        let outer = count_dispatches();
        note_dispatch("kernel_a");
        let inner = count_dispatches();
        note_dispatch("kernel_a");
        note_dispatch("kernel_b");
        assert_eq!(outer.counts(), vec![("kernel_a", 2), ("kernel_b", 1)]);
        assert_eq!(inner.counts(), vec![("kernel_a", 1), ("kernel_b", 1)]);
        assert_eq!(outer.of("before"), 0);
        inner.assert_ran("kernel_b");
        let missing = std::panic::catch_unwind(|| inner.assert_ran("kernel_c"));
        assert!(missing.is_err());
        drop(inner);
        drop(outer);
        note_dispatch("after");
        assert_eq!(count_dispatches().of("after"), 0);
    }
}
