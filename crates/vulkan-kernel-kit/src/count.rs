//! Dispatch counts by pipeline, for tests that must know the build they check actually ran: an op's gate can route
//! its call to another kernel, and a test of the wrong kernel passes whatever the intended one computes.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// Set to `"1"` (stderr) or a file path to report built pipelines that never dispatched when a device drops.
pub const DISPATCH_REPORT_ENV: &str = "VULKAN_KIT_DISPATCH_REPORT";

// live counts: dispatches are tallied only while one exists
static COUNTING: AtomicUsize = AtomicUsize::new(0);
// each pipeline's dispatches recorded while any count was live, in any thread
static TALLY: Mutex<Option<HashMap<&'static str, u64>>> = Mutex::new(None);
// built and dispatched pipeline names across the process for suite-level coverage reporting
static BUILT: Mutex<Option<HashSet<&'static str>>> = Mutex::new(None);
static EVER_DISPATCHED: Mutex<Option<HashSet<&'static str>>> = Mutex::new(None);

fn report_target() -> Option<&'static std::ffi::OsStr> {
    static TARGET: OnceLock<Option<std::ffi::OsString>> = OnceLock::new();
    TARGET
        .get_or_init(|| std::env::var_os(DISPATCH_REPORT_ENV))
        .as_deref()
}

fn tally() -> std::sync::MutexGuard<'static, Option<HashMap<&'static str, u64>>> {
    TALLY
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub(crate) fn note_built(name: &'static str) {
    if report_target().is_some() || COUNTING.load(Ordering::Relaxed) > 0 {
        BUILT
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get_or_insert_with(HashSet::new)
            .insert(name);
    }
}

pub(crate) fn note_dispatch(name: &'static str) {
    let counting = COUNTING.load(Ordering::Relaxed) > 0;
    if counting {
        *tally()
            .get_or_insert_with(HashMap::new)
            .entry(name)
            .or_default() += 1;
    }
    if counting || report_target().is_some() {
        EVER_DISPATCHED
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get_or_insert_with(HashSet::new)
            .insert(name);
    }
}

/// Every pipeline built in this process that has never dispatched, sorted by name.
pub fn untouched_pipelines() -> Vec<&'static str> {
    let built = BUILT
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone()
        .unwrap_or_default();
    let ran = EVER_DISPATCHED
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone()
        .unwrap_or_default();
    let mut untouched: Vec<&'static str> = built.difference(&ran).copied().collect();
    untouched.sort_unstable();
    untouched
}

pub(crate) fn flush_dispatch_report() {
    let Some(target) = report_target() else {
        return;
    };
    let untouched = untouched_pipelines();
    let total_built = BUILT
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .as_ref()
        .map_or(0, HashSet::len);
    let summary = format!(
        "vulkan dispatch coverage: {}/{total_built} built pipelines dispatched ({} untouched)\n{}",
        total_built.saturating_sub(untouched.len()),
        untouched.len(),
        untouched.join("\n")
    );
    if target == "1" {
        eprintln!("{summary}");
    } else if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(target)
    {
        use std::io::Write;
        let _ = writeln!(file, "{summary}");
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
    use super::{count_dispatches, note_built, note_dispatch, untouched_pipelines};

    // a count sees only what dispatched while it lived; nothing is tallied with none live
    #[test]
    fn a_count_sees_what_dispatched_while_it_lived() {
        note_dispatch("before");
        let outer = count_dispatches();
        note_built("built_and_ran");
        note_built("built_never_ran");
        note_dispatch("built_and_ran");
        note_dispatch("kernel_a");
        let inner = count_dispatches();
        note_dispatch("kernel_a");
        note_dispatch("kernel_b");
        assert_eq!(
            outer.counts(),
            vec![("built_and_ran", 1), ("kernel_a", 2), ("kernel_b", 1)]
        );
        assert_eq!(inner.counts(), vec![("kernel_a", 1), ("kernel_b", 1)]);
        assert_eq!(outer.of("before"), 0);
        inner.assert_ran("kernel_b");
        let missing = std::panic::catch_unwind(|| inner.assert_ran("kernel_c"));
        assert!(missing.is_err());
        let untouched = untouched_pipelines();
        assert!(untouched.contains(&"built_never_ran"), "{untouched:?}");
        assert!(!untouched.contains(&"built_and_ran"), "{untouched:?}");
        drop(inner);
        drop(outer);
        note_dispatch("after");
        assert_eq!(count_dispatches().of("after"), 0);
    }
}
