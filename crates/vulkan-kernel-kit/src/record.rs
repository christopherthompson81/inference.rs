//! A run's dispatches recorded for replay as bench cases: under `RECORD_ENV` (a directory), the first dispatch of each
//! pipeline, push constants, grid and bound buffers' sizes is written there with its SPIR-V, and the bound buffers of
//! up to `SNAPSHOT_MAX_BYTES` are copied in stream order just before it (tables, lengths, indices), so a replay reads
//! what the run read where it matters; larger ones (weights, caches) replay zeroed. Record with capture replay off: a
//! captured batch never finishes, so its snapshots are never written.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use ash::vk;

use crate::{Buffer, Pipeline, PipelineSpec, Recorder, Result};

/// The directory a run's dispatches are recorded into ([`crate::Bench::replay_recorded`] replays them).
pub const RECORD_ENV: &str = "VULKAN_KIT_RECORD";
// bound buffers to this size are snapshot; larger ones replay zeroed
const SNAPSHOT_MAX_BYTES: u64 = 1 << 20;
// the snapshots' bytes in all, and the dispatches recorded, after which recording stops
const SNAPSHOT_BUDGET_BYTES: u64 = 256 << 20;
const MAX_RECORDS: usize = 1024;
const META_FILE: &str = "dispatch.txt";
// each record's dispatches in the run so far, rewritten every this many dispatches and on a flush
const COUNTS_FILE: &str = "counts.txt";
const COUNTS_EVERY: u64 = 4096;
const SPIRV_DIR: &str = "spirv";

// a dispatch's identity: its pipeline, push constants, grid and bound buffers' capacities
type Key = (&'static str, Vec<u8>, [u32; 3], Vec<u64>);

struct Pending {
    dir: PathBuf,
    // each snapshot's binding and buffer, written out once its batch has finished
    snapshots: Vec<(usize, Arc<Buffer>)>,
}

struct State {
    dir: PathBuf,
    // each dispatch identity's record and its dispatches so far
    seen: std::collections::HashMap<Key, (usize, u64)>,
    noted: u64,
    records: usize,
    snapshot_bytes: u64,
    spirv: HashSet<&'static str>,
    pending: Vec<Pending>,
}

static TARGET: OnceLock<Option<PathBuf>> = OnceLock::new();
static STATE: Mutex<Option<State>> = Mutex::new(None);
// every buffer's size as made, while recording: a handle the driver reuses is noted again when its buffer is made
static SIZES: Mutex<Option<std::collections::HashMap<vk::Buffer, u64>>> = Mutex::new(None);

/// Notes a buffer made (pooled, exact or imported) and its size, while recording.
pub(crate) fn note_buffer(buffer: vk::Buffer, bytes: u64) {
    if wanted() {
        SIZES
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get_or_insert_with(Default::default)
            .insert(buffer, bytes);
    }
}

fn buffer_bytes(buffer: vk::Buffer) -> Option<u64> {
    SIZES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .as_ref()?
        .get(&buffer)
        .copied()
}

fn target() -> &'static Option<PathBuf> {
    TARGET.get_or_init(|| std::env::var_os(RECORD_ENV).map(PathBuf::from))
}

// a test's recording target in place of RECORD_ENV, set before the process opens a device
#[cfg(all(test, feature = "device-tests"))]
fn record_into(dir: PathBuf) {
    assert!(
        TARGET.set(Some(dir)).is_ok(),
        "the recording target was read already"
    );
}

/// Whether this process records its dispatches.
pub(crate) fn wanted() -> bool {
    target().is_some()
}

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

// a retained snapshot is held by its batch too: back to one owner, the batch has finished and its copy landed
fn flush(state: &mut State) {
    state.pending.retain(|pending| {
        if pending
            .snapshots
            .iter()
            .any(|(_, b)| Arc::strong_count(b) > 1)
        {
            return true;
        }
        for (binding, buffer) in &pending.snapshots {
            let mut bytes = vec![0u8; buffer.len()];
            if buffer.read_mapped(&mut bytes).is_ok() {
                let _ = std::fs::write(pending.dir.join(format!("buffer{binding}.bin")), &bytes);
            }
        }
        false
    });
}

fn write_counts(state: &State) {
    let mut counts: Vec<(usize, u64)> = state.seen.values().copied().collect();
    counts.sort_unstable();
    let text: String = counts
        .iter()
        .map(|(record, count)| format!("{record:04} {count}\n"))
        .collect();
    let _ = std::fs::write(state.dir.join(COUNTS_FILE), text);
}

/// Writes out every snapshot whose batch has finished and the dispatch counts; a recording's last few snapshots wait
/// for this or the next dispatch.
pub fn flush_recording() {
    if let Some(state) = state().as_mut() {
        flush(state);
        write_counts(state);
    }
}

pub(crate) fn note(
    recorder: &Recorder<'_>,
    pipeline: &Pipeline,
    buffers: &[vk::Buffer],
    push: &[u8],
    groups: [u32; 3],
) {
    let Some(root) = target() else { return };
    let mut guard = state();
    let state = guard.get_or_insert_with(|| State {
        dir: root.clone(),
        seen: std::collections::HashMap::new(),
        noted: 0,
        records: 0,
        snapshot_bytes: 0,
        spirv: HashSet::new(),
        pending: Vec::new(),
    });
    flush(state);
    state.noted += 1;
    if state.noted.is_multiple_of(COUNTS_EVERY) {
        write_counts(state);
    }
    let Some(sizes) = buffers
        .iter()
        .map(|&b| buffer_bytes(b))
        .collect::<Option<Vec<u64>>>()
    else {
        return;
    };
    let key: Key = (pipeline.name(), push.to_vec(), groups, sizes.clone());
    if let Some(seen) = state.seen.get_mut(&key) {
        seen.1 += 1;
        return;
    }
    if state.records >= MAX_RECORDS {
        return;
    }
    state.seen.insert(key, (state.records, 1));
    let dir = state.dir.join(format!("{:04}", state.records));
    if write_meta(
        &state.dir,
        &dir,
        pipeline,
        recorder.pending_shape(),
        push,
        groups,
        &sizes,
    )
    .is_err()
    {
        return;
    }
    if state.spirv.insert(pipeline.name()) {
        let _ = std::fs::write(spirv_path(&state.dir, pipeline.name()), pipeline.spec.spirv);
    }
    state.records += 1;
    let Some(device) = recorder.context.arc() else {
        return;
    };
    let mut snapshots = Vec::new();
    recorder.beside_next_dispatch(|| {
        for (binding, (&buffer, &bytes)) in buffers.iter().zip(&sizes).enumerate() {
            if bytes > SNAPSHOT_MAX_BYTES || state.snapshot_bytes + bytes > SNAPSHOT_BUDGET_BYTES {
                continue;
            }
            let Ok(snapshot) = Buffer::host(&device, bytes as usize) else {
                continue;
            };
            let snapshot = Arc::new(snapshot);
            recorder.copy(buffer, 0, snapshot.buffer, 0, bytes);
            recorder.retain(snapshot.clone());
            state.snapshot_bytes += bytes;
            snapshots.push((binding, snapshot));
        }
    });
    state.pending.push(Pending { dir, snapshots });
}

fn spirv_path(root: &Path, name: &str) -> PathBuf {
    root.join(SPIRV_DIR).join(format!("{name}.spv"))
}

fn write_meta(
    root: &Path,
    dir: &Path,
    pipeline: &Pipeline,
    label: Option<String>,
    push: &[u8],
    groups: [u32; 3],
    sizes: &[u64],
) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    std::fs::create_dir_all(root.join(SPIRV_DIR))?;
    let spec = &pipeline.spec;
    let join = |v: &[u64]| v.iter().map(u64::to_string).collect::<Vec<_>>().join(",");
    let mut meta = String::new();
    let _ = writeln!(meta, "name {}", spec.name);
    let _ = writeln!(meta, "label {}", label.unwrap_or_default());
    let _ = writeln!(meta, "bindings {}", spec.bindings);
    let _ = writeln!(meta, "push_bytes {}", spec.push_bytes);
    let _ = writeln!(meta, "subgroup {}", spec.subgroup.unwrap_or(0));
    let constants: Vec<u64> = spec.values().into_iter().map(u64::from).collect();
    let _ = writeln!(meta, "constants {}", join(&constants));
    let _ = writeln!(meta, "groups {}", join(&groups.map(u64::from)));
    let _ = writeln!(
        meta,
        "push {}",
        push.iter().map(|b| format!("{b:02x}")).collect::<String>()
    );
    let _ = writeln!(meta, "sizes {}", join(sizes));
    std::fs::write(dir.join(META_FILE), meta)
}

/// A recorded dispatch, read back for replay.
#[derive(Clone)]
pub struct Recorded {
    pub dir: PathBuf,
    pub name: String,
    /// Its op's profile shape, where it gave one.
    pub label: String,
    pub groups: [u32; 3],
    pub push: Vec<u8>,
    /// Each binding's capacity, and its snapshot where one was taken.
    pub buffers: Vec<(u64, Option<Vec<u8>>)>,
    /// Its dispatches in the run, as last written (0: no count written).
    pub count: u64,
    spec: PipelineSpec,
}

impl Recorded {
    /// Every dispatch recorded under `root`, in the order recorded; one whose snapshots were never written (its batch
    /// unfinished at exit) is left out.
    pub fn read_all(root: &Path) -> Result<Vec<Self>> {
        let mut dirs: Vec<PathBuf> = std::fs::read_dir(root)
            .map_err(|err| crate::Error::Invalid(format!("{}: {err}", root.display())))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.join(META_FILE).is_file())
            .collect();
        dirs.sort();
        let counts: std::collections::HashMap<String, u64> =
            std::fs::read_to_string(root.join(COUNTS_FILE))
                .unwrap_or_default()
                .lines()
                .filter_map(|l| {
                    let (record, count) = l.split_once(' ')?;
                    Some((record.to_string(), count.parse().ok()?))
                })
                .collect();
        Ok(dirs
            .into_iter()
            .filter_map(|dir| {
                let mut recorded = Self::read(root, &dir)?;
                let name = dir.file_name()?.to_string_lossy().into_owned();
                recorded.count = counts.get(&name).copied().unwrap_or(0);
                Some(recorded)
            })
            .collect())
    }

    fn read(root: &Path, dir: &Path) -> Option<Self> {
        let meta = std::fs::read_to_string(dir.join(META_FILE)).ok()?;
        let field = |key: &str| {
            meta.lines()
                .find_map(|l| l.strip_prefix(key).and_then(|rest| rest.strip_prefix(' ')))
                .unwrap_or("")
                .to_string()
        };
        let numbers = |key: &str| -> Option<Vec<u64>> {
            let text = field(key);
            if text.is_empty() {
                return Some(Vec::new());
            }
            text.split(',').map(|n| n.parse().ok()).collect()
        };
        let name = field("name");
        let groups = numbers("groups")?;
        let sizes = numbers("sizes")?;
        let push_hex = field("push");
        let push = (0..push_hex.len() / 2)
            .map(|i| u8::from_str_radix(&push_hex[2 * i..2 * i + 2], 16).ok())
            .collect::<Option<Vec<u8>>>()?;
        let mut buffers = Vec::with_capacity(sizes.len());
        for (binding, &size) in sizes.iter().enumerate() {
            let snapshot = if size <= SNAPSHOT_MAX_BYTES {
                // a binding small enough that was not written is one whose batch never finished
                Some(std::fs::read(dir.join(format!("buffer{binding}.bin"))).ok()?)
            } else {
                None
            };
            buffers.push((size, snapshot));
        }
        let spirv: &'static [u8] = Box::leak(
            std::fs::read(spirv_path(root, &name))
                .ok()?
                .into_boxed_slice(),
        );
        let constants: &'static [u32] = Box::leak(
            numbers("constants")?
                .into_iter()
                .map(|c| c as u32)
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        );
        let leaked_name: &'static str = Box::leak(name.clone().into_boxed_str());
        let subgroup = field("subgroup").parse::<u32>().ok().filter(|&s| s > 0);
        let spec = PipelineSpec::new(
            spirv,
            field("bindings").parse().ok()?,
            field("push_bytes").parse().ok()?,
            leaked_name,
        )
        .subgroup(subgroup)
        .constants(constants);
        Some(Self {
            dir: dir.to_path_buf(),
            name,
            label: field("label"),
            groups: [
                *groups.first()? as u32,
                *groups.get(1)? as u32,
                *groups.get(2)? as u32,
            ],
            push,
            buffers,
            count: 0,
            spec,
        })
    }

    pub(crate) fn spec(&self) -> PipelineSpec {
        self.spec
    }
}

#[cfg(all(test, feature = "device-tests"))]
mod tests {
    use super::*;

    // replays the recording in REPLAY_DIR_ENV (a run under RECORD_ENV), slowest first
    #[test]
    #[ignore = "benchmark"]
    fn replay_a_recording() -> Result<()> {
        const REPLAY_DIR_ENV: &str = "VULKAN_KIT_REPLAY_DIR";
        const ROWS: usize = 40;
        let Some(dir) = std::env::var_os(REPLAY_DIR_ENV) else {
            eprintln!("skipping: {REPLAY_DIR_ENV} unset");
            return Ok(());
        };
        let device = crate::Device::new()?;
        let bench = crate::Bench::new(&device)?;
        let (mut replayed, skipped) = bench.replay_recorded(Path::new(&dir), 5, 20)?;
        for (record, why) in &skipped {
            println!("skipped {record}: {why}");
        }
        // by time in the run: a decode kernel runs every token, a prompt's once
        replayed.sort_by(|a, b| b.run_ns().total_cmp(&a.run_ns()));
        println!("{} dispatches replayed", replayed.len());
        for r in replayed.iter().take(ROWS) {
            println!("{r}");
        }
        Ok(())
    }

    fn spirv_again(source: &Path) -> Result<Vec<u8>> {
        crate::compile_for(source, &[], crate::Target::default())
    }

    // the recording in REPLAY_DIR_ENV's dispatches of CANDIDATE_NAME_ENV's pipeline, each against the shaders listed in
    // CANDIDATE_ENV (comma-separated paths, each with `?NAME=VALUE&NAME` defines where it takes them); FILL_ENV=pattern
    // fills the bindings past the snapshot limit with varying finite values in place of zeros (garbage as indices)
    #[test]
    #[ignore = "benchmark"]
    fn replay_a_candidate() -> Result<()> {
        const REPLAY_DIR_ENV: &str = "VULKAN_KIT_REPLAY_DIR";
        const CANDIDATE_NAME_ENV: &str = "VULKAN_KIT_CANDIDATE_NAME";
        const CANDIDATE_ENV: &str = "VULKAN_KIT_CANDIDATE";
        const FILL_ENV: &str = "VULKAN_KIT_FILL";
        let (Some(dir), Ok(name), Ok(sources)) = (
            std::env::var_os(REPLAY_DIR_ENV),
            std::env::var(CANDIDATE_NAME_ENV),
            std::env::var(CANDIDATE_ENV),
        ) else {
            eprintln!(
                "skipping: {REPLAY_DIR_ENV}, {CANDIDATE_NAME_ENV} and {CANDIDATE_ENV} name the run"
            );
            return Ok(());
        };
        let fill = match std::env::var(FILL_ENV).as_deref() {
            Ok("pattern") => crate::Fill::Pattern,
            _ => crate::Fill::Zero,
        };
        let mut builds = Vec::new();
        for source in sources.split(',') {
            let (path, defines) = source.split_once('?').unwrap_or((source, ""));
            let defines: Vec<(&str, &str)> = defines
                .split('&')
                .filter(|d| !d.is_empty())
                .map(|d| d.split_once('=').unwrap_or((d, "")))
                .collect();
            let spirv: &'static [u8] = crate::compile(Path::new(path), &defines)?.leak();
            builds.push((source.to_string(), spirv));
        }
        let device = crate::Device::new()?;
        let bench = crate::Bench::new(&device)?;
        let mut recorded: Vec<_> = Recorded::read_all(Path::new(&dir))?
            .into_iter()
            .filter(|r| r.name == name)
            .collect();
        recorded.sort_by_key(|r| std::cmp::Reverse(r.count));
        for r in &recorded {
            let mut candidates = builds
                .iter()
                .map(|(label, spirv)| crate::Candidate::spirv(&bench, r, label.clone(), spirv))
                .collect::<Result<Vec<_>>>()?;
            let against = bench.replay_against(r, &mut candidates, fill, 5, 20)?;
            println!("{} {:?} {}x:", r.label, r.groups, r.count);
            for row in &against {
                let saved = (against[0].ns - row.ns) * r.count.max(1) as f64 / 1e6;
                println!("  {row}; {saved:+.2} ms over the run");
            }
        }
        Ok(())
    }

    // a dispatch recorded once however often it runs, its small buffer's bytes as they stood before it, and replayed
    #[test]
    fn a_recorded_dispatch_keeps_its_buffers_and_replays() -> Result<()> {
        const GROUPS: [u32; 3] = [4, 1, 1];
        let dir = std::env::temp_dir().join(format!("vulkan-kit-record-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        record_into(dir.clone());
        let device = match crate::Device::new() {
            Ok(device) => device,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        let bench = crate::Bench::new(&device)?;
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders/tests/chain.comp");
        let spirv = crate::compile_for(&source, &[], crate::Target::default())?;
        let pipeline = bench.pipeline(spirv, 1, 8, "chain")?;
        let pattern: Vec<u8> = (0..4 * 256 * GROUPS[0] as usize)
            .map(|i| (i % 251) as u8)
            .collect();
        let dst = Arc::new(Buffer::with_bytes(&device, &pattern)?);
        let push: Vec<u8> = [64u32, u32::MAX]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        for _ in 0..2 {
            device.submit(|r| {
                pipeline.dispatch(r, &[dst.buffer], &push, GROUPS);
                r.retain(dst.clone());
                Ok(())
            })?;
        }
        device.synchronize()?;
        flush_recording();
        let recorded = Recorded::read_all(&dir)?;
        assert_eq!(recorded.len(), 1, "one dispatch, recorded once");
        assert_eq!(recorded[0].name, "chain");
        assert_eq!(recorded[0].groups, GROUPS);
        assert_eq!(recorded[0].push, push);
        assert_eq!(recorded[0].count, 2, "both dispatches counted");
        let snapshot = recorded[0].buffers[0]
            .1
            .as_deref()
            .expect("a small buffer is snapshot");
        assert_eq!(&snapshot[..pattern.len()], &pattern[..]);
        let (replayed, skipped) = bench.replay_recorded(&dir, 2, 5)?;
        assert!(skipped.is_empty(), "{skipped:?}");
        eprintln!("{}", replayed[0]);
        assert_eq!(replayed.len(), 1);
        assert!(replayed[0].ns > 0.0 && replayed[0].one_ns.is_some());
        // against itself rebuilt it matches word for word; a build that writes where it didn't differs everywhere
        let writing: &'static [u8] =
            crate::compile_for(&source, &[("ALWAYS_WRITE", "")], crate::Target::default())?.leak();
        let same: &'static [u8] = spirv_again(&source)?.leak();
        let mut candidates = [
            crate::Candidate::spirv(&bench, &recorded[0], "rebuilt", same)?,
            crate::Candidate::spirv(&bench, &recorded[0], "always writes", writing)?,
        ];
        let against =
            bench.replay_against(&recorded[0], &mut candidates, crate::Fill::Pattern, 2, 5)?;
        for row in &against {
            eprintln!("{row}");
        }
        let words = pattern.len() / 4;
        assert_eq!((against[1].words, against[1].differing), (words, 0));
        assert_eq!((against[2].words, against[2].differing), (words, words));
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
