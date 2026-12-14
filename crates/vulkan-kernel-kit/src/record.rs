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
/// A shader's source path by its SPIR-V, where known.
pub type SourceLookup = fn(&[u8]) -> Option<&'static str>;
static SOURCES: OnceLock<SourceLookup> = OnceLock::new();

// a grid axis naming specialization constant N, as `#N`
const CONSTANT_AXIS: char = '#';

// a variant's SPIR-V (the recorded one where it changes no define) and its specialization constants
fn variant_build(
    recorded: &Recorded,
    entries: &[(String, String)],
) -> Result<(&'static [u8], &'static [u32])> {
    let mut constants = recorded.spec.values();
    let mut defines = Vec::new();
    for (name, value) in entries {
        let Some(index) = name.strip_prefix(CONSTANT_AXIS) else {
            defines.push((name.as_str(), value.as_str()));
            continue;
        };
        let invalid = |what: &str| crate::Error::Invalid(format!("{name}={value}: {what}"));
        let index: usize = index
            .parse()
            .map_err(|_| invalid("not a constant's index"))?;
        let value: u32 = value.parse().map_err(|_| invalid("not a u32"))?;
        let set = constants.len();
        *constants.get_mut(index).ok_or_else(|| {
            invalid(&format!(
                "the build sets {set} constants, so those past them have unknown defaults"
            ))
        })? = value;
    }
    let spirv = if defines.is_empty() {
        recorded.spec.spirv
    } else {
        &*compile_variant(recorded, &defines)?.leak()
    };
    Ok((spirv, &*constants.leak()))
}

// the source `spirv` was built from, by the lookup set
pub(crate) fn source_of(spirv: &[u8]) -> Option<&'static Path> {
    SOURCES
        .get()
        .and_then(|lookup| lookup(spirv))
        .map(Path::new)
}

/// Where the pipelines' shaders came from, by their SPIR-V: a recorded dispatch names its source, so a variant search
/// ([`crate::compile_variant`]) compiles from it. The first lookup set stays.
pub fn set_source_lookup(lookup: SourceLookup) {
    let _ = SOURCES.set(lookup);
}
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

// a variant search's rounds (each replays every dispatch once per build), and each replay's warmup and repetitions
const SEARCH_ROUNDS: usize = 9;
// a round in which any build ran past this over its own median is dropped: the shared GPU was busy with other work
const SEARCH_OUTLIER: f64 = 1.25;
const SEARCH_WARMUP: usize = 5;
const SEARCH_REPS: usize = 20;

/// A variant that didn't compile, and why.
pub type NotBuilt = (String, String);

/// One build of a variant search: its time over the shipped build's across the run, as replayed.
pub struct Searched {
    pub name: String,
    /// Its run time over the shipped build's, rounds paired, with the 95% interval.
    pub ratio: Option<crate::Ratio>,
    /// Rounds kept of those run (the rest had a build past its median by `SEARCH_OUTLIER`).
    pub rounds: (usize, usize),
    /// Milliseconds it saves over the run, each dispatch weighted by its count.
    pub saved_ms: f64,
    pub words: usize,
    /// Words written that differ from the shipped build's, over every dispatch.
    pub differing: usize,
    pub max_rel: f64,
}

impl std::fmt::Display for Searched {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ratio = self
            .ratio
            .as_ref()
            .map_or("-".into(), crate::Ratio::percent);
        write!(
            f,
            "{:<40} {ratio:<24} {:+8.3} ms over the run ({} of {} rounds)",
            self.name, self.saved_ms, self.rounds.0, self.rounds.1
        )?;
        if self.differing > 0 {
            write!(
                f,
                "; DIFFERS: {} of {} words, largest relative {:.2e}",
                self.differing, self.words, self.max_rel
            )?;
        }
        Ok(())
    }
}

/// Every combination of `grid`'s values, `NAME=a,b;OTHER=c,d` (each its own define), as define lists.
pub fn variant_grid(grid: &str) -> Vec<Vec<(String, String)>> {
    let mut out: Vec<Vec<(String, String)>> = vec![Vec::new()];
    for axis in grid.split(';').filter(|a| !a.trim().is_empty()) {
        let (name, values) = axis.split_once('=').unwrap_or((axis, ""));
        out = out
            .into_iter()
            .flat_map(|done| {
                values.split(',').map(move |value| {
                    let mut next = done.clone();
                    next.push((name.trim().to_string(), value.trim().to_string()));
                    next
                })
            })
            .collect();
    }
    out
}

/// `recorded` (one pipeline's dispatches) replayed against each of `variants`, ranked by time saved over the run
/// (rounds paired, so drift between rounds cancels). A variant's `#N` entries set specialization constant N; one with
/// only those keeps the recorded SPIR-V, and the rest compile from its source. A variant that can't be built is
/// returned with its error.
pub fn search_variants(
    bench: &crate::Bench,
    recorded: &[Recorded],
    variants: &[Vec<(String, String)>],
    fill: crate::Fill,
) -> Result<(Vec<Searched>, Vec<NotBuilt>)> {
    let Some(first) = recorded.first() else {
        return Ok((Vec::new(), Vec::new()));
    };
    let mut builds = Vec::new();
    let mut failed = Vec::new();
    for defines in variants {
        let name = defines
            .iter()
            .map(|(n, v)| {
                if v.is_empty() {
                    n.clone()
                } else {
                    format!("{n}={v}")
                }
            })
            .collect::<Vec<_>>()
            .join(" ");
        match variant_build(first, defines) {
            Ok((spirv, constants)) => builds.push((name, spirv, constants)),
            Err(err) => failed.push((name, err.to_string())),
        }
    }
    let mut candidates = recorded
        .iter()
        .map(|r| {
            builds
                .iter()
                .map(|(name, spirv, constants)| {
                    crate::Candidate::specialized(bench, r, name.clone(), spirv, constants)
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    let mut base = vec![0f64; SEARCH_ROUNDS];
    let mut times = vec![vec![0f64; SEARCH_ROUNDS]; builds.len()];
    let mut diffs = vec![(0usize, 0usize, 0f64); builds.len()];
    // the clocks fall to idle while a replay restores and reads back its buffers: back up before each
    let telemetry = crate::Telemetry::new(bench.device());
    for round in 0..SEARCH_ROUNDS {
        for (r, candidates) in recorded.iter().zip(&mut candidates) {
            bench.warm_up(&telemetry)?;
            let count = r.count.max(1) as f64;
            let against = bench.replay_against(r, candidates, fill, SEARCH_WARMUP, SEARCH_REPS)?;
            base[round] += against[0].ns * count;
            for (i, row) in against[1..].iter().enumerate() {
                times[i][round] += row.ns * count;
                if round == 0 {
                    diffs[i].0 += row.words;
                    diffs[i].1 += row.differing;
                    diffs[i].2 = diffs[i].2.max(row.max_rel);
                }
            }
        }
    }
    let median = |v: &[f64]| {
        let mut v = v.to_vec();
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let calm = |v: &[f64], round: usize| v[round] <= SEARCH_OUTLIER * median(v);
    let kept: Vec<usize> = (0..SEARCH_ROUNDS)
        .filter(|&round| calm(&base, round) && times.iter().all(|t| calm(t, round)))
        .collect();
    let pick = |v: &[f64]| kept.iter().map(|&round| v[round]).collect::<Vec<_>>();
    let base = pick(&base);
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let mut out: Vec<Searched> = builds
        .iter()
        .zip(times.iter().zip(&diffs))
        .map(
            |((name, ..), (time, &(words, differing, max_rel)))| Searched {
                name: name.clone(),
                ratio: crate::paired_ratio(&pick(time), &base),
                rounds: (kept.len(), SEARCH_ROUNDS),
                saved_ms: (mean(&base) - mean(&pick(time))) / 1e6,
                words,
                differing,
                max_rel,
            },
        )
        .collect();
    out.sort_by(|a, b| b.saved_ms.total_cmp(&a.saved_ms));
    Ok((out, failed))
}

static NEXT_VARIANT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `recorded`'s shader compiled again from its source with `defines` changed: a `#define` the source sets is rewritten
/// in place, one it doesn't is passed to the compiler; built for the Vulkan version its SPIR-V was.
pub fn compile_variant(recorded: &Recorded, defines: &[(&str, &str)]) -> Result<Vec<u8>> {
    let source = recorded.source.as_deref().ok_or_else(|| {
        crate::Error::Invalid(format!("{} was recorded without its source", recorded.name))
    })?;
    let text = std::fs::read_to_string(source)
        .map_err(|err| crate::Error::Invalid(format!("{}: {err}", source.display())))?;
    let (text, passed) = with_defines(&text, defines);
    let target = recorded.spec.target();
    let ext = source
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("comp");
    let file = std::env::temp_dir().join(format!(
        "vulkan-kit-variant-{}-{}.{ext}",
        std::process::id(),
        NEXT_VARIANT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    std::fs::write(&file, text)
        .map_err(|err| crate::Error::Invalid(format!("{}: {err}", file.display())))?;
    let spirv = crate::bench::compile_with(&file, source.parent(), &passed, target);
    let _ = std::fs::remove_file(&file);
    spirv
}

// `text` with each define the source sets rewritten, and the defines it doesn't set
fn with_defines<'a>(
    text: &str,
    defines: &[(&'a str, &'a str)],
) -> (String, Vec<(&'a str, &'a str)>) {
    let mut passed = Vec::new();
    let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
    for &(name, value) in defines {
        let sets = |line: &str| {
            let mut words = line.split_whitespace();
            words.next() == Some("#define") && words.next() == Some(name)
        };
        match lines.iter_mut().find(|l| sets(l)) {
            Some(line) => *line = format!("#define {name} {value}"),
            None => passed.push((name, value)),
        }
    }
    let mut out = lines.join("\n");
    out.push('\n');
    (out, passed)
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
    if let Some(source) = source_of(spec.spirv) {
        let _ = writeln!(meta, "source {}", source.display());
    }
    std::fs::write(dir.join(META_FILE), meta)
}

// the most of a pipeline's benched shapes an uncovered row lists
const BENCHED_LISTED: usize = 4;

/// A shape a model's recorded run dispatched that no recorded bench run did ([`uncovered_shapes`]).
pub struct Uncovered {
    pub name: String,
    /// Its profile label, or its grid where it has none (as the profile keys it).
    pub shape: String,
    /// Its dispatches in the model's run.
    pub dispatches: u64,
    /// The shapes the benches ran this pipeline at (none: the pipeline was never benched).
    pub benched: Vec<String>,
    /// The model's records of it.
    pub records: Vec<PathBuf>,
    /// Its records' replayed GPU ms times their dispatches, once [`rank_by_time`] has set it.
    pub gpu_ms: Option<f64>,
    /// A replay of it bound host memory, so its time isn't the model's.
    pub host: bool,
}

impl std::fmt::Display for Uncovered {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(ms) = self.gpu_ms {
            write!(f, "{ms:>9.3} ms{} ", if self.host { " (host)" } else { "" })?;
        }
        write!(
            f,
            "{:<40} {:<44} {:>8} dispatches; ",
            self.name, self.shape, self.dispatches
        )?;
        if self.benched.is_empty() {
            return write!(f, "pipeline never benched");
        }
        let listed: Vec<&str> = self
            .benched
            .iter()
            .take(BENCHED_LISTED)
            .map(String::as_str)
            .collect();
        let more = self.benched.len().saturating_sub(BENCHED_LISTED);
        write!(f, "benched at {}", listed.join(" | "))?;
        if more > 0 {
            write!(f, " (+{more} more)")?;
        }
        Ok(())
    }
}

// each record's (pipeline, shape) under `root` with its dispatches, from the metadata alone (a bench run's records
// may lack their snapshots, written only once a batch finishes)
type Shapes = std::collections::HashMap<(String, String), (u64, Vec<PathBuf>)>;

fn recorded_shapes(root: &Path) -> Result<Shapes> {
    let counts: std::collections::HashMap<String, u64> =
        std::fs::read_to_string(root.join(COUNTS_FILE))
            .unwrap_or_default()
            .lines()
            .filter_map(|l| {
                let (record, count) = l.split_once(' ')?;
                Some((record.to_string(), count.parse().ok()?))
            })
            .collect();
    let mut shapes = std::collections::HashMap::new();
    for entry in std::fs::read_dir(root)
        .map_err(|err| crate::Error::Invalid(format!("{}: {err}", root.display())))?
    {
        let Ok(entry) = entry else { continue };
        let Ok(meta) = std::fs::read_to_string(entry.path().join(META_FILE)) else {
            continue;
        };
        let field = |key: &str| {
            meta.lines()
                .find_map(|l| l.strip_prefix(key).and_then(|rest| rest.strip_prefix(' ')))
                .unwrap_or("")
                .to_string()
        };
        let label = field("label");
        let shape = if label.is_empty() {
            format!("groups {}", field("groups"))
        } else {
            label
        };
        let record = entry.file_name().to_string_lossy().into_owned();
        let (dispatches, records): &mut (u64, Vec<PathBuf>) =
            shapes.entry((field("name"), shape)).or_default();
        *dispatches += counts.get(&record).copied().unwrap_or(0);
        records.push(entry.path());
    }
    Ok(shapes)
}

/// The shapes recorded under `model` (a model's run under [`RECORD_ENV`]) that none of `benches` (bench runs recorded
/// the same way) dispatched, matched by pipeline and profile label (its grid where it has none), most dispatches
/// first: where a bench measures other shapes than the model runs.
pub fn uncovered_shapes(model: &Path, benches: &[PathBuf]) -> Result<Vec<Uncovered>> {
    let mut benched: std::collections::HashMap<String, Vec<String>> =
        std::collections::HashMap::new();
    for bench in benches {
        for (name, shape) in recorded_shapes(bench)?.into_keys() {
            benched.entry(name).or_default().push(shape);
        }
    }
    for shapes in benched.values_mut() {
        shapes.sort();
        shapes.dedup();
    }
    let mut uncovered: Vec<Uncovered> = recorded_shapes(model)?
        .into_iter()
        .filter(|((name, shape), _)| !benched.get(name).is_some_and(|b| b.contains(shape)))
        .map(|((name, shape), (dispatches, records))| Uncovered {
            benched: benched.get(&name).cloned().unwrap_or_default(),
            name,
            shape,
            dispatches,
            records,
            gpu_ms: None,
            host: false,
        })
        .collect();
    uncovered.sort_by(|a, b| {
        b.dispatches
            .cmp(&a.dispatches)
            .then_with(|| (&a.name, &a.shape).cmp(&(&b.name, &b.shape)))
    });
    Ok(uncovered)
}

/// Each of `uncovered`'s GPU ms over the run from `replayed` (the model's recording through
/// [`crate::Bench::replay_recorded`]), ranked by it: a shape dispatched often can cost less than one dispatched seldom.
/// A shape none of whose records replayed goes last.
pub fn rank_by_time(uncovered: &mut [Uncovered], replayed: &[crate::Replayed]) {
    for row in uncovered.iter_mut() {
        let replays: Vec<&crate::Replayed> = replayed
            .iter()
            .filter(|r| row.records.contains(&r.recorded.dir))
            .collect();
        row.gpu_ms =
            (!replays.is_empty()).then(|| replays.iter().map(|r| r.run_ns()).sum::<f64>() / 1e6);
        row.host = replays.iter().any(|r| r.host);
    }
    uncovered.sort_by(|a, b| {
        b.gpu_ms
            .unwrap_or(-1.0)
            .total_cmp(&a.gpu_ms.unwrap_or(-1.0))
    });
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
    /// The shader source its pipeline was built from, where the run named one.
    pub source: Option<PathBuf>,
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
            source: Some(field("source"))
                .filter(|s| !s.is_empty())
                .map(PathBuf::from),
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

    // replays the recording in REPLAY_DIR_ENV (a run under RECORD_ENV), slowest first; with CHECK_FILL_ENV set, each
    // also filled nonzero, listing those whose time follows their data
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
        const CHECK_FILL_ENV: &str = "VULKAN_KIT_CHECK_FILL";
        let (mut replayed, skipped) = if std::env::var_os(CHECK_FILL_ENV).is_some() {
            bench.replay_recorded_checking_fill(Path::new(&dir), 5, 20)?
        } else {
            bench.replay_recorded(Path::new(&dir), 5, 20)?
        };
        for (record, why) in &skipped {
            println!("skipped {record}: {why}");
        }
        // by time in the run: a decode kernel runs every token, a prompt's once
        replayed.sort_by(|a, b| b.run_ns().total_cmp(&a.run_ns()));
        println!("{} dispatches replayed", replayed.len());
        for r in replayed.iter().take(ROWS) {
            println!("{r}");
        }
        let sensitive: Vec<&crate::Replayed> = replayed
            .iter()
            .filter(|r| r.fill_sensitive().is_some())
            .collect();
        if replayed.iter().any(|r| r.nonzero.is_some()) {
            let checked = replayed.iter().filter(|r| r.nonzero.is_some()).count();
            println!(
                "{} of {checked} dispatches with large bindings have a time that follows their data:",
                sensitive.len()
            );
            for r in sensitive {
                println!("{r}");
            }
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

    // the recording in REPLAY_DIR_ENV's dispatches of CANDIDATE_NAME_ENV's pipeline against every combination of
    // VARIANTS_ENV's defines (`NAME=a,b;OTHER=c,d`), each compiled from the source the run built it from
    #[test]
    #[ignore = "benchmark"]
    fn search_a_recordings_variants() -> Result<()> {
        const REPLAY_DIR_ENV: &str = "VULKAN_KIT_REPLAY_DIR";
        const CANDIDATE_NAME_ENV: &str = "VULKAN_KIT_CANDIDATE_NAME";
        const VARIANTS_ENV: &str = "VULKAN_KIT_VARIANTS";
        const FILL_ENV: &str = "VULKAN_KIT_FILL";
        let (Some(dir), Ok(name), Ok(grid)) = (
            std::env::var_os(REPLAY_DIR_ENV),
            std::env::var(CANDIDATE_NAME_ENV),
            std::env::var(VARIANTS_ENV),
        ) else {
            eprintln!(
                "skipping: {REPLAY_DIR_ENV}, {CANDIDATE_NAME_ENV} and {VARIANTS_ENV} name the run"
            );
            return Ok(());
        };
        let fill = match std::env::var(FILL_ENV).as_deref() {
            Ok("pattern") => crate::Fill::Pattern,
            _ => crate::Fill::Zero,
        };
        let device = crate::Device::new()?;
        let bench = crate::Bench::new(&device)?;
        let recorded: Vec<_> = Recorded::read_all(Path::new(&dir))?
            .into_iter()
            .filter(|r| r.name == name)
            .collect();
        let shapes: u64 = recorded.iter().map(|r| r.count).sum();
        println!(
            "{name}: {} recorded shapes, {shapes} dispatches, from {:?}",
            recorded.len(),
            recorded.first().and_then(|r| r.source.as_deref())
        );
        let (searched, failed) = search_variants(&bench, &recorded, &variant_grid(&grid), fill)?;
        for row in &searched {
            println!("  {row}");
        }
        for (variant, err) in &failed {
            println!("  {variant}: not built: {err}");
        }
        Ok(())
    }

    const CHAIN_SOURCE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/tests/chain.comp");

    // a recorded dispatch's variants compile from the source it names: a define the source sets rewritten, one it
    // doesn't passed on (here one that writes, so its output differs), and one that doesn't compile reported; a
    // constant axis set on the recorded SPIR-V
    #[test]
    fn a_variant_search_builds_from_the_recorded_source() -> Result<()> {
        const GROUPS: [u32; 3] = [4, 1, 1];
        let dir = std::env::temp_dir().join(format!("vulkan-kit-search-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        record_into(dir.clone());
        set_source_lookup(|_| Some(CHAIN_SOURCE));
        let device = match crate::Device::new() {
            Ok(device) => device,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        let bench = crate::Bench::new(&device)?;
        let spirv = crate::compile_for(Path::new(CHAIN_SOURCE), &[], crate::Target::default())?;
        let pipeline = bench.specialized_pipeline(spirv, 1, 8, "chain", None, &[1])?;
        let dst = Arc::new(Buffer::with_bytes(
            &device,
            &vec![0u8; 4 * 256 * GROUPS[0] as usize],
        )?);
        let push: Vec<u8> = [64u32, u32::MAX]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        device.submit(|r| {
            pipeline.dispatch(r, &[dst.buffer], &push, GROUPS);
            r.retain(dst.clone());
            Ok(())
        })?;
        device.synchronize()?;
        flush_recording();
        let recorded = Recorded::read_all(&dir)?;
        assert_eq!(recorded[0].source.as_deref(), Some(Path::new(CHAIN_SOURCE)));
        let mut variants = variant_grid("STEP=0.999,0.5");
        variants.push(vec![("ALWAYS_WRITE".into(), String::new())]);
        variants.push(vec![("STEP".into(), "not_a_number".into())]);
        // a constant set on the recorded SPIR-V; one past those the build sets can't be
        variants.push(vec![("#0".into(), "4".into())]);
        variants.push(vec![("#1".into(), "2".into())]);
        let (searched, failed) = search_variants(&bench, &recorded, &variants, crate::Fill::Zero)?;
        for row in &searched {
            eprintln!("{row}");
        }
        let differing = |name: &str| {
            searched
                .iter()
                .find(|s| s.name == name)
                .map(|s| s.differing)
        };
        assert_eq!(differing("STEP=0.999"), Some(0));
        assert_eq!(differing("STEP=0.5"), Some(0), "writes nothing either way");
        assert!(differing("ALWAYS_WRITE").is_some_and(|d| d > 0));
        assert!(searched.iter().all(|s| s.ratio.is_some()));
        assert_eq!(
            differing("#0=4"),
            Some(0),
            "a longer chain still writes nothing"
        );
        let failed: Vec<&str> = failed.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(failed, ["STEP=not_a_number", "#1=2"]);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    // lists the shapes the recording in REPLAY_DIR_ENV (a model's run) dispatched that none of BENCH_DIRS_ENV's
    // recordings (bench runs under RECORD_ENV, colon-separated) did
    #[test]
    #[ignore = "benchmark"]
    fn report_shapes_no_bench_covers() -> Result<()> {
        const REPLAY_DIR_ENV: &str = "VULKAN_KIT_REPLAY_DIR";
        const BENCH_DIRS_ENV: &str = "VULKAN_KIT_BENCH_DIRS";
        let (Some(model), Some(benches)) = (
            std::env::var_os(REPLAY_DIR_ENV),
            std::env::var_os(BENCH_DIRS_ENV),
        ) else {
            eprintln!("skipping: {REPLAY_DIR_ENV} or {BENCH_DIRS_ENV} unset");
            return Ok(());
        };
        let benches: Vec<PathBuf> = std::env::split_paths(&benches).collect();
        let mut uncovered = uncovered_shapes(Path::new(&model), &benches)?;
        let total: u64 = uncovered.iter().map(|u| u.dispatches).sum();
        let device = crate::Device::new()?;
        let bench = crate::Bench::new(&device)?;
        let (replayed, skipped) = bench.replay_recorded(Path::new(&model), 5, 20)?;
        rank_by_time(&mut uncovered, &replayed);
        let run_ms = replayed.iter().map(|r| r.run_ns()).sum::<f64>() / 1e6;
        let uncovered_ms: f64 = uncovered.iter().filter_map(|u| u.gpu_ms).sum();
        println!(
            "{} shapes no bench covers, {total} dispatches, {uncovered_ms:.1} of the run's {run_ms:.1} replayed GPU ms \
             ({:.0}%; {} records not replayed):",
            uncovered.len(),
            100.0 * uncovered_ms / run_ms,
            skipped.len()
        );
        for row in &uncovered {
            println!("{row}");
        }
        Ok(())
    }

    // a shape is covered by pipeline and label (grid where unlabelled), counts summed over its records
    #[test]
    fn uncovered_shapes_match_pipeline_and_label() -> Result<()> {
        let root = std::env::temp_dir().join(format!("kit-uncovered-{}", std::process::id()));
        let write = |run: &str, record: &str, name: &str, label: &str, groups: &str| {
            let dir = root.join(run).join(record);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(
                dir.join(META_FILE),
                format!("name {name}\nlabel {label}\ngroups {groups}\n"),
            )
            .unwrap();
        };
        write("model", "0000", "matvec", "rows=8 cols=64", "8,1,1");
        write("model", "0001", "matvec", "rows=8 cols=64", "8,1,1");
        write("model", "0002", "matvec", "rows=16 cols=64", "16,1,1");
        write("model", "0003", "copy", "", "4,1,1");
        write("model", "0004", "norm", "", "2,1,1");
        std::fs::write(
            root.join("model").join(COUNTS_FILE),
            "0000 3\n0001 2\n0002 7\n0003 1\n0004 9\n",
        )
        .unwrap();
        write("bench", "0000", "matvec", "rows=8 cols=64", "8,1,1");
        write("bench", "0001", "matvec", "rows=32 cols=64", "32,1,1");
        write("bench", "0002", "norm", "", "2,1,1");
        let uncovered = uncovered_shapes(&root.join("model"), &[root.join("bench")])?;
        let rows: Vec<(&str, &str, u64, usize)> = uncovered
            .iter()
            .map(|u| {
                (
                    u.name.as_str(),
                    u.shape.as_str(),
                    u.dispatches,
                    u.benched.len(),
                )
            })
            .collect();
        assert_eq!(
            rows,
            [
                ("matvec", "rows=16 cols=64", 7, 2),
                ("copy", "groups 4,1,1", 1, 0)
            ]
        );
        assert!(uncovered[1].to_string().ends_with("pipeline never benched"));
        assert_eq!(uncovered[0].records, [root.join("model").join("0002")]);
        std::fs::remove_dir_all(&root).ok();
        Ok(())
    }

    #[test]
    fn a_variant_grid_takes_every_combination() {
        let grid = variant_grid("A=1,2;B=x,y,z");
        assert_eq!(grid.len(), 6);
        assert_eq!(
            grid[0],
            [("A".into(), "1".into()), ("B".into(), "x".into())]
        );
        assert_eq!(
            grid[5],
            [("A".into(), "2".into()), ("B".into(), "z".into())]
        );
        let (text, passed) = with_defines(
            "#version 450\n#define A 4\nvoid main() {}\n",
            &[("A", "8"), ("C", "1")],
        );
        assert!(text.contains("#define A 8\n") && !text.contains("#define A 4"));
        assert_eq!(passed, [("C", "1")]);
    }

    // a replay checking its fill flags a kernel whose time follows the contents of a binding too large to snapshot, and
    // leaves one whose time doesn't
    #[test]
    fn a_replay_flags_a_kernel_whose_time_follows_its_data() -> Result<()> {
        const GROUPS: [u32; 3] = [2048, 1, 1];
        let dir = std::env::temp_dir().join(format!("vulkan-kit-fill-{}", std::process::id()));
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
        let words = 256 * GROUPS[0] as usize;
        assert!(
            4 * words as u64 > SNAPSHOT_MAX_BYTES,
            "the input replays filled, not snapshot"
        );
        let shaders = Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders/tests");
        let data_loop = crate::compile_for(
            &shaders.join("data_loop.comp"),
            &[],
            crate::Target::default(),
        )?;
        let data_loop = bench.pipeline(data_loop, 2, 4, "data_loop")?;
        let chain = crate::compile_for(&shaders.join("chain.comp"), &[], crate::Target::default())?;
        let chain = bench.specialized_pipeline(chain, 1, 8, "chain", None, &[1])?;
        let src = Arc::new(Buffer::new(&device, 4 * words)?);
        let dst = Arc::new(Buffer::new(&device, 4 * words)?);
        let never = u32::MAX.to_le_bytes();
        let chain_push: Vec<u8> = [64u32, u32::MAX]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        device.submit(|r| {
            r.fill(src.buffer, 4 * words as u64, 0);
            data_loop.dispatch(r, &[src.buffer, dst.buffer], &never, GROUPS);
            chain.dispatch(r, &[src.buffer], &chain_push, GROUPS);
            r.retain(src.clone());
            r.retain(dst.clone());
            Ok(())
        })?;
        device.synchronize()?;
        flush_recording();
        let (replayed, skipped) = bench.replay_recorded_checking_fill(&dir, 2, 10)?;
        assert!(skipped.is_empty(), "{skipped:?}");
        for r in &replayed {
            eprintln!("{r} (nonzero {:?})", r.nonzero);
        }
        let by_name = |name: &str| {
            replayed
                .iter()
                .find(|r| r.recorded.name == name)
                .expect(name)
        };
        assert!(
            by_name("data_loop")
                .fill_sensitive()
                .is_some_and(|ratio| ratio > 2.0)
        );
        assert_eq!(by_name("chain").fill_sensitive(), None);
        let _ = std::fs::remove_dir_all(&dir);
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
