use std::any::Any;
use std::collections::VecDeque;
use std::sync::Arc;

use ash::vk;

use crate::Result;

/// Dispatches one command buffer takes before it is submitted (without waiting) and a new one opens, so the GPU starts
/// on a long run of work while the CPU still records the rest.
pub const DISPATCHES_PER_SUBMIT: usize = 64;
/// Dispatches a batch submits after while the GPU has nothing else to run, so it starts soon after a synchronize.
pub(crate) const DISPATCHES_WHEN_IDLE: usize = 8;
/// Dispatches between a batch's checks whether the GPU went idle: each asks the driver for a fence's status.
pub(crate) const IDLE_CHECK_STRIDE: usize = 4;
/// The multiply-adds a batch submits after, well inside the driver's job timeout (~2 s on amdgpu) at the slowest
/// kernels' rate.
pub const WORK_PER_SUBMIT: u64 = 4_000_000_000;
/// The buffer bytes allocated since the last submit that submit the batch recording: a batch keeps its temporaries
/// alive until it finishes, so with [`DISCRETE_MAX_IN_FLIGHT`] in flight this bounds a forward's live temporaries
/// (on an iGPU, host RAM: Parakeet's subsampling over 10 minutes had held 4 GB, many small kernels a batch).
pub(crate) const BYTES_PER_SUBMIT: u64 = 256 << 20;
/// Submitted batches a stream lets run unfinished before a submit waits for the oldest: the CPU records a whole forward
/// ahead of the GPU otherwise, and the temporaries its batches hold (a long prompt's, many GB) would fill device memory,
/// or an iGPU's host RAM.
pub(crate) const DISCRETE_MAX_IN_FLIGHT: usize = 3;
/// The buffer bytes the batches in flight may have allocated before a submit waits for the oldest (one batch may
/// pass it): a long speech request's batches each allocate a whole BYTES_PER_SUBMIT, two in flight rather than three;
/// at half this, Qwen3.8-27B's batches waited too (prefill 342 tok/s, was ~500).
pub(crate) const MAX_IN_FLIGHT_BYTES: u64 = 512 << 20;

/// The buffers dispatches read and wrote since the last barrier: a dispatch takes one first only to read or write what
/// they wrote, or to write what they read, so independent dispatches run side by side.
#[derive(Default)]
pub(crate) struct Hazards {
    read: Vec<vk::Buffer>,
    written: Vec<vk::Buffer>,
    // a `dispatch_beside_next`'s accesses, left out of the next dispatch's check
    beside: Vec<(vk::Buffer, bool)>,
}

impl Hazards {
    /// Whether a dispatch binding `buffers` (bit b of `writes`: binding b is written) must wait for the ones before.
    pub(crate) fn conflicts(&self, buffers: &[vk::Buffer], writes: u64) -> bool {
        buffers.iter().enumerate().any(|(b, buffer)| {
            self.written.contains(buffer) || (writes >> b & 1 == 1 && self.read.contains(buffer))
        })
    }

    /// Adds a dispatch's accesses; `beside` holds them out of the next dispatch's check.
    pub(crate) fn note(&mut self, buffers: &[vk::Buffer], writes: u64, beside: bool) {
        let accesses = buffers
            .iter()
            .enumerate()
            .map(|(b, &buffer)| (buffer, writes >> b & 1 == 1));
        let held = std::mem::take(&mut self.beside);
        if beside {
            self.beside = accesses.collect();
            self.add(held);
        } else {
            self.add(held.into_iter().chain(accesses));
        }
    }

    fn add(&mut self, accesses: impl IntoIterator<Item = (vk::Buffer, bool)>) {
        for (buffer, write) in accesses {
            let list = if write {
                &mut self.written
            } else {
                &mut self.read
            };
            if !list.contains(&buffer) {
                list.push(buffer);
            }
        }
    }

    /// After a barrier: everything before is ordered.
    pub(crate) fn clear(&mut self) {
        self.read.clear();
        self.written.clear();
        self.beside.clear();
    }
}

/// A barrier's scope on one side, its stages and accesses. Work owes the next command its barrier rather than ending on
/// one: NVIDIA's driver (615.71) stalls matrix-core kernels ~1 s some seconds into work whose submits end on barriers.
#[derive(Clone, Copy)]
pub(crate) struct Owed {
    pub(crate) stages: vk::PipelineStageFlags,
    pub(crate) access: vk::AccessFlags,
}

impl Owed {
    /// A dispatch's reads and writes.
    pub(crate) const COMPUTE: Self = Self {
        stages: vk::PipelineStageFlags::COMPUTE_SHADER,
        access: vk::AccessFlags::from_raw(
            vk::AccessFlags::SHADER_READ.as_raw() | vk::AccessFlags::SHADER_WRITE.as_raw(),
        ),
    };
    /// A transfer queue's copies, fills and writes.
    pub(crate) const TRANSFER: Self = Self {
        stages: vk::PipelineStageFlags::TRANSFER,
        access: vk::AccessFlags::from_raw(
            vk::AccessFlags::TRANSFER_READ.as_raw() | vk::AccessFlags::TRANSFER_WRITE.as_raw(),
        ),
    };
    /// Compute and transfer work alike, every access.
    pub(crate) const ALL: Self = Self {
        stages: vk::PipelineStageFlags::from_raw(
            vk::PipelineStageFlags::COMPUTE_SHADER.as_raw()
                | vk::PipelineStageFlags::TRANSFER.as_raw(),
        ),
        access: vk::AccessFlags::from_raw(
            vk::AccessFlags::SHADER_READ.as_raw()
                | vk::AccessFlags::SHADER_WRITE.as_raw()
                | vk::AccessFlags::TRANSFER_READ.as_raw()
                | vk::AccessFlags::TRANSFER_WRITE.as_raw(),
        ),
    };
}

/// A resource a recorded command uses, kept alive until the command finishes.
pub type Retained = Arc<dyn Any + Send + Sync>;

/// Command buffers in order on one queue: the one recording, those submitted and not known finished, and spare ones. A
/// submitted buffer keeps every resource its commands use alive until its fence signals. Batches are numbered from 1;
/// the stream's timeline semaphore takes each one's number as it finishes, so another stream's batch can wait on it.
pub(crate) struct Stream {
    pool: vk::CommandPool,
    queue: vk::Queue,
    pub(crate) timeline: vk::Semaphore,
    // the number of the last batch submitted
    pub(crate) submitted: u64,
    pub(crate) profile: Option<Box<Profile>>,
    // the most submitted batches left unfinished, if bounded
    pub(crate) max_in_flight: Option<usize>,
    open: Option<Batch>,
    // the barrier the last submitted batch owed, recorded at the start of the next
    owed: Option<Owed>,
    // what the last submitted batch's dispatches touched since its last barrier
    hazards: Hazards,
    in_flight: VecDeque<Batch>,
    spare: Vec<(vk::CommandBuffer, vk::Fence)>,
    // fences for replays' submits, one each, as replays of one capture may be in flight together
    replay_fences: Vec<vk::Fence>,
    // batches recorded under a capture: ended, never submitted, kept for replays
    pub(crate) captured: Option<Vec<Batch>>,
}

pub(crate) struct Batch {
    pub(crate) buffer: vk::CommandBuffer,
    pub(crate) fence: vk::Fence,
    pub(crate) serial: u64,
    // other streams' batches it waits for, by stream: their numbers, unfinished when its commands were recorded
    pub(crate) waits: Vec<(usize, u64)>,
    pub(crate) dispatches: usize,
    // the multiply-adds its heavy dispatches declared
    pub(crate) work: u64,
    pub(crate) retained: Vec<Retained>,
    // the dispatches that wrote timestamps 1.. of the profiler's pool, while profiling
    pub(crate) profiled: Vec<Profiled>,
    pub(crate) queries: Option<vk::QueryPool>,
    // the buffer bytes allocated while it recorded, which its retained temporaries hold until it finishes
    pub(crate) bytes: u64,
    pub(crate) owed: Option<Owed>,
    pub(crate) hazards: Hazards,
    // a replay's submit: its command buffers belong to the capture, which `retained` holds; only the fence is reset
    pub(crate) replay: bool,
    // while profiling, a replay's captured batches' query pools (the capture's) and the dispatches each timed
    pub(crate) replayed: Vec<(vk::QueryPool, Vec<Profiled>)>,
    // the dispatch count at which the batch next asks whether the GPU is idle
    pub(crate) idle_check_at: usize,
}

/// Set to profile the GPU time of each kernel, printed every `PROFILE_PRINT_SECS`.
pub const PROFILE_ENV: &str = "VULKAN_KIT_PROFILE";
// PROFILE_ENV's value for timing batches alone (a start and an end timestamp each), which barely perturbs the GPU
const PROFILE_BATCHES: &str = "batches";

/// Whether the profile times whole batches only, not each dispatch.
pub(crate) fn profile_batches_only() -> bool {
    static ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONLY.get_or_init(|| std::env::var_os(PROFILE_ENV).is_some_and(|v| v == PROFILE_BATCHES))
}
/// Set to label every dispatch with its kernel's name (VK_EXT_debug_utils), for an external GPU profiler's ranges.
pub const LABELS_ENV: &str = "VULKAN_KIT_LABELS";
// timestamps one batch's query pool holds: its opening one and a dispatch's each
pub(crate) const PROFILE_QUERIES: u32 = 8192;
const PROFILE_PRINT_SECS: u64 = 5;
// upper bounds (us) of the GPU idle gaps' buckets between batches: starved mid-step, then the host's turns between steps
const IDLE_BUCKETS_US: [f64; 3] = [10.0, 100.0, 1000.0];

/// A profiled dispatch: its kernel, and the shape and multiply-adds its op declared, if it did.
#[derive(Clone)]
pub(crate) struct Profiled {
    pub(crate) kernel: &'static str,
    pub(crate) shape: Option<(String, u64)>,
    // whether it waited on a barrier: a step of the stream's dependency chain
    pub(crate) waited: bool,
    // host ns since the recording thread's previous profiled dispatch: what it did to get to this one
    pub(crate) host: f64,
}

// bytes the host read back from the device and wrote to it, a count and the largest each, for the profile's report:
// a step's readback of a whole tensor shows here where the GPU timings cannot
struct TransferCount {
    bytes: std::sync::atomic::AtomicU64,
    count: std::sync::atomic::AtomicU64,
    largest: std::sync::atomic::AtomicU64,
}

impl TransferCount {
    const fn new() -> Self {
        Self {
            bytes: std::sync::atomic::AtomicU64::new(0),
            count: std::sync::atomic::AtomicU64::new(0),
            largest: std::sync::atomic::AtomicU64::new(0),
        }
    }

    fn note(&self, bytes: usize) {
        use std::sync::atomic::Ordering::Relaxed;
        if !profile_on() {
            return;
        }
        self.bytes.fetch_add(bytes as u64, Relaxed);
        self.count.fetch_add(1, Relaxed);
        self.largest.fetch_max(bytes as u64, Relaxed);
    }

    // bytes, count and largest since the last take
    fn take_counts(&self) -> (u64, u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        (
            self.bytes.swap(0, Relaxed),
            self.count.swap(0, Relaxed),
            self.largest.swap(0, Relaxed),
        )
    }

    // "N MB in K (largest L MB)", the window's, reset
    fn take(&self) -> String {
        let (bytes, count, largest) = self.take_counts();
        let mb = |b: u64| b as f64 / 1e6;
        format!(
            "{:.1} MB in {count} (largest {:.2} MB)",
            mb(bytes),
            mb(largest)
        )
    }
}

static READ_BACK: TransferCount = TransferCount::new();
static UPLOADED: TransferCount = TransferCount::new();

fn profile_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os(PROFILE_ENV).is_some())
}

/// Bytes, count and largest the host read back and uploaded since the profile last reported them, reset.
#[cfg(all(test, feature = "device-tests"))]
pub(crate) fn take_transfers() -> [(u64, u64, u64); 2] {
    [READ_BACK.take_counts(), UPLOADED.take_counts()]
}

/// Counts bytes the host read from device-visible memory, while profiling.
pub(crate) fn note_read(bytes: usize) {
    READ_BACK.note(bytes);
}

/// Counts bytes the host wrote to device-visible memory (in place, or inline in a command buffer), while profiling.
pub(crate) fn note_upload(bytes: usize) {
    UPLOADED.note(bytes);
}

// host ns spent blocked on the GPU (fence and semaphore waits) since the last profile print
static BLOCKED_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Runs `wait`, a blocking wait on the GPU, counting its time toward the profile's.
pub(crate) fn blocked<T>(wait: impl FnOnce() -> T) -> T {
    let start = std::time::Instant::now();
    let out = wait();
    BLOCKED_NS.fetch_add(
        start.elapsed().as_nanos() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    out
}

/// The host work a profile splits recording into, each summed while profiling.
#[derive(Clone, Copy)]
pub(crate) enum HostPhase {
    Alloc,
    Open,
    Hazards,
    Prepare,
    Commands,
    Bind,
    Descriptors,
    Constants,
    Dispatch,
    Retain,
    Close,
    Submit,
    Free,
}

const HOST_PHASE_NAMES: [&str; 13] = [
    "alloc",
    "open",
    "hazards",
    "prepare",
    "commands",
    "bind",
    "descriptors",
    "constants",
    "dispatch",
    "retain",
    "close",
    "submit",
    "free",
];
static HOST_PHASE_NS: [std::sync::atomic::AtomicU64; 13] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 13];

/// Set to time the host's recording by phase (alone: the GPU profile's query pools would weigh on what it times),
/// printed as microseconds a dispatch every `PROFILE_PRINT_SECS`.
pub const HOST_PHASES_ENV: &str = "VULKAN_KIT_HOST_PHASES";
static HOST_PHASE_DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HOST_PHASE_SINCE: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);

fn host_phases_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os(HOST_PHASES_ENV).is_some())
}

/// Counts a recorded dispatch toward the phases' average, printing them every `PROFILE_PRINT_SECS`.
pub(crate) fn count_phase_dispatch() {
    if !host_phases_on() {
        return;
    }
    let dispatches = HOST_PHASE_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    let mut since = HOST_PHASE_SINCE.lock().expect("host phase clock poisoned");
    let start = *since.get_or_insert_with(std::time::Instant::now);
    if start.elapsed().as_secs() < PROFILE_PRINT_SECS {
        return;
    }
    *since = Some(std::time::Instant::now());
    HOST_PHASE_DISPATCHES.store(0, std::sync::atomic::Ordering::Relaxed);
    let phases: Vec<String> = HOST_PHASE_NAMES
        .iter()
        .zip(&HOST_PHASE_NS)
        .map(|(name, ns)| {
            let ns = ns.swap(0, std::sync::atomic::Ordering::Relaxed) as f64;
            format!("{name} {:.2}", ns / 1e3 / dispatches as f64)
        })
        .collect();
    eprintln!(
        "vulkan host us a dispatch over {dispatches} dispatches: {}",
        phases.join(", ")
    );
}

/// Adds the time until it drops to `phase`'s, while profiling.
pub(crate) struct PhaseTimer(Option<(HostPhase, std::time::Instant)>);

pub(crate) fn time(phase: HostPhase) -> PhaseTimer {
    PhaseTimer(host_phases_on().then(|| (phase, std::time::Instant::now())))
}

impl Drop for PhaseTimer {
    fn drop(&mut self) {
        if let Some((phase, start)) = self.0 {
            HOST_PHASE_NS[phase as usize].fetch_add(
                start.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
    }
}

// a kernel and shape's dispatches, GPU ns, multiply-adds, dispatches after a barrier and host ns leading to them
type KernelStats = (u64, f64, u64, u64, f64);

/// Each kernel and shape's dispatch count, GPU time and multiply-adds since the last print.
#[derive(Default)]
pub(crate) struct Profile {
    kernels: std::collections::HashMap<(&'static str, String), KernelStats>,
    since: Option<std::time::Instant>,
    pub(crate) ns_per_tick: f64,
    // whether a batch's query pool resets from the host
    host_reset: bool,
    // the batches' GPU time, start to end, and their count
    busy: (f64, u64),
    // the last batch's final timestamp, and the gaps from it to the next batch's start: a count and ns per bucket
    last_end: Option<u64>,
    idle: [(u64, f64); IDLE_BUCKETS_US.len() + 1],
}

impl Profile {
    pub(crate) fn new(ns_per_tick: f64, host_reset: bool) -> Self {
        Self {
            ns_per_tick,
            host_reset,
            ..Default::default()
        }
    }

    // each kernel's dispatches and GPU nanoseconds since the last take or print, for a bench
    pub(crate) fn take(&mut self) -> Vec<(&'static str, u64, f64)> {
        self.since = None;
        self.kernels
            .drain()
            .map(|((name, _), (count, ns, ..))| (name, count, ns))
            .collect()
    }

    fn add(&mut self, dispatches: &[Profiled], ticks: &[u64]) {
        if let Some(end) = self.last_end {
            let ns = ticks[0].saturating_sub(end) as f64 * self.ns_per_tick;
            let bucket = IDLE_BUCKETS_US
                .iter()
                .position(|&us| ns < us * 1e3)
                .unwrap_or(IDLE_BUCKETS_US.len());
            self.idle[bucket].0 += 1;
            self.idle[bucket].1 += ns;
        }
        self.last_end = ticks.last().copied();
        let span = ticks
            .last()
            .copied()
            .unwrap_or(ticks[0])
            .saturating_sub(ticks[0]);
        self.busy.0 += span as f64 * self.ns_per_tick;
        self.busy.1 += 1;
        for (i, d) in dispatches.iter().enumerate() {
            let (shape, macs) = d.shape.clone().unwrap_or_default();
            let entry = self.kernels.entry((d.kernel, shape)).or_default();
            entry.0 += 1;
            entry.1 += ticks[i + 1].saturating_sub(ticks[i]) as f64 * self.ns_per_tick;
            entry.2 += macs;
            entry.3 += u64::from(d.waited);
            entry.4 += d.host;
        }
        let since = *self.since.get_or_insert_with(std::time::Instant::now);
        if since.elapsed().as_secs() >= PROFILE_PRINT_SECS {
            let mut rows: Vec<_> = self.kernels.drain().collect();
            rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
            let total: f64 = rows.iter().map(|r| r.1.1).sum();
            let dispatches: u64 = rows.iter().map(|r| r.1.0).sum();
            let barriers: u64 = rows.iter().map(|r| r.1.3).sum();
            let host: f64 = rows.iter().map(|r| r.1.4).sum();
            let waited = BLOCKED_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64;
            let (busy, batches) = std::mem::take(&mut self.busy);
            eprintln!(
                "vulkan batches over {:.1} s: {batches} batches busy {:.1} ms",
                since.elapsed().as_secs_f64(),
                busy / 1e6
            );
            eprintln!(
                "vulkan profile over {:.1} s: {:.1} ms on the GPU, {:.1} ms recording ({:.1} ms of it waiting on the GPU), \
                 {dispatches} dispatches, {barriers} after a barrier",
                since.elapsed().as_secs_f64(),
                total / 1e6,
                host / 1e6,
                waited / 1e6
            );
            let idle: f64 = self.idle.iter().map(|b| b.1).sum();
            let buckets: Vec<String> = std::mem::take(&mut self.idle)
                .iter()
                .enumerate()
                .map(|(i, (count, ns))| {
                    let bound = IDLE_BUCKETS_US
                        .get(i)
                        .map_or_else(|| "more".to_string(), |us| format!("<{us} us"));
                    format!("{bound}: {count} {:.1} ms", ns / 1e6)
                })
                .collect();
            eprintln!(
                "  idle between batches {:.1} ms ({})",
                idle / 1e6,
                buckets.join(", ")
            );
            eprintln!(
                "  host transfers: read back {}, uploaded {}",
                READ_BACK.take(),
                UPLOADED.take()
            );
            for ((name, shape), (count, ns, macs, waited, host)) in rows {
                let rate = rate_note(count, waited, ns, macs);
                eprintln!(
                    "  {name:<22} {shape:<36} {count:>8} dispatches {:>9.1} ms {:>8.1} us each, {waited} waited, \
                     {:.1} us host each{rate}",
                    ns / 1e6,
                    ns / 1e3 / count as f64,
                    host / 1e3 / count as f64
                );
            }
            self.since = Some(std::time::Instant::now());
        }
    }
}

// a row's rate, only where every dispatch waited on a barrier: one that did not may run beside its predecessor, and
// its time (the advance of the stream's end) is then only what it added, so a rate from it reads past the device's peak
fn rate_note(count: u64, waited: u64, ns: f64, macs: u64) -> String {
    if macs == 0 {
        String::new()
    } else if waited < count {
        format!(" ({} overlapped: marginal time, no rate)", count - waited)
    } else {
        // two operations a multiply-add
        format!(" {:>6.1} TFLOPS", 2.0 * macs as f64 / ns / 1e3)
    }
}

impl Stream {
    pub(crate) fn new(device: &ash::Device, family: u32, queue: vk::Queue) -> Result<Self> {
        let info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let mut timeline = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        // SAFETY: the create infos outlive the calls
        let (pool, timeline) = unsafe {
            (
                device.create_command_pool(&info, None)?,
                device.create_semaphore(
                    &vk::SemaphoreCreateInfo::default().push_next(&mut timeline),
                    None,
                )?,
            )
        };
        Ok(Self {
            pool,
            queue,
            timeline,
            submitted: 0,
            profile: None,
            max_in_flight: None,
            open: None,
            owed: None,
            hazards: Hazards::default(),
            in_flight: VecDeque::new(),
            spare: Vec::new(),
            replay_fences: Vec::new(),
            captured: None,
        })
    }

    /// The batch recording now, opened if none is.
    pub(crate) fn open(&mut self, device: &ash::Device) -> Result<&mut Batch> {
        if self.open.is_none() {
            let (buffer, fence) = match self.spare.pop() {
                Some(spare) => spare,
                None => {
                    let alloc = vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1);
                    // SAFETY: the pool belongs to this device, and the infos outlive their calls
                    unsafe {
                        (
                            device.allocate_command_buffers(&alloc)?[0],
                            device.create_fence(&vk::FenceCreateInfo::default(), None)?,
                        )
                    }
                }
            };
            // a captured buffer is submitted again with each replay
            // a captured buffer may be pending in one replay while the next is submitted
            let flags = if self.captured.is_some() {
                vk::CommandBufferUsageFlags::SIMULTANEOUS_USE
            } else {
                vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT
            };
            let begin = vk::CommandBufferBeginInfo::default().flags(flags);
            // SAFETY: a spare buffer finished (its fence was waited on and reset) and was reset below in `reap`
            unsafe { device.begin_command_buffer(buffer, &begin)? };
            // a captured batch resets its pool as it starts, so each replay times its dispatches afresh
            let queries = if self.captured.is_some() {
                let timed = self.profile.is_some() && !profile_batches_only();
                profile_pool(device, buffer, timed.then_some(false))?
            } else {
                profile_pool(device, buffer, self.profile.as_ref().map(|p| p.host_reset))?
            };
            self.open = Some(Batch {
                buffer,
                fence,
                serial: self.submitted + 1,
                waits: Vec::new(),
                dispatches: 0,
                work: 0,
                retained: Vec::new(),
                profiled: Vec::new(),
                queries,
                bytes: 0,
                owed: self.owed.take(),
                hazards: std::mem::take(&mut self.hazards),
                replay: false,
                replayed: Vec::new(),
                idle_check_at: DISPATCHES_WHEN_IDLE,
            });
        }
        Ok(self.open.as_mut().expect("opened above"))
    }

    /// Starts keeping what this stream records for replays: nothing may be open or in flight, and the first captured
    /// command orders after whatever ran before the replay.
    pub(crate) fn begin_capture(&mut self) {
        debug_assert!(self.open.is_none() && self.in_flight.is_empty());
        self.owed = Some(Owed::ALL);
        self.captured = Some(Vec::new());
    }

    /// The batches recorded since [`Self::begin_capture`], each ended, and the stream back to submitting.
    pub(crate) fn end_capture(&mut self, device: &ash::Device) -> Result<Vec<Batch>> {
        if let Some(mut batch) = self.open.take() {
            self.owed = batch.owed.take();
            self.hazards = std::mem::take(&mut batch.hazards);
            // SAFETY: begun in `open` and ended once here
            unsafe { device.end_command_buffer(batch.buffer)? };
            self.captured.as_mut().expect("capturing").push(batch);
        }
        // whatever records next orders after the replays' commands
        self.owed = Some(Owed::ALL);
        Ok(self.captured.take().unwrap_or_default())
    }

    /// Submits a capture's command buffers in order, with `fence` and the stream's next number, holding `retained`
    /// until they finish; the open batch goes first.
    pub(crate) fn submit_replay(
        &mut self,
        device: &ash::Device,
        buffers: &[vk::CommandBuffer],
        retained: Retained,
        replayed: Vec<(vk::QueryPool, Vec<Profiled>)>,
    ) -> Result<u64> {
        debug_assert!(self.open.is_none());
        let fence = match self.replay_fences.pop() {
            Some(fence) => fence,
            // SAFETY: a fence for this stream's replays, destroyed with the stream
            None => unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None)? },
        };
        let serial = self.submitted + 1;
        let signal = [self.timeline];
        let signal_values = [serial];
        let mut timeline =
            vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&signal_values);
        let submit = vk::SubmitInfo::default()
            .command_buffers(buffers)
            .signal_semaphores(&signal)
            .push_next(&mut timeline);
        // SAFETY: the buffers were ended at capture and no earlier replay of them is unfinished (the caller's
        // contract); the fence is unsignaled, and the timeline's value rises with each batch
        unsafe { device.queue_submit(self.queue, &[submit], fence)? };
        self.submitted = serial;
        self.in_flight.push_back(Batch {
            buffer: vk::CommandBuffer::null(),
            fence,
            serial,
            waits: Vec::new(),
            dispatches: 0,
            work: 0,
            retained: vec![retained],
            profiled: Vec::new(),
            queries: None,
            bytes: 0,
            owed: None,
            hazards: Hazards::default(),
            replay: true,
            replayed,
            idle_check_at: DISPATCHES_WHEN_IDLE,
        });
        // whatever records next orders after the replay's commands
        self.owed = Some(Owed::ALL);
        Ok(serial)
    }

    /// Takes back command buffers a dropped capture held, reset, as spares.
    pub(crate) fn reclaim(
        &mut self,
        device: &ash::Device,
        released: Vec<(vk::CommandBuffer, vk::Fence)>,
    ) -> Result<()> {
        for (buffer, fence) in released {
            // SAFETY: a released capture has no replay in flight, so its buffers and fences are idle
            unsafe {
                device.reset_fences(&[fence])?;
                device.reset_command_buffer(buffer, vk::CommandBufferResetFlags::empty())?;
            }
            self.spare.push((buffer, fence));
        }
        Ok(())
    }

    /// The other streams' batches the open batch waits for.
    pub(crate) fn open_waits(&self) -> &[(usize, u64)] {
        self.open.as_ref().map_or(&[], |b| &b.waits)
    }

    /// Submits the open batch, if any, without waiting for it, after `waits` (other streams' timelines reaching the
    /// values given); it allocated `bytes` while recording.
    pub(crate) fn flush(
        &mut self,
        device: &ash::Device,
        bytes: u64,
        waits: &[(vk::Semaphore, u64)],
    ) -> Result<()> {
        let Some(mut batch) = self.open.take() else {
            return Ok(());
        };
        if let Some(captured) = self.captured.as_mut() {
            if !waits.is_empty() {
                self.open = Some(batch);
                return Err(crate::Error::Capture(
                    "waits for another stream's unfinished work",
                ));
            }
            self.owed = batch.owed.take();
            self.hazards = std::mem::take(&mut batch.hazards);
            // SAFETY: begun in `open` and ended once here; it is submitted only by replays
            unsafe { device.end_command_buffer(batch.buffer)? };
            captured.push(batch);
            return Ok(());
        }
        batch.bytes = bytes;
        self.owed = batch.owed;
        self.hazards = std::mem::take(&mut batch.hazards);
        if let Some(pool) = batch.queries.filter(|_| profile_batches_only()) {
            // SAFETY: the buffer is recording and query 1 of its pool is reset and unwritten
            unsafe {
                device.cmd_write_timestamp(
                    batch.buffer,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    pool,
                    1,
                );
            }
        }
        let buffers = [batch.buffer];
        let (semaphores, values): (Vec<_>, Vec<_>) = waits.iter().copied().unzip();
        let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; waits.len()];
        let signal = [self.timeline];
        let signal_values = [batch.serial];
        let mut timeline = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&values)
            .signal_semaphore_values(&signal_values);
        let submit = vk::SubmitInfo::default()
            .command_buffers(&buffers)
            .wait_semaphores(&semaphores)
            .wait_dst_stage_mask(&stages)
            .signal_semaphores(&signal)
            .push_next(&mut timeline);
        // SAFETY: the buffer was begun in `open` and is ended once here; its fence is unsignaled, and the timeline's
        // value rises with each batch
        unsafe {
            device.end_command_buffer(batch.buffer)?;
            device.queue_submit(self.queue, &[submit], batch.fence)?;
        }
        self.submitted = batch.serial;
        self.in_flight.push_back(batch);
        if let Some(max) = self.max_in_flight {
            let held = |s: &Self| s.in_flight.iter().map(|b| b.bytes).sum::<u64>();
            while self.in_flight.len() > max
                || (self.in_flight.len() > 1 && held(self) > MAX_IN_FLIGHT_BYTES)
            {
                self.wait_oldest(device)?;
            }
        }
        self.reap(device, false)
    }

    /// Whether nothing is recorded and unsubmitted, and every submitted batch has finished.
    pub(crate) fn quiet(&self, device: &ash::Device) -> Result<bool> {
        Ok(self.open.is_none() && self.idle(device)?)
    }

    /// Whether every submitted batch has finished.
    pub(crate) fn idle(&self, device: &ash::Device) -> Result<bool> {
        let Some(last) = self.in_flight.back() else {
            return Ok(true);
        };
        // SAFETY: the fence belongs to this device and was submitted with its batch
        Ok(unsafe { device.get_fence_status(last.fence)? })
    }

    /// Waits for the oldest submitted batch, if any, and releases what finished; whether there was one.
    pub(crate) fn wait_oldest(&mut self, device: &ash::Device) -> Result<bool> {
        let Some(oldest) = self.in_flight.front() else {
            return Ok(false);
        };
        // SAFETY: the fence belongs to this device and was submitted with its batch
        unsafe { blocked(|| device.wait_for_fences(&[oldest.fence], true, u64::MAX))? };
        self.reap(device, false)?;
        Ok(true)
    }

    // releases the batches that finished (all of them, waiting, when `wait`), keeping their buffers as spares
    pub(crate) fn reap(&mut self, device: &ash::Device, wait: bool) -> Result<()> {
        let mut profile = self.profile.as_mut();
        while let Some(batch) = self.in_flight.front() {
            // SAFETY: the fence belongs to this device and was submitted with its batch
            let done = unsafe {
                if wait {
                    blocked(|| device.wait_for_fences(&[batch.fence], true, u64::MAX))?;
                    true
                } else {
                    device.get_fence_status(batch.fence)?
                }
            };
            if !done {
                break;
            }
            let batch = self.in_flight.pop_front().expect("checked above");
            if let (Some(pool), Some(profile)) = (batch.queries, profile.as_deref_mut()) {
                let written = if profile_batches_only() {
                    2
                } else {
                    batch.profiled.len() + 1
                };
                let mut ticks = vec![0u64; written];
                // SAFETY: the batch finished, so every timestamp it wrote is available
                unsafe {
                    device.get_query_pool_results(
                        pool,
                        0,
                        &mut ticks,
                        vk::QueryResultFlags::TYPE_64,
                    )?;
                    device.destroy_query_pool(pool, None);
                }
                profile.add(&batch.profiled, &ticks);
            }
            if let Some(profile) = profile.as_deref_mut() {
                for (pool, profiled) in &batch.replayed {
                    let mut ticks = vec![0u64; profiled.len() + 1];
                    // SAFETY: the replay finished, so every timestamp its batches wrote is available
                    unsafe {
                        device.get_query_pool_results(
                            *pool,
                            0,
                            &mut ticks,
                            vk::QueryResultFlags::TYPE_64,
                        )?;
                    }
                    profile.add(profiled, &ticks);
                }
            }
            if batch.replay {
                // SAFETY: the replay finished, so its fence is idle; the capture keeps its buffers
                unsafe { device.reset_fences(&[batch.fence])? };
                self.replay_fences.push(batch.fence);
                continue;
            }
            // SAFETY: the batch finished, so its buffer and fence are idle
            unsafe {
                device.reset_fences(&[batch.fence])?;
                device.reset_command_buffer(batch.buffer, vk::CommandBufferResetFlags::empty())?;
            }
            self.spare.push((batch.buffer, batch.fence));
        }
        Ok(())
    }

    /// # Safety
    /// Every batch must have finished (call [`Self::synchronize`] first).
    pub(crate) unsafe fn destroy(&mut self, device: &ash::Device) {
        // SAFETY: the caller's contract; the pool frees its buffers
        unsafe {
            for (_, fence) in self.spare.drain(..) {
                device.destroy_fence(fence, None);
            }
            for fence in self.replay_fences.drain(..) {
                device.destroy_fence(fence, None);
            }
            device.destroy_semaphore(self.timeline, None);
            device.destroy_command_pool(self.pool, None);
        }
    }
}

// a fresh query pool for a batch, its first timestamp written, while profiling (`host_reset`: whether to reset it from
// the host)
fn profile_pool(
    device: &ash::Device,
    buffer: vk::CommandBuffer,
    host_reset: Option<bool>,
) -> Result<Option<vk::QueryPool>> {
    let Some(host_reset) = host_reset else {
        return Ok(None);
    };
    let info = vk::QueryPoolCreateInfo::default()
        .query_type(vk::QueryType::TIMESTAMP)
        .query_count(PROFILE_QUERIES);
    // SAFETY: the buffer is recording, and the pool is reset before its first write
    unsafe {
        let pool = device.create_query_pool(&info, None)?;
        if host_reset {
            device.reset_query_pool(pool, 0, PROFILE_QUERIES);
        } else {
            device.cmd_reset_query_pool(buffer, pool, 0, PROFILE_QUERIES);
        }
        device.cmd_write_timestamp(buffer, vk::PipelineStageFlags::TOP_OF_PIPE, pool, 0);
        Ok(Some(pool))
    }
}

#[cfg(test)]
mod tests {
    use super::{Hazards, rate_note};
    use ash::vk::{self, Handle};

    // 1e9 multiply-adds in 1 ms: 2 TFLOPS, given only while every dispatch waited
    #[test]
    fn a_rate_shows_only_where_every_dispatch_waited() {
        const MACS: u64 = 1_000_000_000;
        const NS: f64 = 1e6;
        assert_eq!(rate_note(4, 4, NS, MACS), "    2.0 TFLOPS");
        assert_eq!(
            rate_note(4, 1, NS, MACS),
            " (3 overlapped: marginal time, no rate)"
        );
        assert_eq!(rate_note(4, 0, NS, 0), "");
    }

    // reads share, a read or write of what was written waits, a write of what was read waits, and a
    // `dispatch_beside_next`'s accesses join only after the dispatch that follows it
    #[test]
    fn hazards_order_only_dependent_dispatches() {
        let [a, b, c, d] = [1u64, 2, 3, 4].map(vk::Buffer::from_raw);
        let mut hazards = Hazards::default();
        // reads `a`, writes `b`
        hazards.note(&[a, b], 0b10, false);
        assert!(
            !hazards.conflicts(&[a, c], 0b10),
            "both read `a`, write apart"
        );
        assert!(hazards.conflicts(&[b, c], 0b10), "reads what was written");
        assert!(hazards.conflicts(&[c, a], 0b10), "writes what was read");
        assert!(hazards.conflicts(&[c, b], 0b10), "writes what was written");
        hazards.clear();
        assert!(!hazards.conflicts(&[b, a], 0b11));
        // beside the next: writes `c`, which the next (writing `d`) may not touch, and the one after waits for
        hazards.note(&[a, c], 0b10, true);
        assert!(!hazards.conflicts(&[a, c], 0b10), "the dispatch beside it");
        hazards.note(&[a, d], 0b10, false);
        assert!(hazards.conflicts(&[c], 0));
        assert!(hazards.conflicts(&[d], 0));
    }
}
