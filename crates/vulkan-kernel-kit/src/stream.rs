use std::any::Any;
use std::collections::{HashMap, VecDeque};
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
    // spare replay stamps, for the batch-only profile
    stamps: Vec<ReplayStamp>,
    // spare replay copies, for the per-dispatch profile
    copies: Vec<ReplayCopy>,
    // batches recorded under a capture: ended, never submitted, kept for replays
    pub(crate) captured: Option<Vec<Batch>>,
    // the capture the fields above record, 0 for none
    recording: u64,
    // what the other threads sharing the stream record: open captures, and the work that is submitted
    parked: Vec<Recording>,
}

struct Recording {
    capture: u64,
    open: Option<Batch>,
    owed: Option<Owed>,
    hazards: Hazards,
    captured: Option<Vec<Batch>>,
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
    // the host read back from the device between the previous submit and this one, while profiling (with its span label)
    pub(crate) after_read_back: Option<&'static str>,
    // the profile step it began recording in
    step: u64,
    // the sub-phase within the step it began recording in (e.g. "verify", "draft", "sample")
    phase: Option<&'static str>,
    // a replay's start and end timestamps, under the batch-only profile
    stamp: Option<ReplayStamp>,
    // a replay's copy of its captured batches' timestamps, under the per-dispatch profile
    copy: Option<ReplayCopy>,
}

// command buffers stamping a replay's start and end into a pool of its own, submitted around the capture's buffers: the
// capture's own pools are shared by every replay, and the next replay may reset them before this one is read
struct ReplayStamp {
    begin: vk::CommandBuffer,
    end: vk::CommandBuffer,
    pool: vk::QueryPool,
}

impl ReplayStamp {
    fn new(device: &ash::Device, command_pool: vk::CommandPool) -> Result<Self> {
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(2);
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(2);
        // SAFETY: the buffers are recorded once here and resubmitted only after the replay using them finished
        unsafe {
            let buffers = device.allocate_command_buffers(&alloc)?;
            let pool = device.create_query_pool(&info, None)?;
            let begin = vk::CommandBufferBeginInfo::default();
            device.begin_command_buffer(buffers[0], &begin)?;
            device.cmd_reset_query_pool(buffers[0], pool, 0, 2);
            device.cmd_write_timestamp(buffers[0], vk::PipelineStageFlags::TOP_OF_PIPE, pool, 0);
            device.end_command_buffer(buffers[0])?;
            device.begin_command_buffer(buffers[1], &begin)?;
            device.cmd_write_timestamp(buffers[1], vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, 1);
            device.end_command_buffer(buffers[1])?;
            Ok(Self {
                begin: buffers[0],
                end: buffers[1],
                pool,
            })
        }
    }
}

// a replay's copy of its captured batches' timestamps, taken by a command buffer submitted after the capture's: the
// capture's pools are shared by every replay, and the next replay, overlapping this one, resets them
pub(crate) struct ReplayCopy {
    command: vk::CommandBuffer,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ticks: *const u64,
    // the timestamps it holds
    len: usize,
}

// SAFETY: the mapping belongs to the stream that owns the copy, read only once its replay finished
unsafe impl Send for ReplayCopy {}

impl ReplayCopy {
    // `memory_type` picks a host-visible, coherent type from the buffer's allowed bits
    fn new(
        device: &ash::Device,
        command_pool: vk::CommandPool,
        len: usize,
        memory_type: &dyn Fn(u32) -> Option<u32>,
    ) -> Result<Self> {
        let size = (len * std::mem::size_of::<u64>()) as u64;
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::TRANSFER_DST);
        // SAFETY: the infos outlive their calls; the memory is bound once and mapped whole
        unsafe {
            let buffer = device.create_buffer(&info, None)?;
            let requirements = device.get_buffer_memory_requirements(buffer);
            let Some(index) = memory_type(requirements.memory_type_bits) else {
                device.destroy_buffer(buffer, None);
                return Err(crate::Error::NoMemoryType);
            };
            let memory = device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(index),
                None,
            )?;
            device.bind_buffer_memory(buffer, memory, 0)?;
            let ticks =
                device.map_memory(memory, 0, size, vk::MemoryMapFlags::empty())? as *const u64;
            Ok(Self {
                command: device.allocate_command_buffers(&alloc)?[0],
                buffer,
                memory,
                ticks,
                len,
            })
        }
    }

    // records the copy of each pool's first `written` timestamps, in order, after everything submitted before it
    fn record(&self, device: &ash::Device, pools: &[(vk::QueryPool, Vec<Profiled>)]) -> Result<()> {
        // SAFETY: the buffer is idle (its last replay finished) and every pool outlives the replay
        unsafe {
            device.reset_command_buffer(self.command, vk::CommandBufferResetFlags::empty())?;
            device.begin_command_buffer(
                self.command,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            let mut at = 0u64;
            for (pool, profiled) in pools {
                let written = profiled.len() as u32 + 1;
                device.cmd_copy_query_pool_results(
                    self.command,
                    *pool,
                    0,
                    written,
                    self.buffer,
                    at,
                    std::mem::size_of::<u64>() as u64,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                );
                at += u64::from(written) * std::mem::size_of::<u64>() as u64;
            }
            let to_host = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            device.cmd_pipeline_barrier(
                self.command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[to_host],
                &[],
                &[],
            );
            device.end_command_buffer(self.command)?;
        }
        Ok(())
    }

    // the copied timestamps, once the replay finished
    fn ticks(&self, written: usize) -> &[u64] {
        // SAFETY: the mapping holds `len` timestamps, written by the finished copy
        unsafe { std::slice::from_raw_parts(self.ticks, written.min(self.len)) }
    }

    // SAFETY: the copy's replay finished
    unsafe fn destroy(self, device: &ash::Device) {
        // SAFETY: the caller's contract; the command buffer goes with the stream's pool
        unsafe {
            device.unmap_memory(self.memory);
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

unsafe extern "C" {
    fn atexit(callback: extern "C" fn()) -> std::ffi::c_int;
}

/// Runs `callback` as the process exits, before the handlers registered earlier (the C runtime's `atexit`).
pub(crate) fn at_exit(callback: extern "C" fn()) {
    // SAFETY: registering a plain function; the C runtime calls it once, on the exiting thread
    unsafe { atexit(callback) };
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
    pub(crate) unit: crate::Unit,
    pub(crate) shape: Option<(String, u64)>,
    // why its op turned down a faster kernel for it
    pub(crate) fallback: Option<String>,
    // active higher-level decline scope `(op, reason)` when this dispatch was recorded
    pub(crate) decline: Option<(&'static str, String)>,
    // the bytes it reads and writes, as its op estimated them (0: undeclared)
    pub(crate) bytes: u64,
    // of what it reads, the bytes in host memory, over the bus
    pub(crate) host_bytes: u64,
    // whether it waited on a barrier: a step of the stream's dependency chain
    pub(crate) waited: bool,
    // host ns since the recording thread's previous profiled dispatch: what it did to get to this one
    pub(crate) host: f64,
    // its workgroups (0: a transfer)
    pub(crate) groups: u64,
    // the bytes it moves through device memory, as its op estimated them (0: undeclared)
    pub(crate) traffic: u64,
    pub(crate) footprint: Footprint,
}

/// What a pipeline's workgroup holds on a compute unit: its invocations (from its SPIR-V), and the registers an
/// invocation and shared memory it takes, where the driver's statistics give them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Footprint {
    pub threads: Option<u32>,
    pub registers: Option<u32>,
    pub shared: Option<u32>,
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

    // `take`'s, with the time its bytes take over a bus at `gbps` (unmeasured: 0)
    fn take_over(&self, gbps: f64) -> String {
        let bytes = self.bytes.load(std::sync::atomic::Ordering::Relaxed);
        let taken = self.take();
        if gbps > 0.0 && bytes > 0 {
            format!(
                "{taken}, {:.1} ms at {gbps:.1} GB/s",
                bytes as f64 / gbps / 1e6
            )
        } else {
            taken
        }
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
// device memory allocated and freed, for the profile's report: a working set past the room beside the long-lived
// buffers churns through both every window (each a driver call on the recording thread) where the kernels' timings
// look fine
static NEW_DEVICE: TransferCount = TransferCount::new();
static FREED_DEVICE: TransferCount = TransferCount::new();
static ROOM_WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HELD_PEAK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HELD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Notes a device allocation of `bytes`, with the device bytes held after it.
pub(crate) fn note_device_allocation(bytes: u64, held: u64) {
    NEW_DEVICE.note(bytes as usize);
    HELD.store(held, std::sync::atomic::Ordering::Relaxed);
    if profile_on() {
        HELD_PEAK.fetch_max(held, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Notes a device allocation of `bytes` freed, with the device bytes held after it.
pub(crate) fn note_device_free(bytes: u64, held: u64) {
    FREED_DEVICE.note(bytes as usize);
    HELD.store(held, std::sync::atomic::Ordering::Relaxed);
}

/// Notes a wait on a batch for room in device memory, while profiling.
pub(crate) fn note_room_wait() {
    if profile_on() {
        ROOM_WAITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

// while profiling, each live device buffer: its bytes, when it was made, the times it was written and whether anything
// read it (a read-only binding, a copy's source, or a writable binding of what was written before: state updated in
// place)
struct Live {
    bytes: u64,
    born: std::time::Instant,
    writes: u32,
    read: bool,
}

impl Live {
    fn access(&mut self, write: bool) {
        self.read |= !write || self.writes > 0;
        self.writes = self.writes.saturating_add(u32::from(write));
    }
}

static LIVE: std::sync::Mutex<Option<HashMap<vk::Buffer, Live>>> = std::sync::Mutex::new(None);

fn live() -> std::sync::MutexGuard<'static, Option<HashMap<vk::Buffer, Live>>> {
    LIVE.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Notes a device buffer made, while profiling.
pub(crate) fn note_live(buffer: vk::Buffer, bytes: u64) {
    if profile_on() {
        let entry = Live {
            bytes,
            born: std::time::Instant::now(),
            writes: 0,
            read: false,
        };
        live()
            .get_or_insert_with(HashMap::new)
            .insert(buffer, entry);
    }
}

/// Notes a buffer dropped, while profiling.
pub(crate) fn note_dead(buffer: vk::Buffer) {
    if profile_on()
        && let Some(map) = live().as_mut()
    {
        map.remove(&buffer);
    }
}

/// Notes a command's access to `buffer`, while profiling: a write, or a read.
pub(crate) fn note_access(buffer: vk::Buffer, write: bool) {
    if !profile_on() {
        return;
    }
    if let Some(entry) = live().as_mut().and_then(|map| map.get_mut(&buffer)) {
        entry.access(write);
    }
}

// an unread buffer under this crowds no pool: the report leaves it out
const UNREAD_MIN_BYTES: u64 = 1 << 20;

// the device buffers of `UNREAD_MIN_BYTES` or more made before `since` that nothing has read: a count, their bytes and
// the largest
fn unread_since(since: std::time::Instant) -> (u64, u64, u64) {
    live().as_ref().map_or((0, 0, 0), |map| {
        map.values()
            .filter(|l| !l.read && l.born < since && l.bytes >= UNREAD_MIN_BYTES)
            .fold((0, 0, 0), |(n, bytes, largest), l| {
                (n + 1, bytes + l.bytes, largest.max(l.bytes))
            })
    })
}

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
    if profile_on() {
        let label = active_readback_label().unwrap_or("unlabelled");
        *LAST_READ_BACK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(label);
    }
    READ_BACK_SINCE_SUBMIT.store(true, std::sync::atomic::Ordering::Relaxed);
}

// whether the host read back from the device since the last submit: the gap before the next batch is then the host's
// turn with what it read (sampling a token, a size it needed), not a starved stream
static READ_BACK_SINCE_SUBMIT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static LAST_READ_BACK: std::sync::Mutex<Option<&'static str>> = std::sync::Mutex::new(None);

fn take_read_back_since_submit() -> Option<&'static str> {
    if !READ_BACK_SINCE_SUBMIT.swap(false, std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    if !profile_on() {
        return Some("unlabelled");
    }
    Some(
        LAST_READ_BACK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
            .unwrap_or("unlabelled"),
    )
}

thread_local! {
    static READBACK_STACK: std::cell::RefCell<Vec<&'static str>> = const { std::cell::RefCell::new(Vec::new()) };
    static DECLINE_STACK: std::cell::RefCell<Vec<(&'static str, String)>> = const { std::cell::RefCell::new(Vec::new()) };
    static CURRENT_PHASE: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

fn active_readback_label() -> Option<&'static str> {
    READBACK_STACK.with(|stack| stack.borrow().last().copied())
}

/// Attributes any GPU readback executed while this guard lives to `label` in the profile's post-readback idle summary.
pub struct ReadbackSpan {
    active: bool,
}

/// Names the host readback site for the profile's `after a read-back` breakdown (no-op unless profiling).
pub fn readback_span(label: &'static str) -> ReadbackSpan {
    if profile_on() {
        READBACK_STACK.with(|stack| stack.borrow_mut().push(label));
        ReadbackSpan { active: true }
    } else {
        ReadbackSpan { active: false }
    }
}

impl Drop for ReadbackSpan {
    fn drop(&mut self) {
        if self.active {
            READBACK_STACK.with(|stack| {
                stack.borrow_mut().pop();
            });
        }
    }
}

/// Attributes every dispatch recorded on this thread while this guard lives to `(op, reason)` in the profile's
/// declines summary, whether the declined path ran one fallback kernel or a composite of generic ops.
pub struct DeclineScope {
    active: bool,
}

/// Opens a decline scope on this thread when a backend or model op turns down a native path (no-op unless profiling).
pub fn decline_scope(op: &'static str, reason: impl FnOnce() -> String) -> DeclineScope {
    if profile_on() {
        let reason = reason();
        DECLINE_STACK.with(|stack| stack.borrow_mut().push((op, reason)));
        DeclineScope { active: true }
    } else {
        DeclineScope { active: false }
    }
}

impl Drop for DeclineScope {
    fn drop(&mut self) {
        if self.active {
            DECLINE_STACK.with(|stack| {
                stack.borrow_mut().pop();
            });
        }
    }
}

pub(crate) fn current_decline() -> Option<(&'static str, String)> {
    DECLINE_STACK.with(|stack| stack.borrow().last().cloned())
}

/// Marks a sub-phase within the current [`profile_step`] (for example `"verify"`, `"draft"`, or `"sample"`).
pub struct PhaseScope {
    previous: Option<&'static str>,
    active: bool,
}

/// Sets the active step sub-phase on this thread until the returned guard drops (no-op unless profiling).
pub fn profile_phase(phase: &'static str) -> PhaseScope {
    if profile_on() {
        let previous = CURRENT_PHASE.with(|cell| cell.replace(Some(phase)));
        PhaseScope {
            previous,
            active: true,
        }
    } else {
        PhaseScope {
            previous: None,
            active: false,
        }
    }
}

impl Drop for PhaseScope {
    fn drop(&mut self) {
        if self.active {
            CURRENT_PHASE.with(|cell| cell.set(self.previous));
        }
    }
}

pub(crate) fn current_phase() -> Option<&'static str> {
    CURRENT_PHASE.with(std::cell::Cell::get)
}

/// Set (with [`PROFILE_ENV`]) to a file the profile writes each marked step's kernels to, a JSON line a stream a step:
/// what [`profile_step`] marks (a decode step, a prompt chunk), for `scripts/vulkan_profile_steps.py` to compare.
pub const PROFILE_STEPS_ENV: &str = "VULKAN_KIT_PROFILE_STEPS";
// the step the batches opened now belong to (0: before the first mark)
static STEP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
// streams profiled so far: each profile's id in the steps file
static PROFILES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
// the steps file, opened at the first mark
static STEPS_FILE: std::sync::Mutex<Option<std::io::BufWriter<std::fs::File>>> =
    std::sync::Mutex::new(None);

fn steps_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| profile_on() && std::env::var_os(PROFILE_STEPS_ENV).is_some())
}

fn current_step() -> u64 {
    STEP.load(std::sync::atomic::Ordering::Relaxed)
}

fn write_steps_line(line: &str) {
    use std::io::Write;
    let mut file = STEPS_FILE.lock().expect("steps file poisoned");
    if file.is_none() {
        let path = std::env::var_os(PROFILE_STEPS_ENV).expect("steps_on checked it");
        match std::fs::File::create(&path) {
            Ok(f) => *file = Some(std::io::BufWriter::new(f)),
            Err(err) => {
                eprintln!("vulkan profile: cannot write steps to {path:?}: {err}");
                return;
            }
        }
    }
    let file = file.as_mut().expect("opened above");
    let _ = writeln!(file, "{line}").and_then(|()| file.flush());
}

/// Starts a new step of the profile: the batches opened from here on count toward it (a batch belongs to the step it
/// began recording in), and the printed window gives its figures a step. Nothing unless profiling.
pub fn profile_step(label: impl FnOnce() -> String) {
    if profile_on() {
        mark_step(steps_on().then(label));
    }
}

fn mark_step(label: Option<String>) {
    let step = STEP.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    let Some(label) = label else {
        return;
    };
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let at = START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_micros();
    write_steps_line(&format!(
        "{{\"mark\":{step},\"label\":{},\"host_us\":{at}}}",
        json_string(&label)
    ));
}

fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if u32::from(c) < 0x20 => out.push_str(&format!("\\u{:04x}", u32::from(c))),
            c => out.push(c),
        }
    }
    out.push('"');
    out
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
    // parts of Alloc, printed within it
    AllocWait,
    AllocFreeIdle,
    AllocNew,
}

// the phases from AllocWait on are parts of Alloc's time
const ALLOC_PARTS: usize = HostPhase::AllocWait as usize;
const HOST_PHASE_NAMES: [&str; 16] = [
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
    "waiting on batches for room",
    "freeing idle buffers",
    "new device memory",
];
static HOST_PHASE_NS: [std::sync::atomic::AtomicU64; 16] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 16];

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
    HOST_PHASE_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    print_host_phases();
}

// each caller-named span's count and ns since the last print, in first-seen order
static HOST_SPANS: std::sync::Mutex<Vec<(&'static str, u64, u64)>> =
    std::sync::Mutex::new(Vec::new());

/// Host work outside recording a caller names (a replayed step's input writes, its hooks), timed until the guard
/// drops under [`HOST_PHASES_ENV`] and printed beside the phases: count, microseconds each and in all.
pub struct HostSpan(Option<(&'static str, std::time::Instant)>);

/// Starts timing `label`'s span (nothing unless [`HOST_PHASES_ENV`] is set).
pub fn host_span(label: &'static str) -> HostSpan {
    HostSpan(host_phases_on().then(|| (label, std::time::Instant::now())))
}

impl Drop for HostSpan {
    fn drop(&mut self) {
        let Some((label, start)) = self.0 else {
            return;
        };
        let ns = start.elapsed().as_nanos() as u64;
        {
            let mut spans = HOST_SPANS.lock().expect("host spans poisoned");
            match spans.iter_mut().find(|s| s.0 == label) {
                Some(span) => {
                    span.1 += 1;
                    span.2 += ns;
                }
                None => spans.push((label, 1, ns)),
            }
        }
        print_host_phases();
    }
}

// prints the phases a dispatch and the spans every `PROFILE_PRINT_SECS`
fn print_host_phases() {
    let mut since = HOST_PHASE_SINCE.lock().expect("host phase clock poisoned");
    let start = *since.get_or_insert_with(std::time::Instant::now);
    if start.elapsed().as_secs() < PROFILE_PRINT_SECS {
        return;
    }
    *since = Some(std::time::Instant::now());
    let spans = std::mem::take(&mut *HOST_SPANS.lock().expect("host spans poisoned"));
    if !spans.is_empty() {
        let spans: Vec<String> = spans
            .iter()
            .map(|(label, count, ns)| {
                format!(
                    "{label} {count}x {:.1} us ({:.1} ms)",
                    *ns as f64 / 1e3 / *count as f64,
                    *ns as f64 / 1e6
                )
            })
            .collect();
        eprintln!(
            "vulkan host spans over {:.1} s: {}",
            start.elapsed().as_secs_f64(),
            spans.join(", ")
        );
    }
    let dispatches = HOST_PHASE_DISPATCHES.swap(0, std::sync::atomic::Ordering::Relaxed);
    if dispatches == 0 {
        return;
    }
    let us: Vec<String> = HOST_PHASE_NAMES
        .iter()
        .zip(&HOST_PHASE_NS)
        .map(|(name, ns)| {
            let ns = ns.swap(0, std::sync::atomic::Ordering::Relaxed) as f64;
            format!("{name} {:.2}", ns / 1e3 / dispatches as f64)
        })
        .collect();
    let mut phases = us[..ALLOC_PARTS].to_vec();
    phases[HostPhase::Alloc as usize] += &format!(" ({})", us[ALLOC_PARTS..].join(", "));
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

// a kernel and shape's dispatches, GPU ns, multiply-adds, declared bytes, dispatches after a barrier and host ns
// leading to them
#[derive(Clone, Copy, Default)]
pub(crate) struct KernelStats {
    pub(crate) unit: crate::Unit,
    pub(crate) count: u64,
    pub(crate) ns: f64,
    pub(crate) macs: u64,
    pub(crate) bytes: u64,
    pub(crate) host_bytes: u64,
    pub(crate) waited: u64,
    // dispatches overlapping an identical preceding `(kernel, shape)` dispatch without a barrier (e.g. gate + up)
    pub(crate) paired_overlapped: u64,
    // dispatches whose timings and work are included in `alone` (`waited + paired_overlapped`)
    pub(crate) alone_count: u64,
    pub(crate) host: f64,
    // the ns, multiply-adds, bytes, host bytes and traffic of the dispatches that waited (or ran in a same-kernel
    // overlapped pair): whole times, which rates read from
    pub(crate) alone: (f64, u64, u64, u64, u64),
    // workgroups over all its dispatches
    pub(crate) groups: u64,
    pub(crate) traffic: u64,
    // GPU ns its dispatches' part-full last waves left idle, and its workgroups a compute unit with their limit
    pub(crate) wave_idle: f64,
    pub(crate) resident: Option<(u32, &'static str)>,
}

impl KernelStats {
    // the dispatches that waited on a barrier (plus same-kernel overlapped pairs whose combined span is whole)
    fn waited_part(&self) -> KernelStats {
        let (ns, macs, bytes, host_bytes, traffic) = self.alone;
        let alone_count = self.alone_count.max(self.waited);
        KernelStats {
            count: alone_count,
            ns,
            macs,
            bytes,
            host_bytes,
            traffic,
            waited: alone_count,
            ..*self
        }
    }
}

/// The device's peaks the profile's planner reads each kernel against: read bandwidth (of its own memory and of host
/// memory over the bus), the rate of each unit multiply-adds run on, and the GPU time a dependent dispatch costs doing
/// nothing.
#[derive(Clone, Debug, Default)]
pub struct Peaks {
    pub read_gbps: f64,
    /// A shader's reads of host memory, in GB/s (0: unmeasured).
    pub host_read_gbps: f64,
    /// Copies to and from host memory over the bus, in GB/s (0: unmeasured).
    pub upload_gbps: f64,
    pub download_gbps: f64,
    pub fma_tflops: f64,
    /// int8 dot products, two operations a multiply-add, in TOPS (0: unmeasured).
    pub dot_tops: f64,
    /// Each matrix unit that multiplies correctly, with its rate in TFLOPS (TOPS for integers).
    pub matrix: Vec<(crate::Unit, f64)>,
    pub floor_ns: f64,
    /// The device's compute units (0: its driver does not say).
    pub compute_units: u32,
    /// Workgroups of 32 invocations that fit on a compute unit at once, by their shared memory (bytes, workgroups),
    /// measured; the smallest size's count is the unit's workgroup limit.
    pub residency: Vec<(u32, u32)>,
    /// A compute unit's invocations and 32-bit registers at once (0: unknown).
    pub unit_threads: u32,
    pub unit_registers: u32,
}

impl Peaks {
    /// The workgroups of `footprint` a compute unit holds at once, and what limits them: its invocations, registers,
    /// shared memory, or the unit's workgroup limit. None without the driver's statistics or a measured residency.
    pub fn resident(&self, footprint: &Footprint) -> Option<(u32, &'static str)> {
        crate::resident::resident(
            &self.residency,
            self.unit_threads,
            self.unit_registers,
            footprint,
        )
    }
}

impl Peaks {
    /// The rate `unit` multiply-adds at, in TFLOPS, where measured.
    pub fn compute(&self, unit: crate::Unit) -> Option<f64> {
        match unit {
            crate::Unit::Fma => Some(self.fma_tflops),
            crate::Unit::Dot => (self.dot_tops > 0.0).then_some(self.dot_tops),
            crate::Unit::Matrix { .. } => self
                .matrix
                .iter()
                .find(|(u, _)| *u == unit)
                .map(|&(_, rate)| rate),
            crate::Unit::Transfer => None,
        }
    }

    // the fastest matrix unit `unit`'s work could move to (same operands for a matrix kernel, a float one for f32 FMA),
    // where it is `PLAN_FASTER` times `rate` or more
    fn faster(&self, unit: crate::Unit, rate: f64) -> Option<(crate::Unit, f64)> {
        self.matrix
            .iter()
            .filter(|(u, _)| match (unit, u) {
                (
                    crate::Unit::Matrix { operand, .. },
                    crate::Unit::Matrix { operand: other, .. },
                ) => operand == *other,
                (crate::Unit::Fma, crate::Unit::Matrix { operand, .. }) => !operand.is_integer(),
                _ => false,
            })
            .copied()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .filter(|&(_, best)| best >= PLAN_FASTER * rate)
    }
}

impl std::fmt::Display for Peaks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "read {:.0} GB/s", self.read_gbps)?;
        if self.host_read_gbps > 0.0 {
            write!(f, ", host memory {:.1} GB/s", self.host_read_gbps)?;
        }
        write!(f, ", f32 FMA {:.1} TFLOPS", self.fma_tflops)?;
        if self.dot_tops > 0.0 {
            write!(f, ", int8 dot {:.0} TOPS", self.dot_tops)?;
        }
        for (unit, rate) in &self.matrix {
            write!(f, ", {unit} {rate:.0}")?;
        }
        write!(f, ", floor {:.1} us", self.floor_ns / 1e3)
    }
}

// rows the planner lists, by time lost
const PLAN_ROWS: usize = 12;
// a row whose part-full last waves leave this share of its time idle says so
const PLAN_WAVE_IDLE: f64 = 0.05;
// a kernel within this many dispatch floors a dispatch is bound by dispatch and barrier cost (diagnose's FLOOR_BOUND)
const PLAN_FLOOR_BOUND: f64 = 2.0;
// a dispatch whose work bound is under this many floors reads too little to reach the roofline: fuse or batch it
const PLAN_LATENCY_FLOORS: f64 = 4.0;
// a row this many times faster than its bound beats it: its declared work or unit is wrong, or a peak was measured low
const PLAN_PAST_BOUND: f64 = 1.1;
// a unit this many times a compute-bound row's own is worth naming beside it
const PLAN_FASTER: f64 = 1.2;
// fusion runs the planner lists, by time a fused dispatch would save
const FUSION_ROWS: usize = 8;
// conversion chains (`producer > convert > consumer`) and readback sites the profile prints
const CONVERSION_ROWS: usize = 8;
const READBACK_ROWS: usize = 6;

fn is_conversion(kernel: &str) -> bool {
    kernel.starts_with("convert_") || matches!(kernel, "widen_u8" | "to_u32")
}

/// Each conversion dispatch in a batch paired with its nearest non-conversion producer and consumer kernels.
pub(crate) fn conversion_chains(
    dispatches: &[(&'static str, f64)],
) -> Vec<((&'static str, &'static str, &'static str), f64)> {
    let mut chains = Vec::new();
    for (i, &(kernel, ns)) in dispatches.iter().enumerate() {
        if !is_conversion(kernel) {
            continue;
        }
        let producer = dispatches[..i]
            .iter()
            .rev()
            .find(|&&(k, _)| !is_conversion(k))
            .map_or("<start>", |&(k, _)| k);
        let consumer = dispatches[i + 1..]
            .iter()
            .find(|&&(k, _)| !is_conversion(k))
            .map_or("<end>", |&(k, _)| k);
        chains.push(((producer, kernel, consumer), ns));
    }
    chains
}

/// Marks which dispatches in a batch belong to a homogeneous self-overlapped unbarriered group (same `(kernel, shape)`
/// starting at a `waited` dispatch): their combined timestamp span is exact for all members of the group.
pub(crate) fn self_overlapped_flags(dispatches: &[(&'static str, &str, bool)]) -> Vec<bool> {
    let mut flags = vec![false; dispatches.len()];
    let mut i = 0;
    while i < dispatches.len() {
        if !dispatches[i].2 {
            i += 1;
            continue;
        }
        let mut end = i + 1;
        while end < dispatches.len() && !dispatches[end].2 {
            end += 1;
        }
        if end - i >= 2 {
            let (k0, s0, _) = dispatches[i];
            if dispatches[i + 1..end]
                .iter()
                .all(|&(k, s, _)| k == k0 && s == s0)
            {
                for flag in &mut flags[i + 1..end] {
                    *flag = true;
                }
            }
        }
        i = end;
    }
    flags
}
// an unlabelled kernel's rows split by its grid, to this prefix and the power of two at or above its workgroups
const GRID_LABEL: &str = "grid <=";
// an unlabelled kernel whose grids' times a dispatch differ past this ratio is asked for a shape label
const GRID_SPREAD: f64 = 3.0;

/// Runs of two or more consecutive dispatches, each after a barrier and within `PLAN_FLOOR_BOUND` floors, from one
/// batch's `(kernel, ns, waited)` in recorded order: each run's kernels with its GPU ns and the ns one fused dispatch
/// would save (all but its longest member).
pub(crate) fn fusion_runs(
    dispatches: &[(&'static str, f64, bool)],
    floor_ns: f64,
) -> Vec<(Vec<&'static str>, f64, f64)> {
    let mut runs = Vec::new();
    let mut run: Vec<(&'static str, f64)> = Vec::new();
    let mut close = |run: &mut Vec<(&'static str, f64)>| {
        if run.len() >= 2 {
            let ns: f64 = run.iter().map(|r| r.1).sum();
            let longest = run.iter().map(|r| r.1).fold(0.0, f64::max);
            runs.push((run.iter().map(|r| r.0).collect(), ns, ns - longest));
        }
        run.clear();
    };
    for &(kernel, ns, waited) in dispatches {
        if waited && ns < PLAN_FLOOR_BOUND * floor_ns {
            run.push((kernel, ns));
        } else {
            close(&mut run);
        }
    }
    close(&mut run);
    runs
}

/// One planner row: a kernel and shape, its GPU time, the time its roofline bound allows, and what bounds it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PlanRow {
    pub(crate) kernel: &'static str,
    pub(crate) shape: String,
    pub(crate) unit: crate::Unit,
    pub(crate) ns: f64,
    pub(crate) bound_ns: f64,
    pub(crate) limit: &'static str,
    // its unit has no measured peak, so its compute was read against f32 FMA
    pub(crate) unmeasured: bool,
    // it ran faster than its bound allows (`PLAN_PAST_BOUND`)
    pub(crate) past: bool,
    // where compute bound: a faster unit for its work, and that unit's rate
    pub(crate) faster: Option<(crate::Unit, f64)>,
    // its dispatches that did not wait on a barrier and overlapped another kernel, excluded from the rate/bound
    pub(crate) overlapped: u64,
    // its dispatches that overlapped an identical `(kernel, shape)` predecessor (included in the combined rate/bound)
    pub(crate) paired_overlapped: u64,
    // where its dispatches average fewer workgroups than the device has compute units: that average, the units, and
    // the GPU ns a dispatch in floors (near the floor, launch cost; well past it, each workgroup's own chain)
    pub(crate) small_grid: Option<(f64, u32, f64)>,
    // where it declared its traffic: that as a multiple of its useful bytes, and its rate's share of the read bandwidth
    pub(crate) traffic: Option<(f64, f64)>,
    // where its last waves run part full: the share of its time they leave idle if a part-full wave runs as long as a
    // full one (a bound: one sharing bandwidth runs faster alone), its workgroups a compute unit and their limit
    pub(crate) waves: Option<(f64, u32, &'static str)>,
}

/// The rows worth working on, most time lost first: each declared row against max(bytes / read bandwidth, host bytes /
/// host read bandwidth, flops / its unit's rate) and a floor a dispatch; an undeclared row only where it sits within
/// `PLAN_FLOOR_BOUND` floors a dispatch, its bound the floor (fuse it). A dispatch that did not wait on a barrier has a
/// marginal time, so a row is read from the dispatches that waited, its share of the bound scaled to all of its time;
/// a row none of whose dispatches waited is left out.
pub(crate) fn plan(rows: &[((&'static str, String), KernelStats)], peaks: &Peaks) -> Vec<PlanRow> {
    let mut plan: Vec<PlanRow> = rows
        .iter()
        .filter(|(_, all)| all.waited > 0)
        .filter_map(|((kernel, shape), all)| {
            let k = &all.waited_part();
            let floor = peaks.floor_ns * k.count as f64;
            let host_gbps = if peaks.host_read_gbps > 0.0 {
                peaks.host_read_gbps
            } else {
                peaks.read_gbps
            };
            let memory = (k.bytes as f64 / peaks.read_gbps).max(k.host_bytes as f64 / host_gbps);
            let measured = peaks.compute(k.unit);
            let rate = measured.unwrap_or(peaks.fma_tflops);
            let compute = 2.0 * k.macs as f64 / (rate * 1e3);
            let near_floor = k.ns < PLAN_FLOOR_BOUND * floor;
            let declared = k.bytes > 0 || k.host_bytes > 0 || k.macs > 0;
            if !declared && !near_floor {
                return None;
            }
            // a kernel far past its floors is bound by its work however small: the floor only caps the bound
            let limit = if near_floor {
                "dispatch: fuse"
            } else if memory.max(compute) < PLAN_LATENCY_FLOORS * floor {
                "latency: fuse or batch"
            } else if memory >= compute {
                "bandwidth"
            } else {
                "compute"
            };
            let bound = memory.max(compute).max(floor);
            Some(PlanRow {
                kernel,
                shape: shape.clone(),
                unit: k.unit,
                ns: all.ns,
                bound_ns: bound.min(k.ns) / k.ns * all.ns,
                overlapped: all.count.saturating_sub(all.alone_count.max(all.waited)),
                paired_overlapped: all.paired_overlapped,
                traffic: (k.traffic > 0 && k.bytes > 0).then_some((
                    k.traffic as f64 / k.bytes as f64,
                    k.traffic as f64 / k.ns / peaks.read_gbps,
                )),
                waves: all
                    .resident
                    .map(|(resident, limit)| (all.wave_idle / all.ns, resident, limit))
                    .filter(|w| w.0 >= PLAN_WAVE_IDLE),
                small_grid: {
                    let each = all.groups as f64 / all.count as f64;
                    let floors = all.ns / all.count as f64 / peaks.floor_ns.max(f64::MIN_POSITIVE);
                    (each > 0.0 && each < f64::from(peaks.compute_units)).then_some((
                        each,
                        peaks.compute_units,
                        floors,
                    ))
                },
                limit,
                unmeasured: k.macs > 0 && measured.is_none(),
                past: declared && k.ns * PLAN_PAST_BOUND < bound,
                faster: if limit == "compute" {
                    peaks.faster(k.unit, rate)
                } else {
                    None
                },
            })
        })
        .collect();
    plan.sort_by(|a, b| (b.ns - b.bound_ns).total_cmp(&(a.ns - a.bound_ns)));
    plan.truncate(PLAN_ROWS);
    plan
}

// a step's batches (count, GPU ns start to end), kernels and shapes (dispatches, GPU ns), and optional sub-phases
#[derive(Default)]
struct StepTotals {
    batches: (u64, f64),
    kernels: std::collections::HashMap<(&'static str, String), (u64, f64)>,
    phases: std::collections::BTreeMap<&'static str, (u64, f64)>,
}

/// Each kernel and shape's dispatch count, GPU time and multiply-adds since the last print.
#[derive(Default)]
pub(crate) struct Profile {
    kernels: std::collections::HashMap<(&'static str, String), KernelStats>,
    since: Option<std::time::Instant>,
    // the device's peaks, measured as the device opened, for the planner
    pub(crate) peaks: Option<Peaks>,
    // each fusion run's occurrences, GPU ns and ns saved fused, since the last print
    runs: std::collections::HashMap<Vec<&'static str>, (u64, f64, f64)>,
    // each fallback kernel and the reason its op gave: dispatches and GPU ns, since the last print
    fallbacks: std::collections::HashMap<(&'static str, String), (u64, f64)>,
    // each higher-level decline scope `(op, reason)`: dispatches and GPU ns, since the last print
    declines: std::collections::HashMap<(&'static str, String), (u64, f64)>,
    // dtype conversions keyed by `(producer, convert_kernel, consumer)`: dispatches and GPU ns
    conversions: std::collections::HashMap<(&'static str, &'static str, &'static str), (u64, f64)>,
    // per-phase GPU ns and batch count when `profile_phase` was active
    phases: std::collections::BTreeMap<&'static str, (u64, f64)>,
    pub(crate) ns_per_tick: f64,
    // whether a batch's query pool resets from the host
    host_reset: bool,
    // the batches' GPU time, start to end, and their count
    busy: (f64, u64),
    // the last batch's final timestamp, and the gaps from it to the next batch's start: a count and ns per bucket
    last_end: Option<u64>,
    idle: [(u64, f64); IDLE_BUCKETS_US.len() + 1],
    // of those gaps, the ones before a batch submitted after a read-back: a count and ns, plus per-label breakdown
    idle_after_read: (u64, f64),
    idle_after_read_by_label: std::collections::HashMap<&'static str, (u64, f64)>,
    // under PROFILE_STEPS_ENV: this profile's id, and each unwritten step's kernels and shapes (dispatches, GPU ns)
    id: u64,
    steps: std::collections::BTreeMap<u64, StepTotals>,
    // the step mark at the window's start, for its per-step figures
    window_step: Option<u64>,
    // the device's counters sampled over the run, shared by its streams' profiles
    #[cfg(feature = "bench")]
    pub(crate) context: Option<std::sync::Arc<crate::counters::ContextCounters>>,
}

impl Profile {
    pub(crate) fn new(ns_per_tick: f64, host_reset: bool) -> Self {
        let mut profile = Self::default();
        profile.ns_per_tick = ns_per_tick;
        profile.host_reset = host_reset;
        profile.id = PROFILES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        profile
    }

    // each kernel's dispatches and GPU nanoseconds since the last take or print, for a bench
    pub(crate) fn take(&mut self) -> Vec<(&'static str, u64, f64)> {
        self.since = None;
        self.kernels
            .drain()
            .map(|((name, _), k)| (name, k.count, k.ns))
            .collect()
    }

    fn add(
        &mut self,
        dispatches: &[Profiled],
        ticks: &[u64],
        after_read_back: Option<&'static str>,
        step: u64,
        phase: Option<&'static str>,
    ) {
        self.window_step.get_or_insert(current_step());
        if let Some(end) = self.last_end {
            let ns = ticks[0].saturating_sub(end) as f64 * self.ns_per_tick;
            if let Some(label) = after_read_back {
                self.idle_after_read.0 += 1;
                self.idle_after_read.1 += ns;
                let entry = self.idle_after_read_by_label.entry(label).or_default();
                entry.0 += 1;
                entry.1 += ns;
            }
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
        let span_ns = span as f64 * self.ns_per_tick;
        self.busy.0 += span_ns;
        self.busy.1 += 1;
        if let Some(phase) = phase {
            let entry = self.phases.entry(phase).or_default();
            entry.0 += 1;
            entry.1 += span_ns;
        }
        if steps_on() {
            let step_entry = self.steps.entry(step).or_default();
            step_entry.batches.0 += 1;
            step_entry.batches.1 += span_ns;
            if let Some(phase) = phase {
                let p = step_entry.phases.entry(phase).or_default();
                p.0 += dispatches.len() as u64;
                p.1 += span_ns;
            }
        }
        let resolved: Vec<(String, u64)> = dispatches
            .iter()
            .map(|d| d.shape.clone().unwrap_or_else(|| (grid_label(d.groups), 0)))
            .collect();
        let overlap_keys: Vec<(&'static str, &str, bool)> = dispatches
            .iter()
            .zip(&resolved)
            .map(|(d, (shape, _))| (d.kernel, shape.as_str(), d.waited))
            .collect();
        let self_overlapped = self_overlapped_flags(&overlap_keys);
        let mut timed_kernels = Vec::with_capacity(dispatches.len());
        for (i, d) in dispatches.iter().enumerate() {
            let (shape, macs) = resolved[i].clone();
            let ns = ticks[i + 1].saturating_sub(ticks[i]) as f64 * self.ns_per_tick;
            timed_kernels.push((d.kernel, ns));
            // a transfer's interval holds what the SMs ran around it (work the profile doesn't time), not the transfer
            #[cfg(feature = "bench")]
            if let Some(context) = &self.context
                && d.unit != crate::Unit::Transfer
            {
                let at = |tick: u64| (tick as f64 * self.ns_per_tick) as u64;
                context.note(d.kernel, &shape, at(ticks[i]), at(ticks[i + 1]));
            }
            if let Some(reason) = &d.fallback {
                let fallen = self
                    .fallbacks
                    .entry((d.kernel, reason.clone()))
                    .or_default();
                fallen.0 += 1;
                fallen.1 += ns;
            }
            if let Some((op, reason)) = &d.decline {
                let declined = self.declines.entry((*op, reason.clone())).or_default();
                declined.0 += 1;
                declined.1 += ns;
            }
            if steps_on() {
                let stepped = self
                    .steps
                    .entry(step)
                    .or_default()
                    .kernels
                    .entry((d.kernel, shape.clone()))
                    .or_default();
                stepped.0 += 1;
                stepped.1 += ns;
            }
            let paired = self_overlapped[i];
            let entry = self.kernels.entry((d.kernel, shape)).or_default();
            entry.unit = d.unit;
            entry.count += 1;
            entry.ns += ns;
            entry.macs += macs;
            entry.bytes += d.bytes;
            entry.host_bytes += d.host_bytes;
            entry.waited += u64::from(d.waited);
            entry.paired_overlapped += u64::from(paired);
            entry.host += d.host;
            entry.groups += d.groups;
            entry.traffic += d.traffic;
            if let Some(peaks) = &self.peaks
                && let Some((resident, limit)) = peaks.resident(&d.footprint)
                && d.groups > 0
                && peaks.compute_units > 0
            {
                let waves = d.groups as f64 / f64::from(resident * peaks.compute_units);
                let whole = waves.ceil();
                entry.wave_idle += ns * (whole - waves) / whole;
                entry.resident = Some((resident, limit));
            }
            if d.waited || paired {
                entry.alone_count += 1;
                let alone = &mut entry.alone;
                alone.0 += ns;
                alone.1 += macs;
                alone.2 += d.bytes;
                alone.3 += d.host_bytes;
                alone.4 += d.traffic;
            }
        }
        for (chain, ns) in conversion_chains(&timed_kernels) {
            let entry = self.conversions.entry(chain).or_default();
            entry.0 += 1;
            entry.1 += ns;
        }
        if let Some(peaks) = &self.peaks {
            let timed: Vec<_> = dispatches
                .iter()
                .enumerate()
                .map(|(i, d)| (d.kernel, timed_kernels[i].1, d.waited))
                .collect();
            for (kernels, ns, saved) in fusion_runs(&timed, peaks.floor_ns) {
                let entry = self.runs.entry(kernels).or_default();
                entry.0 += 1;
                entry.1 += ns;
                entry.2 += saved;
            }
        }
        self.write_steps_before(step);
        let since = *self.since.get_or_insert_with(std::time::Instant::now);
        if since.elapsed().as_secs() >= PROFILE_PRINT_SECS {
            self.print(since);
        }
    }

    // writes the steps before `step` (a stream's batches finish in order, so they are complete) and drops them
    fn write_steps_before(&mut self, step: u64) {
        while let Some(entry) = self.steps.first_entry()
            && *entry.key() < step
        {
            let (at, totals) = entry.remove_entry();
            write_steps_line(&step_line(at, self.id, totals));
        }
    }

    // the window since `since`, printed and reset
    fn print(&mut self, since: std::time::Instant) {
        let mut rows: Vec<_> = self.kernels.drain().collect();
        rows.sort_by(|a, b| b.1.ns.total_cmp(&a.1.ns));
        let total: f64 = rows.iter().map(|r| r.1.ns).sum();
        let dispatches: u64 = rows.iter().map(|r| r.1.count).sum();
        let barriers: u64 = rows.iter().map(|r| r.1.waited).sum();
        let host: f64 = rows.iter().map(|r| r.1.host).sum();
        let waited = BLOCKED_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64;
        let (busy, batches) = std::mem::take(&mut self.busy);
        // steps the engine marked over the window (all streams'), so totals read per step
        let steps = self
            .window_step
            .take()
            .map_or(0, |at| current_step().saturating_sub(at));
        let phases = std::mem::take(&mut self.phases);
        if steps > 0 {
            let phase_note = if phases.is_empty() {
                String::new()
            } else {
                let parts: Vec<String> = phases
                    .iter()
                    .map(|(name, (_, ns))| format!("{name} {:.1} ms", ns / 1e6 / steps as f64))
                    .collect();
                format!(" ({})", parts.join(", "))
            };
            eprintln!(
                "vulkan profile steps: {steps} marked, {:.1} ms on the GPU and {:.0} dispatches a step{phase_note}",
                total / 1e6 / steps as f64,
                dispatches as f64 / steps as f64
            );
        }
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
        let (after, after_ns) = std::mem::take(&mut self.idle_after_read);
        let after_read = if after > 0 {
            format!(
                "; {after} after a read-back, {:.1} ms ({:.0} us each): the host's turn with what it read",
                after_ns / 1e6,
                after_ns / 1e3 / after as f64
            )
        } else {
            String::new()
        };
        eprintln!(
            "  idle between batches {:.1} ms ({}){after_read}",
            idle / 1e6,
            buckets.join(", ")
        );
        for line in readback_idle_lines(std::mem::take(&mut self.idle_after_read_by_label)) {
            eprintln!("    {line}");
        }
        let (download, upload) = self
            .peaks
            .as_ref()
            .map_or((0.0, 0.0), |p| (p.download_gbps, p.upload_gbps));
        eprintln!(
            "  host transfers: read back {}, uploaded {}",
            READ_BACK.take_over(download),
            UPLOADED.take_over(upload)
        );
        eprintln!(
            "  device memory: allocated {}, freed {}, {} waits on a batch for room, {:.1} MB held at most",
            NEW_DEVICE.take(),
            FREED_DEVICE.take(),
            ROOM_WAITS.swap(0, std::sync::atomic::Ordering::Relaxed),
            {
                // a window with no allocation peaks at what it held throughout
                let held = HELD.load(std::sync::atomic::Ordering::Relaxed);
                HELD_PEAK
                    .swap(held, std::sync::atomic::Ordering::Relaxed)
                    .max(held) as f64
                    / 1e6
            }
        );
        if let Some(since) = self.since {
            let (count, bytes, largest) = unread_since(since);
            if count > 0 {
                eprintln!(
                    "  unread device memory: {:.1} MB in {count} buffers older than the window that nothing has \
                         read (largest {:.2} MB): dead weight, or read only by the host",
                    bytes as f64 / 1e6,
                    largest as f64 / 1e6
                );
            }
        }
        if let Some(line) = grid_spreads(&rows) {
            eprintln!("  {line}");
        }
        for line in fallback_lines(std::mem::take(&mut self.fallbacks), total) {
            eprintln!("  {line}");
        }
        for line in decline_lines(std::mem::take(&mut self.declines), total, steps) {
            eprintln!("  {line}");
        }
        for line in conversion_lines(std::mem::take(&mut self.conversions), total, steps) {
            eprintln!("  {line}");
        }
        if let Some(peaks) = &self.peaks {
            print_plan(&plan(&rows, peaks), total, peaks);
            let mut runs: Vec<_> = self.runs.drain().collect();
            runs.sort_by(|a, b| b.1.2.total_cmp(&a.1.2));
            for (kernels, (count, ns, saved)) in runs.into_iter().take(FUSION_ROWS) {
                eprintln!(
                    "    fuse {count:>6}x {:.1} ms, saves ~{:.1} ms: {}",
                    ns / 1e6,
                    saved / 1e6,
                    kernels.join(" > ")
                );
            }
        }
        for ((name, shape), k) in rows {
            let KernelStats {
                count,
                ns,
                waited,
                paired_overlapped,
                alone_count,
                host,
                alone,
                groups,
                ..
            } = k;
            let rate = rate_note(
                count,
                alone_count.max(waited),
                paired_overlapped,
                alone.0,
                alone.1,
            );
            eprintln!(
                "  {name:<22} {shape:<36} {count:>8} dispatches {:>9.1} ms {:>8.1} us each, {waited} waited, \
                     {:.1} us of host time since the dispatch before, {:.0} workgroups each{rate}",
                ns / 1e6,
                ns / 1e3 / count as f64,
                host / 1e3 / count as f64,
                groups as f64 / count as f64
            );
        }
        self.since = Some(std::time::Instant::now());
    }
}

// one stream's step as a JSON line: its batches, and its kernels and shapes by GPU time, most first
fn step_line(step: u64, stream: u64, totals: StepTotals) -> String {
    let mut rows: Vec<_> = totals.kernels.into_iter().collect();
    rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
    let ns: f64 = rows.iter().map(|r| r.1.1).sum();
    let count: u64 = rows.iter().map(|r| r.1.0).sum();
    let kernels: Vec<String> = rows
        .iter()
        .map(|((name, shape), (n, ns))| {
            format!("[{},{},{n},{ns:.0}]", json_string(name), json_string(shape))
        })
        .collect();
    let phase_field = if totals.phases.is_empty() {
        String::new()
    } else {
        let parts: Vec<String> = totals
            .phases
            .into_iter()
            .map(|(name, (n, ns))| format!("{}:[{n},{ns:.0}]", json_string(name)))
            .collect();
        format!(",\"phases\":{{{}}}", parts.join(","))
    };
    format!(
        "{{\"step\":{step},\"stream\":{stream},\"batches\":{},\"busy_ns\":{:.0},\"gpu_ns\":{ns:.0},\
         \"dispatches\":{count},\"kernels\":[{}]{phase_field}}}",
        totals.batches.0,
        totals.batches.1,
        kernels.join(",")
    )
}

// a run shorter than a window (a short bench) still prints what it profiled, once its stream goes
impl Drop for Profile {
    fn drop(&mut self) {
        self.write_steps_before(u64::MAX);
        if let Some(since) = self.since
            && !self.kernels.is_empty()
        {
            eprintln!("vulkan profile at exit:");
            self.print(since);
        }
    }
}

// an unlabelled dispatch's row: decode and prompt calls of one kernel run grids far apart, so they stay apart
fn grid_label(groups: u64) -> String {
    format!("{GRID_LABEL}{}", groups.max(1).next_power_of_two())
}

// unlabelled kernels whose grid rows' times a dispatch spread past GRID_SPREAD (rows split by grid, a shape label
// would say which call each is), in one line
fn grid_spreads(rows: &[((&'static str, String), KernelStats)]) -> Option<String> {
    let mut each: std::collections::BTreeMap<&str, (f64, f64, usize)> = Default::default();
    for ((name, shape), k) in rows {
        if shape.starts_with(GRID_LABEL) && k.count > 0 {
            let us = k.ns / 1e3 / k.count as f64;
            let e = each.entry(name).or_insert((f64::MAX, 0.0, 0));
            *e = (e.0.min(us), e.1.max(us), e.2 + 1);
        }
    }
    let spread: Vec<String> = each
        .into_iter()
        .filter(|(_, (lo, hi, grids))| *grids > 1 && *hi > GRID_SPREAD * lo)
        .map(|(name, (lo, hi, grids))| format!("{name} ({grids}, {lo:.1}-{hi:.1} us)"))
        .collect();
    (!spread.is_empty()).then(|| {
        format!(
            "unlabelled, rows split by grid (grids, us a dispatch); a shape label would name each: {}",
            spread.join(", ")
        )
    })
}

// the time kernels ran in place of a faster one their op turned down, most first, with the reasons it gave
fn fallback_lines(
    fallbacks: std::collections::HashMap<(&'static str, String), (u64, f64)>,
    total_ns: f64,
) -> Vec<String> {
    if fallbacks.is_empty() {
        return Vec::new();
    }
    let mut rows: Vec<_> = fallbacks.into_iter().collect();
    rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
    let ns: f64 = rows.iter().map(|r| r.1.1).sum();
    let mut lines = vec![format!(
        "fallbacks: {:.1} ms ({:.1}% of the GPU time) in kernels their ops chose over a faster one",
        ns / 1e6,
        100.0 * ns / total_ns.max(1.0)
    )];
    lines.extend(rows.into_iter().map(|((kernel, reason), (count, ns))| {
        format!("  {kernel:<22} {count:>8}x {:>8.1} ms: {reason}", ns / 1e6)
    }));
    lines
}

// dispatches recorded inside higher-level `decline_scope` regions, totalled by `(op, reason)`
fn decline_lines(
    declines: std::collections::HashMap<(&'static str, String), (u64, f64)>,
    total_ns: f64,
    steps: u64,
) -> Vec<String> {
    if declines.is_empty() {
        return Vec::new();
    }
    let mut rows: Vec<_> = declines.into_iter().collect();
    rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
    let ns: f64 = rows.iter().map(|r| r.1.1).sum();
    let count: u64 = rows.iter().map(|r| r.1.0).sum();
    let per_step = if steps > 0 {
        format!(", {:.1} dispatches/step", count as f64 / steps as f64)
    } else {
        String::new()
    };
    let mut lines = vec![format!(
        "declines: {:.1} ms ({:.1}% of the GPU time, {count} dispatches{per_step})",
        ns / 1e6,
        100.0 * ns / total_ns.max(1.0)
    )];
    lines.extend(rows.into_iter().map(|((op, reason), (count, ns))| {
        format!("  {op:<22} {count:>8}x {:>8.1} ms: {reason}", ns / 1e6)
    }));
    lines
}

// dtype conversion dispatches keyed by `producer > convert > consumer`
fn conversion_lines(
    conversions: std::collections::HashMap<(&'static str, &'static str, &'static str), (u64, f64)>,
    total_ns: f64,
    steps: u64,
) -> Vec<String> {
    if conversions.is_empty() {
        return Vec::new();
    }
    let mut rows: Vec<_> = conversions.into_iter().collect();
    rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
    let ns: f64 = rows.iter().map(|r| r.1.1).sum();
    let count: u64 = rows.iter().map(|r| r.1.0).sum();
    let per_step = if steps > 0 {
        format!(", {:.1} a step", count as f64 / steps as f64)
    } else {
        String::new()
    };
    let mut lines = vec![format!(
        "conversions: {:.1} ms ({:.1}% of the GPU time, {count} dispatches{per_step})",
        ns / 1e6,
        100.0 * ns / total_ns.max(1.0)
    )];
    lines.extend(rows.into_iter().take(CONVERSION_ROWS).map(
        |((producer, convert, consumer), (count, ns))| {
            format!(
                "  {count:>8}x {:>8.1} ms: {producer} > {convert} > {consumer}",
                ns / 1e6
            )
        },
    ));
    lines
}

// per-site breakdown of post-readback host stalls when at least one `readback_span` label was active
fn readback_idle_lines(
    by_label: std::collections::HashMap<&'static str, (u64, f64)>,
) -> Vec<String> {
    if by_label.is_empty() || (by_label.len() == 1 && by_label.contains_key("unlabelled")) {
        return Vec::new();
    }
    let mut rows: Vec<_> = by_label.into_iter().collect();
    rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
    rows.into_iter()
        .take(READBACK_ROWS)
        .map(|(label, (count, ns))| {
            format!(
                "readback {label:<24} {count:>6}x {:>7.1} ms ({:.0} us each)",
                ns / 1e6,
                ns / 1e3 / count as f64
            )
        })
        .collect()
}

// the planner's rows: what each loses against its bound, and the share of the window's GPU time that is
fn print_plan(plan: &[PlanRow], total_ns: f64, peaks: &Peaks) {
    let lost: f64 = plan.iter().map(|r| r.ns - r.bound_ns).sum();
    eprintln!(
        "  planner ({peaks}): {:.1} ms of {:.1} ms above the bounds below",
        lost / 1e6,
        total_ns / 1e6
    );
    for row in plan {
        eprintln!("    {}", plan_line(row, total_ns));
    }
}

fn plan_line(row: &PlanRow, total_ns: f64) -> String {
    let mut line = format!(
        "{:<22} {:<36} {:>8.1} ms, {:>3.0}% of its {} bound ({}), {:.1} ms lost ({:.1}% of the GPU time)",
        row.kernel,
        row.shape,
        row.ns / 1e6,
        100.0 * row.bound_ns / row.ns,
        row.limit,
        row.unit,
        (row.ns - row.bound_ns) / 1e6,
        100.0 * (row.ns - row.bound_ns) / total_ns
    );
    if row.unmeasured {
        line.push_str(&format!("; no {} peak, read against f32 FMA", row.unit));
    }
    if row.past {
        line.push_str("; FASTER THAN ITS BOUND: check its declared work and unit");
    }
    if let Some((unit, rate)) = row.faster {
        line.push_str(&format!("; {unit} peaks at {rate:.0}"));
    }
    if let Some((times, share)) = row.traffic {
        line.push_str(&format!(
            "; moves {times:.1}x its useful bytes, at {:.0}% of read bandwidth",
            100.0 * share
        ));
    }
    match row.small_grid {
        Some((each, units, floors)) if floors < PLAN_FLOOR_BOUND => line.push_str(&format!(
            "; {each:.0} workgroups a dispatch, under one a compute unit ({units}), {floors:.1} floors each: launch \
             cost, so fewer, larger dispatches"
        )),
        Some((each, units, floors)) => line.push_str(&format!(
            "; {each:.0} workgroups a dispatch, under one a compute unit ({units}), {floors:.0} floors each: past \
             launch cost, most units idle while each workgroup's chain runs; split its work over more workgroups or \
             threads (diagnose's grid probe times one workgroup alone)"
        )),
        None => {}
    }
    if let (Some((idle, resident, limit)), None) = (row.waves, row.small_grid) {
        line.push_str(&format!(
            "; part-full last waves idle up to {:.0}% of it ({resident} workgroups a compute unit, by {limit})",
            100.0 * idle
        ));
    }
    if row.overlapped > 0 {
        line.push_str(&format!(
            "; read from the dispatches that waited ({} overlapped)",
            row.overlapped
        ));
    } else if row.paired_overlapped > 0 {
        line.push_str(&format!(" ({} paired overlapped)", row.paired_overlapped));
    }
    line
}

// a row's rate from the dispatches whose times are whole (`alone`: waited dispatches plus same-kernel overlapped
// pairs whose combined timestamp span matches their combined work)
fn rate_note(count: u64, alone: u64, paired_overlapped: u64, ns: f64, macs: u64) -> String {
    if macs == 0 {
        return String::new();
    }
    if alone == 0 {
        return format!(" ({count} overlapped: marginal time, no rate)");
    }
    // two operations a multiply-add
    let rate = format!(" {:>6.1} TFLOPS", 2.0 * macs as f64 / ns / 1e3);
    if alone < count {
        format!("{rate} (of the {alone} that waited)")
    } else if paired_overlapped > 0 {
        format!("{rate} ({paired_overlapped} paired overlapped)")
    } else {
        rate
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
            stamps: Vec::new(),
            copies: Vec::new(),
            captured: None,
            recording: 0,
            parked: Vec::new(),
        })
    }

    /// Records into `capture` from here on, or for 0 into the work that is submitted.
    pub(crate) fn select(&mut self, capture: u64) {
        if self.recording == capture {
            return;
        }
        let at = self.parked.iter().position(|r| r.capture == capture);
        let mut other = self.parked.swap_remove(at.expect("a capture's recording"));
        self.swap(&mut other);
        self.parked.push(other);
    }

    fn swap(&mut self, other: &mut Recording) {
        std::mem::swap(&mut self.recording, &mut other.capture);
        std::mem::swap(&mut self.open, &mut other.open);
        std::mem::swap(&mut self.owed, &mut other.owed);
        std::mem::swap(&mut self.hazards, &mut other.hazards);
        std::mem::swap(&mut self.captured, &mut other.captured);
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
            let queries = if let Some(captured) = &self.captured {
                let timed = self.profile.is_some() && !profile_batches_only();
                // a replay's first reset waits for the replay before it, its timestamps copied out
                if timed && captured.is_empty() {
                    // SAFETY: the buffer is recording
                    unsafe {
                        device.cmd_pipeline_barrier(
                            buffer,
                            vk::PipelineStageFlags::ALL_COMMANDS,
                            vk::PipelineStageFlags::ALL_COMMANDS,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &[],
                        )
                    };
                }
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
                after_read_back: None,
                step: current_step(),
                phase: current_phase(),
                stamp: None,
                copy: None,
            });
        }
        Ok(self.open.as_mut().expect("opened above"))
    }

    /// Starts keeping what the calling thread records for replays, as `capture`: nothing it recorded before may be open
    /// or in flight, and the first captured command orders after whatever ran before the replay.
    pub(crate) fn begin_capture(&mut self, capture: u64) {
        let mut recording = Recording {
            capture,
            open: None,
            owed: Some(Owed::ALL),
            hazards: Hazards::default(),
            captured: Some(Vec::new()),
        };
        self.swap(&mut recording);
        self.parked.push(recording);
    }

    /// The batches recorded since [`Self::begin_capture`], each ended, and the thread back to submitting.
    pub(crate) fn end_capture(&mut self, device: &ash::Device) -> Result<Vec<Batch>> {
        let capture = self.recording;
        self.select(0);
        let at = self.parked.iter().position(|r| r.capture == capture);
        let ended = self.parked.swap_remove(at.expect("a capture's recording"));
        let mut captured = ended.captured.unwrap_or_default();
        if let Some(batch) = ended.open {
            // SAFETY: begun in `open` and ended once here
            unsafe { device.end_command_buffer(batch.buffer)? };
            captured.push(batch);
        }
        Ok(captured)
    }

    /// Submits a capture's command buffers in order, with `fence` and the stream's next number, holding `retained`
    /// until they finish; the open batch goes first.
    pub(crate) fn submit_replay(
        &mut self,
        device: &ash::Device,
        buffers: &[vk::CommandBuffer],
        retained: Retained,
        replayed: Vec<(vk::QueryPool, Vec<Profiled>)>,
        memory_type: &dyn Fn(u32) -> Option<u32>,
    ) -> Result<u64> {
        debug_assert!(self.open.is_none());
        let fence = match self.replay_fences.pop() {
            Some(fence) => fence,
            // SAFETY: a fence for this stream's replays, destroyed with the stream
            None => unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None)? },
        };
        let stamp = match self.profile.is_some() && profile_batches_only() {
            true => Some(match self.stamps.pop() {
                Some(stamp) => stamp,
                None => ReplayStamp::new(device, self.pool)?,
            }),
            false => None,
        };
        let copy = match replayed.is_empty() {
            true => None,
            false => {
                let len = replayed.iter().map(|(_, p)| p.len() + 1).sum::<usize>();
                let copy = match self.copies.iter().position(|c| c.len >= len) {
                    Some(at) => self.copies.swap_remove(at),
                    None => ReplayCopy::new(device, self.pool, len, memory_type)?,
                };
                copy.record(device, &replayed)?;
                Some(copy)
            }
        };
        let stamped: Vec<vk::CommandBuffer>;
        let buffers = match (&stamp, &copy) {
            (Some(stamp), _) => {
                stamped = std::iter::once(stamp.begin)
                    .chain(buffers.iter().copied())
                    .chain(std::iter::once(stamp.end))
                    .collect();
                &stamped[..]
            }
            (None, Some(copy)) => {
                stamped = buffers
                    .iter()
                    .copied()
                    .chain(std::iter::once(copy.command))
                    .collect();
                &stamped[..]
            }
            (None, None) => buffers,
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
            after_read_back: take_read_back_since_submit(),
            step: current_step(),
            phase: current_phase(),
            stamp,
            copy,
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
        close_stamp(device, &batch);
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
        batch.after_read_back = take_read_back_since_submit();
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
            let mut batch = self.in_flight.pop_front().expect("checked above");
            if let Some(stamp) = batch.stamp.take() {
                let mut ticks = [0u64; 2];
                // SAFETY: the replay finished, so both of its stamps are written
                unsafe {
                    device.get_query_pool_results(
                        stamp.pool,
                        0,
                        &mut ticks,
                        vk::QueryResultFlags::TYPE_64,
                    )?;
                }
                if let Some(profile) = profile.as_deref_mut() {
                    profile.add(&[], &ticks, batch.after_read_back, batch.step, batch.phase);
                }
                self.stamps.push(stamp);
            }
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
                profile.add(
                    &batch.profiled,
                    &ticks,
                    batch.after_read_back,
                    batch.step,
                    batch.phase,
                );
            }
            if let Some(copy) = batch.copy.take() {
                if let Some(profile) = profile.as_deref_mut() {
                    let mut at = 0;
                    for (i, (_, profiled)) in batch.replayed.iter().enumerate() {
                        let ticks = &copy.ticks(at + profiled.len() + 1)[at..];
                        profile.add(
                            profiled,
                            ticks,
                            if i == 0 { batch.after_read_back } else { None },
                            batch.step,
                            batch.phase,
                        );
                        at += profiled.len() + 1;
                    }
                }
                self.copies.push(copy);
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
            for copy in self.copies.drain(..) {
                copy.destroy(device);
            }
            for stamp in self.stamps.drain(..) {
                device.destroy_query_pool(stamp.pool, None);
            }
            device.destroy_semaphore(self.timeline, None);
            device.destroy_command_pool(self.pool, None);
        }
    }
}

// a batch's closing timestamp (query 1 of its pool) when only batches are timed
fn close_stamp(device: &ash::Device, batch: &Batch) {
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
    use super::{Hazards, KernelStats, Peaks, fusion_runs, plan, rate_note};

    // a 1 us floor: two short waited dispatches run together, a long one or one not after a barrier breaks the run, a
    // lone short dispatch makes none
    #[test]
    fn fusion_runs_are_short_waited_neighbours() {
        let d = [
            ("mul", 1500.0, true),
            ("add", 1000.0, true),
            ("matvec", 9000.0, true),
            ("norm", 500.0, true),
            ("scale", 800.0, false),
            ("rope", 1200.0, true),
            ("copy", 900.0, true),
            ("index", 700.0, true),
        ];
        assert_eq!(
            fusion_runs(&d, 1000.0),
            [
                (vec!["mul", "add"], 2500.0, 1000.0),
                (vec!["rope", "copy", "index"], 2800.0, 1600.0),
            ]
        );
    }
    use ash::vk::{self, Handle};

    // 1000 GB/s (20 over the bus), 10 TFLOPS of FMA and 40 / 80 of f16 matrices into f32 / f16, a 2 us floor: a
    // matvec reading 1 GB in 2 ms is at half its bandwidth bound, a GEMM of 1e10 multiply-adds in 2 ms at its compute
    // bound, as is a matrix GEMM four times that (with the f16 accumulator named), a read of 20 MB of host memory in
    // 1.5 ms a third over its bus bound, an FMA kernel faster than its bound is flagged, a tiny undeclared kernel sits
    // at its floor; the rest are left out
    #[test]
    fn the_planner_ranks_rows_by_time_above_their_bound() {
        let f16_into = |accumulator| crate::Unit::Matrix {
            operand: crate::Element::F16,
            accumulator,
        };
        let peaks = Peaks {
            read_gbps: 1000.0,
            host_read_gbps: 20.0,
            fma_tflops: 10.0,
            matrix: vec![
                (f16_into(crate::Element::F32), 40.0),
                (f16_into(crate::Element::F16), 80.0),
            ],
            floor_ns: 2000.0,
            compute_units: 82,
            ..Default::default()
        };
        let stats = |count: u64, ns: f64, macs: u64, bytes: u64, waited: u64| KernelStats {
            count,
            ns,
            macs,
            bytes,
            waited,
            alone: (
                ns * waited as f64 / count as f64,
                macs * waited / count,
                bytes * waited / count,
                0,
                0,
            ),
            ..Default::default()
        };
        let rows = [
            // 20 workgroups on 82 compute units
            (
                ("matvec", "m=1".to_string()),
                KernelStats {
                    groups: 20,
                    alone: (2e6, 0, 1_000_000_000, 0, 2_000_000_000),
                    ..stats(1, 2e6, 0, 1_000_000_000, 1)
                },
            ),
            (
                ("gemm", "m=64".to_string()),
                stats(1, 2e6, 10_000_000_000, 0, 1),
            ),
            (("tiny", String::new()), stats(100, 300_000.0, 0, 0, 100)),
            // undeclared and well past its floors: no bound to read it against
            (("attention", String::new()), stats(10, 5e6, 0, 0, 10)),
            // three of four overlapped: read from the one that waited, its share scaled to the row's time
            (
                ("overlapped", String::new()),
                stats(4, 1e6, 0, 1_000_000, 1),
            ),
            // declared work under its floors yet 50 floors long: too little to read at the roofline, not dispatch bound
            (("slow_small", String::new()), stats(10, 1e6, 0, 1_000, 10)),
            (
                ("mma", String::new()),
                KernelStats {
                    unit: f16_into(crate::Element::F32),
                    ..stats(1, 2e6, 40_000_000_000, 0, 1)
                },
            ),
            (
                ("host_kv", String::new()),
                KernelStats {
                    host_bytes: 20_000_000,
                    alone: (1.5e6, 0, 0, 20_000_000, 0),
                    ..stats(1, 1.5e6, 0, 0, 1)
                },
            ),
            (("past", String::new()), stats(1, 2e6, 50_000_000_000, 0, 1)),
        ];
        let plan = plan(&rows, &peaks);
        let overlapped: Vec<_> = plan.iter().map(|r| r.overlapped).collect();
        assert_eq!(overlapped, [0, 3, 0, 0, 0, 0, 0, 0]);
        let small: Vec<_> = plan.iter().map(|r| r.small_grid).collect();
        assert_eq!(small[0].map(|s| (s.0, s.1)), Some((20.0, 82)));
        assert!(
            small[0].is_some_and(|s| s.2 > super::PLAN_FLOOR_BOUND),
            "{small:?}"
        );
        assert!(small[1..].iter().all(Option::is_none));
        // twice its useful bytes in 2 ms: 1000 GB/s, all of the read bandwidth
        assert_eq!(plan[0].traffic, Some((2.0, 1.0)));
        assert!(plan[1..].iter().all(|r| r.traffic.is_none()));
        let got: Vec<_> = plan
            .iter()
            .map(|r| {
                (
                    r.kernel,
                    r.limit,
                    (r.ns - r.bound_ns).round(),
                    r.past,
                    r.faster.map(|f| f.0),
                )
            })
            .collect();
        assert_eq!(
            got,
            [
                ("matvec", "bandwidth", 1e6, false, None),
                (
                    "overlapped",
                    "latency: fuse or batch",
                    992_000.0,
                    false,
                    None
                ),
                (
                    "slow_small",
                    "latency: fuse or batch",
                    980_000.0,
                    false,
                    None
                ),
                ("host_kv", "bandwidth", 500_000.0, false, None),
                ("tiny", "dispatch: fuse", 100_000.0, false, None),
                (
                    "gemm",
                    "compute",
                    0.0,
                    false,
                    Some(f16_into(crate::Element::F16))
                ),
                (
                    "mma",
                    "compute",
                    0.0,
                    false,
                    Some(f16_into(crate::Element::F16))
                ),
                (
                    "past",
                    "compute",
                    0.0,
                    true,
                    Some(f16_into(crate::Element::F16))
                ),
            ]
        );
    }

    // a SPIR-V scan names the unit: f16 matrices into f32 sums, an int8 dot product, else f32 FMA
    #[test]
    fn a_pipeline_names_its_unit_from_its_spirv() {
        // OpTypeInt 32 1 (%1), OpTypeFloat 16 (%2), OpTypeFloat 32 (%3), OpConstant %1 %4 0 (use A), OpConstant %1 %5
        // 2 (accumulator), OpTypeCooperativeMatrixKHR %6 %2 .. use %4, OpTypeCooperativeMatrixKHR %7 %3 .. use %5
        let header = [0x0723_0203, 0x0001_0600, 0, 8, 0];
        let words = |op: u32, operands: &[u32]| {
            let mut w = vec![((operands.len() as u32 + 1) << 16) | op];
            w.extend_from_slice(operands);
            w
        };
        let mut matrix = header.to_vec();
        matrix.extend(words(21, &[1, 32, 1]));
        matrix.extend(words(22, &[2, 16]));
        matrix.extend(words(22, &[3, 32]));
        matrix.extend(words(43, &[1, 4, 0]));
        matrix.extend(words(43, &[1, 5, 2]));
        matrix.extend(words(4456, &[6, 2, 4, 4, 4, 4]));
        matrix.extend(words(4456, &[7, 3, 4, 4, 4, 5]));
        assert_eq!(
            crate::Unit::of_spirv(&matrix),
            crate::Unit::Matrix {
                operand: crate::Element::F16,
                accumulator: crate::Element::F32
            }
        );
        let mut dot = header.to_vec();
        dot.extend(words(21, &[1, 32, 1]));
        dot.extend(words(4450, &[1, 2, 3, 3]));
        assert_eq!(crate::Unit::of_spirv(&dot), crate::Unit::Dot);
        assert_eq!(crate::Unit::of_spirv(&header), crate::Unit::Fma);
    }

    // the 3090's head-512 prompt attention: 128 invocations at 255 registers and 48,784 B of shared memory hold two a
    // unit, by shared memory (registers tie); 256 workgroups on 82 units of two are 1.56 waves, the last 56% full
    #[test]
    fn workgroups_a_unit_come_from_the_tightest_limit() {
        let peaks = Peaks {
            compute_units: 82,
            residency: vec![(49152, 2), (24576, 4), (12288, 8), (3072, 16)],
            unit_threads: 1536,
            unit_registers: 65536,
            ..Default::default()
        };
        let attention = super::Footprint {
            threads: Some(128),
            registers: Some(255),
            shared: Some(48784),
        };
        assert_eq!(peaks.resident(&attention), Some((2, "shared memory")));
        let light = super::Footprint {
            threads: Some(256),
            registers: Some(32),
            shared: Some(0),
        };
        assert_eq!(peaks.resident(&light), Some((6, "invocations")));
        assert_eq!(peaks.resident(&super::Footprint::default()), None);
    }

    // a row whose last waves left 30% of its time idle says so, with its workgroups a unit; under 5%, not
    #[test]
    fn the_planner_names_part_full_waves() {
        let peaks = Peaks {
            read_gbps: 1000.0,
            fma_tflops: 10.0,
            floor_ns: 2000.0,
            ..Default::default()
        };
        let row = |idle: f64| KernelStats {
            count: 1,
            ns: 1e6,
            bytes: 100_000_000,
            waited: 1,
            alone: (1e6, 0, 100_000_000, 0, 0),
            wave_idle: idle,
            resident: Some((2, "shared memory")),
            ..Default::default()
        };
        let rows = [
            (("waves", String::new()), row(300_000.0)),
            (("whole", String::new()), row(10_000.0)),
        ];
        let plan = plan(&rows, &peaks);
        let waves: Vec<_> = plan.iter().map(|r| (r.kernel, r.waves)).collect();
        assert_eq!(
            waves,
            [("waves", Some((0.3, 2, "shared memory"))), ("whole", None)]
        );
    }

    // written once and never read: unread; read, or written again (state updated in place): read
    #[test]
    fn a_buffer_written_once_and_never_read_stays_unread() {
        let fresh = || super::Live {
            bytes: 1,
            born: std::time::Instant::now(),
            writes: 0,
            read: false,
        };
        let mut zeroed = fresh();
        zeroed.access(true);
        assert!(!zeroed.read);
        let mut state = fresh();
        state.access(true);
        state.access(true);
        assert!(state.read);
        let mut input = fresh();
        input.access(false);
        assert!(input.read);
    }

    // 1e9 multiply-adds in 1 ms: 2 TFLOPS, from the dispatches that waited; none waited, no rate
    #[test]
    fn a_rate_reads_from_the_dispatches_that_waited() {
        const MACS: u64 = 1_000_000_000;
        const NS: f64 = 1e6;
        assert_eq!(rate_note(4, 4, 0, NS, MACS), "    2.0 TFLOPS");
        assert_eq!(
            rate_note(4, 4, 2, NS, MACS),
            "    2.0 TFLOPS (2 paired overlapped)"
        );
        assert_eq!(
            rate_note(4, 1, 0, NS, MACS),
            "    2.0 TFLOPS (of the 1 that waited)"
        );
        assert_eq!(
            rate_note(4, 0, 0, 0.0, MACS),
            " (4 overlapped: marginal time, no rate)"
        );
        assert_eq!(rate_note(4, 0, 0, NS, 0), "");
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

    // an unlabelled kernel's decode and prompt grids land in their own rows; asked for a label only when their times
    // a dispatch differ widely
    #[test]
    fn unlabelled_grids_split_and_wide_spreads_ask_for_a_label() {
        assert_eq!(super::grid_label(694), format!("{}1024", super::GRID_LABEL));
        assert_eq!(
            super::grid_label(6224),
            format!("{}8192", super::GRID_LABEL)
        );
        assert_eq!(super::grid_label(0), format!("{}1", super::GRID_LABEL));
        let row = |name: &'static str, groups: u64, us: f64| {
            (
                (name, super::grid_label(groups)),
                KernelStats {
                    count: 10,
                    ns: us * 1e4,
                    ..Default::default()
                },
            )
        };
        let rows = [
            row("reduce", 694, 6.0),
            row("reduce", 6224, 37.0),
            row("norm", 64, 2.0),
            row("norm", 4096, 3.0),
        ];
        let spreads = super::grid_spreads(&rows).expect("reduce spreads");
        assert!(spreads.ends_with("reduce (2, 6.0-37.0 us)"), "{spreads}");
        assert!(super::grid_spreads(&rows[2..]).is_none());
    }

    // a step's line sums its kernels, lists them by time, and escapes what a shape label holds
    #[test]
    fn a_steps_line_totals_its_kernels_by_time() {
        let mut totals = super::StepTotals {
            batches: (3, 1500.0),
            ..Default::default()
        };
        totals
            .kernels
            .insert(("fast", "m=1".to_string()), (2, 100.0));
        totals
            .kernels
            .insert(("slow", "say \"hi\"\\".to_string()), (1, 900.0));
        let line = super::step_line(7, 2, totals);
        assert_eq!(
            line,
            r#"{"step":7,"stream":2,"batches":3,"busy_ns":1500,"gpu_ns":1000,"dispatches":3,"kernels":[["slow","say \"hi\"\\",1,900],["fast","m=1",2,100]]}"#
        );
        assert_eq!(super::json_string("a\nb"), r#""a\u000ab""#);
    }

    // fallbacks summed by kernel and reason, most time first, as a share of the window
    #[test]
    fn fallbacks_total_by_kernel_and_reason() {
        let mut fallbacks = std::collections::HashMap::new();
        fallbacks.insert(("slow", "group 16 > 8".to_string()), (4u64, 4e6));
        fallbacks.insert(("slower", "f32 cache".to_string()), (2u64, 6e6));
        let lines = super::fallback_lines(fallbacks, 100e6);
        assert_eq!(lines.len(), 3, "{lines:?}");
        assert!(
            lines[0].contains("10.0 ms (10.0% of the GPU time)"),
            "{lines:?}"
        );
        assert!(
            lines[1].contains("slower") && lines[1].ends_with("f32 cache"),
            "{lines:?}"
        );
        assert!(super::fallback_lines(Default::default(), 1.0).is_empty());
    }

    #[test]
    fn declines_and_conversions_and_readbacks_summarize_cleanly() {
        let mut declines = std::collections::HashMap::new();
        declines.insert(
            ("gdn_recurrence", "bf16 declined".to_string()),
            (10u64, 5e6),
        );
        declines.insert(("dflash", "eager context".to_string()), (2u64, 15e6));
        let lines = super::decline_lines(declines, 100e6, 2);
        assert_eq!(lines.len(), 3, "{lines:?}");
        assert!(
            lines[0]
                .contains("20.0 ms (20.0% of the GPU time, 12 dispatches, 6.0 dispatches/step)"),
            "{lines:?}"
        );
        assert!(
            lines[1].contains("dflash") && lines[1].ends_with("eager context"),
            "{lines:?}"
        );

        let chains = super::conversion_chains(&[
            ("rms_norm", 5.0),
            ("convert_bf16", 2.0),
            ("quantize_q8_1", 3.0),
            ("convert_f16", 4.0),
        ]);
        assert_eq!(
            chains,
            vec![
                (("rms_norm", "convert_bf16", "quantize_q8_1"), 2.0),
                (("quantize_q8_1", "convert_f16", "<end>"), 4.0),
            ]
        );
        let mut convs = std::collections::HashMap::new();
        for (k, ns) in chains {
            let e = convs.entry(k).or_insert((0u64, 0.0));
            e.0 += 1;
            e.1 += ns * 1e6;
        }
        let conv_lines = super::conversion_lines(convs, 60e6, 2);
        assert!(
            conv_lines[0].contains("6.0 ms (10.0% of the GPU time, 2 dispatches, 1.0 a step)"),
            "{conv_lines:?}"
        );
        assert!(
            conv_lines[1].contains("quantize_q8_1 > convert_f16 > <end>"),
            "{conv_lines:?}"
        );

        let mut rb = std::collections::HashMap::new();
        rb.insert("unlabelled", (1u64, 1e6));
        assert!(super::readback_idle_lines(rb.clone()).is_empty());
        rb.insert("dflash_topk", (4u64, 8e6));
        let rb_lines = super::readback_idle_lines(rb);
        assert_eq!(rb_lines.len(), 2);
        assert!(rb_lines[0].contains("dflash_topk"), "{rb_lines:?}");
    }

    #[test]
    fn self_overlapped_pairs_combine_into_whole_rate() {
        // gate + up of the same kernel/shape without a barrier between them are paired overlapped;
        // a heterogeneous unbarriered follower is NOT paired overlapped
        let flags = super::self_overlapped_flags(&[
            ("mul_mvq_tc_q4_k", "m=19968 n=8 k=6656", true),
            ("mul_mvq_tc_q4_k", "m=19968 n=8 k=6656", false),
            ("mul_mvq_tc_q4_k", "m=4096 n=8 k=6656", true),
            ("copy_b32", "n=1024", false),
        ]);
        assert_eq!(flags, [false, true, false, false]);
    }
}
