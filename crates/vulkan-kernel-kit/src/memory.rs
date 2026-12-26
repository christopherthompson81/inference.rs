use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use ash::vk;

use crate::{Device, Error, Result};

/// Set to `"1"` (stderr) or a file path to print a Vulkan memory diagnostic report on device drop:
/// live/idle bytes by class, phase high-water marks, room waits by stream/size, arena fragmentation, and largest
/// buffer allocation sites.
pub const MEMORY_ENV: &str = "VULKAN_KIT_MEMORY";
/// Optional cap (in MiB) on total device memory blocks the arena opens.
pub const ARENA_CAP_ENV: &str = "VULKAN_KIT_ARENA_CAP_MB";

const LARGE_ALLOC_MIN_BYTES: u64 = 4 << 20;
const LARGE_ALLOC_MAX_KEPT: usize = 12;
const BACKTRACE_FRAMES: usize = 6;

pub(crate) fn memory_report_target() -> Option<&'static std::ffi::OsStr> {
    static TARGET: std::sync::OnceLock<Option<std::ffi::OsString>> = std::sync::OnceLock::new();
    TARGET
        .get_or_init(|| std::env::var_os(MEMORY_ENV))
        .as_deref()
}

pub(crate) fn initial_arena_cap() -> u64 {
    std::env::var(ARENA_CAP_ENV)
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .map_or(u64::MAX, |mb| mb.saturating_mul(1 << 20))
}

#[derive(Clone, Debug)]
pub struct LargeAllocation {
    pub bytes: u64,
    pub pooled: bool,
    pub phase: &'static str,
    pub site: String,
}

#[derive(Default)]
pub(crate) struct MemoryDiagnostics {
    pub(crate) phase_high_water: std::collections::BTreeMap<&'static str, u64>,
    pub(crate) room_waits: HashMap<(usize, u64), u64>,
    pub(crate) large_allocs: Vec<LargeAllocation>,
}

impl MemoryDiagnostics {
    pub(crate) fn note_phase_bytes(&mut self, phase: &'static str, bytes: u64) {
        let entry = self.phase_high_water.entry(phase).or_insert(0);
        if bytes > *entry {
            *entry = bytes;
        }
    }

    pub(crate) fn note_room_wait(&mut self, stream: usize, capacity: u64) {
        *self.room_waits.entry((stream, capacity)).or_insert(0) += 1;
    }

    pub(crate) fn note_large_alloc(&mut self, bytes: u64, pooled: bool, phase: &'static str) {
        if bytes < LARGE_ALLOC_MIN_BYTES {
            return;
        }
        let min_kept = self.large_allocs.iter().map(|a| a.bytes).min().unwrap_or(0);
        if self.large_allocs.len() >= LARGE_ALLOC_MAX_KEPT && bytes <= min_kept {
            return;
        }
        let trace = std::backtrace::Backtrace::force_capture().to_string();
        let site = compact_backtrace(&trace);
        self.large_allocs.push(LargeAllocation {
            bytes,
            pooled,
            phase,
            site,
        });
        self.large_allocs
            .sort_by_key(|a| std::cmp::Reverse(a.bytes));
        self.large_allocs.truncate(LARGE_ALLOC_MAX_KEPT);
    }
}

fn compact_backtrace(raw: &str) -> String {
    let frames: Vec<&str> = raw
        .lines()
        .map(str::trim)
        .filter(|line| {
            !line.is_empty()
                && !line.starts_with("at ")
                && !line.contains("vulkan_kernel_kit::memory::")
                && !line.contains("std::backtrace::")
        })
        .take(BACKTRACE_FRAMES)
        .collect();
    if frames.is_empty() {
        "<no frames>".to_string()
    } else {
        frames.join(" <- ")
    }
}

/// Snapshot of Vulkan device memory, pool classes, arena fragmentation, room waits, and large allocation sites.
#[derive(Clone, Debug)]
pub struct MemoryReport {
    pub device_held_bytes: u64,
    pub device_free_bytes: u64,
    pub pooled_live_bytes: u64,
    pub pooled_high_water_bytes: u64,
    pub arena_cap_bytes: u64,
    pub arena: crate::arena::ArenaStats,
    pub pool_device_idle_bytes: u64,
    pub pool_host_idle_bytes: u64,
    /// `(device_local, class_bytes, count, total_bytes)` sorted by `total_bytes` descending.
    pub pool_classes: Vec<(bool, u64, usize, u64)>,
    pub phase_high_water: Vec<(&'static str, u64)>,
    /// `(stream, requested_capacity_bytes, waits)` sorted by waits descending.
    pub room_waits: Vec<(usize, u64, u64)>,
    pub large_allocs: Vec<LargeAllocation>,
}

impl std::fmt::Display for MemoryReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
        let cap = if self.arena_cap_bytes == u64::MAX {
            "uncapped".to_string()
        } else {
            format!("{:.1} MiB", mib(self.arena_cap_bytes))
        };
        writeln!(
            f,
            "vulkan memory report: device held {:.1} MiB, free {:.1} MiB, pooled live {:.1} MiB, pooled HWM {:.1} MiB, arena cap {cap}",
            mib(self.device_held_bytes),
            mib(self.device_free_bytes),
            mib(self.pooled_live_bytes),
            mib(self.pooled_high_water_bytes),
        )?;
        writeln!(
            f,
            "  arena: {} blocks, {:.1} MiB total, {:.1} MiB free across {} ranges (largest {:.1} MiB, {:.1}% fragmented)",
            self.arena.blocks,
            mib(self.arena.total_bytes),
            mib(self.arena.free_bytes),
            self.arena.free_ranges,
            mib(self.arena.largest_free),
            100.0 * self.arena.fragmentation(),
        )?;
        writeln!(
            f,
            "  pool idle: device {:.1} MiB, host {:.1} MiB ({} classes)",
            mib(self.pool_device_idle_bytes),
            mib(self.pool_host_idle_bytes),
            self.pool_classes.len(),
        )?;
        for &(local, class, count, total) in self.pool_classes.iter().take(10) {
            let where_at = if local { "dev" } else { "host" };
            writeln!(
                f,
                "    pool [{where_at}] class {:.2} MiB: {count}x ({:.1} MiB)",
                mib(class),
                mib(total)
            )?;
        }
        if !self.phase_high_water.is_empty() {
            writeln!(f, "  phase high-water marks (pooled live):")?;
            for &(phase, bytes) in &self.phase_high_water {
                writeln!(f, "    {phase:<20} {:.1} MiB", mib(bytes))?;
            }
        }
        if !self.room_waits.is_empty() {
            writeln!(f, "  waits for room:")?;
            for &(stream, size, count) in self.room_waits.iter().take(10) {
                writeln!(f, "    stream {stream}, {:.2} MiB: {count}x", mib(size))?;
            }
        }
        if !self.large_allocs.is_empty() {
            writeln!(f, "  largest allocations:")?;
            for alloc in &self.large_allocs {
                let kind = if alloc.pooled { "pooled" } else { "exact" };
                writeln!(
                    f,
                    "    {:.1} MiB [{kind}, phase={}]: {}",
                    mib(alloc.bytes),
                    alloc.phase,
                    alloc.site
                )?;
            }
        }
        Ok(())
    }
}

/// A storage binding past this reads zeros, so no buffer here is larger.
pub const MAX_BINDING_BYTES: u64 = 4 << 30;
// Buffers up to this size are pooled in classes from the smallest, powers of two up to FINE_CLASS_BYTES and eighths of
// one past it (a power of two would round a large activation up by almost as much again); larger ones are allocated
// to size and freed when dropped
const MIN_POOLED_BYTES: u64 = 256;
const FINE_CLASS_BYTES: u64 = 1 << 20;
const MAX_POOLED_BYTES: u64 = 1 << 30;
// The most idle host memory the pool holds before a dropped buffer is freed instead (on an iGPU, the model's RAM):
// a default 1024-token prompt chunk's working set (Lightning: ~4.5 GB), so it is reused rather than freed each chunk.
// Idle device memory is not capped: a prompt's working set cycles through it, and an allocation that runs out of
// device memory frees it first.
const MAX_POOL_BYTES: u64 = 6 << 30;
// Whether a device allocation has fallen back to host memory, so the fallback is reported once
static SPILLED: AtomicBool = AtomicBool::new(false);
// The device memory every buffer together leaves free, short of the device's budget: allocating to the edge of a
// discrete GPU's memory stalls its driver for seconds
const ROOM_MARGIN_BYTES: u64 = 512 << 20;
// An idle device buffer none has reused for this long is an earlier phase's size (a speech model's subsampling, then
// its encoder, then a diarizer each take their own classes): a new allocation frees it first, so the pool holds one
// phase's working set rather than the sum of every phase's
// A device allocation that misses its class takes an idle one up to this much larger (num / den): a phase's sizes
// differ from the last one's by less than that (a speech request's 96 and 112 MiB temporaries beside idle 128s)
const FIT_RATIO_NUM: u64 = 3;
const FIT_RATIO_DEN: u64 = 2;
const STALE_IDLE: std::time::Duration = std::time::Duration::from_millis(150);
// Idle device bytes the pool keeps however stale, so a model's whole working set (a prompt's, paused between
// requests) survives; past them a miss frees the stale ones, and an idle engine the rest
const STALE_KEEP_BYTES: u64 = 1 << 30;
/// The device memory a discrete GPU's long-lived buffers leave free, for activations, caches and scratch.
pub const EXACT_RESERVE_BYTES: u64 = 2 << 30;
// A host write to or read of device memory goes through staging buffers of up to this, a submit each
const STAGING_BYTES: usize = 64 << 20;

// an allocation back in the pool, and when it came back
// the bytes a write records inline (a step's small inputs): vkCmdUpdateBuffer allows 65,536, but on the 3090's driver
// (620.70) inline writes of a few KB (quantized weights' blocks) lost the device
const INLINE_WRITE_BYTES: usize = 1 << 10;

type PoolEntry = (std::time::Instant, Arc<Held>);

// the pool's classes hashed by a multiply: a few dozen keys, looked up on every allocation and free
#[derive(Default)]
struct ClassHasher(u64);

impl std::hash::Hasher for ClassHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u8(&mut self, v: u8) {
        self.write_u64(u64::from(v));
    }

    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0 ^ v)
            .wrapping_mul(CLASS_HASH_MUL)
            .rotate_left(CLASS_HASH_ROTATE);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

// a 64-bit odd constant (the golden ratio's), and a rotation that brings the multiply's high bits down
const CLASS_HASH_MUL: u64 = 0x9E37_79B9_7F4A_7C15;
const CLASS_HASH_ROTATE: u32 = 29;

type ClassMap = HashMap<(bool, u64), Vec<PoolEntry>, std::hash::BuildHasherDefault<ClassHasher>>;

/// Buffers nothing references any longer, by placement and capacity, for new ones to reuse: a Vulkan allocation costs
/// tens of microseconds, and a model step allocates hundreds of short-lived tensors.
#[derive(Default)]
pub(crate) struct BufferPool {
    // oldest first in each class
    free: ClassMap,
    // idle host bytes (capped), and idle device bytes (counted, not capped)
    bytes: u64,
    device_bytes: u64,
    // an iGPU's mapped buffers are its device memory: fitted and freed when stale as a discrete GPU's device ones are
    unified: bool,
}

// a buffer, its memory and the memory's mapping
#[derive(Clone, Copy)]
struct Allocation {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    size: u64,
    // the range of an arena block it is bound to, `range` 0 for memory of its own
    offset: u64,
    range: u64,
}

/// A pooled allocation, shared by the buffer using it, the pool while it is idle, and the batches whose commands use
/// it (they retain this, not the buffer): freed when the last of them drops it. A device buffer goes back to the pool
/// when its last user drops it, before the work recorded on it finishes, and the work recorded after takes it: the
/// stream orders every command after the ones before (a barrier follows each), as CUDA's allocator reuses a block in
/// stream order. A mapped one taken so (`Buffer::early`) is written on the stream, not in place, while batches hold it.
pub(crate) struct Held {
    // weak, so the pool's entries do not keep their context alive
    context: std::sync::Weak<Device>,
    allocation: Allocation,
    usage: Usage,
    // the capture that holds it, 0 for none: every replay uses it again, out of the stream's order with whatever took
    // it since
    captured: AtomicU64,
}

/// Which batch wrote some memory, and which streams have used it since it was handed out: the first command to use a
/// fresh buffer writes it (a tensor is immutable after its op), so a reader on another stream waits for that batch,
/// and readers never wait on each other. A buffer another stream reads must not be written again in place.
#[derive(Default)]
pub(crate) struct Usage {
    // the writing batch's stream above its number, 0 for none yet
    producer: AtomicU64,
    streams: std::sync::atomic::AtomicU32,
}

// SAFETY: the handles and mapping are only used by whoever holds the buffer the allocation backs
unsafe impl Send for Held {}
unsafe impl Sync for Held {}

// a producer packs its stream above its batch number
const USAGE_STREAM_SHIFT: u32 = 56;

impl Usage {
    /// Marks a use by stream `stream`'s batch `serial`; the batch that wrote the memory, if another did.
    pub(crate) fn note(&self, stream: usize, serial: u64) -> Option<(usize, u64)> {
        self.streams.fetch_or(1 << stream, Ordering::AcqRel);
        let packed = ((stream as u64) << USAGE_STREAM_SHIFT) | serial;
        match self
            .producer
            .compare_exchange(0, packed, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => None,
            Err(previous) => Self::unpack(previous),
        }
    }

    pub(crate) fn producer(&self) -> Option<(usize, u64)> {
        Self::unpack(self.producer.load(Ordering::Acquire))
    }

    // whether no stream but `stream` has used it
    fn only(&self, stream: usize) -> bool {
        self.streams.load(Ordering::Acquire) & !(1 << stream) == 0
    }

    // a fresh buffer's: nothing wrote it yet
    fn reset(&self) {
        self.producer.store(0, Ordering::Release);
        self.streams.store(0, Ordering::Release);
    }

    fn unpack(packed: u64) -> Option<(usize, u64)> {
        let serial = packed & ((1 << USAGE_STREAM_SHIFT) - 1);
        (serial != 0).then_some(((packed >> USAGE_STREAM_SHIFT) as usize, serial))
    }
}

impl Held {
    // whether nothing but the pool holds it: no buffer, and no batch whose commands may still run on it
    fn idle(held: &Arc<Held>) -> bool {
        Arc::strong_count(held) == 1
    }

    pub(crate) fn usage(&self) -> &Usage {
        &self.usage
    }

    // whether `stream` may take it before the work using it finishes: idle, or used by that stream alone, whose order
    // puts the new work after the old; what a capture used, only that `capture` while it records
    fn takeable(held: &Arc<Held>, stream: usize, capture: u64) -> bool {
        let captured = held.captured.load(Ordering::Acquire);
        Held::idle(held) || (held.usage.only(stream) && (captured == 0 || captured == capture))
    }

    /// Marks it held by `capture`, so the pool hands it out to other work only once the capture drops it.
    pub(crate) fn mark_captured(&self, capture: u64) {
        self.captured.store(capture, Ordering::Release);
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        // a context dropping or shut down frees (or leaks) its memory itself
        if let Some(context) = self.context.upgrade()
            && !context.is_shut()
        {
            // SAFETY: the last holder is gone, so no command still uses it
            unsafe { self.allocation.release(&context) };
        }
    }
}

impl BufferPool {
    pub(crate) fn new(unified: bool) -> Self {
        Self {
            unified,
            ..Self::default()
        }
    }

    pub(crate) fn device_bytes(&self) -> u64 {
        self.device_bytes
    }

    pub(crate) fn host_bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn class_summary(&self) -> Vec<(bool, u64, usize, u64)> {
        let mut classes: Vec<(bool, u64, usize, u64)> = self
            .free
            .iter()
            .filter(|(_, entries)| !entries.is_empty())
            .map(|(&(local, cap), entries)| (local, cap, entries.len(), cap * entries.len() as u64))
            .collect();
        classes.sort_by(|a, b| b.3.cmp(&a.3).then(b.1.cmp(&a.1)));
        classes
    }

    /// # Safety
    /// No submit may still use the buffers.
    pub(crate) unsafe fn destroy(&mut self, device: &ash::Device) {
        for (_, held) in self.free.drain().flat_map(|(_, allocations)| allocations) {
            // SAFETY: the caller's contract; the held allocation's own drop skips a dropping or shut context
            unsafe { held.allocation.free(device) };
        }
        self.bytes = 0;
        self.device_bytes = 0;
    }
}

impl Allocation {
    // frees it, and takes device memory off the context's count
    unsafe fn release(self, context: &Device) {
        if self.range != 0 {
            // SAFETY: the caller's contract
            unsafe { context.device.destroy_buffer(self.buffer, None) };
            context
                .arena
                .lock()
                .expect("vulkan arena poisoned")
                .give_back(self.memory, self.offset, self.range);
            return;
        }
        if self.ptr.is_null() {
            let held = context.device_bytes.fetch_sub(self.size, Ordering::Relaxed) - self.size;
            crate::stream::note_device_free(self.size, held);
        }
        // SAFETY: the caller's contract
        unsafe { self.free(&context.device) };
    }

    unsafe fn free(self, device: &ash::Device) {
        // SAFETY: the caller's contract that the GPU no longer uses it
        unsafe {
            device.destroy_buffer(self.buffer, None);
            // an arena's block is freed with the arena
            if self.range != 0 {
                return;
            }
            if !self.ptr.is_null() {
                device.unmap_memory(self.memory);
            }
            device.free_memory(self.memory, None);
        }
    }
}

// a buffer of `capacity` bytes bound to memory of its own, device-local or host-visible, for the caller to free
// a buffer the compute queues and the transfer queue (where there is one) both use, with no ownership transfers
fn sharing<'a>(context: &'a Device, info: vk::BufferCreateInfo<'a>) -> vk::BufferCreateInfo<'a> {
    if context.queue_families.len() > 1 {
        info.sharing_mode(vk::SharingMode::CONCURRENT)
            .queue_family_indices(&context.queue_families)
    } else {
        info.sharing_mode(vk::SharingMode::EXCLUSIVE)
    }
}

pub(crate) fn create_bound(
    context: &Device,
    capacity: u64,
    device_local: bool,
) -> Result<(vk::Buffer, vk::DeviceMemory)> {
    let device = &context.device;
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST;
    let info = sharing(
        context,
        vk::BufferCreateInfo::default().size(capacity).usage(usage),
    );
    // SAFETY: the create info outlives the call
    let buffer = unsafe { device.create_buffer(&info, None)? };
    // SAFETY: the buffer was created on this device
    let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
    let bits = requirements.memory_type_bits;
    let visible = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let memory_type = if device_local {
        context.memory_type(bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
    } else {
        context
            .memory_type(bits, visible | vk::MemoryPropertyFlags::HOST_CACHED)
            .or_else(|| context.memory_type(bits, visible))
    };
    let Some(memory_type) = memory_type else {
        // SAFETY: the buffer is unused
        unsafe { device.destroy_buffer(buffer, None) };
        return Err(Error::NoMemoryType);
    };
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(requirements.size)
        .memory_type_index(memory_type);
    // SAFETY: the allocation is bound once
    unsafe {
        let memory = match device.allocate_memory(&alloc, None) {
            Ok(memory) => memory,
            Err(err) => {
                device.destroy_buffer(buffer, None);
                return Err(err.into());
            }
        };
        if let Err(err) = device.bind_buffer_memory(buffer, memory, 0) {
            device.destroy_buffer(buffer, None);
            device.free_memory(memory, None);
            return Err(err.into());
        }
        Ok((buffer, memory))
    }
}

// the capacity a buffer of `len` bytes is allocated with
fn capacity(len: u64) -> u64 {
    if len > MAX_POOLED_BYTES {
        len
    } else if len > FINE_CLASS_BYTES {
        len.next_multiple_of(len.next_power_of_two() / 8)
    } else {
        len.next_power_of_two().max(MIN_POOLED_BYTES)
    }
}

/// Memory a kernel binds and reads from `offset`: a buffer, or an import.
pub trait Bound: std::any::Any + Send + Sync {
    fn vk_buffer(&self) -> vk::Buffer;
    fn offset(&self) -> u64;
    /// The bytes from `offset` it holds.
    fn bytes(&self) -> usize;
}

impl Bound for Buffer {
    fn vk_buffer(&self) -> vk::Buffer {
        self.buffer
    }

    fn offset(&self) -> u64 {
        0
    }

    fn bytes(&self) -> usize {
        self.len
    }
}

impl Bound for ImportedMemory {
    fn vk_buffer(&self) -> vk::Buffer {
        self.buffer
    }

    fn offset(&self) -> u64 {
        self.offset
    }

    fn bytes(&self) -> usize {
        self.len
    }
}

/// Memory a kernel reads and writes: in host RAM, mapped for the CPU as well (cached when the device offers it: an iGPU
/// reads cached host pages as fast as uncached ones), on a device that shares the host's memory; in the device's own
/// memory on a discrete one, which the host reaches through staging copies on the stream.
pub struct Buffer {
    context: Arc<Device>,
    pub buffer: vk::Buffer,
    // null for device memory
    ptr: *mut u8,
    len: usize,
    capacity: u64,
    // its allocation, which the batches using it retain: freed (or pooled) once the buffer and they have dropped it
    held: Option<Arc<Held>>,
    // whether the allocation goes back to the pool when the buffer drops, rather than being freed
    pooled: bool,
    // mapped and taken from the pool while batches recorded before it still held it: the CPU writes it on the stream
    early: AtomicBool,
}

// SAFETY: the mapping is plain memory, and the Vulkan handles are only used through the context's synchronized calls
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    /// A buffer where the device's kernels read fastest: the device's memory, or mapped host RAM on a unified device.
    pub fn new(context: &Arc<Device>, len: usize) -> Result<Self> {
        Self::placed(context, len, !context.unified, false)
    }

    /// A buffer as [`Self::new`] places it, for the CPU to write before the GPU uses it: where mapped, one no submitted
    /// work still uses, so the write lands in place.
    pub fn for_upload(context: &Arc<Device>, len: usize) -> Result<Self> {
        Self::placed(context, len, !context.unified, true)
    }

    /// A buffer in host RAM the CPU maps, wherever the device's own memory is, which no submitted work still uses (the
    /// CPU writes it in place).
    pub fn host(context: &Arc<Device>, len: usize) -> Result<Self> {
        Self::placed(context, len, false, true)
    }

    // `idle_only` keeps a mapped buffer from being taken in stream order
    fn placed(
        context: &Arc<Device>,
        len: usize,
        device_local: bool,
        idle_only: bool,
    ) -> Result<Self> {
        let _timer = crate::stream::time(crate::stream::HostPhase::Alloc);
        if len == 0 || len as u64 > MAX_BINDING_BYTES {
            return Err(Error::Invalid(format!("a buffer of {len} bytes")));
        }
        let capacity = capacity(len as u64);
        context.count_allocated(capacity);
        let stream = context.current_stream();
        let capture = context.current_capture();
        let take = || {
            context.pool.lock().expect("vulkan pool poisoned").take(
                device_local,
                capacity,
                idle_only,
                stream,
                capture,
            )
        };
        let mut pooled = take();
        if pooled.is_none() && device_local && !context.unified && capacity <= MAX_POOLED_BYTES {
            match Self::from_arena(context, len, capacity, stream, &take)? {
                Ok(made) => {
                    context.note_pooled_acquire(made.capacity);
                    return Ok(made);
                }
                Err(taken) => pooled = taken,
            }
        }
        if let Some(held) = pooled {
            let Allocation { buffer, ptr, .. } = held.allocation;
            let early = !ptr.is_null() && !Held::idle(&held);
            // a larger class's allocation goes back to its own class
            let capacity = held.allocation.size;
            held.usage.reset();
            held.captured.store(0, Ordering::Release);
            #[cfg(feature = "bench")]
            crate::record::note_buffer(buffer, capacity);
            if device_local {
                crate::stream::note_live(buffer, capacity);
            }
            context.note_pooled_acquire(capacity);
            return Ok(Self {
                context: context.clone(),
                buffer,
                ptr,
                len,
                capacity,
                held: Some(held),
                pooled: true,
                early: AtomicBool::new(early),
            });
        }
        let made = Self::allocate(context, len, capacity, device_local, true)?;
        if device_local {
            crate::stream::note_live(made.buffer, capacity);
        }
        context.note_pooled_acquire(made.capacity);
        Ok(made)
    }

    // a pool miss's device buffer, bound into the arena: a range that fits, else one the pool's idle buffers leave
    // once freed (merged with their neighbours), else a new block while the device has room for one, else one finished
    // work leaves, whose buffers may also come back to the pool for `take`; `Err` with what `take` found, or with
    // `None` when nothing is left to wait on, for a buffer of its own
    fn from_arena(
        context: &Arc<Device>,
        len: usize,
        capacity: u64,
        stream: usize,
        take: &dyn Fn() -> Option<Arc<Held>>,
    ) -> Result<std::result::Result<Self, Option<Arc<Held>>>> {
        let stale = context
            .pool
            .lock()
            .expect("vulkan pool poisoned")
            .drain_stale(std::time::Instant::now());
        drop(stale);
        let mut freed_idle = false;
        loop {
            if let Some(made) = Self::carved(context, len, capacity, freed_idle)? {
                crate::stream::note_live(made.buffer, capacity);
                return Ok(Ok(made));
            }
            if !freed_idle {
                freed_idle = true;
                let _timer = crate::stream::time(crate::stream::HostPhase::AllocFreeIdle);
                let idle = context
                    .pool
                    .lock()
                    .expect("vulkan pool poisoned")
                    .drain_idle(true);
                drop(idle);
                continue;
            }
            let waiting = crate::stream::time(crate::stream::HostPhase::AllocWait);
            if !context.try_wait_oldest()? {
                return Ok(Err(None));
            }
            drop(waiting);
            crate::stream::note_room_wait();
            context.note_room_wait_detail(stream, capacity);
            if let Some(held) = take() {
                return Ok(Err(Some(held)));
            }
            freed_idle = false;
        }
    }

    // a buffer bound to a free range of the arena, or with `grow` to a new block when none fits and the device has
    // room for one past ROOM_MARGIN_BYTES; `None` when neither
    fn carved(
        context: &Arc<Device>,
        len: usize,
        capacity: u64,
        grow: bool,
    ) -> Result<Option<Self>> {
        let _timer = crate::stream::time(crate::stream::HostPhase::AllocNew);
        let device = &context.device;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let info = sharing(
            context,
            vk::BufferCreateInfo::default().size(capacity).usage(usage),
        );
        // SAFETY: the create info outlives the call
        let buffer = unsafe { device.create_buffer(&info, None)? };
        // SAFETY: the buffer was created on this device
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
        let range = requirements
            .size
            .next_multiple_of(crate::arena::RANGE_ALIGN);
        let mut arena = context.arena.lock().expect("vulkan arena poisoned");
        let memory_type = arena.memory_type().or_else(|| {
            context.memory_type(
                requirements.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
        });
        let usable = requirements.alignment <= crate::arena::RANGE_ALIGN
            && memory_type.is_some_and(|t| requirements.memory_type_bits & (1 << t) != 0);
        let mut place = usable.then(|| arena.carve(range)).flatten();
        if place.is_none() && usable && grow {
            let block = arena.next_block(range);
            let under_cap = arena.total_bytes().saturating_add(block) <= context.arena_cap();
            if under_cap && context.device_free() >= block + ROOM_MARGIN_BYTES {
                let memory_type = memory_type.expect("a usable memory type");
                let alloc = vk::MemoryAllocateInfo::default()
                    .allocation_size(block)
                    .memory_type_index(memory_type);
                // SAFETY: the block is freed with the arena
                match unsafe { device.allocate_memory(&alloc, None) } {
                    Ok(memory) => {
                        let held = context.device_bytes.fetch_add(block, Ordering::Relaxed) + block;
                        crate::stream::note_device_allocation(block, held);
                        arena.add(memory, block, memory_type);
                        place = arena.carve(range);
                    }
                    Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) => {}
                    Err(err) => {
                        // SAFETY: the buffer is unused
                        unsafe { device.destroy_buffer(buffer, None) };
                        return Err(err.into());
                    }
                }
            }
        }
        drop(arena);
        let Some((memory, offset)) = place else {
            // SAFETY: the buffer is unused
            unsafe { device.destroy_buffer(buffer, None) };
            return Ok(None);
        };
        // SAFETY: the range is this buffer's alone until the buffer's allocation drops
        if let Err(err) = unsafe { device.bind_buffer_memory(buffer, memory, offset) } {
            // SAFETY: the buffer is unused
            unsafe { device.destroy_buffer(buffer, None) };
            context
                .arena
                .lock()
                .expect("vulkan arena poisoned")
                .give_back(memory, offset, range);
            return Err(err.into());
        }
        let held = Arc::new(Held {
            context: Arc::downgrade(context),
            allocation: Allocation {
                buffer,
                memory,
                ptr: std::ptr::null_mut(),
                size: capacity,
                offset,
                range,
            },
            usage: Usage::default(),
            captured: AtomicU64::new(0),
        });
        context.note_large_alloc(capacity, true);
        #[cfg(feature = "bench")]
        crate::record::note_buffer(buffer, capacity);
        Ok(Some(Self {
            context: context.clone(),
            buffer,
            ptr: std::ptr::null_mut(),
            len,
            capacity,
            held: Some(held),
            pooled: true,
            early: AtomicBool::new(false),
        }))
    }

    /// A buffer of `len` bytes placed as `new` places it, allocated to size and freed when dropped, for long-lived data
    /// (a network's weights), which a size class would round up by as much again. On a discrete GPU these stay
    /// in device memory while everything live there leaves [`EXACT_RESERVE_BYTES`] of it for the short-lived buffers,
    /// then go to host memory.
    pub fn exact(context: &Arc<Device>, len: usize) -> Result<Self> {
        if len == 0 || len as u64 > MAX_BINDING_BYTES {
            return Err(Error::Invalid(format!("a buffer of {len} bytes")));
        }
        // free now, as the driver counts it (the paged cache, the weights placed so far and other processes all
        // taken), plus idle pooled buffers, which an allocation frees first
        let idle = context
            .pool
            .lock()
            .expect("vulkan pool poisoned")
            .device_bytes;
        let fits = len as u64 + EXACT_RESERVE_BYTES <= context.device_free() + idle;
        Self::allocate(context, len, len as u64, !context.unified && fits, false)
    }

    /// A buffer of `len` bytes in host RAM the CPU maps, allocated to size, which the GPU reads over the bus: for what
    /// lives long and is read rarely enough to stay out of device memory.
    pub fn exact_host(context: &Arc<Device>, len: usize) -> Result<Self> {
        if len == 0 || len as u64 > MAX_BINDING_BYTES {
            return Err(Error::Invalid(format!("a buffer of {len} bytes")));
        }
        Self::allocate(context, len, len as u64, false, false)
    }

    // a fresh allocation; device memory a discrete GPU has run out of comes from the buffers finished work held (the
    // CPU records a whole forward ahead of the GPU, its dropped temporaries alive until their batch's fence) and the
    // pool's idle ones, freed, and past them from host RAM, which the GPU reads over the bus
    fn allocate(
        context: &Arc<Device>,
        len: usize,
        capacity: u64,
        device_local: bool,
        pooled: bool,
    ) -> Result<Self> {
        context.live()?;
        let out_of_memory =
            |r: &Result<Self>| matches!(r, Err(Error::Vk(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)));
        let freeing = crate::stream::time(crate::stream::HostPhase::AllocFreeIdle);
        if device_local || context.unified {
            let stale = context
                .pool
                .lock()
                .expect("vulkan pool poisoned")
                .drain_stale(std::time::Instant::now());
            drop(stale);
        }
        if device_local {
            make_room(context, capacity)?;
        }
        drop(freeing);
        let first = Self::allocate_once(context, len, capacity, device_local, pooled);
        if !device_local || !out_of_memory(&first) {
            return first;
        }
        let freeing = crate::stream::time(crate::stream::HostPhase::AllocFreeIdle);
        context.try_synchronize()?;
        let idle = context
            .pool
            .lock()
            .expect("vulkan pool poisoned")
            .drain(true);
        drop(idle);
        drop(freeing);
        let retried = Self::allocate_once(context, len, capacity, true, pooled);
        if !out_of_memory(&retried) {
            return retried;
        }
        if !SPILLED.swap(true, Ordering::Relaxed) {
            let held = context.device_bytes.load(Ordering::Relaxed) >> 20;
            eprintln!(
                "vulkan: device memory is full ({} MiB asked, {held} MiB held, {} MiB free); further buffers live in \
                 host memory, read over the bus",
                capacity >> 20,
                context.device_free() >> 20
            );
        }
        Self::allocate_once(context, len, capacity, false, pooled)
    }

    fn allocate_once(
        context: &Arc<Device>,
        len: usize,
        capacity: u64,
        device_local: bool,
        pooled: bool,
    ) -> Result<Self> {
        let _timer = crate::stream::time(crate::stream::HostPhase::AllocNew);
        let device = &context.device;
        let (buffer, memory) = create_bound(context, capacity, device_local)?;
        // SAFETY: a host-visible allocation is mapped whole for the buffer's life
        unsafe {
            let ptr = if device_local {
                std::ptr::null_mut()
            } else {
                device
                    .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?
                    .cast()
            };
            if device_local {
                let held = context.device_bytes.fetch_add(capacity, Ordering::Relaxed) + capacity;
                crate::stream::note_device_allocation(capacity, held);
            }
            // unpooled too: a batch still copying into it keeps it from being freed under the copy
            let held = Arc::new(Held {
                context: Arc::downgrade(context),
                allocation: Allocation {
                    buffer,
                    memory,
                    ptr,
                    size: capacity,
                    offset: 0,
                    range: 0,
                },
                usage: Usage::default(),
                captured: AtomicU64::new(0),
            });
            #[cfg(feature = "bench")]
            crate::record::note_buffer(buffer, capacity);
            context.note_large_alloc(capacity, pooled);
            Ok(Self {
                context: context.clone(),
                buffer,
                ptr,
                len,
                capacity,
                held: Some(held),
                pooled,
                early: AtomicBool::new(false),
            })
        }
    }

    // its allocation, held until the buffer drops
    fn held(&self) -> &Arc<Held> {
        self.held
            .as_ref()
            .expect("a live buffer holds its allocation")
    }

    /// Its memory's last use.
    pub(crate) fn usage(&self) -> &Usage {
        &self.held().usage
    }

    // waits for the batch that wrote it, whatever stream it is on
    fn wait_for_use(&self) -> Result<()> {
        match self.usage().producer() {
            Some((stream, serial)) => self.context.wait_for(stream, serial),
            None => Ok(()),
        }
    }

    // what a command using it retains: its allocation, not the buffer
    pub(crate) fn retained(self: Arc<Self>) -> crate::Retained {
        self.held().clone()
    }

    /// A buffer holding `bytes`.
    pub fn with_bytes(context: &Arc<Device>, bytes: &[u8]) -> Result<Self> {
        let mut buffer = Self::for_upload(context, bytes.len())?;
        buffer.write(0, bytes)?;
        Ok(buffer)
    }

    /// A buffer holding `values`.
    pub fn with_f32(context: &Arc<Device>, values: &[f32]) -> Result<Self> {
        Self::with_bytes(context, f32_bytes(values))
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether it lives in host RAM a discrete device reads over the bus.
    pub fn in_host_memory(&self) -> bool {
        !self.ptr.is_null() && !self.context.unified
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether the CPU maps the buffer, so its bytes are written and read in place.
    /// The device it lives on.
    pub fn device(&self) -> &Arc<Device> {
        &self.context
    }

    pub fn is_mapped(&self) -> bool {
        !self.ptr.is_null()
    }

    // whether the CPU may write the mapping in place: mapped, and no batch recorded before the buffer was taken may
    // still use it
    fn in_place(&self) -> bool {
        if self.ptr.is_null() {
            return false;
        }
        if !self.early.load(Ordering::Relaxed) {
            return true;
        }
        let free = self
            .held
            .as_ref()
            .is_none_or(|held| Arc::strong_count(held) == 1);
        if free {
            self.early.store(false, Ordering::Relaxed);
        }
        free
    }

    /// The mapping's first byte, when mapped and no earlier work may still use it; what the CPU writes there the GPU
    /// must not be using.
    pub fn mapped_ptr(&self) -> Option<std::ptr::NonNull<u8>> {
        if !self.in_place() {
            return None;
        }
        std::ptr::NonNull::new(self.ptr)
    }

    /// Writes `bytes` at `offset`: in place when mapped, which the GPU must not be using, else as a copy recorded on
    /// the stream, ordered after what is recorded before it. While the stream captures it is always recorded, so each
    /// replay writes it again.
    pub fn write(&mut self, offset: usize, bytes: &[u8]) -> Result<()> {
        // in place it would land once, and a buffer the capture reuses after would hand the next replay what that use
        // left (an iGPU's buffers are all mapped)
        self.write_as(offset, bytes, !self.context.capturing())
    }

    // `write`, in place only where `may_land` (a staging buffer's own bytes always may)
    fn write_as(&mut self, offset: usize, bytes: &[u8], may_land: bool) -> Result<()> {
        self.context.check_upload(bytes.len())?;
        self.context.written(self.buffer);
        if offset + bytes.len() > self.len {
            return Err(Error::Invalid(format!(
                "{} bytes at {offset} of a {}-byte buffer",
                bytes.len(),
                self.len
            )));
        }
        if may_land && self.in_place() {
            crate::stream::note_upload(bytes.len());
            // SAFETY: the range is in the mapping, which nothing else writes while `&mut self` is held
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr.add(offset), bytes.len())
            };
            return Ok(());
        }
        self.write_ordered(offset, bytes)
    }

    /// Writes `bytes` at `offset` as a copy recorded on the stream, never in place: ordered after the work recorded before
    /// it and before the work recorded after, so a buffer in-flight work still reads (a cache) can take it.
    pub fn write_ordered(&self, offset: usize, bytes: &[u8]) -> Result<()> {
        self.context.written(self.buffer);
        if offset + bytes.len() > self.len {
            return Err(Error::Invalid(format!(
                "{} bytes at {offset} of a {}-byte buffer",
                bytes.len(),
                self.len
            )));
        }
        // a small write rides in the command buffer itself: no staging buffer, and no submit of its own
        if bytes.len() <= INLINE_WRITE_BYTES
            && bytes.len().is_multiple_of(4)
            && offset.is_multiple_of(4)
        {
            return self.context.record(|recorder| {
                recorder.update(self.buffer, offset as u64, bytes);
                self.retain_in(recorder);
                Ok(())
            });
        }
        for (i, chunk) in bytes.chunks(STAGING_BYTES).enumerate() {
            let mut staging = Self::host(&self.context, chunk.len())?;
            staging.write_as(0, chunk, true)?;
            let at = (offset + i * STAGING_BYTES) as u64;
            let staging = Arc::new(staging);
            self.context.record(|recorder| {
                recorder.copy(staging.buffer, 0, self.buffer, at, chunk.len() as u64);
                recorder.retain(staging.clone());
                self.retain_in(recorder);
                Ok(())
            })?;
            // a large write's staging chunks go to the GPU as they are recorded, rather than all held to the next submit
            self.context.flush()?;
        }
        Ok(())
    }

    /// Writes host `bytes` into several buffers at once, as [`Self::write_ordered`] orders a write: one staging buffer
    /// holds them, and each region (destination, its byte offset, the range's offset in `bytes`, its length) lands by a
    /// copy, all recorded together.
    pub fn write_many(
        context: &Arc<Device>,
        bytes: &[u8],
        regions: &[(&Buffer, u64, u64, u64)],
    ) -> Result<()> {
        if regions.is_empty() {
            return Ok(());
        }
        for &(dst, at, from, len) in regions {
            if at + len > dst.len as u64 || from + len > bytes.len() as u64 {
                return Err(Error::Invalid(format!(
                    "{len} bytes from {from} of {} to {at} of {}",
                    bytes.len(),
                    dst.len
                )));
            }
        }
        let mut staging = Self::host(context, bytes.len())?;
        staging.write_as(0, bytes, true)?;
        let staging = Arc::new(staging);
        let copies: Vec<_> = regions
            .iter()
            .map(|&(dst, at, from, len)| (dst.buffer, at, from, len))
            .collect();
        context.record(|recorder| {
            recorder.copies(staging.buffer, &copies);
            recorder.retain(staging.clone());
            for &(dst, ..) in regions {
                dst.retain_in(recorder);
            }
            Ok(())
        })
    }

    /// Copies `len` bytes of `src` from `src_at` to `at` here, on the stream and ordered as [`Self::write_ordered`]; the
    /// batch the copy runs in, which [`Device::finished_batch`] reports on.
    pub fn copy_from(&self, at: usize, src: &Buffer, src_at: usize, len: usize) -> Result<Batch> {
        if at + len > self.len || src_at + len > src.len {
            return Err(Error::Invalid(format!(
                "{len} bytes from {src_at} of {} to {at} of {}",
                src.len, self.len
            )));
        }
        self.context.record(|recorder| {
            recorder.copy(
                src.buffer,
                src_at as u64,
                self.buffer,
                at as u64,
                len as u64,
            );
            src.retain_in(recorder);
            self.retain_in(recorder);
            Ok(Batch {
                stream: recorder.stream,
                serial: recorder.serial,
            })
        })
    }

    /// As [`Self::copy_from`] for several `(at, src_at, len)` ranges of `src`, between one pair of barriers.
    pub fn copy_ranges_from(
        &self,
        src: &Buffer,
        ranges: &[(usize, usize, usize)],
    ) -> Result<Batch> {
        if let Some(&(at, src_at, len)) = ranges
            .iter()
            .find(|&&(at, src_at, len)| at + len > self.len || src_at + len > src.len)
        {
            return Err(Error::Invalid(format!(
                "{len} bytes from {src_at} of {} to {at} of {}",
                src.len, self.len
            )));
        }
        self.context.record(|recorder| {
            let regions: Vec<_> = ranges
                .iter()
                .map(|&(at, src_at, len)| (self.buffer, at as u64, src_at as u64, len as u64))
                .collect();
            recorder.copies(src.buffer, &regions);
            src.retain_in(recorder);
            self.retain_in(recorder);
            Ok(Batch {
                stream: recorder.stream,
                serial: recorder.serial,
            })
        })
    }

    /// The mapping's bytes, read in place without waiting: for a host buffer the batch that last wrote it has finished.
    pub fn read_mapped(&self, out: &mut [u8]) -> Result<()> {
        if self.ptr.is_null() || out.len() > self.len {
            return Err(Error::Invalid(format!(
                "{} mapped bytes of a {}-byte buffer",
                out.len(),
                self.len
            )));
        }
        crate::stream::note_read(out.len());
        // SAFETY: the mapping holds `len` bytes, which the caller knows no unfinished batch writes
        unsafe { std::ptr::copy_nonoverlapping(self.ptr, out.as_mut_ptr(), out.len()) };
        Ok(())
    }

    /// Fills the buffer with copies of `word`, ordered as [`Self::write`] is.
    pub fn fill(&mut self, word: u32) -> Result<()> {
        self.context.written(self.buffer);
        if !self.context.capturing() && self.in_place() {
            let words = self.len / 4;
            // SAFETY: the mapping is page aligned and `len` bytes long, unique while `&mut self` is held
            unsafe { std::slice::from_raw_parts_mut(self.ptr.cast::<u32>(), words) }.fill(word);
            let tail = &word.to_le_bytes()[..self.len % 4];
            // SAFETY: as above
            unsafe {
                std::ptr::copy_nonoverlapping(tail.as_ptr(), self.ptr.add(words * 4), tail.len())
            };
            return Ok(());
        }
        let (buffer, size) = (self.buffer, self.capacity);
        self.context.record(|recorder| {
            recorder.fill(buffer, size, word);
            self.retain_in(recorder);
            Ok(())
        })
    }

    // its allocation kept by the batch a command using it is recorded in: dropped before the command runs, a pooled one
    // would otherwise look idle (a mapped one written in place under it), an unpooled one be freed under it
    fn retain_in(&self, recorder: &crate::Recorder<'_>) {
        recorder.retain(self.held().clone());
    }

    /// Reads the buffer's first `out.len()` bytes once the GPU has finished everything recorded so far.
    pub fn read_into(&self, out: &mut [u8]) -> Result<()> {
        let len = out.len().min(self.len);
        let out = &mut out[..len];
        if self.is_mapped() {
            self.context.synchronize()?;
            self.wait_for_use()?;
            crate::stream::note_read(len);
            // SAFETY: the range is in the mapping, which the GPU no longer writes
            unsafe { std::ptr::copy_nonoverlapping(self.ptr, out.as_mut_ptr(), len) };
            return Ok(());
        }
        for (i, chunk) in out.chunks_mut(STAGING_BYTES).enumerate() {
            let staging = Self::host(&self.context, chunk.len())?;
            let at = (i * STAGING_BYTES) as u64;
            self.context.record(|recorder| {
                recorder.copy(self.buffer, at, staging.buffer, 0, chunk.len() as u64);
                self.retain_in(recorder);
                staging.retain_in(recorder);
                Ok(())
            })?;
            staging.read_into(chunk)?;
        }
        Ok(())
    }

    /// Starts reading `len` bytes at `at` as of the commands recorded so far, without waiting for them: the copy is
    /// submitted, and [`PendingRead::finish`] waits only for it, not for what is recorded after.
    pub fn read_later(&self, at: u64, len: usize) -> Result<PendingRead> {
        let read = self.copy_later(at, len)?;
        self.context.flush()?;
        Ok(read)
    }

    /// As [`Self::read_later`], but the copy is only recorded: several reads then go out in one submit (the caller's
    /// [`Device::flush`]) before any is finished.
    pub fn copy_later(&self, at: u64, len: usize) -> Result<PendingRead> {
        let staging = Self::host(&self.context, len)?;
        self.context.record(|recorder| {
            recorder.copy(self.buffer, at, staging.buffer, 0, len as u64);
            self.retain_in(recorder);
            staging.retain_in(recorder);
            Ok(())
        })?;
        Ok(PendingRead { staging, len })
    }

    /// The buffer's bytes once the GPU has finished everything recorded so far.
    pub fn read(&self) -> Result<Vec<u8>> {
        let mut out = vec![0u8; self.len];
        self.read_into(&mut out)?;
        Ok(out)
    }

    /// The buffer's bytes as `f32`s, as [`Self::read`].
    pub fn read_f32(&self) -> Result<Vec<f32>> {
        let mut out = vec![0f32; self.len / 4];
        // SAFETY: any bytes are a valid f32
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), out.len() * 4) };
        self.read_into(bytes)?;
        Ok(out)
    }
}

/// Bytes a [`Buffer::read_later`] copies out, readable once its copy has run.
pub struct PendingRead {
    staging: Buffer,
    len: usize,
}

impl PendingRead {
    /// Waits for the copy (only it) and returns the bytes.
    pub fn finish(self) -> Result<Vec<u8>> {
        self.staging.wait_for_use()?;
        let mut out = vec![0u8; self.len];
        crate::stream::note_read(self.len);
        // SAFETY: the staging buffer is mapped and at least `len` long, and its one writer, the copy, has finished
        unsafe { std::ptr::copy_nonoverlapping(self.staging.ptr, out.as_mut_ptr(), self.len) };
        Ok(out)
    }
}

/// `values`' bytes.
pub fn f32_bytes(values: &[f32]) -> &[u8] {
    // SAFETY: an f32's bytes are initialized and u8 has no alignment
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

impl Drop for Buffer {
    // a recorded command retains the allocation it uses, so one freed here (an unpooled buffer's, no batch holding it)
    // is one nothing submitted uses; otherwise the last batch's release frees it
    fn drop(&mut self) {
        // the device is gone: its memory went with it
        if self.context.is_shut() {
            return;
        }
        let _timer = crate::stream::time(crate::stream::HostPhase::Free);
        crate::stream::note_dead(self.buffer);
        let Some(held) = self.held.take() else {
            return;
        };
        if self.pooled {
            self.context.note_pooled_release(self.capacity);
            let refused = self
                .context
                .pool
                .lock()
                .expect("vulkan pool poisoned")
                .give(self.ptr.is_null(), self.capacity, held);
            drop(refused);
        }
    }
}

impl Device {
    /// Frees the pool's idle buffers, for a user going idle for a while: on a unified-memory device all of them (host
    /// RAM held for reuse), on a discrete one the device memory past STALE_KEEP_BYTES, largest first (a large job's
    /// temporaries, GBs; an ordinary working set stays for the next job).
    pub fn release_idle(&self) {
        // another model's stream may still run (its engine releases once it is idle too), and waiting on it here would
        // stall its recording
        if self.streams() > 1 && !self.quiet() {
            return;
        }
        // the last request's batches finish first, so their temporaries are idle too
        if !self.try_synchronize().unwrap_or(false) {
            return;
        }
        let mut pool = self.pool.lock().expect("vulkan pool poisoned");
        let mut idle = pool.drain(false);
        while !self.is_unified() && pool.device_bytes > STALE_KEEP_BYTES {
            match pool.pop_largest(true) {
                Some(held) => idle.push(held),
                None => break,
            }
        }
        drop(pool);
        drop(idle);
        free_empty_blocks(self);
    }
}

// frees the arena's blocks no buffer is bound into, returning how many bytes
fn free_empty_blocks(context: &Device) -> u64 {
    let empty = context
        .arena
        .lock()
        .expect("vulkan arena poisoned")
        .take_empty();
    let mut freed = 0;
    for (memory, size) in empty {
        // SAFETY: no buffer is bound into the block
        unsafe { context.device.free_memory(memory, None) };
        let held = context.device_bytes.fetch_sub(size, Ordering::Relaxed) - size;
        crate::stream::note_device_free(size, held);
        freed += size;
    }
    freed
}

// frees idle device buffers, the largest first, until `capacity` more device memory leaves ROOM_MARGIN_BYTES free;
// once the pool is empty, the finished work's buffers come back to it first (once)
fn make_room(context: &Device, capacity: u64) -> Result<()> {
    let mut synchronized = false;
    while context.device_free() < capacity + ROOM_MARGIN_BYTES {
        let largest = context
            .pool
            .lock()
            .expect("vulkan pool poisoned")
            .pop_largest(true);
        match largest {
            Some(held) => drop(held),
            None if free_empty_blocks(context) > 0 => {}
            None if !synchronized => {
                synchronized = true;
                if !context.try_synchronize()? {
                    break;
                }
            }
            None => break,
        }
    }
    Ok(())
}

impl BufferPool {
    // the largest allocation of one placement that nothing but the pool holds, out of the pool: freed as it drops
    fn pop_largest(&mut self, device_local: bool) -> Option<Arc<Held>> {
        let (key, at) = self
            .free
            .iter()
            .filter(|(key, _)| key.0 == device_local)
            .filter_map(|(&key, entries)| {
                entries
                    .iter()
                    .rposition(|(_, held)| Held::idle(held))
                    .map(|at| (key, at))
            })
            .max_by_key(|&((_, capacity), _)| capacity)?;
        let (_, held) = self.free.get_mut(&key)?.remove(at);
        self.forget(key, 1);
        Some(held)
    }

    // idle bytes taken off the count as `n` entries of class `key` leave
    fn forget(&mut self, (local, capacity): (bool, u64), n: usize) {
        if local {
            self.device_bytes -= capacity * n as u64;
        } else {
            self.bytes -= capacity * n as u64;
        }
    }

    // past STALE_KEEP_BYTES idle, the device allocations none has taken for STALE_IDLE, out of the pool; an iGPU's
    // mapped ones past none (its idle engine frees them all anyway)
    fn drain_stale(&mut self, now: std::time::Instant) -> Vec<Arc<Held>> {
        let mut out = Vec::new();
        let (local, idle, keep) = match self.unified {
            true => (false, self.bytes, 0),
            false => (true, self.device_bytes, STALE_KEEP_BYTES),
        };
        if idle <= keep {
            return out;
        }
        let keys: Vec<_> = self
            .free
            .keys()
            .copied()
            .filter(|key| key.0 == local)
            .collect();
        for key in keys {
            let entries = self.free.get_mut(&key).expect("a listed class");
            let stale = entries
                .iter()
                .take_while(|(since, _)| now.duration_since(*since) >= STALE_IDLE)
                .count();
            out.extend(entries.drain(..stale).map(|(_, held)| held));
            self.forget(key, stale);
        }
        out
    }

    // the allocations of one placement nothing but the pool holds, out of the pool
    fn drain_idle(&mut self, device_local: bool) -> Vec<Arc<Held>> {
        let mut out = Vec::new();
        let mut gone = Vec::new();
        for (&key, entries) in self
            .free
            .iter_mut()
            .filter(|(key, _)| key.0 == device_local)
        {
            let before = entries.len();
            entries.retain(|(_, held)| {
                let idle = Held::idle(held);
                if idle {
                    out.push(held.clone());
                }
                !idle
            });
            gone.push((key, before - entries.len()));
        }
        for (key, n) in gone {
            self.forget(key, n);
        }
        out
    }

    // every allocation of one placement, out of the pool
    fn drain(&mut self, device_local: bool) -> Vec<Arc<Held>> {
        let keys: Vec<_> = self
            .free
            .keys()
            .copied()
            .filter(|key| key.0 == device_local)
            .collect();
        let mut out = Vec::new();
        for key in keys {
            let entries = self.free.remove(&key).expect("a listed class");
            self.forget(key, entries.len());
            out.extend(entries.into_iter().map(|(_, held)| held));
        }
        out
    }

    // the newest allocation of a class `stream` may take, or for device memory (an iGPU's mapped too) the smallest class
    // up to FIT_RATIO_* larger that holds one; a mapped one that no batch holds first, and with `idle_only` only such a one
    fn take(
        &mut self,
        device_local: bool,
        capacity: u64,
        idle_only: bool,
        stream: usize,
        capture: u64,
    ) -> Option<Arc<Held>> {
        if let Some(held) = self.take_class(device_local, capacity, idle_only, stream, capture) {
            return Some(held);
        }
        if !device_local && !self.unified {
            return None;
        }
        let limit = capacity / FIT_RATIO_DEN * FIT_RATIO_NUM;
        let mut larger: Vec<u64> = self
            .free
            .iter()
            .filter(|(key, entries)| {
                key.0 == device_local && key.1 > capacity && key.1 <= limit && !entries.is_empty()
            })
            .map(|(key, _)| key.1)
            .collect();
        larger.sort_unstable();
        larger
            .into_iter()
            .find_map(|c| self.take_class(device_local, c, idle_only, stream, capture))
    }

    fn take_class(
        &mut self,
        device_local: bool,
        capacity: u64,
        idle_only: bool,
        stream: usize,
        capture: u64,
    ) -> Option<Arc<Held>> {
        let key = (device_local, capacity);
        let entries = self.free.get_mut(&key)?;
        // another stream's allocation only once its work finished: taken early, the new work would wait on it
        let newest = entries
            .iter()
            .rposition(|(_, held)| Held::takeable(held, stream, capture))?;
        let at = match entries.iter().rposition(|(_, held)| Held::idle(held)) {
            _ if device_local => newest,
            Some(at) => at,
            None if idle_only => return None,
            None => newest,
        };
        let (_, held) = entries.remove(at);
        self.forget(key, 1);
        Some(held)
    }

    // keeps `held` for reuse, or hands it back (to be freed as it drops) when it is not a pooled size or the pool is
    // full
    fn give(&mut self, device_local: bool, capacity: u64, held: Arc<Held>) -> Option<Arc<Held>> {
        if capacity > MAX_POOLED_BYTES || (!device_local && self.bytes + capacity > MAX_POOL_BYTES)
        {
            return Some(held);
        }
        if device_local {
            self.device_bytes += capacity;
        } else {
            self.bytes += capacity;
        }
        self.free
            .entry((device_local, capacity))
            .or_default()
            .push((std::time::Instant::now(), held));
        None
    }
}

/// A recorded batch: a stream and its number there.
#[derive(Clone, Copy, Debug)]
pub struct Batch {
    stream: usize,
    serial: u64,
}

impl Device {
    /// Whether `batch` has finished, without waiting.
    pub fn finished_batch(&self, batch: Batch) -> bool {
        self.finished(batch.stream, batch.serial)
    }

    /// Waits for `batch`, submitting it first if it still records.
    pub fn wait_batch(&self, batch: Batch) -> Result<()> {
        self.wait_for(batch.stream, batch.serial)
    }
}

/// A host allocation the device reads in place: its range rounded out to the import alignment, bound as one buffer,
/// with `offset` the allocation's first byte within it. Every submit while it lives validates its pages (~0.8 us a MB on
/// RADV), so it suits one large buffer streamed in long submits, not many long-lived ones.
pub struct ImportedMemory {
    context: Arc<Device>,
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    pub offset: u64,
    len: usize,
}

// SAFETY: as for `Buffer`; the imported pages belong to the caller, who keeps them alive
unsafe impl Send for ImportedMemory {}
unsafe impl Sync for ImportedMemory {}

impl ImportedMemory {
    /// # Safety
    /// `bytes`, rounded out to whole pages of the import alignment, must stay mapped and unchanged for as long as the
    /// import lives; a page past either end belongs to the import too, so it must be mapped memory as well.
    pub unsafe fn new(context: &Arc<Device>, bytes: &[u8]) -> Result<Self> {
        let align = context.import_alignment;
        let start = bytes.as_ptr() as u64;
        let base = start & !(align - 1);
        let size = (start + bytes.len() as u64).next_multiple_of(align) - base;
        if bytes.is_empty() || size > MAX_BINDING_BYTES {
            return Err(Error::Invalid(format!(
                "an import of {} bytes",
                bytes.len()
            )));
        }
        let handle = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        let device = &context.device;
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle);
        let info = sharing(
            context,
            vk::BufferCreateInfo::default()
                .size(size)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER),
        )
        .push_next(&mut external);
        // SAFETY: the pages are the caller's to keep mapped (this fn's contract); the create infos outlive their calls
        unsafe {
            let buffer = device.create_buffer(&info, None)?;
            let requirements = device.get_buffer_memory_requirements(buffer);
            let mut host = vk::MemoryHostPointerPropertiesEXT::default();
            (context
                .host_memory
                .fp()
                .get_memory_host_pointer_properties_ext)(
                context.host_memory.device(),
                handle,
                base as *const _,
                &mut host,
            )
            .result()?;
            let memory_type = context
                .memory_type(
                    requirements.memory_type_bits & host.memory_type_bits,
                    vk::MemoryPropertyFlags::empty(),
                )
                .ok_or(Error::NoMemoryType)?;
            let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
                .handle_type(handle)
                .host_pointer(base as *mut _);
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(size)
                .memory_type_index(memory_type)
                .push_next(&mut import);
            let memory = device.allocate_memory(&alloc, None)?;
            device.bind_buffer_memory(buffer, memory, 0)?;
            #[cfg(feature = "bench")]
            crate::record::note_buffer(buffer, size);
            Ok(Self {
                context: context.clone(),
                buffer,
                memory,
                offset: start - base,
                len: bytes.len(),
            })
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for ImportedMemory {
    fn drop(&mut self) {
        if self.context.is_shut() {
            return;
        }
        // SAFETY: every submit is waited on, so the GPU no longer reads the pages
        unsafe {
            self.context.device.destroy_buffer(self.buffer, None);
            self.context.device.free_memory(self.memory, None);
        }
    }
}

#[cfg(all(test, feature = "device-tests"))]
mod tests {
    use super::*;

    // past one staging buffer, so a device-memory write and read take several copies
    const LEN: usize = STAGING_BYTES + 4096 + 12;

    #[test]
    fn buffers_take_writes_fills_and_reads_wherever_they_live() -> Result<()> {
        let context = match Device::new() {
            Ok(context) => context,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        let bytes: Vec<u8> = (0..LEN).map(|i| (i * 31 % 251) as u8).collect();
        for buffer in [Buffer::new(&context, LEN)?, Buffer::host(&context, LEN)?] {
            let mut buffer = buffer;
            buffer.fill(0x0302_0100)?;
            let filled = buffer.read()?;
            assert!(filled.iter().enumerate().all(|(i, &b)| b == (i % 4) as u8));
            buffer.write(5, &bytes[..LEN - 5])?;
            let got = buffer.read()?;
            assert_eq!(&got[..5], &[0, 1, 2, 3, 0]);
            assert_eq!(&got[5..], &bytes[..LEN - 5]);
        }
        assert_eq!(
            Buffer::new(&context, LEN)?.is_mapped(),
            context.is_unified()
        );
        Ok(())
    }

    // dropped buffers wait in the pool for reuse until the idle release hands them back: all of an iGPU's host RAM, a
    // discrete GPU's device memory past STALE_KEEP_BYTES
    #[test]
    fn an_idle_release_empties_the_pool() -> Result<()> {
        let context = match Device::new() {
            Ok(context) => context,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        let idle = |context: &Device| {
            let pool = context.pool.lock().expect("vulkan pool poisoned");
            pool.bytes + pool.device_bytes
        };
        context.release_idle();
        let before = idle(&context);
        drop(Buffer::new(&context, 3 << 20)?);
        assert!(idle(&context) > before);
        context.release_idle();
        if context.is_unified() {
            assert_eq!(idle(&context), 0);
            return Ok(());
        }
        // a discrete GPU keeps up to STALE_KEEP_BYTES of it, and frees what is past them
        assert_eq!(idle(&context), before + capacity(3 << 20));
        let big: Vec<_> = (0..STALE_KEEP_BYTES / (256 << 20) + 2)
            .map(|_| Buffer::new(&context, 256 << 20))
            .collect::<Result<_>>()?;
        drop(big);
        context.release_idle();
        assert!(idle(&context) <= STALE_KEEP_BYTES);
        Ok(())
    }

    // an allocation that misses, past STALE_KEEP_BYTES idle on a discrete GPU (past none on an iGPU), frees the idle
    // buffers none has reused for STALE_IDLE (an earlier phase's sizes), and keeps those just given back
    #[test]
    fn a_missed_allocation_frees_stale_idle_buffers() -> Result<()> {
        let context = match Device::new() {
            Ok(context) => context,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        context.release_idle();
        let idle = |context: &Device| {
            let pool = context.pool.lock().unwrap();
            pool.bytes + pool.device_bytes
        };
        drop(Buffer::new(&context, 3 << 20)?);
        std::thread::sleep(STALE_IDLE + std::time::Duration::from_millis(20));
        drop(Buffer::new(&context, 5 << 20)?);
        if context.is_unified() {
            assert_eq!(idle(&context), capacity(5 << 20));
            return Ok(());
        }
        // under STALE_KEEP_BYTES idle, a stale buffer stays
        assert_eq!(idle(&context), capacity(3 << 20) + capacity(5 << 20));
        context.release_idle();
        // past it, the stale classes go and the 64 MiB one just given back stays
        let big: Vec<_> = (0..STALE_KEEP_BYTES / (256 << 20) + 1)
            .map(|_| Buffer::new(&context, 256 << 20))
            .collect::<Result<_>>()?;
        drop(big);
        std::thread::sleep(STALE_IDLE + std::time::Duration::from_millis(20));
        drop(Buffer::new(&context, 64 << 20)?);
        assert_eq!(idle(&context), capacity(64 << 20));
        let _fresh = Buffer::new(&context, 7 << 20)?;
        assert_eq!(idle(&context), capacity(64 << 20));
        Ok(())
    }

    // a buffer its last user drops while a copy from it is pending is the next buffer of its size, before the copy
    // finishes (a mapped one too, written on the stream meanwhile); the stream orders that buffer's fill after the
    // copy, which still reads the old values
    #[test]
    fn a_dropped_buffer_is_reused_in_stream_order() -> Result<()> {
        let context = match Device::new() {
            Ok(context) => context,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        const BYTES: usize = 8 << 20;
        let source = Arc::new(Buffer::new(&context, BYTES)?);
        let copy = Arc::new(Buffer::new(&context, BYTES)?);
        let reused_handle = source.buffer;
        context.record(|r| {
            r.fill(source.buffer, BYTES as u64, 1);
            r.copy(source.buffer, 0, copy.buffer, 0, BYTES as u64);
            r.retain(source.clone());
            r.retain(copy.clone());
            Ok(())
        })?;
        drop(source);
        let mut next = Buffer::new(&context, BYTES)?;
        assert_eq!(
            next.buffer, reused_handle,
            "the dropped allocation is taken again"
        );
        next.fill(2)?;
        let words = |bytes: Vec<u8>| -> Vec<u32> {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
                .collect()
        };
        assert!(words(copy.read()?).iter().all(|&w| w == 1));
        assert!(words(next.read()?).iter().all(|&w| w == 2));
        Ok(())
    }

    // words of a buffer's bytes
    fn words(bytes: Vec<u8>) -> Vec<u32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect()
    }

    // streams order through the buffers they share: a copy recorded on one stream reads what another stream's still
    // open (unsubmitted) batch writes, and an unpooled buffer written on one is read on the other; a buffer another
    // stream still uses is not taken from the pool early
    #[test]
    fn streams_wait_for_each_others_writes_and_reads() -> Result<()> {
        let context = match Device::new() {
            Ok(context) => context,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        const BYTES: usize = 32 << 20;
        let (a, b) = (1, 2);
        let shared = Arc::new(Buffer::new(&context, BYTES)?);
        let copy = Arc::new(Buffer::new(&context, BYTES)?);
        {
            let _a = context.stream_scope(a);
            // a long run of fills ahead of the last, so the copy would overtake them unordered
            context.record(|r| {
                for word in 0..32 {
                    r.fill(shared.buffer, BYTES as u64, word);
                }
                r.fill(shared.buffer, BYTES as u64, 7);
                r.retain(shared.clone());
                Ok(())
            })?;
        }
        {
            let _b = context.stream_scope(b);
            context.record(|r| {
                r.copy(shared.buffer, 0, copy.buffer, 0, BYTES as u64);
                r.retain(shared.clone());
                r.retain(copy.clone());
                Ok(())
            })?;
        }
        assert!(
            words(copy.read()?).iter().all(|&w| w == 7),
            "the copy read the other stream's last fill"
        );
        let mut weight = Buffer::exact(&context, BYTES)?;
        weight.write(0, &[5u8; BYTES])?;
        let weight = Arc::new(weight);
        let read = Arc::new(Buffer::new(&context, BYTES)?);
        {
            let _b = context.stream_scope(b);
            context.record(|r| {
                r.copy(weight.buffer, 0, read.buffer, 0, BYTES as u64);
                r.retain(weight.clone());
                r.retain(read.clone());
                Ok(())
            })?;
            assert!(read.read()?.iter().all(|&v| v == 5));
        }
        if context.streams() > 1 && !context.is_unified() {
            let busy = Arc::new(Buffer::new(&context, BYTES)?);
            let handle = busy.buffer;
            {
                let _a = context.stream_scope(a);
                context.record(|r| {
                    r.fill(busy.buffer, BYTES as u64, 3);
                    r.retain(busy.clone());
                    Ok(())
                })?;
            }
            drop(busy);
            let _b = context.stream_scope(b);
            let other = Buffer::new(&context, BYTES)?;
            assert_ne!(
                other.buffer, handle,
                "another stream's pending buffer stays in the pool"
            );
        }
        context.synchronize_all()
    }

    // two threads, a stream each, recording at once over buffers of their own and one they both read: each sees its
    // own results, and neither waits forever on the other
    #[test]
    fn two_streams_record_at_once() -> Result<()> {
        let context = match Device::new() {
            Ok(context) => context,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        const BYTES: usize = 4 << 20;
        const ROUNDS: u32 = 200;
        let mut shared = Buffer::new(&context, BYTES)?;
        shared.fill(11)?;
        let shared = Arc::new(shared);
        let run = |key: usize| -> Result<()> {
            let _scope = context.stream_scope(key);
            let own = Arc::new(Buffer::new(&context, BYTES)?);
            for round in 0..ROUNDS {
                let word = key as u32 * 1000 + round;
                let scratch = Arc::new(Buffer::new(&context, BYTES)?);
                context.record(|r| {
                    r.copy(shared.buffer, 0, scratch.buffer, 0, BYTES as u64);
                    r.fill(own.buffer, BYTES as u64, word);
                    r.retain(shared.clone());
                    r.retain(scratch.clone());
                    r.retain(own.clone());
                    Ok(())
                })?;
                if round % 50 == 49 {
                    assert!(words(own.read()?).iter().all(|&w| w == word));
                    assert!(words(scratch.read()?).iter().all(|&w| w == 11));
                }
            }
            Ok(())
        };
        std::thread::scope(|s| {
            let first = s.spawn(|| run(1));
            let second = s.spawn(|| run(2));
            first.join().expect("first stream")?;
            second.join().expect("second stream")
        })?;
        context.synchronize_all()
    }

    // a buffer a capture used and the code then dropped stays out of the pool while the capture lives: each replay writes
    // it again, so stream-ordered reuse would hand later work memory a replay overwrites
    #[test]
    fn a_capture_keeps_its_buffers_from_the_pool() -> Result<()> {
        let context = match Device::new() {
            Ok(context) => context,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        const BYTES: usize = 1 << 20;
        context.begin_capture()?;
        let temporary = Arc::new(Buffer::new(&context, BYTES)?);
        context.record(|r| {
            r.fill(temporary.buffer, BYTES as u64, 7);
            r.retain(temporary.clone());
            Ok(())
        })?;
        let captured = temporary.buffer;
        drop(temporary);
        let capture = context.end_capture()?;
        let next = Buffer::new(&context, BYTES)?;
        assert_ne!(
            next.buffer, captured,
            "a live capture's buffer was handed out again"
        );
        drop(capture);
        Ok(())
    }

    // another thread's work on the stream runs while one captures there, takes nothing the capture used, and is no part
    // of its replays
    #[test]
    fn a_capture_leaves_other_threads_work_alone() -> Result<()> {
        let context = match Device::new() {
            Ok(context) => context,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        const BYTES: usize = 1 << 16;
        let filled = |word: u32| -> Result<Arc<Buffer>> {
            let buffer = Arc::new(Buffer::new(&context, BYTES)?);
            context.record(|r| {
                r.fill(buffer.buffer, BYTES as u64, word);
                r.retain(buffer.clone());
                Ok(())
            })?;
            Ok(buffer)
        };
        let all = |buffer: &Buffer, word: u32| -> Result<bool> {
            Ok(words(buffer.read()?).iter().all(|&w| w == word))
        };
        context.begin_capture()?;
        let kept = filled(7)?;
        drop(filled(8)?);
        let other = std::thread::scope(|s| {
            let other = s.spawn(|| -> Result<_> {
                context.check_upload(BYTES)?;
                let other = filled(9)?;
                assert!(all(&other, 9)?, "the other thread's work waited");
                context.begin_capture()?;
                let own = filled(10)?;
                Ok((other, own, context.end_capture()?))
            });
            other.join().expect("the other thread")
        });
        let capture = context.end_capture()?;
        let (other, own, second) = other?;
        context.replay(&capture)?;
        context.replay(&second)?;
        assert!(all(&kept, 7)? && all(&own, 10)? && all(&other, 9)?);
        Ok(())
    }

    // a constant uploaded inside a capture lands again on every replay, mapped buffer or not: landed in place once, the
    // second replay would read what the capture wrote over it after (an iGPU's reused buffers)
    #[test]
    fn a_captured_upload_lands_again_on_each_replay() -> Result<()> {
        let context = match Device::new() {
            Ok(context) => context,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        const BYTES: usize = 64;
        const CONSTANT: u8 = 7;
        let seen = Arc::new(Buffer::new(&context, BYTES)?);
        context.begin_capture()?;
        let mut constant = Buffer::host(&context, BYTES)?;
        crate::constant_uploads(|| constant.write(0, &[CONSTANT; BYTES]))?;
        let constant = Arc::new(constant);
        context.record(|r| {
            r.copy(constant.buffer, 0, seen.buffer, 0, BYTES as u64);
            r.fill(constant.buffer, BYTES as u64, 0);
            r.retain(constant.clone());
            r.retain(seen.clone());
            Ok(())
        })?;
        let capture = context.end_capture()?;
        for _ in 0..2 {
            context.replay(&capture)?;
        }
        assert_eq!(seen.read()?, vec![CONSTANT; BYTES]);
        drop(capture);
        Ok(())
    }

    // an unpooled buffer dropped while a recorded write into it has not run keeps its memory until that batch finishes
    #[test]
    fn an_unpooled_buffer_outlives_the_write_into_it() -> Result<()> {
        let context = match Device::new() {
            Ok(context) => context,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        const BYTES: usize = 256;
        let buffer = Buffer::exact(&context, BYTES)?;
        // inline, so recorded in the open batch and not submitted yet
        buffer.write_ordered(0, &[7u8; BYTES])?;
        let held = buffer.held().clone();
        drop(buffer);
        assert!(
            Arc::strong_count(&held) > 1,
            "the batch writing it holds its allocation"
        );
        context.synchronize()?;
        assert_eq!(Arc::strong_count(&held), 1);
        Ok(())
    }

    // a buffer taken in stream order, filled on the stream and dropped before the fill runs, is not an upload's once
    // the work before it finishes: the fill's batch holds it, so the upload's bytes are what it reads back
    #[test]
    fn a_pending_fill_keeps_its_buffer_from_an_upload() -> Result<()> {
        let context = match Device::new() {
            Ok(context) => context,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        const BYTES: usize = 8 << 20;
        let source = Arc::new(Buffer::new(&context, BYTES)?);
        let copy = Arc::new(Buffer::new(&context, BYTES)?);
        context.record(|r| {
            r.copy(source.buffer, 0, copy.buffer, 0, BYTES as u64);
            r.retain(source.clone());
            r.retain(copy.clone());
            Ok(())
        })?;
        context.flush()?;
        drop(source);
        let mut next = Buffer::new(&context, BYTES)?;
        next.fill(2)?;
        drop(next);
        while context.try_wait_oldest()? && Arc::strong_count(&copy) > 1 {}
        let upload = Buffer::with_bytes(&context, &[3u8; BYTES])?;
        assert!(upload.read()?.iter().all(|&b| b == 3));
        Ok(())
    }

    // an allocation that misses its class takes an idle buffer up to 1.5 times its size, which goes back to its own
    // class; past that ratio it allocates
    #[test]
    fn a_miss_takes_an_idle_buffer_a_little_larger() -> Result<()> {
        let context = match Device::new() {
            Ok(context) => context,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        context.release_idle();
        let big = Buffer::new(&context, 16 << 20)?;
        let handle = big.buffer;
        drop(big);
        let fit = Buffer::new(&context, 12 << 20)?;
        assert_eq!(fit.buffer, handle, "12 MiB takes the idle 16 MiB buffer");
        assert_eq!(fit.capacity, capacity(16 << 20));
        drop(fit);
        let small = Buffer::new(&context, 8 << 20)?;
        assert_ne!(
            small.buffer, handle,
            "past 1.5 times, an 8 MiB buffer is its own"
        );
        let pool = context.pool.lock().unwrap();
        assert_eq!(
            pool.bytes + pool.device_bytes,
            capacity(16 << 20),
            "the 16 MiB buffer went back to its class"
        );
        Ok(())
    }

    // device memory is counted while a buffer lives and while the pool holds it, and released largest first
    #[test]
    fn device_bytes_follow_buffers_through_the_pool() -> Result<()> {
        let context = match Device::new() {
            Ok(context) => context,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        let base = context.device_bytes.load(Ordering::Relaxed);
        let sizes = [3 << 20, 40 << 20, 5 << 20];
        let buffers: Vec<_> = sizes
            .iter()
            .map(|&len| Buffer::new(&context, len))
            .collect::<Result<_>>()?;
        if context.is_unified() {
            drop(buffers);
            assert_eq!(context.device_bytes.load(Ordering::Relaxed), base);
            return Ok(());
        }
        let block = crate::arena::FIRST_BLOCK_BYTES * (1 + crate::arena::BLOCK_GROWTH);
        let ranges = || context.arena.lock().unwrap().free_bytes();
        let held: u64 = sizes.iter().map(|&len| capacity(len as u64)).sum();
        // the first block holds the two small ones, the next one the large
        assert_eq!(context.device_bytes.load(Ordering::Relaxed), base + block);
        assert_eq!(ranges(), block - held);
        drop(buffers);
        let largest = context.pool.lock().unwrap().pop_largest(true).unwrap();
        assert_eq!(largest.allocation.size, capacity(40 << 20));
        // the pool's was the last hold: its range goes back to the block, which stays
        drop(largest);
        assert_eq!(ranges(), block - held + capacity(40 << 20));
        assert_eq!(context.device_bytes.load(Ordering::Relaxed), base + block);
        drop(context.pool.lock().unwrap().drain(true));
        assert_eq!(free_empty_blocks(&context), block);
        assert_eq!(context.device_bytes.load(Ordering::Relaxed), base);
        Ok(())
    }

    #[test]
    fn idle_neighbours_serve_a_larger_buffer_without_a_new_block() -> Result<()> {
        let context = match Device::new() {
            Ok(context) => context,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        if context.is_unified() {
            return Ok(());
        }
        let half = crate::arena::FIRST_BLOCK_BYTES as usize / 4;
        let base = context.device_bytes.load(Ordering::Relaxed);
        let first = Buffer::new(&context, half)?;
        let second = Buffer::new(&context, half)?;
        let rest = Buffer::new(&context, 2 * half)?;
        assert_eq!(
            context.device_bytes.load(Ordering::Relaxed),
            base + crate::arena::FIRST_BLOCK_BYTES
        );
        drop(first);
        drop(second);
        // no class holds one this size, so the two idle ones are freed and their merged range taken
        let joined = Buffer::new(&context, 2 * half)?;
        assert_eq!(
            context.device_bytes.load(Ordering::Relaxed),
            base + crate::arena::FIRST_BLOCK_BYTES
        );
        drop((joined, rest));
        Ok(())
    }

    #[test]
    fn memory_report_tracks_high_water_and_arena_cap() -> Result<()> {
        let context = match Device::new() {
            Ok(context) => context,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        if context.is_unified() {
            return Ok(());
        }
        // cap the arena to one block so a second block cannot open
        context.set_arena_cap(crate::arena::FIRST_BLOCK_BYTES);
        assert_eq!(context.arena_cap(), crate::arena::FIRST_BLOCK_BYTES);
        let a = Buffer::new(&context, 16 << 20)?;
        let b = Buffer::new(&context, 16 << 20)?;
        assert!(context.activation_high_water_bytes() >= 32 << 20);
        assert!(context.arena_bytes() <= crate::arena::FIRST_BLOCK_BYTES);
        let report = context.memory_report();
        assert!(report.pooled_live_bytes >= 32 << 20);
        assert!(report.pooled_high_water_bytes >= 32 << 20);
        let text = report.to_string();
        assert!(text.contains("vulkan memory report:"), "{text}");
        assert!(text.contains("arena:"), "{text}");
        drop((a, b));
        assert_eq!(context.memory_report().pooled_live_bytes, 0);
        Ok(())
    }

    // the copy engine's device-to-device rate, the ceiling a kernel's reads and writes are measured against
    #[test]
    #[ignore = "benchmark"]
    fn copy_bandwidth() -> Result<()> {
        let context = Device::new()?;
        const LEN: usize = 256 << 20;
        let (a, b) = (
            Arc::new(Buffer::new(&context, LEN)?),
            Arc::new(Buffer::new(&context, LEN)?),
        );
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            context.record(|r| {
                for _ in 0..20 {
                    r.copy(a.buffer, 0, b.buffer, 0, LEN as u64);
                }
                Ok(())
            })?;
            context.synchronize()?;
            eprintln!(
                "copy: {:.0} GB/s",
                20.0 * 2.0 * LEN as f64 / t0.elapsed().as_secs_f64() / 1e9
            );
        }
        Ok(())
    }
}
