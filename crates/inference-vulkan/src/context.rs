use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;

use crate::kernels::Kernels;
use crate::memory::BufferPool;
use crate::stream::{
    BYTES_PER_SUBMIT, DISPATCHES_PER_SUBMIT, IDLE_CHECK_STRIDE, Retained, Stream, WORK_PER_SUBMIT,
};
use crate::{Error, Result};

// queues a discrete GPU's streams take: stream 0 for loads and whatever runs unscoped, the rest shared out to the
// models that ask for their own (`Context::stream_scope`); an iGPU keeps one
const MAX_STREAMS: usize = 4;

thread_local! {
    // the stream this thread records on, set by a `StreamScope`
    static CURRENT_STREAM: Cell<usize> = const { Cell::new(0) };
}

/// Records this thread's work on the stream [`Context::stream_scope`] chose, until it drops.
pub struct StreamScope {
    previous: usize,
}

impl Drop for StreamScope {
    fn drop(&mut self) {
        CURRENT_STREAM.with(|current| current.set(self.previous));
    }
}

impl Lane {
    fn new(stream: Stream) -> Self {
        Self {
            timeline: stream.timeline,
            stream: Mutex::new(stream),
            submitted: AtomicU64::new(0),
            completed: AtomicU64::new(0),
            flush_requested: AtomicBool::new(false),
            allocated: AtomicU64::new(0),
            flushed_at: AtomicU64::new(0),
            released: Mutex::new(Vec::new()),
            has_released: AtomicBool::new(false),
            block_counters: Mutex::new(None),
            capturing: AtomicBool::new(false),
        }
    }
}

// a stream, and what other streams read of it without its lock
struct Lane {
    stream: Mutex<Stream>,
    timeline: vk::Semaphore,
    submitted: AtomicU64,
    // a batch number known finished, at least
    completed: AtomicU64,
    // another stream waits on the open batch: whoever holds the stream next submits it
    flush_requested: AtomicBool,
    // buffer bytes handed out while it recorded, and the count at its last submit
    allocated: AtomicU64,
    flushed_at: AtomicU64,
    // command buffers and fences dropped captures gave back, which the stream takes back while it holds its lock
    released: Mutex<Vec<(vk::CommandBuffer, vk::Fence)>>,
    // whether `released` may hold any, so a record skips its lock while it is empty (nearly always)
    has_released: AtomicBool,
    // fused matvecs' per-block counters (back to zero after each dispatch), made and zeroed on first use
    block_counters: Mutex<Option<(vk::Buffer, vk::DeviceMemory)>>,
    // a capture records: host data uploaded now would replay stale
    capturing: AtomicBool,
}

const REQUIRED_EXTENSIONS: [&CStr; 3] = [
    ash::ext::external_memory_host::NAME,
    ash::khr::push_descriptor::NAME,
    ash::khr::shader_integer_dot_product::NAME,
];

/// One Vulkan device and its compute queues, a stream each, with the kernels' pipelines built on it. Work on one
/// stream runs in order; a batch that reads a buffer another stream's unfinished batch wrote waits for that batch
/// (`memory::Usage`), so streams share what one of them wrote, as a model's weights uploaded before it runs. Two
/// streams' open batches each reading what the other wrote would wait on each other: streams are for models that
/// exchange nothing else.
pub struct Context {
    _entry: ash::Entry,
    instance: ash::Instance,
    pub(crate) device: ash::Device,
    pub(crate) host_memory: ash::ext::external_memory_host::Device,
    pub(crate) push_descriptor: ash::khr::push_descriptor::Device,
    pub(crate) memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub(crate) import_alignment: u64,
    // the device's memory is the host's, so buffers live in mapped host RAM
    pub(crate) unified: bool,
    // where the device's free memory is asked for: its physical device, and whether it reports a live budget
    // (VK_EXT_memory_budget), else its device-local heap's size, less what the context holds
    physical: vk::PhysicalDevice,
    has_budget: bool,
    heap_size: u64,
    // device-local bytes every live and pooled buffer holds
    pub(crate) device_bytes: std::sync::atomic::AtomicU64,
    name: String,
    lanes: Vec<Lane>,
    // the lane on a transfer-only queue (the copy engines), last of `lanes`, where the device has one
    transfer_lane: Option<usize>,
    // the queue families buffers are shared by: the compute family, and the transfer lane's
    pub(crate) queue_families: Vec<u32>,
    // the stream each scoped key records on, and the next to hand out
    assigned: Mutex<HashMap<usize, usize>>,
    next_stream: AtomicUsize,
    pub(crate) pool: Mutex<BufferPool>,
    pub(crate) kernels: Kernels,
    // the matrix-core kernels, on a device that has them
    pub(crate) coop: Option<crate::kernels::CoopKernels>,
    // the prompt matmuls take them too (prompt attention always does)
    coop_matmuls: bool,
    // labels each dispatch records, under LABELS_ENV
    pub(crate) labels: Option<ash::ext::debug_utils::Device>,
    // decode activations already quantized, until something writes their buffer or their blocks'
    quantized: Mutex<Vec<Quantized>>,
    // set by `shut_down`: the device is gone, so what drops after leaks and what records fails
    pub(crate) shut: std::sync::atomic::AtomicBool,
}

/// A decode activation's int8 blocks (quantize_q8_1's, at `s_off` in `blocks`) for `values` contiguous floats of `x`
/// from `x_off`: the same blocks whatever rows they make, rows being whole blocks; both buffers held, so the pool
/// cannot hand either out again while it is cached.
pub(crate) struct Quantized {
    x: Arc<crate::Buffer>,
    x_off: usize,
    values: usize,
    pub(crate) blocks: Arc<crate::Buffer>,
    pub(crate) s_off: usize,
}

/// The 32-value blocks a fused matvec's counters cover: a decode activation's at most.
pub(crate) const BLOCK_COUNTERS: usize =
    crate::kernels::FUSED_Q8_MAX / crate::kernels::BLOCK_VALUES;
// decode activations the cache keeps (a layer's input serves at most a few matvecs)
const QUANTIZED_KEPT: usize = 4;

/// Appends commands to the stream's open command buffer; see [`Context::record`]. Each dispatch is ordered after the
/// ones before it.
pub struct Recorder<'a> {
    pub(crate) context: &'a Context,
    pub(crate) buffer: vk::CommandBuffer,
    // the stream and the number of the batch it records into
    pub(crate) stream: usize,
    // the stream is the transfer queue's, whose barriers name transfer stages alone
    transfer_only: bool,
    pub(crate) serial: u64,
    waits: RefCell<Vec<(usize, u64)>>,
    retained: RefCell<Vec<Retained>>,
    pub(crate) dispatches: Cell<usize>,
    pub(crate) work: Cell<u64>,
    queries: Option<vk::QueryPool>,
    profiled: RefCell<Vec<crate::stream::Profiled>>,
    // the shape and multiply-adds the next profiled dispatch reports, set by its op
    shape: RefCell<Option<(String, u64)>>,
    // whether a barrier went in since the last profiled dispatch: the next one waited on the ones before
    barriered: Cell<bool>,
    // the barrier the commands so far owe the next one
    owed: Cell<Option<crate::stream::Owed>>,
    hazards: RefCell<crate::stream::Hazards>,
}

impl Context {
    /// The preferred device ([`devices`]' first) that takes compute work and imports host memory.
    pub fn new() -> Result<Arc<Self>> {
        Self::with_matrix_cores(MatrixCores::Default)
    }

    /// [`Self::new`], with prompt matmuls on the device's matrix cores (VK_KHR_cooperative_matrix) where `mode` allows
    /// and the device has them.
    pub fn with_matrix_cores(mode: MatrixCores) -> Result<Arc<Self>> {
        Self::open(0, mode)
    }

    /// [`Self::with_matrix_cores`] on [`devices`]' `ordinal`th device.
    pub fn open(ordinal: usize, mode: MatrixCores) -> Result<Arc<Self>> {
        let labels = std::env::var_os(crate::stream::LABELS_ENV).is_some();
        let (entry, instance) = open_instance(labels)?;
        // a clone of the loader kept here: a failed context drops its own, and the instance is destroyed through it
        match Self::with_instance(entry.clone(), instance.clone(), ordinal, mode) {
            Ok(context) => Ok(context),
            Err(err) => {
                // SAFETY: nothing was created from the instance that is still alive
                unsafe { instance.destroy_instance(None) };
                Err(err)
            }
        }
    }

    fn with_instance(
        entry: ash::Entry,
        instance: ash::Instance,
        ordinal: usize,
        matrix_cores: MatrixCores,
    ) -> Result<Arc<Self>> {
        let eligible = eligible(&instance)?;
        let count = eligible.len();
        let Some(&Eligible {
            physical, family, ..
        }) = eligible.get(ordinal)
        else {
            return Err(match count {
                0 => Error::NoDevice,
                _ => Error::Invalid(format!(
                    "no Vulkan device {ordinal}: this machine has {count} (vulkan:0 to vulkan:{})",
                    count - 1
                )),
            });
        };
        // SAFETY: `physical` came from this instance
        let properties = unsafe { instance.get_physical_device_properties(physical) };
        let name = properties
            .device_name_as_c_str()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let mut host_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut host_props);
        // SAFETY: as above, and the chained struct outlives the call
        unsafe { instance.get_physical_device_properties2(physical, &mut props2) };
        let import_alignment = host_props.min_imported_host_pointer_alignment;
        let unified = properties.device_type != vk::PhysicalDeviceType::DISCRETE_GPU;
        let (has_budget, heap_size) = memory_budget(&instance, physical);

        // SAFETY: `physical` came from this instance
        let family_props =
            unsafe { instance.get_physical_device_queue_family_properties(physical) };
        // queues of the one family, a stream each (beside each other on NVIDIA's compute family); an iGPU keeps one
        let streams = if unified {
            1
        } else {
            MAX_STREAMS.min(family_props[family as usize].queue_count as usize)
        };
        let priorities = vec![1.0f32; streams];
        // a transfer-only family's queue runs copies on the copy engines, beside the compute queues' kernels
        let transfer_family = (!unified)
            .then(|| {
                family_props.iter().position(|f| {
                    f.queue_flags.contains(vk::QueueFlags::TRANSFER)
                        && !f
                            .queue_flags
                            .intersects(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS)
                })
            })
            .flatten()
            .map(|f| f as u32);
        let mut queues = vec![
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&priorities),
        ];
        if let Some(transfer) = transfer_family {
            queues.push(
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(transfer)
                    .queue_priorities(&priorities[..1]),
            );
        }
        let pin = coop_subgroup(&instance, physical);
        let has_coop = match matrix_cores {
            MatrixCores::Off => false,
            MatrixCores::Default | MatrixCores::Any => true,
        } && pin.is_some()
            && coop_matrix_f16(&entry, &instance, physical);
        let pin_subgroup = has_coop && pin == Some(SubgroupPin::Required);
        let has_int8_coop = has_coop
            && properties.vendor_id == AMD_VENDOR_ID
            && std::env::var_os(NO_INT8_CM_ENV).is_none()
            && coop_matrix_int8_rdna3(&entry, &instance, physical);
        let has_cm2 = has_coop
            && properties.api_version >= vk::API_VERSION_1_3
            && !crate::shaders::MOE_MM_CM2_Q4_0_N128.is_empty()
            && std::env::var_os(NO_CM2_ENV).is_none()
            && coop_matrix2(&instance, physical);
        // a profile's query pools reset from the host, so the GPU's reset of each batch's pool stays out of its timings
        let host_query_reset = std::env::var_os(crate::stream::PROFILE_ENV).is_some() && {
            let mut supported = vk::PhysicalDeviceVulkan12Features::default();
            let mut features2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut supported);
            // SAFETY: `physical` came from this instance, and the chained struct outlives the call
            unsafe { instance.get_physical_device_features2(physical, &mut features2) };
            supported.host_query_reset == vk::TRUE
        };
        let mut extensions = REQUIRED_EXTENSIONS.map(CStr::as_ptr).to_vec();
        if has_coop {
            extensions.push(ash::khr::cooperative_matrix::NAME.as_ptr());
        }
        if has_cm2 {
            extensions.push(COOP_MATRIX2_NAME.as_ptr());
            extensions.push(DECODE_VECTOR_NAME.as_ptr());
        }
        if pin_subgroup {
            extensions.push(ash::ext::subgroup_size_control::NAME.as_ptr());
        }
        let mut size_control =
            vk::PhysicalDeviceSubgroupSizeControlFeatures::default().subgroup_size_control(true);
        let mut features11 =
            vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
            .timeline_semaphore(true)
            .host_query_reset(host_query_reset)
            .shader_float16(has_coop)
            .shader_int8(has_int8_coop)
            .vulkan_memory_model(has_coop)
            .buffer_device_address(has_cm2);
        let mut cm2_features = CoopMatrix2Features::all();
        let mut decode_vector = DecodeVectorFeatures::with(vk::TRUE);
        let mut dot_product = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default()
            .shader_integer_dot_product(true);
        let mut coop_features =
            vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        let mut create = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&extensions)
            .push_next(&mut features11)
            .push_next(&mut features12)
            .push_next(&mut dot_product);
        if has_coop {
            create = create.push_next(&mut coop_features);
        }
        if has_cm2 {
            create = create
                .push_next(&mut cm2_features)
                .push_next(&mut decode_vector);
        }
        if pin_subgroup {
            create = create.push_next(&mut size_control);
        }
        // SAFETY: the create info and everything it points to outlive the call
        let device = unsafe { instance.create_device(physical, &create, None)? };
        // SAFETY: the device was created from this instance
        let memory_properties = unsafe { instance.get_physical_device_memory_properties(physical) };
        let host_memory = ash::ext::external_memory_host::Device::new(&instance, &device);
        let push_descriptor = ash::khr::push_descriptor::Device::new(&instance, &device);
        let mut lanes = Vec::with_capacity(streams);
        for index in 0..streams as u32 {
            // SAFETY: the family's first `streams` queues were asked for
            let queue = unsafe { device.get_device_queue(family, index) };
            let mut stream = Stream::new(&device, family, queue)?;
            stream.max_in_flight = Some(crate::stream::DISCRETE_MAX_IN_FLIGHT);
            if std::env::var_os(crate::stream::PROFILE_ENV).is_some() {
                stream.profile = Some(Box::new(crate::stream::Profile::new(
                    f64::from(properties.limits.timestamp_period),
                    host_query_reset,
                )));
            }
            lanes.push(Lane::new(stream));
        }
        let mut queue_families = vec![family];
        if let Some(transfer) = transfer_family {
            // SAFETY: the family's first queue was asked for
            let queue = unsafe { device.get_device_queue(transfer, 0) };
            let mut stream = Stream::new(&device, transfer, queue)?;
            stream.max_in_flight = Some(crate::stream::DISCRETE_MAX_IN_FLIGHT);
            lanes.push(Lane::new(stream));
            queue_families.push(transfer);
        }
        let transfer_lane = transfer_family.map(|_| lanes.len() - 1);
        let disk_cache = crate::pipeline::DiskCache::open(&device, &properties)?;
        let kernels = Kernels::new(&device, disk_cache.cache)?;
        let coop = if has_coop {
            Some(crate::kernels::CoopKernels::new(
                &device,
                disk_cache.cache,
                pin_subgroup.then_some(COOP_SUBGROUP),
                has_cm2,
                has_int8_coop,
            )?)
        } else {
            None
        };
        // SAFETY: every pipeline is built
        unsafe { disk_cache.finish(&device) };
        let labels = std::env::var_os(crate::stream::LABELS_ENV)
            .is_some()
            .then(|| ash::ext::debug_utils::Device::new(&instance, &device));
        let coop_matmuls = matrix_cores == MatrixCores::Any || !unified;
        Ok(Arc::new(Self {
            coop_matmuls,
            labels,
            _entry: entry,
            instance,
            device,
            host_memory,
            push_descriptor,
            memory_properties,
            import_alignment,
            unified,
            physical,
            has_budget,
            heap_size,
            device_bytes: std::sync::atomic::AtomicU64::new(0),
            name,
            lanes,
            transfer_lane,
            queue_families,
            assigned: Mutex::default(),
            next_stream: AtomicUsize::new(0),
            pool: Mutex::new(BufferPool::new(unified)),
            kernels,
            coop,
            quantized: Mutex::default(),
            shut: std::sync::atomic::AtomicBool::new(false),
        }))
    }

    /// The cached int8 blocks of `values` floats of `x` from `x_off`, if nothing has written either since.
    pub(crate) fn find_quantized(
        &self,
        x: &Arc<crate::Buffer>,
        x_off: usize,
        values: usize,
    ) -> Option<(Arc<crate::Buffer>, usize)> {
        let cache = self.quantized.lock().expect("quantized cache poisoned");
        cache
            .iter()
            .find(|q| Arc::ptr_eq(&q.x, x) && q.x_off == x_off && q.values == values)
            .map(|q| (q.blocks.clone(), q.s_off))
    }

    pub(crate) fn remember_quantized(
        &self,
        x: &Arc<crate::Buffer>,
        x_off: usize,
        values: usize,
        blocks: &Arc<crate::Buffer>,
        s_off: usize,
    ) {
        let mut cache = self.quantized.lock().expect("quantized cache poisoned");
        if cache.len() >= QUANTIZED_KEPT {
            cache.remove(0);
        }
        cache.push(Quantized {
            x: x.clone(),
            x_off,
            values,
            blocks: blocks.clone(),
            s_off,
        });
    }

    /// Drops cached quantizations that `buffer` holds the floats or the blocks of: something is about to write it.
    pub(crate) fn forget_quantized(&self, buffer: vk::Buffer) {
        let mut cache = self.quantized.lock().expect("quantized cache poisoned");
        if !cache.is_empty() {
            cache.retain(|q| q.x.buffer != buffer && q.blocks.buffer != buffer);
        }
    }

    pub fn device_name(&self) -> &str {
        &self.name
    }

    /// The device-local memory free now: the heap's budget less its usage, which other processes' and this context's
    /// allocations both count in (VK_EXT_memory_budget), else the heap less what this context holds.
    pub(crate) fn device_free(&self) -> u64 {
        if !self.has_budget {
            return self
                .heap_size
                .saturating_sub(self.device_bytes.load(std::sync::atomic::Ordering::Relaxed));
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        // SAFETY: the physical device came from this context's instance, and the chained struct outlives the call
        unsafe {
            self.instance
                .get_physical_device_memory_properties2(self.physical, &mut props)
        };
        let memory = props.memory_properties;
        (0..memory.memory_heap_count as usize)
            .filter(|&i| {
                memory.memory_heaps[i]
                    .flags
                    .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
            })
            .map(|i| budget.heap_budget[i].saturating_sub(budget.heap_usage[i]))
            .max()
            .unwrap_or(0)
    }

    /// A discrete device's memory as `(total, free)`: its device-local heap, and what is free in it counting the
    /// buffer pool's idle device memory, which an allocation frees first; `None` on a unified device.
    pub fn device_memory(&self) -> Option<(u64, u64)> {
        if self.unified {
            return None;
        }
        let idle = self
            .pool
            .lock()
            .expect("vulkan pool poisoned")
            .device_bytes();
        Some((self.heap_size, self.device_free() + idle))
    }

    /// Whether the device's memory is the host's (an iGPU, or a CPU device), so its buffers are mapped host RAM.
    pub fn is_unified(&self) -> bool {
        self.unified
    }

    /// Whether f32 matmuls run on the device's matrix cores, multiplying their inputs rounded to f16.
    /// Whether prompt attention over caches of `shape` runs on the cm2 matrix cores (an f16 cache's, or a quantized
    /// one's).
    pub fn prompt_attention_cm2(&self, shape: crate::CacheShape) -> bool {
        self.coop
            .as_ref()
            .is_some_and(|coop| coop.paged_prefill_cm2(shape).is_some())
    }

    /// Whether QSA's gathered rows run on the matrix cores ([`crate::QsaRowsAttention`]) over caches of `shape`.
    pub fn takes_qsa_rows(&self, shape: crate::CacheShape) -> bool {
        self.coop
            .as_ref()
            .is_some_and(|coop| coop.qsa_rows_cm2(shape).is_some())
    }

    pub fn has_matrix_cores(&self) -> bool {
        self.coop.is_some()
    }

    /// The streams work can record on (one on an iGPU).
    pub fn streams(&self) -> usize {
        self.lanes.len() - usize::from(self.transfer_lane.is_some())
    }

    /// Records this thread's copies on the transfer queue's stream until the scope drops, where the device has one (as
    /// [`Self::stream_scope`] with `fallback_key` where not): only copies, fills and writes record there.
    pub fn transfer_scope(&self, fallback_key: usize) -> StreamScope {
        match self.transfer_lane {
            Some(lane) => StreamScope {
                previous: CURRENT_STREAM.with(|current| current.replace(lane)),
            },
            None => self.stream_scope(fallback_key),
        }
    }

    /// Records this thread's work on `key`'s own stream (handed out from stream 1 on, in turn, the first time a key
    /// asks) until the scope drops; unscoped work records on stream 0. A key is any number naming one model.
    pub fn stream_scope(&self, key: usize) -> StreamScope {
        let stream = if self.streams() > 1 {
            let others = self.streams() - 1;
            *self
                .assigned
                .lock()
                .expect("vulkan streams poisoned")
                .entry(key)
                .or_insert_with(|| 1 + self.next_stream.fetch_add(1, Ordering::Relaxed) % others)
        } else {
            0
        };
        StreamScope {
            previous: CURRENT_STREAM.with(|current| current.replace(stream)),
        }
    }

    // the stream this thread records on
    pub(crate) fn current_stream(&self) -> usize {
        CURRENT_STREAM.with(Cell::get).min(self.lanes.len() - 1)
    }

    // buffer bytes this thread's stream hands out, which bound how long its batch records
    pub(crate) fn count_allocated(&self, bytes: u64) {
        self.lanes[self.current_stream()]
            .allocated
            .fetch_add(bytes, Ordering::Relaxed);
    }

    /// Appends `record`'s commands to this thread's stream without waiting for them; a batch that has grown long is
    /// submitted. What the commands read or write must be [`Recorder::retain`]ed, or outlive the next
    /// [`Self::synchronize`].
    pub fn record<T>(&self, record: impl FnOnce(&Recorder<'_>) -> Result<T>) -> Result<T> {
        let open = crate::stream::time(crate::stream::HostPhase::Open);
        let index = self.current_stream();
        let lane = &self.lanes[index];
        let mut stream = lane.stream.lock().expect("vulkan stream poisoned");
        self.live()?;
        self.reclaim(lane, &mut stream)?;
        let capturing = stream.captured.is_some();
        let batch = stream.open(&self.device)?;
        let recorder = Recorder {
            context: self,
            buffer: batch.buffer,
            stream: index,
            transfer_only: Some(index) == self.transfer_lane,
            serial: batch.serial,
            waits: RefCell::new(Vec::new()),
            retained: RefCell::new(Vec::new()),
            dispatches: Cell::new(0),
            work: Cell::new(0),
            queries: batch.queries,
            profiled: RefCell::new(std::mem::take(&mut batch.profiled)),
            shape: RefCell::new(None),
            barriered: Cell::new(false),
            owed: Cell::new(batch.owed),
            hazards: RefCell::new(std::mem::take(&mut batch.hazards)),
        };
        drop(open);
        let out = record(&recorder);
        let close = crate::stream::time(crate::stream::HostPhase::Close);
        batch.owed = recorder.owed.get();
        batch.hazards = std::mem::take(&mut *recorder.hazards.borrow_mut());
        batch.profiled = recorder.profiled.into_inner();
        batch.retained.append(&mut recorder.retained.into_inner());
        batch.waits.append(&mut recorder.waits.into_inner());
        batch.dispatches += recorder.dispatches.get();
        batch.work += recorder.work.get();
        let dispatches = batch.dispatches;
        let since =
            lane.allocated.load(Ordering::Relaxed) - lane.flushed_at.load(Ordering::Relaxed);
        // a capture runs nothing until replayed, so splitting it would only add command buffer boundaries to each replay
        if !capturing
            && (dispatches >= DISPATCHES_PER_SUBMIT
                || batch.work >= WORK_PER_SUBMIT
                || since >= BYTES_PER_SUBMIT
                || lane.flush_requested.load(Ordering::Acquire)
                || (dispatches >= batch.idle_check_at && {
                    batch.idle_check_at = dispatches + IDLE_CHECK_STRIDE;
                    stream.idle(&self.device)?
                }))
        {
            drop(close);
            let _submit = crate::stream::time(crate::stream::HostPhase::Submit);
            self.flush_lane(index, &mut stream)?;
        }
        out
    }

    // submits stream `index`'s open batch once the other streams' batches it waits for are submitted: NVIDIA's driver
    // now and then never runs, or loses the device over, a batch submitted before the timeline value it waits on
    fn flush_lane(&self, index: usize, stream: &mut Stream) -> Result<()> {
        for (other, serial) in self.lane_needs(stream) {
            self.see_submitted(other, serial)?;
        }
        self.submit_lane(index, stream)
    }

    // the other streams' unfinished batches the open batch waits for, the latest of each stream
    fn lane_needs(&self, stream: &Stream) -> Vec<(usize, u64)> {
        let mut needs: Vec<(usize, u64)> = Vec::new();
        for &(other, serial) in stream.open_waits() {
            match needs.iter_mut().find(|(o, _)| *o == other) {
                Some(need) => need.1 = need.1.max(serial),
                None => needs.push((other, serial)),
            }
        }
        needs.retain(|&(other, serial)| !self.finished(other, serial));
        needs
    }

    // submits stream `index`'s open batch after the other streams' batches it waits for
    fn submit_lane(&self, index: usize, stream: &mut Stream) -> Result<()> {
        let lane = &self.lanes[index];
        let needs = self.lane_needs(stream);
        lane.flush_requested.store(false, Ordering::Release);
        let allocated = lane.allocated.load(Ordering::Relaxed);
        let since = allocated - lane.flushed_at.swap(allocated, Ordering::Relaxed);
        let waits: Vec<_> = needs
            .iter()
            .map(|&(other, serial)| (self.lanes[other].timeline, serial))
            .collect();
        stream.flush(&self.device, since, &waits)?;
        lane.submitted.store(stream.submitted, Ordering::Release);
        Ok(())
    }

    // waits until stream `index` has submitted batch `serial`: asked of whoever holds the stream, or done here. A holder
    // spins here only on streams its batch reads from, never waiting on it in turn, so this ends once it lets go.
    fn see_submitted(&self, index: usize, serial: u64) -> Result<()> {
        let lane = &self.lanes[index];
        while lane.submitted.load(Ordering::Acquire) < serial {
            lane.flush_requested.store(true, Ordering::Release);
            match lane.stream.try_lock() {
                Ok(mut stream) => {
                    if stream.submitted < serial {
                        self.flush_lane(index, &mut stream)?;
                    }
                }
                Err(_) => std::thread::yield_now(),
            }
        }
        Ok(())
    }

    // whether stream `index`'s batch `serial` has finished
    pub(crate) fn finished(&self, index: usize, serial: u64) -> bool {
        let lane = &self.lanes[index];
        if lane.completed.load(Ordering::Acquire) >= serial {
            return true;
        }
        // SAFETY: the semaphore belongs to this device
        let value = unsafe { self.device.get_semaphore_counter_value(lane.timeline) }.unwrap_or(0);
        lane.completed.fetch_max(value, Ordering::AcqRel);
        value >= serial
    }

    /// Waits for stream `index`'s batch `serial`, submitting it first if it still records; called with no stream's
    /// lock held.
    pub(crate) fn wait_for(&self, index: usize, serial: u64) -> Result<()> {
        if self.finished(index, serial) {
            return Ok(());
        }
        self.see_submitted(index, serial)?;
        let semaphores = [self.lanes[index].timeline];
        let values = [serial];
        let wait = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        // SAFETY: the semaphore belongs to this device and the batch it waits for is submitted
        unsafe { crate::stream::blocked(|| self.device.wait_semaphores(&wait, u64::MAX))? };
        self.lanes[index]
            .completed
            .fetch_max(serial, Ordering::AcqRel);
        Ok(())
    }

    // the matrix-core kernels where the prompt matmuls take them
    pub(crate) fn matmul_coop(&self) -> Option<&crate::kernels::CoopKernels> {
        self.coop.as_ref().filter(|_| self.coop_matmuls)
    }

    /// Submits what this thread's stream recorded without waiting for it.
    pub fn flush(&self) -> Result<()> {
        let index = self.current_stream();
        let mut stream = self.lanes[index]
            .stream
            .lock()
            .expect("vulkan stream poisoned");
        self.live()?;
        self.flush_lane(index, &mut stream)
    }

    /// Submits what this thread's stream recorded and waits for the GPU to finish everything submitted on it.
    pub fn synchronize(&self) -> Result<()> {
        let index = self.current_stream();
        let mut stream = self.lanes[index]
            .stream
            .lock()
            .expect("vulkan stream poisoned");
        self.live()?;
        if stream.captured.is_some() {
            if std::env::var_os(CAPTURE_TRACE_ENV).is_some() {
                eprintln!(
                    "vulkan capture: waits for the GPU\n{}",
                    std::backtrace::Backtrace::force_capture()
                );
            }
            return Err(crate::Error::Capture("waits for the GPU"));
        }
        self.flush_lane(index, &mut stream)?;
        stream.reap(&self.device, true)
    }

    // takes back the command buffers dropped captures released on `lane`, under its stream's lock
    fn reclaim(&self, lane: &Lane, stream: &mut Stream) -> Result<()> {
        if !lane.has_released.swap(false, Ordering::AcqRel) {
            return Ok(());
        }
        let released =
            std::mem::take(&mut *lane.released.lock().expect("released buffers poisoned"));
        if released.is_empty() {
            return Ok(());
        }
        stream.reclaim(&self.device, released)
    }

    /// Starts capturing what this thread's stream records, after finishing what it ran before: until
    /// [`Self::end_capture`], its batches are kept rather than submitted, and waiting for the GPU fails. The commands
    /// must neither read results back nor depend on host data written per step outside buffers the caller rewrites
    /// before each [`Self::replay`].
    pub fn begin_capture(&self) -> Result<()> {
        let index = self.current_stream();
        let mut stream = self.lanes[index]
            .stream
            .lock()
            .expect("vulkan stream poisoned");
        self.live()?;
        if stream.captured.is_some() {
            return Err(crate::Error::Capture("began inside another capture"));
        }
        self.flush_lane(index, &mut stream)?;
        stream.reap(&self.device, true)?;
        // a cached quantization from before would be skipped here and stale in a replay
        self.quantized
            .lock()
            .expect("quantized cache poisoned")
            .clear();
        stream.begin_capture();
        self.lanes[index].capturing.store(true, Ordering::Release);
        Ok(())
    }

    /// Whether this thread's stream is capturing.
    pub fn capturing(&self) -> bool {
        self.lanes[self.current_stream()]
            .capturing
            .load(Ordering::Acquire)
    }

    /// Fails an upload of `bytes` from the host while this thread's stream captures: a replay would copy the
    /// capture's data again. Under [`CAPTURE_TRACE_ENV`] it is printed with where it came from and let through.
    pub(crate) fn check_upload(&self, bytes: usize) -> Result<()> {
        if !self.capturing() || CONSTANT_UPLOADS.with(Cell::get) {
            return Ok(());
        }
        if std::env::var_os(CAPTURE_TRACE_ENV).is_some() {
            eprintln!(
                "vulkan capture: {bytes} bytes uploaded\n{}",
                std::backtrace::Backtrace::force_capture()
            );
            return Ok(());
        }
        Err(crate::Error::Capture("uploads host data"))
    }

    /// The commands this thread's stream recorded since [`Self::begin_capture`], with everything they use, and the
    /// stream submitting again.
    pub fn end_capture(self: &Arc<Self>) -> Result<Capture> {
        let index = self.current_stream();
        let lane = &self.lanes[index];
        let mut stream = lane.stream.lock().expect("vulkan stream poisoned");
        lane.capturing.store(false, Ordering::Release);
        let waits = !stream.open_waits().is_empty();
        let batches = stream.end_capture(&self.device)?;
        drop(stream);
        // what the capture computed is not what the cache would describe after a replay
        self.quantized
            .lock()
            .expect("quantized cache poisoned")
            .clear();
        let mut inner = CaptureInner {
            context: Arc::downgrade(self),
            stream: index,
            buffers: Vec::with_capacity(batches.len()),
            fences: Vec::with_capacity(batches.len()),
            retained: Vec::new(),
            dispatches: 0,
            profiles: Vec::new(),
        };
        for mut batch in batches {
            inner.buffers.push(batch.buffer);
            inner.fences.push(batch.fence);
            for retained in &batch.retained {
                if let Some(held) = retained.downcast_ref::<crate::memory::Held>() {
                    held.mark_captured();
                }
            }
            inner.retained.append(&mut batch.retained);
            inner.dispatches += batch.dispatches;
            if let Some(pool) = batch.queries {
                inner
                    .profiles
                    .push((pool, std::mem::take(&mut batch.profiled)));
            }
        }
        if waits {
            return Err(crate::Error::Capture(
                "waits for another stream's unfinished work",
            ));
        }
        Ok(Capture {
            inner: Arc::new(inner),
        })
    }

    /// Submits `capture`'s commands again on the stream that captured it, after what this thread recorded (the step's
    /// inputs written in place): they read and write the same buffers, so its outputs are where the capture left them
    /// once the stream next synchronizes. It queues behind an earlier replay of it still running rather than waiting
    /// for it: the captured buffers allow simultaneous use, and each opens on a barrier after all before it.
    pub fn replay(&self, capture: &Capture) -> Result<()> {
        let index = capture.inner.stream;
        let lane = &self.lanes[index];
        let mut stream = lane.stream.lock().expect("vulkan stream poisoned");
        self.live()?;
        if stream.captured.is_some() {
            return Err(crate::Error::Capture("replays inside a capture"));
        }
        self.flush_lane(index, &mut stream)?;
        stream.reap(&self.device, false)?;
        let serial = stream.submit_replay(
            &self.device,
            &capture.inner.buffers,
            capture.inner.clone(),
            capture.inner.profiles.clone(),
        )?;
        lane.submitted.store(serial, Ordering::Release);
        Ok(())
    }

    // the profile this thread's stream gathered since the last take, after synchronizing (empty unless profiling)
    #[cfg(test)]
    pub(crate) fn take_profile(&self) -> Result<Vec<(&'static str, u64, f64)>> {
        self.synchronize()?;
        let mut stream = self.lanes[self.current_stream()]
            .stream
            .lock()
            .expect("vulkan stream poisoned");
        Ok(stream
            .profile
            .as_mut()
            .map(|p| p.take())
            .unwrap_or_default())
    }

    /// [`Self::synchronize`] on every stream.
    pub fn synchronize_all(&self) -> Result<()> {
        for index in 0..self.lanes.len() {
            let mut stream = self.lanes[index]
                .stream
                .lock()
                .expect("vulkan stream poisoned");
            self.live()?;
            self.flush_lane(index, &mut stream)?;
            stream.reap(&self.device, true)?;
        }
        Ok(())
    }

    /// [`Self::synchronize_all`], skipping a stream in use (a buffer allocated while recording, here or on another
    /// thread), so it never waits on itself; whether every stream finished.
    pub(crate) fn try_synchronize(&self) -> Result<bool> {
        let mut all = true;
        for index in 0..self.lanes.len() {
            let Ok(mut stream) = self.lanes[index].stream.try_lock() else {
                all = false;
                continue;
            };
            self.live()?;
            self.flush_lane(index, &mut stream)?;
            stream.reap(&self.device, true)?;
        }
        Ok(all)
    }

    // whether no stream has work recorded or running, asked without waiting for any
    pub(crate) fn quiet(&self) -> bool {
        self.lanes.iter().all(|lane| {
            lane.stream
                .try_lock()
                .is_ok_and(|stream| stream.quiet(&self.device).unwrap_or(false))
        })
    }

    /// Waits for the oldest batch this thread's stream submitted, returning its buffers to the pool, unless the stream
    /// is in use or nothing is in flight; whether it waited.
    pub(crate) fn try_wait_oldest(&self) -> Result<bool> {
        let Ok(mut stream) = self.lanes[self.current_stream()].stream.try_lock() else {
            return Ok(false);
        };
        self.live()?;
        stream.wait_oldest(&self.device)
    }

    /// [`Self::record`], then [`Self::synchronize`].
    pub fn submit<T>(&self, record: impl FnOnce(&Recorder<'_>) -> Result<T>) -> Result<T> {
        let out = self.record(record)?;
        self.synchronize()?;
        Ok(out)
    }

    pub(crate) fn memory_type(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
        let types = &self.memory_properties.memory_types
            [..self.memory_properties.memory_type_count as usize];
        (0..types.len() as u32)
            .find(|&i| bits & (1 << i) != 0 && types[i as usize].property_flags.contains(want))
    }
}

thread_local! {
    // whether this thread's uploads are constants a capture may take (see `constant_uploads`)
    static CONSTANT_UPLOADS: Cell<bool> = const { Cell::new(false) };
}

/// Runs `upload` with its host uploads let through a capture: data the same on every replay (an identity table), which a
/// replay copying the capture's bytes again leaves right.
pub fn constant_uploads<T>(upload: impl FnOnce() -> T) -> T {
    let previous = CONSTANT_UPLOADS.with(|c| c.replace(true));
    let out = upload();
    CONSTANT_UPLOADS.with(|c| c.set(previous));
    out
}

thread_local! {
    // when this thread recorded its last profiled dispatch
    static LAST_PROFILED: Cell<Option<std::time::Instant>> = const { Cell::new(None) };
}

impl Recorder<'_> {
    // a timestamp after `kernel`'s dispatch, while profiling and the batch's pool has room
    /// While profiling, the shape and multiply-adds the next dispatch reports (its op's main one).
    pub(crate) fn profile_shape(&self, shape: impl FnOnce() -> String, macs: usize) {
        if self.queries.is_some() {
            *self.shape.borrow_mut() = Some((shape(), macs as u64));
        }
    }

    pub(crate) fn profile(&self, kernel: &'static str) {
        let Some(pool) = self.queries else {
            return;
        };
        if crate::stream::profile_batches_only() {
            return;
        }
        let now = std::time::Instant::now();
        let host = LAST_PROFILED
            .with(|last| last.replace(Some(now)))
            .map_or(0.0, |last| (now - last).as_nanos() as f64);
        let shape = self.shape.borrow_mut().take();
        let mut profiled = self.profiled.borrow_mut();
        if profiled.len() + 1 >= crate::stream::PROFILE_QUERIES as usize {
            return;
        }
        let waited = self.barriered.replace(false);
        profiled.push(crate::stream::Profiled {
            kernel,
            shape,
            waited,
            host,
        });
        // SAFETY: the buffer is recording and the query index is in the pool
        unsafe {
            self.context.device.cmd_write_timestamp(
                self.buffer,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                pool,
                profiled.len() as u32,
            );
        }
    }

    /// Copies `size` bytes between buffers, ordered after and before the commands recorded around it.
    pub(crate) fn copy(
        &self,
        src: vk::Buffer,
        src_at: u64,
        dst: vk::Buffer,
        dst_at: u64,
        size: u64,
    ) {
        let region = vk::BufferCopy::default()
            .src_offset(src_at)
            .dst_offset(dst_at)
            .size(size);
        self.context.forget_quantized(dst);
        self.transfer(|device, buffer| {
            // SAFETY: the command buffer is recording, and the caller retains both buffers
            unsafe { device.cmd_copy_buffer(buffer, src, dst, &[region]) }
        });
    }

    /// Writes `bytes` (a multiple of 4, at most 65,536) at `at` in `dst` from the command buffer itself, ordered as
    /// [`Self::copy`].
    pub(crate) fn update(&self, dst: vk::Buffer, at: u64, bytes: &[u8]) {
        self.context.forget_quantized(dst);
        self.transfer(|device, buffer| {
            // SAFETY: the command buffer is recording, and the caller retains `dst`
            unsafe { device.cmd_update_buffer(buffer, dst, at, bytes) }
        });
    }

    /// Copies ranges of `src` into several buffers (each region: destination, its byte offset, the offset in `src`, the
    /// length) between one pair of barriers, ordered as [`Self::copy`].
    pub(crate) fn copies(&self, src: vk::Buffer, regions: &[(vk::Buffer, u64, u64, u64)]) {
        for &(dst, ..) in regions {
            self.context.forget_quantized(dst);
        }
        self.transfer(|device, buffer| {
            for &(dst, at, from, size) in regions {
                let region = vk::BufferCopy::default()
                    .src_offset(from)
                    .dst_offset(at)
                    .size(size);
                // SAFETY: the command buffer is recording, and the caller retains both buffers
                unsafe { device.cmd_copy_buffer(buffer, src, dst, &[region]) }
            }
        });
    }

    /// Fills a buffer's first `size` bytes (a multiple of 4) with `word`, ordered as [`Self::copy`].
    pub(crate) fn fill(&self, dst: vk::Buffer, size: u64, word: u32) {
        self.fill_range(dst, 0, size, word);
    }

    /// [`Self::fill`] from byte `at` (a multiple of 4).
    pub(crate) fn fill_range(&self, dst: vk::Buffer, at: u64, size: u64, word: u32) {
        self.context.forget_quantized(dst);
        self.transfer(|device, buffer| {
            // SAFETY: as above
            unsafe { device.cmd_fill_buffer(buffer, dst, at, size, word) }
        });
    }

    /// This stream's per-block counters for fused matvecs ([`BLOCK_COUNTERS`] u32s), zeroed when first made.
    pub(crate) fn block_counters(&self) -> Result<vk::Buffer> {
        let lane = &self.context.lanes[self.stream];
        let mut counters = lane
            .block_counters
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((buffer, _)) = *counters {
            return Ok(buffer);
        }
        let bytes = (BLOCK_COUNTERS * 4) as u64;
        let made = crate::memory::create_bound(self.context, bytes, true)?;
        *counters = Some(made);
        drop(counters);
        self.fill(made.0, bytes, 0);
        Ok(made.0)
    }

    // a transfer command ordered with the compute work on either side
    fn transfer(&self, command: impl FnOnce(&ash::Device, vk::CommandBuffer)) {
        let all = if self.transfer_only {
            crate::stream::Owed::TRANSFER
        } else {
            crate::stream::Owed::ALL
        };
        // after everything before it, whatever the commands before owe
        self.owe(all);
        self.settle(all);
        command(&self.context.device, self.buffer);
        self.owe(all);
        self.dispatches.set(self.dispatches.get() + 1);
    }

    /// Records the barrier the commands before owe, if any, ahead of a command in `next`'s stages and accesses.
    pub(crate) fn settle(&self, next: crate::stream::Owed) {
        let Some(owed) = self.owed.take() else {
            return;
        };
        self.hazards.borrow_mut().clear();
        self.barriered.set(true);
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(owed.access)
            .dst_access_mask(next.access);
        // SAFETY: the command buffer is recording
        unsafe {
            self.context.device.cmd_pipeline_barrier(
                self.buffer,
                owed.stages,
                next.stages,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
    }

    /// Orders the next command after what was just recorded (the barrier goes in ahead of it, see [`Self::settle`]).
    pub(crate) fn owe(&self, owed: crate::stream::Owed) {
        self.owed.set(Some(owed));
    }

    /// Settles a barrier ahead of a dispatch binding `buffers` (`writes` as [`crate::stream::Hazards::conflicts`]) only
    /// where it touches what the dispatches since the last one did, or one is owed already; then notes its accesses.
    pub(crate) fn order_dispatch(&self, buffers: &[vk::Buffer], writes: u64, beside_next: bool) {
        if self.owed.get().is_none() && self.hazards.borrow().conflicts(buffers, writes) {
            self.owe(crate::stream::Owed::COMPUTE);
        }
        self.settle(crate::stream::Owed::COMPUTE);
        self.hazards.borrow_mut().note(buffers, writes, beside_next);
    }

    /// Keeps `resource` alive until the commands recorded here have finished: a pooled buffer's allocation rather than
    /// the buffer, which goes back to the pool for later-recorded work when its last user drops it.
    pub fn retain(&self, resource: Retained) {
        let _timer = crate::stream::time(crate::stream::HostPhase::Retain);
        let resource = match resource.downcast::<crate::Buffer>() {
            Ok(buffer) => {
                self.note(buffer.usage());
                buffer.retained()
            }
            Err(other) => match other.downcast::<crate::memory::Held>() {
                Ok(held) => {
                    self.note(held.usage());
                    held
                }
                Err(other) => other,
            },
        };
        self.retained.borrow_mut().push(resource);
    }

    /// Marks a buffer's memory used by this batch: the batch that wrote it, if another stream's and unfinished, is
    /// waited for first.
    pub(crate) fn note(&self, usage: &crate::memory::Usage) {
        if let Some((stream, serial)) = usage.note(self.stream, self.serial)
            && stream != self.stream
            && !self.context.finished(stream, serial)
        {
            self.waits.borrow_mut().push((stream, serial));
        }
    }
}

impl Context {
    pub(crate) fn is_shut(&self) -> bool {
        self.shut.load(std::sync::atomic::Ordering::Acquire)
    }

    pub(crate) fn live(&self) -> Result<()> {
        if self.is_shut() {
            return Err(Error::Invalid("the Vulkan device was shut down".into()));
        }
        Ok(())
    }

    /// Waits for the GPU, then destroys the device and instance while buffers and clones of the context may remain:
    /// those leak when they drop and recording fails. For process exit, which otherwise tears the driver down under
    /// its own still-running threads (NVIDIA's crash there).
    pub fn shut_down(&self) {
        let mut streams = self.lock_streams();
        if self.shut.swap(true, std::sync::atomic::Ordering::AcqRel) {
            return;
        }
        let mut pool = self
            .pool
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // SAFETY: the streams' locks keep every recording out, the GPU is idle after the wait, and nothing uses the
        // device after `shut` (buffers leak, recording fails)
        unsafe { self.destroy(&mut streams, &mut pool) };
    }

    fn lock_streams(&self) -> Vec<std::sync::MutexGuard<'_, Stream>> {
        self.lanes
            .iter()
            .map(|lane| {
                lane.stream
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
            })
            .collect()
    }

    // SAFETY: no submit may still run, nor anything use the device after
    unsafe fn destroy(
        &self,
        streams: &mut [std::sync::MutexGuard<'_, Stream>],
        pool: &mut BufferPool,
    ) {
        // every stream submitted before any is waited on: a batch may wait on another stream's
        for (index, stream) in streams.iter_mut().enumerate() {
            let _ = self.submit_lane(index, stream);
        }
        for stream in streams.iter_mut() {
            let _ = stream.reap(&self.device, true);
        }
        // SAFETY: the caller's contract; every object here was created from this device
        unsafe {
            let _ = self.device.device_wait_idle();
            self.kernels.destroy(&self.device);
            if let Some(coop) = &self.coop {
                coop.destroy(&self.device);
            }
            for stream in streams.iter_mut() {
                stream.destroy(&self.device);
            }
            for lane in &self.lanes {
                let counters = lane.block_counters.lock();
                let counters = counters.unwrap_or_else(|poisoned| poisoned.into_inner());
                if let Some((buffer, memory)) = *counters {
                    self.device.destroy_buffer(buffer, None);
                    self.device.free_memory(memory, None);
                }
            }
            pool.destroy(&self.device);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        if self.is_shut() {
            return;
        }
        let mut streams = self.lock_streams();
        let mut pool = self
            .pool
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // SAFETY: the last reference is dropping, so nothing else records or uses the device
        unsafe { self.destroy(&mut streams, &mut pool) };
    }
}

// the matrix-core kernels' tiling assumes subgroups this wide
const COOP_SUBGROUP: u32 = 32;
/// Where prompt matmuls and attention may run on matrix cores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixCores {
    Off,
    /// Everything on a discrete GPU, an iGPU's attention only: its matmuls lose to dp4a (a 780M's 2048-token prompt
    /// ran 10% slower on them) where its attention over a long cache gains 3.7x.
    Default,
    Any,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SubgroupPin {
    // compute subgroups are already COOP_SUBGROUP wide
    Default,
    // they can be made so per pipeline (VK_EXT_subgroup_size_control)
    Required,
}

// how the device's compute subgroups come to be COOP_SUBGROUP wide, if they can
fn coop_subgroup(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Option<SubgroupPin> {
    let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
    let mut control = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut props = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut subgroup)
        .push_next(&mut control);
    // SAFETY: `physical` came from this instance, and the chained structs outlive the call
    unsafe { instance.get_physical_device_properties2(physical, &mut props) };
    if subgroup.subgroup_size == COOP_SUBGROUP {
        return Some(SubgroupPin::Default);
    }
    // SAFETY: as above
    let extensions =
        unsafe { instance.enumerate_device_extension_properties(physical) }.unwrap_or_default();
    let has_ext = extensions
        .iter()
        .any(|ext| ext.extension_name_as_c_str() == Ok(ash::ext::subgroup_size_control::NAME));
    let mut features = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
    let mut features2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut features);
    // SAFETY: as above
    unsafe { instance.get_physical_device_features2(physical, &mut features2) };
    (has_ext
        && features.subgroup_size_control == vk::TRUE
        && (control.min_subgroup_size..=control.max_subgroup_size).contains(&COOP_SUBGROUP)
        && control
            .required_subgroup_size_stages
            .contains(vk::ShaderStageFlags::COMPUTE))
    .then_some(SubgroupPin::Required)
}

// whether the device multiplies 16 x 16 x 16 f16 matrices into f32 on its matrix cores (VK_KHR_cooperative_matrix),
// with the 16-bit arithmetic and memory model the kernels use
fn coop_matrix_f16(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
) -> bool {
    // SAFETY: `physical` came from this instance
    let extensions =
        unsafe { instance.enumerate_device_extension_properties(physical) }.unwrap_or_default();
    if !extensions
        .iter()
        .any(|ext| ext.extension_name_as_c_str() == Ok(ash::khr::cooperative_matrix::NAME))
    {
        return false;
    }
    let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut features12);
    // SAFETY: as above, and the chained struct outlives the call
    unsafe { instance.get_physical_device_features2(physical, &mut features) };
    if features12.shader_float16 == vk::FALSE || features12.vulkan_memory_model == vk::FALSE {
        return false;
    }
    let coop = ash::khr::cooperative_matrix::Instance::new(entry, instance);
    // SAFETY: as above
    let shapes = unsafe { coop.get_physical_device_cooperative_matrix_properties(physical) }
        .unwrap_or_default();
    shapes.iter().any(|p| {
        (p.m_size, p.n_size, p.k_size) == (16, 16, 16)
            && p.a_type == vk::ComponentTypeKHR::FLOAT16
            && p.b_type == vk::ComponentTypeKHR::FLOAT16
            && p.c_type == vk::ComponentTypeKHR::FLOAT32
            && p.result_type == vk::ComponentTypeKHR::FLOAT32
            && p.scope == vk::ScopeKHR::SUBGROUP
    })
}

const AMD_VENDOR_ID: u32 = 0x1002;
// RDNA4 has it and a blocked accumulator layout; RDNA3, the int8 kernels' layout, does not
const SHADER_FLOAT8_NAME: &CStr = c"VK_EXT_shader_float8";
/// Set to keep the int8 matrix-core prompt matmuls off (for A/B runs against the int8 dot product ones).
pub const NO_INT8_CM_ENV: &str = "INFERENCE_VULKAN_NO_INT8_CM";

// whether an AMD device multiplies 16 x 16 x 16 int8 matrices into int32 on its matrix cores with RDNA3's accumulator
// layout, with the int8 arithmetic the kernels use
fn coop_matrix_int8_rdna3(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
) -> bool {
    // SAFETY: `physical` came from this instance
    let extensions =
        unsafe { instance.enumerate_device_extension_properties(physical) }.unwrap_or_default();
    if extensions
        .iter()
        .any(|ext| ext.extension_name_as_c_str() == Ok(SHADER_FLOAT8_NAME))
    {
        return false;
    }
    let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut features12);
    // SAFETY: as above, and the chained struct outlives the call
    unsafe { instance.get_physical_device_features2(physical, &mut features) };
    if features12.shader_int8 == vk::FALSE {
        return false;
    }
    let coop = ash::khr::cooperative_matrix::Instance::new(entry, instance);
    // SAFETY: as above
    let shapes = unsafe { coop.get_physical_device_cooperative_matrix_properties(physical) }
        .unwrap_or_default();
    shapes.iter().any(|p| {
        (p.m_size, p.n_size, p.k_size) == (16, 16, 16)
            && p.a_type == vk::ComponentTypeKHR::SINT8
            && p.b_type == vk::ComponentTypeKHR::SINT8
            && p.c_type == vk::ComponentTypeKHR::SINT32
            && p.result_type == vk::ComponentTypeKHR::SINT32
            && p.scope == vk::ScopeKHR::SUBGROUP
    })
}

const COOP_MATRIX2_NAME: &CStr = c"VK_NV_cooperative_matrix2";
// VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV, past ash's headers
const COOP_MATRIX2_FEATURES: vk::StructureType = vk::StructureType::from_raw(1_000_593_000);
/// Set to keep NVIDIA's cooperative matrix 2 kernels off (for A/B runs against the coopmat1 ones).
pub const NO_CM2_ENV: &str = "INFERENCE_VULKAN_NO_CM2";

// VkPhysicalDeviceCooperativeMatrix2FeaturesNV
#[repr(C)]
struct CoopMatrix2Features {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    workgroup_scope: vk::Bool32,
    flexible_dimensions: vk::Bool32,
    reductions: vk::Bool32,
    conversions: vk::Bool32,
    per_element_operations: vk::Bool32,
    tensor_addressing: vk::Bool32,
    block_loads: vk::Bool32,
}

impl CoopMatrix2Features {
    fn with(value: vk::Bool32) -> Self {
        Self {
            s_type: COOP_MATRIX2_FEATURES,
            p_next: std::ptr::null_mut(),
            workgroup_scope: value,
            flexible_dimensions: value,
            reductions: value,
            conversions: value,
            per_element_operations: value,
            tensor_addressing: value,
            block_loads: value,
        }
    }

    fn all() -> Self {
        Self::with(vk::TRUE)
    }

    fn has_all(&self) -> bool {
        [
            self.workgroup_scope,
            self.flexible_dimensions,
            self.reductions,
            self.conversions,
            self.per_element_operations,
            self.tensor_addressing,
            self.block_loads,
        ]
        .iter()
        .all(|&f| f == vk::TRUE)
    }
}

const DECODE_VECTOR_NAME: &CStr = c"VK_NV_cooperative_matrix_decode_vector";
const DECODE_VECTOR_FEATURES: vk::StructureType = vk::StructureType::from_raw(1_000_689_000);

// VkPhysicalDeviceCooperativeMatrixDecodeVectorFeaturesNV: the tensor loads' four-value decode functions
#[repr(C)]
struct DecodeVectorFeatures {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    decode_vector: vk::Bool32,
}

impl DecodeVectorFeatures {
    fn with(value: vk::Bool32) -> Self {
        Self {
            s_type: DECODE_VECTOR_FEATURES,
            p_next: std::ptr::null_mut(),
            decode_vector: value,
        }
    }
}

// SAFETY: a repr(C) Vulkan structure led by its sType and pNext
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for DecodeVectorFeatures {}
// SAFETY: as above
unsafe impl vk::ExtendsDeviceCreateInfo for DecodeVectorFeatures {}

// SAFETY: a repr(C) Vulkan structure led by its sType and pNext
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for CoopMatrix2Features {}
// SAFETY: as above
unsafe impl vk::ExtendsDeviceCreateInfo for CoopMatrix2Features {}

// whether the device has NVIDIA's cooperative matrix 2 with every feature its kernels use (the decode vector too),
// and device addresses
fn coop_matrix2(instance: &ash::Instance, physical: vk::PhysicalDevice) -> bool {
    // SAFETY: `physical` came from this instance
    let extensions =
        unsafe { instance.enumerate_device_extension_properties(physical) }.unwrap_or_default();
    let has = |name| {
        extensions
            .iter()
            .any(|ext| ext.extension_name_as_c_str() == Ok(name))
    };
    if !has(COOP_MATRIX2_NAME) || !has(DECODE_VECTOR_NAME) {
        return false;
    }
    let mut cm2 = CoopMatrix2Features::with(vk::FALSE);
    let mut decode = DecodeVectorFeatures::with(vk::FALSE);
    let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut features = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut features12)
        .push_next(&mut cm2)
        .push_next(&mut decode);
    // SAFETY: as above, and the chained structs outlive the call
    unsafe { instance.get_physical_device_features2(physical, &mut features) };
    cm2.has_all()
        && decode.decode_vector == vk::TRUE
        && features12.buffer_device_address == vk::TRUE
}

// whether the device reports a live memory budget (VK_EXT_memory_budget), and its largest device-local heap's size
fn memory_budget(instance: &ash::Instance, physical: vk::PhysicalDevice) -> (bool, u64) {
    // SAFETY: `physical` came from this instance
    let extensions =
        unsafe { instance.enumerate_device_extension_properties(physical) }.unwrap_or_default();
    let has_budget = extensions
        .iter()
        .any(|ext| ext.extension_name_as_c_str() == Ok(ash::ext::memory_budget::NAME));
    // SAFETY: as above
    let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
    let heap = memory.memory_heaps[..memory.memory_heap_count as usize]
        .iter()
        .filter(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .map(|heap| heap.size)
        .max()
        .unwrap_or(0);
    (has_budget, heap)
}

// the loader and an instance on it, with debug labels when asked
fn open_instance(labels: bool) -> Result<(ash::Entry, ash::Instance)> {
    // SAFETY: the loader stays open as long as the returned entry
    let entry = unsafe { ash::Entry::load() }.map_err(|err| Error::Load(err.to_string()))?;
    // 1.3 where the device has it: NV_cooperative_matrix2's shaders are SPIR-V 1.6
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
    let instance_extensions = [ash::ext::debug_utils::NAME.as_ptr()];
    let instance_extensions: &[_] = if labels { &instance_extensions } else { &[] };
    // SAFETY: the create info and what it points to outlive the call
    let instance = unsafe {
        entry.create_instance(
            &vk::InstanceCreateInfo::default()
                .application_info(&app)
                .enabled_extension_names(instance_extensions),
            None,
        )?
    };
    Ok((entry, instance))
}

// a device the crate runs on, and the queue family it takes
struct Eligible {
    physical: vk::PhysicalDevice,
    family: u32,
    properties: vk::PhysicalDeviceProperties,
}

/// A device the backend can open, as `vulkan:N` names it.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceSummary {
    /// `N` in `vulkan:N`.
    pub ordinal: usize,
    pub name: String,
    /// `discrete`, `integrated`, `virtual` or `cpu`.
    pub kind: &'static str,
    /// The largest device-local heap: on an integrated GPU, the host memory it may use.
    pub memory_bytes: u64,
    pub vendor_id: u32,
}

/// The devices the backend can open, in the order `vulkan:N` numbers them: discrete GPUs first (faster than an
/// integrated one wherever both are), then integrated, virtual and CPU ones, each kind in the driver's order.
pub fn devices() -> Result<Vec<DeviceSummary>> {
    let (_entry, instance) = open_instance(false)?;
    let listed = eligible(&instance).map(|eligible| {
        eligible
            .iter()
            .enumerate()
            .map(|(ordinal, device)| DeviceSummary {
                ordinal,
                name: device
                    .properties
                    .device_name_as_c_str()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                kind: match device.properties.device_type {
                    vk::PhysicalDeviceType::DISCRETE_GPU => "discrete",
                    vk::PhysicalDeviceType::INTEGRATED_GPU => "integrated",
                    vk::PhysicalDeviceType::VIRTUAL_GPU => "virtual",
                    _ => "cpu",
                },
                memory_bytes: memory_budget(&instance, device.physical).1,
                vendor_id: device.properties.vendor_id,
            })
            .collect()
    });
    // SAFETY: nothing created from the instance outlives this call
    unsafe { instance.destroy_instance(None) };
    listed
}

// the devices with the extensions and a compute queue the crate needs, discrete first
fn eligible(instance: &ash::Instance) -> Result<Vec<Eligible>> {
    // SAFETY: the instance is alive
    let devices = unsafe { instance.enumerate_physical_devices()? };
    let mut candidates = Vec::new();
    for physical in devices {
        // SAFETY: `physical` came from this instance
        let (properties, families, extensions) = unsafe {
            (
                instance.get_physical_device_properties(physical),
                instance.get_physical_device_queue_family_properties(physical),
                instance.enumerate_device_extension_properties(physical)?,
            )
        };
        let has = |name: &CStr| {
            extensions
                .iter()
                .any(|ext| ext.extension_name_as_c_str() == Ok(name))
        };
        if !REQUIRED_EXTENSIONS.iter().all(|name| has(name)) {
            continue;
        }
        // a compute-only family where there is one: on a graphics queue NVIDIA's driver stalls matrix-core kernels ~1 s
        let compute =
            |f: &&vk::QueueFamilyProperties| f.queue_flags.contains(vk::QueueFlags::COMPUTE);
        let Some(family) = families
            .iter()
            .position(|f| compute(&f) && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .or_else(|| families.iter().position(|f| compute(&f)))
        else {
            continue;
        };
        candidates.push(Eligible {
            physical,
            family: family as u32,
            properties,
        });
    }
    // stable, so devices of one kind keep the driver's order
    candidates.sort_by_key(|device| match device.properties.device_type {
        vk::PhysicalDeviceType::DISCRETE_GPU => 0,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
        _ => 3,
    });
    Ok(candidates)
}

/// Set to print each host upload a capture makes, with its backtrace, rather than fail the capture.
pub const CAPTURE_TRACE_ENV: &str = "INFERENCE_VULKAN_CAPTURE_TRACE";

/// A step's commands as [`Context::end_capture`] kept them, with every buffer they use, for [`Context::replay`].
pub struct Capture {
    inner: Arc<CaptureInner>,
}

impl Capture {
    /// The dispatches each replay runs.
    pub fn dispatches(&self) -> usize {
        self.inner.dispatches
    }
}

struct CaptureInner {
    context: std::sync::Weak<Context>,
    stream: usize,
    buffers: Vec<vk::CommandBuffer>,
    // the captured batches' own fences, never submitted, given back with their buffers
    fences: Vec<vk::Fence>,
    retained: Vec<Retained>,
    dispatches: usize,
    // while profiling, each captured batch's query pool and the dispatches it times
    profiles: Vec<(vk::QueryPool, Vec<crate::stream::Profiled>)>,
}

impl Drop for CaptureInner {
    // the last replay holding it has finished (in-flight replays hold it), so its buffers and fence are idle
    fn drop(&mut self) {
        let Some(context) = self.context.upgrade() else {
            return;
        };
        if context.is_shut() {
            return;
        }
        for (pool, _) in self.profiles.drain(..) {
            // SAFETY: as above
            unsafe { context.device.destroy_query_pool(pool, None) };
        }
        let lane = &context.lanes[self.stream];
        lane.released
            .lock()
            .expect("released buffers poisoned")
            .extend(self.buffers.drain(..).zip(self.fences.drain(..)));
        lane.has_released.store(true, Ordering::Release);
    }
}

#[cfg(test)]
mod pipeline_statistics {
    use super::*;

    const SHADER_ENV: &str = "INFERENCE_VULKAN_STATS_SHADER";
    // every embedded shader at once, reporting those past the device's shared memory or failing to build
    const ALL_SHADERS: &str = "all";
    // a layout wider than any shader's: unused bindings and push bytes are allowed
    const BINDINGS: u32 = 16;
    const PUSH_BYTES: u32 = 128;
    const SHARED_STAT: &str = "Shared Memory Size";

    // a statistic's value as text, and as a number where it is one
    fn stat_value(stat: &vk::PipelineExecutableStatisticKHR<'_>) -> (String, Option<u64>) {
        // SAFETY: the format names the union's member
        unsafe {
            match stat.format {
                vk::PipelineExecutableStatisticFormatKHR::BOOL32 => {
                    (stat.value.b32.to_string(), None)
                }
                vk::PipelineExecutableStatisticFormatKHR::INT64 => (
                    stat.value.i64.to_string(),
                    u64::try_from(stat.value.i64).ok(),
                ),
                vk::PipelineExecutableStatisticFormatKHR::UINT64 => {
                    (stat.value.u64.to_string(), Some(stat.value.u64))
                }
                _ => (stat.value.f64.to_string(), None),
            }
        }
    }

    // the driver's statistics for one embedded shader (its file stem in INFERENCE_VULKAN_STATS_SHADER): registers,
    // spills, shared memory and the like, as VK_KHR_pipeline_executable_properties reports them; or, for "all", every
    // shader whose shared memory passes the device's limit or that fails to build
    #[test]
    #[ignore = "diagnostic"]
    fn print_pipeline_statistics() -> Result<()> {
        let Some(shader) = std::env::var_os(SHADER_ENV) else {
            return Ok(());
        };
        let out_dir = std::path::Path::new(env!("OUT_DIR"));
        let all = shader == ALL_SHADERS;
        let paths: Vec<_> = if all {
            let mut paths: Vec<_> = std::fs::read_dir(out_dir)
                .map_err(|err| Error::Invalid(err.to_string()))?
                .filter_map(|entry| entry.ok().map(|entry| entry.path()))
                .filter(|path| path.extension().is_some_and(|ext| ext == "spv"))
                .collect();
            paths.sort();
            paths
        } else {
            vec![out_dir.join(shader).with_extension("spv")]
        };
        let (_entry, instance) = open_instance(false)?;
        let Some(eligible) = eligible(&instance)?.into_iter().next() else {
            return Ok(());
        };
        // SAFETY: `physical` came from this instance
        let limit = u64::from(
            unsafe { instance.get_physical_device_properties(eligible.physical) }
                .limits
                .max_compute_shared_memory_size,
        );
        let priorities = [1.0];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(eligible.family)
            .queue_priorities(&priorities)];
        let extensions = [ash::khr::pipeline_executable_properties::NAME.as_ptr()];
        let mut executable = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default()
            .pipeline_executable_info(true);
        let mut features11 =
            vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
            .shader_float16(true)
            .shader_int8(true)
            .vulkan_memory_model(true);
        // SAFETY: every create info and what it points to outlives its call; all objects die before the instance
        unsafe {
            let device = instance.create_device(
                eligible.physical,
                &vk::DeviceCreateInfo::default()
                    .queue_create_infos(&queues)
                    .enabled_extension_names(&extensions)
                    .push_next(&mut executable)
                    .push_next(&mut features11)
                    .push_next(&mut features12),
                None,
            )?;
            let props = ash::khr::pipeline_executable_properties::Device::new(&instance, &device);
            let bindings: Vec<_> = (0..BINDINGS)
                .map(|binding| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(binding)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let set_layout = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            let push = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(PUSH_BYTES)];
            let set_layouts = [set_layout];
            let layout = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&push),
                None,
            )?;
            for path in &paths {
                let name = path.file_stem().unwrap_or_default().to_string_lossy();
                let Ok(spirv) = std::fs::read(path) else {
                    println!("{name}: unreadable");
                    continue;
                };
                let code = ash::util::read_spv(&mut std::io::Cursor::new(spirv))
                    .map_err(|err| Error::Invalid(err.to_string()))?;
                let module = device.create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(&code),
                    None,
                )?;
                let created = device.create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .flags(vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR)
                        .stage(
                            vk::PipelineShaderStageCreateInfo::default()
                                .stage(vk::ShaderStageFlags::COMPUTE)
                                .module(module)
                                .name(c"main"),
                        )
                        .layout(layout)],
                    None,
                );
                device.destroy_shader_module(module, None);
                let pipeline = match created {
                    Ok(pipelines) => pipelines[0],
                    Err((_, err)) => {
                        println!("{name}: not built here ({err:?})");
                        continue;
                    }
                };
                let info = vk::PipelineInfoKHR::default().pipeline(pipeline);
                for (index, executable) in props
                    .get_pipeline_executable_properties(&info)?
                    .iter()
                    .enumerate()
                {
                    let which = vk::PipelineExecutableInfoKHR::default()
                        .pipeline(pipeline)
                        .executable_index(index as u32);
                    let stats = props.get_pipeline_executable_statistics(&which)?;
                    if all {
                        let shared = stats
                            .iter()
                            .find(|stat| {
                                stat.name_as_c_str()
                                    .is_ok_and(|n| n.to_bytes() == SHARED_STAT.as_bytes())
                            })
                            .and_then(|stat| stat_value(stat).1);
                        if shared.is_some_and(|bytes| bytes > limit) {
                            println!(
                                "{name}: {} bytes of shared memory (limit {limit})",
                                shared.unwrap_or(0)
                            );
                        }
                        continue;
                    }
                    println!(
                        "{:?} (subgroup {})",
                        executable.name_as_c_str().unwrap_or_default(),
                        executable.subgroup_size
                    );
                    for stat in &stats {
                        println!(
                            "  {:?}: {}",
                            stat.name_as_c_str().unwrap_or_default(),
                            stat_value(stat).0
                        );
                    }
                }
                device.destroy_pipeline(pipeline, None);
            }
            device.destroy_pipeline_layout(layout, None);
            device.destroy_descriptor_set_layout(set_layout, None);
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
        Ok(())
    }
}
