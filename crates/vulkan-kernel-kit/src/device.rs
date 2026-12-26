use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;

use crate::memory::BufferPool;
use crate::stream::{
    BYTES_PER_SUBMIT, DISPATCHES_PER_SUBMIT, IDLE_CHECK_STRIDE, Retained, Stream, WORK_PER_SUBMIT,
};
use crate::{Error, Result};

// queues a discrete GPU's streams take: stream 0 for loads and whatever runs unscoped, the rest shared out to the
// keys that ask for their own (`Device::stream_scope`); an iGPU keeps one
// dependent empty dispatches the profile's floor is timed over
#[cfg(feature = "bench")]
const PEAKS_FLOOR_REPS: usize = 2000;
const MAX_STREAMS: usize = 4;
// NVIDIA's background shader analysis threads (`[vkrt] Analysis`, `[vkcf] Analysis`): destroying pipelines under
// them corrupts the heap
#[cfg(target_os = "linux")]
const DRIVER_THREAD_PREFIX: &str = "[vk";
#[cfg(target_os = "linux")]
const DRIVER_ANALYSIS_SUFFIX: &str = "] Analysis";
// those threads count as idle once their CPU time holds still this many polls in a row (ticks are 10 ms)
const DRIVER_IDLE_POLL: std::time::Duration = std::time::Duration::from_millis(10);
const DRIVER_IDLE_POLLS: usize = 5;
// the longest a teardown waits on them
const DRIVER_IDLE_CAP: std::time::Duration = std::time::Duration::from_secs(3);

thread_local! {
    // the stream this thread records on, set by a `StreamScope`
    static CURRENT_STREAM: Cell<usize> = const { Cell::new(0) };
    // the capture this thread records
    static OPEN_CAPTURE: Cell<Option<OpenCapture>> = const { Cell::new(None) };
}

// the captures begun so far, which number them from 1
static CAPTURES: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy)]
struct OpenCapture {
    device: usize,
    stream: usize,
    number: u64,
}

/// Records this thread's work on the stream [`Device::stream_scope`] chose, until it drops.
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
}

const REQUIRED_EXTENSIONS: [&CStr; 3] = [
    ash::ext::external_memory_host::NAME,
    ash::khr::push_descriptor::NAME,
    ash::khr::shader_integer_dot_product::NAME,
];

/// One Vulkan device and its compute queues, a stream each. Work on one stream runs in order; a batch that reads a
/// buffer another stream's unfinished batch wrote waits for that batch, so streams share what one of them wrote, as
/// data uploaded before the work that reads it. Two streams' open batches each reading what the other wrote would wait
/// on each other: streams are for independent work that exchanges nothing else.
pub struct Device {
    // itself, for what a recorder makes on the side (a recording's snapshots)
    #[cfg(feature = "bench")]
    me: std::sync::Weak<Device>,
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
    // live pooled (activation/scratch) bytes and their peak since Device::open
    pooled_live_bytes: std::sync::atomic::AtomicU64,
    pooled_high_water: std::sync::atomic::AtomicU64,
    // cap on total arena block bytes (default u64::MAX, or set via ARENA_CAP_ENV / Device::set_arena_cap)
    arena_cap: std::sync::atomic::AtomicU64,
    // detailed memory diagnostics populated only when VULKAN_KIT_MEMORY is set
    memory_diagnostics: Mutex<crate::memory::MemoryDiagnostics>,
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
    // device memory blocks the pooled device buffers are bound into
    pub(crate) arena: Mutex<crate::arena::Arena>,
    // labels each dispatch records, under LABELS_ENV
    pub(crate) labels: Option<ash::ext::debug_utils::Device>,
    // called with each buffer a command or dispatch is about to write (see `Device::on_write`)
    write_hook: std::sync::OnceLock<WriteHook>,
    // run once the GPU is idle, just before the device is destroyed (see `Device::on_teardown`)
    teardowns: Mutex<Vec<Teardown>>,
    features: Features,
    // reads compiled pipelines' statistics where the device can: every pipeline's under STATISTICS_ENV, else those
    // whose spec asks (`PipelineSpec::resident`)
    pub(crate) executable_properties: Option<ash::khr::pipeline_executable_properties::Device>,
    properties: vk::PhysicalDeviceProperties,
    // shared memory the driver keeps from a workgroup using workgroup-scope matrices (0 without cm2)
    matrix_shared_reserve: u32,
    // where compiled pipelines persist, under the user's cache directory
    pub(crate) pipeline_cache_dir: Option<std::path::PathBuf>,
    // set by `shut_down`: the device is gone, so what drops after leaks and what records fails
    pub(crate) shut: std::sync::atomic::AtomicBool,
    // immutable physical-device unit counts cached on first query to avoid per-dispatch Vulkan property queries
    compute_units: std::sync::OnceLock<Option<u32>>,
    unit_threads: std::sync::OnceLock<Option<u32>>,
    // the compute unit's limits, probed on first ask (see `Device::unit_limits`)
    #[cfg(feature = "residency")]
    pub(crate) unit_limits: std::sync::OnceLock<Option<crate::UnitLimits>>,
}

/// A pipeline's name and the executables its driver compiled, with their statistics.
pub type PipelineStatistics = (&'static str, Arc<[crate::Executable]>);

/// What [`Device::on_write`] calls with each buffer about to be written.
pub type WriteHook = Box<dyn Fn(vk::Buffer) + Send + Sync>;
/// What [`Device::on_teardown`] runs on the idle device before destroying it.
pub type Teardown = Box<dyn FnOnce(&ash::Device) + Send>;

/// The optional features [`Device::open`] enables where the device has them.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// VK_KHR_cooperative_matrix with 16 x 16 x 16 f16 multiplies into f32, for kernels whose subgroups are this wide
    /// (pinned per pipeline with VK_EXT_subgroup_size_control where the device's default differs).
    pub cooperative_matrix: Option<u32>,
    /// With `cooperative_matrix`: int8 multiplies into int32, 16 x 16 x 16 on RDNA3 (AMD devices without
    /// VK_EXT_shader_float8), 16 x 16 x 32 on NVIDIA's (its only int8 depth).
    pub int8_cooperative_matrix: bool,
    /// With `cooperative_matrix`: NVIDIA's cooperative matrix 2 with every feature, the decode vector and device
    /// addresses (Vulkan 1.3; its shaders are SPIR-V 1.6).
    pub cooperative_matrix2: bool,
    /// Where compiled pipelines persist across runs, under the user's cache directory (`$XDG_CACHE_HOME` or
    /// `~/.cache`); none when unset.
    pub pipeline_cache_dir: Option<std::path::PathBuf>,
}

/// A cooperative-matrix multiply the device offers: A (m x k) times B (k x n) plus C, and the scope sharing it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatrixShape {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a: vk::ComponentTypeKHR,
    pub b: vk::ComponentTypeKHR,
    pub c: vk::ComponentTypeKHR,
    pub result: vk::ComponentTypeKHR,
    pub scope: vk::ScopeKHR,
}

/// The optional features a device opened with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Features {
    pub cooperative_matrix: bool,
    /// Cooperative-matrix pipelines must pin their subgroup width (VK_EXT_subgroup_size_control).
    pub subgroup_pinned: bool,
    pub int8_cooperative_matrix: bool,
    /// The depth (K) of `int8_cooperative_matrix`'s 16 x 16 products: 16 or 32, 0 without them.
    pub int8_matrix_depth: u32,
    pub cooperative_matrix2: bool,
    /// Pipelines carry the driver's statistics ([`STATISTICS_ENV`]).
    pub statistics: bool,
    /// int8 arithmetic in shaders (shaderInt8), with `cooperative_matrix` wherever the device has it, so int8 matrix
    /// shapes can be tried whatever `int8_cooperative_matrix` (one vendor's layout) says.
    pub shader_int8: bool,
    /// f16 arithmetic in shaders (shaderFloat16), wherever the device has it.
    pub shader_float16: bool,
    /// Every shader's f32 `fma` rounds once (VK_KHR_shader_fma), wherever the device has it; elsewhere a driver may split
    /// one into a multiply and an add.
    pub fused_fma: bool,
    /// With `cooperative_matrix`, wherever the device has them: bf16 (VK_KHR_shader_bfloat16) and fp8
    /// (VK_EXT_shader_float8) types and matrices.
    pub bfloat16_matrix: bool,
    pub float8_matrix: bool,
    /// The subgroup width cooperative-matrix kernels are written for (pinned where `subgroup_pinned`).
    pub matrix_subgroup: Option<u32>,
}

/// NVIDIA's cooperative matrix 2 sizes for one set of operand types (VK_NV_cooperative_matrix2): any multiple of the
/// granularities, at subgroup scope or across a workgroup of `workgroup_invocations`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlexibleShape {
    pub m_granularity: u32,
    pub n_granularity: u32,
    pub k_granularity: u32,
    pub a: vk::ComponentTypeKHR,
    pub b: vk::ComponentTypeKHR,
    pub c: vk::ComponentTypeKHR,
    pub result: vk::ComponentTypeKHR,
    pub saturating: bool,
    pub scope: vk::ScopeKHR,
    pub workgroup_invocations: u32,
}

// VkCooperativeMatrixFlexibleDimensionsPropertiesNV, past ash's headers
#[repr(C)]
#[derive(Clone, Copy)]
struct FlexibleDimensions {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    m_granularity: u32,
    n_granularity: u32,
    k_granularity: u32,
    a_type: vk::ComponentTypeKHR,
    b_type: vk::ComponentTypeKHR,
    c_type: vk::ComponentTypeKHR,
    result_type: vk::ComponentTypeKHR,
    saturating_accumulation: vk::Bool32,
    scope: vk::ScopeKHR,
    workgroup_invocations: u32,
}
const FLEXIBLE_DIMENSIONS: vk::StructureType = vk::StructureType::from_raw(1_000_593_001);
type FlexibleDimensionsFn =
    unsafe extern "system" fn(vk::PhysicalDevice, *mut u32, *mut FlexibleDimensions) -> vk::Result;

/// Appends commands to the stream's open command buffer; see [`Device::record`]. Each dispatch is ordered after the
/// ones before it.
pub struct Recorder<'a> {
    pub(crate) context: &'a Device,
    pub(crate) buffer: vk::CommandBuffer,
    // the stream and the number of the batch it records into
    pub(crate) stream: usize,
    // the capture it records into, 0 for none
    capture: u64,
    // the stream is the transfer queue's, whose barriers name transfer stages alone
    transfer_only: bool,
    pub(crate) serial: u64,
    waits: RefCell<Vec<(usize, u64)>>,
    retained: RefCell<Vec<Retained>>,
    pub(crate) dispatches: Cell<usize>,
    // pipelines with statistics dispatched so far, each once (only under STATISTICS_ENV)
    pub(crate) pipelines: RefCell<Vec<PipelineStatistics>>,
    // the pipelines dispatched and their units, while a bench records (`track_units`)
    pub(crate) units: RefCell<Option<Vec<(&'static str, crate::Unit)>>>,
    pub(crate) work: Cell<u64>,
    queries: Option<vk::QueryPool>,
    profiled: RefCell<Vec<crate::stream::Profiled>>,
    // the shape and multiply-adds the next profiled dispatch reports, set by its op
    shape: RefCell<Option<(String, u64)>>,
    // why the next profiled dispatch's op turned down a faster kernel, set by its op
    fallback: RefCell<Option<String>>,
    // the bytes the next profiled dispatch reads and writes, set by its op
    profile_bytes: Cell<u64>,
    profile_host_bytes: Cell<u64>,
    profile_traffic: Cell<u64>,
    // whether a barrier went in since the last profiled dispatch: the next one waited on the ones before
    barriered: Cell<bool>,
    // barriers recorded, for comparing variants' ordering
    barriers: Cell<usize>,
    // the barrier the commands so far owe the next one
    owed: Cell<Option<crate::stream::Owed>>,
    hazards: RefCell<crate::stream::Hazards>,
}

// devices whose profiles print what they gathered since their last window at exit: a process may exit without
// dropping its device, and a short run's whole profile is in that window
static PROFILED: Mutex<Vec<std::sync::Weak<Device>>> = Mutex::new(Vec::new());

fn profile_at_exit(device: &Arc<Device>) {
    let mut profiled = PROFILED
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if profiled.is_empty() {
        crate::stream::at_exit(print_profiles_at_exit);
    }
    profiled.push(Arc::downgrade(device));
}

extern "C" fn print_profiles_at_exit() {
    let profiled = std::mem::take(
        &mut *PROFILED
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()),
    );
    for device in profiled.iter().filter_map(std::sync::Weak::upgrade) {
        for lane in &device.lanes {
            // a stream another thread holds as the process exits is left as it is
            let Ok(mut stream) = lane.stream.try_lock() else {
                continue;
            };
            // the batches still running hold the window's last timestamps
            if stream.reap(&device.device, true).is_ok() {
                drop(stream.profile.take());
            }
        }
    }
}

impl Device {
    /// The preferred device ([`devices`]' first) that takes compute work and imports host memory, with no optional
    /// features.
    pub fn new() -> Result<Arc<Self>> {
        Self::open(0, &Options::default())
    }

    /// [`devices`]' `ordinal`th device, with the optional features `options` asks for where it has them.
    pub fn open(ordinal: usize, options: &Options) -> Result<Arc<Self>> {
        let labels = std::env::var_os(crate::stream::LABELS_ENV).is_some();
        let (entry, instance) = open_instance(labels)?;
        // a clone of the loader kept here: a failed device drops its own, and the instance is destroyed through it
        match Self::with_instance(entry.clone(), instance.clone(), ordinal, options) {
            Ok(device) => {
                #[cfg(feature = "bench")]
                device.measure_profile_peaks()?;
                if device.lanes.iter().any(|lane| {
                    lane.stream
                        .lock()
                        .expect("vulkan stream poisoned")
                        .profile
                        .is_some()
                }) {
                    profile_at_exit(&device);
                }
                Ok(device)
            }
            Err(err) => {
                // SAFETY: nothing was created from the instance that is still alive
                unsafe { instance.destroy_instance(None) };
                Err(err)
            }
        }
    }

    // while profiling each dispatch: the peaks the profile's planner reads kernels against, its own runs dropped
    #[cfg(feature = "bench")]
    fn measure_profile_peaks(self: &Arc<Self>) -> Result<()> {
        if std::env::var_os(crate::stream::PROFILE_ENV).is_none()
            || crate::stream::profile_batches_only()
        {
            return Ok(());
        }
        let bench = crate::Bench::new(self)?;
        let roofline = bench.roofline()?;
        eprintln!("vulkan hardware, {}:\n{roofline}", self.device_name());
        let peaks = roofline.peaks(bench.floor(PEAKS_FLOOR_REPS)?);
        let context = crate::counters::context_wanted().then(|| {
            crate::counters::ContextCounters::open(self)
                .map(Arc::new)
                .inspect_err(|why| eprintln!("vulkan profile counters: none ({why})"))
                .ok()
        });
        for lane in &self.lanes {
            let mut stream = lane.stream.lock().expect("stream poisoned");
            if let Some(profile) = stream.profile.as_mut() {
                profile.take();
                profile.peaks = Some(peaks.clone());
                profile.context = context.clone().flatten();
            }
        }
        Ok(())
    }

    fn with_instance(
        entry: ash::Entry,
        instance: ash::Instance,
        ordinal: usize,
        options: &Options,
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
        let pin = options
            .cooperative_matrix
            .and_then(|width| coop_subgroup(&instance, physical, width));
        let has_coop = pin.is_some() && coop_matrix_f16(&entry, &instance, physical);
        let pin_subgroup = has_coop && pin == Some(SubgroupPin::Required);
        let int8_depth = if has_coop && options.int8_cooperative_matrix {
            int8_matrix_depth(&entry, &instance, physical, properties.vendor_id)
        } else {
            0
        };
        let has_int8_coop = int8_depth > 0;
        let shader_int8 = has_coop && supports_shader_int8(&instance, physical);
        let shader_float16 = has_coop || supports_shader_float16(&instance, physical);
        let (has_bf16, has_fp8) = if has_coop {
            matrix_types(&instance, physical)
        } else {
            (false, false)
        };
        let has_cm2 = has_coop
            && options.cooperative_matrix2
            && properties.api_version >= vk::API_VERSION_1_3
            && coop_matrix2(&instance, physical);
        let matrix_shared_reserve = if has_cm2 {
            matrix_shared_reserve(&instance, physical)
        } else {
            0
        };
        // a profile's query pools reset from the host, so the GPU's reset of each batch's pool stays out of its timings
        let host_query_reset = std::env::var_os(crate::stream::PROFILE_ENV).is_some() && {
            let mut supported = vk::PhysicalDeviceVulkan12Features::default();
            let mut features2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut supported);
            // SAFETY: `physical` came from this instance, and the chained struct outlives the call
            unsafe { instance.get_physical_device_features2(physical, &mut features2) };
            supported.host_query_reset == vk::TRUE
        };
        // the profile reads each pipeline's registers and shared memory for its workgroups a compute unit
        // the driver reports compiled pipelines' statistics: a resident spec's always, every one's when asked
        let executable = executable_info(&instance, physical);
        let statistics = (std::env::var_os(STATISTICS_ENV).is_some()
            || std::env::var_os(crate::stream::PROFILE_ENV).is_some())
            && executable;
        let mut extensions = REQUIRED_EXTENSIONS.map(CStr::as_ptr).to_vec();
        if executable {
            extensions.push(ash::khr::pipeline_executable_properties::NAME.as_ptr());
        }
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
        if has_bf16 {
            extensions.push(BFLOAT16_NAME.as_ptr());
        }
        if has_fp8 {
            extensions.push(SHADER_FLOAT8_NAME.as_ptr());
        }
        let fused_fma = fused_f32_fma(&instance, physical);
        if fused_fma {
            extensions.push(SHADER_FMA_NAME.as_ptr());
        }
        let mut fma_features = ShaderFmaFeatures::with(vk::TRUE);
        let mut bf16_features = Bfloat16Features::with(vk::TRUE);
        let mut fp8_features = Float8Features::with(vk::TRUE);
        let mut size_control =
            vk::PhysicalDeviceSubgroupSizeControlFeatures::default().subgroup_size_control(true);
        let mut features11 =
            vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
            .timeline_semaphore(true)
            .host_query_reset(host_query_reset)
            .shader_float16(shader_float16)
            .shader_int8(has_int8_coop || shader_int8)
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
        if has_bf16 {
            create = create.push_next(&mut bf16_features);
        }
        if has_fp8 {
            create = create.push_next(&mut fp8_features);
        }
        if fused_fma {
            create = create.push_next(&mut fma_features);
        }
        let mut executable_features =
            vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default()
                .pipeline_executable_info(true);
        if executable {
            create = create.push_next(&mut executable_features);
        }
        // SAFETY: the create info and everything it points to outlive the call
        let device = unsafe { instance.create_device(physical, &create, None)? };
        // SAFETY: the device was created from this instance
        let memory_properties = unsafe { instance.get_physical_device_memory_properties(physical) };
        let host_memory = ash::ext::external_memory_host::Device::new(&instance, &device);
        let push_descriptor = ash::khr::push_descriptor::Device::new(&instance, &device);
        let executable_properties = executable
            .then(|| ash::khr::pipeline_executable_properties::Device::new(&instance, &device));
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
        let labels = std::env::var_os(crate::stream::LABELS_ENV)
            .is_some()
            .then(|| ash::ext::debug_utils::Device::new(&instance, &device));
        let features = Features {
            cooperative_matrix: has_coop,
            subgroup_pinned: pin_subgroup,
            int8_cooperative_matrix: has_int8_coop,
            int8_matrix_depth: int8_depth,
            cooperative_matrix2: has_cm2,
            statistics,
            shader_int8: has_int8_coop || shader_int8,
            shader_float16,
            fused_fma,
            bfloat16_matrix: has_bf16,
            float8_matrix: has_fp8,
            matrix_subgroup: options.cooperative_matrix.filter(|_| has_coop),
        };
        Ok(Arc::new_cyclic(|_me| Self {
            #[cfg(feature = "bench")]
            me: _me.clone(),
            labels,
            properties,
            pipeline_cache_dir: options.pipeline_cache_dir.clone(),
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
            pooled_live_bytes: std::sync::atomic::AtomicU64::new(0),
            pooled_high_water: std::sync::atomic::AtomicU64::new(0),
            arena_cap: std::sync::atomic::AtomicU64::new(crate::memory::initial_arena_cap()),
            memory_diagnostics: Mutex::default(),
            name,
            lanes,
            transfer_lane,
            queue_families,
            assigned: Mutex::default(),
            next_stream: AtomicUsize::new(0),
            pool: Mutex::new(BufferPool::new(unified)),
            arena: Mutex::new(crate::arena::Arena::default()),
            write_hook: std::sync::OnceLock::new(),
            teardowns: Mutex::default(),
            features,
            executable_properties,
            matrix_shared_reserve,
            shut: std::sync::atomic::AtomicBool::new(false),
            compute_units: std::sync::OnceLock::new(),
            unit_threads: std::sync::OnceLock::new(),
            #[cfg(feature = "residency")]
            unit_limits: std::sync::OnceLock::new(),
        }))
    }

    #[cfg(feature = "bench")]
    pub(crate) fn arc(&self) -> Option<Arc<Device>> {
        self.me.upgrade()
    }

    /// Calls `hook` with every buffer a copy, fill, write or dispatch is about to write, from then on: for a cache of
    /// derived data that a write makes stale. Set once; a second hook is refused.
    pub fn on_write(&self, hook: WriteHook) -> Result<()> {
        self.write_hook
            .set(hook)
            .map_err(|_| Error::Invalid("the device's write hook is set already".into()))
    }

    // tells the write hook that `buffer` is about to be written
    pub(crate) fn written(&self, buffer: vk::Buffer) {
        if let Some(hook) = self.write_hook.get() {
            hook(buffer);
        }
    }

    /// Runs `teardown` once the GPU is idle, just before the device is destroyed (its last reference dropping, or
    /// [`Self::shut_down`]): for pipelines and other objects made with [`Self::raw`].
    pub fn on_teardown(&self, teardown: Teardown) {
        self.teardowns
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(teardown);
    }

    /// The optional features the device opened with.
    pub fn features(&self) -> Features {
        self.features
    }

    /// The shared memory a workgroup may declare: the device's, less the driver's reserve where the shader uses
    /// workgroup-scope cooperative matrices (VK_NV_cooperative_matrix2).
    pub fn shared_memory_limit(&self, workgroup_matrices: bool) -> u32 {
        let max = self.properties.limits.max_compute_shared_memory_size;
        if workgroup_matrices {
            max.saturating_sub(self.matrix_shared_reserve)
        } else {
            max
        }
    }

    /// A shader's shared memory from its SPIR-V (none where a length is a specialization expression) and its limit here.
    pub fn shared_memory(&self, spirv: &[u8], values: &[u32]) -> Result<(Option<u64>, u32)> {
        let code = ash::util::read_spv(&mut std::io::Cursor::new(spirv))
            .map_err(|err| Error::Invalid(format!("SPIR-V: {err}")))?;
        let shared = crate::units::shared_memory(&code, values);
        Ok((
            shared.bytes,
            self.shared_memory_limit(shared.workgroup_matrices),
        ))
    }

    /// The device's properties: its limits, vendor and IDs.
    pub fn properties(&self) -> &vk::PhysicalDeviceProperties {
        &self.properties
    }

    /// Whether GLSL's `packHalf2x16` rounds to nearest even here, as every pipeline's
    /// [`crate::PACK_HALF_RTE_CONSTANT`] says: NVIDIA's does; RADV's truncates, and others are not known to round.
    pub fn pack_half_rounds_even(&self) -> bool {
        self.properties.vendor_id == NVIDIA_VENDOR_ID
    }

    /// The `ash` device, for what the runtime does not wrap: pipelines of one's own, queries, extension calls.
    pub fn raw(&self) -> &ash::Device {
        &self.device
    }

    #[cfg(feature = "bench")]
    pub(crate) fn entry(&self) -> &ash::Entry {
        &self._entry
    }

    /// The instance the device was opened from.
    pub fn instance(&self) -> &ash::Instance {
        &self.instance
    }

    /// The physical device behind it.
    pub fn physical(&self) -> vk::PhysicalDevice {
        self.physical
    }

    /// Every cooperative-matrix shape the device multiplies (VK_KHR_cooperative_matrix), as the driver lists them.
    pub fn cooperative_matrix_shapes(&self) -> Vec<MatrixShape> {
        let coop = ash::khr::cooperative_matrix::Instance::new(&self._entry, &self.instance);
        // SAFETY: `physical` came from this instance
        unsafe { coop.get_physical_device_cooperative_matrix_properties(self.physical) }
            .unwrap_or_default()
            .iter()
            .map(|p| MatrixShape {
                m: p.m_size,
                n: p.n_size,
                k: p.k_size,
                a: p.a_type,
                b: p.b_type,
                c: p.c_type,
                result: p.result_type,
                scope: p.scope,
            })
            .collect()
    }

    /// NVIDIA's flexible cooperative-matrix sizes (VK_NV_cooperative_matrix2), as the driver lists them; none without
    /// the extension.
    pub fn cooperative_matrix_flexible_shapes(&self) -> Vec<FlexibleShape> {
        // SAFETY: `physical` came from this instance
        let extensions = unsafe {
            self.instance
                .enumerate_device_extension_properties(self.physical)
        }
        .unwrap_or_default();
        if !extensions
            .iter()
            .any(|ext| ext.extension_name_as_c_str() == Ok(COOP_MATRIX2_NAME))
        {
            return Vec::new();
        }
        // SAFETY: the name is the extension's entry point, whose signature FlexibleDimensionsFn mirrors
        let Some(query) = (unsafe {
            self._entry.get_instance_proc_addr(
                self.instance.handle(),
                c"vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV".as_ptr(),
            )
        }) else {
            return Vec::new();
        };
        // SAFETY: as above
        let query: FlexibleDimensionsFn = unsafe { std::mem::transmute(query) };
        let mut count = 0u32;
        // SAFETY: a count query with no output array
        if unsafe { query(self.physical, &mut count, std::ptr::null_mut()) } != vk::Result::SUCCESS
        {
            return Vec::new();
        }
        let empty = FlexibleDimensions {
            s_type: FLEXIBLE_DIMENSIONS,
            p_next: std::ptr::null_mut(),
            m_granularity: 0,
            n_granularity: 0,
            k_granularity: 0,
            a_type: vk::ComponentTypeKHR::default(),
            b_type: vk::ComponentTypeKHR::default(),
            c_type: vk::ComponentTypeKHR::default(),
            result_type: vk::ComponentTypeKHR::default(),
            saturating_accumulation: vk::FALSE,
            scope: vk::ScopeKHR::default(),
            workgroup_invocations: 0,
        };
        let mut raw = vec![empty; count as usize];
        // SAFETY: `raw` holds `count` structs with their sType set
        let result = unsafe { query(self.physical, &mut count, raw.as_mut_ptr()) };
        if result != vk::Result::SUCCESS && result != vk::Result::INCOMPLETE {
            return Vec::new();
        }
        raw.truncate(count as usize);
        raw.iter()
            .map(|p| FlexibleShape {
                m_granularity: p.m_granularity,
                n_granularity: p.n_granularity,
                k_granularity: p.k_granularity,
                a: p.a_type,
                b: p.b_type,
                c: p.c_type,
                result: p.result_type,
                saturating: p.saturating_accumulation == vk::TRUE,
                scope: p.scope,
                workgroup_invocations: p.workgroup_invocations,
            })
            .collect()
    }

    /// The device's PCI address (domain, bus, device, function), where the driver gives it (VK_EXT_pci_bus_info).
    pub fn pci_address(&self) -> Option<[u32; 4]> {
        // SAFETY: `physical` came from this instance
        let extensions = unsafe {
            self.instance
                .enumerate_device_extension_properties(self.physical)
        }
        .unwrap_or_default();
        if !extensions
            .iter()
            .any(|ext| ext.extension_name_as_c_str() == Ok(PCI_BUS_INFO_NAME))
        {
            return None;
        }
        let mut bus = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut bus);
        // SAFETY: as above, and the chained struct outlives the call
        unsafe {
            self.instance
                .get_physical_device_properties2(self.physical, &mut props)
        };
        Some([
            bus.pci_domain,
            bus.pci_bus,
            bus.pci_device,
            bus.pci_function,
        ])
    }

    /// Sets the upper bound (in bytes) on total arena blocks this device will open. An explicit
    /// `VULKAN_KIT_ARENA_CAP_MB` environment override takes precedence over larger values.
    pub fn set_arena_cap(&self, bytes: u64) {
        let env_cap = crate::memory::initial_arena_cap();
        let cap = bytes.min(env_cap);
        self.arena_cap.store(cap, Ordering::Relaxed);
    }

    /// Current arena growth cap in bytes (`u64::MAX` when uncapped).
    pub fn arena_cap(&self) -> u64 {
        self.arena_cap.load(Ordering::Relaxed)
    }

    /// Total bytes currently held by arena blocks.
    pub fn arena_bytes(&self) -> u64 {
        self.arena
            .lock()
            .expect("vulkan arena poisoned")
            .total_bytes()
    }

    /// Peak live pooled (activation and scratch) bytes observed on this device.
    pub fn activation_high_water_bytes(&self) -> u64 {
        self.pooled_high_water.load(Ordering::Relaxed)
    }

    pub(crate) fn note_pooled_acquire(&self, bytes: u64) {
        let live = self.pooled_live_bytes.fetch_add(bytes, Ordering::Relaxed) + bytes;
        self.pooled_high_water.fetch_max(live, Ordering::Relaxed);
        if crate::memory::memory_report_target().is_some() {
            let phase = crate::stream::current_phase().unwrap_or("default");
            self.memory_diagnostics
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .note_phase_bytes(phase, live);
        }
    }

    pub(crate) fn note_pooled_release(&self, bytes: u64) {
        let mut cur = self.pooled_live_bytes.load(Ordering::Relaxed);
        while let Err(next) = self.pooled_live_bytes.compare_exchange_weak(
            cur,
            cur.saturating_sub(bytes),
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            cur = next;
        }
    }

    pub(crate) fn note_room_wait_detail(&self, stream: usize, capacity: u64) {
        if crate::memory::memory_report_target().is_some() {
            self.memory_diagnostics
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .note_room_wait(stream, capacity);
        }
    }

    pub(crate) fn note_large_alloc(&self, bytes: u64, pooled: bool) {
        if crate::memory::memory_report_target().is_some() {
            let phase = crate::stream::current_phase().unwrap_or("default");
            self.memory_diagnostics
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .note_large_alloc(bytes, pooled, phase);
        }
    }

    /// Snapshot of device/pool/arena memory, fragmentation, waits for room, and largest allocation sites.
    pub fn memory_report(&self) -> crate::memory::MemoryReport {
        let arena = self.arena.lock().expect("vulkan arena poisoned").stats();
        let (pool_device_idle_bytes, pool_host_idle_bytes, pool_classes) = {
            let pool = self.pool.lock().expect("vulkan pool poisoned");
            (pool.device_bytes(), pool.host_bytes(), pool.class_summary())
        };
        let (phase_high_water, mut room_waits, large_allocs) = {
            let diag = self
                .memory_diagnostics
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let phases = diag
                .phase_high_water
                .iter()
                .map(|(&p, &b)| (p, b))
                .collect();
            let waits = diag
                .room_waits
                .iter()
                .map(|(&(s, sz), &c)| (s, sz, c))
                .collect::<Vec<_>>();
            (phases, waits, diag.large_allocs.clone())
        };
        room_waits.sort_by(|a, b| b.2.cmp(&a.2).then(b.1.cmp(&a.1)));
        crate::memory::MemoryReport {
            device_held_bytes: self.device_bytes.load(Ordering::Relaxed),
            device_free_bytes: self.device_free(),
            pooled_live_bytes: self.pooled_live_bytes.load(Ordering::Relaxed),
            pooled_high_water_bytes: self.pooled_high_water.load(Ordering::Relaxed),
            arena_cap_bytes: self.arena_cap(),
            arena,
            pool_device_idle_bytes,
            pool_host_idle_bytes,
            pool_classes,
            phase_high_water,
            room_waits,
            large_allocs,
        }
    }

    fn flush_memory_report(&self) {
        let Some(target) = crate::memory::memory_report_target() else {
            return;
        };
        let report = self.memory_report().to_string();
        if target == "1" {
            eprint!("{report}");
        } else if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(target)
        {
            use std::io::Write;
            let _ = write!(file, "{report}");
        }
    }

    /// The device's compute units (NVIDIA SMs, AMD CUs), where its driver says: a dispatch of fewer
    /// workgroups leaves some idle.
    pub fn compute_units(&self) -> Option<u32> {
        *self.compute_units.get_or_init(|| {
            // SAFETY: `physical` came from this instance
            let extensions = unsafe {
                self.instance
                    .enumerate_device_extension_properties(self.physical)
            }
            .unwrap_or_default();
            let has = |name: &CStr| {
                extensions
                    .iter()
                    .any(|ext| ext.extension_name_as_c_str() == Ok(name))
            };
            let mut nv = vk::PhysicalDeviceShaderSMBuiltinsPropertiesNV::default();
            let mut amd = vk::PhysicalDeviceShaderCorePropertiesAMD::default();
            let mut props = vk::PhysicalDeviceProperties2::default();
            if has(SM_BUILTINS_NAME) {
                props = props.push_next(&mut nv);
            }
            if has(AMD_CORE_NAME) {
                props = props.push_next(&mut amd);
            }
            // SAFETY: as above, each chained struct's extension is supported, and they outlive the call
            unsafe {
                self.instance
                    .get_physical_device_properties2(self.physical, &mut props)
            };
            let amd_units = amd.shader_engine_count
                * amd.shader_arrays_per_engine_count
                * amd.compute_units_per_shader_array;
            [nv.shader_sm_count, amd_units].into_iter().find(|&n| n > 0)
        })
    }

    /// A compute unit's invocations at once (NVIDIA's warps an SM), where its driver says.
    pub fn unit_threads(&self) -> Option<u32> {
        *self.unit_threads.get_or_init(|| {
            // SAFETY: `physical` came from this instance
            let extensions = unsafe {
                self.instance
                    .enumerate_device_extension_properties(self.physical)
            }
            .unwrap_or_default();
            if !extensions
                .iter()
                .any(|ext| ext.extension_name_as_c_str() == Ok(SM_BUILTINS_NAME))
            {
                return None;
            }
            let mut nv = vk::PhysicalDeviceShaderSMBuiltinsPropertiesNV::default();
            let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut nv);
            // SAFETY: as above, and the chained struct outlives the call
            unsafe {
                self.instance
                    .get_physical_device_properties2(self.physical, &mut props)
            };
            Some(nv.shader_warps_per_sm * 32).filter(|&n| n > 0)
        })
    }

    /// The width of the device's compute subgroups as dispatched without pinning.
    pub fn subgroup_size(&self) -> u32 {
        let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
        let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);
        // SAFETY: `physical` came from this instance, and the chained struct outlives the call
        unsafe {
            self.instance
                .get_physical_device_properties2(self.physical, &mut props)
        };
        subgroup.subgroup_size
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
    /// buffer pool's idle device memory, which an allocation frees first, and the arena's free ranges; `None` on a
    /// unified device.
    pub fn device_memory(&self) -> Option<(u64, u64)> {
        if self.unified {
            return None;
        }
        let idle = self
            .pool
            .lock()
            .expect("vulkan pool poisoned")
            .device_bytes();
        let ranges = self
            .arena
            .lock()
            .expect("vulkan arena poisoned")
            .free_bytes();
        Some((self.heap_size, self.device_free() + idle + ranges))
    }

    /// Whether the device's memory is the host's (an iGPU, or a CPU device), so its buffers are mapped host RAM.
    pub fn is_unified(&self) -> bool {
        self.unified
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

    // stream `index`, recording into this thread's capture where it has one there
    fn lock_stream(&self, index: usize) -> std::sync::MutexGuard<'_, Stream> {
        let stream = self.lanes[index].stream.lock();
        let mut stream = stream.expect("vulkan stream poisoned");
        stream.select(self.open_capture(index));
        stream
    }

    fn try_lock_stream(&self, index: usize) -> Option<std::sync::MutexGuard<'_, Stream>> {
        let mut stream = self.lanes[index].stream.try_lock().ok()?;
        stream.select(self.open_capture(index));
        Some(stream)
    }

    // the number of the capture this thread records on stream `index`, 0 for none
    fn open_capture(&self, index: usize) -> u64 {
        let here = std::ptr::from_ref(self) as usize;
        let open = OPEN_CAPTURE
            .get()
            .filter(|c| c.device == here && c.stream == index);
        open.map_or(0, |c| c.number)
    }

    // as [`Self::open_capture`], on the stream this thread records on
    pub(crate) fn current_capture(&self) -> u64 {
        self.open_capture(self.current_stream())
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
        let mut stream = self.lock_stream(index);
        self.live()?;
        self.reclaim(lane, &mut stream)?;
        let capturing = stream.captured.is_some();
        let batch = stream.open(&self.device)?;
        let recorder = Recorder {
            context: self,
            buffer: batch.buffer,
            stream: index,
            capture: self.open_capture(index),
            transfer_only: Some(index) == self.transfer_lane,
            serial: batch.serial,
            waits: RefCell::new(Vec::new()),
            retained: RefCell::new(Vec::new()),
            dispatches: Cell::new(0),
            pipelines: RefCell::default(),
            units: RefCell::new(None),
            work: Cell::new(0),
            queries: batch.queries,
            profiled: RefCell::new(std::mem::take(&mut batch.profiled)),
            shape: RefCell::new(None),
            fallback: RefCell::new(None),
            profile_bytes: Cell::new(0),
            profile_host_bytes: Cell::new(0),
            profile_traffic: Cell::new(0),
            barriered: Cell::new(false),
            barriers: Cell::new(0),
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
            match self.try_lock_stream(index) {
                Some(mut stream) => {
                    if stream.submitted < serial {
                        self.flush_lane(index, &mut stream)?;
                    }
                }
                None => std::thread::yield_now(),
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

    /// Submits what this thread's stream recorded without waiting for it.
    pub fn flush(&self) -> Result<()> {
        let index = self.current_stream();
        let mut stream = self.lock_stream(index);
        self.live()?;
        self.flush_lane(index, &mut stream)
    }

    /// Submits what this thread's stream recorded and waits for the GPU to finish everything submitted on it.
    pub fn synchronize(&self) -> Result<()> {
        let index = self.current_stream();
        let mut stream = self.lock_stream(index);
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

    /// Starts capturing what this thread records, after finishing what its stream ran before: until
    /// [`Self::end_capture`], its batches are kept rather than submitted, and waiting for the GPU fails, while other
    /// threads' work on the stream runs. The commands
    /// must neither read results back nor depend on host data written per step outside buffers the caller rewrites
    /// before each [`Self::replay`].
    pub fn begin_capture(&self) -> Result<()> {
        let index = self.current_stream();
        let mut stream = self.lock_stream(index);
        self.live()?;
        if OPEN_CAPTURE.get().is_some() {
            return Err(crate::Error::Capture("began inside another capture"));
        }
        self.flush_lane(index, &mut stream)?;
        stream.reap(&self.device, true)?;
        let number = 1 + CAPTURES.fetch_add(1, Ordering::Relaxed);
        stream.begin_capture(number);
        OPEN_CAPTURE.set(Some(OpenCapture {
            device: std::ptr::from_ref(self) as usize,
            stream: index,
            number,
        }));
        Ok(())
    }

    /// Whether this thread is capturing.
    pub fn capturing(&self) -> bool {
        self.current_capture() != 0
    }

    /// Fails an upload of `bytes` from the host while this thread captures: a replay would copy the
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

    /// The commands this thread recorded since [`Self::begin_capture`], with everything they use, and the thread
    /// submitting again.
    pub fn end_capture(self: &Arc<Self>) -> Result<Capture> {
        let index = self.current_stream();
        let stream = self.lock_stream(index);
        self.end_capture_on(index, stream)
    }

    /// Ends this thread's capture, if it has one, and discards it; safe to call while a panic unwinds.
    pub fn discard_capture(self: &Arc<Self>) {
        let index = self.current_stream();
        // a panic under the lock has lost the stream anyway
        if self.capturing()
            && let Ok(mut stream) = self.lanes[index].stream.lock()
        {
            stream.select(self.open_capture(index));
            // the caller has the failure that led here
            let _ = self.end_capture_on(index, stream);
        }
    }

    fn end_capture_on(
        self: &Arc<Self>,
        index: usize,
        mut stream: std::sync::MutexGuard<'_, Stream>,
    ) -> Result<Capture> {
        if stream.captured.is_none() {
            return Err(crate::Error::Capture("ended without beginning"));
        }
        OPEN_CAPTURE.set(None);
        let waits = !stream.open_waits().is_empty();
        let batches = stream.end_capture(&self.device)?;
        drop(stream);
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
        let _span = crate::host_span("kit replay submit");
        let index = capture.inner.stream;
        let lane = &self.lanes[index];
        let mut stream = self.lock_stream(index);
        self.live()?;
        if stream.captured.is_some() {
            return Err(crate::Error::Capture("replays inside a capture"));
        }
        {
            let _flush = crate::host_span("kit replay: open batch submit");
            self.flush_lane(index, &mut stream)?;
        }
        {
            let _reap = crate::host_span("kit replay: reap");
            stream.reap(&self.device, false)?;
        }
        let _submit = crate::host_span("kit replay: queue submit");
        let serial = stream.submit_replay(
            &self.device,
            &capture.inner.buffers,
            capture.inner.clone(),
            capture.inner.profiles.clone(),
            &|bits| {
                self.memory_type(
                    bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )
            },
        )?;
        lane.submitted.store(serial, Ordering::Release);
        Ok(())
    }

    /// The profile this thread's stream gathered since the last take, after synchronizing: each kernel's name,
    /// dispatches and GPU nanoseconds (empty unless [`crate::PROFILE_ENV`] is set).
    pub fn take_profile(&self) -> Result<Vec<(&'static str, u64, f64)>> {
        self.synchronize()?;
        let mut stream = self.lock_stream(self.current_stream());
        Ok(stream
            .profile
            .as_mut()
            .map(|p| p.take())
            .unwrap_or_default())
    }

    /// [`Self::synchronize`] on every stream.
    pub fn synchronize_all(&self) -> Result<()> {
        for index in 0..self.lanes.len() {
            let mut stream = self.lock_stream(index);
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
            let Some(mut stream) = self.try_lock_stream(index) else {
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
        let Some(mut stream) = self.try_lock_stream(self.current_stream()) else {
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

// whether a recording (`VULKAN_KIT_RECORD`) wants each dispatch's profile label
fn recording() -> bool {
    #[cfg(feature = "bench")]
    return crate::record::wanted();
    #[cfg(not(feature = "bench"))]
    false
}

thread_local! {
    // when this thread recorded its last profiled dispatch
    static LAST_PROFILED: Cell<Option<std::time::Instant>> = const { Cell::new(None) };
}

impl Recorder<'_> {
    // a timestamp after `kernel`'s dispatch, while profiling and the batch's pool has room
    /// While profiling, the shape and multiply-adds the next dispatch reports (its op's main one).
    pub fn profile_shape(&self, shape: impl FnOnce() -> String, macs: usize) {
        if self.queries.is_some() || recording() {
            *self.shape.borrow_mut() = Some((shape(), macs as u64));
        }
    }

    #[cfg(feature = "bench")]
    pub(crate) fn pending_shape(&self) -> Option<String> {
        self.shape.borrow().as_ref().map(|(shape, _)| shape.clone())
    }

    // runs `f` (commands recorded ahead of the next dispatch on the side) without its profile marks reaching them
    #[cfg(feature = "bench")]
    pub(crate) fn beside_next_dispatch(&self, f: impl FnOnce()) {
        let shape = self.shape.borrow_mut().take();
        let fallback = self.fallback.borrow_mut().take();
        let bytes = self.profile_bytes.replace(0);
        let host_bytes = self.profile_host_bytes.replace(0);
        let traffic = self.profile_traffic.replace(0);
        f();
        *self.shape.borrow_mut() = shape;
        *self.fallback.borrow_mut() = fallback;
        self.profile_bytes.set(bytes);
        self.profile_host_bytes.set(host_bytes);
        self.profile_traffic.set(traffic);
    }

    /// While profiling, why the next dispatch's op chose it over a faster kernel it has (a gate the call fails): the
    /// profile totals the time each kernel spends turned down for each reason.
    pub fn profile_fallback(&self, reason: impl FnOnce() -> String) {
        if self.queries.is_some() || recording() {
            *self.fallback.borrow_mut() = Some(reason());
        }
    }

    /// While profiling, the bytes the next dispatch reads and writes (its op's estimate), read against the device's
    /// bandwidth in the profile's planner.
    pub fn profile_bytes(&self, bytes: usize) {
        if self.queries.is_some() {
            self.profile_bytes.set(bytes as u64);
        }
    }

    /// While profiling, the bytes the next dispatch actually moves through device memory, where its op knows them and
    /// they pass its [`Self::profile_bytes`] (tiles re-read per workgroup, partials written and read back): the planner
    /// gives them as a multiple of the useful bytes and a share of the read bandwidth, which says whether the kernel's
    /// own traffic is its limit.
    pub fn profile_traffic(&self, bytes: usize) {
        if self.queries.is_some() {
            self.profile_traffic.set(bytes as u64);
        }
    }

    /// While profiling, the bytes the next dispatch reads from host memory over the bus (beside its
    /// [`Self::profile_bytes`]), read against the bus's measured rate.
    pub fn profile_host_bytes(&self, bytes: usize) {
        if self.queries.is_some() {
            self.profile_host_bytes.set(bytes as u64);
        }
    }

    pub(crate) fn profile(
        &self,
        kernel: &'static str,
        unit: crate::Unit,
        groups: u64,
        footprint: crate::Footprint,
    ) {
        // spent on this dispatch whether or not it is timed (a recording labels dispatches unprofiled)
        let shape = self.shape.borrow_mut().take();
        let fallback = self.fallback.borrow_mut().take();
        let Some(pool) = self.queries else {
            return;
        };
        if crate::stream::profile_batches_only() {
            return;
        }
        let now = std::time::Instant::now();
        // the host time since this thread's previous dispatch: its recording, and any wait the host did in between
        let host = LAST_PROFILED
            .with(|last| last.replace(Some(now)))
            .map_or(0.0, |last| (now - last).as_nanos() as f64);
        let bytes = self.profile_bytes.replace(0);
        let host_bytes = self.profile_host_bytes.replace(0);
        let traffic = self.profile_traffic.replace(0);
        let mut profiled = self.profiled.borrow_mut();
        if profiled.len() + 1 >= crate::stream::PROFILE_QUERIES as usize {
            return;
        }
        let waited = self.barriered.replace(false);
        let decline = crate::stream::current_decline();
        profiled.push(crate::stream::Profiled {
            kernel,
            unit,
            shape,
            fallback,
            decline,
            bytes,
            host_bytes,
            waited,
            host,
            groups,
            traffic,
            footprint,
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
    pub fn copy(&self, src: vk::Buffer, src_at: u64, dst: vk::Buffer, dst_at: u64, size: u64) {
        let region = vk::BufferCopy::default()
            .src_offset(src_at)
            .dst_offset(dst_at)
            .size(size);
        self.context.written(dst);
        crate::stream::note_access(src, false);
        crate::stream::note_access(dst, true);
        self.transfer("copy", |device, buffer| {
            // SAFETY: the command buffer is recording, and the caller retains both buffers
            unsafe { device.cmd_copy_buffer(buffer, src, dst, &[region]) }
        });
    }

    /// Writes `bytes` (a multiple of 4, at most 65,536) at `at` in `dst` from the command buffer itself, ordered as
    /// [`Self::copy`].
    pub fn update(&self, dst: vk::Buffer, at: u64, bytes: &[u8]) {
        self.context.written(dst);
        crate::stream::note_access(dst, true);
        crate::stream::note_upload(bytes.len());
        self.transfer("update", |device, buffer| {
            // SAFETY: the command buffer is recording, and the caller retains `dst`
            unsafe { device.cmd_update_buffer(buffer, dst, at, bytes) }
        });
    }

    /// Copies ranges of `src` into several buffers (each region: destination, its byte offset, the offset in `src`, the
    /// length) between one pair of barriers, ordered as [`Self::copy`].
    pub fn copies(&self, src: vk::Buffer, regions: &[(vk::Buffer, u64, u64, u64)]) {
        for &(dst, ..) in regions {
            self.context.written(dst);
        }
        self.transfer("copies", |device, buffer| {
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
    pub fn fill(&self, dst: vk::Buffer, size: u64, word: u32) {
        self.fill_range(dst, 0, size, word);
    }

    /// [`Self::fill`] from byte `at` (a multiple of 4).
    pub fn fill_range(&self, dst: vk::Buffer, at: u64, size: u64, word: u32) {
        self.context.written(dst);
        crate::stream::note_access(dst, true);
        self.transfer("fill", |device, buffer| {
            // SAFETY: as above
            unsafe { device.cmd_fill_buffer(buffer, dst, at, size, word) }
        });
    }

    // a transfer command ordered with the compute work on either side, profiled as `name` (its own row, so its time is
    // not charged to the next dispatch)
    fn transfer(&self, name: &'static str, command: impl FnOnce(&ash::Device, vk::CommandBuffer)) {
        let all = self.all_stages();
        // after everything before it, whatever the commands before owe
        self.owe(all);
        self.settle(all);
        command(&self.context.device, self.buffer);
        self.profile(name, crate::Unit::Transfer, 0, crate::Footprint::default());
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
        self.barriers.set(self.barriers.get() + 1);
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

    /// Barriers recorded through it so far.
    pub fn barriers(&self) -> usize {
        self.barriers.get()
    }

    /// The pipelines dispatched through it so far, each once, with their compiled statistics: empty unless
    /// [`STATISTICS_ENV`] is set.
    pub fn pipelines(&self) -> Vec<PipelineStatistics> {
        self.pipelines.borrow().clone()
    }

    /// The pipelines dispatched through it so far, each once, with their units: empty outside a bench's recording.
    pub fn units(&self) -> Vec<(&'static str, crate::Unit)> {
        self.units.borrow().clone().unwrap_or_default()
    }

    // from here on, notes each pipeline dispatched and its unit
    #[cfg(feature = "bench")]
    pub(crate) fn track_units(&self) {
        self.units.borrow_mut().get_or_insert_with(Vec::new);
    }

    /// Commands (dispatches, copies, fills) recorded through it so far.
    pub fn commands(&self) -> usize {
        self.dispatches.get()
    }

    /// The command buffer it appends to, for commands the runtime does not wrap; follow each with
    /// [`Self::full_barrier`] where later work depends on it.
    pub fn command_buffer(&self) -> vk::CommandBuffer {
        self.buffer
    }

    /// Orders everything recorded after after everything recorded before, whatever either touches.
    pub fn full_barrier(&self) {
        let all = self.all_stages();
        self.owe(all);
        self.settle(all);
    }

    /// Makes the next command wait for everything recorded before it, with the barrier recorded only once one follows.
    pub(crate) fn owe_all(&self) {
        self.owe(self.all_stages());
    }

    fn all_stages(&self) -> crate::stream::Owed {
        if self.transfer_only {
            crate::stream::Owed::TRANSFER
        } else {
            crate::stream::Owed::ALL
        }
    }

    /// The stream it records on: below [`Device::streams`], or the transfer queue's ([`Device::streams`] itself).
    pub fn stream(&self) -> usize {
        self.stream
    }

    /// The device it records for.
    pub fn device(&self) -> &Device {
        self.context
    }

    /// Counts `macs` multiply-adds toward the batch's work, which bounds how much one submit holds.
    pub fn add_work(&self, macs: u64) {
        self.work.set(self.work.get().saturating_add(macs));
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
        if self.capture != 0
            && let Some(held) = resource.downcast_ref::<crate::memory::Held>()
        {
            held.mark_captured(self.capture);
        }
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

impl Device {
    /// Whether [`Self::shut_down`] has run: the device is gone.
    pub fn is_shut(&self) -> bool {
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
            .map(|mut stream| {
                stream.select(0);
                stream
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
            wait_for_driver_analysis();
            let teardowns = std::mem::take(
                &mut *self
                    .teardowns
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()),
            );
            for teardown in teardowns {
                teardown(&self.device);
            }
            for stream in streams.iter_mut() {
                stream.destroy(&self.device);
            }
            pool.destroy(&self.device);
            self.arena
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .destroy(&self.device);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

// the CPU ticks (user + system) of the driver's analysis threads, `None` where there are none
#[cfg(target_os = "linux")]
fn driver_analysis_ticks() -> Option<u64> {
    let mut found = false;
    let mut ticks = 0;
    for task in std::fs::read_dir("/proc/self/task").ok()?.flatten() {
        let path = task.path();
        let named = std::fs::read_to_string(path.join("comm")).is_ok_and(|comm| {
            let comm = comm.trim_end();
            comm.starts_with(DRIVER_THREAD_PREFIX) && comm.ends_with(DRIVER_ANALYSIS_SUFFIX)
        });
        let Some(stat) = named
            .then(|| std::fs::read_to_string(path.join("stat")).ok())
            .flatten()
        else {
            continue;
        };
        // utime and stime: the 12th and 13th fields after the parenthesized name, which may hold spaces
        let fields = stat.rsplit_once(')').map_or("", |(_, rest)| rest);
        let mut fields = fields.split_whitespace().skip(11);
        let mut next = || {
            fields
                .next()
                .and_then(|f| f.parse::<u64>().ok())
                .unwrap_or(0)
        };
        ticks += next() + next();
        found = true;
    }
    found.then_some(ticks)
}

#[cfg(not(target_os = "linux"))]
fn driver_analysis_ticks() -> Option<u64> {
    None
}

// waits, up to the cap, for the driver's analysis threads to stop using CPU: they compile pipelines in the background
// after creation, and Vulkan has no call that waits for them
fn wait_for_driver_analysis() {
    let Some(mut last) = driver_analysis_ticks() else {
        return;
    };
    let start = std::time::Instant::now();
    let mut still = 0;
    while still < DRIVER_IDLE_POLLS && start.elapsed() < DRIVER_IDLE_CAP {
        std::thread::sleep(DRIVER_IDLE_POLL);
        let Some(ticks) = driver_analysis_ticks() else {
            return;
        };
        if ticks == last {
            still += 1;
        } else {
            still = 0;
            last = ticks;
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        if self.is_shut() {
            return;
        }
        let mut streams = self.lock_streams();
        let mut pool = self
            .pool
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.flush_memory_report();
        // SAFETY: the last reference is dropping, so nothing else records or uses the device
        unsafe { self.destroy(&mut streams, &mut pool) };
        crate::count::flush_dispatch_report();
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SubgroupPin {
    // compute subgroups are already as wide as asked
    Default,
    // they can be made so per pipeline (VK_EXT_subgroup_size_control)
    Required,
}

// how the device's compute subgroups come to be `width` wide, if they can
fn coop_subgroup(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    width: u32,
) -> Option<SubgroupPin> {
    let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
    let mut control = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut props = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut subgroup)
        .push_next(&mut control);
    // SAFETY: `physical` came from this instance, and the chained structs outlive the call
    unsafe { instance.get_physical_device_properties2(physical, &mut props) };
    if subgroup.subgroup_size == width {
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
        && (control.min_subgroup_size..=control.max_subgroup_size).contains(&width)
        && control
            .required_subgroup_size_stages
            .contains(vk::ShaderStageFlags::COMPUTE))
    .then_some(SubgroupPin::Required)
}

// whether shaders may do int8 arithmetic (shaderInt8)
fn supports_shader_float16(instance: &ash::Instance, physical: vk::PhysicalDevice) -> bool {
    let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut features12);
    // SAFETY: `physical` came from this instance, and the chained struct outlives the call
    unsafe { instance.get_physical_device_features2(physical, &mut features) };
    features12.shader_float16 == vk::TRUE
}

fn supports_shader_int8(instance: &ash::Instance, physical: vk::PhysicalDevice) -> bool {
    let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut features12);
    // SAFETY: `physical` came from this instance, and the chained struct outlives the call
    unsafe { instance.get_physical_device_features2(physical, &mut features) };
    features12.shader_int8 == vk::TRUE
}

// whether the device multiplies 16 x 16 x 16 f16 matrices into f32 on its matrix cores (VK_KHR_cooperative_matrix),
// with 16-bit arithmetic and the Vulkan memory model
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
const NVIDIA_VENDOR_ID: u32 = 0x10de;
// RDNA4 has it and a blocked accumulator layout; RDNA3 does not
const SHADER_FLOAT8_NAME: &CStr = c"VK_EXT_shader_float8";

// the depth of the int8 16 x 16 products the kernels take here: RDNA3's 16 (AMD without float8, whose later parts
// differ), NVIDIA's 32; 0 elsewhere or without shaderInt8
fn int8_matrix_depth(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    vendor: u32,
) -> u32 {
    let depth = match vendor {
        AMD_VENDOR_ID => 16,
        NVIDIA_VENDOR_ID => 32,
        _ => return 0,
    };
    // SAFETY: `physical` came from this instance
    let extensions =
        unsafe { instance.enumerate_device_extension_properties(physical) }.unwrap_or_default();
    if vendor == AMD_VENDOR_ID
        && extensions
            .iter()
            .any(|ext| ext.extension_name_as_c_str() == Ok(SHADER_FLOAT8_NAME))
    {
        return 0;
    }
    let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut features12);
    // SAFETY: as above, and the chained struct outlives the call
    unsafe { instance.get_physical_device_features2(physical, &mut features) };
    if features12.shader_int8 == vk::FALSE {
        return 0;
    }
    let coop = ash::khr::cooperative_matrix::Instance::new(entry, instance);
    // SAFETY: as above
    let shapes = unsafe { coop.get_physical_device_cooperative_matrix_properties(physical) }
        .unwrap_or_default();
    let listed = shapes.iter().any(|p| {
        (p.m_size, p.n_size, p.k_size) == (16, 16, depth)
            && p.a_type == vk::ComponentTypeKHR::SINT8
            && p.b_type == vk::ComponentTypeKHR::SINT8
            && p.c_type == vk::ComponentTypeKHR::SINT32
            && p.result_type == vk::ComponentTypeKHR::SINT32
            && p.scope == vk::ScopeKHR::SUBGROUP
    });
    if listed { depth } else { 0 }
}

const BFLOAT16_NAME: &CStr = c"VK_KHR_shader_bfloat16";
// VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR and ..._SHADER_FLOAT8_FEATURES_EXT, past ash's headers
const BFLOAT16_FEATURES: vk::StructureType = vk::StructureType::from_raw(1_000_141_000);
const FLOAT8_FEATURES: vk::StructureType = vk::StructureType::from_raw(1_000_567_000);

// VkPhysicalDeviceShaderBfloat16FeaturesKHR
#[repr(C)]
struct Bfloat16Features {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    types: vk::Bool32,
    dot_product: vk::Bool32,
    matrix: vk::Bool32,
}

impl Bfloat16Features {
    fn with(value: vk::Bool32) -> Self {
        Self {
            s_type: BFLOAT16_FEATURES,
            p_next: std::ptr::null_mut(),
            types: value,
            // bf16 dot products are not asked for (no kernel takes them, and devices with bf16 matrices may lack them)
            dot_product: vk::FALSE,
            matrix: value,
        }
    }
}

// VkPhysicalDeviceShaderFloat8FeaturesEXT
#[repr(C)]
struct Float8Features {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    types: vk::Bool32,
    matrix: vk::Bool32,
}

impl Float8Features {
    fn with(value: vk::Bool32) -> Self {
        Self {
            s_type: FLOAT8_FEATURES,
            p_next: std::ptr::null_mut(),
            types: value,
            matrix: value,
        }
    }
}

// SAFETY: repr(C) Vulkan structures led by their sType and pNext
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for Bfloat16Features {}
unsafe impl vk::ExtendsDeviceCreateInfo for Bfloat16Features {}
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for Float8Features {}
unsafe impl vk::ExtendsDeviceCreateInfo for Float8Features {}

// whether the device has bf16 and fp8 types with cooperative matrices of them
fn matrix_types(instance: &ash::Instance, physical: vk::PhysicalDevice) -> (bool, bool) {
    // SAFETY: `physical` came from this instance
    let extensions =
        unsafe { instance.enumerate_device_extension_properties(physical) }.unwrap_or_default();
    let has = |name| {
        extensions
            .iter()
            .any(|ext| ext.extension_name_as_c_str() == Ok(name))
    };
    let mut bf16 = Bfloat16Features::with(vk::FALSE);
    let mut fp8 = Float8Features::with(vk::FALSE);
    let mut features = vk::PhysicalDeviceFeatures2::default();
    if has(BFLOAT16_NAME) {
        features = features.push_next(&mut bf16);
    }
    if has(SHADER_FLOAT8_NAME) {
        features = features.push_next(&mut fp8);
    }
    // SAFETY: as above, and the chained structs outlive the call
    unsafe { instance.get_physical_device_features2(physical, &mut features) };
    (
        bf16.types == vk::TRUE && bf16.matrix == vk::TRUE,
        fp8.types == vk::TRUE && fp8.matrix == vk::TRUE,
    )
}

const SHADER_FMA_NAME: &CStr = c"VK_KHR_shader_fma";
// VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FMA_FEATURES_KHR, past ash's headers
const SHADER_FMA_FEATURES: vk::StructureType = vk::StructureType::from_raw(1_000_579_000);

// VkPhysicalDeviceShaderFmaFeaturesKHR
#[repr(C)]
struct ShaderFmaFeatures {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    float16: vk::Bool32,
    float32: vk::Bool32,
    float64: vk::Bool32,
}

impl ShaderFmaFeatures {
    fn with(float32: vk::Bool32) -> Self {
        Self {
            s_type: SHADER_FMA_FEATURES,
            p_next: std::ptr::null_mut(),
            float16: vk::FALSE,
            float32,
            float64: vk::FALSE,
        }
    }
}

// SAFETY: a repr(C) Vulkan structure led by its sType and pNext
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for ShaderFmaFeatures {}
unsafe impl vk::ExtendsDeviceCreateInfo for ShaderFmaFeatures {}

// whether the device has an f32 fma its driver may not split
fn fused_f32_fma(instance: &ash::Instance, physical: vk::PhysicalDevice) -> bool {
    // SAFETY: `physical` came from this instance
    let extensions =
        unsafe { instance.enumerate_device_extension_properties(physical) }.unwrap_or_default();
    if !extensions
        .iter()
        .any(|ext| ext.extension_name_as_c_str() == Ok(SHADER_FMA_NAME))
    {
        return false;
    }
    let mut fma = ShaderFmaFeatures::with(vk::FALSE);
    let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut fma);
    // SAFETY: as above, and the chained struct outlives the call
    unsafe { instance.get_physical_device_features2(physical, &mut features) };
    fma.float32 == vk::TRUE
}

const PCI_BUS_INFO_NAME: &CStr = c"VK_EXT_pci_bus_info";
const SM_BUILTINS_NAME: &CStr = c"VK_NV_shader_sm_builtins";
const AMD_CORE_NAME: &CStr = c"VK_AMD_shader_core_properties";

const COOP_MATRIX2_NAME: &CStr = c"VK_NV_cooperative_matrix2";
// VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV, past ash's headers
const COOP_MATRIX2_FEATURES: vk::StructureType = vk::StructureType::from_raw(1_000_593_000);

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

// whether the device reports compiled pipelines' statistics (VK_KHR_pipeline_executable_properties)
fn executable_info(instance: &ash::Instance, physical: vk::PhysicalDevice) -> bool {
    // SAFETY: `physical` came from this instance
    let extensions =
        unsafe { instance.enumerate_device_extension_properties(physical) }.unwrap_or_default();
    let named = extensions.iter().any(|ext| {
        ext.extension_name_as_c_str() == Ok(ash::khr::pipeline_executable_properties::NAME)
    });
    let mut supported = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
    let mut features2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut supported);
    // SAFETY: as above, and the chained struct outlives the call
    unsafe { instance.get_physical_device_features2(physical, &mut features2) };
    named && supported.pipeline_executable_info == vk::TRUE
}

// whether the device has NVIDIA's cooperative matrix 2 with every feature (the decode vector too),
// and device addresses
// VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_PROPERTIES_NV, past ash's headers
const COOP_MATRIX2_PROPERTIES: vk::StructureType = vk::StructureType::from_raw(1_000_593_002);

// VkPhysicalDeviceCooperativeMatrix2PropertiesNV
#[repr(C)]
struct CoopMatrix2Properties {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    workgroup_scope_max_workgroup_size: u32,
    flexible_dimensions_max_dimension: u32,
    workgroup_scope_reserved_shared_memory: u32,
}

// SAFETY: a repr(C) Vulkan structure led by its sType and pNext
unsafe impl vk::ExtendsPhysicalDeviceProperties2 for CoopMatrix2Properties {}

fn matrix_shared_reserve(instance: &ash::Instance, physical: vk::PhysicalDevice) -> u32 {
    let mut cm2 = CoopMatrix2Properties {
        s_type: COOP_MATRIX2_PROPERTIES,
        p_next: std::ptr::null_mut(),
        workgroup_scope_max_workgroup_size: 0,
        flexible_dimensions_max_dimension: 0,
        workgroup_scope_reserved_shared_memory: 0,
    };
    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut cm2);
    // SAFETY: `physical` came from this instance, and the chained struct outlives the call
    unsafe { instance.get_physical_device_properties2(physical, &mut props) };
    cm2.workgroup_scope_reserved_shared_memory
}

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
// NVIDIA's shader disk cache: a pipeline it serves runs some kernels 5-15x slower for a while after load, until the
// driver swaps in a binary it compiles in the background (#1265); the kit's own pipeline cache carries load without it
const NVIDIA_DISK_CACHE_ENV: &str = "__GL_SHADER_DISK_CACHE";
const NVIDIA_DISK_CACHE_OFF: &str = "0";

// turns the driver's disk cache off for the process unless the user set it, before the driver first loads
fn configure_driver_caches() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if std::env::var_os(NVIDIA_DISK_CACHE_ENV).is_none() {
            // SAFETY: std's readers take the lock set_var holds; a C reader racing it would need another thread calling
            // getenv at this moment, and the Vulkan driver, the one that reads this variable, is not loaded yet
            unsafe { std::env::set_var(NVIDIA_DISK_CACHE_ENV, NVIDIA_DISK_CACHE_OFF) };
        }
    });
}

pub(crate) fn open_instance(labels: bool) -> Result<(ash::Entry, ash::Instance)> {
    configure_driver_caches();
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
pub(crate) struct Eligible {
    pub(crate) physical: vk::PhysicalDevice,
    pub(crate) family: u32,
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
pub(crate) fn eligible(instance: &ash::Instance) -> Result<Vec<Eligible>> {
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

/// Set to have the driver report each pipeline's compiled statistics (registers, spills; VK_KHR_pipeline_executable_
/// properties): [`crate::Pipeline::statistics`], and beside each variant a comparison times (the `bench` feature).
pub const STATISTICS_ENV: &str = "VULKAN_KIT_STATISTICS";

/// Set to print each host upload a capture makes, with its backtrace, rather than fail the capture.
pub const CAPTURE_TRACE_ENV: &str = "VULKAN_KIT_CAPTURE_TRACE";

/// A step's commands as [`Device::end_capture`] kept them, with every buffer they use, for [`Device::replay`].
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
    context: std::sync::Weak<Device>,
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
