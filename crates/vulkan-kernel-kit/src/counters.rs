//! Hardware counters on NVIDIA GPUs from NVIDIA's NvPerf runtime (`libnvperf_grfx_host.so`, the GitHub releases of
//! NVIDIA/nvperf-core, under NVIDIA's Nsight Perf SDK license), loaded at run time where it is found. Its periodic
//! sampler reads the device's counters every few microseconds while a kernel replays; its range profiler, which would
//! attribute counters per dispatch, does not complete on an RTX 3090 (driver 620.70.10) even as root, and as a user
//! the driver refuses its registers; in a profiled run, samples are attributed by their timestamps instead
//! ([`PROFILE_COUNTERS_ENV`]). Samples are device wide: another process's work on the GPU lands in them.

use std::ffi::{CStr, CString, c_char, c_void};
use std::path::PathBuf;

use ash::vk::Handle;

use crate::{Device, Result};

/// Set (to anything), [`Bench::compare`](crate::Bench::compare) and [`Bench::diagnose`](crate::Bench::diagnose) add the
/// hardware counters of each kernel they time.
pub const COUNTERS_ENV: &str = "VULKAN_KIT_COUNTERS";
/// The path of `libnvperf_grfx_host.so`; unset, the kit looks in its cache (`$XDG_CACHE_HOME`, else `~/.cache`, under
/// [`NVPERF_CACHE_DIR`]).
pub const NVPERF_ENV: &str = "VULKAN_KIT_NVPERF";
/// The runtime's directory under the cache home.
pub const NVPERF_CACHE_DIR: &str = "vulkan-kernel-kit/nvperf";
const NVPERF_LIBRARY: &str = "libnvperf_grfx_host.so";
const NVIDIA_VENDOR_ID: u32 = 0x10de;

const SAMPLE_INTERVAL_NS: u64 = 20_000;
// GPU time a measurement runs its work for: a few hundred samples
const WINDOW_NS: f64 = 5e6;
const MAX_RUNS: usize = 256;
const MAX_SAMPLES: u32 = 1 << 16;
// a sample issuing less than this share of the busiest sample's instructions is the GPU idle between submits
const IDLE_ISSUE_SHARE: f64 = 0.05;
// stall reasons under this many warps a issue stay off the printed line
const NOTABLE_STALL: f64 = 0.5;

const ACTIVITY_KIND_REALTIME_SAMPLED: u32 = 2;
const TRIGGER_SOURCE_GPU_TIME_INTERVAL: u32 = 3;
const RECORD_BUFFER_KEEP_OLDEST: u32 = 0;
const COUNTER_DATA_LINEAR: u32 = 0;
const SINGLE_PASS: usize = 1;

const ISSUE: &str = "smsp__issue_active.sum";
// percentages of peak, averaged over the busy samples
const SHARES: [(&str, &str); 3] = [
    (
        "warps active",
        "sm__warps_active.avg.pct_of_peak_sustained_active",
    ),
    (
        "issue",
        "smsp__issue_active.avg.pct_of_peak_sustained_active",
    ),
    ("DRAM", "dram__throughput.avg.pct_of_peak_sustained_elapsed"),
];
// warps stalled for each reason, summed and read per instruction issued; `long_scoreboard` itself needs two passes,
// its L1TEX part (global and local memory) one
const STALLS: [(&str, &str); 17] = [
    (
        "long scoreboard (l1tex)",
        "smsp__warps_issue_stalled_long_scoreboard_pipe_l1tex.sum",
    ),
    ("lg throttle", "smsp__warps_issue_stalled_lg_throttle.sum"),
    (
        "short scoreboard",
        "smsp__warps_issue_stalled_short_scoreboard.sum",
    ),
    (
        "mio throttle",
        "smsp__warps_issue_stalled_mio_throttle_pipe_mio.sum",
    ),
    ("wait", "smsp__warps_issue_stalled_wait.sum"),
    (
        "math pipe throttle",
        "smsp__warps_issue_stalled_math_pipe_throttle.sum",
    ),
    ("not selected", "smsp__warps_issue_stalled_not_selected.sum"),
    ("selected", "smsp__warps_issue_stalled_selected.sum"),
    ("barrier", "smsp__warps_issue_stalled_barrier.sum"),
    ("membar", "smsp__warps_issue_stalled_membar.sum"),
    (
        "branch resolving",
        "smsp__warps_issue_stalled_branch_resolving.sum",
    ),
    (
        "dispatch stall",
        "smsp__warps_issue_stalled_dispatch_stall.sum",
    ),
    (
        "no instruction",
        "smsp__warps_issue_stalled_no_instruction.sum",
    ),
    ("drain", "smsp__warps_issue_stalled_drain.sum"),
    ("tex throttle", "smsp__warps_issue_stalled_tex_throttle.sum"),
    ("imc miss", "smsp__warps_issue_stalled_imc_miss.sum"),
    ("misc", "smsp__warps_issue_stalled_misc.sum"),
];

/// What the counters showed while a kernel replayed.
#[derive(Clone, Debug)]
pub struct Counters {
    /// The busy samples read.
    pub samples: usize,
    /// `(name, percent of peak)`: warps active, instructions issued, DRAM throughput.
    pub shares: Vec<(&'static str, f64)>,
    /// `(reason, warps stalled per instruction issued)`, largest first.
    pub stalls: Vec<(&'static str, f64)>,
    /// Metrics the sampler cannot collect in one pass on this device.
    pub unavailable: Vec<&'static str>,
}

impl std::fmt::Display for Counters {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "  counters ({} samples):", self.samples)?;
        for (i, (name, pct)) in self.shares.iter().enumerate() {
            let sep = if i == 0 { " " } else { ", " };
            write!(f, "{sep}{name} {pct:.0}%")?;
        }
        write!(f, " of peak; warps stalled per issue:")?;
        for (i, (name, n)) in self
            .stalls
            .iter()
            .filter(|s| s.1 >= NOTABLE_STALL && s.0 != "selected")
            .enumerate()
        {
            let sep = if i == 0 { " " } else { ", " };
            write!(f, "{sep}{name} {n:.1}")?;
        }
        Ok(())
    }
}

macro_rules! params {
    ($name:ident { $($field:ident: $ty:ty),* $(,)? } last $last:ident) => {
        #[repr(C)]
        struct $name {
            struct_size: usize,
            priv_: *mut c_void,
            $($field: $ty),*
        }
        impl $name {
            fn new() -> Self {
                // SAFETY: plain C data whose documented initial state is all zero (null pointers, zero sizes)
                let mut p: Self = unsafe { std::mem::zeroed() };
                // the C headers' NVPA_STRUCT_SIZE: through the last field, without trailing padding
                p.struct_size = std::mem::offset_of!(Self, $last) + std::mem::size_of_val(&p.$last);
                p
            }
        }
    };
}

params!(InitializeHost {} last priv_);
params!(InitializeTarget {} last priv_);
params!(LoadDriver { instance: *mut c_void } last instance);
params!(GetDeviceIndex {
    physical_device: *mut c_void,
    sli_index: usize,
    device_index: usize,
    instance: *mut c_void,
    device: *mut c_void,
    get_instance_proc_addr: *const c_void,
    get_device_proc_addr: *const c_void,
} last get_device_proc_addr);
params!(GetNames { device_index: usize, device_name: *const c_char, chip_name: *const c_char } last chip_name);
params!(GetCounterAvailability { device_index: usize, image_size: usize, image: *mut u8 } last image);
params!(EvaluatorScratchSize { chip_name: *const c_char, scratch_size: usize, max_cached_metrics: usize }
    last max_cached_metrics);
params!(EvaluatorInitialize {
    scratch: *mut u8,
    scratch_size: usize,
    chip_name: *const c_char,
    counter_data: *const u8,
    counter_data_size: usize,
    evaluator: *mut c_void,
    max_cached_metrics: usize,
    availability: *const u8,
    availability_size: usize,
} last availability_size);
params!(EvaluatorDestroy { evaluator: *mut c_void } last evaluator);
params!(ConvertMetricName {
    evaluator: *mut c_void,
    metric_name: *const c_char,
    request: *mut EvalRequest,
    request_struct_size: usize,
} last request_struct_size);
params!(RawDependencies {
    evaluator: *mut c_void,
    requests: *const EvalRequest,
    num_requests: usize,
    request_struct_size: usize,
    request_stride: usize,
    raw: *mut *const c_char,
    num_raw: usize,
    optional_raw: *mut *const c_char,
    num_optional_raw: usize,
} last num_optional_raw);
params!(ConfigCreate { activity_kind: u32, chip_name: *const c_char, config: *mut c_void } last config);
params!(ConfigAvailability { config: *mut c_void, availability: *const u8 } last availability);
params!(ConfigBeginPassGroup { config: *mut c_void, max_pass_count: usize } last max_pass_count);
params!(ConfigAddMetrics { config: *mut c_void, requests: *const RawRequest, num_requests: usize }
    last num_requests);
params!(ConfigHandle { config: *mut c_void } last config);
params!(ConfigGenerate { config: *mut c_void, merge_all_pass_groups: u8 } last merge_all_pass_groups);
params!(ConfigPasses { config: *mut c_void, num_passes: usize } last num_passes);
params!(ConfigImage { config: *mut c_void, bytes_allocated: usize, buffer: *mut u8, bytes_copied: usize }
    last bytes_copied);
params!(BuilderCreate { builder: *mut c_void, chip_name: *const c_char } last chip_name);
params!(BuilderAddMetrics { builder: *mut c_void, requests: *const RawRequest, num_requests: usize }
    last num_requests);
params!(BuilderPrefix { builder: *mut c_void, bytes_allocated: usize, buffer: *mut u8, bytes_copied: usize }
    last bytes_copied);
params!(BuilderDestroy { builder: *mut c_void } last builder);
params!(RecordBufferSize {
    device_index: usize,
    config: *const u8,
    config_size: usize,
    max_undecoded_samples: usize,
    record_buffer_size: usize,
} last record_buffer_size);
params!(BeginSession {
    device_index: usize,
    max_undecoded_ranges: usize,
    trigger_sources: *const u32,
    num_trigger_sources: usize,
    sampling_interval: u64,
    record_buffer_size: usize,
    record_buffer_append_mode: u32,
} last record_buffer_append_mode);
params!(SetConfig { device_index: usize, config: *const u8, config_size: usize, pass_index: usize } last pass_index);
params!(DeviceOnly { device_index: usize } last device_index);
#[cfg(all(test, feature = "device-tests"))]
params!(GpuTimestamp { device_index: usize, timestamp: u64 } last timestamp);
params!(SampleTime { image: *const u8, range_index: usize, start: u64, end: u64 } last end);
params!(ImageSize { device_index: usize, options: *const ImageOptions, image_size: usize } last image_size);
params!(ImageInitialize { device_index: usize, options: *const ImageOptions, image: *mut u8, image_size: usize }
    last image_size);
params!(Decode {
    device_index: usize,
    image: *mut u8,
    image_size: usize,
    num_ranges: usize,
    do_not_drop_samples: u8,
    num_ranges_decoded: usize,
    record_buffer_overflow: u8,
    num_samples_dropped: usize,
    num_samples_merged: usize,
} last num_samples_merged);
params!(CounterDataInfo {
    image: *const u8,
    image_size: usize,
    num_total_ranges: usize,
    num_populated_ranges: usize,
    num_completed_ranges: usize,
} last num_completed_ranges);
params!(SetDeviceAttributes { evaluator: *mut c_void, image: *const u8, image_size: usize } last image_size);
params!(Evaluate {
    evaluator: *mut c_void,
    requests: *const EvalRequest,
    num_requests: usize,
    request_struct_size: usize,
    request_stride: usize,
    image: *const u8,
    image_size: usize,
    range_index: usize,
    rsvd: u8,
    values: *mut f64,
} last values);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct EvalRequest {
    metric_index: usize,
    metric_type: u8,
    rollup_op: u8,
    submetric: u16,
}
// through `submetric`, as the header's NVPW_MetricEvalRequest_STRUCT_SIZE
const EVAL_REQUEST_SIZE: usize = std::mem::offset_of!(EvalRequest, submetric) + 2;

#[repr(C)]
struct RawRequest {
    struct_size: usize,
    priv_: *mut c_void,
    metric_name: *const c_char,
    rsvd: u8,
    keep_instances: u8,
}
const RAW_REQUEST_SIZE: usize = std::mem::offset_of!(RawRequest, keep_instances) + 1;

#[repr(C)]
struct ImageOptions {
    struct_size: usize,
    prefix: *const u8,
    prefix_size: usize,
    max_samples: u32,
    append_mode: u32,
}
const IMAGE_OPTIONS_SIZE: usize = std::mem::offset_of!(ImageOptions, append_mode) + 4;

struct Api {
    lib: libloading::Library,
}

impl Api {
    fn call<P>(&self, name: &str, params: &mut P) -> std::result::Result<(), String> {
        let symbol = CString::new(name).expect("a symbol name without NUL");
        // SAFETY: every NVPW entry point takes one pointer to its params struct and returns an NVPA_Status
        let status = unsafe {
            let f = self
                .lib
                .get::<unsafe extern "C" fn(*mut c_void) -> u32>(symbol.as_bytes_with_nul())
                .map_err(|e| format!("{name}: {e}"))?;
            f((params as *mut P).cast())
        };
        match status {
            0 => Ok(()),
            s => Err(format!("{name} failed (NVPA status {s})")),
        }
    }
}

// a buffer NvPerf needs 8-aligned
struct Aligned(Vec<u64>);

impl Aligned {
    fn new(bytes: usize) -> Self {
        Self(vec![0; bytes.div_ceil(8)])
    }
    fn ptr(&mut self) -> *mut u8 {
        self.0.as_mut_ptr().cast()
    }
}

struct Group {
    // indices into the sampler's metrics; the first is ISSUE
    metrics: Vec<usize>,
    config: Aligned,
    config_size: usize,
    prefix: Aligned,
    prefix_size: usize,
}

struct Metric {
    name: &'static str,
    request: EvalRequest,
}

/// One device's periodic sampler with its metrics packed into single-pass configs.
pub(crate) struct Sampler {
    api: Api,
    device_index: usize,
    evaluator: *mut c_void,
    _scratch: Vec<u8>,
    metrics: Vec<Metric>,
    groups: Vec<Group>,
    unavailable: Vec<&'static str>,
}

// SAFETY: the evaluator is only used under the bench's lock on the sampler
unsafe impl Send for Sampler {}

pub(crate) fn wanted() -> bool {
    std::env::var_os(COUNTERS_ENV).is_some()
}

fn library_path() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os(NVPERF_ENV) {
        return Some(PathBuf::from(path));
    }
    let home = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))?;
    let path = home.join(NVPERF_CACHE_DIR).join(NVPERF_LIBRARY);
    path.exists().then_some(path)
}

impl Sampler {
    /// The sampler on `device`, or why there is none.
    pub(crate) fn open(device: &Device) -> std::result::Result<Self, String> {
        if device.properties().vendor_id != NVIDIA_VENDOR_ID {
            return Err("not an NVIDIA device".into());
        }
        let path = library_path().ok_or_else(|| {
            format!("no NvPerf runtime: set {NVPERF_ENV} to {NVPERF_LIBRARY} (NVIDIA/nvperf-core's releases)")
        })?;
        // SAFETY: NvPerf's runtime runs no initialisers that depend on the caller
        let lib = unsafe { libloading::Library::new(&path) }
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let api = Api { lib };
        api.call("NVPW_InitializeHost", &mut InitializeHost::new())?;
        api.call("NVPW_InitializeTarget", &mut InitializeTarget::new())?;
        let mut load = LoadDriver::new();
        load.instance = device.instance().handle().as_raw() as *mut c_void;
        api.call("NVPW_VK_LoadDriver", &mut load)?;
        let mut index = GetDeviceIndex::new();
        index.physical_device = device.physical().as_raw() as *mut c_void;
        index.instance = load.instance;
        index.device = device.raw().handle().as_raw() as *mut c_void;
        index.get_instance_proc_addr =
            device.entry().static_fn().get_instance_proc_addr as *const c_void;
        index.get_device_proc_addr =
            device.instance().fp_v1_0().get_device_proc_addr as *const c_void;
        api.call("NVPW_VK_Device_GetDeviceIndex", &mut index)?;
        let device_index = index.device_index;
        let mut names = GetNames::new();
        names.device_index = device_index;
        api.call("NVPW_Device_GetNames", &mut names)?;
        // SAFETY: the runtime's own NUL-terminated string, alive as long as it is loaded
        let chip = unsafe { CStr::from_ptr(names.chip_name) }.to_owned();

        let mut avail = GetCounterAvailability::new();
        avail.device_index = device_index;
        api.call(
            "NVPW_GPU_PeriodicSampler_GetCounterAvailability",
            &mut avail,
        )?;
        let mut availability = vec![0u8; avail.image_size];
        avail.image = availability.as_mut_ptr();
        api.call(
            "NVPW_GPU_PeriodicSampler_GetCounterAvailability",
            &mut avail,
        )?;

        let mut size = EvaluatorScratchSize::new();
        size.chip_name = chip.as_ptr();
        api.call(
            "NVPW_Device_MetricsEvaluator_CalculateScratchBufferSize",
            &mut size,
        )?;
        let mut scratch = vec![0u8; size.scratch_size];
        let mut init = EvaluatorInitialize::new();
        init.scratch = scratch.as_mut_ptr();
        init.scratch_size = scratch.len();
        init.chip_name = chip.as_ptr();
        init.availability = availability.as_ptr();
        init.availability_size = availability.len();
        api.call("NVPW_Device_MetricsEvaluator_Initialize", &mut init)?;
        let mut sampler = Self {
            api,
            device_index,
            evaluator: init.evaluator,
            _scratch: scratch,
            metrics: Vec::new(),
            groups: Vec::new(),
            unavailable: Vec::new(),
        };
        sampler.pack(&chip, &availability)?;
        Ok(sampler)
    }

    // a sampling session on group `g`'s config, sampling: its counter data image and the image's size
    fn begin(&mut self, g: usize) -> std::result::Result<(Aligned, usize), String> {
        let device_index = self.device_index;
        let group = &mut self.groups[g];
        let mut record = RecordBufferSize::new();
        record.device_index = device_index;
        record.config = group.config.ptr();
        record.config_size = group.config_size;
        record.max_undecoded_samples = MAX_SAMPLES as usize;
        self.api.call(
            "NVPW_GPU_PeriodicSampler_CalculateRecordBufferSize",
            &mut record,
        )?;
        let trigger = TRIGGER_SOURCE_GPU_TIME_INTERVAL;
        let mut begin = BeginSession::new();
        begin.device_index = device_index;
        begin.max_undecoded_ranges = 1;
        begin.trigger_sources = &trigger;
        begin.num_trigger_sources = 1;
        begin.sampling_interval = SAMPLE_INTERVAL_NS;
        begin.record_buffer_size = record.record_buffer_size;
        begin.record_buffer_append_mode = RECORD_BUFFER_KEEP_OLDEST;
        self.api
            .call("NVPW_GPU_PeriodicSampler_BeginSession_V2", &mut begin)?;
        let api = &self.api;
        let started = (|| {
            let mut set = SetConfig::new();
            set.device_index = device_index;
            set.config = group.config.ptr();
            set.config_size = group.config_size;
            api.call("NVPW_GPU_PeriodicSampler_SetConfig", &mut set)?;
            let options = ImageOptions {
                struct_size: IMAGE_OPTIONS_SIZE,
                prefix: group.prefix.ptr(),
                prefix_size: group.prefix_size,
                max_samples: MAX_SAMPLES,
                append_mode: COUNTER_DATA_LINEAR,
            };
            let mut size = ImageSize::new();
            size.device_index = device_index;
            size.options = &options;
            api.call(
                "NVPW_GPU_PeriodicSampler_CounterDataImage_CalculateSize",
                &mut size,
            )?;
            let mut image = Aligned::new(size.image_size);
            let mut init = ImageInitialize::new();
            init.device_index = device_index;
            init.options = &options;
            init.image = image.ptr();
            init.image_size = size.image_size;
            api.call(
                "NVPW_GPU_PeriodicSampler_CounterDataImage_Initialize",
                &mut init,
            )?;
            let mut start = DeviceOnly::new();
            start.device_index = device_index;
            api.call("NVPW_GPU_PeriodicSampler_StartSampling", &mut start)?;
            Ok((image, size.image_size))
        })();
        if started.is_err() {
            self.end_session();
        }
        started
    }

    fn end_session(&self) {
        let mut end = DeviceOnly::new();
        end.device_index = self.device_index;
        let _ = self
            .api
            .call("NVPW_GPU_PeriodicSampler_EndSession", &mut end);
    }

    // stops [`Self::begin`]'s sampling and ends its session: each sample's values of group `g`'s metrics, in order,
    // and its span on the sampler's clock (Vulkan's timestamps' clock, in ns)
    fn finish(
        &self,
        g: usize,
        mut image: Aligned,
        image_size: usize,
    ) -> std::result::Result<Vec<Timed>, String> {
        let mut read = || {
            let mut stop = DeviceOnly::new();
            stop.device_index = self.device_index;
            self.api
                .call("NVPW_GPU_PeriodicSampler_StopSampling", &mut stop)?;
            let mut decode = Decode::new();
            decode.device_index = self.device_index;
            decode.image = image.ptr();
            decode.image_size = image_size;
            decode.num_ranges = 1;
            self.api
                .call("NVPW_GPU_PeriodicSampler_DecodeCounters_V2", &mut decode)?;
            let mut info = CounterDataInfo::new();
            info.image = image.ptr();
            info.image_size = image_size;
            self.api
                .call("NVPW_PeriodicSampler_CounterData_GetInfo", &mut info)?;
            let mut attributes = SetDeviceAttributes::new();
            attributes.evaluator = self.evaluator;
            attributes.image = image.ptr();
            attributes.image_size = image_size;
            self.api
                .call("NVPW_MetricsEvaluator_SetDeviceAttributes", &mut attributes)?;
            let requests: Vec<EvalRequest> = self.groups[g]
                .metrics
                .iter()
                .map(|&m| self.metrics[m].request)
                .collect();
            let mut samples = Vec::with_capacity(info.num_completed_ranges);
            for range in 0..info.num_completed_ranges {
                let mut row = vec![0.0; requests.len()];
                let mut eval = Evaluate::new();
                eval.evaluator = self.evaluator;
                eval.requests = requests.as_ptr();
                eval.num_requests = requests.len();
                eval.request_struct_size = EVAL_REQUEST_SIZE;
                eval.request_stride = size_of::<EvalRequest>();
                eval.image = image.ptr();
                eval.image_size = image_size;
                eval.range_index = range;
                eval.values = row.as_mut_ptr();
                self.api
                    .call("NVPW_MetricsEvaluator_EvaluateToGpuValues", &mut eval)?;
                let mut time = SampleTime::new();
                time.image = image.ptr();
                time.range_index = range;
                self.api
                    .call("NVPW_PeriodicSampler_CounterData_GetSampleTime", &mut time)?;
                samples.push(Timed {
                    values: row,
                    start: time.start,
                    end: time.end,
                });
            }
            Ok(samples)
        };
        let samples = read();
        self.end_session();
        samples
    }

    /// The sampler's GPU clock now, in nanoseconds (in a session).
    #[cfg(all(test, feature = "device-tests"))]
    fn gpu_timestamp(&self) -> std::result::Result<u64, String> {
        let mut now = GpuTimestamp::new();
        now.device_index = self.device_index;
        self.api
            .call("NVPW_GPU_PeriodicSampler_GetGpuTimestamp", &mut now)?;
        Ok(now.timestamp)
    }

    // every known metric into single-pass groups, the first led by ISSUE (what tells its busy samples from idle ones);
    // a stall counter takes a pass to itself beside ISSUE, so stalls are read per GPU nanosecond and divided by ISSUE's
    fn pack(&mut self, chip: &CStr, availability: &[u8]) -> std::result::Result<(), String> {
        let wanted = std::iter::once(ISSUE)
            .chain(SHARES.iter().map(|s| s.1))
            .chain(STALLS.iter().map(|s| s.1));
        for name in wanted {
            let c_name = CString::new(name).expect("a metric name without NUL");
            let mut request = EvalRequest::default();
            let mut convert = ConvertMetricName::new();
            convert.evaluator = self.evaluator;
            convert.metric_name = c_name.as_ptr();
            convert.request = &mut request;
            convert.request_struct_size = EVAL_REQUEST_SIZE;
            match self.api.call(
                "NVPW_MetricsEvaluator_ConvertMetricNameToMetricEvalRequest",
                &mut convert,
            ) {
                Ok(()) => self.metrics.push(Metric { name, request }),
                Err(_) => self.unavailable.push(name),
            }
        }
        if self.metrics.first().map(|m| m.name) != Some(ISSUE) {
            return Err(format!("the sampler does not know {ISSUE}"));
        }
        let mut left: Vec<usize> = (1..self.metrics.len()).collect();
        let mut lead = vec![0];
        while !left.is_empty() {
            let mut group = lead.clone();
            let mut rest = Vec::new();
            for &m in &left {
                group.push(m);
                if self.passes(chip, availability, &group)? != SINGLE_PASS {
                    group.pop();
                    rest.push(m);
                }
            }
            if group.is_empty() {
                self.unavailable
                    .extend(rest.iter().map(|&m| self.metrics[m].name));
                break;
            }
            let (config, config_size, prefix, prefix_size) =
                self.build(chip, availability, &group)?;
            self.groups.push(Group {
                metrics: group,
                config,
                config_size,
                prefix,
                prefix_size,
            });
            left = rest;
            lead = Vec::new();
        }
        Ok(())
    }

    fn raw_counters(&self, group: &[usize]) -> std::result::Result<Vec<CString>, String> {
        let requests: Vec<EvalRequest> = group.iter().map(|&m| self.metrics[m].request).collect();
        let mut deps = RawDependencies::new();
        deps.evaluator = self.evaluator;
        deps.requests = requests.as_ptr();
        deps.num_requests = requests.len();
        deps.request_struct_size = EVAL_REQUEST_SIZE;
        deps.request_stride = size_of::<EvalRequest>();
        self.api
            .call("NVPW_MetricsEvaluator_GetMetricRawDependencies", &mut deps)?;
        let mut raw = vec![std::ptr::null::<c_char>(); deps.num_raw];
        deps.raw = raw.as_mut_ptr();
        self.api
            .call("NVPW_MetricsEvaluator_GetMetricRawDependencies", &mut deps)?;
        // SAFETY: names the evaluator owns, NUL-terminated; copied before it changes
        Ok(raw
            .iter()
            .map(|&p| unsafe { CStr::from_ptr(p) }.to_owned())
            .collect())
    }

    fn raw_requests(names: &[CString]) -> Vec<RawRequest> {
        names
            .iter()
            .map(|n| RawRequest {
                struct_size: RAW_REQUEST_SIZE,
                priv_: std::ptr::null_mut(),
                metric_name: n.as_ptr(),
                rsvd: 0,
                keep_instances: 0,
            })
            .collect()
    }

    // a config of `group`'s raw counters, built to the pass groups; destroyed by the caller via `ConfigHandle`
    fn config(
        &self,
        chip: &CStr,
        availability: &[u8],
        requests: &[RawRequest],
    ) -> std::result::Result<*mut c_void, String> {
        let mut create = ConfigCreate::new();
        create.activity_kind = ACTIVITY_KIND_REALTIME_SAMPLED;
        create.chip_name = chip.as_ptr();
        self.api
            .call("NVPW_Device_RawMetricsConfig_Create", &mut create)?;
        let config = create.config;
        let built = (|| {
            let mut avail = ConfigAvailability::new();
            avail.config = config;
            avail.availability = availability.as_ptr();
            self.api
                .call("NVPW_RawMetricsConfig_SetCounterAvailability", &mut avail)?;
            let mut begin = ConfigBeginPassGroup::new();
            begin.config = config;
            self.api
                .call("NVPW_RawMetricsConfig_BeginPassGroup", &mut begin)?;
            let mut add = ConfigAddMetrics::new();
            add.config = config;
            add.requests = requests.as_ptr();
            add.num_requests = requests.len();
            self.api
                .call("NVPW_RawMetricsConfig_AddMetrics", &mut add)?;
            let mut end = ConfigHandle::new();
            end.config = config;
            self.api
                .call("NVPW_RawMetricsConfig_EndPassGroup", &mut end)?;
            let mut generate = ConfigGenerate::new();
            generate.config = config;
            self.api
                .call("NVPW_RawMetricsConfig_GenerateConfigImage", &mut generate)
        })();
        if let Err(e) = built {
            self.destroy_config(config);
            return Err(e);
        }
        Ok(config)
    }

    fn destroy_config(&self, config: *mut c_void) {
        let mut destroy = ConfigHandle::new();
        destroy.config = config;
        let _ = self.api.call("NVPW_RawMetricsConfig_Destroy", &mut destroy);
    }

    fn passes(
        &self,
        chip: &CStr,
        availability: &[u8],
        group: &[usize],
    ) -> std::result::Result<usize, String> {
        let names = self.raw_counters(group)?;
        let requests = Self::raw_requests(&names);
        let config = self.config(chip, availability, &requests)?;
        let mut passes = ConfigPasses::new();
        passes.config = config;
        let counted = self
            .api
            .call("NVPW_RawMetricsConfig_GetNumPasses_V2", &mut passes);
        self.destroy_config(config);
        counted.map(|()| passes.num_passes)
    }

    fn build(
        &self,
        chip: &CStr,
        availability: &[u8],
        group: &[usize],
    ) -> std::result::Result<(Aligned, usize, Aligned, usize), String> {
        let names = self.raw_counters(group)?;
        let requests = Self::raw_requests(&names);
        let config = self.config(chip, availability, &requests)?;
        let image = (|| {
            let mut image = ConfigImage::new();
            image.config = config;
            self.api
                .call("NVPW_RawMetricsConfig_GetConfigImage", &mut image)?;
            let mut bytes = Aligned::new(image.bytes_copied);
            image.bytes_allocated = image.bytes_copied;
            image.buffer = bytes.ptr();
            self.api
                .call("NVPW_RawMetricsConfig_GetConfigImage", &mut image)?;
            Ok::<_, String>((bytes, image.bytes_copied))
        })();
        self.destroy_config(config);
        let (config_bytes, config_size) = image?;

        let mut create = BuilderCreate::new();
        create.chip_name = chip.as_ptr();
        self.api
            .call("NVPW_CounterDataBuilder_Create", &mut create)?;
        let builder = create.builder;
        let prefix = (|| {
            let mut add = BuilderAddMetrics::new();
            add.builder = builder;
            add.requests = requests.as_ptr();
            add.num_requests = requests.len();
            self.api
                .call("NVPW_CounterDataBuilder_AddMetrics", &mut add)?;
            let mut prefix = BuilderPrefix::new();
            prefix.builder = builder;
            self.api
                .call("NVPW_CounterDataBuilder_GetCounterDataPrefix", &mut prefix)?;
            let mut bytes = Aligned::new(prefix.bytes_copied);
            prefix.bytes_allocated = prefix.bytes_copied;
            prefix.buffer = bytes.ptr();
            self.api
                .call("NVPW_CounterDataBuilder_GetCounterDataPrefix", &mut prefix)?;
            Ok::<_, String>((bytes, prefix.bytes_copied))
        })();
        let mut destroy = BuilderDestroy::new();
        destroy.builder = builder;
        let _ = self
            .api
            .call("NVPW_CounterDataBuilder_Destroy", &mut destroy);
        let (prefix_bytes, prefix_size) = prefix?;
        Ok((config_bytes, config_size, prefix_bytes, prefix_size))
    }

    /// The counters while `run` replays one kernel, called (once per config) until its GPU time passes a few
    /// milliseconds; `run` returns the GPU nanoseconds it ran.
    pub(crate) fn measure(
        &mut self,
        run: &mut dyn FnMut() -> Result<f64>,
    ) -> Result<std::result::Result<Counters, String>> {
        let mut means = vec![f64::NAN; self.metrics.len()];
        let mut rates = vec![f64::NAN; self.metrics.len()];
        let mut samples = usize::MAX;
        for g in 0..self.groups.len() {
            let read = match self.measure_group(g, run)? {
                Ok(read) => read,
                Err(e) => return Ok(Err(e)),
            };
            samples = samples.min(read.busy);
            for (k, &m) in self.groups[g].metrics.iter().enumerate() {
                means[m] = read.means[k];
                rates[m] = read.totals[k] / read.ran_ns;
            }
        }
        let index = |name: &str| self.metrics.iter().position(|m| m.name == name);
        let shares = SHARES
            .iter()
            .filter_map(|&(label, name)| Some((label, means[index(name)?])))
            .collect();
        let issue_rate = rates[0];
        let mut stalls: Vec<(&'static str, f64)> = STALLS
            .iter()
            .filter_map(|&(label, name)| Some((label, rates[index(name)?] / issue_rate)))
            .collect();
        stalls.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(Ok(Counters {
            samples: if samples == usize::MAX { 0 } else { samples },
            shares,
            stalls,
            unavailable: self.unavailable.clone(),
        }))
    }

    // one config's samples: per metric its mean over the busy samples and its total over all of them
    fn measure_group(
        &mut self,
        g: usize,
        run: &mut dyn FnMut() -> Result<f64>,
    ) -> Result<std::result::Result<GroupRead, String>> {
        let (image, image_size) = match self.begin(g) {
            Ok(started) => started,
            Err(e) => return Ok(Err(e)),
        };
        let mut ran_ns = 0.0;
        let mut runs = 0;
        let mut failed = None;
        while ran_ns < WINDOW_NS && runs < MAX_RUNS {
            match run() {
                Ok(ns) => ran_ns += ns,
                Err(e) => {
                    failed = Some(e);
                    break;
                }
            }
            runs += 1;
        }
        let read = self.finish(g, image, image_size);
        if let Some(e) = failed {
            return Err(e);
        }
        let rows: Vec<Vec<f64>> = match read {
            Ok(samples) => samples.into_iter().map(|s| s.values).collect(),
            Err(e) => return Ok(Err(e)),
        };
        let group = &self.groups[g];
        if ran_ns <= 0.0 {
            return Ok(Err("the work ran no GPU time".into()));
        }
        // led by ISSUE: a busy sample issues a share of the busiest's; a group without it holds stalls, read as totals
        let led = group.metrics.first() == Some(&0);
        let busiest = if led {
            rows.iter().map(|r| r[0]).fold(0.0, f64::max)
        } else {
            0.0
        };
        let busy: Vec<&Vec<f64>> = rows
            .iter()
            .filter(|r| !led || (r[0] > 0.0 && r[0] >= IDLE_ISSUE_SHARE * busiest))
            .collect();
        if busy.is_empty() {
            return Ok(Err("no sample saw the kernel issue".into()));
        }
        let columns = group.metrics.len();
        let means = (0..columns)
            .map(|k| busy.iter().map(|r| r[k]).sum::<f64>() / busy.len() as f64)
            .collect();
        let totals = (0..columns)
            .map(|k| rows.iter().map(|r| r[k]).sum())
            .collect();
        let busy = if led { busy.len() } else { usize::MAX };
        Ok(Ok(GroupRead {
            busy,
            means,
            totals,
            ran_ns,
        }))
    }
}

/// Set with [`crate::PROFILE_ENV`], the profile samples one metric group's counters while the run runs and attributes
/// each sample to the kernel and shape whose dispatches fill it, on the timestamps' clock. The group is named by its
/// index or a word of its metric's label (`long scoreboard`); anything else takes group 0 (issue, warps active, DRAM).
/// One group a run: a group read for a while in turn would see only the phase (prompt or decode) then running.
pub const PROFILE_COUNTERS_ENV: &str = "VULKAN_KIT_PROFILE_COUNTERS";
// a sample is a kernel and shape's where its dispatches cover this share of the sample and of the work in it
const PURE_SAMPLE: f64 = 0.8;
// a session's span on the GPU clock before its samples are read and the next session begins (under what MAX_SAMPLES
// holds at SAMPLE_INTERVAL_NS)
const CONTEXT_SPAN_NS: u64 = MAX_SAMPLES as u64 * SAMPLE_INTERVAL_NS * 3 / 4;
// sessions between prints
const CONTEXT_PRINT_SESSIONS: usize = 8;
const CONTEXT_ROWS: usize = 25;

pub(crate) fn context_wanted() -> bool {
    std::env::var_os(PROFILE_COUNTERS_ENV).is_some()
}

// a metric's label on a printed line
fn metric_label(name: &str) -> &str {
    if name == ISSUE {
        return "issued";
    }
    SHARES
        .iter()
        .chain(&STALLS)
        .find(|m| m.1 == name)
        .map_or(name, |m| m.0)
}

// a kernel and its shape label, as the profile keys rows
type ContextKey = (&'static str, String);

// one kernel and shape's pure samples: per metric their summed value, summed span (ns) and count
type MetricSums = Vec<(f64, f64, u64)>;

// the key whose dispatches (`intervals`: start, end, key; sorted by start) cover `PURE_SAMPLE` of the sample from
// `start` to `end` and of all the dispatches' time in it
fn pure_key(intervals: &[(u64, u64, usize)], start: u64, end: u64) -> Option<usize> {
    let mut cover: Vec<(usize, u64)> = Vec::new();
    for &(from, to, key) in intervals {
        if from >= end {
            break;
        }
        let overlap = to.min(end).saturating_sub(from.max(start));
        if overlap == 0 {
            continue;
        }
        match cover.iter_mut().find(|c| c.0 == key) {
            Some(c) => c.1 += overlap,
            None => cover.push((key, overlap)),
        }
    }
    let total: u64 = cover.iter().map(|c| c.1).sum();
    let &(key, best) = cover.iter().max_by_key(|c| c.1)?;
    let best = best as f64;
    (best >= PURE_SAMPLE * (end - start) as f64 && best >= PURE_SAMPLE * total as f64)
        .then_some(key)
}

// what the profile notes for the reader: dispatches since its last take (start, end in GPU ns, key), the keys and the
// latest end
#[derive(Default)]
struct Noted {
    intervals: Vec<(u64, u64, usize)>,
    keys: Vec<ContextKey>,
    key_index: std::collections::HashMap<ContextKey, usize>,
    last_end: u64,
}

// how often the reader looks at the clock and the stop flag
const CONTEXT_POLL: std::time::Duration = std::time::Duration::from_millis(10);

/// The counters sampled over a profiled run, attributed to the dispatches each sample fell in: the profile notes each
/// dispatch here, and a thread of its own reads the sampler (seconds of host work a session) off the streams' path.
pub(crate) struct ContextCounters {
    noted: std::sync::Arc<std::sync::Mutex<Noted>>,
}

// the reader's stop flag and thread, stopped and joined by the last of the counters' drop and exit: a process that
// exits without dropping its device would otherwise run NvPerf's destructors under a reader inside a session
type ReaderThread = (
    std::sync::Arc<std::sync::atomic::AtomicBool>,
    std::thread::JoinHandle<()>,
);
static READER: std::sync::Mutex<Option<ReaderThread>> = std::sync::Mutex::new(None);

unsafe extern "C" {
    fn atexit(callback: extern "C" fn()) -> std::ffi::c_int;
}

extern "C" fn stop_reader() {
    let reader = READER
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .take();
    if let Some((stop, thread)) = reader {
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let _ = thread.join();
    }
}

impl ContextCounters {
    pub(crate) fn open(device: &Device) -> std::result::Result<Self, String> {
        let sampler = Sampler::open(device)?;
        let wanted = std::env::var(PROFILE_COUNTERS_ENV).unwrap_or_default();
        let labels: Vec<String> = sampler
            .groups
            .iter()
            .map(|g| {
                g.metrics
                    .iter()
                    .map(|&m| metric_label(sampler.metrics[m].name))
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .collect();
        let group = wanted
            .parse::<usize>()
            .ok()
            .filter(|&g| g < labels.len())
            .or_else(|| {
                (!wanted.is_empty())
                    .then(|| labels.iter().position(|l| l.contains(&wanted)))
                    .flatten()
            })
            .unwrap_or(0);
        let others: Vec<String> = labels
            .iter()
            .enumerate()
            .map(|(g, l)| format!("{g} {l}"))
            .collect();
        eprintln!(
            "vulkan profile counters: group {group} ({}) over the run; {PROFILE_COUNTERS_ENV} names another by index \
             or label: {}",
            labels[group],
            others.join("; ")
        );
        let noted = std::sync::Arc::new(std::sync::Mutex::new(Noted::default()));
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut reader = Reader {
            sampler,
            group,
            noted: noted.clone(),
            intervals: Vec::new(),
            keys: Vec::new(),
            pending: Vec::new(),
            sums: Vec::new(),
            last_end: 0,
            pure: 0,
            read: 0,
            sessions: 0,
        };
        let stopping = stop.clone();
        let thread = std::thread::Builder::new()
            .name("vulkan-counters".into())
            .spawn(move || reader.run(&stopping))
            .map_err(|e| e.to_string())?;
        *READER
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some((stop, thread));
        // registered after NvPerf loaded, so it runs before NvPerf's own exit handlers
        // SAFETY: the callback is a plain function that only joins the reader
        unsafe { atexit(stop_reader) };
        Ok(Self { noted })
    }

    /// A dispatch of `kernel` at `shape` that ran from `start` to `end` (GPU ns).
    pub(crate) fn note(&self, kernel: &'static str, shape: &str, start: u64, end: u64) {
        let mut noted = self
            .noted
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let noted = &mut *noted;
        let key = (kernel, shape.to_string());
        let index = match noted.key_index.get(&key) {
            Some(&index) => index,
            None => {
                noted.keys.push(key.clone());
                noted.key_index.insert(key, noted.keys.len() - 1);
                noted.keys.len() - 1
            }
        };
        noted.intervals.push((start, end, index));
        noted.last_end = noted.last_end.max(end);
    }
}

impl Drop for ContextCounters {
    fn drop(&mut self) {
        stop_reader();
    }
}

// the sampler's side: sessions begun and read in turn, their samples attributed to the noted dispatches
struct Reader {
    sampler: Sampler,
    group: usize,
    noted: std::sync::Arc<std::sync::Mutex<Noted>>,
    // dispatches taken from `noted` and still near a pending sample
    intervals: Vec<(u64, u64, usize)>,
    keys: Vec<ContextKey>,
    // samples read, waiting for every dispatch up to their end to be noted
    pending: Vec<Timed>,
    sums: Vec<MetricSums>,
    last_end: u64,
    // samples attributed, and those read, since the last print
    pure: u64,
    read: u64,
    sessions: usize,
}

impl Reader {
    fn run(&mut self, stop: &std::sync::atomic::AtomicBool) {
        let stopping = || stop.load(std::sync::atomic::Ordering::Relaxed);
        // the first session begins at the first dispatch: one begun earlier would fill with the model's loading
        while !stopping() && self.take() == 0 {
            std::thread::sleep(CONTEXT_POLL);
        }
        while !stopping() {
            let (image, size) = match self.sampler.begin(self.group) {
                Ok(session) => session,
                Err(why) => {
                    eprintln!("vulkan profile counters: stopped ({why})");
                    return;
                }
            };
            let began = std::time::Instant::now();
            while !stopping() && began.elapsed().as_nanos() < u128::from(CONTEXT_SPAN_NS) {
                std::thread::sleep(CONTEXT_POLL);
            }
            match self.sampler.finish(self.group, image, size) {
                Ok(samples) => {
                    self.read += samples.len() as u64;
                    self.pending.extend(samples);
                }
                Err(why) => {
                    eprintln!("vulkan profile counters: stopped ({why})");
                    return;
                }
            }
            self.take();
            self.attribute();
            self.sessions += 1;
            if self.sessions >= CONTEXT_PRINT_SESSIONS {
                self.print();
            }
        }
        self.take();
        self.attribute();
        self.print();
    }

    // the dispatches noted since the last take, and how many
    fn take(&mut self) -> usize {
        let mut noted = self
            .noted
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let taken = noted.intervals.len();
        self.intervals.append(&mut noted.intervals);
        self.last_end = noted.last_end;
        if self.keys.len() < noted.keys.len() {
            self.keys.extend_from_slice(&noted.keys[self.keys.len()..]);
            self.sums.resize(
                self.keys.len(),
                vec![(0.0, 0.0, 0); self.sampler.metrics.len()],
            );
        }
        taken
    }

    // each pending sample whose span every noted dispatch has passed, to the key covering it, if one does
    fn attribute(&mut self) {
        self.intervals.sort_unstable_by_key(|i| i.0);
        let last_end = self.last_end;
        let (ready, waiting): (Vec<_>, Vec<_>) = std::mem::take(&mut self.pending)
            .into_iter()
            .partition(|s| s.end != 0 && s.end <= last_end);
        self.pending = waiting;
        let metrics = &self.sampler.groups[self.group].metrics;
        // led by ISSUE, a sample issuing next to nothing is the GPU idle inside a dispatch's interval (a wait)
        let led = metrics.first() == Some(&0);
        let issue_rate = |s: &Timed| s.values[0] / s.end.saturating_sub(s.start).max(1) as f64;
        let busiest = if led {
            ready.iter().map(issue_rate).fold(0.0, f64::max)
        } else {
            0.0
        };
        for sample in ready {
            // the first sample of a session holds what ran before its first trigger
            if sample.start == 0
                || sample.end <= sample.start
                || (led && issue_rate(&sample) < IDLE_ISSUE_SHARE * busiest)
            {
                continue;
            }
            let from = self
                .intervals
                .partition_point(|i| i.0 < sample.start.saturating_sub(CONTEXT_SPAN_NS));
            let Some(key) = pure_key(&self.intervals[from..], sample.start, sample.end) else {
                continue;
            };
            let span = (sample.end - sample.start) as f64;
            self.pure += 1;
            for (k, &m) in metrics.iter().enumerate() {
                let sum = &mut self.sums[key][m];
                sum.0 += sample.values[k];
                sum.1 += span;
                sum.2 += 1;
            }
        }
        let oldest = self
            .pending
            .iter()
            .map(|s| s.start)
            .min()
            .unwrap_or(self.last_end);
        self.intervals
            .retain(|i| i.1.saturating_add(CONTEXT_SPAN_NS) >= oldest);
    }

    // each kernel and shape's counters over its pure samples since the last print, most sampled first
    fn print(&mut self) {
        if self.pure == 0 {
            return;
        }
        let metrics = &self.sampler.groups[self.group].metrics;
        let mut rows: Vec<(usize, u64)> = self
            .sums
            .iter()
            .enumerate()
            .map(|(key, sums)| (key, sums[metrics[0]].2))
            .filter(|r| r.1 > 0)
            .collect();
        rows.sort_by_key(|r| std::cmp::Reverse(r.1));
        eprintln!(
            "vulkan counters in context: {} of {} samples ({} us apart) inside one kernel and shape's dispatches; \
             shares of peak averaged, counts per us of the samples",
            self.pure,
            self.read,
            SAMPLE_INTERVAL_NS / 1000,
        );
        for &(key, samples) in rows.iter().take(CONTEXT_ROWS) {
            let sums = &self.sums[key];
            let mut line = format!(
                "  {:<34} {:<36} {samples:>6} samples:",
                self.keys[key].0, self.keys[key].1
            );
            for &m in metrics {
                let (total, ns, count) = sums[m];
                let name = self.sampler.metrics[m].name;
                let label = metric_label(name);
                if SHARES.iter().any(|s| s.1 == name) {
                    line.push_str(&format!(" {label} {:.0}%", total / count as f64));
                } else {
                    line.push_str(&format!(" {label} {:.0}/us", total / ns * 1e3));
                }
            }
            eprintln!("{line}");
        }
        for sums in &mut self.sums {
            sums.fill((0.0, 0.0, 0));
        }
        self.pure = 0;
        self.read = 0;
        self.sessions = 0;
    }
}

// one sample: its group's metric values and its span on the GPU clock
struct Timed {
    values: Vec<f64>,
    start: u64,
    end: u64,
}

struct GroupRead {
    busy: usize,
    means: Vec<f64>,
    totals: Vec<f64>,
    ran_ns: f64,
}

impl Drop for Sampler {
    fn drop(&mut self) {
        let mut destroy = EvaluatorDestroy::new();
        destroy.evaluator = self.evaluator;
        let _ = self.api.call("NVPW_MetricsEvaluator_Destroy", &mut destroy);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // the params structs' sizes as the C headers' NVPA_STRUCT_SIZE gives them (x86_64): a wrong one is refused or,
    // worse, read past
    #[test]
    fn params_sizes_match_the_headers() {
        assert_eq!(InitializeHost::new().struct_size, 16);
        assert_eq!(GetDeviceIndex::new().struct_size, 72);
        assert_eq!(GetNames::new().struct_size, 40);
        assert_eq!(EvaluatorInitialize::new().struct_size, 88);
        assert_eq!(RawDependencies::new().struct_size, 88);
        assert_eq!(ConfigCreate::new().struct_size, 40);
        assert_eq!(ConfigGenerate::new().struct_size, 25);
        assert_eq!(BeginSession::new().struct_size, 68);
        assert_eq!(Decode::new().struct_size, 88);
        assert_eq!(Evaluate::new().struct_size, 96);
        assert_eq!(SampleTime::new().struct_size, 48);
        assert_eq!(EVAL_REQUEST_SIZE, 12);
        assert_eq!(RAW_REQUEST_SIZE, 26);
        assert_eq!(IMAGE_OPTIONS_SIZE, 32);
    }

    // the sampler's clock and Vulkan's timestamps: a timestamp written between two reads of the sampler's clock falls
    // between them where the two are one clock
    #[cfg(feature = "device-tests")]
    #[test]
    fn the_sampler_and_vulkan_timestamps_share_a_clock() -> Result<()> {
        let device = match crate::Device::new() {
            Ok(device) => device,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        let sampler = match Sampler::open(&device) {
            Ok(sampler) => sampler,
            Err(why) => {
                eprintln!("skipping: {why}");
                return Ok(());
            }
        };
        for (g, group) in sampler.groups.iter().enumerate() {
            let names: Vec<&str> = group
                .metrics
                .iter()
                .map(|&m| sampler.metrics[m].name)
                .collect();
            eprintln!("group {g}: {}", names.join(", "));
        }
        let timer = crate::Timer::new(&device, 1)?;
        let ns_per_tick = f64::from(device.properties().limits.timestamp_period);
        let mut sampler = sampler;
        let (image, image_size) = sampler.begin(0).map_err(crate::Error::Invalid)?;
        let probe = |sampler: &Sampler| -> Result<()> {
            for _ in 0..3 {
                let before = sampler.gpu_timestamp().map_err(crate::Error::Invalid)?;
                device.submit(|r| {
                    r.reset_timer(&timer);
                    r.mark(&timer, 0);
                    Ok(())
                })?;
                device.synchronize()?;
                let after = sampler.gpu_timestamp().map_err(crate::Error::Invalid)?;
                let stamp = (timer.ticks()?[0] as f64 * ns_per_tick) as u64;
                eprintln!(
                    "sampler {before} .. {after} ({} ns apart), vulkan {stamp} ({} ns after the first read)",
                    after - before,
                    stamp as i128 - before as i128
                );
                assert!((before..=after).contains(&stamp));
            }
            Ok(())
        };
        let probed = probe(&sampler);
        sampler
            .finish(0, image, image_size)
            .map_err(crate::Error::Invalid)?;
        probed
    }

    // a sample is a key's only where that key fills it: idle time or another key's dispatches (another stream's,
    // overlapping) past a fifth of it leave it unattributed
    #[test]
    fn a_sample_goes_to_the_key_that_fills_it() {
        let one_stream = [(0, 50, 0), (50, 100, 1), (100, 190, 1), (190, 200, 2)];
        assert_eq!(pure_key(&one_stream, 50, 150), Some(1));
        assert_eq!(
            pure_key(&one_stream, 100, 200),
            Some(1),
            "key 2's tenth leaves key 1 the sample"
        );
        assert_eq!(
            pure_key(&one_stream, 20, 120),
            None,
            "split between keys 0 and 1"
        );
        assert_eq!(pure_key(&one_stream, 150, 300), None, "mostly idle");
        assert_eq!(pure_key(&one_stream, 400, 500), None);
        let two_streams = [(50, 100, 1), (100, 190, 1), (120, 180, 3)];
        assert_eq!(
            pure_key(&two_streams, 100, 190),
            None,
            "key 3 overlaps on another stream"
        );
    }

    #[test]
    fn the_line_leaves_small_stalls_and_selected_out() {
        let counters = Counters {
            samples: 300,
            shares: vec![("warps active", 82.7), ("issue", 6.7), ("DRAM", 95.0)],
            stalls: vec![
                ("long scoreboard (l1tex)", 68.06),
                ("selected", 1.0),
                ("wait", 0.2),
            ],
            unavailable: Vec::new(),
        };
        assert_eq!(
            counters.to_string(),
            "  counters (300 samples): warps active 83%, issue 7%, DRAM 95% of peak; warps stalled per issue: long \
             scoreboard (l1tex) 68.1"
        );
    }
}
