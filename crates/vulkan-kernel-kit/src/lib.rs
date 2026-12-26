//! A Vulkan compute runtime for writing and measuring kernels: a device with streams on its compute queues (and its
//! transfer queue where it has one), barriers only where a dispatch touches what an earlier one wrote, a
//! stream-ordered buffer pool shared across streams, capture and replay, pipelines built from SPIR-V with a persistent
//! cache, and a per-dispatch profiler. It knows buffers, streams, pipelines and timings; kernels are its users'.

mod arena;
#[cfg(feature = "bench")]
mod bench;
mod count;
#[cfg(feature = "bench")]
mod counters;
mod device;
#[cfg(feature = "bench")]
mod diagnose;
mod dtype;
mod fma;
#[cfg(feature = "bench")]
mod harness;
mod host_event;
mod memory;
mod pipeline;
#[cfg(feature = "bench")]
mod record;
mod resident;
mod stats;
mod stream;
#[cfg(feature = "bench")]
mod telemetry;
mod timer;
mod units;

pub use arena::ArenaStats;
#[cfg(feature = "bench")]
pub use bench::{
    Against, Bench, Candidate, Fill, GLSLC_ENV, HostPeaks, Link, MatrixLayout, MatrixOperands,
    MatrixPeak, Replayed, Replaying, Roofline, SLANGC_ENV, Sample, ShapeCheck, Skipped, Target,
    WorkBound, compile, compile_for,
};
pub use count::{DISPATCH_REPORT_ENV, DispatchCount, count_dispatches, untouched_pipelines};
#[cfg(feature = "bench")]
pub use counters::{COUNTERS_ENV, Counters, NVPERF_CACHE_DIR, NVPERF_ENV, PROFILE_COUNTERS_ENV};
pub use device::{
    CAPTURE_TRACE_ENV, Capture, Device, DeviceSummary, Features, FlexibleShape, MatrixShape,
    Options, PipelineStatistics, Recorder, STATISTICS_ENV, StreamScope, Teardown, WriteHook,
    constant_uploads, devices,
};
#[cfg(feature = "bench")]
pub use diagnose::{Compute, Diagnosis, PROBES, Subject};
pub use dtype::{
    ACT_DTYPE_CONSTANT, ActivationDType, check_narrow_equals_rounded_wide, every_build,
    every_build_for_dtypes, f32_to_bf16_bits, f32_to_f16_bits,
};
#[cfg(feature = "bench")]
pub use harness::{Check, Compare, Comparison, Outcome, Ratio, Rep, Variant, paired_ratio};
pub use host_event::HostEvent;
pub use memory::{
    ARENA_CAP_ENV, Batch, Bound, Buffer, EXACT_RESERVE_BYTES, ImportedMemory, LargeAllocation,
    MAX_BINDING_BYTES, MEMORY_ENV, MemoryReport, PendingRead, f32_bytes,
};
pub use pipeline::{
    BUILD_THREADS_ENV, PACK_HALF_RTE_CONSTANT, PRUNE_CACHE_ENV, Pipeline, PipelineCache,
    PipelineSpec,
};
#[cfg(feature = "bench")]
pub use record::{
    NotBuilt, RECORD_ENV, Recorded, Searched, SourceLookup, Uncovered, compile_variant,
    flush_recording, rank_by_time, search_variants, set_source_lookup, uncovered_shapes,
    variant_grid,
};
pub use resident::UnitLimits;
pub use stats::{Executable, Statistic, StatisticsReport, pipeline_statistics};
pub use stream::{
    DISPATCHES_PER_SUBMIT, DeclineScope, Footprint, HOST_PHASES_ENV, HostSpan, LABELS_ENV,
    PROFILE_ENV, PROFILE_STEPS_ENV, Peaks, PhaseScope, ReadbackSpan, Retained, WORK_PER_SUBMIT,
    decline_scope, host_span, profile_phase, profile_step, readback_span,
};
#[cfg(feature = "bench")]
pub use telemetry::{GpuState, Telemetry};
pub use timer::Timer;
pub use units::{Element, Unit};

pub use ash;
pub use ash::vk;

#[derive(Debug)]
pub enum Error {
    /// The Vulkan loader would not open.
    Load(String),
    Vk(vk::Result),
    /// No device takes compute work with the extensions the runtime needs.
    NoDevice,
    NoMemoryType,
    /// An argument's bounds or alignment a call cannot take.
    Invalid(String),
    /// Work recorded under [`Device::begin_capture`] did what a replay cannot repeat: waited for the GPU, or for
    /// another stream's unfinished work.
    Capture(&'static str),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Load(err) => write!(f, "the Vulkan loader would not open: {err}"),
            Self::Vk(err) => write!(f, "Vulkan call failed: {err}"),
            Self::NoDevice => write!(
                f,
                "no Vulkan device with compute, host-memory import and push descriptors"
            ),
            Self::NoMemoryType => write!(f, "no Vulkan memory type fits the allocation"),
            Self::Capture(why) => write!(f, "a captured step cannot replay: it {why}"),
            Self::Invalid(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for Error {}

impl From<vk::Result> for Error {
    fn from(err: vk::Result) -> Self {
        Self::Vk(err)
    }
}

pub type Result<T> = std::result::Result<T, Error>;
