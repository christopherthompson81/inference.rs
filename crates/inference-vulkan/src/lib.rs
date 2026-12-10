//! Vulkan compute: a device, its buffers (mapped host RAM on a unified-memory iGPU, which also reads host allocations
//! imported without a copy; the device's own memory on a discrete GPU), compute pipelines from SPIR-V compiled at
//! build time, and the kernels on them. Everything is behind the `vulkan` feature; without it the crate is empty.
#![cfg(feature = "vulkan")]

mod context;
mod kernels;
mod map;
mod memory;
mod ops;
mod pipeline;
mod stream;
mod shaders {
    include!(concat!(env!("OUT_DIR"), "/shaders.rs"));
}

pub use context::{
    CAPTURE_TRACE_ENV, Capture, Context, DeviceSummary, MatrixCores, NO_CM2_ENV, Recorder,
    StreamScope, constant_uploads, devices,
};
pub use kernels::{BlockType, Embed, GluMatVec, MATVEC_MAX_ROWS, MatVec};
pub use map::{Half, MAX_DIMS, Map, MapOp, Operand};
pub use memory::{Batch, Bound, Buffer, ImportedMemory, PendingRead, f32_bytes};
pub use ops::{
    AddRmsNorm, At, BiasedDecode, CacheShape, Conv2d, ConvStep, CopyRows, DepthMix, ExactSecond,
    FlashAttn, GatedRmsNorm, GdnRecurrence, HYPER_INJECT_NORM_MAX_HIDDEN, Hyper, HyperInjectNorm,
    HyperOp, KvDequantF16, MOE_SKIP_ROUTE, MOE_TILED_MIN_SLOTS, MatMul, MatOperand, MatVecExact,
    MoeHostStack, MoeMatVec, NVFP4_BITS, OFFLOAD_MAX_VICTIMS, OffloadRoute, PagedDecode,
    PagedPrefill, PagedRowsWrite, PagedWrite, Penalize, QsaCacheInvalidate, QsaCachePhase,
    QsaCachePlan, QsaDecodePlan, QsaGather, QsaGatherCached, QsaKeepBits, QsaRowsAttention,
    QsaScores, QsaSelectCells, QsaSelectSegments, RankedDraw, RankedTopK, RelPosAttn, Rope,
    RopeRows, Router, RouterFn, RowNorm, RowNormMode, RowOp, Rows, ScanStep, Select, ShortConvStep,
};
pub use stream::Retained;

pub use ash::vk;

#[derive(Debug)]
pub enum Error {
    /// The Vulkan loader would not open.
    Load(String),
    Vk(vk::Result),
    /// No device takes compute work with the extensions the crate needs.
    NoDevice,
    NoMemoryType,
    /// An argument's bounds or alignment the kernels cannot take.
    Invalid(String),
    /// Work recorded under [`Context::begin_capture`] did what a replay cannot repeat: waited for the GPU, or for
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
