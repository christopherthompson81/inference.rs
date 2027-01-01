//! Vulkan compute kernels for inference, on the `vulkan-kernel-kit` runtime: the quantized matvecs and matmuls,
//! attention, norms and the rest, as SPIR-V compiled at build time, with the device context that builds them.
//! Everything is behind the `vulkan` feature; without it the crate is empty.
#![cfg(feature = "vulkan")]

mod context;
mod dequant;
mod fp8;
mod fv510;
mod gsplat;
mod kernels;
mod map;
mod ops;
mod quantize;
pub mod residual;
mod scatter;
mod sort;
mod spatial;
mod shaders {
    include!(concat!(env!("OUT_DIR"), "/shaders.rs"));

    // the source a built shader's SPIR-V came from, by its bytes (a const's address is not guaranteed one per item)
    pub(crate) fn source_of(spirv: &[u8]) -> Option<&'static str> {
        SOURCES
            .iter()
            .find(|(built, _)| !built.is_empty() && *built == spirv)
            .map(|&(_, path)| path)
    }
}

pub use context::{Context, MatrixCores, NO_CM2_ENV, NO_INT8_CM_ENV, Recorder};
pub use dequant::{AfqDequant, BnbDequant, BnbKind, HqqDequant};
pub use fp8::{FP8_COLS, FP8_MATVEC_MAX_ROWS, Fp8Dequant, Fp8MatVec, Fp8Weight};
pub use fv510::{
    FV510_ROTATE_MAX_PADDED, Fv510Rotate, Fv510TbDequant, Fv510TbGatherGemv, Fv510TbGemv,
    Fv510TbGroupedGemm, NeutrinoHeadGather, NeutrinoNfDequant, NeutrinoNfGemv,
};
pub use gsplat::{
    GSPLAT_PACKED_STRIDE, GSPLAT_TILE_SORT_SHARED_MAX, GsplatProjectBwd, GsplatProjectFwd,
    GsplatRasterBwd, GsplatRasterFwd,
};
pub use kernels::{
    BlockType, E4M3_WORD, Embed, GLU_UNSCALED, GluMatVec, I64Convert, IQ4_KS_GROUP_ROWS,
    MATVEC_MAX_ROWS, MatVec, iq4_ks_groups,
};
pub use map::{CMP_WORD, CmpOperands, Half, MAX_DIMS, Map, MapOp, Operand, Where};
pub use ops::{
    AddRmsNorm, At, BiasedDecode, CacheShape, Conv2d, ConvStep, CopyRows, DepthMix, ExactSecond,
    FlashAttn, FlashPromptCm2, GatedRmsNorm, GdnRecurrence, HYPER_INJECT_NORM_MAX_HIDDEN,
    HadamardBlocks, HadamardHalves, Hyper, HyperInjectNorm, HyperOp, Kda, KvDequantF16, KvGather,
    MOE_SKIP_ROUTE, MOE_TILED_MIN_SLOTS, MaskToBox, MatMul, MatOperand, MatVecExact, MoeCombine,
    MoeHostStack, MoeMatVec, MsDeformAttn, NONZERO_MAX_GROUPS, NVFP4_BITS, NonZeroMode,
    OFFLOAD_MAX_VICTIMS, OffloadRoute, PagedDecode, PagedPrefill, PagedRowsWrite, PagedWrite,
    Penalize, QkvNormRope, QsaCacheInvalidate, QsaCachePhase, QsaCachePlan, QsaDecodePlan,
    QsaGather, QsaGatherCached, QsaKeepBits, QsaRowsAttention, QsaScores, QsaSelectCells,
    QsaSelectSegments, RankedDraw, RankedTopK, RelPosAttn, Rope, RopeRows, Router, RouterFn,
    RowNorm, RowNormMode, RowOp, Rows, RwkvMix, RwkvTimeMix, SCAN_CHUNKED_STATE, SCAN_MAX_STATE,
    ScanStep, Select, ShortConvStep, Sinks, nonzero_dispatch_shape,
};
pub use quantize::{
    AfqQuantize, ExtWeightQuantKind, HqqBitpack, Iq4KsQuantize, IqGridQuantKind, IqKQuantKind,
    IqKsKlQuantKind, KtQuantKind, KtTableOffsets, QuantizeExtWeight, QuantizeIqGrid, QuantizeIqK,
    QuantizeIqKsKl, QuantizeKWeight, QuantizeKt, QuantizeSrcDType, QuantizeTq, QuantizeWeight,
    SuperBlockQuantKind, TqQuantKind, WeightQuantKind,
};
pub use scatter::{Scatter, ScatterMode};
pub use sort::{ArgSort, SORT_SHARED_MAX_COLS, SortValues};
pub use spatial::{ConvTranspose2d, Pool2d, PoolOp, Strides4, Upsample2d, UpsampleMode};
pub use vulkan_kernel_kit as kit;
pub use vulkan_kernel_kit::{
    Batch, Bound, Buffer, CAPTURE_TRACE_ENV, Capture, DeviceSummary, Error, ImportedMemory,
    PendingRead, Result, Retained, StreamScope, constant_uploads, devices, f32_bytes, vk,
};
