use std::{
    fmt::Debug,
    num::NonZeroUsize,
    sync::{Arc, Mutex, MutexGuard, atomic::AtomicUsize},
};

#[cfg(feature = "metal")]
use inference_tensor::D;
use inference_tensor::{
    DType, Device, Result, Tensor,
    quantized::{GgmlDType, QMatMul, QTensor},
};

#[cfg(feature = "metal")]
pub mod metal_kernels;

mod afq;
pub mod bitnet;
mod bitsandbytes;

mod blockwise_fp8;
pub mod cublaslt;
#[cfg(test)]
#[path = "build_support/cuda_headers.rs"]
mod cuda_headers;
#[cfg(all(feature = "cuda", feature = "cutile"))]
pub mod cutile;
pub mod distributed;
mod dummy;
mod f8q8;
pub mod fv510;
pub use fv510::Fv510Layer;
#[cfg(feature = "cuda")]
/// Opens this crate's CUDA kernel library now, so a missing one fails at model load rather than at a launch.
pub fn ensure_kernels_loaded() -> std::result::Result<(), String> {
    gguf::ensure_kernels_loaded()
}

#[cfg(feature = "cuda")]
/// The GGUF types with a kernel library of their own, by library suffix (`q4_k`).
pub fn gguf_kernel_types() -> impl Iterator<Item = &'static str> {
    gguf::type_kernel_libraries()
}

#[cfg(feature = "cuda")]
/// Opens the kernel library of GGUF type `name` (`q4_k`) now.
pub fn ensure_gguf_type_kernels(name: &str) -> std::result::Result<(), String> {
    gguf::ensure_type_kernels_by_name(name)
}

mod fp8;
mod fp8_config;
mod gemv;
#[cfg(feature = "cuda")]
pub use gemv::{gemv, should_use_gemv};
mod clustered_head;
pub mod exl3;
#[cfg(feature = "metal")]
mod fp4_metal;
#[cfg(all(test, feature = "cuda"))]
mod gather_graph_tests;
mod gguf;
mod gptq;
mod host_memory;
mod hqq;
mod imatrix;
mod isq_executor;
mod lora;
#[cfg(feature = "cuda")]
pub mod moe;
mod mxfp4;
pub mod nvfp4;
mod pack_factor;
mod packed_int4;
mod pending_layer;
mod pertensor_fp8;
mod reduced_head;
pub mod rotary;
pub mod safetensors;
mod scalar_fp8;
mod unquantized;
mod uqff;
mod utils;

use gptq::gptq_linear;
use regex::Regex;

// FP8 tensor-core paths (cuBLASLt FP8, the blockwise FP8 MMA GEMV) need sm_89+; older GPUs take the dequantize path.
#[cfg(feature = "cuda")]
const FP8_TENSOR_CORE_MIN_COMPUTE_CAPABILITY: usize = 89;

pub(crate) fn fp8_tensor_cores(device: &inference_tensor::Device) -> bool {
    #[cfg(feature = "cuda")]
    if let inference_tensor::Device::Cuda(dev) = device {
        // an sm_89 device running sm_86 SASS has the kernels' sm_89 bodies compiled out
        return inference_tensor::cuda_backend::kernel_arch(dev.compute_cap())
            .is_some_and(|arch| arch >= FP8_TENSOR_CORE_MIN_COMPUTE_CAPABILITY);
    }
    let _ = device;
    false
}

pub use pack_factor::PackFactor;
pub use safetensors::e8m0_value;
pub use safetensors::{Shard, ShardedSafeTensors, TensorShapes};
pub use uqff::{
    BiasShard, IsqCache, QuantizationIssue, QuantizationReport, QuantizedExpertKeys,
    ShardedVarBuilder, StoredLayout, StoredPart, TrackedModule, Tracker, UQFF_REPORT_JSON,
    UQFF_VERSION_MAJOR, UQFF_VERSION_MINOR, UQFF_VERSION_PATCH, UqffArtifactFile,
    UqffArtifactGroup, UqffArtifacts, UqffExpertKeys, UqffFallbackReport, UqffGeneratedBy,
    UqffInspection, UqffLayerReport, UqffMetadataSummary, UqffOutputReport, UqffReader, UqffReport,
    UqffReportOptions, UqffTensor, UqffTensorSummary, UqffVerifyOptions, UqffVerifyResult,
    bias_shard, build_output_report_from_layers, build_uqff_report,
    build_uqff_report_from_artifacts, inspect_uqff_artifacts, inspect_uqff_path, shard_range,
    slice_blocked_data, stored_type_from_tensors, uqff_version_tensors, verify_uqff_artifacts,
    verify_uqff_path, write_uqff_report,
};

/// A tensor's bytes once loaded, and what a device map's pack-factor estimate charges for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EndBytes {
    pub estimated: usize,
    pub resident: usize,
}

pub trait QuantizedWeightSource: Send + Sync {
    fn is_gguf(&self) -> bool {
        false
    }

    fn contains(&self, name: &str) -> bool;

    fn load_linear(
        &self,
        key: &str,
        device: &Device,
        shard: Shard,
    ) -> Result<Option<Arc<dyn QuantMethod>>>;

    fn load_optional_tensor(&self, name: &str, device: &Device) -> Result<Option<Tensor>>;

    fn shard_alignment(&self, key: &str) -> Result<usize>;

    fn pack_factor(&self, dtype: DType) -> Result<PackFactor>;

    fn pack_factor_for(&self, key: &str, dtype: DType) -> Result<Option<PackFactor>>;

    /// Bytes each text layer's weights occupy once loaded, indexed by layer; `None` when only a pack factor is known.
    fn layer_resident_bytes(&self, _dtype: DType) -> Result<Option<Vec<usize>>> {
        Ok(None)
    }

    /// The token embedding's and the output head's bytes once loaded, each beside what its
    /// [`Self::pack_factor_for`] estimates; `None` for one the source does not hold apart (a tied head is the embedding).
    fn language_model_end_bytes(&self, _dtype: DType) -> Result<[Option<EndBytes>; 2]> {
        Ok([None, None])
    }

    /// Bytes of each text layer's routed MoE experts and how many experts it holds (indexed by layer, 0 for a dense
    /// one); `None` when the source cannot tell, holds no experts, or holds a type the CPU expert path cannot run (such
    /// experts load resident).
    fn layer_expert_bytes(&self) -> Result<Option<(Vec<usize>, Vec<usize>)>> {
        Ok(None)
    }

    /// `key`'s weight as GGUF blocks read in place from the source's file mapping; `None` when it is not stored so.
    fn mapped_blocks(&self, _key: &str) -> Option<MappedBlocks> {
        None
    }

    /// [`Self::mapped_blocks`], also of a stack stored folded, whose [`Self::rotation`] what it multiplies then needs.
    fn expert_blocks(&self, key: &str) -> Option<MappedBlocks> {
        self.mapped_blocks(key)
    }

    /// The rotation `key`'s weight is stored folded with, on `device`; `None` for a weight stored as it is.
    fn rotation(&self, _key: &str, _device: &Device) -> Result<Option<Arc<HadamardRotation>>> {
        Ok(None)
    }

    /// The one stored stack `gate` and `up` are the halves of (each expert's gate rows, then its up rows), as
    /// [`Self::mapped_blocks`] reads it, `(experts, 2 rows, cols)`; `None` unless both are such halves of one tensor.
    fn mapped_gate_up(&self, _gate: &str, _up: &str) -> Option<MappedBlocks> {
        None
    }
}

impl<T: QuantizedWeightSource + ?Sized> QuantizedWeightSource for Arc<T> {
    fn is_gguf(&self) -> bool {
        (**self).is_gguf()
    }

    fn contains(&self, name: &str) -> bool {
        (**self).contains(name)
    }

    fn load_linear(
        &self,
        key: &str,
        device: &Device,
        shard: Shard,
    ) -> Result<Option<Arc<dyn QuantMethod>>> {
        (**self).load_linear(key, device, shard)
    }

    fn layer_expert_bytes(&self) -> Result<Option<(Vec<usize>, Vec<usize>)>> {
        (**self).layer_expert_bytes()
    }

    fn load_optional_tensor(&self, name: &str, device: &Device) -> Result<Option<Tensor>> {
        (**self).load_optional_tensor(name, device)
    }

    fn shard_alignment(&self, key: &str) -> Result<usize> {
        (**self).shard_alignment(key)
    }

    fn pack_factor(&self, dtype: DType) -> Result<PackFactor> {
        (**self).pack_factor(dtype)
    }

    fn pack_factor_for(&self, key: &str, dtype: DType) -> Result<Option<PackFactor>> {
        (**self).pack_factor_for(key, dtype)
    }

    fn layer_resident_bytes(&self, dtype: DType) -> Result<Option<Vec<usize>>> {
        (**self).layer_resident_bytes(dtype)
    }

    fn language_model_end_bytes(&self, dtype: DType) -> Result<[Option<EndBytes>; 2]> {
        (**self).language_model_end_bytes(dtype)
    }

    fn mapped_blocks(&self, key: &str) -> Option<MappedBlocks> {
        (**self).mapped_blocks(key)
    }

    fn expert_blocks(&self, key: &str) -> Option<MappedBlocks> {
        (**self).expert_blocks(key)
    }

    fn rotation(&self, key: &str, device: &Device) -> Result<Option<Arc<HadamardRotation>>> {
        (**self).rotation(key, device)
    }

    fn mapped_gate_up(&self, gate: &str, up: &str) -> Option<MappedBlocks> {
        (**self).mapped_gate_up(gate, up)
    }
}

/// Bytes the packed-affine (Marlin layout) GGUF weights will occupy on this device.
///
/// Subtract from the KV cache budget so the repack is planned for rather than corrected after.
/// Returns 0 when the feature is off, which is the default.
pub fn gguf_affine_budget_bytes(device: &Device, dtype: DType) -> usize {
    #[cfg(all(feature = "cuda", has_marlin_kernels))]
    {
        gguf::gguf_affine_budget_bytes(device, dtype)
    }
    #[cfg(not(all(feature = "cuda", has_marlin_kernels)))]
    {
        let _ = (device, dtype);
        0
    }
}

pub use afq::{AfqBits, AfqGroupSize, AfqInner, AfqLayer};
pub use bitsandbytes::{BnbDType, BnbLinear, BnbQuantParams, BnbQuantType};
pub use blockwise_fp8::{
    BlockwiseFP8Linear, blockwise_fp8_moe, fp8_blockwise_dequantize, fp8_blockwise_quantize,
    fused_add_rms_norm_quantized, fused_add_rms_norm_quantized_with_normalized,
};
pub use clustered_head::{CLUSTER_TOKENS, ClusteredHead, HeadClustering};
pub use distributed::{
    BarrierLike, Comm, Id, RingConfig, SumAllReduce,
    layers::{
        CheckpointExpertStack, ColumnParallelLayer, PackedColumnParallel, PackedLinear,
        PackedOutputLayout, PreQuantizedExperts, ReplicatedLayer, RowParallelLayer,
        checkpoint_expert_stacks, checkpoint_ungated_experts, compute_kv_shard,
        compute_n_kv_groups, has_stacked_fp8_experts, validate_tp_head_layout,
    },
    socket::{Client, Server},
};
pub use dummy::{DummyLayer, DummyLayerInfo};
use f8q8::F8Q8Linear;
pub use fp8::FP8Linear;
pub use fp8_config::{
    CheckpointDialect, CheckpointLinearSpec, CheckpointQuantConfig, Fp8ActivationMode,
    Fp8LinearSpec, Fp8ScaleNames, Fp8Storage, Fp8WeightScaleLayout, Mxfp4TensorNames,
    NVFP4_BLOCK_SIZE, Nvfp4ActivationMode, Nvfp4LinearSpec, Nvfp4ScaleNames, ScaleConvention,
    has_fp8_codes,
};
pub use gguf::archive::{
    CHECKPOINT_PROJECTOR, GgufArchive, GgufDType, GgufEndian, GgufShardInfo, GgufTensorData,
    GgufTensorInfo, GgufVersion,
};
pub use gguf::cpu::cpu_indexed_moe_forward;
pub use gguf::cpu_experts;
#[cfg(feature = "cuda")]
pub use gguf::cuda::{
    ACT_GELU_PYTORCH_TANH, ACT_SILU, IndexedMoeLoraDecode, IndexedMoeLoraWeights,
    IndexedMoeRouting, RouteScales, indexed_moe_fused_decode, moe_dispatch_build,
    moe_weighted_reduce_flat, moe_weighted_reduce_flat_bf16, moe_weighted_reduce_flat_same_dtype,
};
#[cfg(feature = "cuda")]
pub use gguf::expert_stack::{BounceRing, DeviceExpertStack, HostExpertStack};
#[cfg(feature = "cuda")]
pub use gguf::fast_mmq::{
    GluExpertScales, grouped as grouped_moe_mmq,
    grouped_from_glu_packed as grouped_moe_mmq_from_glu_packed,
    grouped_from_glu_pair as grouped_moe_mmq_from_glu_pair, grouped_pair as grouped_moe_mmq_pair,
    grouped_pair_packed as grouped_moe_mmq_pair_packed,
    requantizes_past_a_width as mmq_requantizes_past_a_width, supports as supports_mmq,
    supports_weight as supports_mmq_weight,
};
#[cfg(feature = "cuda")]
pub use gguf::fast_mmvq::{
    ExpertScales, moe_decode as indexed_moe_mmvq, moe_decode_gated as indexed_moe_mmvq_gated,
    moe_decode_ungated as indexed_moe_mmvq_ungated,
    moe_matvec_max_tokens as indexed_moe_mmvq_max_tokens,
    supports_moe as supports_indexed_moe_mmvq,
    supports_moe_ungated as supports_indexed_moe_mmvq_ungated, with_shared_input,
};
pub use gguf::hadamard::HadamardRotation;
#[cfg(feature = "cuda")]
pub use gguf::head_clusters::{cluster_head, head_fingerprint};
pub use gguf::kernel::GgufType;
pub use gguf::mapped::{MappedBlocks, STORED_BLOCKS, StoredBlocks};
pub use gguf::raw::{GgufRawMatMul, RawGgufTensor, dequantize_rows};
pub use gguf::split_nibble_pairs;
pub use gguf::{
    GgufMatMul, gguf_linear, gguf_linear_b, unquantized_activation_forward,
    unquantized_activation_pair,
};
pub use gguf::{gptaq, iq_quantize, requantize};
pub use reduced_head::ReducedHead;
/// Runs `f`; without CUDA there are no tile-ordered matvecs to share an input's quantized activations.
#[cfg(not(feature = "cuda"))]
pub fn with_shared_input<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    f()
}
#[cfg(feature = "cuda")]
pub use gguf::kernel::KernelWeight;
pub use gguf::{
    GgufBindingMap, GgufBindingResolver, GgufTensorBackend, GgufTensorBinding, GgufWeightSource,
};
pub use gptq::GptqLayer;
pub use host_memory::{HostMemory, host_memory};
pub use hqq::{HqqAxis, HqqBits, HqqConfig, HqqLayer};
pub use imatrix::{CollectedImatrixData, ImatrixLayerStats};
pub use isq_executor::{
    IsqConsumer, IsqExecutor, IsqExecutorConfig, IsqJobOutput, IsqKernelKind, IsqPlanParams,
    IsqRequest, IsqResourceEstimate, conservative_plan, elem_count, estimate_output_bytes,
    ggml_output_bytes, plan_weight_isq, tensor_bytes,
};
pub use lora::{
    DynamicLoraLoadPlan, DynamicLoraWeights, LoraAdapterWeights, LoraConfig, LoraExecution,
    LoraExecutionArena, LoraExecutionArenaStats, LoraExpertDelta, LoraExpertExecution,
    LoraExpertInputMode, LoraExpertProjection, LoraExpertProjectionNames,
    LoraExpertProjectionWeights, LoraExpertSiteHandle, LoraExpertSiteSpec, LoraExpertWeights,
    LoraGateUpOrder, LoraLayerRegistry, LoraLinearSpec, LoraRuntimeId, LoraSiteHandle, LoraSiteKey,
    LoraSiteSlice, LoraSlotId, LoraTargetModules, LoraWeights, ROUTED_LORA_BASE_SLOT,
    ROUTED_LORA_BLOCK_SIZE, ROUTED_LORA_MAX_RANK, ROUTED_LORA_WMMA_RANK_CAP,
    RoutedLoraAdapterWeight, RoutedLoraInputMode, RoutedLoraMetadataLayout,
    RoutedLoraProjectionLayout, StaticLoraConfig, add_expert_delta_reference,
    apply_dynamic_lora_delta, has_active_lora_execution, is_dynamic_lora_site_active,
    linear_no_bias_static_lora, load_dynamic_lora_weights, maybe_wrap_dynamic_lora,
    plan_dynamic_lora_weights, register_dynamic_lora_site, with_lora_execution,
    with_lora_execution_repeated_row, with_lora_execution_row_range,
};
#[cfg(feature = "cuda")]
pub use lora::{
    RoutedLoraCudaMetadata, RoutedLoraCudaWeightTable, RoutedLoraDirectLaunch,
    RoutedLoraGroupedLaunch, launch_routed_lora_direct, launch_routed_lora_grouped,
};
pub use mxfp4::MXFP4Layer;
use nvfp4::Nvfp4InputCalibration;
pub use nvfp4::{Nvfp4Layer, Nvfp4LayerParts};
pub use pending_layer::{PendingIsqLayer, pending_isq_channel};
pub use pertensor_fp8::{Fp8W8A8LinearArgs, PerTensorFP8Linear, fp8_w8a8_linear, fp8_w8a16_linear};
pub use unquantized::UnquantLinear;
pub use utils::METAL_SINKS_HEAD_SIZES;
pub use utils::flash_attn_sinks_metal;
pub use utils::flash_attn_sinks_varlen_metal;
#[cfg(feature = "cuda")]
pub use utils::gptoss_swiglu_fused;
pub use utils::isq::{
    RequantizeHandles, apply_immediate_isq, apply_immediate_isq_sharded,
    apply_immediate_isq_with_key, quantize_expert_stack, quantize_expert_stack_with_bias,
    requantize_tracked,
};
pub use utils::softcap;
pub use utils::softmax_with_sinks;
pub use utils::{BitWiseOp, LeftshiftOp, NonZeroOp, log};
pub use utils::{GluActivationType, MoeGlu, fused_glu, fused_split_glu};

use inference_tensor::nn::{Conv1d, Conv2d, Linear, Module};
use serde::{Deserialize, Deserializer, Serialize};

#[derive(Clone, Debug)]
pub struct ImmediateIsqParams {
    pub guard: QuantizeOntoGuard,
    pub ty: Option<IsqType>,
    pub predicates: Vec<Regex>,
    pub promoted_predicates: Vec<Regex>,
    pub overrides: Vec<ImmediateIsqOverride>,
    pub executor: IsqExecutor,
    pub capture: IsqCaptureMode,
}

#[derive(Clone, Debug)]
pub struct ImmediateIsqConfig {
    pub ty: Option<IsqType>,
    pub predicates: Vec<Regex>,
    pub promoted_predicates: Vec<Regex>,
    pub overrides: Vec<ImmediateIsqOverride>,
    pub capture: IsqCaptureMode,
}

impl ImmediateIsqConfig {
    pub fn new(ty: Option<IsqType>, predicates: Vec<Regex>, capture: IsqCaptureMode) -> Self {
        Self {
            ty,
            predicates,
            promoted_predicates: Vec::new(),
            overrides: Vec::new(),
            capture,
        }
    }

    pub fn with_promoted_predicates(mut self, promoted_predicates: Vec<Regex>) -> Self {
        self.promoted_predicates = promoted_predicates;
        self
    }

    pub fn with_overrides(mut self, overrides: Vec<ImmediateIsqOverride>) -> Self {
        self.overrides = overrides;
        self
    }
}

/// Whether load-time ISQ quantizes layers or captures them unquantized for later quantization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum IsqCaptureMode {
    /// Quantize matching layers as they load.
    #[default]
    Immediate,
    /// Capture every layer unquantized (UQFF serialization needs all of them).
    CaptureAll,
    /// As `CaptureAll`, each layer left on its own device (a Hessian collection calibrates there).
    CaptureAllResident,
    /// Capture matching layers unquantized for deferred quantization (e.g. calibration).
    CaptureMatches,
}

#[derive(Clone, Debug)]
pub struct ImmediateIsqOverride {
    pub predicate: Option<Regex>,
    /// Decoder layer index range, matched via the `layers.N` segment of the weight prefix.
    pub layer_range: Option<std::ops::Range<usize>>,
    pub ty: Option<IsqType>,
    pub device: Option<Device>,
}

impl ImmediateIsqOverride {
    fn matches(&self, prefix: &str) -> bool {
        if let Some(predicate) = &self.predicate
            && predicate.is_match(prefix)
        {
            return true;
        }
        if let Some(range) = &self.layer_range
            && let Some(index) = layer_index_from_prefix(prefix)
        {
            return range.contains(&index);
        }
        false
    }
}

/// Name components of the parts beside a decoder's stack, whose `layers.N` are not the decoder's.
const NON_MAPPED_COMPONENTS: &[&str] = &[
    "aligner",
    "audio",
    "audio_encoder",
    "audio_model",
    "audio_tower",
    "image",
    "mtp",
    "perception",
    "projector",
    "siglip2",
    "sound_encoder",
    "speech_encoder",
    "vision",
    "vision_encoder",
    "vision_model",
    "vision_tower",
    "visual",
    "vit",
];

/// Whether `name` is a tensor of a media tower or a draft head, which a device map does not place by layer.
pub fn is_beside_the_layers(name: &str) -> bool {
    name.split('.')
        .any(|component| NON_MAPPED_COMPONENTS.contains(&component))
}

static LAYER_INDEX_REGEX: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();

/// Extract the decoder layer index from a weight prefix like `model.layers.12.self_attn.q_proj`.
pub fn layer_index_from_prefix(prefix: &str) -> Option<usize> {
    if is_beside_the_layers(prefix) {
        return None;
    }
    let regex = LAYER_INDEX_REGEX
        .get_or_init(|| Regex::new(r"(?:^|\.)(?:layers|h)\.(\d+)(?:\.|$)").expect("valid regex"));
    regex.captures(prefix)?.get(1)?.as_str().parse().ok()
}

#[derive(Clone, Debug)]
pub struct ImmediateIsqMatch {
    pub ty: Option<IsqType>,
    pub device: Option<Device>,
    pub promote_default: bool,
}

thread_local! {
    static ENGINE_IMMEDIATE_ISQ: std::cell::RefCell<Option<ImmediateIsqParams>> = const { std::cell::RefCell::new(None) } ;
}

pub fn set_immediate_isq(isq: Option<IsqType>, predicates: Vec<Regex>, capture: IsqCaptureMode) {
    let (executor, _) = create_isq_executor(IsqExecutorConfig::new(isq));
    set_immediate_isq_with_executor(isq, predicates, Vec::new(), capture, executor);
}

pub fn set_immediate_isq_with_executor(
    isq: Option<IsqType>,
    predicates: Vec<Regex>,
    overrides: Vec<ImmediateIsqOverride>,
    capture: IsqCaptureMode,
    executor: IsqExecutor,
) {
    set_immediate_isq_config(
        ImmediateIsqConfig::new(isq, predicates, capture).with_overrides(overrides),
        executor,
    );
}

pub fn set_immediate_isq_config(config: ImmediateIsqConfig, executor: IsqExecutor) {
    ENGINE_IMMEDIATE_ISQ.with(|cell| {
        *cell.borrow_mut() = Some(ImmediateIsqParams {
            guard: QuantizeOntoGuard::new(),
            ty: config.ty,
            predicates: config.predicates,
            promoted_predicates: config.promoted_predicates,
            overrides: config.overrides,
            executor,
            capture: config.capture,
        });
    });
}

#[cfg(target_os = "macos")]
unsafe fn set_isq_thread_affinity() {
    use libc::{pthread_set_qos_class_self_np, qos_class_t::QOS_CLASS_USER_INTERACTIVE};
    unsafe { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) };
}

#[cfg(not(target_os = "macos"))]
unsafe fn set_isq_thread_affinity() {}

pub fn create_isq_executor(config: IsqExecutorConfig) -> (IsqExecutor, usize) {
    let executor = IsqExecutor::new(config);
    let num_threads = executor.worker_threads();
    (executor, num_threads)
}

pub fn get_immediate_isq() -> Option<ImmediateIsqParams> {
    ENGINE_IMMEDIATE_ISQ.with(|cell| cell.borrow().clone())
}

/// Installs `params` (from [`get_immediate_isq`] on another thread) as this thread's load-time ISQ.
pub fn set_immediate_isq_params(params: Option<ImmediateIsqParams>) {
    ENGINE_IMMEDIATE_ISQ.with(|cell| *cell.borrow_mut() = params);
}

pub fn clear_immediate_isq() {
    ENGINE_IMMEDIATE_ISQ.with(|cell| {
        *cell.borrow_mut() = None;
    });
}

/// Whether this load keeps every layer unquantized to serialize it under its checkpoint key, as writing a UQFF does.
pub fn captures_all_layers() -> bool {
    get_immediate_isq().is_some_and(|params| {
        matches!(
            params.capture,
            IsqCaptureMode::CaptureAll | IsqCaptureMode::CaptureAllResident
        )
    })
}

pub fn should_apply_immediate_isq(vb: &ShardedVarBuilder) -> bool {
    immediate_isq_match(vb).is_some()
}

pub fn weight_source_load_device(vb: &ShardedVarBuilder) -> Device {
    if should_apply_immediate_isq(vb) {
        Device::Cpu
    } else {
        vb.device().clone()
    }
}

pub fn immediate_isq_match(vb: &ShardedVarBuilder) -> Option<ImmediateIsqMatch> {
    let immediate_isq = get_immediate_isq()?;
    // Add a .weight to match the ISQ regexes!
    let prefix = format!("{}.weight", vb.prefix());
    resolve_immediate_isq(&immediate_isq, &prefix)
}

fn resolve_immediate_isq(params: &ImmediateIsqParams, prefix: &str) -> Option<ImmediateIsqMatch> {
    let promote_default = params
        .promoted_predicates
        .iter()
        .any(|predicate| predicate.is_match(prefix));
    let default_ty = params.ty.map(|ty| {
        if promote_default {
            ty.promote_for_sensitive_tensor()
        } else {
            ty
        }
    });
    if matches!(
        params.capture,
        IsqCaptureMode::CaptureAll | IsqCaptureMode::CaptureAllResident
    ) {
        // Capture everything; topology overrides still pin per-layer ty/device.
        if let Some(override_hit) = params
            .overrides
            .iter()
            .find(|override_entry| override_entry.matches(prefix))
        {
            return Some(ImmediateIsqMatch {
                ty: override_hit.ty.or(default_ty),
                device: override_hit.device.clone(),
                promote_default,
            });
        }
        return Some(ImmediateIsqMatch {
            ty: None,
            device: None,
            promote_default,
        });
    }

    if let Some(override_hit) = params
        .overrides
        .iter()
        .find(|override_entry| override_entry.matches(prefix))
    {
        let ty = override_hit.ty.or(default_ty);
        // Device-only overrides still need a match so the layer gets relocated
        if ty.is_some() || override_hit.device.is_some() {
            return Some(ImmediateIsqMatch {
                ty,
                device: override_hit.device.clone(),
                promote_default,
            });
        }
        return None;
    }

    if let Some(ty) = default_ty
        && params
            .predicates
            .iter()
            .any(|predicate| predicate.is_match(prefix))
    {
        return Some(ImmediateIsqMatch {
            ty: Some(ty),
            device: None,
            promote_default,
        });
    }

    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, inference_json::FromJson)]
#[serde(rename_all = "lowercase")]
pub enum Fp8ActivationScheme {
    Dynamic,
    Static,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "quant_method", rename_all = "lowercase")]
pub enum QuantizedConfig {
    GptqAwq {
        bits: usize,
        /// Inputs a scale; one scale an output if none.
        group_size: Option<usize>,
        checkpoint_format: Option<String>,
        is_awq: bool,
    },
    Fp8 {
        weight_block_size: Option<Vec<usize>>,
        activation_scheme: Option<Fp8ActivationScheme>,
        fmt: Option<String>,
        modules_to_not_convert: Vec<String>,
        /// Routed experts (`<layer>.experts.<n>.<projection>`) hold MXFP4 values instead, as DeepSeek V4's do.
        #[serde(skip_serializing_if = "Option::is_none")]
        mxfp4_experts: Option<Mxfp4TensorNames>,
    },
    #[serde(rename = "compressed-tensors")]
    CompressedTensors {
        #[serde(skip_serializing)]
        config: CheckpointQuantConfig,
        #[serde(flatten)]
        raw: serde_json::Map<String, serde_json::Value>,
    },
    #[serde(rename = "modelopt")]
    ModelOpt {
        #[serde(skip_serializing)]
        config: CheckpointQuantConfig,
        #[serde(flatten)]
        raw: serde_json::Map<String, serde_json::Value>,
    },
    Bitsandbytes {
        bnb_4bit_quant_type: Option<String>,
    },
    Afq {
        bits: usize,
        group_size: usize,
    },
    MXFP4 {},
    /// ExLlamaV3's trellis quants; `bits` is the model's average (a half-integer bitrate is fine).
    Exl3 {
        bits: f64,
    },
    /// Microsoft BitNet b1.58 offline packed linear config (`autobitlinear`).
    Bitnet {
        linear_class: Option<String>,
        quantization_mode: Option<String>,
    },
}

// Common fields for all variants
#[derive(inference_json::FromJson)]
struct RawConfig {
    quant_method: Option<String>,
    bits: Option<usize>,
    group_size: Option<i64>,
    checkpoint_format: Option<String>,
    weight_block_size: Option<Vec<usize>>,
    activation_scheme: Option<Fp8ActivationScheme>,
    fmt: Option<String>,
    modules_to_not_convert: Option<Vec<String>>,
    ignored_layers: Option<Vec<String>>,
    bnb_4bit_quant_type: Option<String>,
    linear_class: Option<String>,
    quantization_mode: Option<String>,
    store_dtype: Option<String>,
}

// GPTQ's `group_size` for one group over all inputs
const ONE_GROUP: i64 = -1;

impl RawConfig {
    fn inputs_a_group(&self) -> serde_json::Result<usize> {
        let size = self
            .group_size
            .ok_or_else(|| serde::de::Error::missing_field("group_size"))?;
        usize::try_from(size)
            .map_err(|_| serde::de::Error::custom(format!("a quantization group of {size} inputs")))
    }
}

// the `store_dtype` of an FP8 checkpoint whose experts are MXFP4 (MiMo V2.6)
const STORED_MXFP4: &str = "mxfp4";

fn raw_quantization_config(
    value: &serde_json::Value,
) -> std::result::Result<serde_json::Map<String, serde_json::Value>, String> {
    let mut raw = value
        .as_object()
        .cloned()
        .ok_or_else(|| "quantization config must be an object".to_string())?;
    raw.remove("quant_method");
    Ok(raw)
}

impl<'de> Deserialize<'de> for QuantizedConfig {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = serde_json::Value::deserialize(deserializer)?;
        Self::from_value(value).map_err(serde::de::Error::custom)
    }
}

impl inference_json::FromJson for QuantizedConfig {
    fn from_json(v: &serde_json::Value) -> std::result::Result<Self, inference_json::JsonError> {
        Self::from_value(v.clone()).map_err(inference_json::JsonError::from)
    }
}

impl QuantizedConfig {
    // non-generic, so it compiles once here rather than in every crate whose config holds one
    fn from_value(value: serde_json::Value) -> serde_json::Result<Self> {
        // EXL3's bits are fractional, which the integer `bits` of the others would refuse
        if value.get("quant_method").and_then(|m| m.as_str()) == Some("exl3") {
            let bits = value.get("bits").and_then(|b| b.as_f64()).unwrap_or(0.0);
            return Ok(QuantizedConfig::Exl3 { bits });
        }
        let raw = RawConfig::deserialize(value.clone())?;

        match &raw.quant_method {
            Some(m) if m == "gptq" || m == "awq" => {
                let bits = raw
                    .bits
                    .ok_or_else(|| serde::de::Error::missing_field("bits"))?;
                let group_size = match raw.group_size {
                    Some(ONE_GROUP) => None,
                    _ => Some(raw.inputs_a_group()?),
                };
                Ok(QuantizedConfig::GptqAwq {
                    bits,
                    group_size,
                    checkpoint_format: raw.checkpoint_format,
                    is_awq: m == "awq",
                })
            }
            Some(m) if m == "fp8" || m == "mxfp8" => {
                // weight_block_size is optional - None means per-tensor quantization
                let mut modules_to_not_convert = raw.modules_to_not_convert.unwrap_or_default();
                for module in raw.ignored_layers.unwrap_or_default() {
                    if !modules_to_not_convert.contains(&module) {
                        modules_to_not_convert.push(module);
                    }
                }
                CheckpointQuantConfig::native(
                    raw.weight_block_size.as_deref(),
                    raw.activation_scheme,
                    raw.fmt.as_deref(),
                    &modules_to_not_convert,
                )
                .map_err(serde::de::Error::custom)?;
                Ok(QuantizedConfig::Fp8 {
                    weight_block_size: raw.weight_block_size,
                    activation_scheme: raw.activation_scheme,
                    fmt: raw.fmt,
                    modules_to_not_convert,
                    mxfp4_experts: (raw.store_dtype.as_deref() == Some(STORED_MXFP4))
                        .then_some(Mxfp4TensorNames::SCALED_WEIGHT),
                })
            }
            Some(m) if m == "compressed-tensors" || m == "compressed_tensors" => {
                Ok(QuantizedConfig::CompressedTensors {
                    config: CheckpointQuantConfig::compressed_tensors(&value)
                        .map_err(serde::de::Error::custom)?,
                    raw: raw_quantization_config(&value).map_err(serde::de::Error::custom)?,
                })
            }
            Some(m) if m.to_ascii_lowercase().starts_with("modelopt") => {
                Ok(QuantizedConfig::ModelOpt {
                    config: CheckpointQuantConfig::model_opt(&value)
                        .map_err(serde::de::Error::custom)?,
                    raw: raw_quantization_config(&value).map_err(serde::de::Error::custom)?,
                })
            }
            Some(m) if m == "bitsandbytes" => Ok(QuantizedConfig::Bitsandbytes {
                bnb_4bit_quant_type: raw.bnb_4bit_quant_type,
            }),
            Some(m) if m == "afq" => {
                let bits = raw
                    .bits
                    .ok_or_else(|| serde::de::Error::missing_field("bits"))?;
                let group_size = raw.inputs_a_group()?;
                Ok(QuantizedConfig::Afq { bits, group_size })
            }
            Some(m) if m == "mxfp4" => Ok(QuantizedConfig::MXFP4 {}),
            Some(m) if m == "bitnet" => Ok(QuantizedConfig::Bitnet {
                linear_class: raw.linear_class,
                quantization_mode: raw.quantization_mode,
            }),
            None if value.get("config_groups").is_some() => {
                Ok(QuantizedConfig::CompressedTensors {
                    config: CheckpointQuantConfig::compressed_tensors(&value)
                        .map_err(serde::de::Error::custom)?,
                    raw: raw_quantization_config(&value).map_err(serde::de::Error::custom)?,
                })
            }
            None => {
                let bits = raw
                    .bits
                    .ok_or_else(|| serde::de::Error::missing_field("bits"))?;
                let group_size = raw.inputs_a_group()?;
                Ok(QuantizedConfig::Afq { bits, group_size })
            }
            Some(unknown_method) => Err(serde::de::Error::custom(format!(
                "Unknown quantization method: {unknown_method}. Expected one of: gptq, fp8, compressed-tensors, modelopt, bitsandbytes, afq, or not specified"
            ))),
        }
    }
}

const MXFP4_EXPERTS_INFIX: &str = ".experts.";

impl QuantizedConfig {
    /// Whether a column-parallel layer loads just its shard of this format's weight; the others load it whole.
    pub fn loads_column_shards(&self) -> bool {
        matches!(
            self,
            Self::Fp8 { .. } | Self::CompressedTensors { .. } | Self::ModelOpt { .. }
        )
    }

    pub fn from_modelopt_config(config: &serde_json::Value) -> std::result::Result<Self, String> {
        Ok(Self::ModelOpt {
            config: CheckpointQuantConfig::model_opt(config)?,
            raw: raw_quantization_config(config)?,
        })
    }

    pub fn from_modelopt_configs(
        embedded: Option<&serde_json::Value>,
        external: &serde_json::Value,
    ) -> std::result::Result<Self, String> {
        let merged = CheckpointQuantConfig::model_opt_merged_value(embedded, external)?;
        Ok(Self::ModelOpt {
            config: CheckpointQuantConfig::model_opt(&merged)?,
            raw: raw_quantization_config(&merged)?,
        })
    }

    pub fn resolve_checkpoint(&self, prefix: &str) -> Result<Option<CheckpointLinearSpec>> {
        match self {
            Self::Fp8 {
                mxfp4_experts: Some(names),
                ..
            } if prefix.contains(MXFP4_EXPERTS_INFIX) => {
                Ok(Some(CheckpointLinearSpec::Mxfp4(*names)))
            }
            Self::Fp8 {
                weight_block_size,
                activation_scheme,
                fmt,
                modules_to_not_convert,
                ..
            } => CheckpointQuantConfig::native(
                weight_block_size.as_deref(),
                *activation_scheme,
                fmt.as_deref(),
                modules_to_not_convert,
            )
            .map_err(inference_tensor::Error::msg)?
            .resolve_checked(prefix)
            .map_err(inference_tensor::Error::msg),
            Self::CompressedTensors { config, .. } | Self::ModelOpt { config, .. } => config
                .resolve_checked(prefix)
                .map_err(inference_tensor::Error::msg),
            _ => Ok(None),
        }
    }

    pub fn resolve_fp8(&self, prefix: &str) -> Result<Option<Fp8LinearSpec>> {
        match self.resolve_checkpoint(prefix)? {
            Some(CheckpointLinearSpec::Fp8(spec)) => Ok(Some(spec)),
            Some(CheckpointLinearSpec::Nvfp4(_)) => {
                inference_tensor::bail!("NVFP4 layer `{prefix}` requires the NVFP4 loader")
            }
            Some(CheckpointLinearSpec::Mxfp4(_)) => {
                inference_tensor::bail!("MXFP4 layer `{prefix}` requires the MXFP4 loader")
            }
            Some(CheckpointLinearSpec::PackedInt4) => {
                inference_tensor::bail!("int4 layer `{prefix}` requires the packed int4 loader")
            }
            None => Ok(None),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::GptqAwq { .. } => "gptq",
            Self::Fp8 { .. } => "fp8",
            Self::CompressedTensors { .. } => "compressed-tensors",
            Self::ModelOpt { .. } => "modelopt",
            Self::Bitsandbytes { .. } => "bitsandbytes",
            Self::Afq { .. } => "afq",
            Self::MXFP4 { .. } => "mxfp4",
            Self::Exl3 { .. } => "exl3",
            Self::Bitnet { .. } => "bitnet",
        }
    }

    pub fn get_bits_name(&self, vb: &ShardedVarBuilder) -> String {
        match self {
            Self::GptqAwq { bits, .. } => format!("{bits} bits"),
            Self::Fp8 { .. } => "8 bits".to_string(),
            Self::CompressedTensors { .. } | Self::ModelOpt { .. } => {
                match self.resolve_checkpoint(&vb.prefix()) {
                    Ok(Some(
                        CheckpointLinearSpec::Nvfp4(_)
                        | CheckpointLinearSpec::Mxfp4(_)
                        | CheckpointLinearSpec::PackedInt4,
                    )) => "4 bits".to_string(),
                    Ok(Some(CheckpointLinearSpec::Fp8(_))) => "8 bits".to_string(),
                    _ => "unquantized".to_string(),
                }
            }
            Self::Bitsandbytes {
                bnb_4bit_quant_type: Some(_),
            } => "4 bits".to_string(),
            Self::Bitsandbytes {
                bnb_4bit_quant_type: None,
            } => "8 bits".to_string(),
            Self::Afq { bits, .. } => format!("{bits} bits"),
            Self::MXFP4 {} => format!("{} bits", mxfp4::N_BITS),
            Self::Exl3 { bits } => format!("{bits} bits"),
            Self::Bitnet { .. } => "1.58 bits".to_string(),
        }
    }

    pub fn pack_factor(&self, dtype: DType) -> PackFactor {
        match self {
            Self::GptqAwq { bits, .. } => match bits {
                2 => IsqType::Q2K.pack_factor(dtype),
                3 => IsqType::Q3K.pack_factor(dtype),
                4 => IsqType::Q4K.pack_factor(dtype),
                5 => IsqType::Q5K.pack_factor(dtype),
                6 => IsqType::Q6K.pack_factor(dtype),
                8 => IsqType::Q8_0.pack_factor(dtype),
                40 => IsqType::MXFP4.pack_factor(dtype),
                other => panic!("Unexpected bits in `pack_factor` {other}"),
            },
            Self::Fp8 { .. } => IsqType::F8E4M3.pack_factor(dtype),
            Self::CompressedTensors { .. } | Self::ModelOpt { .. } => PackFactor::ONE,
            Self::Bitsandbytes {
                bnb_4bit_quant_type: Some(_),
            } => IsqType::Q4K.pack_factor(dtype),
            Self::Bitsandbytes {
                bnb_4bit_quant_type: None,
            } => PackFactor::ONE,
            Self::Afq { bits, group_size } => afq_pack_factor(dtype, *bits, *group_size),
            Self::MXFP4 {} => IsqType::MXFP4.pack_factor(dtype),
            // reconstructed into dense layers at load
            Self::Exl3 { .. } | Self::Bitnet { .. } => PackFactor::ONE,
        }
    }
}

#[derive(Debug, Clone)]
pub enum QuantMethodConfig {
    GptqAwq {
        q_weight: Tensor,
        qzeros: Option<Tensor>,
        scales: Tensor,
        order: Option<Tensor>,
        bias: Option<Tensor>,
        workspace: Tensor,
    },
    Gguf {
        q_weight: Arc<QTensor>,
        b: Option<Tensor>,
    },
    Unquantized(Linear),
    Hqq {
        tensor: Tensor,
        bits: HqqBits,
        group_size: NonZeroUsize,
        axis: HqqAxis,
        optimization_steps: Option<usize>,
        round_zeros: Option<bool>,
        channel_wise: Option<bool>,
        bias: Option<Tensor>,
    },
    Dummy,
    FP8 {
        lin: Linear,
        dtype: DType,
    },
    Bnb {
        weight: Tensor,
        bias: Option<Tensor>,
        params: BnbQuantParams,
        quant_ty: BnbQuantType,
    },
    BlockwiseFP8 {
        weight: Tensor,
        weight_scale_inv: Tensor,
        bias: Option<Tensor>,
        dequant_dtype: DType,
        weight_block_size: Vec<usize>,
        activation_scheme: Option<Fp8ActivationScheme>,
    },
    PerTensorFP8 {
        weight: Tensor,
        weight_scale_inv: Tensor,
        activation_mode: Fp8ActivationMode,
        activation_scale: Option<Tensor>,
        bias: Option<Tensor>,
        dequant_dtype: DType,
    },
    Afq {
        weight: Tensor,
        bias: Option<Tensor>,
        bits: AfqBits,
        group_size: AfqGroupSize,
    },
    MXFP4 {
        blocks: Tensor,
        scales: Tensor,
        bias: Option<Tensor>,
    },
}

/// Device/configurable intelligent matrix multiplication
/// - Handles limitation of `accelerate` which requires f32
pub struct MatMul;

impl MatMul {
    /// Compute matrix-matrix product.
    pub fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "accelerate")]
        {
            let original_dtype = a.dtype();
            a.to_dtype(DType::F32)?
                .matmul(&b.to_dtype(DType::F32)?)?
                .to_dtype(original_dtype)
        }
        #[cfg(not(feature = "accelerate"))]
        {
            // CPU attention can pair F32 queries with an F16 cache; the product keeps the left operand's dtype
            if b.dtype() == a.dtype() {
                a.matmul(b)
            } else {
                a.matmul(&b.to_dtype(a.dtype())?)
            }
        }
    }

    /// Compute matrix-matrix product.
    /// The result will be divided by the `scale` parameter in an affine multiplication.
    pub fn matmul_affine_mul(&self, a: &Tensor, b: &Tensor, scale: f64) -> Result<Tensor> {
        // TODO(EricLBuehler): Optimize this by using the gemm parameter?
        self.matmul(a, b)? * scale
    }

    /// Compute quantized matrix-matrix product.
    pub fn qmatmul(&self, x: &Tensor, matmul: &QMatMul) -> Result<Tensor> {
        gguf::qmatmul_forward(matmul, x)
    }
}

/// Device/configurable intelligent convolution
/// - Handles limitation of cpu which requires f32
pub struct Convolution;

impl Convolution {
    pub fn forward_1d(&self, layer: &Conv1d, x: &Tensor) -> Result<Tensor> {
        if x.device().is_cpu() {
            let original_dtype = x.dtype();
            Conv1d::new(
                layer.weight().to_dtype(DType::F32)?,
                layer.bias().map(|b| b.to_dtype(DType::F32)).transpose()?,
                *layer.config(),
            )
            .forward(&x.to_dtype(DType::F32)?)?
            .to_dtype(original_dtype)
        } else {
            layer.forward(x)
        }
    }

    pub fn forward_2d(&self, layer: &Conv2d, x: &Tensor) -> Result<Tensor> {
        if x.device().is_cpu() {
            let original_dtype = x.dtype();
            Conv2d::new(
                layer.weight().to_dtype(DType::F32)?,
                layer.bias().map(|b| b.to_dtype(DType::F32)).transpose()?,
                *layer.config(),
            )
            .forward(&x.to_dtype(DType::F32)?)?
            .to_dtype(original_dtype)
        } else {
            layer.forward(x)
        }
    }
}

// how allocation failures read: the driver's, and cuBLAS's or cuSOLVER's for their workspaces
const OUT_OF_MEMORY: [&str; 3] = ["out of memory", "out_of_memory", "alloc_failed"];

/// Whether an error is a device allocation that failed for lack of memory.
pub fn is_out_of_memory(e: &inference_tensor::Error) -> bool {
    let message = e.to_string().to_ascii_lowercase();
    OUT_OF_MEMORY.iter().any(|m| message.contains(m))
}

/// In-situ quantization type specifying the format to apply to model weights.
#[derive(Clone, Copy, Debug, PartialEq, Hash, Eq, Serialize, inference_json::FromJson)]
pub enum IsqType {
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    HQQ8,
    HQQ4,
    // HQQ3,
    // HQQ2,
    // HQQ1,
    F8E4M3,
    AFQ8,
    AFQ6,
    AFQ4,
    AFQ3,
    AFQ2,
    F8Q8,
    MXFP4,
    FV510,
}

/// Target bit width for automatic ISQ quantization.
///
/// On Metal, these select AFQ variants; on CUDA/CPU, they select Q*K variants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IsqBits {
    /// 2-bit quantization (AFQ2 on Metal, Q2K otherwise).
    Two,
    /// 3-bit quantization (AFQ3 on Metal, Q3K otherwise).
    Three,
    /// 4-bit quantization (AFQ4 on Metal, Q4K otherwise).
    Four,
    /// 5-bit quantization (Q5K on all platforms).
    Five,
    /// 6-bit quantization (AFQ6 on Metal, Q6K otherwise).
    Six,
    /// 8-bit quantization (AFQ8 on Metal, Q8_0 otherwise).
    Eight,
}

impl IsqBits {
    /// Resolve to the platform-appropriate `IsqType` for the given device.
    pub fn resolve(self, device: &Device) -> IsqType {
        self.resolve_for(device.is_metal())
    }

    fn resolve_for(self, metal: bool) -> IsqType {
        match (self, metal) {
            (Self::Two, true) => IsqType::AFQ2,
            (Self::Two, false) => IsqType::Q2K,
            (Self::Three, true) => IsqType::AFQ3,
            (Self::Three, false) => IsqType::Q3K,
            (Self::Four, true) => IsqType::AFQ4,
            (Self::Four, false) => IsqType::Q4K,
            (Self::Five, _) => IsqType::Q5K,
            (Self::Six, true) => IsqType::AFQ6,
            (Self::Six, false) => IsqType::Q6K,
            (Self::Eight, true) => IsqType::AFQ8,
            (Self::Eight, false) => IsqType::Q8_0,
        }
    }

    /// Return all platform variants, with the current platform's preferred variant first.
    /// On Metal, AFQ variants come first; on other platforms, GGUF/Q variants come first.
    pub fn expand(self) -> Vec<IsqType> {
        #[cfg(feature = "metal")]
        match self {
            Self::Two => vec![IsqType::AFQ2, IsqType::Q2K],
            Self::Three => vec![IsqType::AFQ3, IsqType::Q3K],
            Self::Four => vec![IsqType::AFQ4, IsqType::Q4K],
            Self::Five => vec![IsqType::Q5K],
            Self::Six => vec![IsqType::AFQ6, IsqType::Q6K],
            Self::Eight => vec![IsqType::AFQ8, IsqType::Q8_0],
        }
        #[cfg(not(feature = "metal"))]
        match self {
            Self::Two => vec![IsqType::Q2K, IsqType::AFQ2],
            Self::Three => vec![IsqType::Q3K, IsqType::AFQ3],
            Self::Four => vec![IsqType::Q4K, IsqType::AFQ4],
            Self::Five => vec![IsqType::Q5K],
            Self::Six => vec![IsqType::Q6K, IsqType::AFQ6],
            Self::Eight => vec![IsqType::Q8_0, IsqType::AFQ8],
        }
    }
}

impl std::str::FromStr for IsqBits {
    type Err = ();
    fn from_str(s: &str) -> std::result::Result<Self, ()> {
        match s {
            "2" => Ok(Self::Two),
            "3" => Ok(Self::Three),
            "4" => Ok(Self::Four),
            "5" => Ok(Self::Five),
            "6" => Ok(Self::Six),
            "8" => Ok(Self::Eight),
            _ => Err(()),
        }
    }
}

/// Parse ISQ value.
///
/// If the provided value is a valid integer (one of 2,3,4,5,6,8), the best quantization type will be chosen.
/// Note that the fallback is always a Q/K quantization but on Metal 2,3,4,6,8 uses the fast AFQ.
///
/// One of:
/// - `Q4_0`
/// - `Q4_1`
/// - `Q5_0`
/// - `Q5_1`
/// - `Q8_0`
/// - `Q8_1`
/// - `Q2K`
/// - `Q3K`
/// - `Q4K`
/// - `Q5K`
/// - `Q6K`
/// - `Q8K`
/// - `HQQ1`
/// - `HQQ2`
/// - `HQQ3`
/// - `HQQ4`
/// - `HQQ8`
/// - `AFQ2`
/// - `AFQ3`
/// - `AFQ4`
/// - `AFQ6`
/// - `AFQ8`
pub fn parse_isq_value(s: &str, device: Option<&Device>) -> std::result::Result<IsqType, String> {
    let lowered = s.to_lowercase();

    // Numeric shorthands resolve via IsqBits
    if let Ok(bits) = lowered.parse::<IsqBits>() {
        let tp = match device {
            Some(dev) => bits.resolve(dev),
            None => bits.resolve(&Device::Cpu),
        };
        #[cfg(feature = "cuda")]
        {
            // All IsqBits resolutions are CUDA-safe, so no extra check needed.
        }
        return Ok(tp);
    }

    let tp = match lowered.as_str() {
        "q4_0" => IsqType::Q4_0,
        "q4_1" => IsqType::Q4_1,
        "q5_0" => IsqType::Q5_0,
        "q5_1" => IsqType::Q5_1,
        "q8_0" => IsqType::Q8_0,
        "q8_1" => IsqType::Q8_1,
        "q2k" => IsqType::Q2K,
        "q3k" => IsqType::Q3K,
        "q4k" => IsqType::Q4K,
        "q5k" => IsqType::Q5K,
        "q6k" => IsqType::Q6K,
        "q8k" => IsqType::Q8K,
        "hqq8" => IsqType::HQQ8,
        "hqq4" => IsqType::HQQ4,
        "fp8" => IsqType::F8E4M3,
        "afq8" => IsqType::AFQ8,
        "afq6" => IsqType::AFQ6,
        "afq4" => IsqType::AFQ4,
        "afq3" => IsqType::AFQ3,
        "afq2" => IsqType::AFQ2,
        "f8q8" => IsqType::F8Q8,
        "mxfp4" => IsqType::MXFP4,
        "fv510" => IsqType::FV510,
        // "hqq3" => IsqType::HQQ3,
        // "hqq2" => IsqType::HQQ2,
        // "hqq1" => IsqType::HQQ1,
        _ => {
            return Err(format!(
                "ISQ type {s} unknown, choose one of `2`, `3`, `4`, `5`, `6`, `8`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q2K`, `Q3K`, `Q4K`, `Q5K`, `Q6K`, `Q8K`, `HQQ8`, `HQQ4`, `FP8`, `AFQ8`, `AFQ6`, `AFQ4`, `AFQ3`, `AFQ2`, `F8Q8`, `MXFP4`, `FV510`."
            ));
        }
    };
    if tp == IsqType::F8Q8 && device.is_some_and(|device| !device.is_cpu()) {
        return Err("F8Q8 is CPU-only; choose `fp8` or another accelerator ISQ type.".to_string());
    }
    #[cfg(feature = "cuda")]
    {
        if !matches!(
            tp,
            IsqType::Q4_0
                | IsqType::Q4_1
                | IsqType::Q5_0
                | IsqType::Q5_1
                | IsqType::Q8_0
                | IsqType::Q2K
                | IsqType::Q3K
                | IsqType::Q4K
                | IsqType::Q5K
                | IsqType::Q6K
                | IsqType::HQQ8
                | IsqType::HQQ4
                | IsqType::F8E4M3
                | IsqType::AFQ2
                | IsqType::AFQ3
                | IsqType::AFQ4
                | IsqType::AFQ6
                | IsqType::AFQ8
                | IsqType::F8Q8
                | IsqType::MXFP4
                | IsqType::FV510 // | IsqType::HQQ3
                                 // | IsqType::HQQ2
                                 // | IsqType::HQQ1
        ) {
            return Err("ISQ type on CUDA must be one of `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2K`, `Q3K`, `Q4K`, `Q5K`, `Q6K`, `HQQ8`, `HQQ4`, `FP8`, `AFQ8`, `AFQ6`, `AFQ4`, `AFQ3`, `AFQ2`, `F8Q8`, `MXFP4`, `FV510`".to_string());
        }
    }
    Ok(tp)
}

impl std::fmt::Display for IsqType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Q4_0 => write!(f, "q4_0"),
            Self::Q4_1 => write!(f, "q4_1"),
            Self::Q5_0 => write!(f, "q5_0"),
            Self::Q5_1 => write!(f, "q5_1"),
            Self::Q8_0 => write!(f, "q8_0"),
            Self::Q8_1 => write!(f, "q8_1"),
            Self::Q2K => write!(f, "q2k"),
            Self::Q3K => write!(f, "q3k"),
            Self::Q4K => write!(f, "q4k"),
            Self::Q5K => write!(f, "q5k"),
            Self::Q6K => write!(f, "q6k"),
            Self::Q8K => write!(f, "q8k"),
            Self::HQQ8 => write!(f, "hqq8"),
            Self::HQQ4 => write!(f, "hqq4"),
            Self::F8E4M3 => write!(f, "fp8"),
            Self::AFQ8 => write!(f, "afq8"),
            Self::AFQ6 => write!(f, "afq6"),
            Self::AFQ4 => write!(f, "afq4"),
            Self::AFQ3 => write!(f, "afq3"),
            Self::AFQ2 => write!(f, "afq2"),
            Self::F8Q8 => write!(f, "f8q8"),
            Self::MXFP4 => write!(f, "mxfp4"),
            Self::FV510 => write!(f, "fv510"),
        }
    }
}

const AFFINE_METADATA_TENSOR_COUNT: usize = 2;

pub(crate) fn block_pack_factor(
    block_elements: usize,
    dtype: DType,
    packed_bytes: usize,
) -> PackFactor {
    PackFactor::new(block_elements * dtype.size_in_bytes(), packed_bytes)
}

pub(crate) fn afq_pack_factor(dtype: DType, bits: usize, group_size: usize) -> PackFactor {
    affine_pack_factor(dtype, bits, group_size, dtype.size_in_bytes())
}

pub(crate) fn hqq_pack_factor(dtype: DType, bits: usize, group_size: usize) -> PackFactor {
    affine_pack_factor(dtype, bits, group_size, DType::F32.size_in_bytes())
}

fn affine_pack_factor(
    dtype: DType,
    bits: usize,
    group_size: usize,
    metadata_element_bytes: usize,
) -> PackFactor {
    let packed_bytes =
        (group_size * bits).div_ceil(8) + AFFINE_METADATA_TENSOR_COUNT * metadata_element_bytes;
    block_pack_factor(group_size, dtype, packed_bytes)
}

impl IsqType {
    pub fn promote_for_sensitive_tensor(self) -> Self {
        match self {
            Self::AFQ2 | Self::AFQ3 | Self::AFQ4 => Self::AFQ6,
            Self::AFQ6 | Self::AFQ8 => Self::AFQ8,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q4_0 | Self::Q4_1 => Self::Q6K,
            Self::Q5K
            | Self::Q6K
            | Self::Q8K
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Q8_1 => Self::Q8_0,
            ty => ty,
        }
    }

    /// The weight-size reduction over the given dtype.
    pub fn pack_factor(&self, dtype: DType) -> PackFactor {
        let ggml = |quantized_dtype: GgmlDType| {
            block_pack_factor(
                quantized_dtype.block_size(),
                dtype,
                quantized_dtype.type_size(),
            )
        };
        match self {
            Self::Q4_0 => ggml(GgmlDType::Q4_0),
            Self::Q4_1 => ggml(GgmlDType::Q4_1),
            Self::Q5_0 => ggml(GgmlDType::Q5_0),
            Self::Q5_1 => ggml(GgmlDType::Q5_1),
            Self::Q8_0 => ggml(GgmlDType::Q8_0),
            Self::Q8_1 => ggml(GgmlDType::Q8_1),
            Self::Q2K => ggml(GgmlDType::Q2K),
            Self::Q3K => ggml(GgmlDType::Q3K),
            Self::Q4K => ggml(GgmlDType::Q4K),
            Self::Q5K => ggml(GgmlDType::Q5K),
            Self::Q6K => ggml(GgmlDType::Q6K),
            Self::Q8K => ggml(GgmlDType::Q8K),
            Self::AFQ2 => afq_pack_factor(dtype, 2, AfqGroupSize::Low as usize),
            Self::AFQ3 => afq_pack_factor(dtype, 3, AfqGroupSize::Low as usize),
            Self::AFQ4 => afq_pack_factor(dtype, 4, AfqGroupSize::Low as usize),
            Self::AFQ6 => afq_pack_factor(dtype, 6, AfqGroupSize::Low as usize),
            Self::AFQ8 => afq_pack_factor(dtype, 8, AfqGroupSize::Low as usize),
            Self::F8Q8 => {
                block_pack_factor(f8q8::QK8_0, dtype, std::mem::size_of::<f8q8::BlockF8Q8>())
            }
            Self::HQQ4 => hqq_pack_factor(dtype, 4, hqq::ISQ_HQQ_GROUP_SIZE),
            Self::HQQ8 => hqq_pack_factor(dtype, 8, hqq::ISQ_HQQ_GROUP_SIZE),
            Self::F8E4M3 => block_pack_factor(1, dtype, DType::F8E4M3.size_in_bytes()),
            Self::MXFP4 => block_pack_factor(
                mxfp4::MXFP4_BLOCK_SIZE,
                dtype,
                mxfp4::MXFP4_BLOCK_SIZE * mxfp4::N_BITS / u8::BITS as usize
                    + DType::U8.size_in_bytes(),
            ),
            Self::FV510 => block_pack_factor(
                fv510::TILE,
                dtype,
                fv510::tile_bytes(fv510::DEFAULT_RATE) + DType::F16.size_in_bytes(),
            ),
        }
    }

    /// Only the K-quant formats consume importance weights; the rest quantize without them.
    pub fn supports_imatrix(self) -> bool {
        matches!(
            self,
            Self::Q4_0
                | Self::Q4_1
                | Self::Q5_0
                | Self::Q5_1
                | Self::Q2K
                | Self::Q3K
                | Self::Q4K
                | Self::Q5K
                | Self::Q6K
        )
    }

    pub fn supports_uqff(self) -> bool {
        matches!(
            self,
            Self::Q2K
                | Self::Q3K
                | Self::Q4K
                | Self::Q4_0
                | Self::Q4_1
                | Self::Q5K
                | Self::Q5_0
                | Self::Q5_1
                | Self::Q6K
                | Self::Q8K
                | Self::Q8_0
                | Self::Q8_1
                | Self::HQQ4
                | Self::HQQ8
                | Self::F8E4M3
                | Self::AFQ2
                | Self::AFQ3
                | Self::AFQ4
                | Self::AFQ6
                | Self::AFQ8
                | Self::F8Q8
                | Self::MXFP4
                | Self::FV510
        )
    }

    pub fn supports_stacked_gather(self) -> bool {
        GgmlDType::try_from(self).is_ok()
            || matches!(
                self,
                Self::AFQ2 | Self::AFQ3 | Self::AFQ4 | Self::AFQ6 | Self::AFQ8 | Self::FV510
            )
    }

    pub fn get_max_isq_cpu_threads(&self) -> Option<NonZeroUsize> {
        match self {
            /*IsqType::HQQ1 | IsqType::HQQ2 | IsqType::HQQ3 | */
            IsqType::HQQ4
            | IsqType::HQQ8
            | IsqType::AFQ2
            | IsqType::AFQ3
            | IsqType::AFQ4
            | IsqType::AFQ6
            | IsqType::AFQ8
            | IsqType::MXFP4 => {
                // Use 1 because our HQQ quantizes on the GPU
                Some(1.try_into().unwrap())
            }
            IsqType::F8E4M3 | IsqType::F8Q8 | IsqType::FV510 => None,
            IsqType::Q2K
            | IsqType::Q3K
            | IsqType::Q4K
            | IsqType::Q4_0
            | IsqType::Q4_1
            | IsqType::Q5K
            | IsqType::Q5_0
            | IsqType::Q5_1
            | IsqType::Q6K
            | IsqType::Q8K
            | IsqType::Q8_0
            | IsqType::Q8_1 => None,
        }
    }
}

impl TryFrom<IsqType> for GgmlDType {
    type Error = inference_tensor::Error;

    fn try_from(value: IsqType) -> Result<Self> {
        let tp = match value {
            IsqType::Q2K => Self::Q2K,
            IsqType::Q3K => Self::Q3K,
            IsqType::Q4K => Self::Q4K,
            IsqType::Q4_0 => Self::Q4_0,
            IsqType::Q4_1 => Self::Q4_1,
            IsqType::Q5K => Self::Q5K,
            IsqType::Q5_0 => Self::Q5_0,
            IsqType::Q5_1 => Self::Q5_1,
            IsqType::Q6K => Self::Q6K,
            IsqType::Q8K => Self::Q8K,
            IsqType::Q8_0 => Self::Q8_0,
            IsqType::Q8_1 => Self::Q8_1,
            _ => inference_tensor::bail!("Expected valid GGML ISQ type."),
        };
        Ok(tp)
    }
}

impl TryFrom<GgmlDType> for IsqType {
    type Error = inference_tensor::Error;

    fn try_from(value: GgmlDType) -> Result<Self> {
        match value {
            GgmlDType::Q2K => Ok(Self::Q2K),
            GgmlDType::Q3K => Ok(Self::Q3K),
            GgmlDType::Q4K => Ok(Self::Q4K),
            GgmlDType::Q5K => Ok(Self::Q5K),
            GgmlDType::Q6K => Ok(Self::Q6K),
            GgmlDType::Q4_0 => Ok(Self::Q4_0),
            GgmlDType::Q4_1 => Ok(Self::Q4_1),
            GgmlDType::Q5_0 => Ok(Self::Q5_0),
            GgmlDType::Q5_1 => Ok(Self::Q5_1),
            GgmlDType::Q8_0 => Ok(Self::Q8_0),
            GgmlDType::Q8_1 => Ok(Self::Q8_1),
            GgmlDType::Q8K => Ok(Self::Q8K),
            GgmlDType::BF16 | GgmlDType::F32 | GgmlDType::F16 => {
                inference_tensor::bail!("Expected valid GGML ISQ type.")
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum QuantizedSerdeType {
    Gguf = 0,
    Unquant = 1,
    Hqq = 2,
    Fp8 = 3,
    Afq = 4,
    F8Q8 = 5,
    Mxfp4 = 6,
    Fv510 = 7,
}

impl QuantizedSerdeType {
    pub const ALL: [Self; 8] = [
        Self::Gguf,
        Self::Unquant,
        Self::Hqq,
        Self::Fp8,
        Self::Afq,
        Self::F8Q8,
        Self::Mxfp4,
        Self::Fv510,
    ];

    pub fn stored_label(self, quant_group: &str) -> String {
        match self {
            Self::Gguf => {
                if quant_group.starts_with('q') {
                    quant_group.to_string()
                } else {
                    "gguf".to_string()
                }
            }
            Self::Unquant => "unquant".to_string(),
            Self::Hqq => {
                if quant_group.starts_with("hqq") {
                    quant_group.to_string()
                } else {
                    "hqq".to_string()
                }
            }
            Self::Fp8 => "fp8".to_string(),
            Self::Afq => {
                if quant_group.starts_with("afq") {
                    quant_group.to_string()
                } else {
                    "afq".to_string()
                }
            }
            Self::F8Q8 => "f8q8".to_string(),
            Self::Mxfp4 => "mxfp4".to_string(),
            Self::Fv510 => "fv510".to_string(),
        }
    }

    pub(crate) fn inspect_uqff_header(
        self,
        layer: &uqff::UqffLayerHeaderView<'_>,
    ) -> Option<uqff::UqffHeaderMatch> {
        match self {
            Self::Gguf => GgufMatMul::inspect_uqff_header(layer),
            Self::Unquant => UnquantLinear::inspect_uqff_header(layer),
            Self::Hqq => HqqLayer::inspect_uqff_header(layer),
            Self::Fp8 => FP8Linear::inspect_uqff_header(layer),
            Self::Afq => AfqLayer::inspect_uqff_header(layer),
            Self::F8Q8 => F8Q8Linear::inspect_uqff_header(layer),
            Self::Mxfp4 => MXFP4Layer::inspect_uqff_header(layer),
            Self::Fv510 => Fv510Layer::inspect_uqff_header(layer),
        }
    }

    pub(crate) fn stored_label_from_uqff_tensors(
        self,
        tensors: &[uqff::UqffTensor],
        prefix: &str,
    ) -> Result<String> {
        match self {
            Self::Gguf => GgufMatMul::stored_label_from_uqff_tensors(tensors, prefix),
            Self::Unquant => UnquantLinear::stored_label_from_uqff_tensors(tensors, prefix),
            Self::Hqq => HqqLayer::stored_label_from_uqff_tensors(tensors, prefix),
            Self::Fp8 => FP8Linear::stored_label_from_uqff_tensors(tensors, prefix),
            Self::Afq => AfqLayer::stored_label_from_uqff_tensors(tensors, prefix),
            Self::F8Q8 => F8Q8Linear::stored_label_from_uqff_tensors(tensors, prefix),
            Self::Mxfp4 => MXFP4Layer::stored_label_from_uqff_tensors(tensors, prefix),
            Self::Fv510 => Fv510Layer::stored_label_from_uqff_tensors(tensors, prefix),
        }
    }
}

impl TryFrom<usize> for QuantizedSerdeType {
    type Error = inference_tensor::Error;
    fn try_from(value: usize) -> std::result::Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Gguf),
            1 => Ok(Self::Unquant),
            2 => Ok(Self::Hqq),
            3 => Ok(Self::Fp8),
            4 => Ok(Self::Afq),
            5 => Ok(Self::F8Q8),
            6 => Ok(Self::Mxfp4),
            7 => Ok(Self::Fv510),
            other => inference_tensor::bail!("QuantizedSerdeType {other} is invalid."),
        }
    }
}

pub trait QuantizedSerde {
    fn name(&self) -> &'static str;
    fn isq_serde_supported(&self) -> bool {
        false
    }
    fn uqff_type(&self) -> Option<IsqType> {
        None
    }
    fn serialize_uqff(&self, _prefix: &str, ty: IsqType) -> Result<Vec<UqffTensor>> {
        inference_tensor::bail!(
            "`{}` does not support UQFF serialization for {ty}.",
            self.name()
        )
    }
    fn deserialize_uqff(
        _reader: &UqffReader,
        _prefix: &str,
        _device: &Device,
        _shard: Shard,
    ) -> Result<Arc<dyn QuantMethod>>
    where
        Self: Sized,
    {
        inference_tensor::bail!(
            "`{}` does not support UQFF deserialization.",
            std::any::type_name::<Self>()
        )
    }
    fn isq_type_from_uqff(_reader: &UqffReader, _prefix: &str) -> Result<IsqType>
    where
        Self: Sized,
    {
        inference_tensor::bail!(
            "`{}` does not support UQFF type detection.",
            std::any::type_name::<Self>()
        )
    }
}

/// Used to gate access to quantizing onto the host device
#[derive(Clone, Debug)]
pub struct QuantizeOntoGuard {
    pub inner: Arc<Mutex<()>>,
    module_key: Option<Arc<str>>,
    report: Option<QuantizationReport>,
    requested: Option<Arc<str>>,
    consumer: Option<IsqConsumer>,
}

/// Real (for Metal) and Fake (for CUDA)
pub enum QuantizeOntoDropGuard<'a> {
    Real(MutexGuard<'a, ()>),
    Fake,
}

impl Default for QuantizeOntoGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl QuantizeOntoGuard {
    pub fn new() -> Self {
        QuantizeOntoGuard {
            inner: Arc::new(Mutex::new(())),
            module_key: None,
            report: None,
            requested: None,
            consumer: None,
        }
    }

    pub fn with_module_key(mut self, module_key: impl Into<String>) -> Self {
        self.module_key = Some(Arc::<str>::from(module_key.into()));
        self
    }

    pub fn module_key(&self) -> Option<&str> {
        self.module_key.as_deref()
    }

    pub fn with_report(mut self, report: QuantizationReport) -> Self {
        self.report = Some(report);
        self
    }

    pub fn with_requested(mut self, requested: impl Into<String>) -> Self {
        self.requested = Some(Arc::<str>::from(requested.into()));
        self
    }

    pub fn report(&self) -> Option<&QuantizationReport> {
        self.report.as_ref()
    }

    pub fn requested(&self) -> Option<&str> {
        self.requested.as_deref()
    }

    pub fn with_consumer(mut self, consumer: IsqConsumer) -> Self {
        self.consumer = Some(consumer);
        self
    }

    pub fn consumer(&self) -> Option<IsqConsumer> {
        self.consumer
    }

    /// Acquire the quantize drop guard to protect the critical section.
    ///
    /// On metal, this waits for outstanding work to finish to avoid "A command encoder is already encoding to this command buffer"
    pub fn acquire(&self, device: &Device) -> QuantizeOntoDropGuard<'_> {
        #[cfg(feature = "cuda")]
        {
            let _ = device;
            QuantizeOntoDropGuard::Fake
        }

        #[cfg(not(feature = "cuda"))]
        {
            #[cfg(feature = "metal")]
            if let Device::Metal(dev) = device {
                // This is necessary to avoid the errors of "A command encoder is already encoding to this command buffer"
                dev.wait_until_completed()
                    .expect("Failed to flush command buffer.");
            }
            #[cfg(not(feature = "metal"))]
            let _ = device;

            QuantizeOntoDropGuard::Real(self.inner.lock().expect("QuantizeOntoGuard was poisoned!"))
        }
    }
}

pub enum DistributedKind {
    ColumnParallel,
    RowParallel,
    Replicated,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActivationQuantizationScheme {
    pub dtype: DType,
    pub block_shape: [usize; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActivationScaleLayout {
    RowMajor,
    GroupMajor { row_alignment: NonZeroUsize },
}

fn aligned_activation_scale_rows(rows: usize, row_alignment: NonZeroUsize) -> Result<usize> {
    let alignment = row_alignment.get();
    rows.checked_add(alignment - 1)
        .ok_or_else(|| {
            inference_tensor::Error::msg("group-major activation scale row count overflows usize")
        })
        .map(|rows| rows / alignment * alignment)
}

#[derive(Clone, Debug)]
pub struct QuantizedActivation {
    quantized: Tensor,
    scales: Tensor,
    source_shape: Vec<usize>,
    source_dtype: DType,
    scheme: ActivationQuantizationScheme,
    scale_layout: ActivationScaleLayout,
    global_scale: Option<f32>,
}

impl QuantizedActivation {
    pub fn new(
        quantized: Tensor,
        scales: Tensor,
        source_shape: Vec<usize>,
        source_dtype: DType,
        scheme: ActivationQuantizationScheme,
    ) -> Result<Self> {
        Self::new_with_scale_layout(
            quantized,
            scales,
            source_shape,
            source_dtype,
            scheme,
            ActivationScaleLayout::RowMajor,
        )
    }

    pub fn new_with_scale_layout(
        quantized: Tensor,
        scales: Tensor,
        source_shape: Vec<usize>,
        source_dtype: DType,
        scheme: ActivationQuantizationScheme,
        scale_layout: ActivationScaleLayout,
    ) -> Result<Self> {
        let [row_block, col_block] = scheme.block_shape;
        if row_block == 0 || col_block == 0 {
            inference_tensor::bail!("activation quantization block dimensions must be nonzero");
        }
        if quantized.dtype() != scheme.dtype {
            inference_tensor::bail!(
                "quantized activation has dtype {:?}, expected {:?}",
                quantized.dtype(),
                scheme.dtype
            );
        }
        if scales.dtype() != DType::F32 {
            inference_tensor::bail!(
                "quantized activation scales must be F32, got {:?}",
                scales.dtype()
            );
        }
        if !quantized.device().same_device(scales.device()) {
            inference_tensor::bail!(
                "quantized activation values and scales are on different devices"
            );
        }
        let (rows, cols) = quantized.dims2()?;
        let source_cols = source_shape.last().copied().ok_or_else(|| {
            inference_tensor::Error::msg("activation source shape cannot be empty")
        })?;
        let source_rows = source_shape[..source_shape.len() - 1]
            .iter()
            .try_fold(1usize, |rows, dim| rows.checked_mul(*dim))
            .ok_or_else(|| {
                inference_tensor::Error::msg("activation source shape overflows usize")
            })?;
        if (rows, cols) != (source_rows, source_cols) {
            inference_tensor::bail!(
                "quantized activation shape ({rows}, {cols}) does not match source shape {:?}",
                source_shape
            );
        }
        let expected_scale_shape = match scale_layout {
            ActivationScaleLayout::RowMajor => (rows.div_ceil(row_block), cols.div_ceil(col_block)),
            ActivationScaleLayout::GroupMajor { row_alignment } => {
                if row_block != 1 {
                    inference_tensor::bail!(
                        "group-major activation scales require a row block size of 1, got {row_block}"
                    );
                }
                let scale_rows = aligned_activation_scale_rows(rows, row_alignment)?;
                (cols.div_ceil(col_block), scale_rows)
            }
        };
        if scales.dims2()? != expected_scale_shape {
            inference_tensor::bail!(
                "quantized activation scale shape {:?} does not match expected {:?} for {:?}",
                scales.dims(),
                expected_scale_shape,
                scale_layout
            );
        }
        Ok(Self {
            quantized,
            scales,
            source_shape,
            source_dtype,
            scheme,
            scale_layout,
            global_scale: None,
        })
    }

    pub fn new_nvfp4(
        quantized: Tensor,
        scales: Tensor,
        source: &Tensor,
        global_scale: f32,
    ) -> Result<Self> {
        if source.rank() < 2 || !matches!(source.dtype(), DType::BF16 | DType::F16) {
            inference_tensor::bail!("NVFP4 activation source must be rank >= 2 and BF16 or F16");
        }
        let columns = source.dim(inference_tensor::D::Minus1)?;
        if columns == 0 || !columns.is_multiple_of(NVFP4_BLOCK_SIZE) {
            inference_tensor::bail!(
                "NVFP4 activation columns must be a nonzero multiple of {NVFP4_BLOCK_SIZE}"
            );
        }
        let rows = source.elem_count() / columns;
        if quantized.dtype() != DType::U8 || quantized.dims() != [rows, columns / 2] {
            inference_tensor::bail!(
                "NVFP4 activation values must be packed U8 [rows, columns / 2]"
            );
        }
        if scales.dtype() != DType::F8E4M3 || scales.dims() != [rows, columns / NVFP4_BLOCK_SIZE] {
            inference_tensor::bail!(
                "NVFP4 activation block scales must be E4M3 [rows, columns / 16]"
            );
        }
        if !quantized.device().same_device(source.device())
            || !scales.device().same_device(source.device())
        {
            inference_tensor::bail!("NVFP4 activation tensors must be on the same device");
        }
        if !global_scale.is_finite() || global_scale <= 0.0 {
            inference_tensor::bail!("NVFP4 activation global scale must be finite and positive");
        }
        Ok(Self {
            quantized,
            scales,
            source_shape: source.dims().to_vec(),
            source_dtype: source.dtype(),
            scheme: nvfp4::NVFP4_ACTIVATION_SCHEME,
            scale_layout: ActivationScaleLayout::RowMajor,
            global_scale: Some(global_scale),
        })
    }

    pub fn global_scale(&self) -> Option<f32> {
        self.global_scale
    }

    pub fn quantized(&self) -> &Tensor {
        &self.quantized
    }

    pub fn scales(&self) -> &Tensor {
        &self.scales
    }

    pub fn source_shape(&self) -> &[usize] {
        &self.source_shape
    }

    pub fn source_dtype(&self) -> DType {
        self.source_dtype
    }

    pub fn scheme(&self) -> ActivationQuantizationScheme {
        self.scheme
    }

    pub fn scale_layout(&self) -> ActivationScaleLayout {
        self.scale_layout
    }
}

#[derive(Clone, Debug)]
pub struct FusedRmsNormQuantized {
    residual: Tensor,
    activation: QuantizedActivation,
}

impl FusedRmsNormQuantized {
    pub fn new(residual: Tensor, activation: QuantizedActivation) -> Result<Self> {
        if residual.dtype() != activation.source_dtype()
            || residual.dims() != activation.source_shape()
        {
            inference_tensor::bail!(
                "fused RMSNorm residual shape {:?} and dtype {:?} do not match activation source shape {:?} and dtype {:?}",
                residual.dims(),
                residual.dtype(),
                activation.source_shape(),
                activation.source_dtype()
            );
        }
        if !residual
            .device()
            .same_device(activation.quantized().device())
        {
            inference_tensor::bail!(
                "fused RMSNorm residual and activation are on different devices"
            );
        }
        Ok(Self {
            residual,
            activation,
        })
    }

    pub fn residual(&self) -> &Tensor {
        &self.residual
    }

    pub fn activation(&self) -> &QuantizedActivation {
        &self.activation
    }

    pub fn into_parts(self) -> (Tensor, QuantizedActivation) {
        (self.residual, self.activation)
    }
}

/// Quantized method for a quantized matmul.
pub trait QuantMethod: Send + Sync + Debug + QuantizedSerde {
    fn new(method: QuantMethodConfig) -> Result<Self>
    where
        Self: Sized;

    fn dequantize_w(&self) -> Result<Tensor>;

    /// Compute matmul of `self` and `a`. `self` should contain the weights.
    /// Automatically casts to the required quantization activation type and back.
    fn forward(&self, a: &Tensor) -> Result<Tensor> {
        if let Some(t) = self.quantized_act_type() {
            let original_ty = a.dtype();
            self.forward_raw(&a.to_dtype(t)?)?.to_dtype(original_ty)
        } else {
            self.forward_raw(a)
        }
    }

    /// Raw matmul without dtype casting. Implementors override this.
    /// Callers should use `forward` instead.
    fn forward_raw(&self, a: &Tensor) -> Result<Tensor>;

    /// Compute gather matmul of `self` and `a`. `self` should contain the weights.
    /// Automatically casts to the required quantization activation type and back.
    ///
    /// If `a` is (n_tokens, n_experts, cols), `self` weights are (n_experts, rows, cols),
    /// then the indices are (n_tokens, n_experts).
    /// An `a` of (n_tokens, 1, cols) feeds each token's row to all of its experts.
    fn gather_forward(&self, a: &Tensor, indices: &Tensor) -> Result<Tensor> {
        if let Some(t) = self.quantized_act_type() {
            let original_ty = a.dtype();
            self.gather_forward_raw(&a.to_dtype(t)?, indices)?
                .to_dtype(original_ty)
        } else {
            self.gather_forward_raw(a, indices)
        }
    }

    /// Raw gather matmul without dtype casting. Implementors override this.
    /// Callers should use `gather_forward` instead.
    fn gather_forward_raw(&self, _a: &Tensor, _indices: &Tensor) -> Result<Tensor> {
        inference_tensor::bail!(
            "{} does not support `gather_forward`. Please raise an issue.",
            self.name()
        )
    }

    fn embedding_forward(&self, ids: &Tensor, output_dtype: DType) -> Result<Tensor> {
        self.embedding_forward_raw(ids)?.to_dtype(output_dtype)
    }

    fn embedding_forward_raw(&self, _ids: &Tensor) -> Result<Tensor> {
        inference_tensor::bail!(
            "{} does not support `embedding_forward`. Please raise an issue.",
            self.name()
        )
    }

    /// This layer with its weight in host memory its device reads over the bus (pinned and mapped on CUDA), so an
    /// embedding table leaves VRAM and the gather reads its rows over the bus. `None` when the layer can't move.
    fn to_mapped_host(&self) -> Result<Option<Arc<dyn QuantMethod>>> {
        Ok(None)
    }

    /// Get the underlying QTensor if this is a GGUF quantized layer.
    /// Used for direct kernel access in grouped MoE prefill and CPU fused GEMV paths.
    fn get_qtensor(&self) -> Option<Arc<inference_tensor::quantized::QTensor>> {
        None
    }

    /// The weight as our GGUF CUDA kernels read it in place: Candle's types and the raw IQ, trellis and IQK ones.
    #[cfg(feature = "cuda")]
    fn kernel_weight(&self) -> Option<&dyn gguf::kernel::KernelWeight> {
        None
    }

    /// Stacked experts' scale each (F32 `[experts]`), applied to every output of the expert, which the kernels reading
    /// `kernel_weight` (a CUDA build's) leave to the caller.
    fn expert_scales(&self) -> Option<&Tensor> {
        None
    }

    /// The layer as an EXL3 trellis on a GPU, for fused projection groups.
    #[cfg(feature = "cuda")]
    fn exl3_layer(&self) -> Option<&exl3::Exl3Layer> {
        None
    }

    /// The layer as EXL3 experts kept as trellises, for the fused MoE decode.
    #[cfg(feature = "cuda")]
    fn exl3_experts(&self) -> Option<&exl3::Exl3Experts> {
        None
    }

    /// The bias-free weight as Vulkan's block kernels read it, for the fused decode matvecs; any tensor-wide scale is
    /// `vulkan_output_scale`'s to apply, a stack's per-expert ones `expert_scales`'.
    fn vulkan_block_weight(&self) -> Option<inference_tensor::vulkan::BlockWeight> {
        None
    }

    /// The tensor-wide scale on `vulkan_block_weight`'s outputs (NVFP4's second level), 1 for none.
    fn vulkan_output_scale(&self) -> f32 {
        1.0
    }

    /// The weight's GGUF blocks in host memory, as the CPU kernels read them in place.
    fn cpu_gguf_blocks(&self) -> Option<gguf::cpu_experts::CpuGgufBlocks<'_>> {
        None
    }

    /// The layer over a folded weight's blocks as stored and the rotation its input takes first; `None` for a weight
    /// stored as it is.
    fn folded(&self) -> Option<(Arc<dyn QuantMethod>, Arc<HadamardRotation>)> {
        None
    }

    /// The layer a lazily quantized wrapper stands for, once it resolves; `None` for a layer that is its own.
    fn resolved_layer(&self) -> Option<Arc<dyn QuantMethod>> {
        None
    }

    /// This unquantized layer's weights in `dtype`; `None` for a quantized layer or one already in it.
    fn unquantized_in(&self, _dtype: DType) -> Result<Option<Arc<dyn QuantMethod>>> {
        Ok(None)
    }

    #[cfg(all(feature = "cuda", has_marlin_kernels))]
    #[doc(hidden)]
    fn prepare_gguf_affine_raw(
        &self,
        _flat_batch: usize,
        _dtype: DType,
        _device: &Device,
    ) -> Result<bool> {
        Ok(false)
    }

    #[cfg(all(feature = "cuda", has_marlin_kernels))]
    #[doc(hidden)]
    fn try_gguf_affine_forward_raw(&self, _a: &Tensor) -> Result<Option<Tensor>> {
        Ok(None)
    }

    /// If this is an AFQ layer, return its (w_q, scales, biases, bits, group_size).
    /// Used by Metal fused QKV / gate-up paths.
    fn afq_inner(&self) -> Option<crate::afq::AfqInner> {
        None
    }

    fn activation_quantization_scheme(&self) -> Option<ActivationQuantizationScheme> {
        None
    }

    fn activation_quantization_scheme_for(
        &self,
        _a: &Tensor,
    ) -> Option<ActivationQuantizationScheme> {
        self.activation_quantization_scheme()
    }

    fn preferred_activation_scale_layout_for(&self, a: &Tensor) -> Option<ActivationScaleLayout> {
        self.activation_quantization_scheme_for(a)
            .map(|_| ActivationScaleLayout::RowMajor)
    }

    #[doc(hidden)]
    fn nvfp4_input_calibration(&self) -> Option<Nvfp4InputCalibration<'_>> {
        None
    }

    fn activation_quantization_global_scale(&self) -> Option<f32> {
        None
    }

    fn quantize_activation(&self, _a: &Tensor) -> Result<QuantizedActivation> {
        inference_tensor::bail!("{} does not support activation quantization", self.name())
    }

    fn forward_quantized(&self, _a: &QuantizedActivation) -> Result<Tensor> {
        inference_tensor::bail!(
            "{} does not support prequantized activation input",
            self.name()
        )
    }

    fn try_quantize_glu(
        &self,
        _gate: &Tensor,
        _value: &Tensor,
        _activation: GluActivationType,
    ) -> Result<Option<QuantizedActivation>> {
        Ok(None)
    }

    #[cfg(feature = "cuda")]
    fn try_forward_fused_split_glu(
        &self,
        _input: &Tensor,
        _split_size: usize,
        _activation: GluActivationType,
    ) -> Result<Option<Tensor>> {
        Ok(None)
    }

    /// If a quantized method, return the activation dtype.
    fn quantized_act_type(&self) -> Option<DType>;

    /// Weight dtype and device
    fn dtype_and_device(&self) -> (DType, Device);

    fn plan_isq(&self, request: &IsqRequest) -> Result<IsqPlanParams>;

    /// Add a delta weight from LoRA to the weights. This should be prescaled with alpha.
    fn add_delta_w(&self, delta: &Tensor) -> Result<Arc<dyn QuantMethod>>;

    /// If the quant is backed by a qmatmul.
    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<IsqType>,
        device: Device,
        n_quantized: &AtomicUsize,
        imatrix_weight: Option<Vec<f32>>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>>;

    fn unquant_weight_bias(&self) -> Option<(Tensor, Option<Tensor>)> {
        None
    }

    fn is_dynamic_lora_active(&self) -> bool {
        false
    }

    fn preserve_dynamic_lora(&self, replacement: Arc<dyn QuantMethod>) -> Arc<dyn QuantMethod> {
        replacement
    }

    fn has_bias(&self) -> bool {
        false
    }

    /// The weight's shape where neither [`Self::get_qtensor`] nor [`Self::unquant_weight_bias`] gives it.
    fn weight_dims(&self) -> Option<Vec<usize>> {
        None
    }

    /// Begin tracking stats into an ImatrixLayerStats
    fn begin_track_stats(&self) -> Result<()> {
        inference_tensor::bail!("`{}` does not support tracking stats.", self.name())
    }

    /// Begin collecting the input Hessian (`x^T x`) for EXL3 quantization; `end_track_stats` returns it.
    fn begin_track_hessian(&self) -> Result<()> {
        inference_tensor::bail!("`{}` does not collect Hessians.", self.name())
    }

    /// Begin keeping every forward's input (rows of `in`), for [`Self::take_captured_inputs`].
    fn begin_capture_inputs(&self) -> Result<()> {
        inference_tensor::bail!("`{}` does not capture its inputs.", self.name())
    }

    /// The inputs kept since capturing began or the last take, in order.
    fn take_captured_inputs(&self) -> Result<Vec<Tensor>> {
        inference_tensor::bail!("`{}` does not capture its inputs.", self.name())
    }

    /// End tracking stats into an ImatrixLayerStats. Returns the computed imatrix.
    fn end_track_stats(&self) -> Result<Tensor> {
        inference_tensor::bail!("`{}` does not support tracking stats.", self.name())
    }

    /// (forward calls, token rows) accumulated by stats tracking, if enabled.
    fn stats_snapshot(&self) -> Option<(usize, usize)> {
        None
    }

    /// Feed routed activations for per-expert stats; called by the owning MoE block, which alone
    /// knows the token-to-expert pairing. No-op unless routed tracking is enabled.
    fn process_routed_stats(&self, _x: &Tensor, _ids: &Tensor) -> Result<()> {
        Ok(())
    }

    fn is_distributed(&self) -> Option<DistributedKind> {
        None
    }

    fn dummy_info(&self) -> Option<DummyLayerInfo> {
        None
    }
}

pub fn try_forward_with_shared_quantized_activation(
    a: &Tensor,
    methods: &[&dyn QuantMethod],
) -> Result<Option<Vec<Tensor>>> {
    let Some(first) = methods.first() else {
        return Ok(Some(Vec::new()));
    };
    if !matches!(a.dtype(), DType::F16 | DType::BF16) {
        return Ok(None);
    }
    let Some(scheme) = first.activation_quantization_scheme_for(a) else {
        return Ok(None);
    };
    if first.preferred_activation_scale_layout_for(a) != Some(ActivationScaleLayout::RowMajor) {
        return Ok(None);
    }
    let global_scale = first.activation_quantization_global_scale();
    if methods.iter().skip(1).any(|method| {
        method.activation_quantization_scheme_for(a) != Some(scheme)
            || method.activation_quantization_global_scale() != global_scale
            || method.preferred_activation_scale_layout_for(a)
                != Some(ActivationScaleLayout::RowMajor)
    }) {
        return Ok(None);
    }
    if scheme == nvfp4::NVFP4_ACTIVATION_SCHEME {
        let Some(calibration) = first.nvfp4_input_calibration() else {
            return Ok(None);
        };
        if methods.iter().skip(1).any(|method| {
            method
                .nvfp4_input_calibration()
                .is_none_or(|other| !calibration.matches(other))
        }) {
            return Ok(None);
        }
    }
    let activation = first.quantize_activation(a)?;
    if activation.scheme() != scheme {
        inference_tensor::bail!(
            "{} produced activation quantization scheme {:?}, expected {:?}",
            first.name(),
            activation.scheme(),
            scheme
        );
    }
    if activation.global_scale() != global_scale {
        inference_tensor::bail!(
            "shared activation quantizer returned a different calibrated global scale"
        );
    }
    if activation.scale_layout() != ActivationScaleLayout::RowMajor {
        inference_tensor::bail!(
            "{} produced activation scale layout {:?}, expected row-major",
            first.name(),
            activation.scale_layout()
        );
    }
    methods
        .iter()
        .map(|method| method.forward_quantized(&activation))
        .collect::<Result<Vec<_>>>()
        .map(Some)
}

pub fn try_forward_fused_quantized_glu(
    gate: &Tensor,
    value: &Tensor,
    projection: &dyn QuantMethod,
    activation: GluActivationType,
) -> Result<Option<Tensor>> {
    #[cfg(feature = "cuda")]
    {
        if !matches!(gate.dtype(), DType::BF16 | DType::F16)
            || gate.dtype() != value.dtype()
            || gate.shape() != value.shape()
            || !gate.device().same_device(value.device())
            || !gate.device().is_cuda()
            || projection.is_dynamic_lora_active()
            || projection.stats_snapshot().is_some()
        {
            return Ok(None);
        }
        if let Some(quantized) = projection.try_quantize_glu(gate, value, activation)? {
            return projection.forward_quantized(&quantized).map(Some);
        }
        if gate.dtype() != DType::BF16 {
            return Ok(None);
        }
        let Some(scheme) = projection.activation_quantization_scheme_for(value) else {
            return Ok(None);
        };
        if scheme.dtype != DType::F8E4M3 || scheme.block_shape != [1, 128] {
            return Ok(None);
        }
        let Some(scale_layout @ ActivationScaleLayout::GroupMajor { row_alignment }) =
            projection.preferred_activation_scale_layout_for(value)
        else {
            return Ok(None);
        };
        let Some((&columns, batch_dims)) = value.dims().split_last() else {
            return Ok(None);
        };
        let rows = batch_dims
            .iter()
            .try_fold(1usize, |rows, dim| rows.checked_mul(*dim))
            .ok_or_else(|| {
                inference_tensor::Error::msg("fused GLU activation row count overflows usize")
            })?;
        if rows == 0 || columns == 0 {
            return Ok(None);
        }
        let scale_stride_m = aligned_activation_scale_rows(rows, row_alignment)?;
        let Some((quantized, scales)) = utils::fused_glu_quantized_bf16(
            gate,
            value,
            scheme.block_shape[1],
            scale_stride_m,
            activation,
        )?
        else {
            return Ok(None);
        };
        let quantized = QuantizedActivation::new_with_scale_layout(
            quantized,
            scales,
            value.dims().to_vec(),
            value.dtype(),
            scheme,
            scale_layout,
        )?;
        projection.forward_quantized(&quantized).map(Some)
    }

    #[cfg(not(feature = "cuda"))]
    {
        let _ = (gate, value, projection, activation);
        Ok(None)
    }
}

impl Module for dyn QuantMethod {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        QuantMethod::forward(self, xs)
    }
}

#[cfg(feature = "cuda")]
pub fn try_fused_quantized_ffn(
    xs: &Tensor,
    gate: &dyn QuantMethod,
    up: &dyn QuantMethod,
    down: &dyn QuantMethod,
    activation: GluActivationType,
) -> Result<Option<Tensor>> {
    if !xs.device().is_cuda() {
        return Ok(None);
    }
    if gate.stats_snapshot().is_some()
        || up.stats_snapshot().is_some()
        || down.stats_snapshot().is_some()
    {
        return Ok(None);
    }
    if gate.is_dynamic_lora_active() || up.is_dynamic_lora_active() || down.is_dynamic_lora_active()
    {
        return Ok(None);
    }
    if gate.has_bias() || up.has_bias() || down.has_bias() {
        return Ok(None);
    }
    if !matches!(xs.dtype(), DType::BF16 | DType::F16 | DType::F32) {
        return Ok(None);
    }

    if let Some(outputs) = try_forward_with_shared_quantized_activation(xs, &[gate, up])? {
        let [gate_out, up_out]: [Tensor; 2] = outputs.try_into().map_err(|_| {
            inference_tensor::Error::msg(
                "shared gate/up projection returned the wrong output count",
            )
        })?;
        if let Some(output) = try_forward_fused_quantized_glu(&gate_out, &up_out, down, activation)?
        {
            return Ok(Some(output));
        }
        let intermediate = fused_glu(&gate_out, &up_out, activation)?;
        return Ok(Some(down.forward(&intermediate)?));
    }

    let (flat_batch, k) = match xs.dims() {
        [batch, k] => (*batch, *k),
        [batch, rows, k] => (*batch * *rows, *k),
        _ => return Ok(None),
    };
    if flat_batch < gguf::GGUF_AFFINE_MIN_BATCH {
        return Ok(None);
    }

    let Some(gate_q) = gate.get_qtensor() else {
        return Ok(None);
    };
    let Some(up_q) = up.get_qtensor() else {
        return Ok(None);
    };
    let Some(down_q) = down.get_qtensor() else {
        return Ok(None);
    };
    if gate_q.shape() != up_q.shape() {
        return Ok(None);
    }
    let (intermediate, gate_cols) = gate_q.shape().dims2()?;
    let (_, down_cols) = down_q.shape().dims2()?;
    if gate_cols != k || down_cols != intermediate {
        return Ok(None);
    }
    if !gate_q.device().same_device(xs.device())
        || !up_q.device().same_device(xs.device())
        || !down_q.device().same_device(xs.device())
    {
        return Ok(None);
    }

    #[cfg(has_marlin_kernels)]
    {
        let gate_ready = gate.prepare_gguf_affine_raw(flat_batch, xs.dtype(), xs.device())?;
        let up_ready = up.prepare_gguf_affine_raw(flat_batch, xs.dtype(), xs.device())?;
        let down_ready = down.prepare_gguf_affine_raw(flat_batch, xs.dtype(), xs.device())?;
        if gate_ready && up_ready && down_ready {
            let gate_out = gate
                .try_gguf_affine_forward_raw(xs)?
                .expect("prepared GGUF affine gate projection");
            let up_out = up
                .try_gguf_affine_forward_raw(xs)?
                .expect("prepared GGUF affine up projection");
            let intermediate = fused_glu(&gate_out, &up_out, activation)?;
            drop(gate_out);
            drop(up_out);
            let out = down
                .try_gguf_affine_forward_raw(&intermediate)?
                .expect("prepared GGUF affine down projection");
            return Ok(Some(out));
        }
    }

    if gguf::fast_mmvq::prefers_mmvq(gate_q.dtype(), flat_batch) {
        return Ok(None);
    }
    if gate_q.dtype() != up_q.dtype()
        || !gguf::fast_mmq::supports(gate_q.dtype())
        || !gguf::fast_mmq::supports(down_q.dtype())
    {
        return Ok(None);
    }

    Ok(Some(gguf::fast_mmq::fused_ffn(
        &gate_q, &up_q, &down_q, xs, activation,
    )?))
}

#[cfg(feature = "cuda")]
pub fn try_fused_quantized_gate_up(
    xs: &Tensor,
    gate: &dyn QuantMethod,
    up: &dyn QuantMethod,
    activation: GluActivationType,
) -> Result<Option<Tensor>> {
    if !xs.device().is_cuda() {
        return Ok(None);
    }
    if gate.stats_snapshot().is_some() || up.stats_snapshot().is_some() {
        return Ok(None);
    }
    if gate.is_dynamic_lora_active() || up.is_dynamic_lora_active() {
        return Ok(None);
    }
    if gate.has_bias() || up.has_bias() {
        return Ok(None);
    }
    if !matches!(xs.dtype(), DType::BF16 | DType::F16 | DType::F32) {
        return Ok(None);
    }

    if let Some(outputs) = try_forward_with_shared_quantized_activation(xs, &[gate, up])? {
        let [gate_out, up_out]: [Tensor; 2] = outputs.try_into().map_err(|_| {
            inference_tensor::Error::msg(
                "shared gate/up projection returned the wrong output count",
            )
        })?;
        return Ok(Some(fused_glu(&gate_out, &up_out, activation)?));
    }

    let Some(gate_q) = gate.get_qtensor() else {
        return Ok(None);
    };
    let Some(up_q) = up.get_qtensor() else {
        return Ok(None);
    };
    if gate_q.shape() != up_q.shape() {
        return Ok(None);
    }

    let Some((&k, batch_dims)) = xs.dims().split_last() else {
        return Ok(None);
    };
    let flat_batch = batch_dims.iter().product::<usize>();
    if flat_batch == 0 {
        return Ok(None);
    }
    let (_, ncols) = gate_q.shape().dims2()?;
    if k != ncols {
        return Ok(None);
    }

    #[cfg(has_marlin_kernels)]
    if flat_batch >= gguf::GGUF_AFFINE_MIN_BATCH {
        let gate_ready = gate.prepare_gguf_affine_raw(flat_batch, xs.dtype(), xs.device())?;
        let up_ready = up.prepare_gguf_affine_raw(flat_batch, xs.dtype(), xs.device())?;
        if gate_ready && up_ready {
            let gate_out = gate
                .try_gguf_affine_forward_raw(xs)?
                .expect("prepared GGUF affine gate projection");
            let up_out = up
                .try_gguf_affine_forward_raw(xs)?
                .expect("prepared GGUF affine up projection");
            return Ok(Some(fused_glu(&gate_out, &up_out, activation)?));
        }
    }

    if gate_q.dtype() != up_q.dtype() {
        return Ok(None);
    }
    if gguf::fast_mmvq::prefers_fused_mmvq(gate_q.dtype(), flat_batch) {
        if !gguf::fast_mmvq::supports_fused_glu(xs.dtype(), gate_q.dtype()) {
            return Ok(None);
        }
        Ok(Some(gguf::fast_mmvq::fused_glu(
            &gate_q, &up_q, xs, activation,
        )?))
    } else if gguf::fast_mmvq::prefers_mmvq(gate_q.dtype(), flat_batch) {
        // the tensor-core matvec has no fused form: gate and up each take it
        Ok(None)
    } else {
        if !gguf::fast_mmq::supports(gate_q.dtype()) {
            return Ok(None);
        }
        Ok(Some(gguf::fast_mmq::fused_glu(
            &gate_q, &up_q, xs, activation,
        )?))
    }
}

/// A decode's gate and up GGUF projections and their GLU as one Vulkan matvec, or `None` where it does not apply.
pub fn try_fused_gate_up_vulkan(
    xs: &Tensor,
    gate: &dyn QuantMethod,
    up: &dyn QuantMethod,
    activation: GluActivationType,
) -> Result<Option<Tensor>> {
    if !xs.device().is_vulkan() || gate.stats_snapshot().is_some() || up.stats_snapshot().is_some()
    {
        return Ok(None);
    }
    let (Some(gate_w), Some(up_w)) = (gate.vulkan_block_weight(), up.vulkan_block_weight()) else {
        return Ok(None);
    };
    let scales = [gate.vulkan_output_scale(), up.vulkan_output_scale()];
    gate_w.glu_mat_vec(&up_w, xs, utils::vulkan_glu_act(activation), scales)
}

/// CPU fused m==1 matmuls sharing one lhs: one input quantization + one parallel region
/// (aarch64 repacked GEMV). Returns None when any weight is unsupported.
pub fn try_fused_gemv_shared_lhs_cpu(
    xs: &Tensor,
    ws: &[&dyn QuantMethod],
) -> Result<Option<Vec<Tensor>>> {
    if !xs.device().is_cpu() || xs.dtype() != DType::F32 {
        return Ok(None);
    }
    if ws.iter().any(|w| w.has_bias()) {
        return Ok(None);
    }
    let mut qs = Vec::with_capacity(ws.len());
    for w in ws {
        let Some(q) = w.get_qtensor() else {
            return Ok(None);
        };
        qs.push(q);
    }
    let refs: Vec<&inference_tensor::quantized::QTensor> = qs.iter().map(|a| a.as_ref()).collect();
    inference_tensor::quantized::QTensor::gemv_fused_shared_lhs(&refs, xs)
}

#[cfg(feature = "cuda")]
pub fn try_fused_quantized_qkv(
    xs: &Tensor,
    q: &dyn QuantMethod,
    k: &dyn QuantMethod,
    v: &dyn QuantMethod,
) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    if !xs.device().is_cuda() {
        return Ok(None);
    }
    if q.stats_snapshot().is_some() || k.stats_snapshot().is_some() || v.stats_snapshot().is_some()
    {
        return Ok(None);
    }
    if q.is_dynamic_lora_active() || k.is_dynamic_lora_active() || v.is_dynamic_lora_active() {
        return Ok(None);
    }
    if q.has_bias() || k.has_bias() || v.has_bias() {
        return Ok(None);
    }
    if !matches!(xs.dtype(), DType::BF16 | DType::F16 | DType::F32) {
        return Ok(None);
    }

    if let Some(outputs) = try_forward_with_shared_quantized_activation(xs, &[q, k, v])? {
        let [q_out, k_out, v_out]: [Tensor; 3] = outputs.try_into().map_err(|_| {
            inference_tensor::Error::msg("shared QKV projection returned the wrong output count")
        })?;
        return Ok(Some((q_out, k_out, v_out)));
    }

    let Some(q_q) = q.get_qtensor() else {
        return Ok(None);
    };
    let Some(k_q) = k.get_qtensor() else {
        return Ok(None);
    };
    let Some(v_q) = v.get_qtensor() else {
        return Ok(None);
    };

    let Some((&input_cols, batch_dims)) = xs.dims().split_last() else {
        return Ok(None);
    };
    let flat_batch = batch_dims.iter().product::<usize>();
    if flat_batch == 0 {
        return Ok(None);
    }
    let (_, q_cols) = q_q.shape().dims2()?;
    let (_, k_cols) = k_q.shape().dims2()?;
    let (_, v_cols) = v_q.shape().dims2()?;
    if input_cols != q_cols || input_cols != k_cols || input_cols != v_cols {
        return Ok(None);
    }

    #[cfg(has_marlin_kernels)]
    if flat_batch >= gguf::GGUF_AFFINE_MIN_BATCH {
        let q_ready = q.prepare_gguf_affine_raw(flat_batch, xs.dtype(), xs.device())?;
        let k_ready = k.prepare_gguf_affine_raw(flat_batch, xs.dtype(), xs.device())?;
        let v_ready = v.prepare_gguf_affine_raw(flat_batch, xs.dtype(), xs.device())?;
        if q_ready && k_ready && v_ready {
            let q_out = q
                .try_gguf_affine_forward_raw(xs)?
                .expect("prepared GGUF affine query projection");
            let k_out = k
                .try_gguf_affine_forward_raw(xs)?
                .expect("prepared GGUF affine key projection");
            let v_out = v
                .try_gguf_affine_forward_raw(xs)?
                .expect("prepared GGUF affine value projection");
            return Ok(Some((q_out, k_out, v_out)));
        }
    }

    let dtype = q_q.dtype();
    if dtype != k_q.dtype() || dtype != v_q.dtype() {
        return Ok(None);
    }
    if gguf::fast_mmvq::prefers_fused_mmvq(dtype, flat_batch) {
        if !gguf::fast_mmvq::supports(dtype) {
            return Ok(None);
        }
        Ok(Some(gguf::fast_mmvq::fused_qkv(&q_q, &k_q, &v_q, xs)?))
    } else if gguf::fast_mmvq::prefers_mmvq(dtype, flat_batch) {
        // the tensor-core matvec has no fused form: q, k and v each take it
        Ok(None)
    } else {
        if !gguf::fast_mmq::supports(dtype) {
            return Ok(None);
        }
        Ok(Some(gguf::fast_mmq::fused_qkv(&q_q, &k_q, &v_q, xs)?))
    }
}

/// Metal fused gate+up: single Metal kernel that does both matmuls with shared
/// x reads and applies the GLU activation in-register before writing one output.
#[cfg(feature = "metal")]
pub fn try_fused_gate_up_metal(
    xs: &Tensor,
    gate: &dyn QuantMethod,
    up: &dyn QuantMethod,
    activation: GluActivationType,
) -> Result<Option<Tensor>> {
    use inference_tensor::{MetalStorage, Shape, Storage, backend::BackendStorage};

    if gate.has_bias() || up.has_bias() {
        return Ok(None);
    }
    // a fused product would leave the statistics out
    if gate.stats_snapshot().is_some() || up.stats_snapshot().is_some() {
        return Ok(None);
    }
    if !matches!(xs.dtype(), DType::BF16 | DType::F16 | DType::F32) {
        return Ok(None);
    }
    if !xs.device().is_metal() {
        return Ok(None);
    }

    let Some(gi) = gate.afq_inner() else {
        return Ok(None);
    };
    let Some(ui) = up.afq_inner() else {
        return Ok(None);
    };
    if gi.bits != ui.bits || gi.group_size != ui.group_size {
        return Ok(None);
    }
    if gi.scales.dtype() != xs.dtype() || ui.scales.dtype() != xs.dtype() {
        return Ok(None);
    }
    if gi.w_q.rank() != 2 || ui.w_q.rank() != 2 {
        return Ok(None);
    }
    let k = xs.dim(D::Minus1)?;
    let n_gate = gi.w_q.dim(0)?;
    let n_up = ui.w_q.dim(0)?;
    if n_gate != n_up {
        return Ok(None);
    }
    let n = n_gate;
    // qmm_t kernel uses BM=32 tiles; for small M (decode) it wastes most of the
    // tile. Let the caller fall back to separate qmv-based forwards.
    let probe_m = xs.elem_count() / k;
    if probe_m < 16 {
        return Ok(None);
    }
    if k * gi.bits as usize / 8 / 4 != gi.w_q.dim(1)? {
        // unexpected pack factor; let the generic path handle it
        return Ok(None);
    }

    let act_code: u32 = match activation {
        GluActivationType::Silu => 0,
        GluActivationType::Gelu => 1,
        GluActivationType::GeluErf => 2,
        GluActivationType::Relu => 3,
        GluActivationType::Sigmoid => return Ok(None),
    };

    let xs = xs.contiguous()?;
    let m = xs.elem_count() / k;
    if m == 0 {
        return Ok(None);
    }

    let (xs_storage, xs_layout) = xs.storage_and_layout();
    let Storage::Metal(xs_storage) = &*xs_storage else {
        return Ok(None);
    };
    let (g_w_s, _) = gi.w_q.storage_and_layout();
    let Storage::Metal(g_w_s) = &*g_w_s else {
        return Ok(None);
    };
    let (g_s_s, _) = gi.scales.storage_and_layout();
    let Storage::Metal(g_s_s) = &*g_s_s else {
        return Ok(None);
    };
    let (g_b_s, _) = gi.biases.storage_and_layout();
    let Storage::Metal(g_b_s) = &*g_b_s else {
        return Ok(None);
    };
    let (u_w_s, _) = ui.w_q.storage_and_layout();
    let Storage::Metal(u_w_s) = &*u_w_s else {
        return Ok(None);
    };
    let (u_s_s, _) = ui.scales.storage_and_layout();
    let Storage::Metal(u_s_s) = &*u_s_s else {
        return Ok(None);
    };
    let (u_b_s, _) = ui.biases.storage_and_layout();
    let Storage::Metal(u_b_s) = &*u_b_s else {
        return Ok(None);
    };

    let device = xs_storage.device().clone();
    let dtype = xs.dtype();
    let mut out_shape = xs.dims().to_vec();
    *out_shape.last_mut().unwrap() = n;
    let out = device.new_buffer(out_shape.iter().product(), dtype, "afq-gate-up-out")?;

    let encoder = device.command_encoder()?;
    encoder.set_label("afq-gate-up");

    metal_kernels::call_afq_qmm_gate_up(
        device.device(),
        &encoder,
        metal_kernels::Kernels::global(),
        dtype,
        (
            xs_storage.buffer(),
            xs_layout.start_offset() * dtype.size_in_bytes(),
        ),
        g_w_s.buffer(),
        g_s_s.buffer(),
        g_b_s.buffer(),
        u_w_s.buffer(),
        u_s_s.buffer(),
        u_b_s.buffer(),
        &out,
        m,
        n,
        k,
        gi.bits as usize,
        gi.group_size as usize,
        act_code,
    )
    .map_err(inference_tensor::Error::wrap)?;

    let out_t = Tensor::from((
        Storage::Metal(MetalStorage::new(
            out,
            device.clone(),
            out_shape.iter().product(),
            dtype,
        )),
        Shape::from(out_shape),
    ));
    Ok(Some(out_t))
}

/// Metal fused QKV: single Metal kernel that handles all three projections,
/// routing per-tile to the right weight matrix.
#[cfg(feature = "metal")]
pub fn try_fused_qkv_metal(
    xs: &Tensor,
    q: &dyn QuantMethod,
    k: &dyn QuantMethod,
    v: &dyn QuantMethod,
) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    use inference_tensor::{MetalStorage, Shape, Storage, backend::BackendStorage};

    if q.has_bias() || k.has_bias() || v.has_bias() {
        return Ok(None);
    }
    if q.stats_snapshot().is_some() || k.stats_snapshot().is_some() || v.stats_snapshot().is_some()
    {
        return Ok(None);
    }
    if !matches!(xs.dtype(), DType::BF16 | DType::F16 | DType::F32) {
        return Ok(None);
    }
    if !xs.device().is_metal() {
        return Ok(None);
    }

    let Some(qi) = q.afq_inner() else {
        return Ok(None);
    };
    let Some(ki) = k.afq_inner() else {
        return Ok(None);
    };
    let Some(vi) = v.afq_inner() else {
        return Ok(None);
    };
    if qi.bits != ki.bits || qi.bits != vi.bits {
        return Ok(None);
    }
    if qi.group_size != ki.group_size || qi.group_size != vi.group_size {
        return Ok(None);
    }
    if [&qi, &ki, &vi]
        .iter()
        .any(|p| p.scales.dtype() != xs.dtype())
    {
        return Ok(None);
    }
    if qi.w_q.rank() != 2 || ki.w_q.rank() != 2 || vi.w_q.rank() != 2 {
        return Ok(None);
    }
    let n_q = qi.w_q.dim(0)?;
    let n_k = ki.w_q.dim(0)?;
    let n_v = vi.w_q.dim(0)?;
    // The kernel routes by tile-aligned column boundaries; require N_q and
    // N_k to be multiples of the tile width (32). For Gemma-style models
    // those are already 32-multiples; fall back when they're not.
    if n_q % 32 != 0 || n_k % 32 != 0 || n_v % 32 != 0 {
        return Ok(None);
    }
    let k_dim = xs.dim(D::Minus1)?;
    // qmm_t kernel uses BM=32; for small M (decode) the tile is mostly empty.
    // Fall back to separate qmv calls.
    let probe_m = xs.elem_count() / k_dim;
    if probe_m < 16 {
        return Ok(None);
    }

    let xs = xs.contiguous()?;
    let m = xs.elem_count() / k_dim;
    if m == 0 {
        return Ok(None);
    }

    let (xs_s, xs_l) = xs.storage_and_layout();
    let Storage::Metal(xs_s) = &*xs_s else {
        return Ok(None);
    };
    let qws = qi.w_q.storage_and_layout().0;
    let qss = qi.scales.storage_and_layout().0;
    let qbs = qi.biases.storage_and_layout().0;
    let kws = ki.w_q.storage_and_layout().0;
    let kss = ki.scales.storage_and_layout().0;
    let kbs = ki.biases.storage_and_layout().0;
    let vws = vi.w_q.storage_and_layout().0;
    let vss = vi.scales.storage_and_layout().0;
    let vbs = vi.biases.storage_and_layout().0;
    let (Storage::Metal(qw_m), Storage::Metal(qs_m), Storage::Metal(qb_m)) = (&*qws, &*qss, &*qbs)
    else {
        return Ok(None);
    };
    let (Storage::Metal(kw_m), Storage::Metal(ks_m), Storage::Metal(kb_m)) = (&*kws, &*kss, &*kbs)
    else {
        return Ok(None);
    };
    let (Storage::Metal(vw_m), Storage::Metal(vs_m), Storage::Metal(vb_m)) = (&*vws, &*vss, &*vbs)
    else {
        return Ok(None);
    };

    let device = xs_s.device().clone();
    let dtype = xs.dtype();
    let mut q_shape = xs.dims().to_vec();
    let mut k_shape = q_shape.clone();
    let mut v_shape = q_shape.clone();
    *q_shape.last_mut().unwrap() = n_q;
    *k_shape.last_mut().unwrap() = n_k;
    *v_shape.last_mut().unwrap() = n_v;
    let q_out = device.new_buffer(q_shape.iter().product(), dtype, "afq-qkv-q")?;
    let k_out = device.new_buffer(k_shape.iter().product(), dtype, "afq-qkv-k")?;
    let v_out = device.new_buffer(v_shape.iter().product(), dtype, "afq-qkv-v")?;

    let encoder = device.command_encoder()?;
    encoder.set_label("afq-qkv");

    metal_kernels::call_afq_qmm_qkv(
        device.device(),
        &encoder,
        metal_kernels::Kernels::global(),
        dtype,
        (xs_s.buffer(), xs_l.start_offset() * dtype.size_in_bytes()),
        qw_m.buffer(),
        qs_m.buffer(),
        qb_m.buffer(),
        kw_m.buffer(),
        ks_m.buffer(),
        kb_m.buffer(),
        vw_m.buffer(),
        vs_m.buffer(),
        vb_m.buffer(),
        &q_out,
        &k_out,
        &v_out,
        m,
        n_q,
        n_k,
        n_v,
        k_dim,
        qi.bits as usize,
        qi.group_size as usize,
    )
    .map_err(inference_tensor::Error::wrap)?;

    let q_t = Tensor::from((
        Storage::Metal(MetalStorage::new(
            q_out,
            device.clone(),
            q_shape.iter().product(),
            dtype,
        )),
        Shape::from(q_shape),
    ));
    let k_t = Tensor::from((
        Storage::Metal(MetalStorage::new(
            k_out,
            device.clone(),
            k_shape.iter().product(),
            dtype,
        )),
        Shape::from(k_shape),
    ));
    let v_t = Tensor::from((
        Storage::Metal(MetalStorage::new(
            v_out,
            device.clone(),
            v_shape.iter().product(),
            dtype,
        )),
        Shape::from(v_shape),
    ));
    Ok(Some((q_t, k_t, v_t)))
}

fn tensor_prefix(vb: &ShardedVarBuilder) -> String {
    let prefix = vb.prefix();
    if prefix.is_empty() {
        "<root>".to_string()
    } else {
        prefix
    }
}

fn missing_required_tensors(vb: &ShardedVarBuilder, required: &[&str]) -> Vec<String> {
    required
        .iter()
        .copied()
        .filter(|name| !vb.contains_tensor(name))
        .map(|name| safetensors::full_tensor_name(vb, name))
        .collect()
}

pub(crate) fn has_missing_required_tensors(vb: &ShardedVarBuilder, required: &[&str]) -> bool {
    required.iter().any(|name| !vb.contains_tensor(name))
}

pub(crate) fn make_dummy_or_error(
    context: &str,
    vb: &ShardedVarBuilder,
    required: &[&str],
) -> Result<Arc<dyn QuantMethod>> {
    let missing = missing_required_tensors(vb, required);
    if missing.is_empty() {
        inference_tensor::bail!(
            "Internal error: requested DummyLayer for {context} without missing tensors"
        );
    }

    let has_uqff_placeholder = required
        .iter()
        .any(|name| safetensors::is_uqff_dummy_tensor(vb, name));
    if !has_uqff_placeholder {
        inference_tensor::bail!(
            "Missing required tensor(s) for {context} at prefix `{}`: {}. Dummy layers are only allowed for tensors intentionally omitted while loading UQFF artifacts.",
            tensor_prefix(vb),
            missing.join(", ")
        );
    }

    Ok(Arc::new(DummyLayer::placeholder(DummyLayerInfo {
        context: context.to_string(),
        prefix: tensor_prefix(vb),
        missing_tensors: missing,
    })))
}

// Parallel wrappers pass `bias: false` and add the bias themselves, after any reduce.
pub(crate) fn checkpoint_linear(
    in_dim: usize,
    out_dim: usize,
    quant_conf: &QuantizedConfig,
    bias: bool,
    shard: Shard,
    vb: &ShardedVarBuilder,
) -> Result<Arc<dyn QuantMethod>> {
    match quant_conf {
        QuantizedConfig::GptqAwq { .. } => {
            gptq_linear(in_dim, out_dim, quant_conf, bias, vb.clone())
        }
        QuantizedConfig::Fp8 { .. }
        | QuantizedConfig::CompressedTensors { .. }
        | QuantizedConfig::ModelOpt { .. } => {
            fp8_config::checkpoint_linear_b(in_dim, out_dim, quant_conf, bias, shard, vb.clone())
        }
        QuantizedConfig::Bitsandbytes { .. } => Ok(Arc::new(BnbLinear::linear_b(
            in_dim,
            out_dim,
            bias,
            vb.clone(),
        )?)),
        QuantizedConfig::Afq { .. } => {
            AfqLayer::afq_linear_b(in_dim, out_dim, quant_conf, bias, vb.clone())
        }
        QuantizedConfig::MXFP4 {} => {
            MXFP4Layer::linear_b(in_dim, out_dim, quant_conf, bias, vb.clone())
        }
        QuantizedConfig::Exl3 { .. } => exl3::linear_b(in_dim, out_dim, bias, vb),
        QuantizedConfig::Bitnet { .. } => bitnet::linear_b(in_dim, out_dim, bias, vb),
    }
}

/// A fused projection's parts by module name and rows, each of the training run's `ranks` having written its share of
/// every part before the next rank's.
pub struct RankedFusion<'a> {
    pub parts: &'a [(&'a str, usize)],
    pub ranks: usize,
}

/// The parts of the FP8 projection `fused` under `vb` as layers of their own; `None` where its weight is not FP8, which
/// holds each part whole.
pub fn ranked_fusion_linears(
    in_dim: usize,
    fusion: &RankedFusion<'_>,
    config: &QuantizedConfig,
    vb: &ShardedVarBuilder,
    fused: &str,
) -> Result<Option<Vec<Arc<dyn QuantMethod>>>> {
    let Some(rows) = fp8_config::RankedRows::load(in_dim, fusion, config, &vb.pp(fused))? else {
        return Ok(None);
    };
    let layers = (0..fusion.parts.len()).map(|part| {
        let (name, out_dim) = fusion.parts[part];
        let vb = vb.pp(name);
        let layer = rows.part(part, &weight_source_load_device(&vb), vb.dtype())?;
        let spec = LoraLinearSpec::replicated(in_dim, out_dim);
        let layer = maybe_wrap_dynamic_lora(&vb, layer, spec)?;
        apply_immediate_isq_sharded(layer, vb, Some(Shard::default()))
    });
    layers.collect::<Result<_>>().map(Some)
}

/// Row group `group` of `groups` of a checkpoint's quantized `[out_dim, in_dim]` weight, as a layer of its own.
pub fn checkpoint_row_group(
    in_dim: usize,
    out_dim: usize,
    group: usize,
    groups: usize,
    config: &QuantizedConfig,
    vb: &ShardedVarBuilder,
) -> Result<Arc<dyn QuantMethod>> {
    let rows = Shard::Simple {
        dim: 0,
        rank: group,
        world_size: groups,
    };
    checkpoint_linear(in_dim, out_dim, config, false, rows, vb)
}

pub fn linear_no_bias(
    in_dim: usize,
    out_dim: usize,
    config: &Option<QuantizedConfig>,
    vb: ShardedVarBuilder,
) -> Result<Arc<dyn QuantMethod>> {
    linear_b(in_dim, out_dim, false, config, vb)
}

pub fn linear(
    in_dim: usize,
    out_dim: usize,
    config: &Option<QuantizedConfig>,
    vb: ShardedVarBuilder,
) -> Result<Arc<dyn QuantMethod>> {
    linear_b(in_dim, out_dim, true, config, vb)
}

pub fn linear_b(
    in_dim: usize,
    out_dim: usize,
    bias: bool,
    config: &Option<QuantizedConfig>,
    vb: ShardedVarBuilder,
) -> Result<Arc<dyn QuantMethod>> {
    let base_vb = vb.clone();
    let spec = LoraLinearSpec::replicated(in_dim, out_dim);
    if let Some(layer) = distributed::layers::load_weight_source_linear(&base_vb)? {
        let layer = maybe_wrap_dynamic_lora(&base_vb, layer, spec)?;
        return apply_immediate_isq_sharded(layer, base_vb, Some(Shard::default()));
    }
    let vb = if should_apply_immediate_isq(&vb) {
        vb.set_device(Device::Cpu)
    } else {
        vb
    };

    let implied = exl3::implied_config(config, &vb);
    let layer = if let Some(quant_conf) = implied.as_ref().or(config.as_ref()) {
        checkpoint_linear(in_dim, out_dim, quant_conf, bias, Shard::default(), &vb)?
    } else {
        let (context, required): (_, &[&str]) = if bias {
            ("linear", &["weight", "bias"])
        } else {
            ("linear_no_bias", &["weight"])
        };
        if has_missing_required_tensors(&vb, required) {
            make_dummy_or_error(context, &vb, required)?
        } else {
            let weight = vb.get_with_hints((out_dim, in_dim), "weight", Default::default())?;
            let bias = bias
                .then(|| vb.get_with_hints((out_dim,), "bias", Default::default()))
                .transpose()?;
            Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
                Linear::new(weight, bias),
            ))?)
        }
    };
    let layer = maybe_wrap_dynamic_lora(&base_vb, layer, spec)?;
    apply_immediate_isq_sharded(layer, base_vb, Some(Shard::default()))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[test]
    fn plain_bits_are_an_afq_type_on_metal_and_a_gguf_one_elsewhere() {
        assert_eq!(IsqBits::Four.resolve_for(true), IsqType::AFQ4);
        assert_eq!(IsqBits::Four.resolve_for(false), IsqType::Q4K);
    }

    #[test]
    fn a_towers_layers_are_not_the_decoders() {
        let index = super::layer_index_from_prefix;
        assert_eq!(index("model.language_model.layers.3.mlp.up_proj"), Some(3));
        assert_eq!(index("model.vision_tower.encoder.layers.3.fc1"), None);
        assert_eq!(index("mtp.layers.0.mlp.up_proj"), None);
    }

    // EXL3's bits are fractional, which the other formats' integer `bits` would refuse
    #[test]
    fn an_exl3_config_keeps_its_fractional_bits() {
        let config: QuantizedConfig = serde_json::from_str(
            r#"{"quant_method":"exl3","version":"0.0.1","bits":3.5,"head_bits":6}"#,
        )
        .unwrap();
        assert!(matches!(config, QuantizedConfig::Exl3 { bits } if bits == 3.5));
        assert_eq!(config.name(), "exl3");
    }

    #[test]
    fn a_bitnet_config_deserializes_offline_autobitlinear() {
        let config: QuantizedConfig = serde_json::from_str(
            r#"{"quant_method":"bitnet","linear_class":"autobitlinear","quantization_mode":"offline"}"#,
        )
        .unwrap();
        assert!(matches!(
            config,
            QuantizedConfig::Bitnet {
                linear_class: Some(ref cls),
                quantization_mode: Some(ref mode),
            } if cls == "autobitlinear" && mode == "offline"
        ));
        assert_eq!(config.name(), "bitnet");
    }

    #[test]
    fn cpu_matmul_keeps_the_operand_dtype() -> Result<()> {
        let device = Device::Cpu;
        // 1 + 2^-12 rounds to 1 in F16
        let a = Tensor::new(&[[1f32 + 1. / 4096.]], &device)?;
        let one = Tensor::new(&[[1f32]], &device)?;
        assert_eq!(
            MatMul.matmul(&a, &one)?.to_vec2::<f32>()?,
            vec![vec![1. + 1. / 4096.]]
        );
        let half = Tensor::new(&[[2f32]], &device)?.to_dtype(DType::F16)?;
        assert_eq!(
            MatMul.matmul(&a, &half)?.to_vec2::<f32>()?,
            vec![vec![2. + 2. / 4096.]]
        );
        // past F16's 65504
        let big = Tensor::new(&[[300f32]], &device)?.to_dtype(DType::BF16)?;
        let product = MatMul.matmul(&big, &big)?;
        assert_eq!(product.dtype(), DType::BF16);
        assert!(product.to_dtype(DType::F32)?.to_vec2::<f32>()?[0][0].is_finite());
        Ok(())
    }

    #[derive(Debug)]
    struct SharedActivationProbe(Option<f32>);

    impl QuantizedSerde for SharedActivationProbe {
        fn name(&self) -> &'static str {
            "shared-activation-probe"
        }
    }

    impl QuantMethod for SharedActivationProbe {
        fn new(_method: QuantMethodConfig) -> Result<Self> {
            Ok(Self(None))
        }

        fn dequantize_w(&self) -> Result<Tensor> {
            Tensor::zeros((1, 1), DType::F32, &Device::Cpu)
        }

        fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
            Ok(a.clone())
        }

        fn activation_quantization_scheme(&self) -> Option<ActivationQuantizationScheme> {
            Some(ActivationQuantizationScheme {
                dtype: DType::F8E4M3,
                block_shape: [1, 4],
            })
        }

        fn activation_quantization_global_scale(&self) -> Option<f32> {
            self.0
        }

        fn quantize_activation(&self, _a: &Tensor) -> Result<QuantizedActivation> {
            panic!("unsupported activation dtype reached the quantizer")
        }

        fn quantized_act_type(&self) -> Option<DType> {
            None
        }

        fn dtype_and_device(&self) -> (DType, Device) {
            (DType::F8E4M3, Device::Cpu)
        }

        fn plan_isq(&self, _request: &IsqRequest) -> Result<IsqPlanParams> {
            inference_tensor::bail!("probe cannot be quantized")
        }

        fn add_delta_w(&self, _delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
            inference_tensor::bail!("probe cannot apply deltas")
        }

        fn apply_isq(
            self: Arc<Self>,
            _dtype: Option<IsqType>,
            _device: Device,
            _n_quantized: &AtomicUsize,
            _imatrix_weight: Option<Vec<f32>>,
            _guard: QuantizeOntoGuard,
        ) -> Result<Arc<dyn QuantMethod>> {
            Ok(self)
        }
    }

    #[test]
    fn shared_activation_requires_matching_global_calibration() -> Result<()> {
        let input = Tensor::zeros((2, 4), DType::BF16, &Device::Cpu)?;
        let first = SharedActivationProbe(Some(0.25));
        let second = SharedActivationProbe(Some(0.5));
        assert!(
            try_forward_with_shared_quantized_activation(&input, &[&first, &second])?.is_none()
        );
        Ok(())
    }

    #[test]
    fn packed_nvfp4_activation_keeps_logical_shape_and_rejects_wrong_scales() -> Result<()> {
        const ROWS: usize = 2;
        let source = Tensor::zeros((ROWS, 1, NVFP4_BLOCK_SIZE), DType::BF16, &Device::Cpu)?;
        let packed = Tensor::zeros((ROWS, NVFP4_BLOCK_SIZE / 2), DType::U8, &Device::Cpu)?;
        let scales = Tensor::ones((ROWS, 1), DType::F8E4M3, &Device::Cpu)?;
        let activation =
            QuantizedActivation::new_nvfp4(packed.clone(), scales.clone(), &source, 0.25)?;
        assert_eq!(activation.source_shape(), source.dims());
        assert_eq!(activation.quantized().dims(), &[ROWS, NVFP4_BLOCK_SIZE / 2]);
        assert_eq!(activation.global_scale(), Some(0.25));
        assert!(
            QuantizedActivation::new_nvfp4(
                packed.clone(),
                scales.to_dtype(DType::F32)?,
                &source,
                0.25
            )
            .is_err()
        );
        assert!(QuantizedActivation::new_nvfp4(packed, scales, &source, f32::NAN).is_err());
        Ok(())
    }

    #[test]
    fn shared_activation_falls_back_for_unsupported_input_dtype() -> Result<()> {
        let input = Tensor::zeros((1, 4), DType::F32, &Device::Cpu)?;
        let method = SharedActivationProbe(None);
        assert!(try_forward_with_shared_quantized_activation(&input, &[&method])?.is_none());
        Ok(())
    }

    #[test]
    fn fused_glu_quantization_defaults_to_fallback() -> Result<()> {
        let input = Tensor::zeros((2, 16), DType::BF16, &Device::Cpu)?;
        let method = SharedActivationProbe(None);
        assert!(
            method
                .try_quantize_glu(&input, &input, GluActivationType::Relu)?
                .is_none()
        );
        Ok(())
    }

    #[test]
    fn fused_quantized_glu_falls_back_off_cuda() -> Result<()> {
        let gate = Tensor::zeros((3, 4), DType::BF16, &Device::Cpu)?;
        let value = Tensor::ones((3, 4), DType::BF16, &Device::Cpu)?;
        let method = SharedActivationProbe(None);
        assert!(
            try_forward_fused_quantized_glu(&gate, &value, &method, GluActivationType::Sigmoid,)?
                .is_none()
        );
        Ok(())
    }

    #[test]
    fn group_major_scale_rows_follow_physical_bucket() -> Result<()> {
        let alignment = NonZeroUsize::new(4).unwrap();
        assert_eq!(aligned_activation_scale_rows(1, alignment)?, 4);
        assert_eq!(aligned_activation_scale_rows(5, alignment)?, 8);
        assert_eq!(aligned_activation_scale_rows(16, alignment)?, 16);
        assert!(aligned_activation_scale_rows(usize::MAX, alignment).is_err());
        Ok(())
    }

    #[test]
    fn quantized_activation_validates_flattened_shape_and_scale_grid() -> Result<()> {
        let scheme = ActivationQuantizationScheme {
            dtype: DType::F8E4M3,
            block_shape: [1, 4],
        };
        let quantized = Tensor::zeros((6, 8), DType::F8E4M3, &Device::Cpu)?;
        let scales = Tensor::zeros((6, 2), DType::F32, &Device::Cpu)?;
        let activation = QuantizedActivation::new(
            quantized.clone(),
            scales,
            vec![2, 3, 8],
            DType::BF16,
            scheme,
        )?;
        assert_eq!(activation.source_shape(), &[2, 3, 8]);
        assert_eq!(activation.source_dtype(), DType::BF16);
        assert_eq!(activation.scheme(), scheme);
        assert_eq!(activation.scale_layout(), ActivationScaleLayout::RowMajor);

        let wrong_scales = Tensor::zeros((3, 2), DType::F32, &Device::Cpu)?;
        assert!(
            QuantizedActivation::new(quantized, wrong_scales, vec![2, 3, 8], DType::BF16, scheme,)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn quantized_activation_validates_group_major_scale_layout() -> Result<()> {
        let scheme = ActivationQuantizationScheme {
            dtype: DType::F8E4M3,
            block_shape: [1, 128],
        };
        let layout = ActivationScaleLayout::GroupMajor {
            row_alignment: std::num::NonZeroUsize::new(4).unwrap(),
        };
        let quantized = Tensor::zeros((5, 256), DType::F8E4M3, &Device::Cpu)?;
        let scales = Tensor::zeros((2, 8), DType::F32, &Device::Cpu)?;
        let activation = QuantizedActivation::new_with_scale_layout(
            quantized.clone(),
            scales,
            vec![5, 256],
            DType::BF16,
            scheme,
            layout,
        )?;
        assert_eq!(activation.scale_layout(), layout);
        let fused = FusedRmsNormQuantized::new(
            Tensor::zeros((5, 256), DType::BF16, &Device::Cpu)?,
            activation,
        )?;
        assert_eq!(fused.residual().dims(), &[5, 256]);
        assert_eq!(fused.activation().scales().dims(), &[2, 8]);

        let wrong_scales = Tensor::zeros((5, 2), DType::F32, &Device::Cpu)?;
        assert!(
            QuantizedActivation::new_with_scale_layout(
                quantized.clone(),
                wrong_scales,
                vec![5, 256],
                DType::BF16,
                scheme,
                layout,
            )
            .is_err()
        );
        let row_blocked_scheme = ActivationQuantizationScheme {
            dtype: DType::F8E4M3,
            block_shape: [2, 128],
        };
        assert!(
            QuantizedActivation::new_with_scale_layout(
                quantized,
                Tensor::zeros((2, 8), DType::F32, &Device::Cpu)?,
                vec![5, 256],
                DType::BF16,
                row_blocked_scheme,
                layout,
            )
            .is_err()
        );
        Ok(())
    }

    struct DenseWeightSource;

    impl QuantizedWeightSource for DenseWeightSource {
        fn contains(&self, name: &str) -> bool {
            name == "foo.weight"
        }

        fn load_linear(
            &self,
            key: &str,
            device: &Device,
            _shard: Shard,
        ) -> Result<Option<Arc<dyn QuantMethod>>> {
            if key != "foo" {
                return Ok(None);
            }
            let weight = Tensor::zeros((3, 2), DType::F32, device)?;
            Ok(Some(Arc::new(UnquantLinear::new(
                QuantMethodConfig::Unquantized(Linear::new(weight, None)),
            )?)))
        }

        fn load_optional_tensor(&self, _name: &str, _device: &Device) -> Result<Option<Tensor>> {
            Ok(None)
        }

        fn shard_alignment(&self, _key: &str) -> Result<usize> {
            Ok(1)
        }

        fn pack_factor(&self, _dtype: DType) -> Result<PackFactor> {
            Ok(crate::PackFactor::ONE)
        }

        fn pack_factor_for(&self, _key: &str, _dtype: DType) -> Result<Option<PackFactor>> {
            Ok(Some(crate::PackFactor::ONE))
        }
    }

    #[cfg(feature = "cuda")]
    struct RecordingWeightSource {
        load_devices: Arc<std::sync::Mutex<Vec<bool>>>,
    }

    #[cfg(feature = "cuda")]
    impl QuantizedWeightSource for RecordingWeightSource {
        fn contains(&self, name: &str) -> bool {
            name == "foo.weight"
        }

        fn load_linear(
            &self,
            key: &str,
            device: &Device,
            _shard: Shard,
        ) -> Result<Option<Arc<dyn QuantMethod>>> {
            if key != "foo" {
                return Ok(None);
            }
            self.load_devices.lock().unwrap().push(device.is_cpu());
            let weight = Tensor::zeros((3, 2), DType::F32, device)?;
            Ok(Some(Arc::new(UnquantLinear::new(
                QuantMethodConfig::Unquantized(Linear::new(weight, None)),
            )?)))
        }

        fn load_optional_tensor(&self, _name: &str, _device: &Device) -> Result<Option<Tensor>> {
            Ok(None)
        }

        fn shard_alignment(&self, _key: &str) -> Result<usize> {
            Ok(1)
        }

        fn pack_factor(&self, _dtype: DType) -> Result<PackFactor> {
            Ok(crate::PackFactor::ONE)
        }

        fn pack_factor_for(&self, _key: &str, _dtype: DType) -> Result<Option<PackFactor>> {
            Ok(Some(crate::PackFactor::ONE))
        }
    }

    fn empty_vb(make_dummy_regexes: Option<Vec<&str>>) -> ShardedVarBuilder {
        let backend: HashMap<String, Tensor> = HashMap::new();
        let make_dummy_regexes = make_dummy_regexes.map(|regexes| {
            Arc::new(
                regexes
                    .into_iter()
                    .map(Regex::new)
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .unwrap(),
            )
        });
        ShardedSafeTensors::wrap_with_dummy_regexes(
            backend,
            DType::F32,
            Device::Cpu,
            make_dummy_regexes,
        )
    }

    fn immediate_params(
        ty: Option<IsqType>,
        overrides: Vec<ImmediateIsqOverride>,
    ) -> ImmediateIsqParams {
        let (executor, _) = create_isq_executor(IsqExecutorConfig::new(ty));
        ImmediateIsqParams {
            guard: QuantizeOntoGuard::new(),
            ty,
            predicates: vec![Regex::new(r"\.weight$").unwrap()],
            promoted_predicates: vec![
                Regex::new(r"^model\.embed_tokens\.(?:weight|bias)$").unwrap(),
            ],
            overrides,
            executor,
            capture: IsqCaptureMode::Immediate,
        }
    }

    // the weight's own kernels are still queued on this thread's stream when a worker is given it
    #[cfg(feature = "cuda")]
    #[test]
    fn a_weight_still_landing_on_the_gpu_quantizes_as_from_the_host() -> Result<()> {
        const BUSY: usize = 4096;
        const ROUNDS: usize = 20;
        let Ok(cuda) = Device::new_cuda(0) else {
            return Ok(());
        };
        let params = immediate_params(Some(IsqType::Q8_0), Vec::new());
        let blocks = |w: Tensor| -> Result<Vec<u8>> {
            let layer = UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(w, None)))?;
            let ty = Some(IsqType::Q8_0);
            let pending = crate::utils::isq::spawn_pending_isq(
                Arc::new(layer),
                ty,
                cuda.clone(),
                &params,
                String::new(),
            );
            let layer = pending.resolve()?;
            let quantized = layer.get_qtensor().expect("a GGUF layer");
            Ok(quantized.data()?.into_owned())
        };
        let host = Tensor::randn(0f32, 1f32, (2, 64, 64), &Device::Cpu)?;
        let expected = blocks(host.clone())?;
        let values = host.to_device(&cuda)?;
        let landing = |rounds: usize| -> Result<Tensor> {
            let mut ones = Tensor::ones((BUSY, BUSY), DType::F32, &cuda)?;
            for _ in 0..rounds {
                ones = (ones.matmul(&ones)? / BUSY as f64)?;
            }
            values.broadcast_mul(&ones.narrow(0, 0, 1)?.narrow(1, 0, 1)?)
        };
        // a kernel's first use waits for the queue
        landing(1)?;
        assert!(blocks(landing(ROUNDS)?)? == expected);
        Ok(())
    }

    #[test]
    fn sensitive_tensor_policy_promotes_expected_types() {
        for ty in [IsqType::AFQ2, IsqType::AFQ3, IsqType::AFQ4] {
            assert_eq!(ty.promote_for_sensitive_tensor(), IsqType::AFQ6);
        }
        for ty in [IsqType::AFQ6, IsqType::AFQ8] {
            assert_eq!(ty.promote_for_sensitive_tensor(), IsqType::AFQ8);
        }
        for ty in [
            IsqType::Q2K,
            IsqType::Q3K,
            IsqType::Q4K,
            IsqType::Q4_0,
            IsqType::Q4_1,
        ] {
            assert_eq!(ty.promote_for_sensitive_tensor(), IsqType::Q6K);
        }
        for ty in [
            IsqType::Q5K,
            IsqType::Q6K,
            IsqType::Q8K,
            IsqType::Q5_0,
            IsqType::Q5_1,
            IsqType::Q8_0,
            IsqType::Q8_1,
        ] {
            assert_eq!(ty.promote_for_sensitive_tensor(), IsqType::Q8_0);
        }
        assert_eq!(IsqType::HQQ4.promote_for_sensitive_tensor(), IsqType::HQQ4);
    }

    // (type, dense elements a block, stored bytes a block) for every block format ISQ writes
    fn block_formats() -> Vec<(IsqType, usize, usize)> {
        let ggml = [
            (IsqType::Q4_0, GgmlDType::Q4_0),
            (IsqType::Q4_1, GgmlDType::Q4_1),
            (IsqType::Q5_0, GgmlDType::Q5_0),
            (IsqType::Q5_1, GgmlDType::Q5_1),
            (IsqType::Q8_0, GgmlDType::Q8_0),
            (IsqType::Q8_1, GgmlDType::Q8_1),
            (IsqType::Q2K, GgmlDType::Q2K),
            (IsqType::Q3K, GgmlDType::Q3K),
            (IsqType::Q4K, GgmlDType::Q4K),
            (IsqType::Q5K, GgmlDType::Q5K),
            (IsqType::Q6K, GgmlDType::Q6K),
            (IsqType::Q8K, GgmlDType::Q8K),
        ]
        .map(|(ty, q)| (ty, q.block_size(), q.type_size()));
        let mut formats = ggml.to_vec();
        formats.push((
            IsqType::F8Q8,
            f8q8::QK8_0,
            std::mem::size_of::<f8q8::BlockF8Q8>(),
        ));
        formats.push((
            IsqType::MXFP4,
            mxfp4::MXFP4_BLOCK_SIZE,
            mxfp4::MXFP4_BLOCK_SIZE * mxfp4::N_BITS / u8::BITS as usize + DType::U8.size_in_bytes(),
        ));
        formats.push((IsqType::F8E4M3, 1, DType::F8E4M3.size_in_bytes()));
        formats
    }

    #[test]
    fn block_pack_factors_are_their_exact_byte_ratios() {
        for dtype in [DType::F16, DType::BF16, DType::F32] {
            for (ty, block, stored) in block_formats() {
                let dense = block * dtype.size_in_bytes();
                assert_eq!(
                    ty.pack_factor(dtype),
                    crate::PackFactor::new(dense, stored),
                    "{ty} {dtype:?}"
                );
                assert_eq!(dense / ty.pack_factor(dtype), stored, "{ty} {dtype:?}");
            }
        }
        // Q4_0 over BF16 is 64 bytes to 18, not the whole number 3 under it
        assert_eq!(
            64 * 1024 / IsqType::Q4_0.pack_factor(DType::BF16),
            18 * 1024
        );
        assert_eq!(
            IsqType::Q8_0.pack_factor(DType::BF16),
            crate::PackFactor::new(64, 34)
        );
    }

    #[test]
    fn affine_pack_factors_include_group_metadata() {
        for dtype in [DType::F16, DType::BF16, DType::F32] {
            for (ty, bits) in [
                (IsqType::AFQ2, 2),
                (IsqType::AFQ3, 3),
                (IsqType::AFQ4, 4),
                (IsqType::AFQ6, 6),
                (IsqType::AFQ8, 8),
            ] {
                let group_size = AfqGroupSize::Low as usize;
                let packed_bytes = (group_size * bits).div_ceil(u8::BITS as usize)
                    + AFFINE_METADATA_TENSOR_COUNT * dtype.size_in_bytes();
                let dense = group_size * dtype.size_in_bytes();
                assert_eq!(
                    dense / ty.pack_factor(dtype),
                    packed_bytes,
                    "{ty} {dtype:?}"
                );
            }
            for (ty, bits) in [(IsqType::HQQ4, 4), (IsqType::HQQ8, 8)] {
                let packed_bytes = (hqq::ISQ_HQQ_GROUP_SIZE * bits).div_ceil(u8::BITS as usize)
                    + AFFINE_METADATA_TENSOR_COUNT * DType::F32.size_in_bytes();
                let dense = hqq::ISQ_HQQ_GROUP_SIZE * dtype.size_in_bytes();
                assert_eq!(
                    dense / ty.pack_factor(dtype),
                    packed_bytes,
                    "{ty} {dtype:?}"
                );
            }
        }
    }

    #[test]
    fn configured_pack_factors_use_their_storage_contracts() {
        let afq = QuantizedConfig::Afq {
            bits: 4,
            group_size: 64,
        };
        // 64 f32 values (256 bytes) in 32 bytes of 4-bit codes and an f32 scale and bias
        assert_eq!(afq.pack_factor(DType::F32), crate::PackFactor::new(256, 40));

        let legacy_mxfp4 = QuantizedConfig::GptqAwq {
            bits: 40,
            group_size: Some(32),
            checkpoint_format: None,
            is_awq: false,
        };
        // a 32-value block in 16 bytes of codes and a scale byte
        assert_eq!(
            legacy_mxfp4.pack_factor(DType::BF16),
            crate::PackFactor::new(64, 17)
        );
        assert_eq!(
            legacy_mxfp4.pack_factor(DType::F32),
            crate::PackFactor::new(128, 17)
        );

        let bnb8 = QuantizedConfig::Bitsandbytes {
            bnb_4bit_quant_type: None,
        };
        assert_eq!(bnb8.pack_factor(DType::BF16), crate::PackFactor::ONE);
    }

    #[test]
    fn fp8_config_preserves_checkpoint_semantics() {
        let config: QuantizedConfig = serde_json::from_str(
            r#"{
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "fmt": "e4m3",
                "modules_to_not_convert": ["model.embed_tokens", "lm_head"],
                "weight_block_size": [128, 128]
            }"#,
        )
        .unwrap();

        let QuantizedConfig::Fp8 {
            weight_block_size,
            activation_scheme,
            fmt,
            modules_to_not_convert,
            ..
        } = config
        else {
            panic!("expected FP8 config")
        };
        assert_eq!(weight_block_size, Some(vec![128, 128]));
        assert_eq!(activation_scheme, Some(Fp8ActivationScheme::Dynamic));
        assert_eq!(fmt.as_deref(), Some("e4m3"));
        assert_eq!(modules_to_not_convert, ["model.embed_tokens", "lm_head"]);

        let legacy: QuantizedConfig =
            serde_json::from_str(r#"{"quant_method":"fp8","modules_to_not_convert":null}"#)
                .unwrap();
        let QuantizedConfig::Fp8 {
            activation_scheme,
            fmt,
            modules_to_not_convert,
            ..
        } = legacy
        else {
            panic!("expected FP8 config")
        };
        assert_eq!(activation_scheme, None);
        assert_eq!(fmt, None);
        assert!(modules_to_not_convert.is_empty());
    }

    #[test]
    fn fp8_config_deserializes_compressed_tensors_and_model_opt() {
        let compressed: QuantizedConfig = serde_json::from_value(serde_json::json!({
            "quant_method": "compressed-tensors",
            "format": "float-quantized",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "dynamic": false,
                        "num_bits": 8,
                        "strategy": "channel",
                        "symmetric": true,
                        "type": "float"
                    },
                    "input_activations": null
                }
            }
        }))
        .unwrap();
        assert!(matches!(
            &compressed,
            QuantizedConfig::CompressedTensors { .. }
        ));
        assert_eq!(
            compressed
                .resolve_fp8("model.layers.0.mlp.up_proj")
                .unwrap()
                .unwrap()
                .activation,
            Fp8ActivationMode::None
        );
        let serialized = serde_json::to_value(&compressed).unwrap();
        assert_eq!(serialized["quant_method"], "compressed-tensors");
        assert_eq!(serialized["format"], "float-quantized");
        assert!(serialized.get("config").is_none());
        let round_trip: QuantizedConfig = serde_json::from_value(serialized).unwrap();
        assert_eq!(
            round_trip
                .resolve_fp8("model.layers.0.mlp.up_proj")
                .unwrap(),
            compressed
                .resolve_fp8("model.layers.0.mlp.up_proj")
                .unwrap()
        );

        let model_opt: QuantizedConfig = serde_json::from_value(serde_json::json!({
            "quant_method": "modelopt",
            "quant_algo": "FP8_PER_CHANNEL_PER_TOKEN",
            "producer": {"name": "modelopt", "version": "test"}
        }))
        .unwrap();
        assert!(matches!(&model_opt, QuantizedConfig::ModelOpt { .. }));
        assert_eq!(
            model_opt
                .resolve_fp8("model.layers.0.mlp.up_proj")
                .unwrap()
                .unwrap()
                .weight_scale,
            Fp8WeightScaleLayout::Channel
        );
        let serialized = serde_json::to_value(&model_opt).unwrap();
        assert_eq!(serialized["quant_method"], "modelopt");
        assert_eq!(serialized["producer"]["version"], "test");
        assert!(serialized.get("config").is_none());
        let round_trip: QuantizedConfig = serde_json::from_value(serialized).unwrap();
        assert_eq!(
            round_trip
                .resolve_fp8("model.layers.0.mlp.up_proj")
                .unwrap(),
            model_opt.resolve_fp8("model.layers.0.mlp.up_proj").unwrap()
        );
    }

    #[test]
    fn native_fp8_merges_exclusion_aliases_and_rejects_other_formats() {
        let config: QuantizedConfig = serde_json::from_value(serde_json::json!({
            "quant_method": "fp8",
            "fmt": "e4m3",
            "modules_to_not_convert": ["lm_head"],
            "ignored_layers": ["model.embed_tokens"]
        }))
        .unwrap();
        assert!(config.resolve_fp8("lm_head").unwrap().is_none());
        assert!(config.resolve_fp8("model.embed_tokens").unwrap().is_none());
        assert!(
            serde_json::from_value::<QuantizedConfig>(serde_json::json!({
                "quant_method": "fp8",
                "fmt": "e5m2"
            }))
            .is_err()
        );
    }

    #[test]
    fn legacy_model_opt_file_can_be_merged_with_embedded_config() {
        let external = serde_json::json!({
            "quantization": {
                "quant_algo": "FP8",
                "exclude_modules": ["old_head"]
            }
        });
        let embedded = serde_json::json!({
            "quant_method": "modelopt",
            "quant_algo": "FP8_PER_CHANNEL_PER_TOKEN",
            "ignore": ["lm_head"]
        });
        let config = QuantizedConfig::from_modelopt_configs(Some(&embedded), &external).unwrap();
        assert!(config.resolve_fp8("lm_head").unwrap().is_none());
        assert_eq!(
            config
                .resolve_fp8("model.layers.0.self_attn.q_proj")
                .unwrap()
                .unwrap()
                .weight_scale,
            Fp8WeightScaleLayout::Channel
        );
    }

    #[test]
    fn immediate_isq_promotion_requires_an_explicit_predicate() {
        let params = immediate_params(Some(IsqType::AFQ4), Vec::new());
        let promoted = resolve_immediate_isq(&params, "model.embed_tokens.weight").unwrap();
        assert_eq!(promoted.ty, Some(IsqType::AFQ6));
        assert!(promoted.promote_default);

        let lookalike = resolve_immediate_isq(&params, "vision.embed_tokens.weight").unwrap();
        assert_eq!(lookalike.ty, Some(IsqType::AFQ4));
        assert!(!lookalike.promote_default);
    }

    #[test]
    fn immediate_isq_explicit_type_wins_over_sensitive_default() {
        let params = immediate_params(
            Some(IsqType::AFQ4),
            vec![ImmediateIsqOverride {
                predicate: Some(Regex::new(r"^model\.embed_tokens\.weight$").unwrap()),
                layer_range: None,
                ty: Some(IsqType::AFQ2),
                device: None,
            }],
        );

        let matched = resolve_immediate_isq(&params, "model.embed_tokens.weight").unwrap();
        assert_eq!(matched.ty, Some(IsqType::AFQ2));
        assert!(matched.promote_default);
    }

    #[test]
    fn immediate_isq_uses_sensitive_default_only_for_sensitive_tensors() {
        for (base, sensitive) in [
            (IsqType::AFQ6, IsqType::AFQ8),
            (IsqType::Q4K, IsqType::Q6K),
            (IsqType::Q6K, IsqType::Q8_0),
        ] {
            let params = immediate_params(Some(base), Vec::new());
            let embedding = resolve_immediate_isq(&params, "model.embed_tokens.weight").unwrap();
            assert_eq!(embedding.ty, Some(sensitive));
            let projection =
                resolve_immediate_isq(&params, "model.layers.0.mlp.down_proj.weight").unwrap();
            assert_eq!(projection.ty, Some(base));
        }
    }

    #[test]
    fn immediate_isq_device_only_override_keeps_sensitive_default() {
        let params = immediate_params(
            Some(IsqType::AFQ4),
            vec![ImmediateIsqOverride {
                predicate: Some(Regex::new(r"^model\.embed_tokens\.weight$").unwrap()),
                layer_range: None,
                ty: None,
                device: Some(Device::Cpu),
            }],
        );

        let matched = resolve_immediate_isq(&params, "model.embed_tokens.weight").unwrap();
        assert_eq!(matched.ty, Some(IsqType::AFQ6));
    }

    #[test]
    fn capture_all_records_promotion_without_pinning_a_type() {
        let mut params = immediate_params(Some(IsqType::AFQ4), Vec::new());
        params.capture = IsqCaptureMode::CaptureAll;

        let promoted = resolve_immediate_isq(&params, "model.embed_tokens.weight").unwrap();
        assert_eq!(promoted.ty, None);
        assert!(promoted.promote_default);

        let regular =
            resolve_immediate_isq(&params, "model.layers.0.mlp.down_proj.weight").unwrap();
        assert_eq!(regular.ty, None);
        assert!(!regular.promote_default);
    }

    #[test]
    fn missing_linear_weight_outside_uqff_errors() {
        let err = linear_no_bias(2, 3, &None, empty_vb(None).pp("foo")).unwrap_err();
        let msg = err.to_string();

        assert!(msg.contains("Missing required tensor(s)"));
        assert!(msg.contains("foo.weight"));
        assert!(msg.contains("UQFF"));
    }

    #[test]
    fn missing_uqff_placeholder_creates_contextual_dummy() -> Result<()> {
        let layer = linear_no_bias(
            2,
            3,
            &None,
            empty_vb(Some(vec![r"^foo\.weight$"])).pp("foo"),
        )?;

        let info = layer.dummy_info().unwrap();
        assert_eq!(layer.name(), "dummy");
        assert_eq!(info.context, "linear_no_bias");
        assert_eq!(info.prefix, "foo");
        assert_eq!(info.missing_tensors, vec!["foo.weight"]);

        let input = Tensor::zeros((1, 2), DType::F32, &Device::Cpu)?;
        let err = layer.forward_raw(&input).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("forward pass"));
        assert!(msg.contains("foo.weight"));
        assert!(msg.contains("temporary UQFF placeholders"));

        Ok(())
    }

    #[test]
    fn weight_source_linear_participates_in_immediate_isq_tracking() -> Result<()> {
        let ty = Some(IsqType::Q8_0);
        let (executor, _) = create_isq_executor(IsqExecutorConfig::new(ty));
        set_immediate_isq_config(
            ImmediateIsqConfig::new(
                ty,
                vec![Regex::new(r"^foo\.weight$").unwrap()],
                IsqCaptureMode::CaptureMatches,
            ),
            executor,
        );

        let vb = empty_vb(None)
            .with_weight_source(Arc::new(DenseWeightSource))
            .pp("foo");
        let tracker = vb.tracker().clone();
        let layer = linear_no_bias(2, 3, &None, vb);
        clear_immediate_isq();

        layer?.forward_raw(&Tensor::zeros((1, 2), DType::F32, &Device::Cpu)?)?;
        assert_eq!(tracker.get().len(), 1);
        assert_eq!(tracker.get()[0].key, "foo");
        assert_eq!(tracker.get()[0].ty, ty);
        Ok(())
    }

    // as beside a GPU, where a CPU layer runs in F32 whatever the model's dtype
    #[test]
    fn a_source_gives_a_plain_linear_in_the_dtype_asked_for() -> Result<()> {
        let vb = empty_vb(None)
            .with_weight_source(Arc::new(DenseWeightSource))
            .pp("foo");
        let layer = linear_no_bias(2, 3, &None, vb.set_dtype(DType::BF16))?;
        assert_eq!(layer.dtype_and_device().0, DType::BF16);
        Ok(())
    }

    #[test]
    fn weight_source_precedes_checkpoint_quantization_for_plain_linears() -> Result<()> {
        let config = Some(QuantizedConfig::GptqAwq {
            bits: 4,
            group_size: Some(128),
            checkpoint_format: None,
            is_awq: true,
        });
        let vb = || {
            empty_vb(None)
                .with_weight_source(Arc::new(DenseWeightSource))
                .pp("foo")
        };
        for layer in [
            linear_no_bias(2, 3, &config, vb())?,
            linear(2, 3, &config, vb())?,
        ] {
            assert_eq!(layer.name(), "unquant-linear");
            assert_eq!(
                layer
                    .forward_raw(&Tensor::zeros((1, 2), DType::F32, &Device::Cpu)?)?
                    .dims(),
                &[1, 3]
            );
        }
        Ok(())
    }

    #[test]
    fn uqff_source_precedes_checkpoint_quantization_for_plain_linears() -> Result<()> {
        let dir = tempfile::tempdir().map_err(inference_tensor::Error::wrap)?;
        let path = dir.path().join("source-first.uqff");
        let mut tensors = uqff_version_tensors();
        for (prefix, bias) in [("no_bias", false), ("with_bias", true)] {
            let bias = if bias {
                Some(Tensor::zeros(3, DType::F32, &Device::Cpu)?)
            } else {
                None
            };
            let layer = UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(
                Tensor::zeros((3, 2), DType::F32, &Device::Cpu)?,
                bias,
            )))?;
            tensors.extend(layer.serialize_uqff(prefix, IsqType::Q4K)?);
        }
        ::safetensors::serialize_to_file(
            tensors.iter().map(|tensor| (tensor.name(), tensor)),
            None,
            &path,
        )
        .map_err(inference_tensor::Error::wrap)?;

        let reader = Arc::new(UqffReader::open(&[path])?);
        let config = Some(QuantizedConfig::GptqAwq {
            bits: 4,
            group_size: Some(128),
            checkpoint_format: None,
            is_awq: true,
        });
        let vb = |prefix| empty_vb(None).with_uqff_reader(reader.clone()).pp(prefix);
        for layer in [
            linear_no_bias(2, 3, &config, vb("no_bias"))?,
            linear(2, 3, &config, vb("with_bias"))?,
        ] {
            assert_eq!(layer.name(), "unquant-linear");
            assert_eq!(
                layer
                    .forward_raw(&Tensor::zeros((1, 2), DType::F32, &Device::Cpu)?)?
                    .dims(),
                &[1, 3]
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn weight_source_stages_immediate_isq_on_cpu() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let load_devices = Arc::new(std::sync::Mutex::new(Vec::new()));
        let source = Arc::new(RecordingWeightSource {
            load_devices: load_devices.clone(),
        });
        let vb = ShardedSafeTensors::wrap(HashMap::new(), DType::F32, device)
            .with_weight_source(source)
            .pp("foo");

        let ty = Some(IsqType::Q8_0);
        let (executor, _) = create_isq_executor(IsqExecutorConfig::new(ty));
        set_immediate_isq_config(
            ImmediateIsqConfig::new(
                ty,
                vec![Regex::new(r"^foo\.weight$").unwrap()],
                IsqCaptureMode::CaptureMatches,
            ),
            executor,
        );
        let tracker = vb.tracker().clone();
        linear_no_bias(2, 3, &None, vb.clone())?;
        tracker.get()[0].ct.resolve()?;
        clear_immediate_isq();

        linear_no_bias(2, 3, &None, vb)?;
        assert_eq!(&*load_devices.lock().unwrap(), &[true, false]);
        Ok(())
    }
}
