//! CUDA fast path for GGUF tiled matmul (prompt/prefill phase).
//! Handles batch > 8 (complement to fast_mmvq which handles batch 1-8).

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use inference_tensor::cuda::cudarc::driver::{CudaSlice, CudaStream, DeviceRepr};
use inference_tensor::cuda_backend::CudaDType;
use inference_tensor::{
    CudaDevice, CudaStorage, DType, Device, Result, Shape, Storage, Tensor, quantized::QTensor,
};

use super::kernel::{GgufType, KernelWeight};
use super::thread_workspace::ThreadWorkspaces;

use super::ffi;
use crate::{
    GluActivationType,
    utils::{slice_ptr, slice_ptr_mut_on_stream, slice_ptr_on_stream},
};

const QK8_1: usize = 32;
const BLOCK_Q8_1_MMQ_SIZE: usize = 4 * QK8_1 + 4 * 4; // 128 qs + 16 scale bytes = 144
const MATRIX_ROW_PADDING: usize = 512;
const MMQ_X_MAX: usize = 128;
const MMQ_Y_MAX: usize = 128;

#[inline]
fn pad(p: usize, q: usize) -> usize {
    p.div_ceil(q) * q
}

fn output_shape(xs: &Tensor, nrows: usize) -> Shape {
    let mut out_dims = xs.dims().to_vec();
    let last = out_dims.len() - 1;
    out_dims[last] = nrows;
    Shape::from(out_dims)
}

fn wrap_cuda_output<T: CudaDType + DeviceRepr>(
    out: CudaSlice<T>,
    dev: &CudaDevice,
    shape: Shape,
) -> Tensor {
    Tensor::from((
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
        shape,
    ))
}

/// Quant types supported by MMQ kernels (same as MMVQ).
/// Whether grouped mmq's sums for `ty` follow its tile width: ik_llama's IQ2_K, IQ3_K, IQ4_K and IQ5_K requantize
/// their weights to Q8_0 rows past a width (`mmq_requant` in `mmq_iqk.cuh`), within ~0.5% of the narrow tiles' sums.
pub fn requantizes_past_a_width(ty: GgufType) -> bool {
    matches!(
        ty,
        GgufType::Iq2K | GgufType::Iq3K | GgufType::Iq4K | GgufType::Iq5K
    )
}

pub fn supports(dtype: impl Into<GgufType>) -> bool {
    let dtype = dtype.into();
    matches!(
        dtype,
        GgufType::Q4_0
            | GgufType::Q4_1
            | GgufType::Q5_0
            | GgufType::Q5_1
            | GgufType::Q8_0
            | GgufType::Q8_1
            | GgufType::Q8K
            | GgufType::Q2K
            | GgufType::Q3K
            | GgufType::Q4K
            | GgufType::Q5K
            | GgufType::Q6K
            | GgufType::Iq4Nl
            | GgufType::Mxfp4
            | GgufType::Q1_0
            | GgufType::Q2_0
            | GgufType::Tq1_0
            | GgufType::Tq2_0
            | GgufType::Ptq1_0
            | GgufType::Nvfp4
            | GgufType::Nvfp4Tiled
            | GgufType::Q8_0Tiled
            | GgufType::Q6KTiled
            | GgufType::Iq4Xs
            | GgufType::Iq2Xxs
            | GgufType::Iq2Xs
            | GgufType::Iq2S
            | GgufType::Iq3Xxs
            | GgufType::Iq3S
            | GgufType::Iq1S
            | GgufType::Iq1Kt
            | GgufType::Iq2Kt
            | GgufType::Iq3Kt
            | GgufType::Iq4Kt
            | GgufType::Iq2K
            | GgufType::Iq3K
            | GgufType::Iq4K
            | GgufType::Iq5K
            | GgufType::Iq6K
            | GgufType::Iq2Ks
            | GgufType::Iq3Ks
            | GgufType::Iq4Ks
            | GgufType::Iq4KsTiled
            | GgufType::Iq4Kss
            | GgufType::Iq5Ks
            | GgufType::Iq2Kl
    ) || dtype.is_agention()
}

/// Whether mmq reads a weight of `cols` columns: the trellis loaders fill 256-value tile rows, without tails.
pub fn supports_shape(dtype: GgufType, cols: usize) -> bool {
    supports(dtype) && (!(dtype.is_trellis() || dtype.is_agention()) || cols.is_multiple_of(256))
}

/// Whether mmq reads this weight, by its type and its column count.
pub fn supports_weight(weight: &dyn KernelWeight) -> bool {
    weight
        .kernel_shape()
        .dims()
        .last()
        .is_some_and(|&cols| supports_shape(weight.gguf_type(), cols))
}

// The row stride mmq takes: blocks for ggml's types, bytes for ik's (some of whose rows start with a scale) and the
// tile orders (whose loaders find a row's 16-row group by bytes)
fn mmq_row_stride(dtype: GgufType, k: usize) -> i64 {
    if dtype.is_trellis() || dtype.is_iqk() || dtype.is_agention() || dtype.is_expert_tiled() {
        dtype.row_bytes(k).expect("validated at construction") as i64
    } else {
        (k / qk_for(dtype)) as i64
    }
}

/// qk (block quantization size) per dtype.
fn qk_for(dtype: GgufType) -> usize {
    match dtype {
        GgufType::Q4_0
        | GgufType::Q4_1
        | GgufType::Q5_0
        | GgufType::Q5_1
        | GgufType::Q8_0
        | GgufType::Q8_0Tiled
        | GgufType::Q8_1
        | GgufType::Iq4Nl
        | GgufType::Mxfp4 => 32,
        GgufType::Nvfp4 | GgufType::Nvfp4Tiled | GgufType::Q2_0 => 64,
        GgufType::Q1_0 | GgufType::Ptq1_0 => 128,
        GgufType::Q2K
        | GgufType::Q3K
        | GgufType::Q4K
        | GgufType::Q5K
        | GgufType::Q6K
        | GgufType::Q6KTiled
        | GgufType::Q8K
        | GgufType::Tq1_0
        | GgufType::Tq2_0
        | GgufType::Iq4Xs
        | GgufType::Iq2Xxs
        | GgufType::Iq2Xs
        | GgufType::Iq2S
        | GgufType::Iq3Xxs
        | GgufType::Iq3S
        | GgufType::Iq1S
        | GgufType::Iq1Kt
        | GgufType::Iq2Kt
        | GgufType::Iq3Kt
        | GgufType::Iq4Kt
        | GgufType::Iq2K
        | GgufType::Iq3K
        | GgufType::Iq4K
        | GgufType::Iq5K
        | GgufType::Iq6K
        | GgufType::Iq2Ks
        | GgufType::Iq3Ks
        | GgufType::Iq4Ks
        | GgufType::Iq4KsTiled
        | GgufType::Iq4Kss
        | GgufType::Iq5Ks
        | GgufType::Iq2Kl => 256,
        ty if ty.is_agention() => ty.block_size(),
        _ => unreachable!(),
    }
}

// ds_layout mapping: which Q8_1_mmq scale layout to use per weight type.
// D4 = scale only, DS4 = scale+partial_sum, D2S6 = 2 scales + 6 partial_sums
enum DsLayout {
    D4,
    DS4,
    D2S6,
}

fn ds_layout_for(dtype: GgufType) -> DsLayout {
    match dtype {
        GgufType::Q4_0 | GgufType::Q4_1 => DsLayout::DS4,
        GgufType::Q5_0 => DsLayout::D4,
        GgufType::Q5_1 => DsLayout::DS4,
        GgufType::Q8_0 | GgufType::Q8_0Tiled | GgufType::Q8_1 | GgufType::Q8K => DsLayout::D4,
        GgufType::Q2K => DsLayout::D2S6,
        GgufType::Q3K => DsLayout::D4,
        GgufType::Q4K | GgufType::Q5K => DsLayout::DS4,
        GgufType::Q6K
        | GgufType::Q6KTiled
        | GgufType::Iq4Nl
        | GgufType::Mxfp4
        | GgufType::Q1_0
        | GgufType::Q2_0
        | GgufType::Tq1_0
        | GgufType::Tq2_0
        | GgufType::Ptq1_0
        | GgufType::Nvfp4
        | GgufType::Nvfp4Tiled
        | GgufType::Iq4Xs
        | GgufType::Iq2Xxs
        | GgufType::Iq2Xs
        | GgufType::Iq2S
        | GgufType::Iq3Xxs
        | GgufType::Iq3S => DsLayout::D4,
        GgufType::Iq1S => DsLayout::DS4,
        GgufType::Iq1Kt => DsLayout::D4,
        GgufType::Iq2Kt => DsLayout::D4,
        GgufType::Iq3Kt => DsLayout::D4,
        GgufType::Iq4Kt => DsLayout::D4,
        GgufType::Iq2K => DsLayout::D4,
        GgufType::Iq3K => DsLayout::D4,
        GgufType::Iq4K => DsLayout::D4,
        GgufType::Iq5K => DsLayout::D4,
        GgufType::Iq6K => DsLayout::D4,
        GgufType::Iq2Ks => DsLayout::D4,
        GgufType::Iq3Ks => DsLayout::D4,
        GgufType::Iq4Ks | GgufType::Iq4KsTiled => DsLayout::D4,
        GgufType::Iq4Kss => DsLayout::D4,
        GgufType::Iq5Ks => DsLayout::D4,
        GgufType::Iq2Kl => DsLayout::D4,
        ty if ty.is_agention() => DsLayout::D4,
        _ => unreachable!(),
    }
}

type QuantizeLauncher = unsafe extern "C" fn(
    x: *const std::ffi::c_void,
    ids: *const i32,
    vy: *mut std::ffi::c_void,
    type_x: i32,
    ne00: i64,
    s01: i64,
    s02: i64,
    s03: i64,
    ne0: i64,
    ne1: i64,
    ne2: i64,
    ne3: i64,
    stream: *mut std::ffi::c_void,
);

// the residual quantizers read f32 activations
fn takes_residual(input_ty: DType, dtype: GgufType) -> bool {
    input_ty == DType::F32
        && residual_supported(dtype)
        && inference_tensor::residual::residual_activations()
}

// mmq_residual_supported in mmq_gguf.cuh
fn residual_supported(dtype: GgufType) -> bool {
    matches!(
        dtype,
        GgufType::Q4_0 | GgufType::Q5_0 | GgufType::Q8_0 | GgufType::Q8_0Tiled
    )
}

type QuantizeGluResLauncher = unsafe extern "C" fn(
    gate: *const std::ffi::c_void,
    up: *const std::ffi::c_void,
    ids: *const i32,
    vy: *mut std::ffi::c_void,
    vy_lo: *mut std::ffi::c_void,
    type_x: i32,
    ne00: i64,
    s01: i64,
    ne0: i64,
    ne1: i64,
    activation: i32,
    stream: *mut std::ffi::c_void,
);

fn quantize_glu_res_launcher(layout: DsLayout) -> QuantizeGluResLauncher {
    match layout {
        DsLayout::D4 => ffi::launch_mmq_quantize_glu_q8_1_res_D4,
        DsLayout::DS4 => ffi::launch_mmq_quantize_glu_q8_1_res_DS4,
        DsLayout::D2S6 => ffi::launch_mmq_quantize_glu_q8_1_res_D2S6,
    }
}

type QuantizeResLauncher = unsafe extern "C" fn(
    x: *const std::ffi::c_void,
    ids: *const i32,
    vy: *mut std::ffi::c_void,
    vy_lo: *mut std::ffi::c_void,
    type_x: i32,
    ne00: i64,
    s01: i64,
    s02: i64,
    s03: i64,
    ne0: i64,
    ne1: i64,
    ne2: i64,
    ne3: i64,
    stream: *mut std::ffi::c_void,
);

type QuantizeGluF32Launcher = unsafe extern "C" fn(
    gate: *const f32,
    up: *const f32,
    ids: *const i32,
    vy: *mut std::ffi::c_void,
    ne00: i64,
    s01: i64,
    ne0: i64,
    ne1: i64,
    activation: i32,
    stream: *mut std::ffi::c_void,
    gate_cap: f32,
    up_cap: f32,
    row_experts: *const u32,
    gate_scales: *const f32,
    up_scales: *const f32,
    row_scales: i32,
);

type QuantizeGluLauncher = unsafe extern "C" fn(
    gate: *const std::ffi::c_void,
    up: *const std::ffi::c_void,
    ids: *const i32,
    vy: *mut std::ffi::c_void,
    type_x: i32,
    ne00: i64,
    s01: i64,
    ne0: i64,
    ne1: i64,
    activation: i32,
    stream: *mut std::ffi::c_void,
);

fn quantize_launcher(layout: DsLayout) -> QuantizeLauncher {
    match layout {
        DsLayout::D4 => ffi::launch_mmq_quantize_q8_1_D4,
        DsLayout::DS4 => ffi::launch_mmq_quantize_q8_1_DS4,
        DsLayout::D2S6 => ffi::launch_mmq_quantize_q8_1_D2S6,
    }
}

fn quantize_res_launcher(layout: DsLayout) -> QuantizeResLauncher {
    match layout {
        DsLayout::D4 => ffi::launch_mmq_quantize_q8_1_res_D4,
        DsLayout::DS4 => ffi::launch_mmq_quantize_q8_1_res_DS4,
        DsLayout::D2S6 => ffi::launch_mmq_quantize_q8_1_res_D2S6,
    }
}

fn quantize_glu_f32_launcher(layout: DsLayout) -> QuantizeGluF32Launcher {
    match layout {
        DsLayout::D4 => ffi::launch_mmq_quantize_glu_q8_1_D4_f32,
        DsLayout::DS4 => ffi::launch_mmq_quantize_glu_q8_1_DS4_f32,
        DsLayout::D2S6 => ffi::launch_mmq_quantize_glu_q8_1_D2S6_f32,
    }
}

fn quantize_glu_launcher(layout: DsLayout) -> QuantizeGluLauncher {
    match layout {
        DsLayout::D4 => ffi::launch_mmq_quantize_glu_q8_1_D4,
        DsLayout::DS4 => ffi::launch_mmq_quantize_glu_q8_1_DS4,
        DsLayout::D2S6 => ffi::launch_mmq_quantize_glu_q8_1_D2S6,
    }
}

type MmqLauncher = unsafe extern "C" fn(
    tmp_fixup: *mut std::ffi::c_void,
    x: *const std::ffi::c_void,
    y: *const std::ffi::c_void,
    y_lo: *const std::ffi::c_void,
    dst: *mut std::ffi::c_void,
    ncols_x: i64,
    nrows_x: i64,
    ncols_y: i64,
    stride_row_x: i64,
    stride_col_dst: i64,
    cc: i32,
    nsm: i32,
    smpbo: i64,
    warp_size: i32,
    type_dst: i32,
    stream: *mut std::ffi::c_void,
);

type MmqMoeLauncher = unsafe extern "C" fn(
    tmp_fixup: *mut std::ffi::c_void,
    x: *const std::ffi::c_void,
    y: *const std::ffi::c_void,
    ids_dst: *const i32,
    expert_bounds: *const i32,
    dst: *mut std::ffi::c_void,
    ncols_x: i64,
    nrows_x: i64,
    ncols_dst: i64,
    stride_row_x: i64,
    stride_col_dst: i64,
    num_experts: i64,
    ncols_max: i64,
    cc: i32,
    nsm: i32,
    smpbo: i64,
    warp_size: i32,
    stream: *mut std::ffi::c_void,
);

fn mmq_launcher(dtype: GgufType) -> Option<MmqLauncher> {
    let f: MmqLauncher = match dtype {
        GgufType::Q4_0 => ffi::launch_mmq_gguf_q4_0,
        GgufType::Q4_1 => ffi::launch_mmq_gguf_q4_1,
        GgufType::Q5_0 => ffi::launch_mmq_gguf_q5_0,
        GgufType::Q5_1 => ffi::launch_mmq_gguf_q5_1,
        GgufType::Q8_0 => ffi::launch_mmq_gguf_q8_0,
        GgufType::Q8_1 => ffi::launch_mmq_gguf_q8_1,
        GgufType::Q8K => ffi::launch_mmq_gguf_q8_k,
        GgufType::Q8_0Tiled => ffi::launch_mmq_gguf_q8_0_tiled,
        GgufType::Q2K => ffi::launch_mmq_gguf_q2_k,
        GgufType::Q3K => ffi::launch_mmq_gguf_q3_k,
        GgufType::Q4K => ffi::launch_mmq_gguf_q4_k,
        GgufType::Q5K => ffi::launch_mmq_gguf_q5_k,
        GgufType::Q6K => ffi::launch_mmq_gguf_q6_k,
        GgufType::Q6KTiled => ffi::launch_mmq_gguf_q6_k_tiled,
        GgufType::Iq4Nl => ffi::launch_mmq_gguf_iq4_nl,
        GgufType::Mxfp4 => ffi::launch_mmq_gguf_mxfp4,
        GgufType::Q1_0 => ffi::launch_mmq_gguf_q1_0,
        GgufType::Q2_0 => ffi::launch_mmq_gguf_q2_0,
        GgufType::Tq1_0 => ffi::launch_mmq_gguf_tq1_0,
        GgufType::Tq2_0 => ffi::launch_mmq_gguf_tq2_0,
        GgufType::Ptq1_0 => ffi::launch_mmq_gguf_ptq1_0,
        GgufType::Nvfp4 => ffi::launch_mmq_gguf_nvfp4,
        GgufType::Nvfp4Tiled => ffi::launch_mmq_gguf_nvfp4_tiled,
        GgufType::Iq4Xs => ffi::launch_mmq_gguf_iq4_xs,
        GgufType::Iq2Xxs => ffi::launch_mmq_gguf_iq2_xxs,
        GgufType::Iq2Xs => ffi::launch_mmq_gguf_iq2_xs,
        GgufType::Iq2S => ffi::launch_mmq_gguf_iq2_s,
        GgufType::Iq3Xxs => ffi::launch_mmq_gguf_iq3_xxs,
        GgufType::Iq3S => ffi::launch_mmq_gguf_iq3_s,
        GgufType::Iq1S => ffi::launch_mmq_gguf_iq1_s,
        GgufType::Iq1Kt => ffi::launch_mmq_gguf_iq1_kt,
        GgufType::Iq2Kt => ffi::launch_mmq_gguf_iq2_kt,
        GgufType::Iq3Kt => ffi::launch_mmq_gguf_iq3_kt,
        GgufType::Iq4Kt => ffi::launch_mmq_gguf_iq4_kt,
        GgufType::Iq2K => ffi::launch_mmq_gguf_iq2_k,
        GgufType::Iq3K => ffi::launch_mmq_gguf_iq3_k,
        GgufType::Iq4K => ffi::launch_mmq_gguf_iq4_k,
        GgufType::Iq5K => ffi::launch_mmq_gguf_iq5_k,
        GgufType::Iq6K => ffi::launch_mmq_gguf_iq6_k,
        GgufType::Iq2Ks => ffi::launch_mmq_gguf_iq2_ks,
        GgufType::Iq3Ks => ffi::launch_mmq_gguf_iq3_ks,
        GgufType::Iq4Ks => ffi::launch_mmq_gguf_iq4_ks,
        GgufType::Iq4KsTiled => ffi::launch_mmq_gguf_iq4_ks_tiled,
        GgufType::Iq4Kss => ffi::launch_mmq_gguf_iq4_kss,
        GgufType::Iq5Ks => ffi::launch_mmq_gguf_iq5_ks,
        GgufType::Iq2Kl => ffi::launch_mmq_gguf_iq2_kl,
        ty if ty.is_agention() => ffi::launch_mmq_gguf_agention,
        _ => return None,
    };
    Some(f)
}

fn mmq_moe_launcher(dtype: GgufType) -> Option<MmqMoeLauncher> {
    let f: MmqMoeLauncher = match dtype {
        GgufType::Q4_0 => ffi::launch_mmq_gguf_q4_0_moe,
        GgufType::Q4_1 => ffi::launch_mmq_gguf_q4_1_moe,
        GgufType::Q5_0 => ffi::launch_mmq_gguf_q5_0_moe,
        GgufType::Q5_1 => ffi::launch_mmq_gguf_q5_1_moe,
        GgufType::Q8_0 => ffi::launch_mmq_gguf_q8_0_moe,
        GgufType::Q8_1 => ffi::launch_mmq_gguf_q8_1_moe,
        GgufType::Q8K => ffi::launch_mmq_gguf_q8_k_moe,
        GgufType::Q8_0Tiled => ffi::launch_mmq_gguf_q8_0_tiled_moe,
        GgufType::Q2K => ffi::launch_mmq_gguf_q2_k_moe,
        GgufType::Q3K => ffi::launch_mmq_gguf_q3_k_moe,
        GgufType::Q4K => ffi::launch_mmq_gguf_q4_k_moe,
        GgufType::Q5K => ffi::launch_mmq_gguf_q5_k_moe,
        GgufType::Q6K => ffi::launch_mmq_gguf_q6_k_moe,
        GgufType::Q6KTiled => ffi::launch_mmq_gguf_q6_k_tiled_moe,
        GgufType::Iq4Nl => ffi::launch_mmq_gguf_iq4_nl_moe,
        GgufType::Mxfp4 => ffi::launch_mmq_gguf_mxfp4_moe,
        GgufType::Q1_0 => ffi::launch_mmq_gguf_q1_0_moe,
        GgufType::Q2_0 => ffi::launch_mmq_gguf_q2_0_moe,
        GgufType::Tq1_0 => ffi::launch_mmq_gguf_tq1_0_moe,
        GgufType::Tq2_0 => ffi::launch_mmq_gguf_tq2_0_moe,
        GgufType::Ptq1_0 => ffi::launch_mmq_gguf_ptq1_0_moe,
        GgufType::Nvfp4 => ffi::launch_mmq_gguf_nvfp4_moe,
        GgufType::Nvfp4Tiled => ffi::launch_mmq_gguf_nvfp4_tiled_moe,
        GgufType::Iq4Xs => ffi::launch_mmq_gguf_iq4_xs_moe,
        GgufType::Iq2Xxs => ffi::launch_mmq_gguf_iq2_xxs_moe,
        GgufType::Iq2Xs => ffi::launch_mmq_gguf_iq2_xs_moe,
        GgufType::Iq2S => ffi::launch_mmq_gguf_iq2_s_moe,
        GgufType::Iq3Xxs => ffi::launch_mmq_gguf_iq3_xxs_moe,
        GgufType::Iq3S => ffi::launch_mmq_gguf_iq3_s_moe,
        GgufType::Iq1S => ffi::launch_mmq_gguf_iq1_s_moe,
        GgufType::Iq1Kt => ffi::launch_mmq_gguf_iq1_kt_moe,
        GgufType::Iq2Kt => ffi::launch_mmq_gguf_iq2_kt_moe,
        GgufType::Iq3Kt => ffi::launch_mmq_gguf_iq3_kt_moe,
        GgufType::Iq4Kt => ffi::launch_mmq_gguf_iq4_kt_moe,
        GgufType::Iq2K => ffi::launch_mmq_gguf_iq2_k_moe,
        GgufType::Iq3K => ffi::launch_mmq_gguf_iq3_k_moe,
        GgufType::Iq4K => ffi::launch_mmq_gguf_iq4_k_moe,
        GgufType::Iq5K => ffi::launch_mmq_gguf_iq5_k_moe,
        GgufType::Iq6K => ffi::launch_mmq_gguf_iq6_k_moe,
        GgufType::Iq2Ks => ffi::launch_mmq_gguf_iq2_ks_moe,
        GgufType::Iq3Ks => ffi::launch_mmq_gguf_iq3_ks_moe,
        GgufType::Iq4Ks => ffi::launch_mmq_gguf_iq4_ks_moe,
        GgufType::Iq4Kss => ffi::launch_mmq_gguf_iq4_kss_moe,
        GgufType::Iq5Ks => ffi::launch_mmq_gguf_iq5_ks_moe,
        GgufType::Iq2Kl => ffi::launch_mmq_gguf_iq2_kl_moe,
        ty if ty.is_agention() => ffi::launch_mmq_gguf_agention_moe,
        _ => return None,
    };
    Some(f)
}

static MMQ_WORKSPACE: ThreadWorkspaces = ThreadWorkspaces::new();
static FIXUP_WORKSPACE: ThreadWorkspaces = ThreadWorkspaces::new();

#[derive(Clone, Copy)]
struct DeviceInfo {
    cc: i32,
    nsm: i32,
    smpbo: i64,
    warp_size: i32,
}

static DEVICE_INFO: OnceLock<Mutex<HashMap<inference_tensor::cuda::DeviceId, DeviceInfo>>> =
    OnceLock::new();

fn get_device_info(dev: &CudaDevice) -> DeviceInfo {
    use inference_tensor::cuda::cudarc::driver::{result, sys};
    let map = DEVICE_INFO.get_or_init(|| Mutex::new(HashMap::new()));
    let key = dev.id();
    let mut guard = map.lock().unwrap();
    if let Some(info) = guard.get(&key) {
        return *info;
    }
    let cu_device = dev.cuda_stream().context().cu_device();
    let smpbo = unsafe {
        result::device::get_attribute(
            cu_device,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
        )
    }
    .unwrap_or(49152);
    let warp_size = unsafe {
        result::device::get_attribute(
            cu_device,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_WARP_SIZE,
        )
    }
    .unwrap_or(32);
    let info = DeviceInfo {
        // ggml's cc encoding: 100 * major + 10 * minor
        cc: (dev.compute_cap() * 10) as i32,
        nsm: dev.sm_count() as i32,
        smpbo: smpbo as i64,
        warp_size,
    };
    guard.insert(key, info);
    info
}

fn fixup_workspace_bytes(dev: &CudaDevice) -> usize {
    dev.sm_count() * MMQ_X_MAX * MMQ_Y_MAX * std::mem::size_of::<f32>()
}

struct DenseMmqRun<'a, W: KernelWeight + ?Sized> {
    weights: &'a [&'a W],
    xs: &'a Tensor,
    dev: &'a CudaDevice,
    stream: &'a CudaStream,
    scratch_ptr: *mut std::ffi::c_void,
    // the activations' q8_1 residual, for a second pass of each weight tile
    residual: Option<(*mut std::ffi::c_void, QuantizeResLauncher)>,
    fixup_ptr: *mut std::ffi::c_void,
    quantize: QuantizeLauncher,
    launcher: MmqLauncher,
    device_info: DeviceInfo,
    k: usize,
    k_padded: usize,
    batch_size: usize,
    stride_row_x: i64,
    type_x: i32,
}

impl<W: KernelWeight + ?Sized> DenseMmqRun<'_, W> {
    fn launch<T: CudaDType + DeviceRepr>(
        &self,
        xs_slice: &CudaSlice<T>,
        xs_offset: usize,
    ) -> Result<Vec<Tensor>> {
        let stream_ptr = self.stream.cu_stream() as *mut std::ffi::c_void;
        let (xs_ptr, _xs_guard) = slice_ptr_on_stream(xs_slice, xs_offset, self.stream);
        let x = xs_ptr as *const std::ffi::c_void;
        let (k, k_padded, batch) = (self.k as i64, self.k_padded as i64, self.batch_size as i64);
        unsafe {
            match self.residual {
                Some((lo, quantize_res)) => quantize_res(
                    x,
                    std::ptr::null(),
                    self.scratch_ptr,
                    lo,
                    self.type_x,
                    k,
                    k,
                    0,
                    0,
                    k_padded,
                    batch,
                    1,
                    1,
                    stream_ptr,
                ),
                None => (self.quantize)(
                    x,
                    std::ptr::null(),
                    self.scratch_ptr,
                    self.type_x,
                    k,
                    k,
                    0,
                    0,
                    k_padded,
                    batch,
                    1,
                    1,
                    stream_ptr,
                ),
            }
        }
        let y_lo = self
            .residual
            .map_or(std::ptr::null(), |(lo, _)| lo as *const std::ffi::c_void);

        let mut outputs = Vec::with_capacity(self.weights.len());
        for weight in self.weights {
            let (nrows, _) = weight.kernel_shape().dims2()?;
            let (weight_ptr, _weight_guard) = weight.kernel_ptr(self.stream)?;
            let mut out = unsafe { self.dev.alloc::<T>(nrows * self.batch_size)? };
            {
                let (out_ptr, _out_guard) = slice_ptr_mut_on_stream(&mut out, 0, self.stream);
                unsafe {
                    (self.launcher)(
                        self.fixup_ptr,
                        weight_ptr as *const std::ffi::c_void,
                        self.scratch_ptr as *const std::ffi::c_void,
                        y_lo,
                        out_ptr as *mut std::ffi::c_void,
                        self.k as i64,
                        nrows as i64,
                        self.batch_size as i64,
                        self.stride_row_x,
                        nrows as i64,
                        self.device_info.cc,
                        self.device_info.nsm,
                        self.device_info.smpbo,
                        self.device_info.warp_size,
                        self.type_x,
                        stream_ptr,
                    );
                }
            }
            outputs.push(wrap_cuda_output(
                out,
                self.dev,
                output_shape(self.xs, nrows),
            ));
        }
        Ok(outputs)
    }
}

struct DenseGluDownRun<'a> {
    down: &'a QTensor,
    gate: &'a Tensor,
    dev: &'a CudaDevice,
    stream: &'a CudaStream,
    scratch_ptr: *mut std::ffi::c_void,
    residual: Option<(*mut std::ffi::c_void, QuantizeGluResLauncher)>,
    fixup_ptr: *mut std::ffi::c_void,
    quantize: QuantizeGluLauncher,
    launcher: MmqLauncher,
    device_info: DeviceInfo,
    k: usize,
    k_padded: usize,
    batch_size: usize,
    qk: usize,
    type_x: i32,
    activation: i32,
}

impl DenseGluDownRun<'_> {
    fn launch<T: CudaDType + DeviceRepr>(
        &self,
        gate_slice: &CudaSlice<T>,
        gate_offset: usize,
        up_slice: &CudaSlice<T>,
        up_offset: usize,
    ) -> Result<Tensor> {
        let stream_ptr = self.stream.cu_stream() as *mut std::ffi::c_void;
        let (gate_ptr, _gate_guard) = slice_ptr_on_stream(gate_slice, gate_offset, self.stream);
        let (up_ptr, _up_guard) = slice_ptr_on_stream(up_slice, up_offset, self.stream);
        let (gate, up) = (
            gate_ptr as *const std::ffi::c_void,
            up_ptr as *const std::ffi::c_void,
        );
        let (k, k_padded, batch) = (self.k as i64, self.k_padded as i64, self.batch_size as i64);
        unsafe {
            match self.residual {
                Some((lo, quantize_res)) => quantize_res(
                    gate,
                    up,
                    std::ptr::null(),
                    self.scratch_ptr,
                    lo,
                    self.type_x,
                    k,
                    k,
                    k_padded,
                    batch,
                    self.activation,
                    stream_ptr,
                ),
                None => (self.quantize)(
                    gate,
                    up,
                    std::ptr::null(),
                    self.scratch_ptr,
                    self.type_x,
                    k,
                    k,
                    k_padded,
                    batch,
                    self.activation,
                    stream_ptr,
                ),
            }
        }
        let y_lo = self
            .residual
            .map_or(std::ptr::null(), |(lo, _)| lo as *const std::ffi::c_void);

        let (nrows, _) = self.down.shape().dims2()?;
        let (weight_ptr, _weight_guard) = self.down.device_ptr_with_guard(self.stream)?;
        let mut out = unsafe { self.dev.alloc::<T>(nrows * self.batch_size)? };
        {
            let (out_ptr, _out_guard) = slice_ptr_mut_on_stream(&mut out, 0, self.stream);
            unsafe {
                (self.launcher)(
                    self.fixup_ptr,
                    weight_ptr as *const std::ffi::c_void,
                    self.scratch_ptr as *const std::ffi::c_void,
                    y_lo,
                    out_ptr as *mut std::ffi::c_void,
                    self.k as i64,
                    nrows as i64,
                    self.batch_size as i64,
                    (self.k / self.qk) as i64,
                    nrows as i64,
                    self.device_info.cc,
                    self.device_info.nsm,
                    self.device_info.smpbo,
                    self.device_info.warp_size,
                    self.type_x,
                    stream_ptr,
                );
            }
        }
        Ok(wrap_cuda_output(
            out,
            self.dev,
            output_shape(self.gate, nrows),
        ))
    }
}

fn shared_lhs<W: KernelWeight + ?Sized>(weights: &[&W], xs: &Tensor) -> Result<Vec<Tensor>> {
    let Some(first) = weights.first() else {
        inference_tensor::bail!("fast_mmq shared_lhs: at least one weight is required");
    };
    let dtype = first.gguf_type();
    if !supports(dtype) {
        inference_tensor::bail!("fast_mmq shared_lhs: unsupported quant dtype {dtype:?}");
    }
    let Device::Cuda(dev) = first.kernel_device() else {
        inference_tensor::bail!("fast_mmq shared_lhs: weights must live on CUDA");
    };
    let (_, ncols) = first.kernel_shape().dims2()?;
    for weight in &weights[1..] {
        if weight.gguf_type() != dtype {
            inference_tensor::bail!("fast_mmq shared_lhs: weight dtype mismatch");
        }
        let Device::Cuda(weight_dev) = weight.kernel_device() else {
            inference_tensor::bail!("fast_mmq shared_lhs: weights must live on CUDA");
        };
        if weight_dev.id() != dev.id() {
            inference_tensor::bail!("fast_mmq shared_lhs: weights are on different CUDA devices");
        }
        let (_, weight_ncols) = weight.kernel_shape().dims2()?;
        if weight_ncols != ncols {
            inference_tensor::bail!(
                "fast_mmq shared_lhs: weight ncols mismatch {ncols} vs {weight_ncols}"
            );
        }
    }
    if !xs.device().same_device(&first.kernel_device()) {
        inference_tensor::bail!("fast_mmq shared_lhs: input and weights are on different devices");
    }
    // the work runs on the input's stream: a weight uploaded through a forked stream's handle carries that stream
    let Device::Cuda(dev) = xs.device().clone() else {
        inference_tensor::bail!("fast_mmq shared_lhs: the input must live on CUDA");
    };

    let Some((&k, batch_dims)) = xs.dims().split_last() else {
        inference_tensor::bail!("fast_mmq shared_lhs: input must have at least one dimension");
    };
    let batch_size = batch_dims.iter().product::<usize>();
    if batch_size == 0 {
        inference_tensor::bail!("fast_mmq shared_lhs: batch size must be greater than zero");
    }
    if k != ncols {
        inference_tensor::bail!(
            "fast_mmq shared_lhs: weight ncols {ncols} does not match input tail {k}"
        );
    }

    let qk = qk_for(dtype);
    if k % qk != 0 {
        inference_tensor::bail!("fast_mmq shared_lhs: k={k} not divisible by qk={qk}");
    }
    let input_ty = xs.dtype();
    if !matches!(input_ty, DType::BF16 | DType::F16 | DType::F32) {
        inference_tensor::bail!(
            "fast_mmq shared_lhs: input dtype must be BF16, F16, or F32, got {input_ty:?}"
        );
    }

    let xs = xs.contiguous()?;
    let (xs_storage, xs_layout) = xs.storage_and_layout();
    let Storage::Cuda(xs_cuda) = &*xs_storage else {
        inference_tensor::bail!("fast_mmq shared_lhs: input must live on CUDA");
    };
    let xs_offset = xs_layout.start_offset();
    let type_x = match input_ty {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::BF16 => 30,
        _ => unreachable!(),
    };

    let stream = dev.cuda_stream();
    let k_padded = pad(pad(k, MATRIX_ROW_PADDING), 4 * QK8_1);
    let blocks_per_row = k_padded / (4 * QK8_1);
    let workspace_main = batch_size * blocks_per_row * BLOCK_Q8_1_MMQ_SIZE;
    let workspace_extra = MMQ_X_MAX * BLOCK_Q8_1_MMQ_SIZE;
    let workspace_bytes = workspace_main + workspace_extra;
    let residual = takes_residual(input_ty, dtype);
    let copies = if residual { 2 } else { 1 };
    let mut workspace = MMQ_WORKSPACE.ensure(&dev, copies * workspace_bytes, &stream)?;
    let (scratch_ptr, _scratch_guard) = workspace.ptr_mut();
    let scratch_ptr = scratch_ptr as *mut std::ffi::c_void;
    let residual = residual.then(|| {
        let lo = unsafe { scratch_ptr.byte_add(workspace_bytes) };
        (lo, quantize_res_launcher(ds_layout_for(dtype)))
    });

    let fixup_bytes = fixup_workspace_bytes(&dev);
    let mut fixup_workspace = FIXUP_WORKSPACE.ensure(&dev, fixup_bytes, &stream)?;
    let (fixup_ptr, _fixup_guard) = fixup_workspace.ptr_mut();
    let fixup_ptr = fixup_ptr as *mut std::ffi::c_void;

    let run = DenseMmqRun {
        weights,
        xs: &xs,
        dev: &dev,
        stream: &stream,
        scratch_ptr,
        residual,
        fixup_ptr,
        quantize: quantize_launcher(ds_layout_for(dtype)),
        launcher: mmq_launcher(dtype).expect("supports() checked"),
        device_info: get_device_info(&dev),
        k,
        k_padded,
        batch_size,
        stride_row_x: mmq_row_stride(dtype, k),
        type_x,
    };
    match input_ty {
        DType::BF16 => run.launch(xs_cuda.as_cuda_slice::<half::bf16>()?, xs_offset),
        DType::F16 => run.launch(xs_cuda.as_cuda_slice::<half::f16>()?, xs_offset),
        DType::F32 => run.launch(xs_cuda.as_cuda_slice::<f32>()?, xs_offset),
        _ => unreachable!(),
    }
}

fn down_from_glu(
    down: &QTensor,
    gate: &Tensor,
    up: &Tensor,
    activation: GluActivationType,
) -> Result<Tensor> {
    let dtype = down.gguf_type();
    if !supports(dtype) {
        inference_tensor::bail!("fast_mmq down_from_glu: unsupported quant dtype {dtype:?}");
    }
    let Device::Cuda(dev) = down.device() else {
        inference_tensor::bail!("fast_mmq down_from_glu: weight must live on CUDA");
    };
    if gate.shape() != up.shape() {
        inference_tensor::bail!(
            "fast_mmq down_from_glu: gate/up shape mismatch {:?} vs {:?}",
            gate.shape(),
            up.shape()
        );
    }
    if gate.dtype() != up.dtype() {
        inference_tensor::bail!(
            "fast_mmq down_from_glu: gate/up dtype mismatch {:?} vs {:?}",
            gate.dtype(),
            up.dtype()
        );
    }
    if !gate.device().same_device(&down.device()) || !up.device().same_device(&down.device()) {
        inference_tensor::bail!("fast_mmq down_from_glu: tensors are on different devices");
    }

    let Some((&k, batch_dims)) = gate.dims().split_last() else {
        inference_tensor::bail!("fast_mmq down_from_glu: input must have at least one dimension");
    };
    let batch_size = batch_dims.iter().product::<usize>();
    if batch_size == 0 {
        inference_tensor::bail!("fast_mmq down_from_glu: batch size must be greater than zero");
    }
    let (_, ncols) = down.shape().dims2()?;
    if k != ncols {
        inference_tensor::bail!(
            "fast_mmq down_from_glu: weight ncols {ncols} does not match input tail {k}"
        );
    }
    let qk = qk_for(dtype);
    if k % qk != 0 {
        inference_tensor::bail!("fast_mmq down_from_glu: k={k} not divisible by qk={qk}");
    }

    let input_ty = gate.dtype();
    let type_x = match input_ty {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::BF16 => 30,
        other => inference_tensor::bail!(
            "fast_mmq down_from_glu: input dtype must be BF16, F16, or F32, got {other:?}"
        ),
    };
    let gate = gate.contiguous()?;
    let up = up.contiguous()?;
    let (gate_storage, gate_layout) = gate.storage_and_layout();
    let Storage::Cuda(gate_cuda) = &*gate_storage else {
        inference_tensor::bail!("fast_mmq down_from_glu: gate must live on CUDA");
    };
    let (up_storage, up_layout) = up.storage_and_layout();
    let Storage::Cuda(up_cuda) = &*up_storage else {
        inference_tensor::bail!("fast_mmq down_from_glu: up must live on CUDA");
    };

    let stream = dev.cuda_stream();
    let k_padded = pad(pad(k, MATRIX_ROW_PADDING), 4 * QK8_1);
    let blocks_per_row = k_padded / (4 * QK8_1);
    let workspace_main = batch_size * blocks_per_row * BLOCK_Q8_1_MMQ_SIZE;
    let workspace_extra = MMQ_X_MAX * BLOCK_Q8_1_MMQ_SIZE;
    let workspace_bytes = workspace_main + workspace_extra;
    let residual = takes_residual(input_ty, dtype);
    let copies = if residual { 2 } else { 1 };
    let mut workspace = MMQ_WORKSPACE.ensure(&dev, copies * workspace_bytes, &stream)?;
    let (scratch_ptr, _scratch_guard) = workspace.ptr_mut();
    let scratch_ptr = scratch_ptr as *mut std::ffi::c_void;
    let residual = residual.then(|| {
        let lo = unsafe { scratch_ptr.byte_add(workspace_bytes) };
        (lo, quantize_glu_res_launcher(ds_layout_for(dtype)))
    });

    let fixup_bytes = fixup_workspace_bytes(&dev);
    let mut fixup_workspace = FIXUP_WORKSPACE.ensure(&dev, fixup_bytes, &stream)?;
    let (fixup_ptr, _fixup_guard) = fixup_workspace.ptr_mut();
    let fixup_ptr = fixup_ptr as *mut std::ffi::c_void;

    let run = DenseGluDownRun {
        down,
        gate: &gate,
        dev: &dev,
        stream: &stream,
        scratch_ptr,
        residual,
        fixup_ptr,
        quantize: quantize_glu_launcher(ds_layout_for(dtype)),
        launcher: mmq_launcher(dtype).expect("supports() checked"),
        device_info: get_device_info(&dev),
        k,
        k_padded,
        batch_size,
        qk,
        type_x,
        activation: activation as i32,
    };
    match input_ty {
        DType::BF16 => run.launch(
            gate_cuda.as_cuda_slice::<half::bf16>()?,
            gate_layout.start_offset(),
            up_cuda.as_cuda_slice::<half::bf16>()?,
            up_layout.start_offset(),
        ),
        DType::F16 => run.launch(
            gate_cuda.as_cuda_slice::<half::f16>()?,
            gate_layout.start_offset(),
            up_cuda.as_cuda_slice::<half::f16>()?,
            up_layout.start_offset(),
        ),
        DType::F32 => run.launch(
            gate_cuda.as_cuda_slice::<f32>()?,
            gate_layout.start_offset(),
            up_cuda.as_cuda_slice::<f32>()?,
            up_layout.start_offset(),
        ),
        _ => unreachable!(),
    }
}

/// Compute one GGUF-quantized projection while preserving the input dtype.
pub fn plain<W: KernelWeight + ?Sized>(w: &W, xs: &Tensor) -> Result<Tensor> {
    let mut outputs = shared_lhs(&[w], xs)?;
    Ok(outputs.pop().expect("one weight produces one output"))
}

/// Compute Q, K, and V projections with one activation quantization pass.
pub(crate) fn fused_qkv(
    q_w: &QTensor,
    k_w: &QTensor,
    v_w: &QTensor,
    xs: &Tensor,
) -> Result<(Tensor, Tensor, Tensor)> {
    let mut outputs = shared_lhs(&[q_w, k_w, v_w], xs)?;
    let v = outputs.pop().expect("three weights produce three outputs");
    let k = outputs.pop().expect("three weights produce three outputs");
    let q = outputs.pop().expect("three weights produce three outputs");
    Ok((q, k, v))
}

/// Compute gate and up projections with one activation quantization pass.
pub(crate) fn fused_glu(
    gate_w: &QTensor,
    up_w: &QTensor,
    xs: &Tensor,
    activation: GluActivationType,
) -> Result<Tensor> {
    if gate_w.shape() != up_w.shape() {
        inference_tensor::bail!(
            "fast_mmq fused_glu: gate/up shape mismatch {:?} vs {:?}",
            gate_w.shape(),
            up_w.shape()
        );
    }
    let mut outputs = shared_lhs(&[gate_w, up_w], xs)?;
    let up = outputs.pop().expect("two weights produce two outputs");
    let gate = outputs.pop().expect("two weights produce two outputs");
    crate::fused_glu(&gate, &up, activation)
}

pub(crate) fn fused_ffn(
    gate_w: &QTensor,
    up_w: &QTensor,
    down_w: &QTensor,
    xs: &Tensor,
    activation: GluActivationType,
) -> Result<Tensor> {
    if gate_w.shape() != up_w.shape() {
        inference_tensor::bail!(
            "fast_mmq fused_ffn: gate/up shape mismatch {:?} vs {:?}",
            gate_w.shape(),
            up_w.shape()
        );
    }
    let mut outputs = shared_lhs(&[gate_w, up_w], xs)?;
    let up = outputs.pop().expect("two weights produce two outputs");
    let gate = outputs.pop().expect("two weights produce two outputs");
    down_from_glu(down_w, &gate, &up, activation)
}

/// Run one GGUF-quantized MoE projection with llama.cpp-style grouped MMQ.
///
/// `ids_src` maps compact expert-sorted rows to input token rows. `ids_dst`
/// maps those same compact rows to output assignment rows. For Gemma4 MoE this
/// lets callers produce rows in flat assignment order for downstream grouped
/// MoE stages.
#[allow(clippy::too_many_arguments)]
pub fn grouped(
    weight: &dyn KernelWeight,
    xs: &Tensor,
    ids_src: &CudaSlice<u32>,
    ids_dst: &CudaSlice<u32>,
    expert_bounds: &CudaSlice<u32>,
    total_assignments: usize,
    ncols_max: usize,
    num_experts: usize,
    dev: &CudaDevice,
) -> Result<Tensor> {
    let dtype = weight.gguf_type();
    if !supports(dtype) {
        inference_tensor::bail!("fast_mmq grouped: unsupported quant dtype {dtype:?}");
    }

    let (_, k) = xs.dims2()?;

    let (weight_experts, nrows, ncols) = weight.kernel_shape().dims3()?;
    if weight_experts != num_experts {
        inference_tensor::bail!(
            "fast_mmq grouped: expected {num_experts} experts, got {weight_experts}"
        );
    }
    if k != ncols {
        inference_tensor::bail!(
            "fast_mmq grouped: shape mismatch: weight cols {ncols} vs input tail {k}"
        );
    }
    let qk = qk_for(dtype);
    if k % qk != 0 {
        inference_tensor::bail!("fast_mmq grouped: k={k} not divisible by qk={qk}");
    }

    let input_ty = xs.dtype();
    if !matches!(input_ty, DType::BF16 | DType::F16 | DType::F32) {
        inference_tensor::bail!(
            "fast_mmq grouped: input dtype must be BF16, F16, or F32, got {input_ty:?}"
        );
    }

    let xs = xs.contiguous()?;
    let (xs_storage, xs_layout) = xs.storage_and_layout();
    let Storage::Cuda(xs_cuda) = &*xs_storage else {
        inference_tensor::bail!("fast_mmq grouped: input must live on CUDA");
    };
    let xs_offset = xs_layout.start_offset();
    let type_x = match input_ty {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::BF16 => 30,
        _ => unreachable!(),
    };

    let stream = dev.cuda_stream();
    {
        use inference_tensor::cuda_backend::WrapErr;
        stream.context().bind_to_thread().w()?;
    }
    let stream_ptr = stream.cu_stream() as *mut std::ffi::c_void;
    let k_padded = pad(pad(k, MATRIX_ROW_PADDING), 4 * QK8_1);

    let blocks_per_row = k_padded / (4 * QK8_1);
    let workspace_main = total_assignments * blocks_per_row * BLOCK_Q8_1_MMQ_SIZE;
    let workspace_extra = MMQ_X_MAX * BLOCK_Q8_1_MMQ_SIZE;
    let workspace_bytes = workspace_main + workspace_extra;
    let mut workspace = MMQ_WORKSPACE.ensure(dev, workspace_bytes, &stream)?;
    let (scratch_ptr, _scratch_guard) = workspace.ptr_mut();
    let scratch_ptr = scratch_ptr as *mut std::ffi::c_void;

    let fixup_bytes = fixup_workspace_bytes(dev);
    let mut fixup_workspace = FIXUP_WORKSPACE.ensure(dev, fixup_bytes, &stream)?;
    let (fixup_ptr, _fixup_guard) = fixup_workspace.ptr_mut();
    let fixup_ptr = fixup_ptr as *mut std::ffi::c_void;

    let out = unsafe { dev.alloc::<f32>(total_assignments * nrows)? };

    let (weight_ptr, _weight_guard) = weight.kernel_ptr(&stream)?;
    let weight_ptr = weight_ptr as *const std::ffi::c_void;
    let stride_row_x = mmq_row_stride(dtype, k);
    let stride_col_dst = nrows as i64;
    let di = get_device_info(dev);

    let quantize = quantize_launcher(ds_layout_for(dtype));
    let launcher = mmq_moe_launcher(dtype).expect("supports() checked");

    let (ids_src_ptr, _ids_src_guard) = slice_ptr(ids_src, 0);
    let (ids_dst_ptr, _ids_dst_guard) = slice_ptr(ids_dst, 0);
    let (bounds_ptr, _bounds_guard) = slice_ptr(expert_bounds, 0);
    let (out_ptr, _out_guard) = slice_ptr(&out, 0);

    unsafe {
        match input_ty {
            DType::BF16 => {
                let slice = xs_cuda.as_cuda_slice::<half::bf16>()?;
                let (xs_ptr, _xs_guard) = slice_ptr(slice, xs_offset);
                quantize(
                    xs_ptr as *const std::ffi::c_void,
                    ids_src_ptr as *const i32,
                    scratch_ptr,
                    type_x,
                    k as i64,
                    k as i64,
                    0,
                    0,
                    k_padded as i64,
                    total_assignments as i64,
                    1,
                    1,
                    stream_ptr,
                );
            }
            DType::F16 => {
                let slice = xs_cuda.as_cuda_slice::<half::f16>()?;
                let (xs_ptr, _xs_guard) = slice_ptr(slice, xs_offset);
                quantize(
                    xs_ptr as *const std::ffi::c_void,
                    ids_src_ptr as *const i32,
                    scratch_ptr,
                    type_x,
                    k as i64,
                    k as i64,
                    0,
                    0,
                    k_padded as i64,
                    total_assignments as i64,
                    1,
                    1,
                    stream_ptr,
                );
            }
            DType::F32 => {
                let slice = xs_cuda.as_cuda_slice::<f32>()?;
                let (xs_ptr, _xs_guard) = slice_ptr(slice, xs_offset);
                quantize(
                    xs_ptr as *const std::ffi::c_void,
                    ids_src_ptr as *const i32,
                    scratch_ptr,
                    type_x,
                    k as i64,
                    k as i64,
                    0,
                    0,
                    k_padded as i64,
                    total_assignments as i64,
                    1,
                    1,
                    stream_ptr,
                );
            }
            _ => unreachable!(),
        }

        launcher(
            fixup_ptr,
            weight_ptr,
            scratch_ptr as *const std::ffi::c_void,
            ids_dst_ptr as *const i32,
            bounds_ptr as *const i32,
            out_ptr as *mut std::ffi::c_void,
            k as i64,
            nrows as i64,
            total_assignments as i64,
            stride_row_x,
            stride_col_dst,
            num_experts as i64,
            ncols_max as i64,
            di.cc,
            di.nsm,
            di.smpbo,
            di.warp_size,
            stream_ptr,
        );
    }

    drop(_out_guard);
    drop(_bounds_guard);
    drop(_ids_dst_guard);
    drop(_ids_src_guard);

    let out_shape: Shape = vec![total_assignments, nrows].into();
    Ok(Tensor::from((
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
        out_shape,
    )))
}

struct GroupedGluRun<'a> {
    weight: &'a dyn KernelWeight,
    gate: &'a Tensor,
    up: &'a Tensor,
    row_stride: usize,
    ids_src: &'a CudaSlice<u32>,
    ids_dst: &'a CudaSlice<u32>,
    expert_bounds: &'a CudaSlice<u32>,
    total_assignments: usize,
    ncols_max: usize,
    num_experts: usize,
    glu: crate::MoeGlu,
    scales: Option<GluExpertScales<'a>>,
    dev: &'a CudaDevice,
}

/// The gate's and up's scale per expert (F32 `[experts]`) or per row (`[experts, rows]`), alike in shape, applied before
/// the activation, with each assignment's expert
/// (the flat `topk_ids`, U32) to look them up.
#[derive(Clone, Copy)]
pub struct GluExpertScales<'a> {
    pub row_experts: &'a Tensor,
    pub gate: &'a Tensor,
    pub up: &'a Tensor,
}

fn grouped_from_glu(run: GroupedGluRun<'_>) -> Result<Tensor> {
    let GroupedGluRun {
        weight,
        gate,
        up,
        row_stride,
        ids_src,
        ids_dst,
        expert_bounds,
        total_assignments,
        ncols_max,
        num_experts,
        glu,
        scales,
        dev,
    } = run;
    let dtype = weight.gguf_type();
    if !supports(dtype) {
        inference_tensor::bail!(
            "fast_mmq grouped_from_glu_pair: unsupported quant dtype {dtype:?}"
        );
    }

    let (gate_rows, k) = gate.dims2()?;
    let (up_rows, up_k) = up.dims2()?;
    if gate_rows != total_assignments || up_rows != total_assignments || up_k != k {
        inference_tensor::bail!(
            "fast_mmq grouped_from_glu_pair: gate/up shape mismatch {:?} vs {:?}, total_assignments={total_assignments}",
            gate.shape(),
            up.shape()
        );
    }
    if gate.dtype() != DType::F32 || up.dtype() != DType::F32 {
        inference_tensor::bail!(
            "fast_mmq grouped_from_glu_pair: gate/up must be F32, got {:?} and {:?}",
            gate.dtype(),
            up.dtype()
        );
    }

    let (weight_experts, nrows, ncols) = weight.kernel_shape().dims3()?;
    if weight_experts != num_experts {
        inference_tensor::bail!(
            "fast_mmq grouped_from_glu_pair: expected {num_experts} experts, got {weight_experts}"
        );
    }
    if k != ncols {
        inference_tensor::bail!(
            "fast_mmq grouped_from_glu_pair: shape mismatch: weight cols {ncols} vs input tail {k}"
        );
    }
    let qk = qk_for(dtype);
    if k % qk != 0 {
        inference_tensor::bail!("fast_mmq grouped_from_glu_pair: k={k} not divisible by qk={qk}");
    }

    let (gate_storage, gate_layout) = gate.storage_and_layout();
    let Storage::Cuda(gate_cuda) = &*gate_storage else {
        inference_tensor::bail!("fast_mmq grouped_from_glu_pair: gate must live on CUDA");
    };
    let (up_storage, up_layout) = up.storage_and_layout();
    let Storage::Cuda(up_cuda) = &*up_storage else {
        inference_tensor::bail!("fast_mmq grouped_from_glu_pair: up must live on CUDA");
    };
    if gate_layout.stride() != [row_stride, 1] || up_layout.stride() != [row_stride, 1] {
        inference_tensor::bail!("fast_mmq grouped_from_glu_pair: invalid gate/up row stride");
    }

    let stream = dev.cuda_stream();
    {
        use inference_tensor::cuda_backend::WrapErr;
        stream.context().bind_to_thread().w()?;
    }
    let stream_ptr = stream.cu_stream() as *mut std::ffi::c_void;
    let k_padded = pad(pad(k, MATRIX_ROW_PADDING), 4 * QK8_1);

    let blocks_per_row = k_padded / (4 * QK8_1);
    let workspace_main = total_assignments * blocks_per_row * BLOCK_Q8_1_MMQ_SIZE;
    let workspace_extra = MMQ_X_MAX * BLOCK_Q8_1_MMQ_SIZE;
    let workspace_bytes = workspace_main + workspace_extra;
    let mut workspace = MMQ_WORKSPACE.ensure(dev, workspace_bytes, &stream)?;
    let (scratch_ptr, _scratch_guard) = workspace.ptr_mut();
    let scratch_ptr = scratch_ptr as *mut std::ffi::c_void;

    let fixup_bytes = fixup_workspace_bytes(dev);
    let mut fixup_workspace = FIXUP_WORKSPACE.ensure(dev, fixup_bytes, &stream)?;
    let (fixup_ptr, _fixup_guard) = fixup_workspace.ptr_mut();
    let fixup_ptr = fixup_ptr as *mut std::ffi::c_void;

    let out = unsafe { dev.alloc::<f32>(total_assignments * nrows)? };

    let (weight_ptr, _weight_guard) = weight.kernel_ptr(&stream)?;
    let weight_ptr = weight_ptr as *const std::ffi::c_void;
    let stride_row_x = mmq_row_stride(dtype, k);
    let stride_col_dst = nrows as i64;
    let di = get_device_info(dev);

    let quantize = quantize_glu_f32_launcher(ds_layout_for(dtype));
    let launcher = mmq_moe_launcher(dtype).expect("supports() checked");

    let gate_slice = gate_cuda.as_cuda_slice::<f32>()?;
    let up_slice = up_cuda.as_cuda_slice::<f32>()?;
    let (gate_ptr, _gate_guard) = slice_ptr(gate_slice, gate_layout.start_offset());
    let (up_ptr, _up_guard) = slice_ptr(up_slice, up_layout.start_offset());
    let (ids_src_ptr, _ids_src_guard) = slice_ptr(ids_src, 0);
    let (ids_dst_ptr, _ids_dst_guard) = slice_ptr(ids_dst, 0);
    let (bounds_ptr, _bounds_guard) = slice_ptr(expert_bounds, 0);
    let (out_ptr, _out_guard) = slice_ptr(&out, 0);
    let row_scales = match scales {
        Some(s) => {
            let rows = super::fast_mmvq::scales_rows(s.gate, s.gate.dim(0)?, k)?;
            if s.up.dims() != s.gate.dims() {
                inference_tensor::bail!(
                    "fast_mmq grouped_from_glu: gate scales {:?} beside up's {:?}",
                    s.gate.shape(),
                    s.up.shape()
                );
            }
            rows
        }
        None => 0,
    };
    let scale_tensors = scales
        .map(|s| -> Result<_> {
            if s.row_experts.dtype() != DType::U32
                || s.row_experts.elem_count() != total_assignments
            {
                inference_tensor::bail!(
                    "fast_mmq grouped_from_glu: one u32 expert an assignment expected"
                );
            }
            Ok([
                s.row_experts.flatten_all()?.contiguous()?,
                s.gate.to_dtype(DType::F32)?.contiguous()?,
                s.up.to_dtype(DType::F32)?.contiguous()?,
            ])
        })
        .transpose()?;
    let scale_storages = scale_tensors
        .iter()
        .flatten()
        .map(Tensor::storage_and_layout)
        .collect::<Vec<_>>();
    let mut scale_ptrs = [0u64; 3];
    let mut _scale_guards = Vec::new();
    // the row experts (u32), then the gate's and up's scales (f32)
    for (i, (ptr, (storage, layout))) in scale_ptrs.iter_mut().zip(&scale_storages).enumerate() {
        let Storage::Cuda(cuda) = &**storage else {
            inference_tensor::bail!("fast_mmq grouped_from_glu: expert scales must live on CUDA");
        };
        let (p, guard) = match i {
            0 => slice_ptr(cuda.as_cuda_slice::<u32>()?, layout.start_offset()),
            _ => slice_ptr(cuda.as_cuda_slice::<f32>()?, layout.start_offset()),
        };
        *ptr = p;
        _scale_guards.push(guard);
    }
    let [row_experts_ptr, gate_scales_ptr, up_scales_ptr] = scale_ptrs;
    let (activation, gate_cap, up_cap) = glu.code_and_caps();

    unsafe {
        quantize(
            gate_ptr as *const f32,
            up_ptr as *const f32,
            ids_src_ptr as *const i32,
            scratch_ptr,
            k as i64,
            row_stride as i64,
            k_padded as i64,
            total_assignments as i64,
            activation,
            stream_ptr,
            gate_cap,
            up_cap,
            row_experts_ptr as *const u32,
            gate_scales_ptr as *const f32,
            up_scales_ptr as *const f32,
            row_scales,
        );

        launcher(
            fixup_ptr,
            weight_ptr,
            scratch_ptr as *const std::ffi::c_void,
            ids_dst_ptr as *const i32,
            bounds_ptr as *const i32,
            out_ptr as *mut std::ffi::c_void,
            k as i64,
            nrows as i64,
            total_assignments as i64,
            stride_row_x,
            stride_col_dst,
            num_experts as i64,
            ncols_max as i64,
            di.cc,
            di.nsm,
            di.smpbo,
            di.warp_size,
            stream_ptr,
        );
    }

    drop(_out_guard);
    drop(_bounds_guard);
    drop(_ids_dst_guard);
    drop(_ids_src_guard);
    drop(_up_guard);
    drop(_gate_guard);

    let out_shape: Shape = vec![total_assignments, nrows].into();
    Ok(Tensor::from((
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
        out_shape,
    )))
}

/// Run one grouped MoE projection after fusing `activation(gate) * up` directly
/// into the MMQ activation quantization layout.
#[allow(clippy::too_many_arguments)]
pub fn grouped_from_glu_pair(
    weight: &dyn KernelWeight,
    gate: &Tensor,
    up: &Tensor,
    ids_src: &CudaSlice<u32>,
    ids_dst: &CudaSlice<u32>,
    expert_bounds: &CudaSlice<u32>,
    total_assignments: usize,
    ncols_max: usize,
    num_experts: usize,
    glu: crate::MoeGlu,
    scales: Option<GluExpertScales<'_>>,
    dev: &CudaDevice,
) -> Result<Tensor> {
    let gate = gate.contiguous()?;
    let up = up.contiguous()?;
    let row_stride = gate.dim(1)?;
    grouped_from_glu(GroupedGluRun {
        weight,
        gate: &gate,
        up: &up,
        row_stride,
        ids_src,
        ids_dst,
        expert_bounds,
        total_assignments,
        ncols_max,
        num_experts,
        glu,
        scales,
        dev,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn grouped_from_glu_packed(
    weight: &dyn KernelWeight,
    gate_up: &Tensor,
    ids_src: &CudaSlice<u32>,
    ids_dst: &CudaSlice<u32>,
    expert_bounds: &CudaSlice<u32>,
    total_assignments: usize,
    ncols_max: usize,
    num_experts: usize,
    glu: crate::MoeGlu,
    scales: Option<GluExpertScales<'_>>,
    dev: &CudaDevice,
) -> Result<Tensor> {
    let gate_up = gate_up.contiguous()?;
    let (_, _, k) = weight.kernel_shape().dims3()?;
    if gate_up.dims2()? != (total_assignments, 2 * k) {
        inference_tensor::bail!("fast_mmq grouped_from_glu_packed: gate/up shape mismatch");
    }
    let gate = gate_up.narrow(1, 0, k)?;
    let up = gate_up.narrow(1, k, k)?;
    grouped_from_glu(GroupedGluRun {
        weight,
        gate: &gate,
        up: &up,
        row_stride: 2 * k,
        ids_src,
        ids_dst,
        expert_bounds,
        total_assignments,
        ncols_max,
        num_experts,
        glu,
        scales,
        dev,
    })
}

/// Run two GGUF-quantized MoE projections with llama.cpp-style grouped MMQ.
///
/// Gate/up share one MMQ activation quantization pass and one packed output.
#[allow(clippy::too_many_arguments)]
pub fn grouped_pair_packed(
    gate: &dyn KernelWeight,
    up: &dyn KernelWeight,
    xs: &Tensor,
    ids_src: &CudaSlice<u32>,
    ids_dst: &CudaSlice<u32>,
    expert_bounds: &CudaSlice<u32>,
    total_assignments: usize,
    topk: usize,
    num_experts: usize,
    dev: &CudaDevice,
) -> Result<Tensor> {
    let dtype = gate.gguf_type();
    if dtype != up.gguf_type() {
        inference_tensor::bail!(
            "fast_mmq grouped_pair requires matching gate/up dtypes, got {:?} and {:?}",
            dtype,
            up.gguf_type()
        );
    }
    if !supports(dtype) {
        inference_tensor::bail!("fast_mmq grouped_pair: unsupported quant dtype {dtype:?}");
    }

    let (num_tokens, k) = xs.dims2()?;
    if total_assignments != num_tokens * topk {
        inference_tensor::bail!(
            "fast_mmq grouped_pair: total_assignments={total_assignments} does not match num_tokens={num_tokens} * topk={topk}"
        );
    }

    let (gate_experts, nrows, ncols) = gate.kernel_shape().dims3()?;
    let (up_experts, up_nrows, up_ncols) = up.kernel_shape().dims3()?;
    if gate_experts != num_experts || up_experts != num_experts {
        inference_tensor::bail!(
            "fast_mmq grouped_pair: expected {num_experts} experts, got gate={gate_experts} up={up_experts}"
        );
    }
    if nrows != up_nrows || ncols != up_ncols {
        inference_tensor::bail!(
            "fast_mmq grouped_pair: gate/up shape mismatch {:?} vs {:?}",
            gate.kernel_shape(),
            up.kernel_shape()
        );
    }
    if k != ncols {
        inference_tensor::bail!(
            "fast_mmq grouped_pair: shape mismatch: weight cols {ncols} vs input tail {k}"
        );
    }
    let qk = qk_for(dtype);
    if k % qk != 0 {
        inference_tensor::bail!("fast_mmq grouped_pair: k={k} not divisible by qk={qk}");
    }

    let input_ty = xs.dtype();
    if !matches!(input_ty, DType::BF16 | DType::F16 | DType::F32) {
        inference_tensor::bail!(
            "fast_mmq grouped_pair: input dtype must be BF16, F16, or F32, got {input_ty:?}"
        );
    }

    let xs = xs.contiguous()?;
    let (xs_storage, xs_layout) = xs.storage_and_layout();
    let Storage::Cuda(xs_cuda) = &*xs_storage else {
        inference_tensor::bail!("fast_mmq grouped_pair: input must live on CUDA");
    };
    let xs_offset = xs_layout.start_offset();
    let type_x = match input_ty {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::BF16 => 30,
        _ => unreachable!(),
    };

    let stream = dev.cuda_stream();
    {
        use inference_tensor::cuda_backend::WrapErr;
        stream.context().bind_to_thread().w()?;
    }
    let stream_ptr = stream.cu_stream() as *mut std::ffi::c_void;
    let k_padded = pad(pad(k, MATRIX_ROW_PADDING), 4 * QK8_1);

    let blocks_per_row = k_padded / (4 * QK8_1);
    let workspace_main = total_assignments * blocks_per_row * BLOCK_Q8_1_MMQ_SIZE;
    let workspace_extra = MMQ_X_MAX * BLOCK_Q8_1_MMQ_SIZE;
    let workspace_bytes = workspace_main + workspace_extra;
    let mut workspace = MMQ_WORKSPACE.ensure(dev, workspace_bytes, &stream)?;
    let (scratch_ptr, _scratch_guard) = workspace.ptr_mut();
    let scratch_ptr = scratch_ptr as *mut std::ffi::c_void;

    let fixup_bytes = fixup_workspace_bytes(dev);
    let mut fixup_workspace = FIXUP_WORKSPACE.ensure(dev, fixup_bytes, &stream)?;
    let (fixup_ptr, _fixup_guard) = fixup_workspace.ptr_mut();
    let fixup_ptr = fixup_ptr as *mut std::ffi::c_void;

    let output = unsafe { dev.alloc::<f32>(total_assignments * nrows * 2)? };

    let (gate_ptr, _gate_guard) = gate.kernel_ptr(&stream)?;
    let gate_ptr = gate_ptr as *const std::ffi::c_void;
    let (up_ptr, _up_guard) = up.kernel_ptr(&stream)?;
    let up_ptr = up_ptr as *const std::ffi::c_void;
    let stride_row_x = mmq_row_stride(dtype, k);
    let stride_col_dst = (2 * nrows) as i64;
    let di = get_device_info(dev);

    let quantize = quantize_launcher(ds_layout_for(dtype));
    let launcher = mmq_moe_launcher(dtype).expect("supports() checked");

    let (ids_src_ptr, _ids_src_guard) = slice_ptr(ids_src, 0);
    let (ids_dst_ptr, _ids_dst_guard) = slice_ptr(ids_dst, 0);
    let (bounds_ptr, _bounds_guard) = slice_ptr(expert_bounds, 0);
    let (gate_out_ptr, _gate_out_guard) = slice_ptr(&output, 0);
    let (up_out_ptr, _up_out_guard) = slice_ptr(&output, nrows);

    unsafe {
        match input_ty {
            DType::BF16 => {
                let slice = xs_cuda.as_cuda_slice::<half::bf16>()?;
                let (xs_ptr, _xs_guard) = slice_ptr(slice, xs_offset);
                quantize(
                    xs_ptr as *const std::ffi::c_void,
                    ids_src_ptr as *const i32,
                    scratch_ptr,
                    type_x,
                    k as i64,
                    k as i64,
                    0,
                    0,
                    k_padded as i64,
                    total_assignments as i64,
                    1,
                    1,
                    stream_ptr,
                );
            }
            DType::F16 => {
                let slice = xs_cuda.as_cuda_slice::<half::f16>()?;
                let (xs_ptr, _xs_guard) = slice_ptr(slice, xs_offset);
                quantize(
                    xs_ptr as *const std::ffi::c_void,
                    ids_src_ptr as *const i32,
                    scratch_ptr,
                    type_x,
                    k as i64,
                    k as i64,
                    0,
                    0,
                    k_padded as i64,
                    total_assignments as i64,
                    1,
                    1,
                    stream_ptr,
                );
            }
            DType::F32 => {
                let slice = xs_cuda.as_cuda_slice::<f32>()?;
                let (xs_ptr, _xs_guard) = slice_ptr(slice, xs_offset);
                quantize(
                    xs_ptr as *const std::ffi::c_void,
                    ids_src_ptr as *const i32,
                    scratch_ptr,
                    type_x,
                    k as i64,
                    k as i64,
                    0,
                    0,
                    k_padded as i64,
                    total_assignments as i64,
                    1,
                    1,
                    stream_ptr,
                );
            }
            _ => unreachable!(),
        }

        for (weight_ptr, out_ptr) in [
            (gate_ptr, gate_out_ptr as *mut std::ffi::c_void),
            (up_ptr, up_out_ptr as *mut std::ffi::c_void),
        ] {
            launcher(
                fixup_ptr,
                weight_ptr,
                scratch_ptr as *const std::ffi::c_void,
                ids_dst_ptr as *const i32,
                bounds_ptr as *const i32,
                out_ptr,
                k as i64,
                nrows as i64,
                total_assignments as i64,
                stride_row_x,
                stride_col_dst,
                num_experts as i64,
                num_tokens as i64,
                di.cc,
                di.nsm,
                di.smpbo,
                di.warp_size,
                stream_ptr,
            );
        }
    }

    drop(_gate_out_guard);
    drop(_up_out_guard);
    drop(_bounds_guard);
    drop(_ids_dst_guard);
    drop(_ids_src_guard);

    let out_shape: Shape = vec![total_assignments, 2 * nrows].into();
    Ok(Tensor::from((
        Storage::Cuda(CudaStorage::wrap_cuda_slice(output, dev.clone())),
        out_shape,
    )))
}

/// Run two GGUF-quantized MoE projections with llama.cpp-style grouped MMQ.
#[allow(clippy::too_many_arguments)]
pub fn grouped_pair(
    gate: &dyn KernelWeight,
    up: &dyn KernelWeight,
    xs: &Tensor,
    ids_src: &CudaSlice<u32>,
    ids_dst: &CudaSlice<u32>,
    expert_bounds: &CudaSlice<u32>,
    total_assignments: usize,
    topk: usize,
    num_experts: usize,
    dev: &CudaDevice,
) -> Result<(Tensor, Tensor)> {
    let output = grouped_pair_packed(
        gate,
        up,
        xs,
        ids_src,
        ids_dst,
        expert_bounds,
        total_assignments,
        topk,
        num_experts,
        dev,
    )?;
    let (_, nrows, _) = gate.kernel_shape().dims3()?;
    let gate = output.narrow(1, 0, nrows)?.contiguous()?;
    let up = output.narrow(1, nrows, nrows)?.contiguous()?;
    Ok((gate, up))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::fast_mmvq;
    use inference_tensor::quantized::GgmlDType;

    const BATCH: usize = 3;
    const ROWS: usize = 4;
    const HIDDEN: usize = 256;
    const INTERMEDIATE: usize = 512;
    const TOLERANCE: f32 = 5e-3;

    fn patterned(shape: impl Into<Shape>, salt: usize, scale: f32) -> Result<Tensor> {
        let shape = shape.into();
        let values = (0..shape.elem_count())
            .map(|index| {
                let value = (index.wrapping_mul(37) + salt.wrapping_mul(19)) % 211;
                (value as f32 / 105.0 - 1.0) * scale
            })
            .collect::<Vec<_>>();
        Tensor::from_vec(values, shape, &Device::Cpu)
    }

    fn assert_close(actual: &Tensor, expected: &Tensor) -> Result<()> {
        assert_eq!(actual.dims(), expected.dims());
        assert_eq!(actual.dtype(), expected.dtype());
        let actual = actual
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let expected = expected
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert!(actual.iter().all(|value| value.is_finite()));
        assert!(expected.iter().all(|value| value.is_finite()));
        let max_error = actual
            .iter()
            .zip(expected)
            .map(|(actual, expected)| (actual - expected).abs() / (1.0 + expected.abs()))
            .fold(0.0f32, f32::max);
        assert!(
            max_error <= TOLERANCE,
            "relative error {max_error} exceeds {TOLERANCE}"
        );
        Ok(())
    }

    inference_tensor::gpu_cases!(
        cuda_cases,
        [
            dense_glu_down_covers_scale_layouts,
            dense_q4k_glu_down_matches_materialized_path,
            dense_q4k_shared_lhs_matches_independent_projections,
            exact_q8_0_matvec_matches_the_dequantized_weight,
            mmvq_q4k_rank4_unequal_qkv_matches_independent,
            offset_formats_mmvq_match_their_quantized_activations,
            residual_activations_match_f32_products,
            short_row_mmvq_matches_mmq
        ]
    );

    // Block sums in the tens of thousands, where a half steps by 16: offsets and mins must not read the stored sum.
    fn offset_formats_mmvq_match_their_quantized_activations() -> Result<()> {
        const LARGE_OFFSET: f64 = 600.0;
        const LARGE_TOLERANCE: f32 = 1e-4;
        let cuda = Device::new_cuda(0)?;
        let xs = (patterned((ROWS, HIDDEN), 3, 200.0)? + LARGE_OFFSET)?;
        // the q8_1 activations the matvec reads: q = round(x / d), d = max |x| / 127 stored as a half
        let values = xs.flatten_all()?.to_vec1::<f32>()?;
        let mut quantized = Vec::with_capacity(values.len());
        for block in values.chunks(QK8_1) {
            let d = block.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0;
            let stored = half::f16::from_f32(d).to_f32();
            quantized.extend(block.iter().map(|v| (v / d).round() * stored));
        }
        let xs_q = Tensor::from_vec(quantized, (ROWS, HIDDEN), &Device::Cpu)?;
        let mut off = Vec::new();
        for dtype in [
            GgmlDType::Q4_0,
            GgmlDType::Q4_1,
            GgmlDType::Q5_0,
            GgmlDType::Q5_1,
        ] {
            let w = QTensor::quantize_onto(&patterned((256, HIDDEN), 11, 0.03)?, dtype, &cuda)?;
            let expected = xs_q.matmul(&w.dequantize(&Device::Cpu)?.t()?)?;
            let actual = fast_mmvq::plain(&w, &xs.to_device(&cuda)?)?.to_device(&Device::Cpu)?;
            let error = ((&actual - &expected)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?)
                / expected.abs()?.max_all()?.to_scalar::<f32>()?;
            if error > LARGE_TOLERANCE {
                off.push(format!("{dtype:?} {error}"));
            }
        }
        assert!(
            off.is_empty(),
            "MMVQ off its quantized activations: {off:?}"
        );
        Ok(())
    }

    // Large activations (q8_1 alone is ~7e-3 off): with residual blocks every path lands near the f32 product.
    fn residual_activations_match_f32_products() -> Result<()> {
        const PROMPT_ROWS: usize = 16;
        const DECODE_ROWS: usize = 3;
        const RESIDUAL_TOLERANCE: f32 = 5e-4;
        // the residual must beat q8_1 alone by at least this much on every path
        const GAIN: f32 = 8.0;
        let cuda = Device::new_cuda(0)?;
        let rel = |actual: &Tensor, expected: &Tensor| -> Result<f32> {
            let actual = actual.to_device(&Device::Cpu)?;
            Ok((&actual - expected)?.abs()?.max_all()?.to_scalar::<f32>()?
                / expected.abs()?.max_all()?.to_scalar::<f32>()?)
        };
        let mut off = Vec::new();
        for dtype in [GgmlDType::Q4_0, GgmlDType::Q5_0, GgmlDType::Q8_0] {
            let weight = |rows, cols, salt| -> Result<(QTensor, Tensor)> {
                let w =
                    QTensor::quantize_onto(&patterned((rows, cols), salt, 0.03)?, dtype, &cuda)?;
                let dense = w.dequantize(&Device::Cpu)?;
                Ok((w, dense))
            };
            let (gate, gate_d) = weight(INTERMEDIATE, HIDDEN, 11)?;
            let (up, up_d) = weight(INTERMEDIATE, HIDDEN, 23)?;
            let (down, down_d) = weight(HIDDEN, INTERMEDIATE, 37)?;
            for rows in [PROMPT_ROWS, DECODE_ROWS] {
                let xs = (patterned((rows, HIDDEN), 3, 200.0)? + 600.0)?;
                let on_gpu = xs.to_device(&cuda)?;
                let projection = xs.matmul(&gate_d.t()?)?;
                let glu = crate::fused_glu(
                    &projection,
                    &xs.matmul(&up_d.t()?)?,
                    GluActivationType::Silu,
                )?;
                let ffn = glu.matmul(&down_d.t()?)?;
                let run = |residual: bool| -> Result<[f32; 3]> {
                    inference_tensor::residual::with_residual_activations(residual, || {
                        let (plain_out, glu_out) = if rows > DECODE_ROWS {
                            (
                                plain(&gate, &on_gpu)?,
                                fused_glu(&gate, &up, &on_gpu, GluActivationType::Silu)?,
                            )
                        } else {
                            (
                                fast_mmvq::plain(&gate, &on_gpu)?,
                                fast_mmvq::fused_glu(&gate, &up, &on_gpu, GluActivationType::Silu)?,
                            )
                        };
                        let ffn_out =
                            fused_ffn(&gate, &up, &down, &on_gpu, GluActivationType::Silu)?;
                        Ok([
                            rel(&plain_out, &projection)?,
                            rel(&glu_out, &glu)?,
                            rel(&ffn_out, &ffn)?,
                        ])
                    })
                };
                let (alone, with) = (run(false)?, run(true)?);
                for (path, (a, w)) in ["plain", "glu", "ffn"].iter().zip(alone.iter().zip(with)) {
                    if w > RESIDUAL_TOLERANCE || w * GAIN > *a {
                        off.push(format!(
                            "{dtype:?} {rows} rows {path}: {w} (q8_1 alone {a})"
                        ));
                    }
                }
            }
        }
        assert!(
            off.is_empty(),
            "residual activations off the f32 products: {off:?}"
        );
        Ok(())
    }

    fn dense_q4k_shared_lhs_matches_independent_projections() -> Result<()> {
        let cuda = Device::new_cuda(0)?;
        let weights = [11, 29, 47]
            .into_iter()
            .map(|salt| {
                QTensor::quantize_onto(
                    &patterned((INTERMEDIATE, HIDDEN), salt, 0.03)?,
                    GgmlDType::Q4K,
                    &cuda,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        for dtype in [DType::F16, DType::BF16, DType::F32] {
            let xs = patterned((1, BATCH, ROWS, HIDDEN), 3, 0.2)?
                .to_dtype(dtype)?
                .to_device(&cuda)?;
            let refs = weights.iter().collect::<Vec<_>>();
            let fused = shared_lhs(&refs, &xs)?;
            for (weight, actual) in weights.iter().zip(fused) {
                assert_close(&actual, &plain(weight, &xs)?)?;
            }
        }
        Ok(())
    }

    // One token over short rows takes MMVQ's short-row kernel: Qwen3.8-Flash-Next's hyper-connection up projection
    // (320 wide), a row count its blocks of four do not divide, and a k-quant
    fn short_row_mmvq_matches_mmq() -> Result<()> {
        let cuda = Device::new_cuda(0)?;
        for (dtype, rows, cols) in [
            (GgmlDType::Q8_0, 10240, 320),
            (GgmlDType::Q8_0, 2565, 640),
            (GgmlDType::Q4K, 1001, 512),
            (GgmlDType::Q8_0, 64, 1024),
        ] {
            let weight = QTensor::quantize_onto(&patterned((rows, cols), 7, 0.03)?, dtype, &cuda)?;
            for xs_dtype in [DType::BF16, DType::F32] {
                let xs = patterned((1, cols), 5, 0.2)?
                    .to_dtype(xs_dtype)?
                    .to_device(&cuda)?;
                assert_close(&fast_mmvq::plain(&weight, &xs)?, &plain(&weight, &xs)?)?;
            }
        }
        Ok(())
    }

    // Q8_0 against unquantized activations equals the dequantized weight times them in F32, at the hyper-connection
    // reads' shapes (10240 x 320 and 320 x 10240), a row count four does not divide, and 1, 3 and 8 rows
    fn exact_q8_0_matvec_matches_the_dequantized_weight() -> Result<()> {
        let cuda = Device::new_cuda(0)?;
        for (rows, cols) in [(10240, 320), (320, 10240), (2565, 640)] {
            let weight =
                QTensor::quantize_onto(&patterned((rows, cols), 7, 0.03)?, GgmlDType::Q8_0, &cuda)?;
            let dense = weight.dequantize(&cuda)?;
            for batch in [1, 3, 8] {
                for xs_dtype in [DType::BF16, DType::F32] {
                    let xs = patterned((batch, cols), 5, 0.2)?
                        .to_dtype(xs_dtype)?
                        .to_device(&cuda)?;
                    let expected = xs
                        .to_dtype(DType::F32)?
                        .matmul(&dense.t()?)?
                        .to_dtype(xs_dtype)?;
                    assert_close(&fast_mmvq::exact(&weight, &xs)?, &expected)?;
                }
            }
        }
        Ok(())
    }

    fn mmvq_q4k_rank4_unequal_qkv_matches_independent() -> Result<()> {
        let cuda = Device::new_cuda(0)?;
        let q =
            QTensor::quantize_onto(&patterned((384, HIDDEN), 11, 0.03)?, GgmlDType::Q4K, &cuda)?;
        let k =
            QTensor::quantize_onto(&patterned((256, HIDDEN), 29, 0.03)?, GgmlDType::Q4K, &cuda)?;
        let v =
            QTensor::quantize_onto(&patterned((128, HIDDEN), 47, 0.03)?, GgmlDType::Q4K, &cuda)?;
        let xs = patterned((1, 2, 2, HIDDEN), 3, 0.2)?
            .to_dtype(DType::BF16)?
            .to_device(&cuda)?;

        let (q_out, k_out, v_out) = fast_mmvq::fused_qkv(&q, &k, &v, &xs)?;
        assert_close(&q_out, &fast_mmvq::plain(&q, &xs)?)?;
        assert_close(&k_out, &fast_mmvq::plain(&k, &xs)?)?;
        assert_close(&v_out, &fast_mmvq::plain(&v, &xs)?)
    }

    fn dense_q4k_glu_down_matches_materialized_path() -> Result<()> {
        let cuda = Device::new_cuda(0)?;
        let gate = QTensor::quantize_onto(
            &patterned((INTERMEDIATE, HIDDEN), 11, 0.03)?,
            GgmlDType::Q4K,
            &cuda,
        )?;
        let up = QTensor::quantize_onto(
            &patterned((INTERMEDIATE, HIDDEN), 29, 0.03)?,
            GgmlDType::Q4K,
            &cuda,
        )?;
        let down = QTensor::quantize_onto(
            &patterned((HIDDEN, INTERMEDIATE), 47, 0.03)?,
            GgmlDType::Q4K,
            &cuda,
        )?;

        for dtype in [DType::F16, DType::BF16, DType::F32] {
            let xs = patterned((BATCH, ROWS, HIDDEN), 3, 0.2)?
                .to_dtype(dtype)?
                .to_device(&cuda)?;
            for activation in [
                GluActivationType::Silu,
                GluActivationType::Gelu,
                GluActivationType::Relu,
                GluActivationType::GeluErf,
                GluActivationType::Sigmoid,
            ] {
                let mut pair = shared_lhs(&[&gate, &up], &xs)?;
                let up_out = pair.pop().unwrap();
                let gate_out = pair.pop().unwrap();
                let intermediate = crate::fused_glu(&gate_out, &up_out, activation)?;
                let expected = plain(&down, &intermediate)?;
                let actual = fused_ffn(&gate, &up, &down, &xs, activation)?;
                assert_close(&actual, &expected)?;
            }
        }
        Ok(())
    }

    fn dense_glu_down_covers_scale_layouts() -> Result<()> {
        let cuda = Device::new_cuda(0)?;
        let xs = patterned((BATCH, ROWS, HIDDEN), 3, 0.2)?
            .to_dtype(DType::BF16)?
            .to_device(&cuda)?;

        for quant in [GgmlDType::Q6K, GgmlDType::Q2K] {
            let gate = QTensor::quantize_onto(
                &patterned((INTERMEDIATE, HIDDEN), 11, 0.03)?,
                quant,
                &cuda,
            )?;
            let up = QTensor::quantize_onto(
                &patterned((INTERMEDIATE, HIDDEN), 29, 0.03)?,
                quant,
                &cuda,
            )?;
            let down = QTensor::quantize_onto(
                &patterned((HIDDEN, INTERMEDIATE), 47, 0.03)?,
                quant,
                &cuda,
            )?;
            let mut pair = shared_lhs(&[&gate, &up], &xs)?;
            let up_out = pair.pop().unwrap();
            let gate_out = pair.pop().unwrap();
            let intermediate = crate::fused_glu(&gate_out, &up_out, GluActivationType::Silu)?;
            let expected = plain(&down, &intermediate)?;
            let actual = fused_ffn(&gate, &up, &down, &xs, GluActivationType::Silu)?;
            assert_close(&actual, &expected)?;
        }
        Ok(())
    }
}

// MMVQ against MMQ at decode and verify batch sizes, on a real checkpoint's weights:
// `GGUF_BENCH_FILE=<model.gguf> cargo nextest run -p inference-quant --features cuda --run-ignored only -E
// 'test(/small_batch_mmvq_vs_mmq/)' --no-capture`
#[cfg(all(test, feature = "cuda"))]
mod bench {
    use super::*;
    use crate::gguf::fast_mmvq;
    use std::time::Instant;

    const FILE_ENV: &str = "GGUF_BENCH_FILE";
    // comma-separated tensor names in place of TENSORS, for checkpoints of other architectures
    const TENSORS_ENV: &str = "GGUF_BENCH_TENSORS";
    // one of each weight type and shape a hybrid Qwen3.8 decode step reads
    const TENSORS: [&str; 5] = [
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
        "blk.0.attn_qkv.weight",
        "blk.0.ssm_out.weight",
        "output.weight",
    ];
    // decode, 1-8 row verifies, and the 9-32 row ones only the tensor-core matvec takes past dp4a's 8
    const ROWS: [usize; 13] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 24, 32];
    // comma-separated row counts in place of ROWS
    const ROWS_ENV: &str = "GGUF_BENCH_ROWS";
    const WARMUP: usize = 5;
    const ITERS: usize = 50;

    fn time(dev: &Device, f: impl Fn() -> Result<Tensor>) -> Result<f64> {
        for _ in 0..WARMUP {
            f()?;
        }
        dev.synchronize()?;
        let start = Instant::now();
        for _ in 0..ITERS {
            f()?;
        }
        dev.synchronize()?;
        Ok(start.elapsed().as_secs_f64() * 1e6 / ITERS as f64)
    }

    #[test]
    #[ignore]
    fn small_batch_mmvq_vs_mmq() -> Result<()> {
        let path = std::env::var(FILE_ENV).expect("set GGUF_BENCH_FILE to a GGUF checkpoint");
        let dev = Device::new_cuda(0)?;
        let archive = crate::gguf::archive::GgufArchive::open([path])?;
        let names = std::env::var(TENSORS_ENV).ok();
        let names: Vec<&str> = match &names {
            Some(names) => names.split(',').collect(),
            None => TENSORS.to_vec(),
        };
        for name in names {
            let data = archive.tensor_data(name)?;
            let ty = data
                .info()
                .dtype()
                .gguf_type()
                .expect("a kernel weight type");
            let dims = data.info().shape().to_vec();
            let weight =
                crate::gguf::raw::RawGgufTensor::new(ty, &dims, data.bytes().to_vec(), &dev)?;
            let (out_features, in_features) = (dims[0], dims[1]);
            let mut base = None;
            let tiled = crate::gguf::raw::RawGgufTensor::can_tile(ty, &dims, &dev)
                .then(|| crate::gguf::raw::RawGgufTensor::tiled(&dims, data.bytes(), &dev))
                .transpose()?;
            let rows_list = match std::env::var(ROWS_ENV) {
                Ok(list) => list
                    .split(',')
                    .map(|r| r.parse().expect("a row count"))
                    .collect(),
                Err(_) => ROWS.to_vec(),
            };
            for rows in rows_list {
                let xs =
                    Tensor::randn(0f32, 1., (rows, in_features), &dev)?.to_dtype(DType::BF16)?;
                let mmvq =
                    if rows <= fast_mmvq::MMVQ_MAX_BATCH.max(fast_mmvq::tensor_core_max_rows(ty)) {
                        time(&dev, || fast_mmvq::plain(&weight, &xs))?
                    } else {
                        f64::NAN
                    };
                let mmq = time(&dev, || plain(&weight, &xs))?;
                let one = *base.get_or_insert(mmvq);
                let tiled_us = match &tiled {
                    Some(w) => {
                        let reference = plain(&weight, &xs)?.to_dtype(DType::F32)?;
                        let out = fast_mmvq::plain(w, &xs)?.to_dtype(DType::F32)?;
                        let err = (&out - &reference)?.abs()?.max_all()?.to_scalar::<f32>()?
                            / reference.abs()?.max_all()?.to_scalar::<f32>()?;
                        let us = time(&dev, || fast_mmvq::plain(w, &xs))?;
                        let configs = (0..fast_mmvq::TILED_CONFIGS)
                            .map(|cfg| {
                                time(&dev, || fast_mmvq::tiled_plain(w, &xs, cfg))
                                    .map(|us| format!("{us:.1}"))
                            })
                            .collect::<Result<Vec<_>>>()?
                            .join("/");
                        format!(
                            "  tiled {us:7.1} us ({:.2}x, rel err {err:.1e}; per config {configs})",
                            us / one
                        )
                    }
                    None if rows <= fast_mmvq::tensor_core_max_rows(ty) => {
                        let reference = plain(&weight, &xs)?.to_dtype(DType::F32)?;
                        let out = fast_mmvq::tiled_plain(&weight, &xs, 0)?.to_dtype(DType::F32)?;
                        let err = (&out - &reference)?.abs()?.max_all()?.to_scalar::<f32>()?
                            / reference.abs()?.max_all()?.to_scalar::<f32>()?;
                        let configs = (0..fast_mmvq::TILED_CONFIGS)
                            .map(|cfg| {
                                time(&dev, || fast_mmvq::tiled_plain(&weight, &xs, cfg))
                                    .map(|us| format!("{us:.1}"))
                            })
                            .collect::<Result<Vec<_>>>()?
                            .join("/");
                        format!("  tc rel err {err:.1e}; per config {configs}")
                    }
                    None => String::new(),
                };
                println!(
                    "{name:<24} {ty:?} {out_features}x{in_features} rows {rows}: mmvq {mmvq:7.1} us ({:.2}x)  mmq {mmq:7.1} us ({:.2}x){tiled_us}",
                    mmvq / one,
                    mmq / one
                );
            }
        }
        Ok(())
    }

    // The row-major tensor-core matvec against MMQ on synthetic weights of the DFlash drafter's shapes:
    // `cargo nextest run -p inference-quant --features cuda --run-ignored only -E 'test(/row_major_tc_shapes/)' --no-capture`
    #[test]
    #[ignore]
    fn row_major_tc_shapes() -> Result<()> {
        use inference_tensor::quantized::{GgmlDType, QTensor};
        const SHAPES: [(usize, usize); 5] = [
            (6144, 5120),
            (5120, 4096),
            (34816, 5120),
            (5120, 17408),
            (5120, 25600),
        ];
        let dev = Device::new_cuda(0)?;
        for ty in [GgmlDType::Q4K, GgmlDType::Q6K] {
            for (out_features, in_features) in SHAPES {
                let dense = Tensor::randn(0f32, 1., (out_features, in_features), &dev)?;
                let weight = QTensor::quantize(&dense, ty)?;
                drop(dense);
                for rows in [1, 8, 16] {
                    let xs = Tensor::randn(0f32, 1., (rows, in_features), &dev)?
                        .to_dtype(DType::BF16)?;
                    let mmq = time(&dev, || plain(&weight, &xs))?;
                    let reference = xs
                        .to_dtype(DType::F32)?
                        .matmul(&weight.dequantize(&dev)?.t()?)?;
                    let rel = |out: Tensor| -> Result<f32> {
                        let d = (out.to_dtype(DType::F32)? - &reference)?;
                        Ok((d.sqr()?.sum_all()?.to_scalar::<f32>()?
                            / reference.sqr()?.sum_all()?.to_scalar::<f32>()?)
                        .sqrt())
                    };
                    println!(
                        "  rms rel err mmq {:.2e} tc {:.2e}",
                        rel(plain(&weight, &xs)?)?,
                        rel(fast_mmvq::tiled_plain(&weight, &xs, 1)?)?
                    );
                    let configs = (0..fast_mmvq::TILED_CONFIGS)
                        .map(|cfg| {
                            time(&dev, || fast_mmvq::tiled_plain(&weight, &xs, cfg))
                                .map(|us| format!("{us:.1}"))
                        })
                        .collect::<Result<Vec<_>>>()?
                        .join("/");
                    println!(
                        "{ty:?} {out_features}x{in_features} rows {rows}: mmq {mmq:7.1} us  tc per config {configs}"
                    );
                }
            }
        }
        Ok(())
    }
}
