//! Custom GEMV (General Matrix-Vector multiplication) for decode-phase inference.
//!
//! This module provides an optimized GEMV kernel that replaces cuBLAS for
//! small output workloads where cuBLAS GEMM overhead is significant.
//!
//! Key optimizations:
//! - Vectorized loads (half2, nv_bfloat162, float2)
//! - __ldg() for read-only cache path (L2 cache handles x reuse)
//! - Warp-level reduction using XOR shuffle
//! - Static shared memory for block-level reduction
//! - Supports batch sizes 1-8 efficiently

#[cfg(feature = "cuda")]
mod ffi;

#[cfg(feature = "cuda")]
use inference_tensor::{
    CudaDevice, CudaStorage, DType, Result, Shape, Storage, Tensor, backend::BackendStorage,
    cuda::cudarc::driver::SyncOnDrop,
};
#[cfg(feature = "cuda")]
use std::ffi::c_void;

#[cfg(feature = "cuda")]
use crate::utils::{get_cuda_device, slice_ptr};

#[cfg(feature = "cuda")]
use half::{bf16, f16};

/// Maximum batch size supported by the GEMV kernel
#[cfg(any(feature = "cuda", test))]
pub const MAX_GEMV_BATCH_SIZE: usize = 8;
#[cfg(any(feature = "cuda", test))]
const MAX_GEMV_OUTPUT_ELEMENTS: usize = 4_096;
#[cfg(any(feature = "cuda", test))]
const WIDE_GEMV_MIN_OUTPUT_DIM: usize = 32_768;
#[cfg(any(feature = "cuda", test))]
const WIDE_GEMV_MIN_INPUT_DIM: usize = 3_072;
#[cfg(any(feature = "cuda", test))]
const WIDE_GEMV_MAX_INPUT_DIM: usize = 8_192;
#[cfg(any(feature = "cuda", test))]
const WIDE_GEMV_COMPUTE_CAP: usize = 121;
#[cfg(any(feature = "cuda", test))]
const SM90_COMPUTE_MAJOR: usize = 9;
#[cfg(feature = "cuda")]
const HALF_PAIR_ALIGNMENT_BYTES: u64 = 4;
#[cfg(any(feature = "cuda", test))]
const SM90_SPLIT_K_MIN_BATCH_REDUCTION: usize = 32_768;
#[cfg(any(feature = "cuda", test))]
const SM90_SPLIT_K_MAX_GEMV_CTA_WAVES: usize = 4;

#[cfg(any(feature = "cuda", test))]
#[derive(Clone, Copy)]
struct GemvDeviceInfo {
    compute_cap: usize,
    multiprocessor_count: usize,
}

#[cfg(any(feature = "cuda", test))]
fn should_use_gemv_shape(
    batch_size: usize,
    output_dim: usize,
    input_dim: usize,
    is_bf16: bool,
    device: GemvDeviceInfo,
) -> bool {
    if batch_size > MAX_GEMV_BATCH_SIZE
        || batch_size.saturating_mul(output_dim) > MAX_GEMV_OUTPUT_ELEMENTS
    {
        return false;
    }
    let gemv_cta_waves = output_dim.div_ceil(device.multiprocessor_count);
    let sm90_split_k = device.compute_cap / 10 == SM90_COMPUTE_MAJOR
        && is_bf16
        && batch_size == MAX_GEMV_BATCH_SIZE
        && batch_size.saturating_mul(input_dim) >= SM90_SPLIT_K_MIN_BATCH_REDUCTION
        && gemv_cta_waves <= SM90_SPLIT_K_MAX_GEMV_CTA_WAVES;
    !sm90_split_k
}

#[cfg(any(feature = "cuda", test))]
fn should_use_wide_gemv_shape(
    batch_size: usize,
    output_dim: usize,
    input_dim: usize,
    is_half: bool,
    device: GemvDeviceInfo,
) -> bool {
    batch_size == 1
        && is_half
        && output_dim >= WIDE_GEMV_MIN_OUTPUT_DIM
        && (WIDE_GEMV_MIN_INPUT_DIM..=WIDE_GEMV_MAX_INPUT_DIM).contains(&input_dim)
        && input_dim.is_multiple_of(2)
        && output_dim
            .checked_mul(input_dim)
            .is_some_and(|elements| elements <= i32::MAX as usize)
        && device.compute_cap == WIDE_GEMV_COMPUTE_CAP
}

#[cfg(feature = "cuda")]
fn gemv_device_info(device: &CudaDevice) -> GemvDeviceInfo {
    GemvDeviceInfo {
        compute_cap: device.compute_cap(),
        multiprocessor_count: device.sm_count(),
    }
}

/// Check if custom GEMV should be used instead of cuBLAS.
///
/// Returns true if:
/// - GEMV is enabled via controller
/// - Tensors are on CUDA device
/// - Batch size is 1-8
/// - The shape and device favor GEMV over a split-K GEMM
/// - Data type is supported (BF16, F16, F32)
/// - K dimension is even (required for vectorized loads)
#[cfg(feature = "cuda")]
pub fn should_use_gemv(x: &Tensor, w: &Tensor) -> bool {
    let inference_tensor::Device::Cuda(device) = x.device() else {
        return false;
    };

    // Check batch size (1-8 supported)
    let x_dims = x.dims();
    let batch_size: usize = x_dims[..x_dims.len().saturating_sub(1)]
        .iter()
        .product::<usize>()
        .max(1);
    // Must be supported dtype
    let supported = matches!(x.dtype(), DType::BF16 | DType::F16 | DType::F32);
    if !supported {
        return false;
    }

    // Must match dtypes
    if x.dtype() != w.dtype() {
        return false;
    }

    // K must be even for vectorized loads
    let k = x.dim(x.rank() - 1).unwrap_or(0);
    if !k.is_multiple_of(2) {
        return false;
    }

    let output_dim = w.dims().first().copied().unwrap_or(usize::MAX);
    if !should_use_gemv_shape(
        batch_size,
        output_dim,
        k,
        x.dtype() == DType::BF16,
        gemv_device_info(device),
    ) {
        return false;
    }

    // Check that K dimensions match
    let w_k = w.dim(w.rank() - 1).unwrap_or(0);
    k == w_k
}

#[cfg(feature = "cuda")]
fn has_aligned_half_pairs(tensor: &Tensor) -> bool {
    let (storage, layout) = tensor.storage_and_layout();
    let Storage::Cuda(storage) = &*storage else {
        return false;
    };
    let pointer = match tensor.dtype() {
        DType::BF16 => {
            let Ok(slice) = storage.as_cuda_slice::<bf16>() else {
                return false;
            };
            let (pointer, _guard) = slice_ptr(slice, layout.start_offset());
            pointer
        }
        DType::F16 => {
            let Ok(slice) = storage.as_cuda_slice::<f16>() else {
                return false;
            };
            let (pointer, _guard) = slice_ptr(slice, layout.start_offset());
            pointer
        }
        _ => return false,
    };
    pointer.is_multiple_of(HALF_PAIR_ALIGNMENT_BYTES)
}

#[cfg(feature = "cuda")]
pub(crate) fn should_use_wide_gemv(x: &Tensor, w: &Tensor) -> bool {
    if x.rank() < 2
        || !x.device().same_device(w.device())
        || x.dtype() != w.dtype()
        || !x.is_contiguous()
        || !w.is_contiguous()
        || !x.layout().start_offset().is_multiple_of(2)
        || !w.layout().start_offset().is_multiple_of(2)
    {
        return false;
    }
    let inference_tensor::Device::Cuda(device) = x.device() else {
        return false;
    };
    let Some((&input_dim, batch_dims)) = x.dims().split_last() else {
        return false;
    };
    let Ok((output_dim, weight_input_dim)) = w.dims2() else {
        return false;
    };
    if batch_dims.iter().any(|&dimension| dimension != 1) || input_dim != weight_input_dim {
        return false;
    }
    should_use_wide_gemv_shape(
        1,
        output_dim,
        input_dim,
        matches!(x.dtype(), DType::BF16 | DType::F16),
        gemv_device_info(device),
    ) && has_aligned_half_pairs(x)
        && has_aligned_half_pairs(w)
}

/// Execute custom GEMV: Y = X @ W^T + bias
///
/// # Arguments
/// * `x` - Input tensor [B, K] where B is batch size (1-8)
/// * `w` - Weight matrix tensor [M, K]
/// * `bias` - Optional bias tensor [M]
///
/// # Returns
/// * Output tensor [B, M]
#[cfg(feature = "cuda")]
pub fn gemv(x: &Tensor, w: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let dev = get_cuda_device(x)?;

    // Get dimensions
    let (m, k) = w.dims2()?;

    // Calculate batch size from input shape
    let x_dims = x.dims();
    let batch_size: usize = x_dims[..x_dims.len().saturating_sub(1)]
        .iter()
        .product::<usize>()
        .max(1);

    if batch_size > MAX_GEMV_BATCH_SIZE {
        inference_tensor::bail!(
            "GEMV batch size {} exceeds maximum {}",
            batch_size,
            MAX_GEMV_BATCH_SIZE
        );
    }

    // Check K dimension
    let x_k = x.dim(x.rank() - 1)?;
    if x_k != k {
        inference_tensor::bail!("GEMV dimension mismatch: x has K={} but W has K={}", x_k, k);
    }

    // Validate bias if present
    if let Some(b) = bias {
        let b_len = b.elem_count();
        if b_len != m {
            inference_tensor::bail!(
                "GEMV bias dimension mismatch: bias has {} elements but M={}",
                b_len,
                m
            );
        }
    }

    // Output shape matches input batch dims with last dim = M
    let output_shape = {
        let mut shape = x.dims().to_vec();
        *shape.last_mut().unwrap() = m;
        shape
    };

    launch(dev, x, w, bias, batch_size, m, k, &output_shape)
}

/// Whether [`gemv`] takes `x`'s rows, as f32, over a weight kept 16-bit (a float GGUF linear): 1 to
/// [`MAX_GEMV_BATCH_SIZE`] rows of a contiguous weight. Every output width: the other way widens the whole weight.
#[cfg(feature = "cuda")]
pub fn takes_half_weight(x: &Tensor, w: &Tensor) -> bool {
    let Ok((_, k)) = w.dims2() else {
        return false;
    };
    let rows = x.elem_count() / k.max(1);
    x.device().is_cuda()
        && matches!(x.dtype(), DType::F32 | DType::BF16 | DType::F16)
        && matches!(w.dtype(), DType::BF16 | DType::F16)
        && w.is_contiguous()
        && x.dim(x.rank() - 1).is_ok_and(|xk| xk == k)
        && k.is_multiple_of(2)
        && (1..=MAX_GEMV_BATCH_SIZE).contains(&rows)
}

// a CUDA tensor's device address at its offset, by dtype
#[cfg(feature = "cuda")]
fn device_ptr(s: &CudaStorage, offset: usize) -> Result<(u64, SyncOnDrop<'_>)> {
    Ok(match s.dtype() {
        DType::BF16 => slice_ptr(s.as_cuda_slice::<bf16>()?, offset),
        DType::F16 => slice_ptr(s.as_cuda_slice::<f16>()?, offset),
        DType::F32 => slice_ptr(s.as_cuda_slice::<f32>()?, offset),
        dt => inference_tensor::bail!("GEMV unsupported dtype: {:?}", dt),
    })
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn launch(
    dev: &CudaDevice,
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    batch_size: usize,
    m: usize,
    k: usize,
    output_shape: &[usize],
) -> Result<Tensor> {
    let dtype = x.dtype();
    let launch = match (dtype, w.dtype()) {
        (DType::BF16, DType::BF16) => ffi::launch_gemv_bf16 as LaunchFn,
        (DType::F16, DType::F16) => ffi::launch_gemv_f16 as LaunchFn,
        (DType::F32, DType::F32) => ffi::launch_gemv_f32 as LaunchFn,
        (DType::F32, DType::BF16) => ffi::launch_gemv_f32_bf16_weight as LaunchFn,
        (DType::F32, DType::F16) => ffi::launch_gemv_f32_f16_weight as LaunchFn,
        (x, w) => inference_tensor::bail!("GEMV unsupported dtypes: {x:?} input, {w:?} weight"),
    };
    let y = Tensor::from((
        Storage::Cuda(match dtype {
            DType::BF16 => CudaStorage::wrap_cuda_slice(
                unsafe { dev.alloc::<bf16>(batch_size * m)? },
                dev.clone(),
            ),
            DType::F16 => CudaStorage::wrap_cuda_slice(
                unsafe { dev.alloc::<f16>(batch_size * m)? },
                dev.clone(),
            ),
            _ => CudaStorage::wrap_cuda_slice(
                unsafe { dev.alloc::<f32>(batch_size * m)? },
                dev.clone(),
            ),
        }),
        Shape::from(output_shape),
    ));

    let x_contig;
    let x = if batch_size == 1 && x.layout().stride()[x.rank() - 1] == 1 {
        x
    } else {
        x_contig = x.contiguous()?;
        &x_contig
    };
    // a bias meets the output's dtype
    let bias = bias.map(|b| b.to_dtype(dtype)).transpose()?;

    {
        let (w_s, w_l) = w.storage_and_layout();
        let (x_s, x_l) = x.storage_and_layout();
        let (y_s, _) = y.storage_and_layout();
        let b_sl = bias.as_ref().map(|b| b.storage_and_layout());
        let (Storage::Cuda(w_s), Storage::Cuda(x_s), Storage::Cuda(y_s)) = (&*w_s, &*x_s, &*y_s)
        else {
            inference_tensor::bail!("GEMV takes CUDA tensors");
        };
        let (w_ptr, _w_guard) = device_ptr(w_s, w_l.start_offset())?;
        let (x_ptr, _x_guard) = device_ptr(x_s, x_l.start_offset())?;
        let (y_ptr, _y_guard) = device_ptr(y_s, 0)?;
        let (bias_ptr, _b_guard) = match &b_sl {
            Some((b_s, b_l)) => {
                let Storage::Cuda(b_s) = &**b_s else {
                    inference_tensor::bail!("Expected CUDA storage for bias");
                };
                let (p, g) = device_ptr(b_s, b_l.start_offset())?;
                (p, Some(g))
            }
            None => (0u64, None),
        };
        let stream = dev.cuda_stream();
        unsafe {
            launch(
                w_ptr as *const c_void,
                x_ptr as *const c_void,
                bias_ptr as *const c_void,
                y_ptr as *mut c_void,
                m as i32,
                k as i32,
                batch_size as i32,
                bias.is_some(),
                stream.cu_stream() as *mut c_void,
            );
        }
    }
    Ok(y)
}

#[cfg(feature = "cuda")]
type LaunchFn = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    bool,
    *mut c_void,
);

#[cfg(test)]
mod policy_tests {
    use super::*;

    const SM86: GemvDeviceInfo = GemvDeviceInfo {
        compute_cap: 86,
        multiprocessor_count: 84,
    };

    #[test]
    fn wide_gemv_policy_stays_within_measured_hardware_and_shape_bounds() {
        let sm121 = GemvDeviceInfo {
            compute_cap: WIDE_GEMV_COMPUTE_CAP,
            multiprocessor_count: 48,
        };
        for input_dim in [WIDE_GEMV_MIN_INPUT_DIM, WIDE_GEMV_MAX_INPUT_DIM] {
            let largest_output = i32::MAX as usize / input_dim;
            for output_dim in [WIDE_GEMV_MIN_OUTPUT_DIM, largest_output] {
                assert!(should_use_wide_gemv_shape(
                    1, output_dim, input_dim, true, sm121
                ));
            }
            assert!(!should_use_wide_gemv_shape(
                1,
                largest_output + 1,
                input_dim,
                true,
                sm121
            ));
        }
        for (batch, output, input, half) in [
            (0, WIDE_GEMV_MIN_OUTPUT_DIM, WIDE_GEMV_MIN_INPUT_DIM, true),
            (2, WIDE_GEMV_MIN_OUTPUT_DIM, WIDE_GEMV_MIN_INPUT_DIM, true),
            (
                1,
                WIDE_GEMV_MIN_OUTPUT_DIM - 1,
                WIDE_GEMV_MIN_INPUT_DIM,
                true,
            ),
            (
                1,
                WIDE_GEMV_MIN_OUTPUT_DIM,
                WIDE_GEMV_MIN_INPUT_DIM - 2,
                true,
            ),
            (
                1,
                WIDE_GEMV_MIN_OUTPUT_DIM,
                WIDE_GEMV_MIN_INPUT_DIM + 1,
                true,
            ),
            (
                1,
                WIDE_GEMV_MIN_OUTPUT_DIM,
                WIDE_GEMV_MAX_INPUT_DIM + 2,
                true,
            ),
            (1, usize::MAX, WIDE_GEMV_MIN_INPUT_DIM, true),
            (1, WIDE_GEMV_MIN_OUTPUT_DIM, WIDE_GEMV_MIN_INPUT_DIM, false),
        ] {
            assert!(!should_use_wide_gemv_shape(
                batch, output, input, half, sm121
            ));
        }
        for compute_cap in [86, 90, 100, 120, 122] {
            assert!(!should_use_wide_gemv_shape(
                1,
                WIDE_GEMV_MIN_OUTPUT_DIM,
                WIDE_GEMV_MIN_INPUT_DIM,
                true,
                GemvDeviceInfo {
                    compute_cap,
                    multiprocessor_count: 48
                },
            ));
        }
    }

    #[test]
    fn gemv_shape_policy_tracks_output_work() {
        for batch_size in [1, 2, 4, 8] {
            let boundary = MAX_GEMV_OUTPUT_ELEMENTS / batch_size;
            assert!(should_use_gemv_shape(
                batch_size, boundary, 1024, true, SM86
            ));
            assert!(!should_use_gemv_shape(
                batch_size,
                boundary + 1,
                1024,
                true,
                SM86
            ));
        }
    }

    #[test]
    fn gemv_shape_policy_keeps_tiny_projections() {
        for batch_size in [1, 2, 4, 8] {
            assert!(should_use_gemv_shape(batch_size, 96, 1024, true, SM86));
        }
    }

    #[test]
    fn sm90_long_reduction_uses_split_k_gemm_for_small_cta_grids() {
        let sm90 = GemvDeviceInfo {
            compute_cap: 90,
            multiprocessor_count: 132,
        };
        assert!(!should_use_gemv_shape(8, 96, 5120, true, sm90));
        assert!(!should_use_gemv_shape(8, 512, 5120, true, sm90));
        assert!(should_use_gemv_shape(4, 96, 5120, true, sm90));
        assert!(should_use_gemv_shape(8, 96, 2048, true, sm90));
        assert!(should_use_gemv_shape(8, 96, 5120, false, sm90));
        assert!(should_use_gemv_shape(
            8,
            96,
            5120,
            true,
            GemvDeviceInfo {
                compute_cap: 80,
                multiprocessor_count: 108,
            }
        ));
        assert!(should_use_gemv_shape(
            8,
            96,
            5120,
            true,
            GemvDeviceInfo {
                compute_cap: 90,
                multiprocessor_count: 16,
            }
        ));
    }

    #[test]
    fn gemv_shape_policy_rejects_large_and_unsupported_batches() {
        assert!(!should_use_gemv_shape(1, 5_120, 1024, true, SM86));
        assert!(!should_use_gemv_shape(8, 248_320, 1024, true, SM86));
        assert!(!should_use_gemv_shape(16, 96, 1024, true, SM86));
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use inference_tensor::{Device, cuda::cudarc::driver::sys};
    use std::hint::black_box;

    const BENCH_BATCH_SIZES: &[usize] = &[1, 2, 4, 8, 16];
    const BENCH_OUTPUT_DIMS: &[usize] = &[
        96, 128, 256, 512, 1_024, 2_048, 4_096, 5_120, 16_384, 248_320,
    ];
    const BENCH_INPUT_DIM: usize = 5_120;
    const BENCH_WARMUP: usize = 5;
    const BENCH_ITERATIONS: usize = 20;
    const GDN_GATE_BENCH_LAYERS: usize = 128;
    const GDN_GATE_OUTPUT_DIM: usize = 96;
    const CORRECTNESS_TOLERANCE: f32 = 32.0;

    fn cuda_error(context: &str, error: impl std::fmt::Display) -> inference_tensor::Error {
        inference_tensor::Error::Msg(format!("{context}: {error}"))
    }

    fn benchmark_iterations() -> usize {
        std::env::var("INFERENCE_RS_GEMV_BENCH_ITERATIONS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(BENCH_ITERATIONS)
    }

    fn benchmark_batch_size() -> usize {
        std::env::var("INFERENCE_RS_GEMV_BENCH_BATCH")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(MAX_GEMV_BATCH_SIZE)
    }

    fn measure_gpu_us(
        device: &Device,
        iterations: usize,
        mut launch: impl FnMut() -> Result<Tensor>,
    ) -> Result<f64> {
        for _ in 0..BENCH_WARMUP {
            black_box(launch()?);
        }
        device.synchronize()?;

        let cuda = device.as_cuda_device()?;
        let stream = cuda.cuda_stream();
        let start = stream
            .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
            .map_err(|error| cuda_error("CUDA start event failed", error))?;
        let mut outputs = Vec::with_capacity(iterations);
        for _ in 0..iterations {
            outputs.push(launch()?);
        }
        let end = stream
            .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
            .map_err(|error| cuda_error("CUDA end event failed", error))?;
        end.synchronize()
            .map_err(|error| cuda_error("CUDA event synchronization failed", error))?;
        black_box(&outputs);

        let elapsed_ms = start
            .elapsed_ms(&end)
            .map_err(|error| cuda_error("CUDA event timing failed", error))?;
        Ok(f64::from(elapsed_ms) * 1_000.0 / iterations as f64)
    }

    fn measure_cuda_graph_us<T>(
        device: &Device,
        iterations: usize,
        capture: impl FnOnce() -> Result<T>,
    ) -> Result<f64> {
        let cuda = device.as_cuda_device()?;
        let stream = cuda.cuda_stream();
        let restore_event_tracking = stream.context().is_event_tracking();
        if restore_event_tracking {
            unsafe { stream.context().disable_event_tracking() };
        }
        if let Err(error) =
            stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
        {
            if restore_event_tracking {
                unsafe { stream.context().enable_event_tracking() };
            }
            return Err(cuda_error("CUDA graph capture failed", error));
        }
        let captured = capture();
        let graph = stream.end_capture(
            sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        if restore_event_tracking {
            unsafe { stream.context().enable_event_tracking() };
        }
        let captured = captured?;
        let graph = graph
            .map_err(|error| cuda_error("CUDA graph instantiation failed", error))?
            .ok_or_else(|| inference_tensor::Error::msg("CUDA graph capture returned no graph"))?;

        for _ in 0..BENCH_WARMUP {
            graph
                .launch()
                .map_err(|error| cuda_error("CUDA graph launch failed", error))?;
        }
        stream
            .synchronize()
            .map_err(|error| cuda_error("CUDA graph warmup failed", error))?;

        let start = stream
            .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
            .map_err(|error| cuda_error("CUDA start event failed", error))?;
        for _ in 0..iterations {
            graph
                .launch()
                .map_err(|error| cuda_error("CUDA graph launch failed", error))?;
        }
        let end = stream
            .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
            .map_err(|error| cuda_error("CUDA end event failed", error))?;
        end.synchronize()
            .map_err(|error| cuda_error("CUDA event synchronization failed", error))?;
        black_box((&captured, &graph));

        let elapsed_ms = start
            .elapsed_ms(&end)
            .map_err(|error| cuda_error("CUDA event timing failed", error))?;
        Ok(f64::from(elapsed_ms) * 1_000.0 / iterations as f64)
    }

    // both kernels (row tiles for batch 2-8 at M 96, the row-per-block kernel at batch 1 and at M 93) against a matmul
    #[test]
    fn gemv_matches_a_matmul_at_every_batch() -> Result<()> {
        // f32 accumulation in a different order, rounded to bf16 at the end
        const TOLERANCE: f32 = 0.05;
        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        for output_dim in [GDN_GATE_OUTPUT_DIM, GDN_GATE_OUTPUT_DIM - 3] {
            let weight = Tensor::randn(0f32, 0.02, (output_dim, BENCH_INPUT_DIM), &device)?
                .to_dtype(DType::BF16)?;
            let bias = Tensor::randn(0f32, 1., output_dim, &device)?.to_dtype(DType::BF16)?;
            for batch_size in 1..=MAX_GEMV_BATCH_SIZE {
                let input = Tensor::randn(0f32, 1., (batch_size, BENCH_INPUT_DIM), &device)?
                    .to_dtype(DType::BF16)?;
                let expected = input
                    .to_dtype(DType::F32)?
                    .matmul(&weight.to_dtype(DType::F32)?.t()?)?
                    .broadcast_add(&bias.to_dtype(DType::F32)?)?;
                let got = gemv(&input, &weight, Some(&bias))?.to_dtype(DType::F32)?;
                let max_diff = (got - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(
                    max_diff <= TOLERANCE,
                    "output_dim={output_dim} batch={batch_size} max_diff={max_diff}"
                );
            }
        }
        Ok(())
    }

    // f32 rows over a 16-bit weight read as stored: the f32 product of the widened weight, every batch, with and
    // without a bias (the weight's dtype, met in f32)
    #[test]
    fn half_weight_gemv_matches_the_widened_matmul() -> Result<()> {
        // f32 sums in another order over 5120 products
        const TOLERANCE: f32 = 1e-4;
        const OUTPUT_DIM: usize = 1_000;
        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        for dtype in [DType::BF16, DType::F16] {
            let weight = Tensor::randn(0f32, 0.02, (OUTPUT_DIM, BENCH_INPUT_DIM), &device)?
                .to_dtype(dtype)?;
            let bias = Tensor::randn(0f32, 1., OUTPUT_DIM, &device)?.to_dtype(dtype)?;
            for batch_size in 1..=MAX_GEMV_BATCH_SIZE {
                let input = Tensor::randn(0f32, 1., (batch_size, BENCH_INPUT_DIM), &device)?;
                assert!(takes_half_weight(&input, &weight));
                let plain = input.matmul(&weight.to_dtype(DType::F32)?.t()?)?;
                for bias in [None, Some(&bias)] {
                    let expected = match bias {
                        Some(b) => plain.broadcast_add(&b.to_dtype(DType::F32)?)?,
                        None => plain.clone(),
                    };
                    let got = gemv(&input, &weight, bias)?;
                    assert_eq!(got.dtype(), DType::F32);
                    let max_diff = (got - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
                    assert!(
                        max_diff <= TOLERANCE,
                        "{dtype:?} batch={batch_size} bias={} max_diff={max_diff}",
                        bias.is_some()
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "reports the CUDA GEMV/GEMM crossover on the installed GPU"]
    fn benchmark_bf16_gemv_gemm_crossover() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let iterations = benchmark_iterations();
        println!("batch,output_dim,input_dim,gemv_us,gemm_us,fastest,selected");

        for &output_dim in BENCH_OUTPUT_DIMS {
            let weight = Tensor::ones((output_dim, BENCH_INPUT_DIM), DType::BF16, &device)?;
            let weight_t = weight.t()?;
            for &batch_size in BENCH_BATCH_SIZES {
                let input = Tensor::ones((batch_size, BENCH_INPUT_DIM), DType::BF16, &device)?;
                let gemm_output = input.matmul(&weight_t)?;
                let gemv_us = if batch_size <= MAX_GEMV_BATCH_SIZE {
                    let gemv_output = gemv(&input, &weight, None)?;
                    let max_diff = (gemv_output.to_dtype(DType::F32)?
                        - gemm_output.to_dtype(DType::F32)?)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                    assert!(
                        max_diff <= CORRECTNESS_TOLERANCE,
                        "batch={batch_size} output_dim={output_dim} max_diff={max_diff}"
                    );
                    Some(measure_gpu_us(&device, iterations, || {
                        gemv(&input, &weight, None)
                    })?)
                } else {
                    None
                };
                let gemm_us = measure_gpu_us(&device, iterations, || input.matmul(&weight_t))?;
                let (gemv, fastest) = match gemv_us {
                    Some(gemv_us) => (
                        format!("{gemv_us:.3}"),
                        if gemv_us < gemm_us { "gemv" } else { "gemm" },
                    ),
                    None => ("unsupported".to_string(), "gemm"),
                };
                let selected = if should_use_gemv_shape(
                    batch_size,
                    output_dim,
                    BENCH_INPUT_DIM,
                    true,
                    gemv_device_info(device.as_cuda_device()?),
                ) {
                    "gemv"
                } else {
                    "gemm"
                };
                println!(
                    "{batch_size},{output_dim},{BENCH_INPUT_DIM},{gemv},{gemm_us:.3},{fastest},{selected}"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "reports the CUDA graph crossover for cold GDN gate projection weights"]
    fn benchmark_bf16_gdn_gate_projection_cuda_graph_crossover() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let iterations = benchmark_iterations();
        let weights = (0..GDN_GATE_BENCH_LAYERS)
            .map(|_| Tensor::ones((GDN_GATE_OUTPUT_DIM, BENCH_INPUT_DIM), DType::BF16, &device))
            .collect::<Result<Vec<_>>>()?;
        device.synchronize()?;

        println!("batch,gemv_us_per_projection,gemm_us_per_projection,fastest");
        let batch_size = benchmark_batch_size();
        let input = Tensor::ones((batch_size, 1, BENCH_INPUT_DIM), DType::BF16, &device)?;
        let gemv_us = measure_cuda_graph_us(&device, iterations, || {
            weights
                .iter()
                .map(|weight| gemv(&input, weight, None))
                .collect::<Result<Vec<_>>>()
        })? / GDN_GATE_BENCH_LAYERS as f64;
        let gemm_us = measure_cuda_graph_us(&device, iterations, || {
            let input = input.reshape((batch_size, BENCH_INPUT_DIM))?;
            weights
                .iter()
                .map(|weight| input.matmul(&weight.t()?))
                .collect::<Result<Vec<_>>>()
        })? / GDN_GATE_BENCH_LAYERS as f64;
        let fastest = if gemv_us < gemm_us { "gemv" } else { "gemm" };
        println!("{batch_size},{gemv_us:.3},{gemm_us:.3},{fastest}");
        Ok(())
    }
}
