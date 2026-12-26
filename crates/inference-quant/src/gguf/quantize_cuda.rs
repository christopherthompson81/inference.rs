//! GGUF quantizers on the GPU (`kernels/cuda/gguf_quantize/*_instance_ggufq.cu`), writing the bytes the CPU ports in
//! `iq_quantize` write: every product, sum and fused multiply-add there is an explicit rounding intrinsic here.

use inference_tensor::cuda::cudarc::driver::CudaSlice;
use inference_tensor::{CudaDevice, DType, Result, Tensor};

use super::kernel::GgufType;
use crate::utils::slice_ptr;

const QK_K: usize = 256;
const BLOCK: usize = 32;
const IQ4_KS_ROW_HEADER: usize = 4;
const BLOCK_IQ4_KS: usize = QK_K / BLOCK + QK_K / 2;
const BLOCK_IQ4_KSS: usize = QK_K / 2;
const BLOCK_IQ4_XS: usize = 2 + 2 + QK_K / 64 + QK_K / 2;
const BLOCK_IQ4_NL: usize = 2 + BLOCK / 2;
const BLOCK_Q4_0: usize = 2 + BLOCK / 2;
const BLOCK_Q5_0: usize = 2 + 4 + BLOCK / 2;
const BLOCK_Q4_1: usize = 2 + 2 + BLOCK / 2;
const BLOCK_Q5_1: usize = 2 + 2 + 4 + BLOCK / 2;
const BLOCK_Q4_K: usize = 2 + 2 + 12 + QK_K / 2;
const BLOCK_Q5_K: usize = 2 + 2 + 12 + QK_K / 8 + QK_K / 2;
const BLOCK_Q2_K: usize = QK_K / 16 + QK_K / 4 + 4;
const BLOCK_Q3_K: usize = QK_K / 8 + QK_K / 4 + 12 + 2;
const QK_MXFP4: usize = 32;
const BLOCK_MXFP4: usize = 17;
const QK_NVFP4: usize = 64;
const BLOCK_NVFP4: usize = 36;
const QK_TQ: usize = 256;
const BLOCK_TQ1_0: usize = 54;
const BLOCK_TQ2_0: usize = 66;
const QK_PTQ1_0: usize = 128;
const BLOCK_PTQ1_0: usize = 28;
const BLOCK_IQ2_K: usize = 76;
const BLOCK_IQ2_KS: usize = 70;
const BLOCK_IQ2_KL: usize = 86;
const BLOCK_IQ3_K: usize = 110;
const BLOCK_IQ4_K: usize = 144;
const BLOCK_IQ5_K: usize = 176;
const BLOCK_IQ6_K: usize = 212;
const BLOCK_IQ5_KS: usize = 168;
const BLOCK_IQ2_XXS: usize = 66;
const BLOCK_IQ2_XS: usize = 74;
const BLOCK_IQ2_S: usize = 82;
const BLOCK_IQ3_XXS: usize = 98;
const BLOCK_IQ3_S: usize = 110;
const BLOCK_IQ1_S: usize = 50;
const BLOCK_IQ1_M: usize = 56;
const BLOCK_IQ1_KT: usize = 56;
const BLOCK_IQ2_KT: usize = 68;
const BLOCK_IQ3_KT: usize = 100;
const BLOCK_IQ4_KT: usize = 128;
const F16_ROW_HEADER: usize = 2;
const BLOCK_IQ3_KS: usize = 102;
const BLOCK_Q6K: usize = 210;
const Q6K_SUB: usize = 16;
const Q8_0_BLOCK: usize = 32;
const BLOCK_Q8_0: usize = 34;
const GGML_F32: u32 = 0;
const GGML_F16: u32 = 1;
const GGML_BF16: u32 = 30;

inference_tensor::kernel_library! {
    library = "inferencequant_ggufq";
    path = option_env!("INFERENCE_KERNEL_LIB_INFERENCEQUANT_GGUFQ").unwrap_or("");
    id = option_env!("INFERENCE_KERNEL_ID_INFERENCEQUANT_GGUFQ").unwrap_or("");
    unsafe extern "C" {
        /// `rows` rows of `cols` values of ggml type `dtype` (f32, f16 or bf16; `x` holds them as f32) to IQ4_KS
        /// rows in `out`, `imatrix` holding `cols` importances per `rows_per_imatrix` rows, or null. Scratch:
        /// `weights` and `terms` hold `rows * cols` floats, `scales` and `shifted` one entry per 32 values, `row_d`
        /// one per row. Returns 0, or a CUDA error code.
        fn launch_iq4_ks_quantize(
            source: *const u8,
            dtype: i32,
            x: *mut f32,
            imatrix: *const f32,
            rows_per_imatrix: i64,
            rows: i64,
            cols: i32,
            weights: *mut f32,
            terms: *mut f32,
            scales: *mut f32,
            shifted: *mut u8,
            row_d: *mut f32,
            out: *mut u8,
            stream: inference_tensor::cuda::cudarc::driver::sys::CUstream,
        ) -> i32;

        /// As `launch_iq4_ks_quantize`, for IQ4_KSS (`terms` its per-value levels; `shifted` unused).
        fn launch_iq4_kss_quantize(
            source: *const u8,
            dtype: i32,
            x: *mut f32,
            imatrix: *const f32,
            rows_per_imatrix: i64,
            rows: i64,
            cols: i32,
            weights: *mut f32,
            terms: *mut f32,
            scales: *mut f32,
            shifted: *mut u8,
            row_d: *mut f32,
            out: *mut u8,
            stream: inference_tensor::cuda::cudarc::driver::sys::CUstream,
        ) -> i32;

        /// As `launch_iq4_ks_quantize`, for Q4_K and Q5_K (`weights` and `terms` scratch).
        fn launch_q4_k_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32, rows_per_imatrix: i64,
            rows: i64, cols: i32, weights: *mut f32, terms: *mut f32, scales: *mut f32, shifted: *mut u8,
            row_d: *mut f32, out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_q5_k_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32, rows_per_imatrix: i64,
            rows: i64, cols: i32, weights: *mut f32, terms: *mut f32, scales: *mut f32, shifted: *mut u8,
            row_d: *mut f32, out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_q2_k_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32, rows_per_imatrix: i64,
            rows: i64, cols: i32, weights: *mut f32, terms: *mut f32, scales: *mut f32, shifted: *mut u8,
            row_d: *mut f32, out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_q3_k_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32, rows_per_imatrix: i64,
            rows: i64, cols: i32, weights: *mut f32, terms: *mut f32, scales: *mut f32, shifted: *mut u8,
            row_d: *mut f32, out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_mxfp4_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32, rows_per_imatrix: i64,
            rows: i64, cols: i32, weights: *mut f32, terms: *mut f32, scales: *mut f32, shifted: *mut u8,
            row_d: *mut f32, out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_nvfp4_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32, rows_per_imatrix: i64,
            rows: i64, cols: i32, weights: *mut f32, terms: *mut f32, scales: *mut f32, shifted: *mut u8,
            row_d: *mut f32, out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_tq1_0_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32, rows_per_imatrix: i64,
            rows: i64, cols: i32, weights: *mut f32, terms: *mut f32, scales: *mut f32, shifted: *mut u8,
            row_d: *mut f32, out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_ptq1_0_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32, rows_per_imatrix: i64,
            rows: i64, cols: i32, weights: *mut f32, terms: *mut f32, scales: *mut f32, shifted: *mut u8,
            row_d: *mut f32, out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_tq2_0_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32, rows_per_imatrix: i64,
            rows: i64, cols: i32, weights: *mut f32, terms: *mut f32, scales: *mut f32, shifted: *mut u8,
            row_d: *mut f32, out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_q8_0_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32, rows_per_imatrix: i64,
            rows: i64, cols: i32, weights: *mut f32, terms: *mut f32, scales: *mut f32, shifted: *mut u8,
            row_d: *mut f32, out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq2_k_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32, rows_per_imatrix: i64,
            rows: i64, cols: i32, weights: *mut f32, terms: *mut f32, scales: *mut f32, shifted: *mut u8,
            row_d: *mut f32, out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq2_ks_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32, rows_per_imatrix: i64,
            rows: i64, cols: i32, weights: *mut f32, terms: *mut f32, scales: *mut f32, shifted: *mut u8,
            row_d: *mut f32, out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq2_kl_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32, rows_per_imatrix: i64,
            rows: i64, cols: i32, weights: *mut f32, terms: *mut f32, scales: *mut f32, shifted: *mut u8,
            row_d: *mut f32, out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq3_k_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32, rows_per_imatrix: i64,
            rows: i64, cols: i32, weights: *mut f32, terms: *mut f32, scales: *mut f32, shifted: *mut u8,
            row_d: *mut f32, out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq4_k_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32, rows_per_imatrix: i64,
            rows: i64, cols: i32, weights: *mut f32, terms: *mut f32, scales: *mut f32, shifted: *mut u8,
            row_d: *mut f32, out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq5_k_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32, rows_per_imatrix: i64,
            rows: i64, cols: i32, weights: *mut f32, terms: *mut f32, scales: *mut f32, shifted: *mut u8,
            row_d: *mut f32, out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq6_k_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32, rows_per_imatrix: i64,
            rows: i64, cols: i32, weights: *mut f32, terms: *mut f32, scales: *mut f32, shifted: *mut u8,
            row_d: *mut f32, out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq5_ks_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32, rows_per_imatrix: i64,
            rows: i64, cols: i32, weights: *mut f32, terms: *mut f32, scales: *mut f32, shifted: *mut u8,
            row_d: *mut f32, out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq2_xxs_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32,
            rows_per_imatrix: i64, rows: i64, cols: i32, g: *const i8, map: *const i32, neighbours: *const u16,
            out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq2_xs_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32,
            rows_per_imatrix: i64, rows: i64, cols: i32, g: *const i8, map: *const i32, neighbours: *const u16,
            iq2xs_dequant: *const u8, ksigns: *const u8, out: *mut u8,
            stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq2_s_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32,
            rows_per_imatrix: i64, rows: i64, cols: i32, g: *const i8, map: *const i32, neighbours: *const u16,
            out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq3_xxs_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32,
            rows_per_imatrix: i64, rows: i64, cols: i32, g: *const i8, map: *const i32, neighbours: *const u16,
            out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq3_s_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32,
            rows_per_imatrix: i64, rows: i64, cols: i32, g: *const i8, map: *const i32, neighbours: *const u16,
            out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq1_s_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32,
            rows_per_imatrix: i64, rows: i64, cols: i32, g: *const i8, map: *const i32, neighbours: *const u16,
            out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq1_m_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32,
            rows_per_imatrix: i64, rows: i64, cols: i32, g: *const i8, map: *const i32, neighbours: *const u16,
            out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq1_kt_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32,
            rows_per_imatrix: i64, rows: i64, cols: i32, values: *const f32, mid: *const f32,
            in_cluster: *const u32, c_values: *const f32, cluster_off: *const u32, cluster_len: *const u32,
            ncodes: u32, weights: *mut f32, scales: *mut f32, idx_buf: *mut u32, out: *mut u8,
            stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq2_kt_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32,
            rows_per_imatrix: i64, rows: i64, cols: i32, values: *const f32, mid: *const f32,
            in_cluster: *const u32, c_values: *const f32, cluster_off: *const u32, cluster_len: *const u32,
            ncodes: u32, weights: *mut f32, scales: *mut f32, idx_buf: *mut u32, out: *mut u8,
            stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq3_kt_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32,
            rows_per_imatrix: i64, rows: i64, cols: i32, values: *const f32, mid: *const f32,
            in_cluster: *const u32, c_values: *const f32, cluster_off: *const u32, cluster_len: *const u32,
            ncodes: u32, weights: *mut f32, scales: *mut f32, qtmp_buf: *mut f32, out: *mut u8,
            stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq4_kt_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32,
            rows_per_imatrix: i64, rows: i64, cols: i32, v1: *const f32, ic1: *const u32, cv1: *const f32,
            off1: *const u32, v2: *const f32, ic2: *const u32, cv2: *const f32, off2: *const u32,
            weights: *mut f32, scales: *mut f32, bank_buf: *mut u32, idx_buf: *mut u32, out: *mut u8,
            stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        /// As `launch_iq4_nl_quantize`, for Q4_0, Q5_0, Q4_1 and Q5_1 (`row_d` holds each row's sigma2).
        fn launch_q4_1_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32, rows_per_imatrix: i64,
            rows: i64, cols: i32, weights: *mut f32, terms: *mut f32, scales: *mut f32, shifted: *mut u8,
            row_d: *mut f32, out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_q5_1_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32, rows_per_imatrix: i64,
            rows: i64, cols: i32, weights: *mut f32, terms: *mut f32, scales: *mut f32, shifted: *mut u8,
            row_d: *mut f32, out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_q4_0_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32, rows_per_imatrix: i64,
            rows: i64, cols: i32, weights: *mut f32, terms: *mut f32, scales: *mut f32, shifted: *mut u8,
            row_d: *mut f32, out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_q5_0_quantize(source: *const u8, dtype: i32, x: *mut f32, imatrix: *const f32, rows_per_imatrix: i64,
            rows: i64, cols: i32, weights: *mut f32, terms: *mut f32, scales: *mut f32, shifted: *mut u8,
            row_d: *mut f32, out: *mut u8, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;

        /// As `launch_iq4_ks_quantize`, for IQ4_NL (rows of whole 32-value blocks; only `x` and `out` are used).
        fn launch_iq4_nl_quantize(
            source: *const u8,
            dtype: i32,
            x: *mut f32,
            imatrix: *const f32,
            rows_per_imatrix: i64,
            rows: i64,
            cols: i32,
            weights: *mut f32,
            terms: *mut f32,
            scales: *mut f32,
            shifted: *mut u8,
            row_d: *mut f32,
            out: *mut u8,
            stream: inference_tensor::cuda::cudarc::driver::sys::CUstream,
        ) -> i32;

        /// As `launch_iq4_ks_quantize`, for IQ4_XS (no row scale; only `x`, `scales` and `out` are used).
        fn launch_iq4_xs_quantize(
            source: *const u8,
            dtype: i32,
            x: *mut f32,
            imatrix: *const f32,
            rows_per_imatrix: i64,
            rows: i64,
            cols: i32,
            weights: *mut f32,
            terms: *mut f32,
            scales: *mut f32,
            shifted: *mut u8,
            row_d: *mut f32,
            out: *mut u8,
            stream: inference_tensor::cuda::cudarc::driver::sys::CUstream,
        ) -> i32;

        /// As `launch_iq4_ks_quantize`, for IQ3_KS (an f16 row scale; `terms` its per-value levels).
        fn launch_iq3_ks_quantize(
            source: *const u8,
            dtype: i32,
            x: *mut f32,
            imatrix: *const f32,
            rows_per_imatrix: i64,
            rows: i64,
            cols: i32,
            weights: *mut f32,
            terms: *mut f32,
            scales: *mut f32,
            shifted: *mut u8,
            row_d: *mut f32,
            out: *mut u8,
            stream: inference_tensor::cuda::cudarc::driver::sys::CUstream,
        ) -> i32;

        /// GPTQ's first pass: each row's scale (`row_d`) of a row-scaled type from `rows` rows of `cols` f32 on the
        /// device, `importance` their `cols` weights; `weights`, `scales` and `shifted` scratch as above.
        fn launch_iq4_ks_row_scale(x: *const f32, importance: *const f32, rows: i64, rows_per_importance: i64, cols: i32, weights: *mut f32,
            scales: *mut f32, shifted: *mut u8, row_d: *mut f32,
            stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq4_kss_row_scale(x: *const f32, importance: *const f32, rows: i64, rows_per_importance: i64, cols: i32, weights: *mut f32,
            scales: *mut f32, shifted: *mut u8, row_d: *mut f32,
            stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq3_ks_row_scale(x: *const f32, importance: *const f32, rows: i64, rows_per_importance: i64, cols: i32, weights: *mut f32,
            scales: *mut f32, shifted: *mut u8, row_d: *mut f32,
            stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq2_ks_row_scale(x: *const f32, importance: *const f32, rows: i64, rows_per_importance: i64, cols: i32, weights: *mut f32,
            scales: *mut f32, shifted: *mut u8, row_d: *mut f32,
            stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq2_kl_row_scale(x: *const f32, importance: *const f32, rows: i64, rows_per_importance: i64, cols: i32, weights: *mut f32,
            scales: *mut f32, shifted: *mut u8, row_d: *mut f32,
            stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq5_ks_row_scale(x: *const f32, importance: *const f32, rows: i64, rows_per_importance: i64, cols: i32, weights: *mut f32,
            scales: *mut f32, shifted: *mut u8, row_d: *mut f32,
            stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;

        /// One super-block (`x`: rows of 256 f32) encoded against the fixed `row_d`: `out` a row of the header's width
        /// then the super-block's bytes each, `levels` each value's level, `sums` (2 a row) continued in the CPU's order.
        fn launch_iq4_ks_super_fixed(x: *const f32, importance: *const f32, rows: i64, rows_per_importance: i64, row_d: *const f32,
            weights: *mut f32, scales: *mut f32, shifted: *mut u8, out: *mut u8, terms: *mut f32, levels: *mut f32,
            sums: *mut f32, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq4_kss_super_fixed(x: *const f32, importance: *const f32, rows: i64, rows_per_importance: i64, row_d: *const f32,
            weights: *mut f32, scales: *mut f32, shifted: *mut u8, out: *mut u8, terms: *mut f32, levels: *mut f32,
            sums: *mut f32, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq3_ks_super_fixed(x: *const f32, importance: *const f32, rows: i64, rows_per_importance: i64, row_d: *const f32,
            weights: *mut f32, scales: *mut f32, shifted: *mut u8, out: *mut u8, terms: *mut f32, levels: *mut f32,
            sums: *mut f32, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq2_ks_super_fixed(x: *const f32, importance: *const f32, rows: i64, rows_per_importance: i64, row_d: *const f32,
            weights: *mut f32, scales: *mut f32, shifted: *mut u8, out: *mut u8, terms: *mut f32, levels: *mut f32,
            sums: *mut f32, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq2_kl_super_fixed(x: *const f32, importance: *const f32, rows: i64, rows_per_importance: i64, row_d: *const f32,
            weights: *mut f32, scales: *mut f32, shifted: *mut u8, out: *mut u8, terms: *mut f32, levels: *mut f32,
            sums: *mut f32, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        fn launch_iq5_ks_super_fixed(x: *const f32, importance: *const f32, rows: i64, rows_per_importance: i64, row_d: *const f32,
            weights: *mut f32, scales: *mut f32, shifted: *mut u8, out: *mut u8, terms: *mut f32, levels: *mut f32,
            sums: *mut f32, stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;

        /// `rows` rows of `cols` f32 (a multiple of 256) as Q6_K into `out`, each `rows_per_importance` rows weighed by
        /// the next `cols` of `importance`, the decoded values into `decoded`; `ls` (a byte a value) and `scales` (a
        /// float per 16) scratch.
        fn launch_q6_k_encode(x: *const f32, importance: *const f32, rows: i64, rows_per_importance: i64, cols: i32,
            ls: *mut i8, scales: *mut f32, out: *mut u8, decoded: *mut f32,
            stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        /// As `launch_q6_k_encode`, for Q8_0 (`cols` a multiple of 32; no importance).
        fn launch_q8_0_encode(x: *const f32, rows: i64, cols: i32, out: *mut u8, decoded: *mut f32,
            stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        /// As `launch_q6_k_encode`, for IQ4_NL (`cols` a multiple of 32).
        fn launch_iq4_nl_encode(x: *const f32, importance: *const f32, rows: i64, rows_per_importance: i64,
            cols: i32, out: *mut u8, decoded: *mut f32,
            stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        /// As `launch_q6_k_encode`, for IQ4_XS (`cols` a multiple of 256; `scales` a float per 32).
        fn launch_iq4_xs_encode(x: *const f32, importance: *const f32, rows: i64, rows_per_importance: i64,
            cols: i32, scales: *mut f32, out: *mut u8, decoded: *mut f32,
            stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        /// As `launch_q8_0_encode`, for MXFP4 (`cols` a multiple of 32; no importance).
        fn launch_mxfp4_encode(x: *const f32, rows: i64, cols: i32, out: *mut u8, decoded: *mut f32,
            stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        /// As `launch_q8_0_encode`, for NVFP4 (`cols` a multiple of 64; no importance).
        fn launch_nvfp4_encode(x: *const f32, rows: i64, cols: i32, out: *mut u8, decoded: *mut f32,
            stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
        /// Pairwise-packed MXFP4 matching `MXFP4Layer::quantize` (`cols` a multiple of 32).
        fn launch_mxfp4_layer_quantize(x: *const f32, rows: i64, cols: i32, packed: *mut u8, scales: *mut u8,
            stream: inference_tensor::cuda::cudarc::driver::sys::CUstream) -> i32;
    }
}

type Launch = unsafe extern "C" fn(
    *const u8,
    i32,
    *mut f32,
    *const f32,
    i64,
    i64,
    i32,
    *mut f32,
    *mut f32,
    *mut f32,
    *mut u8,
    *mut f32,
    *mut u8,
    inference_tensor::cuda::cudarc::driver::sys::CUstream,
) -> i32;

// a type's launcher, the bytes a row of `cols` takes and the block its rows are whole ones of
fn kernels(ty: GgufType, cols: usize) -> Option<(Launch, usize, usize)> {
    Some(match ty {
        GgufType::Iq4Ks => (
            launch_iq4_ks_quantize as Launch,
            IQ4_KS_ROW_HEADER + cols / QK_K * BLOCK_IQ4_KS,
            QK_K,
        ),
        GgufType::Iq4Kss => (
            launch_iq4_kss_quantize,
            IQ4_KS_ROW_HEADER + cols / QK_K * BLOCK_IQ4_KSS,
            QK_K,
        ),
        GgufType::Iq4Xs => (launch_iq4_xs_quantize, cols / QK_K * BLOCK_IQ4_XS, QK_K),
        GgufType::Iq4Nl => (launch_iq4_nl_quantize, cols / BLOCK * BLOCK_IQ4_NL, BLOCK),
        GgufType::Q4_0 => (launch_q4_0_quantize, cols / BLOCK * BLOCK_Q4_0, BLOCK),
        GgufType::Q5_0 => (launch_q5_0_quantize, cols / BLOCK * BLOCK_Q5_0, BLOCK),
        GgufType::Q4_1 => (launch_q4_1_quantize, cols / BLOCK * BLOCK_Q4_1, BLOCK),
        GgufType::Q5_1 => (launch_q5_1_quantize, cols / BLOCK * BLOCK_Q5_1, BLOCK),
        GgufType::Q4K => (launch_q4_k_quantize, cols / QK_K * BLOCK_Q4_K, QK_K),
        GgufType::Q5K => (launch_q5_k_quantize, cols / QK_K * BLOCK_Q5_K, QK_K),
        GgufType::Q2K => (launch_q2_k_quantize, cols / QK_K * BLOCK_Q2_K, QK_K),
        GgufType::Q3K => (launch_q3_k_quantize, cols / QK_K * BLOCK_Q3_K, QK_K),
        GgufType::Mxfp4 => (
            launch_mxfp4_quantize,
            cols / QK_MXFP4 * BLOCK_MXFP4,
            QK_MXFP4,
        ),
        GgufType::Nvfp4 => (
            launch_nvfp4_quantize,
            cols / QK_NVFP4 * BLOCK_NVFP4,
            QK_NVFP4,
        ),
        GgufType::Tq1_0 => (launch_tq1_0_quantize, cols / QK_TQ * BLOCK_TQ1_0, QK_TQ),
        GgufType::Ptq1_0 => (
            launch_ptq1_0_quantize,
            cols / QK_PTQ1_0 * BLOCK_PTQ1_0,
            QK_PTQ1_0,
        ),
        GgufType::Tq2_0 => (launch_tq2_0_quantize, cols / QK_TQ * BLOCK_TQ2_0, QK_TQ),
        GgufType::Q8_0 => (
            launch_q8_0_quantize,
            cols / Q8_0_BLOCK * BLOCK_Q8_0,
            Q8_0_BLOCK,
        ),
        GgufType::Iq3Ks => (
            launch_iq3_ks_quantize,
            F16_ROW_HEADER + cols / QK_K * BLOCK_IQ3_KS,
            QK_K,
        ),
        GgufType::Iq2K => (launch_iq2_k_quantize, cols / QK_K * BLOCK_IQ2_K, QK_K),
        GgufType::Iq2Ks => (
            launch_iq2_ks_quantize,
            F16_ROW_HEADER + cols / QK_K * BLOCK_IQ2_KS,
            QK_K,
        ),
        GgufType::Iq2Kl => (
            launch_iq2_kl_quantize,
            F16_ROW_HEADER + cols / QK_K * BLOCK_IQ2_KL,
            QK_K,
        ),
        GgufType::Iq3K => (launch_iq3_k_quantize, cols / QK_K * BLOCK_IQ3_K, QK_K),
        GgufType::Iq4K => (launch_iq4_k_quantize, cols / QK_K * BLOCK_IQ4_K, QK_K),
        GgufType::Iq5K => (launch_iq5_k_quantize, cols / QK_K * BLOCK_IQ5_K, QK_K),
        GgufType::Iq6K => (launch_iq6_k_quantize, cols / QK_K * BLOCK_IQ6_K, QK_K),
        GgufType::Iq5Ks => (
            launch_iq5_ks_quantize,
            IQ4_KS_ROW_HEADER + cols / QK_K * BLOCK_IQ5_KS,
            QK_K,
        ),
        _ => return None,
    })
}

type RowScaleLaunch = unsafe extern "C" fn(
    *const f32,
    *const f32,
    i64,
    i64,
    i32,
    *mut f32,
    *mut f32,
    *mut u8,
    *mut f32,
    inference_tensor::cuda::cudarc::driver::sys::CUstream,
) -> i32;
type SuperFixedLaunch = unsafe extern "C" fn(
    *const f32,
    *const f32,
    i64,
    i64,
    *const f32,
    *mut f32,
    *mut f32,
    *mut u8,
    *mut u8,
    *mut f32,
    *mut f32,
    *mut f32,
    inference_tensor::cuda::cudarc::driver::sys::CUstream,
) -> i32;

// a row-scaled type's GPTQ launchers and its header and super-block widths
fn fixed_kernels(ty: GgufType) -> Option<(RowScaleLaunch, SuperFixedLaunch, usize, usize)> {
    match ty {
        GgufType::Iq4Ks => Some((
            launch_iq4_ks_row_scale,
            launch_iq4_ks_super_fixed,
            IQ4_KS_ROW_HEADER,
            BLOCK_IQ4_KS,
        )),
        GgufType::Iq4Kss => Some((
            launch_iq4_kss_row_scale,
            launch_iq4_kss_super_fixed,
            IQ4_KS_ROW_HEADER,
            BLOCK_IQ4_KSS,
        )),
        GgufType::Iq3Ks => Some((
            launch_iq3_ks_row_scale,
            launch_iq3_ks_super_fixed,
            F16_ROW_HEADER,
            BLOCK_IQ3_KS,
        )),
        GgufType::Iq2Ks => Some((
            launch_iq2_ks_row_scale,
            launch_iq2_ks_super_fixed,
            F16_ROW_HEADER,
            BLOCK_IQ2_KS,
        )),
        GgufType::Iq2Kl => Some((
            launch_iq2_kl_row_scale,
            launch_iq2_kl_super_fixed,
            F16_ROW_HEADER,
            BLOCK_IQ2_KL,
        )),
        GgufType::Iq5Ks => Some((
            launch_iq5_ks_row_scale,
            launch_iq5_ks_super_fixed,
            IQ4_KS_ROW_HEADER,
            BLOCK_IQ5_KS,
        )),
        _ => None,
    }
}

/// Whether GPTQ's row-scaled steps ([`row_scales`], [`super_block_fixed`]) run on the GPU for `ty`.
pub fn fixed_supported(ty: GgufType) -> bool {
    fixed_kernels(ty).is_some()
}

// a device tensor's f32 pointer: the tensor outlives each launch here, on its own stream
fn tensor_ptr(t: &Tensor) -> Result<u64> {
    let (st, layout) = t.storage_and_layout();
    let inference_tensor::Storage::Cuda(c) = &*st else {
        inference_tensor::bail!("a GPU quantizer's input lives on CUDA");
    };
    Ok(slice_ptr(c.as_cuda_slice::<f32>()?, layout.start_offset()).0)
}

/// Each row's scale for `ty` from an ordinary first pass over `x` (rows of `cols` f32 on `dev`), each
/// `rows_per_importance` rows weighed by the next `cols` of `importance` (an expert stack's experts in one call): the
/// row scale GPTQ encodes every super-block against.
pub fn row_scales(
    dev: &CudaDevice,
    ty: GgufType,
    x: &Tensor,
    importance: &[f32],
    rows_per_importance: usize,
) -> Result<Tensor> {
    let Some((launch, ..)) = fixed_kernels(ty) else {
        inference_tensor::bail!("{ty:?} has no GPU row scale");
    };
    ensure_loaded().map_err(inference_tensor::Error::msg)?;
    let x = x.to_dtype(DType::F32)?.contiguous()?;
    let (rows, cols) = x.dims2()?;
    let w = dev.clone_htod(importance)?;
    // SAFETY: each scratch buffer is written by one kernel before a later one reads it
    let weights = unsafe { dev.alloc::<f32>(rows * cols)? };
    // SAFETY: as above
    let scales = unsafe { dev.alloc::<f32>(rows * cols / BLOCK)? };
    // SAFETY: as above
    let shifted = unsafe { dev.alloc::<u8>(rows * cols / BLOCK)? };
    // SAFETY: the row-scale kernel writes every row's
    let row_d = unsafe { dev.alloc::<f32>(rows)? };
    {
        let xp = tensor_ptr(&x)?;
        let (wp, _w) = slice_ptr(&w, 0);
        let (gp, _g) = slice_ptr(&weights, 0);
        let (sp, _s) = slice_ptr(&scales, 0);
        let (fp, _f) = slice_ptr(&shifted, 0);
        let (dp, _d) = slice_ptr(&row_d, 0);
        // SAFETY: live device buffers sized as the kernels index them, on this device's stream
        let status = unsafe {
            launch(
                xp as *const f32,
                wp as *const f32,
                rows as i64,
                rows_per_importance as i64,
                cols as i32,
                gp as *mut f32,
                sp as *mut f32,
                fp as *mut u8,
                dp as *mut f32,
                dev.cuda_stream().cu_stream(),
            )
        };
        if status != 0 {
            inference_tensor::bail!(
                "the {ty:?} row-scale kernels failed to launch (CUDA error {status})"
            );
        }
    }
    Ok(Tensor::from((
        inference_tensor::Storage::Cuda(inference_tensor::CudaStorage::wrap_cuda_slice(
            row_d,
            dev.clone(),
        )),
        inference_tensor::Shape::from(rows),
    )))
}

/// One super-block of each row (`x`: rows of 256 f32 on `dev`, each `rows_per_importance` rows weighed by the next 256
/// of `importance`) as `ty` against the fixed `row_d`: each row's super-block bytes, left on the device, and each value's
/// level (the value decodes to `row_d * level`); `sums` (f32, 2 a row) carries
/// each row's fit on for the refit of its scale.
pub fn super_block_fixed(
    dev: &CudaDevice,
    ty: GgufType,
    x: &Tensor,
    importance: &[f32],
    rows_per_importance: usize,
    row_d: &Tensor,
    sums: &mut CudaSlice<f32>,
) -> Result<(Tensor, Tensor)> {
    let Some((_, launch, header, super_bytes)) = fixed_kernels(ty) else {
        inference_tensor::bail!("{ty:?} has no GPU super-block encoder");
    };
    ensure_loaded().map_err(inference_tensor::Error::msg)?;
    let x = x.to_dtype(DType::F32)?.contiguous()?;
    let (rows, cols) = x.dims2()?;
    if cols != QK_K || importance.len() * rows_per_importance != QK_K * rows {
        inference_tensor::bail!("a super-block is {QK_K} values, not {cols}");
    }
    let row_d = row_d.contiguous()?;
    let w = dev.clone_htod(importance)?;
    // SAFETY: each scratch buffer is written by one kernel before a later one reads it
    let weights = unsafe { dev.alloc::<f32>(rows * QK_K)? };
    // SAFETY: as above
    let terms = unsafe { dev.alloc::<f32>(rows * QK_K)? };
    // SAFETY: as above
    let scales = unsafe { dev.alloc::<f32>(rows * QK_K / BLOCK)? };
    // SAFETY: as above
    let shifted = unsafe { dev.alloc::<u8>(rows * QK_K / BLOCK)? };
    // SAFETY: the encoders write each row's super-block (the header's width before it is left as is)
    let out = dev.alloc_zeros::<u8>(rows * (header + super_bytes))?;
    // SAFETY: the encoders write every level
    let levels = unsafe { dev.alloc::<f32>(rows * QK_K)? };
    {
        let xp = tensor_ptr(&x)?;
        let rp = tensor_ptr(&row_d)?;
        let (wp, _w) = slice_ptr(&w, 0);
        let (gp, _g) = slice_ptr(&weights, 0);
        let (tp, _t) = slice_ptr(&terms, 0);
        let (sp, _s) = slice_ptr(&scales, 0);
        let (fp, _f) = slice_ptr(&shifted, 0);
        let (op, _o) = slice_ptr(&out, 0);
        let (lp, _l) = slice_ptr(&levels, 0);
        let (mp, _m) = slice_ptr(&*sums, 0);
        // SAFETY: live device buffers sized as the kernels index them, on this device's stream
        let status = unsafe {
            launch(
                xp as *const f32,
                wp as *const f32,
                rows as i64,
                rows_per_importance as i64,
                rp as *const f32,
                gp as *mut f32,
                sp as *mut f32,
                fp as *mut u8,
                op as *mut u8,
                tp as *mut f32,
                lp as *mut f32,
                mp as *mut f32,
                dev.cuda_stream().cu_stream(),
            )
        };
        if status != 0 {
            inference_tensor::bail!(
                "the {ty:?} super-block kernels failed to launch (CUDA error {status})"
            );
        }
    }
    let bytes = Tensor::from((
        inference_tensor::Storage::Cuda(inference_tensor::CudaStorage::wrap_cuda_slice(
            out,
            dev.clone(),
        )),
        inference_tensor::Shape::from((rows, header + super_bytes)),
    ))
    .narrow(1, header, super_bytes)?;
    let levels = Tensor::from((
        inference_tensor::Storage::Cuda(inference_tensor::CudaStorage::wrap_cuda_slice(
            levels,
            dev.clone(),
        )),
        inference_tensor::Shape::from((rows, QK_K)),
    ));
    Ok((bytes, levels))
}

/// Whether [`encode_blocks`] writes `ty` (with an importance where it takes one) on the GPU.
pub fn blocks_supported(ty: GgufType) -> bool {
    matches!(
        ty,
        GgufType::Q6K
            | GgufType::Q8_0
            | GgufType::Iq4Nl
            | GgufType::Iq4Xs
            | GgufType::Mxfp4
            | GgufType::Nvfp4
    ) || row_block_type(ty).is_some()
        || raw_block_type(ty)
}

// a type whose GPU quantizer writes each super-block alone and whose blocks the host decodes
fn raw_block_type(ty: GgufType) -> bool {
    matches!(
        ty,
        GgufType::Iq2K
            | GgufType::Iq3K
            | GgufType::Iq4K
            | GgufType::Iq5K
            | GgufType::Iq6K
            | GgufType::Iq2Xxs
            | GgufType::Iq2Xs
            | GgufType::Iq2S
            | GgufType::Iq3Xxs
            | GgufType::Iq3S
            | GgufType::Iq1S
            | GgufType::Iq1M
    )
}

// a type whose row quantizer encodes each block alone (no row header), with the Candle type that decodes it
fn row_block_type(ty: GgufType) -> Option<inference_tensor::quantized::GgmlDType> {
    use inference_tensor::quantized::GgmlDType;
    Some(match ty {
        GgufType::Q4_0 => GgmlDType::Q4_0,
        GgufType::Q5_0 => GgmlDType::Q5_0,
        GgufType::Q4_1 => GgmlDType::Q4_1,
        GgufType::Q5_1 => GgmlDType::Q5_1,
        GgufType::Q2K => GgmlDType::Q2K,
        GgufType::Q3K => GgmlDType::Q3K,
        GgufType::Q4K => GgmlDType::Q4K,
        GgufType::Q5K => GgmlDType::Q5K,
        _ => return None,
    })
}

/// `x` (rows of `cols` f32 on `dev`) as `ty`'s blocks, the bytes the CPU's `quantize_blocks` writes, each
/// `rows_per_importance` rows weighed by the next `cols` of `importance` (Q6_K; Q8_0 takes none), with the values they
/// decode to (as the CPU decodes them), left on the device.
pub fn encode_blocks(
    dev: &CudaDevice,
    ty: GgufType,
    x: &Tensor,
    importance: Option<&[f32]>,
    rows_per_importance: usize,
) -> Result<(Vec<u8>, Tensor)> {
    let (bytes, decoded) = encode_blocks_on(dev, ty, x, importance, rows_per_importance)?;
    Ok((bytes.flatten_all()?.to_vec1::<u8>()?, decoded))
}

/// As [`encode_blocks`], the bytes left on the device as u8 `(rows, row bytes)`.
pub fn encode_blocks_on(
    dev: &CudaDevice,
    ty: GgufType,
    x: &Tensor,
    importance: Option<&[f32]>,
    rows_per_importance: usize,
) -> Result<(Tensor, Tensor)> {
    ensure_loaded().map_err(inference_tensor::Error::msg)?;
    let x = x.to_dtype(DType::F32)?.contiguous()?;
    let (rows, cols) = x.dims2()?;
    if let Some(ggml) = row_block_type(ty) {
        return encode_row_blocks(dev, ty, ggml, &x, importance, rows_per_importance);
    }
    if raw_block_type(ty) {
        return encode_raw_blocks(dev, ty, &x, importance, rows_per_importance);
    }
    let (block, block_bytes) = match ty {
        GgufType::Q6K => (QK_K, BLOCK_Q6K),
        GgufType::Q8_0 => (Q8_0_BLOCK, BLOCK_Q8_0),
        GgufType::Iq4Nl => (BLOCK, BLOCK_IQ4_NL),
        GgufType::Iq4Xs => (QK_K, BLOCK_IQ4_XS),
        GgufType::Mxfp4 => (QK_MXFP4, BLOCK_MXFP4),
        GgufType::Nvfp4 => (QK_NVFP4, BLOCK_NVFP4),
        _ => inference_tensor::bail!("{ty:?} has no GPU block encoder"),
    };
    if !cols.is_multiple_of(block)
        || importance.is_some_and(|w| {
            rows_per_importance == 0 || w.len() != rows.div_ceil(rows_per_importance) * cols
        })
    {
        inference_tensor::bail!(
            "{ty:?}: rows of {cols} with an importance of {:?}",
            importance.map(<[f32]>::len)
        );
    }
    // SAFETY: the encoders write every byte and every decoded value
    let out = unsafe { dev.alloc::<u8>(rows * cols / block * block_bytes)? };
    // SAFETY: as above
    let decoded = unsafe { dev.alloc::<f32>(rows * cols)? };
    {
        let xp = tensor_ptr(&x)?;
        let (op, _o) = slice_ptr(&out, 0);
        let (dp, _d) = slice_ptr(&decoded, 0);
        let stream = dev.cuda_stream().cu_stream();
        // SAFETY: live device buffers sized as the kernels index them, on this device's stream
        let status = match ty {
            GgufType::Q6K => {
                let w = importance.map(|w| dev.clone_htod(w)).transpose()?;
                // SAFETY: the search kernel writes each before the super-block kernel reads it
                let ls = unsafe { dev.alloc::<i8>(rows * cols)? };
                // SAFETY: as above
                let scales = unsafe { dev.alloc::<f32>(rows * cols / Q6K_SUB)? };
                let w_ptr = w.as_ref().map(|w| slice_ptr(w, 0));
                let (lp, _l) = slice_ptr(&ls, 0);
                let (sp, _s) = slice_ptr(&scales, 0);
                unsafe {
                    launch_q6_k_encode(
                        xp as *const f32,
                        w_ptr
                            .as_ref()
                            .map_or(std::ptr::null(), |(p, _)| *p as *const f32),
                        rows as i64,
                        rows_per_importance as i64,
                        cols as i32,
                        lp as *mut i8,
                        sp as *mut f32,
                        op as *mut u8,
                        dp as *mut f32,
                        stream,
                    )
                }
            }
            GgufType::Iq4Nl => {
                let w = importance.map(|w| dev.clone_htod(w)).transpose()?;
                let w_ptr = w.as_ref().map(|w| slice_ptr(w, 0));
                unsafe {
                    launch_iq4_nl_encode(
                        xp as *const f32,
                        w_ptr
                            .as_ref()
                            .map_or(std::ptr::null(), |(p, _)| *p as *const f32),
                        rows as i64,
                        rows_per_importance as i64,
                        cols as i32,
                        op as *mut u8,
                        dp as *mut f32,
                        stream,
                    )
                }
            }
            GgufType::Iq4Xs => {
                let w = importance.map(|w| dev.clone_htod(w)).transpose()?;
                // SAFETY: the search kernel writes every scale before the super-block kernel reads it
                let scales = unsafe { dev.alloc::<f32>(rows * cols / BLOCK)? };
                let w_ptr = w.as_ref().map(|w| slice_ptr(w, 0));
                let (sp, _s) = slice_ptr(&scales, 0);
                unsafe {
                    launch_iq4_xs_encode(
                        xp as *const f32,
                        w_ptr
                            .as_ref()
                            .map_or(std::ptr::null(), |(p, _)| *p as *const f32),
                        rows as i64,
                        rows_per_importance as i64,
                        cols as i32,
                        sp as *mut f32,
                        op as *mut u8,
                        dp as *mut f32,
                        stream,
                    )
                }
            }
            GgufType::Mxfp4 => unsafe {
                launch_mxfp4_encode(
                    xp as *const f32,
                    rows as i64,
                    cols as i32,
                    op as *mut u8,
                    dp as *mut f32,
                    stream,
                )
            },
            GgufType::Nvfp4 => unsafe {
                launch_nvfp4_encode(
                    xp as *const f32,
                    rows as i64,
                    cols as i32,
                    op as *mut u8,
                    dp as *mut f32,
                    stream,
                )
            },
            _ => unsafe {
                launch_q8_0_encode(
                    xp as *const f32,
                    rows as i64,
                    cols as i32,
                    op as *mut u8,
                    dp as *mut f32,
                    stream,
                )
            },
        };
        if status != 0 {
            inference_tensor::bail!(
                "the {ty:?} block encoder failed to launch (CUDA error {status})"
            );
        }
    }
    let bytes = Tensor::from((
        inference_tensor::Storage::Cuda(inference_tensor::CudaStorage::wrap_cuda_slice(
            out,
            dev.clone(),
        )),
        inference_tensor::Shape::from((rows, cols / block * block_bytes)),
    ));
    let decoded = Tensor::from((
        inference_tensor::Storage::Cuda(inference_tensor::CudaStorage::wrap_cuda_slice(
            decoded,
            dev.clone(),
        )),
        inference_tensor::Shape::from((rows, cols)),
    ));
    Ok((bytes, decoded))
}

/// Pairwise-packed MXFP4 `(blocks, scales)` on `dev`, matching `MXFP4Layer::quantize`.
pub(crate) fn quantize_mxfp4_layer(dev: &CudaDevice, x: &Tensor) -> Result<(Tensor, Tensor)> {
    ensure_loaded().map_err(inference_tensor::Error::msg)?;
    let x = x.to_dtype(DType::F32)?.contiguous()?;
    let (rows, cols) = x.dims2()?;
    if !cols.is_multiple_of(QK_MXFP4) {
        inference_tensor::bail!(
            "MXFP4 quantization requires K ({cols}) divisible by block size ({QK_MXFP4})"
        );
    }
    let blocks_len = rows * cols / 2;
    let scales_len = rows * cols / QK_MXFP4;
    // SAFETY: the kernel writes every packed byte and scale byte
    let packed = unsafe { dev.alloc::<u8>(blocks_len)? };
    // SAFETY: as above
    let scales = unsafe { dev.alloc::<u8>(scales_len)? };
    {
        let xp = tensor_ptr(&x)?;
        let (pp, _p) = slice_ptr(&packed, 0);
        let (sp, _s) = slice_ptr(&scales, 0);
        // SAFETY: live device buffers sized as the kernel indexes them, on this device's stream
        let status = unsafe {
            launch_mxfp4_layer_quantize(
                xp as *const f32,
                rows as i64,
                cols as i32,
                pp as *mut u8,
                sp as *mut u8,
                dev.cuda_stream().cu_stream(),
            )
        };
        if status != 0 {
            inference_tensor::bail!("launch_mxfp4_layer_quantize failed (CUDA error {status})");
        }
    }
    let blocks = Tensor::from((
        inference_tensor::Storage::Cuda(inference_tensor::CudaStorage::wrap_cuda_slice(
            packed,
            dev.clone(),
        )),
        inference_tensor::Shape::from((rows, cols / 2)),
    ));
    let scales = Tensor::from((
        inference_tensor::Storage::Cuda(inference_tensor::CudaStorage::wrap_cuda_slice(
            scales,
            dev.clone(),
        )),
        inference_tensor::Shape::from((rows, cols / QK_MXFP4)),
    ));
    Ok((blocks, scales))
}

fn gguf_type_for_ggml(dtype: inference_tensor::quantized::GgmlDType) -> Option<GgufType> {
    use inference_tensor::quantized::GgmlDType;
    Some(match dtype {
        GgmlDType::Q4_0 => GgufType::Q4_0,
        GgmlDType::Q4_1 => GgufType::Q4_1,
        GgmlDType::Q5_0 => GgufType::Q5_0,
        GgmlDType::Q5_1 => GgufType::Q5_1,
        GgmlDType::Q8_0 => GgufType::Q8_0,
        GgmlDType::Q2K => GgufType::Q2K,
        GgmlDType::Q3K => GgufType::Q3K,
        GgmlDType::Q4K => GgufType::Q4K,
        GgmlDType::Q5K => GgufType::Q5K,
        GgmlDType::Q6K => GgufType::Q6K,
        _ => return None,
    })
}

/// Quantize `x` directly to a CUDA `QTensor` using the GPU encoders without bouncing through CPU
/// or allocating a `decoded` buffer. Returns `Ok(None)` for dtypes without a CUDA encoder here.
pub(crate) fn quantize_to_qtensor(
    dev: &CudaDevice,
    dtype: inference_tensor::quantized::GgmlDType,
    x: &Tensor,
    importance: Option<&[f32]>,
    rows_per_importance: usize,
) -> Result<Option<inference_tensor::quantized::QTensor>> {
    use inference_tensor::quantized::cuda::QCudaStorage;
    use inference_tensor::quantized::{QStorage, QTensor};
    let Some(ty) = gguf_type_for_ggml(dtype) else {
        return Ok(None);
    };
    let orig_shape = x.shape().clone();
    let dims = orig_shape.dims();
    if dims.is_empty() {
        return Ok(None);
    }
    let cols = dims[dims.len() - 1];
    let elem_count = orig_shape.elem_count();
    let rows = elem_count / cols;
    let block = dtype.block_size();
    if cols == 0
        || !cols.is_multiple_of(block)
        || importance.is_some_and(|w| {
            rows_per_importance == 0 || w.len() != rows.div_ceil(rows_per_importance) * cols
        })
    {
        return Ok(None);
    }
    ensure_loaded().map_err(inference_tensor::Error::msg)?;
    let device = inference_tensor::Device::Cuda(dev.clone());
    // Upload once in the source dtype if not already resident on this CUDA device, then widen on GPU.
    let x_f32 = x
        .to_device(&device)?
        .to_dtype(DType::F32)?
        .reshape((rows, cols))?
        .contiguous()?;
    let byte_len = rows * (cols / block) * dtype.type_size();
    // SAFETY: the kernel writes every output byte before from_device_blocks reads it
    let out = unsafe { dev.alloc::<u8>(byte_len)? };
    let status = match ty {
        GgufType::Q6K => {
            let w = importance.map(|w| dev.clone_htod(w)).transpose()?;
            // SAFETY: scratch buffers written before read on the stream
            let ls = unsafe { dev.alloc::<i8>(elem_count)? };
            // SAFETY: as above
            let scales = unsafe { dev.alloc::<f32>(elem_count / Q6K_SUB)? };
            let xp = tensor_ptr(&x_f32)?;
            let w_ptr = w.as_ref().map(|w| slice_ptr(w, 0));
            let (lp, _l) = slice_ptr(&ls, 0);
            let (sp, _s) = slice_ptr(&scales, 0);
            let (op, _o) = slice_ptr(&out, 0);
            // SAFETY: live device buffers sized as launch_q6_k_encode indexes them
            unsafe {
                launch_q6_k_encode(
                    xp as *const f32,
                    w_ptr
                        .as_ref()
                        .map_or(std::ptr::null(), |(p, _)| *p as *const f32),
                    rows as i64,
                    rows_per_importance as i64,
                    cols as i32,
                    lp as *mut i8,
                    sp as *mut f32,
                    op as *mut u8,
                    std::ptr::null_mut(),
                    dev.cuda_stream().cu_stream(),
                )
            }
        }
        GgufType::Q8_0 => {
            let xp = tensor_ptr(&x_f32)?;
            let (op, _o) = slice_ptr(&out, 0);
            // SAFETY: live device buffers sized as launch_q8_0_encode indexes them
            unsafe {
                launch_q8_0_encode(
                    xp as *const f32,
                    rows as i64,
                    cols as i32,
                    op as *mut u8,
                    std::ptr::null_mut(),
                    dev.cuda_stream().cu_stream(),
                )
            }
        }
        _ => {
            if kernels(ty, cols).is_none() {
                return Ok(None);
            }
            let source = tensor_ptr(&x_f32)?;
            launch_rows(
                dev,
                &RowJob {
                    ty,
                    source,
                    dtype: GGML_F32,
                    rows,
                    cols,
                    imatrix: importance,
                    rows_per_imatrix: rows_per_importance,
                },
                &out,
            )?;
            0
        }
    };
    if status != 0 {
        inference_tensor::bail!("the {ty:?} CUDA ISQ encoder failed (CUDA error {status})");
    }
    let storage = QStorage::Cuda(QCudaStorage::from_device_blocks(
        dev, &out, elem_count, dtype,
    )?);
    Ok(Some(QTensor::new(storage, orig_shape)?))
}

// `encode_blocks_on` for a row-quantized type: its row kernels over the rows as they are, the bytes decoded by Candle's
// dequantizer, which reads the zeroed padding a quantized storage carries past them
fn encode_row_blocks(
    dev: &CudaDevice,
    ty: GgufType,
    ggml: inference_tensor::quantized::GgmlDType,
    x: &Tensor,
    importance: Option<&[f32]>,
    rows_per_importance: usize,
) -> Result<(Tensor, Tensor)> {
    use inference_tensor::quantized::cuda::{MATRIX_ROW_PADDING, QCudaStorage};
    use inference_tensor::quantized::{QStorage, QTensor};
    let (rows, cols) = x.dims2()?;
    let Some((_, row_bytes, block)) = kernels(ty, cols) else {
        inference_tensor::bail!("{ty:?} has no GPU quantizer");
    };
    if !cols.is_multiple_of(block)
        || importance.is_some_and(|w| {
            rows_per_importance == 0 || w.len() != rows.div_ceil(rows_per_importance) * cols
        })
    {
        inference_tensor::bail!(
            "{ty:?}: rows of {cols} with an importance of {:?}",
            importance.map(<[f32]>::len)
        );
    }
    let len = rows * row_bytes;
    let padded = (rows * cols + MATRIX_ROW_PADDING).div_ceil(block) * ggml.type_size();
    let out = dev.alloc_zeros::<u8>(padded.max(len))?;
    let source = tensor_ptr(x)?;
    launch_rows(
        dev,
        &RowJob {
            ty,
            source,
            dtype: GGML_F32,
            rows,
            cols,
            imatrix: importance,
            rows_per_imatrix: rows_per_importance,
        },
        &out,
    )?;
    let device = inference_tensor::Device::Cuda(dev.clone());
    let storage = QStorage::Cuda(QCudaStorage::from_device_blocks(
        dev,
        &out,
        rows * cols,
        ggml,
    )?);
    let decoded = QTensor::new(storage, (rows, cols))?.dequantize(&device)?;
    let bytes = Tensor::from((
        inference_tensor::Storage::Cuda(inference_tensor::CudaStorage::wrap_cuda_slice(
            out,
            dev.clone(),
        )),
        inference_tensor::Shape::from(padded.max(len)),
    ))
    .narrow(0, 0, len)?
    .reshape((rows, row_bytes))?;
    Ok((bytes, decoded))
}

// `encode_blocks_on` for a type only the raw layers hold: its row or grid kernels, the bytes decoded on the host
fn encode_raw_blocks(
    dev: &CudaDevice,
    ty: GgufType,
    x: &Tensor,
    importance: Option<&[f32]>,
    rows_per_importance: usize,
) -> Result<(Tensor, Tensor)> {
    let (rows, cols) = x.dims2()?;
    let job = RowJob {
        ty,
        source: tensor_ptr(x)?,
        dtype: GGML_F32,
        rows,
        cols,
        imatrix: importance,
        rows_per_imatrix: rows_per_importance,
    };
    let out = if grid_block_bytes(ty).is_some() {
        launch_grid_rows(dev, &job)?
    } else {
        quantize_device_rows(dev, &job)?
    };
    let row_bytes = out.len() / rows;
    let decoded = super::raw::dequantize_rows(ty, cols, &dev.clone_dtoh(&out)?)?;
    let device = inference_tensor::Device::Cuda(dev.clone());
    let bytes = Tensor::from((
        inference_tensor::Storage::Cuda(inference_tensor::CudaStorage::wrap_cuda_slice(
            out,
            dev.clone(),
        )),
        inference_tensor::Shape::from((rows, row_bytes)),
    ));
    Ok((bytes, Tensor::from_vec(decoded, (rows, cols), &device)?))
}

/// Whether [`quantize_rows`] writes `ty` on the GPU.
pub fn can_quantize(ty: GgufType) -> bool {
    kernels(ty, QK_K).is_some()
        || blocks_supported(ty)
        || grid_block_bytes(ty).is_some()
        || kt_block_bytes(ty).is_some()
}

fn kt_block_bytes(ty: GgufType) -> Option<usize> {
    Some(match ty {
        GgufType::Iq1Kt => BLOCK_IQ1_KT,
        GgufType::Iq2Kt => BLOCK_IQ2_KT,
        GgufType::Iq3Kt => BLOCK_IQ3_KT,
        GgufType::Iq4Kt => BLOCK_IQ4_KT,
        _ => return None,
    })
}

struct DeviceKtTable {
    values: CudaSlice<f32>,
    mid: CudaSlice<f32>,
    in_cluster: CudaSlice<u32>,
    c_values: CudaSlice<f32>,
    cluster_off: CudaSlice<u32>,
    cluster_len: CudaSlice<u32>,
    ncodes: u32,
}

struct DeviceKt4Table {
    values: CudaSlice<f32>,
    in_cluster: CudaSlice<u32>,
    c_values: CudaSlice<f32>,
    cluster_off: CudaSlice<u32>,
}

fn flatten_kt(
    in_cluster: &[Vec<u32>],
    c_values: &[Vec<f32>],
) -> (Vec<u32>, Vec<f32>, Vec<u32>, Vec<u32>) {
    let mut flat_ic = Vec::new();
    let mut flat_cv = Vec::new();
    let mut off = Vec::with_capacity(in_cluster.len() + 1);
    let mut len = Vec::with_capacity(in_cluster.len());
    for (ic, cv) in in_cluster.iter().zip(c_values) {
        off.push(flat_ic.len() as u32);
        len.push(ic.len() as u32);
        flat_ic.extend_from_slice(ic);
        flat_cv.extend_from_slice(cv);
    }
    off.push(flat_ic.len() as u32);
    (flat_ic, flat_cv, off, len)
}

fn upload_kt_table(dev: &CudaDevice, ty: GgufType) -> Result<DeviceKtTable> {
    let q = match ty {
        GgufType::Iq1Kt => super::kt_quantize::iq1_kt(),
        GgufType::Iq2Kt => super::kt_quantize::iq2_kt(),
        GgufType::Iq3Kt => super::kt_quantize::iq3_kt(),
        _ => unreachable!(),
    };
    let (flat_ic, flat_cv, off, len) = flatten_kt(&q.in_cluster, &q.c_values);
    Ok(DeviceKtTable {
        values: dev.clone_htod(&q.values)?,
        mid: dev.clone_htod(&q.mid)?,
        in_cluster: dev.clone_htod(&flat_ic)?,
        c_values: dev.clone_htod(&flat_cv)?,
        cluster_off: dev.clone_htod(&off[..q.in_cluster.len()])?,
        cluster_len: dev.clone_htod(&len)?,
        ncodes: (q.values.len() / 8) as u32,
    })
}

fn upload_kt4_table(dev: &CudaDevice, with_offset: bool) -> Result<DeviceKt4Table> {
    let q = super::kt_quantize::iq4_kt(with_offset);
    let (flat_ic, flat_cv, off, _) = flatten_kt(&q.in_cluster, &q.c_values);
    Ok(DeviceKt4Table {
        values: dev.clone_htod(&q.values)?,
        in_cluster: dev.clone_htod(&flat_ic)?,
        c_values: dev.clone_htod(&flat_cv)?,
        cluster_off: dev.clone_htod(&off)?,
    })
}

fn quantize_kt_rows(
    dev: &CudaDevice,
    ty: GgufType,
    cols: usize,
    dtype: u32,
    source: &[u8],
    imatrix: Option<&[f32]>,
    rows_per_imatrix: usize,
) -> Result<Vec<u8>> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    let block_bytes = kt_block_bytes(ty).expect("kt type");
    let width = if dtype == GGML_F32 { 4 } else { 2 };
    let values = source.len() / width;
    if !cols.is_multiple_of(QK_K)
        || !values.is_multiple_of(cols)
        || !source.len().is_multiple_of(width)
    {
        inference_tensor::bail!("{ty:?} rows of {cols} values are not whole blocks of {QK_K}");
    }
    let rows = values / cols;
    if let Some(w) = imatrix
        && (rows_per_imatrix == 0 || w.len() != rows.div_ceil(rows_per_imatrix) * cols)
    {
        inference_tensor::bail!(
            "an imatrix of {} for {rows} rows of {cols}, {rows_per_imatrix} a slice",
            w.len()
        );
    }
    ensure_loaded().map_err(inference_tensor::Error::msg)?;
    let src = dev.clone_htod(source)?;
    // SAFETY: conversion kernel writes every value before the trellis kernel reads it
    let x = unsafe { dev.alloc::<f32>(values)? };
    let w = imatrix.map(|w| dev.clone_htod(w)).transpose()?;
    // SAFETY: scratch buffers written before read inside each row thread
    let weights_buf = unsafe { dev.alloc::<f32>(values)? };
    // SAFETY: as above
    let scales_buf = unsafe { dev.alloc::<f32>(values / BLOCK)? };
    // SAFETY: the trellis kernel writes every output byte
    let out = unsafe { dev.alloc::<u8>(rows * (IQ4_KS_ROW_HEADER + cols / QK_K * block_bytes))? };
    let (srcp, _s) = slice_ptr(&src, 0);
    let (xp, _x) = slice_ptr(&x, 0);
    let w_ptr = w.as_ref().map(|w| slice_ptr(w, 0));
    let wp = w_ptr
        .as_ref()
        .map_or(std::ptr::null(), |(p, _)| *p as *const f32);
    let (wbp, _wb) = slice_ptr(&weights_buf, 0);
    let (sbp, _sb) = slice_ptr(&scales_buf, 0);
    let (op, _o) = slice_ptr(&out, 0);
    let stream = dev.cuda_stream().cu_stream();
    let ord = dev.cuda_stream().context().ordinal();

    let status = if ty == GgufType::Iq4Kt {
        static CACHE4: OnceLock<Mutex<HashMap<(usize, bool), DeviceKt4Table>>> = OnceLock::new();
        let cache = CACHE4.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = cache.lock().expect("kt4 cache lock");
        for off in [false, true] {
            if let std::collections::hash_map::Entry::Vacant(e) = guard.entry((ord, off)) {
                e.insert(upload_kt4_table(dev, off)?);
            }
        }
        let q1 = &guard[&(ord, false)];
        let q2 = &guard[&(ord, true)];
        // SAFETY: scratch buffers written before read inside each block/row thread
        let bank_buf = unsafe { dev.alloc::<u32>(values / BLOCK)? };
        // SAFETY: as above
        let idx_buf = unsafe { dev.alloc::<u32>(values / 4)? };
        let (v1, _a) = slice_ptr(&q1.values, 0);
        let (ic1, _b) = slice_ptr(&q1.in_cluster, 0);
        let (cv1, _c) = slice_ptr(&q1.c_values, 0);
        let (o1, _d) = slice_ptr(&q1.cluster_off, 0);
        let (v2, _e) = slice_ptr(&q2.values, 0);
        let (ic2, _f) = slice_ptr(&q2.in_cluster, 0);
        let (cv2, _g) = slice_ptr(&q2.c_values, 0);
        let (o2, _h) = slice_ptr(&q2.cluster_off, 0);
        let (bp, _i) = slice_ptr(&bank_buf, 0);
        let (ip, _j) = slice_ptr(&idx_buf, 0);
        // SAFETY: live device buffers sized as the kernel indexes them
        unsafe {
            launch_iq4_kt_quantize(
                srcp as *const u8,
                dtype as i32,
                xp as *mut f32,
                wp,
                rows_per_imatrix as i64,
                rows as i64,
                cols as i32,
                v1 as *const f32,
                ic1 as *const u32,
                cv1 as *const f32,
                o1 as *const u32,
                v2 as *const f32,
                ic2 as *const u32,
                cv2 as *const f32,
                o2 as *const u32,
                wbp as *mut f32,
                sbp as *mut f32,
                bp as *mut u32,
                ip as *mut u32,
                op as *mut u8,
                stream,
            )
        }
    } else {
        static CACHE: OnceLock<Mutex<HashMap<(usize, u32), DeviceKtTable>>> = OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = cache.lock().expect("kt cache lock");
        if let std::collections::hash_map::Entry::Vacant(e) = guard.entry((ord, ty as u32)) {
            e.insert(upload_kt_table(dev, ty)?);
        }
        let t = &guard[&(ord, ty as u32)];
        let (vp, _a) = slice_ptr(&t.values, 0);
        let (mp, _b) = slice_ptr(&t.mid, 0);
        let (icp, _c) = slice_ptr(&t.in_cluster, 0);
        let (cvp, _d) = slice_ptr(&t.c_values, 0);
        let (cop, _e) = slice_ptr(&t.cluster_off, 0);
        let (clp, _f) = slice_ptr(&t.cluster_len, 0);
        if ty == GgufType::Iq3Kt {
            // SAFETY: scratch buffer written before read inside each row thread
            let qtmp_buf = unsafe { dev.alloc::<f32>(values)? };
            let (qp, _q) = slice_ptr(&qtmp_buf, 0);
            // SAFETY: live device buffers sized as the kernel indexes them
            unsafe {
                launch_iq3_kt_quantize(
                    srcp as *const u8,
                    dtype as i32,
                    xp as *mut f32,
                    wp,
                    rows_per_imatrix as i64,
                    rows as i64,
                    cols as i32,
                    vp as *const f32,
                    mp as *const f32,
                    icp as *const u32,
                    cvp as *const f32,
                    cop as *const u32,
                    clp as *const u32,
                    t.ncodes,
                    wbp as *mut f32,
                    sbp as *mut f32,
                    qp as *mut f32,
                    op as *mut u8,
                    stream,
                )
            }
        } else {
            // SAFETY: scratch buffer written before read inside each row thread
            let idx_buf = unsafe { dev.alloc::<u32>(values / 8)? };
            let (ip, _i) = slice_ptr(&idx_buf, 0);
            let launch = if ty == GgufType::Iq2Kt {
                launch_iq2_kt_quantize
            } else {
                launch_iq1_kt_quantize
            };
            // SAFETY: live device buffers sized as the kernel indexes them
            unsafe {
                launch(
                    srcp as *const u8,
                    dtype as i32,
                    xp as *mut f32,
                    wp,
                    rows_per_imatrix as i64,
                    rows as i64,
                    cols as i32,
                    vp as *const f32,
                    mp as *const f32,
                    icp as *const u32,
                    cvp as *const f32,
                    cop as *const u32,
                    clp as *const u32,
                    t.ncodes,
                    wbp as *mut f32,
                    sbp as *mut f32,
                    ip as *mut u32,
                    op as *mut u8,
                    stream,
                )
            }
        }
    };
    if status != 0 {
        inference_tensor::bail!(
            "the {ty:?} trellis quantize kernels failed to launch (CUDA error {status})"
        );
    }
    dev.clone_dtoh(&out)
}

fn grid_block_bytes(ty: GgufType) -> Option<usize> {
    Some(match ty {
        GgufType::Iq2Xxs => BLOCK_IQ2_XXS,
        GgufType::Iq2Xs => BLOCK_IQ2_XS,
        GgufType::Iq2S => BLOCK_IQ2_S,
        GgufType::Iq3Xxs => BLOCK_IQ3_XXS,
        GgufType::Iq3S => BLOCK_IQ3_S,
        GgufType::Iq1S => BLOCK_IQ1_S,
        GgufType::Iq1M => BLOCK_IQ1_M,
        _ => return None,
    })
}

struct DeviceGridTables {
    grid: CudaSlice<i8>,
    map: CudaSlice<i32>,
    neighbours: CudaSlice<u16>,
    iq2xs_dequant: Option<CudaSlice<u8>>,
    ksigns: Option<CudaSlice<u8>>,
}

fn upload_grid_tables(dev: &CudaDevice, ty: GgufType) -> Result<DeviceGridTables> {
    let t = super::iq_grid_quantize::tables(ty);
    let flat_grid: Vec<i8> = t.grid.iter().flat_map(|g| *g).collect();
    let grid = dev.clone_htod(&flat_grid)?;
    let map = dev.clone_htod(&t.map)?;
    let neighbours = dev.clone_htod(&t.neighbours)?;
    let (iq2xs_dequant, ksigns) = if ty == GgufType::Iq2Xs {
        let dg: Vec<u8> = super::iq_tables::IQ2XS_GRID
            .iter()
            .flat_map(|g| g.to_le_bytes())
            .collect();
        (
            Some(dev.clone_htod(&dg)?),
            Some(dev.clone_htod(&super::iq_tables::KSIGNS_IQ2XS)?),
        )
    } else {
        (None, None)
    };
    Ok(DeviceGridTables {
        grid,
        map,
        neighbours,
        iq2xs_dequant,
        ksigns,
    })
}

fn quantize_grid_rows(
    dev: &CudaDevice,
    ty: GgufType,
    cols: usize,
    dtype: u32,
    source: &[u8],
    imatrix: Option<&[f32]>,
    rows_per_imatrix: usize,
) -> Result<Vec<u8>> {
    let width = if dtype == GGML_F32 { 4 } else { 2 };
    let values = source.len() / width;
    if !values.is_multiple_of(cols) || !source.len().is_multiple_of(width) {
        inference_tensor::bail!("{ty:?} rows of {cols} values are not whole blocks of {QK_K}");
    }
    let src = dev.clone_htod(source)?;
    let (srcp, _s) = slice_ptr(&src, 0);
    let out = launch_grid_rows(
        dev,
        &RowJob {
            ty,
            source: srcp,
            dtype,
            rows: values / cols,
            cols,
            imatrix,
            rows_per_imatrix,
        },
    )?;
    dev.clone_dtoh(&out)
}

// a grid type's rows from values already on the device, its bytes left there
fn launch_grid_rows(dev: &CudaDevice, job: &RowJob<'_>) -> Result<CudaSlice<u8>> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    let &RowJob {
        ty,
        source: srcp,
        dtype,
        rows,
        cols,
        imatrix,
        rows_per_imatrix,
    } = job;
    let block_bytes = grid_block_bytes(ty).expect("grid type");
    if !cols.is_multiple_of(QK_K) {
        inference_tensor::bail!("{ty:?} rows of {cols} values are not whole blocks of {QK_K}");
    }
    if super::iq_quantize::requires_imatrix(ty) && imatrix.is_none() {
        inference_tensor::bail!("{ty:?} needs an imatrix to quantize");
    }
    if let Some(w) = imatrix
        && (rows_per_imatrix == 0 || w.len() != rows.div_ceil(rows_per_imatrix) * cols)
    {
        inference_tensor::bail!(
            "an imatrix of {} for {rows} rows of {cols}, {rows_per_imatrix} a slice",
            w.len()
        );
    }
    ensure_loaded().map_err(inference_tensor::Error::msg)?;
    static CACHE: OnceLock<Mutex<HashMap<(usize, u32), DeviceGridTables>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (dev.cuda_stream().context().ordinal(), ty as u32);
    let mut guard = cache.lock().expect("grid table cache lock");
    if let std::collections::hash_map::Entry::Vacant(e) = guard.entry(key) {
        e.insert(upload_grid_tables(dev, ty)?);
    }
    let tables = &guard[&key];
    // SAFETY: conversion kernel writes every value before the grid kernel reads it
    let x = unsafe { dev.alloc::<f32>(rows * cols)? };
    let w = imatrix.map(|w| dev.clone_htod(w)).transpose()?;
    // SAFETY: the grid kernel writes every output byte
    let out = unsafe { dev.alloc::<u8>(rows * (cols / QK_K) * block_bytes)? };
    let (xp, _x) = slice_ptr(&x, 0);
    let w_ptr = w.as_ref().map(|w| slice_ptr(w, 0));
    let (gp, _g) = slice_ptr(&tables.grid, 0);
    let (mp, _m) = slice_ptr(&tables.map, 0);
    let (np, _n) = slice_ptr(&tables.neighbours, 0);
    let (op, _o) = slice_ptr(&out, 0);
    let wp = w_ptr
        .as_ref()
        .map_or(std::ptr::null(), |(p, _)| *p as *const f32);
    let stream = dev.cuda_stream().cu_stream();
    // SAFETY: live device buffers sized as the kernels index them, on this stream
    let status = unsafe {
        match ty {
            GgufType::Iq2Xxs => launch_iq2_xxs_quantize(
                srcp as *const u8,
                dtype as i32,
                xp as *mut f32,
                wp,
                rows_per_imatrix as i64,
                rows as i64,
                cols as i32,
                gp as *const i8,
                mp as *const i32,
                np as *const u16,
                op as *mut u8,
                stream,
            ),
            GgufType::Iq2Xs => {
                let (dp, _d) = slice_ptr(tables.iq2xs_dequant.as_ref().expect("iq2xs grid"), 0);
                let (kp, _k) = slice_ptr(tables.ksigns.as_ref().expect("iq2xs ksigns"), 0);
                launch_iq2_xs_quantize(
                    srcp as *const u8,
                    dtype as i32,
                    xp as *mut f32,
                    wp,
                    rows_per_imatrix as i64,
                    rows as i64,
                    cols as i32,
                    gp as *const i8,
                    mp as *const i32,
                    np as *const u16,
                    dp as *const u8,
                    kp as *const u8,
                    op as *mut u8,
                    stream,
                )
            }
            GgufType::Iq2S => launch_iq2_s_quantize(
                srcp as *const u8,
                dtype as i32,
                xp as *mut f32,
                wp,
                rows_per_imatrix as i64,
                rows as i64,
                cols as i32,
                gp as *const i8,
                mp as *const i32,
                np as *const u16,
                op as *mut u8,
                stream,
            ),
            GgufType::Iq3Xxs => launch_iq3_xxs_quantize(
                srcp as *const u8,
                dtype as i32,
                xp as *mut f32,
                wp,
                rows_per_imatrix as i64,
                rows as i64,
                cols as i32,
                gp as *const i8,
                mp as *const i32,
                np as *const u16,
                op as *mut u8,
                stream,
            ),
            GgufType::Iq3S => launch_iq3_s_quantize(
                srcp as *const u8,
                dtype as i32,
                xp as *mut f32,
                wp,
                rows_per_imatrix as i64,
                rows as i64,
                cols as i32,
                gp as *const i8,
                mp as *const i32,
                np as *const u16,
                op as *mut u8,
                stream,
            ),
            GgufType::Iq1S => launch_iq1_s_quantize(
                srcp as *const u8,
                dtype as i32,
                xp as *mut f32,
                wp,
                rows_per_imatrix as i64,
                rows as i64,
                cols as i32,
                gp as *const i8,
                mp as *const i32,
                np as *const u16,
                op as *mut u8,
                stream,
            ),
            GgufType::Iq1M => launch_iq1_m_quantize(
                srcp as *const u8,
                dtype as i32,
                xp as *mut f32,
                wp,
                rows_per_imatrix as i64,
                rows as i64,
                cols as i32,
                gp as *const i8,
                mp as *const i32,
                np as *const u16,
                op as *mut u8,
                stream,
            ),
            _ => unreachable!(),
        }
    };
    if status != 0 {
        inference_tensor::bail!(
            "the {ty:?} grid quantize kernels failed to launch (CUDA error {status})"
        );
    }
    drop(_o);
    Ok(out)
}

/// Rows of `cols` values (`source`, little-endian of ggml type `dtype`: f32, f16 or bf16) as `ty` on `dev`, the bytes
/// `iq_quantize::quantize_rows` writes with ik_llama.cpp's search; each `rows_per_imatrix` rows weighed by the next
/// `cols` of `imatrix` (an expert stack's experts in one call).
pub fn quantize_rows(
    dev: &CudaDevice,
    ty: GgufType,
    cols: usize,
    dtype: u32,
    source: &[u8],
    imatrix: Option<&[f32]>,
    rows_per_imatrix: usize,
) -> Result<Vec<u8>> {
    let width = match dtype {
        GGML_F32 => 4,
        GGML_F16 | GGML_BF16 => 2,
        other => inference_tensor::bail!(
            "the GPU quantizers read f32, f16 or bf16, not ggml type {other}"
        ),
    };
    let values = source.len() / width;
    if ty == GgufType::Q6K {
        let dtype = match dtype {
            GGML_F32 => DType::F32,
            GGML_F16 => DType::F16,
            _ => DType::BF16,
        };
        let shape = [values / cols.max(1), cols];
        let device = inference_tensor::Device::Cuda(dev.clone());
        let x = Tensor::from_raw_buffer(source, dtype, &shape, &device)?;
        return Ok(encode_blocks(dev, ty, &x, imatrix, rows_per_imatrix)?.0);
    }
    if grid_block_bytes(ty).is_some() {
        return quantize_grid_rows(dev, ty, cols, dtype, source, imatrix, rows_per_imatrix);
    }
    if kt_block_bytes(ty).is_some() {
        return quantize_kt_rows(dev, ty, cols, dtype, source, imatrix, rows_per_imatrix);
    }
    if !values.is_multiple_of(cols) || !source.len().is_multiple_of(width) {
        inference_tensor::bail!("{ty:?}: {values} values are not whole rows of {cols}");
    }
    ensure_loaded().map_err(inference_tensor::Error::msg)?;
    let src = dev.clone_htod(source)?;
    let (srcp, _src) = slice_ptr(&src, 0);
    let out = quantize_device_rows(
        dev,
        &RowJob {
            ty,
            source: srcp,
            dtype,
            rows: values / cols,
            cols,
            imatrix,
            rows_per_imatrix,
        },
    )?;
    dev.clone_dtoh(&out)
}

// a row quantizer's rows from values already on the device, its bytes left there
fn quantize_device_rows(dev: &CudaDevice, job: &RowJob<'_>) -> Result<CudaSlice<u8>> {
    let &RowJob {
        ty,
        rows,
        cols,
        imatrix,
        rows_per_imatrix,
        ..
    } = job;
    let Some((_, row_bytes, block)) = kernels(ty, cols) else {
        inference_tensor::bail!("{ty:?} has no GPU quantizer");
    };
    if !cols.is_multiple_of(block) {
        inference_tensor::bail!("{ty:?} rows of {cols} values are not whole blocks of {block}");
    }
    if let Some(w) = imatrix
        && (rows_per_imatrix == 0 || w.len() != rows.div_ceil(rows_per_imatrix) * cols)
    {
        inference_tensor::bail!(
            "an imatrix of {} for {rows} rows of {cols}, {rows_per_imatrix} a slice",
            w.len()
        );
    }
    // SAFETY: the row kernel writes each row's every byte
    let out = unsafe { dev.alloc::<u8>(rows * row_bytes)? };
    launch_rows(dev, job, &out)?;
    Ok(out)
}

// one launch of a row quantizer over `rows` of `cols` values already on the device
struct RowJob<'a> {
    ty: GgufType,
    source: u64,
    dtype: u32,
    rows: usize,
    cols: usize,
    imatrix: Option<&'a [f32]>,
    rows_per_imatrix: usize,
}

fn launch_rows(dev: &CudaDevice, job: &RowJob<'_>, out: &CudaSlice<u8>) -> Result<()> {
    let Some((launch, ..)) = kernels(job.ty, job.cols) else {
        inference_tensor::bail!("{:?} has no GPU quantizer", job.ty);
    };
    let values = job.rows * job.cols;
    // SAFETY: the conversion kernel writes every value before the others read them
    let x = unsafe { dev.alloc::<f32>(values)? };
    let w = job.imatrix.map(|w| dev.clone_htod(w)).transpose()?;
    let needs_scratch = !matches!(
        job.ty,
        GgufType::Q8_0
            | GgufType::Mxfp4
            | GgufType::Nvfp4
            | GgufType::Iq4Nl
            | GgufType::Iq2K
            | GgufType::Iq3K
            | GgufType::Iq4K
            | GgufType::Iq5K
            | GgufType::Iq6K
    );
    // SAFETY: each scratch buffer is written by one kernel before a later one reads it
    let weights = needs_scratch
        .then(|| unsafe { dev.alloc::<f32>(values) })
        .transpose()?;
    // SAFETY: as above
    let terms = needs_scratch
        .then(|| unsafe { dev.alloc::<f32>(values) })
        .transpose()?;
    // SAFETY: as above
    let row_d = needs_scratch
        .then(|| unsafe { dev.alloc::<f32>(job.rows) })
        .transpose()?;
    // SAFETY: as above
    let scales = needs_scratch
        .then(|| unsafe { dev.alloc::<f32>(values / BLOCK) })
        .transpose()?;
    // SAFETY: as above
    let shifted = needs_scratch
        .then(|| unsafe { dev.alloc::<u8>(values / BLOCK) })
        .transpose()?;
    let (xp, _x) = slice_ptr(&x, 0);
    let w_ptr = w.as_ref().map(|w| slice_ptr(w, 0));
    let wp = weights.as_ref().map(|b| slice_ptr(b, 0));
    let tp = terms.as_ref().map(|b| slice_ptr(b, 0));
    let dp = row_d.as_ref().map(|b| slice_ptr(b, 0));
    let sp = scales.as_ref().map(|b| slice_ptr(b, 0));
    let fp = shifted.as_ref().map(|b| slice_ptr(b, 0));
    let (op, _o) = slice_ptr(out, 0);
    // SAFETY: the pointers are live device buffers sized as the kernels index them, on this stream
    let status = unsafe {
        launch(
            job.source as *const u8,
            job.dtype as i32,
            xp as *mut f32,
            w_ptr
                .as_ref()
                .map_or(std::ptr::null(), |(p, _)| *p as *const f32),
            job.rows_per_imatrix as i64,
            job.rows as i64,
            job.cols as i32,
            wp.as_ref()
                .map_or(std::ptr::null_mut(), |(p, _)| *p as *mut f32),
            tp.as_ref()
                .map_or(std::ptr::null_mut(), |(p, _)| *p as *mut f32),
            sp.as_ref()
                .map_or(std::ptr::null_mut(), |(p, _)| *p as *mut f32),
            fp.as_ref()
                .map_or(std::ptr::null_mut(), |(p, _)| *p as *mut u8),
            dp.as_ref()
                .map_or(std::ptr::null_mut(), |(p, _)| *p as *mut f32),
            op as *mut u8,
            dev.cuda_stream().cu_stream(),
        )
    };
    if status != 0 {
        inference_tensor::bail!(
            "the {:?} quantize kernels failed to launch (CUDA error {status})",
            job.ty
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use inference_tensor::quantized::Quantizer;
    use inference_tensor::{Device, Result};

    use super::*;
    use crate::gguf::iq_quantize;

    const GPU_TYPES: [GgufType; 15] = [
        GgufType::Iq4Ks,
        GgufType::Iq4Kss,
        GgufType::Iq4Xs,
        GgufType::Iq3Ks,
        GgufType::Iq4Nl,
        GgufType::Mxfp4,
        GgufType::Nvfp4,
        GgufType::Iq2K,
        GgufType::Iq2Ks,
        GgufType::Iq2Kl,
        GgufType::Iq3K,
        GgufType::Iq4K,
        GgufType::Iq5K,
        GgufType::Iq6K,
        GgufType::Iq5Ks,
    ];
    // a row of whole 32-value blocks but not of 256 (Qwen4's n-gram table rows)
    const NARROW_COLS: usize = 128;

    // small values with sparse outliers, a zeroed block and a zeroed row, and a skewed imatrix
    fn layer(rows: usize, cols: usize, seed: u32) -> (Vec<f32>, Vec<f32>) {
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1u32 << 24) as f32, state)
        };
        let mut values: Vec<f32> = (0..rows * cols)
            .map(|_| {
                let (u, s) = next();
                (u - 0.5) * if (s >> 4) & 31 == 0 { 0.4 } else { 0.04 }
            })
            .collect();
        values[BLOCK..2 * BLOCK].fill(0.0);
        if rows > 1 {
            values[cols..2 * cols].fill(0.0);
        }
        let imatrix = (0..cols).map(|_| 0.05 + 4.0 * next().0.powi(3)).collect();
        (values, imatrix)
    }

    fn bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn matches_the_cpu_port() -> Result<()> {
        let Device::Cuda(dev) = Device::new_cuda(0)? else {
            unreachable!("a CUDA device")
        };
        for ty in GPU_TYPES {
            for (rows, cols, seed) in [(64, 4096, 1), (3, 256, 2), (17, 2048, 3)] {
                let (values, imatrix) = layer(rows, cols, seed);
                for w in [None, Some(imatrix.as_slice())] {
                    let cpu = iq_quantize::quantize_rows(ty, cols, &values, w, Quantizer::IkLlama)?;
                    let gpu = quantize_rows(&dev, ty, cols, GGML_F32, &bytes(&values), w, rows)?;
                    let differing = cpu.iter().zip(&gpu).filter(|(a, b)| a != b).count();
                    assert_eq!(
                        (gpu.len(), differing),
                        (cpu.len(), 0),
                        "{ty:?} {rows}x{cols}, imatrix {}",
                        w.is_some()
                    );
                }
            }
        }
        // the 32-wide types take rows narrower than a super-block
        let ty = GgufType::Iq4Nl;
        let (values, imatrix) = layer(9, NARROW_COLS, 6);
        for w in [None, Some(imatrix.as_slice())] {
            let cpu = iq_quantize::quantize_rows(ty, NARROW_COLS, &values, w, Quantizer::IkLlama)?;
            let gpu = quantize_rows(&dev, ty, NARROW_COLS, GGML_F32, &bytes(&values), w, 9)?;
            assert!(
                cpu == gpu,
                "{ty:?} 9x{NARROW_COLS}, imatrix {}",
                w.is_some()
            );
        }
        Ok(())
    }

    // three experts of 8 rows in one call, each weighed by its own imatrix slice, as the CPU writes them one by one
    fn weighs_each_expert_by_its_slice() -> Result<()> {
        let Device::Cuda(dev) = Device::new_cuda(0)? else {
            unreachable!("a CUDA device")
        };
        for ty in GPU_TYPES {
            let (rows, cols, experts) = (8, 512, 3);
            let (values, _) = layer(rows * experts, cols, 4);
            let imatrix: Vec<f32> = (0..experts)
                .flat_map(|e| layer(1, cols, 10 + e as u32).1)
                .collect();
            let mut cpu = Vec::new();
            for e in 0..experts {
                cpu.extend(iq_quantize::quantize_rows(
                    ty,
                    cols,
                    &values[e * rows * cols..(e + 1) * rows * cols],
                    Some(&imatrix[e * cols..(e + 1) * cols]),
                    Quantizer::IkLlama,
                )?);
            }
            let gpu = quantize_rows(
                &dev,
                ty,
                cols,
                GGML_F32,
                &bytes(&values),
                Some(&imatrix),
                rows,
            )?;
            assert!(cpu == gpu, "{ty:?}");
        }
        Ok(())
    }

    // bf16 rows widen on the GPU to the f32 the CPU quantizes
    fn reads_bf16_rows() -> Result<()> {
        let Device::Cuda(dev) = Device::new_cuda(0)? else {
            unreachable!("a CUDA device")
        };
        for ty in GPU_TYPES {
            let (rows, cols) = (5, 512);
            let (values, imatrix) = layer(rows, cols, 5);
            let halves: Vec<half::bf16> = values.iter().map(|&v| half::bf16::from_f32(v)).collect();
            let widened: Vec<f32> = halves.iter().map(|h| h.to_f32()).collect();
            let source: Vec<u8> = halves.iter().flat_map(|h| h.to_le_bytes()).collect();
            let cpu =
                iq_quantize::quantize_rows(ty, cols, &widened, Some(&imatrix), Quantizer::IkLlama)?;
            let gpu = quantize_rows(&dev, ty, cols, GGML_BF16, &source, Some(&imatrix), rows)?;
            assert!(cpu == gpu, "{ty:?}");
        }
        Ok(())
    }

    // the block encoders' blocks as the CPU's `quantize_blocks` writes them, and the values as its `dequantize` reads them
    fn blocks_match_the_cpu() -> Result<()> {
        use inference_tensor::quantized::{GgmlDType, QStorage, QTensor, quantize_blocks};
        let device = Device::new_cuda(0)?;
        let Device::Cuda(dev) = &device else {
            unreachable!("a CUDA device")
        };
        for (ty, dtype) in [
            (GgufType::Q6K, GgmlDType::Q6K),
            (GgufType::Q8_0, GgmlDType::Q8_0),
            (GgufType::Q4_0, GgmlDType::Q4_0),
            (GgufType::Q5_0, GgmlDType::Q5_0),
            (GgufType::Q4_1, GgmlDType::Q4_1),
            (GgufType::Q5_1, GgmlDType::Q5_1),
            (GgufType::Q2K, GgmlDType::Q2K),
            (GgufType::Q3K, GgmlDType::Q3K),
            (GgufType::Q4K, GgmlDType::Q4K),
            (GgufType::Q5K, GgmlDType::Q5K),
        ] {
            assert!(blocks_supported(ty), "{ty:?}");
            for (rows, cols, seed) in [(64, 4096, 1), (3, 256, 2), (17, 2048, 3)] {
                let (values, imatrix) = layer(rows, cols, seed);
                let cpu =
                    quantize_blocks(dtype, &values, Some(&imatrix), cols, Quantizer::IkLlama)?;
                let x = Tensor::from_slice(&values, (rows, cols), &device)?;
                let (gpu, decoded) = encode_blocks(dev, ty, &x, Some(&imatrix), rows)?;
                let differing = cpu.iter().zip(&gpu).filter(|(a, b)| a != b).count();
                assert_eq!(
                    (gpu.len(), differing),
                    (cpu.len(), 0),
                    "{ty:?} {rows}x{cols}"
                );
                let storage =
                    QStorage::from_data(std::borrow::Cow::Borrowed(&cpu), &Device::Cpu, dtype)?;
                let expected = QTensor::new(storage, (rows, cols))?
                    .dequantize(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let got = decoded.flatten_all()?.to_vec1::<f32>()?;
                // Q4_0's `(q - 8) * d` decodes a zero to -0.0 on one side, which the error carried on does not see
                assert!(expected == got, "{ty:?} {rows}x{cols}: decoded values");
                // without an importance, from bf16 rows, as a tensor without a Hessian is written
                let halves: Vec<half::bf16> =
                    values.iter().map(|&v| half::bf16::from_f32(v)).collect();
                let widened: Vec<f32> = halves.iter().map(|h| h.to_f32()).collect();
                let source: Vec<u8> = halves.iter().flat_map(|h| h.to_le_bytes()).collect();
                let cpu = quantize_blocks(dtype, &widened, None, cols, Quantizer::IkLlama)?;
                let gpu = quantize_rows(dev, ty, cols, GGML_BF16, &source, None, rows)?;
                assert!(cpu == gpu, "{ty:?} {rows}x{cols}: bf16 rows, no importance");
            }
        }
        Ok(())
    }

    // the block types `quantize_blocks` writes on the CPU (32-value and K-quants), with and without an imatrix, from f32 and bf16 rows
    fn legacy_blocks_match_the_cpu() -> Result<()> {
        use inference_tensor::quantized::{GgmlDType, quantize_blocks};
        let Device::Cuda(dev) = Device::new_cuda(0)? else {
            unreachable!("a CUDA device")
        };
        for (ty, dtype) in [
            (GgufType::Q4_0, GgmlDType::Q4_0),
            (GgufType::Q5_0, GgmlDType::Q5_0),
            (GgufType::Q4_1, GgmlDType::Q4_1),
            (GgufType::Q5_1, GgmlDType::Q5_1),
            (GgufType::Q2K, GgmlDType::Q2K),
            (GgufType::Q3K, GgmlDType::Q3K),
            (GgufType::Q4K, GgmlDType::Q4K),
            (GgufType::Q5K, GgmlDType::Q5K),
        ] {
            let narrow = if ty.block_size() == QK_K {
                QK_K
            } else {
                NARROW_COLS
            };
            for (rows, cols, seed) in [(64, 4096, 1), (9, narrow, 2), (17, 2048, 3)] {
                let (values, imatrix) = layer(rows, cols, seed);
                for w in [None, Some(imatrix.as_slice())] {
                    let cpu = quantize_blocks(dtype, &values, w, cols, Quantizer::IkLlama)?;
                    let gpu = quantize_rows(&dev, ty, cols, GGML_F32, &bytes(&values), w, rows)?;
                    let differing = cpu.iter().zip(&gpu).filter(|(a, b)| a != b).count();
                    assert_eq!(
                        (gpu.len(), differing),
                        (cpu.len(), 0),
                        "{ty:?} {rows}x{cols}, imatrix {}",
                        w.is_some()
                    );
                }
                let halves: Vec<half::bf16> =
                    values.iter().map(|&v| half::bf16::from_f32(v)).collect();
                let widened: Vec<f32> = halves.iter().map(|h| h.to_f32()).collect();
                let source: Vec<u8> = halves.iter().flat_map(|h| h.to_le_bytes()).collect();
                let cpu =
                    quantize_blocks(dtype, &widened, Some(&imatrix), cols, Quantizer::IkLlama)?;
                let gpu = quantize_rows(&dev, ty, cols, GGML_BF16, &source, Some(&imatrix), rows)?;
                assert!(cpu == gpu, "{ty:?} {rows}x{cols}: bf16 rows");
            }
        }
        Ok(())
    }

    fn iq_and_fp4_blocks_match_the_cpu() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let Device::Cuda(dev) = &device else {
            unreachable!("a CUDA device")
        };
        for ty in [GgufType::Iq4Xs, GgufType::Mxfp4, GgufType::Nvfp4] {
            assert!(blocks_supported(ty), "{ty:?}");
            for (rows, cols, seed) in [(64, 4096, 1), (3, 256, 2), (17, 2048, 3)] {
                let (values, imatrix) = layer(rows, cols, seed);
                let imp = if ty == GgufType::Iq4Xs {
                    Some(imatrix.as_slice())
                } else {
                    None
                };
                let cpu = iq_quantize::quantize_rows(ty, cols, &values, imp, Quantizer::IkLlama)?;
                let x = Tensor::from_slice(&values, (rows, cols), &device)?;
                let (gpu, decoded) = encode_blocks(dev, ty, &x, imp, rows)?;
                let differing = cpu.iter().zip(&gpu).filter(|(a, b)| a != b).count();
                assert_eq!(
                    (gpu.len(), differing),
                    (cpu.len(), 0),
                    "{ty:?} {rows}x{cols}"
                );
                let expected = crate::gguf::raw::dequantize_rows(ty, cols, &cpu)?;
                let got = decoded.flatten_all()?.to_vec1::<f32>()?;
                assert!(expected == got, "{ty:?} {rows}x{cols}: decoded values");
            }
        }
        Ok(())
    }

    fn mxfp4_layer_matches_the_cpu() -> Result<()> {
        let device = Device::new_cuda(0)?;
        for (rows, cols, seed) in [(64, 4096, 1), (3, 256, 2), (17, 128, 3)] {
            let (mut values, _) = layer(rows, cols, seed);
            // a zero block, and blocks whose largest value is a whole power of two
            for (block, x) in values
                .as_chunks_mut::<QK_MXFP4>()
                .0
                .iter_mut()
                .enumerate()
                .take(cols / QK_MXFP4)
            {
                let peak = (block as f32 - 8.0).exp2();
                match block {
                    0 => x.fill(0.0),
                    _ => x.iter_mut().for_each(|v| *v = v.clamp(-peak, peak)),
                }
                x[block % QK_MXFP4] = if block == 0 { 0.0 } else { -peak };
            }
            let cpu_w = Tensor::from_slice(&values, (rows, cols), &Device::Cpu)?;
            let gpu_w = Tensor::from_slice(&values, (rows, cols), &device)?;
            let cpu = crate::MXFP4Layer::quantize(&cpu_w, None, &Device::Cpu)?;
            let gpu = crate::MXFP4Layer::quantize(&gpu_w, None, &device)?;
            let cpu = cpu.serialize_uqff("", crate::IsqType::MXFP4)?;
            let gpu = gpu.serialize_uqff("", crate::IsqType::MXFP4)?;
            for (a, b) in cpu.iter().zip(&gpu) {
                assert!(
                    safetensors::View::data(&a) == safetensors::View::data(&b),
                    "{} of {rows}x{cols}",
                    a.name()
                );
            }
        }
        Ok(())
    }

    fn grid_types_match_the_cpu() -> Result<()> {
        let Device::Cuda(dev) = Device::new_cuda(0)? else {
            unreachable!("a CUDA device")
        };
        let grid_types = [
            GgufType::Iq2Xxs,
            GgufType::Iq2Xs,
            GgufType::Iq2S,
            GgufType::Iq3Xxs,
            GgufType::Iq3S,
            GgufType::Iq1S,
            GgufType::Iq1M,
        ];
        for ty in grid_types {
            assert!(can_quantize(ty), "{ty:?}");
            for (rows, cols, seed) in [(64, 4096, 1), (3, 256, 2), (17, 2048, 3)] {
                let (values, imatrix) = layer(rows, cols, seed);
                let weights: &[Option<&[f32]>] = if crate::gguf::iq_quantize::requires_imatrix(ty) {
                    &[Some(imatrix.as_slice())]
                } else {
                    &[None, Some(imatrix.as_slice())]
                };
                for &w in weights {
                    let cpu = iq_quantize::quantize_rows(ty, cols, &values, w, Quantizer::IkLlama)?;
                    let gpu = quantize_rows(&dev, ty, cols, GGML_F32, &bytes(&values), w, rows)?;
                    let differing = cpu.iter().zip(&gpu).filter(|(a, b)| a != b).count();
                    assert_eq!(
                        (gpu.len(), differing),
                        (cpu.len(), 0),
                        "{ty:?} {rows}x{cols}, imatrix {}",
                        w.is_some()
                    );
                }
            }
            let (rows, cols, experts) = (4, 512, 3);
            let (values, _) = layer(rows * experts, cols, 7);
            let imatrix: Vec<f32> = (0..experts)
                .flat_map(|e| layer(1, cols, 20 + e as u32).1)
                .collect();
            let mut cpu = Vec::new();
            for e in 0..experts {
                cpu.extend(iq_quantize::quantize_rows(
                    ty,
                    cols,
                    &values[e * rows * cols..(e + 1) * rows * cols],
                    Some(&imatrix[e * cols..(e + 1) * cols]),
                    Quantizer::IkLlama,
                )?);
            }
            let gpu = quantize_rows(
                &dev,
                ty,
                cols,
                GGML_F32,
                &bytes(&values),
                Some(&imatrix),
                rows,
            )?;
            assert!(cpu == gpu, "{ty:?} expert slices");
            let halves: Vec<half::bf16> = values[..rows * cols]
                .iter()
                .map(|&v| half::bf16::from_f32(v))
                .collect();
            let widened: Vec<f32> = halves.iter().map(|h| h.to_f32()).collect();
            let source: Vec<u8> = halves.iter().flat_map(|h| h.to_le_bytes()).collect();
            let cpu = iq_quantize::quantize_rows(
                ty,
                cols,
                &widened,
                Some(&imatrix[..cols]),
                Quantizer::IkLlama,
            )?;
            let gpu = quantize_rows(
                &dev,
                ty,
                cols,
                GGML_BF16,
                &source,
                Some(&imatrix[..cols]),
                rows,
            )?;
            assert!(cpu == gpu, "{ty:?} bf16 rows");
        }
        Ok(())
    }

    fn kt_types_match_the_cpu() -> Result<()> {
        let Device::Cuda(dev) = Device::new_cuda(0)? else {
            unreachable!("a CUDA device")
        };
        for ty in [
            GgufType::Iq1Kt,
            GgufType::Iq2Kt,
            GgufType::Iq3Kt,
            GgufType::Iq4Kt,
        ] {
            assert!(can_quantize(ty), "{ty:?}");
            for (rows, cols, seed) in [(8, 1024, 1), (3, 256, 2)] {
                let (values, imatrix) = layer(rows, cols, seed);
                for w in [None, Some(imatrix.as_slice())] {
                    let cpu = iq_quantize::quantize_rows(ty, cols, &values, w, Quantizer::IkLlama)?;
                    let gpu = quantize_rows(&dev, ty, cols, GGML_F32, &bytes(&values), w, rows)?;
                    let differing = cpu.iter().zip(&gpu).filter(|(a, b)| a != b).count();
                    assert_eq!(
                        (gpu.len(), differing),
                        (cpu.len(), 0),
                        "{ty:?} {rows}x{cols}, imatrix {}",
                        w.is_some()
                    );
                }
            }
            let (rows, cols, experts) = (2, 512, 3);
            let (values, _) = layer(rows * experts, cols, 9);
            let imatrix: Vec<f32> = (0..experts)
                .flat_map(|e| layer(1, cols, 30 + e as u32).1)
                .collect();
            let mut cpu = Vec::new();
            for e in 0..experts {
                cpu.extend(iq_quantize::quantize_rows(
                    ty,
                    cols,
                    &values[e * rows * cols..(e + 1) * rows * cols],
                    Some(&imatrix[e * cols..(e + 1) * cols]),
                    Quantizer::IkLlama,
                )?);
            }
            let gpu = quantize_rows(
                &dev,
                ty,
                cols,
                GGML_F32,
                &bytes(&values),
                Some(&imatrix),
                rows,
            )?;
            assert!(cpu == gpu, "{ty:?} expert slices");
            let halves: Vec<half::bf16> = values[..rows * cols]
                .iter()
                .map(|&v| half::bf16::from_f32(v))
                .collect();
            let widened: Vec<f32> = halves.iter().map(|h| h.to_f32()).collect();
            let source: Vec<u8> = halves.iter().flat_map(|h| h.to_le_bytes()).collect();
            let cpu = iq_quantize::quantize_rows(
                ty,
                cols,
                &widened,
                Some(&imatrix[..cols]),
                Quantizer::IkLlama,
            )?;
            let gpu = quantize_rows(
                &dev,
                ty,
                cols,
                GGML_BF16,
                &source,
                Some(&imatrix[..cols]),
                rows,
            )?;
            assert!(cpu == gpu, "{ty:?} bf16 rows");
        }
        Ok(())
    }

    // the encoders matching is not enough: `apply_isq` must pick the same quantizer on either device
    fn isq_gives_the_same_weights_on_either_device() -> Result<()> {
        use crate::{IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard, UnquantLinear};
        use std::sync::{Arc, atomic::AtomicUsize};
        let cuda = Device::new_cuda(0)?;
        let (rows, cols) = (16, 256);
        let (values, imatrix) = layer(rows, cols, 11);
        let isq = |ty: IsqType, device: &Device, w: Option<Vec<f32>>| -> Result<Vec<f32>> {
            let weight = Tensor::from_slice(&values, (rows, cols), device)?;
            let config =
                QuantMethodConfig::Unquantized(inference_tensor::nn::Linear::new(weight, None));
            let dense: Arc<dyn QuantMethod> = Arc::new(UnquantLinear::new(config)?);
            dense
                .apply_isq(
                    Some(ty),
                    device.clone(),
                    &AtomicUsize::new(0),
                    w,
                    QuantizeOntoGuard::new(),
                )?
                .dequantize_w()?
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1()
        };
        for ty in [
            IsqType::Q4_0,
            IsqType::Q4_1,
            IsqType::Q5_0,
            IsqType::Q5_1,
            IsqType::Q8_0,
            IsqType::Q2K,
            IsqType::Q3K,
            IsqType::Q4K,
            IsqType::Q5K,
            IsqType::Q6K,
        ] {
            for w in [None, Some(imatrix.clone())] {
                let weighed = w.is_some();
                let on_cpu = isq(ty, &Device::Cpu, w.clone())?;
                assert_eq!(isq(ty, &cuda, w)?, on_cpu, "{ty:?} imatrix={weighed}");
            }
        }
        Ok(())
    }

    fn isq_cuda_quantize_matches_ik_llama() -> Result<()> {
        use inference_tensor::quantized::{GgmlDType, quantize_blocks};
        let device = Device::new_cuda(0)?;
        let Device::Cuda(dev) = &device else {
            unreachable!("a CUDA device")
        };
        // Dense 2D across all 10 ISQ GGML types
        let (rows, cols) = (16, 256);
        let (values, imatrix) = layer(rows, cols, 11);
        let x = Tensor::from_slice(&values, (rows, cols), &device)?;
        for dtype in [
            GgmlDType::Q4_0,
            GgmlDType::Q4_1,
            GgmlDType::Q5_0,
            GgmlDType::Q5_1,
            GgmlDType::Q8_0,
            GgmlDType::Q2K,
            GgmlDType::Q3K,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
        ] {
            for imp in [None, Some(imatrix.as_slice())] {
                let qt = quantize_to_qtensor(dev, dtype, &x, imp, rows)?
                    .expect("supported CUDA ISQ dtype");
                assert_eq!(qt.shape().dims(), [rows, cols], "{dtype:?}");
                let got = qt.data()?.into_owned();
                let expected = quantize_blocks(dtype, &values, imp, cols, Quantizer::IkLlama)?;
                assert_eq!(got, expected, "ISQ {dtype:?} imatrix={}", imp.is_some());
            }
        }
        // 3D expert stack through GgufMatMul::quantize_expert_stack with per-expert imatrix
        let (experts, out_d, in_d) = (3, 8, 256);
        let (stack_vals, _) = layer(experts * out_d, in_d, 17);
        let per_exp_imp: Vec<f32> = (0..experts)
            .flat_map(|e| layer(1, in_d, 40 + e as u32).1)
            .collect();
        let stack = Tensor::from_slice(&stack_vals, (experts, out_d, in_d), &device)?;
        let qt = crate::GgufMatMul::quantize_expert_stack(
            &stack,
            crate::IsqType::Q4K,
            Some(&per_exp_imp),
            &device,
            crate::QuantizeOntoGuard::new(),
        )?;
        assert_eq!(qt.shape().dims(), [experts, out_d, in_d]);
        let got = qt.data()?.into_owned();
        let mut expected = Vec::new();
        for e in 0..experts {
            let slab = &stack_vals[e * out_d * in_d..(e + 1) * out_d * in_d];
            let w = &per_exp_imp[e * in_d..(e + 1) * in_d];
            expected.extend(quantize_blocks(
                GgmlDType::Q4K,
                slab,
                Some(w),
                in_d,
                Quantizer::IkLlama,
            )?);
        }
        assert_eq!(got, expected, "expert stack Q4K");
        Ok(())
    }

    fn tq_types_match_the_cpu() -> Result<()> {
        let Device::Cuda(dev) = Device::new_cuda(0)? else {
            unreachable!("a CUDA device")
        };
        let (rows, cols) = (4usize, 512usize);
        let mut raw: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32 * 0.19).sin()) * 2.0)
            .collect();
        raw[cols..2 * cols].fill(0.0);
        // a maximum its f16 rounds up from, and a value past half of the one but not of the other
        raw[..2].copy_from_slice(&[2.0015, 2.0015 * 0.50005]);
        let src_bytes = bytes(&raw);
        for ty in [GgufType::Tq1_0, GgufType::Tq2_0, GgufType::Ptq1_0] {
            assert!(can_quantize(ty), "{ty:?}");
            let expected =
                super::super::iq_quantize::quantize_rows(ty, cols, &raw, None, Quantizer::IkLlama)?;
            let got = quantize_rows(&dev, ty, cols, GGML_F32, &src_bytes, None, 1)?;
            assert_eq!(got, expected, "{ty:?} CUDA mismatch vs the CPU");
        }
        Ok(())
    }

    inference_tensor::gpu_cases!(
        cuda_cases,
        [
            legacy_blocks_match_the_cpu,
            matches_the_cpu_port,
            weighs_each_expert_by_its_slice,
            reads_bf16_rows,
            blocks_match_the_cpu,
            iq_and_fp4_blocks_match_the_cpu,
            mxfp4_layer_matches_the_cpu,
            grid_types_match_the_cpu,
            kt_types_match_the_cpu,
            isq_gives_the_same_weights_on_either_device,
            isq_cuda_quantize_matches_ik_llama,
            tq_types_match_the_cpu
        ]
    );
}
