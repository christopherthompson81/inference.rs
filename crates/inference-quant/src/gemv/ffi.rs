//! FFI bindings for custom GEMV CUDA kernels.
//!
//! These bindings allow Rust code to call the optimized CUDA kernels
//! for matrix-vector/matrix multiplication during decode-phase inference.
//! Supports batch sizes 1-8.

#![allow(dead_code)]
#![allow(improper_ctypes)]

use std::ffi::c_void;

inference_tensor::kernel_library! {
    library = "inferencequant";
    path = option_env!("INFERENCE_KERNEL_LIB_INFERENCEQUANT").unwrap_or("");
    id = option_env!("INFERENCE_KERNEL_ID_INFERENCEQUANT").unwrap_or("");
    unsafe extern "C" {
        /// Launch BF16 GEMV kernel
        /// Y = X @ A^T + bias (optional)
        /// A: [M, K], X: [B, K], bias: [M] (optional), Y: [B, M]
        /// batch_size: 1-8
        pub fn launch_gemv_bf16(
            a: *const c_void,
            x: *const c_void,
            bias: *const c_void,
            y: *mut c_void,
            m: i32,
            k: i32,
            batch_size: i32,
            has_bias: bool,
            stream: *mut c_void,
        );

        /// Launch F16 GEMV kernel
        pub fn launch_gemv_f16(
            a: *const c_void,
            x: *const c_void,
            bias: *const c_void,
            y: *mut c_void,
            m: i32,
            k: i32,
            batch_size: i32,
            has_bias: bool,
            stream: *mut c_void,
        );

        /// Launch F32 GEMV kernel
        pub fn launch_gemv_f32(
            a: *const c_void,
            x: *const c_void,
            bias: *const c_void,
            y: *mut c_void,
            m: i32,
            k: i32,
            batch_size: i32,
            has_bias: bool,
            stream: *mut c_void,
        );

        /// F32 GEMV over a BF16 weight (x, bias and y f32); every launch takes its element types as `c_void`
        pub fn launch_gemv_f32_bf16_weight(
            a: *const c_void,
            x: *const c_void,
            bias: *const c_void,
            y: *mut c_void,
            m: i32,
            k: i32,
            batch_size: i32,
            has_bias: bool,
            stream: *mut c_void,
        );

        /// F32 GEMV over an F16 weight (x, bias and y f32)
        pub fn launch_gemv_f32_f16_weight(
            a: *const c_void,
            x: *const c_void,
            bias: *const c_void,
            y: *mut c_void,
            m: i32,
            k: i32,
            batch_size: i32,
            has_bias: bool,
            stream: *mut c_void,
        );
    }
}
