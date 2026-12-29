// Portions of this file are adapted from Apple's MLX framework
// (https://github.com/ml-explore/mlx)
// Licensed under the Apache License 2.0
// Copyright © 2023 Apple Inc.

use super::*;

#[allow(clippy::too_many_arguments)]
pub fn call_affine_quantize(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    full_ty: DType,
    input: &Buffer,
    input_offset: usize,
    input_dims: &[usize],
    input_strides: &[usize],
    output: &Buffer,
    output_dims: &[usize],
    scales: &Buffer,
    biases: &Buffer,
    dequantize: bool,
    group_size: usize,
    bits: usize,
) -> Result<(), MetalKernelError> {
    let type_string = match full_ty {
        DType::F32 => "float",
        DType::BF16 => "bfloat16_t",
        DType::F16 => "float16_t",
        other => {
            return Err(MetalKernelError::DTypeMismatch {
                expected: vec![DType::F32, DType::F16, DType::BF16],
                got: other,
            });
        }
    };
    let kernel_func = if dequantize {
        "affine_dequantize"
    } else {
        "affine_quantize"
    };
    let name = format!("{kernel_func}_{type_string}_gs_{group_size}_b_{bits}");

    let pipeline = kernels.load_pipeline(device, &name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoderRef = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    // Treat uint32 as uint8 in kernel
    let uint8_per_uint32 = 4;
    let simd_size = 32;
    let packs_per_int = match bits {
        3 => 8,
        6 => 4,
        _ => 8 / bits,
    };
    let per_thread = if dequantize {
        packs_per_int
    } else {
        group_size / simd_size
    };
    let nthreads = if dequantize {
        output_dims.iter().product::<usize>() / packs_per_int
    } else {
        input_dims.iter().product::<usize>() / per_thread
    };

    let thread_group_size = (pipeline.max_total_threads_per_threadgroup() as usize).min(nthreads);
    let group_dims = MTLSize {
        width: thread_group_size as usize,
        height: 1,
        depth: 1,
    };
    let use_2d = nthreads > u32::MAX as usize;
    let mut grid_shape = input_dims.to_vec();
    if dequantize {
        *grid_shape.last_mut().unwrap() *= uint8_per_uint32;
    } else {
        *grid_shape.last_mut().unwrap() /= per_thread;
    }
    let grid_dims = if use_2d {
        get_2d_grid_dims(&grid_shape, input_strides)
    } else {
        MTLSize {
            width: nthreads,
            height: 1,
            depth: 1,
        }
    };

    if dequantize {
        set_params!(
            encoder,
            ((input, input_offset), scales, biases, Output::new(output))
        );
    } else {
        set_params!(
            encoder,
            (
                (input, input_offset),
                Output::new(output),
                Output::new(scales),
                Output::new(biases)
            )
        );
    }

    encoder.dispatch_threads(grid_dims, group_dims);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn call_afq_embedding(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    ty: DType,
    w: &Buffer,
    w_offset: usize,
    scales: &Buffer,
    scales_offset: usize,
    biases: &Buffer,
    biases_offset: usize,
    ids: &Buffer,
    ids_offset: usize,
    out: &Buffer,
    num_ids: usize,
    hidden_size: usize,
    bits: usize,
    group_size: usize,
) -> Result<(), MetalKernelError> {
    let type_string = match ty {
        DType::F32 => "float",
        DType::BF16 => "bfloat16_t",
        DType::F16 => "float16_t",
        other => {
            return Err(MetalKernelError::DTypeMismatch {
                expected: vec![DType::F32, DType::F16, DType::BF16],
                got: other,
            });
        }
    };
    let name = format!("affine_embedding_{type_string}_gs_{group_size}_b_{bits}");
    let pipeline = kernels.load_pipeline(device, &name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoderRef = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    let pack_factor = match bits {
        3 => 8,
        6 => 4,
        _ => 8 / bits,
    };
    let nthreads = num_ids * hidden_size / pack_factor;
    if nthreads == 0 {
        return Ok(());
    }
    let thread_group_size = (pipeline.max_total_threads_per_threadgroup() as usize).min(nthreads);
    let group_dims = MTLSize {
        width: thread_group_size,
        height: 1,
        depth: 1,
    };
    let grid_dims = MTLSize {
        width: nthreads,
        height: 1,
        depth: 1,
    };
    let num_ids = num_ids as i32;
    let hidden_size = hidden_size as i32;

    set_params!(
        encoder,
        (
            (w, w_offset),
            (scales, scales_offset),
            (biases, biases_offset),
            (ids, ids_offset),
            Output::new(out),
            num_ids,
            hidden_size
        )
    );

    encoder.dispatch_threads(grid_dims, group_dims);
    Ok(())
}

/// `x @ w^T`, `x` and `w` contiguous but for `w`'s batch strides.
pub struct AfqProduct<'a> {
    pub ty: DType,
    // the buffer and its offset in bytes
    pub x: (&'a Buffer, usize),
    pub x_shape: &'a [usize],
    pub x_stride: &'a [usize],
    pub w: &'a Buffer,
    pub w_shape: &'a [usize],
    pub w_stride: &'a [usize],
    pub scales: &'a Buffer,
    pub s_stride: &'a [usize],
    pub biases: &'a Buffer,
    pub b_stride: &'a [usize],
    pub bits: usize,
    pub group_size: usize,
}

impl AfqProduct<'_> {
    fn suffix(&self) -> Result<String, MetalKernelError> {
        let ty = match self.ty {
            DType::F32 => "float",
            DType::BF16 => "bfloat16_t",
            DType::F16 => "float16_t",
            other => {
                return Err(MetalKernelError::DTypeMismatch {
                    expected: vec![DType::F32, DType::F16, DType::BF16],
                    got: other,
                });
            }
        };
        Ok(format!("{ty}_gs_{}_b_{}", self.group_size, self.bits))
    }

    fn set_buffers(&self, encoder: &ComputeCommandEncoderRef, out: &Buffer) {
        encoder.set_input_buffer(0, Some(self.w), 0);
        encoder.set_input_buffer(1, Some(self.scales), 0);
        encoder.set_input_buffer(2, Some(self.biases), 0);
        encoder.set_input_buffer(3, Some(self.x.0), self.x.1);
        encoder.set_output_buffer(4, Some(out), 0);
    }
}

/// Which of `x`'s matrices and which expert each product of a gather takes, in the broadcast shape of the two.
pub struct AfqRoutes<'a> {
    pub shape: &'a [usize],
    pub x_rows: &'a Buffer,
    pub x_rows_stride: &'a [usize],
    pub experts: (&'a Buffer, usize),
    pub experts_stride: &'a [usize],
}

fn set_dims(encoder: &ComputeCommandEncoderRef, at: usize, dims: &[usize]) {
    let dims = dims.iter().map(|d| *d as i32).collect::<Vec<_>>();
    <&[i32] as EncoderParam>::set_param(encoder, at, &dims);
}

fn set_strides(encoder: &ComputeCommandEncoderRef, at: usize, strides: &[usize]) {
    let strides = strides.iter().map(|s| *s as i64).collect::<Vec<_>>();
    <&[i64] as EncoderParam>::set_param(encoder, at, &strides);
}

pub fn call_afq_qmm(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    product: &AfqProduct,
    routes: Option<&AfqRoutes>,
    out: &Buffer,
    out_shape: &[usize],
) -> Result<(), MetalKernelError> {
    let x_shape = product.x_shape;
    let d = x_shape[x_shape.len() - 1];
    let o = out_shape[out_shape.len() - 1];
    // a lone weight takes every row of the batch at once, a gather one row a route
    let (b, n) = match routes {
        Some(routes) => (1, routes.shape.iter().product()),
        None => (x_shape.iter().product::<usize>() / d, 1),
    };

    // Batch-size cutoff for qmv* vs qmm_t dispatch at small M.
    let qmv_limit = match device.device_type() {
        MetalDeviceType::Ultra => {
            if d <= 2048 && o <= 2048 {
                32
            } else if d <= 4096 && o <= 4096 {
                18
            } else {
                12
            }
        }
        _ => {
            if d <= 2048 && o <= 2048 {
                18
            } else if d <= 4096 && o <= 4096 {
                12
            } else {
                10
            }
        }
    };

    let suffix = product.suffix()?;
    let gather = if routes.is_some() { "bs_" } else { "" };
    let matrix = b >= qmv_limit;
    let (name, group_dims, width, height) = if matrix {
        let aligned = o.is_multiple_of(32);
        // Prefer the BM=64 BN=32 tile when prefill is large enough.
        let tall = b >= 64 && aligned;
        let (bm, tile) = if tall { (64, "_t_64_32_32") } else { (32, "") };
        let name = format!("qmm_t_{suffix}_alN_{aligned}{tile}");
        (name, (32, 2, 2), o.div_ceil(32), b.div_ceil(bm))
    } else if routes.is_none() && (d == 128 || d == 64) && product.bits.is_power_of_two() {
        let name = format!("qmv_quad_{suffix}_d_{d}");
        (name, (32, 1, 1), o.div_ceil(64), b)
    } else if o.is_multiple_of(8) && d.is_multiple_of(512) {
        (format!("{gather}qmv_fast_{suffix}"), (32, 2, 1), o / 8, b)
    } else {
        (
            format!("{gather}qmv_{suffix}"),
            (32, 2, 1),
            o.div_ceil(8),
            b,
        )
    };

    let pipeline = kernels.load_pipeline(device, &name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoderRef = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    product.set_buffers(encoder, out);
    <i32 as EncoderParam>::set_param(encoder, 5, d as i32);
    <i32 as EncoderParam>::set_param(encoder, 6, o as i32);

    if matrix {
        <i32 as EncoderParam>::set_param(encoder, 7, b as i32);
    }
    if let Some(routes) = routes {
        <i32 as EncoderParam>::set_param(encoder, 7, x_shape.len() as i32 - 2);
        set_dims(encoder, 8, x_shape);
        set_strides(encoder, 9, product.x_stride);
        <i32 as EncoderParam>::set_param(encoder, 10, product.w_shape.len() as i32 - 2);
        set_dims(encoder, 11, product.w_shape);
        set_strides(encoder, 12, product.w_stride);
        set_strides(encoder, 13, product.s_stride);
        set_strides(encoder, 14, product.b_stride);
        <i32 as EncoderParam>::set_param(encoder, 15, routes.shape.len() as i32);
        set_dims(encoder, 16, routes.shape);
        encoder.set_input_buffer(17, Some(routes.x_rows), 0);
        encoder.set_input_buffer(18, Some(routes.experts.0), routes.experts.1);
        set_strides(encoder, 19, routes.x_rows_stride);
        set_strides(encoder, 20, routes.experts_stride);
    }

    let (w, h, depth) = group_dims;
    encoder.dispatch_thread_groups(
        MTLSize {
            width,
            height,
            depth: n,
        },
        MTLSize {
            width: w,
            height: h,
            depth,
        },
    );
    Ok(())
}

/// Split-K AFQ qmm_t of `(m, n, k)`. Writes `[split_k, m, n]` to `out`; caller sums over
/// the leading split_k dim to get the final `[m, n]`.
pub fn call_afq_qmm_splitk(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    product: &AfqProduct,
    out: &Buffer,
    (m, n, k): (usize, usize, usize),
    split_k: usize,
) -> Result<(), MetalKernelError> {
    let group_size = product.group_size;
    assert!(split_k >= 2, "call_afq_qmm_splitk requires split_k >= 2");
    assert_eq!(
        k % (split_k * group_size),
        0,
        "K ({k}) must be divisible by split_k * group_size ({})",
        split_k * group_size
    );
    let aligned = n.is_multiple_of(32);
    let name = format!("qmm_t_splitk_{}_alN_{aligned}", product.suffix()?);
    let pipeline = kernels.load_pipeline(device, &name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoderRef = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    product.set_buffers(encoder, out);
    <i32 as EncoderParam>::set_param(encoder, 5, k as i32);
    <i32 as EncoderParam>::set_param(encoder, 6, n as i32);
    <i32 as EncoderParam>::set_param(encoder, 7, m as i32);
    <i32 as EncoderParam>::set_param(encoder, 8, (k / split_k) as i32);
    <i32 as EncoderParam>::set_param(encoder, 9, (m * n) as i32);

    let group_dims = MTLSize {
        width: 32,
        height: 2,
        depth: 2,
    };
    let grid_dims = MTLSize {
        width: n.div_ceil(32),
        height: m.div_ceil(32),
        depth: split_k,
    };
    encoder.dispatch_thread_groups(grid_dims, group_dims);
    Ok(())
}

/// Fused gate+up qmm_t with GLU activation, all in one dispatch.
/// `act_code`: 0=silu, 1=gelu(tanh), 2=gelu(erf), 3=relu.
#[allow(clippy::too_many_arguments)]
pub fn call_afq_qmm_gate_up(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    ty: DType,
    x: (&Buffer, usize),
    w_gate: &Buffer,
    scales_gate: &Buffer,
    biases_gate: &Buffer,
    w_up: &Buffer,
    scales_up: &Buffer,
    biases_up: &Buffer,
    out: &Buffer,
    m: usize,
    n: usize,
    k: usize,
    bits: usize,
    group_size: usize,
    act_code: u32,
) -> Result<(), MetalKernelError> {
    let type_string = match ty {
        DType::F32 => "float",
        DType::BF16 => "bfloat16_t",
        DType::F16 => "float16_t",
        other => {
            return Err(MetalKernelError::DTypeMismatch {
                expected: vec![DType::F32, DType::F16, DType::BF16],
                got: other,
            });
        }
    };
    let aligned = if n.is_multiple_of(32) {
        "true"
    } else {
        "false"
    };
    let name = format!(
        "qmm_t_gate_up_{type_string}_gs_{group_size}_b_{bits}_act_{act_code}_alN_{aligned}"
    );
    let pipeline = kernels.load_pipeline(device, &name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoderRef = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    encoder.set_input_buffer(0, Some(w_gate), 0);
    encoder.set_input_buffer(1, Some(scales_gate), 0);
    encoder.set_input_buffer(2, Some(biases_gate), 0);
    encoder.set_input_buffer(3, Some(w_up), 0);
    encoder.set_input_buffer(4, Some(scales_up), 0);
    encoder.set_input_buffer(5, Some(biases_up), 0);
    encoder.set_input_buffer(6, Some(x.0), x.1);
    encoder.set_output_buffer(7, Some(out), 0);
    <i32 as EncoderParam>::set_param(encoder, 8, k as i32);
    <i32 as EncoderParam>::set_param(encoder, 9, n as i32);
    <i32 as EncoderParam>::set_param(encoder, 10, m as i32);

    let group = MTLSize {
        width: 32,
        height: 2,
        depth: 2,
    };
    let grid = MTLSize {
        width: n.div_ceil(32),
        height: m.div_ceil(32),
        depth: 1,
    };
    encoder.dispatch_thread_groups(grid, group);
    Ok(())
}

/// Fused QKV qmm_t: single dispatch producing three outputs from three
/// weight matrices. `n_q` and `n_k` must be multiples of 32 (tile width)
/// so no threadgroup straddles two matrices.
#[allow(clippy::too_many_arguments)]
pub fn call_afq_qmm_qkv(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    ty: DType,
    x: (&Buffer, usize),
    w_q: &Buffer,
    scales_q: &Buffer,
    biases_q: &Buffer,
    w_k: &Buffer,
    scales_k: &Buffer,
    biases_k: &Buffer,
    w_v: &Buffer,
    scales_v: &Buffer,
    biases_v: &Buffer,
    q_out: &Buffer,
    k_out: &Buffer,
    v_out: &Buffer,
    m: usize,
    n_q: usize,
    n_k: usize,
    n_v: usize,
    k: usize,
    bits: usize,
    group_size: usize,
) -> Result<(), MetalKernelError> {
    let type_string = match ty {
        DType::F32 => "float",
        DType::BF16 => "bfloat16_t",
        DType::F16 => "float16_t",
        other => {
            return Err(MetalKernelError::DTypeMismatch {
                expected: vec![DType::F32, DType::F16, DType::BF16],
                got: other,
            });
        }
    };
    let name = format!("qmm_t_qkv_{type_string}_gs_{group_size}_b_{bits}");
    let pipeline = kernels.load_pipeline(device, &name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoderRef = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    encoder.set_input_buffer(0, Some(w_q), 0);
    encoder.set_input_buffer(1, Some(scales_q), 0);
    encoder.set_input_buffer(2, Some(biases_q), 0);
    encoder.set_input_buffer(3, Some(w_k), 0);
    encoder.set_input_buffer(4, Some(scales_k), 0);
    encoder.set_input_buffer(5, Some(biases_k), 0);
    encoder.set_input_buffer(6, Some(w_v), 0);
    encoder.set_input_buffer(7, Some(scales_v), 0);
    encoder.set_input_buffer(8, Some(biases_v), 0);
    encoder.set_input_buffer(9, Some(x.0), x.1);
    encoder.set_output_buffer(10, Some(q_out), 0);
    encoder.set_output_buffer(11, Some(k_out), 0);
    encoder.set_output_buffer(12, Some(v_out), 0);
    <i32 as EncoderParam>::set_param(encoder, 13, k as i32);
    <i32 as EncoderParam>::set_param(encoder, 14, n_q as i32);
    <i32 as EncoderParam>::set_param(encoder, 15, n_k as i32);
    <i32 as EncoderParam>::set_param(encoder, 16, n_v as i32);
    <i32 as EncoderParam>::set_param(encoder, 17, m as i32);

    let total_n = n_q + n_k + n_v;
    let group = MTLSize {
        width: 32,
        height: 2,
        depth: 2,
    };
    let grid = MTLSize {
        width: total_n.div_ceil(32),
        height: m.div_ceil(32),
        depth: 1,
    };
    encoder.dispatch_thread_groups(grid, group);
    Ok(())
}
