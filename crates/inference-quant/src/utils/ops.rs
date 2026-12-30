use inference_tensor::{
    CpuStorage, CustomOp1, CustomOp2, DType, Error, Layout, Result, Shape, Tensor, WithDType,
    backend::BackendStorage,
};
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

use std::{
    fmt::Display,
    ops::{BitAnd, BitOr, Shl},
};

#[cfg(feature = "cuda")]
use crate::utils::{ffi, slice_ptr, slice_ptr_mut_on_stream, slice_ptr_on_stream};
#[cfg(feature = "cuda")]
use float8::F8E4M3;
#[cfg(feature = "cuda")]
use inference_tensor::cuda::{CudaStorage, cudarc::driver::DevicePtr};
#[cfg(feature = "cuda")]
use std::ffi::c_void;

struct Leftshift(usize);

impl Leftshift {
    fn leftshift<T: WithDType + Shl<Output = T>>(&self, vs: &[T]) -> Vec<T> {
        let offset = T::from_f64(self.0 as f64);
        vs.into_par_iter().map(|v| *v << offset).collect()
    }
}

impl CustomOp1 for Leftshift {
    fn name(&self) -> &'static str {
        "left"
    }

    fn cpu_fwd(&self, s1: &CpuStorage, l1: &Layout) -> Result<(CpuStorage, Shape)> {
        match s1 {
            CpuStorage::U8(vs1) => {
                let vs1 = match l1.contiguous_offsets() {
                    Some((a, b)) => &vs1[a..b],
                    None => Err(Error::RequiresContiguous { op: "index-add" }.bt())?,
                };
                let result = self.leftshift(vs1);
                let result = CpuStorage::U8(result);
                Ok((result, l1.shape().clone()))
            }
            CpuStorage::I16(vs1) => {
                let vs1 = match l1.contiguous_offsets() {
                    Some((a, b)) => &vs1[a..b],
                    None => Err(Error::RequiresContiguous { op: "index-add" }.bt())?,
                };
                let result = self.leftshift(vs1);
                let result = CpuStorage::I16(result);
                Ok((result, l1.shape().clone()))
            }
            CpuStorage::U32(vs1) => {
                let vs1 = match l1.contiguous_offsets() {
                    Some((a, b)) => &vs1[a..b],
                    None => Err(Error::RequiresContiguous { op: "index-add" }.bt())?,
                };
                let result = self.leftshift(vs1);
                let result = CpuStorage::U32(result);
                Ok((result, l1.shape().clone()))
            }
            CpuStorage::I64(vs1) => {
                let vs1 = match l1.contiguous_offsets() {
                    Some((a, b)) => &vs1[a..b],
                    None => Err(Error::RequiresContiguous { op: "index-add" }.bt())?,
                };
                let result = self.leftshift(vs1);
                let result = CpuStorage::I64(result);
                Ok((result, l1.shape().clone()))
            }
            CpuStorage::I32(vs1) => {
                let vs1 = match l1.contiguous_offsets() {
                    Some((a, b)) => &vs1[a..b],
                    None => Err(Error::RequiresContiguous { op: "index-add" }.bt())?,
                };
                let result = self.leftshift(vs1);
                let result = CpuStorage::I32(result);
                Ok((result, l1.shape().clone()))
            }
            _ => Err(Error::UnsupportedDTypeForOp(s1.dtype(), "leftshift")),
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(&self, s1: &CudaStorage, l1: &Layout) -> Result<(CudaStorage, Shape)> {
        if !l1.is_contiguous() {
            inference_tensor::bail!("Input tensor s1 must be contiguous");
        }
        let dev = s1.device().clone();
        let (d_in1_ptr, _d_guard, elem_count) = match s1.dtype() {
            DType::U8 => {
                let (d_in1, d_in1_guard) = slice_ptr(s1.as_cuda_slice::<u8>()?, l1.start_offset());
                let elem_count = l1.shape().elem_count();
                (d_in1 as *const c_void, d_in1_guard, elem_count)
            }
            DType::I32 => {
                let (d_in1, d_in1_guard) = slice_ptr(s1.as_cuda_slice::<i32>()?, l1.start_offset());
                let elem_count = l1.shape().elem_count();
                (d_in1 as *const c_void, d_in1_guard, elem_count)
            }
            other => {
                return Err(Error::UnsupportedDTypeForOp(other, "leftshift"));
            }
        };
        let dst = match s1.dtype() {
            DType::U8 => {
                let d_out = unsafe { dev.alloc::<u8>(elem_count) }?;
                let (d_out_ptr, d_out_guard) = d_out.device_ptr(d_out.stream());
                unsafe {
                    ffi::leftshift_u8(
                        d_in1_ptr,
                        d_out_ptr as *mut std::ffi::c_void,
                        u32::try_from(elem_count)?,
                        self.0 as i32,
                    )
                };
                drop(d_out_guard);
                CudaStorage::wrap_cuda_slice(d_out, dev)
            }
            DType::I32 => {
                let d_out = unsafe { dev.alloc::<i32>(elem_count) }?;
                let (d_out_ptr, d_out_guard) = d_out.device_ptr(d_out.stream());
                unsafe {
                    ffi::leftshift_i32(
                        d_in1_ptr,
                        d_out_ptr as *mut std::ffi::c_void,
                        u32::try_from(elem_count)?,
                        self.0 as i32,
                    )
                };
                drop(d_out_guard);
                CudaStorage::wrap_cuda_slice(d_out, dev)
            }
            _ => unreachable!(),
        };
        Ok((dst, l1.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &inference_tensor::MetalStorage,
        l1: &Layout,
    ) -> Result<(inference_tensor::MetalStorage, Shape)> {
        if !l1.is_contiguous() {
            inference_tensor::bail!("Input tensor s1 must be contiguous");
        }

        let encoder = s1.device().command_encoder()?;
        encoder.set_label("bitwise-leftshift");

        let device = s1.device();

        let out_shape = l1.shape().clone();

        let output = device.new_buffer(out_shape.elem_count(), s1.dtype(), "bitwise-leftshift")?;

        crate::metal_kernels::call_bitwise_leftshift(
            device.device(),
            &encoder,
            crate::metal_kernels::Kernels::global(),
            s1.dtype(),
            s1.buffer(),
            l1.start_offset() * s1.dtype().size_in_bytes(),
            self.0 as u32,
            out_shape.elem_count(),
            &output,
        )
        .map_err(inference_tensor::Error::wrap)?;

        let newstorage = inference_tensor::MetalStorage::new(
            output,
            device.clone(),
            out_shape.elem_count(),
            s1.dtype(),
        );
        Ok((newstorage, out_shape))
    }
}

pub trait LeftshiftOp {
    fn leftshift(&self, n: usize) -> Result<Tensor>;
}

impl LeftshiftOp for Tensor {
    fn leftshift(&self, n: usize) -> Result<Tensor> {
        self.apply_op1_no_bwd(&Leftshift(n))
    }
}

pub enum BitWiseBinaryOpEnum {
    And,
    Or,
}

impl Display for BitWiseBinaryOpEnum {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BitWiseBinaryOpEnum::And => write!(f, "And"),
            BitWiseBinaryOpEnum::Or => write!(f, "Or"),
        }
    }
}

struct BitWise {
    pub op: BitWiseBinaryOpEnum,
}

impl BitWise {
    pub fn new(op: BitWiseBinaryOpEnum) -> Self {
        Self { op }
    }

    fn bitwise<T: WithDType + BitAnd<Output = T> + BitOr<Output = T>>(
        &self,
        vs1: &[T],
        vs2: &[T],
    ) -> Vec<T> {
        vs1.into_par_iter()
            .zip_eq(vs2)
            .map(|(v1, v2)| match self.op {
                BitWiseBinaryOpEnum::And => *v1 & *v2,
                BitWiseBinaryOpEnum::Or => *v1 | *v2,
            })
            .collect()
    }
}

impl CustomOp2 for BitWise {
    fn name(&self) -> &'static str {
        "bitwise"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        if l1.shape() != l2.shape() || l1.stride() != l2.stride() {
            return Err(Error::ShapeMismatchBinaryOp {
                lhs: l1.shape().clone(),
                rhs: l2.shape().clone(),
                op: "bitwise-op",
            });
        }
        if s1.dtype() != s2.dtype() {
            return Err(Error::DTypeMismatchBinaryOp {
                lhs: s1.dtype(),
                rhs: s2.dtype(),
                op: "bitwise-op",
            });
        }
        if !l1.is_contiguous() {
            inference_tensor::bail!("Input tensor s1 must be contiguous");
        }
        if !l2.is_contiguous() {
            inference_tensor::bail!("Input tensor s2 must be contiguous");
        }

        match s1 {
            CpuStorage::U8(vs1) => {
                let vs2 = s2.as_slice::<u8>().unwrap();
                let vs1 = match l1.contiguous_offsets() {
                    Some((a, b)) => &vs1[a..b],
                    None => Err(Error::RequiresContiguous { op: "index-add" }.bt())?,
                };
                let vs2 = match l2.contiguous_offsets() {
                    Some((a, b)) => &vs2[a..b],
                    None => Err(Error::RequiresContiguous { op: "index-add" }.bt())?,
                };
                let result = self.bitwise(vs1, vs2);
                let result = CpuStorage::U8(result);
                Ok((result, l1.shape().clone()))
            }
            CpuStorage::U32(vs1) => {
                let vs2 = s2.as_slice::<u32>().unwrap();
                let vs1 = match l1.contiguous_offsets() {
                    Some((a, b)) => &vs1[a..b],
                    None => Err(Error::RequiresContiguous { op: "index-add" }.bt())?,
                };
                let vs2 = match l2.contiguous_offsets() {
                    Some((a, b)) => &vs2[a..b],
                    None => Err(Error::RequiresContiguous { op: "index-add" }.bt())?,
                };
                let result = self.bitwise(vs1, vs2);
                let result = CpuStorage::U32(result);
                Ok((result, l1.shape().clone()))
            }
            CpuStorage::I64(vs1) => {
                let vs2 = s2.as_slice::<i64>().unwrap();
                let vs1 = match l1.contiguous_offsets() {
                    Some((a, b)) => &vs1[a..b],
                    None => Err(Error::RequiresContiguous { op: "index-add" }.bt())?,
                };
                let vs2 = match l2.contiguous_offsets() {
                    Some((a, b)) => &vs2[a..b],
                    None => Err(Error::RequiresContiguous { op: "index-add" }.bt())?,
                };
                let result = self.bitwise(vs1, vs2);
                let result = CpuStorage::I64(result);
                Ok((result, l1.shape().clone()))
            }
            CpuStorage::I16(vs1) => {
                let vs2 = s2.as_slice::<i16>().unwrap();
                let vs1 = match l1.contiguous_offsets() {
                    Some((a, b)) => &vs1[a..b],
                    None => Err(Error::RequiresContiguous { op: "index-add" }.bt())?,
                };
                let vs2 = match l2.contiguous_offsets() {
                    Some((a, b)) => &vs2[a..b],
                    None => Err(Error::RequiresContiguous { op: "index-add" }.bt())?,
                };
                let result = self.bitwise(vs1, vs2);
                let result = CpuStorage::I16(result);
                Ok((result, l1.shape().clone()))
            }
            CpuStorage::I32(vs1) => {
                let vs2 = s2.as_slice::<i32>().unwrap();
                let vs1 = match l1.contiguous_offsets() {
                    Some((a, b)) => &vs1[a..b],
                    None => Err(Error::RequiresContiguous { op: "index-add" }.bt())?,
                };
                let vs2 = match l2.contiguous_offsets() {
                    Some((a, b)) => &vs2[a..b],
                    None => Err(Error::RequiresContiguous { op: "index-add" }.bt())?,
                };
                let result = self.bitwise(vs1, vs2);
                let result = CpuStorage::I32(result);
                Ok((result, l1.shape().clone()))
            }
            _ => Err(Error::UnsupportedDTypeForOp(s1.dtype(), "bitwise")),
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &CudaStorage,
        l1: &Layout,
        s2: &CudaStorage,
        l2: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        if l1.shape() != l2.shape() || l1.stride() != l2.stride() {
            return Err(Error::ShapeMismatchBinaryOp {
                lhs: l1.shape().clone(),
                rhs: l2.shape().clone(),
                op: "bitwise-op",
            });
        }
        if s1.dtype() != s2.dtype() {
            return Err(Error::DTypeMismatchBinaryOp {
                lhs: s1.dtype(),
                rhs: s2.dtype(),
                op: "bitwise-op",
            });
        }
        if !l1.is_contiguous() {
            inference_tensor::bail!("Input tensor s1 must be contiguous");
        }
        if !l2.is_contiguous() {
            inference_tensor::bail!("Input tensor s2 must be contiguous");
        }

        let dev = s1.device().clone();
        let (d_in1_ptr, d_in2_ptr, _d_in1_guard, _d_in2_guard, elem_count) = match s1.dtype() {
            DType::U8 => {
                let (d_in1, d_in1_guard) = slice_ptr(s1.as_cuda_slice::<u8>()?, l1.start_offset());
                let (d_in2, d_in2_guard) = slice_ptr(s2.as_cuda_slice::<u8>()?, l2.start_offset());
                let elem_count = l1.shape().elem_count();
                (
                    d_in1 as *const std::ffi::c_void,
                    d_in2 as *const std::ffi::c_void,
                    d_in1_guard,
                    d_in2_guard,
                    elem_count,
                )
            }
            DType::U32 => {
                let (d_in1, d_in1_guard) = slice_ptr(s1.as_cuda_slice::<u32>()?, l1.start_offset());
                let (d_in2, d_in2_guard) = slice_ptr(s2.as_cuda_slice::<u32>()?, l2.start_offset());
                let elem_count = l1.shape().elem_count();
                (
                    d_in1 as *const std::ffi::c_void,
                    d_in2 as *const std::ffi::c_void,
                    d_in1_guard,
                    d_in2_guard,
                    elem_count,
                )
            }
            DType::I64 => {
                let (d_in1, d_in1_guard) = slice_ptr(s1.as_cuda_slice::<i64>()?, l1.start_offset());
                let (d_in2, d_in2_guard) = slice_ptr(s2.as_cuda_slice::<i64>()?, l2.start_offset());
                let elem_count = l1.shape().elem_count();
                (
                    d_in1 as *const std::ffi::c_void,
                    d_in2 as *const std::ffi::c_void,
                    d_in1_guard,
                    d_in2_guard,
                    elem_count,
                )
            }
            DType::I32 => {
                let (d_in1, d_in1_guard) = slice_ptr(s1.as_cuda_slice::<i32>()?, l1.start_offset());
                let (d_in2, d_in2_guard) = slice_ptr(s2.as_cuda_slice::<i32>()?, l2.start_offset());
                let elem_count = l1.shape().elem_count();
                (
                    d_in1 as *const std::ffi::c_void,
                    d_in2 as *const std::ffi::c_void,
                    d_in1_guard,
                    d_in2_guard,
                    elem_count,
                )
            }
            DType::I16 => {
                let (d_in1, d_in1_guard) = slice_ptr(s1.as_cuda_slice::<i16>()?, l1.start_offset());
                let (d_in2, d_in2_guard) = slice_ptr(s2.as_cuda_slice::<i16>()?, l2.start_offset());
                let elem_count = l1.shape().elem_count();
                (
                    d_in1 as *const std::ffi::c_void,
                    d_in2 as *const std::ffi::c_void,
                    d_in1_guard,
                    d_in2_guard,
                    elem_count,
                )
            }
            other => {
                return Err(Error::UnsupportedDTypeForOp(other, "bitwise"));
            }
        };
        let dst = match s1.dtype() {
            DType::U8 => {
                let d_out = unsafe { dev.alloc::<u8>(elem_count) }?;
                let (d_out_ptr, d_out_guard) = d_out.device_ptr(d_out.stream());
                unsafe {
                    match self.op {
                        BitWiseBinaryOpEnum::And => ffi::bitwise_and_u8(
                            d_in1_ptr,
                            d_in2_ptr,
                            d_out_ptr as *mut c_void,
                            u32::try_from(elem_count)?,
                        ),
                        BitWiseBinaryOpEnum::Or => ffi::bitwise_or_u8(
                            d_in1_ptr,
                            d_in2_ptr,
                            d_out_ptr as *mut c_void,
                            u32::try_from(elem_count)?,
                        ),
                    }
                };
                drop(d_out_guard);
                CudaStorage::wrap_cuda_slice(d_out, dev)
            }
            DType::U32 => {
                let d_out = unsafe { dev.alloc::<u32>(elem_count) }?;
                let (d_out_ptr, d_out_guard) = d_out.device_ptr(d_out.stream());
                unsafe {
                    match self.op {
                        BitWiseBinaryOpEnum::And => ffi::bitwise_and_u32(
                            d_in1_ptr,
                            d_in2_ptr,
                            d_out_ptr as *mut c_void,
                            u32::try_from(elem_count)?,
                        ),
                        BitWiseBinaryOpEnum::Or => ffi::bitwise_or_u32(
                            d_in1_ptr,
                            d_in2_ptr,
                            d_out_ptr as *mut c_void,
                            u32::try_from(elem_count)?,
                        ),
                    }
                };
                drop(d_out_guard);
                CudaStorage::wrap_cuda_slice(d_out, dev)
            }
            DType::I64 => {
                let d_out = unsafe { dev.alloc::<i64>(elem_count) }?;
                let (d_out_ptr, d_out_guard) = d_out.device_ptr(d_out.stream());
                unsafe {
                    match self.op {
                        BitWiseBinaryOpEnum::And => ffi::bitwise_and_i64(
                            d_in1_ptr,
                            d_in2_ptr,
                            d_out_ptr as *mut c_void,
                            u32::try_from(elem_count)?,
                        ),
                        BitWiseBinaryOpEnum::Or => ffi::bitwise_or_i64(
                            d_in1_ptr,
                            d_in2_ptr,
                            d_out_ptr as *mut c_void,
                            u32::try_from(elem_count)?,
                        ),
                    }
                };
                drop(d_out_guard);
                CudaStorage::wrap_cuda_slice(d_out, dev)
            }
            DType::I32 => {
                let d_out = unsafe { dev.alloc::<i32>(elem_count) }?;
                let (d_out_ptr, d_out_guard) = d_out.device_ptr(d_out.stream());
                unsafe {
                    match self.op {
                        BitWiseBinaryOpEnum::And => ffi::bitwise_and_i32(
                            d_in1_ptr,
                            d_in2_ptr,
                            d_out_ptr as *mut c_void,
                            u32::try_from(elem_count)?,
                        ),
                        BitWiseBinaryOpEnum::Or => ffi::bitwise_or_i32(
                            d_in1_ptr,
                            d_in2_ptr,
                            d_out_ptr as *mut c_void,
                            u32::try_from(elem_count)?,
                        ),
                    }
                };
                drop(d_out_guard);
                CudaStorage::wrap_cuda_slice(d_out, dev)
            }
            _ => unreachable!(),
        };
        Ok((dst, l1.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &inference_tensor::MetalStorage,
        l1: &Layout,
        s2: &inference_tensor::MetalStorage,
        l2: &Layout,
    ) -> Result<(inference_tensor::MetalStorage, Shape)> {
        if l1.shape() != l2.shape() || l1.stride() != l2.stride() {
            return Err(Error::ShapeMismatchBinaryOp {
                lhs: l1.shape().clone(),
                rhs: l2.shape().clone(),
                op: "bitwise-op",
            });
        }
        if s1.dtype() != s2.dtype() {
            return Err(Error::DTypeMismatchBinaryOp {
                lhs: s1.dtype(),
                rhs: s2.dtype(),
                op: "bitwise-op",
            });
        }
        if !l1.is_contiguous() {
            inference_tensor::bail!("Input tensor s1 must be contiguous");
        }
        if !l2.is_contiguous() {
            inference_tensor::bail!("Input tensor s2 must be contiguous");
        }

        let encoder = s1.device().command_encoder()?;
        encoder.set_label("bitwise-op");

        let device = s1.device();

        let out_shape = l1.shape().clone();

        let output = device.new_buffer(out_shape.elem_count(), s1.dtype(), "bitwise-op")?;

        match self.op {
            BitWiseBinaryOpEnum::Or => crate::metal_kernels::call_bitwise_or(
                device.device(),
                &encoder,
                crate::metal_kernels::Kernels::global(),
                s1.dtype(),
                s1.buffer(),
                s2.buffer(),
                l1.start_offset() * s1.dtype().size_in_bytes(),
                l2.start_offset() * s2.dtype().size_in_bytes(),
                out_shape.elem_count(),
                &output,
            )
            .map_err(inference_tensor::Error::wrap)?,
            BitWiseBinaryOpEnum::And => crate::metal_kernels::call_bitwise_and(
                device.device(),
                &encoder,
                crate::metal_kernels::Kernels::global(),
                s1.dtype(),
                s1.buffer(),
                s2.buffer(),
                l1.start_offset() * s1.dtype().size_in_bytes(),
                l2.start_offset() * s2.dtype().size_in_bytes(),
                out_shape.elem_count(),
                &output,
            )
            .map_err(inference_tensor::Error::wrap)?,
        }

        let newstorage = inference_tensor::MetalStorage::new(
            output,
            device.clone(),
            out_shape.elem_count(),
            s1.dtype(),
        );
        Ok((newstorage, out_shape))
    }
}

pub trait BitWiseOp {
    fn bitwise_and(&self, rhs: &Tensor) -> Result<Tensor>;
    fn bitwise_or(&self, rhs: &Tensor) -> Result<Tensor>;
}

impl BitWiseOp for Tensor {
    fn bitwise_and(&self, rhs: &Tensor) -> Result<Tensor> {
        self.apply_op2_no_bwd(rhs, &BitWise::new(BitWiseBinaryOpEnum::And))
    }

    fn bitwise_or(&self, rhs: &Tensor) -> Result<Tensor> {
        self.apply_op2_no_bwd(rhs, &BitWise::new(BitWiseBinaryOpEnum::Or))
    }
}

struct NonZero;

impl NonZero {
    // Sequential version
    fn nonzero<T: WithDType>(&self, vs: &[T], layout: &Layout) -> Vec<u32> {
        let n = layout.dims().len();
        let mut result = Vec::new();
        let mut indices = vec![0u32; n];
        for (i, v) in vs.iter().enumerate() {
            if !v.is_zero() {
                let mut idx = i;
                for (dim_index, dim) in layout.dims().iter().enumerate().rev() {
                    let d = idx % dim;
                    indices[dim_index] = u32::try_from(d).unwrap();
                    idx /= dim;
                }
                result.extend_from_slice(&indices);
            }
        }
        result
    }
}

#[cfg(all(feature = "cuda", not(cuda_ge_13000)))]
mod cuda_ops_cccl2 {
    use super::*;

    pub(super) fn count_nonzero_cuda(
        dtype: inference_tensor::DType,
        d_in: *const c_void,
        n: u32,
        stream: inference_tensor::cuda::cudarc::driver::sys::CUstream,
    ) -> u32 {
        unsafe {
            match dtype {
                inference_tensor::DType::U8 => ffi::count_nonzero_u8(d_in, n, stream),
                inference_tensor::DType::U32 => ffi::count_nonzero_u32(d_in, n, stream),
                inference_tensor::DType::I64 => ffi::count_nonzero_i64(d_in, n, stream),
                inference_tensor::DType::I16 => ffi::count_nonzero_i16(d_in, n, stream),
                inference_tensor::DType::I32 => ffi::count_nonzero_i32(d_in, n, stream),
                inference_tensor::DType::BF16 => ffi::count_nonzero_bf16(d_in, n, stream),
                inference_tensor::DType::F16 => ffi::count_nonzero_f16(d_in, n, stream),
                inference_tensor::DType::F32 => ffi::count_nonzero_f32(d_in, n, stream),
                inference_tensor::DType::F64 => ffi::count_nonzero_f64(d_in, n, stream),
                _ => unreachable!(),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn nonzero_cuda(
        dtype: inference_tensor::DType,
        d_in: *const c_void,
        n: u32,
        num_nonzero: u32,
        dims: *const c_void,
        num_dims: u32,
        d_out: *mut c_void,
        stream: inference_tensor::cuda::cudarc::driver::sys::CUstream,
    ) {
        unsafe {
            match dtype {
                inference_tensor::DType::U8 => {
                    ffi::nonzero_u8(d_in, n, num_nonzero, dims, num_dims, d_out, stream)
                }
                inference_tensor::DType::U32 => {
                    ffi::nonzero_u32(d_in, n, num_nonzero, dims, num_dims, d_out, stream)
                }
                inference_tensor::DType::I64 => {
                    ffi::nonzero_i64(d_in, n, num_nonzero, dims, num_dims, d_out, stream)
                }
                inference_tensor::DType::I32 => {
                    ffi::nonzero_i32(d_in, n, num_nonzero, dims, num_dims, d_out, stream)
                }
                inference_tensor::DType::I16 => {
                    ffi::nonzero_i16(d_in, n, num_nonzero, dims, num_dims, d_out, stream)
                }
                inference_tensor::DType::BF16 => {
                    ffi::nonzero_bf16(d_in, n, num_nonzero, dims, num_dims, d_out, stream)
                }
                inference_tensor::DType::F16 => {
                    ffi::nonzero_f16(d_in, n, num_nonzero, dims, num_dims, d_out, stream)
                }
                inference_tensor::DType::F32 => {
                    ffi::nonzero_f32(d_in, n, num_nonzero, dims, num_dims, d_out, stream)
                }
                inference_tensor::DType::F64 => {
                    ffi::nonzero_f64(d_in, n, num_nonzero, dims, num_dims, d_out, stream)
                }
                _ => unreachable!(),
            }
        }
    }
}

#[cfg(all(feature = "cuda", cuda_ge_13000))]
mod cuda_ops_cccl3 {
    use super::*;

    pub(super) fn count_nonzero_cuda(
        dtype: inference_tensor::DType,
        d_in: *const c_void,
        n: u32,
        stream: inference_tensor::cuda::cudarc::driver::sys::CUstream,
    ) -> u32 {
        unsafe {
            match dtype {
                inference_tensor::DType::U8 => ffi::count_nonzero_u8(d_in, n, stream),
                inference_tensor::DType::U32 => ffi::count_nonzero_u32(d_in, n, stream),
                inference_tensor::DType::I64 => ffi::count_nonzero_i64(d_in, n, stream),
                inference_tensor::DType::I16 => ffi::count_nonzero_i16(d_in, n, stream),
                inference_tensor::DType::I32 => ffi::count_nonzero_i32(d_in, n, stream),
                inference_tensor::DType::BF16 => ffi::count_nonzero_bf16(d_in, n, stream),
                inference_tensor::DType::F16 => ffi::count_nonzero_f16(d_in, n, stream),
                inference_tensor::DType::F32 => ffi::count_nonzero_f32(d_in, n, stream),
                inference_tensor::DType::F64 => ffi::count_nonzero_f64(d_in, n, stream),
                _ => unreachable!(),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn nonzero_cuda(
        dtype: inference_tensor::DType,
        d_in: *const c_void,
        n: u32,
        num_nonzero: u32,
        dims: *const c_void,
        num_dims: u32,
        d_out: *mut c_void,
        stream: inference_tensor::cuda::cudarc::driver::sys::CUstream,
    ) {
        unsafe {
            match dtype {
                inference_tensor::DType::U8 => {
                    ffi::nonzero_u8(d_in, n, num_nonzero, dims, num_dims, d_out, stream)
                }
                inference_tensor::DType::U32 => {
                    ffi::nonzero_u32(d_in, n, num_nonzero, dims, num_dims, d_out, stream)
                }
                inference_tensor::DType::I64 => {
                    ffi::nonzero_i64(d_in, n, num_nonzero, dims, num_dims, d_out, stream)
                }
                inference_tensor::DType::I32 => {
                    ffi::nonzero_i32(d_in, n, num_nonzero, dims, num_dims, d_out, stream)
                }
                inference_tensor::DType::I16 => {
                    ffi::nonzero_i16(d_in, n, num_nonzero, dims, num_dims, d_out, stream)
                }
                inference_tensor::DType::BF16 => {
                    ffi::nonzero_bf16(d_in, n, num_nonzero, dims, num_dims, d_out, stream)
                }
                inference_tensor::DType::F16 => {
                    ffi::nonzero_f16(d_in, n, num_nonzero, dims, num_dims, d_out, stream)
                }
                inference_tensor::DType::F32 => {
                    ffi::nonzero_f32(d_in, n, num_nonzero, dims, num_dims, d_out, stream)
                }
                inference_tensor::DType::F64 => {
                    ffi::nonzero_f64(d_in, n, num_nonzero, dims, num_dims, d_out, stream)
                }
                _ => unreachable!(),
            }
        }
    }
}

#[cfg(all(feature = "cuda", not(cuda_ge_13000)))]
use cuda_ops_cccl2::{count_nonzero_cuda, nonzero_cuda};
#[cfg(all(feature = "cuda", cuda_ge_13000))]
use cuda_ops_cccl3::{count_nonzero_cuda, nonzero_cuda};

impl CustomOp1 for NonZero {
    fn name(&self) -> &'static str {
        "nonzero"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        if !layout.is_contiguous() {
            return Err(Error::RequiresContiguous { op: "nonzero" });
        }
        let result = match storage {
            inference_tensor::CpuStorage::U8(vs) => self.nonzero(vs, layout),
            inference_tensor::CpuStorage::U32(vs) => self.nonzero(vs, layout),
            inference_tensor::CpuStorage::I16(vs) => self.nonzero(vs, layout),
            inference_tensor::CpuStorage::I32(vs) => self.nonzero(vs, layout),
            inference_tensor::CpuStorage::I64(vs) => self.nonzero(vs, layout),
            inference_tensor::CpuStorage::BF16(vs) => self.nonzero(vs, layout),
            inference_tensor::CpuStorage::F16(vs) => self.nonzero(vs, layout),
            inference_tensor::CpuStorage::F32(vs) => self.nonzero(vs, layout),
            inference_tensor::CpuStorage::F64(vs) => self.nonzero(vs, layout),
            _ => unreachable!(),
        };
        let index_len = layout.dims().len();
        let result_len = result.len() / index_len;
        let result = CpuStorage::U32(result);
        let shape = Shape::from_dims(&[result_len, index_len]);
        Ok((result, shape))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        storage: &inference_tensor::CudaStorage,
        layout: &Layout,
    ) -> Result<(inference_tensor::CudaStorage, Shape)> {
        if !layout.is_contiguous() {
            return Err(inference_tensor::Error::RequiresContiguous { op: "nonzero" });
        }
        let dev = storage.device().clone();
        let (d_in, _d_in_guard) = match storage.dtype() {
            inference_tensor::DType::U8 => {
                let slice = storage.as_cuda_slice::<u8>()?;
                let (d_in, d_in_guard) = slice_ptr(slice, 0);
                (d_in as *const std::ffi::c_void, d_in_guard)
            }
            inference_tensor::DType::U32 => {
                let slice = storage.as_cuda_slice::<u32>()?;
                let (d_in, d_in_guard) = slice_ptr(slice, 0);
                (d_in as *const std::ffi::c_void, d_in_guard)
            }
            inference_tensor::DType::I32 => {
                let slice = storage.as_cuda_slice::<i32>()?;
                let (d_in, d_in_guard) = slice_ptr(slice, 0);
                (d_in as *const std::ffi::c_void, d_in_guard)
            }
            inference_tensor::DType::I16 => {
                let slice = storage.as_cuda_slice::<i16>()?;
                let (d_in, d_in_guard) = slice_ptr(slice, 0);
                (d_in as *const std::ffi::c_void, d_in_guard)
            }
            inference_tensor::DType::I64 => {
                let slice = storage.as_cuda_slice::<i64>()?;
                let (d_in, d_in_guard) = slice_ptr(slice, 0);
                (d_in as *const std::ffi::c_void, d_in_guard)
            }
            inference_tensor::DType::BF16 => {
                let slice = storage.as_cuda_slice::<half::bf16>()?;
                let (d_in, d_in_guard) = slice_ptr(slice, 0);
                (d_in as *const std::ffi::c_void, d_in_guard)
            }
            inference_tensor::DType::F16 => {
                let slice = storage.as_cuda_slice::<half::f16>()?;
                let (d_in, d_in_guard) = slice_ptr(slice, 0);
                (d_in as *const std::ffi::c_void, d_in_guard)
            }
            inference_tensor::DType::F32 => {
                let slice = storage.as_cuda_slice::<f32>()?;
                let (d_in, d_in_guard) = slice_ptr(slice, 0);
                (d_in as *const std::ffi::c_void, d_in_guard)
            }
            inference_tensor::DType::F64 => {
                let slice = storage.as_cuda_slice::<f64>()?;
                let (d_in, d_in_guard) = slice_ptr(slice, 0);
                (d_in as *const std::ffi::c_void, d_in_guard)
            }
            _ => unreachable!(),
        };
        let n = layout.shape().elem_count();

        let num_nonzero = count_nonzero_cuda(
            storage.dtype(),
            d_in,
            u32::try_from(n)?,
            dev.cuda_stream().cu_stream(),
        );
        let d_out = unsafe { dev.alloc::<u32>(num_nonzero as usize * layout.dims().len()) }
            .map_err(|_| Error::Msg("Failed to allocate memory for nonzero result".to_string()))?;
        if num_nonzero != 0 {
            let (d_out, _d_out_guard) = d_out.device_ptr(d_out.stream());
            let dims = layout
                .dims()
                .iter()
                .map(|&x| u32::try_from(x).unwrap())
                .collect::<Vec<u32>>();
            let mut d_dims = unsafe { dev.alloc::<u32>(dims.len()) }?;
            dev.memcpy_htod(&dims, &mut d_dims)?;
            let (d_dims_ptr, _d_dims_guard) = d_dims.device_ptr(d_dims.stream());
            nonzero_cuda(
                storage.dtype(),
                d_in,
                u32::try_from(n)?,
                num_nonzero,
                d_dims_ptr as *const c_void,
                u32::try_from(layout.dims().len())?,
                d_out as *mut c_void,
                dev.cuda_stream().cu_stream(),
            );
        }
        let shape = Shape::from_dims(&[num_nonzero as usize, layout.dims().len()]);
        let dst = inference_tensor::CudaStorage::wrap_cuda_slice(d_out, dev);
        Ok((dst, shape))
    }
}

pub trait NonZeroOp {
    fn nonzero(&self) -> Result<Tensor>;
}

impl NonZeroOp for Tensor {
    #[cfg(feature = "metal")]
    fn nonzero(&self) -> Result<Tensor> {
        if !self.is_contiguous() {
            return Err(inference_tensor::Error::RequiresContiguous { op: "nonzero" });
        }
        if self.device().is_vulkan() {
            return inference_tensor::vulkan::nonzero(self);
        }
        let original_device = self.device();
        self.to_device(&inference_tensor::Device::Cpu)?
            .apply_op1_no_bwd(&NonZero)?
            .to_device(original_device)
    }

    #[cfg(not(feature = "metal"))]
    fn nonzero(&self) -> Result<Tensor> {
        if !self.is_contiguous() {
            return Err(inference_tensor::Error::RequiresContiguous { op: "nonzero" });
        }
        if self.device().is_vulkan() {
            return inference_tensor::vulkan::nonzero(self);
        }
        self.apply_op1_no_bwd(&NonZero)
    }
}

/// Fused GPT-OSS SwiGLU activation
/// Formula: output = (clamp(up, -limit, limit) + 1) * gate_clamped * sigmoid(gate_clamped * alpha)
/// where gate_clamped = min(gate, limit)
#[cfg(feature = "cuda")]
pub fn gptoss_swiglu_fused(gate: &Tensor, up: &Tensor, alpha: f32, limit: f32) -> Result<Tensor> {
    use half::{bf16, f16};

    let gate = gate.contiguous()?;
    let up = up.contiguous()?;
    let gate = if !gate.layout().start_offset().is_multiple_of(4) {
        gate.copy()?
    } else {
        gate
    };
    let up = if !up.layout().start_offset().is_multiple_of(4) {
        up.copy()?
    } else {
        up
    };

    if gate.shape() != up.shape() {
        inference_tensor::bail!(
            "gptoss_swiglu: gate and up must have same shape, got {:?} vs {:?}",
            gate.shape(),
            up.shape()
        );
    }

    let device = match gate.device() {
        inference_tensor::Device::Cuda(dev) => dev,
        _ => inference_tensor::bail!("gptoss_swiglu requires CUDA device"),
    };

    let n_elements = gate.elem_count();
    let dtype = gate.dtype();

    let (gate_storage, gate_layout) = gate.storage_and_layout();
    let (up_storage, up_layout) = up.storage_and_layout();
    let gate_offset = gate_layout.start_offset();
    let up_offset = up_layout.start_offset();

    let gate_cuda = match &*gate_storage {
        inference_tensor::Storage::Cuda(s) => s,
        _ => inference_tensor::bail!("Expected CUDA storage for gate"),
    };
    let up_cuda = match &*up_storage {
        inference_tensor::Storage::Cuda(s) => s,
        _ => inference_tensor::bail!("Expected CUDA storage for up"),
    };

    let stream = device.cuda_stream().cu_stream();

    match dtype {
        DType::F16 => {
            let output = device.alloc_zeros::<f16>(n_elements)?;
            let gate_slice = gate_cuda.as_cuda_slice::<f16>()?;
            let up_slice = up_cuda.as_cuda_slice::<f16>()?;

            let (gate_ptr, _g_guard) = slice_ptr(gate_slice, gate_offset);
            let (up_ptr, _u_guard) = slice_ptr(up_slice, up_offset);
            let (out_ptr, _o_guard) = slice_ptr(&output, 0);

            unsafe {
                ffi::gptoss_swiglu_f16(
                    gate_ptr as *const c_void,
                    up_ptr as *const c_void,
                    out_ptr as *mut c_void,
                    n_elements as u32,
                    alpha,
                    limit,
                    stream,
                );
            }

            drop(_o_guard);
            let out_storage = CudaStorage::wrap_cuda_slice(output, device.clone());
            Ok(Tensor::from((
                inference_tensor::Storage::Cuda(out_storage),
                gate.shape().clone(),
            )))
        }
        DType::BF16 => {
            let output = device.alloc_zeros::<bf16>(n_elements)?;
            let gate_slice = gate_cuda.as_cuda_slice::<bf16>()?;
            let up_slice = up_cuda.as_cuda_slice::<bf16>()?;

            let (gate_ptr, _g_guard) = slice_ptr(gate_slice, gate_offset);
            let (up_ptr, _u_guard) = slice_ptr(up_slice, up_offset);
            let (out_ptr, _o_guard) = slice_ptr(&output, 0);

            unsafe {
                ffi::gptoss_swiglu_bf16(
                    gate_ptr as *const c_void,
                    up_ptr as *const c_void,
                    out_ptr as *mut c_void,
                    n_elements as u32,
                    alpha,
                    limit,
                    stream,
                );
            }

            drop(_o_guard);
            let out_storage = CudaStorage::wrap_cuda_slice(output, device.clone());
            Ok(Tensor::from((
                inference_tensor::Storage::Cuda(out_storage),
                gate.shape().clone(),
            )))
        }
        DType::F32 => {
            let output = device.alloc_zeros::<f32>(n_elements)?;
            let gate_slice = gate_cuda.as_cuda_slice::<f32>()?;
            let up_slice = up_cuda.as_cuda_slice::<f32>()?;

            let (gate_ptr, _g_guard) = slice_ptr(gate_slice, gate_offset);
            let (up_ptr, _u_guard) = slice_ptr(up_slice, up_offset);
            let (out_ptr, _o_guard) = slice_ptr(&output, 0);

            unsafe {
                ffi::gptoss_swiglu_f32(
                    gate_ptr as *const c_void,
                    up_ptr as *const c_void,
                    out_ptr as *mut c_void,
                    n_elements as u32,
                    alpha,
                    limit,
                    stream,
                );
            }

            drop(_o_guard);
            let out_storage = CudaStorage::wrap_cuda_slice(output, device.clone());
            Ok(Tensor::from((
                inference_tensor::Storage::Cuda(out_storage),
                gate.shape().clone(),
            )))
        }
        _ => inference_tensor::bail!("gptoss_swiglu: unsupported dtype {:?}", dtype),
    }
}

/// Fused softmax with sinks for GPT-OSS attention.
///
/// This computes softmax over attention logits while including a per-head "sink" value
/// in the normalization, then drops the sink from the output.
///
/// Args:
///   logits: [batch, heads, q_len, k_len] - attention scores (q @ k.T * scale)
///   sinks: [heads] - per-head sink values
///   mask: Optional [batch, 1, q_len, k_len] - attention mask (0 = attend, -inf = mask)
///
/// Returns: [batch, heads, q_len, k_len] - softmax probabilities (sink dropped from normalization)
struct SoftmaxWithSinks {
    sinks: Tensor,
    num_heads: usize,
    q_len: usize,
    k_len: usize,
}

impl CustomOp1 for SoftmaxWithSinks {
    fn name(&self) -> &'static str {
        "softmax-with-sinks"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        use half::{bf16, f16};

        let out_shape = layout.shape().clone();
        let total_rows = out_shape.elem_count() / self.k_len;
        let k_len = self.k_len;
        let num_heads = self.num_heads;
        let q_len = self.q_len;
        let offset = layout.start_offset();

        let sinks_data = self.sinks.storage_and_layout();
        let sinks_cpu = match &*sinks_data.0 {
            inference_tensor::Storage::Cpu(s) => s,
            _ => inference_tensor::bail!("softmax_with_sinks cpu_fwd: sinks must be on CPU"),
        };
        let sinks_offset = sinks_data.1.start_offset();

        match storage.dtype() {
            DType::F32 => {
                let logits = storage.as_slice::<f32>()?;
                let sinks_vals = sinks_cpu.as_slice::<f32>()?;

                let mut result = vec![0f32; total_rows * k_len];
                result
                    .par_chunks_mut(k_len)
                    .enumerate()
                    .for_each(|(row, out_row)| {
                        let h = (row / q_len) % num_heads;
                        let sink_val = sinks_vals[sinks_offset + h];
                        let row_start = offset + row * k_len;

                        let mut max_val = sink_val;
                        for k in 0..k_len {
                            let v = logits[row_start + k];
                            if v > max_val {
                                max_val = v;
                            }
                        }

                        let mut sum = (sink_val - max_val).exp();
                        for k in 0..k_len {
                            let e = (logits[row_start + k] - max_val).exp();
                            out_row[k] = e;
                            sum += e;
                        }

                        let inv_sum = 1.0 / sum;
                        for item in out_row.iter_mut().take(k_len) {
                            *item *= inv_sum;
                        }
                    });

                Ok((CpuStorage::F32(result), out_shape))
            }
            DType::F16 => {
                let logits = storage.as_slice::<f16>()?;
                let sinks_vals = sinks_cpu.as_slice::<f16>()?;

                let mut result = vec![f16::ZERO; total_rows * k_len];
                result
                    .par_chunks_mut(k_len)
                    .enumerate()
                    .for_each(|(row, out_row)| {
                        let h = (row / q_len) % num_heads;
                        let sink_val = sinks_vals[sinks_offset + h].to_f32();
                        let row_start = offset + row * k_len;

                        let mut max_val = sink_val;
                        for k in 0..k_len {
                            let v = logits[row_start + k].to_f32();
                            if v > max_val {
                                max_val = v;
                            }
                        }

                        let mut sum = (sink_val - max_val).exp();
                        for k in 0..k_len {
                            let e = (logits[row_start + k].to_f32() - max_val).exp();
                            out_row[k] = f16::from_f32(e);
                            sum += e;
                        }

                        let inv_sum = 1.0f32 / sum;
                        for item in out_row.iter_mut().take(k_len) {
                            *item = f16::from_f32(item.to_f32() * inv_sum);
                        }
                    });

                Ok((CpuStorage::F16(result), out_shape))
            }
            DType::BF16 => {
                let logits = storage.as_slice::<bf16>()?;
                let sinks_vals = sinks_cpu.as_slice::<bf16>()?;

                let mut result = vec![bf16::ZERO; total_rows * k_len];
                result
                    .par_chunks_mut(k_len)
                    .enumerate()
                    .for_each(|(row, out_row)| {
                        let h = (row / q_len) % num_heads;
                        let sink_val = sinks_vals[sinks_offset + h].to_f32();
                        let row_start = offset + row * k_len;

                        let mut max_val = sink_val;
                        for k in 0..k_len {
                            let v = logits[row_start + k].to_f32();
                            if v > max_val {
                                max_val = v;
                            }
                        }

                        let mut sum = (sink_val - max_val).exp();
                        for k in 0..k_len {
                            let e = (logits[row_start + k].to_f32() - max_val).exp();
                            out_row[k] = bf16::from_f32(e);
                            sum += e;
                        }

                        let inv_sum = 1.0f32 / sum;
                        for item in out_row.iter_mut().take(k_len) {
                            *item = bf16::from_f32(item.to_f32() * inv_sum);
                        }
                    });

                Ok((CpuStorage::BF16(result), out_shape))
            }
            other => inference_tensor::bail!("softmax_with_sinks: unsupported dtype {:?}", other),
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(&self, storage: &CudaStorage, layout: &Layout) -> Result<(CudaStorage, Shape)> {
        use half::{bf16, f16};

        let device = storage.device();
        let dtype = storage.dtype();
        let n_elements = layout.shape().elem_count();
        let out_shape = layout.shape().clone();
        let stream = device.cuda_stream();
        let stream_raw = stream.cu_stream();
        let logits_offset = layout.start_offset();

        let batch_size = out_shape.dims()[0];

        let sinks_data = self.sinks.storage_and_layout();
        let sinks_cuda = match &*sinks_data.0 {
            inference_tensor::Storage::Cuda(s) => s,
            _ => inference_tensor::bail!("softmax_with_sinks cuda_fwd: sinks must be on CUDA"),
        };
        let sinks_offset = sinks_data.1.start_offset();

        match dtype {
            DType::F16 => {
                let mut output = device.alloc_zeros::<f16>(n_elements)?;
                let logits_slice = storage.as_cuda_slice::<f16>()?;
                let sinks_slice = sinks_cuda.as_cuda_slice::<f16>()?;

                let (logits_ptr, _l_guard) =
                    slice_ptr_on_stream(logits_slice, logits_offset, &stream);
                let (sinks_ptr, _s_guard) = slice_ptr_on_stream(sinks_slice, sinks_offset, &stream);
                let (out_ptr, _o_guard) = slice_ptr_mut_on_stream(&mut output, 0, &stream);

                unsafe {
                    ffi::softmax_with_sinks_f16(
                        logits_ptr as *const c_void,
                        sinks_ptr as *const c_void,
                        std::ptr::null(), // mask pre-applied
                        out_ptr as *mut c_void,
                        batch_size as i32,
                        self.num_heads as i32,
                        self.q_len as i32,
                        self.k_len as i32,
                        1.0,
                        stream_raw,
                    );
                }

                drop(_o_guard);
                let out_storage = CudaStorage::wrap_cuda_slice(output, device.clone());
                Ok((out_storage, out_shape))
            }
            DType::BF16 => {
                let mut output = device.alloc_zeros::<bf16>(n_elements)?;
                let logits_slice = storage.as_cuda_slice::<bf16>()?;
                let sinks_slice = sinks_cuda.as_cuda_slice::<bf16>()?;

                let (logits_ptr, _l_guard) =
                    slice_ptr_on_stream(logits_slice, logits_offset, &stream);
                let (sinks_ptr, _s_guard) = slice_ptr_on_stream(sinks_slice, sinks_offset, &stream);
                let (out_ptr, _o_guard) = slice_ptr_mut_on_stream(&mut output, 0, &stream);

                unsafe {
                    ffi::softmax_with_sinks_bf16(
                        logits_ptr as *const c_void,
                        sinks_ptr as *const c_void,
                        std::ptr::null(),
                        out_ptr as *mut c_void,
                        batch_size as i32,
                        self.num_heads as i32,
                        self.q_len as i32,
                        self.k_len as i32,
                        1.0,
                        stream_raw,
                    );
                }

                drop(_o_guard);
                let out_storage = CudaStorage::wrap_cuda_slice(output, device.clone());
                Ok((out_storage, out_shape))
            }
            DType::F32 => {
                let mut output = unsafe { device.alloc::<f32>(n_elements) }?;
                let logits_slice = storage.as_cuda_slice::<f32>()?;
                let sinks_slice = sinks_cuda.as_cuda_slice::<f32>()?;

                let (logits_ptr, _l_guard) =
                    slice_ptr_on_stream(logits_slice, logits_offset, &stream);
                let (sinks_ptr, _s_guard) = slice_ptr_on_stream(sinks_slice, sinks_offset, &stream);
                let (out_ptr, _o_guard) = slice_ptr_mut_on_stream(&mut output, 0, &stream);

                unsafe {
                    ffi::softmax_with_sinks_f32(
                        logits_ptr as *const c_void,
                        sinks_ptr as *const c_void,
                        std::ptr::null(),
                        out_ptr as *mut c_void,
                        batch_size as i32,
                        self.num_heads as i32,
                        self.q_len as i32,
                        self.k_len as i32,
                        1.0,
                        stream_raw,
                    );
                }

                drop(_o_guard);
                let out_storage = CudaStorage::wrap_cuda_slice(output, device.clone());
                Ok((out_storage, out_shape))
            }
            _ => inference_tensor::bail!("softmax_with_sinks: unsupported dtype {:?}", dtype),
        }
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        storage: &inference_tensor::MetalStorage,
        layout: &Layout,
    ) -> Result<(inference_tensor::MetalStorage, Shape)> {
        let dtype = storage.dtype();
        let n_elements = layout.shape().elem_count();
        let out_shape = layout.shape().clone();
        let total_rows = n_elements / self.k_len;

        let device = storage.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("softmax-with-sinks");

        let output = device.new_buffer(n_elements, dtype, "softmax-with-sinks-output")?;

        let sinks_data = self.sinks.storage_and_layout();
        let sinks_metal = match &*sinks_data.0 {
            inference_tensor::Storage::Metal(s) => s,
            _ => inference_tensor::bail!("softmax_with_sinks metal_fwd: sinks must be on Metal"),
        };
        let sinks_offset = sinks_data.1.start_offset() * self.sinks.dtype().size_in_bytes();

        crate::metal_kernels::call_softmax_with_sinks(
            device.device(),
            &encoder,
            crate::metal_kernels::Kernels::global(),
            dtype,
            storage.buffer(),
            layout.start_offset() * dtype.size_in_bytes(),
            sinks_metal.buffer(),
            sinks_offset,
            &output,
            self.num_heads as u32,
            self.q_len as u32,
            self.k_len as u32,
            total_rows,
        )
        .map_err(inference_tensor::Error::wrap)?;

        let newstorage =
            inference_tensor::MetalStorage::new(output, device.clone(), n_elements, dtype);
        Ok((newstorage, out_shape))
    }
}

pub fn softmax_with_sinks(
    logits: &Tensor,
    sinks: &Tensor,
    mask: Option<&Tensor>,
) -> Result<Tensor> {
    let logits = if let Some(mask) = mask {
        logits.broadcast_add(mask)?
    } else {
        logits.clone()
    };
    let logits = logits.contiguous()?;
    let sinks = sinks.contiguous()?;

    let dims = logits.dims();
    if dims.len() != 4 {
        inference_tensor::bail!(
            "softmax_with_sinks: expected logits to have 4 dims [b, h, q, k], got {:?}",
            dims
        );
    }

    let num_heads = dims[1];
    let q_len = dims[2];
    let k_len = dims[3];

    if sinks.dims() != [num_heads] {
        inference_tensor::bail!(
            "softmax_with_sinks: expected sinks shape [{}], got {:?}",
            num_heads,
            sinks.dims()
        );
    }

    // Vulkan has no kernel of its own: the sink as one more logit a row, softmaxed with the keys, then dropped
    if logits.device().is_vulkan() {
        let batch = dims[0];
        let sinks = sinks
            .to_dtype(logits.dtype())?
            .reshape((1, num_heads, 1, 1))?
            .broadcast_as((batch, num_heads, q_len, 1))?;
        let rows = Tensor::cat(&[&logits, &sinks], 3)?.contiguous()?;
        return inference_tensor::nn::ops::softmax_last_dim(&rows)?.narrow(3, 0, k_len);
    }
    logits.apply_op1_no_bwd(&SoftmaxWithSinks {
        sinks: sinks.clone(),
        num_heads,
        q_len,
        k_len,
    })
}

// Fused flash attention with sinks (Metal)

/// The head sizes Metal's prompt sinks kernels are built for.
pub const METAL_SINKS_HEAD_SIZES: [usize; 7] = [64, 80, 96, 112, 128, 192, 256];

// the one-query kernels split a head evenly over 32 lanes; one query at the other sizes runs the prompt kernel
#[cfg(feature = "metal")]
const METAL_SINKS_VECTOR_HEAD_SIZES: [usize; 4] = [64, 96, 128, 256];

#[cfg_attr(not(feature = "metal"), allow(dead_code))]
struct FlashAttnSinksMetal {
    key: Tensor,
    value: Tensor,
    sinks: Tensor, // [num_heads], always f32
    softmax_scale: f32,
    window_size: usize,
}

impl CustomOp1 for FlashAttnSinksMetal {
    fn name(&self) -> &'static str {
        "flash-attn-sinks-metal"
    }

    fn cpu_fwd(&self, _storage: &CpuStorage, _layout: &Layout) -> Result<(CpuStorage, Shape)> {
        inference_tensor::bail!(
            "flash_attn_sinks_metal: no CPU support, use softmax_with_sinks fallback"
        )
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        q_storage: &inference_tensor::MetalStorage,
        q_layout: &Layout,
    ) -> Result<(inference_tensor::MetalStorage, Shape)> {
        let dtype = q_storage.dtype();
        let out_shape = q_layout.shape().clone();
        let (batch_size, num_heads, q_len, head_dim) = q_layout.shape().dims4()?;

        // Extract K storage
        let (k_s, k_l) = self.key.storage_and_layout();
        let k_metal = match &*k_s {
            inference_tensor::Storage::Metal(s) => s,
            _ => inference_tensor::bail!("flash_attn_sinks_metal: key must be a Metal tensor"),
        };
        let (_, num_kv_heads, k_len, _) = k_l.shape().dims4()?;

        // Extract V storage
        let (v_s, v_l) = self.value.storage_and_layout();
        let v_metal = match &*v_s {
            inference_tensor::Storage::Metal(s) => s,
            _ => inference_tensor::bail!("flash_attn_sinks_metal: value must be a Metal tensor"),
        };

        // Extract sinks storage
        let (s_s, s_l) = self.sinks.storage_and_layout();
        let sinks_metal = match &*s_s {
            inference_tensor::Storage::Metal(s) => s,
            _ => inference_tensor::bail!("flash_attn_sinks_metal: sinks must be a Metal tensor"),
        };
        let sinks_offset = s_l.start_offset() * self.sinks.dtype().size_in_bytes();

        let device = q_storage.device();
        let elem_count = out_shape.elem_count();
        let output = device.new_buffer(elem_count, dtype, "flash-attn-sinks-output")?;

        let encoder = device.command_encoder()?;
        encoder.set_label("flash-attn-sinks");

        let kernels = crate::metal_kernels::Kernels::global();

        let q_offset = q_layout.start_offset() * dtype.size_in_bytes();
        let k_offset = k_l.start_offset() * dtype.size_in_bytes();
        let v_offset = v_l.start_offset() * dtype.size_in_bytes();

        if q_len == 1 && METAL_SINKS_VECTOR_HEAD_SIZES.contains(&head_dim) {
            // Decode path: use sdpa_vector_with_sinks
            let gqa_factor = (num_heads / num_kv_heads) as i32;
            let b = batch_size * num_heads;

            // k_stride and v_stride: stride between consecutive KV positions in the head dimension
            // For contiguous [B, Hkv, S, D] layout: stride between KV heads = S * D
            let k_stride = k_l.stride()[1]; // stride for kv_head dim (= k_len * head_dim)
            let v_stride = v_l.stride()[1];

            let two_pass_threshold = 1024;
            if k_len >= two_pass_threshold {
                // Two-pass for long contexts
                let blocks: usize = 32;
                let intermediate = device.new_buffer(
                    b * blocks * head_dim,
                    DType::F32,
                    "sdpa-sinks-intermediate",
                )?;
                let sums = device.new_buffer(b * blocks, DType::F32, "sdpa-sinks-sums")?;
                let maxs = device.new_buffer(b * blocks, DType::F32, "sdpa-sinks-maxs")?;

                crate::metal_kernels::call_sdpa_vector_with_sinks_2pass(
                    device.device(),
                    &encoder,
                    kernels,
                    dtype,
                    q_storage.buffer(),
                    q_offset,
                    k_metal.buffer(),
                    k_offset,
                    v_metal.buffer(),
                    v_offset,
                    sinks_metal.buffer(),
                    sinks_offset,
                    &output,
                    &intermediate,
                    &sums,
                    &maxs,
                    head_dim,
                    num_heads,
                    gqa_factor,
                    k_len as i32,
                    k_stride,
                    v_stride,
                    self.softmax_scale,
                    b,
                )
                .map_err(inference_tensor::Error::wrap)?;
            } else {
                // Single-pass
                crate::metal_kernels::call_sdpa_vector_with_sinks(
                    device.device(),
                    &encoder,
                    kernels,
                    dtype,
                    q_storage.buffer(),
                    q_offset,
                    k_metal.buffer(),
                    k_offset,
                    v_metal.buffer(),
                    v_offset,
                    sinks_metal.buffer(),
                    sinks_offset,
                    &output,
                    head_dim,
                    num_heads,
                    gqa_factor,
                    k_len as i32,
                    k_stride,
                    v_stride,
                    self.softmax_scale,
                    b,
                )
                .map_err(inference_tensor::Error::wrap)?;
            }
        } else {
            crate::metal_kernels::call_flash_attn_sinks_prefill(
                device.device(),
                &encoder,
                kernels,
                dtype,
                q_storage.buffer(),
                q_offset,
                k_metal.buffer(),
                k_offset,
                v_metal.buffer(),
                v_offset,
                sinks_metal.buffer(),
                sinks_offset,
                &output,
                self.softmax_scale,
                batch_size,
                q_len,
                k_len,
                num_heads,
                num_kv_heads,
                head_dim,
                self.window_size,
            )
            .map_err(inference_tensor::Error::wrap)?;
        }

        let newstorage =
            inference_tensor::MetalStorage::new(output, device.clone(), elem_count, dtype);
        Ok((newstorage, out_shape))
    }
}

/// Fused flash attention with per-head sinks for Metal devices.
///
/// Uses fused Metal kernels that compute Q*K^T -> softmax_with_sinks -> *V
/// without materializing the NxN attention matrix. Per-head sinks contribute
/// to the softmax denominator without an associated value contribution.
///
/// Causal masking is applied for prefill (q_len > 1). For decode (q_len == 1),
/// all K/V positions are attended to.
///
/// # Arguments
///
/// * `q` - Query tensor `[batch_size, num_heads, q_len, head_dim]`
/// * `k` - Key tensor `[batch_size, num_kv_heads, k_len, head_dim]`
/// * `v` - Value tensor `[batch_size, num_kv_heads, k_len, head_dim]`
/// * `sinks` - Per-head sink values `[num_heads]` (will be cast to f32)
/// * `softmax_scale` - Scaling factor (typically `1 / sqrt(head_dim)`)
/// * `window_size` - Sliding window size (0 = full attention)
///
/// Returns `[batch_size, num_heads, q_len, head_dim]`
#[allow(clippy::too_many_arguments)]
pub fn flash_attn_sinks_metal(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    sinks: Option<&Tensor>,
    softmax_scale: f32,
    window_size: usize,
) -> Result<Tensor> {
    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let v = v.contiguous()?;

    let sinks = match sinks {
        Some(s) => s.to_dtype(DType::F32)?.contiguous()?,
        None => {
            // No sinks: create zeros (no effect on softmax)
            let num_heads = q.dim(1)?;
            Tensor::zeros(num_heads, DType::F32, q.device())?
        }
    };

    let op = FlashAttnSinksMetal {
        key: k.clone(),
        value: v.clone(),
        sinks,
        softmax_scale,
        window_size,
    };
    q.apply_op1_no_bwd(&op)
}

#[cfg_attr(not(feature = "metal"), allow(dead_code))]
struct FlashAttnSinksVarlenMetal {
    key: Tensor,          // [total_kv, num_kv_heads, D]
    value: Tensor,        // [total_kv, num_kv_heads, D]
    sinks: Tensor,        // [num_heads], always f32
    cu_seqlens_q: Tensor, // [B+1] u32
    cu_seqlens_k: Tensor, // [B+1] u32
    softmax_scale: f32,
    window_size: usize,
}

impl CustomOp1 for FlashAttnSinksVarlenMetal {
    fn name(&self) -> &'static str {
        "flash-attn-sinks-varlen-metal"
    }

    fn cpu_fwd(&self, _storage: &CpuStorage, _layout: &Layout) -> Result<(CpuStorage, Shape)> {
        inference_tensor::bail!("flash_attn_sinks_varlen_metal: no CPU support")
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        q_storage: &inference_tensor::MetalStorage,
        q_layout: &Layout,
    ) -> Result<(inference_tensor::MetalStorage, Shape)> {
        let dtype = q_storage.dtype();
        let out_shape = q_layout.shape().clone();
        let (batch_size, num_heads, max_q_len, head_dim) = q_layout.shape().dims4()?;

        // Extract K storage [total_kv, num_kv_heads, D]
        let (k_s, k_l) = self.key.storage_and_layout();
        let k_metal = match &*k_s {
            inference_tensor::Storage::Metal(s) => s,
            _ => {
                inference_tensor::bail!("flash_attn_sinks_varlen_metal: key must be a Metal tensor")
            }
        };
        let (_, num_kv_heads, _) = k_l.shape().dims3()?;

        // Extract V storage
        let (v_s, v_l) = self.value.storage_and_layout();
        let v_metal = match &*v_s {
            inference_tensor::Storage::Metal(s) => s,
            _ => inference_tensor::bail!(
                "flash_attn_sinks_varlen_metal: value must be a Metal tensor"
            ),
        };

        // Extract sinks storage
        let (s_s, s_l) = self.sinks.storage_and_layout();
        let sinks_metal = match &*s_s {
            inference_tensor::Storage::Metal(s) => s,
            _ => inference_tensor::bail!(
                "flash_attn_sinks_varlen_metal: sinks must be a Metal tensor"
            ),
        };
        let sinks_offset = s_l.start_offset() * self.sinks.dtype().size_in_bytes();

        // Extract cu_seqlens_q storage
        let (csq_s, csq_l) = self.cu_seqlens_q.storage_and_layout();
        let csq_metal = match &*csq_s {
            inference_tensor::Storage::Metal(s) => s,
            _ => inference_tensor::bail!(
                "flash_attn_sinks_varlen_metal: cu_seqlens_q must be a Metal tensor"
            ),
        };
        let csq_offset = csq_l.start_offset() * DType::U32.size_in_bytes();

        // Extract cu_seqlens_k storage
        let (csk_s, csk_l) = self.cu_seqlens_k.storage_and_layout();
        let csk_metal = match &*csk_s {
            inference_tensor::Storage::Metal(s) => s,
            _ => inference_tensor::bail!(
                "flash_attn_sinks_varlen_metal: cu_seqlens_k must be a Metal tensor"
            ),
        };
        let csk_offset = csk_l.start_offset() * DType::U32.size_in_bytes();

        let device = q_storage.device();
        let elem_count = out_shape.elem_count();
        let output = device.new_buffer(elem_count, dtype, "flash-attn-sinks-varlen-output")?;

        let encoder = device.command_encoder()?;
        encoder.set_label("flash-attn-sinks-varlen");

        let kernels = crate::metal_kernels::Kernels::global();

        let q_offset = q_layout.start_offset() * dtype.size_in_bytes();
        let k_offset = k_l.start_offset() * dtype.size_in_bytes();
        let v_offset = v_l.start_offset() * dtype.size_in_bytes();

        crate::metal_kernels::call_flash_attn_sinks_varlen_prefill(
            device.device(),
            &encoder,
            kernels,
            dtype,
            q_storage.buffer(),
            q_offset,
            k_metal.buffer(),
            k_offset,
            v_metal.buffer(),
            v_offset,
            sinks_metal.buffer(),
            sinks_offset,
            &output,
            csq_metal.buffer(),
            csq_offset,
            csk_metal.buffer(),
            csk_offset,
            self.softmax_scale,
            batch_size,
            max_q_len,
            num_heads,
            num_kv_heads,
            head_dim,
            self.window_size,
        )
        .map_err(inference_tensor::Error::wrap)?;

        let newstorage =
            inference_tensor::MetalStorage::new(output, device.clone(), elem_count, dtype);
        Ok((newstorage, out_shape))
    }
}

/// Fused varlen flash attention with per-head sinks for Metal devices.
///
/// Handles variable-length sequences within a batch. Q is padded,
/// K/V are packed (concatenated across sequences).
///
/// # Arguments
///
/// * `q` - Query tensor `[batch_size, num_heads, max_q_len, head_dim]` (padded)
/// * `k` - Key tensor `[total_kv, num_kv_heads, head_dim]` (packed)
/// * `v` - Value tensor `[total_kv, num_kv_heads, head_dim]` (packed)
/// * `sinks` - Per-head sink values `[num_heads]` (will be cast to f32)
/// * `cu_seqlens_q` - Cumulative Q sequence lengths `[batch_size + 1]` (u32)
/// * `cu_seqlens_k` - Cumulative KV sequence lengths `[batch_size + 1]` (u32)
/// * `softmax_scale` - Scaling factor (typically `1 / sqrt(head_dim)`)
/// * `window_size` - Sliding window size (0 = full attention)
///
/// Returns `[batch_size, num_heads, max_q_len, head_dim]` (padding rows are zero)
#[allow(clippy::too_many_arguments)]
pub fn flash_attn_sinks_varlen_metal(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    sinks: Option<&Tensor>,
    cu_seqlens_q: &Tensor,
    cu_seqlens_k: &Tensor,
    softmax_scale: f32,
    window_size: usize,
) -> Result<Tensor> {
    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let v = v.contiguous()?;

    let sinks = match sinks {
        Some(s) => s.to_dtype(DType::F32)?.contiguous()?,
        None => {
            let num_heads = q.dim(1)?;
            Tensor::zeros(num_heads, DType::F32, q.device())?
        }
    };

    let op = FlashAttnSinksVarlenMetal {
        key: k.clone(),
        value: v.clone(),
        sinks,
        cu_seqlens_q: cu_seqlens_q.clone(),
        cu_seqlens_k: cu_seqlens_k.clone(),
        softmax_scale,
        window_size,
    };
    q.apply_op1_no_bwd(&op)
}

/// Activation enum for fused GLU kernel.
/// Must match the GluActivation enum in CUDA (ops.cu) and Metal (fused_glu.metal) kernels.
#[derive(Clone, Copy, Debug)]
#[repr(i32)]
pub enum GluActivationType {
    Silu = 0,
    Gelu = 1,
    Relu = 2,
    GeluErf = 3,
    Sigmoid = 4,
}

/// The GLU an expert matvec or the grouped GLU quantize fuses: an activation of the gate times the up, the
/// softcapped SwiGLU, or the clamped SwiGLU `silu(min(g, gate_cap)) * clamp(u, -up_cap, up_cap)`.
#[derive(Clone, Copy, Debug)]
pub enum MoeGlu {
    Act(GluActivationType),
    SoftcapSilu { gate_cap: f32, up_cap: f32 },
    ClampedSilu { gate_cap: f32, up_cap: f32 },
}

// the kernels' codes of the softcapped and clamped SwiGLUs (glu_activation.cuh), past GluActivationType's
const GLU_SOFTCAP_SILU: i32 = 5;
const GLU_CLAMPED_SILU: i32 = 6;

impl MoeGlu {
    /// The kernels' activation code and the two caps they read beside it.
    pub fn code_and_caps(self) -> (i32, f32, f32) {
        match self {
            Self::Act(act) => (act as i32, 0.0, 0.0),
            Self::SoftcapSilu { gate_cap, up_cap } => (GLU_SOFTCAP_SILU, gate_cap, up_cap),
            Self::ClampedSilu { gate_cap, up_cap } => (GLU_CLAMPED_SILU, gate_cap, up_cap),
        }
    }

    pub(crate) fn apply_cpu(self, gate: f32, up: f32) -> f32 {
        match self {
            Self::Act(act) => apply_cpu_activation(gate, act) * up,
            Self::SoftcapSilu { gate_cap, up_cap } => {
                let gate = gate_cap * (gate / gate_cap).tanh() * cpu_sigmoid(gate);
                gate * (up_cap * (up / up_cap).tanh())
            }
            Self::ClampedSilu { gate_cap, up_cap } => {
                cpu_silu(gate.min(gate_cap)) * up.clamp(-up_cap, up_cap)
            }
        }
    }
}

// CPU activation functions for fused GLU
fn cpu_silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn cpu_gelu(x: f32) -> f32 {
    #[allow(clippy::excessive_precision)]
    const SQRT_2_OVER_PI: f32 = 0.7978845608;
    const COEFF: f32 = 0.044715;
    let x3 = x * x * x;
    let inner = SQRT_2_OVER_PI * (x + COEFF * x3);
    0.5 * x * (1.0 + inner.tanh())
}

fn cpu_relu(x: f32) -> f32 {
    x.max(0.0)
}

fn cpu_gelu_erf(x: f32) -> f32 {
    // gelu_erf: x * (1 + erf(x / sqrt(2))) / 2
    x * (1.0 + inference_tensor::cpu::erf::erf_f32(x * std::f32::consts::FRAC_1_SQRT_2)) / 2.0
}

fn cpu_sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn apply_cpu_activation(x: f32, activation: GluActivationType) -> f32 {
    match activation {
        GluActivationType::Silu => cpu_silu(x),
        GluActivationType::Gelu => cpu_gelu(x),
        GluActivationType::Relu => cpu_relu(x),
        GluActivationType::GeluErf => cpu_gelu_erf(x),
        GluActivationType::Sigmoid => cpu_sigmoid(x),
    }
}

struct FusedGlu(GluActivationType);

#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
struct DenseLastDimLayout {
    rows: usize,
    cols: usize,
    row_stride: usize,
}

// size-1 dims can carry any stride (candle's `is_contiguous` ignores them), so skip them here too
#[cfg(feature = "cuda")]
fn dense_last_dim_layout(layout: &Layout) -> Option<DenseLastDimLayout> {
    let dims = layout.dims();
    let strides = layout.stride();
    let Some((&cols, leading)) = dims.split_last() else {
        return Some(DenseLastDimLayout {
            rows: 1,
            cols: 1,
            row_stride: 1,
        });
    };
    if cols > 1 && strides[leading.len()] != 1 {
        return None;
    }
    let rows = leading
        .iter()
        .try_fold(1usize, |rows, &dim| rows.checked_mul(dim))?;
    let mut row_stride = None;
    let mut expected_stride = None;
    for (&dim, &stride) in leading.iter().zip(&strides[..leading.len()]).rev() {
        if dim == 1 {
            continue;
        }
        match expected_stride {
            None if stride < cols => return None,
            None => row_stride = Some(stride),
            Some(expected) if stride != expected => return None,
            Some(_) => {}
        }
        expected_stride = Some(dim.checked_mul(stride)?);
    }
    Some(DenseLastDimLayout {
        rows,
        cols,
        row_stride: row_stride.unwrap_or(cols),
    })
}

impl CustomOp2 for FusedGlu {
    fn name(&self) -> &'static str {
        "fused-glu"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        use half::{bf16, f16};

        if !l1.is_contiguous() || !l2.is_contiguous() {
            inference_tensor::bail!("fused_glu CPU inputs must be contiguous");
        }

        let activation = self.0;
        let out_shape = l1.shape().clone();
        let len = out_shape.elem_count();

        let result_storage = match s1.dtype() {
            DType::F32 => {
                let a_slice = s1.as_slice::<f32>()?;
                let b_slice = s2.as_slice::<f32>()?;
                let a_offset = l1.start_offset();
                let b_offset = l2.start_offset();

                // barrier pool instead of rayon: its workers already own these cores and
                // would otherwise spin against the rayon threads between matmuls
                let mut result = vec![0f32; len];
                let a = &a_slice[a_offset..a_offset + len];
                let b = &b_slice[b_offset..b_offset + len];
                let out_ptr = result.as_mut_ptr() as usize;
                inference_tensor::utils::barrier_pool().execute_chunked(len, |range| {
                    let out = out_ptr as *mut f32;
                    for i in range {
                        let v = apply_cpu_activation(a[i], activation) * b[i];
                        unsafe { *out.add(i) = v };
                    }
                });
                CpuStorage::F32(result)
            }
            DType::F16 => {
                let a_slice = s1.as_slice::<f16>()?;
                let b_slice = s2.as_slice::<f16>()?;
                let a_offset = l1.start_offset();
                let b_offset = l2.start_offset();

                let mut result = vec![f16::ZERO; len];
                let a = &a_slice[a_offset..a_offset + len];
                let b = &b_slice[b_offset..b_offset + len];
                let out_ptr = result.as_mut_ptr() as usize;
                inference_tensor::utils::barrier_pool().execute_chunked(len, |range| {
                    let out = out_ptr as *mut f16;
                    for i in range {
                        // unary in f32 -> cast to f16 -> mul, matching candle's two-step behavior
                        let activated =
                            f16::from_f32(apply_cpu_activation(a[i].to_f32(), activation));
                        let v = f16::from_f32(activated.to_f32() * b[i].to_f32());
                        unsafe { *out.add(i) = v };
                    }
                });
                CpuStorage::F16(result)
            }
            DType::BF16 => {
                let a_slice = s1.as_slice::<bf16>()?;
                let b_slice = s2.as_slice::<bf16>()?;
                let a_offset = l1.start_offset();
                let b_offset = l2.start_offset();

                let mut result = vec![bf16::ZERO; len];
                let a = &a_slice[a_offset..a_offset + len];
                let b = &b_slice[b_offset..b_offset + len];
                let out_ptr = result.as_mut_ptr() as usize;
                inference_tensor::utils::barrier_pool().execute_chunked(len, |range| {
                    let out = out_ptr as *mut bf16;
                    for i in range {
                        // unary in f32 -> cast to bf16 -> mul, matching candle's two-step behavior
                        let activated =
                            bf16::from_f32(apply_cpu_activation(a[i].to_f32(), activation));
                        let v = bf16::from_f32(activated.to_f32() * b[i].to_f32());
                        unsafe { *out.add(i) = v };
                    }
                });
                CpuStorage::BF16(result)
            }
            other => inference_tensor::bail!("fused_glu: unsupported dtype {:?}", other),
        };

        Ok((result_storage, out_shape))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &CudaStorage,
        l1: &Layout,
        s2: &CudaStorage,
        l2: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        use half::{bf16, f16};

        let activation = self.0;
        let device = s1.device();
        let a_layout = dense_last_dim_layout(l1).ok_or_else(|| {
            inference_tensor::Error::msg("fused_glu CUDA input a is not row-dense")
        })?;
        let b_layout = dense_last_dim_layout(l2).ok_or_else(|| {
            inference_tensor::Error::msg("fused_glu CUDA input b is not row-dense")
        })?;
        if (a_layout.rows, a_layout.cols) != (b_layout.rows, b_layout.cols) {
            inference_tensor::bail!("fused_glu CUDA input layouts have different logical shapes");
        }
        let n_elements = a_layout
            .rows
            .checked_mul(a_layout.cols)
            .ok_or_else(|| inference_tensor::Error::msg("fused_glu output size overflow"))?;
        let rows = u32::try_from(a_layout.rows)?;
        let cols = u32::try_from(a_layout.cols)?;
        let a_row_stride = u32::try_from(a_layout.row_stride)?;
        let b_row_stride = u32::try_from(b_layout.row_stride)?;
        let dtype = s1.dtype();
        let out_shape = l1.shape().clone();
        let stream = device.cuda_stream();
        let stream_raw = stream.cu_stream();
        let a_offset = l1.start_offset();
        let b_offset = l2.start_offset();

        match dtype {
            DType::F16 => {
                let mut output = device.alloc_zeros::<f16>(n_elements)?;
                let a_slice = s1.as_cuda_slice::<f16>()?;
                let b_slice = s2.as_cuda_slice::<f16>()?;

                let (a_ptr, _a_guard) = slice_ptr_on_stream(a_slice, a_offset, &stream);
                let (b_ptr, _b_guard) = slice_ptr_on_stream(b_slice, b_offset, &stream);
                let (out_ptr, _o_guard) = slice_ptr_mut_on_stream(&mut output, 0, &stream);

                unsafe {
                    ffi::fused_glu_f16(
                        a_ptr as *const c_void,
                        b_ptr as *const c_void,
                        out_ptr as *mut c_void,
                        rows,
                        cols,
                        a_row_stride,
                        b_row_stride,
                        activation as i32,
                        stream_raw,
                    );
                }

                drop(_o_guard);
                let out_storage = CudaStorage::wrap_cuda_slice(output, device.clone());
                Ok((out_storage, out_shape))
            }
            DType::BF16 => {
                let mut output = device.alloc_zeros::<bf16>(n_elements)?;
                let a_slice = s1.as_cuda_slice::<bf16>()?;
                let b_slice = s2.as_cuda_slice::<bf16>()?;

                let (a_ptr, _a_guard) = slice_ptr_on_stream(a_slice, a_offset, &stream);
                let (b_ptr, _b_guard) = slice_ptr_on_stream(b_slice, b_offset, &stream);
                let (out_ptr, _o_guard) = slice_ptr_mut_on_stream(&mut output, 0, &stream);

                unsafe {
                    ffi::fused_glu_bf16(
                        a_ptr as *const c_void,
                        b_ptr as *const c_void,
                        out_ptr as *mut c_void,
                        rows,
                        cols,
                        a_row_stride,
                        b_row_stride,
                        activation as i32,
                        stream_raw,
                    );
                }

                drop(_o_guard);
                let out_storage = CudaStorage::wrap_cuda_slice(output, device.clone());
                Ok((out_storage, out_shape))
            }
            DType::F32 => {
                let mut output = device.alloc_zeros::<f32>(n_elements)?;
                let a_slice = s1.as_cuda_slice::<f32>()?;
                let b_slice = s2.as_cuda_slice::<f32>()?;

                let (a_ptr, _a_guard) = slice_ptr_on_stream(a_slice, a_offset, &stream);
                let (b_ptr, _b_guard) = slice_ptr_on_stream(b_slice, b_offset, &stream);
                let (out_ptr, _o_guard) = slice_ptr_mut_on_stream(&mut output, 0, &stream);

                unsafe {
                    ffi::fused_glu_f32(
                        a_ptr as *const c_void,
                        b_ptr as *const c_void,
                        out_ptr as *mut c_void,
                        rows,
                        cols,
                        a_row_stride,
                        b_row_stride,
                        activation as i32,
                        stream_raw,
                    );
                }

                drop(_o_guard);
                let out_storage = CudaStorage::wrap_cuda_slice(output, device.clone());
                Ok((out_storage, out_shape))
            }
            _ => inference_tensor::bail!("fused_glu: unsupported dtype {:?}", dtype),
        }
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &inference_tensor::MetalStorage,
        l1: &Layout,
        s2: &inference_tensor::MetalStorage,
        l2: &Layout,
    ) -> Result<(inference_tensor::MetalStorage, Shape)> {
        let activation = self.0;
        let n_elements = l1.shape().elem_count();
        let dtype = s1.dtype();
        let out_shape = l1.shape().clone();

        let device = s1.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("fused-glu");

        let output = device.new_buffer(n_elements, dtype, "fused-glu-output")?;

        crate::metal_kernels::call_fused_glu(
            device.device(),
            &encoder,
            crate::metal_kernels::Kernels::global(),
            dtype,
            s1.buffer(),
            s2.buffer(),
            l1.start_offset() * dtype.size_in_bytes(),
            l2.start_offset() * dtype.size_in_bytes(),
            n_elements,
            activation as i32,
            &output,
        )
        .map_err(inference_tensor::Error::wrap)?;

        let newstorage =
            inference_tensor::MetalStorage::new(output, device.clone(), n_elements, dtype);
        Ok((newstorage, out_shape))
    }
}

/// Fused GLU activation: output = activation(a) * b
///
/// This fuses the activation function application and element-wise multiplication
/// into a single pass, reducing memory bandwidth and eliminating
/// intermediate tensor allocation.
/// CUDA inputs may have padding between rows as long as their last dimension is dense.
pub fn fused_glu(a: &Tensor, b: &Tensor, activation: GluActivationType) -> Result<Tensor> {
    if a.shape() != b.shape() {
        inference_tensor::bail!(
            "fused_glu: a and b must have same shape, got {:?} vs {:?}",
            a.shape(),
            b.shape()
        );
    }

    #[cfg(feature = "cuda")]
    if a.device().is_cuda()
        && matches!(a.dtype(), DType::F16 | DType::BF16 | DType::F32)
        && dense_last_dim_layout(a.layout()).is_some()
        && dense_last_dim_layout(b.layout()).is_some()
    {
        return a.apply_op2_no_bwd(b, &FusedGlu(activation));
    }

    // the fused op has no Vulkan kernel (its storages would round-trip the host); the activation and the product run
    // as the device's elementwise kernels
    if a.device().is_vulkan() {
        if let Some(out) = inference_tensor::vulkan::glu(a, b, vulkan_glu_act(activation))? {
            return Ok(out);
        }
        let act = match activation {
            GluActivationType::Silu => a.silu()?,
            GluActivationType::Gelu => a.gelu()?,
            GluActivationType::Relu => a.relu()?,
            GluActivationType::GeluErf => a.gelu_erf()?,
            GluActivationType::Sigmoid => inference_tensor::nn::ops::sigmoid(a)?,
        };
        return act * b;
    }

    let a = a.contiguous()?;
    let b = b.contiguous()?;

    a.apply_op2_no_bwd(&b, &FusedGlu(activation))
}

pub(crate) fn vulkan_glu_act(activation: GluActivationType) -> inference_tensor::vulkan::GluAct {
    use inference_tensor::vulkan::GluAct as G;
    match activation {
        GluActivationType::Silu => G::Silu,
        GluActivationType::Gelu => G::Gelu,
        GluActivationType::Relu => G::Relu,
        GluActivationType::GeluErf => G::GeluErf,
        GluActivationType::Sigmoid => G::Sigmoid,
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn fused_glu_quantized_bf16(
    gate: &Tensor,
    value: &Tensor,
    scale_group_size: usize,
    scale_stride_m: usize,
    activation: GluActivationType,
) -> Result<Option<(Tensor, Tensor)>> {
    use half::bf16;
    use inference_tensor::{Storage, Storage::Cuda};

    const KERNEL_SCALE_GROUP_SIZE: usize = 128;

    if gate.dtype() != DType::BF16 || value.dtype() != DType::BF16 {
        return Ok(None);
    }
    if gate.shape() != value.shape() {
        return Ok(None);
    }
    if !gate.device().same_device(value.device()) || !gate.device().is_cuda() {
        return Ok(None);
    }
    if scale_group_size != KERNEL_SCALE_GROUP_SIZE {
        return Ok(None);
    }
    let Some(gate_layout) = dense_last_dim_layout(gate.layout()) else {
        return Ok(None);
    };
    let Some(value_layout) = dense_last_dim_layout(value.layout()) else {
        return Ok(None);
    };
    if !gate.layout().start_offset().is_multiple_of(2)
        || !value.layout().start_offset().is_multiple_of(2)
        || !gate_layout.row_stride.is_multiple_of(2)
        || !value_layout.row_stride.is_multiple_of(2)
    {
        return Ok(None);
    }
    if (gate_layout.rows, gate_layout.cols) != (value_layout.rows, value_layout.cols) {
        return Ok(None);
    }
    let rows = gate_layout.rows;
    let columns = gate_layout.cols;
    if rows == 0 || columns == 0 || columns % scale_group_size != 0 {
        return Ok(None);
    }
    if scale_stride_m < rows {
        return Ok(None);
    }
    // padded to the scale stride so group-major GEMMs can read whole aligned row blocks
    let output_elements = scale_stride_m
        .checked_mul(columns)
        .ok_or_else(|| inference_tensor::Error::msg("fused GLU FP8 output size overflows usize"))?;
    let scale_groups = columns / scale_group_size;
    let scale_elements = scale_groups
        .checked_mul(scale_stride_m)
        .ok_or_else(|| inference_tensor::Error::msg("fused GLU FP8 scale size overflows usize"))?;
    let rows_u32 = u32::try_from(rows)?;
    let columns_u32 = u32::try_from(columns)?;
    let gate_row_stride_u32 = u32::try_from(gate_layout.row_stride)?;
    let value_row_stride_u32 = u32::try_from(value_layout.row_stride)?;
    let scale_stride_u32 = u32::try_from(scale_stride_m)?;
    let inference_tensor::Device::Cuda(device) = gate.device() else {
        unreachable!()
    };
    let stream = device.cuda_stream();
    let mut output = unsafe { device.alloc::<F8E4M3>(output_elements)? };
    let mut scales = unsafe { device.alloc::<f32>(scale_elements)? };
    let (gate_storage, gate_tensor_layout) = gate.storage_and_layout();
    let Cuda(gate_storage) = &*gate_storage else {
        unreachable!()
    };
    let (value_storage, value_tensor_layout) = value.storage_and_layout();
    let Cuda(value_storage) = &*value_storage else {
        unreachable!()
    };
    let gate_slice = gate_storage.as_cuda_slice::<bf16>()?;
    let value_slice = value_storage.as_cuda_slice::<bf16>()?;
    let (gate_ptr, gate_guard) =
        slice_ptr_on_stream(gate_slice, gate_tensor_layout.start_offset(), &stream);
    let (value_ptr, value_guard) =
        slice_ptr_on_stream(value_slice, value_tensor_layout.start_offset(), &stream);
    let (output_ptr, output_guard) = slice_ptr_mut_on_stream(&mut output, 0, &stream);
    let (scales_ptr, scales_guard) = slice_ptr_mut_on_stream(&mut scales, 0, &stream);
    unsafe {
        ffi::fused_glu_quantize_bf16(
            gate_ptr as *const c_void,
            value_ptr as *const c_void,
            output_ptr as *mut c_void,
            scales_ptr as *mut f32,
            rows_u32,
            columns_u32,
            gate_row_stride_u32,
            value_row_stride_u32,
            scale_stride_u32,
            activation as i32,
            stream.cu_stream(),
        );
    }
    drop((gate_guard, value_guard, output_guard, scales_guard));

    let output = Tensor::from((
        Storage::Cuda(CudaStorage::wrap_cuda_slice(output, device.clone())),
        Shape::from_dims(&[scale_stride_m, columns]),
    ))
    .narrow(0, 0, rows)?;
    let scales = Tensor::from((
        Storage::Cuda(CudaStorage::wrap_cuda_slice(scales, device.clone())),
        Shape::from_dims(&[scale_groups, scale_stride_m]),
    ));
    Ok(Some((output, scales)))
}

#[cfg(feature = "cuda")]
struct FusedSplitGlu {
    split_size: usize,
    activation: GluActivationType,
}

#[cfg(feature = "cuda")]
impl CustomOp1 for FusedSplitGlu {
    fn name(&self) -> &'static str {
        "fused-split-glu"
    }

    fn cpu_fwd(&self, _storage: &CpuStorage, _layout: &Layout) -> Result<(CpuStorage, Shape)> {
        inference_tensor::bail!("fused split GLU CUDA op received CPU storage")
    }

    fn cuda_fwd(&self, storage: &CudaStorage, layout: &Layout) -> Result<(CudaStorage, Shape)> {
        use half::{bf16, f16};

        if !layout.is_contiguous() {
            inference_tensor::bail!("fused split GLU input must be contiguous");
        }
        let mut output_dims = layout.dims().to_vec();
        let last = output_dims.last_mut().ok_or_else(|| {
            inference_tensor::Error::msg("fused split GLU input must have a rank")
        })?;
        *last = self.split_size;
        let output_shape = Shape::from(output_dims);
        let output_elements = output_shape.elem_count();
        let rows = output_elements / self.split_size;
        let rows = u32::try_from(rows)?;
        let split_size = u32::try_from(self.split_size)?;
        let device = storage.device();
        let stream = device.cuda_stream();
        let stream_raw = stream.cu_stream();

        let output = match storage.dtype() {
            DType::F16 => {
                let input = storage.as_cuda_slice::<f16>()?;
                let mut output = unsafe { device.alloc::<f16>(output_elements)? };
                let (input_ptr, _input_guard) =
                    slice_ptr_on_stream(input, layout.start_offset(), &stream);
                let (output_ptr, output_guard) = slice_ptr_mut_on_stream(&mut output, 0, &stream);
                unsafe {
                    ffi::fused_split_glu_f16(
                        input_ptr as *const c_void,
                        output_ptr as *mut c_void,
                        rows,
                        split_size,
                        self.activation as i32,
                        stream_raw,
                    );
                }
                drop(output_guard);
                CudaStorage::wrap_cuda_slice(output, device.clone())
            }
            DType::BF16 => {
                let input = storage.as_cuda_slice::<bf16>()?;
                let mut output = unsafe { device.alloc::<bf16>(output_elements)? };
                let (input_ptr, _input_guard) =
                    slice_ptr_on_stream(input, layout.start_offset(), &stream);
                let (output_ptr, output_guard) = slice_ptr_mut_on_stream(&mut output, 0, &stream);
                unsafe {
                    ffi::fused_split_glu_bf16(
                        input_ptr as *const c_void,
                        output_ptr as *mut c_void,
                        rows,
                        split_size,
                        self.activation as i32,
                        stream_raw,
                    );
                }
                drop(output_guard);
                CudaStorage::wrap_cuda_slice(output, device.clone())
            }
            DType::F32 => {
                let input = storage.as_cuda_slice::<f32>()?;
                let mut output = unsafe { device.alloc::<f32>(output_elements)? };
                let (input_ptr, _input_guard) =
                    slice_ptr_on_stream(input, layout.start_offset(), &stream);
                let (output_ptr, output_guard) = slice_ptr_mut_on_stream(&mut output, 0, &stream);
                unsafe {
                    ffi::fused_split_glu_f32(
                        input_ptr as *const c_void,
                        output_ptr as *mut c_void,
                        rows,
                        split_size,
                        self.activation as i32,
                        stream_raw,
                    );
                }
                drop(output_guard);
                CudaStorage::wrap_cuda_slice(output, device.clone())
            }
            dtype => inference_tensor::bail!("fused split GLU does not support {dtype:?}"),
        };
        Ok((output, output_shape))
    }
}

pub fn fused_split_glu(
    input: &Tensor,
    split_size: usize,
    activation: GluActivationType,
) -> Result<Tensor> {
    if split_size == 0 {
        inference_tensor::bail!("fused split GLU split size must be nonzero");
    }
    let expected = split_size
        .checked_mul(2)
        .ok_or_else(|| inference_tensor::Error::msg("fused split GLU split size overflow"))?;
    if input.dim(inference_tensor::D::Minus1)? != expected {
        inference_tensor::bail!("fused split GLU expected last dimension {expected}");
    }

    #[cfg(feature = "cuda")]
    if input.device().is_cuda() && matches!(input.dtype(), DType::F16 | DType::BF16 | DType::F32) {
        return input.contiguous()?.apply_op1_no_bwd(&FusedSplitGlu {
            split_size,
            activation,
        });
    }

    let gate = input.narrow(inference_tensor::D::Minus1, 0, split_size)?;
    let up = input.narrow(inference_tensor::D::Minus1, split_size, split_size)?;
    fused_glu(&gate, &up, activation)
}

#[cfg(all(
    feature = "cuda",
    any(
        test,
        all(has_cutlass_fp8_sm90_kernels, has_deepgemm_fp8_sm90_provider),
        all(has_blockwise_fp8_kernels, feature = "cutile")
    )
))]
pub(crate) fn fused_split_glu_quantized_bf16(
    input: &Tensor,
    split_size: usize,
    scale_group_size: usize,
    scale_stride_m: usize,
    activation: GluActivationType,
) -> Result<(Tensor, Tensor)> {
    use half::bf16;
    use inference_tensor::{Storage, Storage::Cuda};

    const KERNEL_SCALE_GROUP_SIZE: usize = 128;

    if input.dtype() != DType::BF16 || !input.device().is_cuda() {
        inference_tensor::bail!("fused split GLU FP8 quantization requires a CUDA BF16 input");
    }
    if scale_group_size != KERNEL_SCALE_GROUP_SIZE {
        inference_tensor::bail!(
            "fused split GLU FP8 quantization requires group size {KERNEL_SCALE_GROUP_SIZE}"
        );
    }
    if split_size == 0 || !split_size.is_multiple_of(scale_group_size) {
        inference_tensor::bail!(
            "fused split GLU FP8 quantization requires a nonzero split size divisible by {scale_group_size}"
        );
    }
    let expected = split_size
        .checked_mul(2)
        .ok_or_else(|| inference_tensor::Error::msg("fused split GLU split size overflow"))?;
    if input.dim(inference_tensor::D::Minus1)? != expected {
        inference_tensor::bail!(
            "fused split GLU FP8 quantization expected last dimension {expected}"
        );
    }
    const BF16_ELEMENTS_PER_VECTOR: usize = 2;

    let input = input.contiguous()?;
    let input = if input.layout().start_offset() % BF16_ELEMENTS_PER_VECTOR == 0 {
        input
    } else {
        input.force_contiguous()?
    };
    let rows = input.elem_count() / expected;
    if rows == 0 || scale_stride_m < rows {
        inference_tensor::bail!("fused split GLU FP8 quantization scale stride is too small");
    }
    let scale_groups = split_size / scale_group_size;
    // padded to the scale stride so group-major GEMMs can read whole aligned row blocks
    let output_elements = scale_stride_m
        .checked_mul(split_size)
        .ok_or_else(|| inference_tensor::Error::msg("fused split GLU FP8 output size overflow"))?;
    let scale_elements = scale_groups
        .checked_mul(scale_stride_m)
        .ok_or_else(|| inference_tensor::Error::msg("fused split GLU FP8 scale size overflow"))?;
    let rows_u32 = u32::try_from(rows)?;
    let split_size_u32 = u32::try_from(split_size)?;
    let scale_stride_u32 = u32::try_from(scale_stride_m)?;
    let inference_tensor::Device::Cuda(device) = input.device() else {
        unreachable!()
    };
    let stream = device.cuda_stream();
    let mut output = unsafe { device.alloc::<F8E4M3>(output_elements)? };
    let mut scales = unsafe { device.alloc::<f32>(scale_elements)? };
    let (input_storage, input_layout) = input.storage_and_layout();
    let Cuda(input_storage) = &*input_storage else {
        unreachable!()
    };
    let input_slice = input_storage.as_cuda_slice::<bf16>()?;
    let (input_ptr, input_guard) =
        slice_ptr_on_stream(input_slice, input_layout.start_offset(), &stream);
    let (output_ptr, output_guard) = slice_ptr_mut_on_stream(&mut output, 0, &stream);
    let (scales_ptr, scales_guard) = slice_ptr_mut_on_stream(&mut scales, 0, &stream);
    unsafe {
        ffi::fused_split_glu_quantize_bf16(
            input_ptr as *const c_void,
            output_ptr as *mut c_void,
            scales_ptr as *mut f32,
            rows_u32,
            split_size_u32,
            scale_stride_u32,
            activation as i32,
            stream.cu_stream(),
        );
    }
    drop((input_guard, output_guard, scales_guard));

    let mut output_shape = input.dims()[..input.rank() - 1].to_vec();
    output_shape.push(split_size);
    let output = Tensor::from((
        Storage::Cuda(CudaStorage::wrap_cuda_slice(output, device.clone())),
        Shape::from_dims(&[scale_stride_m, split_size]),
    ))
    .narrow(0, 0, rows)?
    .reshape(output_shape)?;
    let scales = Tensor::from((
        Storage::Cuda(CudaStorage::wrap_cuda_slice(scales, device.clone())),
        Shape::from_dims(&[scale_groups, scale_stride_m]),
    ));
    Ok((output, scales))
}

struct Softcap(f32);

impl CustomOp1 for Softcap {
    fn name(&self) -> &'static str {
        "softcap"
    }

    fn cpu_fwd(&self, s1: &CpuStorage, l1: &Layout) -> Result<(CpuStorage, Shape)> {
        let out_shape = l1.shape().clone();
        let len = out_shape.elem_count();
        let cap = self.0;

        let DType::F32 = s1.dtype() else {
            inference_tensor::bail!("softcap: unsupported dtype {:?}", s1.dtype());
        };
        let input = s1.as_slice::<f32>()?;
        let offset = l1.start_offset();
        let result: Vec<f32> = (0..len)
            .into_par_iter()
            .map(|i| (input[offset + i] / cap).tanh() * cap)
            .collect();

        Ok((CpuStorage::F32(result), out_shape))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(&self, s1: &CudaStorage, l1: &Layout) -> Result<(CudaStorage, Shape)> {
        let device = s1.device();
        let n_elements = l1.shape().elem_count();
        let out_shape = l1.shape().clone();
        let stream = device.cuda_stream();
        let mut output = device.alloc_zeros::<f32>(n_elements)?;
        let (output_ptr, _output_guard) = slice_ptr_mut_on_stream(&mut output, 0, &stream);

        macro_rules! launch {
            ($ty:ty, $ffi:path) => {{
                let input = s1.as_cuda_slice::<$ty>()?;
                let (input_ptr, _input_guard) =
                    slice_ptr_on_stream(input, l1.start_offset(), &stream);
                unsafe {
                    $ffi(
                        input_ptr as *const c_void,
                        output_ptr as *mut c_void,
                        u32::try_from(n_elements)?,
                        self.0,
                        stream.cu_stream(),
                    );
                }
                drop(_input_guard);
            }};
        }

        match s1.dtype() {
            DType::F32 => launch!(f32, ffi::softcap_f32),
            DType::F16 => launch!(half::f16, ffi::softcap_f16_to_f32),
            DType::BF16 => launch!(half::bf16, ffi::softcap_bf16_to_f32),
            dtype => inference_tensor::bail!("softcap: unsupported dtype {dtype:?}"),
        }

        drop(_output_guard);
        Ok((
            CudaStorage::wrap_cuda_slice(output, device.clone()),
            out_shape,
        ))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &inference_tensor::MetalStorage,
        l1: &Layout,
    ) -> Result<(inference_tensor::MetalStorage, Shape)> {
        let n_elements = l1.shape().elem_count();
        let out_shape = l1.shape().clone();
        let dtype = s1.dtype();
        let DType::F32 = dtype else {
            inference_tensor::bail!("softcap: unsupported dtype {:?}", dtype);
        };

        let device = s1.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("softcap");

        let output = device.new_buffer(n_elements, dtype, "softcap-output")?;
        crate::metal_kernels::call_softcap(
            device.device(),
            &encoder,
            crate::metal_kernels::Kernels::global(),
            dtype,
            s1.buffer(),
            l1.start_offset() * dtype.size_in_bytes(),
            n_elements,
            self.0,
            &output,
        )
        .map_err(inference_tensor::Error::wrap)?;

        Ok((
            inference_tensor::MetalStorage::new(output, device.clone(), n_elements, dtype),
            out_shape,
        ))
    }
}

pub fn softcap(input: &Tensor, cap: f32) -> Result<Tensor> {
    if !cap.is_finite() || cap <= 0.0 {
        inference_tensor::bail!("softcap requires a positive finite cap");
    }

    let input = input.contiguous()?;
    // Vulkan has no Softcap kernel, and the op would round-trip the logits through the host each step
    if input.device().is_vulkan() {
        let x = input.to_dtype(DType::F32)?;
        return ((x / f64::from(cap))?.tanh()? * f64::from(cap))?.to_dtype(input.dtype());
    }
    if input.device().is_cuda() && matches!(input.dtype(), DType::F32 | DType::F16 | DType::BF16) {
        input.apply_op1_no_bwd(&Softcap(cap))
    } else {
        input.to_dtype(DType::F32)?.apply_op1_no_bwd(&Softcap(cap))
    }
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
        for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            let diff = (a - e).abs();
            assert!(
                diff <= tolerance,
                "mismatch at {i}: actual={a}, expected={e}, diff={diff}"
            );
        }
    }

    #[test]
    fn test_fused_split_glu_cpu_matches_pair() {
        use super::{GluActivationType, fused_glu, fused_split_glu};
        use inference_tensor::{Device, Tensor};

        const ROWS: usize = 3;
        const SPLIT: usize = 7;

        let device = Device::Cpu;
        let gate_data = (0..ROWS * SPLIT)
            .map(|index| (index as f32 - 9.0) / 7.0)
            .collect::<Vec<_>>();
        let up_data = (0..ROWS * SPLIT)
            .map(|index| (13.0 - index as f32) / 11.0)
            .collect::<Vec<_>>();
        let gate = Tensor::from_vec(gate_data, (ROWS, SPLIT), &device).unwrap();
        let up = Tensor::from_vec(up_data, (ROWS, SPLIT), &device).unwrap();
        let packed = Tensor::cat(&[&gate, &up], 1).unwrap();

        for activation in [
            GluActivationType::Silu,
            GluActivationType::Gelu,
            GluActivationType::Relu,
            GluActivationType::GeluErf,
            GluActivationType::Sigmoid,
        ] {
            let expected = fused_glu(&gate, &up, activation)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let actual = fused_split_glu(&packed, SPLIT, activation)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            assert_close(&actual, &expected, 1e-6);
        }
    }

    #[test]
    fn test_fused_sigmoid_glu_matches_candle_extremes() {
        use super::{GluActivationType, fused_glu};
        use inference_tensor::{Device, Tensor};

        let gate = Tensor::new(
            &[
                [f32::NEG_INFINITY, -100.0, -20.0],
                [-2.0, 0.0, 2.0],
                [20.0, 100.0, f32::INFINITY],
            ],
            &Device::Cpu,
        )
        .unwrap();
        let up = Tensor::new(
            &[[1.5f32, -2.0, 0.25], [3.0, -4.0, 5.0], [-0.5, 2.5, -3.0]],
            &Device::Cpu,
        )
        .unwrap();
        let expected = inference_tensor::nn::ops::sigmoid(&gate)
            .unwrap()
            .broadcast_mul(&up)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let actual = fused_glu(&gate, &up, GluActivationType::Sigmoid)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_close(&actual, &expected, 1e-6);
        assert!(actual.iter().all(|value| value.is_finite()));
    }

    #[cfg(feature = "cuda")]
    inference_tensor::gpu_cases!(
        cuda_cases,
        [
            bitwise_and_or_keep_i32_on_cuda,
            nonzero_and_cuda,
            test_bitpack_4bit_cuda,
            test_bitpack_8bit_cuda,
            test_bitwise_and_cuda,
            test_bitwise_or_cuda,
            test_fused_glu_cuda_all_activations,
            test_fused_glu_cuda_silu_f16,
            test_fused_glu_cuda_silu_f32,
            test_fused_glu_fp8_quantization_preserves_bf16_rounding_and_row_strides,
            test_fused_glu_matches_candle_fallback_bf16_cuda,
            test_fused_sigmoid_glu_cuda_row_strides_and_offsets,
            test_fused_split_glu_cuda_scalar_and_vector_paths,
            test_fused_split_glu_fp8_quantization_cuda,
            test_nonzero_cuda,
            test_nonzero_i32_cuda,
            test_softcap_cuda_f32
        ]
    );

    #[cfg(feature = "cuda")]
    fn test_fused_split_glu_cuda_scalar_and_vector_paths() {
        use super::{GluActivationType, fused_glu, fused_split_glu};
        use inference_tensor::{DType, Device, Tensor};

        const ROWS: usize = 3;

        let cpu = Device::Cpu;
        let cuda = Device::new_cuda(0).unwrap();
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            for split in [7, 8] {
                let gate_data = (0..ROWS * split)
                    .map(|index| (index as f32 - 10.0) / 8.0)
                    .collect::<Vec<_>>();
                let up_data = (0..ROWS * split)
                    .map(|index| (15.0 - index as f32) / 12.0)
                    .collect::<Vec<_>>();
                let gate = Tensor::from_vec(gate_data, (ROWS, split), &cuda)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap();
                let up = Tensor::from_vec(up_data, (ROWS, split), &cuda)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap();
                let packed = Tensor::cat(&[&gate, &up], 1).unwrap();
                let tolerance = if dtype == DType::F32 { 1e-6 } else { 2e-2 };

                for activation in [
                    GluActivationType::Silu,
                    GluActivationType::Gelu,
                    GluActivationType::Relu,
                    GluActivationType::GeluErf,
                    GluActivationType::Sigmoid,
                ] {
                    let expected = fused_glu(&gate, &up, activation)
                        .unwrap()
                        .to_dtype(DType::F32)
                        .unwrap()
                        .to_device(&cpu)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap();
                    let actual = fused_split_glu(&packed, split, activation)
                        .unwrap()
                        .to_dtype(DType::F32)
                        .unwrap()
                        .to_device(&cpu)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap();
                    assert_close(&actual, &expected, tolerance);
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    fn test_fused_split_glu_fp8_quantization_cuda() {
        use super::{GluActivationType, fused_split_glu, fused_split_glu_quantized_bf16};
        use float8::F8E4M3;
        use inference_tensor::{DType, Device, Tensor};

        const ROWS: usize = 5;
        const SPLIT: usize = 256;
        const GROUP_SIZE: usize = 128;
        const SCALE_STRIDE: usize = 8;
        const PACKED: usize = SPLIT * 2;
        const SCALE_TOLERANCE: f32 = 1.0e-6;
        const QUANTIZATION_TOLERANCE: f32 = 0.08;

        let cuda = Device::new_cuda(0).unwrap();
        let values = (0..ROWS * PACKED + 1)
            .map(|index| {
                let value = ((index * 17 + 11) % 97) as f32 - 48.0;
                value / 13.0
            })
            .collect::<Vec<_>>();
        let storage = Tensor::from_vec(values, ROWS * PACKED + 1, &cuda)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let input = storage
            .narrow(0, 1, ROWS * PACKED)
            .unwrap()
            .reshape((ROWS, PACKED))
            .unwrap();
        assert!(input.is_contiguous());
        assert_eq!(input.layout().start_offset(), 1);

        for activation in [
            GluActivationType::Silu,
            GluActivationType::Gelu,
            GluActivationType::Relu,
            GluActivationType::GeluErf,
            GluActivationType::Sigmoid,
        ] {
            let expected = fused_split_glu(&input, SPLIT, activation)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let (quantized, scales) =
                fused_split_glu_quantized_bf16(&input, SPLIT, GROUP_SIZE, SCALE_STRIDE, activation)
                    .unwrap();
            let quantized = quantized
                .to_device(&Device::Cpu)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<F8E4M3>()
                .unwrap();
            let scales = scales
                .to_device(&Device::Cpu)
                .unwrap()
                .to_vec2::<f32>()
                .unwrap();

            for row in 0..ROWS {
                for group in 0..SPLIT / GROUP_SIZE {
                    let start = row * SPLIT + group * GROUP_SIZE;
                    let end = start + GROUP_SIZE;
                    let maximum = expected[start..end]
                        .iter()
                        .copied()
                        .map(f32::abs)
                        .fold(0.0f32, f32::max);
                    let expected_scale = if maximum == 0.0 { 1.0 } else { maximum / 448.0 };
                    assert!(
                        (scales[group][row] - expected_scale).abs() <= SCALE_TOLERANCE,
                        "scale mismatch at row {row}, group {group}"
                    );
                    for column in group * GROUP_SIZE..(group + 1) * GROUP_SIZE {
                        let index = row * SPLIT + column;
                        let actual = quantized[index].to_f32() * scales[group][row];
                        let tolerance =
                            QUANTIZATION_TOLERANCE * expected[index].abs().max(maximum / 64.0);
                        assert!(
                            (actual - expected[index]).abs() <= tolerance,
                            "value mismatch at row {row}, column {column}: actual={actual}, expected={}",
                            expected[index]
                        );
                    }
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    fn test_fused_glu_fp8_quantization_preserves_bf16_rounding_and_row_strides() {
        use super::{GluActivationType, fused_glu, fused_glu_quantized_bf16};
        use float8::F8E4M3;
        use inference_tensor::{DType, Device, Tensor};

        const ROWS: usize = 5;
        const COLUMNS: usize = 256;
        const GROUP_SIZE: usize = 128;
        const SCALE_STRIDE: usize = 8;
        const GATE_WIDTH: usize = 280;
        const VALUE_WIDTH: usize = 296;
        const GATE_START: usize = 8;
        const VALUE_START: usize = 16;
        const QUANTIZATION_TOLERANCE: f32 = 0.08;

        let cuda = Device::new_cuda(0).unwrap();
        let gate_values = (0..ROWS * GATE_WIDTH)
            .map(|index| (((index * 17 + 5) % 101) as f32 - 50.0) / 19.0)
            .collect::<Vec<_>>();
        let value_values = (0..ROWS * VALUE_WIDTH)
            .map(|index| (((index * 13 + 7) % 89) as f32 - 44.0) / 17.0)
            .collect::<Vec<_>>();
        let gate = Tensor::from_vec(gate_values, (ROWS, 1, GATE_WIDTH), &cuda)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap()
            .narrow(2, GATE_START, COLUMNS)
            .unwrap();
        let value = Tensor::from_vec(value_values, (ROWS, 1, VALUE_WIDTH), &cuda)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap()
            .narrow(2, VALUE_START, COLUMNS)
            .unwrap();
        assert!(!gate.is_contiguous());
        assert!(!value.is_contiguous());
        assert_eq!(gate.layout().stride()[1], GATE_WIDTH);
        assert_eq!(value.layout().stride()[1], VALUE_WIDTH);

        let expected = fused_glu(&gate, &value, GluActivationType::Sigmoid)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let (quantized, scales) = fused_glu_quantized_bf16(
            &gate,
            &value,
            GROUP_SIZE,
            SCALE_STRIDE,
            GluActivationType::Sigmoid,
        )
        .unwrap()
        .unwrap();
        assert_eq!(quantized.dims(), &[ROWS, COLUMNS]);
        assert_eq!(scales.dims(), &[COLUMNS / GROUP_SIZE, SCALE_STRIDE]);
        let quantized = quantized
            .to_device(&Device::Cpu)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<F8E4M3>()
            .unwrap();
        let scales = scales
            .to_device(&Device::Cpu)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();

        for row in 0..ROWS {
            for group in 0..COLUMNS / GROUP_SIZE {
                let start = row * COLUMNS + group * GROUP_SIZE;
                let end = start + GROUP_SIZE;
                let maximum = expected[start..end]
                    .iter()
                    .copied()
                    .map(f32::abs)
                    .fold(0.0f32, f32::max);
                let expected_scale = if maximum == 0.0 { 1.0 } else { maximum / 448.0 };
                assert!((scales[group][row] - expected_scale).abs() <= 1.0e-6);
                for column in group * GROUP_SIZE..(group + 1) * GROUP_SIZE {
                    let index = row * COLUMNS + column;
                    let actual = quantized[index].to_f32() * scales[group][row];
                    let tolerance =
                        QUANTIZATION_TOLERANCE * expected[index].abs().max(maximum / 64.0);
                    assert!(
                        (actual - expected[index]).abs() <= tolerance,
                        "value mismatch at row {row}, column {column}: actual={actual}, expected={}",
                        expected[index]
                    );
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    fn test_fused_sigmoid_glu_cuda_row_strides_and_offsets() {
        use super::{GluActivationType, fused_glu};
        use inference_tensor::{DType, Device, Tensor};

        const ROWS: usize = 3;
        const COLS: usize = 8;

        let cpu = Device::Cpu;
        let cuda = Device::new_cuda(0).unwrap();
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            for (a_width, a_start, b_width, b_start) in [(13, 1, 15, 2), (16, 4, 16, 4)] {
                let a_data = (0..ROWS * a_width)
                    .map(|index| (index as f32 - 17.0) / 9.0)
                    .collect::<Vec<_>>();
                let b_data = (0..ROWS * b_width)
                    .map(|index| (23.0 - index as f32) / 13.0)
                    .collect::<Vec<_>>();
                let a = Tensor::from_vec(a_data, (ROWS, 1, a_width), &cuda)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
                    .narrow(2, a_start, COLS)
                    .unwrap();
                let b = Tensor::from_vec(b_data, (ROWS, 1, b_width), &cuda)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
                    .narrow(2, b_start, COLS)
                    .unwrap();
                assert!(!a.is_contiguous());
                assert!(!b.is_contiguous());
                assert_ne!(a.layout().start_offset(), 0);
                assert_ne!(b.layout().start_offset(), 0);

                let expected = inference_tensor::nn::ops::sigmoid(&a)
                    .unwrap()
                    .broadcast_mul(&b)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_device(&cpu)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let actual = fused_glu(&a, &b, GluActivationType::Sigmoid)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_device(&cpu)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let tolerance = if dtype == DType::F32 { 1e-6 } else { 2e-2 };
                assert_close(&actual, &expected, tolerance);
            }
        }
    }

    #[test]
    fn test_softcap_cpu_f32() {
        use super::softcap;
        use inference_tensor::Tensor;

        let device = inference_tensor::Device::Cpu;
        let cap = 30.0;
        let data: Vec<f32> = (-64..64).map(|i| i as f32 * 0.75).collect();
        let expected: Vec<f32> = data.iter().map(|x| (x / cap).tanh() * cap).collect();
        let input = Tensor::from_vec(data, &[8, 16], &device).unwrap();
        let output = softcap(&input, cap)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        assert_close(&output, &expected, 1e-6);
    }

    #[cfg(feature = "cuda")]
    fn test_softcap_cuda_f32() {
        use super::softcap;
        use inference_tensor::Tensor;

        let cpu = inference_tensor::Device::Cpu;
        let cuda = inference_tensor::Device::new_cuda(0).unwrap();
        let cap = 30.0;
        let data: Vec<f32> = (-128..128).map(|i| i as f32 * 0.5).collect();
        let input = Tensor::from_vec(data, &[4, 64], &cuda).unwrap();
        let expected = ((&input / cap as f64).unwrap().tanh().unwrap() * cap as f64)
            .unwrap()
            .to_device(&cpu)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let output = softcap(&input, cap)
            .unwrap()
            .to_device(&cpu)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        assert_close(&output, &expected, 5e-4);
    }

    #[cfg(feature = "metal")]
    #[test]
    fn test_softcap_metal_f32() {
        use super::softcap;
        use inference_tensor::Tensor;

        let cpu = inference_tensor::Device::Cpu;
        let metal = inference_tensor::Device::new_metal(0).unwrap();
        let cap = 30.0;
        let data: Vec<f32> = (-128..128).map(|i| i as f32 * 0.5).collect();
        let input = Tensor::from_vec(data, &[4, 64], &metal).unwrap();
        let expected = ((&input / cap as f64).unwrap().tanh().unwrap() * cap as f64)
            .unwrap()
            .to_device(&cpu)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let output = softcap(&input, cap)
            .unwrap()
            .to_device(&cpu)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        assert_close(&output, &expected, 1e-4);
    }

    #[test]
    fn test_nonzero_cpu() {
        use crate::utils::ops::NonZeroOp;
        use inference_tensor::Tensor;
        let device = inference_tensor::Device::Cpu;
        let a = Tensor::from_vec(
            vec![1f32, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0],
            &[2, 4],
            &device,
        )
        .unwrap();
        let b = a.nonzero().unwrap().to_vec2::<u32>().unwrap();
        assert_eq!(b, [[0, 0], [0, 2], [1, 0], [1, 2]]);
    }

    #[cfg(feature = "cuda")]
    fn test_nonzero_cuda() {
        use crate::utils::ops::NonZeroOp;
        use inference_tensor::Tensor;
        let device = inference_tensor::Device::new_cuda(0).unwrap();
        let a = Tensor::from_vec(
            vec![1f32, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0],
            &[2, 4],
            &device,
        )
        .unwrap();
        let b = a.nonzero().unwrap().to_vec2::<u32>().unwrap();
        assert_eq!(b, [[0, 0], [0, 2], [1, 0], [1, 2]]);
    }

    #[cfg(feature = "cuda")]
    fn test_nonzero_i32_cuda() {
        use crate::utils::ops::NonZeroOp;
        use inference_tensor::Tensor;
        let device = inference_tensor::Device::new_cuda(0).unwrap();
        let a = Tensor::from_vec(vec![0i32, 5, 0, 0, -3, 0, 0, 7], &[2, 4], &device).unwrap();
        let b = a.nonzero().unwrap().to_vec2::<u32>().unwrap();
        assert_eq!(b, [[0, 1], [1, 0], [1, 3]]);
    }

    #[test]
    fn test_bitwise_and_cpu() {
        use crate::utils::ops::BitWiseOp;
        use inference_tensor::Tensor;
        let device = inference_tensor::Device::Cpu;
        let a =
            Tensor::from_vec(vec![1i64, 2, 3, -1, -1, -1, -1, 4, 5, 7], (5, 2), &device).unwrap();
        let b =
            Tensor::from_vec(vec![-1i64, 2, 3, -1, 1, -1, -1, 4, 5, 7], (5, 2), &device).unwrap();
        let c = a.bitwise_and(&b).unwrap().to_vec2::<i64>().unwrap();
        assert_eq!(c, [[1, 2], [3, -1], [1, -1], [-1, 4], [5, 7]]);
    }

    #[cfg(feature = "cuda")]
    fn test_bitwise_and_cuda() {
        use crate::utils::ops::BitWiseOp;
        use inference_tensor::Tensor;
        let device = inference_tensor::Device::new_cuda(0).unwrap();
        let a =
            Tensor::from_vec(vec![1i64, 2, 3, -1, -1, -1, -1, 4, 5, 7], (5, 2), &device).unwrap();
        let b =
            Tensor::from_vec(vec![-1i64, 2, 3, -1, 1, -1, -1, 4, 0, 7], (5, 2), &device).unwrap();
        let c = a.bitwise_and(&b).unwrap().to_vec2::<i64>().unwrap();
        assert_eq!(c, [[1, 2], [3, -1], [1, -1], [-1, 4], [0, 7]]);
    }

    // every integer dtype the CUDA path takes keeps its dtype through and/or
    #[cfg(feature = "cuda")]
    fn bitwise_and_or_keep_i32_on_cuda() -> inference_tensor::Result<()> {
        use crate::utils::ops::BitWiseOp;
        use inference_tensor::Tensor;
        let device = inference_tensor::Device::new_cuda(0)?;
        let a = Tensor::from_vec(vec![1i32, 6, -1, 12], (2, 2), &device)?;
        let b = Tensor::from_vec(vec![3i32, 3, 8, -1], (2, 2), &device)?;
        let and = a.bitwise_and(&b)?;
        let or = a.bitwise_or(&b)?;
        assert_eq!(and.to_vec2::<i32>()?, [[1, 2], [8, 12]]);
        assert_eq!(or.to_vec2::<i32>()?, [[3, 7], [-1, -1]]);
        Ok(())
    }

    #[test]
    fn test_bitwise_or_cpu() {
        use crate::utils::ops::BitWiseOp;
        use inference_tensor::Tensor;
        let device = inference_tensor::Device::Cpu;
        let a =
            Tensor::from_vec(vec![1i64, 2, 3, -1, -1, -1, -1, 4, 5, 7], (5, 2), &device).unwrap();
        let b = Tensor::from_vec(vec![-1i64, 0, 0, 0, 0, 0, 0, 0, 0, 8], (5, 2), &device).unwrap();
        let c = a.bitwise_or(&b).unwrap().to_vec2::<i64>().unwrap();
        assert_eq!(c, [[-1, 2], [3, -1], [-1, -1], [-1, 4], [5, 15]]);
    }

    #[cfg(feature = "cuda")]
    fn test_bitwise_or_cuda() {
        use crate::utils::ops::BitWiseOp;
        use inference_tensor::Tensor;
        let device = inference_tensor::Device::new_cuda(0).unwrap();
        let a =
            Tensor::from_vec(vec![1i64, 2, 3, -1, -1, -1, -1, 4, 5, 7], (5, 2), &device).unwrap();
        let b = Tensor::from_vec(vec![-1i64, 0, 0, 0, 0, 0, 0, 0, 0, 8], (5, 2), &device).unwrap();
        let c = a.bitwise_or(&b).unwrap().to_vec2::<i64>().unwrap();
        assert_eq!(c, [[-1, 2], [3, -1], [-1, -1], [-1, 4], [5, 15]]);
    }

    #[cfg(feature = "metal")]
    #[test]
    fn test_bitwise_metal_unaligned_length() -> inference_tensor::Result<()> {
        use super::{BitWiseOp, LeftshiftOp};
        use inference_tensor::{Device, Tensor};

        const TEST_LENGTH: usize = 2049;
        const TEST_SHIFT: usize = 3;

        let device = Device::new_metal(0)?;
        let lhs = (0..TEST_LENGTH)
            .map(|index| (index.wrapping_mul(37).wrapping_add(11) & 0xff) as u8)
            .collect::<Vec<_>>();
        let rhs = (0..TEST_LENGTH)
            .map(|index| (index.wrapping_mul(19).wrapping_add(7) & 0xff) as u8)
            .collect::<Vec<_>>();
        let lhs_tensor = Tensor::from_vec(lhs.clone(), TEST_LENGTH, &device)?;
        let rhs_tensor = Tensor::from_vec(rhs.clone(), TEST_LENGTH, &device)?;

        let and = lhs_tensor
            .bitwise_and(&rhs_tensor)?
            .to_device(&Device::Cpu)?
            .to_vec1::<u8>()?;
        let or = lhs_tensor
            .bitwise_or(&rhs_tensor)?
            .to_device(&Device::Cpu)?
            .to_vec1::<u8>()?;
        let shifted = lhs_tensor
            .leftshift(TEST_SHIFT)?
            .to_device(&Device::Cpu)?
            .to_vec1::<u8>()?;

        assert_eq!(
            and,
            lhs.iter()
                .zip(&rhs)
                .map(|(lhs, rhs)| lhs & rhs)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            or,
            lhs.iter()
                .zip(&rhs)
                .map(|(lhs, rhs)| lhs | rhs)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            shifted,
            lhs.iter()
                .map(|value| value.wrapping_shl(TEST_SHIFT as u32))
                .collect::<Vec<_>>()
        );
        Ok(())
    }

    #[cfg(feature = "metal")]
    inference_tensor::gpu_cases!(
        metal_cases,
        [
            metal_bitwise_ops_match_the_cpu_in_every_dtype,
            metal_softmax_with_sinks_matches_the_exact_one,
        ]
    );

    #[cfg(feature = "metal")]
    fn metal_bitwise_ops_match_the_cpu_in_every_dtype() -> inference_tensor::Result<()> {
        use super::{BitWiseOp, LeftshiftOp};
        use inference_tensor::{DType, Device, Tensor};

        const LEN: usize = 259;
        // past 32 bits, and negative
        const STEP: i64 = -0x0123_4567_89AB;
        let metal = Device::new_metal(0)?;
        let wide = |from: i64| {
            (0..LEN as i64)
                .map(|i| (i + from) * STEP)
                .collect::<Vec<_>>()
        };
        for dtype in [DType::U8, DType::U32, DType::I32, DType::I64] {
            let mask = match dtype {
                DType::U8 => 0xff,
                DType::U32 => 0xffff_ffff,
                _ => -1,
            };
            let run = |device: &Device| -> inference_tensor::Result<Vec<Vec<i64>>> {
                let side = |from: i64| {
                    let values = wide(from);
                    let len = values.len();
                    match dtype {
                        DType::I32 => {
                            let values = values.iter().map(|v| *v as i32).collect::<Vec<_>>();
                            Tensor::from_vec(values, len, device)
                        }
                        DType::U32 => {
                            let values = values.iter().map(|v| *v as u32).collect::<Vec<_>>();
                            Tensor::from_vec(values, len, device)
                        }
                        DType::U8 => {
                            let values = values.iter().map(|v| *v as u8).collect::<Vec<_>>();
                            Tensor::from_vec(values, len, device)
                        }
                        _ => Tensor::from_vec(values, len, device),
                    }
                };
                let (a, b) = (side(3)?, side(71)?);
                [a.bitwise_and(&b)?, a.bitwise_or(&b)?, a.leftshift(3)?]
                    .iter()
                    .map(|t| t.to_device(&Device::Cpu)?.to_dtype(DType::I64)?.to_vec1())
                    .collect()
            };
            let got = run(&metal)?;
            assert_eq!(got, run(&Device::Cpu)?, "{dtype:?}");
            let and = wide(3).into_iter().zip(wide(71)).map(|(a, b)| a & b & mask);
            let and = and.map(|v| {
                if dtype == DType::I32 {
                    v as i32 as i64
                } else {
                    v
                }
            });
            assert_eq!(got[0], and.collect::<Vec<_>>(), "{dtype:?}");
        }
        Ok(())
    }

    #[cfg(feature = "metal")]
    fn metal_softmax_with_sinks_matches_the_exact_one() -> inference_tensor::Result<()> {
        use inference_tensor::{DType, Device, Tensor};

        const BATCH: usize = 2;
        const HEADS: usize = 3;
        const QUERIES: usize = 5;
        let metal = Device::new_metal(0)?;
        for (dtype, unit) in [
            (DType::F32, 1e-6),
            (DType::F16, half::f16::EPSILON.to_f64()),
            (DType::BF16, half::bf16::EPSILON.to_f64()),
        ] {
            // one key, fewer than a simdgroup, and more than a threadgroup
            for keys in [1usize, 31, 1027] {
                let n = BATCH * HEADS * QUERIES * keys;
                // eighths, exact in 16 bits
                let logits = (0..n)
                    .map(|i| ((i * 7919) % 97) as f32 / 8.0 - 6.0)
                    .collect::<Vec<_>>();
                let sinks = [-1.0f32, 5.5, 0.25, 7.0];
                let x = Tensor::from_vec(logits.clone(), (BATCH, HEADS, QUERIES, keys), &metal)?
                    .to_dtype(dtype)?;
                let s = Tensor::new(&sinks, &metal)?
                    .to_dtype(dtype)?
                    .narrow(0, 1, HEADS)?;
                let got = super::softmax_with_sinks(&x, &s, None)?
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                for (row, (got, logits)) in got.chunks(keys).zip(logits.chunks(keys)).enumerate() {
                    let sink = f64::from(sinks[1 + row / QUERIES % HEADS]).exp();
                    let sum = sink + logits.iter().map(|l| f64::from(*l).exp()).sum::<f64>();
                    for (got, logit) in got.iter().zip(logits) {
                        let want = f64::from(*logit).exp() / sum;
                        // F16 loses relative precision below its normal range
                        let limit = unit * want.max(f64::from(half::f16::MIN_POSITIVE));
                        assert!(
                            (f64::from(*got) - want).abs() <= limit,
                            "{dtype:?} {keys} keys: {got} for {want}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_nonzero_and() {
        use crate::utils::ops::{BitWiseOp, NonZeroOp};
        use inference_tensor::{Device, Tensor};

        let input1 = Tensor::from_vec(
            vec![1i64, 2, 3, -1, -1, -1, -1, 4, 5, 7],
            (10,),
            &Device::Cpu,
        )
        .unwrap();
        let input2 = Tensor::from_vec(
            vec![-1i64, 2, 3, -1, 1, -1, -1, 4, 5, 7],
            (10,),
            &Device::Cpu,
        )
        .unwrap();
        let input = Tensor::stack(&[input1, input2], 0).unwrap();

        let lt = input.lt(0.0).unwrap();
        let gt = input.gt(-10.0).unwrap();
        let res = lt
            .bitwise_and(&gt)
            .unwrap()
            .nonzero()
            .unwrap()
            .to_vec2::<u32>()
            .unwrap();

        assert_eq!(
            res,
            [
                [0, 3],
                [0, 4],
                [0, 5],
                [0, 6],
                [1, 0],
                [1, 3],
                [1, 5],
                [1, 6]
            ]
        );
    }

    #[cfg(feature = "cuda")]
    fn nonzero_and_cuda() {
        use crate::utils::ops::{BitWiseOp, NonZeroOp};
        use inference_tensor::{Device, Tensor};

        let device = Device::new_cuda(0).unwrap();
        let input1 =
            Tensor::from_vec(vec![1i64, 2, 3, -1, -1, -1, -1, 4, 5, 7], (10,), &device).unwrap();
        let input2 =
            Tensor::from_vec(vec![-1i64, 2, 3, -1, 1, -1, -1, 4, 5, 7], (10,), &device).unwrap();
        let input = Tensor::stack(&[input1, input2], 0).unwrap();

        let lt = input.lt(0.0).unwrap();
        let gt = input.gt(-10.0).unwrap();
        let res = lt
            .bitwise_and(&gt)
            .unwrap()
            .nonzero()
            .unwrap()
            .to_vec2::<u32>()
            .unwrap();

        assert_eq!(
            res,
            [
                [0, 3],
                [0, 4],
                [0, 5],
                [0, 6],
                [1, 0],
                [1, 3],
                [1, 5],
                [1, 6]
            ]
        );
    }

    #[test]
    fn test_bitpack_8bit_cpu() {
        use crate::HqqBits;
        use inference_tensor::{Device, Tensor};
        let bits = HqqBits::Eight;
        let device = Device::Cpu;
        let wq = Tensor::from_vec(vec![257_i32, 258, 259, 260, 511, 512], (3, 2), &device).unwrap();
        let c = bits.bitpack_type()(wq.clone())
            .unwrap()
            .to_vec2::<u8>()
            .unwrap();
        assert_eq!(c, [[1, 2], [3, 4], [255, 0]]);
    }

    #[cfg(feature = "cuda")]
    fn test_bitpack_8bit_cuda() {
        use crate::HqqBits;
        use inference_tensor::{Device, Tensor};
        let bits = HqqBits::Eight;
        let device = Device::new_cuda(0).unwrap();
        // Use U8 tensor directly to avoid candle's to_dtype which may not have
        // PTX compiled for newer GPU architectures (e.g., SM 120)
        let wq = Tensor::from_vec(vec![1_u8, 2, 3, 4, 255, 0], (3, 2), &device).unwrap();
        let c = bits.bitpack_type()(wq.clone())
            .unwrap()
            .to_vec2::<u8>()
            .unwrap();
        assert_eq!(c, [[1, 2], [3, 4], [255, 0]]);
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_bitpack_of_float_codes_matches_the_cpu() {
        use crate::HqqBits;
        use inference_tensor::{DType, Device, Tensor};
        const ROWS: usize = 40;
        // not a multiple of a threadgroup
        const COLS: usize = 13;
        let device = Device::new_metal(0).unwrap();
        for bits in [
            HqqBits::Eight,
            HqqBits::Four,
            HqqBits::Three,
            HqqBits::Two,
            HqqBits::One,
        ] {
            let levels = 1usize << bits as usize;
            let codes = (0..ROWS * COLS)
                .map(|i| (i * 37 % levels) as f32)
                .collect::<Vec<_>>();
            let codes = Tensor::from_vec(codes, (ROWS, COLS), &Device::Cpu).unwrap();
            let want = bits.bitpack_type()(codes.clone()).unwrap();
            let got = bits.bitpack_type()(codes.to_device(&device).unwrap()).unwrap();
            assert_eq!(got.dtype(), want.dtype());
            let difference = (got
                .to_device(&Device::Cpu)
                .unwrap()
                .to_dtype(DType::F64)
                .unwrap()
                - want.to_dtype(DType::F64).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f64>()
            .unwrap();
            assert_eq!(difference, 0.0, "{bits:?}");
        }
    }

    #[test]
    fn test_bitpack_4bit() {
        use crate::HqqBits;
        use inference_tensor::{Device, Tensor};
        let bits = HqqBits::Four;
        let device = Device::Cpu;
        let wq = Tensor::from_vec(vec![1_u8, 2, 3, 4, 5, 6], (3, 2), &device).unwrap();
        let c = bits.bitpack_type()(wq.clone())
            .unwrap()
            .to_vec2::<u8>()
            .unwrap();
        assert_eq!(c, [[19, 36]]);
    }

    #[cfg(feature = "cuda")]
    fn test_bitpack_4bit_cuda() {
        use crate::HqqBits;
        use inference_tensor::{Device, Tensor};
        let bits = HqqBits::Four;
        let device = Device::new_cuda(0).unwrap();
        let wq = Tensor::from_vec(vec![1_u8, 2, 3, 4, 5, 6], (3, 2), &device).unwrap();
        let c = bits.bitpack_type()(wq.clone())
            .unwrap()
            .to_vec2::<u8>()
            .unwrap();
        assert_eq!(c, [[19, 36]]);
    }

    #[cfg(feature = "metal")]
    #[test]
    fn test_bitpack_4bit_metal() {
        use crate::HqqBits;
        use inference_tensor::{Device, Tensor};
        let bits = HqqBits::Four;
        let device = Device::new_metal(0).unwrap();
        let wq = Tensor::from_vec(vec![1_u8, 2, 3, 4, 5, 6], (3, 2), &device).unwrap();
        let c = bits.bitpack_type()(wq.clone())
            .unwrap()
            .to_vec2::<u8>()
            .unwrap();
        assert_eq!(c, [[19, 36]]);
    }
    #[cfg(feature = "metal")]
    #[test]
    fn test_fused_glu_metal_silu_f32() {
        use super::{GluActivationType, fused_glu};
        use inference_tensor::Tensor;

        let cpu = inference_tensor::Device::Cpu;
        let metal = inference_tensor::Device::new_metal(0).unwrap();

        let a_data: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) / 64.0).collect();
        let b_data: Vec<f32> = (0..256).map(|i| (i as f32 * 0.7 - 90.0) / 50.0).collect();

        let a_cpu = Tensor::from_vec(a_data.clone(), &[4, 64], &cpu).unwrap();
        let b_cpu = Tensor::from_vec(b_data.clone(), &[4, 64], &cpu).unwrap();
        let a_metal = Tensor::from_vec(a_data, &[4, 64], &metal).unwrap();
        let b_metal = Tensor::from_vec(b_data, &[4, 64], &metal).unwrap();

        let cpu_result = fused_glu(&a_cpu, &b_cpu, GluActivationType::Silu)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        let metal_result = fused_glu(&a_metal, &b_metal, GluActivationType::Silu)
            .unwrap()
            .to_device(&cpu)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();

        for (row_cpu, row_metal) in cpu_result.iter().zip(metal_result.iter()) {
            for (c, m) in row_cpu.iter().zip(row_metal.iter()) {
                let diff = (c - m).abs();
                assert!(
                    diff < 1e-4,
                    "SiLU F32 mismatch: cpu={c}, metal={m}, diff={diff}"
                );
            }
        }
    }

    #[cfg(feature = "metal")]
    #[test]
    fn test_fused_glu_metal_silu_f16() {
        use super::{GluActivationType, fused_glu};
        use inference_tensor::{DType, Tensor};

        let cpu = inference_tensor::Device::Cpu;
        let metal = inference_tensor::Device::new_metal(0).unwrap();

        let a_data: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) / 64.0).collect();
        let b_data: Vec<f32> = (0..256).map(|i| (i as f32 * 0.7 - 90.0) / 50.0).collect();

        let a_cpu = Tensor::from_vec(a_data.clone(), &[256], &cpu)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let b_cpu = Tensor::from_vec(b_data.clone(), &[256], &cpu)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let a_metal = Tensor::from_vec(a_data, &[256], &metal)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let b_metal = Tensor::from_vec(b_data, &[256], &metal)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();

        let cpu_result = fused_glu(&a_cpu, &b_cpu, GluActivationType::Silu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let metal_result = fused_glu(&a_metal, &b_metal, GluActivationType::Silu)
            .unwrap()
            .to_device(&cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        for (i, (c, m)) in cpu_result.iter().zip(metal_result.iter()).enumerate() {
            let diff = (c - m).abs();
            assert!(
                diff < 1e-2,
                "SiLU F16 mismatch at {i}: cpu={c}, metal={m}, diff={diff}"
            );
        }
    }

    #[cfg(feature = "metal")]
    #[test]
    fn test_fused_glu_metal_all_activations() {
        use super::{GluActivationType, fused_glu};
        use inference_tensor::Tensor;

        let cpu = inference_tensor::Device::Cpu;
        let metal = inference_tensor::Device::new_metal(0).unwrap();

        let a_data: Vec<f32> = (0..128).map(|i| (i as f32 - 64.0) / 32.0).collect();
        let b_data: Vec<f32> = (0..128).map(|i| (i as f32 * 0.5 - 32.0) / 20.0).collect();

        for act in [
            GluActivationType::Silu,
            GluActivationType::Gelu,
            GluActivationType::Relu,
            GluActivationType::GeluErf,
            GluActivationType::Sigmoid,
        ] {
            let a_cpu = Tensor::from_vec(a_data.clone(), &[128], &cpu).unwrap();
            let b_cpu = Tensor::from_vec(b_data.clone(), &[128], &cpu).unwrap();
            let a_metal = Tensor::from_vec(a_data.clone(), &[128], &metal).unwrap();
            let b_metal = Tensor::from_vec(b_data.clone(), &[128], &metal).unwrap();

            let cpu_result = fused_glu(&a_cpu, &b_cpu, act)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let metal_result = fused_glu(&a_metal, &b_metal, act)
                .unwrap()
                .to_device(&cpu)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();

            for (i, (c, m)) in cpu_result.iter().zip(metal_result.iter()).enumerate() {
                let diff = (c - m).abs();
                assert!(
                    diff < 1e-4,
                    "{act:?} F32 mismatch at {i}: cpu={c}, metal={m}, diff={diff}"
                );
            }
        }
    }

    /// Test that fused_glu matches candle's fallback path (a.gelu() * b) for BF16.
    /// This was the exact scenario that caused model failure (Gemma 3 4B, BF16, GeluPytorchTanh).
    #[cfg(feature = "metal")]
    #[test]
    fn test_fused_glu_matches_candle_fallback_bf16() {
        use super::{GluActivationType, fused_glu};
        use inference_tensor::{DType, Tensor};

        let metal = inference_tensor::Device::new_metal(0).unwrap();

        // Use realistic-sized data matching model dimensions
        let n = 10240;
        let a_data: Vec<f32> = (0..n).map(|i| (i as f32 - 5120.0) / 2560.0).collect();
        let b_data: Vec<f32> = (0..n).map(|i| (i as f32 * 0.3 - 1500.0) / 1000.0).collect();

        let a_metal = Tensor::from_vec(a_data.clone(), &[1, 2, n / 2], &metal)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let b_metal = Tensor::from_vec(b_data.clone(), &[1, 2, n / 2], &metal)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();

        // Fused path
        let fused = fused_glu(&a_metal, &b_metal, GluActivationType::Gelu).unwrap();

        // Candle's fallback: a.gelu() * b (the tanh-approx GELU)
        let fallback = (a_metal.gelu().unwrap() * &b_metal).unwrap();

        let fused_f32 = fused
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let fallback_f32 = fallback
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        let mut max_diff: f32 = 0.0;
        let mut num_mismatches = 0;
        for (f, fb) in fused_f32.iter().zip(fallback_f32.iter()) {
            let diff = (f - fb).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            if diff > 0.0 {
                num_mismatches += 1;
            }
        }
        eprintln!(
            "BF16 Gelu fused vs fallback: max_diff={max_diff}, mismatches={num_mismatches}/{}",
            fused_f32.len()
        );
        // Allow up to 1 BF16 ULP difference (0.015625 at values around 1-2)
        // This is acceptable since Metal compiler may keep intermediate precision
        assert!(
            max_diff <= 0.015625,
            "BF16 Gelu fused vs candle fallback max_diff {max_diff} exceeds 1 BF16 ULP"
        );
    }

    #[cfg(feature = "cuda")]
    fn test_fused_glu_cuda_silu_f32() {
        use super::{GluActivationType, fused_glu};
        use inference_tensor::Tensor;

        let cpu = inference_tensor::Device::Cpu;
        let cuda = inference_tensor::Device::new_cuda(0).unwrap();

        let a_data: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) / 64.0).collect();
        let b_data: Vec<f32> = (0..256).map(|i| (i as f32 * 0.7 - 90.0) / 50.0).collect();

        let a_cpu = Tensor::from_vec(a_data.clone(), &[4, 64], &cpu).unwrap();
        let b_cpu = Tensor::from_vec(b_data.clone(), &[4, 64], &cpu).unwrap();
        let a_cuda = Tensor::from_vec(a_data, &[4, 64], &cuda).unwrap();
        let b_cuda = Tensor::from_vec(b_data, &[4, 64], &cuda).unwrap();

        let cpu_result = fused_glu(&a_cpu, &b_cpu, GluActivationType::Silu)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        let cuda_result = fused_glu(&a_cuda, &b_cuda, GluActivationType::Silu)
            .unwrap()
            .to_device(&cpu)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();

        for (row_cpu, row_cuda) in cpu_result.iter().zip(cuda_result.iter()) {
            for (c, g) in row_cpu.iter().zip(row_cuda.iter()) {
                let diff = (c - g).abs();
                assert!(
                    diff < 1e-4,
                    "SiLU F32 mismatch: cpu={c}, cuda={g}, diff={diff}"
                );
            }
        }
    }

    #[cfg(feature = "cuda")]
    fn test_fused_glu_cuda_silu_f16() {
        use super::{GluActivationType, fused_glu};
        use inference_tensor::{DType, Tensor};

        let cpu = inference_tensor::Device::Cpu;
        let cuda = inference_tensor::Device::new_cuda(0).unwrap();

        let a_data: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) / 64.0).collect();
        let b_data: Vec<f32> = (0..256).map(|i| (i as f32 * 0.7 - 90.0) / 50.0).collect();

        let a_cpu = Tensor::from_vec(a_data.clone(), &[256], &cpu)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let b_cpu = Tensor::from_vec(b_data.clone(), &[256], &cpu)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let a_cuda = Tensor::from_vec(a_data, &[256], &cuda)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let b_cuda = Tensor::from_vec(b_data, &[256], &cuda)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();

        let cpu_result = fused_glu(&a_cpu, &b_cpu, GluActivationType::Silu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let cuda_result = fused_glu(&a_cuda, &b_cuda, GluActivationType::Silu)
            .unwrap()
            .to_device(&cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        for (i, (c, g)) in cpu_result.iter().zip(cuda_result.iter()).enumerate() {
            let diff = (c - g).abs();
            assert!(
                diff < 1e-2,
                "SiLU F16 mismatch at {i}: cpu={c}, cuda={g}, diff={diff}"
            );
        }
    }

    #[cfg(feature = "cuda")]
    fn test_fused_glu_cuda_all_activations() {
        use super::{GluActivationType, fused_glu};
        use inference_tensor::Tensor;

        let cpu = inference_tensor::Device::Cpu;
        let cuda = inference_tensor::Device::new_cuda(0).unwrap();

        let a_data: Vec<f32> = (0..128).map(|i| (i as f32 - 64.0) / 32.0).collect();
        let b_data: Vec<f32> = (0..128).map(|i| (i as f32 * 0.5 - 32.0) / 20.0).collect();

        for act in [
            GluActivationType::Silu,
            GluActivationType::Gelu,
            GluActivationType::Relu,
            GluActivationType::GeluErf,
            GluActivationType::Sigmoid,
        ] {
            let a_cpu = Tensor::from_vec(a_data.clone(), &[128], &cpu).unwrap();
            let b_cpu = Tensor::from_vec(b_data.clone(), &[128], &cpu).unwrap();
            let a_cuda = Tensor::from_vec(a_data.clone(), &[128], &cuda).unwrap();
            let b_cuda = Tensor::from_vec(b_data.clone(), &[128], &cuda).unwrap();

            let cpu_result = fused_glu(&a_cpu, &b_cpu, act)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let cuda_result = fused_glu(&a_cuda, &b_cuda, act)
                .unwrap()
                .to_device(&cpu)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();

            for (i, (c, g)) in cpu_result.iter().zip(cuda_result.iter()).enumerate() {
                let diff = (c - g).abs();
                assert!(
                    diff < 1e-4,
                    "{act:?} F32 mismatch at {i}: cpu={c}, cuda={g}, diff={diff}"
                );
            }
        }
    }

    #[cfg(feature = "cuda")]
    fn test_fused_glu_matches_candle_fallback_bf16_cuda() {
        use super::{GluActivationType, fused_glu};
        use inference_tensor::{DType, Tensor};

        let cuda = inference_tensor::Device::new_cuda(0).unwrap();

        let n = 10240;
        let a_data: Vec<f32> = (0..n).map(|i| (i as f32 - 5120.0) / 2560.0).collect();
        let b_data: Vec<f32> = (0..n).map(|i| (i as f32 * 0.3 - 1500.0) / 1000.0).collect();

        let a_cuda = Tensor::from_vec(a_data.clone(), &[1, 2, n / 2], &cuda)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let b_cuda = Tensor::from_vec(b_data.clone(), &[1, 2, n / 2], &cuda)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();

        // Fused path
        let fused = fused_glu(&a_cuda, &b_cuda, GluActivationType::Gelu).unwrap();

        // Candle's fallback: a.gelu() * b (the tanh-approx GELU)
        let fallback = (a_cuda.gelu().unwrap() * &b_cuda).unwrap();

        let fused_f32 = fused
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let fallback_f32 = fallback
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        let mut max_diff: f32 = 0.0;
        let mut num_mismatches = 0;
        for (f, fb) in fused_f32.iter().zip(fallback_f32.iter()) {
            let diff = (f - fb).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            if diff > 0.0 {
                num_mismatches += 1;
            }
        }
        eprintln!(
            "CUDA BF16 Gelu fused vs fallback: max_diff={max_diff}, mismatches={num_mismatches}/{}",
            fused_f32.len()
        );
        // Allow up to 1 BF16 ULP difference (0.015625 at values around 1-2)
        assert!(
            max_diff <= 0.015625,
            "CUDA BF16 Gelu fused vs candle fallback max_diff {max_diff} exceeds 1 BF16 ULP"
        );
    }
}

#[cfg(all(test, feature = "cuda"))]
mod dense_last_dim_layout_tests {
    use super::dense_last_dim_layout;
    use inference_tensor::{Layout, Shape};

    fn layout(dims: &[usize], stride: &[usize]) -> Option<(usize, usize, usize)> {
        dense_last_dim_layout(&Layout::new(Shape::from(dims), stride.to_vec(), 0))
            .map(|l| (l.rows, l.cols, l.row_stride))
    }

    #[test]
    fn size_one_dims_ignore_their_strides() {
        assert_eq!(layout(&[1, 1, 8], &[8, 8, 1]), Some((1, 8, 8)));
        assert_eq!(layout(&[1, 1, 8], &[1, 1, 1]), Some((1, 8, 8)));
        assert_eq!(layout(&[2, 1, 8], &[8, 1, 1]), Some((2, 8, 8)));
        assert_eq!(layout(&[1, 3, 8], &[0, 16, 1]), Some((3, 8, 16)));
    }

    #[test]
    fn strided_and_dense_rows() {
        assert_eq!(layout(&[4, 8], &[8, 1]), Some((4, 8, 8)));
        assert_eq!(layout(&[4, 8], &[16, 1]), Some((4, 8, 16)));
        assert_eq!(layout(&[2, 3, 8], &[48, 16, 1]), Some((6, 8, 16)));
        assert_eq!(layout(&[8], &[1]), Some((1, 8, 8)));
    }

    #[test]
    fn rejects_non_row_dense() {
        assert_eq!(layout(&[4, 8], &[1, 4]), None);
        assert_eq!(layout(&[4, 8], &[4, 1]), None);
        assert_eq!(layout(&[2, 3, 8], &[64, 16, 1]), None);
    }
}

#[cfg(test)]
mod moe_glu_tests {
    use super::MoeGlu;

    #[test]
    fn cpu_glus_cap_the_gate_and_the_up_value() {
        let silu = |x: f64| x / (1.0 + (-x).exp());
        for gate in [-20.0f32, -1.5, 0.0, 0.3, 2.0, 40.0] {
            for up in [-30.0f32, -0.4, 0.0, 0.7, 25.0] {
                let (g, u) = (f64::from(gate), f64::from(up));
                let clamped = MoeGlu::ClampedSilu {
                    gate_cap: 0.5,
                    up_cap: 0.5,
                }
                .apply_cpu(gate, up);
                let want = silu(g.min(0.5)) * u.clamp(-0.5, 0.5);
                assert!((f64::from(clamped) - want).abs() < 1e-6, "{gate} {up}");
                let softcapped = MoeGlu::SoftcapSilu {
                    gate_cap: 3.0,
                    up_cap: 2.0,
                }
                .apply_cpu(gate, up);
                let want = 3.0 * (g / 3.0).tanh() / (1.0 + (-g).exp()) * 2.0 * (u / 2.0).tanh();
                assert!((f64::from(softcapped) - want).abs() < 1e-5, "{gate} {up}");
            }
        }
    }
}
