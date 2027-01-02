#[cfg(feature = "cuda")]
pub(crate) mod ffi;
mod fp8;
pub(crate) mod isq;
pub mod log;
mod ops;
mod uqff;

pub(crate) use fp8::contiguous_fp8;
pub use ops::METAL_SINKS_HEAD_SIZES;
pub use ops::flash_attn_sinks_metal;
pub use ops::flash_attn_sinks_varlen_metal;
#[cfg(feature = "cuda")]
pub(crate) use ops::fused_glu_quantized_bf16;
#[cfg(all(
    feature = "cuda",
    any(
        all(has_cutlass_fp8_sm90_kernels, has_deepgemm_fp8_sm90_provider),
        all(has_blockwise_fp8_kernels, feature = "cutile")
    )
))]
pub(crate) use ops::fused_split_glu_quantized_bf16;
#[cfg(feature = "cuda")]
pub use ops::gptoss_swiglu_fused;
pub use ops::softcap;
pub use ops::softmax_with_sinks;
pub(crate) use ops::vulkan_glu_act;
pub use ops::{BitWiseOp, LeftshiftOp, NonZeroOp};
pub use ops::{GluActivationType, MoeGlu, fused_glu, fused_split_glu};
pub(crate) use uqff::{data_to_bytes, dtype_to_uqff_code, uqff_code_to_dtype};

#[cfg(feature = "cuda")]
use inference_tensor::{
    CudaDevice, Device, Tensor,
    cuda::cudarc::{
        self,
        driver::{CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr},
    },
};

#[cfg(feature = "cuda")]
pub(crate) fn get_cuda_device(x: &Tensor) -> inference_tensor::Result<&CudaDevice> {
    match x.device() {
        Device::Cuda(dev) => Ok(dev),
        _ => inference_tensor::bail!("Expected CUDA device"),
    }
}

#[cfg(feature = "cuda")]
pub fn slice_ptr<T: DeviceRepr>(
    v: &CudaSlice<T>,
    lo: usize,
) -> (u64, cudarc::driver::SyncOnDrop<'_>) {
    slice_ptr_on_stream(v, lo, v.stream())
}

#[cfg(feature = "cuda")]
pub fn slice_ptr_on_stream<'a, T: DeviceRepr>(
    v: &'a CudaSlice<T>,
    lo: usize,
    stream: &'a CudaStream,
) -> (u64, cudarc::driver::SyncOnDrop<'a>) {
    let (ptr, guard) = v.device_ptr(stream);
    (ptr + (lo * std::mem::size_of::<T>()) as u64, guard)
}

#[cfg(feature = "cuda")]
pub fn slice_ptr_mut_on_stream<'a, T: DeviceRepr>(
    v: &'a mut CudaSlice<T>,
    lo: usize,
    stream: &'a CudaStream,
) -> (u64, cudarc::driver::SyncOnDrop<'a>) {
    let (ptr, guard) = v.device_ptr_mut(stream);
    (ptr + (lo * std::mem::size_of::<T>()) as u64, guard)
}
