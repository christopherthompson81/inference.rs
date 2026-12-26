//! The fused CUDA kernel for a folded weight's rotation (`kernels/cuda/hadamard/hadamard.cu`).

use inference_tensor::cuda::cudarc::driver::DeviceRepr;
use inference_tensor::cuda_backend::CudaDType;
use inference_tensor::{CudaStorage, DType, Result, Storage, Tensor, WithDType};

use super::hadamard::{HadamardRotation, ValueHeads};
use crate::utils::slice_ptr;

/// The widest block whose f32 values fit the shared memory every GPU grants without opting in for more.
pub(super) const MAX_BLOCK: usize = 4096;

// as the kernel numbers them
const DTYPE_F32: i32 = 0;
const DTYPE_F16: i32 = 1;
const DTYPE_BF16: i32 = 2;

inference_tensor::kernel_library! {
    library = "inferencequant";
    path = option_env!("INFERENCE_KERNEL_LIB_INFERENCEQUANT").unwrap_or("");
    id = option_env!("INFERENCE_KERNEL_ID_INFERENCEQUANT").unwrap_or("");
    unsafe extern "C" {
        fn launch_hadamard_rotation(
            x: *const u8,
            signs: *const f32,
            out: *mut u8,
            rows: i64,
            width: i32,
            block: i32,
            keys: i32,
            per_key: i32,
            unfold: bool,
            dtype: i32,
            stream: inference_tensor::cuda::cudarc::driver::sys::CUstream,
        ) -> i32;
    }
}

/// `xs` rotated, or folded rows back as they were with `unfold`, in their own dtype.
pub(super) fn transform(rotation: &HadamardRotation, xs: &Tensor, unfold: bool) -> Result<Tensor> {
    match xs.dtype() {
        DType::F32 => run::<f32>(rotation, xs, unfold, DTYPE_F32),
        DType::F16 => run::<half::f16>(rotation, xs, unfold, DTYPE_F16),
        DType::BF16 => run::<half::bf16>(rotation, xs, unfold, DTYPE_BF16),
        other => inference_tensor::bail!("a folded weight does not take {other:?}"),
    }
}

fn run<T: CudaDType + DeviceRepr + WithDType>(
    rotation: &HadamardRotation,
    xs: &Tensor,
    unfold: bool,
    dtype: i32,
) -> Result<Tensor> {
    let width = rotation.width;
    let count = xs.elem_count();
    if count == 0 {
        return Ok(xs.clone());
    }
    if xs.dims().last() != Some(&width) {
        inference_tensor::bail!("a rotation of {width} columns cannot take {:?}", xs.shape());
    }
    ensure_loaded().map_err(inference_tensor::Error::msg)?;
    let ValueHeads { keys, per_key } = rotation.value_heads.unwrap_or(ValueHeads {
        keys: 1,
        per_key: 1,
    });
    let xs = xs.contiguous()?;
    let dev = xs.device().as_cuda_device()?;
    let (storage, layout) = xs.storage_and_layout();
    let signs = rotation.signs.as_ref().map(Tensor::storage_and_layout);
    let Storage::Cuda(input) = &*storage else {
        inference_tensor::bail!("a CUDA rotation takes CUDA values");
    };
    // SAFETY: the kernel writes every element
    let out = unsafe { dev.alloc::<T>(count)? };
    {
        let signs = match &signs {
            Some((storage, layout)) => {
                let Storage::Cuda(signs) = &**storage else {
                    inference_tensor::bail!("a CUDA rotation takes CUDA signs");
                };
                Some(slice_ptr(
                    signs.as_cuda_slice::<f32>()?,
                    layout.start_offset(),
                ))
            }
            None => None,
        };
        let (x_ptr, _x) = slice_ptr(input.as_cuda_slice::<T>()?, layout.start_offset());
        let (out_ptr, _out) = slice_ptr(&out, 0);
        // SAFETY: live device buffers of `rows * width` values and `width` signs, on this device's stream
        let status = unsafe {
            launch_hadamard_rotation(
                x_ptr as *const u8,
                signs.as_ref().map_or(0, |(ptr, _)| *ptr) as *const f32,
                out_ptr as *mut u8,
                (count / width) as i64,
                width as i32,
                rotation.block as i32,
                keys as i32,
                per_key as i32,
                unfold,
                dtype,
                dev.cuda_stream().cu_stream(),
            )
        };
        if status != 0 {
            inference_tensor::bail!("the Hadamard kernel failed to launch (CUDA error {status})");
        }
    }
    Ok(Tensor::from((
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
        xs.shape().clone(),
    )))
}
