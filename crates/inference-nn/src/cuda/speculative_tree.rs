//! A tree verify step's attention mask, built on the device from its parents and base positions, so a captured step
//! rebuilds it from buffers each replay refreshes.

use inference_tensor::cuda_backend::cudarc::driver::DevicePtr;
use inference_tensor::{DType, Result, Tensor};

/// The `[batch, rows, n_kv]` f16 mask: 0 at the cells before each sequence's row 0 and at a row's ancestors and
/// itself (within `window` when set), -inf elsewhere. `parents` is `[batch, rows]` i32, `base` `[batch]` u32.
pub fn tree_attention_mask(
    parents: &Tensor,
    base: &Tensor,
    n_kv: usize,
    window: Option<usize>,
) -> Result<Tensor> {
    let (batch, rows) = parents.dims2()?;
    if parents.dtype() != DType::I32 || base.dtype() != DType::U32 || base.dims1()? != batch {
        inference_tensor::bail!(
            "a tree mask takes i32 parents [batch, rows] and u32 bases [batch]"
        );
    }
    let (parents, base) = (parents.contiguous()?, base.contiguous()?);
    let device = parents.device().as_cuda_device()?;
    let int = |value: usize| i32::try_from(value).map_err(inference_tensor::Error::wrap);
    let (parents_storage, parents_layout) = parents.storage_and_layout();
    let (base_storage, base_layout) = base.storage_and_layout();
    let parents_slice = match &*parents_storage {
        inference_tensor::Storage::Cuda(storage) => storage.as_cuda_slice::<i32>()?,
        _ => inference_tensor::bail!("tree parents must be on CUDA"),
    };
    let base_slice = match &*base_storage {
        inference_tensor::Storage::Cuda(storage) => storage.as_cuda_slice::<u32>()?,
        _ => inference_tensor::bail!("tree bases must be on CUDA"),
    };
    let stream = device.cuda_stream();
    let mask = unsafe { device.alloc::<half::f16>(batch * rows * n_kv)? };
    {
        let parents_ptr = parents_slice
            .slice(parents_layout.start_offset()..)
            .device_ptr(&stream)
            .0;
        let base_ptr = base_slice
            .slice(base_layout.start_offset()..)
            .device_ptr(&stream)
            .0;
        let mask_ptr = mask.device_ptr(&stream).0;
        unsafe {
            super::ffi::speculative_tree_mask(
                parents_ptr as *const i32,
                base_ptr as *const u32,
                mask_ptr as *mut core::ffi::c_void,
                int(batch)?,
                int(rows)?,
                int(n_kv)?,
                int(window.unwrap_or(0))?,
                stream.cu_stream() as i64,
            );
        }
    }
    Ok(Tensor::from((
        inference_tensor::Storage::Cuda(inference_tensor::CudaStorage::wrap_cuda_slice(
            mask,
            device.clone(),
        )),
        (batch, rows, n_kv),
    )))
}
