use super::MetalError;
use crate::{Error, Result};
use candle_metal_kernels::metal::{ComputePipeline, Device, Library};
use objc2_metal::MTLDevice;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

#[cfg(target_os = "macos")]
const KERNELS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/inference_tensor.metallib"));
#[cfg(target_os = "ios")]
const KERNELS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/inference_tensor_ios.metallib"));
#[cfg(target_os = "tvos")]
const KERNELS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/inference_tensor_tvos.metallib"));

include!("source_set.rs");

static LIBRARY: OnceLock<Library> = OnceLock::new();
static PIPELINES: OnceLock<Mutex<HashMap<&'static str, ComputePipeline>>> = OnceLock::new();

fn library(device: &Device) -> Result<Library> {
    if let Some(library) = LIBRARY.get() {
        return Ok(library.clone());
    }
    // empty when the build skipped precompilation
    let library = if KERNELS.is_empty() {
        inference_metal_compile::compile_runtime_library(device, &TENSOR_METAL_SOURCE_SET)
            .map_err(Error::msg)?
    } else {
        let data = dispatch2::DispatchData::from_static_bytes(KERNELS);
        let raw = device.as_ref().newLibraryWithData_error(&data);
        Library::new(raw.map_err(Error::msg)?)
    };
    Ok(LIBRARY.get_or_init(|| library).clone())
}

pub(super) fn pipeline(device: &Device, name: &'static str) -> Result<ComputePipeline> {
    let mut pipelines = PIPELINES
        .get_or_init(Default::default)
        .lock()
        .map_err(MetalError::from)?;
    if let Some(pipeline) = pipelines.get(name) {
        return Ok(pipeline.clone());
    }
    let function = library(device)?
        .get_function(name, None)
        .map_err(MetalError::from)?;
    let pipeline = device
        .new_compute_pipeline_state_with_function(&function)
        .map_err(MetalError::from)?;
    pipelines.insert(name, pipeline.clone());
    Ok(pipeline)
}
