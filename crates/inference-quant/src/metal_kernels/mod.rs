// Portions of this file are adapted from Apple's MLX framework
// (https://github.com/ml-explore/mlx)
// Licensed under the Apache License 2.0
// Copyright © 2023 Apple Inc.

use candle_metal_kernels::metal::{
    Buffer, ComputeCommandEncoder, ComputePipeline, ConstantValues, Device, Function, Library,
    MetalDeviceType, Value as ConstantValue,
};
use inference_tensor::DType;
use objc2_metal::{MTLDevice, MTLSize};
use std::collections::HashMap;
use std::os::raw::c_void;
use std::sync::{Mutex, OnceLock, RwLock};

pub mod utils;
use utils::{
    EncoderParam, EncoderProvider, Output, RawBytesEncoder, get_2d_grid_dims, linear_split,
};

use crate::set_params;

// Backward-compatible aliases to ease the transition from the `metal` crate API.
type ComputeCommandEncoderRef = ComputeCommandEncoder;
type ComputePipelineState = ComputePipeline;

// Metal takes threadgroup memory in multiples of this
const THREADGROUP_MEMORY_ALIGN: usize = 16;

#[cfg(target_os = "macos")]
const KERNELS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/inference_quant.metallib"));
#[cfg(target_os = "ios")]
const KERNELS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/inference_quant_ios.metallib"));
#[cfg(target_os = "tvos")]
const KERNELS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/inference_quant_tvos.metallib"));

include!("source_set.rs");

#[derive(thiserror::Error, Debug)]
pub enum MetalKernelError {
    #[error("Could not lock kernel map: {0}")]
    LockError(String),
    #[error("Error while loading function: {0:?}")]
    LoadFunctionError(String),
    #[error("Failed to create pipeline: {0}")]
    FailedToCreatePipeline(String),
    #[error("dtype mismatch, got {got:?}, expected {expected:?}")]
    DTypeMismatch { expected: Vec<DType>, got: DType },
    #[error("Failed to compile Metal shader: {0}")]
    CompilationError(String),
}

impl<T> From<std::sync::PoisonError<T>> for MetalKernelError {
    fn from(e: std::sync::PoisonError<T>) -> Self {
        Self::LockError(e.to_string())
    }
}

fn compile_kernels_at_runtime(device: &Device) -> Result<Library, MetalKernelError> {
    inference_metal_compile::compile_runtime_library(device, &QUANT_METAL_SOURCE_SET)
        .map_err(MetalKernelError::CompilationError)
}

// A device's registry ID, a function's name and its constants
type PipelineKey = (u64, String, Option<ConstantValues>);

#[derive(Debug)]
pub struct Kernels {
    libraries: Mutex<HashMap<u64, Library>>,
    pipelines: RwLock<HashMap<PipelineKey, ComputePipelineState>>,
}

impl Kernels {
    /// The process's kernels, whose pipelines each load once.
    pub fn global() -> &'static Self {
        static GLOBAL: OnceLock<Kernels> = OnceLock::new();
        GLOBAL.get_or_init(|| Self {
            libraries: Mutex::default(),
            pipelines: RwLock::default(),
        })
    }

    /// The device's library, precompiled or compiled now; the lock is held meanwhile so it is compiled once.
    #[allow(clippy::const_is_empty)] // KERNELS can be empty when INFERENCE_RS_METAL_PRECOMPILE=0
    pub fn load_library(&self, device: &Device) -> Result<Library, MetalKernelError> {
        let mut libraries = self.libraries.lock()?;
        if let Some(lib) = libraries.get(&device.registry_id()) {
            return Ok(lib.clone());
        }
        // Try to load precompiled metallib first (faster startup)
        let lib = if !KERNELS.is_empty() {
            // Load precompiled metallib directly from embedded bytes via DispatchData.
            // This avoids writing to a temp file, which can fail in sandboxed
            // environments (e.g. macOS apps distributed via TestFlight).
            // https://github.com/EricLBuehler/mistral.rs/issues/1897
            let data = dispatch2::DispatchData::from_static_bytes(KERNELS);

            let raw_lib = device
                .as_ref()
                .newLibraryWithData_error(&data)
                .map_err(|e| {
                    MetalKernelError::CompilationError(format!(
                        "Failed to load precompiled metallib: {e}"
                    ))
                })?;
            Library::new(raw_lib)
        } else {
            // Fall back to runtime compilation if precompiled lib is not available
            // (e.g., when INFERENCE_RS_METAL_PRECOMPILE=0)
            compile_kernels_at_runtime(device)?
        };
        libraries.insert(device.registry_id(), lib.clone());
        Ok(lib)
    }

    fn load_function(
        &self,
        device: &Device,
        name: &str,
        constants: Option<&ConstantValues>,
    ) -> Result<Function, MetalKernelError> {
        let func = self
            .load_library(device)?
            .get_function(name, constants)
            .map_err(|e| MetalKernelError::LoadFunctionError(e.to_string()))?;
        Ok(func)
    }

    /// Load a kernel pipeline by name without function constants.
    pub fn load_pipeline(
        &self,
        device: &Device,
        name: impl ToString,
    ) -> Result<ComputePipelineState, MetalKernelError> {
        self.load_pipeline_with_constants(device, name, None)
    }

    /// Load a kernel pipeline, specializing it with the given Metal function constants if any.
    pub fn load_pipeline_with_constants(
        &self,
        device: &Device,
        name: impl ToString,
        constants: Option<ConstantValues>,
    ) -> Result<ComputePipelineState, MetalKernelError> {
        let key = (device.registry_id(), name.to_string(), constants);
        if let Some(pipeline) = self.pipelines.read()?.get(&key) {
            return Ok(pipeline.clone());
        }
        // Built outside the lock so other threads keep dispatching; the first of two equal builds stays.
        let func = self.load_function(device, &key.1, key.2.as_ref())?;
        let pipeline = device
            .new_compute_pipeline_state_with_function(&func)
            .map_err(|e| MetalKernelError::FailedToCreatePipeline(e.to_string()))?;
        Ok(self
            .pipelines
            .write()?
            .entry(key)
            .or_insert(pipeline)
            .clone())
    }
}

mod hqq_dequant;
pub use hqq_dequant::*;
mod bitwise;
pub use bitwise::*;
mod bnb;
pub use bnb::*;
mod afq;
pub use afq::*;
mod moe;
pub use moe::*;
mod fp4;
pub use fp4::*;
mod blockwise_fp8;
pub use blockwise_fp8::*;
mod hqq;
pub use hqq::*;
mod elementwise;
pub use elementwise::*;
mod rotary;
pub use rotary::*;
mod attention_sinks;
pub use attention_sinks::*;
mod fp8;
pub use fp8::*;
mod flash_attn;
pub use flash_attn::*;
mod rmsnorm;
pub use rmsnorm::*;
mod logits;
pub use logits::*;
mod gguf_experts;
pub use gguf_experts::*;
mod gguf_raw;
pub use gguf_raw::*;

#[cfg(test)]
mod tests {
    use super::compile_kernels_at_runtime;
    use inference_tensor::{Device, Result};

    // Precompiled builds compile each file alone, so only this sees one file's names or constants clash with another's
    #[test]
    fn metal_runtime_source_compiles() -> Result<()> {
        let device = Device::new_metal(0)?;
        compile_kernels_at_runtime(device.as_metal_device()?.device())
            .map_err(inference_tensor::Error::wrap)?;
        Ok(())
    }
}
