pub mod gdn;
#[cfg(feature = "metal")]
pub(crate) mod qsa;
pub mod ssm;

use inference_tensor::{Device, Result};

#[cfg(feature = "metal")]
use std::{
    collections::HashMap,
    sync::{Mutex, OnceLock},
};

#[cfg(feature = "metal")]
use candle_metal_kernels::metal::{ComputePipeline, Device as MetalRawDevice, Library};
#[cfg(feature = "metal")]
use candle_metal_kernels::source::Source;
#[cfg(feature = "metal")]
use objc2_metal::{MTLCompileOptions, MTLMathMode};

/// One Metal source file, compiled on first use, and its kernels' pipelines.
#[cfg(feature = "metal")]
pub(crate) struct KernelSource {
    name: &'static str,
    source: &'static str,
    library: OnceLock<Library>,
    pipelines: OnceLock<Mutex<HashMap<String, ComputePipeline>>>,
}

#[cfg(feature = "metal")]
impl KernelSource {
    pub(crate) const fn new(name: &'static str, source: &'static str) -> Self {
        Self {
            name,
            source,
            library: OnceLock::new(),
            pipelines: OnceLock::new(),
        }
    }

    fn library(&self, device: &MetalRawDevice) -> Result<&Library> {
        if let Some(library) = self.library.get() {
            return Ok(library);
        }
        let options = MTLCompileOptions::new();
        options.setMathMode(MTLMathMode::Fast);
        let library = device
            .new_library_with_source(self.source, Some(&options))
            .map_err(|e| {
                inference_tensor::Error::Msg(format!("{}'s Metal kernels: {e}", self.name))
            })?;
        Ok(self.library.get_or_init(|| library))
    }

    pub(crate) fn pipeline(
        &self,
        device: &MetalRawDevice,
        kernel: &str,
    ) -> Result<ComputePipeline> {
        let mut pipelines = self
            .pipelines
            .get_or_init(Mutex::default)
            .lock()
            .expect("Metal pipelines poisoned");
        if let Some(pipeline) = pipelines.get(kernel) {
            return Ok(pipeline.clone());
        }
        let failed = |e| inference_tensor::Error::Msg(format!("Metal kernel {kernel}: {e}"));
        let function = self
            .library(device)?
            .get_function(kernel, None)
            .map_err(failed)?;
        let pipeline = device
            .new_compute_pipeline_state_with_function(&function)
            .map_err(failed)?;
        pipelines.insert(kernel.to_string(), pipeline.clone());
        Ok(pipeline)
    }
}

pub fn warmup_metal_kernels(device: &Device) -> Result<()> {
    #[cfg(not(feature = "metal"))]
    let _ = device;

    #[cfg(feature = "metal")]
    if let Device::Metal(device) = device {
        let sources = [
            Source::Affine,
            Source::Binary,
            Source::Cast,
            Source::Conv,
            Source::Fill,
            Source::Gemm,
            Source::Gemv,
            Source::Indexing,
            Source::MlxSort,
            Source::Quantized,
            Source::Random,
            Source::Reduce,
            Source::Sort,
            Source::Ternary,
            Source::Unary,
            Source::Sdpa,
        ];
        for source in sources {
            device
                .kernels()
                .load_library(device.device(), source)
                .map_err(inference_tensor::Error::wrap)?;
        }
        inference_quant::metal_kernels::Kernels::global()
            .load_library(device.device())
            .map_err(inference_tensor::Error::wrap)?;
    }
    Ok(())
}
