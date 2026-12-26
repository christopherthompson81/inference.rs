//! A float GGUF rewritten with per-tensor types and an imatrix, a slice at a time.

#[cfg(feature = "models-ssm")]
pub use inference_core::write_inkling2_recipe;
pub use inference_core::{
    ConvertOptions, FloatType, HessianDir, HfGgufSource, ImatrixMapping, Inkling2Recipe,
    MmprojSummary, cimatrix_for_gguf, hessians_for_gguf, is_inkling2_checkpoint,
    mmproj_architectures, official_checkpoint_experts, write_mmproj,
    write_nemotron_transcribe_audio_gguf,
};
pub use inference_quant::requantize::{
    CheckpointSource, DEFAULT_GPTQ_DAMP, HessianFile, HessianSource, Quantizer, RequantizePlan,
    RequantizeSummary, load_imatrix, save_legacy_imatrix, writable_type,
};

use std::path::{Path, PathBuf};

use anyhow::Context;
use inference_quant::GgufType;
use inference_quant::requantize::{GgufFileSource, RequantizeSource};
use inference_tensor::Device;
use inference_tensor::quantized::gguf_file::Header;
use tracing::{info, warn};

/// What a quantized GGUF is made from.
pub struct RequantizeInputs {
    /// The float GGUF to quantize. Without one, `checkpoint` is converted as it is read.
    pub model: Option<PathBuf>,
    /// Without `model`, the Hugging Face checkpoint to convert; with it, the checkpoint whose expert stacks are read in
    /// place of the GGUF's.
    pub checkpoint: Option<PathBuf>,
    pub convert: ConvertOptions,
    pub imatrix: Option<PathBuf>,
    pub quantizer: Quantizer,
    /// A directory from a Hessian collection, or a safetensors file by GGUF tensor name.
    pub hessians: Option<PathBuf>,
    pub hessian_weights_only: bool,
    pub gptq_damp: f64,
    /// Hessians GPTQ's diagnostic report measures over in place of `hessians`.
    pub report_hessians: Option<PathBuf>,
    pub gpu: Option<Device>,
}

impl RequantizeInputs {
    /// Names what the quantized bytes depend on, for telling whether two runs quantize alike.
    pub fn identity(&self) -> anyhow::Result<String> {
        let mut parts = Vec::new();
        for (what, path) in [
            ("GGUF", &self.model),
            ("checkpoint", &self.checkpoint),
            ("imatrix", &self.imatrix),
            ("Hessians", &self.hessians),
        ] {
            if let Some(path) = path {
                let path = path
                    .canonicalize()
                    .with_context(|| format!("opening `{}`", path.display()))?;
                let size = std::fs::metadata(&path)?.len();
                parts.push(format!("{what} `{}` ({size} B)", path.display()));
            }
        }
        parts.push(format!("{:?}", self.quantizer));
        if self.hessians.is_some() {
            let weights = if self.hessian_weights_only {
                " weights only"
            } else {
                ""
            };
            parts.push(format!("damp {}{weights}", self.gptq_damp));
        }
        Ok(parts.join(", "))
    }
}

enum Source {
    Gguf(PathBuf, Box<GgufFileSource>),
    Checkpoint(Box<HfGgufSource>),
}

/// Opened [`RequantizeInputs`], for writing one or more files by `plan`'s rules.
pub struct Requantizer {
    source: Source,
    pub plan: RequantizePlan,
}

impl Requantizer {
    pub fn open(inputs: &RequantizeInputs) -> anyhow::Result<Self> {
        let source = match (&inputs.model, &inputs.checkpoint) {
            (Some(model), _) => Source::Gguf(model.clone(), Box::new(GgufFileSource::open(model)?)),
            (None, Some(dir)) => {
                Source::Checkpoint(Box::new(HfGgufSource::open(dir, &inputs.convert)?))
            }
            (None, None) => anyhow::bail!("quantizing takes a float GGUF or a checkpoint"),
        };
        let imatrix = inputs.imatrix.as_deref().map(load_imatrix).transpose()?;
        if let Some(imatrix) = &imatrix {
            info!("Loaded an imatrix of {} tensors", imatrix.len());
        }
        let gguf = || match &source {
            Source::Gguf(path, _) => Ok(path.as_path()),
            Source::Checkpoint(_) => anyhow::bail!(
                "Hessians bind to a GGUF's tensors: convert the checkpoint to a float GGUF first, then quantize that"
            ),
        };
        let hessians = |path: &Path| -> anyhow::Result<Box<dyn HessianSource>> {
            let gguf = gguf()?;
            if !path.is_dir() {
                return Ok(Box::new(HessianFile::open(path)?));
            }
            let dir = hessians_for_gguf(path, gguf)?;
            if !dir.unmatched.is_empty() {
                warn!(
                    "{} Hessians bind to no tensor of the GGUF: {}",
                    dir.unmatched.len(),
                    dir.unmatched.join(", ")
                );
            }
            info!(
                "Hessians for {} tensors from `{}`",
                dir.len(),
                path.display()
            );
            Ok(Box::new(dir))
        };
        let experts = |dir: &PathBuf| -> anyhow::Result<Box<dyn CheckpointSource>> {
            let experts = official_checkpoint_experts(dir)?.ok_or_else(|| {
                anyhow::anyhow!(
                    "`{}` is no checkpoint whose expert stacks are known",
                    dir.display()
                )
            })?;
            Ok(Box::new(experts))
        };
        let beside = inputs
            .checkpoint
            .as_ref()
            .filter(|_| inputs.model.is_some());
        let plan = RequantizePlan {
            rules: Vec::new(),
            imatrix,
            quantizer: inputs.quantizer,
            reuse: Vec::new(),
            only: None,
            gpu: inputs.gpu.clone(),
            hessians: inputs.hessians.as_deref().map(hessians).transpose()?,
            hessian_weights_only: inputs.hessian_weights_only,
            gptq_damp: inputs.gptq_damp,
            report_hessians: inputs
                .report_hessians
                .as_deref()
                .map(hessians)
                .transpose()?,
            checkpoint: beside.map(experts).transpose()?,
        };
        Ok(Self { source, plan })
    }

    pub fn header(&self) -> &Header {
        match &self.source {
            Source::Gguf(_, source) => source.header(),
            Source::Checkpoint(source) => source.header(),
        }
    }

    /// Writes `dst` by the plan as it stands.
    pub fn write(
        &self,
        dst: &Path,
        progress: impl FnMut(usize, usize, &str) + Send,
    ) -> anyhow::Result<RequantizeSummary> {
        let write = || match &self.source {
            Source::Gguf(model, _) => requantize_gguf(model, dst, &self.plan, progress),
            Source::Checkpoint(source) => {
                requantize_source(source.as_ref(), dst, &self.plan, progress)
            }
        };
        // every logical CPU: the scale searches gain ~1.26x from the hyperthreads, the gemm pool's reason too
        Ok(match inference_tensor::utils::smt_gemm_pool() {
            Some(pool) => pool.install(write)?,
            None => write()?,
        })
    }
}

/// `<regex>=<type>` rules, the first a tensor's name matches setting its type.
pub fn tensor_rules(rules: &[String]) -> anyhow::Result<Vec<(regex::Regex, GgufType)>> {
    let parse = |rule: &String| {
        let (pattern, ty) = rule
            .rsplit_once('=')
            .ok_or_else(|| anyhow::anyhow!("`{rule}` is not `<regex>=<type>`"))?;
        Ok((regex::Regex::new(pattern)?, writable_type(ty)?))
    };
    rules.iter().map(parse).collect()
}

/// The GPU that quantizes: the first CUDA device or, for work without Hessians (GPTQ runs on CUDA), the first Vulkan one.
pub fn quantizer_gpu(hessians: bool) -> Option<Device> {
    Device::new_cuda(0)
        .ok()
        .or_else(|| (!hessians).then(|| Device::new_vulkan(0).ok()).flatten())
}

/// `src` rewritten to `dst` as `plan` says ([`inference_quant::requantize::requantize_gguf`]), its GPU's memory pool
/// kept from returning freed buffers to the driver meanwhile.
pub fn requantize_gguf(
    src: &Path,
    dst: &Path,
    plan: &RequantizePlan,
    progress: impl FnMut(usize, usize, &str),
) -> inference_tensor::Result<RequantizeSummary> {
    let _pool = plan.gpu.as_ref().map(inference_core::retain_memory_pool);
    inference_quant::requantize::requantize_gguf(src, dst, plan, progress)
}

/// `source` written to `dst` as `plan` says ([`inference_quant::requantize::requantize_source`]), as
/// [`requantize_gguf`] writes a file.
pub fn requantize_source(
    source: &dyn inference_quant::requantize::RequantizeSource,
    dst: &Path,
    plan: &RequantizePlan,
    progress: impl FnMut(usize, usize, &str),
) -> inference_tensor::Result<RequantizeSummary> {
    let _pool = plan.gpu.as_ref().map(inference_core::retain_memory_pool);
    inference_quant::requantize::requantize_source(source, dst, plan, progress)
}
