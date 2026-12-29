// accelerate picks its dtype up front, leaving the device probe below unused
#![cfg_attr(feature = "accelerate", allow(dead_code, unused))]

use std::{fmt::Display, str::FromStr};

use anyhow::Result;
use inference_quant::log::once_log_info;
use inference_tensor::{DType, Device, Tensor};
use serde::Serialize;
#[cfg(feature = "cuda")]
use tracing::debug;

#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[derive(Clone, Copy, Default, Debug, inference_json::FromJson, Serialize, PartialEq)]
/// DType for the model.
///
/// If the model is quantized, this is ignored so it is reasonable to use the [`Default`] impl.
///
/// Note: When using `Auto`, fallback pattern is: BF16 -> F16 -> 32
pub enum ModelDType {
    #[default]
    #[serde(rename = "auto")]
    Auto,
    #[serde(rename = "bf16")]
    BF16,
    #[serde(rename = "f16")]
    F16,
    #[serde(rename = "f32")]
    F32,
}

impl Display for ModelDType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => write!(f, "auto"),
            Self::BF16 => write!(f, "bf16"),
            Self::F16 => write!(f, "f16"),
            Self::F32 => write!(f, "f32"),
        }
    }
}

impl FromStr for ModelDType {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "bf16" => Ok(Self::BF16),
            "f16" => Ok(Self::F16),
            "f32" => Ok(Self::F32),
            other => Err(format!("Model DType `{other}` is not supported.")),
        }
    }
}

/// Type which can be converted to a DType
pub trait TryIntoDType {
    fn try_into_dtype(&self, devices: &[&Device]) -> Result<DType>;

    /// Whether the dtype is left to the loader (`auto`), which a model family may choose for itself.
    fn is_auto(&self) -> bool {
        false
    }
}

impl TryIntoDType for DType {
    fn try_into_dtype(&self, _: &[&Device]) -> Result<DType> {
        if !matches!(self, DType::BF16 | DType::F32 | DType::F64 | DType::F16) {
            anyhow::bail!("DType must be one of BF16, F16, F32, F64");
        }
        once_log_info(format!("DType selected is {self:?}."));
        Ok(*self)
    }
}

#[cfg(feature = "cuda")]
fn get_dtypes() -> Vec<DType> {
    use std::process::Command;

    // >= is supported
    const MIN_BF16_CC: usize = 800;
    // >= is supported
    const MIN_F16_CC: usize = 530;

    let raw_out = Command::new("nvidia-smi")
        .arg("--query-gpu=compute_cap")
        .arg("--format=csv")
        .output()
        .expect("Failed to run `nvidia-smi` but CUDA is selected.")
        .stdout;
    let out = String::from_utf8(raw_out).expect("`nvidia-smi` did not return valid utf8");
    // This reduce-min will always return at least one value so unwrap is OK.
    let min_cc = out
        .split('\n')
        .skip(1)
        .filter(|cc| !cc.trim().is_empty())
        .map(|cc| cc.trim().parse::<f32>().unwrap())
        .reduce(|a, b| if a < b { a } else { b })
        .unwrap();
    debug!("Detected minimum CUDA compute capability {min_cc}");
    // 7.5 -> 750
    #[allow(clippy::cast_possible_truncation)]
    let min_cc = (min_cc * 100.) as usize;

    let mut dtypes = Vec::new();
    if min_cc >= MIN_BF16_CC {
        dtypes.push(DType::BF16);
    } else {
        debug!("Skipping BF16 because CC < 8.0");
    }
    if min_cc >= MIN_F16_CC {
        dtypes.push(DType::F16);
    } else {
        debug!("Skipping F16 because CC < 5.3");
    }
    dtypes
}

fn get_dtypes_non_cuda() -> Vec<DType> {
    vec![DType::BF16, DType::F16]
}

#[cfg(not(feature = "cuda"))]
fn get_dtypes() -> Vec<DType> {
    get_dtypes_non_cuda()
}

fn determine_auto_dtype_all(devices: &[&Device]) -> inference_tensor::Result<DType> {
    // We can safely use bf16 for accelerate because we cast up to f32 in all matmuls anyway.
    #[cfg(feature = "accelerate")]
    return Ok(DType::BF16);
    #[cfg(not(feature = "accelerate"))]
    {
        // f16 passes the probe matmul on CPU but its range is too small for modern residual
        // streams (gemma activations exceed 65504). bf16 runs correctly (FEAT_BF16 kernels) but
        // taxes every elementwise op with converts while ISQ + the f16 KV cache already bank the
        // memory wins, so f32 activations stay the default until a native bf16 op pass lands.
        // Vulkan's kernels take f32 activations, as its CPU fallback's do best
        if devices
            .iter()
            .all(|d| matches!(d, Device::Cpu | Device::Vulkan(_)))
        {
            return Ok(DType::F32);
        }
        let dev_dtypes = get_dtypes();
        for dtype in get_dtypes_non_cuda()
            .iter()
            .filter(|x| dev_dtypes.contains(x))
        {
            let mut results = Vec::new();
            for device in devices {
                // Try a matmul
                let x = Tensor::zeros((2, 2), *dtype, device)?;
                results.push(x.matmul(&x));
            }
            if results.iter().all(|x| x.is_ok()) {
                return Ok(*dtype);
            } else {
                for result in results {
                    match result {
                        Ok(_) => (),
                        Err(e) => match e {
                            // For CUDA
                            inference_tensor::Error::UnsupportedDTypeForOp(_, _) => continue,
                            // Accelerate backend doesn't support f16/bf16
                            // Metal backend doesn't support f16
                            inference_tensor::Error::Msg(_) => continue,
                            // This is when the metal backend doesn't support bf16
                            inference_tensor::Error::Metal(_) => continue,
                            // If running with RUST_BACKTRACE=1
                            inference_tensor::Error::WithBacktrace { .. } => continue,
                            other => return Err(other),
                        },
                    }
                }
            }
        }
        Ok(DType::F32)
    }
}

impl TryIntoDType for ModelDType {
    fn is_auto(&self) -> bool {
        matches!(self, Self::Auto)
    }

    fn try_into_dtype(&self, devices: &[&Device]) -> Result<DType> {
        let dtype = match self {
            Self::Auto => determine_auto_dtype_all(devices).map_err(anyhow::Error::msg)?,
            Self::BF16 => DType::BF16,
            Self::F16 => DType::F16,
            Self::F32 => DType::F32,
        };
        once_log_info(format!("DType selected is {dtype:?}."));
        Ok(dtype)
    }
}

const F16_OVERFLOWS: &str = "this model cannot run in F16: its activations pass F16's largest value (65504) and its \
     logits would not be finite. Use the dtype `bf16` or `f32`, or `auto` for the one this device runs best";

/// A model's dtype, whose `Auto` resolves to f32 where any device is CUDA: for residual activations (`residual`), whose
/// quantizers there read f32 (elsewhere auto already picks f32 or the residual has no kernel), or for a model that loses
/// accuracy in bf16 (`f32_by_default`). A model whose activations overflow f16 (`f16_overflows`) never resolves to it.
pub struct ModelAutoDType<'a> {
    pub dtype: &'a dyn TryIntoDType,
    pub residual: bool,
    pub f32_by_default: bool,
    pub f16_overflows: bool,
}

impl TryIntoDType for ModelAutoDType<'_> {
    fn is_auto(&self) -> bool {
        self.dtype.is_auto()
    }

    fn try_into_dtype(&self, devices: &[&Device]) -> Result<DType> {
        let reason = match (self.residual, self.f32_by_default) {
            (true, _) => Some("residual activations"),
            (_, true) => Some("the model loses accuracy in BF16"),
            _ => None,
        };
        if let Some(reason) = reason
            && self.dtype.is_auto()
            && devices.iter().any(|d| d.is_cuda())
        {
            once_log_info(format!("DType selected is F32 ({reason})."));
            return Ok(DType::F32);
        }
        let dtype = self.dtype.try_into_dtype(devices)?;
        if !self.f16_overflows || dtype != DType::F16 {
            return Ok(dtype);
        }
        if !self.dtype.is_auto() {
            anyhow::bail!(F16_OVERFLOWS);
        }
        once_log_info("Using F32 in place of F16: the model's activations overflow F16.");
        Ok(DType::F32)
    }
}

/// Returns `true` if the given device has integrated/unified memory where CPU and GPU
/// share the same physical memory. This includes:
/// - Metal (Apple Silicon)
/// - CUDA integrated GPUs (e.g. NVIDIA Grace Hopper, Grace Blackwell)
///
/// On such systems, loading tensors to CPU first provides no memory benefit.
pub fn is_integrated_gpu(device: &Device) -> bool {
    match device {
        #[cfg(feature = "metal")]
        Device::Metal(_) => true,
        #[cfg(feature = "cuda")]
        Device::Cuda(dev) => {
            use inference_tensor::cuda::cudarc::driver::{result, sys};
            let ordinal = dev.cuda_stream().context().ordinal();
            #[allow(clippy::cast_possible_truncation)]
            let cu_device = match result::device::get(ordinal as i32) {
                Ok(d) => d,
                Err(_) => return false,
            };
            unsafe {
                result::device::get_attribute(
                    cu_device,
                    sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_INTEGRATED,
                )
                .map(|v| v != 0)
                .unwrap_or(false)
            }
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `auto` on a device whose best dtype is the one given: F16 for an NVIDIA GPU older than Ampere.
    struct AutoOn(DType);

    impl TryIntoDType for AutoOn {
        fn is_auto(&self) -> bool {
            true
        }
        fn try_into_dtype(&self, _: &[&Device]) -> Result<DType> {
            Ok(self.0)
        }
    }

    fn resolve(dtype: &dyn TryIntoDType, f16_overflows: bool) -> Result<DType> {
        ModelAutoDType {
            dtype,
            residual: false,
            f32_by_default: false,
            f16_overflows,
        }
        .try_into_dtype(&[&Device::Cpu])
    }

    #[test]
    fn auto_never_picks_f16_for_a_model_that_overflows_it() -> Result<()> {
        assert_eq!(resolve(&AutoOn(DType::F16), true)?, DType::F32);
        assert_eq!(resolve(&AutoOn(DType::F16), false)?, DType::F16);
        for overflows in [true, false] {
            assert_eq!(resolve(&AutoOn(DType::BF16), overflows)?, DType::BF16);
            assert_eq!(resolve(&AutoOn(DType::F32), overflows)?, DType::F32);
        }
        Ok(())
    }

    #[test]
    fn asking_for_f16_fails_for_a_model_that_overflows_it() -> Result<()> {
        for dtype in [&ModelDType::F16 as &dyn TryIntoDType, &DType::F16] {
            assert_eq!(resolve(dtype, false)?, DType::F16);
            let error = resolve(dtype, true).unwrap_err().to_string();
            for named in ["F16", "65504", "`bf16`", "`f32`", "`auto`"] {
                assert!(error.contains(named), "{error}");
            }
        }
        assert_eq!(resolve(&ModelDType::BF16, true)?, DType::BF16);
        assert_eq!(resolve(&ModelDType::F32, true)?, DType::F32);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn a_models_auto_dtype_is_f32_on_cuda_unless_one_is_asked() -> Result<()> {
        crate::skip_without_cuda!();
        let device = Device::new_cuda(0)?;
        let resolve = |dtype: ModelDType, f32_by_default, device: &Device| {
            ModelAutoDType {
                dtype: &dtype,
                residual: false,
                f32_by_default,
                f16_overflows: false,
            }
            .try_into_dtype(&[device])
        };
        assert_eq!(resolve(ModelDType::Auto, true, &device)?, DType::F32);
        assert_eq!(resolve(ModelDType::BF16, true, &device)?, DType::BF16);
        assert_eq!(
            resolve(ModelDType::Auto, false, &device)?,
            ModelDType::Auto.try_into_dtype(&[&device])?
        );
        Ok(())
    }
}
