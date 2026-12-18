use crate::{
    IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard, QuantizedConfig, QuantizedSerde,
    ShardedVarBuilder,
};
use inference_tensor::{DType, Device, Result, Tensor};
use std::sync::{Arc, atomic::AtomicUsize};

#[derive(Debug)]
pub struct GptqLayer;

impl QuantMethod for GptqLayer {
    fn new(method: QuantMethodConfig) -> Result<Self>
    where
        Self: Sized,
    {
        match method {
            QuantMethodConfig::GptqAwq { .. } => {
                inference_tensor::bail!("GPTQ is only supported on CUDA.")
            }
            QuantMethodConfig::Gguf { .. }
            | QuantMethodConfig::Unquantized(_)
            | QuantMethodConfig::Hqq { .. }
            | QuantMethodConfig::Dummy
            | QuantMethodConfig::FP8 { .. }
            | QuantMethodConfig::Bnb { .. }
            | QuantMethodConfig::BlockwiseFP8 { .. }
            | QuantMethodConfig::PerTensorFP8 { .. }
            | QuantMethodConfig::Afq { .. }
            | QuantMethodConfig::MXFP4 { .. } => {
                unreachable!()
            }
        }
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        inference_tensor::bail!("GPTQ is only supported on CUDA.")
    }

    fn forward_raw(&self, _a: &Tensor) -> Result<Tensor> {
        inference_tensor::bail!("GPTQ is only supported on CUDA.")
    }

    fn quantized_act_type(&self) -> Option<DType> {
        None
    }

    fn add_delta_w(&self, _delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        inference_tensor::bail!("GPTQ is only supported on CUDA.")
    }

    fn dtype_and_device(&self) -> (DType, inference_tensor::Device) {
        (DType::F32, Device::Cpu)
    }

    fn plan_isq(&self, _request: &crate::IsqRequest) -> Result<crate::IsqPlanParams> {
        inference_tensor::bail!("GPTQ CPU quantization does not support ISQ planning.")
    }

    fn apply_isq(
        self: Arc<Self>,
        _dtype: Option<IsqType>,
        _device: Device,
        _n_quantized: &AtomicUsize,
        _imatrix_weight: Option<Vec<f32>>,
        _guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        inference_tensor::bail!("GPTQ is only supported on CUDA.")
    }
}

impl QuantizedSerde for GptqLayer {
    fn name(&self) -> &'static str {
        "gptq"
    }
}

pub fn gptq_linear(
    in_dim: usize,
    out_dim: usize,
    config: &QuantizedConfig,
    bias: bool,
    vb: ShardedVarBuilder,
) -> Result<Arc<dyn QuantMethod>> {
    super::portable::gptq_linear(in_dim, out_dim, config, bias, vb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_cpu_gptq_methods_return_errors() {
        let layer = Arc::new(GptqLayer);
        assert!(layer.dequantize_w().is_err());
        assert!(
            layer
                .apply_isq(
                    None,
                    Device::Cpu,
                    &AtomicUsize::new(0),
                    None,
                    QuantizeOntoGuard::new(),
                )
                .is_err()
        );
    }
}
