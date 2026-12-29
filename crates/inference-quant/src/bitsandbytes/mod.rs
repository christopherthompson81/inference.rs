use std::sync::{Arc, atomic::AtomicUsize};

use inference_tensor::{Context, DType, Device, Result, Shape, Tensor};

use crate::{
    IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard, QuantizedSerde, ShardedVarBuilder,
};

#[cfg(feature = "cuda")]
mod ffi;

mod op;

const SUPPORTED_BLOCKSIZE: [usize; 7] = [2048, 4096, 1024, 512, 256, 128, 64];

#[derive(Debug, inference_json::FromJson, Clone, Copy)]
pub enum BnbDType {
    #[serde(rename = "float32")]
    F32,
    #[serde(rename = "bfloat16")]
    BF16,
    #[serde(rename = "float16")]
    F16,
}

#[derive(Debug, Clone, Copy)]
pub enum BnbQuantType {
    Int8,
    Fp4,
    Nf4,
}

impl From<BnbDType> for DType {
    fn from(value: BnbDType) -> Self {
        match value {
            BnbDType::F32 => Self::F32,
            BnbDType::BF16 => Self::BF16,
            BnbDType::F16 => Self::F16,
        }
    }
}

#[derive(Debug, inference_json::FromJson)]
pub struct BnbQuantState {
    pub blocksize: usize,
    pub shape: Vec<usize>,
    pub dtype: BnbDType,
    pub nested_blocksize: Option<usize>,
    pub nested_offset: Option<f64>,
    pub nested_dtype: Option<BnbDType>,
}

#[derive(Debug, Clone)]
pub struct BnbQuantParams {
    pub absmax: Tensor,
    pub code: Tensor,
    pub blocksize: usize,
    pub shape: Option<Shape>,
    pub nested: Option<Arc<BnbQuantParams>>,
    pub offset: Option<f64>,
    pub dtype: BnbDType,
}

#[derive(Debug)]
pub struct BnbLinear {
    weight: Tensor,
    bias: Option<Tensor>,
    params: BnbQuantParams,
    quant_ty: BnbQuantType,
}

impl BnbLinear {
    pub fn linear_b(
        _in_dim: usize,
        out_dim: usize,
        bias: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let weight = vb.get_unchecked_dtype("weight", DType::U8)?;

        let vb_w = vb.pp("weight");

        if !vb_w.contains_tensor("quant_state.bitsandbytes__nf4")
            && !vb_w.contains_tensor("quant_state.bitsandbytes__fp4")
        {
            inference_tensor::bail!(
                "`BnbLinear` expects either `...__nf4` or `...__fp4` tensors, this means the layer is not 4bit."
            );
        }

        let bias = if bias {
            Some(vb.get((out_dim,), "bias")?)
        } else {
            None
        };

        let quant_ty = if vb_w.contains_tensor("quant_state.bitsandbytes__nf4") {
            BnbQuantType::Nf4
        } else if vb_w.contains_tensor("quant_state.bitsandbytes__fp4") {
            BnbQuantType::Fp4
        } else {
            BnbQuantType::Int8
        };

        let state = match quant_ty {
            BnbQuantType::Nf4 => {
                Some(vb_w.get_unchecked_dtype("quant_state.bitsandbytes__nf4", DType::U8)?)
            }
            BnbQuantType::Fp4 => {
                Some(vb_w.get_unchecked_dtype("quant_state.bitsandbytes__fp4", DType::U8)?)
            }
            BnbQuantType::Int8 => None,
        };
        let Some(state) = state else {
            inference_tensor::bail!("Only fp8/nf4 quantization is supported for now.")
        };

        let state_str = String::from_utf8(state.to_vec1::<u8>()?)?;
        let state: BnbQuantState =
            serde_json::from_str(&state_str).map_err(inference_tensor::Error::msg)?;

        let nested = if vb_w.contains_tensor("nested_absmax") {
            // TODO: can `nested_blocksize` be None, default to 64 like bnb?
            Some(Arc::new(BnbQuantParams {
                absmax: vb_w.get_unchecked_dtype("nested_absmax", DType::F32)?,
                code: vb_w.get_unchecked_dtype("nested_quant_map", DType::F32)?,
                blocksize: state
                    .nested_blocksize
                    .context("`nested_blocksize` must be present.")?,
                shape: None,
                nested: None,
                offset: None, // Put it in the outer one!
                dtype: state
                    .nested_dtype
                    .context("`nested_dtype` must be present.")?,
            }))
        } else {
            None
        };

        let absmax = if nested.is_some() {
            vb_w.get_unchecked_dtype("absmax", DType::U8)?
        } else {
            vb_w.get_unchecked_dtype("absmax", DType::F32)?
        };

        let params = BnbQuantParams {
            absmax,
            code: vb_w.get_unchecked_dtype("quant_map", DType::F32)?,
            blocksize: state.blocksize,
            shape: Some(Shape::from_dims(&state.shape)),
            nested,
            offset: state.nested_offset,
            dtype: state.dtype,
        };

        Ok(Self {
            weight,
            bias,
            params,
            quant_ty,
        })
    }

    /// Dequantize input (u8). Handles nested absmax dequantization.
    // the weight as `out`, the kernels writing it directly
    fn dequantize(
        input: &Tensor,
        params: &BnbQuantParams,
        quant_ty: BnbQuantType,
        out: BnbDType,
    ) -> Result<Tensor> {
        let mut absmax = params.absmax.clone();
        if let Some(nested) = &params.nested {
            absmax = Self::dequantize(&params.absmax, nested, BnbQuantType::Int8, nested.dtype)?;
            let offset = params.offset.context("`offset` must be present.")?;
            absmax = (absmax.to_dtype(DType::F32)? + offset)?;
        }

        let out_shape = params.shape.clone().unwrap_or(input.shape().clone());
        if !SUPPORTED_BLOCKSIZE.contains(&params.blocksize) {
            inference_tensor::bail!(
                "Blocksize of {} is not supported, {SUPPORTED_BLOCKSIZE:?} are.",
                params.blocksize
            );
        }

        op::dequantize(
            input,
            &absmax,
            &params.code,
            out_shape,
            params.blocksize,
            quant_ty,
            out,
        )
    }
}

impl QuantMethod for BnbLinear {
    fn new(method: QuantMethodConfig) -> inference_tensor::Result<Self>
    where
        Self: Sized,
    {
        match method {
            QuantMethodConfig::Gguf { .. }
            | QuantMethodConfig::GptqAwq { .. }
            | QuantMethodConfig::Hqq { .. }
            | QuantMethodConfig::Dummy
            | QuantMethodConfig::Unquantized(_)
            | QuantMethodConfig::FP8 { .. }
            | QuantMethodConfig::BlockwiseFP8 { .. }
            | QuantMethodConfig::PerTensorFP8 { .. }
            | QuantMethodConfig::Afq { .. }
            | QuantMethodConfig::MXFP4 { .. } => unreachable!(),
            QuantMethodConfig::Bnb {
                weight,
                bias,
                params,
                quant_ty,
            } => Ok(Self {
                weight,
                bias,
                params,
                quant_ty,
            }),
        }
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        Self::dequantize(&self.weight, &self.params, self.quant_ty, self.params.dtype)
    }

    fn forward_raw(&self, xs: &Tensor) -> Result<Tensor> {
        // dequantized as the activations, so neither side converts
        let out = match xs.dtype() {
            DType::F32 => BnbDType::F32,
            DType::BF16 => BnbDType::BF16,
            DType::F16 => BnbDType::F16,
            _ => self.params.dtype,
        };
        // converted before the transpose: a strided conversion copies the weight first
        let w = Self::dequantize(&self.weight, &self.params, self.quant_ty, out)?
            .to_dtype(xs.dtype())?
            .t()?;
        let res = xs.broadcast_matmul(&w)?;
        if let Some(bias) = &self.bias {
            res.broadcast_add(bias)
        } else {
            Ok(res)
        }
    }

    fn quantized_act_type(&self) -> Option<DType> {
        None
    }

    fn add_delta_w(&self, _delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        inference_tensor::bail!("HQQ quantization does not support adding weight delta.")
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        (self.params.dtype.into(), self.weight.device().clone())
    }

    fn has_bias(&self) -> bool {
        self.bias.is_some()
    }

    fn plan_isq(&self, request: &crate::IsqRequest) -> Result<crate::IsqPlanParams> {
        let shape = self
            .params
            .shape
            .as_ref()
            .unwrap_or_else(|| self.weight.shape())
            .dims()
            .to_vec();
        Ok(crate::plan_weight_isq(
            self.params.dtype.into(),
            self.weight.device().clone(),
            shape,
            request,
            true,
        ))
    }

    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<IsqType>,
        device: Device,
        n_quantized: &AtomicUsize,
        imatrix_weight: Option<Vec<f32>>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        let weight = self.dequantize_w()?;
        Arc::new(crate::UnquantLinear::new(QuantMethodConfig::Unquantized(
            inference_tensor::nn::Linear::new(weight, self.bias.clone()),
        ))?)
        .apply_isq(dtype, device, n_quantized, imatrix_weight, guard)
    }
}

impl QuantizedSerde for BnbLinear {
    fn isq_serde_supported(&self) -> bool {
        false
    }
    fn name(&self) -> &'static str {
        "bnb-linear"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_layer() -> Result<Arc<dyn QuantMethod>> {
        let params = BnbQuantParams {
            absmax: Tensor::ones(1, DType::F32, &Device::Cpu)?,
            code: Tensor::zeros(16, DType::F32, &Device::Cpu)?,
            blocksize: 64,
            shape: Some(Shape::from_dims(&[2, 32])),
            nested: None,
            offset: None,
            dtype: BnbDType::F32,
        };
        Ok(Arc::new(BnbLinear::new(QuantMethodConfig::Bnb {
            weight: Tensor::zeros(32, DType::U8, &Device::Cpu)?,
            bias: Some(Tensor::ones(2, DType::F32, &Device::Cpu)?),
            params,
            quant_ty: BnbQuantType::Nf4,
        })?))
    }

    #[test]
    fn apply_isq_dequantizes_or_requantizes_without_panicking() -> Result<()> {
        let n_quantized = AtomicUsize::new(0);
        let dense = test_layer()?.apply_isq(
            None,
            Device::Cpu,
            &n_quantized,
            None,
            QuantizeOntoGuard::new(),
        )?;
        assert_eq!(dense.name(), "unquant-linear");
        assert!(dense.has_bias());

        let quantized = test_layer()?.apply_isq(
            Some(IsqType::Q4_0),
            Device::Cpu,
            &n_quantized,
            None,
            QuantizeOntoGuard::new(),
        )?;
        assert_eq!(quantized.uqff_type(), Some(IsqType::Q4_0));
        assert!(quantized.has_bias());
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_weights_match_the_cpus() -> Result<()> {
        const ROWS: usize = 7;
        // an odd count, whose last byte holds one 4-bit code
        const COLS: usize = 15;
        const BLOCK: usize = 64;
        let metal = Device::new_metal(0)?;
        let n = ROWS * COLS;
        let bytes = |n: usize| (0..n).map(|i| (i * 89 + 31) as u8).collect::<Vec<_>>();
        let floats = |n: usize, scale: f32| {
            (0..n)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) * scale)
                .collect::<Vec<_>>()
        };
        for quant_ty in [BnbQuantType::Nf4, BnbQuantType::Fp4, BnbQuantType::Int8] {
            let (packed, codes) = match quant_ty {
                BnbQuantType::Int8 => (n, 256),
                _ => (n.div_ceil(2), 16),
            };
            for nested in [
                None,
                Some(BnbDType::F32),
                Some(BnbDType::BF16),
                Some(BnbDType::F16),
            ] {
                let layer = |device: &Device| -> Result<BnbLinear> {
                    let blocks = n.div_ceil(BLOCK);
                    let absmax = match nested {
                        Some(_) => Tensor::from_vec(bytes(blocks), blocks, device)?,
                        None => Tensor::from_vec(floats(blocks, 0.03), blocks, device)?,
                    };
                    let nested = match nested {
                        Some(dtype) => Some(Arc::new(BnbQuantParams {
                            absmax: Tensor::new(&[0.75f32], device)?,
                            code: Tensor::from_vec(floats(256, 0.02), 256, device)?,
                            blocksize: 256,
                            shape: None,
                            nested: None,
                            offset: None,
                            dtype,
                        })),
                        None => None,
                    };
                    BnbLinear::new(QuantMethodConfig::Bnb {
                        weight: Tensor::from_vec(bytes(packed), packed, device)?,
                        bias: None,
                        params: BnbQuantParams {
                            absmax,
                            code: Tensor::from_vec(floats(codes, 0.02), codes, device)?,
                            blocksize: BLOCK,
                            shape: Some(Shape::from_dims(&[ROWS, COLS])),
                            offset: nested.is_some().then_some(0.125),
                            nested,
                            dtype: BnbDType::F32,
                        },
                        quant_ty,
                    })
                };
                // the identity's product is the weight in the activations' dtype
                for dtype in [DType::F32, DType::BF16, DType::F16] {
                    let read = |device: &Device| -> Result<Vec<f32>> {
                        layer(device)?
                            .forward_raw(&Tensor::eye(COLS, dtype, device)?)?
                            .to_device(&Device::Cpu)?
                            .to_dtype(DType::F32)?
                            .flatten_all()?
                            .to_vec1()
                    };
                    let (got, want) = (read(&metal)?, read(&Device::Cpu)?);
                    assert_eq!(got, want, "{quant_ty:?} {nested:?} {dtype:?}");
                }
            }
        }
        Ok(())
    }
}
