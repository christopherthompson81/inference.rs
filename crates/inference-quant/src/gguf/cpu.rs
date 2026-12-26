//! CPU/Metal implementation of indexed MoE forward for GGUF quantized weights.
//!
//! This dequantizes the weights and delegates to UnquantLinear's gather_forward.

use inference_tensor::nn::Linear;
use inference_tensor::{
    Result, Tensor,
    quantized::{QMatMul, QTensor},
};
use std::sync::Arc;

use crate::{QuantMethod, QuantMethodConfig, UnquantLinear};

/// Perform indexed MoE forward pass on a QTensor by dequantizing and using UnquantLinear.
///
/// # Arguments
/// * `qtensor` - The quantized weight tensor [num_experts, n, k]
/// * `x` - Input tensor [batch, topk_or_1, k]
/// * `ids` - Expert indices tensor [batch, topk]
///
/// # Returns
/// Output tensor [batch, topk, n]
pub fn qtensor_indexed_moe_forward(
    qtensor: &Arc<QTensor>,
    x: &Tensor,
    ids: &Tensor,
) -> Result<Tensor> {
    // Repacked per-expert gemv path; falls back to dequantize-and-gather only for
    // layouts the packed kernels cannot serve. Normalize the metal/cpu 4D/5D input
    // shapes to the (tokens, x_t, hidden) form the kernel expects.
    {
        let (x3, ids2, out_shape): (Tensor, Tensor, Option<Vec<usize>>) = match *x.dims() {
            [b, s, xt, h] => {
                let (ib, is, t) = ids.dims3()?;
                if ib == b && is == s {
                    (
                        x.reshape((b * s, xt, h))?,
                        ids.reshape((b * s, t))?,
                        Some(vec![b, s, t, 0]),
                    )
                } else {
                    (x.clone(), ids.clone(), None)
                }
            }
            [b, s, 1, 1, h] => {
                let (ib, is, t) = ids.dims3()?;
                if ib == b && is == s {
                    (
                        x.reshape((b * s, 1, h))?,
                        ids.reshape((b * s, t))?,
                        Some(vec![b, s, t, 0]),
                    )
                } else {
                    (x.clone(), ids.clone(), None)
                }
            }
            [_, _, _] => (x.clone(), ids.clone(), Some(vec![])),
            _ => (x.clone(), ids.clone(), None),
        };
        if let Some(shape) = out_shape.filter(|_| x3.rank() == 3 && ids2.rank() == 2)
            && let Some(out) = qtensor.indexed_gemv(&x3, &ids2)?
        {
            return if shape.is_empty() {
                Ok(out)
            } else {
                let n_out = out.dim(2)?;
                out.reshape((shape[0], shape[1], shape[2], n_out))
            };
        }
    }

    let device = x.device();

    // CPU QTensors take bf16 activations unconverted, so the weights follow the input's dtype
    let weights = qtensor.dequantize(device)?.to_dtype(x.dtype())?;

    // Create an UnquantLinear and use its gather_forward
    let unquant = UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(weights, None)))?;

    unquant.gather_forward(x, ids)
}

/// Perform indexed MoE forward pass on a QMatMul.
///
/// This is the main entry point for CPU/Metal GGUF quantized MoE forward.
///
/// # Arguments
/// * `qmatmul` - The quantized weight matrix
/// * `x` - Input tensor [batch, topk_or_1, k]
/// * `ids` - Expert indices tensor [batch, topk]
///
/// # Returns
/// Output tensor [batch, topk, n]
pub fn cpu_indexed_moe_forward(qmatmul: &QMatMul, x: &Tensor, ids: &Tensor) -> Result<Tensor> {
    match qmatmul {
        QMatMul::QTensor(qtensor) => qtensor_indexed_moe_forward(qtensor, x, ids),
        QMatMul::Tensor(t) | QMatMul::TensorF16(t) => {
            // For non-quantized tensors, use UnquantLinear directly
            let unquant =
                UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(t.clone(), None)))?;
            unquant.gather_forward(x, ids)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use inference_tensor::quantized::{CPU_EXACT_ENV, GgmlDType, QTensor};
    use inference_tensor::{Device, Result, Tensor};

    use crate::gguf::GgufMatMul;
    use crate::gguf::cpu_experts::supports_resident;
    use crate::{GgufType, QuantMethod, gguf_linear};

    const ROWS: usize = 64;
    const COLS: usize = 512;
    const OUTLIER_EVERY: usize = 64;
    const OUTLIER: f32 = 60.0;
    // rounded activations miss by 1e-2 with these outliers
    const TOLERANCE: f32 = 1e-5;

    // one test: the variable is read once a process
    #[test]
    fn exact_cpu_matmuls_round_no_activations() -> Result<()> {
        unsafe { std::env::set_var(CPU_EXACT_ENV, "1") };
        let dev = Device::Cpu;
        let w = Tensor::randn(0f32, 1., (ROWS, COLS), &dev)?;
        let mut layers: Vec<(String, Arc<dyn QuantMethod>, Tensor)> = Vec::new();
        for dtype in [GgmlDType::Q4K, GgmlDType::Q6K, GgmlDType::Q8_0] {
            let q = QTensor::quantize(&w, dtype)?;
            // `dequantize_w` rounds these to f16
            let dense = q.dequantize(&dev)?;
            let layer = Arc::new(GgufMatMul::from_qtensor(q, None)?);
            layers.push((format!("{dtype:?}"), layer, dense));
        }
        for ty in [GgufType::Tq2_0, GgufType::Iq4Nl] {
            let bytes = crate::requantize::quantize_matrix(
                ty,
                COLS,
                &w.flatten_all()?.to_vec1::<f32>()?,
                Some(&[1.0; COLS]),
                ROWS,
                crate::requantize::Quantizer::default(),
            )?;
            let layer = gguf_linear(ty, &[ROWS, COLS], bytes, &dev, false)?;
            let dense = layer.dequantize_w()?;
            layers.push((format!("{ty:?}"), layer, dense));
            assert!(!supports_resident(ty, COLS), "{ty:?} experts round");
        }
        for rows in [1, 8, 40] {
            let mut x = Tensor::randn(0f32, 1., rows * COLS, &dev)?.to_vec1::<f32>()?;
            x.iter_mut()
                .step_by(OUTLIER_EVERY)
                .for_each(|v| *v *= OUTLIER);
            let x = Tensor::from_vec(x, (1, rows, COLS), &dev)?;
            for (name, layer, dense) in &layers {
                let want = x.squeeze(0)?.matmul(&dense.t()?)?.unsqueeze(0)?;
                let off = (layer.forward(&x)? - &want)?.abs()?.max_all()?;
                let most = want.abs()?.max_all()?.to_scalar::<f32>()?;
                let off = off.to_scalar::<f32>()? / most;
                assert!(off < TOLERANCE, "{name}, {rows} rows: off by {off}");
            }
            let (q, k) = (layers[0].1.as_ref(), layers[0].1.as_ref());
            assert!(crate::try_fused_gemv_shared_lhs_cpu(&x, &[q, k])?.is_none());
        }
        Ok(())
    }
}
