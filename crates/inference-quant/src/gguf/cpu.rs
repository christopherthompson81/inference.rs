//! CPU, Metal and Vulkan implementation of indexed MoE forward for GGUF quantized weights.

use inference_tensor::nn::Linear;
use inference_tensor::{
    D, DType, Result, Tensor,
    quantized::{QMatMul, QTensor, cpu_exact},
};
use std::sync::Arc;

use crate::unquantized::rows_by_expert;
use crate::{QuantMethod, QuantMethodConfig, UnquantLinear};

// whether `a` meets a dequantized weight in f32 whatever its dtype
pub(super) fn exact_on(a: &Tensor) -> bool {
    a.device().is_cpu() && cpu_exact()
}

/// Each route's product with its expert's matrix of a quantized `(experts, rows, cols)` stack: by the packed CPU,
/// Metal or Vulkan kernels where they take it, else over the experts' floats.
///
/// `x` is `(tokens, 1 or k, cols)` with `(tokens, k)` indices, or keeps the batch apart: `(b, s, 1, 1, cols)` or
/// `(b, s, k, cols)` with `(b, s, k)`.
pub fn qtensor_indexed_moe_forward(
    qtensor: &Arc<QTensor>,
    x: &Tensor,
    ids: &Tensor,
) -> Result<Tensor> {
    if x.dtype() != DType::F32 && exact_on(x) {
        return qtensor_indexed_moe_forward(qtensor, &x.to_dtype(DType::F32)?, ids)?
            .to_dtype(x.dtype());
    }
    if let Some((x, flat_ids)) = flat_routes(x, ids)?
        && let Some(out) = flat_indexed_moe_forward(qtensor, &x, &flat_ids)?
    {
        let mut dims = ids.dims().to_vec();
        dims.push(out.dim(D::Minus1)?);
        return out.reshape(dims);
    }
    // CPU QTensors take bf16 activations unconverted, so the weights follow the input's dtype
    let weights = qtensor.dequantize(x.device())?.to_dtype(x.dtype())?;
    let unquant = UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(weights, None)))?;
    unquant.gather_forward(x, ids)
}

// `x` as `(tokens, 1 or k, cols)` and `ids` as `(tokens, k)`; None where they do not fit
fn flat_routes(x: &Tensor, ids: &Tensor) -> Result<Option<(Tensor, Tensor)>> {
    let flat = match (x.dims(), ids.dims()) {
        (&[t, _, _], &[it, _]) if t == it => (x.clone(), ids.clone()),
        (&[b, s, 1, 1, cols], &[ib, is, k]) if (b, s) == (ib, is) => {
            (x.reshape((b * s, 1, cols))?, ids.reshape((b * s, k))?)
        }
        (&[b, s, per, cols], &[ib, is, k]) if (b, s) == (ib, is) => {
            (x.reshape((b * s, per, cols))?, ids.reshape((b * s, k))?)
        }
        _ => return Ok(None),
    };
    let (per, k) = (flat.0.dim(1)?, flat.1.dim(1)?);
    Ok((per == 1 || per == k).then_some(flat))
}

fn flat_indexed_moe_forward(qtensor: &QTensor, x: &Tensor, ids: &Tensor) -> Result<Option<Tensor>> {
    if let Some(out) = qtensor.indexed_gemv(x, ids)? {
        return Ok(Some(out));
    }
    let ((tokens, per, cols), k) = (x.dims3()?, ids.dim(1)?);
    if x.device().is_vulkan() {
        let rows = x.to_dtype(DType::F32)?.reshape((tokens * per, cols))?;
        let ids = ids.to_dtype(DType::U32)?.contiguous()?;
        let out = qtensor.vulkan_expert_mat_vec(&rows.contiguous()?, &ids, k / per)?;
        return out
            .map(|out| out.reshape((tokens, k, ()))?.to_dtype(x.dtype()))
            .transpose();
    }
    #[cfg(feature = "metal")]
    if x.device().is_metal() {
        return super::metal_experts::expert_products(qtensor, x, ids, None)?
            .map(|out| out.to_dtype(x.dtype()))
            .transpose();
    }
    if !x.device().is_cpu() {
        return Ok(None);
    }
    // the floats of one expert at a time: the whole stack's, or a copy a route, run to tens of GB
    let weight = |e: usize| qtensor.dequantize_expert(e)?.to_dtype(x.dtype());
    rows_by_expert(x, ids, &weight).map(Some)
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

    use inference_tensor::quantized::{CPU_EXACT_ENV, GgmlDType, QTensor, cpu_exact};
    use inference_tensor::{DType, Device, Result, Tensor};

    use crate::gguf::GgufMatMul;
    use crate::gguf::cpu_experts::supports_resident;
    use crate::{GgufType, QuantMethod, gguf_linear};

    const ROWS: usize = 64;
    const COLS: usize = 512;
    const OUTLIER_EVERY: usize = 64;
    const OUTLIER: f32 = 60.0;
    // rounded activations miss by 1e-2 with these outliers
    const TOLERANCE: f32 = 1e-5;
    const RAW_TYPES: [GgufType; 2] = [GgufType::Tq2_0, GgufType::Iq4Nl];

    fn expert_rows() -> Result<Tensor> {
        Tensor::randn(0f32, 1., (4, 1, COLS), &Device::Cpu)
    }

    fn expert_ids() -> Result<Tensor> {
        Tensor::from_vec([0u32, 1].repeat(4), (4, 2), &Device::Cpu)
    }

    // `f` over 16-bit activations is `f` over the same values in f32, its output rounded
    fn rounds_once(name: &str, x: &Tensor, f: impl Fn(&Tensor) -> Result<Tensor>) -> Result<()> {
        let want = f(&x.to_dtype(DType::F32)?)?.to_dtype(x.dtype())?;
        let off = (f(x)?.to_dtype(DType::F32)? - want.to_dtype(DType::F32)?)?;
        let off = off.abs()?.max_all()?.to_scalar::<f32>()?;
        assert_eq!(off, 0.0, "{name} in {:?}", x.dtype());
        Ok(())
    }

    // a name, the layer and its weight's floats
    type DenseLayer = (String, Arc<dyn QuantMethod>, Tensor);

    fn dense_layers() -> Result<Vec<DenseLayer>> {
        let dev = Device::Cpu;
        let w = Tensor::randn(0f32, 1., (ROWS, COLS), &dev)?;
        let mut layers: Vec<DenseLayer> = Vec::new();
        for dtype in [GgmlDType::Q4K, GgmlDType::Q6K, GgmlDType::Q8_0] {
            let q = QTensor::quantize(&w, dtype)?;
            // `dequantize_w` rounds these to f16
            let dense = q.dequantize(&dev)?;
            let layer = Arc::new(GgufMatMul::from_qtensor(q, None)?);
            layers.push((format!("{dtype:?}"), layer, dense));
        }
        for ty in RAW_TYPES {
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
        }
        Ok(layers)
    }

    fn rows_with_outliers(rows: usize) -> Result<Tensor> {
        let mut x = Tensor::randn(0f32, 1., rows * COLS, &Device::Cpu)?.to_vec1::<f32>()?;
        x.iter_mut()
            .step_by(OUTLIER_EVERY)
            .for_each(|v| *v *= OUTLIER);
        Tensor::from_vec(x, (1, rows, COLS), &Device::Cpu)
    }

    // the largest error of the layer's product over the largest value of its floats'
    fn off_its_floats(layer: &dyn QuantMethod, dense: &Tensor, x: &Tensor) -> Result<f32> {
        let want = x.squeeze(0)?.matmul(&dense.t()?)?.unsqueeze(0)?;
        let off = (layer.forward(x)? - &want)?.abs()?.max_all()?;
        let most = want.abs()?.max_all()?.to_scalar::<f32>()?;
        Ok(off.to_scalar::<f32>()? / most)
    }

    // one test: the variable is read once a process
    #[test]
    fn exact_cpu_matmuls_round_no_activations() -> Result<()> {
        unsafe { std::env::set_var(CPU_EXACT_ENV, "1") };
        let dev = Device::Cpu;
        let layers = dense_layers()?;
        for ty in RAW_TYPES {
            assert!(!supports_resident(ty, COLS), "{ty:?} experts round");
        }
        let stack = Tensor::randn(0f32, 1., (2, ROWS, COLS), &dev)?;
        let bytes = crate::requantize::quantize_matrix(
            GgufType::Iq4Nl,
            COLS,
            &stack.flatten_all()?.to_vec1::<f32>()?,
            Some(&[1.0; 2 * COLS]),
            ROWS,
            crate::requantize::Quantizer::default(),
        )?;
        let q = QTensor::quantize(&stack, GgmlDType::Q8_0)?;
        assert!(q.indexed_gemv(&expert_rows()?, &expert_ids()?)?.is_none());
        let experts: [(&str, Arc<dyn QuantMethod>); 2] = [
            ("Q8_0 experts", Arc::new(GgufMatMul::from_qtensor(q, None)?)),
            (
                "Iq4Nl experts",
                gguf_linear(GgufType::Iq4Nl, &[2, ROWS, COLS], bytes, &dev, false)?,
            ),
        ];
        for rows in [1, 8, 40] {
            let x = rows_with_outliers(rows)?;
            for (name, layer, dense) in &layers {
                let off = off_its_floats(layer.as_ref(), dense, &x)?;
                assert!(off < TOLERANCE, "{name}, {rows} rows: off by {off}");
            }
            let (q, k) = (layers[0].1.as_ref(), layers[0].1.as_ref());
            assert!(crate::try_fused_gemv_shared_lhs_cpu(&x, &[q, k])?.is_none());
            for dtype in [DType::F16, DType::BF16] {
                let x = x.to_dtype(dtype)?;
                for (name, layer, _) in &layers {
                    rounds_once(&format!("{name}, {rows} rows"), &x, |x| layer.forward(x))?;
                }
                let ids = Tensor::from_vec([0u32, 1].repeat(rows), (rows, 2), &dev)?;
                for (name, layer) in &experts {
                    let x = x.reshape((rows, 1, COLS))?;
                    rounds_once(name, &x, |x| layer.gather_forward(x, &ids))?;
                }
            }
        }
        Ok(())
    }

    // the kernels the test above keeps off do run by default, and miss its tolerance
    #[test]
    fn default_cpu_matmuls_round_activations() -> Result<()> {
        assert!(!cpu_exact(), "run without the switch");
        let layers = dense_layers()?;
        for rows in [1, 8] {
            let x = rows_with_outliers(rows)?;
            for (name, layer, dense) in &layers {
                let off = off_its_floats(layer.as_ref(), dense, &x)?;
                assert!(off > TOLERANCE, "{name}, {rows} rows: off by {off}");
            }
        }
        for ty in RAW_TYPES {
            assert!(supports_resident(ty, COLS), "{ty:?}");
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            let (q, k) = (layers[0].1.as_ref(), layers[0].1.as_ref());
            let x = rows_with_outliers(1)?;
            assert!(crate::try_fused_gemv_shared_lhs_cpu(&x, &[q, k])?.is_some());
            let stack = Tensor::randn(0f32, 1., (2, ROWS, COLS), &Device::Cpu)?;
            let q = QTensor::quantize(&stack, GgmlDType::Q8_0)?;
            assert!(q.indexed_gemv(&expert_rows()?, &expert_ids()?)?.is_some());
        }
        Ok(())
    }

    // a stack's routes in every shape the experts call with, against each route through its expert's floats
    fn routes_match_their_experts(device: &Device, dtype: GgmlDType, tolerance: f32) -> Result<()> {
        const EXPERTS: usize = 6;
        const ROUTES: usize = 3;
        const BATCH: (usize, usize) = (2, 5);
        let host = Device::Cpu;
        let w = Tensor::randn(0f32, 1., (EXPERTS, ROWS, COLS), &host)?;
        let on_host = QTensor::quantize(&w, dtype)?;
        let dense = on_host.dequantize(&host)?;
        for e in 0..EXPERTS {
            let off = (on_host.dequantize_expert(e)? - dense.get(e)?)?;
            assert_eq!(off.abs()?.max_all()?.to_scalar::<f32>()?, 0.0, "{dtype:?}");
        }
        let stack = Arc::new(QTensor::quantize_onto(&w, dtype, device)?);
        let (b, s) = BATCH;
        let tokens = b * s;
        let picks: Vec<u32> = (0..tokens * ROUTES)
            .map(|j| ((j * 5 + j / 4) % EXPERTS) as u32)
            .collect();
        for per in [1, ROUTES] {
            let x = Tensor::randn(0f32, 1., (tokens, per, COLS), &host)?;
            let want = (0..tokens * ROUTES)
                .map(|j| {
                    let row = x.get(j / ROUTES)?.narrow(0, j % ROUTES % per, 1)?;
                    row.matmul(&dense.get(picks[j] as usize)?.t()?)
                })
                .collect::<Result<Vec<_>>>()?;
            let want = Tensor::cat(&want, 0)?;
            let batched = match per {
                1 => vec![b, s, 1, 1, COLS],
                _ => vec![b, s, per, COLS],
            };
            for (dims, ids) in [
                (vec![tokens, per, COLS], vec![tokens, ROUTES]),
                (batched, vec![b, s, ROUTES]),
            ] {
                let mut out_dims = ids.clone();
                out_dims.push(ROWS);
                let ids = Tensor::from_vec(picks.clone(), ids, device)?;
                let x = x.reshape(dims.as_slice())?.to_device(device)?;
                let got = super::qtensor_indexed_moe_forward(&stack, &x, &ids)?;
                assert_eq!(got.dims(), out_dims.as_slice(), "{dtype:?} {dims:?}");
                let got = got.to_device(&host)?.reshape((tokens * ROUTES, ROWS))?;
                let off = (got - &want)?.abs()?.max_all()?.to_scalar::<f32>()?;
                let most = want.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(off < tolerance * most, "{dtype:?} {dims:?}: off by {off}");
            }
        }
        Ok(())
    }

    #[test]
    fn cpu_routes_match_their_experts() -> Result<()> {
        for dtype in [
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
            GgmlDType::Q8_0,
        ] {
            // aarch64's packed kernels round activations to int8
            let tolerance = if cfg!(target_arch = "aarch64") {
                2e-2
            } else {
                TOLERANCE
            };
            routes_match_their_experts(&Device::Cpu, dtype, tolerance)?;
        }
        Ok(())
    }
}
