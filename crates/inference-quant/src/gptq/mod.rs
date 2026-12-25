#[cfg(not(feature = "cuda"))]
mod gptq_cpu;
#[cfg(feature = "cuda")]
mod gptq_cuda;
#[cfg(feature = "cuda")]
mod marlin_backend;
#[cfg(feature = "cuda")]
mod marlin_ffi;
mod portable;

#[cfg(not(feature = "cuda"))]
pub use gptq_cpu::{GptqLayer, gptq_linear};
#[cfg(feature = "cuda")]
pub use gptq_cuda::{GptqLayer, gptq_linear};

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use inference_json::FromJson;
    use inference_tensor::{DType, Device, Result, Tensor};

    use super::portable::tests::{CASE, Case, checkpoint};
    use crate::{ColumnParallelLayer, Comm, Id, QuantizedConfig, ShardedSafeTensors};

    // the GGUF kernels round activations to 8 bits; a zero point one off costs over 10%
    const TOLERANCE: f32 = 0.02;
    const ROWS: usize = 6;

    // the relative error of a layer's products, a bias of the model's dtype behind them, against its dense weight's
    fn error(case: &Case, device: &Device, dtype: DType, batched: bool) -> Result<f32> {
        let (mut tensors, dense) = checkpoint(case);
        let bias =
            (Tensor::arange(0f32, case.outputs as f32, &Device::Cpu)? / case.outputs as f64)?;
        tensors.insert("l.bias".to_string(), bias.clone());
        let vb = ShardedSafeTensors::wrap(tensors, dtype, device.clone()).pp("l");
        let one_group = case.group == case.inputs;
        let config = QuantizedConfig::from_json(&serde_json::json!({
            "quant_method": if case.awq { "awq" } else { "gptq" },
            "bits": case.bits,
            "group_size": if one_group { -1 } else { case.group as i64 },
            "checkpoint_format": case.v2.then_some("gptq_v2"),
        }))
        .map_err(inference_tensor::Error::wrap)?;
        let comm = Arc::new(Comm::from_device(Id::new(), device, 0, 1)?);
        let layer =
            ColumnParallelLayer::new(case.inputs, case.outputs, &Some(config), true, &comm, vb)?;
        let xs = (0..ROWS * case.inputs)
            .map(|i| ((i * i * 31 + i * 17) % 1009) as f32 / 504.0 - 1.0)
            .collect::<Vec<_>>();
        let xs = Tensor::from_vec(xs, (ROWS, case.inputs), &Device::Cpu)?;
        let dense = Tensor::from_vec(dense, (case.outputs, case.inputs), &Device::Cpu)?;
        let products = xs.matmul(&dense.t()?)?;
        let want = products.broadcast_add(&bias)?;
        let input = if batched {
            xs.reshape((2, ROWS / 2, case.inputs))?
        } else {
            xs
        };
        let got = layer
            .forward(&input.to_device(device)?.to_dtype(dtype)?)?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .reshape((ROWS, case.outputs))?;
        let norm = |t: &Tensor| t.sqr()?.sum_all()?.to_scalar::<f32>();
        Ok((norm(&(got - &want)?)? / norm(&products)?).sqrt())
    }

    fn check(device: &Device, dtype: DType) -> Result<()> {
        let mut cases = Vec::new();
        for (inputs, outputs, group) in [
            (256, 128, 32),
            (128, 64, 128),
            (2048, 64, 128),
            (128, 96, 64),
            (512, 64, 256),
            (512, 64, 512),
        ] {
            let shape = Case {
                inputs,
                outputs,
                group,
                ..CASE
            };
            for symmetric in [true, false] {
                for shuffled in [false, true] {
                    for bits in [2, 3, 4, 8] {
                        cases.push(Case {
                            bits,
                            symmetric,
                            shuffled,
                            ..shape
                        });
                    }
                }
                cases.push(Case {
                    symmetric,
                    v2: true,
                    ..shape
                });
                cases.push(Case {
                    symmetric,
                    awq: true,
                    ..shape
                });
            }
        }
        let mut wrong = Vec::new();
        for case in cases {
            for batched in [false, true] {
                match error(&case, device, dtype, batched) {
                    Ok(e) if e <= TOLERANCE => (),
                    got => wrong.push(format!("{case:?}, batched {batched}: {got:?}")),
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
        Ok(())
    }

    #[test]
    fn every_width_multiplies_as_its_dense_weight_on_the_cpu() -> Result<()> {
        check(&Device::Cpu, DType::F32)
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn every_width_multiplies_as_its_dense_weight_on_cuda() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        check(&device, DType::BF16)
    }
}
