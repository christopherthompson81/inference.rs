use inference_tensor::{DType, Result, Tensor};

/// Fails when a model's raw image holds NaN or infinity, which clamping it to pixels would hide.
pub(crate) fn ensure_finite(image: &Tensor) -> Result<()> {
    // zero times NaN or infinity is NaN, and a sum keeps it
    let sum = image.affine(0.0, 0.0)?.sum_all()?.to_dtype(DType::F32)?;
    if sum.to_scalar::<f32>()?.is_finite() {
        Ok(())
    } else {
        inference_tensor::bail!("the image model produced NaN or infinite values")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inference_tensor::Device;

    fn check(device: &Device) -> Result<()> {
        for dtype in [DType::F32, DType::BF16] {
            let image = |bad: f32| {
                let mut values = vec![0.5f32; 3 * 64 * 64];
                values[5000] = bad;
                Tensor::from_vec(values, (1, 3, 64, 64), device)?.to_dtype(dtype)
            };
            for fine in [0.0, -1.0, 1e30] {
                ensure_finite(&image(fine)?)?;
            }
            ensure_finite(&image(0.5)?.zeros_like()?)?;
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                assert!(ensure_finite(&image(bad)?).is_err(), "{dtype:?} {bad}");
            }
        }
        Ok(())
    }

    #[test]
    fn a_non_finite_value_fails_the_image() -> Result<()> {
        check(&Device::Cpu)
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn a_non_finite_value_fails_the_image_on_cuda() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            eprintln!("SKIP: needs a CUDA device");
            return Ok(());
        };
        check(&device)
    }
}
