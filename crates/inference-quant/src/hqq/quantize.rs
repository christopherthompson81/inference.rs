use inference_tensor::{DType, Device, Result, Tensor};

use crate::hqq::optimize::OptResults;

use super::{HqqAxis, HqqConfig, HqqLayer, optimize::OptParams};

impl HqqLayer {
    /// Quantize the model into HQQ
    pub fn quantize(input: &Tensor, device: &Device, cfg: HqqConfig) -> Result<Self> {
        let group_size: usize = cfg.group_size.into();
        if !input.elem_count().is_multiple_of(group_size) {
            inference_tensor::bail!(
                "`group_size` should be divisible by the tensor number of elements, which are {}, got a group size of {group_size}.",
                input.elem_count()
            );
        }

        let mut w = input.clone().to_dtype(DType::F32)?;

        // Reshape for grouping
        w = if cfg.channel_wise {
            match cfg.axis {
                HqqAxis::One => w.reshape(((), group_size))?,
                HqqAxis::Zero => w.reshape((group_size, ()))?,
            }
        } else {
            w
        };

        // Get min and max values
        let (min, max) = if !cfg.channel_wise {
            // TODO we need min_all
            let mut min = w.min(0)?;
            let mut max = w.max(0)?;
            while !min.dims().is_empty() {
                min = min.min(0)?;
                max = max.max(0)?;
            }
            (min, max)
        } else {
            (
                w.min_keepdim(cfg.axis as usize)?,
                w.max_keepdim(cfg.axis as usize)?,
            )
        };

        let max_v = (2f64.powf(cfg.bits as usize as f64) - 1.).round();

        // Note: here using the inverse of the scale to avoid division, quantize via W * scale + zero, scale is inverted later!
        // Clamp to avoid half precision problems
        let scale = (max_v / (max - &min)?)?.clamp(0., 2e4)?;
        let mut zero = (min.neg()? * &scale)?;

        if cfg.round_zeros {
            zero = zero.round()?;
        }

        // We only support using optimization!
        // let (wq, scale, zero) = (
        //         w.broadcast_mul(&scale)?
        //             .broadcast_add(&zero)?
        //             .clamp(0., max_v)?,
        //         scale,
        //         zero,
        //     );
        let OptResults { wq, scale, zero } = Self::optimize_weights_proximal_legacy(
            &w,
            &scale,
            zero,
            0.,
            max_v,
            cfg.axis,
            OptParams::default(cfg.optimization_steps),
        )?;

        let quant_w = cfg.bits.bitpack_type()(wq)?.to_device(device)?;
        // f16 weights keep f16 meta as HQQ's own does, so f16 activations run as they are; bf16's 8-bit mantissa would
        // round a zero point (up to 255) by up to half a step, so it keeps f32
        let meta = if input.dtype() == DType::F16 {
            DType::F16
        } else {
            DType::F32
        };

        let this = Self {
            w_q: quant_w,
            zeros: zero.to_dtype(meta)?.to_device(device)?,
            scales: (1.0 / scale)?.to_dtype(meta)?.to_device(device)?,
            bias: None,
            w_shape: input.shape().clone(),
            cfg,
        };
        Ok(this)
    }
}

#[cfg(test)]
mod test {
    use inference_tensor::{Device, Result, Tensor};

    #[cfg(feature = "metal")]
    #[test]
    fn metal_hqq_layers_keep_the_weight() -> Result<()> {
        use crate::{HqqAxis, HqqBits, HqqConfig, HqqLayer, QuantMethod};

        let metal = Device::new_metal(0)?;
        let weight = Tensor::rand(-1f32, 1f32, (64, 192), &Device::Cpu)?;
        // the largest error is about half a level of a group's range of 2
        for (bits, tolerance) in [(HqqBits::Eight, 0.01), (HqqBits::Four, 0.15)] {
            let layer = HqqLayer::quantize(
                &weight.to_device(&metal)?,
                &metal,
                HqqConfig {
                    bits,
                    group_size: 64.try_into()?,
                    axis: HqqAxis::Zero,
                    optimization_steps: None,
                    round_zeros: false,
                    channel_wise: true,
                },
            )?;
            let error = (layer.dequantize_w()?.to_device(&Device::Cpu)? - &weight)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(error < tolerance, "{bits:?}: {error}");
        }
        Ok(())
    }

    #[test]
    fn test_quantize_hqq() -> Result<()> {
        use inference_tensor::DType;

        use crate::{HqqAxis, HqqBits, HqqConfig, HqqLayer};

        #[cfg(not(feature = "metal"))]
        let dev = Device::cuda_if_available(0)?;
        #[cfg(feature = "metal")]
        let dev = Device::new_metal(0)?;

        let data = Tensor::rand(0f32, 1f32, (10, 10), &dev)?.to_dtype(DType::F32)?;
        let _hqq = HqqLayer::quantize(
            &data,
            &dev,
            HqqConfig {
                bits: HqqBits::Three,
                group_size: 10.try_into()?,
                axis: HqqAxis::Zero,
                optimization_steps: None,
                round_zeros: false,
                channel_wise: true,
            },
        )?;

        // let dequant = hqq.dequantize()?;
        // println!("Initial:\n{data}");
        // println!("Dequantized:\n{dequant}");
        // println!("Difference:\n{}", (&dequant - &data)?.abs()?);

        // dbg!(&(&dequant - &data)?.abs()?.mean_all()?);
        Ok(())
    }
}
