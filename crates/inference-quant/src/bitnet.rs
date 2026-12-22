//! Unpacking and execution for Microsoft BitNet b1.58 offline-packed `autobitlinear`
//! safetensors checkpoints (`quant_method: "bitnet"`).
//!
//! Matches `transformers.integrations.bitnet.BitLinear`:
//! - `weight`: `U8` tensor of shape `[out_dim / 4, in_dim]`, 4 ternary values per byte
//!   row-striped across the 4 quarters of `out_dim`, encoded as `{-1, 0, +1} + 1`.
//! - `weight_scale`: scalar `BF16`/`F16`/`F32` representing `1 / mean(|W|)`.
//! - Forward uses symmetric per-token int8 activation quantization and divides the
//!   matmul output by `input_scale * weight_scale`.

use std::sync::Arc;

use inference_tensor::{DType, Device, Result, Tensor};

use crate::{
    IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard, QuantizedSerde, ShardedVarBuilder,
    utils::isq::apply_immediate_isq,
};

const VALUES_PER_BYTE: usize = 4;

/// Unpacks a row-striped `U8` tensor of shape `[packed_rows, in_dim]` into
/// ternary values `{-1.0, 0.0, 1.0}` of shape `[packed_rows * 4, in_dim]`.
pub fn unpack_weights(packed: &[u8], packed_rows: usize, in_dim: usize) -> Vec<f32> {
    let out_rows = packed_rows * VALUES_PER_BYTE;
    let mut out = vec![0.0f32; out_rows * in_dim];
    for shift_idx in 0..VALUES_PER_BYTE {
        let shift = shift_idx * 2;
        let dst_row_base = shift_idx * packed_rows;
        for r in 0..packed_rows {
            let src_row = &packed[r * in_dim..(r + 1) * in_dim];
            let dst_row = &mut out[(dst_row_base + r) * in_dim..(dst_row_base + r + 1) * in_dim];
            for (dst, &byte) in dst_row.iter_mut().zip(src_row.iter()) {
                *dst = f32::from((byte >> shift) & 0x3) - 1.0;
            }
        }
    }
    out
}

#[derive(Debug)]
pub struct BitnetLinear {
    weight: Tensor,
    weight_scale: f64,
    bias: Option<Tensor>,
}

impl BitnetLinear {
    pub fn load(
        in_dim: usize,
        out_dim: usize,
        with_bias: bool,
        vb: &ShardedVarBuilder,
    ) -> Result<Self> {
        if !out_dim.is_multiple_of(VALUES_PER_BYTE) {
            inference_tensor::bail!(
                "BitNet autobitlinear out_dim ({out_dim}) must be divisible by {VALUES_PER_BYTE}"
            );
        }
        let packed_rows = out_dim / VALUES_PER_BYTE;
        let packed = vb
            .get((packed_rows, in_dim), "weight")?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::U8)?;
        let bytes = packed.flatten_all()?.to_vec1::<u8>()?;
        let unpacked = unpack_weights(&bytes, packed_rows, in_dim);
        let target_dtype = vb.dtype();
        let weight =
            Tensor::from_vec(unpacked, (out_dim, in_dim), vb.device())?.to_dtype(target_dtype)?;

        let scale_t = vb
            .get((1,), "weight_scale")
            .or_else(|_| vb.get((), "weight_scale"))?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?;
        let weight_scale = if scale_t.rank() == 0 {
            f64::from(scale_t.to_scalar::<f32>()?)
        } else {
            f64::from(scale_t.to_vec1::<f32>()?[0])
        };

        let bias = if with_bias {
            Some(vb.get(out_dim, "bias")?.to_dtype(target_dtype)?)
        } else {
            None
        };

        Ok(Self {
            weight,
            weight_scale,
            bias,
        })
    }
}

impl QuantMethod for BitnetLinear {
    fn new(_method: QuantMethodConfig) -> Result<Self>
    where
        Self: Sized,
    {
        inference_tensor::bail!("BitnetLinear must be loaded via BitnetLinear::load")
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        self.weight.to_dtype(DType::F32)? / self.weight_scale
    }

    fn forward(&self, a: &Tensor) -> Result<Tensor> {
        let orig_dtype = a.dtype();
        let orig_dims = a.dims();
        let a_f32 = a.to_dtype(DType::F32)?;

        // Symmetric per-token int8 activation quantization (matching BitLinear.activation_quant).
        let last_dim = orig_dims.len() - 1;
        let max_abs = a_f32.abs()?.max_keepdim(last_dim)?.clamp(1e-5, f32::MAX)?;
        let input_scale = (127.0 / max_abs)?;
        let a_quant = a_f32
            .broadcast_mul(&input_scale)?
            .round()?
            .clamp(-128.0, 127.0)?;

        let w_f32 = self.weight.to_dtype(DType::F32)?;
        let y = if orig_dims.len() == 3 {
            let (b, s, k) = a_quant.dims3()?;
            let a_2d = a_quant.reshape((b * s, k))?;
            let out_2d = a_2d.matmul(&w_f32.t()?)?;
            out_2d.reshape((b, s, w_f32.dim(0)?))?
        } else {
            a_quant.matmul(&w_f32.t()?)?
        };

        let y = y.broadcast_div(&(input_scale * self.weight_scale)?)?;
        let y = if let Some(b) = &self.bias {
            y.broadcast_add(&b.to_dtype(DType::F32)?)?
        } else {
            y
        };
        y.to_dtype(orig_dtype)
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        self.forward(a)
    }

    fn plan_isq(&self, request: &crate::IsqRequest) -> Result<crate::IsqPlanParams> {
        Ok(crate::plan_weight_isq(
            self.weight.dtype(),
            self.weight.device().clone(),
            self.weight.dims().to_vec(),
            request,
            false,
        ))
    }

    fn quantized_act_type(&self) -> Option<DType> {
        None
    }

    fn add_delta_w(&self, _delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        inference_tensor::bail!("BitnetLinear does not support delta weights")
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        (self.weight.dtype(), self.weight.device().clone())
    }

    fn apply_isq(
        self: Arc<Self>,
        _dtype: Option<IsqType>,
        _device: Device,
        _n_quantized: &std::sync::atomic::AtomicUsize,
        _imatrix_weight: Option<Vec<f32>>,
        _guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        Ok(self)
    }
}

impl QuantizedSerde for BitnetLinear {
    fn name(&self) -> &'static str {
        "bitnet"
    }
}

pub fn linear_b(
    in_dim: usize,
    out_dim: usize,
    bias: bool,
    vb: &ShardedVarBuilder,
) -> Result<Arc<dyn QuantMethod>> {
    let layer = Arc::new(BitnetLinear::load(in_dim, out_dim, bias, vb)?) as Arc<dyn QuantMethod>;
    apply_immediate_isq(layer, vb.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpack_weights_matches_transformers_example() {
        // Example from transformers.integrations.bitnet.unpack_weights docstring:
        let packed = [0b1010_0001u8, 0b0001_1000u8, 0b1001_0000u8, 0b0000_1010u8];
        let unpacked = unpack_weights(&packed, 2, 2);
        let expected = vec![
            0.0, -1.0, // row 0
            -1.0, 1.0, // row 1
            -1.0, 1.0, // row 2
            -1.0, 1.0, // row 3
            1.0, 0.0, // row 4
            0.0, -1.0, // row 5
            1.0, -1.0, // row 6
            1.0, -1.0, // row 7
        ];
        assert_eq!(unpacked, expected);
    }

    #[test]
    fn bitnet_linear_forward_matches_transformers() -> Result<()> {
        let device = Device::Cpu;
        let packed = [146u8, 36, 73, 161, 72, 150, 18, 100];
        let unpacked = unpack_weights(&packed, 2, 4);
        let layer = BitnetLinear {
            weight: Tensor::from_vec(unpacked, (8, 4), &device)?,
            weight_scale: 3.25,
            bias: None,
        };
        let x = Tensor::from_vec(
            vec![0.5f32, -1.2, 0.3, 0.8, -0.1, 0.25, -0.75, 0.4],
            (2, 4),
            &device,
        )?;
        let out = layer.forward(&x)?.to_vec2::<f32>()?;
        let expected = [
            [
                0.523_319f32,
                -0.677_408,
                -0.308_177,
                0.061_054,
                -0.215_142,
                0.093_035,
                0.770_442,
                -0.462_265,
            ],
            [
                -0.107_208, -0.247_123, -0.323_44, 0.199_879, 0.430_648, 0.154_452, 0.016_354,
                0.307_087,
            ],
        ];
        for (row_a, row_b) in out.iter().zip(expected.iter()) {
            for (a, b) in row_a.iter().zip(row_b.iter()) {
                assert!(
                    (a - b).abs() < 1e-5,
                    "BitnetLinear forward mismatch: got {a}, expected {b}"
                );
            }
        }
        Ok(())
    }
}
