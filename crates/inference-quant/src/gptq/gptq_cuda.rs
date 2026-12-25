// Portions of this file are adapted from the vLLM project
// (https://github.com/vllm-project/vllm)
// Licensed under the Apache License 2.0
// Copyright contributors to the vLLM project

use std::sync::{Arc, atomic::AtomicUsize};

use inference_tensor::{DType, Device, Result, Tensor};

use crate::{
    IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard, QuantizedConfig, QuantizedSerde,
    ShardedVarBuilder, has_missing_required_tensors,
};

use super::{
    marlin_backend::{marlin_matmul, marlin_weight_repack},
    marlin_ffi::HAVE_MARLIN_KERNELS,
    portable::{AWQ_ORDER, GPTQ_V2},
};

const MARLIN_BITS: usize = 4;
// 4-bit codes in a word
const PACK: usize = 8;
// the kernels are built for tiles of 128 by 64 and 64 by 128, and for these groups or one a column
const TILE: usize = 64;
const WIDE_TILE: usize = 128;
const GROUPS: [usize; 2] = [64, 128];

/// A 4-bit GPTQ or AWQ layer in Marlin's layout.
#[derive(Debug)]
pub struct GptqLayer {
    q_weight: Tensor,       // i32
    qzeros: Option<Tensor>, // i32, AWQ's
    scales: Tensor,         // f16
    bias: Option<Tensor>,   // f16
    // the inputs in the order of their groups, where act-order moved them
    order: Option<Tensor>, // u32
    workspace: Tensor,
}

impl QuantMethod for GptqLayer {
    fn new(method: QuantMethodConfig) -> Result<Self>
    where
        Self: Sized,
    {
        match method {
            QuantMethodConfig::GptqAwq {
                q_weight,
                qzeros,
                scales,
                order,
                bias,
                workspace,
            } => Ok(Self {
                q_weight,
                qzeros,
                scales,
                bias,
                order,
                workspace,
            }),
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
        inference_tensor::bail!("GptqLayer cannot be dequantized!");
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        if !a.device().is_cuda() {
            inference_tensor::bail!("Expected CUDA input to GptqLayer");
        }
        // cast here, not through `quantized_act_type`: a layer around this one adds a bias of the model's dtype
        let dtype = a.dtype();
        let a = a.to_dtype(self.scales.dtype())?;
        let a = match &self.order {
            Some(order) => a.index_select(order, a.rank() - 1)?,
            None => a.contiguous()?,
        };
        let out = marlin_matmul(
            &a,
            &self.q_weight,
            &self.scales,
            &self.qzeros,
            &self.workspace,
        )?;
        let out = match &self.bias {
            Some(bias) => out.broadcast_add(bias)?,
            None => out,
        };
        out.to_dtype(dtype)
    }

    fn quantized_act_type(&self) -> Option<DType> {
        None
    }

    fn add_delta_w(&self, _delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        inference_tensor::bail!("GPTQ quantization does not support adding weight delta.")
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        (self.scales.dtype(), self.scales.device().clone())
    }

    fn plan_isq(&self, request: &crate::IsqRequest) -> Result<crate::IsqPlanParams> {
        // Marlin's layout pairs rows
        let shape = vec![self.q_weight.dim(1)? / 2, self.q_weight.dim(0)? * 2 * PACK];
        Ok(crate::plan_weight_isq(
            self.scales.dtype(),
            self.scales.device().clone(),
            shape,
            request,
            true,
        ))
    }

    fn apply_isq(
        self: Arc<Self>,
        _dtype: Option<IsqType>,
        _device: Device,
        _n_quantized: &AtomicUsize,
        _imatrix_weight: Option<Vec<f32>>,
        _guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        inference_tensor::bail!("GPTQ quantization does not support ISQ.")
    }
}

impl QuantizedSerde for GptqLayer {
    fn name(&self) -> &'static str {
        "gptq"
    }
}

// columns `i, i + 8, ...` together: the order the kernels read a group's scales and zero points in
fn marlin_columns() -> Vec<usize> {
    (0..8)
        .flat_map(|i| (0..8).map(move |j| i + 8 * j))
        .collect()
}

fn permute_scales(scales: &Tensor) -> Result<Tensor> {
    let (groups, out_dim) = scales.dims2()?;
    let columns = if groups == 1 {
        (0..4)
            .flat_map(|i| [0, 1, 8, 9, 16, 17, 24, 25].map(|j| 2 * i + j))
            .collect()
    } else {
        marlin_columns()
    };
    let index = columns.iter().map(|&c| c as u32).collect::<Vec<_>>();
    let index = Tensor::from_vec(index, columns.len(), scales.device())?;
    scales
        .reshape(((), columns.len()))?
        .index_select(&index, 1)?
        .reshape((groups, out_dim))?
        .contiguous()
}

// AWQ's zero points, packed as before
fn permute_zeros(qzeros: &Tensor) -> Result<Tensor> {
    let (groups, words) = qzeros.dims2()?;
    let columns = marlin_columns();
    let slot = |column: usize| AWQ_ORDER.iter().position(|&c| c == column % PACK);
    let mut out = Vec::with_capacity(groups * words);
    for row in qzeros.to_device(&Device::Cpu)?.to_vec2::<i32>()? {
        for w in 0..words {
            let zero = |column: usize| {
                let from = column / columns.len() * columns.len() + columns[column % columns.len()];
                let shift = MARLIN_BITS * slot(from).expect("AWQ_ORDER covers a word's columns");
                (row[from / PACK] as u32 >> shift) & ((1 << MARLIN_BITS) - 1)
            };
            let word = AWQ_ORDER.iter().enumerate().fold(0, |word, (i, &c)| {
                word | zero(w * PACK + c) << (MARLIN_BITS * i)
            });
            out.push(word as i32);
        }
    }
    Tensor::from_vec(out, (groups, words), qzeros.device())
}

/// Marlin's kernels where they fit: AWQ, and GPTQ whose zero points are all the middle code, in a shape and groups they
/// are built for. The rest loads as on the other devices.
pub fn gptq_linear(
    in_dim: usize,
    out_dim: usize,
    config: &QuantizedConfig,
    bias: bool,
    vb: ShardedVarBuilder,
) -> Result<Arc<dyn QuantMethod>> {
    let portable = || super::portable::gptq_linear(in_dim, out_dim, config, bias, vb.clone());
    let QuantizedConfig::GptqAwq {
        bits,
        group_size,
        checkpoint_format,
        is_awq,
    } = config
    else {
        inference_tensor::bail!("Unexpected quantization config.")
    };
    let (group_size, is_awq) = (group_size.unwrap_or(in_dim), *is_awq);
    let tiles = |a: usize, b: usize| a.is_multiple_of(WIDE_TILE) && b.is_multiple_of(TILE);
    let fits = *bits == MARLIN_BITS
        && (tiles(in_dim, out_dim) || tiles(out_dim, in_dim))
        && (group_size == in_dim
            || (GROUPS.contains(&group_size) && in_dim.is_multiple_of(group_size)));
    let mut required = vec!["qweight", "qzeros", "scales"];
    if !is_awq {
        required.push("g_idx");
    }
    if !vb.device().is_cuda()
        || !HAVE_MARLIN_KERNELS
        || !fits
        || vb.contains_tensor("weight")
        || has_missing_required_tensors(&vb, &required)
    {
        return portable();
    }

    let int = |name: &str, dims: &[usize]| {
        vb.get_with_hints_dtype(dims, name, Default::default(), DType::I32)
    };
    let groups = in_dim / group_size;
    let qzeros = int("qzeros", &[groups, out_dim / PACK])?;
    let (qzeros, order) = if is_awq {
        (Some(permute_zeros(&qzeros)?), None)
    } else {
        let middle = if checkpoint_format.as_deref() == Some(GPTQ_V2) {
            0x8888_8888u32
        } else {
            0x7777_7777
        };
        let stored = qzeros.to_device(&Device::Cpu)?.flatten_all()?;
        if stored.to_vec1::<i32>()?.iter().any(|&w| w as u32 != middle) {
            return portable();
        }
        let group_of = int("g_idx", &[in_dim])?
            .to_device(&Device::Cpu)?
            .to_vec1::<i32>()?;
        let mut order = (0..in_dim as u32).collect::<Vec<_>>();
        order.sort_by_key(|&k| group_of[k as usize]);
        let moved = !order.is_sorted();
        let order = Tensor::from_vec(order, in_dim, vb.device())?;
        (None, Some((order, moved)))
    };
    let qweight = if is_awq {
        int("qweight", &[in_dim, out_dim / PACK])?
    } else {
        int("qweight", &[in_dim / PACK, out_dim])?
    };
    let perm = order.as_ref().map(|(order, _)| order.clone());
    let q_weight = marlin_weight_repack(&qweight, &perm, in_dim)?;
    let half = |name: &str, dims: &[usize]| {
        vb.get_with_hints_dtype(dims, name, Default::default(), DType::F16)
    };
    let scales = permute_scales(&half("scales", &[groups, out_dim])?)?;
    let bias = if bias && vb.contains_tensor("bias") {
        Some(half("bias", &[out_dim])?)
    } else {
        None
    };
    Ok(Arc::new(GptqLayer::new(QuantMethodConfig::GptqAwq {
        q_weight,
        qzeros,
        scales,
        order: order.and_then(|(order, moved)| moved.then_some(order)),
        bias,
        workspace: Tensor::zeros(out_dim / PACK, DType::U32, vb.device())?,
    })?))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use inference_tensor::{DType, Device, Result, Tensor};

    use crate::{QuantizedConfig, ShardedSafeTensors};

    const IN: usize = 4096;
    const OUT: usize = 1024;
    const GROUP: usize = 128;
    const REPEATS: usize = 32;

    // words of pseudo-random bits
    fn words(n: usize) -> Vec<i32> {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 32) as u32 as i32
            })
            .collect()
    }

    // wide enough that several thread blocks sum into each output
    #[test]
    fn repeated_calls_give_the_same_bits() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let groups = IN / GROUP;
        for bits in [2, 4, 8] {
            let pack = 32 / bits;
            let g_idx = (0..IN).map(|i| (i / GROUP) as i32).collect::<Vec<_>>();
            let scales = Tensor::full(1e-3f32, (groups, OUT), &Device::Cpu)?;
            let tensors = HashMap::from([
                (
                    "qweight".to_string(),
                    Tensor::from_vec(words(IN / pack * OUT), (IN / pack, OUT), &Device::Cpu)?,
                ),
                (
                    "qzeros".to_string(),
                    Tensor::zeros((groups, OUT / pack), DType::I32, &Device::Cpu)?,
                ),
                ("scales".to_string(), scales.to_dtype(DType::F16)?),
                (
                    "g_idx".to_string(),
                    Tensor::from_vec(g_idx, IN, &Device::Cpu)?,
                ),
            ]);
            let config = QuantizedConfig::GptqAwq {
                bits,
                group_size: Some(GROUP),
                checkpoint_format: None,
                is_awq: false,
            };
            let vb = ShardedSafeTensors::wrap(tensors, DType::F16, device.clone());
            let layer = super::gptq_linear(IN, OUT, &config, false, vb)?;
            for rows in [1, 7, 100] {
                let xs = Tensor::randn(0f32, 1f32, (1, rows, IN), &device)?.to_dtype(DType::F16)?;
                let run = || -> Result<Vec<u16>> {
                    let ys = layer
                        .forward_raw(&xs)?
                        .flatten_all()?
                        .to_vec1::<half::f16>()?;
                    Ok(ys.into_iter().map(half::f16::to_bits).collect())
                };
                let first = run()?;
                for repeat in 1..REPEATS {
                    assert!(first == run()?, "{bits} bits, {rows} rows, repeat {repeat}");
                }
            }
        }
        Ok(())
    }
}
