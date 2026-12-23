//! compressed-tensors `pack-quantized` int4 weights (symmetric, one scale to 32 values) held as GGUF Q4_0 blocks.
//!
//! Both store `code = q + 8` in four bits and mean `q * scale`, so only the order of the nibbles and the scale's 16-bit
//! format change: the values stay exact, and every device's Q4_0 kernels run them.

use std::sync::Arc;

use half::f16;
use inference_tensor::{DType, Device, Result, Tensor};
use rayon::prelude::*;

use crate::{GgufType, QuantMethod, Shard, ShardedVarBuilder};

/// The values one scale covers, in the checkpoint and in a Q4_0 block.
pub(crate) const GROUP_SIZE: usize = 32;
const VALUES_PER_WORD: usize = 8;
const WORDS_PER_GROUP: usize = GROUP_SIZE / VALUES_PER_WORD;
const BLOCK_BYTES: usize = size_of::<f16>() + GROUP_SIZE / 2;
// the packed bytes of a group whose weights are all zero
const ZERO_CODES: u8 = 0x88;
const WEIGHT: &str = "weight_packed";
const SCALE: &str = "weight_scale";

pub(crate) fn linear_b(
    in_dim: usize,
    out_dim: usize,
    bias: bool,
    hints: Shard,
    vb: ShardedVarBuilder,
) -> Result<Arc<dyn QuantMethod>> {
    if !vb.contains_tensor(WEIGHT) {
        return crate::make_dummy_or_error("packed_int4_linear", &vb, &[WEIGHT]);
    }
    let range = crate::shard_range(hints, &[out_dim, in_dim])?;
    let (bytes, dims) = blocks(in_dim, out_dim, hints, &vb)?;
    let bias = if bias {
        crate::uqff::checkpoint_bias(&vb, &[out_dim], range)?
    } else {
        None
    };
    crate::gguf_linear_b(GgufType::Q4_0, &dims, bytes, bias, vb.device())
}

/// The experts (one builder each) as one stack `[experts, out, in]`.
pub(crate) fn experts(
    in_dim: usize,
    out_dim: usize,
    builders: &[ShardedVarBuilder],
    device: &Device,
) -> Result<Arc<dyn QuantMethod>> {
    if builders.iter().all(|vb| !vb.contains_tensor(WEIGHT))
        && let Some(vb) = builders.first()
    {
        return crate::make_dummy_or_error("packed_int4_experts", vb, &[WEIGHT]);
    }
    let bytes = expert_blocks(in_dim, out_dim, builders)?;
    let dims = [builders.len(), out_dim, in_dim];
    crate::gguf_linear_b(GgufType::Q4_0, &dims, bytes, None, device)
}

/// The experts' Q4_0 blocks, one expert after another.
pub(crate) fn expert_blocks(
    in_dim: usize,
    out_dim: usize,
    builders: &[ShardedVarBuilder],
) -> Result<Vec<u8>> {
    let experts = builders
        .par_iter()
        .map(|vb| Ok(blocks(in_dim, out_dim, Shard::default(), vb)?.0))
        .collect::<Result<Vec<_>>>()?;
    Ok(experts.concat())
}

fn blocks(
    in_dim: usize,
    out_dim: usize,
    hints: Shard,
    vb: &ShardedVarBuilder,
) -> Result<(Vec<u8>, [usize; 2])> {
    let vb = vb.clone().set_device(Device::Cpu);
    let range = crate::shard_range(hints, &[out_dim, in_dim])?;
    let aligned = |n: usize| n.is_multiple_of(GROUP_SIZE);
    if !aligned(in_dim)
        || range.is_some_and(|(axis, start, len)| axis == 1 && !(aligned(start) && aligned(len)))
    {
        inference_tensor::bail!(
            "int4 weight `{}` of {in_dim} columns does not split into groups of {GROUP_SIZE}",
            vb.prefix()
        );
    }
    let packed = |unit| crate::uqff::packed_shard(range, 1, unit);
    let words = vb.get_with_hints_dtype(
        (out_dim, in_dim / VALUES_PER_WORD),
        WEIGHT,
        packed(VALUES_PER_WORD),
        DType::I32,
    )?;
    let scales = vb.get_with_hints_dtype(
        (out_dim, in_dim / GROUP_SIZE),
        SCALE,
        packed(GROUP_SIZE),
        DType::F32,
    )?;
    let (rows, row_words) = words.dims2()?;
    let bytes = q4_0_blocks(&words, &scales).map_err(|e| e.context(vb.prefix()))?;
    Ok((bytes, [rows, row_words * VALUES_PER_WORD]))
}

fn q4_0_blocks(words: &Tensor, scales: &Tensor) -> Result<Vec<u8>> {
    let words = words.flatten_all()?.to_vec1::<i32>()?;
    let scales = scales.flatten_all()?.to_vec1::<f32>()?;
    let mut out = Vec::with_capacity(scales.len() * BLOCK_BYTES);
    for (group, &scale) in words.as_chunks::<WORDS_PER_GROUP>().0.iter().zip(&scales) {
        let mut pairs = [0u8; GROUP_SIZE / 2];
        for (bytes, word) in pairs.as_chunks_mut().0.iter_mut().zip(group) {
            *bytes = word.to_le_bytes();
        }
        let stored = f16::from_f32(scale);
        if stored.to_f32() != scale && pairs.iter().any(|&codes| codes != ZERO_CODES) {
            inference_tensor::bail!("int4 weight scale {scale:e} is not exact in 16-bit floats");
        }
        out.extend(stored.to_le_bytes());
        out.extend(crate::gguf::split_nibble_pairs(&pairs));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const COLS: usize = 64;

    // every code in the first group, and scales at both ends of what the published files hold
    fn checkpoint(scales: [f32; 2]) -> Result<(Tensor, Tensor, Vec<f32>)> {
        let code = |i: usize| (i * 7 + i / 16) % 16;
        let words = (0..COLS / VALUES_PER_WORD)
            .map(|w| {
                (0..VALUES_PER_WORD).fold(0u32, |word, i| {
                    word | (code(w * VALUES_PER_WORD + i) as u32) << (4 * i)
                }) as i32
            })
            .collect::<Vec<_>>();
        let values = (0..COLS)
            .map(|i| (code(i) as f32 - 8.0) * scales[i / GROUP_SIZE])
            .collect();
        Ok((
            Tensor::from_vec(words, (1, COLS / VALUES_PER_WORD), &Device::Cpu)?,
            Tensor::from_vec(scales.to_vec(), (1, 2), &Device::Cpu)?,
            values,
        ))
    }

    #[test]
    fn blocks_hold_the_values_exactly() -> Result<()> {
        let bf16 = |x: f32| half::bf16::from_f32(x).to_f32();
        let (words, scales, values) = checkpoint([bf16(0.002_075), bf16(0.035_6)])?;
        let layer = crate::gguf_linear_b(
            GgufType::Q4_0,
            &[1, COLS],
            q4_0_blocks(&words, &scales)?,
            None,
            &Device::Cpu,
        )?;
        let read = layer.dequantize_w()?.to_dtype(DType::F32)?;
        assert_eq!(read.flatten_all()?.to_vec1::<f32>()?, values);
        Ok(())
    }

    #[test]
    fn a_scale_half_floats_cannot_hold_is_refused() -> Result<()> {
        let (words, scales, _) = checkpoint([0.01, 2f32.powi(-30)])?;
        assert!(q4_0_blocks(&words, &scales).is_err());
        let zeros = Tensor::full(-0x7777_7778i32, (1, COLS / VALUES_PER_WORD), &Device::Cpu)?;
        assert!(q4_0_blocks(&zeros, &scales).is_ok());
        Ok(())
    }
}
