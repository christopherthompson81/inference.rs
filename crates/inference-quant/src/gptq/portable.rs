//! GPTQ and AWQ checkpoints Marlin does not run (`gptq_cuda.rs`), repacked at load for the GGUF kernels of every device.
//! In group order, up to 4 bits are Q4_1 blocks (`d * q + m` with `d` the group's scale and `m = -scale * zero`) and 8
//! symmetric bits Q8_0 blocks; act-order and 8 bits with zero points load as the dense weight.

use std::sync::Arc;

use half::f16;
use inference_tensor::nn::Linear;
use inference_tensor::{DType, Device, Result, Tensor};
use rayon::prelude::*;

use crate::{
    GgufType, QuantMethod, QuantMethodConfig, QuantizedConfig, ShardedVarBuilder, UnquantLinear,
    has_missing_required_tensors, make_dummy_or_error,
};

// AutoAWQ packs a word's eight columns in this order: nibble i holds column AWQ_ORDER[i]
pub(super) const AWQ_ORDER: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
const AWQ_BITS: usize = 4;
const WORD_BITS: usize = 32;
const GPTQ_BITS: [usize; 4] = [2, 3, 4, 8];
// GGUF Q4_1 has an f16 scale and min, then 16 bytes holding values j and j + 16 in each byte's low and high nibble;
// Q8_0 an f16 scale and signed bytes
const BLOCK_VALUES: usize = 32;
const Q4_1_BITS: usize = 4;
const Q4_1_BYTES: usize = 4 + BLOCK_VALUES / 2;
const Q8_0_BYTES: usize = 2 + BLOCK_VALUES;
const Q8_0_ZERO: u32 = 128;
// the checkpoint format whose zero points are stored as they are (GPTQ's v1 stores them minus one)
pub(super) const GPTQ_V2: &str = "gptq_v2";

/// A GPTQ or AWQ linear as GGUF blocks where the values fit them, else dense.
pub(crate) fn gptq_linear(
    in_dim: usize,
    out_dim: usize,
    config: &QuantizedConfig,
    bias: bool,
    vb: ShardedVarBuilder,
) -> Result<Arc<dyn QuantMethod>> {
    let QuantizedConfig::GptqAwq {
        bits,
        group_size,
        checkpoint_format,
        is_awq,
    } = config
    else {
        inference_tensor::bail!("Unexpected quantization config.")
    };
    let (bits, is_awq) = (*bits, *is_awq);
    let group_size = group_size.unwrap_or(in_dim);
    if vb.contains_tensor("weight") {
        return crate::linear_b(in_dim, out_dim, bias, &None, vb);
    }
    let mut required = vec!["qweight", "qzeros", "scales"];
    if !is_awq {
        required.push("g_idx");
    }
    if has_missing_required_tensors(&vb, &required) {
        return make_dummy_or_error("gptq_awq_linear", &vb, &required);
    }
    let (kind, supported) = match is_awq {
        true => ("AWQ", [AWQ_BITS].as_slice()),
        false => ("GPTQ", GPTQ_BITS.as_slice()),
    };
    if !supported.contains(&bits) {
        inference_tensor::bail!("{bits}-bit {kind} is not supported, only {supported:?} bits are");
    }
    if group_size == 0 || !in_dim.is_multiple_of(group_size) {
        inference_tensor::bail!("a GPTQ group of {group_size} does not divide {in_dim} inputs");
    }
    // a row's or column's codes run on through its words, a 3-bit one across two
    let packed = |values: usize| values * bits / WORD_BITS;
    let groups = in_dim / group_size;
    let host = |t: Tensor| t.to_device(&Device::Cpu);
    let words = |name: &str, dims: (usize, usize)| -> Result<Vec<u32>> {
        let t = vb.get_with_hints_dtype(dims, name, Default::default(), DType::I32)?;
        Ok(host(t)?
            .flatten_all()?
            .to_vec1::<i32>()?
            .into_iter()
            .map(|w| w as u32)
            .collect())
    };
    let qweight = if is_awq {
        words("qweight", (in_dim, packed(out_dim)))?
    } else {
        words("qweight", (packed(in_dim), out_dim))?
    };
    let qzeros = words("qzeros", (groups, packed(out_dim)))?;
    let scales = host(vb.get_with_hints_dtype(
        (groups, out_dim),
        "scales",
        Default::default(),
        DType::F16,
    )?)?
    .to_dtype(DType::F32)?
    .flatten_all()?
    .to_vec1::<f32>()?;
    let group_of: Vec<usize> = if is_awq {
        (0..in_dim).map(|k| k / group_size).collect()
    } else {
        let g_idx = vb.get_with_hints_dtype((in_dim,), "g_idx", Default::default(), DType::I32)?;
        host(g_idx)?
            .to_vec1::<i32>()?
            .into_iter()
            .map(|g| usize::try_from(g).unwrap_or(usize::MAX))
            .collect()
    };
    if group_of.iter().any(|&g| g >= groups) {
        inference_tensor::bail!("a GPTQ g_idx names a group past its {groups}");
    }
    let bias = if bias && vb.contains_tensor("bias") {
        Some(vb.get((out_dim,), "bias")?)
    } else {
        None
    };

    let mask = (1u32 << bits) - 1;
    // code `i` of the words `word` gives
    let field = |i: usize, word: &dyn Fn(usize) -> u32| {
        let (at, shift) = (i * bits / WORD_BITS, i * bits % WORD_BITS);
        let low = word(at) >> shift;
        let split = shift + bits > WORD_BITS;
        (if split {
            low | (word(at + 1) << (WORD_BITS - shift))
        } else {
            low
        }) & mask
    };
    let awq_slot = |n: usize| {
        let pack = AWQ_ORDER.len();
        n / pack * pack
            + AWQ_ORDER
                .iter()
                .position(|&c| c == n % pack)
                .expect("AWQ_ORDER covers a word's columns")
    };
    let code = |k: usize, n: usize| -> u32 {
        if is_awq {
            field(awq_slot(n), &|w| qweight[k * packed(out_dim) + w])
        } else {
            field(k, &|w| qweight[w * out_dim + n])
        }
    };
    let stored_plus = u32::from(!is_awq && checkpoint_format.as_deref() != Some(GPTQ_V2));
    let zero = |g: usize, n: usize| -> u32 {
        let slot = if is_awq { awq_slot(n) } else { n };
        field(slot, &|w| qzeros[g * packed(out_dim) + w]) + stored_plus
    };
    let scale = |g: usize, n: usize| scales[g * out_dim + n];

    let in_order = group_of
        .iter()
        .enumerate()
        .all(|(k, &g)| g == k / group_size);
    let device = vb.device();
    if in_order && group_size.is_multiple_of(BLOCK_VALUES) {
        let blocks =
            |ty: GgufType, block_bytes: usize, fill: &(dyn Fn(usize, usize, &mut [u8]) + Sync)| {
                let mut bytes = vec![0u8; out_dim * in_dim / BLOCK_VALUES * block_bytes];
                bytes
                    .par_chunks_mut(in_dim / BLOCK_VALUES * block_bytes)
                    .enumerate()
                    .for_each(|(n, row)| {
                        for (b, block) in row.chunks_mut(block_bytes).enumerate() {
                            fill(n, b * BLOCK_VALUES, block);
                        }
                    });
                crate::gguf_linear_b(ty, &[out_dim, in_dim], bytes, bias.clone(), device)
            };
        if bits <= Q4_1_BITS {
            return blocks(GgufType::Q4_1, Q4_1_BYTES, &|n, k0, block| {
                let (d, z) = (scale(k0 / group_size, n), zero(k0 / group_size, n));
                block[..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
                block[2..4].copy_from_slice(&f16::from_f32(-d * z as f32).to_le_bytes());
                for (j, byte) in block[4..].iter_mut().enumerate() {
                    *byte = (code(k0 + j, n) | (code(k0 + j + BLOCK_VALUES / 2, n) << 4)) as u8;
                }
            });
        }
        if (0..groups).all(|g| (0..out_dim).all(|n| zero(g, n) == Q8_0_ZERO)) {
            return blocks(GgufType::Q8_0, Q8_0_BYTES, &|n, k0, block| {
                let d = scale(k0 / group_size, n);
                block[..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
                for (j, byte) in block[2..].iter_mut().enumerate() {
                    *byte = (code(k0 + j, n) as u8).wrapping_sub(Q8_0_ZERO as u8);
                }
            });
        }
    }
    let mut weight = vec![0f32; out_dim * in_dim];
    weight
        .par_chunks_mut(in_dim)
        .enumerate()
        .for_each(|(n, row)| {
            for (k, (w, &g)) in row.iter_mut().zip(&group_of).enumerate() {
                *w = (code(k, n) as f32 - zero(g, n) as f32) * scale(g, n);
            }
        });
    let weight = Tensor::from_vec(weight, (out_dim, in_dim), device)?.to_dtype(vb.dtype())?;
    Ok(Arc::new(UnquantLinear::new(
        QuantMethodConfig::Unquantized(Linear::new(weight, bias)),
    )?))
}

#[cfg(test)]
pub(super) mod tests {
    use std::collections::HashMap;

    use super::*;

    #[derive(Clone, Copy, Debug)]
    pub struct Case {
        pub inputs: usize,
        pub outputs: usize,
        pub group: usize,
        pub bits: usize,
        pub awq: bool,
        // every zero point the middle code
        pub symmetric: bool,
        // g_idx a permutation of the in-order groups (act-order)
        pub shuffled: bool,
        pub v2: bool,
    }

    pub const CASE: Case = Case {
        inputs: 128,
        outputs: 32,
        group: 32,
        bits: 4,
        awq: false,
        symmetric: false,
        shuffled: false,
        v2: false,
    };

    fn code(k: usize, n: usize, bits: usize) -> u32 {
        ((k * 7 + n * 13 + k * n) % (1 << bits)) as u32
    }

    // 1 to the top code: v1 stores one less, v2 and AWQ as is
    fn zero(g: usize, n: usize, bits: usize) -> u32 {
        ((g * 5 + n * 3) % ((1 << bits) - 1)) as u32 + 1
    }

    fn scale(g: usize, n: usize) -> f32 {
        f16::from_f32(0.004 + ((g * 16 + n) % 64) as f32 * 1e-4).to_f32()
    }

    // the checkpoint's tensors and the dense weight they hold
    pub fn checkpoint(case: &Case) -> (HashMap<String, Tensor>, Vec<f32>) {
        let (inputs, outputs, group, bits) = (case.inputs, case.outputs, case.group, case.bits);
        let groups = inputs / group;
        let zero = |g: usize, n: usize| {
            if case.symmetric {
                1 << (bits - 1)
            } else {
                zero(g, n, bits)
            }
        };
        let group_of = |k: usize| {
            if case.shuffled {
                (k * 3 + 1) % groups
            } else {
                k / group
            }
        };
        let stored_zero = |g: usize, n: usize| zero(g, n) - u32::from(!case.awq && !case.v2);
        // `count` codes one after another, a word's columns in AWQ's order
        let packed = |count: usize, code: &dyn Fn(usize) -> u32| -> Vec<i32> {
            let mut words = vec![0u32; count * bits / WORD_BITS];
            for i in 0..count {
                let from = if case.awq {
                    i / 8 * 8 + AWQ_ORDER[i % 8]
                } else {
                    i
                };
                for bit in (0..bits).filter(|bit| code(from) >> bit & 1 == 1) {
                    let at = i * bits + bit;
                    words[at / WORD_BITS] |= 1 << (at % WORD_BITS);
                }
            }
            words.into_iter().map(|w| w as i32).collect()
        };
        let words = |count: usize| count * bits / WORD_BITS;
        let qweight = if case.awq {
            let rows = (0..inputs).flat_map(|k| packed(outputs, &|n| code(k, n, bits)));
            Tensor::from_vec(rows.collect(), (inputs, words(outputs)), &Device::Cpu)
        } else {
            let columns = (0..outputs).flat_map(|n| packed(inputs, &|k| code(k, n, bits)));
            Tensor::from_vec(columns.collect(), (outputs, words(inputs)), &Device::Cpu)
                .and_then(|t| t.t()?.contiguous())
        };
        let qzeros: Vec<i32> = (0..groups)
            .flat_map(|g| packed(outputs, &|n| stored_zero(g, n)))
            .collect();
        let scales: Vec<f16> = (0..groups * outputs)
            .map(|i| f16::from_f32(scale(i / outputs, i % outputs)))
            .collect();
        let mut tensors = HashMap::from([
            ("l.qweight".to_string(), qweight.unwrap()),
            (
                "l.qzeros".to_string(),
                Tensor::from_vec(qzeros, (groups, words(outputs)), &Device::Cpu).unwrap(),
            ),
            (
                "l.scales".to_string(),
                Tensor::from_vec(scales, (groups, outputs), &Device::Cpu).unwrap(),
            ),
        ]);
        if !case.awq {
            let g_idx: Vec<i32> = (0..inputs).map(|k| group_of(k) as i32).collect();
            tensors.insert(
                "l.g_idx".to_string(),
                Tensor::from_vec(g_idx, inputs, &Device::Cpu).unwrap(),
            );
        }
        let mut dense = vec![0f32; outputs * inputs];
        for n in 0..outputs {
            for k in 0..inputs {
                let g = group_of(k);
                dense[n * inputs + k] = (code(k, n, bits) as f32 - zero(g, n) as f32) * scale(g, n);
            }
        }
        (tensors, dense)
    }

    // each layout loads to its dense weight: exactly, but for Q4_1's f16 min
    #[test]
    fn gptq_and_awq_load_as_their_weights() -> Result<()> {
        // Q4_1's min, -scale * zero (up to ~0.27 here), rounded to f16: half its ulp, under 1% of a 4-bit step
        const Q4_1_TOLERANCE: f32 = 1.3e-4;
        // its products (up to ~1.4) come back as f16
        const Q8_0_TOLERANCE: f32 = 5e-4;
        let with = |change: fn(&mut Case)| {
            let mut case = CASE;
            change(&mut case);
            case
        };
        let cases = [
            (CASE, "gguf", Q4_1_TOLERANCE),
            (with(|c| c.v2 = true), "gguf", Q4_1_TOLERANCE),
            (with(|c| c.awq = true), "gguf", Q4_1_TOLERANCE),
            (with(|c| c.bits = 2), "gguf", Q4_1_TOLERANCE),
            (with(|c| c.bits = 3), "gguf", Q4_1_TOLERANCE),
            (
                with(|c| (c.bits, c.symmetric) = (8, true)),
                "gguf",
                Q8_0_TOLERANCE,
            ),
            (with(|c| c.bits = 8), "unquant-linear", 0.0),
            (with(|c| c.shuffled = true), "unquant-linear", 0.0),
            (
                with(|c| (c.bits, c.shuffled) = (3, true)),
                "unquant-linear",
                0.0,
            ),
        ];
        for (case, kept_as, tolerance) in cases {
            let (tensors, dense) = checkpoint(&case);
            let vb = crate::ShardedSafeTensors::wrap(tensors, DType::F32, Device::Cpu).pp("l");
            let config = QuantizedConfig::GptqAwq {
                bits: case.bits,
                group_size: Some(case.group),
                checkpoint_format: case.v2.then(|| GPTQ_V2.to_string()),
                is_awq: case.awq,
            };
            let layer = gptq_linear(case.inputs, case.outputs, &config, false, vb)?;
            let label = format!("{case:?}");
            assert_eq!(layer.name(), kept_as, "{label}");
            let got = layer
                .dequantize_w()?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let error = got
                .iter()
                .zip(&dense)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(error <= tolerance, "{label}: max error {error}");
        }
        Ok(())
    }
    #[test]
    fn widths_nobody_packs_are_refused() {
        for (bits, awq) in [(5, false), (8, true)] {
            let (tensors, _) = checkpoint(&Case { awq, ..CASE });
            let vb = crate::ShardedSafeTensors::wrap(tensors, DType::F32, Device::Cpu).pp("l");
            let config = QuantizedConfig::GptqAwq {
                bits,
                group_size: Some(CASE.group),
                checkpoint_format: None,
                is_awq: awq,
            };
            let error = gptq_linear(CASE.inputs, CASE.outputs, &config, false, vb).unwrap_err();
            assert!(error.to_string().contains("is not supported"), "{error}");
        }
    }
}
