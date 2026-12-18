//! GPTQ and AWQ checkpoints off CUDA: 4-bit weights in group order are repacked at load as GGUF Q4_1 blocks (`d * q + m`
//! with `d` the group's scale and `m = -scale * zero`) for the CPU's and Vulkan's kernels; act-order or other widths
//! load as the dense weight.

use std::sync::Arc;

use half::f16;
use inference_tensor::nn::Linear;
use inference_tensor::{DType, Device, Result, Tensor};

use crate::{
    GgufType, QuantMethod, QuantMethodConfig, QuantizedConfig, ShardedVarBuilder, UnquantLinear,
    has_missing_required_tensors, make_dummy_or_error,
};

// AutoAWQ packs a word's eight columns in this order: nibble i holds column AWQ_ORDER[i]
const AWQ_ORDER: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
const AWQ_BITS: usize = 4;
// the widths whose codes fill a word whole
const WORD_BITS: usize = 32;
const PACKED_BITS: [usize; 3] = [2, 4, 8];
// GGUF Q4_1: 32 values a block, an f16 scale and min, then 16 bytes holding values j and j + 16 in each byte's low and
// high nibble
const Q4_1_VALUES: usize = 32;
const Q4_1_BITS: usize = 4;
// the checkpoint format whose zero points are stored as they are (GPTQ's v1 stores them minus one)
const GPTQ_V2: &str = "gptq_v2";

/// A GPTQ or AWQ linear for a device without the CUDA kernels: Q4_1 blocks where the values fit them, else dense.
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
    let (bits, group_size, is_awq) = (*bits, *group_size, *is_awq);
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
    if !PACKED_BITS.contains(&bits) || (is_awq && bits != AWQ_BITS) {
        inference_tensor::bail!(
            "{}-bit {} runs on CUDA only",
            bits,
            if is_awq { "AWQ" } else { "GPTQ" }
        );
    }
    if group_size == 0 || !in_dim.is_multiple_of(group_size) {
        inference_tensor::bail!("a GPTQ group of {group_size} does not divide {in_dim} inputs");
    }
    let pack = WORD_BITS / bits;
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
        words("qweight", (in_dim, out_dim / pack))?
    } else {
        words("qweight", (in_dim / pack, out_dim))?
    };
    let qzeros = words("qzeros", (groups, out_dim / pack))?;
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
    // the code at nibble or field `slot` of a word
    let field = |word: u32, slot: usize| (word >> (bits * slot)) & mask;
    let awq_slot = |n: usize| {
        AWQ_ORDER
            .iter()
            .position(|&c| c == n % pack)
            .expect("AWQ_ORDER covers a word's columns")
    };
    let code = |k: usize, n: usize| -> u32 {
        if is_awq {
            field(qweight[k * (out_dim / pack) + n / pack], awq_slot(n))
        } else {
            field(qweight[(k / pack) * out_dim + n], k % pack)
        }
    };
    let stored_plus = u32::from(!is_awq && checkpoint_format.as_deref() != Some(GPTQ_V2));
    let zero = |g: usize, n: usize| -> u32 {
        let word = qzeros[g * (out_dim / pack) + n / pack];
        let slot = if is_awq { awq_slot(n) } else { n % pack };
        field(word, slot) + stored_plus
    };
    let scale = |g: usize, n: usize| scales[g * out_dim + n];

    let in_order = group_of
        .iter()
        .enumerate()
        .all(|(k, &g)| g == k / group_size);
    let device = vb.device();
    if bits == Q4_1_BITS && in_order && group_size.is_multiple_of(Q4_1_VALUES) {
        let blocks = in_dim / Q4_1_VALUES;
        let mut bytes = Vec::with_capacity(out_dim * blocks * (4 + Q4_1_VALUES / 2));
        for n in 0..out_dim {
            for b in 0..blocks {
                let k0 = b * Q4_1_VALUES;
                let g = k0 / group_size;
                let (d, z) = (scale(g, n), zero(g, n));
                bytes.extend_from_slice(&f16::from_f32(d).to_le_bytes());
                bytes.extend_from_slice(&f16::from_f32(-d * z as f32).to_le_bytes());
                for j in 0..Q4_1_VALUES / 2 {
                    let (lo, hi) = (code(k0 + j, n), code(k0 + j + Q4_1_VALUES / 2, n));
                    bytes.push((lo | (hi << 4)) as u8);
                }
            }
        }
        return crate::gguf_linear_b(GgufType::Q4_1, &[out_dim, in_dim], bytes, bias, device);
    }
    let mut weight = vec![0f32; out_dim * in_dim];
    for n in 0..out_dim {
        for (k, &g) in group_of.iter().enumerate() {
            weight[n * in_dim + k] = (code(k, n) as f32 - zero(g, n) as f32) * scale(g, n);
        }
    }
    let weight = Tensor::from_vec(weight, (out_dim, in_dim), device)?.to_dtype(vb.dtype())?;
    Ok(Arc::new(UnquantLinear::new(
        QuantMethodConfig::Unquantized(Linear::new(weight, bias)),
    )?))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    const OUT: usize = 16;
    const IN: usize = 128;
    const GROUP: usize = 32;

    struct Case {
        bits: usize,
        awq: bool,
        // g_idx a permutation of the in-order groups (act-order)
        shuffled: bool,
        v2: bool,
    }

    fn code(k: usize, n: usize, bits: usize) -> u32 {
        ((k * 7 + n * 13 + k * n) % (1 << bits)) as u32
    }

    // 1 to the top code: v1 stores one less, v2 and AWQ as is
    fn zero(g: usize, n: usize, bits: usize) -> u32 {
        ((g * 5 + n * 3) % ((1 << bits) - 1)) as u32 + 1
    }

    fn scale(g: usize, n: usize) -> f32 {
        f16::from_f32(0.004 + (g * OUT + n) as f32 * 1e-4).to_f32()
    }

    // the checkpoint's tensors and the dense weight they hold
    fn checkpoint(case: &Case) -> (HashMap<String, Tensor>, Vec<f32>) {
        let (bits, pack, groups) = (case.bits, WORD_BITS / case.bits, IN / GROUP);
        let group_of = |k: usize| {
            if case.shuffled {
                (k * 3 + 1) % groups
            } else {
                k / GROUP
            }
        };
        let slot = |n: usize| {
            if case.awq {
                AWQ_ORDER.iter().position(|&c| c == n % pack).unwrap()
            } else {
                n % pack
            }
        };
        let stored_zero = |g: usize, n: usize| zero(g, n, bits) - u32::from(!case.awq && !case.v2);
        let word = |vals: &mut dyn Iterator<Item = (usize, u32)>| -> i32 {
            vals.fold(0u32, |w, (s, v)| w | (v << (bits * s))) as i32
        };
        let qweight: Vec<i32> = if case.awq {
            (0..IN)
                .flat_map(|k| {
                    (0..OUT / pack).map(move |c| {
                        word(
                            &mut (0..pack)
                                .map(|j| (slot(c * pack + j), code(k, c * pack + j, bits))),
                        )
                    })
                })
                .collect()
        } else {
            (0..IN / pack)
                .flat_map(|r| {
                    (0..OUT).map(move |n| {
                        word(&mut (0..pack).map(|i| (i, code(r * pack + i, n, bits))))
                    })
                })
                .collect()
        };
        let qw_dims = if case.awq {
            (IN, OUT / pack)
        } else {
            (IN / pack, OUT)
        };
        let qzeros: Vec<i32> = (0..groups)
            .flat_map(|g| {
                (0..OUT / pack).map(move |c| {
                    word(&mut (0..pack).map(|j| (slot(c * pack + j), stored_zero(g, c * pack + j))))
                })
            })
            .collect();
        let scales: Vec<f16> = (0..groups * OUT)
            .map(|i| f16::from_f32(scale(i / OUT, i % OUT)))
            .collect();
        let mut tensors = HashMap::from([
            (
                "l.qweight".to_string(),
                Tensor::from_vec(qweight, qw_dims, &Device::Cpu).unwrap(),
            ),
            (
                "l.qzeros".to_string(),
                Tensor::from_vec(qzeros, (groups, OUT / pack), &Device::Cpu).unwrap(),
            ),
            (
                "l.scales".to_string(),
                Tensor::from_vec(scales, (groups, OUT), &Device::Cpu).unwrap(),
            ),
        ]);
        if !case.awq {
            let g_idx: Vec<i32> = (0..IN).map(|k| group_of(k) as i32).collect();
            tensors.insert(
                "l.g_idx".to_string(),
                Tensor::from_vec(g_idx, IN, &Device::Cpu).unwrap(),
            );
        }
        let mut dense = vec![0f32; OUT * IN];
        for n in 0..OUT {
            for k in 0..IN {
                let g = group_of(k);
                dense[n * IN + k] =
                    (code(k, n, bits) as f32 - zero(g, n, bits) as f32) * scale(g, n);
            }
        }
        (tensors, dense)
    }

    // each layout loads to its dense weight off CUDA: exactly where it is dense, to Q4_1's f16 min where it is blocks
    #[test]
    fn gptq_and_awq_load_off_cuda_as_their_weights() -> Result<()> {
        // Q4_1's min, -scale * zero (up to ~0.27 here), rounded to f16: half its ulp, under 1% of a 4-bit step
        const Q4_1_TOLERANCE: f32 = 1.3e-4;
        let cases = [
            (
                Case {
                    bits: 4,
                    awq: false,
                    shuffled: false,
                    v2: false,
                },
                "gguf",
                Q4_1_TOLERANCE,
            ),
            (
                Case {
                    bits: 4,
                    awq: false,
                    shuffled: false,
                    v2: true,
                },
                "gguf",
                Q4_1_TOLERANCE,
            ),
            (
                Case {
                    bits: 4,
                    awq: true,
                    shuffled: false,
                    v2: false,
                },
                "gguf",
                Q4_1_TOLERANCE,
            ),
            (
                Case {
                    bits: 4,
                    awq: false,
                    shuffled: true,
                    v2: false,
                },
                "unquant-linear",
                0.0,
            ),
            (
                Case {
                    bits: 8,
                    awq: false,
                    shuffled: false,
                    v2: false,
                },
                "unquant-linear",
                0.0,
            ),
            (
                Case {
                    bits: 2,
                    awq: false,
                    shuffled: false,
                    v2: false,
                },
                "unquant-linear",
                0.0,
            ),
        ];
        for (case, kept_as, tolerance) in cases {
            let (tensors, dense) = checkpoint(&case);
            let vb = crate::ShardedSafeTensors::wrap(tensors, DType::F32, Device::Cpu).pp("l");
            let config = QuantizedConfig::GptqAwq {
                bits: case.bits,
                group_size: GROUP,
                checkpoint_format: case.v2.then(|| GPTQ_V2.to_string()),
                is_awq: case.awq,
            };
            let layer = gptq_linear(IN, OUT, &config, false, vb)?;
            let label = format!(
                "{}-bit, awq {}, act-order {}, v2 {}",
                case.bits, case.awq, case.shuffled, case.v2
            );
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
}
