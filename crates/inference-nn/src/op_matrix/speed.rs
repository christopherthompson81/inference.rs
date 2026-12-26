//! The speed column (`inference_tensor::op_matrix::speed`) over the layers models build, at real widths: dense and
//! GGUF linears at decode, verify and prompt rows, Qwen4-sized expert stacks, attention over long contexts and in the
//! shapes eager attention takes (sinks, softcap, wide bidirectional heads), and the norm and softmax a step runs. On
//! request: `--run-ignored only`, the table in the test's output.

use std::sync::Arc;

use inference_quant::requantize::{Quantizer, quantize_matrix};
use inference_quant::{
    BnbDType, BnbLinear, BnbQuantParams, BnbQuantType, GgufType, IsqType, QuantMethod,
    QuantMethodConfig, gguf_linear,
};
use inference_tensor::op_matrix::speed::{SpeedCase, matches_filter, peaks, report, speed_sweep};
use inference_tensor::op_matrix::{FLOATS, spread};
use inference_tensor::quantized::{GgmlDType, QTensor};
use inference_tensor::{DType, Device, Result, Tensor};

use super::loaders::{isq, unquantized};
use super::{ExpertShape, MULTI_ROW_DECODE, expert_gguf, experts};
use crate::attention::{AttentionMask, FlashParams, Sdpa, SdpaParams};
use crate::layers::{CausalMaskConfig, CausalMasker};

// a 4096-wide projection (a dense 8B's attention), at decode, a verify step and a prompt chunk
const OUT: usize = 4096;
const COLS: usize = 4096;
const ROWS: [usize; 3] = [1, 8, 512];
// the types Vulkan reads and this engine writes, which every GPU backend should run near its bound, and the float types
// GGUFs keep small or sensitive linears in
const LINEAR_TYPES: [GgufType; 46] = [
    GgufType::F32,
    GgufType::F16,
    GgufType::BF16,
    GgufType::Q8_0,
    GgufType::Q8_1,
    GgufType::Q5_0,
    GgufType::Q4_0,
    GgufType::Q4_1,
    GgufType::Q5_1,
    GgufType::Q2K,
    GgufType::Q3K,
    GgufType::Q4K,
    GgufType::Q5K,
    GgufType::Q6K,
    GgufType::Q8K,
    GgufType::Iq4Xs,
    GgufType::Iq4Nl,
    GgufType::Iq4Ks,
    GgufType::Iq3S,
    GgufType::Iq2Xxs,
    GgufType::Iq2Xs,
    GgufType::Iq2S,
    GgufType::Iq3Xxs,
    GgufType::Iq1S,
    GgufType::Iq1M,
    GgufType::Iq2K,
    GgufType::Iq3K,
    GgufType::Iq4K,
    GgufType::Iq2Ks,
    GgufType::Iq3Ks,
    GgufType::Iq4Kss,
    GgufType::Iq2Kl,
    GgufType::Iq1Kt,
    GgufType::Iq2Kt,
    GgufType::Iq3Kt,
    GgufType::Iq4Kt,
    GgufType::Iq5K,
    GgufType::Iq6K,
    GgufType::Iq5Ks,
    GgufType::Tq1_0,
    GgufType::Tq2_0,
    GgufType::Ptq1_0,
    GgufType::Q1_0,
    GgufType::Q2_0,
    GgufType::Mxfp4,
    GgufType::Nvfp4,
];
// weights a linear dequantizes each forward (ISQ types, bitsandbytes NF4), with their stored bits a value
const DEQUANTIZED_TYPES: [(IsqType, f64); 3] = [
    (IsqType::F8E4M3, 8.0),
    (IsqType::HQQ8, 8.0),
    (IsqType::HQQ4, 4.0),
];
const BNB_BLOCK: usize = 64;
const NF4_BITS: f64 = 4.0;
// Qwen4-35B-A3B's routed experts, at decode, a verify step and a prompt chunk
const QWEN4_EXPERTS: ExpertShape = ExpertShape {
    experts: 256,
    top_k: 8,
    hidden: 2048,
    intermediate: 512,
};
const TOKENS: [usize; 3] = [1, 8, 512];
const ROUTE_WEIGHT: f32 = 0.125;
const EXPERT_TYPES: [GgufType; 8] = [
    GgufType::Q4K,
    GgufType::Q5K,
    GgufType::Q6K,
    GgufType::Q8_0,
    GgufType::Iq4Xs,
    GgufType::Iq4Ks,
    GgufType::Mxfp4,
    GgufType::Nvfp4,
];
// (head size, query heads, kv heads): Qwen4's full attention, a dense 8B's, and Gemma 4's full
const HEADS: [(usize, usize, usize); 3] = [(256, 16, 2), (128, 32, 8), (512, 16, 1)];
const DECODE_CONTEXTS: [usize; 2] = [4096, 32768];
const PROMPT: usize = 2048;
// the shapes eager attention takes: gpt-oss's sinks, Gemma 2's softcap (its value), encoders' wide heads
const SINKS_HEADS: (usize, usize, usize) = (64, 64, 8);
const SOFTCAP_HEADS: (usize, usize, usize) = (256, 16, 8);
const GEMMA2_SOFTCAP: f32 = 50.0;
// Gemma 3's sliding layers
const WINDOW_HEADS: (usize, usize, usize) = (256, 16, 8);
const GEMMA3_WINDOW: usize = 1024;
const BIDIRECTIONAL_HEADS: [(usize, usize, usize); 2] = [(256, 16, 16), (512, 8, 8)];
const EAGER_DECODE_CONTEXT: usize = 4096;
// a prompt chunk's rows of a 2048-wide model, and one step's logits over Qwen4's vocabulary
const NORM_ROWS: usize = 512;
const NORM_WIDTH: usize = 2048;
const LOGIT_ROWS: usize = 8;
const VOCAB: usize = 248_320;
const RMS_EPS: f32 = 1e-6;
const WEIGHT_SEED: u64 = 51;
const ACTIVATION_SEED: u64 = 52;
// a few superblocks, enough to run each type's quantizer
const CHECK_ROWS: usize = 2;
const CHECK_COLS: usize = 512;

// byte and multiply-add counts, far under 2^52
#[allow(clippy::cast_precision_loss)]
fn count(n: usize) -> f64 {
    n as f64
}

fn bytes_of(dtype: DType) -> f64 {
    count(dtype.size_in_bytes())
}

fn blocks(ty: GgufType, rows: usize, cols: usize, seed: u64) -> Result<Vec<u8>> {
    let values = spread(rows * cols, seed);
    // `quantize_matrix` leaves out the types ik_llama.cpp keeps for activations
    let activation_type = match ty {
        GgufType::Q8_1 => Some(GgmlDType::Q8_1),
        GgufType::Q8K => Some(GgmlDType::Q8K),
        _ => None,
    };
    if let Some(dtype) = activation_type {
        let values = Tensor::from_vec(values, (rows, cols), &Device::Cpu)?;
        return Ok(QTensor::quantize(&values, dtype)?.data()?.into_owned());
    }
    let imatrix = vec![1.0f32; cols];
    quantize_matrix(
        ty,
        cols,
        &values,
        Some(&imatrix),
        rows,
        Quantizer::default(),
    )
}

fn activations(shape: &[usize], dtype: DType, device: &Device) -> Result<Tensor> {
    let n = shape.iter().product();
    Tensor::from_vec(spread(n, ACTIVATION_SEED), shape, device)?.to_dtype(dtype)
}

fn dense_cases() -> Vec<SpeedCase> {
    let mut cases = Vec::new();
    for &dtype in FLOATS {
        for rows in ROWS {
            let macs = count(rows * OUT * COLS);
            let bytes = count(OUT * COLS + rows * (OUT + COLS)) * bytes_of(dtype);
            let name = format!("dense_{rows}_rows");
            cases.push(SpeedCase::new(name, dtype, macs, bytes, move |device| {
                let w = activations(&[OUT, COLS], dtype, device)?;
                let x = activations(&[1, rows, COLS], dtype, device)?;
                Ok(Box::new(move || x.broadcast_matmul(&w.t()?)))
            }));
        }
    }
    cases
}

fn quantized_cases() -> Vec<SpeedCase> {
    let mut cases = Vec::new();
    for ty in LINEAR_TYPES {
        let any_match = ROWS
            .iter()
            .any(|rows| matches_filter(&format!("{ty:?}_{rows}_rows").to_lowercase()));
        if !any_match {
            continue;
        }
        let bytes = Arc::new(
            blocks(ty, OUT, COLS, WEIGHT_SEED).unwrap_or_else(|e| panic!("{ty:?} blocks: {e}")),
        );
        for &dtype in FLOATS {
            for rows in ROWS {
                let name = format!("{ty:?}_{rows}_rows").to_lowercase();
                if !matches_filter(&name) {
                    continue;
                }
                let macs = count(rows * OUT * COLS);
                let moved = count(bytes.len()) + count(rows * (OUT + COLS)) * bytes_of(dtype);
                let bytes = bytes.clone();
                cases.push(SpeedCase::new(name, dtype, macs, moved, move |device| {
                    let layer =
                        gguf_linear(ty, &[OUT, COLS], bytes.to_vec(), device, MULTI_ROW_DECODE)?;
                    let x = activations(&[1, rows, COLS], dtype, device)?;
                    Ok(Box::new(move || layer.forward(&x)))
                }));
            }
        }
    }
    cases
}

fn bnb_nf4(device: &Device) -> Result<Arc<dyn QuantMethod>> {
    let n = OUT * COLS;
    let mut state = WEIGHT_SEED | 1;
    let bytes: Vec<u8> = (0..n / 2)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state.to_le_bytes()[0]
        })
        .collect();
    let absmax = spread(n / BNB_BLOCK, WEIGHT_SEED)
        .iter()
        .map(|v| v.abs() + 0.5)
        .collect();
    let code: Vec<f32> = (0u8..16).map(|i| f32::from(i) / 7.5 - 1.0).collect();
    let params = BnbQuantParams {
        absmax: Tensor::from_vec(absmax, n / BNB_BLOCK, device)?,
        code: Tensor::from_vec(code, 16, device)?,
        blocksize: BNB_BLOCK,
        shape: Some((OUT, COLS).into()),
        nested: None,
        offset: None,
        dtype: BnbDType::F32,
    };
    Ok(Arc::new(<BnbLinear as QuantMethod>::new(
        QuantMethodConfig::Bnb {
            weight: Tensor::from_vec(bytes, (n / 2, 1), device)?,
            bias: None,
            params,
            quant_ty: BnbQuantType::Nf4,
        },
    )?))
}

fn dequantized_cases() -> Vec<SpeedCase> {
    let mut cases = Vec::new();
    let types = DEQUANTIZED_TYPES.iter().map(|&(ty, bits)| (Some(ty), bits));
    for (ty, bits) in types.chain([(None, NF4_BITS)]) {
        let name = ty.map_or("bnb_nf4".to_string(), |ty| {
            format!("isq_{ty:?}").to_lowercase()
        });
        for &dtype in FLOATS {
            for rows in ROWS {
                let macs = count(rows * OUT * COLS);
                let moved =
                    count(OUT * COLS) * bits / 8.0 + count(rows * (OUT + COLS)) * bytes_of(dtype);
                cases.push(SpeedCase::new(
                    format!("{name}_{rows}_rows"),
                    dtype,
                    macs,
                    moved,
                    move |device| {
                        let layer = match ty {
                            Some(ty) => {
                                let weight = Tensor::from_vec(
                                    spread(OUT * COLS, WEIGHT_SEED),
                                    (OUT, COLS),
                                    device,
                                )?;
                                isq(unquantized(weight)?, ty, device)?
                            }
                            None => bnb_nf4(device)?,
                        };
                        let x = activations(&[1, rows, COLS], dtype, device)?;
                        Ok(Box::new(move || layer.forward(&x)))
                    },
                ));
            }
        }
    }
    cases
}

// one expert's three stacks quantized, then repeated for every expert: the kernels' time does not depend on the values
fn repeated_stacks(ty: GgufType, shape: &ExpertShape) -> Result<(Vec<Vec<u8>>, usize)> {
    let mut stacks = Vec::new();
    let mut expert_bytes = 0;
    for (i, &(_, _, rows, cols)) in shape.stacks().iter().enumerate() {
        let one = blocks(ty, rows, cols, WEIGHT_SEED + i as u64)?;
        expert_bytes += one.len();
        stacks.push(one.repeat(shape.experts));
    }
    Ok((stacks, expert_bytes))
}

fn expert_cases() -> Vec<SpeedCase> {
    let shape = QWEN4_EXPERTS;
    let mut cases = Vec::new();
    for ty in EXPERT_TYPES {
        let any_match = TOKENS.iter().any(|tokens| {
            matches_filter(&format!("experts_{ty:?}_{tokens}_tokens").to_lowercase())
        });
        if !any_match {
            continue;
        }
        let (stacks, expert_bytes) =
            repeated_stacks(ty, &shape).unwrap_or_else(|e| panic!("{ty:?} experts: {e}"));
        let file = Arc::new(
            expert_gguf(ty, &shape, &stacks).unwrap_or_else(|e| panic!("{ty:?} GGUF: {e}")),
        );
        for &dtype in FLOATS {
            for tokens in TOKENS {
                // token t routes to experts t * top_k .. (t + 1) * top_k: a decode step reads 8, a chunk all of them
                let touched = (tokens * shape.top_k).min(shape.experts);
                let macs = count(tokens * shape.top_k * 3 * shape.hidden * shape.intermediate);
                let bytes = count(touched * expert_bytes);
                let name = format!("experts_{ty:?}_{tokens}_tokens").to_lowercase();
                let file = file.clone();
                cases.push(SpeedCase::new(name, dtype, macs, bytes, move |device| {
                    let layer = experts(file.path(), &shape, device, dtype)?;
                    let x = activations(&[1, tokens, shape.hidden], dtype, device)?;
                    let ids: Vec<u32> = (0..tokens * shape.top_k)
                        .map(|i| u32::try_from(i % shape.experts).expect("an expert id"))
                        .collect();
                    let ids = Tensor::from_vec(ids, (tokens, shape.top_k), device)?;
                    let weights = Tensor::full(ROUTE_WEIGHT, (tokens, shape.top_k), device)?;
                    Ok(Box::new(move || layer.forward(&x, weights.clone(), &ids)))
                }));
            }
        }
    }
    cases
}

// what an attention row adds to plain causal attention, and its name's prefix
#[derive(Clone, Copy, Default)]
struct Extra {
    tag: &'static str,
    bidirectional: bool,
    softcap: Option<f32>,
    sinks: bool,
    window: Option<usize>,
}

fn attention_case(
    dtype: DType,
    (head_dim, heads, kv_heads): (usize, usize, usize),
    q_len: usize,
    k_len: usize,
    extra: Extra,
) -> SpeedCase {
    let causal = q_len > 1 && !extra.bidirectional;
    // a decode's window reads its last keys alone
    let seen = extra.window.map_or(k_len, |w| w.min(k_len));
    // a causal prompt computes half its square
    let pairs = if causal {
        q_len * k_len / 2
    } else {
        q_len * seen
    };
    let macs = count(2 * heads * pairs * head_dim);
    let bytes = count((2 * kv_heads * seen + 2 * heads * q_len) * head_dim) * bytes_of(dtype);
    let kind = match (extra.bidirectional, causal) {
        (true, _) => "bidirectional",
        (false, true) => "prompt",
        (false, false) => "decode",
    };
    let tag = extra.tag;
    let name = format!("attention_{tag}{kind}_head{head_dim}_q{heads}_kv{kv_heads}_ctx{k_len}");
    SpeedCase::new(name, dtype, macs, bytes, move |device| {
        let q = activations(&[1, heads, q_len, head_dim], dtype, device)?;
        let sinks = extra
            .sinks
            .then(|| activations(&[heads], dtype, device))
            .transpose()?;
        let k = activations(&[1, kv_heads, k_len, head_dim], dtype, device)?;
        let v = activations(&[1, kv_heads, k_len, head_dim], dtype, device)?;
        // the mask a decoder's masker gives this device, as the correctness matrix builds it
        let mask = if causal {
            let ids = Tensor::zeros((1, q_len), DType::U32, device)?;
            let config = CausalMaskConfig {
                sliding_window: extra.window,
                force_custom: false,
            };
            let past = [k_len - q_len];
            CausalMasker.make_causal_mask(&ids, &&past[..], dtype, &config)?
        } else {
            AttentionMask::None
        };
        let params = SdpaParams {
            n_kv_groups: heads / kv_heads,
            softcap: extra.softcap,
            softmax_scale: 1.0 / f32::from(u16::try_from(head_dim).expect("a head size")).sqrt(),
            sliding_window: extra.window,
            sinks,
            chunk: None,
        };
        let flash = FlashParams::empty(causal);
        Ok(Box::new(move || {
            Sdpa.run_attention(&q, &k, &v, &mask, Some(&flash), &params)
        }))
    })
}

fn attention_cases() -> Vec<SpeedCase> {
    let mut cases = Vec::new();
    for &dtype in FLOATS {
        for heads in HEADS {
            for context in DECODE_CONTEXTS {
                cases.push(attention_case(dtype, heads, 1, context, Extra::default()));
            }
            cases.push(attention_case(
                dtype,
                heads,
                PROMPT,
                PROMPT,
                Extra::default(),
            ));
        }
        let sinks = Extra {
            tag: "sinks_",
            sinks: true,
            ..Extra::default()
        };
        let softcap = Extra {
            tag: "softcap_",
            softcap: Some(GEMMA2_SOFTCAP),
            ..Extra::default()
        };
        for (heads, extra) in [(SINKS_HEADS, sinks), (SOFTCAP_HEADS, softcap)] {
            cases.push(attention_case(dtype, heads, 1, EAGER_DECODE_CONTEXT, extra));
            cases.push(attention_case(dtype, heads, PROMPT, PROMPT, extra));
        }
        let window = Extra {
            tag: "window_",
            window: Some(GEMMA3_WINDOW),
            ..Extra::default()
        };
        cases.push(attention_case(
            dtype,
            WINDOW_HEADS,
            1,
            EAGER_DECODE_CONTEXT,
            window,
        ));
        for heads in BIDIRECTIONAL_HEADS {
            let extra = Extra {
                bidirectional: true,
                ..Extra::default()
            };
            cases.push(attention_case(dtype, heads, PROMPT, PROMPT, extra));
        }
    }
    cases
}

fn row_cases() -> Vec<SpeedCase> {
    let mut cases = Vec::new();
    for &dtype in FLOATS {
        let bytes = count(2 * NORM_ROWS * NORM_WIDTH) * bytes_of(dtype);
        cases.push(SpeedCase::new(
            "rms_norm",
            dtype,
            0.0,
            bytes,
            move |device| {
                let x = activations(&[NORM_ROWS, NORM_WIDTH], dtype, device)?;
                let alpha = activations(&[NORM_WIDTH], dtype, device)?;
                Ok(Box::new(move || crate::ops::rms_norm(&x, &alpha, RMS_EPS)))
            },
        ));
        let bytes = count(2 * LOGIT_ROWS * VOCAB) * bytes_of(dtype);
        cases.push(SpeedCase::new(
            "softmax_logits",
            dtype,
            0.0,
            bytes,
            move |device| {
                let x = activations(&[LOGIT_ROWS, VOCAB], dtype, device)?;
                Ok(Box::new(move || {
                    inference_tensor::nn::ops::softmax_last_dim(&x)
                }))
            },
        ));
    }
    cases
}

fn all() -> Vec<SpeedCase> {
    let mut cases = dense_cases();
    cases.extend(quantized_cases());
    cases.extend(dequantized_cases());
    cases.extend(expert_cases());
    cases.extend(attention_cases());
    cases.extend(row_cases());
    cases.retain(|case| matches_filter(&case.name));
    cases
}

fn run(device: &Device, backend: &str) {
    let peaks = peaks(device).unwrap_or_else(|e| panic!("measuring {backend}'s peaks: {e}"));
    let rows = speed_sweep(device, &peaks, &all());
    report(backend, &peaks, &rows);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "times kernels for the speed column; run on request"]
fn cuda_op_matrix_speed() {
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    // as an engine does: a pool at its default threshold hands memory back at each sync, and a sample's first
    // allocation then maps it again (~750 us for 4 MiB on the 3090)
    let stream = device
        .as_cuda_device()
        .expect("a CUDA device")
        .cuda_stream();
    let _retained = crate::cuda::graph_capture::retain_cuda_memory_pool(&stream)
        .expect("retaining the CUDA memory pool");
    run(&device, "cuda");
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "times kernels for the speed column; run on request"]
fn vulkan_op_matrix_speed() {
    inference_tensor::op_matrix::speed::enable_vulkan_profile();
    let Ok(device) = Device::new_vulkan(0) else {
        eprintln!("skipping: no Vulkan device");
        return;
    };
    let vendor = inference_tensor::op_matrix::vendor(&device);
    run(&device, &format!("vulkan-{vendor}"));
}

#[test]
fn vulkan_and_cuda_speed_types_have_blocks() {
    let failed: Vec<_> = LINEAR_TYPES
        .into_iter()
        .chain(EXPERT_TYPES)
        .filter_map(|ty| {
            let err = blocks(ty, CHECK_ROWS, CHECK_COLS, WEIGHT_SEED).err()?;
            Some(format!("{ty:?}: {err}"))
        })
        .collect();
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}
