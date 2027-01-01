//! The loader matrix: one linear per pre-quantized checkpoint method, written as that method's checkpoint holds it
//! and loaded through `linear_no_bias` with its config, then each ISQ type applied on the device and the same layer
//! round-tripped through a UQFF file; each against the dense product of the CPU's decode of the same weight (or, for
//! the methods the CPU does not load, a decode written here).

use std::collections::HashMap;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};

use float8::F8E4M3;
use inference_quant::{
    CheckpointLinearSpec, Fv510Layer, IsqType, MXFP4Layer, QuantMethod, QuantMethodConfig,
    QuantizeOntoGuard, QuantizedConfig, Shard, ShardedSafeTensors, UnquantLinear, UqffReader,
    linear_no_bias, uqff_version_tensors,
};
use inference_tensor::cpu_fallback::ForwardScope;
use inference_tensor::nn::Linear;
use inference_tensor::op_matrix::{Case, Inputs, spread};
use inference_tensor::{DType, Device, Result, Tensor};
use serde_json::{Value, json};
use tempfile::NamedTempFile;

const PREFIX: &str = "model.layers.0.mlp.up_proj";
// whole 128-wide blocks both ways (FP8 blocks, EXL3's Hadamard padding), 22 of them along a row
const OUT: usize = 256;
const COLS: usize = 2816;
// decode, a verify step, a prompt chunk
const ROWS: [usize; 3] = [1, 8, 70];
const WEIGHT_SEED: u64 = 41;
const ACTIVATION_SEED: u64 = 42;
// activations rounded to int8 or fp8 on the way into a kernel
const QUANTIZED_TOLERANCE: f32 = 1e-2;

// an AFQ weight Metal quantized may be this much further from the dense one than the CPU's (measured: 1.05)
const AFQ_DISTANCE_FACTOR: f32 = 1.1;

const FP8_BLOCK: usize = 128;
const NVFP4_BLOCK: usize = 16;
const NVFP4_GLOBAL: f32 = 0.01;
// amax over 6 * 448: activations within 1
const NVFP4_INPUT_SCALE: f32 = 1.0 / 2688.0;
const MXFP4_BLOCK: usize = 32;
// e8m0 exponents around 2^-4
const MXFP4_SCALE_BYTES: std::ops::Range<u8> = 121..126;
const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];
// gpt-oss's packed expert stack: experts, routes a token, and the expert each route takes
const GPTOSS_EXPERTS: usize = 4;
const GPTOSS_TOP_K: usize = 2;
const GPTOSS_BIAS_SEED: u64 = 43;
const BNB_BLOCK: usize = 64;
const BNB_NESTED_BLOCK: usize = 256;
const BNB_NESTED_OFFSET: f64 = 0.05;
const GPTQ_GROUP: usize = 128;
const GPTQ_PACK: usize = 8;
// a constant zero point, so the zeros' packing order does not matter
const GPTQ_ZERO: u8 = 8;
// AutoAWQ's column order within a packed word
const AWQ_ORDER: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
const AFQ_GROUP: usize = 64;
const EXL3_TILE: usize = 16;

const ISQ_TYPES: [IsqType; 23] = [
    IsqType::Q4_0,
    IsqType::Q4_1,
    IsqType::Q5_0,
    IsqType::Q5_1,
    IsqType::Q8_0,
    IsqType::Q8_1,
    IsqType::Q2K,
    IsqType::Q3K,
    IsqType::Q4K,
    IsqType::Q5K,
    IsqType::Q6K,
    IsqType::Q8K,
    IsqType::HQQ8,
    IsqType::HQQ4,
    IsqType::F8E4M3,
    IsqType::AFQ8,
    IsqType::AFQ6,
    IsqType::AFQ4,
    IsqType::AFQ3,
    IsqType::AFQ2,
    IsqType::F8Q8,
    IsqType::MXFP4,
    IsqType::FV510,
];

type Reference = Arc<dyn Fn() -> Result<Tensor> + Send + Sync>;

/// A checkpoint written once, loaded per run.
struct Checkpoint {
    file: NamedTempFile,
    config: QuantizedConfig,
    /// The dense weight where the CPU does not load the method.
    reference: Option<Reference>,
    /// Whether the method rounds activations (NVFP4 W4A4), so the reference is the CPU's forward, which emulates it.
    rounds_activations: bool,
}

fn config(value: Value) -> Result<QuantizedConfig> {
    serde_json::from_value(value).map_err(inference_tensor::Error::msg)
}

fn write(tensors: HashMap<String, Tensor>) -> Result<NamedTempFile> {
    let file = tempfile::Builder::new().suffix(".safetensors").tempfile()?;
    let named: HashMap<String, Tensor> = tensors
        .into_iter()
        .map(|(k, v)| (format!("{PREFIX}.{k}"), v))
        .collect();
    inference_tensor::safetensors::save(&named, file.path())?;
    Ok(file)
}

fn load(checkpoint: &Checkpoint, device: &Device, dtype: DType) -> Result<Arc<dyn QuantMethod>> {
    // SAFETY: the file is ours and stays unchanged while mapped
    let vb = unsafe {
        ShardedSafeTensors::sharded(
            &[checkpoint.file.path()],
            dtype,
            device,
            None,
            Arc::new(|_| true),
        )?
    };
    linear_no_bias(COLS, OUT, &Some(checkpoint.config.clone()), vb.pp(PREFIX))
}

fn bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state.to_le_bytes()[0]
        })
        .collect()
}

// positive scales in [lo, lo + span)
fn scales(n: usize, seed: u64, lo: f32, span: f32) -> Vec<f32> {
    spread(n, seed)
        .into_iter()
        .map(|v| lo + span * (v * 0.5 + 0.5))
        .collect()
}

fn dense_weight() -> Vec<f32> {
    spread(OUT * COLS, WEIGHT_SEED)
}

fn host(values: Vec<f32>, dims: &[usize]) -> Result<Tensor> {
    Tensor::from_vec(values, dims, &Device::Cpu)
}

fn fp8_checkpoint(value: Value, scale_dims: &[usize]) -> Result<Checkpoint> {
    let config = config(value)?;
    let Some(CheckpointLinearSpec::Fp8(spec)) = config.resolve_checkpoint(PREFIX)? else {
        inference_tensor::bail!("not an FP8 config");
    };
    let weight: Vec<F8E4M3> = dense_weight()
        .into_iter()
        .map(|v| F8E4M3::from_f32(v * 4.0))
        .collect();
    let n_scales = scale_dims.iter().product();
    let mut tensors = HashMap::from([
        (
            "weight".to_string(),
            Tensor::from_vec(weight, (OUT, COLS), &Device::Cpu)?,
        ),
        (
            spec.scale_names.weight[0].to_string(),
            host(scales(n_scales, 1, 0.01, 0.04), scale_dims)?,
        ),
    ]);
    if let Some(&name) = spec.scale_names.activation.first()
        && spec.activation == inference_quant::Fp8ActivationMode::StaticTensor
    {
        tensors.insert(name.to_string(), host(vec![1.0 / 448.0], &[])?);
    }
    Ok(Checkpoint {
        file: write(tensors)?,
        config,
        reference: None,
        rounds_activations: false,
    })
}

fn nvfp4_checkpoint(value: Value) -> Result<Checkpoint> {
    let config = config(value)?;
    let Some(CheckpointLinearSpec::Nvfp4(spec)) = config.resolve_checkpoint(PREFIX)? else {
        inference_tensor::bail!("not an NVFP4 config");
    };
    let reciprocal = matches!(
        spec.global_scale,
        inference_quant::ScaleConvention::Quantize
    );
    let global = |v: f32| if reciprocal { v.recip() } else { v };
    let block_scales: Vec<F8E4M3> = scales(OUT * COLS / NVFP4_BLOCK, 2, 0.25, 4.0)
        .into_iter()
        .map(F8E4M3::from_f32)
        .collect();
    let names = spec.scale_names;
    let mut tensors = HashMap::from([
        (
            names.weight.to_string(),
            Tensor::from_vec(bytes(OUT * COLS / 2, 3), (OUT, COLS / 2), &Device::Cpu)?,
        ),
        (
            names.block_scale.to_string(),
            Tensor::from_vec(block_scales, (OUT, COLS / NVFP4_BLOCK), &Device::Cpu)?,
        ),
        (
            names.global_scale.to_string(),
            host(vec![global(NVFP4_GLOBAL)], &[1])?,
        ),
    ]);
    if let Some(name) = names.activation_scale {
        tensors.insert(
            name.to_string(),
            host(vec![global(NVFP4_INPUT_SCALE)], &[1])?,
        );
    }
    Ok(Checkpoint {
        file: write(tensors)?,
        config,
        reference: None,
        rounds_activations: names.activation_scale.is_some(),
    })
}

fn nvfp4_weights() -> Value {
    json!({"num_bits": 4, "type": "float", "strategy": "tensor_group", "group_size": NVFP4_BLOCK,
        "dynamic": false, "symmetric": true})
}

fn bnb_checkpoint(kind: &str, nested: bool) -> Result<Checkpoint> {
    let n = OUT * COLS;
    let blocks = n / BNB_BLOCK;
    let code: Vec<f32> = (0u8..16).map(|i| f32::from(i) / 7.5 - 1.0).collect();
    let mut state = json!({"blocksize": BNB_BLOCK, "shape": [OUT, COLS], "dtype": "float32",
        "quant_type": kind});
    let mut tensors = HashMap::from([
        (
            "weight".to_string(),
            Tensor::from_vec(bytes(n / 2, 4), (n / 2, 1), &Device::Cpu)?,
        ),
        ("weight.quant_map".to_string(), host(code, &[16])?),
    ]);
    if nested {
        let nested_code: Vec<f32> = (0u8..=255).map(|i| f32::from(i) / 255.0).collect();
        state["nested_blocksize"] = json!(BNB_NESTED_BLOCK);
        state["nested_offset"] = json!(BNB_NESTED_OFFSET);
        state["nested_dtype"] = json!("float32");
        tensors.insert(
            "weight.absmax".to_string(),
            Tensor::from_vec(bytes(blocks, 5), blocks, &Device::Cpu)?,
        );
        tensors.insert(
            "weight.nested_absmax".to_string(),
            host(
                scales(blocks / BNB_NESTED_BLOCK, 6, 0.5, 1.0),
                &[blocks / BNB_NESTED_BLOCK],
            )?,
        );
        tensors.insert(
            "weight.nested_quant_map".to_string(),
            host(nested_code, &[256])?,
        );
    } else {
        tensors.insert(
            "weight.absmax".to_string(),
            host(scales(blocks, 6, 0.5, 1.0), &[blocks])?,
        );
    }
    let state = serde_json::to_vec(&state).map_err(inference_tensor::Error::msg)?;
    let len = state.len();
    tensors.insert(
        format!("weight.quant_state.bitsandbytes__{kind}"),
        Tensor::from_vec(state, len, &Device::Cpu)?,
    );
    Ok(Checkpoint {
        file: write(tensors)?,
        config: config(json!({"quant_method": "bitsandbytes", "bnb_4bit_quant_type": kind}))?,
        reference: None,
        rounds_activations: false,
    })
}

pub(super) fn unquantized(weight: Tensor) -> Result<Arc<dyn QuantMethod>> {
    Ok(Arc::new(<UnquantLinear as QuantMethod>::new(
        QuantMethodConfig::Unquantized(Linear::new(weight, None)),
    )?))
}

pub(super) fn isq(
    layer: Arc<dyn QuantMethod>,
    ty: IsqType,
    device: &Device,
) -> Result<Arc<dyn QuantMethod>> {
    layer.apply_isq(
        Some(ty),
        device.clone(),
        &AtomicUsize::new(0),
        None,
        QuantizeOntoGuard::new(),
    )
}

fn afq_checkpoint(bits: usize, ty: IsqType) -> Result<Checkpoint> {
    let layer = isq(
        unquantized(host(dense_weight(), &[OUT, COLS])?)?,
        ty,
        &Device::Cpu,
    )?;
    let Some(inner) = layer.afq_inner() else {
        inference_tensor::bail!("{ty:?} did not make an AFQ layer");
    };
    let tensors = HashMap::from([
        ("weight".to_string(), inner.w_q),
        ("scales".to_string(), inner.scales),
        ("biases".to_string(), inner.biases),
    ]);
    Ok(Checkpoint {
        file: write(tensors)?,
        config: QuantizedConfig::Afq {
            bits,
            group_size: AFQ_GROUP,
        },
        reference: None,
        rounds_activations: false,
    })
}

fn mxfp4_checkpoint() -> Result<Checkpoint> {
    let blocks = bytes(OUT * COLS / 2, 7);
    let span = MXFP4_SCALE_BYTES.end - MXFP4_SCALE_BYTES.start;
    let scale_bytes: Vec<u8> = bytes(OUT * COLS / MXFP4_BLOCK, 8)
        .into_iter()
        .map(|b| MXFP4_SCALE_BYTES.start + b % span)
        .collect();
    let (b, s) = (blocks.clone(), scale_bytes.clone());
    let reference: Reference = Arc::new(move || {
        let weight: Vec<f32> = (0..OUT * COLS)
            .map(|i| {
                let byte = b[i / 2];
                let nibble = if i % 2 == 0 { byte & 0xf } else { byte >> 4 };
                let exponent = i32::from(s[i / MXFP4_BLOCK]) - 127;
                E2M1[usize::from(nibble)] * 2f32.powi(exponent)
            })
            .collect();
        host(weight, &[OUT, COLS])
    });
    let tensors = HashMap::from([
        (
            "blocks".to_string(),
            Tensor::from_vec(blocks, (OUT, COLS / 2), &Device::Cpu)?,
        ),
        (
            "scales".to_string(),
            Tensor::from_vec(scale_bytes, (OUT, COLS / MXFP4_BLOCK), &Device::Cpu)?,
        ),
    ]);
    Ok(Checkpoint {
        file: write(tensors)?,
        config: QuantizedConfig::MXFP4 {},
        reference: Some(reference),
        rounds_activations: false,
    })
}

// 4-bit GPTQ (packed along the input, zero points stored minus one) or AWQ (packed along the output in AutoAWQ's
// order, zero points as they are)
fn gptq_checkpoint(awq: bool) -> Result<Checkpoint> {
    let groups = COLS / GPTQ_GROUP;
    let nibbles: Vec<u8> = bytes(OUT * COLS, 9).into_iter().map(|b| b & 0xf).collect();
    // q[k][n]
    let q = move |k: usize, n: usize| nibbles[k * OUT + n];
    let word = |q: u8, i: usize| u32::from(q) << (4 * i);
    let group_scales = scales(groups * OUT, 10, 0.005, 0.02);
    let (qweight, qweight_dims): (Vec<i32>, [usize; 2]) = if awq {
        let words = (0..COLS)
            .flat_map(|k| {
                let q = &q;
                (0..OUT / GPTQ_PACK).map(move |c| {
                    AWQ_ORDER
                        .iter()
                        .enumerate()
                        .fold(0u32, |w, (i, &j)| w | word(q(k, c * GPTQ_PACK + j), i))
                        as i32
                })
            })
            .collect();
        (words, [COLS, OUT / GPTQ_PACK])
    } else {
        let words = (0..COLS / GPTQ_PACK)
            .flat_map(|r| {
                let q = &q;
                (0..OUT).map(move |n| {
                    (0..GPTQ_PACK).fold(0u32, |w, i| w | word(q(r * GPTQ_PACK + i, n), i)) as i32
                })
            })
            .collect();
        (words, [COLS / GPTQ_PACK, OUT])
    };
    let stored_zero = if awq { GPTQ_ZERO } else { GPTQ_ZERO - 1 };
    let zero_word = (0..GPTQ_PACK).fold(0u32, |w, i| w | word(stored_zero, i)) as i32;
    let s = group_scales.clone();
    let reference: Reference = Arc::new(move || {
        let mut weight = vec![0f32; OUT * COLS];
        for n in 0..OUT {
            for k in 0..COLS {
                let level = f32::from(q(k, n)) - f32::from(GPTQ_ZERO);
                weight[n * COLS + k] = level * s[(k / GPTQ_GROUP) * OUT + n];
            }
        }
        host(weight, &[OUT, COLS])
    });
    let half_scales: Vec<half::f16> = group_scales.into_iter().map(half::f16::from_f32).collect();
    let mut tensors = HashMap::from([
        (
            "qweight".to_string(),
            Tensor::from_vec(qweight, &qweight_dims, &Device::Cpu)?,
        ),
        (
            "qzeros".to_string(),
            Tensor::from_vec(
                vec![zero_word; groups * OUT / GPTQ_PACK],
                (groups, OUT / GPTQ_PACK),
                &Device::Cpu,
            )?,
        ),
        (
            "scales".to_string(),
            Tensor::from_vec(half_scales, (groups, OUT), &Device::Cpu)?,
        ),
    ]);
    if !awq {
        let g_idx: Vec<i32> = (0..COLS / GPTQ_GROUP)
            .flat_map(|g| std::iter::repeat_n(i32::try_from(g).unwrap_or(i32::MAX), GPTQ_GROUP))
            .collect();
        tensors.insert(
            "g_idx".to_string(),
            Tensor::from_vec(g_idx, COLS, &Device::Cpu)?,
        );
    }
    Ok(Checkpoint {
        file: write(tensors)?,
        config: QuantizedConfig::GptqAwq {
            bits: 4,
            group_size: Some(GPTQ_GROUP),
            checkpoint_format: None,
            is_awq: awq,
        },
        reference: Some(reference),
        rounds_activations: false,
    })
}

fn exl3_checkpoint(bits: usize) -> Result<Checkpoint> {
    let words = EXL3_TILE * bits;
    let tiles = [COLS / EXL3_TILE, OUT / EXL3_TILE];
    let raw = bytes(2 * tiles[0] * tiles[1] * words, 11);
    let trellis: Vec<i16> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| i16::from_le_bytes(*p))
        .collect();
    let signs = |n: usize, seed: u64| -> Vec<f32> {
        scales(n, seed, 0.5, 1.0)
            .into_iter()
            .zip(bytes(n, seed + 1))
            .map(|(v, b)| if b & 1 == 0 { v } else { -v })
            .collect()
    };
    let tensors = HashMap::from([
        (
            "trellis".to_string(),
            Tensor::from_vec(trellis, (tiles[0], tiles[1], words), &Device::Cpu)?,
        ),
        ("suh".to_string(), host(signs(COLS, 12), &[COLS])?),
        ("svh".to_string(), host(signs(OUT, 14), &[OUT])?),
    ]);
    Ok(Checkpoint {
        file: write(tensors)?,
        config: config(json!({"quant_method": "exl3", "bits": bits}))?,
        reference: None,
        rounds_activations: false,
    })
}

fn checkpoints() -> Result<Vec<(String, Checkpoint, f32)>> {
    let fp8_block = json!({"quant_method": "fp8", "weight_block_size": [FP8_BLOCK, FP8_BLOCK],
        "activation_scheme": "dynamic"});
    let ct_fp8 = |strategy: &str| {
        json!({"quant_method": "compressed-tensors", "format": "float-quantized",
            "config_groups": {"group_0": {"targets": ["Linear"], "input_activations": null,
                "weights": {"dynamic": false, "num_bits": 8, "strategy": strategy, "symmetric": true,
                    "type": "float"}}}})
    };
    let ct_nvfp4 = json!({"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized",
        "config_groups": {"group_0": {"targets": ["Linear"], "weights": nvfp4_weights(),
            "input_activations": null}}});
    let blocks = [OUT / FP8_BLOCK, COLS / FP8_BLOCK];
    let q = QUANTIZED_TOLERANCE;
    // Dynamic FP8 activations (sm_89+ native FP8xFP8) add ~3% E4M3 quantization noise vs dequantized F32.
    let fp8_act = 4e-2;
    Ok(vec![
        (
            "fp8_block".into(),
            fp8_checkpoint(fp8_block, &blocks)?,
            fp8_act,
        ),
        (
            "ct_fp8_tensor".into(),
            fp8_checkpoint(ct_fp8("tensor"), &[1])?,
            q,
        ),
        (
            "ct_fp8_channel".into(),
            fp8_checkpoint(ct_fp8("channel"), &[OUT, 1])?,
            q,
        ),
        (
            "modelopt_fp8".into(),
            fp8_checkpoint(
                json!({"quant_method": "modelopt", "quant_algo": "FP8"}),
                &[],
            )?,
            q,
        ),
        (
            "modelopt_nvfp4_w4a16".into(),
            nvfp4_checkpoint(
                json!({"quant_method": "modelopt", "quant_algo": "W4A16_NVFP4", "group_size": NVFP4_BLOCK}),
            )?,
            q,
        ),
        (
            "modelopt_nvfp4_w4a4".into(),
            nvfp4_checkpoint(
                json!({"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": NVFP4_BLOCK}),
            )?,
            q,
        ),
        ("ct_nvfp4".into(), nvfp4_checkpoint(ct_nvfp4)?, q),
        ("bnb_nf4".into(), bnb_checkpoint("nf4", false)?, q),
        ("bnb_fp4".into(), bnb_checkpoint("fp4", false)?, q),
        ("bnb_nf4_nested".into(), bnb_checkpoint("nf4", true)?, q),
        ("afq4".into(), afq_checkpoint(4, IsqType::AFQ4)?, q),
        ("afq8".into(), afq_checkpoint(8, IsqType::AFQ8)?, q),
        ("mxfp4".into(), mxfp4_checkpoint()?, q),
        ("gptq4".into(), gptq_checkpoint(false)?, q),
        ("awq4".into(), gptq_checkpoint(true)?, q),
        ("exl3_2".into(), exl3_checkpoint(2)?, q),
        ("exl3_4".into(), exl3_checkpoint(4)?, q),
    ])
}

use super::{Cache, DeviceKey, cached, new_cache};

type OutcomeCache<K, V> = Cache<K, std::result::Result<V, String>>;
type LayerOutcomeCache = OutcomeCache<DeviceKey, Arc<dyn QuantMethod>>;
type DecodedExperts = Arc<Vec<(Tensor, Vec<f32>)>>;

fn cached_outcome<K: Eq + std::hash::Hash, V: Clone>(
    cache: &Mutex<HashMap<K, std::result::Result<V, String>>>,
    key: K,
    build: impl FnOnce() -> Result<V>,
) -> Result<V> {
    if let Some(res) = cache.lock().expect("cache lock").get(&key) {
        return res.clone().map_err(inference_tensor::Error::Msg);
    }
    let outcome = ForwardScope::outside(build).map_err(|e| e.to_string());
    let stored = cache
        .lock()
        .expect("cache lock")
        .entry(key)
        .or_insert(outcome)
        .clone();
    stored.map_err(inference_tensor::Error::Msg)
}

fn checkpoint_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for (name, checkpoint, tolerance) in
        checkpoints().unwrap_or_else(|e| panic!("writing checkpoints: {e}"))
    {
        let checkpoint = Arc::new(checkpoint);
        let ref_dense_t: Cache<(), Tensor> = new_cache();
        let ref_layer: Cache<(), Arc<dyn QuantMethod>> = new_cache();
        let dev_layers: Cache<DeviceKey, Arc<dyn QuantMethod>> = new_cache();
        for rows in ROWS {
            let (checkpoint, ref_dense_t, ref_layer, dev_layers) = (
                checkpoint.clone(),
                ref_dense_t.clone(),
                ref_layer.clone(),
                dev_layers.clone(),
            );
            cases.push(
                Case::new(format!("{name}_{rows}_rows"), move |i| {
                    let x = i.x(&[1, rows, COLS], ACTIVATION_SEED)?;
                    if i.is_reference() && checkpoint.rounds_activations {
                        let q = cached(&ref_layer, (), || {
                            load(&checkpoint, &Device::Cpu, DType::F32)
                        })?;
                        return q.forward(&x);
                    }
                    if i.is_reference() {
                        let weight_t = cached(&ref_dense_t, (), || {
                            let dense = match &checkpoint.reference {
                                Some(reference) => reference()?,
                                None => {
                                    load(&checkpoint, &Device::Cpu, DType::F32)?.dequantize_w()?
                                }
                            };
                            dense.to_dtype(DType::F32)?.t()
                        })?;
                        return x.broadcast_matmul(&weight_t);
                    }
                    let q = cached(&dev_layers, (i.device().location(), i.dtype()), || {
                        load(&checkpoint, i.device(), i.dtype())
                    })?;
                    q.forward(&x)
                })
                .with_tolerance(tolerance),
            );
        }
    }
    cases
}

fn isq_layer(i: &Inputs, ty: IsqType) -> Result<Arc<dyn QuantMethod>> {
    let weight = i.tensor(dense_weight(), &[OUT, COLS])?;
    isq(unquantized(weight)?, ty, i.device())
}

// the CPU's decode of the weight it quantized in `dtype`, transposed, from the dense one rounded to `round`
fn isq_reference_t(ty: IsqType, round: DType, dtype: DType) -> Result<Tensor> {
    let weight = host(dense_weight(), &[OUT, COLS])?
        .to_dtype(round)?
        .to_dtype(dtype)?;
    isq(unquantized(weight)?, ty, &Device::Cpu)?
        .dequantize_w()?
        .to_dtype(DType::F32)?
        .t()
}

// Metal's AFQ picks other levels than the CPU's, as close to the dense weight. So the layer is held to its own weight,
// its error put on the CPU's product, and that weight to the dense one.
fn metal_afq_forward(
    ty: IsqType,
    layer: &Arc<dyn QuantMethod>,
    x: &Tensor,
    cpu_t: &Tensor,
) -> Result<Tensor> {
    let got = layer.forward(x)?;
    ForwardScope::outside(|| {
        let on_host = |t: &Tensor| t.to_device(&Device::Cpu)?.to_dtype(DType::F32);
        let dense_t = host(dense_weight(), &[OUT, COLS])?.t()?;
        let own_t = on_host(&layer.dequantize_w()?)?.t()?;
        let distance = |t: &Tensor| {
            (t - &dense_t)?
                .sqr()?
                .mean_all()?
                .sqrt()?
                .to_scalar::<f32>()
        };
        let own = distance(&own_t)?;
        let cpu = distance(&isq_reference_t(ty, x.dtype(), x.dtype())?)?;
        // Metal quantizes and decodes in the layer's dtype, the CPU in f32
        let rounding = distance(&dense_t.to_dtype(x.dtype())?.to_dtype(DType::F32)?)?;
        if own.is_nan() || own > AFQ_DISTANCE_FACTOR * cpu + rounding {
            inference_tensor::bail!("the weight is {own} off the dense one, the CPU's {cpu}");
        }
        let got = on_host(&got)?;
        let x = on_host(x)?;
        x.broadcast_matmul(cpu_t)? + (got - x.broadcast_matmul(&own_t)?)?
    })
}

fn uqff_round_trip(
    layer: &Arc<dyn QuantMethod>,
    ty: IsqType,
    device: &Device,
) -> Result<Arc<dyn QuantMethod>> {
    let mut tensors = uqff_version_tensors();
    tensors.extend(layer.serialize_uqff(PREFIX, ty)?);
    let file = tempfile::Builder::new().suffix(".uqff").tempfile()?;
    safetensors::serialize_to_file(tensors.iter().map(|t| (t.name(), t)), None, file.path())
        .map_err(inference_tensor::Error::wrap)?;
    let reader = UqffReader::open(&[file.path().to_path_buf()])?;
    reader
        .load_linear(PREFIX, device, Shard::default())?
        .ok_or_else(|| inference_tensor::Error::Msg(format!("no {PREFIX} in the UQFF file")))
}

fn isq_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for ty in ISQ_TYPES {
        let name = format!("{ty:?}").to_lowercase();
        let ref_weight_t: Cache<DType, Tensor> = new_cache();
        let dev_isq: LayerOutcomeCache = new_cache();
        let dev_uqff: LayerOutcomeCache = new_cache();
        let hqq = matches!(ty, IsqType::HQQ4 | IsqType::HQQ8);
        let fv510 = matches!(ty, IsqType::FV510);
        // AFQ8's levels are fine enough to hold Metal to the CPU's product
        let coarse_afq = name.starts_with("afq") && name != "afq8";
        // F8E4M3 quantizes activations dynamically to E4M3 on sm_89+ (~3% RMS error vs F32 activations).
        let tol = if matches!(ty, IsqType::F8E4M3) {
            4e-2
        } else {
            QUANTIZED_TOLERANCE
        };
        for rows in ROWS {
            let (ref_isq, dev_isq_c) = (ref_weight_t.clone(), dev_isq.clone());
            cases.push(
                Case::new(format!("isq_{name}_{rows}_rows"), move |i| {
                    let x = i.x(&[1, rows, COLS], ACTIVATION_SEED)?;
                    let weight_t = cached(&ref_isq, i.round_dtype(), || {
                        isq_reference_t(ty, i.round_dtype(), DType::F32)
                    })?;
                    if i.is_reference() {
                        return x.broadcast_matmul(&weight_t);
                    }
                    // HQQ quantizes on device, so Vulkan's dispatch trace includes apply_isq per case.
                    // FV510 runs apply_isq inside the 1-row case on GPU devices so missing GPU Viterbi
                    // encoders surface as `cpu:fv510_viterbi_encode` in the backend gap list.
                    let q = if (hqq && i.device().is_vulkan())
                        || (fv510 && rows == 1 && !i.device().is_cpu())
                    {
                        isq_layer(i, ty)?
                    } else {
                        cached_outcome(&dev_isq_c, (i.device().location(), i.dtype()), || {
                            isq_layer(i, ty)
                        })?
                    };
                    if coarse_afq && i.device().is_metal() {
                        return metal_afq_forward(ty, &q, &x, &weight_t);
                    }
                    q.forward(&x)
                })
                .with_tolerance(tol),
            );
            let (ref_uqff, dev_isq_u, dev_uqff_c) =
                (ref_weight_t.clone(), dev_isq.clone(), dev_uqff.clone());
            cases.push(
                Case::new(format!("uqff_{name}_{rows}_rows"), move |i| {
                    let x = i.x(&[1, rows, COLS], ACTIVATION_SEED)?;
                    let weight_t = cached(&ref_uqff, i.round_dtype(), || {
                        isq_reference_t(ty, i.round_dtype(), DType::F32)
                    })?;
                    if i.is_reference() {
                        return x.broadcast_matmul(&weight_t);
                    }
                    let key = (i.device().location(), i.dtype());
                    let q = if hqq && i.device().is_vulkan() {
                        let layer = isq_layer(i, ty)?;
                        uqff_round_trip(&layer, ty, i.device())?
                    } else {
                        cached_outcome(&dev_uqff_c, key, || {
                            let layer = cached_outcome(&dev_isq_u, key, || isq_layer(i, ty))?;
                            uqff_round_trip(&layer, ty, i.device())
                        })?
                    };
                    if coarse_afq && i.device().is_metal() {
                        return metal_afq_forward(ty, &q, &x, &weight_t);
                    }
                    q.forward(&x)
                })
                .with_tolerance(tol),
            );
        }
    }
    cases
}

// expert e's weight from the packed blocks and e8m0 scales, as `mxfp4_checkpoint` decodes one
fn decode_mxfp4(blocks: &[u8], scales: &[u8], expert: usize) -> Vec<f32> {
    let base = expert * OUT * COLS;
    (0..OUT * COLS)
        .map(|i| {
            let byte = blocks[(base + i) / 2];
            let nibble = if i % 2 == 0 { byte & 0xf } else { byte >> 4 };
            let exponent = i32::from(scales[(base + i) / MXFP4_BLOCK]) - 127;
            E2M1[usize::from(nibble)] * 2f32.powi(exponent)
        })
        .collect()
}

fn gptoss_expert_routes(rows: usize) -> Vec<u32> {
    (0..rows * GPTOSS_TOP_K)
        .map(|slot| {
            u32::try_from((slot * 3 + slot / GPTOSS_TOP_K) % GPTOSS_EXPERTS).expect("an expert")
        })
        .collect()
}

// gpt-oss's MXFP4 experts as its checkpoint packs them, with a bias each, gathered by route
fn gptoss_expert_cases() -> Vec<Case> {
    let blocks = Arc::new(bytes(GPTOSS_EXPERTS * OUT * COLS / 2, 11));
    let span = MXFP4_SCALE_BYTES.end - MXFP4_SCALE_BYTES.start;
    let scale_bytes: Arc<Vec<u8>> = Arc::new(
        bytes(GPTOSS_EXPERTS * OUT * COLS / MXFP4_BLOCK, 12)
            .into_iter()
            .map(|b| MXFP4_SCALE_BYTES.start + b % span)
            .collect(),
    );
    let bias = Arc::new(spread(GPTOSS_EXPERTS * OUT, GPTOSS_BIAS_SEED));
    let file = Arc::new(
        write(HashMap::from([
            (
                "proj_blocks".to_string(),
                Tensor::from_vec(
                    blocks.to_vec(),
                    (GPTOSS_EXPERTS, OUT, COLS / MXFP4_BLOCK, MXFP4_BLOCK / 2),
                    &Device::Cpu,
                )
                .expect("blocks"),
            ),
            (
                "proj_scales".to_string(),
                Tensor::from_vec(
                    scale_bytes.to_vec(),
                    (GPTOSS_EXPERTS, OUT, COLS / MXFP4_BLOCK),
                    &Device::Cpu,
                )
                .expect("scales"),
            ),
            (
                "proj_bias".to_string(),
                Tensor::from_vec(bias.to_vec(), (GPTOSS_EXPERTS, OUT), &Device::Cpu).expect("bias"),
            ),
        ]))
        .unwrap_or_else(|e| panic!("writing the expert stack: {e}")),
    );
    let decoded: Cache<(), DecodedExperts> = new_cache();
    let loaded: Cache<DeviceKey, Arc<dyn QuantMethod>> = new_cache();
    ROWS.into_iter()
        .map(|rows| {
            let (blocks, scale_bytes, bias, file, decoded, loaded) = (
                blocks.clone(),
                scale_bytes.clone(),
                bias.clone(),
                file.clone(),
                decoded.clone(),
                loaded.clone(),
            );
            Case::new(format!("gptoss_mxfp4_experts_{rows}_rows"), move |i| {
                let x = i.x(&[rows, COLS], ACTIVATION_SEED)?;
                let routes = gptoss_expert_routes(rows);
                if i.is_reference() {
                    let experts = cached(&decoded, (), || {
                        let mut list = Vec::with_capacity(GPTOSS_EXPERTS);
                        for expert in 0..GPTOSS_EXPERTS {
                            let w_t =
                                host(decode_mxfp4(&blocks, &scale_bytes, expert), &[OUT, COLS])?
                                    .t()?;
                            let b = bias[expert * OUT..(expert + 1) * OUT].to_vec();
                            list.push((w_t, b));
                        }
                        Ok(Arc::new(list))
                    })?;
                    let mut out = vec![0f32; rows * GPTOSS_TOP_K * OUT];
                    for (expert, (w_t, b)) in experts.iter().enumerate() {
                        let slots: Vec<usize> = routes
                            .iter()
                            .enumerate()
                            .filter_map(|(slot, &e)| (e as usize == expert).then_some(slot))
                            .collect();
                        if slots.is_empty() {
                            continue;
                        }
                        let row_ids: Vec<u32> = slots
                            .iter()
                            .map(|&slot| u32::try_from(slot / GPTOSS_TOP_K).expect("a row"))
                            .collect();
                        let idx = Tensor::from_vec(row_ids, slots.len(), &Device::Cpu)?;
                        let y = x.index_select(&idx, 0)?.matmul(w_t)?.to_vec2::<f32>()?;
                        for (slot, row) in slots.into_iter().zip(y) {
                            let dst = &mut out[slot * OUT..(slot + 1) * OUT];
                            for ((d, v), &bv) in dst.iter_mut().zip(row).zip(b) {
                                *d = v + bv;
                            }
                        }
                    }
                    return Tensor::from_vec(out, (rows, GPTOSS_TOP_K, OUT), &Device::Cpu);
                }
                let layer = cached(&loaded, (i.device().location(), i.dtype()), || {
                    // SAFETY: the file is ours and stays unchanged while mapped
                    let vb = unsafe {
                        ShardedSafeTensors::sharded(
                            &[file.path()],
                            i.dtype(),
                            i.device(),
                            None,
                            Arc::new(|_| true),
                        )?
                    };
                    MXFP4Layer::packed_gptoss_linear(
                        GPTOSS_EXPERTS,
                        COLS,
                        OUT,
                        true,
                        "proj",
                        vb.pp(PREFIX),
                    )
                })?;
                let ids = Tensor::from_vec(routes, (rows, GPTOSS_TOP_K), i.device())?;
                layer.gather_forward(&x.unsqueeze(1)?, &ids)
            })
            .with_tolerance(QUANTIZED_TOLERANCE)
        })
        .collect()
}

fn pth_cases() -> Vec<Case> {
    let raw = host(spread(OUT * COLS, WEIGHT_SEED), &[OUT, COLS]).expect("pth weight");
    let raw_t = raw.t().expect("pth weight transpose");
    let file = Arc::new(NamedTempFile::new().expect("temp pth file"));
    {
        let out = std::fs::File::create(file.path()).expect("create pth file");
        inference_tensor::pickle::write_pth(out, None, &[("weight", &raw)]).expect("write pth");
    }
    let loaded: Cache<DeviceKey, Tensor> = new_cache();
    ROWS.into_iter()
        .map(|rows| {
            let (file, raw_t, loaded) = (Arc::clone(&file), raw_t.clone(), loaded.clone());
            Case::new(format!("pth_f32_{rows}_rows"), move |i| {
                let x = i.x(&[rows, COLS], ACTIVATION_SEED)?;
                if i.is_reference() {
                    return x.matmul(&raw_t);
                }
                let w_t = cached(&loaded, (i.device().location(), i.dtype()), || {
                    let pth = inference_tensor::pickle::PthTensors::new(file.path(), None)?;
                    pth.get("weight")?
                        .ok_or_else(|| inference_tensor::Error::Msg("missing pth weight".into()))?
                        .to_dtype(i.dtype())?
                        .to_device(i.device())?
                        .t()
                })?;
                x.matmul(&w_t)
            })
        })
        .collect()
}

// FV510 3D stacked MoE experts (quantize_3d + gather_forward), covering both small-batch gather
// and grouped prefill (rows = 70 -> 140 pairs >= 32).
fn fv510_expert_cases() -> Vec<Case> {
    const FV_OUT: usize = 64;
    const FV_COLS: usize = 576;
    let w3 = Arc::new(
        host(
            spread(GPTOSS_EXPERTS * FV_OUT * FV_COLS, WEIGHT_SEED + 7),
            &[GPTOSS_EXPERTS, FV_OUT, FV_COLS],
        )
        .expect("fv510 3d weights"),
    );
    let cpu_layer: Arc<dyn QuantMethod> =
        Fv510Layer::quantize(&w3, None, &Device::Cpu).expect("fv510 3d cpu");
    let uqff_file = Arc::new({
        let mut tensors = uqff_version_tensors();
        tensors.extend(
            cpu_layer
                .serialize_uqff(PREFIX, IsqType::FV510)
                .expect("serialize fv510 3d"),
        );
        let file = tempfile::Builder::new()
            .suffix(".uqff")
            .tempfile()
            .expect("temp fv510 uqff");
        safetensors::serialize_to_file(tensors.iter().map(|t| (t.name(), t)), None, file.path())
            .expect("write fv510 3d uqff");
        file
    });
    let decoded: Cache<(), Vec<Tensor>> = new_cache();
    let loaded: Cache<DeviceKey, Arc<dyn QuantMethod>> = new_cache();
    ROWS.into_iter()
        .map(|rows| {
            let (cpu_layer, uqff_file, decoded, loaded) = (
                cpu_layer.clone(),
                uqff_file.clone(),
                decoded.clone(),
                loaded.clone(),
            );
            Case::new(format!("fv510_experts_{rows}_rows"), move |i| {
                let x = i.x(&[rows, FV_COLS], ACTIVATION_SEED)?;
                let routes = gptoss_expert_routes(rows);
                if i.is_reference() {
                    let experts = cached(&decoded, (), || {
                        let deq = cpu_layer.dequantize_w()?.to_dtype(DType::F32)?;
                        (0..GPTOSS_EXPERTS)
                            .map(|e| deq.narrow(0, e, 1)?.squeeze(0)?.t())
                            .collect::<Result<Vec<_>>>()
                    })?;
                    let mut out = vec![0f32; rows * GPTOSS_TOP_K * FV_OUT];
                    for (expert, w_t) in experts.iter().enumerate() {
                        let slots: Vec<usize> = routes
                            .iter()
                            .enumerate()
                            .filter_map(|(slot, &e)| (e as usize == expert).then_some(slot))
                            .collect();
                        if slots.is_empty() {
                            continue;
                        }
                        let row_ids: Vec<u32> = slots
                            .iter()
                            .map(|&slot| u32::try_from(slot / GPTOSS_TOP_K).expect("a row"))
                            .collect();
                        let idx = Tensor::from_vec(row_ids, slots.len(), &Device::Cpu)?;
                        let y = x.index_select(&idx, 0)?.matmul(w_t)?.to_vec2::<f32>()?;
                        for (slot, row) in slots.into_iter().zip(y) {
                            out[slot * FV_OUT..(slot + 1) * FV_OUT].copy_from_slice(&row);
                        }
                    }
                    return Tensor::from_vec(out, (rows, GPTOSS_TOP_K, FV_OUT), &Device::Cpu);
                }
                let layer = cached(&loaded, (i.device().location(), i.dtype()), || {
                    let reader = UqffReader::open(&[uqff_file.path().to_path_buf()])?;
                    reader
                        .load_linear(PREFIX, i.device(), Shard::default())?
                        .ok_or_else(|| {
                            inference_tensor::Error::Msg(format!("no {PREFIX} in FV510 UQFF"))
                        })
                })?;
                let ids = Tensor::from_vec(routes, (rows, GPTOSS_TOP_K), i.device())?;
                layer.gather_forward(&x.unsqueeze(1)?, &ids)
            })
            .with_tolerance(QUANTIZED_TOLERANCE)
        })
        .collect()
}

pub(super) fn loader_cases() -> Vec<Case> {
    [
        checkpoint_cases(),
        isq_cases(),
        gptoss_expert_cases(),
        fv510_expert_cases(),
        pth_cases(),
    ]
    .concat()
}
