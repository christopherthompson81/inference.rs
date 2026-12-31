//! The op matrix (`inference_tensor::op_matrix`) over the layers models build: each GGUF weight type the quantizer
//! writes, built as the GGUF loader builds it, at decode, verify and prompt row counts, against the dense product of
//! its dequantized weight; and each type's gated expert stacks, read from a GGUF as a MoE layer reads them, and
//! unquantized ones from a checkpoint in the dtype under test, against the routed products of the dequantized stacks.

use std::collections::HashMap;
use std::io::Write;
use std::sync::{Arc, Mutex};

use inference_quant::requantize::{Quantizer, quantize_matrix, writable_types};
use inference_quant::{GgufType, QuantMethod, gguf_linear};
use inference_tensor::cpu_fallback::ForwardScope;
use inference_tensor::op_matrix::{Case, check_gaps, spread, sweep};
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
use inference_tensor::op_matrix::{Entry, apply_tolerances, cpu_gemm_sums_in_f16};
use inference_tensor::quantized::{CPU_EXACT_ENV, cpu_exact, gguf_file};
use inference_tensor::{DType, Device, DeviceLocation, Result, Tensor};

mod attention;
mod loaders;
mod paged;
#[cfg(any(feature = "cuda", feature = "vulkan"))]
mod speed;

use crate::layers::Activation;
use crate::moe::{ExpertProjNames, MoEExperts, MoEExpertsConfig};

// output rows and columns: whole 256-value blocks, 11 of them so no thread stride divides the row evenly
const OUT: usize = 256;
const COLS: usize = 2816;
// decode, a verify step, the prompt kernels' threshold, a prompt chunk and past the int8 matrix-core threshold
const ROWS: [usize; 5] = [1, 3, 8, 70, 200];
// activations rounded to int8 blocks leave each backend <= 5.1e-3 RMS error a row
const QUANTIZED_TOLERANCE: f32 = 1e-2;
// F16 products summed in f16 over COLS (`cpu_gemm_sums_in_f16`), and through an expert's two: 1.5x the largest error an
// Apple M5 measures (1.0e-2 and 9.1e-3)
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
const F16_GEMM_TOLERANCE: f32 = 1.5e-2;
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
const F16_GEMM_EXPERT_TOLERANCE: f32 = 1.4e-2;
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
const F16_GEMM_ROWS: [usize; 3] = [8, 70, 200];
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
const F16_GEMM_EXPERTS: [&str; 2] = ["experts_dense_70_tokens", "experts_dense_200_tokens"];
const WEIGHT_SEED: u64 = 31;
const ACTIVATION_SEED: u64 = 32;
// the loader's default for decoders: tile the weights the multi-row matvec reads where the device takes them
const MULTI_ROW_DECODE: bool = true;

// experts, routes a token, and the stacks' widths: whole 256-value blocks along both projections' rows
const EXPERTS: usize = 4;
const TOP_K: usize = 2;
const HIDDEN: usize = 512;
const INTERMEDIATE: usize = 256;
// tokens: decode, a verify step, and prompt chunks past the grouped and tiled expert kernels' thresholds
const TOKENS: [usize; 5] = [1, 3, 8, 70, 200];
// two int8-rounded products in a row, the second's activations heavy-tailed (silu(gate) * up): up to 5e-2 a row
const EXPERT_TOLERANCE: f32 = 8e-2;
// a route's other expert: odd, so a token's two experts differ
const SECOND_ROUTE: usize = 5;
const ROUTE_STEP: usize = 3;
const ROUTE_SEED: u64 = 33;
const SHAPE: ExpertShape = ExpertShape {
    experts: EXPERTS,
    top_k: TOP_K,
    hidden: HIDDEN,
    intermediate: INTERMEDIATE,
};

#[derive(Clone, Copy)]
struct ExpertShape {
    experts: usize,
    top_k: usize,
    hidden: usize,
    intermediate: usize,
}

impl ExpertShape {
    // GGUF names for the three stacks, ours, and each expert's rows and columns
    fn stacks(&self) -> [(&'static str, &'static str, usize, usize); 3] {
        [
            ("ffn_gate_exps", "gate_proj", self.intermediate, self.hidden),
            ("ffn_up_exps", "up_proj", self.intermediate, self.hidden),
            ("ffn_down_exps", "down_proj", self.hidden, self.intermediate),
        ]
    }
}

fn layer(ty: GgufType, bytes: &[u8], device: &Device) -> Result<Arc<dyn QuantMethod>> {
    gguf_linear(ty, &[OUT, COLS], bytes.to_vec(), device, MULTI_ROW_DECODE)
}

// `values` (rows of `cols`, in stacks of `rows` with an importance each) quantized as `ty`
fn type_blocks(ty: GgufType, values: &[f32], rows: usize, cols: usize) -> Result<Vec<u8>> {
    // a flat importance per column: the grid types refuse to quantize without one
    let imatrix = vec![1.0f32; cols * (values.len() / (rows * cols))];
    quantize_matrix(ty, cols, values, Some(&imatrix), rows, Quantizer::default())
}

pub(super) type Cache<K, V> = Arc<Mutex<HashMap<K, V>>>;
pub(super) type DeviceKey = (DeviceLocation, DType);

pub(super) fn new_cache<K, V>() -> Cache<K, V> {
    Arc::new(Mutex::new(HashMap::new()))
}

pub(super) fn cached<K: Eq + std::hash::Hash, V: Clone>(
    cache: &Mutex<HashMap<K, V>>,
    key: K,
    build: impl FnOnce() -> Result<V>,
) -> Result<V> {
    if let Some(v) = cache.lock().expect("cache lock").get(&key) {
        return Ok(v.clone());
    }
    let built = ForwardScope::outside(build)?;
    Ok(cache
        .lock()
        .expect("cache lock")
        .entry(key)
        .or_insert(built)
        .clone())
}

fn quantized_cases() -> Vec<Case> {
    let values = spread(OUT * COLS, WEIGHT_SEED);
    let mut cases = Vec::new();
    for ty in writable_types() {
        let bytes = match type_blocks(ty, &values, OUT, COLS) {
            Ok(bytes) => Arc::new(bytes),
            Err(e) => panic!("{ty:?} does not quantize: {e}"),
        };
        let dense_t: Cache<(), Tensor> = new_cache();
        let layers: Cache<DeviceLocation, Arc<dyn QuantMethod>> = new_cache();
        for rows in ROWS {
            let (bytes, dense_t, layers) = (bytes.clone(), dense_t.clone(), layers.clone());
            cases.push(
                Case::new(format!("{ty:?}_{rows}_rows").to_lowercase(), move |i| {
                    let x = i.x(&[1, rows, COLS], ACTIVATION_SEED)?;
                    if i.is_reference() {
                        let weight_t = cached(&dense_t, (), || {
                            layer(ty, &bytes, &Device::Cpu)?.dequantize_w()?.t()
                        })?;
                        return x.broadcast_matmul(&weight_t);
                    }
                    let q = cached(&layers, i.device().location(), || {
                        layer(ty, &bytes, i.device())
                    })?;
                    q.forward(&x)
                })
                .with_tolerance(QUANTIZED_TOLERANCE),
            );
        }
    }
    cases
}

// one GGUF holding a type's three expert stacks, and each stack's dequantized values
struct ExpertFile {
    file: tempfile::NamedTempFile,
    dense: Vec<Tensor>,
}

fn expert_file(ty: GgufType) -> Result<ExpertFile> {
    let mut blocks = Vec::new();
    let mut dense = Vec::new();
    for (i, &(_, _, rows, cols)) in SHAPE.stacks().iter().enumerate() {
        let seed = WEIGHT_SEED + i as u64;
        let values = spread(EXPERTS * rows * cols, seed);
        let bytes = type_blocks(ty, &values, rows, cols)?;
        let flat = gguf_linear(
            ty,
            &[EXPERTS * rows, cols],
            bytes.clone(),
            &Device::Cpu,
            false,
        )?;
        dense.push(flat.dequantize_w()?.reshape((EXPERTS, rows, cols))?);
        blocks.push(bytes);
    }
    Ok(ExpertFile {
        file: expert_gguf(ty, &SHAPE, &blocks)?,
        dense,
    })
}

// a GGUF of a type's three expert stacks, `blocks` each stack's bytes
fn expert_gguf(
    ty: GgufType,
    shape: &ExpertShape,
    blocks: &[Vec<u8>],
) -> Result<tempfile::NamedTempFile> {
    let stacks = shape.stacks();
    let names: Vec<String> = stacks
        .iter()
        .map(|s| format!("blk.0.{}.weight", s.0))
        .collect();
    let dims: Vec<[usize; 3]> = stacks.iter().map(|s| [shape.experts, s.2, s.3]).collect();
    let entries: Vec<_> = (0..stacks.len())
        .map(|i| gguf_file::TensorEntry {
            name: &names[i],
            dims: &dims[i],
            ggml_dtype: ty.id(),
            size_in_bytes: blocks[i].len(),
        })
        .collect();
    let mut file = tempfile::NamedTempFile::new()?;
    {
        let mut w = std::io::BufWriter::new(file.as_file_mut());
        gguf_file::write_header(&mut w, 0, &[], &entries)?;
        for bytes in blocks {
            gguf_file::write_tensor_data(&mut w, bytes)?;
        }
        w.flush()?;
    }
    Ok(file)
}

// the source in the run's dtype, as a model opens its checkpoint
fn experts(
    file: &std::path::Path,
    shape: &ExpertShape,
    device: &Device,
    dtype: DType,
) -> Result<MoEExperts> {
    let archive = Arc::new(inference_quant::GgufArchive::open([file])?);
    let bindings = shape
        .stacks()
        .iter()
        .map(|s| {
            let binding =
                inference_quant::GgufTensorBinding::tensor(format!("blk.0.{}.weight", s.0));
            (format!("experts.{}.weight", s.1), binding)
        })
        .collect::<inference_quant::GgufBindingMap>();
    let source = Arc::new(inference_quant::GgufWeightSource::new(
        archive, &bindings, dtype,
    )?);
    let comm = Arc::new(inference_quant::Comm::from_device(
        inference_quant::Id::new(),
        device,
        0,
        1,
    )?);
    let cfg = MoEExpertsConfig {
        num_experts: shape.experts,
        num_experts_per_tok: shape.top_k,
        hidden_size: shape.hidden,
        moe_intermediate_size: shape.intermediate,
        expert_proj_names: ExpertProjNames::DEFAULT,
        gated: true,
    };
    let vb = source.sharded_var_builder(device.clone());
    MoEExperts::new(
        &cfg,
        vb,
        device.clone(),
        &comm,
        false,
        &None,
        Activation::Silu,
    )
}

// each token's two experts and their (positive) weights
fn routes(tokens: usize, i: &inference_tensor::op_matrix::Inputs) -> Result<(Tensor, Tensor)> {
    let ids: Vec<u32> = (0..tokens)
        .flat_map(|t| {
            [
                t * ROUTE_STEP % EXPERTS,
                (t * ROUTE_STEP + SECOND_ROUTE) % EXPERTS,
            ]
        })
        .map(|e| u32::try_from(e).expect("an expert id"))
        .collect();
    let ids = Tensor::from_vec(ids, (tokens, TOP_K), i.device())?;
    // F32 in every dtype, as the router's top-k returns them
    let weights = i
        .held_in(DType::F32)
        .positive(&[tokens, TOP_K], ROUTE_SEED)?;
    Ok((ids, weights))
}

// the routed SwiGLU over the dequantized stacks, batched per expert in F32
fn routed_reference(
    dense: &[Tensor],
    x: &Tensor,
    ids: &Tensor,
    weights: &Tensor,
) -> Result<Tensor> {
    let [gate, up, down] = [&dense[0], &dense[1], &dense[2]];
    let tokens = ids.dim(0)?;
    let (ids, weights) = (
        ids.to_vec2::<u32>()?,
        weights.to_dtype(DType::F32)?.to_vec2::<f32>()?,
    );
    let x = x.reshape((tokens, HIDDEN))?;
    let mut out = vec![0f32; tokens * HIDDEN];
    for e in 0..EXPERTS {
        let mut routed = Vec::new();
        for (t, (row_ids, row_w)) in ids.iter().zip(&weights).enumerate() {
            for k in 0..TOP_K {
                if row_ids[k] as usize == e {
                    routed.push((t, row_w[k]));
                }
            }
        }
        if routed.is_empty() {
            continue;
        }
        let tok_ids: Vec<u32> = routed
            .iter()
            .map(|&(t, _)| u32::try_from(t).expect("a token index"))
            .collect();
        let idx = Tensor::from_vec(tok_ids, routed.len(), &Device::Cpu)?;
        let xe = x.index_select(&idx, 0)?;
        let g = xe.matmul(&gate.get(e)?.t()?)?;
        let u = xe.matmul(&up.get(e)?.t()?)?;
        let y = (g.silu()? * u)?
            .matmul(&down.get(e)?.t()?)?
            .to_vec2::<f32>()?;
        for ((t, w), row) in routed.into_iter().zip(y) {
            let dst = &mut out[t * HIDDEN..(t + 1) * HIDDEN];
            for (d, v) in dst.iter_mut().zip(row) {
                *d += v * w;
            }
        }
    }
    Tensor::from_vec(out, (1, tokens, HIDDEN), &Device::Cpu)
}

fn expert_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for ty in writable_types() {
        let file = Arc::new(expert_file(ty).unwrap_or_else(|e| panic!("{ty:?} experts: {e}")));
        let loaded: Cache<DeviceKey, Arc<MoEExperts>> = new_cache();
        for tokens in TOKENS {
            let (file, loaded) = (file.clone(), loaded.clone());
            cases.push(
                Case::new(
                    format!("experts_{ty:?}_{tokens}_tokens").to_lowercase(),
                    move |i| {
                        let x = i.x(&[1, tokens, HIDDEN], ACTIVATION_SEED)?;
                        let (ids, weights) = routes(tokens, i)?;
                        if i.is_reference() {
                            return routed_reference(&file.dense, &x, &ids, &weights);
                        }
                        let moe = cached(&loaded, (i.device().location(), i.dtype()), || {
                            experts(file.file.path(), &SHAPE, i.device(), i.dtype()).map(Arc::new)
                        })?;
                        moe.forward(&x, weights, &ids)
                    },
                )
                .with_tolerance(EXPERT_TOLERANCE),
            );
        }
    }
    cases
}

// the stacks in the dtype under test, one tensor an expert and projection as a checkpoint holds them
fn dense_stacks(i: &inference_tensor::op_matrix::Inputs) -> Result<Vec<Tensor>> {
    SHAPE
        .stacks()
        .iter()
        .enumerate()
        .map(|(n, &(_, _, rows, cols))| {
            i.tensor(
                spread(EXPERTS * rows * cols, WEIGHT_SEED + n as u64),
                &[EXPERTS, rows, cols],
            )
        })
        .collect()
}

fn dense_experts(i: &inference_tensor::op_matrix::Inputs) -> Result<MoEExperts> {
    let mut tensors = std::collections::HashMap::new();
    for (stack, &(_, name, _, _)) in dense_stacks(i)?.iter().zip(&SHAPE.stacks()) {
        for e in 0..EXPERTS {
            let weight = stack.get(e)?.to_dtype(i.dtype())?.to_device(&Device::Cpu)?;
            tensors.insert(format!("experts.{e}.{name}.weight"), weight);
        }
    }
    let file = tempfile::Builder::new().suffix(".safetensors").tempfile()?;
    inference_tensor::safetensors::save(&tensors, file.path())?;
    // SAFETY: the file is ours and stays unchanged while mapped
    let vb = unsafe {
        inference_quant::ShardedSafeTensors::sharded(
            &[file.path()],
            i.dtype(),
            i.device(),
            None,
            Arc::new(|_| true),
        )?
    };
    let comm = Arc::new(inference_quant::Comm::from_device(
        inference_quant::Id::new(),
        i.device(),
        0,
        1,
    )?);
    let cfg = MoEExpertsConfig {
        num_experts: EXPERTS,
        num_experts_per_tok: TOP_K,
        hidden_size: HIDDEN,
        moe_intermediate_size: INTERMEDIATE,
        expert_proj_names: ExpertProjNames::DEFAULT,
        gated: true,
    };
    MoEExperts::new(
        &cfg,
        vb,
        i.device().clone(),
        &comm,
        false,
        &None,
        Activation::Silu,
    )
}

// unquantized experts, as a checkpoint in the model's dtype loads them (each device's grouped kernels for F16 and BF16)
fn dense_expert_cases() -> Vec<Case> {
    let ref_stacks: Cache<DType, Arc<Vec<Tensor>>> = new_cache();
    let loaded: Cache<DeviceKey, Arc<MoEExperts>> = new_cache();
    TOKENS
        .into_iter()
        .map(|tokens| {
            let (ref_stacks, loaded) = (ref_stacks.clone(), loaded.clone());
            Case::new(format!("experts_dense_{tokens}_tokens"), move |i| {
                let x = i.x(&[1, tokens, HIDDEN], ACTIVATION_SEED)?;
                let (ids, weights) = routes(tokens, i)?;
                if i.is_reference() {
                    let stacks = cached(&ref_stacks, i.round_dtype(), || {
                        dense_stacks(i).map(Arc::new)
                    })?;
                    return routed_reference(&stacks, &x, &ids, &weights);
                }
                let moe = cached(&loaded, (i.device().location(), i.dtype()), || {
                    dense_experts(i).map(Arc::new)
                })?;
                moe.forward(&x, weights, &ids)
            })
        })
        .collect()
}

fn all() -> Vec<Case> {
    [
        quantized_cases(),
        expert_cases(),
        dense_expert_cases(),
        attention::attention_cases(),
    ]
    .concat()
}

// the cases whose F16 products a gemm sums in f16: dequantized weights (their F32 run is the reference) over more rows
// than are summed in f32, and unquantized experts
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
fn with_f16_gemm_limits(cases: Vec<Case>, entries: &[Entry]) -> Vec<Case> {
    let of_rows = |name: &str| {
        F16_GEMM_ROWS
            .iter()
            .any(|r| name.ends_with(&format!("_{r}_rows")))
    };
    let dense = |name: &str| {
        entries
            .iter()
            .any(|e| e.case == name && e.dtype == Some(DType::F32) && e.measured == Some(0.0))
    };
    cases
        .into_iter()
        .map(|case| {
            if of_rows(&case.name) && dense(&case.name) {
                case.with_dtype_tolerance(DType::F16, F16_GEMM_TOLERANCE)
            } else if F16_GEMM_EXPERTS.contains(&case.name.as_str()) {
                case.with_dtype_tolerance(DType::F16, F16_GEMM_EXPERT_TOLERANCE)
            } else {
                case
            }
        })
        .collect()
}

fn gap_list(backend: &str) -> String {
    format!(
        "{}/src/op_matrix/{backend}.gaps",
        env!("CARGO_MANIFEST_DIR")
    )
}

#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
fn check_plain(device: &Device, backend: &str) {
    let entries = sweep(device, &all());
    let entries = if device.is_cpu() && cpu_gemm_sums_in_f16() {
        let cases = with_f16_gemm_limits(all(), &entries);
        apply_tolerances(entries, &cases)
    } else {
        entries
    };
    check_gaps(&entries, &gap_list(backend));
}

#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
fn check_paged_and_loaders(device: &Device, backend: &str) {
    let paged = || {
        if crate::utils::paged_attn_supported_on(device) {
            check_gaps(
                &sweep(device, &paged::paged_cases()),
                &gap_list(&format!("{backend}-paged")),
            );
        }
        Ok(())
    };
    let loaders = || {
        let entries = sweep(device, &loaders::loader_cases());
        let entries = if device.is_cpu() && cpu_gemm_sums_in_f16() {
            let cases = with_f16_gemm_limits(loaders::loader_cases(), &entries);
            apply_tolerances(entries, &cases)
        } else {
            entries
        };
        check_gaps(&entries, &gap_list(&format!("{backend}-loaders")));
        Ok(())
    };
    // a list that differs does not keep the next one's cases from running
    inference_tensor::gpu_cases::run(&[("paged", &paged), ("loaders", &loaders)]);
}

// the paged cache on its own list, where the build has a paged backend for the device (a CUDA build has none on the
// CPU, and the loader turns paging off there)
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn check(device: &Device, backend: &str) {
    let plain = || {
        check_plain(device, backend);
        Ok(())
    };
    let paged_and_loaders = || {
        check_paged_and_loaders(device, backend);
        Ok(())
    };
    // a list that differs does not keep the next one's cases from running
    inference_tensor::gpu_cases::run(&[
        ("plain", &plain),
        ("paged_and_loaders", &paged_and_loaders),
    ]);
}

#[test]
fn cpu_quantized_op_matrix_matches_its_gap_list() {
    check_gaps(&sweep(&Device::Cpu, &all()), &gap_list("cpu"));
}

#[test]
fn cpu_paged_and_loader_op_matrix_matches_its_gap_list() {
    let paged = || {
        if crate::utils::paged_attn_supported_on(&Device::Cpu) {
            check_gaps(
                &sweep(&Device::Cpu, &paged::paged_cases()),
                &gap_list("cpu-paged"),
            );
        }
        Ok(())
    };
    let loaders = || {
        check_gaps(
            &sweep(&Device::Cpu, &loaders::loader_cases()),
            &gap_list("cpu-loaders"),
        );
        Ok(())
    };
    inference_tensor::gpu_cases::run(&[("paged", &paged), ("loaders", &loaders)]);
}

// weights dequantized, so each case holds its dtype's own limit rather than the int8 kernels'
#[test]
fn exact_cpu_quantized_op_matrix_matches_its_gap_list() {
    // SAFETY: nextest gives each test its own process
    unsafe { std::env::set_var(CPU_EXACT_ENV, "1") };
    assert!(
        cpu_exact(),
        "the switch was read before this test: run it alone"
    );
    let mut cases = all();
    for case in &mut cases {
        case.tolerance = None;
    }
    check_gaps(&sweep(&Device::Cpu, &cases), &gap_list("cpu"));
}

#[test]
fn exact_cpu_paged_and_loader_op_matrix_matches_its_gap_list() {
    // SAFETY: nextest gives each test its own process
    unsafe { std::env::set_var(CPU_EXACT_ENV, "1") };
    assert!(
        cpu_exact(),
        "the switch was read before this test: run it alone"
    );
    let mut cases = loaders::loader_cases();
    for case in &mut cases {
        case.tolerance = None;
    }
    check_gaps(&sweep(&Device::Cpu, &cases), &gap_list("cpu-loaders"));
    if crate::utils::paged_attn_supported_on(&Device::Cpu) {
        check_gaps(
            &sweep(&Device::Cpu, &paged::exact_paged_cases()),
            &gap_list("cpu-paged"),
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_quantized_op_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    check_plain(&device, "cuda");
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_paged_and_loader_op_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    check_paged_and_loaders(&device, "cuda");
}

#[cfg(feature = "metal")]
#[test]
fn metal_quantized_op_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_metal(0) else {
        eprintln!("skipping: no Metal device");
        return;
    };
    check(&device, "metal");
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_quantized_op_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_vulkan(0) else {
        eprintln!("skipping: no Vulkan device");
        return;
    };
    let vendor = inference_tensor::op_matrix::vendor(&device);
    check(&device, &format!("vulkan-{vendor}"));
}
